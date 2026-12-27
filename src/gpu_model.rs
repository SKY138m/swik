//! End-to-end GPU LFM3 1.7B model using our HIP C++ kernels.
//!
//! All 24 layers execute entirely in VRAM (native F16 weights + F32 activations
//! and F32 KV cache, matching the CPU golden oracle). Only the 4-byte predicted
//! token ID is copied back to host per token step.

use crate::gguf::GgmlType;
use crate::gpu::{self, DeviceBuf, GpuGraphExec, GpuStream};
use crate::model::{LayerOp, Lfm3Config, Lfm3Model};
use crate::tensor::MatrixView;

fn upload_matrix_f16(w: &MatrixView<'_>, stream: &GpuStream) -> Result<DeviceBuf<u16>, String> {
    if w.dtype != GgmlType::F16 {
        return Err(format!(
            "GpuLfm3Model currently expects F16 2D weights, got {:?} for {}",
            w.dtype, w.name
        ));
    }
    let bits: Vec<u16> = w
        .data
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    DeviceBuf::from_slice(&bits, Some(stream))
}

fn upload_concat_matrices_f16(
    mats: &[&MatrixView<'_>],
    stream: &GpuStream,
) -> Result<DeviceBuf<u16>, String> {
    let total_elems: usize = mats.iter().map(|w| w.data.len() / 2).sum();
    let mut bits = Vec::with_capacity(total_elems);
    for w in mats {
        if w.dtype != GgmlType::F16 {
            return Err(format!(
                "GpuLfm3Model currently expects F16 2D weights, got {:?} for {}",
                w.dtype, w.name
            ));
        }
        bits.extend(
            w.data
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]])),
        );
    }
    DeviceBuf::from_slice(&bits, Some(stream))
}

fn linear_gpu(
    x: &DeviceBuf<f32>,
    w: &DeviceBuf<u16>,
    y: &mut DeviceBuf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m >= 8 {
        gpu::matmul_wmma(x, w, y, m, n, k, stream)
    } else {
        gpu::matmul_w16a32(x, w, y, m, n, k, stream)
    }
}

pub enum GpuLayerOp {
    ShortConv {
        in_proj: DeviceBuf<u16>,  // [3 * n_embd, n_embd]
        conv_weight: DeviceBuf<f32>, // [n_embd, l_cache]
        out_proj: DeviceBuf<u16>, // [n_embd, n_embd]
    },
    Attention {
        n_kv_heads: usize,
        is_swa: bool,
        /// Packed `[q_proj; k_proj; v_proj; gate_proj]` with shape `[q_dim + 2*kv_dim + n_head, n_embd]`.
        qkvg_proj: DeviceBuf<u16>,
        o_proj: DeviceBuf<u16>,
        q_norm: DeviceBuf<f32>,
        k_norm: DeviceBuf<f32>,
    },
}

pub struct GpuLayerWeights {
    pub attn_norm: DeviceBuf<f32>,
    pub attn_post_norm: Option<DeviceBuf<f32>>,
    pub op: GpuLayerOp,
    pub ffn_norm: DeviceBuf<f32>,
    pub ffn_post_norm: Option<DeviceBuf<f32>>,
    pub ffn_gate: DeviceBuf<u16>,
    pub ffn_up: DeviceBuf<u16>,
    pub ffn_down: DeviceBuf<u16>,
}

pub struct GpuLfm3Model {
    pub cfg: Lfm3Config,
    pub tok_embd: DeviceBuf<u16>,
    pub output_norm: DeviceBuf<f32>,
    /// `None` when `lm_head` is tied to `tok_embd` (saves ~500 MiB VRAM).
    pub lm_head: Option<DeviceBuf<u16>>,
    pub rope_freqs: Option<DeviceBuf<f32>>,
    pub layers: Vec<GpuLayerWeights>,
}

impl GpuLfm3Model {
    pub fn from_cpu(cpu: &Lfm3Model<'_>, stream: &GpuStream) -> Result<Self, String> {
        let tok_embd = upload_matrix_f16(&cpu.tok_embd, stream)?;
        let output_norm = DeviceBuf::from_slice(&cpu.output_norm, Some(stream))?;
        let tied = std::ptr::eq(cpu.lm_head.data.as_ptr(), cpu.tok_embd.data.as_ptr());
        let lm_head = if tied {
            None
        } else {
            Some(upload_matrix_f16(&cpu.lm_head, stream)?)
        };
        let rope_freqs = match &cpu.rope_freqs {
            Some(rf) => Some(DeviceBuf::from_slice(rf, Some(stream))?),
            None => None,
        };

        let mut layers = Vec::with_capacity(cpu.layers.len());
        for layer in &cpu.layers {
            let attn_norm = DeviceBuf::from_slice(&layer.attn_norm, Some(stream))?;
            let attn_post_norm = match &layer.attn_post_norm {
                Some(v) => Some(DeviceBuf::from_slice(v, Some(stream))?),
                None => None,
            };
            let ffn_norm = DeviceBuf::from_slice(&layer.ffn_norm, Some(stream))?;
            let ffn_post_norm = match &layer.ffn_post_norm {
                Some(v) => Some(DeviceBuf::from_slice(v, Some(stream))?),
                None => None,
            };
            let ffn_gate = upload_matrix_f16(&layer.ffn_gate, stream)?;
            let ffn_up = upload_matrix_f16(&layer.ffn_up, stream)?;
            let ffn_down = upload_matrix_f16(&layer.ffn_down, stream)?;

            let op = match &layer.op {
                LayerOp::ShortConv {
                    in_proj,
                    conv_weight,
                    out_proj,
                } => GpuLayerOp::ShortConv {
                    in_proj: upload_matrix_f16(in_proj, stream)?,
                    conv_weight: DeviceBuf::from_slice(conv_weight, Some(stream))?,
                    out_proj: upload_matrix_f16(out_proj, stream)?,
                },
                LayerOp::Attention {
                    n_kv_heads,
                    is_swa,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    gate_proj,
                    q_norm,
                    k_norm,
                } => GpuLayerOp::Attention {
                    n_kv_heads: *n_kv_heads,
                    is_swa: *is_swa,
                    qkvg_proj: upload_concat_matrices_f16(
                        &[q_proj, k_proj, v_proj, gate_proj],
                        stream,
                    )?,
                    o_proj: upload_matrix_f16(o_proj, stream)?,
                    q_norm: DeviceBuf::from_slice(q_norm, Some(stream))?,
                    k_norm: DeviceBuf::from_slice(k_norm, Some(stream))?,
                },
            };

            layers.push(GpuLayerWeights {
                attn_norm,
                attn_post_norm,
                op,
                ffn_norm,
                ffn_post_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        stream.sync()?;
        Ok(Self {
            cfg: cpu.cfg.clone(),
            tok_embd,
            output_norm,
            lm_head,
            rope_freqs,
            layers,
        })
    }

    /// Run one token at sequence position `pos` through all 24 layers on GPU,
    /// returning the greedy argmax next token ID.
    pub fn forward_token(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut GpuLfm3State,
        stream: &GpuStream,
        compute_logits: bool,
    ) -> Result<Option<usize>, String> {
        self.forward_batch(&[token_id], pos, state, stream, compute_logits)
    }

    /// Single-token decode accelerated via HIP Graph capture/replay (1 launch for all 24 layers).
    fn forward_decode_graph(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut GpuLfm3State,
        stream: &GpuStream,
    ) -> Result<usize, String> {
        let model_id = self as *const Self as usize;
        if state.decode_graph.is_none() || state.decode_graph_model_id != model_id {
            let n_embd = self.cfg.n_embd;
            let n_head = self.cfg.n_head;
            let head_dim = self.cfg.head_dim;
            let n_ff = self.cfg.n_ff;
            let eps = self.cfg.rms_eps;
            let s = Some(stream);
            let n_layer = self.layers.len();

            stream.sync()?;
            stream.begin_capture()?;

            gpu::embed_lookup_batch_f16(&self.tok_embd, &state.decode_tok_id, &mut state.x, 1, n_embd, s)?;
            gpu::rms_norm_f32(&state.x, &self.layers[0].attn_norm, &mut state.norm_buf, 1, n_embd, eps, s)?;

            for (il, layer) in self.layers.iter().enumerate() {
                match &layer.op {
                    GpuLayerOp::ShortConv {
                        in_proj,
                        conv_weight,
                        out_proj,
                    } => {
                        gpu::matmul_w16a32(&state.norm_buf, in_proj, &mut state.conv_bcx, 1, 3 * n_embd, n_embd, s)?;
                        let conv_state = match &mut state.layer_states[il] {
                            GpuLayerState::ShortConv { buf } => buf,
                            _ => unreachable!(),
                        };
                        gpu::shortconv_step_f32(
                            &state.conv_bcx,
                            conv_weight,
                            conv_state,
                            &mut state.conv_gated,
                            n_embd,
                            self.cfg.shortconv_l_cache,
                            s,
                        )?;
                        gpu::matmul_w16a32(&state.conv_gated, out_proj, &mut state.op_out, 1, n_embd, n_embd, s)?;
                    }
                    GpuLayerOp::Attention {
                        n_kv_heads,
                        is_swa,
                        qkvg_proj,
                        o_proj,
                        q_norm,
                        k_norm,
                    } => {
                        let q_dim = n_head * head_dim;
                        let kv_dim = n_kv_heads * head_dim;
                        let qkvg_dim = q_dim + 2 * kv_dim + n_head;
                        gpu::matmul_w16a32(&state.norm_buf, qkvg_proj, &mut state.conv_bcx, 1, qkvg_dim, n_embd, s)?;
                        let (freq_base, freq_factors) = if *is_swa {
                            (self.cfg.rope_freq_base_swa, None)
                        } else {
                            (self.cfg.rope_freq_base, self.rope_freqs.as_ref())
                        };
                        let (k_cache, v_cache) = match &mut state.layer_states[il] {
                            GpuLayerState::KvCache { k, v } => (k, v),
                            _ => unreachable!(),
                        };
                        gpu::qkvg_post_dev_f32(
                            &state.conv_bcx,
                            q_norm,
                            k_norm,
                            freq_factors,
                            &mut state.q,
                            k_cache,
                            v_cache,
                            &mut state.attn_gate_logits,
                            &state.decode_pos,
                            n_head,
                            *n_kv_heads,
                            head_dim,
                            self.cfg.n_rot,
                            freq_base,
                            eps,
                            s,
                        )?;
                        let swa = if *is_swa { Some(self.cfg.swa_window) } else { None };
                        gpu::attention_step_gated_dev_f32(
                            &state.q,
                            k_cache,
                            v_cache,
                            &state.attn_gate_logits,
                            &mut state.attn_out,
                            &state.decode_pos,
                            n_head,
                            *n_kv_heads,
                            head_dim,
                            swa,
                            s,
                        )?;
                        gpu::matmul_w16a32(&state.attn_out, o_proj, &mut state.op_out, 1, n_embd, q_dim, s)?;
                    }
                }

                if let Some(ref post_norm) = layer.attn_post_norm {
                    gpu::post_norm_add_rms_norm_f32(
                        &mut state.x,
                        &state.op_out,
                        post_norm,
                        Some(&layer.ffn_norm),
                        Some(&mut state.norm_buf),
                        1,
                        n_embd,
                        eps,
                        s,
                    )?;
                } else {
                    gpu::add_rms_norm_f32(
                        &mut state.x,
                        &state.op_out,
                        &layer.ffn_norm,
                        &mut state.norm_buf,
                        1,
                        n_embd,
                        eps,
                        s,
                    )?;
                }

                gpu::ffn_gate_up_swiglu_gemv_w16a32(
                    &state.norm_buf,
                    &layer.ffn_gate,
                    &layer.ffn_up,
                    &mut state.ffn_hidden,
                    n_ff,
                    n_embd,
                    s,
                )?;
                gpu::matmul_w16a32(&state.ffn_hidden, &layer.ffn_down, &mut state.op_out, 1, n_embd, n_ff, s)?;

                let next_norm = if il + 1 < n_layer {
                    &self.layers[il + 1].attn_norm
                } else {
                    &self.output_norm
                };
                let norm_out = if il + 1 < n_layer {
                    &mut state.norm_buf
                } else {
                    &mut state.last_norm_buf
                };
                if let Some(ref post_ffn) = layer.ffn_post_norm {
                    gpu::post_norm_add_rms_norm_f32(
                        &mut state.x,
                        &state.op_out,
                        post_ffn,
                        Some(next_norm),
                        Some(norm_out),
                        1,
                        n_embd,
                        eps,
                        s,
                    )?;
                } else {
                    gpu::add_rms_norm_f32(&mut state.x, &state.op_out, next_norm, norm_out, 1, n_embd, eps, s)?;
                }
            }

            let lm_head = self.lm_head.as_ref().unwrap_or(&self.tok_embd);
            gpu::matmul_w16a32(&state.last_norm_buf, lm_head, &mut state.logits, 1, self.cfg.n_vocab, n_embd, s)?;
            gpu::argmax_f32(&state.logits, &mut state.next_token_idx, s)?;

            let exec = stream.end_capture_instantiate()?;
            state.decode_graph = Some(exec);
            state.decode_graph_model_id = model_id;
        }

        let tok_arr = [token_id as i32];
        let pos_arr = [pos as i32];
        gpu::copy_prefix_h2d(&mut state.decode_tok_id, &tok_arr, Some(stream))?;
        gpu::copy_prefix_h2d(&mut state.decode_pos, &pos_arr, Some(stream))?;
        state.decode_graph.as_ref().unwrap().launch(stream)?;

        let next = state.next_token_idx.to_vec(Some(stream))?[0] as usize;
        Ok(next)
    }

    /// Run a contiguous chunk of `m = tokens.len()` tokens starting at `pos_start`
    /// through all 24 layers on GPU. When `compute_logits` is true, runs final norm +
    /// LM head + argmax on the last token in the chunk and returns the predicted next token ID.
    pub fn forward_batch(
        &self,
        tokens: &[usize],
        pos_start: usize,
        state: &mut GpuLfm3State,
        stream: &GpuStream,
        compute_logits: bool,
    ) -> Result<Option<usize>, String> {
        let m = tokens.len();
        if m == 0 {
            return Ok(None);
        }
        if m > state.max_batch {
            return Err(format!(
                "forward_batch m={m} exceeds state.max_batch={}",
                state.max_batch
            ));
        }

        if m == 1 && compute_logits && self.cfg.head_dim == 128 {
            return self
                .forward_decode_graph(tokens[0], pos_start, state, stream)
                .map(Some);
        }

        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let head_dim = self.cfg.head_dim;
        let n_ff = self.cfg.n_ff;
        let eps = self.cfg.rms_eps;
        let s = Some(stream);

        // 1. Embedding lookup: [m] token IDs -> [m, n_embd]
        if m == 1 {
            gpu::embed_lookup_f16(&self.tok_embd, &mut state.x, tokens[0], n_embd, s)?;
        } else {
            let ids_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            gpu::copy_prefix_h2d(&mut state.token_ids_buf, &ids_i32, s)?;
            gpu::embed_lookup_batch_f16(&self.tok_embd, &state.token_ids_buf, &mut state.x, m, n_embd, s)?;
        }

        // 2. 24 hybrid layers
        // Pre-compute layer 0's pre-operator norm; subsequent layers fuse residual_add + next_norm!
        gpu::rms_norm_f32(&state.x, &self.layers[0].attn_norm, &mut state.norm_buf, m, n_embd, eps, s)?;
        let n_layer = self.layers.len();
        for (il, layer) in self.layers.iter().enumerate() {

            // 2b. Operator: ShortConv or GQA/SWA Attention
            match &layer.op {
                GpuLayerOp::ShortConv {
                    in_proj,
                    conv_weight,
                    out_proj,
                } => {
                    linear_gpu(
                        &state.norm_buf,
                        in_proj,
                        &mut state.conv_bcx,
                        m,
                        3 * n_embd,
                        n_embd,
                        s,
                    )?;
                    let conv_state = match &mut state.layer_states[il] {
                        GpuLayerState::ShortConv { buf } => buf,
                        _ => unreachable!(),
                    };
                    if m == 1 {
                        gpu::shortconv_step_f32(
                            &state.conv_bcx,
                            conv_weight,
                            conv_state,
                            &mut state.conv_gated,
                            n_embd,
                            self.cfg.shortconv_l_cache,
                            s,
                        )?;
                    } else {
                        gpu::shortconv_batch_f32(
                            &state.conv_bcx,
                            conv_weight,
                            conv_state,
                            &mut state.conv_gated,
                            m,
                            n_embd,
                            self.cfg.shortconv_l_cache,
                            s,
                        )?;
                    }
                    linear_gpu(
                        &state.conv_gated,
                        out_proj,
                        &mut state.op_out,
                        m,
                        n_embd,
                        n_embd,
                        s,
                    )?;
                }

                GpuLayerOp::Attention {
                    n_kv_heads,
                    is_swa,
                    qkvg_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                } => {
                    let q_dim = n_head * head_dim;
                    let kv_dim = n_kv_heads * head_dim;
                    let qkvg_dim = q_dim + 2 * kv_dim + n_head;

                    // Single fused Q+K+V+gate projection (reuses conv_bcx scratch buffer)
                    linear_gpu(
                        &state.norm_buf,
                        qkvg_proj,
                        &mut state.conv_bcx,
                        m,
                        qkvg_dim,
                        n_embd,
                        s,
                    )?;

                    let (freq_base, freq_factors) = if *is_swa {
                        (self.cfg.rope_freq_base_swa, None)
                    } else {
                        (self.cfg.rope_freq_base, self.rope_freqs.as_ref())
                    };
                    let (k_cache, v_cache) = match &mut state.layer_states[il] {
                        GpuLayerState::KvCache { k, v } => (k, v),
                        _ => unreachable!(),
                    };

                    // Fused split + QK-Norm + NeoX RoPE + direct KV-cache write
                    gpu::qkvg_post_f32(
                        &state.conv_bcx,
                        q_norm,
                        k_norm,
                        freq_factors,
                        &mut state.q,
                        k_cache,
                        v_cache,
                        &mut state.attn_gate_logits,
                        m,
                        pos_start,
                        n_head,
                        *n_kv_heads,
                        head_dim,
                        self.cfg.n_rot,
                        freq_base,
                        eps,
                        s,
                    )?;

                    let swa = if *is_swa {
                        Some(self.cfg.swa_window)
                    } else {
                        None
                    };
                    if m == 1 {
                        gpu::attention_step_gated_f32(
                            &state.q,
                            k_cache,
                            v_cache,
                            &state.attn_gate_logits,
                            &mut state.attn_out,
                            pos_start,
                            n_head,
                            *n_kv_heads,
                            head_dim,
                            swa,
                            s,
                        )?;
                    } else {
                        gpu::attention_batch_gated_f32(
                            &state.q,
                            k_cache,
                            v_cache,
                            &state.attn_gate_logits,
                            &mut state.attn_out,
                            pos_start,
                            m,
                            n_head,
                            *n_kv_heads,
                            head_dim,
                            swa,
                            s,
                        )?;
                    }

                    linear_gpu(
                        &state.attn_out,
                        o_proj,
                        &mut state.op_out,
                        m,
                        n_embd,
                        q_dim,
                        s,
                    )?;
                }
            }

            // 2c + 2d + 2e. Fused optional post-operator norm + residual add + Pre-FFN RMSNorm
            if let Some(ref post_norm) = layer.attn_post_norm {
                gpu::post_norm_add_rms_norm_f32(
                    &mut state.x,
                    &state.op_out,
                    post_norm,
                    Some(&layer.ffn_norm),
                    Some(&mut state.norm_buf),
                    m,
                    n_embd,
                    eps,
                    s,
                )?;
            } else {
                gpu::add_rms_norm_f32(
                    &mut state.x,
                    &state.op_out,
                    &layer.ffn_norm,
                    &mut state.norm_buf,
                    m,
                    n_embd,
                    eps,
                    s,
                )?;
            }

            // 2f. Dense SwiGLU FFN
            if m == 1 {
                gpu::ffn_gate_up_swiglu_gemv_w16a32(
                    &state.norm_buf,
                    &layer.ffn_gate,
                    &layer.ffn_up,
                    &mut state.ffn_hidden,
                    n_ff,
                    n_embd,
                    s,
                )?;
            } else if m >= 8 {
                gpu::ffn_gate_up_swiglu_wmma(
                    &state.norm_buf,
                    &layer.ffn_gate,
                    &layer.ffn_up,
                    &mut state.ffn_hidden,
                    m,
                    n_ff,
                    n_embd,
                    s,
                )?;
            } else {
                linear_gpu(&state.norm_buf, &layer.ffn_gate, &mut state.ffn_gate, m, n_ff, n_embd, s)?;
                linear_gpu(&state.norm_buf, &layer.ffn_up, &mut state.ffn_up, m, n_ff, n_embd, s)?;
                gpu::swiglu_n_f32(&state.ffn_gate, &state.ffn_up, &mut state.ffn_hidden, m * n_ff, s)?;
            }
            linear_gpu(&state.ffn_hidden, &layer.ffn_down, &mut state.op_out, m, n_embd, n_ff, s)?;

            // 2g + 2h. Fused optional post-FFN norm + residual add + next layer's pre-operator norm
            if let Some(ref post_ffn) = layer.ffn_post_norm {
                if il + 1 < n_layer {
                    gpu::post_norm_add_rms_norm_f32(
                        &mut state.x,
                        &state.op_out,
                        post_ffn,
                        Some(&self.layers[il + 1].attn_norm),
                        Some(&mut state.norm_buf),
                        m,
                        n_embd,
                        eps,
                        s,
                    )?;
                } else if compute_logits && m == 1 {
                    gpu::post_norm_add_rms_norm_f32(
                        &mut state.x,
                        &state.op_out,
                        post_ffn,
                        Some(&self.output_norm),
                        Some(&mut state.last_norm_buf),
                        1,
                        n_embd,
                        eps,
                        s,
                    )?;
                } else {
                    gpu::post_norm_add_rms_norm_f32(
                        &mut state.x,
                        &state.op_out,
                        post_ffn,
                        None,
                        None,
                        m,
                        n_embd,
                        eps,
                        s,
                    )?;
                }
            } else if il + 1 < n_layer {
                gpu::add_rms_norm_f32(
                    &mut state.x,
                    &state.op_out,
                    &self.layers[il + 1].attn_norm,
                    &mut state.norm_buf,
                    m,
                    n_embd,
                    eps,
                    s,
                )?;
            } else if compute_logits && m == 1 {
                gpu::add_rms_norm_f32(
                    &mut state.x,
                    &state.op_out,
                    &self.output_norm,
                    &mut state.last_norm_buf,
                    1,
                    n_embd,
                    eps,
                    s,
                )?;
            } else {
                gpu::add_inplace_n_f32(&mut state.x, &state.op_out, m * n_embd, s)?;
            }
        }

        if !compute_logits {
            return Ok(None);
        }

        // 3. Final RMSNorm (already fused above when m == 1) + LM head + GPU argmax
        if m > 1 {
            gpu::copy_f32(&state.x, &mut state.last_x_buf, (m - 1) * n_embd, n_embd, s)?;
            gpu::rms_norm_f32(&state.last_x_buf, &self.output_norm, &mut state.last_norm_buf, 1, n_embd, eps, s)?;
        }
        let lm_head = self.lm_head.as_ref().unwrap_or(&self.tok_embd);
        gpu::matmul_w16a32(
            &state.last_norm_buf,
            lm_head,
            &mut state.logits,
            1,
            self.cfg.n_vocab,
            n_embd,
            s,
        )?;
        gpu::argmax_f32(&state.logits, &mut state.next_token_idx, s)?;

        // Syncs stream and checks for any asynchronous GPU errors before returning.
        let next = state.next_token_idx.to_vec(s)?[0] as usize;
        Ok(Some(next))
    }
}

pub enum GpuLayerState {
    ShortConv { buf: DeviceBuf<f32> },
    KvCache { k: DeviceBuf<f32>, v: DeviceBuf<f32> },
}

pub struct GpuLfm3State {
    pub max_batch: usize,
    pub token_ids_buf: DeviceBuf<i32>,
    pub x: DeviceBuf<f32>,
    pub norm_buf: DeviceBuf<f32>,
    pub op_out: DeviceBuf<f32>,
    pub last_x_buf: DeviceBuf<f32>,
    pub last_norm_buf: DeviceBuf<f32>,
    pub conv_bcx: DeviceBuf<f32>,
    pub conv_gated: DeviceBuf<f32>,
    pub q: DeviceBuf<f32>,
    pub k: DeviceBuf<f32>,
    pub v: DeviceBuf<f32>,
    pub attn_out: DeviceBuf<f32>,
    pub attn_gate_logits: DeviceBuf<f32>,
    pub ffn_gate: DeviceBuf<f32>,
    pub ffn_up: DeviceBuf<f32>,
    pub ffn_hidden: DeviceBuf<f32>,
    pub logits: DeviceBuf<f32>,
    pub next_token_idx: DeviceBuf<i32>,
    pub decode_tok_id: DeviceBuf<i32>,
    pub decode_pos: DeviceBuf<i32>,
    pub decode_graph: Option<GpuGraphExec>,
    pub decode_graph_model_id: usize,
    pub layer_states: Vec<GpuLayerState>,
}

impl GpuLfm3State {
    pub fn new(
        cfg: &Lfm3Config,
        max_seq_len: usize,
        max_batch: usize,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let mb = max_batch.max(1);
        let max_kv_heads = cfg.n_head_kv.iter().copied().max().unwrap_or(1);
        let q_dim = cfg.n_head * cfg.head_dim;
        let max_kv_dim = max_kv_heads * cfg.head_dim;
        let d_conv = cfg.shortconv_l_cache - 1;

        let zeros_conv = vec![0.0f32; cfg.n_embd * d_conv];
        let mut layer_states = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            if cfg.is_shortconv(i) {
                layer_states.push(GpuLayerState::ShortConv {
                    buf: DeviceBuf::from_slice(&zeros_conv, Some(stream))?,
                });
            } else {
                let kv_dim = cfg.n_head_kv[i] * cfg.head_dim;
                layer_states.push(GpuLayerState::KvCache {
                    k: DeviceBuf::alloc(max_seq_len * kv_dim)?,
                    v: DeviceBuf::alloc(max_seq_len * kv_dim)?,
                });
            }
        }
        stream.sync()?;

        Ok(Self {
            max_batch: mb,
            token_ids_buf: DeviceBuf::alloc(mb)?,
            x: DeviceBuf::alloc(mb * cfg.n_embd)?,
            norm_buf: DeviceBuf::alloc(mb * cfg.n_embd)?,
            op_out: DeviceBuf::alloc(mb * cfg.n_embd)?,
            last_x_buf: DeviceBuf::alloc(cfg.n_embd)?,
            last_norm_buf: DeviceBuf::alloc(cfg.n_embd)?,
            conv_bcx: DeviceBuf::alloc(mb * 3 * cfg.n_embd)?,
            conv_gated: DeviceBuf::alloc(mb * cfg.n_embd)?,
            q: DeviceBuf::alloc(mb * q_dim)?,
            k: DeviceBuf::alloc(mb * max_kv_dim)?,
            v: DeviceBuf::alloc(mb * max_kv_dim)?,
            attn_out: DeviceBuf::alloc(mb * q_dim)?,
            attn_gate_logits: DeviceBuf::alloc(mb * cfg.n_head)?,
            ffn_gate: DeviceBuf::alloc(mb * cfg.n_ff)?,
            ffn_up: DeviceBuf::alloc(mb * cfg.n_ff)?,
            ffn_hidden: DeviceBuf::alloc(mb * cfg.n_ff)?,
            logits: DeviceBuf::alloc(cfg.n_vocab)?,
            next_token_idx: DeviceBuf::alloc(1)?,
            decode_tok_id: DeviceBuf::alloc(1)?,
            decode_pos: DeviceBuf::alloc(1)?,
            decode_graph: None,
            decode_graph_model_id: 0,
            layer_states,
        })
    }
}
