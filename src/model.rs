//! LFM3 model definition, weights, KV/Conv runtime state, and forward pass.
//!
//! Structure mirrors `llama.cpp/src/models/lfm3.cpp` and `lfm-base.cpp` directly
//! so every layer and intermediate tensor is easy to follow and inspect.

use crate::gguf::GgufFile;
use crate::inspect::Inspector;
use crate::ops;
use crate::tensor::{load_tensor_f32, MatrixView};

/// Hyperparameters parsed from the GGUF header (`lfm3.*`).
#[derive(Debug, Clone)]
pub struct Lfm3Config {
    pub n_vocab: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub n_head_kv: Vec<usize>,
    pub is_swa: Vec<bool>,
    pub swa_window: usize,
    pub shortconv_l_cache: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
}

impl Lfm3Config {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let arch = gguf.get_str("general.architecture")?;
        if arch != "lfm3" {
            return Err(format!("expected architecture 'lfm3', got '{arch}'"));
        }

        let n_layer = gguf.get_usize("lfm3.block_count")?;
        let n_embd = gguf.get_usize("lfm3.embedding_length")?;
        let n_ff = gguf.get_usize("lfm3.feed_forward_length")?;
        let n_head = gguf.get_usize("lfm3.attention.head_count")?;
        let head_dim = gguf.get_usize("lfm3.attention.key_length")?;
        let value_dim = gguf.get_usize("lfm3.attention.value_length")?;
        if head_dim != value_dim {
            return Err(format!(
                "LFM3 requires key_length == value_length ({head_dim} != {value_dim})"
            ));
        }

        let n_rot = gguf
            .get_usize("lfm3.rope.dimension_count")
            .unwrap_or(head_dim);
        let n_head_kv: Vec<usize> = gguf
            .get_u32_array("lfm3.attention.head_count_kv")?
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let is_swa = gguf.get_bool_array("lfm3.attention.sliding_window_pattern")?;
        let swa_window = gguf.get_usize("lfm3.attention.sliding_window")?;
        let shortconv_l_cache = gguf.get_usize("lfm3.shortconv.l_cache")?;
        let rms_eps = gguf.get_f32("lfm3.attention.layer_norm_rms_epsilon")?;
        let rope_freq_base = gguf.get_f32("lfm3.rope.freq_base")?;
        let rope_freq_base_swa = gguf.get_f32("lfm3.rope.freq_base_swa")?;

        let embd_info = gguf.tensor_info("token_embd.weight")?;
        let n_vocab = embd_info.dims[1];

        Ok(Self {
            n_vocab,
            n_layer,
            n_embd,
            n_ff,
            n_head,
            head_dim,
            n_rot,
            n_head_kv,
            is_swa,
            swa_window,
            shortconv_l_cache,
            rms_eps,
            rope_freq_base,
            rope_freq_base_swa,
        })
    }

    pub fn is_shortconv(&self, layer: usize) -> bool {
        self.n_head_kv[layer] == 0
    }
}

/// Operator block weights for a single layer (either ShortConv or GQA Attention).
pub enum LayerOp<'a> {
    ShortConv {
        in_proj: MatrixView<'a>,  // [3 * n_embd, n_embd]
        conv_weight: Vec<f32>,    // [n_embd, l_cache] (contiguous per channel)
        out_proj: MatrixView<'a>, // [n_embd, n_embd]
    },
    Attention {
        n_kv_heads: usize,
        is_swa: bool,
        q_proj: MatrixView<'a>,    // [n_head * head_dim, n_embd]
        k_proj: MatrixView<'a>,    // [n_kv_heads * head_dim, n_embd]
        v_proj: MatrixView<'a>,    // [n_kv_heads * head_dim, n_embd]
        o_proj: MatrixView<'a>,    // [n_embd, n_head * head_dim]
        gate_proj: MatrixView<'a>, // [n_head, n_embd]
        q_norm: Vec<f32>,          // [head_dim]
        k_norm: Vec<f32>,          // [head_dim]
    },
}

/// All weights for one LFM3 transformer/hybrid layer.
pub struct LayerWeights<'a> {
    pub attn_norm: Vec<f32>,
    pub attn_post_norm: Option<Vec<f32>>,
    pub op: LayerOp<'a>,
    pub ffn_norm: Vec<f32>,
    pub ffn_post_norm: Option<Vec<f32>>,
    pub ffn_gate: MatrixView<'a>, // [n_ff, n_embd]
    pub ffn_up: MatrixView<'a>,   // [n_ff, n_embd]
    pub ffn_down: MatrixView<'a>, // [n_embd, n_ff]
}

/// Loaded LFM3 model borrowing large 2D weights directly from the mmap'd GGUF.
pub struct Lfm3Model<'a> {
    pub cfg: Lfm3Config,
    pub tok_embd: MatrixView<'a>,
    pub output_norm: Vec<f32>,
    pub lm_head: MatrixView<'a>,
    /// Shared partial-RoPE frequency divisors (`rope_freqs.weight`, `[n_rot / 2]`),
    /// applied on full-attention (`!is_swa`) layers.
    pub rope_freqs: Option<Vec<f32>>,
    pub layers: Vec<LayerWeights<'a>>,
}

impl<'a> Lfm3Model<'a> {
    pub fn load(gguf: &'a GgufFile) -> Result<Self, String> {
        let cfg = Lfm3Config::from_gguf(gguf)?;
        let tok_embd = MatrixView::from_gguf(gguf, "token_embd.weight")?;
        let (_, output_norm) = load_tensor_f32(gguf, "output_norm.weight")?;
        let lm_head = if gguf.tensors.contains_key("output.weight") {
            MatrixView::from_gguf(gguf, "output.weight")?
        } else {
            // Tied embeddings (default for LFM3 1.7B).
            tok_embd
        };

        let rope_freqs = if gguf.tensors.contains_key("rope_freqs.weight") {
            Some(load_tensor_f32(gguf, "rope_freqs.weight")?.1)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let attn_norm = load_tensor_f32(gguf, &format!("blk.{i}.attn_norm.weight"))?.1;
            let ffn_norm = load_tensor_f32(gguf, &format!("blk.{i}.ffn_norm.weight"))?.1;

            let post_attn_name = format!("blk.{i}.post_attention_norm.weight");
            let post_ffn_name = format!("blk.{i}.post_ffw_norm.weight");
            let attn_post_norm = if gguf.tensors.contains_key(&post_attn_name) {
                Some(load_tensor_f32(gguf, &post_attn_name)?.1)
            } else {
                None
            };
            let ffn_post_norm = if gguf.tensors.contains_key(&post_ffn_name) {
                Some(load_tensor_f32(gguf, &post_ffn_name)?.1)
            } else {
                None
            };

            let ffn_gate = matrix_by_owned_name(gguf, &format!("blk.{i}.ffn_gate.weight"))?;
            let ffn_up = matrix_by_owned_name(gguf, &format!("blk.{i}.ffn_up.weight"))?;
            let ffn_down = matrix_by_owned_name(gguf, &format!("blk.{i}.ffn_down.weight"))?;

            let op = if cfg.is_shortconv(i) {
                let in_proj =
                    matrix_by_owned_name(gguf, &format!("blk.{i}.shortconv.in_proj.weight"))?;
                let (_, conv_weight) =
                    load_tensor_f32(gguf, &format!("blk.{i}.shortconv.conv.weight"))?;
                let out_proj =
                    matrix_by_owned_name(gguf, &format!("blk.{i}.shortconv.out_proj.weight"))?;
                LayerOp::ShortConv {
                    in_proj,
                    conv_weight,
                    out_proj,
                }
            } else {
                let q_proj = matrix_by_owned_name(gguf, &format!("blk.{i}.attn_q.weight"))?;
                let k_proj = matrix_by_owned_name(gguf, &format!("blk.{i}.attn_k.weight"))?;
                let v_proj = matrix_by_owned_name(gguf, &format!("blk.{i}.attn_v.weight"))?;
                let o_proj = matrix_by_owned_name(gguf, &format!("blk.{i}.attn_output.weight"))?;
                let gate_proj = matrix_by_owned_name(gguf, &format!("blk.{i}.attn_gate.weight"))?;
                let q_norm = load_tensor_f32(gguf, &format!("blk.{i}.attn_q_norm.weight"))?.1;
                let k_norm = load_tensor_f32(gguf, &format!("blk.{i}.attn_k_norm.weight"))?.1;
                LayerOp::Attention {
                    n_kv_heads: cfg.n_head_kv[i],
                    is_swa: cfg.is_swa[i],
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    gate_proj,
                    q_norm,
                    k_norm,
                }
            };

            layers.push(LayerWeights {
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

        Ok(Self {
            cfg,
            tok_embd,
            output_norm,
            lm_head,
            rope_freqs,
            layers,
        })
    }

    /// Run a single token at sequence position `pos` through all 24 layers and return logits.
    pub fn forward_token<'b>(
        &self,
        token_id: usize,
        pos: usize,
        state: &'b mut Lfm3State,
        inspector: &mut Inspector,
    ) -> &'b [f32] {
        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let head_dim = self.cfg.head_dim;
        let eps = self.cfg.rms_eps;

        // 1. Token embedding lookup
        self.tok_embd.decode_row(token_id, &mut state.x);
        inspector.record(pos, None, "embed", &[n_embd], &state.x);

        // 2. Hybrid layers (13 ShortConv + 11 Attention)
        for (il, layer) in self.layers.iter().enumerate() {
            // 2a. Pre-operator RMSNorm
            ops::rms_norm(&state.x, &layer.attn_norm, eps, &mut state.norm_buf);
            inspector.record(pos, Some(il), "operator_norm", &[n_embd], &state.norm_buf);

            // 2b. Operator: ShortConv or GQA Attention
            match &layer.op {
                LayerOp::ShortConv {
                    in_proj,
                    conv_weight,
                    out_proj,
                } => {
                    ops::matvec(in_proj, &state.norm_buf, &mut state.conv_bcx);
                    inspector.record(
                        pos,
                        Some(il),
                        "conv_in_proj",
                        &[3 * n_embd],
                        &state.conv_bcx,
                    );

                    let conv_state = match &mut state.layer_states[il] {
                        LayerState::ShortConv { buf } => buf,
                        _ => unreachable!(),
                    };

                    ops::shortconv_step(
                        &state.conv_bcx,
                        conv_weight,
                        self.cfg.shortconv_l_cache,
                        conv_state,
                        &mut state.conv_out,
                        &mut state.conv_gated,
                    );
                    inspector.record(pos, Some(il), "conv_out", &[n_embd], &state.conv_out);

                    ops::matvec(out_proj, &state.conv_gated, &mut state.op_out);
                    inspector.record(pos, Some(il), "conv_out_proj", &[n_embd], &state.op_out);
                }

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
                } => {
                    let q_dim = n_head * head_dim;
                    let kv_dim = n_kv_heads * head_dim;

                    // Q, K, V projections
                    ops::matvec(q_proj, &state.norm_buf, &mut state.q);
                    ops::matvec(k_proj, &state.norm_buf, &mut state.k[..kv_dim]);
                    ops::matvec(v_proj, &state.norm_buf, &mut state.v[..kv_dim]);

                    // Per-head QK RMSNorm
                    for h in 0..n_head {
                        let s = h * head_dim;
                        let mut tmp = [0.0f32; 256];
                        ops::rms_norm(&state.q[s..s + head_dim], q_norm, eps, &mut tmp[..head_dim]);
                        state.q[s..s + head_dim].copy_from_slice(&tmp[..head_dim]);
                    }
                    inspector.record(pos, Some(il), "q_norm", &[n_head, head_dim], &state.q);

                    for h in 0..*n_kv_heads {
                        let s = h * head_dim;
                        let mut tmp = [0.0f32; 256];
                        ops::rms_norm(&state.k[s..s + head_dim], k_norm, eps, &mut tmp[..head_dim]);
                        state.k[s..s + head_dim].copy_from_slice(&tmp[..head_dim]);
                    }
                    inspector.record(
                        pos,
                        Some(il),
                        "k_norm",
                        &[*n_kv_heads, head_dim],
                        &state.k[..kv_dim],
                    );

                    // RoPE: SWA layers use `rope_freq_base_swa` with no freq_factors;
                    // Full-attention layers use `rope_freq_base` with `rope_freqs.weight`.
                    let (freq_base, freq_factors) = if *is_swa {
                        (self.cfg.rope_freq_base_swa, None)
                    } else {
                        (self.cfg.rope_freq_base, self.rope_freqs.as_deref())
                    };

                    ops::rope_neox(
                        &mut state.q,
                        n_head,
                        head_dim,
                        self.cfg.n_rot,
                        pos,
                        freq_base,
                        freq_factors,
                    );
                    ops::rope_neox(
                        &mut state.k[..kv_dim],
                        *n_kv_heads,
                        head_dim,
                        self.cfg.n_rot,
                        pos,
                        freq_base,
                        freq_factors,
                    );
                    inspector.record(pos, Some(il), "q_rope", &[n_head, head_dim], &state.q);
                    inspector.record(
                        pos,
                        Some(il),
                        "k_rope",
                        &[*n_kv_heads, head_dim],
                        &state.k[..kv_dim],
                    );

                    // Append K, V to layer KV cache
                    let (k_cache, v_cache) = match &mut state.layer_states[il] {
                        LayerState::KvCache { k, v } => (k, v),
                        _ => unreachable!(),
                    };
                    let offset = pos * kv_dim;
                    assert!(
                        offset + kv_dim <= k_cache.len(),
                        "KV cache capacity exceeded at pos {pos}"
                    );
                    k_cache[offset..offset + kv_dim].copy_from_slice(&state.k[..kv_dim]);
                    v_cache[offset..offset + kv_dim].copy_from_slice(&state.v[..kv_dim]);

                    // GQA Attention (+ SWA window if applicable)
                    let swa = if *is_swa {
                        Some(self.cfg.swa_window)
                    } else {
                        None
                    };
                    ops::attention_step(
                        &state.q,
                        k_cache,
                        v_cache,
                        pos,
                        n_head,
                        *n_kv_heads,
                        head_dim,
                        swa,
                        &mut state.attn_out,
                    );
                    inspector.record(pos, Some(il), "attn_out", &[q_dim], &state.attn_out);

                    // LFM3 per-head sigmoid gate computed from pre-attention `norm_buf`
                    ops::matvec(gate_proj, &state.norm_buf, &mut state.attn_gate_logits);
                    ops::sigmoid_head_gate(
                        &mut state.attn_out,
                        &state.attn_gate_logits,
                        n_head,
                        head_dim,
                        &mut state.attn_gate_probs,
                    );
                    inspector.record(
                        pos,
                        Some(il),
                        "attn_gate",
                        &[n_head],
                        &state.attn_gate_probs,
                    );

                    // Output projection
                    ops::matvec(o_proj, &state.attn_out, &mut state.op_out);
                    inspector.record(pos, Some(il), "attn_out_proj", &[n_embd], &state.op_out);
                }
            }

            // 2c. Optional post-operator sandwich RMSNorm
            if let Some(ref post_norm) = layer.attn_post_norm {
                ops::rms_norm(&state.op_out, post_norm, eps, &mut state.norm_buf);
                state.op_out.copy_from_slice(&state.norm_buf);
                inspector.record(
                    pos,
                    Some(il),
                    "post_operator_norm",
                    &[n_embd],
                    &state.op_out,
                );
            }

            // 2d. First residual connection
            ops::add_inplace(&mut state.x, &state.op_out);

            // 2e. Pre-FFN RMSNorm
            ops::rms_norm(&state.x, &layer.ffn_norm, eps, &mut state.norm_buf);
            inspector.record(pos, Some(il), "ffn_norm", &[n_embd], &state.norm_buf);

            // 2f. Dense SwiGLU FFN
            ops::matvec(&layer.ffn_gate, &state.norm_buf, &mut state.ffn_gate);
            ops::matvec(&layer.ffn_up, &state.norm_buf, &mut state.ffn_up);
            ops::swiglu(&state.ffn_gate, &state.ffn_up, &mut state.ffn_hidden);
            ops::matvec(&layer.ffn_down, &state.ffn_hidden, &mut state.op_out);

            // 2g. Optional post-FFN sandwich RMSNorm
            if let Some(ref post_ffn) = layer.ffn_post_norm {
                ops::rms_norm(&state.op_out, post_ffn, eps, &mut state.norm_buf);
                state.op_out.copy_from_slice(&state.norm_buf);
                inspector.record(pos, Some(il), "post_ffn_norm", &[n_embd], &state.op_out);
            }

            // 2h. Second residual connection
            ops::add_inplace(&mut state.x, &state.op_out);
            inspector.record(pos, Some(il), "layer_out", &[n_embd], &state.x);
        }

        // 3. Final RMSNorm + LM head
        ops::rms_norm(&state.x, &self.output_norm, eps, &mut state.norm_buf);
        inspector.record(pos, None, "result_norm", &[n_embd], &state.norm_buf);

        ops::matvec(&self.lm_head, &state.norm_buf, &mut state.logits);
        inspector.record(
            pos,
            None,
            "result_output",
            &[self.cfg.n_vocab],
            &state.logits,
        );

        &state.logits
    }
}

/// Per-layer persistent state (conv history for ShortConv layers, KV cache for Attention layers).
pub enum LayerState {
    ShortConv { buf: Vec<f32> },
    KvCache { k: Vec<f32>, v: Vec<f32> },
}

/// Reusable scratch buffers + KV/Conv caches for single-stream inference.
pub struct Lfm3State {
    pub x: Vec<f32>,
    pub norm_buf: Vec<f32>,
    pub op_out: Vec<f32>,
    pub conv_bcx: Vec<f32>,
    pub conv_out: Vec<f32>,
    pub conv_gated: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub attn_gate_logits: Vec<f32>,
    pub attn_gate_probs: Vec<f32>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub layer_states: Vec<LayerState>,
}

impl Lfm3State {
    pub fn new(cfg: &Lfm3Config, max_seq_len: usize) -> Self {
        let max_kv_heads = cfg.n_head_kv.iter().copied().max().unwrap_or(1);
        let q_dim = cfg.n_head * cfg.head_dim;
        let max_kv_dim = max_kv_heads * cfg.head_dim;
        let d_conv = cfg.shortconv_l_cache - 1;

        let mut layer_states = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            if cfg.is_shortconv(i) {
                layer_states.push(LayerState::ShortConv {
                    buf: vec![0.0f32; cfg.n_embd * d_conv],
                });
            } else {
                let kv_dim = cfg.n_head_kv[i] * cfg.head_dim;
                layer_states.push(LayerState::KvCache {
                    k: vec![0.0f32; max_seq_len * kv_dim],
                    v: vec![0.0f32; max_seq_len * kv_dim],
                });
            }
        }

        Self {
            x: vec![0.0f32; cfg.n_embd],
            norm_buf: vec![0.0f32; cfg.n_embd],
            op_out: vec![0.0f32; cfg.n_embd],
            conv_bcx: vec![0.0f32; 3 * cfg.n_embd],
            conv_out: vec![0.0f32; cfg.n_embd],
            conv_gated: vec![0.0f32; cfg.n_embd],
            q: vec![0.0f32; q_dim],
            k: vec![0.0f32; max_kv_dim],
            v: vec![0.0f32; max_kv_dim],
            attn_out: vec![0.0f32; q_dim],
            attn_gate_logits: vec![0.0f32; cfg.n_head],
            attn_gate_probs: vec![0.0f32; cfg.n_head],
            ffn_gate: vec![0.0f32; cfg.n_ff],
            ffn_up: vec![0.0f32; cfg.n_ff],
            ffn_hidden: vec![0.0f32; cfg.n_ff],
            logits: vec![0.0f32; cfg.n_vocab],
            layer_states,
        }
    }
}

/// Helper that looks up the canonical `&'a str` tensor name stored inside `GgufFile`
/// so `MatrixView<'a>` can borrow it with lifetime `'a`.
fn matrix_by_owned_name<'a>(gguf: &'a GgufFile, name: &str) -> Result<MatrixView<'a>, String> {
    let info = gguf.tensor_info(name)?;
    MatrixView::from_gguf(gguf, &info.name)
}
