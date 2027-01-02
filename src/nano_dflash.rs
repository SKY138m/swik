//! DFlash-2 drafter for Mistral 5 Nano.
//!
//! It proposes up to 15 tokens in one pass over `[anchor, 15 masks]` and picks a
//! single line of them with the Markov selector in host RAM.  `dflash.rs` holds
//! the drafter of Glimmer, whose kernels and draft tree fit that model only.

use std::path::Path;

use crate::gguf::{GgmlType, GgufFile, MetadataValue};
use crate::glimmer_gpu::GpuQuantMatrix;
use crate::gpu::{self, DeviceBuf, DflashPos, GpuGraphExec, GpuStream};
use crate::nano::quant;
use crate::nano_full::NanoFullModel;
use crate::nano_gpu::nano_embedding_row;

/// Embedding rows of `tokens` from the target model.
fn lookup_embeddings(target: &NanoFullModel, tokens: &[usize], out: &mut Vec<f32>) -> Result<(), String> {
    out.clear();
    out.reserve(tokens.len() * target.cfg.n_embd);
    for &token in tokens {
        let token = u32::try_from(token).map_err(|_| format!("token id {token} overflows u32"))?;
        out.extend_from_slice(&nano_embedding_row(&target.cpu.gguf, target.cfg.n_embd, token)?);
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct DFlashConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub swa_window: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub rope_pattern: Vec<bool>,
    pub window_pattern: Vec<bool>,
    /// Causal drafts (tlwu): a block row only sees what is at or before it.
    /// The TensorFold draft is non-causal.
    pub causal: bool,
    pub mask_id: usize,
    pub target_layers: Vec<usize>,
}

impl DFlashConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let get_u = |k: &str| -> Result<usize, String> { gguf.get_usize(k) };
        let n_layer = get_u("dflash.block_count")?;
        let n_embd = get_u("dflash.embedding_length")?;
        let conv_kernel = get_u("dflash.conv_kernel_size").unwrap_or(2);
        let conv_group = get_u("dflash.conv_group_size").unwrap_or(16);
        if conv_kernel == 0 || conv_group == 0 || n_embd % conv_group != 0 {
            return Err(format!(
                "bad DFlash conv shape: embedding_length={n_embd}, kernel={conv_kernel}, group={conv_group}"
            ));
        }
        let bool_pattern = |key: &str| -> Result<Option<Vec<bool>>, String> {
            match gguf.metadata.get(key) {
                None => Ok(None),
                Some(MetadataValue::Array(arr)) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        out.push(
                            item.as_bool()
                                .ok_or_else(|| format!("{key}: non-boolean element"))?,
                        );
                    }
                    if out.len() != n_layer {
                        return Err(format!(
                            "{key}: expected {n_layer} entries, got {}",
                            out.len()
                        ));
                    }
                    Ok(Some(out))
                }
                Some(_) => Err(format!("{key}: expected a boolean array")),
            }
        };
        let rope_pattern = bool_pattern("dflash.attention.rope_pattern")?
            .unwrap_or_else(|| vec![true; n_layer]);
        let window_pattern = bool_pattern("dflash.attention.sliding_window_pattern")?
            .unwrap_or_else(|| vec![true; n_layer]);
        let target_layers = match gguf.metadata.get("dflash.target_layers") {
            Some(MetadataValue::Array(arr)) => arr
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| "bad target_layers elem".to_string()))
                .collect::<Result<Vec<_>, _>>()?,
            _ => vec![2, 14, 26, 38, 50],
        };
        Ok(Self {
            n_layer,
            n_embd,
            n_ff: get_u("dflash.feed_forward_length")?,
            n_head: get_u("dflash.attention.head_count")?,
            n_head_kv: get_u("dflash.attention.head_count_kv")?,
            head_dim: get_u("dflash.attention.key_length").unwrap_or(128),
            block_size: get_u("dflash.block_size").unwrap_or(16),
            swa_window: get_u("dflash.attention.sliding_window").unwrap_or(2048),
            rope_freq_base: gguf.get_f32("dflash.rope.freq_base").unwrap_or(500_000.0),
            rms_eps: gguf
                .get_f32("dflash.attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5),
            selector_rank: get_u("dflash.selector_rank").unwrap_or(256),
            selector_top_k: get_u("dflash.selector_top_k").unwrap_or(16),
            conv_kernel,
            conv_group,
            rope_pattern,
            window_pattern,
            causal: matches!(
                gguf.metadata.get("dflash.attention.causal"),
                Some(v) if v.as_bool() == Some(true)
            ),
            mask_id: gguf
                .get_usize("dflash.mask_token_id")
                .unwrap_or(if n_embd == 3072 { 999 } else { 201_818 }),
            target_layers,
        })
    }

    /// Width of the conv projection (`[2, kernel, H / group]` per row).
    pub fn conv_delta_dim(&self) -> usize {
        2 * self.conv_kernel * (self.n_embd / self.conv_group)
    }

    fn uses_rope(&self, layer: usize) -> bool {
        self.rope_pattern.get(layer).copied().unwrap_or(true)
    }

    fn layer_window(&self, layer: usize) -> usize {
        if self.window_pattern.get(layer).copied().unwrap_or(true) {
            self.swa_window
        } else {
            0
        }
    }

    /// K/V slots of one layer's cache and the mask that maps a position to its
    /// slot.  A causal windowed layer keeps a ring, so its size does not grow
    /// with the context; the ring has room for the window, the block and one
    /// ingest chunk.  Every other layer keeps one slot per position.
    fn cache_slots(&self, layer: usize, max_seq_len: usize) -> (usize, i32) {
        let window = self.layer_window(layer);
        if self.causal && window > 0 {
            let slots = (window + 4 * self.block_size).next_power_of_two();
            (slots, slots as i32 - 1)
        } else {
            (max_seq_len + self.block_size, i32::MAX)
        }
    }

    /// Positions a prompt has to feed so that every window of the answer is
    /// complete; `None` when the draft reads the whole context.
    pub fn context_needed(&self) -> Option<usize> {
        let all_windowed = (0..self.n_layer).all(|il| self.layer_window(il) > 0);
        (self.causal && all_windowed).then(|| self.swa_window + self.block_size)
    }
}

pub struct DFlashLayer {
    pub attn_norm: DeviceBuf<f32>,
    pub attn_conv_base: DeviceBuf<f32>,
    pub attn_conv_proj: GpuQuantMatrix,
    pub attn_q: GpuQuantMatrix,
    pub attn_k: GpuQuantMatrix,
    pub attn_v: GpuQuantMatrix,
    pub attn_q_norm: DeviceBuf<f32>,
    pub attn_k_norm: DeviceBuf<f32>,
    pub attn_output: GpuQuantMatrix,
    pub ffn_norm: DeviceBuf<f32>,
    pub ffn_conv_base: DeviceBuf<f32>,
    pub ffn_conv_proj: GpuQuantMatrix,
    pub ffn_gate: GpuQuantMatrix,
    pub ffn_up: GpuQuantMatrix,
    pub ffn_down: GpuQuantMatrix,
}

pub struct DFlashModel {
    pub cfg: DFlashConfig,
    pub fc_weight: GpuQuantMatrix,
    pub enc_output_norm: DeviceBuf<f32>,
    pub output_norm: DeviceBuf<f32>,
    pub layers: Vec<DFlashLayer>,
    /// Precomputed raw BF16->F32 mask embedding (`mask_id = 200018`) from target `token_embd`.
    pub mask_emb_host: Vec<f32>,
    /// GPU F16 `selector_hidden` ([rank, n_embd], 3.4 MB) for 0.02ms gate matmul.
    pub sel_hidden_gpu_f16: DeviceBuf<u16>,
    /// Host-RAM selector tables (`selector_pred`/`selector_succ`: [n_vocab, rank] F16 raw u16).
    pub sel_pred_f16: Vec<u16>,
    pub sel_succ_f16: Vec<u16>,
    pub n_vocab: usize,
}

/// DFlash weights, per-answer KV state, verify-tap buffer and host-tap upload
/// scratch for a Nano target.
pub struct NanoDFlash {
    pub model: DFlashModel,
    pub state: DFlashState,
    /// `[tap_rows, n_taps * n_embd]` F32 target taps for one verify batch.
    pub taps: DeviceBuf<f32>,
    tap_upload: DeviceBuf<f32>,
}

impl NanoDFlash {
    pub fn load(
        path: &Path,
        target: &NanoFullModel,
        max_seq_len: usize,
        tap_rows: usize,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let gguf = GgufFile::open(path)?;
        let model = DFlashModel::load(&gguf, target, stream)?;
        let state = DFlashState::new(&model.cfg, target.cfg.n_vocab, max_seq_len)?;
        let tap_dim = model.cfg.target_layers.len() * target.cfg.n_embd;
        let taps = DeviceBuf::alloc(tap_rows * tap_dim)?;
        let tap_upload = DeviceBuf::alloc(16 * tap_dim)?;
        Ok(Self {
            model,
            state,
            taps,
            tap_upload,
        })
    }

    /// First prompt position whose taps the draft needs, for a prompt of
    /// `prompt_len` tokens.  Chunks that end at or before it can skip the taps.
    pub fn first_needed_pos(&self, prompt_len: usize) -> usize {
        self.model
            .cfg
            .context_needed()
            .map_or(0, |need| prompt_len.saturating_sub(need))
    }

    /// Ingest one prompt chunk's host F16 taps (`[n_taps][n_tokens * n_embd]`)
    /// at target positions `pos0..pos0 + n_tokens`.
    pub fn ingest_host(
        &mut self,
        rows: &[Vec<u16>],
        n_tok: usize,
        pos0: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        self.model.ingest_host_taps(
            rows,
            n_tok,
            pos0,
            &mut self.state,
            &mut self.tap_upload,
            stream,
        )
    }
}

fn upload_f32(gguf: &GgufFile, name: &str, stream: &GpuStream) -> Result<DeviceBuf<f32>, String> {
    let info = gguf.tensor_info(name)?;
    if info.dtype != GgmlType::F32 {
        return Err(format!("expected F32 for {name}, got {:?}", info.dtype));
    }
    let raw = gguf.tensor_bytes(info);
    let mut vals = Vec::with_capacity(raw.len() / 4);
    for c in raw.chunks_exact(4) {
        vals.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    DeviceBuf::from_slice(&vals, Some(stream))
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// Read a 2-D tensor and convert every row to F16, whatever the stored
/// quantization is (BF16 on Glimmer, Q8_0 on Nano DFlash-2).
fn read_matrix_as_f16(gguf: &GgufFile, name: &str) -> Result<Vec<u16>, String> {
    let info = gguf.tensor_info(name)?;
    if info.dims.is_empty() || info.dims[0] == 0 {
        return Err(format!("{name}: empty matrix shape {:?}", info.dims));
    }
    let row_len = info.dims[0];
    let n_rows = info.dims[1..].iter().product::<usize>();
    let row_bytes = quant::row_bytes(info.dtype, row_len)?;
    let raw = gguf.tensor_bytes(info);
    if raw.len() < n_rows * row_bytes {
        return Err(format!(
            "{name}: tensor has {} bytes, expected at least {}",
            raw.len(),
            n_rows * row_bytes
        ));
    }
    let mut out = Vec::with_capacity(n_rows * row_len);
    let mut row = vec![0.0f32; row_len];
    for r in 0..n_rows {
        let bytes = &raw[r * row_bytes..(r + 1) * row_bytes];
        quant::dequantize_row(info.dtype, bytes, &mut row)
            .map_err(|e| format!("{name}: {e}"))?;
        out.extend(row.iter().map(|&v| half::f16::from_f32(v).to_bits()));
    }
    Ok(out)
}

impl DFlashModel {
    pub fn load(
        gguf: &GgufFile,
        target: &NanoFullModel,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let cfg = DFlashConfig::from_gguf(gguf)?;
        if target.cfg.n_embd != cfg.n_embd {
            return Err(format!(
                "DFlash embedding {} does not match target embedding {}",
                cfg.n_embd,
                target.cfg.n_embd
            ));
        }
        // The extra IQ-repack budget belongs to the target model. The draft keeps
        // its existing lossless RP2_IQ1 layout so its VRAM stays predictable.
        let mut no_extra_budget = 0usize;
        let fc_weight = GpuQuantMatrix::upload_with_layout(gguf, "fc.weight", true, false, &mut no_extra_budget, stream)?;
        let enc_output_norm = upload_f32(gguf, "enc.output_norm.weight", stream)?;
        let output_norm = upload_f32(gguf, "output_norm.weight", stream)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("blk.{il}");
            layers.push(DFlashLayer {
                attn_norm: upload_f32(gguf, &format!("{p}.attn_norm.weight"), stream)?,
                attn_conv_base: upload_f32(gguf, &format!("{p}.attn_conv_base"), stream)?,
                attn_conv_proj: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_conv_proj.weight"), true, false, &mut no_extra_budget, stream)?,
                attn_q: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_q.weight"), true, false, &mut no_extra_budget, stream)?,
                attn_k: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_k.weight"), true, false, &mut no_extra_budget, stream)?,
                attn_v: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_v.weight"), true, false, &mut no_extra_budget, stream)?,
                attn_q_norm: upload_f32(gguf, &format!("{p}.attn_q_norm.weight"), stream)?,
                attn_k_norm: upload_f32(gguf, &format!("{p}.attn_k_norm.weight"), stream)?,
                attn_output: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_output.weight"), true, false, &mut no_extra_budget, stream)?,
                ffn_norm: upload_f32(gguf, &format!("{p}.ffn_norm.weight"), stream)?,
                ffn_conv_base: upload_f32(gguf, &format!("{p}.ffn_conv_base"), stream)?,
                ffn_conv_proj: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_conv_proj.weight"), true, false, &mut no_extra_budget, stream)?,
                ffn_gate: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_gate.weight"), true, false, &mut no_extra_budget, stream)?,
                ffn_up: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_up.weight"), true, false, &mut no_extra_budget, stream)?,
                ffn_down: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_down.weight"), true, false, &mut no_extra_budget, stream)?,
            });
        }

        let mut mask_emb_host = Vec::with_capacity(cfg.n_embd);
        lookup_embeddings(target, &[cfg.mask_id], &mut mask_emb_host)?;

        let sel_hidden_f16 = read_matrix_as_f16(gguf, "selector_hidden.weight")?;
        if sel_hidden_f16.len() != cfg.selector_rank * cfg.n_embd {
            return Err(format!(
                "selector_hidden: expected {} values, got {}",
                cfg.selector_rank * cfg.n_embd,
                sel_hidden_f16.len()
            ));
        }
        let sel_hidden_gpu_f16 = DeviceBuf::from_slice(&sel_hidden_f16, Some(stream))?;
        let sel_pred_f16 = read_matrix_as_f16(gguf, "selector_predecessor.weight")?;
        let sel_succ_f16 = read_matrix_as_f16(gguf, "selector_successor.weight")?;
        let n_vocab = target.cfg.n_vocab;
        let table_len = n_vocab * cfg.selector_rank;
        if sel_pred_f16.len() != table_len || sel_succ_f16.len() != table_len {
            return Err(format!(
                "selector tables: expected {table_len} values each, got pred {} succ {}",
                sel_pred_f16.len(),
                sel_succ_f16.len()
            ));
        }

        stream.sync()?;
        Ok(Self {
            cfg,
            fc_weight,
            enc_output_norm,
            output_norm,
            layers,
            mask_emb_host,
            sel_hidden_gpu_f16,
            sel_pred_f16,
            sel_succ_f16,
            n_vocab,
        })
    }

    /// Project captured target taps `[n_tok, 5 * n_embd]` and write their K/V into DFlash KV cache
    /// at positions `[pos0 .. pos0 + n_tok)`.
    pub fn ingest_taps(
        &self,
        taps: &DeviceBuf<f32>,
        n_tok: usize,
        pos0: usize,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if n_tok == 0 {
            return Ok(());
        }
        let s = Some(stream);
        let h = self.cfg.n_embd;
        let tap_dim = self.cfg.target_layers.len() * h;
        let n_kv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let kv_dim = n_kv * hd;
        let eps = self.cfg.rms_eps;

        // Chunk in slices of 16 so WMMA16 handles both prefill and decode taps directly.
        let chunk = 16usize.min(n_tok);
        let mut done = 0;
        while done < n_tok {
            let m = (n_tok - done).min(chunk);
            if done == 0 && m == n_tok {
                gpu::f32_to_f16(taps, &mut state.x_f16_taps, m * tap_dim, s)?;
            } else {
                gpu::copy_f32(taps, &mut state.taps_chunk, done * tap_dim, m * tap_dim, s)?;
                gpu::f32_to_f16(&state.taps_chunk, &mut state.x_f16_taps, m * tap_dim, s)?;
            }
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_taps,
                &self.fc_weight.data,
                &mut state.df_ctx,
                Some(&mut state.splitk_buf),
                self.fc_weight.exec_type,
                m,
                h,
                tap_dim,
                s,
            )?;
            gpu::rms_norm_f32_inplace(&mut state.df_ctx, &self.enc_output_norm, m, h, eps, s)?;
            gpu::f32_to_f16(&state.df_ctx, &mut state.x_f16_buf, m * h, s)?;

            for il in 0..self.cfg.n_layer {
                let layer = &self.layers[il];
                gpu::matmul_quant_wmma16_f16(
                    &state.x_f16_buf,
                    &layer.attn_k.data,
                    &mut state.k,
                    Some(&mut state.splitk_buf),
                    layer.attn_k.exec_type,
                    m,
                    kv_dim,
                    h,
                    s,
                )?;
                gpu::matmul_quant_wmma16_f16(
                    &state.x_f16_buf,
                    &layer.attn_v.data,
                    &mut state.v,
                    Some(&mut state.splitk_buf),
                    layer.attn_v.exec_type,
                    m,
                    kv_dim,
                    h,
                    s,
                )?;
                gpu::rms_norm_f32_inplace(&mut state.k, &layer.attn_k_norm, m * n_kv, hd, eps, s)?;
                if self.cfg.uses_rope(il) {
                    gpu::rope_neox_f32(
                        &mut state.k,
                        None,
                        m,
                        n_kv,
                        hd,
                        hd,
                        pos0 + done,
                        self.cfg.rope_freq_base,
                        s,
                    )?;
                }
                gpu::dflash_ring_write_f32(
                    &state.k,
                    &state.v,
                    &mut state.k_caches[il],
                    &mut state.v_caches[il],
                    DflashPos::Host(pos0 + done),
                    m,
                    kv_dim,
                    state.ring_masks[il],
                    s,
                )?;
            }
            done += m;
        }
        Ok(())
    }

    /// Ingest taps captured on the host as F16 rows (`[n_taps][n_tok * n_embd]`).
    /// The caller supplies a device scratch buffer of at least
    /// `16 * n_taps * n_embd` F32 elements.
    pub fn ingest_host_taps(
        &self,
        rows: &[Vec<u16>],
        n_tok: usize,
        pos0: usize,
        state: &mut DFlashState,
        upload: &mut DeviceBuf<f32>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let h = self.cfg.n_embd;
        let n_taps = self.cfg.target_layers.len();
        let tap_dim = n_taps * h;
        if rows.len() != n_taps {
            return Err(format!(
                "ingest_host_taps: expected {n_taps} tap rows, got {}",
                rows.len()
            ));
        }
        for (i, row) in rows.iter().enumerate() {
            if row.len() < n_tok * h {
                return Err(format!(
                    "ingest_host_taps: tap {i} has {} values, need {}",
                    row.len(),
                    n_tok * h
                ));
            }
        }
        if upload.len() < 16 * tap_dim {
            return Err(format!(
                "ingest_host_taps: upload buffer has {} values, need {}",
                upload.len(),
                16 * tap_dim
            ));
        }
        let batch = 16usize;
        let mut host = Vec::with_capacity(batch * tap_dim);
        let mut start = 0usize;
        while start < n_tok {
            let m = (n_tok - start).min(batch);
            host.clear();
            for r in start..start + m {
                for row in rows {
                    let slice = &row[r * h..(r + 1) * h];
                    host.extend(slice.iter().map(|&bits| f16_to_f32(bits)));
                }
            }
            gpu::copy_prefix_h2d(upload, &host, Some(stream))?;
            self.ingest_taps(upload, m, pos0 + start, state, stream)?;
            start += m;
        }
        Ok(())
    }

    /// Propose up to `k_draft` (<= 15) candidate tokens after `anchor_id` at position `df_pos`.
    fn run_propose_gpu(
        &self,
        anchor_id: usize,
        df_pos: usize,
        k_draft: usize,
        target: &NanoFullModel,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<(usize, Vec<i32>, Vec<f32>, Vec<f32>), String> {
        let m = self.cfg.block_size; // 16
        let h = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff;
        let n_head = self.cfg.n_head;
        let n_kv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let q_dim = n_head * hd;
        let kv_dim = n_kv * hd;
        let eps = self.cfg.rms_eps;
        let ck = self.cfg.conv_kernel;
        let cg = self.cfg.conv_group;
        let delta_dim = self.cfg.conv_delta_dim();
        let top_k = self.cfg.selector_top_k;
        let s = Some(stream);
        let out_w = &target.gpu.output;

        // 1. Build [anchor_emb, mask_emb x 15] on host and upload H2D
        state.host_x_tmp.clear();
        lookup_embeddings(target, &[anchor_id], &mut state.host_x_tmp)?;
        for _ in 1..m {
            state.host_x_tmp.extend_from_slice(&self.mask_emb_host);
        }
        gpu::copy_prefix_h2d(&mut state.df_x, &state.host_x_tmp, s)?;

        let n_rows = k_draft.min(m - 1).max(1);
        let full_rows = m - 1;
        let key = (
            self as *const Self as usize,
            out_w.data.as_ptr() as usize,
        );
        if out_w.is_tile16 {
            if state.propose_graph.is_none() || state.propose_graph_key != key {
                stream.sync()?;
                stream.begin_capture()?;

                gpu::rms_norm_f32(&state.df_x, &self.layers[0].attn_norm, &mut state.df_norm, m, h, eps, s)?;
                for il in 0..self.cfg.n_layer {
                    let layer = &self.layers[il];

                    gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, m * h, s)?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_buf, &layer.attn_conv_proj.data, &mut state.df_delta,
                        Some(&mut state.splitk_buf), layer.attn_conv_proj.exec_type, m, delta_dim, h, s,
                    )?;
                    gpu::dflash_conv_f32(&state.df_norm, &state.df_delta, &layer.attn_conv_base, &mut state.df_prep, m, h, 0, ck, cg, s)?;

                    gpu::f32_to_f16(&state.df_prep, &mut state.x_f16_buf, m * h, s)?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_buf, &layer.attn_q.data, &mut state.q,
                        Some(&mut state.splitk_buf), layer.attn_q.exec_type, m, q_dim, h, s,
                    )?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_buf, &layer.attn_k.data, &mut state.k,
                        Some(&mut state.splitk_buf), layer.attn_k.exec_type, m, kv_dim, h, s,
                    )?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_buf, &layer.attn_v.data, &mut state.v,
                        Some(&mut state.splitk_buf), layer.attn_v.exec_type, m, kv_dim, h, s,
                    )?;

                    gpu::rms_norm_f32_inplace(&mut state.q, &layer.attn_q_norm, m * n_head, hd, eps, s)?;
                    gpu::rms_norm_f32_inplace(&mut state.k, &layer.attn_k_norm, m * n_kv, hd, eps, s)?;
                    if self.cfg.uses_rope(il) {
                        gpu::rope_neox_dev_f32(&mut state.q, None, m, n_head, hd, hd, &state.propose_pos, self.cfg.rope_freq_base, s)?;
                        gpu::rope_neox_dev_f32(&mut state.k, None, m, n_kv, hd, hd, &state.propose_pos, self.cfg.rope_freq_base, s)?;
                    }
                    gpu::dflash_ring_write_f32(
                        &state.k, &state.v, &mut state.k_caches[il], &mut state.v_caches[il],
                        DflashPos::Device(&state.propose_pos), m, kv_dim, state.ring_masks[il], s,
                    )?;

                    if self.cfg.causal {
                        gpu::attention_dflash_causal_f32(
                            &state.q, &state.k_caches[il], &state.v_caches[il], &mut state.attn_out,
                            DflashPos::Device(&state.propose_pos), m, n_head, n_kv, hd,
                            self.cfg.layer_window(il), state.ring_masks[il], s,
                        )?;
                    } else {
                        gpu::attention_dflash_dev_f32(
                            &state.q, &state.k_caches[il], &state.v_caches[il], &mut state.attn_out,
                            &state.propose_pos, m, n_head, n_kv, hd, self.cfg.layer_window(il), s,
                        )?;
                    }

                    gpu::f32_to_f16(&state.attn_out, &mut state.x_f16_buf, m * q_dim, s)?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_buf, &layer.attn_output.data, &mut state.branch,
                        Some(&mut state.splitk_buf), layer.attn_output.exec_type, m, h, q_dim, s,
                    )?;
                    gpu::dflash_conv_add_rms_norm_f32(
                        &mut state.df_x, &state.branch, &state.df_delta, &layer.attn_conv_base,
                        &layer.ffn_norm, &mut state.df_norm, m, h, 1, eps, 0, ck, cg, s,
                    )?;

                    gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, m * h, s)?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_buf, &layer.ffn_conv_proj.data, &mut state.df_delta,
                        Some(&mut state.splitk_buf), layer.ffn_conv_proj.exec_type, m, delta_dim, h, s,
                    )?;
                    gpu::dflash_conv_f32(&state.df_norm, &state.df_delta, &layer.ffn_conv_base, &mut state.df_prep, m, h, 0, ck, cg, s)?;

                    gpu::f32_to_f16(&state.df_prep, &mut state.x_f16_buf, m * h, s)?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_buf, &layer.ffn_gate.data, &mut state.ffn_gate,
                        None, layer.ffn_gate.exec_type, m, n_ff, h, s,
                    )?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_buf, &layer.ffn_up.data, &mut state.ffn_up,
                        None, layer.ffn_up.exec_type, m, n_ff, h, s,
                    )?;
                    gpu::swiglu_to_f16(&state.ffn_gate, &state.ffn_up, &mut state.x_f16_ffn, m * n_ff, s)?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_ffn, &layer.ffn_down.data, &mut state.branch,
                        Some(&mut state.splitk_buf), layer.ffn_down.exec_type, m, h, n_ff, s,
                    )?;

                    let last = il + 1 == self.cfg.n_layer;
                    let next_w = if last { &self.output_norm } else { &self.layers[il + 1].attn_norm };
                    let norm_start = if last { 1 } else { 0 };
                    gpu::dflash_conv_add_rms_norm_f32(
                        &mut state.df_x, &state.branch, &state.df_delta, &layer.ffn_conv_base,
                        next_w, &mut state.df_norm, m, h, 1, eps, norm_start, ck, cg, s,
                    )?;
                }

                gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, full_rows * h, s)?;
                gpu::matmul_wmma_f16_f32(
                    &state.x_f16_buf,
                    &self.sel_hidden_gpu_f16,
                    &mut state.sel_gates,
                    full_rows,
                    self.cfg.selector_rank,
                    h,
                    s,
                )?;
                gpu::matmul_quant_wmma16_f16(
                    &state.x_f16_buf,
                    &out_w.data,
                    &mut state.logits,
                    None,
                    out_w.exec_type,
                    full_rows,
                    self.n_vocab,
                    h,
                    s,
                )?;
                gpu::topk_logits_f32(
                    &state.logits,
                    &mut state.cand_ids,
                    &mut state.cand_scores,
                    full_rows,
                    self.n_vocab,
                    top_k,
                    1.0,
                    0.0,
                    s,
                )?;

                state.propose_graph = Some(stream.end_capture_instantiate()?);
                state.propose_graph_key = key;
            }

            let pos_i32 = [df_pos as i32];
            gpu::copy_prefix_h2d(&mut state.propose_pos, &pos_i32, s)?;
            state.propose_graph.as_ref().unwrap().launch(stream)?;
        } else {
        gpu::rms_norm_f32(&state.df_x, &self.layers[0].attn_norm, &mut state.df_norm, m, h, eps, s)?;

        // 2. 5 bidirectional DFlash-2 layers (FP16 WMMA16 over Tile16)
        for il in 0..self.cfg.n_layer {
            let layer = &self.layers[il];

            // Pre-attention dynamic grouped conv (side = 0)
            gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, m * h, s)?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf, &layer.attn_conv_proj.data, &mut state.df_delta,
                Some(&mut state.splitk_buf), layer.attn_conv_proj.exec_type, m, delta_dim, h, s,
            )?;
            gpu::dflash_conv_f32(&state.df_norm, &state.df_delta, &layer.attn_conv_base, &mut state.df_prep, m, h, 0, ck, cg, s)?;

            // Q, K, V projections
            gpu::f32_to_f16(&state.df_prep, &mut state.x_f16_buf, m * h, s)?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf, &layer.attn_q.data, &mut state.q,
                Some(&mut state.splitk_buf), layer.attn_q.exec_type, m, q_dim, h, s,
            )?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf, &layer.attn_k.data, &mut state.k,
                Some(&mut state.splitk_buf), layer.attn_k.exec_type, m, kv_dim, h, s,
            )?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf, &layer.attn_v.data, &mut state.v,
                Some(&mut state.splitk_buf), layer.attn_v.exec_type, m, kv_dim, h, s,
            )?;

            // QK-Norm + NeoX RoPE + write to DFlash KV cache at [df_pos .. df_pos + 16)
            gpu::rms_norm_f32_inplace(&mut state.q, &layer.attn_q_norm, m * n_head, hd, eps, s)?;
            gpu::rms_norm_f32_inplace(&mut state.k, &layer.attn_k_norm, m * n_kv, hd, eps, s)?;
            if self.cfg.uses_rope(il) {
                gpu::rope_neox_f32(&mut state.q, None, m, n_head, hd, hd, df_pos, self.cfg.rope_freq_base, s)?;
                gpu::rope_neox_f32(&mut state.k, None, m, n_kv, hd, hd, df_pos, self.cfg.rope_freq_base, s)?;
            }
            gpu::dflash_ring_write_f32(
                &state.k, &state.v, &mut state.k_caches[il], &mut state.v_caches[il],
                DflashPos::Host(df_pos), m, kv_dim, state.ring_masks[il], s,
            )?;

            // GQA attention over the context and the block (causal or not)
            if self.cfg.causal {
                gpu::attention_dflash_causal_f32(
                    &state.q, &state.k_caches[il], &state.v_caches[il], &mut state.attn_out,
                    DflashPos::Host(df_pos), m, n_head, n_kv, hd,
                    self.cfg.layer_window(il), state.ring_masks[il], s,
                )?;
            } else {
                gpu::attention_dflash_f32(
                    &state.q, &state.k_caches[il], &state.v_caches[il], &mut state.attn_out,
                    df_pos + m, m, n_head, n_kv, hd, self.cfg.layer_window(il), s,
                )?;
            }

            // Output projection + post-attn conv (side = 1) + residual add + FFN RMSNorm
            gpu::f32_to_f16(&state.attn_out, &mut state.x_f16_buf, m * q_dim, s)?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf, &layer.attn_output.data, &mut state.branch,
                Some(&mut state.splitk_buf), layer.attn_output.exec_type, m, h, q_dim, s,
            )?;
            gpu::dflash_conv_add_rms_norm_f32(
                &mut state.df_x, &state.branch, &state.df_delta, &layer.attn_conv_base,
                &layer.ffn_norm, &mut state.df_norm, m, h, 1, eps, 0, ck, cg, s,
            )?;

            // FFN pre-conv (side = 0) + SwiGLU FFN
            gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, m * h, s)?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf, &layer.ffn_conv_proj.data, &mut state.df_delta,
                Some(&mut state.splitk_buf), layer.ffn_conv_proj.exec_type, m, delta_dim, h, s,
            )?;
            gpu::dflash_conv_f32(&state.df_norm, &state.df_delta, &layer.ffn_conv_base, &mut state.df_prep, m, h, 0, ck, cg, s)?;

            gpu::f32_to_f16(&state.df_prep, &mut state.x_f16_buf, m * h, s)?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf, &layer.ffn_gate.data, &mut state.ffn_gate,
                None, layer.ffn_gate.exec_type, m, n_ff, h, s,
            )?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf, &layer.ffn_up.data, &mut state.ffn_up,
                None, layer.ffn_up.exec_type, m, n_ff, h, s,
            )?;
            gpu::swiglu_to_f16(&state.ffn_gate, &state.ffn_up, &mut state.x_f16_ffn, m * n_ff, s)?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_ffn, &layer.ffn_down.data, &mut state.branch,
                Some(&mut state.splitk_buf), layer.ffn_down.exec_type, m, h, n_ff, s,
            )?;

            // Post-FFN conv (side = 1) + residual add + next attn_norm (or output_norm rows 1..15)
            let last = il + 1 == self.cfg.n_layer;
            let next_w = if last { &self.output_norm } else { &self.layers[il + 1].attn_norm };
            let norm_start = if last { 1 } else { 0 };
            gpu::dflash_conv_add_rms_norm_f32(
                &mut state.df_x, &state.branch, &state.df_delta, &layer.ffn_conv_base,
                next_w, &mut state.df_norm, m, h, 1, eps, norm_start, ck, cg, s,
            )?;
        }

        // 3. Score 15 rows (or k_draft rows) against target LM head -> Top-K candidates per row
        let n_rows = k_draft.min(m - 1).max(1);
        if out_w.is_tile16 {
            gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, n_rows * h, s)?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf,
                &out_w.data,
                &mut state.logits,
                None,
                out_w.exec_type,
                n_rows,
                self.n_vocab,
                h,
                s,
            )?;
        } else {
            gpu::quantize_q8_1_f32(&state.df_norm, &mut state.q8_1_buf, n_rows * h, s)?;
            gpu::matmul_quant_q8_1_batch_f32(
                &state.q8_1_buf,
                &out_w.data,
                &mut state.logits,
                out_w.exec_type,
                n_rows,
                self.n_vocab,
                h,
                s,
            )?;
        }
        gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, n_rows * h, s)?;
        gpu::matmul_wmma_f16_f32(
            &state.x_f16_buf,
            &self.sel_hidden_gpu_f16,
            &mut state.sel_gates,
            n_rows,
            self.cfg.selector_rank,
            h,
            s,
        )?;
        gpu::topk_logits_f32(
            &state.logits,
            &mut state.cand_ids,
            &mut state.cand_scores,
            n_rows,
            self.n_vocab,
            top_k,
            1.0,
            0.0,
            s,
        )?;
        }

        // 4. Host-RAM Markov chain selector (rank 256, top-16; gate already computed on GPU!)
        let cand_ids = state.cand_ids.to_vec(s)?;
        let cand_scores = state.cand_scores.to_vec(s)?;
        let gates_host = state.sel_gates.to_vec(s)?;
        Ok((n_rows, cand_ids, cand_scores, gates_host))
    }

    /// Propose up to `k_draft` tokens after `anchor_id`, with the selector-score
    /// margin (best minus second best) of every proposed position.  `WidthPolicy`
    /// uses these margins the same way it uses MTP draft logit margins.
    pub fn propose_with_margins(
        &self,
        anchor_id: usize,
        df_pos: usize,
        k_draft: usize,
        target: &NanoFullModel,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (n_rows, cand_ids, cand_scores, gates_host) =
            self.run_propose_gpu(anchor_id, df_pos, k_draft, target, state, stream)?;

        let rank = self.cfg.selector_rank;
        let top_k = self.cfg.selector_top_k;
        let mut pred_id = anchor_id.min(self.n_vocab - 1);
        let mut chosen = Vec::with_capacity(n_rows);
        let mut margins = Vec::with_capacity(n_rows);
        let mut weighted_pred = vec![0.0f32; rank];

        for r in 0..n_rows {
            let gate = &gates_host[r * rank..(r + 1) * rank];
            let pred_row = &self.sel_pred_f16[pred_id * rank..(pred_id + 1) * rank];
            for k in 0..rank {
                weighted_pred[k] = f16_to_f32(pred_row[k]) * gate[k];
            }
            let mut best_id = pred_id;
            let mut best_sc = f32::NEG_INFINITY;
            let mut second_sc = f32::NEG_INFINITY;
            for c in 0..top_k {
                let cid = cand_ids[r * top_k + c] as usize;
                let base_sc = cand_scores[r * top_k + c];
                if cid >= self.n_vocab || !base_sc.is_finite() {
                    continue;
                }
                let succ_row = &self.sel_succ_f16[cid * rank..(cid + 1) * rank];
                let mut bonus = 0.0f32;
                for k in 0..rank {
                    bonus += weighted_pred[k] * f16_to_f32(succ_row[k]);
                }
                let tot = base_sc + bonus;
                if tot > best_sc {
                    second_sc = best_sc;
                    best_sc = tot;
                    best_id = cid;
                } else if tot > second_sc {
                    second_sc = tot;
                }
            }
            if !best_sc.is_finite() {
                return Err(format!(
                    "DFlash selector found no finite candidate at row {r} (pos {df_pos})"
                ));
            }
            chosen.push(best_id);
            margins.push(if second_sc == f32::NEG_INFINITY {
                f32::MAX
            } else {
                best_sc - second_sc
            });
            pred_id = best_id;
        }
        Ok((chosen, margins))
    }
}

pub struct DFlashState {
    pub max_ingest_batch: usize,
    pub host_x_tmp: Vec<f32>,
    pub taps_chunk: DeviceBuf<f32>,
    pub q8_1_taps: DeviceBuf<u8>,
    pub df_ctx: DeviceBuf<f32>,
    pub df_x: DeviceBuf<f32>,
    pub df_norm: DeviceBuf<f32>,
    pub df_delta: DeviceBuf<f32>,
    pub df_prep: DeviceBuf<f32>,
    pub branch: DeviceBuf<f32>,
    pub q: DeviceBuf<f32>,
    pub k: DeviceBuf<f32>,
    pub v: DeviceBuf<f32>,
    pub attn_out: DeviceBuf<f32>,
    pub ffn_gate: DeviceBuf<f32>,
    pub ffn_up: DeviceBuf<f32>,
    pub ffn_hidden: DeviceBuf<f32>,
    pub q8_1_buf: DeviceBuf<u8>,
    pub q8_1_ffn: DeviceBuf<u8>,
    pub x_f16_taps: DeviceBuf<u16>,
    pub x_f16_buf: DeviceBuf<u16>,
    pub x_f16_ffn: DeviceBuf<u16>,
    pub splitk_buf: DeviceBuf<f32>,
    pub logits: DeviceBuf<f32>,
    pub cand_ids: DeviceBuf<i32>,
    pub cand_scores: DeviceBuf<f32>,
    pub sel_gates: DeviceBuf<f32>,
    pub propose_pos: DeviceBuf<i32>,
    pub propose_graph: Option<GpuGraphExec>,
    pub propose_graph_key: (usize, usize),
    pub k_caches: Vec<DeviceBuf<f32>>,
    pub v_caches: Vec<DeviceBuf<f32>>,
    /// Position-to-slot mask of each layer's cache.
    pub ring_masks: Vec<i32>,
}

impl DFlashState {
    pub fn new(cfg: &DFlashConfig, n_vocab: usize, max_seq_len: usize) -> Result<Self, String> {
        let m = cfg.block_size; // 16
        let h = cfg.n_embd;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let max_ingest_batch = 64usize;
        let tap_dim = cfg.target_layers.len() * h;
        let delta_dim = cfg.conv_delta_dim();

        let mut k_caches = Vec::with_capacity(cfg.n_layer);
        let mut v_caches = Vec::with_capacity(cfg.n_layer);
        let mut ring_masks = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let (slots, mask) = cfg.cache_slots(il, max_seq_len);
            k_caches.push(DeviceBuf::alloc(slots * kv_dim)?);
            v_caches.push(DeviceBuf::alloc(slots * kv_dim)?);
            ring_masks.push(mask);
        }

        let max_q8_elems = (max_ingest_batch * h).max(m * h).max(m * q_dim);
        Ok(Self {
            max_ingest_batch,
            host_x_tmp: Vec::with_capacity(m * h),
            taps_chunk: DeviceBuf::alloc(max_ingest_batch * tap_dim)?,
            q8_1_taps: DeviceBuf::alloc((max_ingest_batch * tap_dim / 32) * 40)?,
            df_ctx: DeviceBuf::alloc(max_ingest_batch * h)?,
            df_x: DeviceBuf::alloc(m * h)?,
            df_norm: DeviceBuf::alloc(m * h)?,
            df_delta: DeviceBuf::alloc(m * delta_dim)?,
            df_prep: DeviceBuf::alloc(m * h)?,
            branch: DeviceBuf::alloc(m * h)?,
            q: DeviceBuf::alloc(m * q_dim)?,
            k: DeviceBuf::alloc(max_ingest_batch.max(m) * kv_dim)?,
            v: DeviceBuf::alloc(max_ingest_batch.max(m) * kv_dim)?,
            attn_out: DeviceBuf::alloc(m * q_dim)?,
            ffn_gate: DeviceBuf::alloc(m * cfg.n_ff)?,
            ffn_up: DeviceBuf::alloc(m * cfg.n_ff)?,
            ffn_hidden: DeviceBuf::alloc(m * cfg.n_ff)?,
            q8_1_buf: DeviceBuf::alloc((max_q8_elems / 32) * 40)?,
            q8_1_ffn: DeviceBuf::alloc((m * cfg.n_ff / 32) * 40)?,
            x_f16_taps: DeviceBuf::alloc(m.max(16) * tap_dim)?,
            x_f16_buf: DeviceBuf::alloc(m * h.max(q_dim))?,
            x_f16_ffn: DeviceBuf::alloc(m * cfg.n_ff)?,
            splitk_buf: DeviceBuf::alloc(8 * m * 8192)?,
            logits: DeviceBuf::alloc((m - 1) * n_vocab)?,
            cand_ids: DeviceBuf::alloc((m - 1) * cfg.selector_top_k)?,
            cand_scores: DeviceBuf::alloc((m - 1) * cfg.selector_top_k)?,
            sel_gates: DeviceBuf::alloc((m - 1) * cfg.selector_rank)?,
            propose_pos: DeviceBuf::alloc(1)?,
            propose_graph: None,
            propose_graph_key: (0, 0),
            k_caches,
            v_caches,
            ring_masks,
        })
    }
}
