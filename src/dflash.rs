//! DFlash-2 speculative drafter + SuffixDrafter for Glimmer 1.5 30B on RDNA4.
//!
//! Architecture:
//!   - 5 bidirectional (non-causal) transformer layers with dynamic grouped
//!     depthwise conv (`kernel=2, group=16`) before & after attention and FFN.
//!   - Ingests 5 target hidden-state taps (`target_layers = [2, 14, 26, 38, 50]`),
//!     projects `[T, 5*6656] -> [T, 6656]` via `fc.weight` + `enc.output_norm`,
//!     and writes their K/V into DFlash's 2048-window KV cache.
//!   - Proposes 15 candidate tokens in 1 parallel `M=16` pass (`[anchor, 15 masks]`),
//!     scores against the target's `output.weight` (`IQ4_XS`), and runs the rank-256
//!     Markov selector (`selector_hidden`, `selector_predecessor`, `selector_successor`)
//!     in host RAM (0 extra VRAM for the 206 MiB selector tables, < 0.2 ms on CPU).
//!   - `SuffixDrafter` provides 0-ms CPU n-gram continuation lookup ahead of DFlash-2.

use std::collections::HashMap;

use crate::gguf::{GgmlType, GgufFile, MetadataValue};
use crate::glimmer_gpu::{GlimmerGpuModel, GpuQuantMatrix};
use crate::gpu::{self, DeviceBuf, GpuGraphExec, GpuStream};
pub use crate::engine::DraftTree;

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
    pub mask_id: usize,
    pub target_layers: Vec<usize>,
}

impl DFlashConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let get_u = |k: &str| -> Result<usize, String> { gguf.get_usize(k) };
        let target_layers = match gguf.metadata.get("dflash.target_layers") {
            Some(MetadataValue::Array(arr)) => arr
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| "bad target_layers elem".to_string()))
                .collect::<Result<Vec<_>, _>>()?,
            _ => vec![2, 14, 26, 38, 50],
        };
        Ok(Self {
            n_layer: get_u("dflash.block_count")?,
            n_embd: get_u("dflash.embedding_length")?,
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
            mask_id: gguf
                .get_usize("dflash.mask_token_id")
                .unwrap_or(201_818),
            target_layers,
        })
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
    /// Host-RAM selector tables (`selector_pred`/`selector_succ`: [n_vocab, rank] BF16 raw u16).
    pub sel_pred_bf16: Vec<u16>,
    pub sel_succ_bf16: Vec<u16>,
    pub n_vocab: usize,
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
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn read_bf16_vec(gguf: &GgufFile, name: &str) -> Result<Vec<u16>, String> {
    let info = gguf.tensor_info(name)?;
    if info.dtype != GgmlType::BF16 {
        return Err(format!("expected BF16 for {name}, got {:?}", info.dtype));
    }
    let raw = gguf.tensor_bytes(info);
    let mut out = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        out.push(u16::from_le_bytes([c[0], c[1]]));
    }
    Ok(out)
}

impl DFlashModel {
    pub fn load(
        gguf: &GgufFile,
        target: &GlimmerGpuModel,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let cfg = DFlashConfig::from_gguf(gguf)?;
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
        target.lookup_embeddings_host(&[cfg.mask_id], &mut mask_emb_host);

        let sel_hidden_bf16 = read_bf16_vec(gguf, "selector_hidden.weight")?;
        let sel_hidden_f16: Vec<u16> = sel_hidden_bf16
            .into_iter()
            .map(|b| half::f16::from_f32(bf16_to_f32(b)).to_bits())
            .collect();
        let sel_hidden_gpu_f16 = DeviceBuf::from_slice(&sel_hidden_f16, Some(stream))?;
        let sel_pred_bf16 = read_bf16_vec(gguf, "selector_predecessor.weight")?;
        let sel_succ_bf16 = read_bf16_vec(gguf, "selector_successor.weight")?;

        stream.sync()?;
        Ok(Self {
            cfg,
            fc_weight,
            enc_output_norm,
            output_norm,
            layers,
            mask_emb_host,
            sel_hidden_gpu_f16,
            sel_pred_bf16,
            sel_succ_bf16,
            n_vocab: target.cfg.n_vocab,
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
                gpu::kv_cache_write_batch_f32(
                    &state.k,
                    &state.v,
                    &mut state.k_caches[il],
                    &mut state.v_caches[il],
                    pos0 + done,
                    m,
                    kv_dim,
                    s,
                )?;
            }
            done += m;
        }
        Ok(())
    }

    /// Propose up to `k_draft` (<= 15) candidate tokens after `anchor_id` at position `df_pos`.
    fn run_propose_gpu(
        &self,
        anchor_id: usize,
        df_pos: usize,
        k_draft: usize,
        target: &GlimmerGpuModel,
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
        let s = Some(stream);

        // 1. Build [anchor_emb, mask_emb x 15] on host and upload H2D
        state.host_x_tmp.clear();
        target.lookup_embeddings_host(&[anchor_id], &mut state.host_x_tmp);
        for _ in 1..m {
            state.host_x_tmp.extend_from_slice(&self.mask_emb_host);
        }
        gpu::copy_prefix_h2d(&mut state.df_x, &state.host_x_tmp, s)?;

        let n_rows = k_draft.min(m - 1).max(1);
        let full_rows = m - 1;
        let key = (
            self as *const Self as usize,
            target.output_weight.data.as_ptr() as usize,
        );
        if target.output_weight.is_tile16 {
            if state.propose_graph.is_none() || state.propose_graph_key != key {
                stream.sync()?;
                stream.begin_capture()?;

                gpu::rms_norm_f32(&state.df_x, &self.layers[0].attn_norm, &mut state.df_norm, m, h, eps, s)?;
                for il in 0..self.cfg.n_layer {
                    let layer = &self.layers[il];

                    gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, m * h, s)?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_buf, &layer.attn_conv_proj.data, &mut state.df_delta,
                        Some(&mut state.splitk_buf), layer.attn_conv_proj.exec_type, m, 1664, h, s,
                    )?;
                    gpu::dflash_conv_f32(&state.df_norm, &state.df_delta, &layer.attn_conv_base, &mut state.df_prep, m, h, 0, s)?;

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
                    gpu::rope_neox_dev_f32(&mut state.q, None, m, n_head, hd, hd, &state.propose_pos, self.cfg.rope_freq_base, s)?;
                    gpu::rope_neox_dev_f32(&mut state.k, None, m, n_kv, hd, hd, &state.propose_pos, self.cfg.rope_freq_base, s)?;
                    gpu::kv_cache_write_batch_dev_f32(
                        &state.k, &state.v, &mut state.k_caches[il], &mut state.v_caches[il],
                        &state.propose_pos, m, kv_dim, s,
                    )?;

                    gpu::attention_dflash_dev_f32(
                        &state.q, &state.k_caches[il], &state.v_caches[il], &mut state.attn_out,
                        &state.propose_pos, m, n_head, n_kv, hd, self.cfg.swa_window, s,
                    )?;

                    gpu::f32_to_f16(&state.attn_out, &mut state.x_f16_buf, m * q_dim, s)?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_buf, &layer.attn_output.data, &mut state.branch,
                        Some(&mut state.splitk_buf), layer.attn_output.exec_type, m, h, q_dim, s,
                    )?;
                    gpu::dflash_conv_add_rms_norm_f32(
                        &mut state.df_x, &state.branch, &state.df_delta, &layer.attn_conv_base,
                        &layer.ffn_norm, &mut state.df_norm, m, h, 1, eps, 0, s,
                    )?;

                    gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, m * h, s)?;
                    gpu::matmul_quant_wmma16_f16(
                        &state.x_f16_buf, &layer.ffn_conv_proj.data, &mut state.df_delta,
                        Some(&mut state.splitk_buf), layer.ffn_conv_proj.exec_type, m, 1664, h, s,
                    )?;
                    gpu::dflash_conv_f32(&state.df_norm, &state.df_delta, &layer.ffn_conv_base, &mut state.df_prep, m, h, 0, s)?;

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
                        next_w, &mut state.df_norm, m, h, 1, eps, norm_start, s,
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
                    &target.output_weight.data,
                    &mut state.logits,
                    None,
                    target.output_weight.exec_type,
                    full_rows,
                    self.n_vocab,
                    h,
                    s,
                )?;
                gpu::topk16_logits_f32(
                    &state.logits,
                    &mut state.cand_ids,
                    &mut state.cand_scores,
                    full_rows,
                    self.n_vocab,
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
                Some(&mut state.splitk_buf), layer.attn_conv_proj.exec_type, m, 1664, h, s,
            )?;
            gpu::dflash_conv_f32(&state.df_norm, &state.df_delta, &layer.attn_conv_base, &mut state.df_prep, m, h, 0, s)?;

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
            gpu::rope_neox_f32(&mut state.q, None, m, n_head, hd, hd, df_pos, self.cfg.rope_freq_base, s)?;
            gpu::rope_neox_f32(&mut state.k, None, m, n_kv, hd, hd, df_pos, self.cfg.rope_freq_base, s)?;
            gpu::kv_cache_write_batch_f32(
                &state.k, &state.v, &mut state.k_caches[il], &mut state.v_caches[il],
                df_pos, m, kv_dim, s,
            )?;

            // Non-causal GQA 4:1 attention over [0 .. df_pos + 16) (window 2048)
            gpu::attention_dflash_f32(
                &state.q, &state.k_caches[il], &state.v_caches[il], &mut state.attn_out,
                df_pos + m, m, n_head, n_kv, hd, self.cfg.swa_window, s,
            )?;

            // Output projection + post-attn conv (side = 1) + residual add + FFN RMSNorm
            gpu::f32_to_f16(&state.attn_out, &mut state.x_f16_buf, m * q_dim, s)?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf, &layer.attn_output.data, &mut state.branch,
                Some(&mut state.splitk_buf), layer.attn_output.exec_type, m, h, q_dim, s,
            )?;
            gpu::dflash_conv_add_rms_norm_f32(
                &mut state.df_x, &state.branch, &state.df_delta, &layer.attn_conv_base,
                &layer.ffn_norm, &mut state.df_norm, m, h, 1, eps, 0, s,
            )?;

            // FFN pre-conv (side = 0) + SwiGLU FFN
            gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, m * h, s)?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf, &layer.ffn_conv_proj.data, &mut state.df_delta,
                Some(&mut state.splitk_buf), layer.ffn_conv_proj.exec_type, m, 1664, h, s,
            )?;
            gpu::dflash_conv_f32(&state.df_norm, &state.df_delta, &layer.ffn_conv_base, &mut state.df_prep, m, h, 0, s)?;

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
                next_w, &mut state.df_norm, m, h, 1, eps, norm_start, s,
            )?;
        }

        // 3. Score 15 rows (or k_draft rows) against target LM head -> Top-16 candidates per row
        let n_rows = k_draft.min(m - 1).max(1);
        if target.output_weight.is_tile16 {
            gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, n_rows * h, s)?;
            gpu::matmul_quant_wmma16_f16(
                &state.x_f16_buf,
                &target.output_weight.data,
                &mut state.logits,
                None,
                target.output_weight.exec_type,
                n_rows,
                self.n_vocab,
                h,
                s,
            )?;
        } else {
            gpu::quantize_q8_1_f32(&state.df_norm, &mut state.q8_1_buf, n_rows * h, s)?;
            gpu::matmul_quant_q8_1_batch_f32(
                &state.q8_1_buf,
                &target.output_weight.data,
                &mut state.logits,
                target.output_weight.exec_type,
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
        gpu::topk16_logits_f32(
            &state.logits,
            &mut state.cand_ids,
            &mut state.cand_scores,
            n_rows,
            self.n_vocab,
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

    pub fn propose(
        &self,
        anchor_id: usize,
        df_pos: usize,
        k_draft: usize,
        target: &GlimmerGpuModel,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<Vec<usize>, String> {
        let (n_rows, cand_ids, cand_scores, gates_host) =
            self.run_propose_gpu(anchor_id, df_pos, k_draft, target, state, stream)?;

        let rank = self.cfg.selector_rank;
        let mut pred_id = anchor_id.min(self.n_vocab - 1);
        let mut chosen = Vec::with_capacity(n_rows);

        for r in 0..n_rows {
            let gate = &gates_host[r * rank..(r + 1) * rank];
            let pred_row = &self.sel_pred_bf16[pred_id * rank..(pred_id + 1) * rank];
            let mut best_id = cand_ids[r * 16] as usize;
            let mut best_sc = f32::NEG_INFINITY;
            for c in 0..16 {
                let cid = cand_ids[r * 16 + c] as usize;
                let base_sc = cand_scores[r * 16 + c];
                if cid >= self.n_vocab || !base_sc.is_finite() {
                    continue;
                }
                let succ_row = &self.sel_succ_bf16[cid * rank..(cid + 1) * rank];
                let mut bonus = 0.0f32;
                for k in 0..rank {
                    bonus += bf16_to_f32(pred_row[k]) * gate[k] * bf16_to_f32(succ_row[k]);
                }
                let tot = base_sc + bonus;
                if tot > best_sc {
                    best_sc = tot;
                    best_id = cid;
                }
            }
            chosen.push(best_id);
            pred_id = best_id;
        }
        Ok(chosen)
    }

    /// Build a best-first 15-node draft tree (Root + up to `max_nodes <= 15` tree nodes)
    /// using DFlash-2's Top-16 logits + Markov chain transition log-probabilities.
    pub fn propose_tree(
        &self,
        anchor_id: usize,
        df_pos: usize,
        max_depth: usize,
        target: &GlimmerGpuModel,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<DraftTree, String> {
        let max_d = max_depth.min(self.cfg.block_size - 1).max(1);
        let (_n_rows, cand_ids, cand_scores, gates_host) =
            self.run_propose_gpu(anchor_id, df_pos, max_d, target, state, stream)?;
        let rank = self.cfg.selector_rank;

        let mut tokens = Vec::with_capacity(16);
        let mut parents = Vec::with_capacity(16);
        let mut depths = Vec::with_capacity(16);
        let mut masks = Vec::with_capacity(16);
        let mut node_lp = Vec::with_capacity(16);

        tokens.push(anchor_id);
        parents.push(-1);
        depths.push(0);
        masks.push(1i32);
        node_lp.push(0.0f32);

        // Frontier entries: (cum_log_prob, parent_idx, token_id, depth)
        let mut frontier: Vec<(f32, usize, usize, usize)> = Vec::with_capacity(128);

        let expand_node = |parent_idx: usize,
                           parent_tok: usize,
                           parent_depth: usize,
                           parent_lp: f32,
                           frontier: &mut Vec<(f32, usize, usize, usize)>| {
            let r = parent_depth;
            if r >= max_d {
                return;
            }
            let gate = &gates_host[r * rank..(r + 1) * rank];
            let pid = parent_tok.min(self.n_vocab - 1);
            let pred_row = &self.sel_pred_bf16[pid * rank..(pid + 1) * rank];

            let mut scored = [(0usize, f32::NEG_INFINITY); 16];
            let mut n_valid = 0usize;
            let mut max_sc = f32::NEG_INFINITY;
            for c in 0..16 {
                let cid = cand_ids[r * 16 + c] as usize;
                let base_sc = cand_scores[r * 16 + c];
                if cid >= self.n_vocab || !base_sc.is_finite() {
                    continue;
                }
                let succ_row = &self.sel_succ_bf16[cid * rank..(cid + 1) * rank];
                let mut bonus = 0.0f32;
                for k in 0..rank {
                    bonus += bf16_to_f32(pred_row[k]) * gate[k] * bf16_to_f32(succ_row[k]);
                }
                let tot = base_sc + bonus;
                scored[n_valid] = (cid, tot);
                n_valid += 1;
                if tot > max_sc {
                    max_sc = tot;
                }
            }
            if n_valid == 0 {
                return;
            }
            // Log-softmax over top-16 candidates
            let mut sum_exp = 0.0f32;
            for i in 0..n_valid {
                sum_exp += (scored[i].1 - max_sc).exp();
            }
            let lse = max_sc + sum_exp.ln();
            // Sort descending and push top-4 children (with reasonable probability)
            scored[..n_valid].sort_by(|a, b| b.1.total_cmp(&a.1));
            let branch_cap = if parent_depth == 0 { 6 } else { 4 };
            for i in 0..n_valid.min(branch_cap) {
                let lp = scored[i].1 - lse;
                if i == 0 || lp > -4.5 {
                    frontier.push((parent_lp + lp, parent_idx, scored[i].0, parent_depth + 1));
                }
            }
        };

        expand_node(0, anchor_id, 0, 0.0, &mut frontier);

        let target_nodes = if max_d >= 15 { 16 } else { max_d + 1 };
        while tokens.len() < target_nodes && !frontier.is_empty() {
            // Pop highest cumulative log-prob candidate
            let mut best_pos = 0usize;
            for i in 1..frontier.len() {
                if frontier[i].0 > frontier[best_pos].0 {
                    best_pos = i;
                }
            }
            let (clp, p_idx, tok, dep) = frontier.swap_remove(best_pos);
            if dep > max_d {
                continue;
            }
            // Skip duplicate (parent, token)
            let dup = (1..tokens.len()).any(|j| parents[j] == p_idx as i32 && tokens[j] == tok);
            if dup {
                continue;
            }
            let idx = tokens.len();
            tokens.push(tok);
            parents.push(p_idx as i32);
            depths.push(dep as i32);
            masks.push(masks[p_idx] | (1i32 << idx));
            node_lp.push(clp);
            expand_node(idx, tok, dep, clp, &mut frontier);
        }

        Ok(DraftTree {
            tokens,
            parents,
            depths,
            masks,
        })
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
}

impl DFlashState {
    pub fn new(cfg: &DFlashConfig, n_vocab: usize, max_seq_len: usize) -> Result<Self, String> {
        let m = cfg.block_size; // 16
        let h = cfg.n_embd;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let max_ingest_batch = 64usize;
        let tap_dim = cfg.target_layers.len() * h;

        let mut k_caches = Vec::with_capacity(cfg.n_layer);
        let mut v_caches = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer {
            k_caches.push(DeviceBuf::alloc((max_seq_len + m) * kv_dim)?);
            v_caches.push(DeviceBuf::alloc((max_seq_len + m) * kv_dim)?);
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
            df_delta: DeviceBuf::alloc(m * 1664)?,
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
            x_f16_taps: DeviceBuf::alloc(m * tap_dim)?,
            x_f16_buf: DeviceBuf::alloc(m * h.max(q_dim))?,
            x_f16_ffn: DeviceBuf::alloc(m * cfg.n_ff)?,
            splitk_buf: DeviceBuf::alloc(8 * m * 8192)?,
            logits: DeviceBuf::alloc((m - 1) * n_vocab)?,
            cand_ids: DeviceBuf::alloc((m - 1) * 16)?,
            cand_scores: DeviceBuf::alloc((m - 1) * 16)?,
            sel_gates: DeviceBuf::alloc((m - 1) * cfg.selector_rank)?,
            propose_pos: DeviceBuf::alloc(1)?,
            propose_graph: None,
            propose_graph_key: (0, 0),
            k_caches,
            v_caches,
        })
    }
}

/// Standalone lossless n-gram SuffixDrafter (0-ms CPU lookup ahead of DFlash-2).
pub struct SuffixDrafter {
    hist: Vec<usize>,
    gen_start: usize,
    prompt_idx4: HashMap<[usize; 4], Vec<usize>>,
    gen_idx4: HashMap<[usize; 4], Vec<usize>>,
    gen_idx3: HashMap<[usize; 3], Vec<usize>>,
    miss_cooldown: usize,
}

impl SuffixDrafter {
    pub fn new(prompt: &[usize]) -> Self {
        let mut s = Self {
            hist: Vec::with_capacity(prompt.len() + 512),
            gen_start: prompt.len(),
            prompt_idx4: HashMap::new(),
            gen_idx4: HashMap::new(),
            gen_idx3: HashMap::new(),
            miss_cooldown: 0,
        };
        for &t in prompt {
            s.push(t, false);
        }
        s
    }

    pub fn push(&mut self, tok: usize, is_gen: bool) {
        let idx = self.hist.len();
        self.hist.push(tok);
        if idx >= 3 {
            let key4 = [self.hist[idx - 3], self.hist[idx - 2], self.hist[idx - 1], tok];
            let map = if is_gen { &mut self.gen_idx4 } else { &mut self.prompt_idx4 };
            let v = map.entry(key4).or_default();
            if v.len() >= 16 {
                v.remove(0);
            }
            v.push(idx);
        }
        if is_gen && idx >= 2 && idx >= self.gen_start + 2 {
            let key3 = [self.hist[idx - 2], self.hist[idx - 1], tok];
            let v = self.gen_idx3.entry(key3).or_default();
            if v.len() >= 16 {
                v.remove(0);
            }
            v.push(idx);
        }
    }

    pub fn note_outcome(&mut self, accepted: usize) {
        if accepted >= 1 {
            self.miss_cooldown = 0;
        } else {
            self.miss_cooldown = 2;
        }
    }

    pub fn tick_dflash(&mut self) {
        if self.miss_cooldown > 0 {
            self.miss_cooldown -= 1;
        }
    }

    /// Look up the most recent matching 4-gram (or 3-gram in generated text) and return
    /// up to `max_draft` continuation tokens.
    pub fn peek(&self, max_draft: usize) -> Option<Vec<usize>> {
        let n = self.hist.len();
        if n < 4 || max_draft == 0 {
            return None;
        }
        let key4 = [self.hist[n - 4], self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]];
        // Prefer generated 4-gram, then prompt 4-gram, then generated 3-gram (if not in cooldown)
        let min_len = max_draft.min(5);
        for occs in [self.gen_idx4.get(&key4), self.prompt_idx4.get(&key4)].into_iter().flatten() {
            for &pos in occs.iter().rev() {
                if pos + 1 < n {
                    let end = (pos + 1 + max_draft).min(n - 1);
                    if end >= pos + 1 + min_len {
                        return Some(self.hist[pos + 1..end].to_vec());
                    }
                }
            }
        }
        if self.miss_cooldown == 0 {
            let key3 = [self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]];
            if let Some(occs) = self.gen_idx3.get(&key3) {
                for &pos in occs.iter().rev() {
                    if pos + 1 < n {
                        let end = (pos + 1 + max_draft).min(n - 1);
                        if end >= pos + 1 + min_len {
                            return Some(self.hist[pos + 1..end].to_vec());
                        }
                    }
                }
            }
        }
        None
    }

    /// Look up the most recent earlier occurrence of the last `key_len`
    /// history tokens and return up to `max_draft` continuation tokens.  At
    /// least `min_draft` continuation tokens must be available before the
    /// current token.  Unlike `peek`, this has no generated 3-gram fallback;
    /// the Nano MTP path uses it to require a genuinely long suffix match.
    pub fn peek_long(
        &self,
        max_draft: usize,
        min_draft: usize,
        key_len: usize,
    ) -> Option<Vec<usize>> {
        self.find_long(max_draft, min_draft, key_len)
            .map(|r| self.hist[r].to_vec())
    }

    /// The history range that [`Self::peek_long`] would copy.
    pub fn find_long(
        &self,
        max_draft: usize,
        min_draft: usize,
        key_len: usize,
    ) -> Option<std::ops::Range<usize>> {
        let n = self.hist.len();
        if max_draft == 0 || min_draft == 0 || min_draft > max_draft || key_len < 2 {
            return None;
        }
        let max_pos = n.checked_sub(2 + min_draft)?;
        if n < key_len + 1 || max_pos < key_len - 1 {
            return None;
        }
        let key = &self.hist[n - key_len..n];
        (key_len - 1..=max_pos)
            .rev()
            .find(|&pos| &self.hist[pos + 1 - key_len..=pos] == key)
            .map(|pos| pos + 1..(pos + 1 + max_draft).min(n - 1))
    }

    /// Prompt tokens followed by generated tokens.
    pub fn history(&self) -> &[usize] {
        &self.hist
    }
}


#[cfg(test)]
mod suffix_tests {
    use super::SuffixDrafter;

    #[test]
    fn long_suffix_requires_the_full_key() {
        let mut s = SuffixDrafter::new(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(s.peek_long(3, 3, 8), Some(vec![9, 10, 11]));
        let mut short = SuffixDrafter::new(&[1, 2, 3, 4, 1, 2, 3, 4]);
        assert_eq!(short.peek_long(3, 3, 8), None);
    }
}
