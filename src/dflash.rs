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
                .get_usize("tokenizer.ggml.mask_token_id")
                .or_else(|_| gguf.get_usize("dflash.mask_token_id"))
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
    pub use_fast_fp16: bool,
    pub fc_weight: GpuQuantMatrix,
    pub enc_output_norm: DeviceBuf<f32>,
    pub output_norm: DeviceBuf<f32>,
    pub layers: Vec<DFlashLayer>,
    /// Precomputed raw BF16->F32 mask embedding (`mask_id = 200018`) from target `token_embd`.
    pub mask_emb_host: Vec<f32>,
    /// GPU-resident `(block_size - 1)` copies of `mask_emb_host` (eliminates 400 KB H2D/round).
    pub mask_emb_gpu: DeviceBuf<f32>,
    /// GPU F16 `selector_hidden` ([rank, n_embd], 3.4 MB) for 0.02ms gate matmul.
    pub sel_hidden_gpu_f16: DeviceBuf<u16>,
    /// Host-RAM selector tables (`selector_pred`/`selector_succ`: [n_vocab, rank] BF16 raw u16).
    pub sel_pred_bf16: Vec<u16>,
    pub sel_succ_bf16: Vec<u16>,
    pub n_vocab: usize,
}

#[allow(clippy::too_many_arguments)]
fn dflash_i8_matmul(
    mat: &GpuQuantMatrix,
    x_i8: &DeviceBuf<i8>,
    x_scales: &DeviceBuf<f32>,
    x_sum16: &DeviceBuf<f32>,
    y: &mut DeviceBuf<f32>,
    splitk: Option<&mut DeviceBuf<f32>>,
    m: usize,
    n: usize,
    k: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    if mat.is_interleaved {
        gpu::matmul_quant_wmma16_i8_il(
            x_i8, x_scales, x_sum16, &mat.data, y, splitk, mat.exec_type, m, n, k, Some(stream),
        )
    } else {
        gpu::matmul_quant_wmma16_i8(
            x_i8, x_scales, x_sum16, &mat.data, y, splitk, mat.exec_type, m, n, k, Some(stream),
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

fn upload_fast_q4k(
    gguf: &GgufFile,
    name: &str,
    stream: &GpuStream,
) -> Result<GpuQuantMatrix, String> {
    let info = gguf.tensor_info(name)?;
    if info.dtype != GgmlType::Q4K {
        return Err(format!("expected Q4_K for {name}, got {:?}", info.dtype));
    }
    let raw = gguf.tensor_bytes(info);
    let cols = info.dims[0] as usize;
    let rows = info.dims[1] as usize;
    let src = gpu::upload_bytes_pinned(raw, Some(stream))?;
    let mut dst = DeviceBuf::<u8>::alloc(raw.len())?;
    gpu::dflash_repack_q4_k(&src, &mut dst, rows, cols, Some(stream))?;
    stream.sync()?;
    Ok(GpuQuantMatrix {
        data: dst,
        dtype: GgmlType::Q4K,
        exec_type: GgmlType::Q4K.to_u32(),
        rows,
        cols,
        is_tile16: false,
        is_interleaved: false,
    })
}

fn upload_fast_bf16(
    gguf: &GgufFile,
    name: &str,
    stream: &GpuStream,
) -> Result<GpuQuantMatrix, String> {
    let info = gguf.tensor_info(name)?;
    if info.dtype != GgmlType::BF16 {
        return Err(format!("expected BF16 for {name}, got {:?}", info.dtype));
    }
    let cols = info.dims[0] as usize;
    let rows = info.dims[1] as usize;
    let vals = read_bf16_vec(gguf, name)?;
    let src = DeviceBuf::from_slice(&vals, Some(stream))?;
    let mut dst = DeviceBuf::<u8>::alloc(vals.len() * 2)?;
    gpu::dflash_repack_bf16(&src, &mut dst, rows, cols, Some(stream))?;
    stream.sync()?;
    Ok(GpuQuantMatrix {
        data: dst,
        dtype: GgmlType::BF16,
        exec_type: GgmlType::BF16.to_u32(),
        rows,
        cols,
        is_tile16: false,
        is_interleaved: false,
    })
}

impl DFlashModel {
    pub fn load(
        gguf: &GgufFile,
        target: &GlimmerGpuModel,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let cfg = DFlashConfig::from_gguf(gguf)?;
        // Native FP16/BF16 WMMA DFlash-2 fast path (zero target KLD impact, ~1.7ms faster propose).
        let fast_shape_ok = cfg.n_layer == 5
            && cfg.n_embd == 6656
            && cfg.n_ff == 19968
            && cfg.n_head == 32
            && cfg.n_head_kv == 8
            && cfg.head_dim == 128
            && cfg.block_size == 16
            && cfg.swa_window == 2048
            && cfg.target_layers.len() == 5
            && std::env::var("SWIK_DFLASH_FAST").map_or(true, |v| v != "0");
        let use_fast_fp16 = fast_shape_ok
            && gguf.tensor_info("fc.weight").map_or(false, |t| t.dtype == GgmlType::Q4K)
            && (0..cfg.n_layer).all(|il| {
                let p = format!("blk.{il}");
                gguf.tensor_info(&format!("{p}.attn_conv_proj.weight")).map_or(false, |t| t.dtype == GgmlType::BF16)
                    && gguf.tensor_info(&format!("{p}.ffn_conv_proj.weight")).map_or(false, |t| t.dtype == GgmlType::BF16)
                    && gguf.tensor_info(&format!("{p}.attn_q.weight")).map_or(false, |t| t.dtype == GgmlType::Q4K)
                    && gguf.tensor_info(&format!("{p}.attn_k.weight")).map_or(false, |t| t.dtype == GgmlType::Q4K)
                    && gguf.tensor_info(&format!("{p}.attn_v.weight")).map_or(false, |t| t.dtype == GgmlType::Q4K)
                    && gguf.tensor_info(&format!("{p}.attn_output.weight")).map_or(false, |t| t.dtype == GgmlType::Q4K)
                    && gguf.tensor_info(&format!("{p}.ffn_gate.weight")).map_or(false, |t| t.dtype == GgmlType::Q4K)
                    && gguf.tensor_info(&format!("{p}.ffn_up.weight")).map_or(false, |t| t.dtype == GgmlType::Q4K)
                    && gguf.tensor_info(&format!("{p}.ffn_down.weight")).map_or(false, |t| t.dtype == GgmlType::Q4K)
            });

        // The extra IQ-repack budget belongs to the target model. The draft keeps
        // its existing lossless RP2_IQ1 layout so its VRAM stays predictable.
        let mut no_extra_budget = 0usize;
        let allow_il = std::env::var("SWIK_DFLASH_IL").map_or(true, |v| v != "0");
        let fc_weight = if use_fast_fp16 {
            upload_fast_q4k(gguf, "fc.weight", stream)?
        } else {
            GpuQuantMatrix::upload_with_layout(gguf, "fc.weight", true, allow_il, &mut no_extra_budget, stream)?
        };
        let enc_output_norm = upload_f32(gguf, "enc.output_norm.weight", stream)?;
        let output_norm = upload_f32(gguf, "output_norm.weight", stream)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("blk.{il}");
            let (attn_conv_proj, attn_q, attn_k, attn_v, attn_output, ffn_conv_proj, ffn_gate, ffn_up, ffn_down) = if use_fast_fp16 {
                (
                    upload_fast_bf16(gguf, &format!("{p}.attn_conv_proj.weight"), stream)?,
                    upload_fast_q4k(gguf, &format!("{p}.attn_q.weight"), stream)?,
                    upload_fast_q4k(gguf, &format!("{p}.attn_k.weight"), stream)?,
                    upload_fast_q4k(gguf, &format!("{p}.attn_v.weight"), stream)?,
                    upload_fast_q4k(gguf, &format!("{p}.attn_output.weight"), stream)?,
                    upload_fast_bf16(gguf, &format!("{p}.ffn_conv_proj.weight"), stream)?,
                    upload_fast_q4k(gguf, &format!("{p}.ffn_gate.weight"), stream)?,
                    upload_fast_q4k(gguf, &format!("{p}.ffn_up.weight"), stream)?,
                    upload_fast_q4k(gguf, &format!("{p}.ffn_down.weight"), stream)?,
                )
            } else {
                (
                    GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_conv_proj.weight"), true, allow_il, &mut no_extra_budget, stream)?,
                    GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_q.weight"), true, allow_il, &mut no_extra_budget, stream)?,
                    GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_k.weight"), true, allow_il, &mut no_extra_budget, stream)?,
                    GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_v.weight"), true, allow_il, &mut no_extra_budget, stream)?,
                    GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.attn_output.weight"), true, allow_il, &mut no_extra_budget, stream)?,
                    GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_conv_proj.weight"), true, allow_il, &mut no_extra_budget, stream)?,
                    GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_gate.weight"), true, allow_il, &mut no_extra_budget, stream)?,
                    GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_up.weight"), true, allow_il, &mut no_extra_budget, stream)?,
                    GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}.ffn_down.weight"), true, allow_il, &mut no_extra_budget, stream)?,
                )
            };
            layers.push(DFlashLayer {
                attn_norm: upload_f32(gguf, &format!("{p}.attn_norm.weight"), stream)?,
                attn_conv_base: upload_f32(gguf, &format!("{p}.attn_conv_base"), stream)?,
                attn_conv_proj,
                attn_q,
                attn_k,
                attn_v,
                attn_q_norm: upload_f32(gguf, &format!("{p}.attn_q_norm.weight"), stream)?,
                attn_k_norm: upload_f32(gguf, &format!("{p}.attn_k_norm.weight"), stream)?,
                attn_output,
                ffn_norm: upload_f32(gguf, &format!("{p}.ffn_norm.weight"), stream)?,
                ffn_conv_base: upload_f32(gguf, &format!("{p}.ffn_conv_base"), stream)?,
                ffn_conv_proj,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let mut mask_emb_host = Vec::with_capacity(cfg.n_embd);
        target.lookup_embeddings_host(&[cfg.mask_id], &mut mask_emb_host);
        let n_masks = cfg.block_size.saturating_sub(1).max(1);
        let mut mask_rep = Vec::with_capacity(n_masks * cfg.n_embd);
        for _ in 0..n_masks {
            mask_rep.extend_from_slice(&mask_emb_host);
        }
        let mask_emb_gpu = DeviceBuf::from_slice(&mask_rep, Some(stream))?;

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
            use_fast_fp16,
            fc_weight,
            enc_output_norm,
            output_norm,
            layers,
            mask_emb_host,
            mask_emb_gpu,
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

        // Fast FP16 WMMA + grouped 5+5 KV ring ingest path
        if self.use_fast_fp16 {
            let w_k_ptrs: [*const u8; 5] = std::array::from_fn(|il| self.layers[il].attn_k.data.as_ptr());
            let w_v_ptrs: [*const u8; 5] = std::array::from_fn(|il| self.layers[il].attn_v.data.as_ptr());
            let k_norm_ptrs: [*const f32; 5] = std::array::from_fn(|il| self.layers[il].attn_k_norm.as_ptr());
            let k_ring_ptrs: [*mut u16; 5] = std::array::from_fn(|il| state.k_rings_f16[il].as_mut_ptr());
            let v_ring_ptrs: [*mut u16; 5] = std::array::from_fn(|il| state.v_rings_f16[il].as_mut_ptr());

            if n_tok <= 16 {
                let key = (self as *const Self as usize, taps.as_ptr() as usize);
                let slot = n_tok - 1;
                let need_capture = match &state.ingest_graphs[slot] {
                    Some((k0, k1, _)) => (*k0, *k1) != key,
                    None => true,
                };
                if need_capture {
                    stream.sync()?;
                    stream.begin_capture()?;
                    let m = n_tok;
                    gpu::f32_to_f16(taps, &mut state.x_f16_taps, m * tap_dim, s)?;
                    gpu::dflash_fc_v16_q4_k(
                        &state.x_f16_taps, &self.fc_weight.data, &mut state.logits, &mut state.df_ctx,
                        m, tap_dim, s,
                    )?;
                    gpu::rms_norm_f32_inplace(&mut state.df_ctx, &self.enc_output_norm, m, h, eps, s)?;
                    gpu::f32_to_f16(&state.df_ctx, &mut state.x_f16_buf, m * h, s)?;
                    gpu::dflash_inject_kv_grouped(
                        &state.x_f16_buf, &w_k_ptrs, &w_v_ptrs, &k_norm_ptrs,
                        &k_ring_ptrs, &v_ring_ptrs, &mut state.logits, &state.ingest_pos,
                        m, self.cfg.rope_freq_base, eps, s,
                    )?;
                    let exec = stream.end_capture_instantiate()?;
                    state.ingest_graphs[slot] = Some((key.0, key.1, exec));
                }
                gpu::copy_prefix_h2d(&mut state.ingest_pos, &[pos0 as i32], s)?;
                state.ingest_graphs[slot].as_ref().unwrap().2.launch(stream)?;
                return Ok(());
            }

            let mut done = 0;
            while done < n_tok {
                let m = (n_tok - done).min(16);
                if done == 0 && m == n_tok {
                    gpu::f32_to_f16(taps, &mut state.x_f16_taps, m * tap_dim, s)?;
                } else {
                    gpu::copy_f32(taps, &mut state.taps_chunk, done * tap_dim, m * tap_dim, s)?;
                    gpu::f32_to_f16(&state.taps_chunk, &mut state.x_f16_taps, m * tap_dim, s)?;
                }
                gpu::dflash_fc_v16_q4_k(
                    &state.x_f16_taps, &self.fc_weight.data, &mut state.logits, &mut state.df_ctx,
                    m, tap_dim, s,
                )?;
                gpu::rms_norm_f32_inplace(&mut state.df_ctx, &self.enc_output_norm, m, h, eps, s)?;
                gpu::f32_to_f16(&state.df_ctx, &mut state.x_f16_buf, m * h, s)?;
                gpu::copy_prefix_h2d(&mut state.ingest_pos, &[(pos0 + done) as i32], s)?;
                gpu::dflash_inject_kv_grouped(
                    &state.x_f16_buf, &w_k_ptrs, &w_v_ptrs, &k_norm_ptrs,
                    &k_ring_ptrs, &v_ring_ptrs, &mut state.logits, &state.ingest_pos,
                    m, self.cfg.rope_freq_base, eps, s,
                )?;
                done += m;
            }
            return Ok(());
        }

        // Fast path: per-m HIP Graph for speculative decode commits (n_tok in 1..=16).
        if n_tok <= 16 && hd == 128 {
            let key = (self as *const Self as usize, taps.as_ptr() as usize);
            let slot = n_tok - 1;
            let need_capture = match &state.ingest_graphs[slot] {
                Some((k0, k1, _)) => (*k0, *k1) != key,
                None => true,
            };
            if need_capture {
                stream.sync()?;
                stream.begin_capture()?;
                let m = n_tok;
                gpu::quantize_f32_to_i8_blk256_sum16(
                    taps, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                    m * tap_dim, s,
                )?;
                dflash_i8_matmul(
                    &self.fc_weight,
                    &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                    &mut state.df_ctx, Some(&mut state.splitk_buf),
                    m, h, tap_dim, stream,
                )?;
                gpu::rms_norm_f32_inplace(&mut state.df_ctx, &self.enc_output_norm, m, h, eps, s)?;
                gpu::quantize_f32_to_i8_blk256_sum16(
                    &state.df_ctx, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                    m * h, s,
                )?;
                for il in 0..self.cfg.n_layer {
                    let layer = &self.layers[il];
                    dflash_i8_matmul(
                        &layer.attn_k,
                        &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                        &mut state.k, Some(&mut state.splitk_buf),
                        m, kv_dim, h, stream,
                    )?;
                    dflash_i8_matmul(
                        &layer.attn_v,
                        &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                        &mut state.v, Some(&mut state.splitk_buf),
                        m, kv_dim, h, stream,
                    )?;
                    gpu::dflash_qk_norm_rope_kv_dev_f32(
                        None,
                        &state.k,
                        &state.v,
                        None,
                        &layer.attn_k_norm,
                        &mut state.k_caches[il],
                        &mut state.v_caches[il],
                        &state.ingest_pos,
                        m,
                        0,
                        n_kv,
                        hd,
                        self.cfg.rope_freq_base,
                        eps,
                        s,
                    )?;
                }
                let exec = stream.end_capture_instantiate()?;
                state.ingest_graphs[slot] = Some((key.0, key.1, exec));
            }
            gpu::copy_prefix_h2d(&mut state.ingest_pos, &[pos0 as i32], s)?;
            state.ingest_graphs[slot].as_ref().unwrap().2.launch(stream)?;
            return Ok(());
        }

        // Chunk in slices of 16 so WMMA16 handles prefill and >16 taps directly.
        let chunk = 16usize.min(n_tok);
        let mut done = 0;
        while done < n_tok {
            let m = (n_tok - done).min(chunk);
            if done == 0 && m == n_tok {
                gpu::quantize_f32_to_i8_blk256_sum16(
                    taps, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                    m * tap_dim, s,
                )?;
            } else {
                gpu::copy_f32(taps, &mut state.taps_chunk, done * tap_dim, m * tap_dim, s)?;
                gpu::quantize_f32_to_i8_blk256_sum16(
                    &state.taps_chunk, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                    m * tap_dim, s,
                )?;
            }
            dflash_i8_matmul(
                &self.fc_weight,
                &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                &mut state.df_ctx, Some(&mut state.splitk_buf),
                m, h, tap_dim, stream,
            )?;
            gpu::rms_norm_f32_inplace(&mut state.df_ctx, &self.enc_output_norm, m, h, eps, s)?;
            gpu::quantize_f32_to_i8_blk256_sum16(
                &state.df_ctx, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                m * h, s,
            )?;
            gpu::copy_prefix_h2d(&mut state.ingest_pos, &[(pos0 + done) as i32], s)?;

            for il in 0..self.cfg.n_layer {
                let layer = &self.layers[il];
                dflash_i8_matmul(
                    &layer.attn_k,
                    &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                    &mut state.k, Some(&mut state.splitk_buf),
                    m, kv_dim, h, stream,
                )?;
                dflash_i8_matmul(
                    &layer.attn_v,
                    &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                    &mut state.v, Some(&mut state.splitk_buf),
                    m, kv_dim, h, stream,
                )?;
                if hd == 128 {
                    gpu::dflash_qk_norm_rope_kv_dev_f32(
                        None,
                        &state.k,
                        &state.v,
                        None,
                        &layer.attn_k_norm,
                        &mut state.k_caches[il],
                        &mut state.v_caches[il],
                        &state.ingest_pos,
                        m,
                        0,
                        n_kv,
                        hd,
                        self.cfg.rope_freq_base,
                        eps,
                        s,
                    )?;
                } else {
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

        let n_rows = k_draft.min(m - 1).max(1);
        let full_rows = m - 1;
        let key = (
            self as *const Self as usize,
            target.output_weight.data.as_ptr() as usize,
        );
        let use_fp16_df = std::env::var("SWIK_DFLASH_FP16").ok().as_deref() == Some("1");
        if self.use_fast_fp16 && target.output_weight.is_wmma16_layout() {
            state.host_x_tmp.clear();
            target.lookup_embeddings_host(&[anchor_id], &mut state.host_x_tmp);
            gpu::copy_prefix_h2d(&mut state.df_x, &state.host_x_tmp, s)?;

            if state.propose_graph.is_none() || state.propose_graph_key != key {
                stream.sync()?;
                stream.begin_capture()?;
                gpu::memcpy_d2d(&mut state.df_x, h, &self.mask_emb_gpu, 0, (m - 1) * h, s)?;
                for il in 0..self.cfg.n_layer {
                    let layer = &self.layers[il];
                    gpu::dflash_rms_bf16(&state.df_x, &layer.attn_norm, &mut state.df_norm, &mut state.x_f16_buf, eps, s)?;
                    gpu::dflash_bf16_conv_proj(&state.x_f16_buf, &layer.attn_conv_proj.data, &mut state.logits, &mut state.df_delta, s)?;
                    gpu::dflash_conv_half(&state.df_norm, &state.df_delta, &layer.attn_conv_base, &mut state.x_f16_buf, s)?;
                    gpu::dflash_qkv16_fused(
                        &state.x_f16_buf,
                        &layer.attn_q.data, &layer.attn_k.data, &layer.attn_v.data,
                        &layer.attn_q_norm, &layer.attn_k_norm,
                        &mut state.q, &mut state.k_rings_f16[il], &mut state.v_rings_f16[il],
                        &state.propose_pos, &mut state.logits, self.cfg.rope_freq_base, eps, s,
                    )?;
                    gpu::dflash_att_half(
                        &state.q, &state.k_rings_f16[il], &state.v_rings_f16[il],
                        &mut state.x_f16_buf, &state.propose_pos, s,
                    )?;
                    gpu::dflash_out16_conv_add(
                        &state.x_f16_buf, &layer.attn_output.data, &state.df_delta, &layer.attn_conv_base,
                        &mut state.df_x, &mut state.logits, q_dim, s,
                    )?;

                    gpu::dflash_rms_bf16(&state.df_x, &layer.ffn_norm, &mut state.df_norm, &mut state.x_f16_buf, eps, s)?;
                    gpu::dflash_bf16_conv_proj(&state.x_f16_buf, &layer.ffn_conv_proj.data, &mut state.logits, &mut state.df_delta, s)?;
                    gpu::dflash_conv_half(&state.df_norm, &state.df_delta, &layer.ffn_conv_base, &mut state.x_f16_buf, s)?;
                    gpu::dflash_gate_up16(
                        &state.x_f16_buf, &layer.ffn_gate.data, &layer.ffn_up.data,
                        &mut state.x_f16_ffn, s,
                    )?;
                    gpu::dflash_out16_conv_add(
                        &state.x_f16_ffn, &layer.ffn_down.data, &state.df_delta, &layer.ffn_conv_base,
                        &mut state.df_x, &mut state.logits, n_ff, s,
                    )?;
                }

                gpu::dflash_output_norm_15(&state.df_x, &self.output_norm, &mut state.df_norm, &mut state.x_f16_buf, eps, s)?;
                gpu::matmul_wmma_f16_f32(
                    &state.x_f16_buf,
                    &self.sel_hidden_gpu_f16,
                    &mut state.sel_gates,
                    full_rows,
                    self.cfg.selector_rank,
                    h,
                    s,
                )?;
                gpu::quantize_f32_to_i8_blk256_sum16(
                    &state.df_norm, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                    full_rows * h, s,
                )?;
                dflash_i8_matmul(
                    &target.output_weight,
                    &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                    &mut state.logits, None,
                    full_rows, self.n_vocab, h, stream,
                )?;
                gpu::topk16_logits_fast_f32(
                    &state.logits,
                    &mut state.splitk_buf,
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
        } else if target.output_weight.is_wmma16_layout() && !use_fp16_df {
            // Upload ONLY 1 anchor row (26 KB) instead of 16 rows (426 KB); masks live in GPU VRAM!
            state.host_x_tmp.clear();
            target.lookup_embeddings_host(&[anchor_id], &mut state.host_x_tmp);
            gpu::copy_prefix_h2d(&mut state.df_x, &state.host_x_tmp, s)?;

            if state.propose_graph.is_none() || state.propose_graph_key != key {
                stream.sync()?;
                stream.begin_capture()?;

                // Fill rows 1..m from GPU-resident mask_emb_gpu inside the graph.
                gpu::memcpy_d2d(&mut state.df_x, h, &self.mask_emb_gpu, 0, (m - 1) * h, s)?;
                gpu::rms_norm_f32(&state.df_x, &self.layers[0].attn_norm, &mut state.df_norm, m, h, eps, s)?;
                for il in 0..self.cfg.n_layer {
                    let layer = &self.layers[il];

                    gpu::quantize_f32_to_i8_blk256_sum16(
                        &state.df_norm, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                        m * h, s,
                    )?;
                    dflash_i8_matmul(
                        &layer.attn_conv_proj,
                        &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                        &mut state.df_delta, Some(&mut state.splitk_buf),
                        m, 1664, h, stream,
                    )?;
                    gpu::dflash_conv_f32(&state.df_norm, &state.df_delta, &layer.attn_conv_base, &mut state.df_prep, m, h, 0, s)?;

                    gpu::quantize_f32_to_i8_blk256_sum16(
                        &state.df_prep, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                        m * h, s,
                    )?;
                    if layer.attn_q.is_interleaved && layer.attn_k.is_interleaved && layer.attn_v.is_interleaved {
                        let ops = [
                            gpu::FusedIlOp { w: layer.attn_q.data.as_ptr(), y: state.q.as_mut_ptr(), n: q_dim, qt: layer.attn_q.exec_type },
                            gpu::FusedIlOp { w: layer.attn_k.data.as_ptr(), y: state.k.as_mut_ptr(), n: kv_dim, qt: layer.attn_k.exec_type },
                            gpu::FusedIlOp { w: layer.attn_v.data.as_ptr(), y: state.v.as_mut_ptr(), n: kv_dim, qt: layer.attn_v.exec_type },
                        ];
                        gpu::matmul_quant_wmma16_i8_il_fused(
                            &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                            &ops, m, h, s,
                        )?;
                    } else {
                        dflash_i8_matmul(&layer.attn_q, &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf, &mut state.q, Some(&mut state.splitk_buf), m, q_dim, h, stream)?;
                        dflash_i8_matmul(&layer.attn_k, &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf, &mut state.k, Some(&mut state.splitk_buf), m, kv_dim, h, stream)?;
                        dflash_i8_matmul(&layer.attn_v, &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf, &mut state.v, Some(&mut state.splitk_buf), m, kv_dim, h, stream)?;
                    }

                    if hd == 128 {
                        gpu::dflash_qk_norm_rope_kv_dev_f32(
                            Some(&mut state.q),
                            &state.k,
                            &state.v,
                            Some(&layer.attn_q_norm),
                            &layer.attn_k_norm,
                            &mut state.k_caches[il],
                            &mut state.v_caches[il],
                            &state.propose_pos,
                            m,
                            n_head,
                            n_kv,
                            hd,
                            self.cfg.rope_freq_base,
                            eps,
                            s,
                        )?;
                    } else {
                        gpu::rms_norm_f32_inplace(&mut state.q, &layer.attn_q_norm, m * n_head, hd, eps, s)?;
                        gpu::rms_norm_f32_inplace(&mut state.k, &layer.attn_k_norm, m * n_kv, hd, eps, s)?;
                        gpu::rope_neox_dev_f32(&mut state.q, None, m, n_head, hd, hd, &state.propose_pos, self.cfg.rope_freq_base, s)?;
                        gpu::rope_neox_dev_f32(&mut state.k, None, m, n_kv, hd, hd, &state.propose_pos, self.cfg.rope_freq_base, s)?;
                        gpu::kv_cache_write_batch_dev_f32(
                            &state.k, &state.v, &mut state.k_caches[il], &mut state.v_caches[il],
                            &state.propose_pos, m, kv_dim, s,
                        )?;
                    }

                    gpu::attention_dflash_dev_f32(
                        &state.q, &state.k_caches[il], &state.v_caches[il], &mut state.attn_out,
                        &state.propose_pos, m, n_head, n_kv, hd, self.cfg.swa_window, s,
                    )?;

                    gpu::quantize_f32_to_i8_blk256_sum16(
                        &state.attn_out, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                        m * q_dim, s,
                    )?;
                    dflash_i8_matmul(
                        &layer.attn_output,
                        &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                        &mut state.branch, Some(&mut state.splitk_buf),
                        m, h, q_dim, stream,
                    )?;
                    gpu::dflash_conv_add_rms_norm_f32(
                        &mut state.df_x, &state.branch, &state.df_delta, &layer.attn_conv_base,
                        &layer.ffn_norm, &mut state.df_norm, m, h, 1, eps, 0, s,
                    )?;

                    gpu::quantize_f32_to_i8_blk256_sum16(
                        &state.df_norm, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                        m * h, s,
                    )?;
                    dflash_i8_matmul(
                        &layer.ffn_conv_proj,
                        &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                        &mut state.df_delta, Some(&mut state.splitk_buf),
                        m, 1664, h, stream,
                    )?;
                    gpu::dflash_conv_f32(&state.df_norm, &state.df_delta, &layer.ffn_conv_base, &mut state.df_prep, m, h, 0, s)?;

                    gpu::quantize_f32_to_i8_blk256_sum16(
                        &state.df_prep, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                        m * h, s,
                    )?;
                    if layer.ffn_gate.is_interleaved && layer.ffn_up.is_interleaved {
                        let ops = [
                            gpu::FusedIlOp { w: layer.ffn_gate.data.as_ptr(), y: state.ffn_gate.as_mut_ptr(), n: n_ff, qt: layer.ffn_gate.exec_type },
                            gpu::FusedIlOp { w: layer.ffn_up.data.as_ptr(), y: state.ffn_up.as_mut_ptr(), n: n_ff, qt: layer.ffn_up.exec_type },
                        ];
                        gpu::matmul_quant_wmma16_i8_il_fused(
                            &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                            &ops, m, h, s,
                        )?;
                    } else {
                        dflash_i8_matmul(&layer.ffn_gate, &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf, &mut state.ffn_gate, None, m, n_ff, h, stream)?;
                        dflash_i8_matmul(&layer.ffn_up, &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf, &mut state.ffn_up, None, m, n_ff, h, stream)?;
                    }
                    gpu::swiglu_to_i8_blk256(
                        &state.ffn_gate, &state.ffn_up,
                        &mut state.x_i8_buf, &mut state.x_scales_buf, Some(&mut state.x_sum16_buf),
                        m * n_ff, s,
                    )?;
                    dflash_i8_matmul(
                        &layer.ffn_down,
                        &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                        &mut state.branch, Some(&mut state.splitk_buf),
                        m, h, n_ff, stream,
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
                gpu::quantize_f32_to_i8_blk256_sum16(
                    &state.df_norm, &mut state.x_i8_buf, &mut state.x_scales_buf, &mut state.x_sum16_buf,
                    full_rows * h, s,
                )?;
                dflash_i8_matmul(
                    &target.output_weight,
                    &state.x_i8_buf, &state.x_scales_buf, &state.x_sum16_buf,
                    &mut state.logits, None,
                    full_rows, self.n_vocab, h, stream,
                )?;
                gpu::topk16_logits_fast_f32(
                    &state.logits,
                    &mut state.splitk_buf,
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
        // Non-graph fallback: upload [anchor_emb, mask_emb x 15]
        state.host_x_tmp.clear();
        target.lookup_embeddings_host(&[anchor_id], &mut state.host_x_tmp);
        for _ in 1..m {
            state.host_x_tmp.extend_from_slice(&self.mask_emb_host);
        }
        gpu::copy_prefix_h2d(&mut state.df_x, &state.host_x_tmp, s)?;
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
        if target.output_weight.is_wmma16_layout() {
            gpu::f32_to_f16(&state.df_norm, &mut state.x_f16_buf, n_rows * h, s)?;
            if target.output_weight.is_interleaved {
                gpu::matmul_quant_wmma16_f16_il(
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
            }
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
        // Issue all 3 small D2H copies asynchronously and synchronize ONCE.
        let mut cand_ids = vec![0i32; state.cand_ids.len()];
        let mut cand_scores = vec![0.0f32; state.cand_scores.len()];
        let mut gates_host = vec![0.0f32; state.sel_gates.len()];
        state.cand_ids.copy_to_host(&mut cand_ids, s)?;
        state.cand_scores.copy_to_host(&mut cand_scores, s)?;
        state.sel_gates.copy_to_host(&mut gates_host, s)?;
        stream.sync()?;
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

    /// Build a best-first 15-node draft tree AND return per-node cumulative log-probabilities
    /// (`node_lp[i]` = log P(path 0..i)) so the caller can greedily attach high-confidence
    /// SAM extensions up to 32 nodes (`verify32`) with zero extra GPU work.
    pub fn propose_tree_with_lps(
        &self,
        anchor_id: usize,
        df_pos: usize,
        max_depth: usize,
        target: &GlimmerGpuModel,
        state: &mut DFlashState,
        stream: &GpuStream,
    ) -> Result<(DraftTree, Vec<f32>), String> {
        let max_d = max_depth.min(self.cfg.block_size - 1).max(1);
        let (_n_rows, cand_ids, cand_scores, gates_host) =
            self.run_propose_gpu(anchor_id, df_pos, max_d, target, state, stream)?;
        let rank = self.cfg.selector_rank;

        let mut tokens = Vec::with_capacity(32);
        let mut parents = Vec::with_capacity(32);
        let mut depths = Vec::with_capacity(32);
        let mut masks = Vec::with_capacity(32);
        let mut node_lp = Vec::with_capacity(32);

        tokens.push(anchor_id);
        parents.push(-1);
        depths.push(0);
        masks.push(1i32);
        node_lp.push(0.0f32);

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
            let mut sum_exp = 0.0f32;
            for i in 0..n_valid {
                sum_exp += (scored[i].1 - max_sc).exp();
            }
            let lse = max_sc + sum_exp.ln();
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
            let dup = (1..tokens.len()).any(|j| parents[j] == p_idx as i32 && tokens[j] == tok);
            if dup {
                continue;
            }
            let idx = tokens.len();
            tokens.push(tok);
            parents.push(p_idx as i32);
            depths.push(dep as i32);
            masks.push(masks[p_idx] | ((1u32 << idx) as i32));
            node_lp.push(clp);
            expand_node(idx, tok, dep, clp, &mut frontier);
        }

        Ok((
            DraftTree {
                tokens,
                parents,
                depths,
                masks,
            },
            node_lp,
        ))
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
    pub x_i8_buf: DeviceBuf<i8>,
    pub x_scales_buf: DeviceBuf<f32>,
    pub x_sum16_buf: DeviceBuf<f32>,
    pub splitk_buf: DeviceBuf<f32>,
    pub logits: DeviceBuf<f32>,
    pub cand_ids: DeviceBuf<i32>,
    pub cand_scores: DeviceBuf<f32>,
    pub sel_gates: DeviceBuf<f32>,
    pub propose_pos: DeviceBuf<i32>,
    pub propose_graph: Option<GpuGraphExec>,
    pub propose_graph_key: (usize, usize),
    pub ingest_pos: DeviceBuf<i32>,
    pub ingest_graphs: Vec<Option<(usize, usize, GpuGraphExec)>>,
    pub k_caches: Vec<DeviceBuf<f32>>,
    pub v_caches: Vec<DeviceBuf<f32>>,
    pub k_rings_f16: Vec<DeviceBuf<u16>>,
    pub v_rings_f16: Vec<DeviceBuf<u16>>,
}

impl DFlashState {
    /// The fast path keeps a fixed-size ring instead of a KV cache that grows
    /// with the context.
    fn uses_fast_ring(cfg: &DFlashConfig) -> bool {
        cfg.n_layer == 5
            && cfg.n_embd == 6656
            && cfg.n_ff == 19968
            && cfg.n_head == 32
            && cfg.n_head_kv == 8
            && cfg.head_dim == 128
            && cfg.block_size == 16
            && cfg.swa_window == 2048
            && std::env::var("SWIK_DFLASH_FAST").map_or(true, |v| v != "0")
    }

    /// VRAM each context token adds to the draft state.
    pub fn kv_bytes_per_token(cfg: &DFlashConfig) -> usize {
        if Self::uses_fast_ring(cfg) {
            0
        } else {
            8 * cfg.n_layer * cfg.n_head_kv * cfg.head_dim
        }
    }

    pub fn new(cfg: &DFlashConfig, n_vocab: usize, max_seq_len: usize) -> Result<Self, String> {
        let m = cfg.block_size; // 16
        let h = cfg.n_embd;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let max_ingest_batch = 64usize;
        let tap_dim = cfg.target_layers.len() * h;

        let use_fast_ring = Self::uses_fast_ring(cfg);

        let mut k_caches = Vec::with_capacity(cfg.n_layer);
        let mut v_caches = Vec::with_capacity(cfg.n_layer);
        let mut k_rings_f16 = Vec::with_capacity(cfg.n_layer);
        let mut v_rings_f16 = Vec::with_capacity(cfg.n_layer);
        let zero_ring = if use_fast_ring { vec![0u16; 2304 * kv_dim] } else { Vec::new() };
        for _ in 0..cfg.n_layer {
            if use_fast_ring {
                k_caches.push(DeviceBuf::alloc(1)?);
                v_caches.push(DeviceBuf::alloc(1)?);
                k_rings_f16.push(DeviceBuf::from_slice(&zero_ring, None)?);
                v_rings_f16.push(DeviceBuf::from_slice(&zero_ring, None)?);
            } else {
                k_caches.push(DeviceBuf::alloc((max_seq_len + 32) * kv_dim)?);
                v_caches.push(DeviceBuf::alloc((max_seq_len + 32) * kv_dim)?);
                k_rings_f16.push(DeviceBuf::alloc(1)?);
                v_rings_f16.push(DeviceBuf::alloc(1)?);
            }
        }

        let max_q8_elems = (max_ingest_batch * h).max(m * h).max(m * q_dim);
        let max_i8_elems = (m * tap_dim).max(m * cfg.n_ff).max(m * h).max(m * q_dim);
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
            x_i8_buf: DeviceBuf::alloc(max_i8_elems)?,
            x_scales_buf: DeviceBuf::alloc((max_i8_elems / 256).max(1))?,
            x_sum16_buf: DeviceBuf::alloc((max_i8_elems / 16).max(1))?,
            splitk_buf: DeviceBuf::alloc(8 * m * 8192)?,
            logits: DeviceBuf::alloc((m - 1) * n_vocab)?,
            cand_ids: DeviceBuf::alloc((m - 1) * 16)?,
            cand_scores: DeviceBuf::alloc((m - 1) * 16)?,
            sel_gates: DeviceBuf::alloc((m - 1) * cfg.selector_rank)?,
            propose_pos: DeviceBuf::alloc(1)?,
            propose_graph: None,
            propose_graph_key: (0, 0),
            ingest_pos: DeviceBuf::alloc(1)?,
            ingest_graphs: (0..16).map(|_| None).collect(),
            k_caches,
            v_caches,
            k_rings_f16,
            v_rings_f16,
        })
    }
}

/// O(N) Suffix Automaton (SAM) drafter with up to 31-token continuations and
/// hypothetical DFlash prefix extension (ported from tj-rdna4-hip).
#[derive(Clone, Debug, Default)]
pub struct SamProposal {
    pub tokens: Vec<usize>,
    pub match_len: usize,
    pub support: i32,
    pub total: i32,
    pub has_more: bool,
}

#[derive(Clone, Copy)]
struct SamState {
    length: i32,
    link: i32,
    head: i32,
    count: i32,
    end: i32,
    degree: i32,
}

#[derive(Clone, Copy)]
struct SamEdge {
    from: i32,
    token: usize,
    to: i32,
    next: i32,
}

pub struct SuffixAutomaton {
    states: Vec<SamState>,
    edges: Vec<SamEdge>,
    slots: Vec<i32>,
    last: i32,
    limit: usize,
    generated: usize,
}

const SAM_HASH_DEGREE: i32 = 5;
const SAM_MAX_TOKENS: usize = 300 * 1024;

impl SuffixAutomaton {
    pub fn new(prompt: &[usize], max_new: usize) -> Self {
        let cap = prompt.len().saturating_add(max_new).min(SAM_MAX_TOKENS);
        if cap == 0 {
            return Self {
                states: Vec::new(),
                edges: Vec::new(),
                slots: Vec::new(),
                last: 0,
                limit: 0,
                generated: 0,
            };
        }
        let mut sam = Self {
            states: Vec::with_capacity(2 * cap + 1),
            edges: Vec::with_capacity(3 * cap),
            slots: vec![-1i32; 4 * cap],
            last: 0,
            limit: cap,
            generated: 0,
        };
        sam.states.push(SamState {
            length: 0,
            link: -1,
            head: -1,
            count: 0,
            end: 0,
            degree: 0,
        });
        for &tok in prompt.iter().take(cap) {
            sam.extend(tok, false);
        }
        sam.count_prompt();
        sam
    }

    #[inline]
    fn slot(&self, from: i32, token: usize) -> usize {
        let mut key = (from as u32)
            .wrapping_mul(0x9e37_79b1u32)
            ^ (token as u32).wrapping_mul(0x85eb_ca77u32);
        key = (key ^ (key >> 16)).wrapping_mul(0x7feb_352du32);
        let n = self.slots.len();
        let mut i = (((key as u64) * (n as u64)) >> 32) as usize;
        while self.slots[i] >= 0 {
            let e = self.edges[self.slots[i] as usize];
            if e.from == from && e.token == token {
                break;
            }
            i += 1;
            if i == n {
                i = 0;
            }
        }
        i
    }

    #[inline]
    fn find_edge(&self, from: i32, token: usize) -> i32 {
        let st = self.states[from as usize];
        if st.degree >= SAM_HASH_DEGREE {
            return self.slots[self.slot(from, token)];
        }
        let mut i = st.head;
        while i >= 0 {
            let e = self.edges[i as usize];
            if e.token == token {
                return i;
            }
            i = e.next;
        }
        -1
    }

    fn add_edge(&mut self, from: i32, token: usize, to: i32) {
        let idx = self.edges.len() as i32;
        let prev_head = self.states[from as usize].head;
        self.edges.push(SamEdge {
            from,
            token,
            to,
            next: prev_head,
        });
        let st = &mut self.states[from as usize];
        st.head = idx;
        st.degree += 1;
        let deg = st.degree;
        if deg == SAM_HASH_DEGREE {
            let mut i = idx;
            while i >= 0 {
                let tok = self.edges[i as usize].token;
                let s = self.slot(from, tok);
                self.slots[s] = i;
                i = self.edges[i as usize].next;
            }
        } else if deg > SAM_HASH_DEGREE {
            let s = self.slot(from, token);
            self.slots[s] = idx;
        }
    }

    fn extend(&mut self, token: usize, online: bool) {
        let cur = self.states.len() as i32;
        let length = self.states[self.last as usize].length + 1;
        self.states.push(SamState {
            length,
            link: 0,
            head: -1,
            count: 1,
            end: length,
            degree: 0,
        });
        let mut p = self.last;
        self.last = cur;
        while p >= 0 {
            let index = self.find_edge(p, token);
            if index < 0 {
                self.add_edge(p, token, cur);
                p = self.states[p as usize].link;
                continue;
            }
            let q = self.edges[index as usize].to;
            if self.states[p as usize].length + 1 == self.states[q as usize].length {
                self.states[cur as usize].link = q;
            } else {
                let clone = self.states.len() as i32;
                let mut copy = self.states[q as usize];
                copy.length = self.states[p as usize].length + 1;
                copy.head = -1;
                copy.degree = 0;
                if !online {
                    copy.count = 0;
                }
                self.states.push(copy);
                let mut i = self.states[q as usize].head;
                while i >= 0 {
                    let e = self.edges[i as usize];
                    self.add_edge(clone, e.token, e.to);
                    i = e.next;
                }
                while p >= 0 {
                    let edge = self.find_edge(p, token);
                    if edge < 0 || self.edges[edge as usize].to != q {
                        break;
                    }
                    self.edges[edge as usize].to = clone;
                    p = self.states[p as usize].link;
                }
                self.states[cur as usize].link = clone;
                self.states[q as usize].link = clone;
            }
            break;
        }
        if online {
            let mut v = self.states[cur as usize].link;
            for _ in 0..16 {
                if v <= 0 {
                    break;
                }
                self.states[v as usize].count += 1;
                self.states[v as usize].end = length;
                v = self.states[v as usize].link;
            }
        }
    }

    fn count_prompt(&mut self) {
        let n = self.states.len();
        let mut children = vec![0i32; n];
        for i in 1..n {
            children[self.states[i].link as usize] += 1;
        }
        for i in 1..n {
            let mut v = i;
            while v != 0 && children[v] == 0 {
                children[v] = -1;
                let parent = self.states[v].link as usize;
                self.states[parent].count += self.states[v].count;
                if self.states[v].end > self.states[parent].end {
                    self.states[parent].end = self.states[v].end;
                }
                children[parent] -= 1;
                v = parent;
            }
        }
    }

    pub fn append(&mut self, token: usize) {
        if self.limit == 0 || (self.states[self.last as usize].length as usize) >= self.limit {
            self.limit = 0;
            return;
        }
        self.extend(token, true);
        self.generated += 1;
    }

    pub fn longest_match(&self) -> usize {
        if self.limit == 0 || self.last == 0 {
            return 0;
        }
        let link = self.states[self.last as usize].link;
        if link < 0 { 0 } else { self.states[link as usize].length as usize }
    }

    fn continuation(&self, mut v: i32, match_len: usize, max_len: usize) -> SamProposal {
        let mut out = SamProposal {
            tokens: Vec::with_capacity(max_len),
            match_len,
            support: 0,
            total: 0,
            has_more: false,
        };
        while out.tokens.len() < max_len {
            let mut best = self.states[v as usize].head;
            if best < 0 {
                break;
            }
            if out.tokens.is_empty() {
                out.total = self.states[self.edges[best as usize].to as usize].count;
            }
            let mut i = self.edges[best as usize].next;
            while i >= 0 {
                let to_i = self.edges[i as usize].to as usize;
                let to_b = self.edges[best as usize].to as usize;
                let x = self.states[to_i];
                let b = self.states[to_b];
                if out.tokens.is_empty() {
                    out.total += x.count;
                }
                if x.count > b.count || (x.count == b.count && x.end > b.end) {
                    best = i;
                }
                i = self.edges[i as usize].next;
            }
            v = self.edges[best as usize].to;
            if out.tokens.is_empty() {
                out.support = self.states[v as usize].count;
            }
            out.tokens.push(self.edges[best as usize].token);
        }
        out.has_more = out.tokens.len() > 15;
        out
    }

    fn follow(&self, mut v: i32, path: &[usize]) -> (i32, usize) {
        let mut mlen = self.states[v as usize].length as usize;
        for &id in path {
            let mut e = self.find_edge(v, id);
            while e < 0 && v > 0 {
                v = self.states[v as usize].link;
                mlen = self.states[v as usize].length as usize;
                e = self.find_edge(v, id);
            }
            if e >= 0 {
                v = self.edges[e as usize].to;
                mlen += 1;
            }
        }
        (v, mlen)
    }

    /// Propose up to `max_draft` (<= 31) continuation tokens from the live suffix state.
    pub fn propose(&self, max_draft: usize) -> SamProposal {
        if self.limit == 0 || self.generated == 0 || max_draft == 0 {
            return SamProposal::default();
        }
        let mlen = self.longest_match();
        if mlen < 3 {
            return SamProposal::default();
        }
        let link = self.states[self.last as usize].link;
        if link < 0 {
            return SamProposal::default();
        }
        self.continuation(link, mlen, max_draft.min(31))
    }

    /// Follow a hypothetical DFlash prefix (without mutating live SAM) and return a
    /// unanimous continuation tail (`support == total`, `match >= 8`) up to `max_extra` tokens.
    pub fn extend_prefix(&self, prefix: &[usize], max_extra: usize) -> SamProposal {
        if self.limit == 0 || self.generated == 0 || prefix.is_empty() || max_extra == 0 {
            return SamProposal::default();
        }
        // Start from live `last` state if we want context before prefix, or root 0 as in tj-rdna4-hip.
        // Starting from `self.last` matches suffixes spanning across the anchor boundary too!
        let (v, mlen) = self.follow(self.last, prefix);
        if mlen < 8 {
            return SamProposal::default();
        }
        let tail = self.continuation(v, mlen, max_extra);
        if tail.tokens.is_empty() || tail.support != tail.total {
            return SamProposal::default();
        }
        tail
    }
}

/// Adaptive latency- and acceptance-aware gate choosing between SAM (16 or 32) and DFlash
/// (16-node tree or 32-node SAM-extended tree), ported from tj-rdna4-hip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecRoute {
    Sam,
    DFlash,
    DFlashExtended,
}

pub struct SpeculationGate {
    acc_short: f64,
    acc_long: f64,
    acc_copy: f64,
    acc_ext: f64,
    acc_neural_mtp: f64,
    pub verify16_ms: f64,
    pub verify32_ms: f64,
    pub draft_ms: f64,
}

impl SpeculationGate {
    pub fn new() -> Self {
        Self {
            acc_short: 0.52,
            acc_long: 0.84,
            acc_copy: 0.96,
            acc_ext: 0.94,
            acc_neural_mtp: 4.5,
            verify16_ms: 26.5,
            verify32_ms: 30.5,
            draft_ms: 5.0,
        }
    }

    fn sam_p(&self, prop: &SamProposal) -> f64 {
        if prop.match_len >= 12 && prop.support == prop.total {
            self.acc_copy
        } else if prop.match_len >= 6 {
            self.acc_long
        } else {
            self.acc_short
        }
    }

    pub fn expected_sam_tps(&self, prop: &SamProposal, remaining: usize, width: usize) -> f64 {
        if prop.tokens.is_empty() {
            return 0.0;
        }
        let cost = if width == 32 { self.verify32_ms } else { self.verify16_ms };
        let p = self.sam_p(prop);
        let mut reach = if prop.total > 0 {
            prop.support as f64 / prop.total as f64
        } else {
            1.0
        };
        let mut commits = 1.0f64;
        let max_steps = prop.tokens.len().min(width.saturating_sub(1)).min(remaining.saturating_sub(1));
        for _ in 0..max_steps {
            reach *= p;
            commits += reach;
        }
        1000.0 * commits / cost.max(1.0)
    }

    pub fn expected_dflash_tps(&self, remaining: usize) -> f64 {
        let commits = self.acc_neural_mtp.min(remaining as f64);
        1000.0 * commits / (self.verify16_ms + self.draft_ms).max(1.0)
    }

    /// Choose width (16 or 32) for a SAM proposal.
    pub fn choose_sam_width(&self, prop: &SamProposal, remaining: usize, allow_wide: bool) -> usize {
        if allow_wide
            && prop.tokens.len() > 15
            && remaining > 16
            && self.expected_sam_tps(prop, remaining, 32) > self.expected_sam_tps(prop, remaining, 16)
        {
            32
        } else {
            16
        }
    }

    /// Decide whether a SAM proposal should bypass DFlash completely.
    pub fn prefer_sam(&self, prop: &SamProposal, has_dflash: bool, remaining: usize, allow_wide: bool) -> bool {
        if prop.tokens.is_empty() || remaining < 2 {
            return false;
        }
        if !has_dflash {
            return true;
        }
        if prop.match_len < 6 {
            return false;
        }
        let w = self.choose_sam_width(prop, remaining, allow_wide);
        self.expected_sam_tps(prop, remaining, w) > self.expected_dflash_tps(remaining)
    }

    /// Decide whether attaching `extra` unanimous SAM tokens onto a tree leaf with reach prob
    /// `leaf_prob` beats `verify16` in expected tok/s.
    pub fn should_extend_tree_to_32(
        &self,
        expected_commits_16: f64,
        leaf_prob: f64,
        extra_len: usize,
        allow_wide: bool,
    ) -> bool {
        if !allow_wide || extra_len == 0 {
            return false;
        }
        let mut reach = leaf_prob;
        let mut extra_commits = 0.0f64;
        for _ in 0..extra_len {
            reach *= self.acc_ext;
            extra_commits += reach;
        }
        let tps16 = expected_commits_16 / self.verify16_ms.max(1.0);
        let tps32 = (expected_commits_16 + extra_commits) / self.verify32_ms.max(1.0);
        tps32 > tps16
    }

    pub fn observe(
        &mut self,
        route: SpecRoute,
        width: usize,
        match_len: usize,
        unanimous: bool,
        draft_len: usize,
        committed: usize,
        verify_ms: f64,
        proposal_ms: f64,
    ) {
        if verify_ms > 0.0 {
            let lat = if width > 16 { &mut self.verify32_ms } else { &mut self.verify16_ms };
            *lat += 0.15 * (verify_ms - *lat);
        }
        if (route == SpecRoute::DFlash || route == SpecRoute::DFlashExtended) && proposal_ms > 0.0 {
            self.draft_ms += 0.20 * (proposal_ms - self.draft_ms);
        }
        if committed == 0 {
            return;
        }
        match route {
            SpecRoute::DFlash => {
                self.acc_neural_mtp += 0.15 * (committed as f64 - self.acc_neural_mtp);
            }
            SpecRoute::DFlashExtended => {
                if committed > 16 {
                    let ext_trials = (committed - 15).min(draft_len.saturating_sub(15));
                    let ext_succ = committed.saturating_sub(16);
                    if ext_trials > 0 {
                        let rate = ext_succ as f64 / ext_trials as f64;
                        self.acc_ext += 0.20 * (rate - self.acc_ext);
                    }
                }
            }
            SpecRoute::Sam => {
                let trials = committed.min(draft_len);
                let succ = committed.saturating_sub(1);
                if trials > 0 {
                    let rate = succ as f64 / trials as f64;
                    let slot = if match_len >= 12 && unanimous {
                        &mut self.acc_copy
                    } else if match_len >= 6 {
                        &mut self.acc_long
                    } else {
                        &mut self.acc_short
                    };
                    *slot += 0.20 * (rate - *slot);
                }
            }
        }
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
        let n = self.hist.len();
        if max_draft == 0 || min_draft == 0 || min_draft > max_draft || key_len < 2 {
            return None;
        }
        if n < key_len + 1 {
            return None;
        }
        let max_pos = n.checked_sub(2 + min_draft)?;
        if max_pos < key_len - 1 {
            return None;
        }
        let key = &self.hist[n - key_len..n];
        for pos in (key_len - 1..=max_pos).rev() {
            if &self.hist[pos - key_len + 1..=pos] == key {
                let end = (pos + 1 + max_draft).min(n - 1);
                let len = end - (pos + 1);
                if len >= min_draft {
                    return Some(self.hist[pos + 1..end].to_vec());
                }
            }
        }
        None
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
