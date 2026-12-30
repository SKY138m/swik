//! NemoChonk MTP draft block (block 40).
//!
//! The draft block is one sparse-attention MoE layer in a separate GGUF.  It
//! receives the previous target hidden state and the embedding of the next
//! token, concatenates their RMS-normalized forms through `nextn.eh_proj`,
//! then runs the block's sparse attention, MoE, and `nextn.shared_head_norm`.
//! Its logits are produced by the target model's output head unless the
//! caller explicitly asks to load the draft file's own head.
//!
//! The block never changes an answer by itself: the target verifies every
//! proposed token.  MTP therefore keeps a small attention cache and may limit
//! the router to a resident subset of the 512 experts to save VRAM.

use std::ffi::c_void;
use std::path::Path;

use crate::gguf::{GgmlType, GgufFile};
use crate::glimmer_gpu::GpuQuantMatrix;
use crate::sampling::TokenSampler;
use crate::shortlist::Shortlist;
use crate::gpu::{self, DeviceBuf, GpuEvent, GpuStream, HostPinnedBuf};
use crate::nano::config::{KvFormat, NanoConfig};
use crate::nano::sparse::{
    PREFILTER_MAX_CANDIDATES, PREFILTER_MIN_CONTEXT, PREFILTER_STRIDE,
};
use crate::nano_gpu::{NanoGpuModel, nano_embedding_row, quant_matmul_q8_1_consistent};
use crate::nano_sparse::SparseKvLayerCache;

/// Number of initial KV entries (BOS / prompt prefix attention sinks) kept in
/// place whenever the MTP rolling KV window trims older tokens.
pub const MTP_KV_SINK_TOKENS: usize = 4;

/// Default MTP KV window size.  Matches one `SPARSE_KV_CHUNK` (4096 tokens,
/// 5.0 MiB in F16) so it adds zero VRAM over smaller windows while keeping
/// full prompt and sink context across 2k+ decode runs.
pub const DEFAULT_MTP_KV_TOKENS: usize = 4096;

/// Default number of resident MTP experts (all 512).  Callers step down
/// through `MTP_EXPERT_FALLBACK_TIERS` (`512 -> 256 -> 128`) if VRAM is tight.
pub const DEFAULT_MTP_EXPERTS: usize = 512;

/// Fallback ladder for resident MTP experts when VRAM is constrained.
pub const MTP_EXPERT_FALLBACK_TIERS: [usize; 3] = [512, 256, 128];

const MTP_FIXED_DENSE_VRAM_BYTES: u64 = 82_432_000 + 2 * 512 * 8;
const MTP_BYTES_PER_EXPERT: u64 = 3_342_336;
const MTP_ROUTER_BYTES_PER_EXPERT: u64 = 3072 * 4 + 4;
const MTP_KV_CHUNK_TOKENS: usize = 4096;
const MTP_KV_BYTES_PER_TOKEN: u64 = (256 + 256 + 128) * 2;
const MTP_OWN_OUTPUT_VRAM_BYTES: u64 = 855_638_016;

/// Estimate total MTP VRAM in bytes for `n_experts` resident experts with
/// subset routing, `kv_tokens` KV window, and optional `own_output` head.
pub fn estimate_mtp_vram_bytes(n_experts: usize, kv_tokens: usize, own_output: bool) -> u64 {
    let kv_chunks = kv_tokens.max(1).div_ceil(MTP_KV_CHUNK_TOKENS) as u64;
    let kv_bytes = kv_chunks * MTP_KV_CHUNK_TOKENS as u64 * MTP_KV_BYTES_PER_TOKEN;
    let expert_bytes =
        n_experts as u64 * (MTP_BYTES_PER_EXPERT + MTP_ROUTER_BYTES_PER_EXPERT);
    let head_bytes = if own_output {
        MTP_OWN_OUTPUT_VRAM_BYTES
    } else {
        0
    };
    MTP_FIXED_DENSE_VRAM_BYTES + kv_bytes + expert_bytes + head_bytes
}

/// Ordered candidate expert counts starting at `requested` and stepping down
/// through `MTP_EXPERT_FALLBACK_TIERS` (`512 -> 256 -> 128`).
pub fn mtp_expert_fallback_candidates(requested: usize) -> Vec<usize> {
    let mut tiers = vec![requested];
    for &tier in &MTP_EXPERT_FALLBACK_TIERS {
        if tier < requested {
            tiers.push(tier);
        }
    }
    tiers
}

/// Pick the largest candidate in `mtp_expert_fallback_candidates(requested)`
/// whose estimated VRAM fits inside `available_vram`.
pub fn choose_mtp_expert_tier(
    requested: usize,
    available_vram: u64,
    kv_tokens: usize,
    own_output: bool,
) -> usize {
    let tiers = mtp_expert_fallback_candidates(requested);
    for &n in &tiers {
        if estimate_mtp_vram_bytes(n, kv_tokens, own_output) <= available_vram {
            return n;
        }
    }
    *tiers.last().unwrap_or(&requested)
}

/// Load-time options for the MTP draft block.
#[derive(Debug, Clone)]
pub struct MtpLoadOptions {
    /// Original expert ids resident in VRAM.  Empty with `calibration = true`
    /// means the router sees all experts and selected experts are copied into
    /// a scratch buffer for counting.
    pub expert_ids: Vec<u32>,
    pub calibration: bool,
    /// Max tokens in the draft attention cache; it acts as a rolling window.
    pub kv_tokens: usize,
    /// Use the draft file's own token embedding instead of the main table.
    pub own_embedding: bool,
    /// Use and upload the draft file's own output matrix instead of the main
    /// output head.
    pub own_output: bool,
}

impl Default for MtpLoadOptions {
    fn default() -> Self {
        Self {
            expert_ids: Vec::new(),
            calibration: false,
            kv_tokens: DEFAULT_MTP_KV_TOKENS,
            own_embedding: false,
            own_output: false,
        }
    }
}

/// Decide whether the rolling MTP KV cache needs trimming before appending
/// `extra` tokens.  Returns `Some((sink, total_keep))` when a trim is needed.
pub(crate) fn mtp_trim_plan(
    current_tokens: usize,
    extra: usize,
    kv_window: usize,
    sink_tokens: usize,
) -> Option<(usize, usize)> {
    if current_tokens.saturating_add(extra) <= kv_window {
        return None;
    }
    let half = if kv_window > 1 { kv_window / 2 } else { 0 };
    let fit = kv_window.saturating_sub(extra);
    let total_keep = half.min(fit).min(current_tokens);
    let sink = sink_tokens.min(total_keep);
    Some((sink, total_keep))
}

/// One draft-block evaluation.
pub struct MtpStep {
    /// `nextn.shared_head_norm` output, the hidden state consumed by the head
    /// and by the next chained draft step.
    pub hidden: Vec<f32>,
    pub logits: Option<Vec<f32>>,
    pub next_token: Option<u32>,
    /// Original expert ids selected by the router, in top-k order.
    pub selected: Vec<u32>,
}

pub struct NanoMtpModel {
    pub cfg: NanoConfig,
    pub layer: usize,
    pub expert_ids: Vec<u32>,
    pub calibration: bool,
    pub kv_window: usize,
    pub own_embedding: bool,
    pub own_output: bool,
    /// Selection counts indexed by the original 512 expert ids.
    pub expert_selection_counts: Vec<u64>,
    pub calls: u64,

    gguf: GgufFile,
    // nextn / norms
    eh_proj: GpuQuantMatrix,
    enorm_host: Vec<f32>,
    hnorm_host: Vec<f32>,
    hnorm_dev: DeviceBuf<f32>,
    attn_norm: DeviceBuf<f32>,
    ffn_norm: DeviceBuf<f32>,
    ffn_pre_exp_norm: DeviceBuf<f32>,
    shared_head_norm: DeviceBuf<f32>,
    // sparse attention
    attn_q: GpuQuantMatrix,
    attn_k: GpuQuantMatrix,
    attn_v: GpuQuantMatrix,
    attn_output: GpuQuantMatrix,
    idx_k: GpuQuantMatrix,
    idx_q_b: GpuQuantMatrix,
    idx_proj: DeviceBuf<f32>,
    idx_k_norm_w: DeviceBuf<f32>,
    idx_k_norm_b: DeviceBuf<f32>,
    idx_q_norm_w: DeviceBuf<f32>,
    idx_q_norm_b: DeviceBuf<f32>,
    attention_scale: f32,
    indexer_scale: f32,
    cache: SparseKvLayerCache,
    // MoE
    gate: DeviceBuf<f32>,
    bias: DeviceBuf<f32>,
    latent_down: GpuQuantMatrix,
    latent_up: GpuQuantMatrix,
    routed_norm: DeviceBuf<f32>,
    up_shexp: GpuQuantMatrix,
    down_shexp: GpuQuantMatrix,
    up_table: DeviceBuf<u64>,
    down_table: DeviceBuf<u64>,
    expert_up: DeviceBuf<u8>,
    expert_down: DeviceBuf<u8>,
    n_expert_total: usize,
    n_expert_router: usize,
    n_ff_exp: usize,
    up_expert_bytes: usize,
    down_expert_bytes: usize,
    calib_host_up: Vec<u8>,
    calib_host_down: Vec<u8>,
    // reusable pinned + device scratch for fast drafting
    concat_pinned: HostPinnedBuf,
    /// Staging of [`Self::forward_kv_batch`], allocated on first use.
    kv_batch_pinned: Option<HostPinnedBuf>,
    concat_dev: DeviceBuf<f32>,
    concat_done: GpuEvent,
    concat_pending: bool,
    router_logits_dev: DeviceBuf<f32>,
    router_probs_dev: DeviceBuf<f32>,
    topk_probs_dev: DeviceBuf<f32>,
    topk_ids_dev: DeviceBuf<u32>,
    topk_probs_pinned: HostPinnedBuf,
    topk_ids_pinned: HostPinnedBuf,
    weights_pinned: HostPinnedBuf,
    weights_dev: DeviceBuf<f32>,
    next_idx_dev: DeviceBuf<i32>,
    margin_dev: DeviceBuf<f32>,
    hidden_pinned: HostPinnedBuf,
    next_idx_pinned: HostPinnedBuf,
    margin_pinned: HostPinnedBuf,
    /// Logits of a sampled draft step.
    logits_pinned: Option<HostPinnedBuf>,
    shortlist: Option<Shortlist>,
    h_chain_dev: DeviceBuf<f32>,
    h_norm_tmp_dev: DeviceBuf<f32>,
    // optional own head
    own_output_matrix: Option<GpuQuantMatrix>,
    pub own_head_bytes: u64,
}

fn load_vec(gguf: &GgufFile, name: &str, stream: &GpuStream) -> Result<DeviceBuf<f32>, String> {
    let (_, values) = crate::tensor::load_tensor_f32(gguf, name)?;
    gpu::upload_slice_pinned(&values, Some(stream))
}

fn load_host_vec(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let (_, values) = crate::tensor::load_tensor_f32(gguf, name)?;
    Ok(values)
}

fn check_len(name: &str, got: usize, want: usize) -> Result<(), String> {
    if got != want {
        return Err(format!("{name}: expected {want} values, got {got}"));
    }
    Ok(())
}

fn check_shape(name: &str, matrix: &GpuQuantMatrix, rows: usize, cols: usize) -> Result<(), String> {
    if matrix.rows != rows || matrix.cols != cols {
        return Err(format!(
            "{name}: expected shape [{rows} x {cols}], got [{} x {}]",
            matrix.rows, matrix.cols
        ));
    }
    Ok(())
}

fn rms_norm_host(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0.0f64;
    for &v in x {
        ss += (v as f64) * (v as f64);
    }
    let inv = (1.0 / (ss / x.len() as f64 + eps as f64).sqrt()) as f32;
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| v * inv * w)
        .collect()
}

fn qmatmul_from_q8(
    x_q8: &DeviceBuf<u8>,
    w: &GpuQuantMatrix,
    n: usize,
    k: usize,
    stream: &GpuStream,
) -> Result<DeviceBuf<f32>, String> {
    let mut y = DeviceBuf::<f32>::alloc(n)?;
    gpu::matmul_quant_q8_1_batch_consistent_f32(
        x_q8,
        &w.data,
        &mut y,
        w.exec_type,
        1,
        n,
        k,
        Some(stream),
    )?;
    Ok(y)
}

fn qmatmul(
    x: &DeviceBuf<f32>,
    w: &GpuQuantMatrix,
    n: usize,
    k: usize,
    stream: &GpuStream,
) -> Result<DeviceBuf<f32>, String> {
    let mut y = DeviceBuf::<f32>::alloc(n)?;
    quant_matmul_q8_1_consistent(x, w, &mut y, 1, n, k, stream)?;
    Ok(y)
}

fn gpu_rms_norm(
    x: &DeviceBuf<f32>,
    weight: &DeviceBuf<f32>,
    dim: usize,
    eps: f32,
    stream: &GpuStream,
) -> Result<DeviceBuf<f32>, String> {
    let mut out = DeviceBuf::<f32>::alloc(dim)?;
    gpu::rms_norm_f32(x, weight, &mut out, 1, dim, eps, Some(stream))?;
    Ok(out)
}

fn combine_weights(cfg: &NanoConfig, raw_weights: &[f32]) -> Vec<f32> {
    if cfg.expert_weights_norm {
        let mut sum = 0.0f32;
        for &w in raw_weights {
            sum += w;
        }
        let sum = sum.max(6.103515625e-5f32);
        raw_weights
            .iter()
            .map(|&w| (w / sum) * cfg.expert_weights_scale)
            .collect()
    } else {
        raw_weights
            .iter()
            .map(|&w| w * cfg.expert_weights_scale)
            .collect()
    }
}

impl NanoMtpModel {
    pub fn from_path(
        path: &Path,
        options: MtpLoadOptions,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let gguf = GgufFile::open(path)?;
        let cfg = NanoConfig::from_gguf_allow_mtp(&gguf)?;
        let nextn = gguf
            .metadata
            .get("nemochonk.nextn_predict_layers")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        if nextn != 1 {
            return Err(format!(
                "MTP file must contain exactly one nextn layer, found {nextn}"
            ));
        }
        let layer = cfg.n_layer
            .checked_sub(1)
            .ok_or("MTP file has no blocks")?;
        if !cfg.is_sparse(layer) || !cfg.is_moe(layer) {
            return Err(format!(
                "MTP block {layer} must be sparse attention + MoE (head_count_kv={}, ff_exp={})",
                cfg.n_head_kv.get(layer).copied().unwrap_or(0),
                cfg.n_ff_exp.get(layer).copied().unwrap_or(0)
            ));
        }
        let p = format!("blk.{layer}.");
        let e = cfg.n_embd;
        let n_head = cfg.n_head;
        let kd = cfg.key_length;
        let vd = cfg.value_length;
        let d = cfg.moe_latent_size;
        let f = cfg.n_ff_exp[layer];
        let n_expert = cfg.n_expert;
        let used = cfg.n_expert_used;
        let idx_heads = cfg.indexer_n_head;
        let idx_dim = cfg.indexer_head_size;

        if n_head != 16
            || kd != 256
            || vd != 256
            || idx_heads != 4
            || idx_dim != 128
            || cfg.indexer_top_k != 2048
            || cfg.n_expert_shared != 1
            || used == 0
            || used > n_expert
        {
            return Err("unsupported MTP block dimensions".into());
        }
        if options.kv_tokens == 0 {
            return Err("MTP KV window must be positive".into());
        }

        let eh_proj = GpuQuantMatrix::upload(&gguf, &format!("{p}nextn.eh_proj.weight"), stream)?;
        check_shape(
            &format!("{p}nextn.eh_proj.weight"),
            &eh_proj,
            e,
            2 * e,
        )?;
        let enorm_host = load_host_vec(&gguf, &format!("{p}nextn.enorm.weight"))?;
        let hnorm_host = load_host_vec(&gguf, &format!("{p}nextn.hnorm.weight"))?;
        check_len(&format!("{p}nextn.enorm.weight"), enorm_host.len(), e)?;
        check_len(&format!("{p}nextn.hnorm.weight"), hnorm_host.len(), e)?;
        let hnorm_dev = gpu::upload_slice_pinned(&hnorm_host, Some(stream))?;
        let attn_norm = load_vec(&gguf, &format!("{p}attn_norm.weight"), stream)?;
        let ffn_norm = load_vec(&gguf, &format!("{p}ffn_norm.weight"), stream)?;
        let ffn_pre_exp_norm = load_vec(&gguf, &format!("{p}ffn_pre_exp_norm.weight"), stream)?;
        let shared_head_norm =
            load_vec(&gguf, &format!("{p}nextn.shared_head_norm.weight"), stream)?;
        for (name, buf) in [
            (&format!("{p}attn_norm.weight"), &attn_norm),
            (&format!("{p}ffn_norm.weight"), &ffn_norm),
            (&format!("{p}ffn_pre_exp_norm.weight"), &ffn_pre_exp_norm),
            (
                &format!("{p}nextn.shared_head_norm.weight"),
                &shared_head_norm,
            ),
        ] {
            check_len(name, buf.len(), e)?;
        }

        let attn_q = GpuQuantMatrix::upload(&gguf, &format!("{p}attn_q.weight"), stream)?;
        let attn_k = GpuQuantMatrix::upload(&gguf, &format!("{p}attn_k.weight"), stream)?;
        let attn_v = GpuQuantMatrix::upload(&gguf, &format!("{p}attn_v.weight"), stream)?;
        let attn_output =
            GpuQuantMatrix::upload(&gguf, &format!("{p}attn_output.weight"), stream)?;
        let idx_k = GpuQuantMatrix::upload(&gguf, &format!("{p}indexer.attn_k.weight"), stream)?;
        let idx_q_b =
            GpuQuantMatrix::upload(&gguf, &format!("{p}indexer.attn_q_b.weight"), stream)?;
        check_shape(
            &format!("{p}attn_q.weight"),
            &attn_q,
            n_head * kd,
            e,
        )?;
        check_shape(&format!("{p}attn_k.weight"), &attn_k, kd, e)?;
        check_shape(&format!("{p}attn_v.weight"), &attn_v, vd, e)?;
        check_shape(
            &format!("{p}attn_output.weight"),
            &attn_output,
            e,
            n_head * vd,
        )?;
        check_shape(
            &format!("{p}indexer.attn_k.weight"),
            &idx_k,
            idx_dim,
            e,
        )?;
        check_shape(
            &format!("{p}indexer.attn_q_b.weight"),
            &idx_q_b,
            idx_heads * idx_dim,
            e,
        )?;
        let (_, idx_proj) =
            crate::tensor::load_tensor_f32(&gguf, &format!("{p}indexer.proj.weight"))?;
        check_len(
            &format!("{p}indexer.proj.weight"),
            idx_proj.len(),
            idx_heads * e,
        )?;
        let idx_proj = gpu::upload_slice_pinned(&idx_proj, Some(stream))?;
        let idx_k_norm_w = load_vec(&gguf, &format!("{p}indexer.k_norm.weight"), stream)?;
        let idx_k_norm_b = load_vec(&gguf, &format!("{p}indexer.k_norm.bias"), stream)?;
        let idx_q_norm_w = load_vec(&gguf, &format!("{p}indexer.q_norm.weight"), stream)?;
        let idx_q_norm_b = load_vec(&gguf, &format!("{p}indexer.q_norm.bias"), stream)?;
        check_len(&format!("{p}indexer.k_norm.weight"), idx_k_norm_w.len(), idx_dim)?;
        check_len(&format!("{p}indexer.k_norm.bias"), idx_k_norm_b.len(), idx_dim)?;
        check_len(&format!("{p}indexer.q_norm.weight"), idx_q_norm_w.len(), e)?;
        check_len(&format!("{p}indexer.q_norm.bias"), idx_q_norm_b.len(), e)?;

        let latent_down =
            GpuQuantMatrix::upload(&gguf, &format!("{p}ffn_latent_down.weight"), stream)?;
        let latent_up =
            GpuQuantMatrix::upload(&gguf, &format!("{p}ffn_latent_up.weight"), stream)?;
        let up_shexp =
            GpuQuantMatrix::upload(&gguf, &format!("{p}ffn_up_shexp.weight"), stream)?;
        let down_shexp =
            GpuQuantMatrix::upload(&gguf, &format!("{p}ffn_down_shexp.weight"), stream)?;
        check_shape(
            &format!("{p}ffn_latent_down.weight"),
            &latent_down,
            d,
            e,
        )?;
        check_shape(
            &format!("{p}ffn_latent_up.weight"),
            &latent_up,
            e,
            d,
        )?;
        check_shape(
            &format!("{p}ffn_up_shexp.weight"),
            &up_shexp,
            f,
            e,
        )?;
        check_shape(
            &format!("{p}ffn_down_shexp.weight"),
            &down_shexp,
            e,
            f,
        )?;
        let routed_norm = load_vec(&gguf, &format!("{p}ffn_routed_norm.weight"), stream)?;
        check_len(&format!("{p}ffn_routed_norm.weight"), routed_norm.len(), d)?;

        let (_, gate_all) =
            crate::tensor::load_tensor_f32(&gguf, &format!("{p}ffn_gate_inp.weight"))?;
        let (_, bias_all) =
            crate::tensor::load_tensor_f32(&gguf, &format!("{p}exp_probs_b.bias"))?;
        check_len(&format!("{p}ffn_gate_inp.weight"), gate_all.len(), n_expert * e)?;
        check_len(&format!("{p}exp_probs_b.bias"), bias_all.len(), n_expert)?;

        let up_info = gguf.tensor_info(&format!("{p}ffn_up_exps.weight"))?;
        let down_info = gguf.tensor_info(&format!("{p}ffn_down_exps.weight"))?;
        if up_info.dtype != GgmlType::MXFP4 || down_info.dtype != GgmlType::MXFP4 {
            return Err(format!(
                "MTP experts must be MXFP4, got up={:?} down={:?}",
                up_info.dtype, down_info.dtype
            ));
        }
        if up_info.dims.len() != 3
            || up_info.dims[0] != d
            || up_info.dims[1] != f
            || up_info.dims[2] != n_expert
        {
            return Err(format!("{p}ffn_up_exps.weight: unexpected dims {:?}", up_info.dims));
        }
        if down_info.dims.len() != 3
            || down_info.dims[0] != f
            || down_info.dims[1] != d
            || down_info.dims[2] != n_expert
        {
            return Err(format!(
                "{p}ffn_down_exps.weight: unexpected dims {:?}",
                down_info.dims
            ));
        }
        let up_row_bytes = crate::nano::quant::row_bytes(GgmlType::MXFP4, d)?;
        let down_row_bytes = crate::nano::quant::row_bytes(GgmlType::MXFP4, f)?;
        let up_expert_bytes = f * up_row_bytes;
        let down_expert_bytes = d * down_row_bytes;

        let (expert_ids, gate_rows, bias_rows) = if options.calibration {
            if !options.expert_ids.is_empty() {
                return Err("MTP calibration cannot use a fixed resident expert list".into());
            }
            (
                Vec::new(),
                gate_all,
                bias_all,
            )
        } else {
            let ids = if options.expert_ids.is_empty() {
                (0..n_expert as u32).collect::<Vec<_>>()
            } else {
                options.expert_ids.clone()
            };
            if ids.len() < used {
                return Err(format!(
                    "MTP resident expert count {} is below top-k {used}",
                    ids.len()
                ));
            }
            let mut seen = vec![false; n_expert];
            for &id in &ids {
                let id = id as usize;
                if id >= n_expert {
                    return Err(format!("MTP expert id {id} is outside 0..{n_expert}"));
                }
                if seen[id] {
                    return Err(format!("MTP resident expert list repeats id {id}"));
                }
                seen[id] = true;
            }
            let mut gate = Vec::with_capacity(ids.len() * e);
            let mut bias = Vec::with_capacity(ids.len());
            for &id in &ids {
                let off = id as usize * e;
                gate.extend_from_slice(&gate_all[off..off + e]);
                bias.push(bias_all[id as usize]);
            }
            (ids, gate, bias)
        };
        let n_expert_router = gate_rows.len() / e;
        let gate = gpu::upload_slice_pinned(&gate_rows, Some(stream))?;
        let bias = gpu::upload_slice_pinned(&bias_rows, Some(stream))?;

        let resident_slots = if options.calibration {
            used
        } else {
            expert_ids.len()
        };
        let up_raw = gguf.tensor_bytes(up_info);
        let down_raw = gguf.tensor_bytes(down_info);
        let mut host_up = vec![0u8; resident_slots * up_expert_bytes];
        let mut host_down = vec![0u8; resident_slots * down_expert_bytes];
        if !options.calibration {
            let mut seen = vec![false; n_expert];
            for (slot, &id) in expert_ids.iter().enumerate() {
                let id = id as usize;
                if !seen[id] {
                    seen[id] = true;
                    let src = id * up_expert_bytes;
                    host_up[slot * up_expert_bytes..(slot + 1) * up_expert_bytes]
                        .copy_from_slice(&up_raw[src..src + up_expert_bytes]);
                    let src = id * down_expert_bytes;
                    host_down[slot * down_expert_bytes..(slot + 1) * down_expert_bytes]
                        .copy_from_slice(&down_raw[src..src + down_expert_bytes]);
                }
            }
        }
        let expert_up = gpu::upload_slice_pinned(&host_up, Some(stream))?;
        let expert_down = gpu::upload_slice_pinned(&host_down, Some(stream))?;
        drop(host_up);
        drop(host_down);
        let table_len = if options.calibration {
            n_expert
        } else {
            resident_slots
        };
        let mut up_ptrs = vec![0u64; table_len];
        let mut down_ptrs = vec![0u64; table_len];
        if !options.calibration {
            for slot in 0..resident_slots {
                up_ptrs[slot] = expert_up.device_ptr() as u64 + (slot * up_expert_bytes) as u64;
                down_ptrs[slot] =
                    expert_down.device_ptr() as u64 + (slot * down_expert_bytes) as u64;
            }
        }
        let up_table = gpu::upload_slice_pinned(&up_ptrs, Some(stream))?;
        let down_table = gpu::upload_slice_pinned(&down_ptrs, Some(stream))?;

        let own_output_matrix = if options.own_output {
            let m = GpuQuantMatrix::upload(&gguf, "output.weight", stream)?;
            LookupOutput::check(&m, cfg.n_vocab, e)?;
            Some(m)
        } else {
            None
        };
        let own_head_bytes = own_output_matrix
            .as_ref()
            .map(|m| m.data.len() as u64)
            .unwrap_or(0);

        let cache = SparseKvLayerCache::new(
            kd,
            vd,
            idx_dim,
            options.kv_tokens,
            KvFormat::F16,
            stream,
        )?;
        let attention_scale = 1.0 / (kd as f32).sqrt();
        let indexer_scale = 1.0 / ((idx_heads * idx_dim) as f32).sqrt();
        let calib_host_up = if options.calibration {
            vec![0u8; used * up_expert_bytes]
        } else {
            Vec::new()
        };
        let calib_host_down = if options.calibration {
            vec![0u8; used * down_expert_bytes]
        } else {
            Vec::new()
        };
        let concat_pinned = HostPinnedBuf::alloc(2 * e * 4, false)?;
        let concat_dev = DeviceBuf::<f32>::alloc(2 * e)?;
        let concat_done = GpuEvent::new()?;
        let router_logits_dev = DeviceBuf::<f32>::alloc(n_expert_router)?;
        let router_probs_dev = DeviceBuf::<f32>::alloc(n_expert_router)?;
        let topk_probs_dev = DeviceBuf::<f32>::alloc(used)?;
        let topk_ids_dev = DeviceBuf::<u32>::alloc(used)?;
        let topk_probs_pinned = HostPinnedBuf::alloc(used * 4, false)?;
        let topk_ids_pinned = HostPinnedBuf::alloc(used * 4, false)?;
        let weights_pinned = HostPinnedBuf::alloc(used * 4, false)?;
        let weights_dev = DeviceBuf::<f32>::alloc(used)?;
        let next_idx_dev = DeviceBuf::<i32>::alloc(1)?;
        let margin_dev = DeviceBuf::<f32>::alloc(1)?;
        let hidden_pinned = HostPinnedBuf::alloc(e * 4, false)?;
        let next_idx_pinned = HostPinnedBuf::alloc(4, false)?;
        let margin_pinned = HostPinnedBuf::alloc(4, false)?;
        let h_chain_dev = DeviceBuf::<f32>::alloc(e)?;
        let h_norm_tmp_dev = DeviceBuf::<f32>::alloc(e)?;

        Ok(Self {
            cfg,
            layer,
            expert_ids,
            calibration: options.calibration,
            kv_window: options.kv_tokens,
            own_embedding: options.own_embedding,
            own_output: options.own_output,
            expert_selection_counts: vec![0u64; n_expert],
            calls: 0,
            gguf,
            eh_proj,
            enorm_host,
            hnorm_host,
            hnorm_dev,
            attn_norm,
            ffn_norm,
            ffn_pre_exp_norm,
            shared_head_norm,
            attn_q,
            attn_k,
            attn_v,
            attn_output,
            idx_k,
            idx_q_b,
            idx_proj,
            idx_k_norm_w,
            idx_k_norm_b,
            idx_q_norm_w,
            idx_q_norm_b,
            attention_scale,
            indexer_scale,
            cache,
            gate,
            bias,
            latent_down,
            latent_up,
            routed_norm,
            up_shexp,
            down_shexp,
            up_table,
            down_table,
            expert_up,
            expert_down,
            n_expert_total: n_expert,
            n_expert_router,
            n_ff_exp: f,
            up_expert_bytes,
            down_expert_bytes,
            calib_host_up,
            calib_host_down,
            concat_pinned,
            kv_batch_pinned: None,
            concat_dev,
            concat_done,
            concat_pending: false,
            router_logits_dev,
            router_probs_dev,
            topk_probs_dev,
            topk_ids_dev,
            topk_probs_pinned,
            topk_ids_pinned,
            weights_pinned,
            weights_dev,
            next_idx_dev,
            margin_dev,
            hidden_pinned,
            next_idx_pinned,
            margin_pinned,
            logits_pinned: None,
            shortlist: None,
            h_chain_dev,
            h_norm_tmp_dev,
            own_output_matrix,
            own_head_bytes,
        })
    }

    /// Bytes of the MTP draft model weights and cache, excluding the shared
    /// main embedding/output and excluding any host-side scratch buffers.
    pub fn vram_bytes(&self) -> u64 {
        let matrices = [
            &self.eh_proj,
            &self.attn_q,
            &self.attn_k,
            &self.attn_v,
            &self.attn_output,
            &self.idx_k,
            &self.idx_q_b,
            &self.latent_down,
            &self.latent_up,
            &self.up_shexp,
            &self.down_shexp,
        ]
        .iter()
        .map(|m| m.data.len() as u64)
        .sum::<u64>();
        let vectors = [
            self.attn_norm.len(),
            self.ffn_norm.len(),
            self.ffn_pre_exp_norm.len(),
            self.shared_head_norm.len(),
            self.idx_proj.len(),
            self.idx_k_norm_w.len(),
            self.idx_k_norm_b.len(),
            self.idx_q_norm_w.len(),
            self.idx_q_norm_b.len(),
            self.gate.len(),
            self.bias.len(),
            self.routed_norm.len(),
        ]
        .into_iter()
        .map(|n| (n * 4) as u64)
        .sum::<u64>();
        let experts = self.expert_up.len() as u64 + self.expert_down.len() as u64;
        let cache = self.cache.max_tokens() as u64
            * (256u64 + 256u64 + 128u64)
            * 2;
        matrices + vectors + experts + cache + self.own_head_bytes + 2 * 512 * 8
    }

    pub fn cache_tokens(&self) -> usize {
        self.cache.tokens()
    }

    /// Make room for `extra` draft tokens in the rolling cache while preserving
    /// initial attention sinks (`0..MTP_KV_SINK_TOKENS`).
    pub fn trim_cache_for(&mut self, extra: usize, stream: &GpuStream) -> Result<(), String> {
        if let Some((sink, total_keep)) = mtp_trim_plan(
            self.cache.tokens(),
            extra,
            self.kv_window,
            MTP_KV_SINK_TOKENS,
        ) {
            self.cache.keep_sink_and_last(sink, total_keep, stream)?;
        }
        Ok(())
    }

    pub fn truncate_cache(&mut self, tokens: usize) -> Result<(), String> {
        self.cache.truncate(tokens)
    }

    pub fn cache_max_tokens(&self) -> usize {
        self.cache.max_tokens()
    }

    pub fn reset_cache(&mut self, stream: &GpuStream) -> Result<(), String> {
        self.cache = SparseKvLayerCache::new(
            self.cfg.key_length,
            self.cfg.value_length,
            self.cfg.indexer_head_size,
            self.kv_window,
            KvFormat::F16,
            stream,
        )?;
        Ok(())
    }

    /// Embed `token`, fuse `[enorm(embed), hnorm(h_prev)]` through `eh_proj`,
    /// run `attn_norm`, project `k`, `v`, and `idx_k` (with `idx_k_norm`),
    /// trim the rolling KV window if full, and append to the sparse KV cache.
    /// When `h_prev` is `None`, reads the previous step's GPU-resident
    /// `self.h_chain_dev` directly on GPU (zero host round-trip).
    fn append_kv_step_inner(
        &mut self,
        main_gguf: &GgufFile,
        h_prev: Option<&[f32]>,
        token: u32,
        stream: &GpuStream,
    ) -> Result<(DeviceBuf<f32>, DeviceBuf<f32>, DeviceBuf<u8>, usize), String> {
        let cfg = &self.cfg;
        let e = cfg.n_embd;
        let kd = cfg.key_length;
        let vd = cfg.value_length;
        let idx_dim = cfg.indexer_head_size;
        let embedding_gguf = if self.own_embedding {
            &self.gguf
        } else {
            main_gguf
        };
        let embed = nano_embedding_row(embedding_gguf, e, token)?;
        let e_norm = rms_norm_host(&embed, &self.enorm_host, cfg.rms_eps);
        if self.concat_pending {
            self.concat_done.synchronize()?;
            self.concat_pending = false;
        }
        let pinned_f32 = unsafe {
            std::slice::from_raw_parts_mut(self.concat_pinned.as_mut_ptr() as *mut f32, 2 * e)
        };
        pinned_f32[..e].copy_from_slice(&e_norm);
        if let Some(h_host) = h_prev {
            if h_host.len() != e {
                return Err(format!(
                    "MTP h_prev length {} does not match embedding width {e}",
                    h_host.len()
                ));
            }
            let h_norm = rms_norm_host(h_host, &self.hnorm_host, cfg.rms_eps);
            pinned_f32[e..2 * e].copy_from_slice(&h_norm);
            gpu::memcpy_h2d_async(
                self.concat_dev.device_ptr_mut() as *mut c_void,
                self.concat_pinned.as_ptr() as *const c_void,
                2 * e * 4,
                Some(stream),
            )?;
        } else {
            gpu::memcpy_h2d_async(
                self.concat_dev.device_ptr_mut() as *mut c_void,
                self.concat_pinned.as_ptr() as *const c_void,
                e * 4,
                Some(stream),
            )?;
            gpu::rms_norm_f32(
                &self.h_chain_dev,
                &self.hnorm_dev,
                &mut self.h_norm_tmp_dev,
                1,
                e,
                cfg.rms_eps,
                Some(stream),
            )?;
            gpu::memcpy_d2d(
                &mut self.concat_dev,
                e,
                &self.h_norm_tmp_dev,
                0,
                e,
                Some(stream),
            )?;
        }
        self.concat_done.record(Some(stream))?;
        self.concat_pending = true;
        let x_dev = qmatmul(&self.concat_dev, &self.eh_proj, e, 2 * e, stream)?;

        let attn_in = gpu_rms_norm(&x_dev, &self.attn_norm, e, cfg.rms_eps, stream)?;
        let mut attn_in_q8 = DeviceBuf::<u8>::alloc((e / 32) * 40)?;
        gpu::quantize_q8_1_f32(&attn_in, &mut attn_in_q8, e, Some(stream))?;
        let k = qmatmul_from_q8(&attn_in_q8, &self.attn_k, kd, e, stream)?;
        let v = qmatmul_from_q8(&attn_in_q8, &self.attn_v, vd, e, stream)?;
        let idx_k_raw = qmatmul_from_q8(&attn_in_q8, &self.idx_k, idx_dim, e, stream)?;
        let mut idx_k = DeviceBuf::<f32>::alloc(idx_dim)?;
        gpu::nano_sparse_layernorm_f32(
            &idx_k_raw,
            &self.idx_k_norm_w,
            &self.idx_k_norm_b,
            &mut idx_k,
            1,
            idx_dim,
            cfg.layer_norm_eps,
            Some(stream),
        )?;

        if let Some((sink, total_keep)) = mtp_trim_plan(
            self.cache.tokens(),
            1,
            self.kv_window,
            MTP_KV_SINK_TOKENS,
        ) {
            self.cache.keep_sink_and_last(sink, total_keep, stream)?;
        }
        let first_pos = self.cache.tokens();
        self.cache.append_device(&k, &v, &idx_k, stream)?;
        Ok((x_dev, attn_in, attn_in_q8, first_pos))
    }

    fn append_kv_step(
        &mut self,
        main_gguf: &GgufFile,
        h_prev: &[f32],
        token: u32,
        stream: &GpuStream,
    ) -> Result<(DeviceBuf<f32>, DeviceBuf<f32>, DeviceBuf<u8>, usize), String> {
        self.append_kv_step_inner(main_gguf, Some(h_prev), token, stream)
    }

    /// Populate only the MTP sparse KV cache (`k`, `v`, `idx_k`) for one
    /// `(h_prev, token)` pair, skipping query projection, attention, router,
    /// MoE, shared expert, and head projections.
    pub fn forward_kv_only(
        &mut self,
        main_gguf: &GgufFile,
        h_prev: &[f32],
        token: u32,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let _ = self.append_kv_step(main_gguf, h_prev, token, stream)?;
        Ok(())
    }

    /// [`Self::forward_kv_only`] for many tokens in one pass.  `h_prev` holds
    /// one row per token.  Every kernel is batch-consistent, so the stored rows
    /// equal those of single steps.
    pub fn forward_kv_batch(
        &mut self,
        main_gguf: &GgufFile,
        h_prev: &[f32],
        tokens: &[u32],
        stream: &GpuStream,
    ) -> Result<(), String> {
        const CHUNK: usize = 128;
        let e = self.cfg.n_embd;
        if h_prev.len() != tokens.len() * e {
            return Err(format!(
                "MTP KV batch has {} hidden values for {} tokens",
                h_prev.len(),
                tokens.len()
            ));
        }
        // A window smaller than the batch keeps only its newest rows.
        let skip = tokens.len().saturating_sub(self.kv_window);
        let (h_prev, tokens) = (&h_prev[skip * e..], &tokens[skip..]);
        let chunk = CHUNK.min(self.kv_window);
        for (rows, part) in h_prev.chunks(chunk * e).zip(tokens.chunks(chunk)) {
            self.append_kv_rows(main_gguf, rows, part, CHUNK, stream)?;
        }
        Ok(())
    }

    fn append_kv_rows(
        &mut self,
        main_gguf: &GgufFile,
        h_prev: &[f32],
        tokens: &[u32],
        cap: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let t = tokens.len();
        let (e, eps) = (self.cfg.n_embd, self.cfg.rms_eps);
        let (kd, vd) = (self.cfg.key_length, self.cfg.value_length);
        let idx_dim = self.cfg.indexer_head_size;
        self.trim_cache_for(t, stream)?;
        if self.concat_pending {
            self.concat_done.synchronize()?;
            self.concat_pending = false;
        }
        if self.kv_batch_pinned.is_none() {
            self.kv_batch_pinned = Some(HostPinnedBuf::alloc(cap * 2 * e * 4, false)?);
        }
        let staging = self.kv_batch_pinned.as_mut().unwrap();
        // SAFETY: the buffer holds `cap >= t` rows of `2 * e` floats and its
        // last copy was waited for above.
        let host = unsafe {
            std::slice::from_raw_parts_mut(staging.as_mut_ptr() as *mut f32, t * 2 * e)
        };
        let embedding = if self.own_embedding {
            &self.gguf
        } else {
            main_gguf
        };
        for ((dst, h), &token) in host.chunks_mut(2 * e).zip(h_prev.chunks(e)).zip(tokens) {
            let embed = nano_embedding_row(embedding, e, token)?;
            dst[..e].copy_from_slice(&rms_norm_host(&embed, &self.enorm_host, eps));
            dst[e..].copy_from_slice(&rms_norm_host(h, &self.hnorm_host, eps));
        }
        let mut concat = DeviceBuf::<f32>::alloc(t * 2 * e)?;
        gpu::memcpy_h2d_async(
            concat.as_mut_ptr() as *mut c_void,
            staging.as_ptr() as *const c_void,
            t * 2 * e * 4,
            Some(stream),
        )?;
        self.concat_done.record(Some(stream))?;
        self.concat_pending = true;

        let mut x = DeviceBuf::<f32>::alloc(t * e)?;
        quant_matmul_q8_1_consistent(&concat, &self.eh_proj, &mut x, t, e, 2 * e, stream)?;
        let mut attn_in = DeviceBuf::<f32>::alloc(t * e)?;
        gpu::rms_norm_f32(&x, &self.attn_norm, &mut attn_in, t, e, eps, Some(stream))?;
        let mut k = DeviceBuf::<f32>::alloc(t * kd)?;
        let mut v = DeviceBuf::<f32>::alloc(t * vd)?;
        let mut idx_raw = DeviceBuf::<f32>::alloc(t * idx_dim)?;
        quant_matmul_q8_1_consistent(&attn_in, &self.attn_k, &mut k, t, kd, e, stream)?;
        quant_matmul_q8_1_consistent(&attn_in, &self.attn_v, &mut v, t, vd, e, stream)?;
        quant_matmul_q8_1_consistent(&attn_in, &self.idx_k, &mut idx_raw, t, idx_dim, e, stream)?;
        let mut idx_k = DeviceBuf::<f32>::alloc(t * idx_dim)?;
        gpu::nano_sparse_layernorm_f32(
            &idx_raw,
            &self.idx_k_norm_w,
            &self.idx_k_norm_b,
            &mut idx_k,
            t,
            idx_dim,
            self.cfg.layer_norm_eps,
            Some(stream),
        )?;
        self.cache.append_device(&k, &v, &idx_k, stream)
    }

    /// One MTP forward.  `h_prev` is the target's final normalized hidden (or
    /// the previous MTP step's `shared_head_norm` output); `token` is the
    /// embedding input paired with it.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step(
        &mut self,
        gpu: &NanoGpuModel,
        main_gguf: &GgufFile,
        h_prev: &[f32],
        token: u32,
        want_logits: bool,
        stream: &GpuStream,
    ) -> Result<MtpStep, String> {
        self.forward_step_with_options(
            gpu,
            main_gguf,
            h_prev,
            token,
            want_logits,
            want_logits,
            stream,
        )
    }

    /// Fast single-sync MTP draft step keeping `h_out` resident on GPU across
    /// chained draft steps (`h_prev_host = Some(h)` on step 0, `None` on steps
    /// `1..width`).  Returns `(next_token, top2_margin)`.  `head_rows` rows of
    /// the output head are scored.  With `sampler` the token is drawn from the
    /// draft logits instead of being the most likely one.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_draft_step_gpu(
        &mut self,
        gpu: &NanoGpuModel,
        main_gguf: &GgufFile,
        h_prev_host: Option<&[f32]>,
        token: u32,
        head_rows: usize,
        sampler: Option<&mut TokenSampler>,
        stream: &GpuStream,
    ) -> Result<(u32, f32), String> {
        if self.calibration {
            return Err("calibration runs whole MTP steps".into());
        }

        let cfg = self.cfg.clone();
        let e = cfg.n_embd;
        let n_head = cfg.n_head;
        let kd = cfg.key_length;
        let vd = cfg.value_length;
        let d = cfg.moe_latent_size;
        let f = self.n_ff_exp;
        let used = cfg.n_expert_used;
        let idx_heads = cfg.indexer_n_head;
        let idx_dim = cfg.indexer_head_size;
        let top_k = cfg.indexer_top_k;

        let (x_dev, attn_in, attn_in_q8, first_pos) =
            self.append_kv_step_inner(main_gguf, h_prev_host, token, stream)?;
        let q = qmatmul_from_q8(&attn_in_q8, &self.attn_q, n_head * kd, e, stream)?;
        let n_total = self.cache.tokens();
        let indexer_active = n_total > top_k;
        let any_dense = first_pos + 1 <= top_k;

        let mut selected = DeviceBuf::<u32>::alloc(top_k)?;
        if indexer_active {
            let mut q_norm = DeviceBuf::<f32>::alloc(e)?;
            gpu::nano_sparse_layernorm_f32(
                &attn_in,
                &self.idx_q_norm_w,
                &self.idx_q_norm_b,
                &mut q_norm,
                1,
                e,
                cfg.layer_norm_eps,
                Some(stream),
            )?;
            let iq = qmatmul(&q_norm, &self.idx_q_b, idx_heads * idx_dim, e, stream)?;
            let mut iw = DeviceBuf::<f32>::alloc(idx_heads)?;
            gpu::matmul_f32(
                &attn_in,
                &self.idx_proj,
                &mut iw,
                1,
                idx_heads,
                e,
                Some(stream),
            )?;
            let mut scores = DeviceBuf::<f32>::alloc(n_total)?;
            gpu::nano_sparse_indexer_scores_f32(
                &iq,
                &iw,
                self.cache.idx_table(),
                &mut scores,
                1,
                n_total,
                n_total,
                self.cache.chunk_size(),
                self.indexer_scale,
                Some(stream),
            )?;
            if first_pos + 1 > PREFILTER_MIN_CONTEXT {
                let mut candidate_keys = DeviceBuf::<u64>::alloc(PREFILTER_MAX_CANDIDATES)?;
                gpu::nano_sparse_topk_prefilter_f32(
                    &scores,
                    None,
                    n_total,
                    &mut candidate_keys,
                    PREFILTER_MAX_CANDIDATES,
                    &mut selected,
                    1,
                    n_total,
                    top_k,
                    PREFILTER_STRIDE,
                    None,
                    Some(stream),
                )?;
            } else {
                gpu::nano_sparse_topk_f32(
                    &scores,
                    None,
                    n_total,
                    &mut selected,
                    1,
                    n_total,
                    top_k,
                    Some(stream),
                )?;
            }
        }
        if any_dense {
            gpu::nano_sparse_fill_dense_indices_u32(
                None,
                n_total,
                &mut selected,
                1,
                top_k,
                top_k,
                Some(stream),
            )?;
        }
        let mut attn_out = DeviceBuf::<f32>::alloc(n_head * vd)?;
        gpu::nano_sparse_attention_f32(
            &q,
            &selected,
            None,
            n_total.min(top_k),
            self.cache.k_table(),
            self.cache.v_table(),
            &mut attn_out,
            1,
            n_head,
            top_k,
            self.cache.chunk_size(),
            self.attention_scale,
            Some(stream),
        )?;
        let attn_update = qmatmul(&attn_out, &self.attn_output, e, n_head * vd, stream)?;
        let mut residual = DeviceBuf::<f32>::alloc(e)?;
        gpu::memcpy_d2d(&mut residual, 0, &x_dev, 0, e, Some(stream))?;
        gpu::add_inplace_f32(&mut residual, &attn_update, Some(stream))?;

        let ffn_in = gpu_rms_norm(&residual, &self.ffn_norm, e, cfg.rms_eps, stream)?;
        let routed_in = gpu_rms_norm(&x_dev, &self.ffn_pre_exp_norm, e, cfg.rms_eps, stream)?;

        gpu::nano_moe_router_split_f32(
            &routed_in,
            &self.gate,
            &self.bias,
            &mut self.router_logits_dev,
            &mut self.router_probs_dev,
            &mut self.topk_probs_dev,
            &mut self.topk_ids_dev,
            e,
            self.n_expert_router,
            used,
            cfg.router_bias_on_logits,
            Some(stream),
        )?;
        // Compute combine weights directly on GPU (eliminates mid-step sync!)
        // and copy topk_ids asynchronously for end-of-step accounting.
        gpu::nano_mtp_combine_weights_f32(
            &self.topk_probs_dev,
            &mut self.weights_dev,
            used,
            cfg.expert_weights_norm,
            cfg.expert_weights_scale,
            Some(stream),
        )?;
        gpu::memcpy_d2h_async(
            self.topk_ids_pinned.as_mut_ptr() as *mut c_void,
            self.topk_ids_dev.device_ptr() as *const c_void,
            used * 4,
            Some(stream),
        )?;

        let latent = qmatmul(&routed_in, &self.latent_down, d, e, stream)?;
        let mut up_out = DeviceBuf::<f32>::alloc(used * f)?;
        gpu::nano_mtp_mxfp4_expert_dot_f32(
            &latent,
            &self.up_table,
            &self.topk_ids_dev,
            &mut up_out,
            used,
            f,
            d / 32,
            true,
            0,
            Some(stream),
        )?;
        let mut down_out = DeviceBuf::<f32>::alloc(used * d)?;
        gpu::nano_mtp_mxfp4_expert_dot_f32(
            &up_out,
            &self.down_table,
            &self.topk_ids_dev,
            &mut down_out,
            used,
            d,
            f / 32,
            false,
            f,
            Some(stream),
        )?;
        let mut routed_result = DeviceBuf::<f32>::alloc(d)?;
        gpu::nano_moe_combine_f32(
            &down_out,
            &self.weights_dev,
            &mut routed_result,
            used,
            d,
            Some(stream),
        )?;
        let routed_normed = gpu_rms_norm(&routed_result, &self.routed_norm, d, cfg.rms_eps, stream)?;
        let latent_up = qmatmul(&routed_normed, &self.latent_up, e, d, stream)?;

        let shared_up = qmatmul(&ffn_in, &self.up_shexp, f, e, stream)?;
        let mut q8_act = DeviceBuf::<u8>::alloc((f / 32) * 40)?;
        gpu::nano_relu_sqr_q8_1_f32(&shared_up, &mut q8_act, f, Some(stream))?;
        let mut shared_down = DeviceBuf::<f32>::alloc(e)?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &q8_act,
            &self.down_shexp.data,
            &mut shared_down,
            self.down_shexp.exec_type,
            1,
            e,
            f,
            Some(stream),
        )?;
        gpu::add_inplace_f32(&mut shared_down, &latent_up, Some(stream))?;
        gpu::add_inplace_f32(&mut residual, &shared_down, Some(stream))?;

        gpu::rms_norm_f32(
            &residual,
            &self.shared_head_norm,
            &mut self.h_chain_dev,
            1,
            e,
            cfg.rms_eps,
            Some(stream),
        )?;
        let head = self.own_output_matrix.as_ref().unwrap_or(&gpu.output);
        let rows = head_rows.clamp(1, cfg.n_vocab);
        let logits_dev = qmatmul(&self.h_chain_dev, head, rows, e, stream)?;
        gpu::nano_mtp_argmax_top2_f32(
            &logits_dev,
            &mut self.next_idx_dev,
            &mut self.margin_dev,
            Some(stream),
        )?;
        gpu::memcpy_d2h_async(
            self.next_idx_pinned.as_mut_ptr() as *mut c_void,
            self.next_idx_dev.device_ptr(),
            4,
            Some(stream),
        )?;
        gpu::memcpy_d2h_async(
            self.margin_pinned.as_mut_ptr() as *mut c_void,
            self.margin_dev.device_ptr(),
            4,
            Some(stream),
        )?;
        let window = sampler.as_ref().and_then(|s| s.window());
        if let Some(window) = window {
            let short = match self.shortlist.as_mut() {
                Some(short) => short,
                None => self.shortlist.insert(Shortlist::new(1)?),
            };
            short.launch(&logits_dev, &self.next_idx_dev, 1, rows, window, stream)?;
        }
        // Single stream sync for the entire draft step!
        stream.sync()?;
        self.concat_pending = false;

        let router_ids = unsafe {
            std::slice::from_raw_parts(self.topk_ids_pinned.as_ptr() as *const u32, used)
        };
        for &slot in router_ids {
            if let Some(&id) = self.expert_ids.get(slot as usize) {
                if (id as usize) < self.expert_selection_counts.len() {
                    self.expert_selection_counts[id as usize] += 1;
                }
            }
        }
        self.calls += 1;

        let short = window.and_then(|_| self.shortlist.as_ref()?.row(0));
        let next_id = match (sampler, short) {
            (None, _) => unsafe { *(self.next_idx_pinned.as_ptr() as *const i32) as u32 },
            (Some(sampler), Some(candidates)) => sampler.sample_candidates(candidates)?,
            (Some(sampler), None) => {
                let host = match self.logits_pinned.as_mut() {
                    Some(host) => host,
                    None => self
                        .logits_pinned
                        .insert(HostPinnedBuf::alloc(cfg.n_vocab * 4, false)?),
                };
                gpu::memcpy_d2h_async(
                    host.as_mut_ptr() as *mut c_void,
                    logits_dev.device_ptr() as *const c_void,
                    rows * 4,
                    Some(stream),
                )?;
                stream.sync()?;
                // SAFETY: the buffer holds `n_vocab >= rows` floats and the
                // copy has ended.
                sampler.sample_logits(unsafe {
                    std::slice::from_raw_parts(host.as_ptr() as *const f32, rows)
                })?
            }
        };
        let margin = unsafe { *(self.margin_pinned.as_ptr() as *const f32) };
        Ok((next_id, margin))
    }

    /// Like [`Self::forward_step`], allowing greedy `next_token` via GPU
    /// `argmax_f32` without copying the full vocab logits back to host.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_with_options(
        &mut self,
        gpu: &NanoGpuModel,
        main_gguf: &GgufFile,
        h_prev: &[f32],
        token: u32,
        want_logits: bool,
        want_next: bool,
        stream: &GpuStream,
    ) -> Result<MtpStep, String> {
        let cfg = self.cfg.clone();
        let e = cfg.n_embd;
        let n_head = cfg.n_head;
        let kd = cfg.key_length;
        let vd = cfg.value_length;
        let d = cfg.moe_latent_size;
        let f = self.n_ff_exp;
        let used = cfg.n_expert_used;
        let idx_heads = cfg.indexer_n_head;
        let idx_dim = cfg.indexer_head_size;
        let top_k = cfg.indexer_top_k;
        let layer = self.layer;

        let (x_dev, attn_in, attn_in_q8, first_pos) =
            self.append_kv_step(main_gguf, h_prev, token, stream)?;
        let q = qmatmul_from_q8(&attn_in_q8, &self.attn_q, n_head * kd, e, stream)?;
        let n_total = self.cache.tokens();
        let indexer_active = n_total > top_k;
        let any_dense = first_pos + 1 <= top_k;

        let mut selected = DeviceBuf::<u32>::alloc(top_k)?;
        if indexer_active {
            let mut q_norm = DeviceBuf::<f32>::alloc(e)?;
            gpu::nano_sparse_layernorm_f32(
                &attn_in,
                &self.idx_q_norm_w,
                &self.idx_q_norm_b,
                &mut q_norm,
                1,
                e,
                cfg.layer_norm_eps,
                Some(stream),
            )?;
            let iq = qmatmul(&q_norm, &self.idx_q_b, idx_heads * idx_dim, e, stream)?;
            let mut iw = DeviceBuf::<f32>::alloc(idx_heads)?;
            gpu::matmul_f32(
                &attn_in,
                &self.idx_proj,
                &mut iw,
                1,
                idx_heads,
                e,
                Some(stream),
            )?;
            let mut scores = DeviceBuf::<f32>::alloc(n_total)?;
            gpu::nano_sparse_indexer_scores_f32(
                &iq,
                &iw,
                self.cache.idx_table(),
                &mut scores,
                1,
                n_total,
                n_total,
                self.cache.chunk_size(),
                self.indexer_scale,
                Some(stream),
            )?;
            if first_pos + 1 > PREFILTER_MIN_CONTEXT {
                let mut candidate_keys = DeviceBuf::<u64>::alloc(PREFILTER_MAX_CANDIDATES)?;
                gpu::nano_sparse_topk_prefilter_f32(
                    &scores,
                    None,
                    n_total,
                    &mut candidate_keys,
                    PREFILTER_MAX_CANDIDATES,
                    &mut selected,
                    1,
                    n_total,
                    top_k,
                    PREFILTER_STRIDE,
                    None,
                    Some(stream),
                )?;
            } else {
                gpu::nano_sparse_topk_f32(
                    &scores,
                    None,
                    n_total,
                    &mut selected,
                    1,
                    n_total,
                    top_k,
                    Some(stream),
                )?;
            }
        }
        if any_dense {
            gpu::nano_sparse_fill_dense_indices_u32(
                None,
                n_total,
                &mut selected,
                1,
                top_k,
                top_k,
                Some(stream),
            )?;
        }
        let mut attn_out = DeviceBuf::<f32>::alloc(n_head * vd)?;
        gpu::nano_sparse_attention_f32(
            &q,
            &selected,
            None,
            n_total.min(top_k),
            self.cache.k_table(),
            self.cache.v_table(),
            &mut attn_out,
            1,
            n_head,
            top_k,
            self.cache.chunk_size(),
            self.attention_scale,
            Some(stream),
        )?;
        let attn_update = qmatmul(&attn_out, &self.attn_output, e, n_head * vd, stream)?;
        let mut residual = DeviceBuf::<f32>::alloc(e)?;
        gpu::memcpy_d2d(&mut residual, 0, &x_dev, 0, e, Some(stream))?;
        gpu::add_inplace_f32(&mut residual, &attn_update, Some(stream))?;

        // MoE: shared input is ffn_norm(residual), routed input is
        // ffn_pre_exp_norm(pre-attention x).
        let ffn_in = gpu_rms_norm(&residual, &self.ffn_norm, e, cfg.rms_eps, stream)?;
        let routed_in = gpu_rms_norm(&x_dev, &self.ffn_pre_exp_norm, e, cfg.rms_eps, stream)?;

        gpu::nano_moe_router_split_f32(
            &routed_in,
            &self.gate,
            &self.bias,
            &mut self.router_logits_dev,
            &mut self.router_probs_dev,
            &mut self.topk_probs_dev,
            &mut self.topk_ids_dev,
            e,
            self.n_expert_router,
            used,
            cfg.router_bias_on_logits,
            Some(stream),
        )?;
        gpu::memcpy_d2h_async(
            self.topk_probs_pinned.as_mut_ptr() as *mut c_void,
            self.topk_probs_dev.device_ptr() as *const c_void,
            used * 4,
            Some(stream),
        )?;
        gpu::memcpy_d2h_async(
            self.topk_ids_pinned.as_mut_ptr() as *mut c_void,
            self.topk_ids_dev.device_ptr() as *const c_void,
            used * 4,
            Some(stream),
        )?;
        stream.sync()?;
        let raw_probs = unsafe {
            std::slice::from_raw_parts(self.topk_probs_pinned.as_ptr() as *const f32, used)
        };
        let router_ids = unsafe {
            std::slice::from_raw_parts(self.topk_ids_pinned.as_ptr() as *const u32, used)
        }
        .to_vec();
        let selected_original: Vec<u32> = if self.calibration {
            router_ids.clone()
        } else {
            router_ids
                .iter()
                .map(|&slot| {
                    self.expert_ids
                        .get(slot as usize)
                        .copied()
                        .ok_or_else(|| format!("MTP router slot {slot} is outside resident list"))
                })
                .collect::<Result<Vec<_>, String>>()?
        };
        for &id in &selected_original {
            if (id as usize) < self.expert_selection_counts.len() {
                self.expert_selection_counts[id as usize] += 1;
            }
        }
        self.calls += 1;
        let weights = combine_weights(&cfg, raw_probs);
        unsafe {
            std::ptr::copy_nonoverlapping(
                weights.as_ptr() as *const u8,
                self.weights_pinned.as_mut_ptr(),
                used * 4,
            );
        }
        gpu::memcpy_h2d_async(
            self.weights_dev.device_ptr_mut() as *mut c_void,
            self.weights_pinned.as_ptr() as *const c_void,
            used * 4,
            Some(stream),
        )?;

        if self.calibration {
            let n_expert_total = self.n_expert_total;
            let up_expert_bytes = self.up_expert_bytes;
            let down_expert_bytes = self.down_expert_bytes;
            let Self {
                gguf,
                expert_up,
                expert_down,
                up_table,
                down_table,
                calib_host_up,
                calib_host_down,
                ..
            } = self;
            let up_name = format!("blk.{layer}.ffn_up_exps.weight");
            let down_name = format!("blk.{layer}.ffn_down_exps.weight");
            let up_info = gguf.tensor_info(&up_name)?;
            let down_info = gguf.tensor_info(&down_name)?;
            let up_raw = gguf.tensor_bytes(up_info);
            let down_raw = gguf.tensor_bytes(down_info);
            let mut up_ptrs = vec![0u64; up_table.len()];
            let mut down_ptrs = vec![0u64; down_table.len()];
            for (slot, &id) in router_ids.iter().enumerate() {
                let id = id as usize;
                if id >= n_expert_total {
                    return Err(format!("MTP router returned out-of-range expert {id}"));
                }
                let src = id * up_expert_bytes;
                calib_host_up[slot * up_expert_bytes..(slot + 1) * up_expert_bytes]
                    .copy_from_slice(&up_raw[src..src + up_expert_bytes]);
                let src = id * down_expert_bytes;
                calib_host_down[slot * down_expert_bytes..(slot + 1) * down_expert_bytes]
                    .copy_from_slice(&down_raw[src..src + down_expert_bytes]);
                up_ptrs[id] = expert_up.device_ptr() as u64 + (slot * up_expert_bytes) as u64;
                down_ptrs[id] = expert_down.device_ptr() as u64 + (slot * down_expert_bytes) as u64;
            }
            expert_up.copy_from_host(calib_host_up, Some(stream))?;
            expert_down.copy_from_host(calib_host_down, Some(stream))?;
            up_table.copy_from_host(&up_ptrs, Some(stream))?;
            down_table.copy_from_host(&down_ptrs, Some(stream))?;
        }
        let kernel_ids = &self.topk_ids_dev;

        let latent = qmatmul(&routed_in, &self.latent_down, d, e, stream)?;
        let mut up_out = DeviceBuf::<f32>::alloc(used * f)?;
        gpu::nano_mtp_mxfp4_expert_dot_f32(
            &latent,
            &self.up_table,
            kernel_ids,
            &mut up_out,
            used,
            f,
            d / 32,
            true,
            0,
            Some(stream),
        )?;
        let mut down_out = DeviceBuf::<f32>::alloc(used * d)?;
        gpu::nano_mtp_mxfp4_expert_dot_f32(
            &up_out,
            &self.down_table,
            kernel_ids,
            &mut down_out,
            used,
            d,
            f / 32,
            false,
            f,
            Some(stream),
        )?;
        let mut routed_result = DeviceBuf::<f32>::alloc(d)?;
        gpu::nano_moe_combine_f32(
            &down_out,
            &self.weights_dev,
            &mut routed_result,
            used,
            d,
            Some(stream),
        )?;
        let routed_normed = gpu_rms_norm(&routed_result, &self.routed_norm, d, cfg.rms_eps, stream)?;
        let latent_up = qmatmul(&routed_normed, &self.latent_up, e, d, stream)?;

        // Shared expert on ffn_in.
        let shared_up = qmatmul(&ffn_in, &self.up_shexp, f, e, stream)?;
        let mut q8_act = DeviceBuf::<u8>::alloc((f / 32) * 40)?;
        gpu::nano_relu_sqr_q8_1_f32(&shared_up, &mut q8_act, f, Some(stream))?;
        let mut shared_down = DeviceBuf::<f32>::alloc(e)?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &q8_act,
            &self.down_shexp.data,
            &mut shared_down,
            self.down_shexp.exec_type,
            1,
            e,
            f,
            Some(stream),
        )?;
        gpu::add_inplace_f32(&mut shared_down, &latent_up, Some(stream))?;
        gpu::add_inplace_f32(&mut residual, &shared_down, Some(stream))?;

        let h_out = gpu_rms_norm(&residual, &self.shared_head_norm, e, cfg.rms_eps, stream)?;

        let (hidden, logits, next_token) = if want_logits || want_next {
            let logits_dev = if let Some(own) = self.own_output_matrix.as_ref() {
                qmatmul(&h_out, own, cfg.n_vocab, e, stream)?
            } else {
                gpu.output_logits(&h_out, 1, stream)?
            };
            gpu::memcpy_d2h_async(
                self.hidden_pinned.as_mut_ptr() as *mut c_void,
                h_out.device_ptr(),
                e * 4,
                Some(stream),
            )?;
            if want_logits {
                let logits = logits_dev.to_vec(Some(stream))?;
                let hidden = unsafe {
                    std::slice::from_raw_parts(self.hidden_pinned.as_ptr() as *const f32, e)
                }
                .to_vec();
                let mut best = 0usize;
                for (i, &v) in logits.iter().enumerate() {
                    if v > logits[best] {
                        best = i;
                    }
                }
                (hidden, Some(logits), Some(best as u32))
            } else {
                gpu::argmax_f32(&logits_dev, &mut self.next_idx_dev, Some(stream))?;
                gpu::memcpy_d2h_async(
                    self.next_idx_pinned.as_mut_ptr() as *mut c_void,
                    self.next_idx_dev.device_ptr(),
                    4,
                    Some(stream),
                )?;
                stream.sync()?;
                self.concat_pending = false;
                let hidden = unsafe {
                    std::slice::from_raw_parts(self.hidden_pinned.as_ptr() as *const f32, e)
                }
                .to_vec();
                let next_id = unsafe { *(self.next_idx_pinned.as_ptr() as *const i32) } as u32;
                (hidden, None, Some(next_id))
            }
        } else {
            gpu::memcpy_d2h_async(
                self.hidden_pinned.as_mut_ptr() as *mut c_void,
                h_out.device_ptr(),
                e * 4,
                Some(stream),
            )?;
            stream.sync()?;
            let hidden = unsafe {
                std::slice::from_raw_parts(self.hidden_pinned.as_ptr() as *const f32, e)
            }
            .to_vec();
            (hidden, None, None)
        };
        Ok(MtpStep {
            hidden,
            logits,
            next_token,
            selected: selected_original,
        })
    }
}

/// Local helper to keep the output-shape check readable.
struct LookupOutput;
impl LookupOutput {
    fn check(m: &GpuQuantMatrix, n_vocab: usize, e: usize) -> Result<(), String> {
        if m.rows != n_vocab || m.cols != e {
            return Err(format!(
                "MTP output.weight: expected [{n_vocab} x {e}], got [{} x {}]",
                m.rows, m.cols
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_kv_window_matches_sparse_chunk() {
        assert_eq!(MtpLoadOptions::default().kv_tokens, 4096);
    }

    #[test]
    fn trim_plan_preserves_sinks_and_guarantees_room_for_extra() {
        assert_eq!(mtp_trim_plan(4092, 4, 4096, MTP_KV_SINK_TOKENS), None);
        assert_eq!(
            mtp_trim_plan(4093, 4, 4096, MTP_KV_SINK_TOKENS),
            Some((4, 2048))
        );
        assert_eq!(
            mtp_trim_plan(4096, 1, 4096, MTP_KV_SINK_TOKENS),
            Some((4, 2048))
        );
        assert_eq!(mtp_trim_plan(4, 3, 4, MTP_KV_SINK_TOKENS), Some((1, 1)));
        assert_eq!(mtp_trim_plan(1, 1, 1, MTP_KV_SINK_TOKENS), Some((0, 0)));
    }

    #[test]
    fn vram_estimate_matches_measured_tiers_and_fallback_ladder() {
        assert_eq!(estimate_mtp_vram_bytes(512, 4096, false), 1_805_252_608);
        assert_eq!(estimate_mtp_vram_bytes(256, 4096, false), 946_467_840);
        assert_eq!(estimate_mtp_vram_bytes(128, 4096, false), 517_075_456);
        assert_eq!(mtp_expert_fallback_candidates(512), vec![512, 256, 128]);
        assert_eq!(choose_mtp_expert_tier(512, 2 * (1 << 30), 4096, false), 512);
        assert_eq!(choose_mtp_expert_tier(512, 1_200_000_000, 4096, false), 256);
        assert_eq!(choose_mtp_expert_tier(512, 700_000_000, 4096, false), 128);
        assert_eq!(choose_mtp_expert_tier(512, 100_000_000, 4096, false), 128);
    }
}
