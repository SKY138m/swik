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

use std::path::Path;

use crate::gguf::{GgmlType, GgufFile};
use crate::glimmer_gpu::GpuQuantMatrix;
use crate::gpu::{self, DeviceBuf, GpuStream};
use crate::nano::config::{KvFormat, NanoConfig};
use crate::nano::sparse::{
    PREFILTER_MAX_CANDIDATES, PREFILTER_MIN_CONTEXT, PREFILTER_STRIDE,
};
use crate::nano_gpu::{NanoGpuModel, nano_embedding_row, quant_matmul_q8_1_consistent};
use crate::nano_sparse::SparseKvLayerCache;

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
            kv_tokens: 512,
            own_embedding: false,
            own_output: false,
        }
    }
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
    // optional own head
    own_output_matrix: Option<GpuQuantMatrix>,
    pub own_head_bytes: u64,
}

fn load_vec(gguf: &GgufFile, name: &str, stream: &GpuStream) -> Result<DeviceBuf<f32>, String> {
    let (_, values) = crate::tensor::load_tensor_f32(gguf, name)?;
    DeviceBuf::from_slice(&values, Some(stream))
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
        let idx_proj = DeviceBuf::from_slice(&idx_proj, Some(stream))?;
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
                (0..used as u32).collect::<Vec<_>>()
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
        let mut gate_t = vec![0.0f32; gate_rows.len()];
        for expert in 0..n_expert_router {
            for j in 0..e {
                gate_t[j * n_expert_router + expert] = gate_rows[expert * e + j];
            }
        }
        let gate = DeviceBuf::from_slice(&gate_t, Some(stream))?;
        let bias = DeviceBuf::from_slice(&bias_rows, Some(stream))?;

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
        let expert_up = DeviceBuf::from_slice(&host_up, Some(stream))?;
        let expert_down = DeviceBuf::from_slice(&host_down, Some(stream))?;
        stream.sync()?;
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
        let up_table = DeviceBuf::from_slice(&up_ptrs, Some(stream))?;
        let down_table = DeviceBuf::from_slice(&down_ptrs, Some(stream))?;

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

    /// Make room for `extra` draft tokens in the rolling cache.  The cache is
    /// trimmed to its newer half once, before a speculative round, so the
    /// caller can compute accepted-cache lengths from a stable starting point.
    pub fn trim_cache_for(&mut self, extra: usize, stream: &GpuStream) -> Result<(), String> {
        if self.cache.tokens() + extra > self.kv_window {
            let keep = if self.kv_window > 1 {
                self.kv_window / 2
            } else {
                0
            };
            self.cache.keep_last(keep.min(self.cache.tokens()), stream)?;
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
        if h_prev.len() != e {
            return Err(format!(
                "MTP h_prev length {} does not match embedding width {e}",
                h_prev.len()
            ));
        }
        let embedding_gguf = if self.own_embedding {
            &self.gguf
        } else {
            main_gguf
        };
        let embed = nano_embedding_row(embedding_gguf, e, token)?;

        let e_norm = rms_norm_host(&embed, &self.enorm_host, cfg.rms_eps);
        let h_norm = rms_norm_host(h_prev, &self.hnorm_host, cfg.rms_eps);
        let mut concat = Vec::with_capacity(2 * e);
        concat.extend_from_slice(&e_norm);
        concat.extend_from_slice(&h_norm);
        let concat_dev = DeviceBuf::from_slice(&concat, Some(stream))?;
        let x_dev = qmatmul(&concat_dev, &self.eh_proj, e, 2 * e, stream)?;

        // Sparse attention on the MTP block.
        let attn_in = gpu_rms_norm(&x_dev, &self.attn_norm, e, cfg.rms_eps, stream)?;
        let q = qmatmul(&attn_in, &self.attn_q, n_head * kd, e, stream)?;
        let k = qmatmul(&attn_in, &self.attn_k, kd, e, stream)?;
        let v = qmatmul(&attn_in, &self.attn_v, vd, e, stream)?;
        let idx_k_raw = qmatmul(&attn_in, &self.idx_k, idx_dim, e, stream)?;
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

        if self.cache.tokens() >= self.kv_window {
            if self.kv_window <= 1 {
                self.cache.truncate(0)?;
            } else {
                self.cache.keep_last(self.kv_window / 2, stream)?;
            }
        }
        let first_pos = self.cache.tokens();
        self.cache.append_device(&k, &v, &idx_k, stream)?;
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

        let mut probs_dev = DeviceBuf::<f32>::alloc(used)?;
        let mut ids_dev = DeviceBuf::<u32>::alloc(used)?;
        gpu::nano_moe_router_batch_f32(
            &routed_in,
            &self.gate,
            &self.bias,
            &mut probs_dev,
            &mut ids_dev,
            1,
            e,
            self.n_expert_router,
            used,
            cfg.router_bias_on_logits,
            Some(stream),
        )?;
        let raw_probs = probs_dev.to_vec(Some(stream))?;
        let router_ids = ids_dev.to_vec(Some(stream))?;
        if router_ids.len() != used || raw_probs.len() != used {
            return Err("MTP router returned the wrong number of experts".into());
        }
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
        let weights = combine_weights(&cfg, &raw_probs);
        let weights_dev = DeviceBuf::from_slice(&weights, Some(stream))?;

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
        let kernel_ids = &ids_dev;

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
            &weights_dev,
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
        let hidden = h_out.to_vec(Some(stream))?;

        let (logits, next_token) = if want_logits {
            let logits_dev = if let Some(own) = self.own_output_matrix.as_ref() {
                qmatmul(&h_out, own, cfg.n_vocab, e, stream)?
            } else {
                gpu.output_logits(&h_out, 1, stream)?
            };
            let logits = logits_dev.to_vec(Some(stream))?;
            let mut best = 0usize;
            for (i, &v) in logits.iter().enumerate() {
                if v > logits[best] {
                    best = i;
                }
            }
            (Some(logits), Some(best as u32))
        } else {
            (None, None)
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
