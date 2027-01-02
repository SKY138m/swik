//! Full NemoChonk (Nano) GPU model.
//!
//! The model runs one token at a time through the 40 layers in the same order
//! as `NanoCpuModel::forward_token`:
//!
//! * read the attention input from the three streams;
//! * for MoE layers, read the pre-attention router/latent shortcut;
//! * run GDP or sparse attention and write the update into the streams;
//! * for dense FFN layers run the Q8_1 dense path, and for MoE layers read the
//!   post-attention FFN input, run the routed/shared expert layer and write the
//!   update back;
//! * read the final streams, run the output layer and sample greedily.
//!
//! Routed experts use the CPU integer rules and per-layer slot address tables
//! through [`crate::nano_moe::NanoMoeModel`].  The remaining projections use
//! the existing Q8_1 GPU path; the KL check reports how much that path
//! contributes relative to llama.cpp.

use std::time::Instant;

use crate::gpu::{self, DeviceBuf, GpuEvent, GpuStream, HostMail, HostPinnedBuf};
use crate::nano::config::{NanoConfig, GDP_HOUSEHOLDER_COUNT};
use crate::nano::cpu::NanoCpuModel;
use crate::nano_gdp::{GdpLayerState, GdpVerifyPlan, NanoGdpModel};
use crate::nano_gpu::{
    NanoGpuModel, NanoNormed, NanoReadKind, NanoUpdate, NanoWrite, nano_embedding_row,
};
use crate::nano_moe::{BatchMoeTimings, MoeTimings, NanoMoeModel, OverlapTimings};
use crate::sampling::{SampledDist, TokenSampler};
use crate::shortlist::Shortlist;
use crate::nano_chain::Chain;
use crate::mtp_profile;
use crate::nano_mtp::NanoMtpModel;
use crate::nano_profile;
use crate::nano_sparse::{NanoSparseModel, SparseKvCache};
use crate::warehouse::WarehouseConfig;

/// Pinned embedding staging, reused from token to token: pinning host memory
/// takes longer than most kernels.  `event` ends the latest copy.
struct StreamUpload {
    host: HostPinnedBuf,
    event: GpuEvent,
}

impl StreamUpload {
    fn new(values: usize) -> Result<Self, String> {
        Ok(Self {
            host: HostPinnedBuf::alloc(values * std::mem::size_of::<f32>(), false)?,
            event: GpuEvent::new()?,
        })
    }

    /// Embeddings of `tokens`, repeated for every hyper-connection stream.
    fn upload(
        &mut self,
        cpu: &NanoCpuModel,
        tokens: &[u32],
        n_stream: usize,
        n_embd: usize,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let n_values = tokens.len() * n_stream * n_embd;
        let bytes = n_values * std::mem::size_of::<f32>();
        if self.host.len() < bytes {
            *self = Self::new(n_values)?;
        } else {
            // Long over, unless the last token asked for no result.
            self.event.synchronize()?;
        }
        let values = unsafe {
            std::slice::from_raw_parts_mut(self.host.as_mut_ptr() as *mut f32, n_values)
        };
        for (&token, rows) in tokens.iter().zip(values.chunks_exact_mut(n_stream * n_embd)) {
            let emb = nano_embedding_row(&cpu.gguf, n_embd, token)?;
            for row in rows.chunks_exact_mut(n_embd) {
                row.copy_from_slice(&emb);
            }
        }
        let mut streams = DeviceBuf::<f32>::alloc(n_values)?;
        gpu::memcpy_h2d_async(
            streams.as_mut_ptr() as *mut std::ffi::c_void,
            self.host.as_ptr() as *const std::ffi::c_void,
            bytes,
            Some(stream),
        )?;
        if let Err(e) = self.event.record(Some(stream)) {
            let _ = stream.sync();
            return Err(e);
        }
        Ok(streams)
    }
}

impl Drop for StreamUpload {
    fn drop(&mut self) {
        let _ = self.event.synchronize();
    }
}

/// Host memory for what one decoded token sends and gets back.
struct TokenIo {
    upload: StreamUpload,
    hidden: HostMail,
    next_idx: HostPinnedBuf,
}

/// Wall-clock breakdown of one token, in seconds.
///
/// The buckets partition the whole token: `other_s` is the residual after the
/// named phases, so the sum equals `total_s` up to floating-point rounding.
/// `router_s` includes the pre-attention shortcut read.  `copy_s` is expert
/// H2D copying plus the address-table update and its synchronization.
/// `experts_s` includes latent down/up, routed expert up/down, combine,
/// routed norm, the shared expert, and the MoE FFN stream read/write.
/// `gdp_s` and `attention_s` include the layer's stream read, mixer and write.
/// `output_s` includes the final stream read, output projection and argmax or
/// logits copy.  Timing mode inserts device synchronization at phase
/// boundaries; without it the buckets are not populated.
#[derive(Clone, Copy, Debug, Default)]
pub struct FullTimings {
    pub gdp_s: f64,
    pub attention_s: f64,
    pub router_s: f64,
    pub copy_s: f64,
    pub experts_s: f64,
    pub output_s: f64,
    pub other_s: f64,
    pub total_s: f64,
    /// CPU/GPU overlap timeline (not part of `accounted()`, which
    /// keeps the original phase buckets disjoint).
    pub overlap: OverlapTimings,
}

impl FullTimings {
    pub fn accounted(&self) -> f64 {
        self.gdp_s
            + self.attention_s
            + self.router_s
            + self.copy_s
            + self.experts_s
            + self.output_s
            + self.other_s
    }

    pub fn add_moe(&mut self, moe: MoeTimings) {
        self.router_s += moe.router_s;
        self.copy_s += moe.copy_s;
        self.experts_s += moe.expert_s;
    }
}

/// One token step result.
pub struct FullStep {
    /// Greedy next token when the caller asked for it.
    pub next_token: Option<u32>,
    /// Vocab logits when the caller asked for them.
    pub logits: Option<Vec<f32>>,
    /// Final normalized hidden state of the last processed token when the
    /// caller asked for next-token/logit output.  MTP consumes this row.
    pub hidden: Option<Vec<f32>>,
    pub timings: FullTimings,
}

/// Most tokens per verify batch unless a wider one was prepared.
pub const VERIFY_MAX_TOKENS: usize = 8;
/// Most tokens per verify batch after [`NanoFullModel::prepare_wide_verify`].
pub const VERIFY_LIMIT: usize = 32;

/// Tentative result of a verification batch.  The real GDP state and
/// model position have not advanced yet; call [`NanoFullModel::commit_verify`]
/// with the accepted prefix, or drop it and roll the sparse caches back.
pub struct FullVerifyPlan {
    pub tokens: usize,
    pub hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub argmax_ids: Vec<u32>,
    pub start_pos: usize,
    pub timings: FullTimings,
    plans: Vec<Option<GdpVerifyPlan>>,
}

struct FullVerifyRuntime {
    argmax_dev: DeviceBuf<i32>,
    streams_pinned: HostPinnedBuf,
    hidden: HostMail,
    argmax_pinned: HostPinnedBuf,
    /// Verified logits, allocated by the first call that needs them.
    logits_pinned: Option<HostPinnedBuf>,
    /// Tokens a sampler may pick, allocated the same way.
    shortlist: Option<Shortlist>,
    /// The latest verification filled `shortlist`; rows that did not fit are
    /// in `logits_pinned`.
    short: bool,
}

/// What the host keeps of the verified logits.
#[derive(Clone, Copy, PartialEq)]
enum KeepLogits {
    No,
    /// Tokens at most this far below the best one of their row.
    Window(f32),
    All,
}

/// Recurrent and KV-cache state of one sequence.
pub struct NanoFullState {
    pub gdp: Vec<Option<GdpLayerState>>,
    pub kv: SparseKvCache,
    pub pos: usize,
}

impl NanoFullState {
    pub fn new(
        cfg: &NanoConfig,
        max_tokens: usize,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        Self::new_with_mode(cfg, max_tokens, false, stream)
    }

    pub fn new_external(
        cfg: &NanoConfig,
        max_tokens: usize,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        Self::new_with_mode(cfg, max_tokens, true, stream)
    }

    fn new_with_mode(
        cfg: &NanoConfig,
        max_tokens: usize,
        external_kv: bool,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        if max_tokens == 0 {
            return Err("max_tokens must be positive".into());
        }
        let h = cfg.ssm_group_count;
        let d = cfg.ssm_state_size;
        let dv = cfg.ssm_inner_size / h;
        let r = GDP_HOUSEHOLDER_COUNT;
        let kernel = cfg.ssm_conv_kernel;
        let channels = h * (d + r * (d + dv));
        let mut gdp = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            if cfg.is_gdp(il) {
                gdp.push(Some(GdpLayerState::new_zeroed(h, kernel, channels, stream)?));
            } else {
                gdp.push(None);
            }
        }
        let kv = if external_kv {
            SparseKvCache::new_external(cfg, max_tokens, cfg.kv_format, stream)?
        } else {
            SparseKvCache::new(cfg, max_tokens, cfg.kv_format, stream)?
        };
        Ok(Self { gdp, kv, pos: 0 })
    }
}

/// The complete GPU model and its single-sequence state.
pub struct NanoFullModel {
    pub cfg: NanoConfig,
    /// Owns the mmap'd GGUF used for embeddings and expert copies.
    pub cpu: NanoCpuModel,
    pub gpu: NanoGpuModel,
    pub gdp: NanoGdpModel,
    pub sparse: NanoSparseModel,
    pub moe: NanoMoeModel,
    /// Optional MTP draft block.
    pub mtp: Option<NanoMtpModel>,
    pub state: NanoFullState,
    max_tokens: usize,
    next_idx_dev: DeviceBuf<i32>,
    token_io: TokenIo,
    /// Lazily-allocated verify-only scratch (`None` when MTP is off).
    verify_rt: Option<FullVerifyRuntime>,
    /// Most tokens per verify batch, and whether raising it was tried.
    verify_max: usize,
    wide_verify_tried: bool,
    /// True when KV chunks are borrowed from the shared expert arena.
    kv_shared: bool,
    /// Last KV-chunk switch time and context end, for interval tok/s logging.
    kv_share_mark: Option<(Instant, usize)>,
}

/// Normalized reads that start layer `il`: the MoE shortcut, then the attention
/// input.  After the last layer it is the output head.
/// `SWIK_MTP_VERIFY_GPU_PROFILE=1`: run the `--gpu-profile` group spans over
/// verify batches (after 8 warm-up batches).  Adds one sync per batch.
fn verify_gpu_profile_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWIK_MTP_VERIFY_GPU_PROFILE").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

fn verify_gpu_profile_begin() {
    use std::sync::atomic::{AtomicU32, Ordering};
    static SEEN: AtomicU32 = AtomicU32::new(0);
    if !verify_gpu_profile_on() {
        return;
    }
    if SEEN.fetch_add(1, Ordering::Relaxed) == 8 {
        nano_profile::enable();
    }
    nano_profile::begin_token();
}

pub(crate) fn layer_reads(cfg: &NanoConfig, il: usize) -> Vec<NanoReadKind> {
    if il >= cfg.n_layer {
        return vec![NanoReadKind::Head];
    }
    // Sparse attention's indexer also reads the unquantized rows.
    let attn = NanoReadKind::Attn { layer: il, f32: !cfg.is_gdp(il) };
    if cfg.is_moe(il) {
        vec![NanoReadKind::Shortcut(il), attn]
    } else {
        vec![attn]
    }
}

/// Like [`layer_reads`], but keeps the unquantized attention input of a DFlash
/// tap layer so the caller can copy it into the tap buffer.
pub(crate) fn layer_reads_tap(
    cfg: &NanoConfig,
    il: usize,
    tap_layers: &[usize],
) -> Vec<NanoReadKind> {
    let mut reads = layer_reads(cfg, il);
    if tap_layers.contains(&il) {
        if let Some(NanoReadKind::Attn { f32, .. }) = reads.last_mut() {
            *f32 = true;
        }
    }
    reads
}

/// Reads that follow the attention write of layer `il`, tap-aware.
pub(crate) fn after_attention_tap(
    cfg: &NanoConfig,
    il: usize,
    tap_layers: &[usize],
) -> Vec<NanoReadKind> {
    if cfg.has_ffn(il) {
        vec![NanoReadKind::Ffn(il)]
    } else {
        layer_reads_tap(cfg, il + 1, tap_layers)
    }
}

/// Copy `src` (`[rows, n_embd]`) into tap slot `il` of the DFlash tap buffer.
pub(crate) fn capture_tap_src(
    taps: Option<&mut DeviceBuf<f32>>,
    tap_layers: Option<&[usize]>,
    il: usize,
    src: &DeviceBuf<f32>,
    rows: usize,
    n_embd: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    if let (Some(buf), Some(layers)) = (taps, tap_layers) {
        if let Some(idx) = layers.iter().position(|&layer| layer == il) {
            gpu::copy_tap_f32(src, buf, rows, n_embd, idx, layers.len(), Some(stream))?;
        }
    }
    Ok(())
}

/// Like [`capture_tap_src`] for a normalized attention-input read.
pub(crate) fn capture_tap_attn(
    taps: Option<&mut DeviceBuf<f32>>,
    tap_layers: Option<&[usize]>,
    il: usize,
    x: &NanoNormed,
    rows: usize,
    n_embd: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    if let (Some(buf), Some(layers)) = (taps, tap_layers) {
        if let Some(idx) = layers.iter().position(|&layer| layer == il) {
            gpu::copy_tap_f32(x.f32()?, buf, rows, n_embd, idx, layers.len(), Some(stream))?;
        }
    }
    Ok(())
}

/// Split the result of [`layer_reads`] into shortcut and attention input.
pub(crate) fn split_reads(mut reads: Vec<NanoNormed>) -> Result<(Option<NanoNormed>, NanoNormed), String> {
    let attn = reads.pop().ok_or("missing attention input")?;
    Ok((reads.pop(), attn))
}

impl NanoFullModel {
    /// Allocated token capacity of this model's sparse KV cache.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Build the full model from an opened CPU model.
    ///
    /// `total_slots` is requested as an even split over the MoE layers; the
    /// MoE builder may lower it if free VRAM is short (leaving a 1 GiB
    /// workspace reserve).  `max_tokens` is the capacity of the KV cache (the
    /// longest sequence this model will run); `cpu.cfg.kv_format` is its number
    /// format.  `warehouse_config` controls the RAM limit, pinned chunks and
    /// direct reads of the expert warehouse.
    pub fn from_cpu(
        cpu: NanoCpuModel,
        total_slots: usize,
        max_tokens: usize,
        warehouse_config: WarehouseConfig,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        Self::from_cpu_with_mtp(cpu, total_slots, max_tokens, warehouse_config, None, stream)
    }

    /// Build the full model with an already-loaded MTP draft block.  The MTP
    /// block is allocated before the main expert slot pools, so its VRAM is
    /// reflected in the slot cap.
    pub fn from_cpu_with_mtp(
        cpu: NanoCpuModel,
        total_slots: usize,
        max_tokens: usize,
        warehouse_config: WarehouseConfig,
        mtp: Option<NanoMtpModel>,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        Self::from_cpu_with_mtp_shared(
            cpu,
            total_slots,
            max_tokens,
            warehouse_config,
            mtp,
            false,
            stream,
        )
    }

    /// Build the full model, optionally sharing the VRAM reserved for the
    /// maximum-context KV cache with expert storage.
    pub fn from_cpu_with_mtp_shared(
        cpu: NanoCpuModel,
        total_slots: usize,
        max_tokens: usize,
        warehouse_config: WarehouseConfig,
        mtp: Option<NanoMtpModel>,
        share_kv: bool,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let cfg = cpu.cfg.clone();
        let gpu = NanoGpuModel::from_cpu(&cpu, stream)?;
        let gdp = NanoGdpModel::from_cpu(&cpu, stream)?;
        let sparse = NanoSparseModel::from_cpu(&cpu, stream)?;
        let kv_chunk_bytes = SparseKvCache::shared_chunk_bytes(&cfg);
        // Allocate KV and GDP state before the expert slots so the slot cap
        // sees the VRAM that the state has already taken.
        let state = if share_kv {
            NanoFullState::new_external(&cfg, max_tokens, stream)?
        } else {
            NanoFullState::new(&cfg, max_tokens, stream)?
        };
        let max_kv_chunks = if share_kv {
            max_tokens.div_ceil(crate::nano_sparse::SPARSE_KV_CHUNK)
        } else {
            0
        };
        let moe = NanoMoeModel::from_cpu_with_kv_share(
            &cpu,
            total_slots,
            warehouse_config,
            max_kv_chunks,
            kv_chunk_bytes,
            stream,
        )?;
        let next_idx_dev = DeviceBuf::<i32>::alloc(1)?;
        let token_io = TokenIo {
            upload: StreamUpload::new(cfg.hyper_connections * cfg.n_embd)?,
            hidden: HostMail::new(cfg.n_embd * 4)?,
            next_idx: HostPinnedBuf::alloc(4, false)?,
        };
        Ok(Self {
            cfg,
            cpu,
            gpu,
            gdp,
            sparse,
            moe,
            mtp,
            state,
            max_tokens,
            next_idx_dev,
            token_io,
            verify_rt: None,
            verify_max: VERIFY_MAX_TOKENS,
            wide_verify_tried: false,
            kv_shared: share_kv,
            kv_share_mark: None,
        })
    }

    /// Reset the GDP and KV state for a new sequence without reloading weights.
    pub fn reset_state(&mut self, stream: &GpuStream) -> Result<(), String> {
        self.moe.wait_promotions()?;
        if self.moe.warehouse.config().slot_rebalance {
            self.moe
                .warehouse
                .sync_copies(stream, "pre-restore GPU sync failed")?;
            self.moe.restore_slot_rebalance()?;
        }
        if self.kv_shared {
            let released = self.moe.warehouse.release_kv_chunks(Some(stream))?;
            self.moe.slot_total = self.moe.warehouse.slot_total();
            if released > 0 {
                eprintln!(
                    "[kv-share] new conversation: returned {released} KV chunks to expert storage, experts {}",
                    self.moe.slot_total
                );
            }
            self.kv_share_mark = None;
            self.state = NanoFullState::new_external(&self.cfg, self.max_tokens, stream)?;
        } else {
            self.state = NanoFullState::new(&self.cfg, self.max_tokens, stream)?;
        }
        Ok(())
    }

    /// Clear the sequence state while keeping the allocated GDP and KV buffers.
    /// The prompt cache uses this instead of [`Self::reset_state`] so starting a
    /// new conversation does not hold two state copies in VRAM at once.
    pub fn reset_cache_state(&mut self, stream: &GpuStream) -> Result<(), String> {
        if self.kv_shared {
            return self.reset_state(stream);
        }
        self.moe.wait_promotions()?;
        if self.moe.warehouse.config().slot_rebalance {
            self.moe
                .warehouse
                .sync_copies(stream, "pre-restore GPU sync failed")?;
            self.moe.restore_slot_rebalance()?;
        }
        stream.sync()?;
        self.state.kv.truncate(0)?;
        self.state.pos = 0;
        for layer in self.state.gdp.iter_mut().flatten() {
            layer.zero(stream)?;
        }
        stream.sync()?;
        Ok(())
    }

    /// Capture the per-layer MoE expert graphs on demand.  They are off by
    /// default because the unprofiled A/B on this PC was slightly slower than
    /// direct launches; the results are recorded in the Task 17 README.
    pub fn enable_expert_graphs(&mut self, stream: &GpuStream) -> Result<(), String> {
        let NanoFullModel { moe, gpu, .. } = self;
        moe.init_expert_graphs(gpu, stream)
    }

    /// Make sure every sparse KV chunk touched by positions up to
    /// `end_tokens` is backed by the shared KV/expert arena.  A new chunk
    /// evicts the lowest-score expert chunk (or uses a free chunk) before the
    /// next token's kernels run.
    pub(crate) fn ensure_kv_shared(&mut self, end_tokens: usize, stream: &GpuStream) -> Result<(), String> {
        if !self.kv_shared {
            return Ok(());
        }
        let need_chunks = end_tokens.div_ceil(crate::nano_sparse::SPARSE_KV_CHUNK);
        let installed = self.state.kv.installed_chunks();
        for chunk in installed..need_chunks {
            let t0 = Instant::now();
            let acquired = self.moe.warehouse.acquire_kv_chunk(chunk, Some(stream))?;
            self.state.kv.install_shared_chunk(chunk, acquired.base, stream)?;
            let pause_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.moe.slot_total = self.moe.warehouse.slot_total();
            let stats = self.moe.warehouse.stats();
            let lookups = stats.vram_hits + stats.vram_loads;
            let hit_pct = if lookups == 0 {
                0.0
            } else {
                100.0 * stats.vram_hits as f64 / lookups as f64
            };
            let interval = match self.kv_share_mark {
                Some((last_time, last_ctx))
                    if end_tokens > last_ctx
                        && t0.duration_since(last_time).as_secs_f64() > 0.0 =>
                {
                    let secs = t0.duration_since(last_time).as_secs_f64();
                    format!(
                        ", interval {:.2} tok/s",
                        (end_tokens - last_ctx) as f64 / secs
                    )
                }
                _ => String::new(),
            };
            eprintln!(
                "[kv-share] context {}: chunk {} installed, experts {}, hit rate {:.2}%{}, evicted {} experts ({:.3} GiB), pause {:.3} ms",
                end_tokens,
                chunk,
                self.moe.slot_total,
                hit_pct,
                interval,
                acquired.evicted_experts,
                acquired.evicted_bytes as f64 / (1u64 << 30) as f64,
                pause_ms
            );
            self.kv_share_mark = Some((Instant::now(), end_tokens));
        }
        Ok(())
    }

    /// Run one token through the whole trunk.
    ///
    /// `want_logits` copies the vocabulary logits to the host; `want_next`
    /// runs the GPU argmax and copies the single winning id.  When both are
    /// false the output head is skipped, which is useful for prompt tokens
    /// whose logits are not needed.  `timing` adds phase synchronizations and
    /// populates [`FullTimings`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token(
        &mut self,
        token: u32,
        want_logits: bool,
        want_next: bool,
        timing: bool,
        stream: &GpuStream,
    ) -> Result<FullStep, String> {
        let result = self.forward_token_impl(token, want_logits, want_next, false, timing, None, stream);
        self.finish_pass_result("token forward failed", result)
    }

    /// Like [`Self::forward_token`], but also returns the final normalized
    /// hidden state even when no logits or next-token argmax are requested.
    pub fn forward_token_hidden(
        &mut self,
        token: u32,
        want_logits: bool,
        want_next: bool,
        timing: bool,
        stream: &GpuStream,
    ) -> Result<FullStep, String> {
        let result = self.forward_token_impl(token, want_logits, want_next, true, timing, None, stream);
        self.finish_pass_result("token forward failed", result)
    }

    /// If a pass failed while copies were still pending, make the warehouse
    /// fail closed so a later successful sync cannot hide the earlier error.
    fn finish_pass_result<T>(
        &mut self,
        context: &str,
        result: Result<T, String>,
    ) -> Result<T, String> {
        if result.is_err() {
            self.moe.note_pass_error(context);
        }
        result
    }

    /// Like [`Self::forward_token_hidden`], also capturing the DFlash target
    /// taps into `taps` (`[1, n_taps * n_embd]`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token_with_taps(
        &mut self,
        token: u32,
        want_logits: bool,
        want_next: bool,
        want_hidden: bool,
        timing: bool,
        taps: &mut DeviceBuf<f32>,
        tap_layers: &[usize],
        stream: &GpuStream,
    ) -> Result<FullStep, String> {
        let result = self.forward_token_impl(
            token,
            want_logits,
            want_next,
            want_hidden,
            timing,
            Some((taps, tap_layers)),
            stream,
        );
        self.finish_pass_result("token forward failed", result)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token_impl(
        &mut self,
        token: u32,
        want_logits: bool,
        want_next: bool,
        want_hidden: bool,
        timing: bool,
        taps: Option<(&mut DeviceBuf<f32>, &[usize])>,
        stream: &GpuStream,
    ) -> Result<FullStep, String> {
        let cfg = self.cfg.clone();
        let n_embd = cfg.n_embd;
        let n_stream = cfg.hyper_connections;
        let s = cfg.n_layer;
        if self.state.pos >= self.max_tokens {
            return Err(format!(
                "token position {} exceeds allocated max_tokens {}",
                self.state.pos, self.max_tokens
            ));
        }
        if self.state.pos >= cfg.context_length {
            return Err(format!(
                "token position {} exceeds model context {}",
                self.state.pos, cfg.context_length
            ));
        }
        if self.state.kv.tokens() != self.state.pos {
            return Err(format!(
                "sparse cache has {} tokens but model position is {}",
                self.state.kv.tokens(),
                self.state.pos
            ));
        }
        nano_profile::host_begin_token();
        let host_start_pass = nano_profile::host_mark();
        self.moe.start_pass()?;
        nano_profile::host_done("start_pass_settle", host_start_pass);
        let host_kv_shared = nano_profile::host_mark();
        self.ensure_kv_shared(self.state.pos + 1, stream)?;
        nano_profile::host_done("ensure_kv_shared", host_kv_shared);

        let NanoFullModel {
            cpu,
            gpu,
            gdp,
            sparse,
            moe,
            state,
            next_idx_dev,
            token_io,
            ..
        } = self;
        let (mut taps_buf, tap_layers) = match taps {
            Some((buf, layers)) => (Some(buf), Some(layers)),
            None => (None, None),
        };
        let tap_layers_slice: &[usize] = tap_layers.unwrap_or(&[]);

        if timing {
            stream.sync()?;
        }
        let token_start = Instant::now();
        nano_profile::begin_token();
        moe.route_predict_begin_token(token);
        if moe.route_dump_active() {
            let embedding = nano_embedding_row(&cpu.gguf, n_embd, token)?;
            moe.route_dump_embedding(token, &embedding)?;
        }
        let host_begin_gpu_pass = nano_profile::host_mark();
        let gpu_pass = !timing && moe.begin_gpu_pass(1, false, stream)?;
        nano_profile::host_done("begin_gpu_pass", host_begin_gpu_pass);
        if !gpu_pass {
            moe.begin_token();
        }
        let mut timings = FullTimings::default();
        let overlap = moe.overlap_enabled();
        if overlap {
            moe.begin_overlap_token(timing);
        }

        // Embedding: read one row from the mmap'd table and copy it into all
        // three hyper-connection streams.
        let t0 = Instant::now();
        let host_embed_upload = nano_profile::host_mark();
        let mut streams = token_io.upload.upload(cpu, &[token], n_stream, n_embd, stream)?;
        nano_profile::host_done("embed_upload", host_embed_upload);
        if timing {
            stream.sync()?;
            timings.other_s += t0.elapsed().as_secs_f64();
        }

        // Every launch that writes the streams also reads them for the next
        // step, so a layer costs two stream launches instead of seven.
        let host_initial_step = nano_profile::host_mark();
        nano_profile::span_begin("stream_step", stream);
        let mut normed =
            gpu.step(&mut streams, None, &layer_reads_tap(&cfg, 0, tap_layers_slice), 1, stream)?;
        nano_profile::span_end(stream);
        nano_profile::host_done("initial_stream_step", host_initial_step);

        let host_layer_loop = nano_profile::host_mark();
        for il in 0..s {
            if cfg.is_moe(il) && !timing && moe.runs_on_gpu_only(il) {
                let mut chain =
                    Chain {
                        cfg: &cfg,
                        gpu,
                        gdp,
                        sparse,
                        moe,
                        state,
                        verify: false,
                        stream,
                        taps_buf: taps_buf.as_deref_mut(),
                        tap_layers,
                    };
                let host_moe_layer = nano_profile::host_mark();
                (normed, _) = chain.moe_layer(il, normed, &mut streams, 1)?;
                nano_profile::host_done("moe_layer_total", host_moe_layer);
                continue;
            }
            let next = layer_reads_tap(&cfg, il + 1, tap_layers_slice);
            // The router and latent input use the streams before attention.
            let (shortcut, attn_x) = split_reads(normed)?;
            capture_tap_attn(
                taps_buf.as_deref_mut(),
                tap_layers,
                il,
                &attn_x,
                1,
                n_embd,
                stream,
            )?;
            if let Some(shortcut) = shortcut.as_ref() {
                let t0 = Instant::now();
                if overlap {
                    moe.launch_overlap_router(il, shortcut, stream)?;
                } else if moe.router_prefetch_enabled() && !moe.runs_on_gpu_only(il) {
                    nano_profile::span_begin("router_prefetch", stream);
                    moe.launch_router_prefetch(il, shortcut.f32()?, stream)?;
                    nano_profile::span_end(stream);
                }
                if timing && !overlap {
                    stream.sync()?;
                }
                if timing {
                    timings.router_s += t0.elapsed().as_secs_f64();
                }
            }

            if overlap && cfg.is_moe(il) {
                moe.overlap_attention_start(stream)?;
            }
            let attn_start = Instant::now();
            let attn_group = if cfg.is_gdp(il) {
                "gdp_attention"
            } else {
                "sparse_attention"
            };
            nano_profile::span_begin(attn_group, stream);
            let update = if cfg.is_gdp(il) {
                let gdp_state = state
                    .gdp
                    .get_mut(il)
                    .and_then(|st| st.as_mut())
                    .ok_or_else(|| format!("layer {il}: missing GDP state"))?;
                gdp.decode_q8(il, &attn_x.q8, gdp_state, stream)?
            } else {
                let cache = state
                    .kv
                    .layer_mut(il)
                    .ok_or_else(|| format!("layer {il}: missing sparse KV cache"))?;
                sparse.forward_normed(il, &attn_x, 1, cache, stream)?
            };
            nano_profile::span_end(stream);
            nano_profile::span_begin("stream_step", stream);
            let write = Some(NanoWrite::attn(il, &update));
            normed = gpu.step(
                &mut streams,
                write,
                &after_attention_tap(&cfg, il, tap_layers_slice),
                1,
                stream,
            )?;
            nano_profile::span_end(stream);
            if overlap && cfg.is_moe(il) {
                moe.overlap_attention_end(stream)?;
            }
            if timing && !overlap {
                stream.sync()?;
                let dt = attn_start.elapsed().as_secs_f64();
                if cfg.is_gdp(il) {
                    timings.gdp_s += dt;
                } else {
                    timings.attention_s += dt;
                }
            }
            if !cfg.has_ffn(il) {
                continue;
            }

            let ffn_x = normed.pop().ok_or("missing FFN input")?;
            let ffn_start = Instant::now();
            let ffn_update: NanoUpdate = if cfg.is_moe(il) {
                let shortcut = shortcut
                    .as_ref()
                    .ok_or_else(|| format!("layer {il}: missing MoE shortcut"))?;
                let mut moe_timings = MoeTimings::default();
                let sink = if timing { Some(&mut moe_timings) } else { None };
                let host_moe_direct = nano_profile::host_mark();
                let ffn_update = if overlap {
                    let router = moe.wait_overlap_router()?;
                    moe.moe_layer_overlap(gpu, il, &ffn_x.q8, router, stream, sink)?
                } else {
                    moe.moe_layer_q8(gpu, il, &ffn_x.q8, shortcut, stream, sink)?
                };
                nano_profile::host_done("moe_layer_direct", host_moe_direct);
                if timing {
                    timings.add_moe(moe_timings);
                }
                ffn_update
            } else {
                nano_profile::span_begin("dense_ffn", stream);
                let ffn_update = gpu.dense_ffn_q8(il, &ffn_x.q8, 1, true, stream)?;
                nano_profile::span_end(stream);
                ffn_update.into()
            };
            let step_start = Instant::now();
            nano_profile::span_begin("stream_step", stream);
            let write = Some(NanoWrite::ffn(il, &ffn_update));
            normed = gpu.step(&mut streams, write, &next, 1, stream)?;
            nano_profile::span_end(stream);
            if timing && !cfg.is_moe(il) {
                stream.sync()?;
                timings.other_s += ffn_start.elapsed().as_secs_f64();
            } else if timing && !overlap {
                stream.sync()?;
                timings.experts_s += step_start.elapsed().as_secs_f64();
            }
        }
        nano_profile::host_done("layer_loop", host_layer_loop);

        let mut next_token = None;
        let mut logits = None;
        let mut hidden = None;
        let tap_final = tap_layers.is_some_and(|layers| layers.contains(&cfg.n_layer));
        if want_next || want_logits || want_hidden || tap_final {
            let t0 = Instant::now();
            let host_output_head = nano_profile::host_mark();
            let head = normed.pop().ok_or("missing head input")?;
            if let (Some(buf), Some(layers)) = (taps_buf.as_deref_mut(), tap_layers) {
                capture_tap_src(
                    Some(buf),
                    Some(layers),
                    cfg.n_layer,
                    head.f32()?,
                    1,
                    n_embd,
                    stream,
                )?;
            }
            let mut logits_dev = None;
            if want_next || want_logits {
                nano_profile::span_begin("head_logits", stream);
                nano_profile::span_begin("output_logits", stream);
                let host_out_logits = nano_profile::host_mark();
                logits_dev = Some(gpu.output_logits_q8(&head.q8, 1, stream)?);
                nano_profile::host_done("out_logits", host_out_logits);
                nano_profile::span_end(stream);
            }
            if want_hidden {
                let _beside = gpu::Beside::begin(stream);
                if logits_dev.is_some() {
                    gpu::beside_next(stream);
                }
                gpu::publish_f32(head.f32()?, n_embd, &mut token_io.hidden, stream)?;
            }
            if let Some(logits_dev) = &logits_dev {
                if want_next {
                    nano_profile::span_begin("argmax", stream);
                    let host_out_argmax = nano_profile::host_mark();
                    gpu::argmax_f32(logits_dev, next_idx_dev, Some(stream))?;
                    nano_profile::host_done("out_argmax", host_out_argmax);
                    nano_profile::span_end(stream);
                    let host_out_d2h = nano_profile::host_mark();
                    gpu::memcpy_d2h_async(
                        token_io.next_idx.as_mut_ptr() as *mut std::ffi::c_void,
                        next_idx_dev.device_ptr(),
                        4,
                        Some(stream),
                    )?;
                    nano_profile::host_done("out_d2h", host_out_d2h);
                }
                nano_profile::span_end(stream);
            }
            nano_profile::host_done("output_head", host_output_head);
            // One wait for all results.
            match &logits_dev {
                Some(logits_dev) if want_logits => logits = Some(logits_dev.to_vec(Some(stream))?),
                _ => {
                    let (launch_s, wait) = (token_start.elapsed().as_secs_f64(), Instant::now());
                    stream.sync()?;
                    moe.note_gpu_pass(launch_s, wait.elapsed().as_secs_f64());
                }
            }
            if want_hidden {
                token_io.hidden.wait(stream)?;
                hidden = Some(token_io.hidden.values::<f32>(0, n_embd).to_vec());
            }
            if want_next {
                next_token = Some(unsafe { *(token_io.next_idx.as_ptr() as *const u32) });
            }
            if timing {
                stream.sync()?;
                timings.output_s += t0.elapsed().as_secs_f64();
            }
        }
        state.pos += 1;

        if overlap {
            // One synchronization per token, at the token boundary, keeps the
            // overlap ring and per-layer events alive across tokens without
            // ever synchronizing the compute stream inside a block.
            stream.sync()?;
            moe.check_overlap_status()?;
            if timing {
                timings.overlap = moe.finish_overlap_token()?;
            }
        }

        // The warehouse checks available memory and, on Linux, PSI here, and
        // may give back host memory that a copy still uses.
        let host_settle_copies = nano_profile::host_mark();
        moe.settle_copies()?;
        nano_profile::host_done("settle_copies", host_settle_copies);
        let pressure_start = Instant::now();
        let host_pressure = nano_profile::host_mark();
        let _ = moe.warehouse.apply_memory_pressure()?;
        nano_profile::host_done("apply_memory_pressure", host_pressure);
        if timing {
            timings.other_s += pressure_start.elapsed().as_secs_f64();
        }

        if timing {
            timings.total_s = token_start.elapsed().as_secs_f64();
            let accounted = timings.accounted();
            if timings.total_s > accounted {
                timings.other_s += timings.total_s - accounted;
            }
        } else {
            timings.total_s = token_start.elapsed().as_secs_f64();
        }
        if gpu_pass {
            let host_finish = nano_profile::host_mark();
            moe.finish_gpu_pass(stream)?;
            nano_profile::host_done("finish_gpu_pass", host_finish);
        } else {
            moe.end_token();
        }
        moe.route_predict_end_token();
        nano_profile::host_end_token();
        nano_profile::end_token(stream);
        moe.warehouse.note_answer_step();
        Ok(FullStep {
            next_token,
            logits,
            hidden,
            timings,
        })
    }

    /// Batched prompt chunk.  All tokens in `tokens` pass through the
    /// model one layer at a time; GDP `long_batch` and sparse attention keep
    /// their batch state, while MoE uses grouped IU8 WMMA over the union of
    /// selected experts.  Only the final token's next-token/logits are
    /// returned.  Token use counters and the prompt-boundary replan
    /// are not updated by this path.
    pub fn forward_prompt_chunk(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        want_next: bool,
        timing: bool,
        stream: &GpuStream,
    ) -> Result<FullStep, String> {
        let result = self.forward_prompt_chunk_impl(
            tokens,
            want_logits,
            want_next,
            timing,
            0,
            None,
            stream,
        );
        let (step, _, _) = self.finish_pass_result("prompt forward failed", result)?;
        Ok(step)
    }

    /// Batched prompt chunk plus the final normalized hidden rows for the last
    /// `hidden_tail` tokens (chronological order).  Used to fill
    /// the MTP attention cache from a recent prompt window.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prompt_chunk_with_hidden_tail(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        want_next: bool,
        timing: bool,
        hidden_tail: usize,
        stream: &GpuStream,
    ) -> Result<(FullStep, Vec<f32>), String> {
        let result = self.forward_prompt_chunk_impl(
            tokens,
            want_logits,
            want_next,
            timing,
            hidden_tail,
            None,
            stream,
        );
        let (step, hidden, _) = self.finish_pass_result("prompt forward failed", result)?;
        Ok((step, hidden))
    }

    /// Batched prompt chunk plus the DFlash target taps of every token in the
    /// chunk, stored per tap layer as F16 bits (`[n_taps][n_tokens * n_embd]`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prompt_chunk_with_taps(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        want_next: bool,
        timing: bool,
        hidden_tail: usize,
        tap_layers: &[usize],
        stream: &GpuStream,
    ) -> Result<(FullStep, Vec<f32>, Vec<Vec<u16>>), String> {
        let result = self.forward_prompt_chunk_impl(
            tokens,
            want_logits,
            want_next,
            timing,
            hidden_tail,
            Some(tap_layers),
            stream,
        );
        let (step, hidden, taps) = self.finish_pass_result("prompt forward failed", result)?;
        Ok((step, hidden, taps.unwrap_or_default()))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prompt_chunk_impl(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        want_next: bool,
        timing: bool,
        hidden_tail: usize,
        tap_layers: Option<&[usize]>,
        stream: &GpuStream,
    ) -> Result<(FullStep, Vec<f32>, Option<Vec<Vec<u16>>>), String> {
        let n_tokens = tokens.len();
        if n_tokens == 0 {
            return Err("forward_prompt_chunk: empty token chunk".into());
        }
        let cfg = self.cfg.clone();
        let n_embd = cfg.n_embd;
        let n_stream = cfg.hyper_connections;
        if self.state.pos >= self.max_tokens
            || self.state.pos.saturating_add(n_tokens) > self.max_tokens
        {
            return Err(format!(
                "prompt positions {}+{} exceed allocated max_tokens {}",
                self.state.pos, n_tokens, self.max_tokens
            ));
        }
        if self.state.pos.saturating_add(n_tokens) > cfg.context_length {
            return Err(format!(
                "prompt positions {}+{} exceed model context {}",
                self.state.pos, n_tokens, cfg.context_length
            ));
        }
        if self.state.kv.tokens() != self.state.pos {
            return Err(format!(
                "sparse cache has {} tokens but model position is {}",
                self.state.kv.tokens(),
                self.state.pos
            ));
        }
        self.moe.start_pass()?;
        self.ensure_kv_shared(self.state.pos + n_tokens, stream)?;

        let NanoFullModel {
            cpu,
            gpu,
            gdp,
            sparse,
            moe,
            state,
            next_idx_dev,
            token_io,
            ..
        } = self;

        if timing {
            stream.sync()?;
        }
        let token_start = Instant::now();
        let mut timings = FullTimings::default();

        // Host embedding lookup for the whole chunk, then one H2D transfer.
        let t0 = Instant::now();
        let mut streams = token_io.upload.upload(cpu, tokens, n_stream, n_embd, stream)?;
        if timing {
            stream.sync()?;
            timings.other_s += t0.elapsed().as_secs_f64();
        }

        let used = cfg.n_expert_used;
        let mut selected = vec![0u32; n_tokens * cfg.n_layer * used];
        let mut moe_totals = BatchMoeTimings::default();
        let max_ff = cfg
            .n_ff
            .iter()
            .chain(cfg.n_ff_exp.iter())
            .copied()
            .max()
            .unwrap_or(0);
        let mut w_scratch = if n_tokens >= 2 && max_ff > 0 {
            DeviceBuf::<u16>::alloc(n_embd * max_ff)?
        } else {
            DeviceBuf::<u16>::alloc(0)?
        };
        let mut tap_rows: Option<Vec<Vec<u16>>> = tap_layers.map(|layers| {
            layers
                .iter()
                .map(|_| Vec::with_capacity(n_tokens * n_embd))
                .collect()
        });
        for il in 0..cfg.n_layer {
            let shortcut = if cfg.is_moe(il) {
                Some(gpu.read_moe_shortcut(il, &streams, n_tokens, true, stream)?)
            } else {
                None
            };

            let attn_start = Instant::now();
            let attn_x = gpu.read_attn(il, &streams, n_tokens, true, stream)?;
            if let Some(layers) = tap_layers {
                if let Some(ti) = layers.iter().position(|&layer| layer == il) {
                    let host = attn_x.to_vec(Some(stream))?;
                    if let Some(rows) = tap_rows.as_mut() {
                        rows[ti].clear();
                        rows[ti].extend(
                            host.iter()
                                .map(|&v| half::f16::from_f32(v).to_bits()),
                        );
                    }
                }
            }
            let update = if cfg.is_gdp(il) {
                let gdp_state = state
                    .gdp
                    .get_mut(il)
                    .and_then(|st| st.as_mut())
                    .ok_or_else(|| format!("layer {il}: missing GDP state"))?;
                gdp.long_batch_prompt(il, &attn_x, n_tokens, gdp_state, stream)?
            } else {
                let cache = state
                    .kv
                    .layer_mut(il)
                    .ok_or_else(|| format!("layer {il}: missing sparse KV cache"))?;
                if n_tokens <= 16 {
                    sparse.forward(il, &attn_x, n_tokens, cache, stream)?
                } else {
                    sparse.forward_prompt(il, &attn_x, n_tokens, cache, stream)?
                }
            };
            gpu.write_attn_inplace(il, &mut streams, &update, n_tokens, stream)?;
            if timing {
                stream.sync()?;
                let dt = attn_start.elapsed().as_secs_f64();
                if cfg.is_gdp(il) {
                    timings.gdp_s += dt;
                } else {
                    timings.attention_s += dt;
                }
            }

            if cfg.has_ffn(il) {
                if cfg.is_moe(il) {
                    let shortcut_ref = shortcut
                        .as_ref()
                        .ok_or_else(|| format!("layer {il}: missing MoE shortcut"))?;
                    let t0 = Instant::now();
                    let ffn_x = gpu.read_ffn(il, &streams, n_tokens, true, stream)?;
                    let mut batch_timings = BatchMoeTimings::default();
                    let ffn_update = moe.moe_layer_batch(
                        gpu,
                        il,
                        &ffn_x,
                        shortcut_ref,
                        n_tokens,
                        stream,
                        Some(selected.as_mut_slice()),
                        cfg.n_layer,
                        if timing { Some(&mut batch_timings) } else { None },
                        if w_scratch.len() > 0 {
                            Some(&mut w_scratch)
                        } else {
                            None
                        },
                    )?;
                    gpu.write_ffn_inplace(il, &mut streams, &ffn_update, n_tokens, stream)?;
                    if timing {
                        stream.sync()?;
                        timings.router_s += batch_timings.router_s;
                        timings.copy_s += batch_timings.load_s;
                        timings.experts_s +=
                            batch_timings.expert_s + batch_timings.shared_s + batch_timings.combine_s;
                        timings.other_s += batch_timings.other_s;
                        moe_totals.router_s += batch_timings.router_s;
                        moe_totals.shared_s += batch_timings.shared_s;
                        moe_totals.load_s += batch_timings.load_s;
                        moe_totals.expert_s += batch_timings.expert_s;
                        moe_totals.combine_s += batch_timings.combine_s;
                        moe_totals.other_s += batch_timings.other_s;
                        let measured = batch_timings.router_s
                            + batch_timings.shared_s
                            + batch_timings.load_s
                            + batch_timings.expert_s
                            + batch_timings.combine_s
                            + batch_timings.other_s;
                        let wall = t0.elapsed().as_secs_f64();
                        timings.experts_s += (wall - measured).max(0.0);
                    }
                } else {
                    let t0 = Instant::now();
                    let ffn_x = gpu.read_ffn(il, &streams, n_tokens, true, stream)?;
                    let ffn_update = if w_scratch.len() > 0 {
                        gpu.dense_ffn_prompt(il, &ffn_x, n_tokens, &mut w_scratch, stream)?
                    } else {
                        gpu.dense_ffn(il, &ffn_x, n_tokens, true, stream)?
                    };
                    gpu.write_ffn_inplace(il, &mut streams, &ffn_update, n_tokens, stream)?;
                    if timing {
                        stream.sync()?;
                        timings.other_s += t0.elapsed().as_secs_f64();
                    }
                }
            }
        }

        if moe.warehouse.reads_ahead() {
            // Only the newest tokens: older ones would be forgotten anyway.
            const LEARNED: usize = 8192;
            for t in n_tokens.saturating_sub(LEARNED)..n_tokens {
                let layers = (0..cfg.n_layer).filter(|&il| cfg.is_moe(il)).map(|il| {
                    let off = (t * cfg.n_layer + il) * used;
                    (il as u32, &selected[off..off + used])
                });
                let prev = t.checked_sub(1).map(|p| tokens[p]);
                moe.warehouse.learn_experts(prev, tokens[t], layers);
            }
        }

        // Advance the count clock token by token, after the grouped
        // computation.  Each token's layer selections are now in `selected`.
        for token in 0..n_tokens {
            moe.begin_token();
            for il in 0..cfg.n_layer {
                if cfg.is_moe(il) {
                    let off = (token * cfg.n_layer + il) * used;
                    moe.observe_prompt_selections(il, &selected[off..off + used]);
                }
            }
            moe.end_token();
        }

        if let Some(layers) = tap_layers {
            if let Some(ti) = layers.iter().position(|&layer| layer == cfg.n_layer) {
                let all_norm = gpu.read_head(&streams, n_tokens, false, stream)?;
                let host = all_norm.to_vec(Some(stream))?;
                if let Some(rows) = tap_rows.as_mut() {
                    rows[ti].clear();
                    rows[ti].extend(
                        host.iter()
                            .map(|&v| half::f16::from_f32(v).to_bits()),
                    );
                }
            }
        }

        let mut next_token = None;
        let mut logits = None;
        let mut hidden = None;
        let mut hidden_tail_vec = Vec::new();
        if hidden_tail > 0 {
            let t0 = Instant::now();
            let tail_n = hidden_tail.min(n_tokens);
            let one = n_stream * n_embd;
            let mut tail_streams = DeviceBuf::<f32>::alloc(tail_n * one)?;
            gpu::memcpy_d2d(
                &mut tail_streams,
                0,
                &streams,
                (n_tokens - tail_n) * one,
                tail_n * one,
                Some(stream),
            )?;
            let tail_norm = gpu.read_head(&tail_streams, tail_n, false, stream)?;
            hidden_tail_vec = tail_norm.to_vec(Some(stream))?;
            if timing {
                timings.other_s += t0.elapsed().as_secs_f64();
            }
        }
        if want_next || want_logits {
            let t0 = Instant::now();
            let one = n_stream * n_embd;
            let mut last_streams = DeviceBuf::<f32>::alloc(one)?;
            gpu::memcpy_d2d(
                &mut last_streams,
                0,
                &streams,
                (n_tokens - 1) * one,
                one,
                Some(stream),
            )?;
            let result_norm = gpu.read_head(&last_streams, 1, false, stream)?;
            hidden = Some(result_norm.to_vec(Some(stream))?);
            let logits_dev = gpu.output_logits(&result_norm, 1, stream)?;
            if want_next {
                gpu::argmax_f32(&logits_dev, next_idx_dev, Some(stream))?;
                let ids = next_idx_dev.to_vec(Some(stream))?;
                next_token = Some(ids[0] as u32);
            }
            if want_logits {
                logits = Some(logits_dev.to_vec(Some(stream))?);
            }
            if timing {
                stream.sync()?;
                timings.output_s += t0.elapsed().as_secs_f64();
            }
        }
        state.pos += n_tokens;
        if state.kv.tokens() != state.pos {
            return Err(format!(
                "batch prompt left sparse cache at {} tokens, model position {}",
                state.kv.tokens(),
                state.pos
            ));
        }
        if timing {
            timings.total_s = token_start.elapsed().as_secs_f64();
            let accounted = timings.accounted();
            if timings.total_s > accounted {
                timings.other_s += timings.total_s - accounted;
            }
            eprintln!(
                "[prompt-moe] router {:.3}s load {:.3}s shared {:.3}s expert {:.3}s combine {:.3}s other {:.3}s",
                moe_totals.router_s,
                moe_totals.load_s,
                moe_totals.shared_s,
                moe_totals.expert_s,
                moe_totals.combine_s,
                moe_totals.other_s
            );
        } else {
            timings.total_s = token_start.elapsed().as_secs_f64();
        }
        Ok((
            FullStep {
                next_token,
                logits,
                hidden,
                timings,
            },
            hidden_tail_vec,
            tap_rows,
        ))
    }

    /// Speculative verification: run `tokens` (1..=8) through the
    /// whole target model and return each row's final hidden state, argmax
    /// token id, and full logits without advancing the real recurrent/KV state.
    pub fn forward_verify(
        &mut self,
        tokens: &[u32],
        stream: &GpuStream,
    ) -> Result<FullVerifyPlan, String> {
        let result = (|| -> Result<FullVerifyPlan, String> {
            let mut plan = self.forward_verify_impl(tokens, KeepLogits::All, false, None, stream)?;
            let mut logits = Vec::with_capacity(tokens.len() * self.cfg.n_vocab);
            for row in 0..tokens.len() {
                logits.extend_from_slice(self.verify_logits(&plan, row)?);
            }
            plan.logits = logits;
            Ok(plan)
        })();
        self.finish_pass_result("verify forward failed", result)
    }

    /// Speculative verification for sampled decoding.  `window` is
    /// [`TokenSampler::window`]; draw with [`Self::sample_verified`] before
    /// the next verification.
    pub fn forward_verify_sampled(
        &mut self,
        tokens: &[u32],
        window: Option<f32>,
        timing: bool,
        stream: &GpuStream,
    ) -> Result<FullVerifyPlan, String> {
        let keep = window.map_or(KeepLogits::All, KeepLogits::Window);
        let result = self.forward_verify_impl(tokens, keep, timing, None, stream);
        self.finish_pass_result("verify forward failed", result)
    }

    /// Draw the token that follows one row of the latest verification.
    pub fn sample_verified(
        &self,
        plan: &FullVerifyPlan,
        row: usize,
        sampler: &mut TokenSampler,
    ) -> Result<u32, String> {
        let short = self.verify_rt.as_ref().filter(|rt| rt.short).and_then(|rt| rt.shortlist.as_ref());
        match short.and_then(|s| s.row(row)) {
            Some(candidates) => sampler.sample_candidates(candidates),
            None => sampler.sample_logits(self.verify_logits(plan, row)?),
        }
    }

    /// The filtered target distribution that [`Self::sample_verified`] would
    /// draw from for `row`.
    pub fn verify_distribution(
        &self,
        plan: &FullVerifyPlan,
        row: usize,
        sampler: &TokenSampler,
    ) -> Result<SampledDist, String> {
        let short = self
            .verify_rt
            .as_ref()
            .filter(|rt| rt.short)
            .and_then(|rt| rt.shortlist.as_ref());
        match short.and_then(|s| s.row(row)) {
            Some(candidates) => Ok(sampler
                .distribution_candidates(candidates)
                .unwrap_or_else(|| SampledDist::delta(0))),
            None => sampler.distribution_logits(self.verify_logits(plan, row)?),
        }
    }

    /// Logits of one row of the latest verification that kept them.
    pub fn verify_logits(&self, plan: &FullVerifyPlan, row: usize) -> Result<&[f32], String> {
        let host = self
            .verify_rt
            .as_ref()
            .and_then(|rt| rt.logits_pinned.as_ref())
            .ok_or("verification kept no logits")?;
        if row >= plan.tokens {
            return Err(format!("verify row {row} is outside {} rows", plan.tokens));
        }
        let n = self.cfg.n_vocab;
        // SAFETY: the buffer holds `verify_max` rows of `n` floats, and
        // the verification synchronized its copy before returning.
        Ok(unsafe {
            std::slice::from_raw_parts((host.as_ptr() as *const f32).add(row * n), n)
        })
    }

    /// Fast speculative verification for greedy decoding: skips copying the
    /// `[tokens, n_vocab]` logits back to host and returns only the GPU argmax
    /// ids and final hidden rows.
    pub fn forward_verify_argmax_timed(
        &mut self,
        tokens: &[u32],
        timing: bool,
        stream: &GpuStream,
    ) -> Result<FullVerifyPlan, String> {
        let result = self.forward_verify_impl(tokens, KeepLogits::No, timing, None, stream);
        self.finish_pass_result("verify forward failed", result)
    }

    /// Greedy verification that also captures the DFlash target taps of each
    /// candidate row in `taps` (`[tokens, n_taps * n_embd]`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_verify_argmax_taps(
        &mut self,
        tokens: &[u32],
        timing: bool,
        taps: &mut DeviceBuf<f32>,
        tap_layers: &[usize],
        stream: &GpuStream,
    ) -> Result<FullVerifyPlan, String> {
        let result = self.forward_verify_impl(
            tokens,
            KeepLogits::No,
            timing,
            Some((taps, tap_layers)),
            stream,
        );
        self.finish_pass_result("verify forward failed", result)
    }

    /// Allow verify batches of up to `tokens` tokens (at most
    /// [`VERIFY_LIMIT`]).  Returns the size now allowed: it stays at
    /// [`VERIFY_MAX_TOKENS`] when VRAM has no room for the miss scratch.
    pub fn prepare_wide_verify(
        &mut self,
        tokens: usize,
        stream: &GpuStream,
    ) -> Result<usize, String> {
        let want = tokens.clamp(VERIFY_MAX_TOKENS, VERIFY_LIMIT);
        if want > self.verify_max && !self.wide_verify_tried {
            self.wide_verify_tried = true;
            stream.sync()?;
            if self.moe.prepare_wide_verify(want, stream)? {
                self.verify_rt = None;
                self.verify_max = want;
            } else {
                eprintln!("[mtp] no VRAM for long verify batches; staying at {VERIFY_MAX_TOKENS} tokens");
            }
        }
        Ok(self.verify_max)
    }

    fn forward_verify_impl(
        &mut self,
        tokens: &[u32],
        keep: KeepLogits,
        timing: bool,
        taps: Option<(&mut DeviceBuf<f32>, &[usize])>,
        stream: &GpuStream,
    ) -> Result<FullVerifyPlan, String> {
        let n_tokens = tokens.len();
        if n_tokens == 0 || n_tokens > self.verify_max {
            return Err(format!(
                "forward_verify expects 1..={} tokens, got {n_tokens}",
                self.verify_max
            ));
        }
        let cfg = self.cfg.clone();
        let n_embd = cfg.n_embd;
        let n_stream = cfg.hyper_connections;
        let start_pos = self.state.pos;
        let start_tokens = self.state.kv.tokens();
        if start_tokens != start_pos {
            return Err(format!(
                "sparse cache has {start_tokens} tokens but model position is {start_pos}"
            ));
        }
        if start_pos.saturating_add(n_tokens) > self.max_tokens {
            return Err(format!(
                "verify positions {}+{} exceed allocated max_tokens {}",
                start_pos, n_tokens, self.max_tokens
            ));
        }
        if start_pos.saturating_add(n_tokens) > cfg.context_length {
            return Err(format!(
                "verify positions {}+{} exceed model context {}",
                start_pos, n_tokens, cfg.context_length
            ));
        }
        self.moe.start_pass()?;
        self.moe.mtp_profile_verify_begin(stream);
        verify_gpu_profile_begin();
        self.ensure_kv_shared(start_pos + n_tokens, stream)?;
        if self.verify_rt.is_none() {
            self.verify_rt = Some(FullVerifyRuntime {
                argmax_dev: DeviceBuf::<i32>::alloc(self.verify_max)?,
                streams_pinned: HostPinnedBuf::alloc(
                    self.verify_max * n_stream * n_embd * std::mem::size_of::<f32>(),
                    false,
                )?,
                hidden: HostMail::new(self.verify_max * n_embd * std::mem::size_of::<f32>())?,
                argmax_pinned: HostPinnedBuf::alloc(
                    self.verify_max * std::mem::size_of::<i32>(),
                    false,
                )?,
                logits_pinned: None,
                shortlist: None,
                short: false,
            });
        }

        let rt = self.verify_rt.as_mut().unwrap();
        rt.short = matches!(keep, KeepLogits::Window(_));
        if rt.short && rt.shortlist.is_none() {
            rt.shortlist = Some(Shortlist::new(self.verify_max)?);
        }
        let logits_bytes = self.verify_max * cfg.n_vocab * std::mem::size_of::<f32>();

        let result = (|| -> Result<FullVerifyPlan, String> {
            let NanoFullModel {
                cpu,
                gpu,
                gdp,
                sparse,
                moe,
                state,
                verify_rt,
                ..
            } = self;
            let vrt = verify_rt.as_mut().unwrap();
            let (mut taps_buf, tap_layers) = match taps {
                Some((buf, layers)) => (Some(buf), Some(layers)),
                None => (None, None),
            };
            let tap_layers_slice: &[usize] = tap_layers.unwrap_or(&[]);
            let verify_argmax_dev = &mut vrt.argmax_dev;
            if timing {
                stream.sync()?;
            }
            let batch_start = Instant::now();
            let mut timings = FullTimings::default();

            let t0 = Instant::now();
            let total_elems = n_tokens * n_stream * n_embd;
            {
                let pinned_f32 = unsafe {
                    std::slice::from_raw_parts_mut(
                        vrt.streams_pinned.as_mut_ptr() as *mut f32,
                        total_elems,
                    )
                };
                for (ti, &token) in tokens.iter().enumerate() {
                    let emb = nano_embedding_row(&cpu.gguf, n_embd, token)?;
                    for s in 0..n_stream {
                        let dst = (ti * n_stream + s) * n_embd;
                        pinned_f32[dst..dst + n_embd].copy_from_slice(&emb);
                    }
                }
            }
            let mut streams = DeviceBuf::<f32>::alloc(total_elems)?;
            gpu::memcpy_h2d_async(
                streams.as_mut_ptr() as *mut std::ffi::c_void,
                vrt.streams_pinned.as_ptr() as *const std::ffi::c_void,
                total_elems * std::mem::size_of::<f32>(),
                Some(stream),
            )?;
            if timing {
                stream.sync()?;
                timings.other_s += t0.elapsed().as_secs_f64();
            }
            // Speculative verification computes every candidate token but may
            // commit only a prefix.  Record selections until commit_verify
            // tells us how many tokens were accepted.
            moe.warehouse.begin_deferred_observe();
            if !timing {
                moe.begin_gpu_pass(n_tokens, true, stream)?;
            }
            let mut plans: Vec<Option<GdpVerifyPlan>> = (0..cfg.n_layer).map(|_| None).collect();

            let mut normed =
                gpu.step(
                    &mut streams,
                    None,
                    &layer_reads_tap(&cfg, 0, tap_layers_slice),
                    n_tokens,
                    stream,
                )?;
            for il in 0..cfg.n_layer {
                if cfg.is_moe(il) && !timing {
                    let mut chain =
                        Chain {
                            cfg: &cfg,
                            gpu,
                            gdp,
                            sparse,
                            moe,
                            state,
                            verify: true,
                            stream,
                            taps_buf: taps_buf.as_deref_mut(),
                            tap_layers,
                        };
                    (normed, plans[il]) = chain.moe_layer(il, normed, &mut streams, n_tokens)?;
                    continue;
                }
                let next = layer_reads_tap(&cfg, il + 1, tap_layers_slice);
                let (shortcut, attn_x) = split_reads(normed)?;
                capture_tap_attn(
                    taps_buf.as_deref_mut(),
                    tap_layers,
                    il,
                    &attn_x,
                    n_tokens,
                    n_embd,
                    stream,
                )?;
                let attn_start = Instant::now();
                let after_attn = after_attention_tap(&cfg, il, tap_layers_slice);
                if cfg.is_gdp(il) {
                    let gdp_state = state
                        .gdp
                        .get_mut(il)
                        .and_then(|st| st.as_mut())
                        .ok_or_else(|| format!("layer {il}: missing GDP state"))?;
                    let plan =
                        gdp.prepare_verify_q8(il, &attn_x.q8, n_tokens, gdp_state, stream)?;
                    let write = Some(NanoWrite::attn(il, &plan.updates));
                    normed = gpu.step(&mut streams, write, &after_attn, n_tokens, stream)?;
                    plans[il] = Some(plan);
                } else {
                    let cache = state
                        .kv
                        .layer_mut(il)
                        .ok_or_else(|| format!("layer {il}: missing sparse KV cache"))?;
                    let update = sparse.forward_normed(il, &attn_x, n_tokens, cache, stream)?;
                    let write = Some(NanoWrite::attn(il, &update));
                    normed = gpu.step(&mut streams, write, &after_attn, n_tokens, stream)?;
                }
                if timing {
                    stream.sync()?;
                    let dt = attn_start.elapsed().as_secs_f64();
                    if cfg.is_gdp(il) {
                        timings.gdp_s += dt;
                    } else {
                        timings.attention_s += dt;
                    }
                }
                if !cfg.has_ffn(il) {
                    continue;
                }

                let ffn_x = normed.pop().ok_or("missing FFN input")?;
                let t_ffn = Instant::now();
                let ffn_update: NanoUpdate = if cfg.is_moe(il) {
                    let shortcut = shortcut
                        .as_ref()
                        .ok_or_else(|| format!("layer {il}: missing MoE shortcut"))?;
                    let mut moe_timings = MoeTimings::default();
                    let ffn_update = moe.moe_layer_verify_timed(
                        gpu,
                        il,
                        &ffn_x.q8,
                        shortcut,
                        n_tokens,
                        stream,
                        if timing { Some(&mut moe_timings) } else { None },
                    )?;
                    if timing {
                        timings.add_moe(moe_timings);
                    }
                    ffn_update
                } else {
                    gpu.dense_ffn_q8(il, &ffn_x.q8, n_tokens, true, stream)?.into()
                };
                let t_w = Instant::now();
                let write = Some(NanoWrite::ffn(il, &ffn_update));
                normed = gpu.step(&mut streams, write, &next, n_tokens, stream)?;
                if timing {
                    stream.sync()?;
                    if cfg.is_moe(il) {
                        timings.experts_s += t_w.elapsed().as_secs_f64();
                    } else {
                        timings.other_s += t_ffn.elapsed().as_secs_f64();
                    }
                }
            }

            let t_out = Instant::now();
            let head = normed.pop().ok_or("missing head input")?;
            let result_norm = head.f32()?;
            if let (Some(buf), Some(layers)) = (taps_buf.as_deref_mut(), tap_layers) {
                capture_tap_src(
                    Some(buf),
                    Some(layers),
                    cfg.n_layer,
                    result_norm,
                    n_tokens,
                    n_embd,
                    stream,
                )?;
            }
            let logits_dev = gpu.output_logits_q8(&head.q8, n_tokens, stream)?;
            let hidden_elems = result_norm.len();
            {
                let _beside = gpu::Beside::begin(stream);
                gpu::beside_next(stream);
                gpu::publish_f32(result_norm, hidden_elems, &mut vrt.hidden, stream)?;
            }
            gpu::argmax_batch_f32(
                &logits_dev,
                verify_argmax_dev,
                n_tokens,
                cfg.n_vocab,
                Some(stream),
            )?;
            gpu::memcpy_d2h_async(
                vrt.argmax_pinned.as_mut_ptr() as *mut std::ffi::c_void,
                verify_argmax_dev.device_ptr(),
                n_tokens * std::mem::size_of::<i32>(),
                Some(stream),
            )?;
            if let (KeepLogits::Window(window), Some(short)) = (keep, vrt.shortlist.as_mut()) {
                short.launch(&logits_dev, verify_argmax_dev, n_tokens, cfg.n_vocab, window, stream)?;
                stream.sync()?;
            }
            let whole: Vec<usize> = match (keep, vrt.shortlist.as_ref()) {
                (KeepLogits::No, _) => Vec::new(),
                (KeepLogits::Window(_), Some(short)) => {
                    (0..n_tokens).filter(|&row| short.row(row).is_none()).collect()
                }
                _ => (0..n_tokens).collect(),
            };
            if !whole.is_empty() && vrt.logits_pinned.is_none() {
                vrt.logits_pinned = Some(HostPinnedBuf::alloc(logits_bytes, false)?);
            }
            for rows in whole.chunk_by(|a, b| a + 1 == *b) {
                let host = vrt.logits_pinned.as_mut().unwrap();
                let at = rows[0] * cfg.n_vocab * std::mem::size_of::<f32>();
                gpu::memcpy_d2h_async(
                    unsafe { (host.as_mut_ptr() as *mut u8).add(at) } as *mut std::ffi::c_void,
                    unsafe { (logits_dev.device_ptr() as *const u8).add(at) } as *const std::ffi::c_void,
                    rows.len() * cfg.n_vocab * std::mem::size_of::<f32>(),
                    Some(stream),
                )?;
            }
            moe.mtp_profile_verify_end(stream);
            let profile_tail = mtp_profile::host_tail_begin();
            let (launch_s, wait) = (batch_start.elapsed().as_secs_f64(), Instant::now());
            stream.sync()?;
            moe.note_gpu_pass(launch_s, wait.elapsed().as_secs_f64());
            if verify_gpu_profile_on() {
                nano_profile::end_token(stream);
            }
            vrt.hidden.wait(stream)?;
            mtp_profile::host_tail_end(profile_tail);
            let hidden = vrt.hidden.values::<f32>(0, hidden_elems).to_vec();
            let argmax_ids: Vec<u32> = unsafe {
                std::slice::from_raw_parts(
                    vrt.argmax_pinned.as_ptr() as *const i32,
                    n_tokens,
                )
            }
            .iter()
            .map(|&id| id as u32)
            .collect();
            if timing {
                timings.output_s += t_out.elapsed().as_secs_f64();
            }
            // Stream is synchronized by `to_vec_prefix`, so all async expert
            // copies from this verify batch have completed.
            let t_p = Instant::now();
            moe.settle_copies()?;
            let _ = moe.warehouse.apply_memory_pressure()?;
            moe.finish_gpu_pass(stream)?;
            if timing {
                timings.other_s += t_p.elapsed().as_secs_f64();
                timings.total_s = batch_start.elapsed().as_secs_f64();
                let accounted = timings.accounted();
                if timings.total_s > accounted {
                    timings.other_s += timings.total_s - accounted;
                }
            } else {
                timings.total_s = batch_start.elapsed().as_secs_f64();
            }
            Ok(FullVerifyPlan {
                tokens: n_tokens,
                hidden,
                logits: Vec::new(),
                argmax_ids,
                start_pos,
                timings,
                plans,
            })
        })();

        if result.is_err() {
            // GDP plans left the real state untouched.  Sparse layers may have
            // appended different amounts before the error; put them all back.
            let _ = self.moe.sync_verify_copy();
            let _ = self.moe.warehouse.discard_deferred_observe();
            let _ = self.state.kv.truncate(start_tokens);
        }
        result
    }

    /// Commit the first `accepted` tokens of a tentative verification batch.
    /// Rejected sparse KV rows and MTP KV rows are truncated by the caller's
    /// MTP model; this method restores the target sparse caches, commits GDP
    /// state prefixes, advances the position, and observes counts for
    /// the accepted tokens.
    pub fn commit_verify(
        &mut self,
        plan: &mut FullVerifyPlan,
        accepted: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if accepted > plan.tokens {
            return Err(format!(
                "commit_verify accepted {accepted} exceeds verified {}",
                plan.tokens
            ));
        }
        if self.state.pos != plan.start_pos {
            return Err(format!(
                "commit_verify start position changed: plan {}, model {}",
                plan.start_pos, self.state.pos
            ));
        }
        let expected_tokens = plan.start_pos + plan.tokens;
        if self.state.kv.tokens() != expected_tokens {
            return Err(format!(
                "commit_verify sparse cache has {} tokens, expected {}",
                self.state.kv.tokens(),
                expected_tokens
            ));
        }
        let cfg = self.cfg.clone();
        let accepted_pos = plan.start_pos + accepted;
        {
            let NanoFullModel {
                gdp,
                state,
                ..
            } = self;
            for il in 0..cfg.n_layer {
                if let Some(layer_plan) = plan.plans[il].as_mut() {
                    let gdp_state = state
                        .gdp
                        .get_mut(il)
                        .and_then(|st| st.as_mut())
                        .ok_or_else(|| format!("layer {il}: missing GDP state"))?;
                    gdp.commit_verify_prefix(il, layer_plan, accepted, gdp_state, stream)?;
                }
            }
            state.kv.truncate(accepted_pos)?;
            state.pos = accepted_pos;
        }
        // Count only the accepted tokens, with the same per-token decay the
        // ordinary decode path applies.  Rejected candidates are discarded.
        let n_moe = (0..cfg.n_layer).filter(|&il| cfg.is_moe(il)).count();
        let applied = self
            .moe
            .warehouse
            .apply_deferred_observe_tokens(accepted, n_moe)?;
        if applied != accepted {
            return Err(format!(
                "verify observation mismatch: applied {applied} tokens, expected {accepted}"
            ));
        }
        for _ in 0..accepted {
            self.moe.warehouse.note_answer_step();
        }
        Ok(())
    }
}
