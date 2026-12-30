//! NemoChonk (Nano) routed-expert execution.
//!
//! The expert warehouse owns the per-layer VRAM slot pools, the bounded RAM
//! cache and the SSD reader.  This module supplies the model-specific expert
//! file locations and dimensions, asks the warehouse to make the selected
//! experts resident, and receives each layer's `[n_expert]` address table for
//! the kernels.  A slot holds one expert's up and down matrices, with the down
//! matrix at a 16-byte aligned offset.  The expert kernels never receive an
//! expert address directly: they receive the address table and the selected
//! expert ids, so a slot can be replaced without changing kernel arguments.
//!
//! The routed-expert arithmetic follows the CPU reference exactly: the latent
//! activation is quantized to Q8_K, each expert up/down row is reduced by one
//! thread in increasing block order with the CPU integer block rules, and the
//! ten expert down outputs are combined in top-k order.  The latent and
//! shared-expert projections still use the existing Q8_1 GPU matmul path;
//! The KL check records how much that path contributes to the final
//! difference.
//!
//! The warehouse loads a missing expert from RAM or, when RAM cannot hold it,
//! from the GGUF file with direct I/O.  The current token's top-k experts are
//! pinned against eviction.  Host round-trips and per-layer synchronization
//! are deliberate first-version choices: the router result and the expert
//! load plan are computed on the host before the expert kernels run.

use std::ffi::c_void;
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::gguf::{GgmlType, GgufFile};
use crate::glimmer_gpu::GpuQuantMatrix;
use crate::gpu::{self, DeviceBuf, GpuEvent, GpuGraphExec, GpuStream, HostPinnedBuf};
use crate::nano::config::NanoConfig;
use crate::nano::cpu::NanoCpuModel;
use crate::nano::expert::copy::{build_unpacked_down, unpacked_down_bytes};
use crate::nano::expert::overlap::{OtherCpuLoad, OverlapRing};
use crate::nano::expert::pcie::{PcieMissRow, PcieShareController};
use crate::nano::expert::pool::{ExpertPool, WorkItem};
use crate::nano::expert::verify::{CpuMiss, ExpertShape, VerifyCpu};
use crate::nano::expert::{expert_forward, CpuKernel};
use crate::nano::quant;
use crate::nano_gpu::{NanoGpuModel, quant_matmul_q8_1_consistent};
use crate::nano_profile;
use crate::probe::{default_cache_path, load_cache, system::cpu_info};
use crate::warehouse::{
    ExpertPart, ExpertSpec, ExpertWarehouse, KvChunkShareConfig, LayerConfig, WarehouseConfig,
    PromptRefillPlan, PromptRefillProgress, WarehouseStats,
};

/// Leading tokens of a verify batch whose missed experts may stay in VRAM.
const VERIFY_PROMOTE_TOKENS: usize = 4;

/// Free VRAM left untouched when the warehouse caps the requested slot count.
/// The per-token temporary buffers and driver bookkeeping fit well inside it.
const VRAM_WORKSPACE_RESERVE_BYTES: u64 = 1 << 30;

/// The routed-expert formats supported by the routed-expert kernels.
const SUPPORTED_EXPERT_TYPES: [GgmlType; 6] = [
    GgmlType::IQ1M,
    GgmlType::IQ2XXS,
    GgmlType::IQ2XS,
    GgmlType::IQ2S,
    GgmlType::IQ3XXS,
    GgmlType::IQ3S,
];

fn supported_expert_type(dtype: GgmlType) -> bool {
    SUPPORTED_EXPERT_TYPES.contains(&dtype)
}

fn align16(v: usize) -> usize {
    (v + 15) & !15
}

/// One routed-expert slot pool and the loaded weights for one MoE layer.
pub struct NanoMoeLayer {
    pub layer: usize,
    /// `blk.{layer}.ffn_gate_inp.weight`, F32 `[n_expert][n_embd]`.
    pub gate: DeviceBuf<f32>,
    /// Transposed `ffn_gate_inp` (`[n_embd][n_expert]`) for the prompt batch
    /// router, so experts read contiguous rows at each input dimension.
    pub gate_t: DeviceBuf<f32>,
    /// `blk.{layer}.exp_probs_b.bias`, F32 `[n_expert]`.
    pub bias: DeviceBuf<f32>,
    /// `blk.{layer}.ffn_latent_down.weight`, rows `d`, cols `n_embd`.
    pub latent_down: GpuQuantMatrix,
    /// `blk.{layer}.ffn_latent_up.weight`, rows `n_embd`, cols `d`.
    pub latent_up: GpuQuantMatrix,
    /// `blk.{layer}.ffn_routed_norm.weight`, F32 `[d]`.
    pub routed_norm: DeviceBuf<f32>,
    pub up_dtype: GgmlType,
    pub down_dtype: GgmlType,
    pub up_row_bytes: usize,
    pub down_row_bytes: usize,
    pub down_offset: usize,
}

/// Overlap timeline and placement counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct OverlapTimings {
    pub layers: u64,
    pub vram_hits: u64,
    pub misses: u64,
    pub gpu_experts: u64,
    pub pcie_experts: u64,
    pub cpu_experts: u64,
    pub probes: u64,
    pub cpu_late_layers: u64,
    pub gpu_late_layers: u64,
    pub contended_layers: u64,
    /// Total CPU expert work (dispatch to completion), in seconds.
    pub cpu_work_s: f64,
    /// Time the host spent waiting for CPU worker completion at layer ends.
    pub host_wait_s: f64,
    /// Of the host wait, time during which the GPU had already finished all
    /// work queued before the combine and was idle waiting for the CPU.
    pub gpu_idle_wait_s: f64,
    /// GPU work measured with stream events around router/attention/GPU
    /// experts and the combine tail, excluding the CPU wait gap.
    pub gpu_work_s: f64,
    pub gpu_router_s: f64,
    pub gpu_attn_s: f64,
    pub gpu_experts_s: f64,
    pub gpu_combine_s: f64,
    /// CPU work that was not exposed while the GPU was idle waiting for the
    /// CPU: `max(0, cpu_work - gpu_idle_wait)`.
    pub overlap_s: f64,
}

impl OverlapTimings {
    pub fn add(&mut self, other: &Self) {
        self.layers += other.layers;
        self.vram_hits += other.vram_hits;
        self.misses += other.misses;
        self.gpu_experts += other.gpu_experts;
        self.pcie_experts += other.pcie_experts;
        self.cpu_experts += other.cpu_experts;
        self.probes += other.probes;
        self.cpu_late_layers += other.cpu_late_layers;
        self.gpu_late_layers += other.gpu_late_layers;
        self.contended_layers += other.contended_layers;
        self.cpu_work_s += other.cpu_work_s;
        self.host_wait_s += other.host_wait_s;
        self.gpu_idle_wait_s += other.gpu_idle_wait_s;
        self.gpu_work_s += other.gpu_work_s;
        self.gpu_router_s += other.gpu_router_s;
        self.gpu_attn_s += other.gpu_attn_s;
        self.gpu_experts_s += other.gpu_experts_s;
        self.gpu_combine_s += other.gpu_combine_s;
        self.overlap_s += other.overlap_s;
    }

    pub fn scale(&mut self, factor: f64) {
        self.cpu_work_s *= factor;
        self.host_wait_s *= factor;
        self.gpu_idle_wait_s *= factor;
        self.gpu_work_s *= factor;
        self.gpu_router_s *= factor;
        self.gpu_attn_s *= factor;
        self.gpu_experts_s *= factor;
        self.gpu_combine_s *= factor;
        self.overlap_s *= factor;
    }

    /// Fraction of CPU expert work that overlapped GPU work.
    pub fn overlap_ratio(&self) -> f64 {
        if self.cpu_work_s > 0.0 {
            self.overlap_s / self.cpu_work_s
        } else {
            0.0
        }
    }
}

/// Time spent in the three MoE phases, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeTimings {
    pub router_s: f64,
    pub copy_s: f64,
    /// Latent projections, expert up/down, combine, routed norm and the shared
    /// expert.
    pub expert_s: f64,
}

/// Prompt-batch phase breakdown.
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchMoeTimings {
    pub router_s: f64,
    pub shared_s: f64,
    /// Time spent loading expert chunks from SSD/RAM/PCIe.
    pub load_s: f64,
    /// WMMA, dequantization, gather/quant/scatter and latent projections.
    pub expert_s: f64,
    pub combine_s: f64,
    pub other_s: f64,
}

/// CPU expert runtime chosen from the stored PC measurement (or an override).
pub struct CpuExpertRuntime {
    pub kernel: CpuKernel,
    pub pool: Arc<ExpertPool>,
}

struct OverlapLayerEvents {
    start: GpuEvent,
    router_done: GpuEvent,
    attn_start: GpuEvent,
    attn_end: GpuEvent,
    gpu_experts_start: GpuEvent,
    gpu_done: GpuEvent,
    combine_start: GpuEvent,
    end: GpuEvent,
    cpu_work_s: f64,
    host_wait_s: f64,
    gpu_idle_wait_s: f64,
    cpu_late: bool,
    vram_hits: u64,
    misses: u64,
    gpu_experts: u64,
    pcie_experts: u64,
    cpu_experts: u64,
    probe: bool,
    contended: bool,
}

struct PendingOverlapEvents {
    start: GpuEvent,
    router_done: GpuEvent,
    attn_start: GpuEvent,
    attn_end: GpuEvent,
    gpu_experts_start: GpuEvent,
    gpu_done: GpuEvent,
    combine_start: GpuEvent,
    end: GpuEvent,
}

struct CpuWait {
    rx: mpsc::Receiver<Result<(), String>>,
    handle: JoinHandle<()>,
}

struct PciePending {
    started: Instant,
    missed: usize,
    candidate: usize,
    eligible: bool,
}

struct OverlapRuntime {
    ring: OverlapRing,
    pcie: PcieShareController,
    cpu_load: OtherCpuLoad,
    copy_stream: GpuStream,
    copy_event: GpuEvent,
    copy_event_recorded: bool,
    gpu_done_event: GpuEvent,
    latent_dev: DeviceBuf<f32>,
    combine_weights_pinned: HostPinnedBuf,
    pending_cpu: Option<CpuWait>,
    pending_router: Option<(usize, i32)>,
    cpu_started: Option<Instant>,
    next_sequence: u64,
    /// Cumulative signed CPU-late count.  One move is made per four net late
    /// layers; isolated one-layer noise cannot flip the share immediately.
    late_score: f64,
    /// Previous layer's per-miss timing window, closed at the next router
    /// wait.  The last layer of a token is dropped at the next token start so
    /// token selection and request waits are never included.
    pcie_pending: Option<PciePending>,
    /// Router-wait meeting point that starts the current layer's host timing.
    pcie_window_start: Option<Instant>,
    /// After a contention window ends, hold the pre-contention base share for
    /// 64 layers before resuming normal adaptation.
    recovery_layers_remaining: u64,
    wait_timeout: Duration,
    max_spins: i32,
    timing_active: bool,
    pending_events: Option<PendingOverlapEvents>,
    timing_layers: Vec<OverlapLayerEvents>,
}

impl OverlapRuntime {
    /// Update the other-CPU contention state and the controller's temporary
    /// all-PCIe override.  Returns whether contention is currently active.
    fn update_contention(&mut self) -> bool {
        if self.pcie.is_fixed() {
            return false;
        }
        let before = self.pcie.is_contended();
        let sampled = self.cpu_load.sample();
        if sampled != before {
            self.pcie.set_contended(sampled);
            let after = self.pcie.is_contended();
            if after != before {
                if after {
                    eprintln!(
                        "[overlap] CPU contention detected: effective PCIe share 100% (base {:.1}%)",
                        self.pcie.share_pct()
                    );
                } else {
                    eprintln!(
                        "[overlap] CPU contention ended: base PCIe share {:.1}%",
                        self.pcie.share_pct()
                    );
                }
                self.late_score = 0.0;
                if !after {
                    self.recovery_layers_remaining = 64;
                }
            }
        }
        self.pcie.is_contended()
    }
}

/// Raw pointer to one choice's output slice; the pool's `WorkItem` needs Sync
/// while each task writes a disjoint range of the model's host buffer.
#[derive(Clone, Copy)]
struct CpuDownPtr(*mut f32);
unsafe impl Send for CpuDownPtr {}
unsafe impl Sync for CpuDownPtr {}

struct CpuExpertTask<'a> {
    kernel: CpuKernel,
    up_dtype: GgmlType,
    down_dtype: GgmlType,
    d: usize,
    f: usize,
    up: &'a [u8],
    down: &'a [u8],
    copy: Option<&'a [u8]>,
    latent: &'a [f32],
    out: CpuDownPtr,
    errors: &'a std::sync::Mutex<Vec<String>>,
    choice: usize,
}

impl WorkItem for CpuExpertTask<'_> {
    fn run(&self, _worker: usize) {
        let out = unsafe { std::slice::from_raw_parts_mut(self.out.0, self.d) };
        if let Err(e) = expert_forward(
            self.kernel,
            self.up_dtype,
            self.down_dtype,
            self.d,
            self.f,
            self.up,
            self.down,
            self.copy,
            self.latent,
            1,
            None,
            out,
        ) {
            if let Ok(mut errs) = self.errors.lock() {
                errs.push(format!("choice {}: {e}", self.choice));
            }
        }
    }
}

/// Owned CPU task for the overlap path.  The pointed-to RAM ranges are
/// protected by the warehouse for the whole layer and the pinned output
/// buffer lives in the overlap ring; the model waits for the job before
/// moving to the next layer.
struct OverlapCpuTask {
    kernel: CpuKernel,
    up_dtype: GgmlType,
    down_dtype: GgmlType,
    d: usize,
    f: usize,
    up_ptr: *const u8,
    up_len: usize,
    down_ptr: *const u8,
    down_len: usize,
    copy_ptr: Option<*const u8>,
    copy_len: usize,
    latent: Arc<Vec<f32>>,
    out_ptr: *mut f32,
    errors: Arc<Mutex<Vec<String>>>,
    choice: usize,
}

unsafe impl Send for OverlapCpuTask {}
unsafe impl Sync for OverlapCpuTask {}

impl WorkItem for OverlapCpuTask {
    fn run(&self, _worker: usize) {
        let up = unsafe { std::slice::from_raw_parts(self.up_ptr, self.up_len) };
        let down = unsafe { std::slice::from_raw_parts(self.down_ptr, self.down_len) };
        let copy = self
            .copy_ptr
            .map(|p| unsafe { std::slice::from_raw_parts(p, self.copy_len) });
        let out = unsafe { std::slice::from_raw_parts_mut(self.out_ptr, self.d) };
        if let Err(e) = expert_forward(
            self.kernel,
            self.up_dtype,
            self.down_dtype,
            self.d,
            self.f,
            up,
            down,
            copy,
            &self.latent[..self.d],
            1,
            None,
            out,
        ) {
            if let Ok(mut errs) = self.errors.lock() {
                errs.push(format!("choice {}: {e}", self.choice));
            }
        }
    }
}

/// Router result read from a pinned overlap ring slot.
pub struct OverlapRouterData {
    pub slot: usize,
    pub sequence: i32,
    pub ids: Vec<u32>,
    pub probs: Vec<f32>,
    pub latent: Vec<f32>,
}

/// GPU-only router prefetch.  The router kernel and its top-k D2H copy run
/// on a side stream that waits only for `read_shortcut`; the host waits on
/// this event inside the MoE layer while attention runs on the compute
/// stream.  Neither the router compute nor the host round-trip sits on the
/// critical path.
struct RouterPrefetch {
    ids_host: HostPinnedBuf,
    probs_host: HostPinnedBuf,
    event: GpuEvent,
    pending_layer: Option<usize>,
}

/// Lazily-allocated verify-batch runtime (up to 8 candidate tokens).
/// Reuses `NanoMoeModel::router_stream` for both overlapped batched router
/// prefetch and miss expert copies — no extra `GpuStream` is created, and
/// nothing here is allocated when speculative verification is not used.
struct VerifyRuntime {
    router_sel_dev: DeviceBuf<f32>,
    router_prob_dev: DeviceBuf<f32>,
    topk_probs_dev: DeviceBuf<f32>,
    topk_ids_dev: DeviceBuf<u32>,
    topk_ids_pinned: HostPinnedBuf,
    topk_probs_pinned: HostPinnedBuf,
    /// 11 slots of `verify_cap * 4` bytes: [0] combine_weights, [1..6] hit
    /// metadata, [6..11] miss metadata.
    meta_pinned: HostPinnedBuf,
    router_done: GpuEvent,
    ram_copy_done: GpuEvent,
    copy_done: GpuEvent,
    pending_router: Option<(usize, usize)>,
    seq_idx_dev: DeviceBuf<u32>,
    meta_dev: DeviceBuf<u32>,
    miss_ptrs_pinned: HostPinnedBuf,
    miss_ptrs_dev: DeviceBuf<u64>,
    ssd_ptrs_pinned: HostPinnedBuf,
    ssd_ptrs_dev: DeviceBuf<u64>,
    scratch_slots: Option<DeviceBuf<u8>>,
    scratch_stride: usize,
    scratch_cap: usize,
    scratch_init: bool,
    weights_dev: DeviceBuf<f32>,
    latent_dev: DeviceBuf<f32>,
    q8_latent_dev: DeviceBuf<u8>,
    /// Quantized input of a latent projection on the router stream, the latent
    /// rows for the CPU, and the CPU's expert outputs per output slot.
    routed_q8_dev: DeviceBuf<u8>,
    cpu_latent_pinned: HostPinnedBuf,
    cpu_down_pinned: HostPinnedBuf,
    down_out_dev: DeviceBuf<f32>,
    hit_up_dev: DeviceBuf<f32>,
    hit_q8_dev: DeviceBuf<u8>,
    miss_up_dev: DeviceBuf<f32>,
    miss_q8_dev: DeviceBuf<u8>,
    routed_result_dev: DeviceBuf<f32>,
    routed_norm_out_dev: DeviceBuf<f32>,
    latent_up_out_dev: DeviceBuf<f32>,
    prof_router_wait_s: f64,
    prof_ensure_host_s: f64,
    prof_miss_groups: u64,
    prof_miss_items: u64,
}

impl VerifyRuntime {
    fn new(
        n_embd: usize,
        n_expert: usize,
        used: usize,
        tokens: usize,
        d: usize,
        max_f: usize,
        scratch_stride: usize,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let verify_cap = tokens * used;
        let up_blocks = d / 256;
        let max_down_blocks = max_f / 256;
        let seq_idx: Vec<u32> = (0..verify_cap as u32).collect();
        Ok(Self {
            router_sel_dev: DeviceBuf::<f32>::alloc(tokens * n_expert)?,
            router_prob_dev: DeviceBuf::<f32>::alloc(tokens * n_expert)?,
            topk_probs_dev: DeviceBuf::<f32>::alloc(verify_cap)?,
            topk_ids_dev: DeviceBuf::<u32>::alloc(verify_cap)?,
            topk_ids_pinned: HostPinnedBuf::alloc(verify_cap * 4, false)?,
            topk_probs_pinned: HostPinnedBuf::alloc(verify_cap * 4, false)?,
            meta_pinned: HostPinnedBuf::alloc(16 * verify_cap * 4, false)?,
            router_done: GpuEvent::new()?,
            ram_copy_done: GpuEvent::new()?,
            copy_done: GpuEvent::new()?,
            pending_router: None,
            seq_idx_dev: gpu::upload_slice_pinned(&seq_idx, Some(stream))?,
            meta_dev: DeviceBuf::<u32>::alloc(16 * verify_cap)?,
            miss_ptrs_pinned: HostPinnedBuf::alloc(verify_cap * 8, false)?,
            miss_ptrs_dev: DeviceBuf::<u64>::alloc(verify_cap)?,
            ssd_ptrs_pinned: HostPinnedBuf::alloc(verify_cap * 8, false)?,
            ssd_ptrs_dev: DeviceBuf::<u64>::alloc(verify_cap)?,
            scratch_slots: None,
            scratch_stride,
            scratch_cap: 0,
            scratch_init: false,
            weights_dev: DeviceBuf::<f32>::alloc(verify_cap)?,
            latent_dev: DeviceBuf::<f32>::alloc(tokens * d)?,
            q8_latent_dev: DeviceBuf::<u8>::alloc(tokens * up_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?,
            routed_q8_dev: DeviceBuf::<u8>::alloc(tokens * (n_embd / 32) * 40)?,
            cpu_latent_pinned: HostPinnedBuf::alloc(tokens * d * 4, false)?,
            cpu_down_pinned: HostPinnedBuf::alloc(verify_cap * d * 4, false)?,
            down_out_dev: DeviceBuf::<f32>::alloc(verify_cap * d)?,
            hit_up_dev: DeviceBuf::<f32>::alloc(verify_cap * max_f)?,
            hit_q8_dev: DeviceBuf::<u8>::alloc(
                verify_cap * max_down_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES,
            )?,
            miss_up_dev: DeviceBuf::<f32>::alloc(verify_cap * max_f)?,
            miss_q8_dev: DeviceBuf::<u8>::alloc(
                verify_cap * max_down_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES,
            )?,
            routed_result_dev: DeviceBuf::<f32>::alloc(tokens * d)?,
            routed_norm_out_dev: DeviceBuf::<f32>::alloc(tokens * d)?,
            latent_up_out_dev: DeviceBuf::<f32>::alloc(tokens * n_embd)?,
            prof_router_wait_s: 0.0,
            prof_ensure_host_s: 0.0,
            prof_miss_groups: 0,
            prof_miss_items: 0,
        })
    }
}

/// The routed-expert model: per-layer slot pools plus shared scratch buffers.
pub struct NanoMoeModel {
    pub cfg: NanoConfig,
    pub layers: Vec<Option<NanoMoeLayer>>,
    pub slot_total: usize,
    /// VRAM slot pools, RAM cache and SSD reader shared by every MoE layer.
    pub warehouse: ExpertWarehouse,
    topk_probs_dev: DeviceBuf<f32>,
    topk_ids_dev: DeviceBuf<u32>,
    /// Pinned host mirror for the force-resident diagnostic's H2D copy.
    topk_ids_host: HostPinnedBuf,
    /// Persistent scratch for the split router's full logits/probabilities.
    router_logits_dev: DeviceBuf<f32>,
    router_probs_dev: DeviceBuf<f32>,
    /// Pinned host mirror of the combine weights.  It is kept alive in the
    /// model until the asynchronous H2D copy has been ordered by the stream
    /// (the next MoE layer's router sync, or the timing sync/end of the run).
    combine_weights_host: HostPinnedBuf,
    combine_weights_dev: DeviceBuf<f32>,
    /// Optional CPU expert execution (single-token, from RAM copies).
    pub cpu_experts: Option<CpuExpertRuntime>,
    /// Overlap runtime (pinned router/CPU ring, copy stream and PCIe
    /// share controller).  Created by `configure_cpu_experts`.
    overlap: Option<OverlapRuntime>,
    /// True during a GPU-only warm-up pass: the overlap path is bypassed but
    /// the configured CPU runtime and pinned ring stay allocated.
    overlap_paused: bool,
    /// Asynchronous router result for the GPU-only path.
    router_prefetch: Option<RouterPrefetch>,
    /// Side stream for the GPU-only router prefetch.  The router waits on an
    /// event recorded after the shortcut read, then runs concurrently with
    /// the attention kernels on the compute stream.  The host waits for its
    /// event before selecting experts, so no compute stream dependency is
    /// needed for the router result itself.
    router_stream: GpuStream,
    router_start_event: GpuEvent,
    /// Task 17 diagnostic: replace post-router misses with resident experts.
    force_resident: bool,
    /// Number of selected slots replaced by the force-resident diagnostic.
    force_resident_misses: u64,
    /// Task 17 per-layer expert-compute HIP graphs.  `None` until
    /// [`Self::init_expert_graphs`] is called, or for a layer that is not MoE.
    expert_graphs: Vec<Option<ExpertGraph>>,
    /// Pinned host buffer for CPU expert down outputs.  It is reused but must
    /// stay alive until the asynchronous H2D copy has been ordered; the next
    /// MoE layer's router sync happens before it is overwritten.
    cpu_down_host: HostPinnedBuf,
    /// Lazily-allocated speculative verify scratch (remains `None` when MTP is off).
    verify: Option<VerifyRuntime>,
    /// Batch size the next `VerifyRuntime` is allocated for.
    verify_tokens: usize,
    /// Maximum expert slot stride across MoE layers, for lazy verify scratch.
    verify_scratch_stride: usize,
    /// Computes some missed experts of verify batches on the CPU.
    verify_cpu: Option<VerifyCpu>,
}

/// Persistent inputs and intermediates for one captured expert-compute graph.
/// Every buffer is allocated before capture so replay never allocates.
struct ExpertGraphScratch {
    input_routed: DeviceBuf<f32>,
    input_shared: DeviceBuf<f32>,
    routed_q8: DeviceBuf<u8>,
    latent: DeviceBuf<f32>,
    q8_latent: DeviceBuf<u8>,
    up: DeviceBuf<f32>,
    q8_act: DeviceBuf<u8>,
    down: DeviceBuf<f32>,
    routed_result: DeviceBuf<f32>,
    routed_norm_out: DeviceBuf<f32>,
    latent_up_q8: DeviceBuf<u8>,
    latent_up_out: DeviceBuf<f32>,
    shared_q8_in: DeviceBuf<u8>,
    shared_up_out: DeviceBuf<f32>,
    shared_q8_act: DeviceBuf<u8>,
    out: DeviceBuf<f32>,
}

struct ExpertGraph {
    scratch: ExpertGraphScratch,
    exec: GpuGraphExec,
}

impl NanoMoeModel {
    /// Upload the router, latent and routed-norm weights and build the
    /// warehouse that owns the per-layer VRAM slot pools.  `total_slots` is
    /// requested as an even split across MoE layers; it is reduced if free
    /// VRAM cannot hold it while leaving the 1 GiB workspace reserve.
    pub fn from_cpu(
        cpu: &NanoCpuModel,
        total_slots: usize,
        warehouse_config: WarehouseConfig,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        Self::from_cpu_with_kv_share(
            cpu,
            total_slots,
            warehouse_config,
            0,
            0,
            stream,
        )
    }

    /// Build the expert model with an optional shared KV/expert arena.  When
    /// `max_kv_chunks` is nonzero, that many `kv_chunk_bytes` chunks are
    /// reserved for KV, and up to `lend_chunks` of them are initially lent to
    /// expert layers.  `total_slots` is the requested expert count at zero
    /// context; base slots plus borrowed chunk slots use it.
    pub fn from_cpu_with_kv_share(
        cpu: &NanoCpuModel,
        total_slots: usize,
        warehouse_config: WarehouseConfig,
        max_kv_chunks: usize,
        kv_chunk_bytes: usize,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let cfg = cpu.cfg.clone();
        let gguf = &cpu.gguf;
        let n_layer = cfg.n_layer;
        let n_embd = cfg.n_embd;
        let n_expert = cfg.n_expert;
        let used = cfg.n_expert_used;
        let d = cfg.moe_latent_size;
        if d % 256 != 0 {
            return Err(format!("moe_latent_size {d} is not a multiple of 256"));
        }
        let n_moe = (0..n_layer).filter(|&il| cfg.is_moe(il)).count();
        if n_moe == 0 {
            return Err("model has no MoE layers".into());
        }
        if total_slots < n_moe * used {
            return Err(format!(
                "expert slot total {total_slots} is below {n_moe} layers x {used} used experts"
            ));
        }
        let initial_base_slots = total_slots / n_moe;
        let initial_extra_slots = total_slots % n_moe;

        let mut layers = Vec::with_capacity(n_layer);
        let mut specs = Vec::with_capacity(n_moe * n_expert);
        let mut layer_configs = Vec::with_capacity(n_moe);
        let mut slot_strides = Vec::with_capacity(n_moe);
        let mut layer_index = 0usize;
        for il in 0..n_layer {
            if !cfg.is_moe(il) {
                layers.push(None);
                continue;
            }
            let capacity =
                initial_base_slots + usize::from(layer_index < initial_extra_slots);
            layer_index += 1;
            if capacity < used {
                return Err(format!(
                    "layer {il}: slot capacity {capacity} is below n_expert_used {used}"
                ));
            }

            let gate_info = gguf.tensor_info(&format!("blk.{il}.ffn_gate_inp.weight"))?;
            if gate_info.dims != vec![n_embd, n_expert] {
                return Err(format!(
                    "blk.{il}.ffn_gate_inp.weight: unexpected dims {:?}",
                    gate_info.dims
                ));
            }
            let gate_host =
                crate::tensor::load_tensor_f32(gguf, &format!("blk.{il}.ffn_gate_inp.weight"))?.1;
            if gate_host.len() != n_embd * n_expert {
                return Err(format!(
                    "blk.{il}.ffn_gate_inp.weight: expected {n_embd}x{n_expert} values, got {}",
                    gate_host.len()
                ));
            }
            let gate = gpu::upload_slice_pinned(&gate_host, Some(stream))?;
            let mut gate_t_host = vec![0.0f32; n_embd * n_expert];
            for expert in 0..n_expert {
                for j in 0..n_embd {
                    gate_t_host[j * n_expert + expert] = gate_host[expert * n_embd + j];
                }
            }
            let gate_t = gpu::upload_slice_pinned(&gate_t_host, Some(stream))?;
            let bias_info = gguf.tensor_info(&format!("blk.{il}.exp_probs_b.bias"))?;
            if bias_info.dims != vec![n_expert] {
                return Err(format!(
                    "blk.{il}.exp_probs_b.bias: unexpected dims {:?}",
                    bias_info.dims
                ));
            }
            let bias = load_f32_tensor(gguf, &format!("blk.{il}.exp_probs_b.bias"), stream)?;
            if bias.len() != n_expert {
                return Err(format!(
                    "blk.{il}.exp_probs_b.bias: expected {n_expert} values, got {}",
                    bias.len()
                ));
            }
            let routed_norm_info = gguf.tensor_info(&format!("blk.{il}.ffn_routed_norm.weight"))?;
            if routed_norm_info.dims != vec![d] {
                return Err(format!(
                    "blk.{il}.ffn_routed_norm.weight: unexpected dims {:?}",
                    routed_norm_info.dims
                ));
            }
            let routed_norm =
                load_f32_tensor(gguf, &format!("blk.{il}.ffn_routed_norm.weight"), stream)?;
            if routed_norm.len() != d {
                return Err(format!(
                    "blk.{il}.ffn_routed_norm.weight: expected {d} values, got {}",
                    routed_norm.len()
                ));
            }

            let latent_down =
                GpuQuantMatrix::upload(gguf, &format!("blk.{il}.ffn_latent_down.weight"), stream)?;
            if latent_down.rows != d || latent_down.cols != n_embd {
                return Err(format!(
                    "blk.{il}.ffn_latent_down.weight: expected rows {d} cols {n_embd}, got {}x{}",
                    latent_down.rows, latent_down.cols
                ));
            }
            let latent_up =
                GpuQuantMatrix::upload(gguf, &format!("blk.{il}.ffn_latent_up.weight"), stream)?;
            if latent_up.rows != n_embd || latent_up.cols != d {
                return Err(format!(
                    "blk.{il}.ffn_latent_up.weight: expected rows {n_embd} cols {d}, got {}x{}",
                    latent_up.rows, latent_up.cols
                ));
            }

            let f = cfg.n_ff_exp[il];
            if f % 256 != 0 {
                return Err(format!("layer {il}: expert width {f} is not a multiple of 256"));
            }
            let up_info = gguf.tensor_info(&format!("blk.{il}.ffn_up_exps.weight"))?;
            let down_info = gguf.tensor_info(&format!("blk.{il}.ffn_down_exps.weight"))?;
            if up_info.dims != vec![d, f, n_expert] {
                return Err(format!(
                    "blk.{il}.ffn_up_exps.weight: unexpected dims {:?}",
                    up_info.dims
                ));
            }
            if down_info.dims != vec![f, d, n_expert] {
                return Err(format!(
                    "blk.{il}.ffn_down_exps.weight: unexpected dims {:?}",
                    down_info.dims
                ));
            }
            let up_dtype = up_info.dtype;
            let down_dtype = down_info.dtype;
            if !supported_expert_type(up_dtype) || !supported_expert_type(down_dtype) {
                return Err(format!(
                    "layer {il}: unsupported expert formats {up_dtype:?}/{down_dtype:?}"
                ));
            }
            if up_info.byte_size() % n_expert != 0 || down_info.byte_size() % n_expert != 0 {
                return Err(format!("layer {il}: expert tensor size is not divisible by {n_expert}"));
            }
            let up_per_expert = up_info.byte_size() / n_expert;
            let down_per_expert = down_info.byte_size() / n_expert;
            let up_row_bytes = quant::row_bytes(up_dtype, d)?;
            let down_row_bytes = quant::row_bytes(down_dtype, f)?;
            if up_row_bytes * f != up_per_expert || down_row_bytes * d != down_per_expert {
                return Err(format!("layer {il}: expert row geometry mismatch"));
            }
            let down_offset = align16(up_per_expert);
            let slot_bytes = down_offset + down_per_expert;
            let slot_stride = align16(slot_bytes);
            let up_base = gguf.data_offset as u64 + up_info.offset as u64;
            let down_base = gguf.data_offset as u64 + down_info.offset as u64;
            for expert in 0..n_expert {
                specs.push(ExpertSpec {
                    layer: il as u32,
                    expert: expert as u32,
                    up: ExpertPart {
                        file_offset: up_base + (expert * up_per_expert) as u64,
                        bytes: up_per_expert,
                    },
                    down: ExpertPart {
                        file_offset: down_base + (expert * down_per_expert) as u64,
                        bytes: down_per_expert,
                    },
                    cpu_copy_bytes: unpacked_down_bytes(down_dtype, d, f)?,
                });
            }
            layer_configs.push(LayerConfig {
                layer: il as u32,
                slot_capacity: capacity,
            });
            slot_strides.push(slot_stride);
            layers.push(Some(NanoMoeLayer {
                layer: il,
                gate,
                gate_t,
                bias,
                latent_down,
                latent_up,
                routed_norm,
                up_dtype,
                down_dtype,
                up_row_bytes,
                down_row_bytes,
                down_offset,
            }));
        }

        // With the shared KV/expert arena, reserve one chunk per 4,096-token
        // KV slab and lend as many of those chunks to expert layers as the
        // requested zero-context slot count allows.  When `max_kv_chunks` is
        // zero this is the original base-only allocation.
        let min_base_slots = n_moe * used;
        let (base_total, lend_chunks, borrowed_slots, kv_bytes) = if max_kv_chunks > 0 {
            if kv_chunk_bytes == 0 {
                return Err("shared KV chunks require a positive chunk size".into());
            }
            let mut borrowed = 0usize;
            let mut lent = 0usize;
            for chunk in 0..max_kv_chunks {
                let slots = kv_chunk_bytes / slot_strides[chunk % n_moe];
                if slots == 0 {
                    return Err(format!(
                        "shared KV chunk of {kv_chunk_bytes} bytes cannot hold a slot of {} bytes",
                        slot_strides[chunk % n_moe]
                    ));
                }
                if total_slots < borrowed + slots + min_base_slots {
                    break;
                }
                borrowed += slots;
                lent += 1;
            }
            if total_slots < borrowed + min_base_slots {
                return Err(format!(
                    "expert slot total {total_slots} cannot cover {borrowed} borrowed chunk slots plus {min_base_slots} minimum base slots"
                ));
            }
            let kv_bytes = max_kv_chunks
                .checked_mul(kv_chunk_bytes)
                .ok_or("shared KV chunk bytes overflow")?;
            (total_slots - borrowed, lent, borrowed, kv_bytes)
        } else {
            (total_slots, 0, 0, 0)
        };
        let base_slots = base_total / n_moe;
        let extra_slots = base_total % n_moe;
        for (i, config) in layer_configs.iter_mut().enumerate() {
            config.slot_capacity = base_slots + usize::from(i < extra_slots);
        }

        // Keep at least 1 GiB of VRAM for the per-token buffers and the
        // driver.  If another program (or a larger KV cache) has already
        // consumed VRAM, reduce the requested expert slots instead of letting
        // a later allocation fail.  The slot pools are allocated below, so
        // this check sees the real free VRAM.
        let requested_slots: usize = base_total + borrowed_slots;
        if let Ok(free) = gpu::free_mem_bytes(0) {
            let usable = free.saturating_sub(VRAM_WORKSPACE_RESERVE_BYTES as usize);
            let mut total_bytes: u64 = layer_configs
                .iter()
                .zip(&slot_strides)
                .map(|(l, &s)| l.slot_capacity as u64 * s as u64)
                .sum::<u64>()
                + kv_bytes as u64;
            if total_bytes > usable as u64 {
                let mut caps: Vec<usize> =
                    layer_configs.iter().map(|l| l.slot_capacity).collect();
                while total_bytes > usable as u64 {
                    let mut best: Option<usize> = None;
                    for (i, &cap) in caps.iter().enumerate() {
                        if cap > used && best.map_or(true, |b| cap > caps[b]) {
                            best = Some(i);
                        }
                    }
                    let Some(i) = best else {
                        return Err(format!(
                            "not enough free VRAM ({free} bytes, reserve {VRAM_WORKSPACE_RESERVE_BYTES}) for {max_kv_chunks} KV chunks ({kv_bytes} bytes) plus minimum {n_moe} layers x {used} used experts"
                        ));
                    };
                    caps[i] -= 1;
                    total_bytes -= slot_strides[i] as u64;
                }
                for (config, &cap) in layer_configs.iter_mut().zip(&caps) {
                    config.slot_capacity = cap;
                }
                let actual: usize = caps.iter().sum::<usize>() + borrowed_slots;
                eprintln!(
                    "[warehouse] free VRAM {:.3} GiB, reserve {:.3} GiB, KV chunks {} ({:.3} GiB): expert slots reduced from {} to {}",
                    free as f64 / (1u64 << 30) as f64,
                    VRAM_WORKSPACE_RESERVE_BYTES as f64 / (1u64 << 30) as f64,
                    max_kv_chunks,
                    kv_bytes as f64 / (1u64 << 30) as f64,
                    requested_slots,
                    actual
                );
            }
        }
        let mut warehouse_config = warehouse_config;
        if max_kv_chunks > 0 {
            warehouse_config.kv_share = Some(KvChunkShareConfig {
                max_chunks: max_kv_chunks,
                chunk_bytes: kv_chunk_bytes,
                lend_chunks,
            });
        } else {
            warehouse_config.kv_share = None;
        }
        let preload = warehouse_config.preload_all_ram;
        let mut warehouse = ExpertWarehouse::new(
            Some(cpu.path.as_path()),
            specs,
            layer_configs,
            warehouse_config,
            Some(stream),
        )?;
        let actual_slots = warehouse.slot_total();
        if max_kv_chunks > 0 {
            eprintln!(
                "[kv-share] reserved {} KV chunks ({:.3} GiB), base slots {}, lent {} chunks ({} slots), total {} slots",
                max_kv_chunks,
                (max_kv_chunks * kv_chunk_bytes) as f64 / (1u64 << 30) as f64,
                actual_slots.saturating_sub(borrowed_slots),
                lend_chunks,
                borrowed_slots,
                actual_slots
            );
        }
        if let Some(cc) = warehouse.config().counts.clone() {
            let loaded = warehouse.warm_start(Some(stream))?;
            if loaded > 0 {
                if cc.warm_start {
                    eprintln!(
                        "[counts] warm start loaded {loaded} nonzero expert counts and filled VRAM/RAM"
                    );
                } else {
                    eprintln!(
                        "[counts] loaded {loaded} prior expert counts for later saving (warm start disabled)"
                    );
                }
            }
        }
        if preload {
            let loaded = warehouse.preload_all_to_ram(Some(stream))?;
            if loaded != warehouse.expert_count() {
                return Err(format!(
                    "preload loaded {loaded} of {} experts",
                    warehouse.expert_count()
                ));
            }
        }
        let topk_probs_dev = DeviceBuf::<f32>::alloc(used)?;
        let topk_ids_dev = DeviceBuf::<u32>::alloc(used)?;
        let topk_ids_host =
            HostPinnedBuf::alloc(used * std::mem::size_of::<u32>(), false)?;
        let router_logits_dev = DeviceBuf::<f32>::alloc(n_expert)?;
        let router_probs_dev = DeviceBuf::<f32>::alloc(n_expert)?;
        let mut combine_weights_host =
            HostPinnedBuf::alloc(used * std::mem::size_of::<f32>(), false)?;
        combine_weights_host.as_mut_slice().fill(0);
        let combine_weights_dev = DeviceBuf::<f32>::alloc(used)?;
        let cpu_down_host =
            HostPinnedBuf::alloc(used * d * std::mem::size_of::<f32>(), false)?;
        let verify_scratch_stride = slot_strides.iter().copied().max().unwrap_or(0);
        Ok(Self {
            cfg,
            layers,
            slot_total: actual_slots,
            warehouse,
            topk_probs_dev,
            topk_ids_dev,
            topk_ids_host,
            router_logits_dev,
            router_probs_dev,
            combine_weights_host,
            combine_weights_dev,
            cpu_experts: None,
            overlap: None,
            overlap_paused: false,
            router_prefetch: Some(RouterPrefetch {
                ids_host: HostPinnedBuf::alloc(used * std::mem::size_of::<u32>(), false)?,
                probs_host: HostPinnedBuf::alloc(used * std::mem::size_of::<f32>(), false)?,
                event: GpuEvent::new()?,
                pending_layer: None,
            }),
            router_stream: GpuStream::new()?,
            router_start_event: GpuEvent::new()?,
            force_resident: false,
            force_resident_misses: 0,
            expert_graphs: (0..n_layer).map(|_| None).collect(),
            cpu_down_host,
            verify_cpu: None,
            verify: None,
            verify_scratch_stride,
            verify_tokens: 8,
        })
    }

    /// Sum of the slot bytes allocated across all MoE layers.
    pub fn slot_bytes_total(&self) -> usize {
        self.warehouse.slot_bytes_total()
    }

    /// Slot capacity and bytes for each MoE layer, for diagnostics.
    pub fn slot_plan(&self) -> Vec<(usize, usize, usize)> {
        self.warehouse.slot_plan()
    }

    /// Start one model token's use-count window.
    pub fn begin_token(&mut self) {
        self.warehouse.begin_token();
    }

    /// Decay the use counters and do the periodic counts save after
    /// the token's selections have been observed.
    pub fn end_token(&mut self) {
        self.warehouse.end_token();
    }

    /// After reading a prompt, replan VRAM/RAM once from the counts
    /// observed so far and save them.  No-op when placement is frozen.
    pub fn prompt_boundary(&mut self, stream: &GpuStream) -> Result<usize, String> {
        let changed = self.warehouse.replan_after_prompt(Some(stream))?;
        self.warehouse.save_counts()?;
        Ok(changed)
    }

    /// Queue the post-prompt refill without copying.  The caller emits the
    /// first token before any VRAM or RAM copy starts.
    pub fn prompt_boundary_deferred(
        &mut self,
        stream: &GpuStream,
    ) -> Result<PromptRefillPlan, String> {
        self.warehouse.begin_prompt_refill(Some(stream))
    }

    /// One bounded slice of the queued post-prompt refill.
    pub fn prompt_refill_step(
        &mut self,
        stream: &GpuStream,
        max_vram: usize,
        max_ram: usize,
        budget: Duration,
    ) -> Result<PromptRefillProgress, String> {
        self.warehouse
            .prompt_refill_step(Some(stream), max_vram, max_ram, Some(budget))
    }

    /// Finish the queued post-prompt refill after a short answer or at exit.
    pub fn finish_prompt_refill(
        &mut self,
        stream: &GpuStream,
    ) -> Result<PromptRefillProgress, String> {
        self.warehouse.finish_prompt_refill(Some(stream))
    }

    pub fn prompt_refill_status(&self) -> PromptRefillProgress {
        self.warehouse.prompt_refill_status()
    }

    /// Save the current decayed counts to the configured counts file.
    pub fn save_counts(&self) -> Result<(), String> {
        if self.force_resident {
            return Ok(());
        }
        self.warehouse.save_counts()
    }

    pub fn reset_counts(&mut self) {
        self.warehouse.reset_conversation_counts();
    }

    pub fn set_force_resident(&mut self, enabled: bool) {
        self.force_resident = enabled;
    }

    pub fn force_resident_misses(&self) -> u64 {
        self.force_resident_misses
    }

    pub fn expert_graph_count(&self) -> usize {
        self.expert_graphs.iter().filter(|g| g.is_some()).count()
    }

    /// Capture one reusable HIP graph per MoE layer.  The graph starts after
    /// the router round-trip and the warehouse residency step, so it never
    /// contains a host wait, allocation, or expert copy.  Expert addresses are
    /// read through the warehouse's per-layer device table on every replay,
    /// so loading or evicting an expert needs no graph rebuild.  The two
    /// per-token inputs are copied into persistent buffers before replay and
    /// the result is copied to a fresh output buffer for the caller.
    pub fn init_expert_graphs(
        &mut self,
        gpu: &NanoGpuModel,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if self.overlap.is_some() {
            return Err("expert graphs require the GPU-only path; the overlap runtime is configured".into());
        }
        if self.cpu_experts.is_some() {
            return Err("expert graphs require the GPU-only path; CPU expert execution is configured".into());
        }
        if self.expert_graphs.iter().any(|g| g.is_some()) {
            return Ok(());
        }
        for layer in 0..self.cfg.n_layer {
            if self.layers[layer].is_none() {
                continue;
            }
            let graph = self.capture_expert_graph(gpu, layer, stream)?;
            self.expert_graphs[layer] = Some(graph);
        }
        Ok(())
    }

    fn capture_expert_graph(
        &self,
        gpu: &NanoGpuModel,
        layer: usize,
        stream: &GpuStream,
    ) -> Result<ExpertGraph, String> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let used = cfg.n_expert_used;
        let d = cfg.moe_latent_size;
        let n_expert = cfg.n_expert;
        let f = *cfg
            .n_ff_exp
            .get(layer)
            .ok_or_else(|| format!("layer {layer}: missing FFN width"))?;
        if n_embd % 32 != 0 || d % 32 != 0 || f % 32 != 0 || d % 256 != 0 || f % 256 != 0 {
            return Err(format!(
                "layer {layer}: expert graph needs n_embd/d/f multiples of 32 and d/f multiples of 256 (n_embd={n_embd}, d={d}, f={f})"
            ));
        }
        let l = self
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .ok_or_else(|| format!("layer {layer} is not a MoE layer"))?;
        let gpu_layer = gpu
            .layers
            .get(layer)
            .ok_or_else(|| format!("layer {layer} is missing GPU weights"))?;
        let gpu_moe = gpu_layer
            .moe
            .as_ref()
            .ok_or_else(|| format!("layer {layer} has no shared expert weights"))?;
        let table_dev = self.warehouse.layer_table_dev(layer as u32)?;
        let up_blocks = d / 256;
        let down_blocks = f / 256;

        let mut scratch = ExpertGraphScratch {
            input_routed: DeviceBuf::<f32>::alloc(n_embd)?,
            input_shared: DeviceBuf::<f32>::alloc(n_embd)?,
            routed_q8: DeviceBuf::<u8>::alloc((n_embd / 32) * 40)?,
            latent: DeviceBuf::<f32>::alloc(d)?,
            q8_latent: DeviceBuf::<u8>::alloc(up_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?,
            up: DeviceBuf::<f32>::alloc(used * f)?,
            q8_act: DeviceBuf::<u8>::alloc(
                used * down_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES,
            )?,
            down: DeviceBuf::<f32>::alloc(used * d)?,
            routed_result: DeviceBuf::<f32>::alloc(d)?,
            routed_norm_out: DeviceBuf::<f32>::alloc(d)?,
            latent_up_q8: DeviceBuf::<u8>::alloc((d / 32) * 40)?,
            latent_up_out: DeviceBuf::<f32>::alloc(n_embd)?,
            shared_q8_in: DeviceBuf::<u8>::alloc((n_embd / 32) * 40)?,
            shared_up_out: DeviceBuf::<f32>::alloc(f)?,
            shared_q8_act: DeviceBuf::<u8>::alloc((f / 32) * 40)?,
            out: DeviceBuf::<f32>::alloc(n_embd)?,
        };

        stream.sync()?;
        stream.begin_capture()?;
        gpu::quantize_q8_1_f32(
            &scratch.input_routed,
            &mut scratch.routed_q8,
            n_embd,
            Some(stream),
        )?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &scratch.routed_q8,
            &l.latent_down.data,
            &mut scratch.latent,
            l.latent_down.exec_type,
            1,
            d,
            n_embd,
            Some(stream),
        )?;
        gpu::nano_moe_quantize_q8k_f32(
            &scratch.latent,
            &mut scratch.q8_latent,
            up_blocks,
            Some(stream),
        )?;
        gpu::nano_moe_expert_dot_f32(
            &scratch.q8_latent,
            table_dev,
            &self.topk_ids_dev,
            &mut scratch.up,
            used,
            f,
            up_blocks,
            l.up_dtype.to_u32(),
            l.up_dtype.type_size_bytes(),
            0,
            0,
            n_expert,
            Some(stream),
        )?;
        gpu::nano_moe_relu_sqr_q8k_f32(
            &scratch.up,
            &mut scratch.q8_act,
            used * down_blocks,
            Some(stream),
        )?;
        gpu::nano_moe_expert_dot_f32(
            &scratch.q8_act,
            table_dev,
            &self.topk_ids_dev,
            &mut scratch.down,
            used,
            d,
            down_blocks,
            l.down_dtype.to_u32(),
            l.down_dtype.type_size_bytes(),
            l.down_offset,
            down_blocks,
            n_expert,
            Some(stream),
        )?;
        gpu::nano_moe_combine_f32(
            &scratch.down,
            &self.combine_weights_dev,
            &mut scratch.routed_result,
            used,
            d,
            Some(stream),
        )?;
        gpu::rms_norm_f32(
            &scratch.routed_result,
            &l.routed_norm,
            &mut scratch.routed_norm_out,
            1,
            d,
            cfg.rms_eps,
            Some(stream),
        )?;
        gpu::quantize_q8_1_f32(
            &scratch.routed_norm_out,
            &mut scratch.latent_up_q8,
            d,
            Some(stream),
        )?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &scratch.latent_up_q8,
            &l.latent_up.data,
            &mut scratch.latent_up_out,
            l.latent_up.exec_type,
            1,
            n_embd,
            d,
            Some(stream),
        )?;
        gpu::quantize_q8_1_f32(
            &scratch.input_shared,
            &mut scratch.shared_q8_in,
            n_embd,
            Some(stream),
        )?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &scratch.shared_q8_in,
            &gpu_moe.up_shared.data,
            &mut scratch.shared_up_out,
            gpu_moe.up_shared.exec_type,
            1,
            f,
            n_embd,
            Some(stream),
        )?;
        gpu::nano_relu_sqr_q8_1_f32(
            &scratch.shared_up_out,
            &mut scratch.shared_q8_act,
            f,
            Some(stream),
        )?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &scratch.shared_q8_act,
            &gpu_moe.down_shared.data,
            &mut scratch.out,
            gpu_moe.down_shared.exec_type,
            1,
            n_embd,
            f,
            Some(stream),
        )?;
        gpu::add_inplace_f32(&mut scratch.out, &scratch.latent_up_out, Some(stream))?;
        let exec = stream.end_capture_instantiate()?;
        Ok(ExpertGraph { scratch, exec })
    }

    pub fn reset_stats(&mut self) {
        self.warehouse.reset_stats();
    }

    pub fn observe_prompt_selections(&mut self, layer: usize, ids: &[u32]) {
        self.warehouse.observe_selection_ids(layer as u32, ids);
    }

    pub fn warehouse_stats(&self) -> WarehouseStats {
        self.warehouse.stats().clone()
    }

    pub fn expert_used_per_token(&self) -> usize {
        self.cfg.n_expert_used
    }

    /// Verify that the CPU activation replica matches this GPU build before
    /// `--cpu-experts` is enabled.  The GPU `tanhf` lowering is currently
    /// specific to the RDNA3/4 build (gfx1201 and ROCm 7.1 on the test PC); a
    /// compiler or GPU change must fail loudly instead of silently changing
    /// expert answers.
    pub fn validate_cpu_activation(&self, stream: &GpuStream) -> Result<usize, String> {
        let inputs = crate::nano::expert::activation::activation_check_inputs();
        let x_dev = gpu::upload_slice_pinned(&inputs, Some(stream))?;
        let mut out_dev = DeviceBuf::<f32>::alloc(inputs.len())?;
        gpu::nano_relu_sqr_f32(&x_dev, &mut out_dev, inputs.len(), Some(stream))?;
        let got = out_dev.to_vec_prefix(inputs.len(), Some(stream))?;
        crate::nano::expert::activation::compare_activation_outputs(&inputs, &got)?;
        Ok(inputs.len())
    }

    /// Enable CPU expert execution and CPU/GPU overlap for this model.  The
    /// worker pool uses the measured thread count and kernel from the PC
    /// probe (or an override).  `pcie_share_pct` is the stored first-run share
    /// or an explicit override; `pcie_fixed` freezes that percentage.
    pub fn configure_cpu_experts(
        &mut self,
        kernel: CpuKernel,
        threads: usize,
        pcie_share_pct: u32,
        pcie_fixed: bool,
        pcie_per_miss: bool,
    ) -> Result<(), String> {
        if !kernel.available() {
            return Err(format!(
                "CPU kernel {} is not available on this CPU",
                kernel.name()
            ));
        }
        let pool = ExpertPool::new(threads)?;
        let used = self.cfg.n_expert_used;
        let d = self.cfg.moe_latent_size;
        let ring = OverlapRing::new(used, d, 4)?;
        let copy_stream = GpuStream::new()?;
        let copy_event = GpuEvent::new()?;
        let gpu_done_event = GpuEvent::new()?;
        let latent_dev = DeviceBuf::<f32>::alloc(d)?;
        let combine_weights_pinned =
            HostPinnedBuf::alloc(used * std::mem::size_of::<f32>(), false)?;
        self.cpu_experts = Some(CpuExpertRuntime {
            kernel,
            pool: Arc::new(pool),
        });
        self.overlap = Some(OverlapRuntime {
            ring,
            pcie: if pcie_per_miss && !pcie_fixed {
                PcieShareController::new_per_miss(pcie_share_pct, used)
            } else {
                PcieShareController::new(pcie_share_pct, pcie_fixed)
            },
            cpu_load: OtherCpuLoad::new(),
            copy_stream,
            copy_event,
            copy_event_recorded: false,
            gpu_done_event,
            latent_dev,
            combine_weights_pinned,
            pending_cpu: None,
            pending_router: None,
            cpu_started: None,
            next_sequence: 0,
            late_score: 0.0,
            pcie_pending: None,
            pcie_window_start: None,
            recovery_layers_remaining: 0,
            wait_timeout: Duration::from_secs(30),
            max_spins: 200_000_000,
            timing_active: false,
            pending_events: None,
            timing_layers: Vec::new(),
        });
        Ok(())
    }

    /// Lazily fill any CPU copies allocated for the selected experts.  Copies
    /// are allocated by the warehouse only when all experts fit in RAM and the
    /// budget has room left.
    fn ensure_copies_for(&mut self, layer: usize, ids: &[u32]) -> Result<(), String> {
        // The unpacked copies are only read by the CPU expert path.  Do not
        // spend host time filling them for a GPU-only run.
        if self.cpu_experts.is_none() {
            return Ok(());
        }
        let Some(l) = self.layers[layer].as_ref() else {
            return Err(format!("layer {layer} is not a MoE layer"));
        };
        let down_dtype = l.down_dtype;
        let d = self.cfg.moe_latent_size;
        let f = self.cfg.n_ff_exp[layer];
        for &id in ids {
            if self.warehouse.has_cpu_copy(layer as u32, id) == Some(true)
                && self.warehouse.cpu_copy_ready(layer as u32, id) == Some(false)
            {
                self.warehouse.build_cpu_copy(layer as u32, id, |down, copy| {
                    build_unpacked_down(down_dtype, d, f, down, copy)
                })?;
            }
        }
        Ok(())
    }

    pub fn overlap_enabled(&self) -> bool {
        self.overlap.is_some() && !self.overlap_paused
    }

    /// True when the GPU-only router prefetch may be launched for a layer.
    pub fn router_prefetch_enabled(&self) -> bool {
        self.overlap.is_none() && self.cpu_experts.is_none() && self.router_prefetch.is_some()
    }

    /// Queue the router and its pinned D2H copies before attention starts.
    pub fn launch_router_prefetch(
        &mut self,
        layer: usize,
        routed: &DeviceBuf<f32>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if !self.router_prefetch_enabled() {
            return Ok(());
        }
        if self
            .router_prefetch
            .as_ref()
            .and_then(|pf| pf.pending_layer)
            .is_some()
        {
            return Err("router prefetch is already pending".into());
        }
        let cfg = self.cfg.clone();
        let n_embd = cfg.n_embd;
        let n_expert = cfg.n_expert;
        let used = cfg.n_expert_used;
        // The shortcut read is queued on the compute stream.  Start the
        // router on its side stream only after that read completes, then let
        // it run alongside the attention kernels queued next on the compute
        // stream.
        self.router_start_event.record(Some(stream))?;
        self.router_start_event.wait_on_stream(&self.router_stream)?;
        let router_stream = &self.router_stream;
        {
            let l = self
                .layers
                .get(layer)
                .and_then(|l| l.as_ref())
                .ok_or_else(|| format!("layer {layer} is not a MoE layer"))?;
            gpu::nano_moe_router_split_f32(
                routed,
                &l.gate,
                &l.bias,
                &mut self.router_logits_dev,
                &mut self.router_probs_dev,
                &mut self.topk_probs_dev,
                &mut self.topk_ids_dev,
                n_embd,
                n_expert,
                used,
                cfg.router_bias_on_logits,
                Some(router_stream),
            )?;
        }
        let ids_ptr = self.topk_ids_dev.as_ptr() as *const std::ffi::c_void;
        let probs_ptr = self.topk_probs_dev.as_ptr() as *const std::ffi::c_void;
        let pf = self
            .router_prefetch
            .as_mut()
            .ok_or("router prefetch runtime is missing")?;
        gpu::memcpy_d2h_async(
            pf.ids_host.as_mut_ptr() as *mut std::ffi::c_void,
            ids_ptr,
            used * std::mem::size_of::<u32>(),
            Some(router_stream),
        )?;
        gpu::memcpy_d2h_async(
            pf.probs_host.as_mut_ptr() as *mut std::ffi::c_void,
            probs_ptr,
            used * std::mem::size_of::<f32>(),
            Some(router_stream),
        )?;
        pf.event.record(Some(router_stream))?;
        pf.pending_layer = Some(layer);
        Ok(())
    }

    /// Wait for a prefetched router and copy its result into host vectors.
    fn take_router_prefetch(
        &mut self,
        layer: usize,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>, String> {
        let used = self.cfg.n_expert_used;
        let n_expert = self.cfg.n_expert;
        let Some(pf) = self.router_prefetch.as_mut() else {
            return Ok(None);
        };
        let Some(pending) = pf.pending_layer else {
            return Ok(None);
        };
        if pending != layer {
            return Err(format!(
                "router prefetch is for layer {pending}, not layer {layer}"
            ));
        }
        let t = Instant::now();
        if let Err(err) = pf.event.synchronize() {
            pf.pending_layer = None;
            return Err(err);
        }
        nano_profile::note_host("router_event_wait", t.elapsed().as_secs_f64());
        pf.pending_layer = None;
        let ids = unsafe {
            std::slice::from_raw_parts(pf.ids_host.as_ptr() as *const u32, used)
        }
        .to_vec();
        let probs = unsafe {
            std::slice::from_raw_parts(pf.probs_host.as_ptr() as *const f32, used)
        }
        .to_vec();
        for &id in &ids {
            if id as usize >= n_expert {
                return Err(format!(
                    "layer {layer}: prefetched router returned out-of-range expert {id}"
                ));
            }
        }
        Ok(Some((ids, probs)))
    }

    /// Bypass the overlap path for a GPU-only warm-up pass.  The CPU runtime
    /// and pinned ring remain allocated; `moe_layer` then uses the ordinary
    /// GPU expert path.
    pub fn set_overlap_paused(&mut self, paused: bool) {
        self.overlap_paused = paused;
    }

    /// Sample the other-program CPU load.  Used by the GPU-only warm-up loop
    /// so a contention window can begin before the measured overlap pass.
    pub fn sample_cpu_contention(&mut self) -> bool {
        self.overlap
            .as_mut()
            .map(|rt| rt.update_contention())
            .unwrap_or(false)
    }

    /// Current PCIe share, whether it is fixed, and cumulative controller
    /// counters, for end-of-run diagnostics.
    pub fn overlap_pcie_summary(
        &self,
    ) -> Option<(f64, bool, crate::nano::expert::pcie::PcieShareStats)> {
        self.overlap
            .as_ref()
            .map(|rt| (rt.pcie.share_pct(), rt.pcie.is_fixed(), rt.pcie.stats()))
    }

    /// Whether the overlap controller is learning a share per missed count.
    pub fn overlap_pcie_is_per_miss(&self) -> bool {
        self.overlap
            .as_ref()
            .is_some_and(|rt| rt.pcie.is_per_miss())
    }

    /// Learned per-missed-count share table, if that mode is active.
    pub fn overlap_pcie_miss_rows(&self) -> Vec<PcieMissRow> {
        self.overlap
            .as_ref()
            .map(|rt| rt.pcie.miss_rows())
            .unwrap_or_default()
    }

    /// Start collecting the overlap timeline for one token.  With
    /// `timing = false` only the single controller-feedback event per layer
    /// is recorded; the detailed event pairs are skipped.
    pub fn begin_overlap_token(&mut self, timing: bool) {
        if let Some(rt) = self.overlap.as_mut() {
            rt.timing_active = timing;
            rt.timing_layers.clear();
            rt.pending_events = None;
            rt.pending_router = None;
            rt.pcie_pending = None;
            rt.pcie_window_start = None;
        }
    }

    /// Launch the router and latent-down projection at the start of a MoE
    /// block, copy their results into the pinned ring slot, and publish it
    /// with a system-scope release store.  The compute stream is not
    /// synchronized; attention kernels can be queued immediately after this
    /// call.
    pub fn launch_overlap_router(
        &mut self,
        layer: usize,
        routed: &DeviceBuf<f32>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let cfg = self.cfg.clone();
        let n_embd = cfg.n_embd;
        let n_expert = cfg.n_expert;
        let used = cfg.n_expert_used;
        let d = cfg.moe_latent_size;
        let l = self
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .ok_or_else(|| format!("layer {layer} is not a MoE layer"))?;
        if routed.len() < n_embd {
            return Err(format!("layer {layer}: router input must have {n_embd} values"));
        }
        let rt = self
            .overlap
            .as_mut()
            .ok_or("overlap runtime is not configured")?;
        let seq_u64 = rt.next_sequence.wrapping_add(1);
        rt.next_sequence = seq_u64;
        let sequence = seq_u64 as i32;
        let slot = rt.ring.slot_for(seq_u64);
        rt.pending_router = Some((slot, sequence));
        if rt.timing_active {
            let start = GpuEvent::new()?;
            start.record(Some(stream))?;
            rt.pending_events = Some(PendingOverlapEvents {
                start,
                router_done: GpuEvent::new()?,
                attn_start: GpuEvent::new()?,
                attn_end: GpuEvent::new()?,
                gpu_experts_start: GpuEvent::new()?,
                gpu_done: GpuEvent::new()?,
                combine_start: GpuEvent::new()?,
                end: GpuEvent::new()?,
            });
        }
        gpu::nano_moe_router_split_f32(
            routed,
            &l.gate,
            &l.bias,
            &mut self.router_logits_dev,
            &mut self.router_probs_dev,
            &mut self.topk_probs_dev,
            &mut self.topk_ids_dev,
            n_embd,
            n_expert,
            used,
            cfg.router_bias_on_logits,
            Some(stream),
        )?;
        quant_matmul_q8_1_consistent(
            routed,
            &l.latent_down,
            &mut rt.latent_dev,
            1,
            d,
            n_embd,
            stream,
        )?;
        gpu::memcpy_d2h_async(
            rt.ring.router_ids_host(slot) as *mut std::ffi::c_void,
            self.topk_ids_dev.as_ptr() as *const std::ffi::c_void,
            used * std::mem::size_of::<u32>(),
            Some(stream),
        )?;
        gpu::memcpy_d2h_async(
            rt.ring.router_probs_host(slot) as *mut std::ffi::c_void,
            self.topk_probs_dev.as_ptr() as *const std::ffi::c_void,
            used * std::mem::size_of::<f32>(),
            Some(stream),
        )?;
        gpu::memcpy_d2h_async(
            rt.ring.latent_host(slot) as *mut std::ffi::c_void,
            rt.latent_dev.as_ptr() as *const std::ffi::c_void,
            d * std::mem::size_of::<f32>(),
            Some(stream),
        )?;
        rt.ring.publish_router_flag(slot, sequence, stream)?;
        if let Some(ev) = rt.pending_events.as_ref() {
            ev.router_done.record(Some(stream))?;
        }
        Ok(())
    }

    pub fn overlap_attention_start(&mut self, stream: &GpuStream) -> Result<(), String> {
        if let Some(rt) = self.overlap.as_mut()
            && let Some(ev) = rt.pending_events.as_ref()
        {
            ev.attn_start.record(Some(stream))?;
        }
        Ok(())
    }

    pub fn overlap_attention_end(&mut self, stream: &GpuStream) -> Result<(), String> {
        if let Some(rt) = self.overlap.as_mut()
            && let Some(ev) = rt.pending_events.as_ref()
        {
            ev.attn_end.record(Some(stream))?;
        }
        Ok(())
    }

    /// Wait for the router/latent ring slot launched by
    /// [`Self::launch_overlap_router`] and copy its host data.
    pub fn wait_overlap_router(&mut self) -> Result<OverlapRouterData, String> {
        let used = self.cfg.n_expert_used;
        let n_expert = self.cfg.n_expert;
        let d = self.cfg.moe_latent_size;
        let (slot, sequence) = self
            .overlap
            .as_ref()
            .and_then(|rt| rt.pending_router)
            .ok_or("no overlap router launch is pending")?;
        let rt = self
            .overlap
            .as_mut()
            .ok_or("overlap runtime is not configured")?;
        rt.ring.wait_router(slot, sequence, rt.wait_timeout)?;
        if rt.pcie.is_per_miss() {
            let now = Instant::now();
            if let Some(pending) = rt.pcie_pending.take()
                && pending.eligible
            {
                rt.pcie.observe_time(
                    pending.missed,
                    pending.candidate,
                    now.duration_since(pending.started).as_secs_f64(),
                );
            }
            rt.pcie_window_start = Some(now);
        }
        let (ids, probs, latent) = rt.ring.router_data(slot, used, d);
        for &id in &ids {
            if id as usize >= n_expert {
                return Err(format!(
                    "layer overlap router returned out-of-range expert {id}"
                ));
            }
        }
        rt.pending_router = None;
        Ok(OverlapRouterData {
            slot,
            sequence,
            ids,
            probs,
            latent,
        })
    }

    /// Drain the per-token overlap timeline.  The caller must have
    /// synchronized the compute stream after the token.
    pub fn finish_overlap_token(&mut self) -> Result<OverlapTimings, String> {
        let rt = self
            .overlap
            .as_mut()
            .ok_or("overlap runtime is not configured")?;
        for slot in 0..rt.ring.slots() {
            let status = rt.ring.status(slot);
            if status != 0 {
                return Err(format!(
                    "overlap combine reported status {status} on ring slot {slot}"
                ));
            }
        }
        let mut out = OverlapTimings::default();
        let layers = std::mem::take(&mut rt.timing_layers);
        for ev in layers {
            let gpu_router =
                GpuEvent::elapsed_ms(&ev.start, &ev.router_done)? as f64 / 1000.0;
            let gpu_attn =
                GpuEvent::elapsed_ms(&ev.attn_start, &ev.attn_end)? as f64 / 1000.0;
            let gpu_experts = GpuEvent::elapsed_ms(
                &ev.gpu_experts_start,
                &ev.gpu_done,
            )? as f64
                / 1000.0;
            let gpu_combine =
                GpuEvent::elapsed_ms(&ev.combine_start, &ev.end)? as f64 / 1000.0;
            let gpu_work = gpu_router.max(0.0)
                + gpu_attn.max(0.0)
                + gpu_experts.max(0.0)
                + gpu_combine.max(0.0);
            out.layers += 1;
            out.vram_hits += ev.vram_hits;
            out.misses += ev.misses;
            out.gpu_experts += ev.gpu_experts;
            out.pcie_experts += ev.pcie_experts;
            out.cpu_experts += ev.cpu_experts;
            out.probes += u64::from(ev.probe);
            out.cpu_work_s += ev.cpu_work_s;
            out.host_wait_s += ev.host_wait_s;
            out.gpu_idle_wait_s += ev.gpu_idle_wait_s;
            out.gpu_work_s += gpu_work;
            out.gpu_router_s += gpu_router;
            out.gpu_attn_s += gpu_attn;
            out.gpu_experts_s += gpu_experts;
            out.gpu_combine_s += gpu_combine;
            out.overlap_s += (ev.cpu_work_s - ev.gpu_idle_wait_s).max(0.0);
            if ev.cpu_late {
                out.cpu_late_layers += 1;
            } else {
                out.gpu_late_layers += 1;
            }
            out.contended_layers += u64::from(ev.contended);
        }
        rt.pending_events = None;
        rt.pcie_pending = None;
        rt.pcie_window_start = None;
        Ok(out)
    }

    /// Verify that no combine kernel reported a CPU-flag wait timeout.  The
    /// caller must have synchronized the compute stream.
    pub fn check_overlap_status(&self) -> Result<(), String> {
        if let Some(rt) = self.overlap.as_ref() {
            for slot in 0..rt.ring.slots() {
                let status = rt.ring.status(slot);
                if status != 0 {
                    return Err(format!(
                        "overlap combine reported status {status} on ring slot {slot}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Execute one MoE layer with CPU/GPU overlap.  The router and latent
    /// input were already launched at the start of the block by
    /// [`Self::launch_overlap_router`].
    pub fn moe_layer_overlap(
        &mut self,
        gpu: &NanoGpuModel,
        layer: usize,
        x_shared: &DeviceBuf<f32>,
        router: OverlapRouterData,
        stream: &GpuStream,
        timing: Option<&mut MoeTimings>,
    ) -> Result<DeviceBuf<f32>, String> {
        let cfg = self.cfg.clone();
        let n_embd = cfg.n_embd;
        let used = cfg.n_expert_used;
        let d = cfg.moe_latent_size;
        let mut timings = MoeTimings::default();
        let t_layer = Instant::now();
        let OverlapRouterData {
            slot,
            sequence,
            ids,
            probs: raw_weights,
            latent,
        } = router;
        if ids.len() != used || raw_weights.len() != used || latent.len() != d {
            return Err(format!(
                "layer {layer}: invalid overlap router result sizes"
            ));
        }
        let NanoMoeModel {
            layers,
            warehouse,
            topk_ids_dev,
            combine_weights_dev,
            cpu_experts,
            overlap,
            ..
        } = self;
        let rt = overlap.as_mut().ok_or("overlap runtime is not configured")?;
        let l = layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .ok_or_else(|| format!("layer {layer} is not a MoE layer"))?;
        if x_shared.len() < n_embd {
            return Err(format!(
                "layer {layer}: shared expert input must have {n_embd} values"
            ));
        }
        if rt.pending_cpu.is_some() {
            return Err(format!("layer {layer}: previous CPU expert job is still pending"));
        }
        let layer_events = if rt.timing_active {
            Some(
                rt.pending_events
                    .take()
                    .ok_or("overlap timing event was not created")?,
            )
        } else {
            None
        };
        let f = cfg.n_ff_exp[layer];
        let up_blocks = d / 256;
        let down_blocks = f / 256;

        // The previous layer's copy stream must have finished reading its RAM
        // sources before the warehouse can evict or reuse those ranges.
        if rt.copy_event_recorded && !rt.copy_event.is_complete()? {
            rt.copy_event.synchronize()?;
            rt.copy_event_recorded = false;
        }

        let is_hit: Vec<bool> = ids
            .iter()
            .map(|&id| {
                warehouse
                    .is_vram_resident(layer as u32, id)
                    .unwrap_or(false)
            })
            .collect();
        let hit_count = is_hit.iter().filter(|&&hit| hit).count();
        let miss_count = used - hit_count;
        let contended_now = rt.update_contention();
        let mut feedback_allowed = true;
        if !contended_now && rt.recovery_layers_remaining > 0 {
            rt.recovery_layers_remaining -= 1;
            feedback_allowed = false;
        }
        // A frozen placement must not use VRAM replacement.  With the CPU
        // expert path, route every miss to CPU instead of asking the adaptive
        // controller to promote some of them into VRAM.
        let pcie_count = if warehouse.config().freeze_placement {
            0
        } else {
            rt.pcie.choose(miss_count)
        };
        let was_probe = rt.pcie.last_was_probe();
        if rt.pcie.is_per_miss() {
            let started = rt.pcie_window_start.take().unwrap_or_else(Instant::now);
            let eligible = !warehouse.config().freeze_placement
                && !contended_now
                && feedback_allowed;
            rt.pcie_pending = Some(PciePending {
                started,
                missed: miss_count,
                candidate: rt.pcie.last_candidate(),
                eligible,
            });
        }
        let mut gpu_mask = 0u64;
        let mut misses_seen = 0usize;
        for (choice, &hit) in is_hit.iter().enumerate() {
            if hit {
                gpu_mask |= 1u64 << choice;
            } else {
                if misses_seen < pcie_count {
                    gpu_mask |= 1u64 << choice;
                }
                misses_seen += 1;
            }
        }
        let gpu_count = gpu_mask.count_ones() as usize;
        let cpu_count = used - gpu_count;
        let mut cpu_ids: Vec<u32> = Vec::with_capacity(cpu_count);
        for (choice, &id) in ids.iter().enumerate() {
            if (gpu_mask >> choice) & 1u64 == 0 {
                cpu_ids.push(id);
            }
        }

        // A GPU-only run still records the ordering event so the main stream
        // waits for any table update queued on the copy stream.
        let t_copy = Instant::now();
        warehouse.ensure_experts_overlap(
            layer as u32,
            &ids,
            gpu_mask,
            Some(&rt.copy_stream),
        )?;
        for &id in &cpu_ids {
            if warehouse.has_cpu_copy(layer as u32, id) == Some(true)
                && warehouse.cpu_copy_ready(layer as u32, id) == Some(false)
            {
                let down_dtype = l.down_dtype;
                warehouse.build_cpu_copy(layer as u32, id, |down, copy| {
                    build_unpacked_down(down_dtype, d, f, down, copy)
                })?;
            }
        }
        timings.copy_s += t_copy.elapsed().as_secs_f64();
        rt.copy_event.record(Some(&rt.copy_stream))?;
        rt.copy_event_recorded = true;
        rt.copy_event.wait_on_stream(stream)?;

        // Start CPU workers as early as possible.  The worker thread owns the
        // task pointers; the main thread keeps the warehouse ranges protected
        // until it observes the CPU result below.
        let cpu_pool = cpu_experts
            .as_ref()
            .ok_or("CPU expert runtime is not configured")?
            .pool
            .clone();
        let kernel = cpu_experts.as_ref().unwrap().kernel;
        let mut cpu_work_started = None;
        if cpu_count > 0 {
            let errors = Arc::new(Mutex::new(Vec::<String>::new()));
            let latent = Arc::new(latent);
            let out_base = rt.ring.cpu_down_host(slot);
            let mut tasks = Vec::with_capacity(cpu_count);
            for (choice, &id) in ids.iter().enumerate() {
                if (gpu_mask >> choice) & 1u64 != 0 {
                    continue;
                }
                let (up, down_slice) = warehouse
                    .ram_expert_bytes(layer as u32, id)
                    .ok_or_else(|| {
                        format!(
                            "layer {layer} expert {id}: overlap CPU compute needs a RAM copy"
                        )
                    })?;
                let copy = warehouse.cpu_copy_data(layer as u32, id);
                let (copy_ptr, copy_len) = match copy {
                    Some(c) => (Some(c.as_ptr()), c.len()),
                    None => (None, 0),
                };
                tasks.push(OverlapCpuTask {
                    kernel,
                    up_dtype: l.up_dtype,
                    down_dtype: l.down_dtype,
                    d,
                    f,
                    up_ptr: up.as_ptr(),
                    up_len: up.len(),
                    down_ptr: down_slice.as_ptr(),
                    down_len: down_slice.len(),
                    copy_ptr,
                    copy_len,
                    latent: Arc::clone(&latent),
                    out_ptr: unsafe { out_base.add(choice * d) },
                    errors: Arc::clone(&errors),
                    choice,
                });
            }
            drop(latent);
            let (tx, rx) = mpsc::channel();
            let handle = std::thread::spawn(move || {
                let result = cpu_pool.run(&tasks);
                let result = match result {
                    Ok(()) => match errors.lock() {
                        Ok(errs) if !errs.is_empty() => Err(errs.join("; ")),
                        Ok(_) => Ok(()),
                        Err(_) => Err("CPU expert error mutex poisoned".to_string()),
                    },
                    Err(e) => Err(e),
                };
                let _ = tx.send(result);
            });
            rt.pending_cpu = Some(CpuWait { rx, handle });
            rt.cpu_started = Some(Instant::now());
            cpu_work_started = rt.cpu_started;
        }

        // GPU-only choices: up, activation, Q8_K quantization and down.
        if let Some(ev) = layer_events.as_ref() {
            ev.gpu_experts_start.record(Some(stream))?;
        }
        let table_dev = warehouse.layer_table_dev(layer as u32)?;
        let mut gpu_down = DeviceBuf::<f32>::alloc(gpu_count * d)?;
        if gpu_count > 0 {
            let mut q8_latent =
                DeviceBuf::<u8>::alloc(up_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
            gpu::nano_moe_quantize_q8k_f32(
                &rt.latent_dev,
                &mut q8_latent,
                up_blocks,
                Some(stream),
            )?;
            let mut up = DeviceBuf::<f32>::alloc(gpu_count * f)?;
            gpu::nano_moe_expert_dot_masked_f32(
                &q8_latent,
                table_dev,
                topk_ids_dev,
                &mut up,
                used,
                f,
                up_blocks,
                l.up_dtype.to_u32(),
                l.up_dtype.type_size_bytes(),
                0,
                0,
                gpu_mask,
                Some(stream),
            )?;
            let mut q8_act = DeviceBuf::<u8>::alloc(
                gpu_count * down_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES,
            )?;
            gpu::nano_moe_relu_sqr_q8k_f32(
                &up,
                &mut q8_act,
                gpu_count * down_blocks,
                Some(stream),
            )?;
            gpu::nano_moe_expert_dot_masked_f32(
                &q8_act,
                table_dev,
                topk_ids_dev,
                &mut gpu_down,
                used,
                d,
                down_blocks,
                l.down_dtype.to_u32(),
                l.down_dtype.type_size_bytes(),
                l.down_offset,
                down_blocks,
                gpu_mask,
                Some(stream),
            )?;
        }
        let mut out = gpu.shared_expert(layer, x_shared, 1, true, stream)?;

        // Record where the GPU side of the overlap window ends.  The event is
        // queried without synchronizing the stream to tell which side was
        // late for the PCIe share controller.
        rt.gpu_done_event.record(Some(stream))?;
        if let Some(ev) = layer_events.as_ref() {
            ev.gpu_done.record(Some(stream))?;
        }

        // Wait once for the CPU flag (represented by the channel) at the
        // block end.  GPU attention, GPU experts and the shared expert are
        // already queued, so the GPU keeps working while the host waits.
        let mut cpu_work_s = 0.0f64;
        let mut host_wait_s = 0.0f64;
        let mut gpu_idle_wait_s = 0.0f64;
        if let Some(cw) = rt.pending_cpu.take() {
            enum WaitOutcome {
                Done(Result<(), String>),
                Timeout,
                Disconnected,
            }
            let wait_start = Instant::now();
            let mut gpu_idle_start = None;
            let outcome = loop {
                // Query the GPU event without synchronizing.  Once the GPU has
                // finished everything queued before the combine, the rest of
                // this wait is real GPU idle time caused by the CPU.
                if gpu_idle_start.is_none() && rt.gpu_done_event.is_complete()? {
                    gpu_idle_start = Some(Instant::now());
                }
                match cw.rx.try_recv() {
                    Ok(result) => break WaitOutcome::Done(result),
                    Err(mpsc::TryRecvError::Disconnected) => break WaitOutcome::Disconnected,
                    Err(mpsc::TryRecvError::Empty) => {}
                }
                if wait_start.elapsed() >= rt.wait_timeout {
                    break WaitOutcome::Timeout;
                }
                std::thread::sleep(Duration::from_micros(50));
            };
            if let Some(started) = gpu_idle_start {
                gpu_idle_wait_s = started.elapsed().as_secs_f64();
            }
            host_wait_s = wait_start.elapsed().as_secs_f64();
            if let Some(started) = rt.cpu_started.take() {
                cpu_work_s = started.elapsed().as_secs_f64();
            } else if let Some(started) = cpu_work_started {
                cpu_work_s = started.elapsed().as_secs_f64();
            }
            match outcome {
                WaitOutcome::Done(Ok(())) => {
                    cw.handle
                        .join()
                        .map_err(|_| "CPU expert helper thread panicked".to_string())?;
                    rt.ring.publish_cpu_flag(slot, sequence);
                }
                WaitOutcome::Done(Err(e)) => {
                    let _ = cw.handle.join();
                    return Err(e);
                }
                WaitOutcome::Timeout => {
                    return Err(format!(
                        "layer {layer}: CPU expert workers timed out after {:?}",
                        rt.wait_timeout
                    ));
                }
                WaitOutcome::Disconnected => {
                    return Err(format!(
                        "layer {layer}: CPU expert helper disconnected"
                    ));
                }
            }
        }
        let cpu_late = if cpu_count > 0 {
            rt.gpu_done_event.is_complete()?
        } else {
            false
        };
        // No CPU work means the CPU "finished" only because it was idle; do
        // not move work back to an idle CPU just from that observation.  When
        // CPU choices exist, the side that finished late determines the move.
        if cpu_count > 0 && feedback_allowed && !rt.pcie.is_per_miss() {
            rt.late_score += if cpu_late { 1.0 } else { -1.0 };
            rt.late_score = rt.late_score.clamp(-8.0, 8.0);
            if rt.late_score >= 4.0 {
                rt.pcie.observe(miss_count, pcie_count, true, was_probe);
                rt.late_score -= 4.0;
            } else if rt.late_score <= -4.0 {
                rt.pcie.observe(miss_count, pcie_count, false, was_probe);
                rt.late_score += 4.0;
            }
        }

        let weights = combine_weights(&cfg, &raw_weights);
        {
            let bytes = rt.combine_weights_pinned.as_mut_slice();
            for (i, w) in weights.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_ne_bytes());
            }
            gpu::memcpy_h2d_async(
                combine_weights_dev.device_ptr_mut(),
                rt.combine_weights_pinned.as_ptr() as *const std::ffi::c_void,
                used * std::mem::size_of::<f32>(),
                Some(stream),
            )?;
        }
        rt.ring.reset_status(slot);
        if let Some(ev) = layer_events.as_ref() {
            ev.combine_start.record(Some(stream))?;
        }
        let mut routed_result = DeviceBuf::<f32>::alloc(d)?;
        let cpu_flag = if cpu_count > 0 {
            Some(rt.ring.cpu_flag_dev(slot)?)
        } else {
            None
        };
        gpu::nano_moe_combine_split_f32(
            &gpu_down,
            rt.ring.cpu_down_dev(slot)?,
            combine_weights_dev,
            &mut routed_result,
            gpu_mask,
            used,
            d,
            cpu_flag,
            sequence,
            rt.max_spins,
            Some(rt.ring.status_dev(slot)?),
            Some(stream),
        )?;
        let mut routed_norm_out = DeviceBuf::<f32>::alloc(d)?;
        gpu::rms_norm_f32(
            &routed_result,
            &l.routed_norm,
            &mut routed_norm_out,
            1,
            d,
            cfg.rms_eps,
            Some(stream),
        )?;
        let mut latent_up_out = DeviceBuf::<f32>::alloc(n_embd)?;
        quant_matmul_q8_1_consistent(
            &routed_norm_out,
            &l.latent_up,
            &mut latent_up_out,
            1,
            n_embd,
            d,
            stream,
        )?;
        gpu::add_inplace_f32(&mut out, &latent_up_out, Some(stream))?;

        if let Some(ev) = layer_events {
            ev.end.record(Some(stream))?;
            rt.timing_layers.push(OverlapLayerEvents {
                start: ev.start,
                router_done: ev.router_done,
                attn_start: ev.attn_start,
                attn_end: ev.attn_end,
                gpu_experts_start: ev.gpu_experts_start,
                gpu_done: ev.gpu_done,
                combine_start: ev.combine_start,
                end: ev.end,
                cpu_work_s,
                host_wait_s,
                gpu_idle_wait_s,
                cpu_late,
                vram_hits: hit_count as u64,
                misses: miss_count as u64,
                gpu_experts: gpu_count as u64,
                pcie_experts: pcie_count as u64,
                cpu_experts: cpu_count as u64,
                probe: was_probe,
                contended: rt.pcie.is_contended(),
            });
        }
        if timing.is_some() {
            // The detailed per-token timeline is filled by finish_overlap_token
            // after the token's single stream synchronization.
            timings.expert_s += t_layer.elapsed().as_secs_f64();
        }
        if let Some(sink) = timing {
            sink.router_s += timings.router_s;
            sink.copy_s += timings.copy_s;
            sink.expert_s += timings.expert_s;
        }
        Ok(out)
    }

    /// Execute one MoE layer.
    ///
    /// `routed` is the pre-attention shortcut used by the router and latent
    /// down projection; `x_shared` is the post-attention FFN input used by the
    /// shared expert.  The return value is `shared_down + latent_up(norm(...))`.
    pub fn moe_layer(
        &mut self,
        gpu: &NanoGpuModel,
        layer: usize,
        x_shared: &DeviceBuf<f32>,
        routed: &DeviceBuf<f32>,
        stream: &GpuStream,
        timing: Option<&mut MoeTimings>,
    ) -> Result<DeviceBuf<f32>, String> {
        let cfg = self.cfg.clone();
        let n_embd = cfg.n_embd;
        let n_expert = cfg.n_expert;
        let used = cfg.n_expert_used;
        let d = cfg.moe_latent_size;
        if self.layers.get(layer).and_then(|l| l.as_ref()).is_none() {
            return Err(format!("layer {layer} is not a MoE layer"));
        }
        if routed.len() < n_embd || x_shared.len() < n_embd {
            return Err(format!("layer {layer}: MoE inputs must have {n_embd} values"));
        }

        let mut timings = MoeTimings::default();

        // 1. Router: use the result prefetched before attention when it is
        // available; otherwise run the GPU matvec + deterministic top-k and
        // wait for the host round-trip here.
        let (mut topk_ids, raw_weights) =
            if let Some((ids, probs)) = self.take_router_prefetch(layer)? {
                (ids, probs)
            } else {
                let t0 = Instant::now();
                {
                    let l = self.layers[layer].as_ref().unwrap();
                    gpu::nano_moe_router_split_f32(
                        routed,
                        &l.gate,
                        &l.bias,
                        &mut self.router_logits_dev,
                        &mut self.router_probs_dev,
                        &mut self.topk_probs_dev,
                        &mut self.topk_ids_dev,
                        n_embd,
                        n_expert,
                        used,
                        cfg.router_bias_on_logits,
                        Some(stream),
                    )?;
                }
                let mut topk_ids = vec![0u32; used];
                let mut raw_weights = vec![0.0f32; used];
                let t_sync = Instant::now();
                self.topk_ids_dev.copy_to_host(&mut topk_ids, Some(stream))?;
                self.topk_probs_dev
                    .copy_to_host(&mut raw_weights, Some(stream))?;
                stream.sync()?;
                nano_profile::note_host("router_sync", t_sync.elapsed().as_secs_f64());
                for &id in &topk_ids {
                    if id as usize >= n_expert {
                        return Err(format!(
                            "layer {layer}: router returned out-of-range expert {id}"
                        ));
                    }
                }
                timings.router_s += t0.elapsed().as_secs_f64();
                (topk_ids, raw_weights)
            };

        // 2. Make the selected experts resident.  The warehouse may restore
        // them from RAM, read them from SSD, or demote an LRU victim to RAM.
        let t0 = Instant::now();
        let gpu_only = self.overlap.is_none() && self.cpu_experts.is_none();
        if self.force_resident {
            let misses = self
                .warehouse
                .replace_misses_with_resident(layer as u32, &mut topk_ids)?;
            self.force_resident_misses += misses as u64;
            write_pinned_u32(&mut self.topk_ids_host, &topk_ids)?;
            let dst = self.topk_ids_dev.device_ptr_mut();
            let src = self.topk_ids_host.as_ptr() as *const std::ffi::c_void;
            let bytes = topk_ids.len() * std::mem::size_of::<u32>();
            gpu::memcpy_h2d_async(dst, src, bytes, Some(stream))?;
        } else if gpu_only {
            // Copies and table updates stay on the compute stream, ahead of
            // the expert kernels.  When no staging buffer is involved there
            // is no reason to block the host for them.
            self.warehouse
                .ensure_experts_nosync(layer as u32, &topk_ids, Some(stream))?;
        } else {
            self.warehouse
                .ensure_experts(layer as u32, &topk_ids, Some(stream))?;
            self.ensure_copies_for(layer, &topk_ids)?;
        }
        nano_profile::note_host("ensure_experts", t0.elapsed().as_secs_f64());
        timings.copy_s += t0.elapsed().as_secs_f64();

        // 3. Expert and shared-expert computation.
        let t0 = Instant::now();
        let weights = combine_weights(&cfg, &raw_weights);
        write_pinned_f32(&mut self.combine_weights_host, &weights)?;
        let out = if self
            .expert_graphs
            .get(layer)
            .is_some_and(|g| g.is_some())
            && self.overlap.is_none()
            && self.cpu_experts.is_none()
        {
            // Replay the per-layer graph captured at model construction.  The
            // combine weights and the two inputs change per token, so they are
            // refreshed outside the graph; expert ids and slot addresses stay
            // in their persistent device buffers.
            let dst = self.combine_weights_dev.device_ptr_mut();
            let src = self.combine_weights_host.as_ptr() as *const std::ffi::c_void;
            let bytes = self.combine_weights_host.len();
            gpu::memcpy_h2d_async(dst, src, bytes, Some(stream))?;
            let graph = self.expert_graphs[layer].as_mut().unwrap();
            nano_profile::span_begin("moe_graph", stream);
            gpu::memcpy_d2d(
                &mut graph.scratch.input_routed,
                0,
                routed,
                0,
                n_embd,
                Some(stream),
            )?;
            gpu::memcpy_d2d(
                &mut graph.scratch.input_shared,
                0,
                x_shared,
                0,
                n_embd,
                Some(stream),
            )?;
            graph.exec.launch(stream)?;
            let mut out = DeviceBuf::<f32>::alloc(n_embd)?;
            gpu::memcpy_d2d(&mut out, 0, &graph.scratch.out, 0, n_embd, Some(stream))?;
            nano_profile::span_end(stream);
            out
        } else {
            let l = self.layers[layer].as_ref().unwrap();
            let f = cfg.n_ff_exp[layer];
            let up_blocks = d / 256;
            let down_blocks = f / 256;

            let mut latent = DeviceBuf::<f32>::alloc(d)?;
            nano_profile::span_begin("moe_latent_down", stream);
            quant_matmul_q8_1_consistent(
                routed,
                &l.latent_down,
                &mut latent,
                1,
                d,
                n_embd,
                stream,
            )?;
            nano_profile::span_end(stream);
            let mut down = DeviceBuf::<f32>::alloc(used * d)?;

            if self.overlap.is_none()
                && let Some(rt) = self.cpu_experts.as_ref()
            {
                let latent_host = latent.to_vec(Some(stream))?;
                let mut ups: Vec<&[u8]> = Vec::with_capacity(used);
                let mut downs: Vec<&[u8]> = Vec::with_capacity(used);
                let mut copies: Vec<Option<&[u8]>> = Vec::with_capacity(used);
                for &id in &topk_ids {
                    let (up, down_s) = self
                        .warehouse
                        .ram_expert_bytes(layer as u32, id)
                        .ok_or_else(|| {
                            format!(
                                "layer {layer} expert {id}: CPU expert compute needs a RAM copy"
                            )
                        })?;
                    ups.push(up);
                    downs.push(down_s);
                    copies.push(self.warehouse.cpu_copy_data(layer as u32, id));
                }
                let n = used * d;
                let errors = std::sync::Mutex::new(Vec::<String>::new());
                let tasks: Vec<CpuExpertTask> = (0..used)
                    .map(|i| CpuExpertTask {
                        kernel: rt.kernel,
                        up_dtype: l.up_dtype,
                        down_dtype: l.down_dtype,
                        d,
                        f,
                        up: ups[i],
                        down: downs[i],
                        copy: copies[i],
                        latent: &latent_host[..d],
                        out: CpuDownPtr(unsafe {
                            (self.cpu_down_host.as_mut_ptr() as *mut f32).add(i * d)
                        }),
                        errors: &errors,
                        choice: i,
                    })
                    .collect();
                rt.pool.run(&tasks)?;
                drop(tasks);
                let errs = errors
                    .into_inner()
                    .map_err(|_| "CPU expert error mutex poisoned".to_string())?;
                if !errs.is_empty() {
                    return Err(errs.join("; "));
                }
                let dst = down.device_ptr_mut();
                let src = self.cpu_down_host.as_ptr() as *const std::ffi::c_void;
                let bytes = n * std::mem::size_of::<f32>();
                gpu::memcpy_h2d_async(dst, src, bytes, Some(stream))?;
            } else {
                let table_dev = self.warehouse.layer_table_dev(layer as u32)?;
                let mut q8_latent =
                    DeviceBuf::<u8>::alloc(up_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
                nano_profile::span_begin("moe_expert_up", stream);
                nano_profile::span_begin("moe_up_quant", stream);
                gpu::nano_moe_quantize_q8k_f32(&latent, &mut q8_latent, up_blocks, Some(stream))?;
                nano_profile::span_end(stream);

                let mut up = DeviceBuf::<f32>::alloc(used * f)?;
                nano_profile::span_begin("moe_up_dot", stream);
                gpu::nano_moe_expert_dot_f32(
                    &q8_latent,
                    table_dev,
                    &self.topk_ids_dev,
                    &mut up,
                    used,
                    f,
                    up_blocks,
                    l.up_dtype.to_u32(),
                    l.up_dtype.type_size_bytes(),
                    0,
                    0,
                    n_expert,
                    Some(stream),
                )?;
                nano_profile::span_end(stream);
                let mut q8_act = DeviceBuf::<u8>::alloc(
                    used * down_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES,
                )?;
                nano_profile::span_begin("moe_up_relu_q8k", stream);
                gpu::nano_moe_relu_sqr_q8k_f32(
                    &up,
                    &mut q8_act,
                    used * down_blocks,
                    Some(stream),
                )?;
                nano_profile::span_end(stream);
                nano_profile::span_end(stream);

                nano_profile::span_begin("moe_expert_down", stream);
                nano_profile::span_begin("moe_down_dot", stream);
                gpu::nano_moe_expert_dot_f32(
                    &q8_act,
                    table_dev,
                    &self.topk_ids_dev,
                    &mut down,
                    used,
                    d,
                    down_blocks,
                    l.down_dtype.to_u32(),
                    l.down_dtype.type_size_bytes(),
                    l.down_offset,
                    down_blocks,
                    n_expert,
                    Some(stream),
                )?;
                nano_profile::span_end(stream);
                nano_profile::span_end(stream);
            }
            let dst = self.combine_weights_dev.device_ptr_mut();
            let src = self.combine_weights_host.as_ptr() as *const std::ffi::c_void;
            let bytes = self.combine_weights_host.len();
            gpu::memcpy_h2d_async(dst, src, bytes, Some(stream))?;
            let mut routed_result = DeviceBuf::<f32>::alloc(d)?;
            let mut routed_norm_out = DeviceBuf::<f32>::alloc(d)?;
            let mut latent_up_out = DeviceBuf::<f32>::alloc(n_embd)?;
            nano_profile::span_begin("moe_combine_norm_up", stream);
            gpu::nano_moe_combine_f32(
                &down,
                &self.combine_weights_dev,
                &mut routed_result,
                used,
                d,
                Some(stream),
            )?;
            gpu::rms_norm_f32(
                &routed_result,
                &l.routed_norm,
                &mut routed_norm_out,
                1,
                d,
                cfg.rms_eps,
                Some(stream),
            )?;
            quant_matmul_q8_1_consistent(
                &routed_norm_out,
                &l.latent_up,
                &mut latent_up_out,
                1,
                n_embd,
                d,
                stream,
            )?;
            nano_profile::span_end(stream);

            nano_profile::span_begin("moe_shared_expert", stream);
            let mut out = gpu.shared_expert(layer, x_shared, 1, true, stream)?;
            nano_profile::span_end(stream);
            nano_profile::span_begin("moe_add", stream);
            gpu::add_inplace_f32(&mut out, &latent_up_out, Some(stream))?;
            nano_profile::span_end(stream);
            out
        };
        if timing.is_some() {
            stream.sync()?;
            timings.expert_s += t0.elapsed().as_secs_f64();
        }
        if let Some(sink) = timing {
            sink.router_s += timings.router_s;
            sink.copy_s += timings.copy_s;
            sink.expert_s += timings.expert_s;
        }
        // Host memory pressure is checked once per token in the outer decode
        // loop instead of after every MoE layer.  The per-layer /proc reads
        // were pure host overhead for a GPU-only decode token (28 reads of
        // meminfo and PSI per token); a token boundary is still far shorter
        // than any pressure response needs to be.
        Ok(out)
    }

    /// Cumulative speculative-verify host profiling counters (router event
    /// wait, `ensure_experts_verify_*` host time, miss groups, miss items).
    pub fn verify_prof_stats(&self) -> (f64, f64, u64, u64) {
        self.verify
            .as_ref()
            .map(|v| {
                (
                    v.prof_router_wait_s,
                    v.prof_ensure_host_s,
                    v.prof_miss_groups,
                    v.prof_miss_items,
                )
            })
            .unwrap_or((0.0, 0.0, 0, 0))
    }

    /// Drain the shared router/copy stream used by speculative verification.
    /// Called on verify error cleanup before discarding deferred observations.
    pub fn sync_verify_copy(&mut self) -> Result<(), String> {
        if let Some(v) = self.verify.as_mut() {
            v.pending_router = None;
            self.router_stream.sync()?;
        }
        Ok(())
    }

    fn ensure_verify_runtime(&mut self, stream: &GpuStream) -> Result<(), String> {
        if self.verify.is_none() {
            let cfg = &self.cfg;
            let max_f = cfg.n_ff_exp.iter().copied().max().unwrap_or(256).max(256);
            self.verify = Some(VerifyRuntime::new(
                cfg.n_embd,
                cfg.n_expert,
                cfg.n_expert_used,
                self.verify_tokens,
                cfg.moe_latent_size,
                max_f,
                self.verify_scratch_stride,
                stream,
            )?);
        }
        Ok(())
    }

    /// Lazily allocate a small shared VRAM scratch pool (40 slots, ~77 MiB,
    /// reused layer-by-layer) so cold/draft-only misses stream cleanly without
    /// evicting hot experts or issuing D2H.
    fn init_verify_scratch(&mut self) {
        const WANT_SCRATCH_SLOTS: usize = 40;
        const MIN_HEADROOM: usize = 128 * 1024 * 1024;
        let Some(v) = self.verify.as_mut() else {
            return;
        };
        if v.scratch_init {
            return;
        }
        v.scratch_init = true;
        if v.scratch_stride > 0 {
            let need = WANT_SCRATCH_SLOTS * v.scratch_stride;
            let can_alloc = gpu::free_mem_bytes(0)
                .map(|free| free >= need + MIN_HEADROOM)
                .unwrap_or(false);
            if can_alloc {
                if let Ok(buf) = DeviceBuf::<u8>::alloc(need) {
                    v.scratch_slots = Some(buf);
                    v.scratch_cap = WANT_SCRATCH_SLOTS;
                }
            }
        }
    }

    /// Resize the verify buffers for `tokens` tokens per batch.  Returns false
    /// and keeps the old size without the miss scratch: a long batch can select
    /// more experts than a layer has slots.  The GPU must be idle.
    pub fn prepare_wide_verify(
        &mut self,
        tokens: usize,
        stream: &GpuStream,
    ) -> Result<bool, String> {
        self.router_stream.sync()?;
        self.ensure_verify_runtime(stream)?;
        self.init_verify_scratch();
        let old = self.verify.take().ok_or("verify buffers are missing")?;
        if old.scratch_slots.is_none() {
            self.verify = Some(old);
            return Ok(false);
        }
        let old_tokens = std::mem::replace(&mut self.verify_tokens, tokens);
        if self.ensure_verify_runtime(stream).is_err() {
            self.verify_tokens = old_tokens;
            self.verify = Some(old);
            return Ok(false);
        }
        let v = self.verify.as_mut().ok_or("verify buffers are missing")?;
        v.scratch_slots = old.scratch_slots;
        v.scratch_cap = old.scratch_cap;
        v.scratch_init = true;
        v.prof_router_wait_s = old.prof_router_wait_s;
        v.prof_ensure_host_s = old.prof_ensure_host_s;
        v.prof_miss_groups = old.prof_miss_groups;
        v.prof_miss_items = old.prof_miss_items;
        Ok(true)
    }

    /// Let the CPU compute some of the experts that verify batches miss.  Not
    /// being able to is no error; the GPU then computes all of them.
    pub fn enable_verify_cpu(&mut self, stream: &GpuStream) -> Result<(), String> {
        let kernel = CpuKernel::fastest_available();
        if kernel == CpuKernel::Scalar || self.validate_cpu_activation(stream).is_err() {
            return Ok(());
        }
        let pool = match &self.cpu_experts {
            Some(rt) => rt.pool.clone(),
            None => {
                let measured = load_cache(&default_cache_path())
                    .0
                    .and_then(|c| c.startup)
                    .map(|s| s.cpu_threads);
                let threads = measured
                    .unwrap_or_else(|| cpu_info().physical_cores.saturating_sub(1))
                    .max(1);
                let Ok(pool) = ExpertPool::new(threads) else {
                    return Ok(());
                };
                Arc::new(pool)
            }
        };
        let threads = pool.threads();
        // Time one copy of the size of a few experts.
        const BYTES: usize = 16 << 20;
        let host = HostPinnedBuf::alloc(BYTES, false)?;
        let mut dev = DeviceBuf::<u8>::alloc(BYTES)?;
        let mut seconds = f64::MAX;
        for _ in 0..3 {
            stream.sync()?;
            let started = Instant::now();
            let (to, from) = (dev.device_ptr_mut() as *mut c_void, host.as_ptr() as *const c_void);
            gpu::memcpy_h2d_async(to, from, BYTES, Some(stream))?;
            stream.sync()?;
            seconds = seconds.min(started.elapsed().as_secs_f64());
        }
        let copy_bytes_s = BYTES as f64 / seconds.max(1e-6);
        eprintln!(
            "[mtp] missed experts: {} on {threads} CPU threads, PCIe copies at {:.1} GB/s",
            kernel.name(),
            copy_bytes_s / 1e9
        );
        self.verify_cpu = Some(VerifyCpu::new(kernel, pool, threads, copy_bytes_s));
        Ok(())
    }

    /// Missed experts computed on the CPU so far.
    pub fn verify_cpu_computed(&self) -> u64 {
        self.verify_cpu.as_ref().map_or(0, |c| c.computed)
    }

    /// Split the misses of a verify batch into (CPU, GPU) parts.
    fn split_cpu_misses(
        &mut self,
        layer: usize,
        all_ids: &[u32],
        miss: VerifyGroupSubset,
    ) -> (VerifyGroupSubset, VerifyGroupSubset) {
        let none = |miss| (VerifyGroupSubset::default(), miss);
        let Some(cpu) = self.verify_cpu.as_mut() else {
            return none(miss);
        };
        let w = &self.warehouse;
        let ids = &miss.group_expert_ids;
        // SSD reads take longer than all copies, so copies are free then.
        if ids.iter().any(|&id| w.is_ram_resident(layer as u32, id) != Some(true)) {
            return none(miss);
        }
        // Only copies that would be used once are worth avoiding.
        let mut order: Vec<usize> = (0..ids.len())
            .filter(|&g| {
                if w.has_guess(layer as u32, ids[g]) {
                    return false;
                }
                let first = miss.item_token[miss.group_offsets[g] as usize] as usize;
                let promote_ok = first < VERIFY_PROMOTE_TOKENS;
                w.verify_copy_is_transient(layer as u32, ids[g], promote_ok, all_ids)
            })
            .collect();
        order.sort_by_key(|&g| miss.group_counts[g]);
        let entries: Vec<usize> = order.iter().map(|&g| miss.group_counts[g] as usize).collect();
        let bytes = ids
            .first()
            .and_then(|&id| w.ram_expert_bytes(layer as u32, id))
            .map_or(0, |(up, down)| up.len() + down.len());
        let copies = ids.iter().filter(|&&id| !w.has_guess(layer as u32, id)).count();
        let take = cpu.share(&entries, copies, bytes);
        let chosen: Vec<u32> = order[..take].iter().map(|&g| ids[g]).collect();
        split_verify_subset_by_residency(&miss, |id| chosen.contains(&id))
    }

    /// Compute `miss` on the CPU and queue the upload of its output rows.
    fn compute_cpu_misses(
        &mut self,
        layer: usize,
        miss: &VerifyGroupSubset,
        tokens: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let NanoMoeModel { layers, warehouse, verify, verify_cpu, cfg, .. } = self;
        let l = layers[layer].as_ref().ok_or("layer has no experts")?;
        let v = verify.as_mut().ok_or("verify buffers are missing")?;
        let cpu = verify_cpu.as_mut().ok_or("CPU experts are not enabled")?;
        let d = cfg.moe_latent_size;
        let shape = ExpertShape {
            up_dtype: l.up_dtype,
            down_dtype: l.down_dtype,
            d,
            f: cfg.n_ff_exp[layer],
        };
        let mut jobs = Vec::with_capacity(miss.group_expert_ids.len());
        for (g, &id) in miss.group_expert_ids.iter().enumerate() {
            let (up, down) = warehouse
                .ram_expert_bytes(layer as u32, id)
                .ok_or_else(|| format!("layer {layer} expert {id} left RAM during a verify batch"))?;
            let first = miss.group_offsets[g] as usize;
            let entries = first..first + miss.group_counts[g] as usize;
            let items = entries
                .map(|i| (miss.item_token[i] as usize, miss.item_out_slot[i] as usize))
                .collect();
            jobs.push(CpuMiss { up, down, items });
        }
        // SAFETY: both buffers hold f32 values at page alignment.  The latent
        // copy ended before `router_done`, and the upload of the previous
        // layer ended before this layer's router ran.
        let (latent, out) = unsafe {
            (
                std::slice::from_raw_parts(v.cpu_latent_pinned.as_ptr() as *const f32, tokens * d),
                std::slice::from_raw_parts_mut(
                    v.cpu_down_pinned.as_mut_ptr() as *mut f32,
                    v.cpu_down_pinned.len() / 4,
                ),
            )
        };
        cpu.run(shape, &jobs, latent, out)?;
        let mut slots: Vec<usize> = miss.item_out_slot.iter().map(|&s| s as usize).collect();
        slots.sort_unstable();
        for run in slots.chunk_by(|a, b| a + 1 == *b) {
            let at = run[0] * d * 4;
            gpu::memcpy_h2d_async(
                unsafe { (v.down_out_dev.device_ptr_mut() as *mut u8).add(at) } as *mut c_void,
                unsafe { v.cpu_down_pinned.as_ptr().add(at) } as *const c_void,
                run.len() * d * 4,
                Some(stream),
            )?;
        }
        Ok(())
    }

    /// Launch the batched speculative-verify router + pinned D2H on
    /// `router_stream` right after `read_moe_shortcut`, overlapping it with
    /// GDP/Sparse attention on the main compute stream.
    pub fn launch_verify_router_prefetch(
        &mut self,
        layer: usize,
        routed: &DeviceBuf<f32>,
        tokens: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let n_expert = self.cfg.n_expert;
        let used = self.cfg.n_expert_used;
        let bias_on_logits = self.cfg.router_bias_on_logits;
        if tokens == 0 || tokens > self.verify_tokens {
            return Err(format!(
                "launch_verify_router_prefetch expects 1..={} tokens, got {tokens}",
                self.verify_tokens
            ));
        }
        if routed.len() < tokens * n_embd {
            return Err(format!(
                "layer {layer}: verify router input needs {} values",
                tokens * n_embd
            ));
        }
        self.ensure_verify_runtime(stream)?;
        let l = self
            .layers
            .get(layer)
            .and_then(|v| v.as_ref())
            .ok_or_else(|| format!("layer {layer} is not a MoE layer"))?;
        let v = self.verify.as_mut().unwrap();
        let total_items = tokens * used;

        self.router_start_event.record(Some(stream))?;
        self.router_start_event.wait_on_stream(&self.router_stream)?;
        gpu::nano_moe_router_batch_fast_f32(
            routed,
            &l.gate,
            &l.bias,
            &mut v.router_sel_dev,
            &mut v.router_prob_dev,
            &mut v.topk_probs_dev,
            &mut v.topk_ids_dev,
            tokens,
            n_embd,
            n_expert,
            used,
            bias_on_logits,
            Some(&self.router_stream),
        )?;
        gpu::memcpy_d2h_async(
            v.topk_ids_pinned.as_mut_ptr() as *mut c_void,
            v.topk_ids_dev.device_ptr() as *const c_void,
            total_items * 4,
            Some(&self.router_stream),
        )?;
        gpu::memcpy_d2h_async(
            v.topk_probs_pinned.as_mut_ptr() as *mut c_void,
            v.topk_probs_dev.device_ptr() as *const c_void,
            total_items * 4,
            Some(&self.router_stream),
        )?;
        if self.verify_cpu.is_some() {
            // The CPU needs the latent rows as early as the expert ids.  All
            // buffers belong to `v`, so none is reused while this stream runs.
            gpu::quantize_q8_1_f32(
                routed,
                &mut v.routed_q8_dev,
                tokens * n_embd,
                Some(&self.router_stream),
            )?;
            gpu::matmul_quant_q8_1_batch_consistent_f32(
                &v.routed_q8_dev,
                &l.latent_down.data,
                &mut v.latent_dev,
                l.latent_down.exec_type,
                tokens,
                self.cfg.moe_latent_size,
                n_embd,
                Some(&self.router_stream),
            )?;
            gpu::memcpy_d2h_async(
                v.cpu_latent_pinned.as_mut_ptr() as *mut c_void,
                v.latent_dev.device_ptr() as *const c_void,
                tokens * self.cfg.moe_latent_size * 4,
                Some(&self.router_stream),
            )?;
        }
        v.router_done.record(Some(&self.router_stream))?;
        v.pending_router = Some((layer, tokens));
        Ok(())
    }

    /// Exact multi-token MoE layer for speculative verification (1..=8 tokens).
    /// Runs the shared expert, latent_down, latent_up and routed_norm once
    /// across all tokens, groups routed experts by expert id so each unique
    /// expert is loaded and read from VRAM once, and preserves exact per-token
    /// Q8_K integer-dot arithmetic so outputs are bitwise equal to sequential
    /// `moe_layer`.
    pub fn moe_layer_verify(
        &mut self,
        gpu: &NanoGpuModel,
        layer: usize,
        x_shared: &DeviceBuf<f32>,
        routed: &DeviceBuf<f32>,
        tokens: usize,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        self.moe_layer_verify_timed(gpu, layer, x_shared, routed, tokens, stream, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_layer_verify_timed(
        &mut self,
        gpu: &NanoGpuModel,
        layer: usize,
        x_shared: &DeviceBuf<f32>,
        routed: &DeviceBuf<f32>,
        tokens: usize,
        stream: &GpuStream,
        mut timing: Option<&mut MoeTimings>,
    ) -> Result<DeviceBuf<f32>, String> {
        let measure = timing.is_some();
        let t_layer = Instant::now();
        let mut tm = MoeTimings::default();
        let cfg = self.cfg.clone();
        let n_embd = cfg.n_embd;
        let n_expert = cfg.n_expert;
        let used = cfg.n_expert_used;
        let d = cfg.moe_latent_size;
        if tokens == 0 || tokens > self.verify_tokens {
            return Err(format!(
                "moe_layer_verify expects 1..={} tokens, got {tokens}",
                self.verify_tokens
            ));
        }
        if self.layers.get(layer).and_then(|l| l.as_ref()).is_none() {
            return Err(format!("layer {layer} is not a MoE layer"));
        }
        if routed.len() < tokens * n_embd || x_shared.len() < tokens * n_embd {
            return Err(format!(
                "layer {layer}: verify MoE inputs need {} values",
                tokens * n_embd
            ));
        }

        // 1. Ensure the batched router has been launched on `router_stream`.
        //    When `forward_verify_impl` called `launch_verify_router_prefetch`
        //    before attention/GDP, the router + D2H is already in flight or
        //    finished on `router_stream`.
        let prefetched = self
            .verify
            .as_ref()
            .and_then(|v| v.pending_router)
            == Some((layer, tokens));
        if !prefetched {
            self.launch_verify_router_prefetch(layer, routed, tokens, stream)?;
        }

        let total_items = tokens * used;
        let f = cfg.n_ff_exp[layer];
        let up_blocks = d / 256;
        let down_blocks = f / 256;

        // Overlap independent GPU work (shared expert + latent_down + Q8_K
        // quantization) with CPU router wait, grouping, and warehouse loads.
        let mut out = gpu.shared_expert(layer, x_shared, tokens, true, stream)?;
        {
            let l = self.layers[layer].as_ref().unwrap();
            let v = self.verify.as_mut().unwrap();
            if self.verify_cpu.is_some() {
                // Already computed on the router stream.
                v.router_done.wait_on_stream(stream)?;
            } else {
                quant_matmul_q8_1_consistent(
                    routed,
                    &l.latent_down,
                    &mut v.latent_dev,
                    tokens,
                    d,
                    n_embd,
                    stream,
                )?;
            }
            gpu::nano_moe_quantize_q8k_warp_f32(
                &v.latent_dev,
                &mut v.q8_latent_dev,
                tokens * up_blocks,
                Some(stream),
            )?;
        }

        // Wait only for the router + D2H event on `router_stream` (NOT for
        // shared_expert / latent_down on `stream`).  Because `router_stream`
        // waited on `router_start_event` recorded after layer `L-1`'s miss
        // experts, completing `router_done` also guarantees layer `L-1`'s
        // scratch reads and miss H2D/D2H transfers are completely finished.
        let t_rwait = Instant::now();
        {
            let v = self.verify.as_mut().unwrap();
            v.pending_router = None;
            v.router_done.synchronize()?;
            v.prof_router_wait_s += t_rwait.elapsed().as_secs_f64();
        }
        if measure {
            tm.router_s += t_rwait.elapsed().as_secs_f64();
        }

        let groups = {
            let v = self.verify.as_ref().unwrap();
            let ids: &[u32] = unsafe {
                std::slice::from_raw_parts(
                    v.topk_ids_pinned.as_ptr() as *const u32,
                    total_items,
                )
            };
            let probs: &[f32] = unsafe {
                std::slice::from_raw_parts(
                    v.topk_probs_pinned.as_ptr() as *const f32,
                    total_items,
                )
            };
            group_verify_experts(
                ids,
                probs,
                tokens,
                used,
                n_expert,
                cfg.expert_weights_norm,
                cfg.expert_weights_scale,
            )?
        };

        // Split grouped experts into already-resident VRAM hits vs misses so
        // hit experts start executing on `stream` immediately while miss
        // experts load asynchronously on `router_stream`!
        let (hit, miss) = split_verify_groups_by_residency(
            &groups,
            |eid| {
                self.warehouse
                    .is_vram_resident(layer as u32, eid)
                    .unwrap_or(false)
            },
        );

        let verify_cap = self.verify_tokens * used;
        let stride_bytes = verify_cap * 4;

        // Upload combine weights (used after hit + miss down projections).
        {
            let v = self.verify.as_mut().unwrap();
            let meta_base = v.meta_pinned.as_mut_ptr();
            let meta_ptr = v.meta_pinned.as_ptr();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    groups.combine_weights.as_ptr() as *const u8,
                    meta_base,
                    total_items * 4,
                );
            }
            gpu::memcpy_h2d_async(
                v.weights_dev.device_ptr_mut() as *mut c_void,
                meta_ptr as *const c_void,
                total_items * 4,
                Some(stream),
            )?;
        }

        // 2. Launch already-resident hit experts on `stream` immediately,
        //    overlapping with warehouse miss loads on `router_stream`.
        if !hit.group_expert_ids.is_empty() {
            let n_hit_groups = hit.group_expert_ids.len();
            let n_hit_items = hit.item_token.len();
            {
                let v = self.verify.as_mut().unwrap();
                let meta_base = v.meta_pinned.as_mut_ptr();
                let meta_ptr = v.meta_pinned.as_ptr();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        hit.group_expert_ids.as_ptr() as *const u8,
                        meta_base.add(stride_bytes),
                        n_hit_groups * 4,
                    );
                    std::ptr::copy_nonoverlapping(
                        hit.group_offsets.as_ptr() as *const u8,
                        meta_base.add(2 * stride_bytes),
                        n_hit_groups * 4,
                    );
                    std::ptr::copy_nonoverlapping(
                        hit.group_counts.as_ptr() as *const u8,
                        meta_base.add(3 * stride_bytes),
                        n_hit_groups * 4,
                    );
                    std::ptr::copy_nonoverlapping(
                        hit.item_token.as_ptr() as *const u8,
                        meta_base.add(4 * stride_bytes),
                        n_hit_items * 4,
                    );
                    std::ptr::copy_nonoverlapping(
                        hit.item_out_slot.as_ptr() as *const u8,
                        meta_base.add(5 * stride_bytes),
                        n_hit_items * 4,
                    );
                }
                gpu::memcpy_h2d_async(
                    unsafe { (v.meta_dev.device_ptr_mut() as *mut u8).add(stride_bytes) }
                        as *mut c_void,
                    unsafe { meta_ptr.add(stride_bytes) } as *const c_void,
                    5 * stride_bytes,
                    Some(stream),
                )?;
            }

            let table_dev = self.warehouse.layer_table_dev(layer as u32)?;
            let l = self.layers[layer].as_ref().unwrap();
            let v = self.verify.as_mut().unwrap();
            gpu::nano_moe_expert_dot_grouped_packed_f32(
                &v.q8_latent_dev,
                table_dev,
                &v.meta_dev,
                &v.seq_idx_dev,
                1,
                verify_cap,
                false,
                false,
                &mut v.hit_up_dev,
                n_hit_groups,
                n_hit_items,
                f,
                up_blocks,
                l.up_dtype.to_u32(),
                l.up_dtype.type_size_bytes(),
                0,
                n_expert,
                Some(stream),
            )?;
            gpu::nano_moe_relu_sqr_q8k_warp_f32(
                &v.hit_up_dev,
                &mut v.hit_q8_dev,
                n_hit_items * down_blocks,
                Some(stream),
            )?;
            gpu::nano_moe_expert_dot_grouped_packed_f32(
                &v.hit_q8_dev,
                table_dev,
                &v.meta_dev,
                &v.seq_idx_dev,
                1,
                verify_cap,
                false,
                true,
                &mut v.down_out_dev,
                n_hit_groups,
                n_hit_items,
                d,
                down_blocks,
                l.down_dtype.to_u32(),
                l.down_dtype.type_size_bytes(),
                l.down_offset,
                n_expert,
                Some(stream),
            )?;
        }

        self.init_verify_scratch();

        // 3. Pipelined miss loading on `router_stream` (idle after
        //    `router_done`): when scratch is available, split misses into
        //    RAM-resident misses and SSD misses so GPU executes `ram_miss`
        //    while CPU performs parallel NVMe reads for `ssd_miss`.
        let t_copy = Instant::now();
        let n_miss_groups = miss.group_expert_ids.len();
        let use_scratch = {
            let v = self.verify.as_ref().unwrap();
            v.scratch_slots.is_some()
                && (n_miss_groups <= v.scratch_cap || self.verify_tokens > 8)
        };
        if use_scratch {
            let scratch_cap = self.verify.as_ref().unwrap().scratch_cap;
            let (cpu_miss, miss) = self.split_cpu_misses(layer, &groups.group_expert_ids, miss);
            // More misses than scratch slots (long batches only) take several
            // passes; the GPU finishes one before its slots are reused.
            for (pass, miss) in miss.passes(scratch_cap).iter().enumerate() {
                if pass > 0 {
                    stream.sync()?;
                }
                let n_miss_groups = miss.group_expert_ids.len();
                let (ram_miss, ssd_miss) = split_verify_subset_by_residency(miss, |eid| {
                    self.warehouse
                        .is_ram_or_vram_resident(layer as u32, eid)
                        .unwrap_or(false)
                });
                let (scratch_base, scratch_stride, scratch_cap) = {
                    let v = self.verify.as_ref().unwrap();
                    (
                        v.scratch_slots.as_ref().unwrap().device_ptr() as u64,
                        v.scratch_stride,
                        v.scratch_cap,
                    )
                };
                // Missed experts of the first verified tokens may move into
                // VRAM; later tokens are often rejected.
                let promote_tokens = VERIFY_PROMOTE_TOKENS;
                let ram_entries: Vec<(u32, bool)> = (0..ram_miss.group_expert_ids.len())
                    .map(|g| {
                        let eid = ram_miss.group_expert_ids[g];
                        let off = ram_miss.group_offsets[g] as usize;
                        (eid, (ram_miss.item_token[off] as usize) < promote_tokens)
                    })
                    .collect();
                let ssd_entries: Vec<(u32, bool)> = (0..ssd_miss.group_expert_ids.len())
                    .map(|g| {
                        let eid = ssd_miss.group_expert_ids[g];
                        let off = ssd_miss.group_offsets[g] as usize;
                        (eid, (ssd_miss.item_token[off] as usize) < promote_tokens)
                    })
                    .collect();

                // Pass 1: record deferred observations and enqueue RAM-miss H2D DMAs.
                let t_ram = Instant::now();
                let (ram_ptrs, scratch_used) = {
                    let v = self.verify.as_ref().unwrap();
                    let ids: &[u32] = unsafe {
                        std::slice::from_raw_parts(
                            v.topk_ids_pinned.as_ptr() as *const u32,
                            total_items,
                        )
                    };
                    // Selections are recorded once per batch.
                    let observed = if pass == 0 { tokens } else { 0 };
                    let per_token_slices: Vec<&[u32]> = (0..observed)
                        .map(|t| &ids[t * used..(t + 1) * used])
                        .collect();
                    self.warehouse.ensure_experts_verify_ram(
                        layer as u32,
                        &groups.group_expert_ids,
                        &per_token_slices,
                        &ram_entries,
                        scratch_base,
                        scratch_stride,
                        scratch_cap,
                        Some(&self.router_stream),
                    )?
                };
                let ram_host_s = t_ram.elapsed().as_secs_f64();

                // Launch RAM-miss GPU compute IMMEDIATELY on `stream` before Pass 2
                // starts NVMe `pread`s, so GPU overlaps `hit + ram_miss` with SSD I/O.
                if !ram_miss.group_expert_ids.is_empty() {
                    let n_rg = ram_miss.group_expert_ids.len();
                    let n_ri = ram_miss.item_token.len();
                    let l = self.layers[layer].as_ref().unwrap();
                    let v = self.verify.as_mut().unwrap();
                    v.ram_copy_done.record(Some(&self.router_stream))?;
                    if measure && ssd_miss.group_expert_ids.is_empty() {
                        v.ram_copy_done.synchronize()?;
                        tm.copy_s += t_copy.elapsed().as_secs_f64();
                    }
                    v.ram_copy_done.wait_on_stream(stream)?;

                    let meta_base = v.meta_pinned.as_mut_ptr();
                    let meta_ptr = v.meta_pinned.as_ptr();
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            ram_miss.group_expert_ids.as_ptr() as *const u8,
                            meta_base.add(6 * stride_bytes),
                            n_rg * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            ram_miss.group_offsets.as_ptr() as *const u8,
                            meta_base.add(7 * stride_bytes),
                            n_rg * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            ram_miss.group_counts.as_ptr() as *const u8,
                            meta_base.add(8 * stride_bytes),
                            n_rg * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            ram_miss.item_token.as_ptr() as *const u8,
                            meta_base.add(9 * stride_bytes),
                            n_ri * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            ram_miss.item_out_slot.as_ptr() as *const u8,
                            meta_base.add(10 * stride_bytes),
                            n_ri * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            ram_ptrs.as_ptr() as *const u8,
                            v.miss_ptrs_pinned.as_mut_ptr(),
                            n_rg * 8,
                        );
                    }
                    gpu::memcpy_h2d_async(
                        unsafe { (v.meta_dev.device_ptr_mut() as *mut u8).add(6 * stride_bytes) }
                            as *mut c_void,
                        unsafe { meta_ptr.add(6 * stride_bytes) } as *const c_void,
                        5 * stride_bytes,
                        Some(stream),
                    )?;
                    gpu::memcpy_h2d_async(
                        v.miss_ptrs_dev.device_ptr_mut() as *mut c_void,
                        v.miss_ptrs_pinned.as_ptr() as *const c_void,
                        n_rg * 8,
                        Some(stream),
                    )?;
                    gpu::nano_moe_expert_dot_grouped_packed_f32(
                        &v.q8_latent_dev,
                        &v.miss_ptrs_dev,
                        &v.meta_dev,
                        &v.seq_idx_dev,
                        6,
                        verify_cap,
                        true,
                        false,
                        &mut v.miss_up_dev,
                        n_rg,
                        n_ri,
                        f,
                        up_blocks,
                        l.up_dtype.to_u32(),
                        l.up_dtype.type_size_bytes(),
                        0,
                        verify_cap,
                        Some(stream),
                    )?;
                    gpu::nano_moe_relu_sqr_q8k_warp_f32(
                        &v.miss_up_dev,
                        &mut v.miss_q8_dev,
                        n_ri * down_blocks,
                        Some(stream),
                    )?;
                    gpu::nano_moe_expert_dot_grouped_packed_f32(
                        &v.miss_q8_dev,
                        &v.miss_ptrs_dev,
                        &v.meta_dev,
                        &v.seq_idx_dev,
                        6,
                        verify_cap,
                        true,
                        true,
                        &mut v.down_out_dev,
                        n_rg,
                        n_ri,
                        d,
                        down_blocks,
                        l.down_dtype.to_u32(),
                        l.down_dtype.type_size_bytes(),
                        l.down_offset,
                        verify_cap,
                        Some(stream),
                    )?;
                }

                if pass == 0 {
                    self.warehouse.copy_guesses(Some(layer as u32));
                }
                if pass == 0 && !cpu_miss.group_expert_ids.is_empty() {
                    self.compute_cpu_misses(layer, &cpu_miss, tokens, stream)?;
                }

                // Pass 2: parallel NVMe reads + SSD H2D while GPU computes hit + ram_miss.
                let t_ssd = Instant::now();
                let ssd_ptrs = self.warehouse.ensure_experts_verify_ssd(
                    layer as u32,
                    &groups.group_expert_ids,
                    &ssd_entries,
                    scratch_base,
                    scratch_stride,
                    scratch_cap,
                    scratch_used,
                    Some(&self.router_stream),
                )?;
                let ssd_host_s = t_ssd.elapsed().as_secs_f64();
                {
                    let v = self.verify.as_mut().unwrap();
                    v.prof_ensure_host_s += ram_host_s + ssd_host_s;
                    v.prof_miss_groups += n_miss_groups as u64;
                    v.prof_miss_items += miss.item_token.len() as u64;
                }

                if !ssd_miss.group_expert_ids.is_empty() {
                    let n_sg = ssd_miss.group_expert_ids.len();
                    let n_si = ssd_miss.item_token.len();
                    let l = self.layers[layer].as_ref().unwrap();
                    let v = self.verify.as_mut().unwrap();
                    v.copy_done.record(Some(&self.router_stream))?;
                    if measure {
                        v.copy_done.synchronize()?;
                        tm.copy_s += t_copy.elapsed().as_secs_f64();
                    }
                    v.copy_done.wait_on_stream(stream)?;

                    let meta_base = v.meta_pinned.as_mut_ptr();
                    let meta_ptr = v.meta_pinned.as_ptr();
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            ssd_miss.group_expert_ids.as_ptr() as *const u8,
                            meta_base.add(11 * stride_bytes),
                            n_sg * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            ssd_miss.group_offsets.as_ptr() as *const u8,
                            meta_base.add(12 * stride_bytes),
                            n_sg * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            ssd_miss.group_counts.as_ptr() as *const u8,
                            meta_base.add(13 * stride_bytes),
                            n_sg * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            ssd_miss.item_token.as_ptr() as *const u8,
                            meta_base.add(14 * stride_bytes),
                            n_si * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            ssd_miss.item_out_slot.as_ptr() as *const u8,
                            meta_base.add(15 * stride_bytes),
                            n_si * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            ssd_ptrs.as_ptr() as *const u8,
                            v.ssd_ptrs_pinned.as_mut_ptr(),
                            n_sg * 8,
                        );
                    }
                    gpu::memcpy_h2d_async(
                        unsafe { (v.meta_dev.device_ptr_mut() as *mut u8).add(11 * stride_bytes) }
                            as *mut c_void,
                        unsafe { meta_ptr.add(11 * stride_bytes) } as *const c_void,
                        5 * stride_bytes,
                        Some(stream),
                    )?;
                    gpu::memcpy_h2d_async(
                        v.ssd_ptrs_dev.device_ptr_mut() as *mut c_void,
                        v.ssd_ptrs_pinned.as_ptr() as *const c_void,
                        n_sg * 8,
                        Some(stream),
                    )?;
                    gpu::nano_moe_expert_dot_grouped_packed_f32(
                        &v.q8_latent_dev,
                        &v.ssd_ptrs_dev,
                        &v.meta_dev,
                        &v.seq_idx_dev,
                        11,
                        verify_cap,
                        true,
                        false,
                        &mut v.miss_up_dev,
                        n_sg,
                        n_si,
                        f,
                        up_blocks,
                        l.up_dtype.to_u32(),
                        l.up_dtype.type_size_bytes(),
                        0,
                        verify_cap,
                        Some(stream),
                    )?;
                    gpu::nano_moe_relu_sqr_q8k_warp_f32(
                        &v.miss_up_dev,
                        &mut v.miss_q8_dev,
                        n_si * down_blocks,
                        Some(stream),
                    )?;
                    gpu::nano_moe_expert_dot_grouped_packed_f32(
                        &v.miss_q8_dev,
                        &v.ssd_ptrs_dev,
                        &v.meta_dev,
                        &v.seq_idx_dev,
                        11,
                        verify_cap,
                        true,
                        true,
                        &mut v.down_out_dev,
                        n_sg,
                        n_si,
                        d,
                        down_blocks,
                        l.down_dtype.to_u32(),
                        l.down_dtype.type_size_bytes(),
                        l.down_offset,
                        verify_cap,
                        Some(stream),
                    )?;
                }
            }
        } else {
            {
                let v = self.verify.as_ref().unwrap();
                let ids: &[u32] = unsafe {
                    std::slice::from_raw_parts(
                        v.topk_ids_pinned.as_ptr() as *const u32,
                        total_items,
                    )
                };
                let per_token_slices: Vec<&[u32]> = (0..tokens)
                    .map(|t| &ids[t * used..(t + 1) * used])
                    .collect();
                self.warehouse.ensure_experts_verify_batch(
                    layer as u32,
                    &groups.group_expert_ids,
                    &per_token_slices,
                    Some(&self.router_stream),
                )?;
            }
            {
                let v = self.verify.as_mut().unwrap();
                v.prof_ensure_host_s += t_copy.elapsed().as_secs_f64();
                v.prof_miss_groups += n_miss_groups as u64;
                v.prof_miss_items += miss.item_token.len() as u64;
            }
            if !miss.group_expert_ids.is_empty() {
                {
                    let v = self.verify.as_mut().unwrap();
                    v.copy_done.record(Some(&self.router_stream))?;
                    if measure {
                        v.copy_done.synchronize()?;
                        tm.copy_s += t_copy.elapsed().as_secs_f64();
                    }
                    v.copy_done.wait_on_stream(stream)?;

                    let n_miss_items = miss.item_token.len();
                    let meta_base = v.meta_pinned.as_mut_ptr();
                    let meta_ptr = v.meta_pinned.as_ptr();
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            miss.group_expert_ids.as_ptr() as *const u8,
                            meta_base.add(6 * stride_bytes),
                            n_miss_groups * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            miss.group_offsets.as_ptr() as *const u8,
                            meta_base.add(7 * stride_bytes),
                            n_miss_groups * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            miss.group_counts.as_ptr() as *const u8,
                            meta_base.add(8 * stride_bytes),
                            n_miss_groups * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            miss.item_token.as_ptr() as *const u8,
                            meta_base.add(9 * stride_bytes),
                            n_miss_items * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            miss.item_out_slot.as_ptr() as *const u8,
                            meta_base.add(10 * stride_bytes),
                            n_miss_items * 4,
                        );
                    }
                    gpu::memcpy_h2d_async(
                        unsafe { (v.meta_dev.device_ptr_mut() as *mut u8).add(6 * stride_bytes) }
                            as *mut c_void,
                        unsafe { meta_ptr.add(6 * stride_bytes) } as *const c_void,
                        5 * stride_bytes,
                        Some(stream),
                    )?;
                }

                let n_miss_items = miss.item_token.len();
                let l = self.layers[layer].as_ref().unwrap();
                let v = self.verify.as_mut().unwrap();
                let table_dev = self.warehouse.layer_table_dev(layer as u32)?;
                gpu::nano_moe_expert_dot_grouped_packed_f32(
                    &v.q8_latent_dev,
                    table_dev,
                    &v.meta_dev,
                    &v.seq_idx_dev,
                    6,
                    verify_cap,
                    false,
                    false,
                    &mut v.miss_up_dev,
                    n_miss_groups,
                    n_miss_items,
                    f,
                    up_blocks,
                    l.up_dtype.to_u32(),
                    l.up_dtype.type_size_bytes(),
                    0,
                    n_expert,
                    Some(stream),
                )?;
                gpu::nano_moe_relu_sqr_q8k_warp_f32(
                    &v.miss_up_dev,
                    &mut v.miss_q8_dev,
                    n_miss_items * down_blocks,
                    Some(stream),
                )?;
                gpu::nano_moe_expert_dot_grouped_packed_f32(
                    &v.miss_q8_dev,
                    table_dev,
                    &v.meta_dev,
                    &v.seq_idx_dev,
                    6,
                    verify_cap,
                    false,
                    true,
                    &mut v.down_out_dev,
                    n_miss_groups,
                    n_miss_items,
                    d,
                    down_blocks,
                    l.down_dtype.to_u32(),
                    l.down_dtype.type_size_bytes(),
                    l.down_offset,
                    n_expert,
                    Some(stream),
                )?;
            }
        }

        // 4. Batched combine + routed_norm + latent_up + residual add.
        {
            let l = self.layers[layer].as_ref().unwrap();
            let v = self.verify.as_mut().unwrap();
            gpu::nano_moe_combine_batch_f32(
                &v.down_out_dev,
                &v.weights_dev,
                &mut v.routed_result_dev,
                tokens,
                used,
                d,
                Some(stream),
            )?;

            gpu::rms_norm_f32(
                &v.routed_result_dev,
                &l.routed_norm,
                &mut v.routed_norm_out_dev,
                tokens,
                d,
                cfg.rms_eps,
                Some(stream),
            )?;

            quant_matmul_q8_1_consistent(
                &v.routed_norm_out_dev,
                &l.latent_up,
                &mut v.latent_up_out_dev,
                tokens,
                n_embd,
                d,
                stream,
            )?;
            gpu::add_inplace_prefix_f32(
                &mut out,
                &v.latent_up_out_dev,
                tokens * n_embd,
                Some(stream),
            )?;
        }

        if measure {
            stream.sync()?;
            let total_s = t_layer.elapsed().as_secs_f64();
            tm.expert_s = (total_s - tm.router_s - tm.copy_s).max(0.0);
        }
        if let Some(sink) = timing.as_deref_mut() {
            sink.router_s += tm.router_s;
            sink.copy_s += tm.copy_s;
            sink.expert_s += tm.expert_s;
        }
        Ok(out)
    }

    /// Batched MoE layer for prompt chunks.  The router keeps the
    /// token-by-token accumulation order, experts are grouped by expert id,
    /// weights are dequantized once per group, and each group is multiplied
    /// with RDNA4 IU8 WMMA.  The caller must use the GPU-only path; the
    /// CPU/PCIe overlap ring is bypassed for prompt chunks.
    pub fn moe_layer_batch(
        &mut self,
        gpu: &NanoGpuModel,
        layer: usize,
        x_shared: &DeviceBuf<f32>,
        routed: &DeviceBuf<f32>,
        tokens: usize,
        stream: &GpuStream,
        selected_out: Option<&mut [u32]>,
        n_layers: usize,
        timing: Option<&mut BatchMoeTimings>,
        mut w_scratch: Option<&mut DeviceBuf<u16>>,
    ) -> Result<DeviceBuf<f32>, String> {
        const GROUP_CAP: usize = 1024;
        let measure = timing.is_some();
        let mut tm = BatchMoeTimings::default();
        let cfg = self.cfg.clone();
        let n_embd = cfg.n_embd;
        let n_expert = cfg.n_expert;
        let used = cfg.n_expert_used;
        let d = cfg.moe_latent_size;
        if tokens == 0 {
            return Err("moe_layer_batch: tokens must be positive".into());
        }
        if routed.len() < tokens * n_embd || x_shared.len() < tokens * n_embd {
            return Err(format!(
                "layer {layer}: batch MoE inputs need {} values",
                tokens * n_embd
            ));
        }
        if let Some(l) = self.layers.get(layer).and_then(|v| v.as_ref()) {
            if l.up_dtype.type_size_bytes() == 0 || l.down_dtype.type_size_bytes() == 0 {
                return Err(format!("layer {layer}: zero expert block size"));
            }
        } else {
            return Err(format!("layer {layer} is not a MoE layer"));
        }
        let f = cfg.n_ff_exp[layer];
        let up_elems = f
            .checked_mul(d)
            .ok_or("moe_layer_batch: expert size overflow")?;
        if up_elems == 0 || up_elems % 256 != 0 || d % 256 != 0 || f % 256 != 0 {
            return Err(format!(
                "layer {layer}: expert dimensions {f}x{d} must be multiples of 256"
            ));
        }

        let NanoMoeModel {
            layers, warehouse, ..
        } = self;
        let l = layers
            .get(layer)
            .and_then(|v| v.as_ref())
            .ok_or_else(|| format!("layer {layer} is not a MoE layer"))?;

        // The shared expert is independent of routing and can run first.
        let shared_start = Instant::now();
        let mut out = if let Some(scratch) = w_scratch.as_deref_mut() {
            gpu.shared_expert_prompt(layer, x_shared, tokens, scratch, stream)?
        } else {
            gpu.shared_expert(layer, x_shared, tokens, true, stream)?
        };
        if measure {
            stream.sync()?;
            tm.shared_s += shared_start.elapsed().as_secs_f64();
        }

        // Router: exact per-token arithmetic, all tokens in one launch.
        let router_start = Instant::now();
        let mut ids_dev = DeviceBuf::<u32>::alloc(tokens * used)?;
        let mut probs_dev = DeviceBuf::<f32>::alloc(tokens * used)?;
        gpu::nano_moe_router_batch_f32(
            routed,
            &l.gate_t,
            &l.bias,
            &mut probs_dev,
            &mut ids_dev,
            tokens,
            n_embd,
            n_expert,
            used,
            cfg.router_bias_on_logits,
            Some(stream),
        )?;
        let mut ids = vec![0u32; tokens * used];
        let mut probs = vec![0.0f32; tokens * used];
        ids_dev.copy_to_host(&mut ids, Some(stream))?;
        probs_dev.copy_to_host(&mut probs, Some(stream))?;
        stream.sync()?;
        if measure {
            tm.router_s += router_start.elapsed().as_secs_f64();
        }
        if let Some(sel) = selected_out {
            let need = tokens
                .checked_mul(n_layers)
                .and_then(|v| v.checked_mul(used))
                .ok_or("moe_layer_batch: selected buffer size overflow")?;
            if sel.len() < need {
                return Err(format!(
                    "moe_layer_batch: selected buffer {} < {need}",
                    sel.len()
                ));
            }
            for token in 0..tokens {
                let dst = (token * n_layers + layer) * used;
                let src = token * used;
                sel[dst..dst + used].copy_from_slice(&ids[src..src + used]);
            }
        }

        let mut groups: Vec<Vec<(u32, f32)>> = (0..n_expert).map(|_| Vec::new()).collect();
        for token in 0..tokens {
            let raw = &probs[token * used..(token + 1) * used];
            let weights = combine_weights(&cfg, raw);
            for k in 0..used {
                let expert = ids[token * used + k] as usize;
                if expert >= n_expert {
                    return Err(format!(
                        "layer {layer}: router returned out-of-range expert {expert}"
                    ));
                }
                groups[expert].push((token as u32, weights[k]));
            }
        }

        // Latent down uses the batch-consistent Q8_1 path, so a row evaluated
        // in this chunk is bitwise identical to evaluating it alone.
        let mut latent = DeviceBuf::<f32>::alloc(tokens * d)?;
        let latent_start = Instant::now();
        if let Some(scratch) = w_scratch.as_deref_mut() {
            l.latent_down
                .matmul_prompt_wmma(routed, &mut latent, tokens, scratch, Some(stream))?;
        } else {
            quant_matmul_q8_1_consistent(
                routed,
                &l.latent_down,
                &mut latent,
                tokens,
                d,
                n_embd,
                stream,
            )?;
        }

        let mut routed_result = DeviceBuf::<f32>::alloc(tokens * d)?;
        gpu::nano_moe_zero_f32(&mut routed_result, tokens * d, Some(stream))?;
        if measure {
            stream.sync()?;
            tm.other_s += latent_start.elapsed().as_secs_f64();
        }

        let cap = GROUP_CAP.min(tokens.max(1));
        let mut x_f32 = DeviceBuf::<f32>::alloc(cap * d)?;
        let mut x_i8 = DeviceBuf::<i8>::alloc(cap * d)?;
        let mut x_scales = DeviceBuf::<f32>::alloc(cap * d / 256)?;
        let mut x_sum16 = DeviceBuf::<f32>::alloc(cap * d / 16)?;
        let mut up_out = DeviceBuf::<f32>::alloc(cap * f)?;
        let mut act_f32 = DeviceBuf::<f32>::alloc(cap * f)?;
        let mut act_i8 = DeviceBuf::<i8>::alloc(cap * f)?;
        let mut act_scales = DeviceBuf::<f32>::alloc(cap * f / 256)?;
        let mut act_sum16 = DeviceBuf::<f32>::alloc(cap * f / 16)?;
        let mut down_out = DeviceBuf::<f32>::alloc(cap * d)?;
        let mut w_i8_up = DeviceBuf::<i8>::alloc(up_elems)?;
        let mut w_scales_up = DeviceBuf::<f32>::alloc(up_elems / 256)?;
        let mut w_i8_down = DeviceBuf::<i8>::alloc(up_elems)?;
        let mut w_scales_down = DeviceBuf::<f32>::alloc(up_elems / 256)?;
        let mut idx_dev = DeviceBuf::<u32>::alloc(cap)?;
        let mut w_dev = DeviceBuf::<f32>::alloc(cap)?;
        // Pinned host staging for the per-subchunk index and weight rows.  A
        // copy event keeps the host buffer alive until its H2D transfer is
        // complete; stream order still protects the device buffer.
        let mut token_idx_host =
            HostPinnedBuf::alloc(cap * std::mem::size_of::<u32>(), false)?;
        let mut weights_host =
            HostPinnedBuf::alloc(cap * std::mem::size_of::<f32>(), false)?;
        let mut copy_event: Option<GpuEvent> = None;

        let active: Vec<u32> = (0..n_expert)
            .filter(|&e| !groups[e].is_empty())
            .map(|e| e as u32)
            .collect();
        let slot_capacity = warehouse
            .layer_slot_capacity(layer as u32)
            .ok_or_else(|| format!("layer {layer}: no slot pool"))?;
        if slot_capacity < 2 {
            return Err(format!(
                "layer {layer}: batch prompt needs at least 2 VRAM slots, have {slot_capacity}"
            ));
        }
        for chunk in active.chunks(slot_capacity) {
            let load_start = Instant::now();
            warehouse.ensure_experts_prompt(layer as u32, chunk, Some(stream))?;
            if measure {
                stream.sync()?;
                tm.load_s += load_start.elapsed().as_secs_f64();
            }
            let compute_start = Instant::now();
            let bases: Vec<u64> = {
                let table = warehouse
                    .layer_table_host(layer as u32)
                    .ok_or_else(|| format!("layer {layer}: no host table"))?;
                chunk
                    .iter()
                    .map(|&e| table.get(e as usize).copied().unwrap_or(0))
                    .collect()
            };
            for (ci, &expert) in chunk.iter().enumerate() {
                let base = bases[ci];
                if base == 0 {
                    return Err(format!(
                        "layer {layer} expert {expert}: prompt chunk has no VRAM slot"
                    ));
                }
                let rows = &groups[expert as usize];
                gpu::dequantize_ptr_i8_blk256(
                    base as *const u8,
                    &mut w_i8_up,
                    &mut w_scales_up,
                    l.up_dtype.to_u32(),
                    up_elems,
                    Some(stream),
                )?;
                gpu::dequantize_ptr_i8_blk256(
                    (base + l.down_offset as u64) as *const u8,
                    &mut w_i8_down,
                    &mut w_scales_down,
                    l.down_dtype.to_u32(),
                    up_elems,
                    Some(stream),
                )?;
                for sub in rows.chunks(GROUP_CAP) {
                    let m = sub.len();
                    if let Some(ev) = copy_event.take() {
                        ev.synchronize()?;
                    }
                    let token_idx = unsafe {
                        std::slice::from_raw_parts_mut(
                            token_idx_host.as_mut_ptr() as *mut u32,
                            m,
                        )
                    };
                    let weights = unsafe {
                        std::slice::from_raw_parts_mut(
                            weights_host.as_mut_ptr() as *mut f32,
                            m,
                        )
                    };
                    for (i, r) in sub.iter().enumerate() {
                        token_idx[i] = r.0;
                        weights[i] = r.1;
                    }
                    gpu::memcpy_h2d_async(
                        idx_dev.as_mut_ptr() as *mut std::ffi::c_void,
                        token_idx.as_ptr() as *const std::ffi::c_void,
                        m * std::mem::size_of::<u32>(),
                        Some(stream),
                    )?;
                    gpu::memcpy_h2d_async(
                        w_dev.as_mut_ptr() as *mut std::ffi::c_void,
                        weights.as_ptr() as *const std::ffi::c_void,
                        m * std::mem::size_of::<f32>(),
                        Some(stream),
                    )?;
                    let ev = GpuEvent::new()?;
                    ev.record(Some(stream))?;
                    copy_event = Some(ev);

                    gpu::nano_moe_gather_rows_f32(
                        &latent,
                        &idx_dev,
                        &mut x_f32,
                        m,
                        d,
                        Some(stream),
                    )?;
                    gpu::quantize_f32_to_i8_blk256_sum16(
                        &x_f32,
                        &mut x_i8,
                        &mut x_scales,
                        &mut x_sum16,
                        m * d,
                        Some(stream),
                    )?;
                    gpu::matmul_wmma_i8_blk256_f32_i8(
                        &x_i8,
                        &x_scales,
                        &w_i8_up,
                        &w_scales_up,
                        &mut up_out,
                        m,
                        f,
                        d,
                        Some(stream),
                    )?;
                    gpu::nano_relu_sqr_f32(&up_out, &mut act_f32, m * f, Some(stream))?;
                    gpu::quantize_f32_to_i8_blk256_sum16(
                        &act_f32,
                        &mut act_i8,
                        &mut act_scales,
                        &mut act_sum16,
                        m * f,
                        Some(stream),
                    )?;
                    gpu::matmul_wmma_i8_blk256_f32_i8(
                        &act_i8,
                        &act_scales,
                        &w_i8_down,
                        &w_scales_down,
                        &mut down_out,
                        m,
                        d,
                        f,
                        Some(stream),
                    )?;
                    gpu::nano_moe_scatter_add_scaled_rows_f32(
                        &down_out,
                        &idx_dev,
                        &w_dev,
                        &mut routed_result,
                        m,
                        d,
                        Some(stream),
                    )?;
                }
            }
            if measure {
                stream.sync()?;
                tm.expert_s += compute_start.elapsed().as_secs_f64();
            }
        }
        if let Some(ev) = copy_event.take() {
            ev.synchronize()?;
        }

        let combine_start = Instant::now();
        let mut routed_norm_out = DeviceBuf::<f32>::alloc(tokens * d)?;
        gpu::rms_norm_f32(
            &routed_result,
            &l.routed_norm,
            &mut routed_norm_out,
            tokens,
            d,
            cfg.rms_eps,
            Some(stream),
        )?;
        let mut latent_up_out = DeviceBuf::<f32>::alloc(tokens * n_embd)?;
        if let Some(scratch) = w_scratch.as_deref_mut() {
            l.latent_up.matmul_prompt_wmma(
                &routed_norm_out,
                &mut latent_up_out,
                tokens,
                scratch,
                Some(stream),
            )?;
        } else {
            quant_matmul_q8_1_consistent(
                &routed_norm_out,
                &l.latent_up,
                &mut latent_up_out,
                tokens,
                n_embd,
                d,
                stream,
            )?;
        }
        gpu::add_inplace_f32(&mut out, &latent_up_out, Some(stream))?;
        if measure {
            stream.sync()?;
            tm.combine_s += combine_start.elapsed().as_secs_f64();
        }
        let pressure_start = Instant::now();
        let _ = warehouse.apply_memory_pressure()?;
        if measure {
            tm.other_s += pressure_start.elapsed().as_secs_f64();
            if let Some(dst) = timing {
                *dst = tm;
            }
        }
        Ok(out)
    }

}



fn write_pinned_f32(buf: &mut HostPinnedBuf, values: &[f32]) -> Result<(), String> {
    let bytes = buf.as_mut_slice();
    if values.len() * std::mem::size_of::<f32>() > bytes.len() {
        return Err("pinned f32 host buffer is too small".into());
    }
    for (i, value) in values.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&value.to_ne_bytes());
    }
    Ok(())
}

fn write_pinned_u32(buf: &mut HostPinnedBuf, values: &[u32]) -> Result<(), String> {
    let bytes = buf.as_mut_slice();
    if values.len() * std::mem::size_of::<u32>() > bytes.len() {
        return Err("pinned u32 host buffer is too small".into());
    }
    for (i, value) in values.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&value.to_ne_bytes());
    }
    Ok(())
}

fn load_f32_tensor(
    gguf: &GgufFile,
    name: &str,
    stream: &GpuStream,
) -> Result<DeviceBuf<f32>, String> {
    let info = gguf.tensor_info(name)?;
    if info.dtype != GgmlType::F32 {
        return Err(format!("{name}: expected F32, got {:?}", info.dtype));
    }
    let (_, values) = crate::tensor::load_tensor_f32(gguf, name)?;
    gpu::upload_slice_pinned(&values, Some(stream))
}

fn combine_weights(cfg: &NanoConfig, raw_weights: &[f32]) -> Vec<f32> {
    combine_weights_raw(cfg.expert_weights_norm, cfg.expert_weights_scale, raw_weights)
}

fn combine_weights_raw(norm: bool, scale: f32, raw_weights: &[f32]) -> Vec<f32> {
    if norm {
        let mut sum = 0.0f32;
        for &w in raw_weights {
            sum += w;
        }
        let sum = sum.max(6.103515625e-5f32);
        raw_weights.iter().map(|&w| (w / sum) * scale).collect()
    } else {
        raw_weights.iter().map(|&w| w * scale).collect()
    }
}

struct VerifyExpertGroups {
    group_expert_ids: Vec<u32>,
    group_offsets: Vec<u32>,
    group_counts: Vec<u32>,
    item_token: Vec<u32>,
    item_out_slot: Vec<u32>,
    combine_weights: Vec<f32>,
}

#[derive(Default)]
struct VerifyGroupSubset {
    group_expert_ids: Vec<u32>,
    group_offsets: Vec<u32>,
    group_counts: Vec<u32>,
    item_token: Vec<u32>,
    item_out_slot: Vec<u32>,
}

impl VerifyGroupSubset {
    /// Split into parts of at most `max_groups` experts.  An empty subset
    /// gives one empty part.
    fn passes(&self, max_groups: usize) -> Vec<VerifyGroupSubset> {
        let n = self.group_expert_ids.len();
        let step = max_groups.max(1);
        (0..n.max(1))
            .step_by(step)
            .map(|first| {
                let groups = first..(first + step).min(n);
                let start = self.group_offsets.get(first).map_or(0, |&o| o as usize);
                let end = self
                    .group_offsets
                    .get(groups.end)
                    .map_or(self.item_token.len(), |&o| o as usize);
                VerifyGroupSubset {
                    group_expert_ids: self.group_expert_ids[groups.clone()].to_vec(),
                    group_offsets: self.group_offsets[groups.clone()]
                        .iter()
                        .map(|&o| o - start as u32)
                        .collect(),
                    group_counts: self.group_counts[groups].to_vec(),
                    item_token: self.item_token[start..end].to_vec(),
                    item_out_slot: self.item_out_slot[start..end].to_vec(),
                }
            })
            .collect()
    }
}

fn split_verify_subset_by_residency<F: Fn(u32) -> bool>(
    groups: &VerifyGroupSubset,
    is_resident: F,
) -> (VerifyGroupSubset, VerifyGroupSubset) {
    let mut hit = VerifyGroupSubset {
        group_expert_ids: Vec::with_capacity(groups.group_expert_ids.len()),
        group_offsets: Vec::with_capacity(groups.group_expert_ids.len()),
        group_counts: Vec::with_capacity(groups.group_expert_ids.len()),
        item_token: Vec::with_capacity(groups.item_token.len()),
        item_out_slot: Vec::with_capacity(groups.item_out_slot.len()),
    };
    let mut miss = VerifyGroupSubset {
        group_expert_ids: Vec::with_capacity(groups.group_expert_ids.len()),
        group_offsets: Vec::with_capacity(groups.group_expert_ids.len()),
        group_counts: Vec::with_capacity(groups.group_expert_ids.len()),
        item_token: Vec::with_capacity(groups.item_token.len()),
        item_out_slot: Vec::with_capacity(groups.item_out_slot.len()),
    };
    for g in 0..groups.group_expert_ids.len() {
        let eid = groups.group_expert_ids[g];
        let off = groups.group_offsets[g] as usize;
        let cnt = groups.group_counts[g] as usize;
        let dst = if is_resident(eid) { &mut hit } else { &mut miss };
        let new_off = dst.item_token.len() as u32;
        dst.group_expert_ids.push(eid);
        dst.group_offsets.push(new_off);
        dst.group_counts.push(cnt as u32);
        dst.item_token
            .extend_from_slice(&groups.item_token[off..off + cnt]);
        dst.item_out_slot
            .extend_from_slice(&groups.item_out_slot[off..off + cnt]);
    }
    (hit, miss)
}

fn split_verify_groups_by_residency<F: Fn(u32) -> bool>(
    groups: &VerifyExpertGroups,
    is_resident: F,
) -> (VerifyGroupSubset, VerifyGroupSubset) {
    let mut hit = VerifyGroupSubset {
        group_expert_ids: Vec::with_capacity(groups.group_expert_ids.len()),
        group_offsets: Vec::with_capacity(groups.group_expert_ids.len()),
        group_counts: Vec::with_capacity(groups.group_expert_ids.len()),
        item_token: Vec::with_capacity(groups.item_token.len()),
        item_out_slot: Vec::with_capacity(groups.item_out_slot.len()),
    };
    let mut miss = VerifyGroupSubset {
        group_expert_ids: Vec::with_capacity(groups.group_expert_ids.len()),
        group_offsets: Vec::with_capacity(groups.group_expert_ids.len()),
        group_counts: Vec::with_capacity(groups.group_expert_ids.len()),
        item_token: Vec::with_capacity(groups.item_token.len()),
        item_out_slot: Vec::with_capacity(groups.item_out_slot.len()),
    };
    for g in 0..groups.group_expert_ids.len() {
        let eid = groups.group_expert_ids[g];
        let off = groups.group_offsets[g] as usize;
        let cnt = groups.group_counts[g] as usize;
        let dst = if is_resident(eid) { &mut hit } else { &mut miss };
        let new_off = dst.item_token.len() as u32;
        dst.group_expert_ids.push(eid);
        dst.group_offsets.push(new_off);
        dst.group_counts.push(cnt as u32);
        dst.item_token
            .extend_from_slice(&groups.item_token[off..off + cnt]);
        dst.item_out_slot
            .extend_from_slice(&groups.item_out_slot[off..off + cnt]);
    }
    (hit, miss)
}

fn group_verify_experts(
    ids: &[u32],
    probs: &[f32],
    tokens: usize,
    used: usize,
    n_expert: usize,
    weights_norm: bool,
    weights_scale: f32,
) -> Result<VerifyExpertGroups, String> {
    let total = tokens * used;
    if ids.len() < total || probs.len() < total {
        return Err("group_verify_experts: short router output".into());
    }
    let mut combine_weights_all = Vec::with_capacity(total);
    let mut entries: Vec<(u32, u32, u32)> = Vec::with_capacity(total);
    for t in 0..tokens {
        let raw = &probs[t * used..(t + 1) * used];
        combine_weights_all
            .extend_from_slice(&combine_weights_raw(weights_norm, weights_scale, raw));
        for c in 0..used {
            let slot = (t * used + c) as u32;
            let eid = ids[slot as usize];
            if eid as usize >= n_expert {
                return Err(format!("router returned out-of-range expert {eid}"));
            }
            entries.push((eid, t as u32, slot));
        }
    }
    entries.sort_unstable_by_key(|&(eid, _, slot)| (eid, slot));
    let mut group_expert_ids = Vec::with_capacity(total);
    let mut group_offsets = Vec::with_capacity(total);
    let mut group_counts = Vec::with_capacity(total);
    let mut item_token = Vec::with_capacity(total);
    let mut item_out_slot = Vec::with_capacity(total);
    let mut i = 0usize;
    while i < entries.len() {
        let eid = entries[i].0;
        let start = item_token.len() as u32;
        let mut cnt = 0u32;
        while i < entries.len() && entries[i].0 == eid {
            item_token.push(entries[i].1);
            item_out_slot.push(entries[i].2);
            cnt += 1;
            i += 1;
        }
        group_expert_ids.push(eid);
        group_offsets.push(start);
        group_counts.push(cnt);
    }
    Ok(VerifyExpertGroups {
        group_expert_ids,
        group_offsets,
        group_counts,
        item_token,
        item_out_slot,
        combine_weights: combine_weights_all,
    })
}

#[cfg(test)]
mod verify_group_tests {
    use super::*;

    #[test]
    fn miss_passes_cover_every_item_once() {
        let miss = VerifyGroupSubset {
            group_expert_ids: vec![4, 7, 9],
            group_offsets: vec![0, 2, 3],
            group_counts: vec![2, 1, 2],
            item_token: vec![0, 1, 1, 0, 2],
            item_out_slot: vec![0, 10, 11, 3, 20],
        };
        let p = miss.passes(2);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].group_expert_ids, [4, 7]);
        assert_eq!((&p[0].group_offsets[..], &p[0].item_token[..]), (&[0, 2][..], &[0, 1, 1][..]));
        assert_eq!((&p[1].group_offsets[..], &p[1].group_counts[..]), (&[0][..], &[2][..]));
        assert_eq!(p[1].item_out_slot, [3, 20]);
        assert_eq!(miss.passes(40).len(), 1);
        let (empty, _) = split_verify_subset_by_residency(&miss, |_| false);
        let p = empty.passes(40);
        assert_eq!((p.len(), p[0].item_token.len()), (1, 0));
    }

    #[test]
    fn group_verify_experts_deduplicates_and_preserves_slots() {
        let ids = [5u32, 2, 7, 2, 9, 5];
        let probs = [0.6f32, 0.4, 0.5, 0.5, 0.25, 0.75];
        let g = group_verify_experts(&ids, &probs, 3, 2, 16, true, 2.0).unwrap();
        assert_eq!(g.group_expert_ids, vec![2, 5, 7, 9]);
        assert_eq!(g.group_counts, vec![2, 2, 1, 1]);
        assert_eq!(g.group_offsets, vec![0, 2, 4, 5]);
        assert_eq!(&g.item_token[0..2], &[0, 1]);
        assert_eq!(&g.item_out_slot[0..2], &[1, 3]);
        assert_eq!(&g.item_token[2..4], &[0, 2]);
        assert_eq!(&g.item_out_slot[2..4], &[0, 5]);
        assert!((g.combine_weights[0] - 1.2).abs() < 1e-6);
        assert!((g.combine_weights[1] - 0.8).abs() < 1e-6);
    }
}
