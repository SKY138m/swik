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

use std::time::Instant;

use crate::gguf::{GgmlType, GgufFile};
use crate::glimmer_gpu::GpuQuantMatrix;
use crate::gpu::{self, DeviceBuf, GpuStream};
use crate::nano::config::NanoConfig;
use crate::nano::cpu::NanoCpuModel;
use crate::nano::expert::copy::{build_unpacked_down, unpacked_down_bytes};
use crate::nano::expert::pool::{ExpertPool, WorkItem};
use crate::nano::expert::{expert_forward, CpuKernel};
use crate::nano::quant;
use crate::nano_gpu::{NanoGpuModel, quant_matmul_q8_1_consistent};
use crate::warehouse::{ExpertPart, ExpertSpec, ExpertWarehouse, LayerConfig, WarehouseConfig};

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

/// Time spent in the three MoE phases, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeTimings {
    pub router_s: f64,
    pub copy_s: f64,
    /// Latent projections, expert up/down, combine, routed norm and the shared
    /// expert.
    pub expert_s: f64,
}

/// CPU expert runtime chosen from the stored PC measurement (or an override).
pub struct CpuExpertRuntime {
    pub kernel: CpuKernel,
    pub pool: ExpertPool,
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

/// The routed-expert model: per-layer slot pools plus shared scratch buffers.
pub struct NanoMoeModel {
    pub cfg: NanoConfig,
    pub layers: Vec<Option<NanoMoeLayer>>,
    pub slot_total: usize,
    /// VRAM slot pools, RAM cache and SSD reader shared by every MoE layer.
    pub warehouse: ExpertWarehouse,
    topk_probs_dev: DeviceBuf<f32>,
    topk_ids_dev: DeviceBuf<u32>,
    /// Host mirror of the combine weights.  It is kept alive in the model
    /// until the asynchronous H2D copy has been ordered by the stream (the
    /// next MoE layer's router sync, or the timing sync/end of the run).
    combine_weights_host: Vec<f32>,
    combine_weights_dev: DeviceBuf<f32>,
    /// Optional CPU expert execution (single-token, from RAM copies).
    pub cpu_experts: Option<CpuExpertRuntime>,
    /// Host buffer for CPU expert down outputs.  It is reused but must stay
    /// alive until the asynchronous H2D copy has been ordered; the next MoE
    /// layer's router sync happens before it is overwritten.
    cpu_down_host: Vec<f32>,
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
        let base_slots = total_slots / n_moe;
        let extra_slots = total_slots % n_moe;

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
            let capacity = base_slots + usize::from(layer_index < extra_slots);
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
            let gate = load_f32_tensor(gguf, &format!("blk.{il}.ffn_gate_inp.weight"), stream)?;
            if gate.len() != n_embd * n_expert {
                return Err(format!(
                    "blk.{il}.ffn_gate_inp.weight: expected {n_embd}x{n_expert} values, got {}",
                    gate.len()
                ));
            }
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

        // Keep at least 1 GiB of VRAM for the per-token buffers and the
        // driver.  If another program (or a larger KV cache) has already
        // consumed VRAM, reduce the requested expert slots instead of letting
        // a later allocation fail.  The slot pools are allocated below, so
        // this check sees the real free VRAM.
        let requested_slots: usize = layer_configs.iter().map(|l| l.slot_capacity).sum();
        if let Ok(free) = gpu::free_mem_bytes(0) {
            let usable = free.saturating_sub(VRAM_WORKSPACE_RESERVE_BYTES as usize);
            let mut total_bytes: u64 = layer_configs
                .iter()
                .zip(&slot_strides)
                .map(|(l, &s)| l.slot_capacity as u64 * s as u64)
                .sum();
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
                            "not enough free VRAM ({free} bytes, reserve {VRAM_WORKSPACE_RESERVE_BYTES}) for minimum {n_moe} layers x {used} used experts"
                        ));
                    };
                    caps[i] -= 1;
                    total_bytes -= slot_strides[i] as u64;
                }
                for (config, &cap) in layer_configs.iter_mut().zip(&caps) {
                    config.slot_capacity = cap;
                }
                let actual: usize = caps.iter().sum();
                eprintln!(
                    "[warehouse] free VRAM {:.3} GiB, reserve {:.3} GiB: expert slots reduced from {} to {}",
                    free as f64 / (1u64 << 30) as f64,
                    VRAM_WORKSPACE_RESERVE_BYTES as f64 / (1u64 << 30) as f64,
                    requested_slots,
                    actual
                );
            }
        }
        let actual_slots: usize = layer_configs.iter().map(|l| l.slot_capacity).sum();
        let preload = warehouse_config.preload_all_ram;
        let mut warehouse = ExpertWarehouse::new(
            Some(cpu.path.as_path()),
            specs,
            layer_configs,
            warehouse_config,
            Some(stream),
        )?;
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
        let combine_weights_host = vec![0.0f32; used];
        let combine_weights_dev = DeviceBuf::<f32>::alloc(used)?;
        Ok(Self {
            cfg,
            layers,
            slot_total: actual_slots,
            warehouse,
            topk_probs_dev,
            topk_ids_dev,
            combine_weights_host,
            combine_weights_dev,
            cpu_experts: None,
            cpu_down_host: Vec::new(),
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

    /// Verify that the CPU activation replica matches this GPU build before
    /// `--cpu-experts` is enabled.  The GPU `tanhf` lowering is currently
    /// specific to the RDNA3/4 build (gfx1201 and ROCm 7.1 on the test PC); a
    /// compiler or GPU change must fail loudly instead of silently changing
    /// expert answers.
    pub fn validate_cpu_activation(&self, stream: &GpuStream) -> Result<usize, String> {
        let inputs = crate::nano::expert::activation::activation_check_inputs();
        let x_dev = DeviceBuf::from_slice(&inputs, Some(stream))?;
        let mut out_dev = DeviceBuf::<f32>::alloc(inputs.len())?;
        gpu::nano_relu_sqr_f32(&x_dev, &mut out_dev, inputs.len(), Some(stream))?;
        let got = out_dev.to_vec_prefix(inputs.len(), Some(stream))?;
        crate::nano::expert::activation::compare_activation_outputs(&inputs, &got)?;
        Ok(inputs.len())
    }

    /// Enable CPU expert execution for this model.  The worker pool uses the
    /// measured thread count and kernel from the PC probe (or an override).
    pub fn configure_cpu_experts(
        &mut self,
        kernel: CpuKernel,
        threads: usize,
    ) -> Result<(), String> {
        if !kernel.available() {
            return Err(format!(
                "CPU kernel {} is not available on this CPU",
                kernel.name()
            ));
        }
        let pool = ExpertPool::new(threads)?;
        self.cpu_experts = Some(CpuExpertRuntime { kernel, pool });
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

        // 1. Router: GPU matvec + deterministic top-k, then host round-trip.
        let t0 = Instant::now();
        {
            let l = self.layers[layer].as_ref().unwrap();
            gpu::nano_moe_router_f32(
                routed,
                &l.gate,
                &l.bias,
                &mut self.topk_probs_dev,
                &mut self.topk_ids_dev,
                None,
                None,
                n_embd,
                n_expert,
                used,
                cfg.router_bias_on_logits,
                Some(stream),
            )?;
        }
        let mut topk_ids = vec![0u32; used];
        let mut raw_weights = vec![0.0f32; used];
        self.topk_ids_dev.copy_to_host(&mut topk_ids, Some(stream))?;
        self.topk_probs_dev
            .copy_to_host(&mut raw_weights, Some(stream))?;
        stream.sync()?;
        for &id in &topk_ids {
            if id as usize >= n_expert {
                return Err(format!("layer {layer}: router returned out-of-range expert {id}"));
            }
        }
        timings.router_s += t0.elapsed().as_secs_f64();

        // 2. Make the selected experts resident.  The warehouse may restore
        // them from RAM, read them from SSD, or demote an LRU victim to RAM.
        let t0 = Instant::now();
        self.warehouse
            .ensure_experts(layer as u32, &topk_ids, Some(stream))?;
        self.ensure_copies_for(layer, &topk_ids)?;
        timings.copy_s += t0.elapsed().as_secs_f64();

        // 3. Expert and shared-expert computation.
        let t0 = Instant::now();
        let weights = combine_weights(&cfg, &raw_weights);
        self.combine_weights_host.copy_from_slice(&weights);
        let out = {
            let l = self.layers[layer].as_ref().unwrap();
            let f = cfg.n_ff_exp[layer];
            let up_blocks = d / 256;
            let down_blocks = f / 256;

            let mut latent = DeviceBuf::<f32>::alloc(d)?;
            quant_matmul_q8_1_consistent(
                routed,
                &l.latent_down,
                &mut latent,
                1,
                d,
                n_embd,
                stream,
            )?;
            let mut down = DeviceBuf::<f32>::alloc(used * d)?;

            if let Some(rt) = self.cpu_experts.as_ref() {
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
                if self.cpu_down_host.len() != n {
                    self.cpu_down_host.resize(n, 0.0);
                }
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
                            self.cpu_down_host.as_mut_ptr().add(i * d)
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
                down.copy_from_host(&self.cpu_down_host[..n], Some(stream))?;
            } else {
                let table_dev = self.warehouse.layer_table_dev(layer as u32)?;
                let mut q8_latent =
                    DeviceBuf::<u8>::alloc(up_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
                gpu::nano_moe_quantize_q8k_f32(&latent, &mut q8_latent, up_blocks, Some(stream))?;

                let mut up = DeviceBuf::<f32>::alloc(used * f)?;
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
                let mut act = DeviceBuf::<f32>::alloc(used * f)?;
                gpu::nano_relu_sqr_f32(&up, &mut act, used * f, Some(stream))?;
                let mut q8_act = DeviceBuf::<u8>::alloc(
                    used * down_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES,
                )?;
                gpu::nano_moe_quantize_q8k_f32(
                    &act,
                    &mut q8_act,
                    used * down_blocks,
                    Some(stream),
                )?;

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
            }
            self.combine_weights_dev
                .copy_from_host(&self.combine_weights_host, Some(stream))?;
            let mut routed_result = DeviceBuf::<f32>::alloc(d)?;
            gpu::nano_moe_combine_f32(
                &down,
                &self.combine_weights_dev,
                &mut routed_result,
                used,
                d,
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

            let mut out = gpu.shared_expert(layer, x_shared, 1, true, stream)?;
            gpu::add_inplace_f32(&mut out, &latent_up_out, Some(stream))?;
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
        // Check for external memory pressure after every layer.  All copies
        // for this layer completed in ensure_experts, so evicting host RAM
        // here cannot race with an in-flight DMA.
        let _ = self.warehouse.apply_memory_pressure()?;
        Ok(out)
    }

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
    DeviceBuf::from_slice(&values, Some(stream))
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
