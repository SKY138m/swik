//! Wrappers of the fused Nano kernels (`hip/quant_gemv.hip`, `nano_step.hip`,
//! `nano_ffn.hip`, `nano_router.hip`, `nano_gdp_core.hip`).

use super::{DeviceBuf, GpuStream, NANO_MOE_Q8K_BLOCK_BYTES, check_hip, ffi, stream_ptr};
use std::ffi::c_void;
use std::ptr;

/// Bytes of `n` activations stored as Q8_1 blocks (32 values in 40 bytes).
pub const fn q8_1_bytes(n: usize) -> usize {
    n / 32 * 40
}

fn dim(value: usize, name: &str) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{name} overflow"))
}

/// One product of [`quant_gemv_multi_f32`]: `y[m, n] = x[m, k] * w[n, k]^T`.
pub struct QuantGemv<'a> {
    pub x_q8: &'a DeviceBuf<u8>,
    pub w: &'a DeviceBuf<u8>,
    pub exec_type: u32,
    pub n: usize,
    pub k: usize,
    pub y: &'a mut DeviceBuf<f32>,
}

/// Up to 8 independent quantized products for the same `m` tokens in one
/// launch.  Every row has the same bits as with
/// [`super::matmul_quant_q8_1_batch_consistent_f32`].
pub fn quant_gemv_multi_f32(
    jobs: &mut [QuantGemv<'_>],
    m: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || jobs.is_empty() || jobs.len() > 8 {
        return Err(format!("quant_gemv_multi_f32: {} jobs, m={m}", jobs.len()));
    }
    let (mut x, mut w, mut y) = (Vec::new(), Vec::new(), Vec::new());
    let (mut types, mut n, mut k) = (Vec::new(), Vec::new(), Vec::new());
    for job in jobs.iter_mut() {
        if job.n == 0
            || job.k == 0
            || job.k % 32 != 0
            || job.x_q8.len() < q8_1_bytes(m * job.k)
            || job.y.len() < m * job.n
        {
            return Err(format!(
                "quant_gemv_multi_f32 size mismatch (m={m}, n={}, k={})",
                job.n, job.k
            ));
        }
        x.push(job.x_q8.as_ptr());
        w.push(job.w.as_ptr());
        y.push(job.y.as_mut_ptr());
        types.push(dim(job.exec_type as usize, "exec_type")?);
        n.push(dim(job.n, "n")?);
        k.push(dim(job.k, "k")?);
    }
    check_hip(
        unsafe {
            ffi::my_hip_quant_gemv_multi_f32(
                x.as_ptr(),
                w.as_ptr(),
                y.as_ptr(),
                types.as_ptr(),
                n.as_ptr(),
                k.as_ptr(),
                jobs.len() as i32,
                dim(m, "m")?,
                stream_ptr(stream),
            )
        },
        "quant_gemv_multi_f32",
    )
}

/// Write half of [`nano_step_f32`]: `streams = mix * streams + write_w * (a + b)`.
pub struct StepWrite<'a> {
    pub mix: &'a DeviceBuf<f32>,
    pub write_w: &'a DeviceBuf<f32>,
    pub update_a: &'a DeviceBuf<f32>,
    pub update_b: Option<&'a DeviceBuf<f32>>,
}

/// One normalized read of [`nano_step_f32`].
pub struct StepRead<'a> {
    pub read_w: &'a DeviceBuf<f32>,
    pub norm: &'a DeviceBuf<f32>,
    pub q8: &'a mut DeviceBuf<u8>,
    pub f32_out: Option<&'a mut DeviceBuf<f32>>,
}

/// Update the hyper-connection streams in place and read them up to twice
/// (weighted sum, RMSNorm, Q8_1), all in one launch.
pub fn nano_step_f32(
    streams: &mut DeviceBuf<f32>,
    write: Option<StepWrite<'_>>,
    reads: &mut [StepRead<'_>],
    m: usize,
    n_streams: usize,
    dim_: usize,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || reads.len() > 2 || streams.len() < m * n_streams * dim_ {
        return Err(format!("nano_step_f32: m={m}, {} reads", reads.len()));
    }
    let (mut mix, mut write_w, mut a, mut b) = (ptr::null(), ptr::null(), ptr::null(), ptr::null());
    if let Some(w) = &write {
        if w.mix.len() != n_streams * n_streams
            || w.write_w.len() != n_streams
            || w.update_a.len() < m * dim_
            || w.update_b.is_some_and(|b| b.len() < m * dim_)
        {
            return Err("nano_step_f32 write size mismatch".into());
        }
        mix = w.mix.as_ptr();
        write_w = w.write_w.as_ptr();
        a = w.update_a.as_ptr();
        b = w.update_b.map_or(ptr::null(), DeviceBuf::as_ptr);
    }
    let mut r = [(ptr::null(), ptr::null(), ptr::null_mut(), ptr::null_mut()); 2];
    for (slot, read) in r.iter_mut().zip(reads.iter_mut()) {
        if read.read_w.len() != n_streams
            || read.norm.len() < dim_
            || read.q8.len() < q8_1_bytes(m * dim_)
            || read.f32_out.as_ref().is_some_and(|f| f.len() < m * dim_)
        {
            return Err("nano_step_f32 read size mismatch".into());
        }
        *slot = (
            read.read_w.as_ptr(),
            read.norm.as_ptr(),
            read.q8.as_mut_ptr(),
            read.f32_out
                .as_mut()
                .map_or(ptr::null_mut(), |f| f.as_mut_ptr()),
        );
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_step_f32(
                streams.as_ptr(),
                streams.as_mut_ptr(),
                mix,
                write_w,
                a,
                b,
                r[0].0,
                r[0].1,
                r[0].2,
                r[0].3,
                r[1].0,
                r[1].1,
                r[1].2,
                r[1].3,
                dim(m, "m")?,
                dim(n_streams, "n_streams")?,
                dim(dim_, "dim")?,
                eps,
                stream_ptr(stream),
            )
        },
        "nano_step_f32",
    )
}

/// Projections of `t` tokens that feed the GDP core.
pub struct GdpCoreInputs<'a> {
    pub q_raw: &'a DeviceBuf<f32>,
    pub k_raw: &'a DeviceBuf<f32>,
    pub v_raw: &'a DeviceBuf<f32>,
    pub beta_lin: &'a DeviceBuf<f32>,
    pub alpha_lin: &'a DeviceBuf<f32>,
    pub conv_w: &'a DeviceBuf<f32>,
    pub a: &'a DeviceBuf<f32>,
    pub dt_b: &'a DeviceBuf<f32>,
}

/// Output half of the GDP core: gate, per-head RMSNorm, `ssm_norm`, Q8_1.
pub struct GdpCoreOutput<'a> {
    pub gate: &'a DeviceBuf<f32>,
    pub ssm_norm: &'a DeviceBuf<f32>,
    pub q8: &'a mut DeviceBuf<u8>,
}

/// Conv, normalization, state recurrence and output gate of a GDP layer in one
/// launch.  `state_in` / `conv_in` None updates the output buffers in place;
/// `output` None only advances the state (prefix commit).
#[allow(clippy::too_many_arguments)]
pub fn nano_gdp_core_f32(
    inputs: &GdpCoreInputs<'_>,
    conv_in: Option<&DeviceBuf<f32>>,
    conv_out: &mut DeviceBuf<f32>,
    state_in: Option<&DeviceBuf<f32>>,
    state_out: &mut DeviceBuf<f32>,
    output: Option<GdpCoreOutput<'_>>,
    t: usize,
    h: usize,
    l2_eps: f32,
    decay_min: f32,
    scale: f32,
    rms_eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let channels = h * 704;
    let state = h * 64 * 128;
    if t == 0
        || h == 0
        || inputs.q_raw.len() < t * h * 128
        || inputs.k_raw.len() < t * 3 * h * 128
        || inputs.v_raw.len() < t * 3 * h * 64
        || inputs.beta_lin.len() < t * 3 * h
        || inputs.alpha_lin.len() < t * h
        || inputs.conv_w.len() < channels * 4
        || inputs.a.len() < h
        || inputs.dt_b.len() < h
        || conv_in.is_some_and(|c| c.len() < 3 * channels)
        || conv_out.len() < 3 * channels
        || state_in.is_some_and(|s| s.len() < state)
        || state_out.len() < state
    {
        return Err(format!("nano_gdp_core_f32 size mismatch (T={t}, h={h})"));
    }
    let (mut gate, mut ssm_norm, mut q8) = (ptr::null(), ptr::null(), ptr::null_mut());
    if let Some(o) = output {
        if o.gate.len() < t * h * 64
            || o.ssm_norm.len() < h * 64
            || o.q8.len() < q8_1_bytes(t * h * 64)
        {
            return Err(format!("nano_gdp_core_f32 output size mismatch (T={t}, h={h})"));
        }
        gate = o.gate.as_ptr();
        ssm_norm = o.ssm_norm.as_ptr();
        q8 = o.q8.as_mut_ptr();
    }
    let conv_in = conv_in.map_or(conv_out.as_ptr(), DeviceBuf::as_ptr);
    let state_in = state_in.map_or(state_out.as_ptr(), DeviceBuf::as_ptr);
    check_hip(
        unsafe {
            ffi::my_hip_nano_gdp_core_f32(
                inputs.q_raw.as_ptr(),
                inputs.k_raw.as_ptr(),
                inputs.v_raw.as_ptr(),
                gate,
                inputs.beta_lin.as_ptr(),
                inputs.alpha_lin.as_ptr(),
                inputs.conv_w.as_ptr(),
                conv_in,
                conv_out.as_mut_ptr(),
                inputs.a.as_ptr(),
                inputs.dt_b.as_ptr(),
                ssm_norm,
                state_in,
                state_out.as_mut_ptr(),
                q8,
                dim(t, "T")?,
                dim(h, "h")?,
                l2_eps,
                decay_min,
                scale,
                rms_eps,
                stream_ptr(stream),
            )
        },
        "nano_gdp_core_f32",
    )
}

/// Sizes that `nano_router.hip` is written for.
const ROUTER_DIM: usize = 3072;
const ROUTER_MAX_EXPERTS: usize = 512;

/// Router weights `[n_expert][n_embd]`, stored as bf16 when that loses nothing.
pub struct RouterGate {
    data: DeviceBuf<u16>,
    bf16: bool,
    n_expert: usize,
    n_embd: usize,
}

impl RouterGate {
    pub fn upload(
        gate: &[f32],
        n_expert: usize,
        n_embd: usize,
        stream: Option<&GpuStream>,
    ) -> Result<Self, String> {
        if gate.len() != n_expert * n_embd || gate.is_empty() {
            return Err(format!("router gate: {} values", gate.len()));
        }
        if n_embd != ROUTER_DIM || n_expert > ROUTER_MAX_EXPERTS {
            return Err(format!(
                "router gate {n_expert}x{n_embd}: nano_router.hip needs {ROUTER_DIM} columns \
                 and at most {ROUTER_MAX_EXPERTS} experts"
            ));
        }
        let packed = crate::nano::quant::pack_bf16_exact(gate);
        let bf16 = packed.is_some();
        let words = packed.unwrap_or_else(|| {
            gate.iter()
                .flat_map(|v| [v.to_bits() as u16, (v.to_bits() >> 16) as u16])
                .collect()
        });
        Ok(Self {
            data: super::upload_slice_pinned(&words, stream)?,
            bf16,
            n_expert,
            n_embd,
        })
    }

    pub fn is_bf16(&self) -> bool {
        self.bf16
    }

    pub fn vram_bytes(&self) -> usize {
        self.data.len() * 2
    }
}

/// Scores of one router launch.  `done` counts finished workgroups and is zero
/// between launches, so a scratch belongs to one stream at a time.
pub struct RouterScratch {
    sel: DeviceBuf<f32>,
    prob: DeviceBuf<f32>,
    done: DeviceBuf<u32>,
}

impl RouterScratch {
    pub fn new(
        tokens: usize,
        n_expert: usize,
        stream: Option<&GpuStream>,
    ) -> Result<Self, String> {
        Ok(Self {
            sel: DeviceBuf::alloc(tokens * n_expert)?,
            prob: DeviceBuf::alloc(tokens * n_expert)?,
            done: DeviceBuf::from_slice(&[0u32], stream)?,
        })
    }

    /// Selection scores of every expert of the last launch, `[tokens][n_expert]`.
    pub fn sel_ptr(&self) -> *const f32 {
        self.sel.as_ptr()
    }

    /// Probabilities of every expert of the last launch, `[tokens][n_expert]`.
    pub fn prob_ptr(&self) -> *const f32 {
        self.prob.as_ptr()
    }
}

/// Device-visible host memory for a second copy of the router's picks, which
/// saves the two readback copies.
#[derive(Clone, Copy)]
pub struct HostPicks {
    pub ids: *mut u32,
    pub probs: *mut f32,
    /// Gets `value` once the picks are complete; null for no flag.
    pub flag: *mut u32,
    pub value: u32,
    /// The same in VRAM, for launches of another stream.
    pub picked: *mut u32,
    pub pass: u32,
}

/// The `used` experts that `gate` (plus `offset` on the logits) expects for
/// one router input row, written to `ids` in VRAM; `picked` then gets `pass`.
///
/// # Safety
/// `ids` must have room for `used` words and `picked` for one, both in VRAM and
/// alive until the launch has run.
#[allow(clippy::too_many_arguments)]
pub unsafe fn nano_router_predict(
    x: &DeviceBuf<f32>,
    gate: &RouterGate,
    bias: &DeviceBuf<f32>,
    offset: Option<&DeviceBuf<f32>>,
    scratch: &mut RouterScratch,
    probs: &mut DeviceBuf<f32>,
    ids: *mut u32,
    picked: *mut u32,
    pass: u32,
    used: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    let n_expert = gate.n_expert;
    if x.len() < gate.n_embd
        || bias.len() < n_expert
        || offset.is_some_and(|o| o.len() < n_expert)
        || scratch.sel.len() < n_expert
        || probs.len() < used
    {
        return Err(format!("nano_router_predict size mismatch (n_expert={n_expert}, used={used})"));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_router_predict(
                x.as_ptr(),
                gate.data.as_ptr() as *const c_void,
                gate.bf16 as i32,
                bias.as_ptr(),
                offset.map_or(ptr::null(), |o| o.as_ptr()),
                scratch.sel.as_mut_ptr(),
                scratch.prob.as_mut_ptr(),
                scratch.done.as_mut_ptr(),
                probs.as_mut_ptr(),
                ids,
                picked,
                pass,
                n_expert as i32,
                used as i32,
                stream.as_ptr(),
            )
        },
        "nano_router_predict",
    )
}

/// Router scores and top-k for `tokens` rows.  `host` optionally receives a
/// second copy of the picks.
#[allow(clippy::too_many_arguments)]
pub fn nano_router_f32(
    x: &DeviceBuf<f32>,
    gate: &RouterGate,
    bias: &DeviceBuf<f32>,
    scratch: &mut RouterScratch,
    topk_probs: &mut DeviceBuf<f32>,
    topk_ids: &mut DeviceBuf<u32>,
    host: Option<(*mut u32, *mut f32)>,
    tokens: usize,
    used: usize,
    bias_on_logits: bool,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let (ids, probs) = host.unwrap_or((ptr::null_mut(), ptr::null_mut()));
    let host = HostPicks { ids, probs, flag: ptr::null_mut(), value: 0, picked: ptr::null_mut(), pass: 0 };
    nano_router_flagged_f32(
        x, gate, bias, scratch, topk_probs, topk_ids, host, tokens, used, bias_on_logits, stream,
    )
}

/// Router scores and top-k for `tokens` rows.  `host` receives a second
/// copy of the picks and, when they are complete, their flag.
#[allow(clippy::too_many_arguments)]
pub fn nano_router_flagged_f32(
    x: &DeviceBuf<f32>,
    gate: &RouterGate,
    bias: &DeviceBuf<f32>,
    scratch: &mut RouterScratch,
    topk_probs: &mut DeviceBuf<f32>,
    topk_ids: &mut DeviceBuf<u32>,
    host: HostPicks,
    tokens: usize,
    used: usize,
    bias_on_logits: bool,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let n_expert = gate.n_expert;
    if tokens == 0
        || used == 0
        || used > n_expert
        || x.len() < tokens * gate.n_embd
        || bias.len() < n_expert
        || scratch.sel.len() < tokens * n_expert
        || topk_probs.len() < tokens * used
        || topk_ids.len() < tokens * used
    {
        return Err(format!(
            "nano_router_f32 size mismatch (tokens={tokens}, n_expert={n_expert}, used={used})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_router_f32(
                x.as_ptr(),
                gate.data.as_ptr() as *const c_void,
                gate.bf16 as i32,
                bias.as_ptr(),
                scratch.sel.as_mut_ptr(),
                scratch.prob.as_mut_ptr(),
                scratch.done.as_mut_ptr(),
                topk_probs.as_mut_ptr(),
                topk_ids.as_mut_ptr(),
                host.probs,
                host.ids,
                host.flag,
                host.value,
                host.picked,
                host.pass,
                dim(tokens, "tokens")?,
                dim(gate.n_embd, "n_embd")?,
                dim(n_expert, "n_expert")?,
                dim(used, "used")?,
                bias_on_logits as i32,
                stream_ptr(stream),
            )
        },
        "nano_router_f32",
    )
}

/// Q8_K of `blocks` blocks of `x`.
pub fn nano_q8k_f32(
    x: &DeviceBuf<f32>,
    out: &mut DeviceBuf<u8>,
    blocks: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if blocks == 0 || x.len() < blocks * 256 || out.len() < blocks * NANO_MOE_Q8K_BLOCK_BYTES {
        return Err(format!("nano_q8k_f32 size mismatch (blocks={blocks})"));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_act_f32(
                ptr::null(),
                ptr::null_mut(),
                0,
                x.as_ptr(),
                out.as_mut_ptr(),
                dim(blocks, "blocks")?,
                0,
                stream_ptr(stream),
            )
        },
        "nano_act_f32",
    )
}

/// relu-square + Q8_1 of `n_shared` values and Q8_K of `q8k_blocks` blocks of
/// `x_routed` (no activation), in one launch.
pub fn nano_act_and_q8k_f32(
    x_shared: &DeviceBuf<f32>,
    out_q8_1: &mut DeviceBuf<u8>,
    n_shared: usize,
    x_routed: &DeviceBuf<f32>,
    out_q8k: &mut DeviceBuf<u8>,
    q8k_blocks: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_shared == 0
        || q8k_blocks == 0
        || x_shared.len() < n_shared
        || out_q8_1.len() < q8_1_bytes(n_shared)
        || x_routed.len() < q8k_blocks * 256
        || out_q8k.len() < q8k_blocks * NANO_MOE_Q8K_BLOCK_BYTES
    {
        return Err(format!(
            "nano_act_and_q8k_f32 size mismatch (n={n_shared}, blocks={q8k_blocks})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_act_f32(
                x_shared.as_ptr(),
                out_q8_1.as_mut_ptr(),
                dim(n_shared, "n_shared")?,
                x_routed.as_ptr(),
                out_q8k.as_mut_ptr(),
                dim(q8k_blocks, "q8k_blocks")?,
                0,
                stream_ptr(stream),
            )
        },
        "nano_act_f32",
    )
}

/// Choices of one token that the CPU computed, for [`nano_combine_norm_q8`].
pub struct CpuChoices {
    /// Device address of the host `[used][d]` outputs.
    pub down: *const f32,
    pub gpu_mask: u64,
    /// Device address of the flag, null when `gpu_mask` holds every choice.
    pub flag: *const i32,
    pub expected_flag: i32,
    pub max_spins: i32,
    pub status: *mut i32,
}

/// Weights of [`nano_combine_norm_q8`], `[tokens][used]`.  Host weights travel
/// with the launch.
pub enum CombineWeights<'a> {
    Device(&'a DeviceBuf<f32>),
    Host(&'a [f32]),
}

impl<'a> From<&'a DeviceBuf<f32>> for CombineWeights<'a> {
    fn from(w: &'a DeviceBuf<f32>) -> Self {
        Self::Device(w)
    }
}

impl<'a> From<&'a [f32]> for CombineWeights<'a> {
    fn from(w: &'a [f32]) -> Self {
        Self::Host(w)
    }
}

/// Weighted sum of the chosen experts, RMSNorm and Q8_1 for `tokens` rows.
#[allow(clippy::too_many_arguments)]
pub fn nano_combine_norm_q8<'a>(
    down: &DeviceBuf<f32>,
    cpu: Option<CpuChoices>,
    weights: impl Into<CombineWeights<'a>>,
    norm: &DeviceBuf<f32>,
    out_q8: &mut DeviceBuf<u8>,
    tokens: usize,
    used: usize,
    d: usize,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if used == 0 || used > 16 {
        return Err(format!("nano_combine_norm_q8: used={used}"));
    }
    if let Some(c) = &cpu {
        if c.gpu_mask >> used != 0 || (c.flag.is_null() && c.gpu_mask.count_ones() < used as u32) {
            return Err(format!("nano_combine_norm_q8: gpu_mask {:#x}, used={used}", c.gpu_mask));
        }
    }
    let (weights, host_weights, n_weights) = match weights.into() {
        CombineWeights::Device(w) => (w.as_ptr(), ptr::null(), w.len()),
        CombineWeights::Host(w) => (ptr::null(), w.as_ptr(), w.len()),
    };
    let in_down = cpu
        .as_ref()
        .map_or(tokens * used, |c| c.gpu_mask.count_ones() as usize);
    if tokens == 0
        || down.len() < in_down * d
        || n_weights < tokens * used
        || norm.len() < d
        || out_q8.len() < q8_1_bytes(tokens * d)
    {
        return Err(format!(
            "nano_combine_norm_q8 size mismatch (tokens={tokens}, used={used}, d={d})"
        ));
    }
    let c = cpu.unwrap_or(CpuChoices {
        down: ptr::null(),
        gpu_mask: 0,
        flag: ptr::null(),
        expected_flag: 0,
        max_spins: 0,
        status: ptr::null_mut(),
    });
    check_hip(
        unsafe {
            ffi::my_hip_nano_combine_norm_f32(
                down.as_ptr(),
                c.down,
                weights,
                host_weights,
                norm.as_ptr(),
                out_q8.as_mut_ptr(),
                dim(tokens, "tokens")?,
                dim(used, "used")?,
                dim(d, "d")?,
                eps,
                c.gpu_mask,
                c.flag,
                c.expected_flag,
                c.max_spins,
                c.status,
                stream_ptr(stream),
            )
        },
        "nano_combine_norm_f32",
    )
}
