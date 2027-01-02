//! NemoChonk (Nano) GPU GDP (Gated DeltaProduct) layers.
//!
//! A GDP layer has `h` heads, each with a 128x128 state, three Householder
//! steps per token, and a causal conv of length 4 in front.  The CPU reference
//! is `src/nano/cpu.rs::gdp_layer`; this module mirrors its buffers and
//! arithmetic through `hip/nano_gdp.hip`.
//!
//! Three drivers use the same kernels so their outputs are bitwise equal:
//!   * decode: one token, state and conv updated in place;
//!   * verify: 2..32 tokens applied to scratch state/conv, followed by a
//!     `commit_prefix(k)` call that replays only the accepted prefix on the
//!     real state;
//!   * long batch: many tokens in one call, with state rows resident in
//!     registers for the whole token loop.
//!
//! The state and conv tail are f32 here, matching the CPU reference.  The
//! 768 KiB/layer figure in the design notes is the FP16 accounting of the
//! 128x128 state; v is only 64 wide and is padded to 128 for the square state
//! kernel, as in llama.cpp's Gated DeltaNet graph.

#[cfg(feature = "hip")]
use crate::gguf::GgufFile;
#[cfg(feature = "hip")]
use crate::glimmer_gpu::GpuQuantMatrix;
#[cfg(feature = "hip")]
use crate::gpu::{self, DeviceBuf, GpuStream};
#[cfg(feature = "hip")]
use crate::nano::config::{NanoConfig, GDP_HOUSEHOLDER_COUNT};
#[cfg(feature = "hip")]
use crate::nano::cpu::NanoCpuModel;
#[cfg(feature = "hip")]
use crate::nano_profile;

const GDP_D: usize = 128;
const GDP_DV: usize = 64;
const GDP_R: usize = 3;
const GDP_KERNEL: usize = 4;
const GDP_L2_EPS: f32 = 1e-6;

pub struct NanoGdpLayer {
    pub q: GpuQuantMatrix,
    pub k: GpuQuantMatrix,
    pub v: GpuQuantMatrix,
    pub gate: GpuQuantMatrix,
    pub output: GpuQuantMatrix,
    pub beta: GpuQuantMatrix,
    pub alpha: GpuQuantMatrix,
    pub conv_w: DeviceBuf<f32>,
    pub a: DeviceBuf<f32>,
    pub dt_b: DeviceBuf<f32>,
    pub ssm_norm: DeviceBuf<f32>,
}

pub struct NanoGdpModel {
    pub cfg: NanoConfig,
    pub layers: Vec<Option<NanoGdpLayer>>,
    pub h: usize,
    pub d: usize,
    pub dv: usize,
    pub r: usize,
    pub kernel: usize,
    pub channels: usize,
}

/// One GDP layer's device state.  Only the 64 observable state rows are stored
/// (768 KiB f32 for 24 heads); the CPU/ggml square state has 64 further padding
/// rows that the q read-out never touches.  Verification scratch lives in the
/// verification plan, not in every resident layer.  A failed mutation can leave
/// `state`/`conv` partially advanced; treat the layer state as invalid and
/// reload or rebuild it after a kernel error.
pub struct GdpLayerState {
    pub state: DeviceBuf<f32>,
    pub conv: DeviceBuf<f32>,
    /// Reusable verify scratch buffers (lazily allocated on first verify call;
    /// returned by `commit_verify_prefix` so steady-state verify does zero
    /// `hipMalloc`/`hipFree` for the 1.5 MiB state tensors).
    verify_state: Option<DeviceBuf<f32>>,
    verify_conv: Option<DeviceBuf<f32>>,
    version: u64,
}

impl GdpLayerState {
    pub fn new_zeroed(
        h: usize,
        kernel: usize,
        channels: usize,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let state_n = h * GDP_DV * GDP_D;
        let conv_n = (kernel - 1) * channels;
        Ok(Self {
            state: gpu::upload_slice_pinned(&vec![0.0f32; state_n], Some(stream))?,
            conv: gpu::upload_slice_pinned(&vec![0.0f32; conv_n], Some(stream))?,
            verify_state: None,
            verify_conv: None,
            version: 0,
        })
    }

    pub fn load_state(
        &mut self,
        state: &[f32],
        conv: &[f32],
        stream: &GpuStream,
    ) -> Result<(), String> {
        if state.len() != self.state.len() || conv.len() != self.conv.len() {
            return Err(format!(
                "GDP state/conv size mismatch: state {} vs {}, conv {} vs {}",
                state.len(),
                self.state.len(),
                conv.len(),
                self.conv.len()
            ));
        }
        gpu::copy_from_host_pinned(&mut self.state, state, Some(stream))?;
        gpu::copy_from_host_pinned(&mut self.conv, conv, Some(stream))?;
        self.version = self.version.wrapping_add(1);
        Ok(())
    }

    pub fn read_state(&self, stream: &GpuStream) -> Result<Vec<f32>, String> {
        self.state.to_vec(Some(stream))
    }

    pub fn read_conv(&self, stream: &GpuStream) -> Result<Vec<f32>, String> {
        self.conv.to_vec(Some(stream))
    }

    /// Zero the recurrent state and the convolution tail in place.
    pub fn zero(&mut self, stream: &GpuStream) -> Result<(), String> {
        let state = vec![0.0f32; self.state.len()];
        let conv = vec![0.0f32; self.conv.len()];
        self.load_state(&state, &conv, stream)
    }

}

struct GdpProjections {
    q_raw: DeviceBuf<f32>,
    k_raw: DeviceBuf<f32>,
    v_raw: DeviceBuf<f32>,
    gate: DeviceBuf<f32>,
    beta_lin: DeviceBuf<f32>,
    alpha_lin: DeviceBuf<f32>,
}

/// One GDP layer in flight, launched step by step.
pub(crate) struct GdpRun {
    layer: usize,
    t: usize,
    proj: GdpProjections,
    gated: Option<DeviceBuf<u8>>,
    /// State and conv history a verify batch wrote.
    scratch: Option<(DeviceBuf<f32>, DeviceBuf<f32>)>,
    state_version: u64,
}

impl GdpRun {
    /// What a verify batch needs to commit a prefix of its tokens.
    pub(crate) fn into_plan(self, updates: DeviceBuf<f32>) -> Result<GdpVerifyPlan, String> {
        let (scratch_state, scratch_conv) = self.scratch.ok_or("GDP run changed the real state")?;
        let GdpProjections { q_raw, k_raw, v_raw, gate: _, beta_lin, alpha_lin } = self.proj;
        Ok(GdpVerifyPlan {
            tokens: self.t,
            updates,
            q_raw,
            k_raw,
            v_raw,
            beta_lin,
            alpha_lin,
            scratch_state: Some(scratch_state),
            scratch_conv: Some(scratch_conv),
            committed: false,
            state_version: self.state_version,
        })
    }
}

impl GdpProjections {
    fn core_inputs<'a>(&'a self, w: &'a NanoGdpLayer) -> gpu::GdpCoreInputs<'a> {
        gpu::GdpCoreInputs {
            q_raw: &self.q_raw,
            k_raw: &self.k_raw,
            v_raw: &self.v_raw,
            beta_lin: &self.beta_lin,
            alpha_lin: &self.alpha_lin,
            conv_w: &w.conv_w,
            a: &w.a,
            dt_b: &w.dt_b,
        }
    }
}

struct GdpPrepared {
    q_norm: DeviceBuf<f32>,
    k_norm: DeviceBuf<f32>,
    v: DeviceBuf<f32>,
    beta: DeviceBuf<f32>,
    g: DeviceBuf<f32>,
}

/// Result of `prepare_verify`.  `updates` holds the tentative layer updates for
/// all tokens; committing a prefix updates the real state only and does not
/// modify these tentative updates.
pub struct GdpVerifyPlan {
    pub tokens: usize,
    pub updates: DeviceBuf<f32>,
    q_raw: DeviceBuf<f32>,
    k_raw: DeviceBuf<f32>,
    v_raw: DeviceBuf<f32>,
    beta_lin: DeviceBuf<f32>,
    alpha_lin: DeviceBuf<f32>,
    scratch_state: Option<DeviceBuf<f32>>,
    scratch_conv: Option<DeviceBuf<f32>>,
    committed: bool,
    state_version: u64,
}

impl GdpVerifyPlan {
    pub fn read_scratch_state(&self, stream: &GpuStream) -> Result<Vec<f32>, String> {
        self.scratch_state
            .as_ref()
            .ok_or("verify plan scratch_state was already consumed")?
            .to_vec(Some(stream))
    }

    pub fn read_scratch_conv(&self, stream: &GpuStream) -> Result<Vec<f32>, String> {
        self.scratch_conv
            .as_ref()
            .ok_or("verify plan scratch_conv was already consumed")?
            .to_vec(Some(stream))
    }
}

/// Intermediates of one GDP token, exposed for diagnostics.
pub struct GdpDebug {
    pub q_raw: DeviceBuf<f32>,
    pub k_raw: DeviceBuf<f32>,
    pub v_raw: DeviceBuf<f32>,
    pub beta_lin: DeviceBuf<f32>,
    pub alpha_lin: DeviceBuf<f32>,
    pub q_norm: DeviceBuf<f32>,
    pub k_norm: DeviceBuf<f32>,
    pub v: DeviceBuf<f32>,
    pub beta: DeviceBuf<f32>,
    pub g: DeviceBuf<f32>,
}

/// One token's GDP output stages, exposed for diagnostics.
pub struct GdpDebugToken {
    pub gate: DeviceBuf<f32>,
    pub gdp_out: DeviceBuf<f32>,
    pub gated: DeviceBuf<f32>,
    pub update: DeviceBuf<f32>,
}

fn load_vec(gguf: &GgufFile, name: &str, stream: &GpuStream) -> Result<DeviceBuf<f32>, String> {
    let (_, values) = crate::tensor::load_tensor_f32(gguf, name)?;
    gpu::upload_slice_pinned(&values, Some(stream))
}

fn load_matrix(gguf: &GgufFile, name: &str, stream: &GpuStream) -> Result<GpuQuantMatrix, String> {
    GpuQuantMatrix::upload(gguf, name, stream)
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

impl NanoGdpModel {
    pub fn from_cpu(cpu: &NanoCpuModel, stream: &GpuStream) -> Result<Self, String> {
        let cfg = cpu.cfg.clone();
        let h = cfg.ssm_group_count;
        let d = cfg.ssm_state_size;
        let dv = cfg.ssm_inner_size / h;
        let r = GDP_HOUSEHOLDER_COUNT;
        let kernel = cfg.ssm_conv_kernel;
        if d != GDP_D || dv != GDP_DV || r != GDP_R || kernel != GDP_KERNEL {
            return Err(format!(
                "unsupported GDP dimensions: d={d}, dv={dv}, r={r}, kernel={kernel}"
            ));
        }
        let channels = h * (d + r * (d + dv));
        let e = cfg.n_embd;
        let gguf = &cpu.gguf;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            if !cfg.is_gdp(il) {
                layers.push(None);
                continue;
            }
            let q = load_matrix(gguf, &format!("blk.{il}.attn_q.weight"), stream)?;
            let k = load_matrix(gguf, &format!("blk.{il}.attn_k.weight"), stream)?;
            let v = load_matrix(gguf, &format!("blk.{il}.attn_v.weight"), stream)?;
            let gate = load_matrix(gguf, &format!("blk.{il}.attn_gate.weight"), stream)?;
            let output = load_matrix(gguf, &format!("blk.{il}.attn_output.weight"), stream)?;
            let beta = load_matrix(gguf, &format!("blk.{il}.ssm_beta.weight"), stream)?;
            let alpha = load_matrix(gguf, &format!("blk.{il}.ssm_alpha.weight"), stream)?;
            check_shape(&format!("blk.{il}.attn_q.weight"), &q, h * d, e)?;
            check_shape(&format!("blk.{il}.attn_k.weight"), &k, r * h * d, e)?;
            check_shape(&format!("blk.{il}.attn_v.weight"), &v, r * h * dv, e)?;
            check_shape(&format!("blk.{il}.attn_gate.weight"), &gate, h * dv, e)?;
            check_shape(
                &format!("blk.{il}.attn_output.weight"),
                &output,
                e,
                h * dv,
            )?;
            check_shape(&format!("blk.{il}.ssm_beta.weight"), &beta, r * h, e)?;
            check_shape(&format!("blk.{il}.ssm_alpha.weight"), &alpha, h, e)?;

            let conv_w = load_vec(gguf, &format!("blk.{il}.ssm_conv1d.weight"), stream)?;
            check_len(
                &format!("blk.{il}.ssm_conv1d.weight"),
                conv_w.len(),
                kernel * channels,
            )?;
            let a = load_vec(gguf, &format!("blk.{il}.ssm_a.weight"), stream)?;
            check_len(&format!("blk.{il}.ssm_a.weight"), a.len(), h)?;
            let dt_b = load_vec(gguf, &format!("blk.{il}.ssm_dt.bias"), stream)?;
            check_len(&format!("blk.{il}.ssm_dt.bias"), dt_b.len(), h)?;
            let ssm_norm = load_vec(gguf, &format!("blk.{il}.ssm_norm.weight"), stream)?;
            check_len(
                &format!("blk.{il}.ssm_norm.weight"),
                ssm_norm.len(),
                h * dv,
            )?;
            layers.push(Some(NanoGdpLayer {
                q,
                k,
                v,
                gate,
                output,
                beta,
                alpha,
                conv_w,
                a,
                dt_b,
                ssm_norm,
            }));
        }
        Ok(Self {
            cfg,
            layers,
            h,
            d,
            dv,
            r,
            kernel,
            channels,
        })
    }

    pub fn is_gdp(&self, layer: usize) -> bool {
        self.layers.get(layer).map_or(false, |l| l.is_some())
    }

    fn layer(&self, layer: usize) -> Result<&NanoGdpLayer, String> {
        self.layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .ok_or_else(|| format!("layer {layer} is not a GDP layer"))
    }

    fn quantize_q8_1(
        &self,
        x: &DeviceBuf<f32>,
        m: usize,
        k: usize,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<u8>, String> {
        let mut q = DeviceBuf::<u8>::alloc(m * (k / 32) * 40)?;
        gpu::quantize_q8_1_f32(x, &mut q, m * k, Some(stream))?;
        Ok(q)
    }

    fn matmul_q8(
        &self,
        x_q8: &DeviceBuf<u8>,
        w: &GpuQuantMatrix,
        out: &mut DeviceBuf<f32>,
        m: usize,
        n: usize,
        k: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            x_q8,
            &w.data,
            out,
            w.exec_type,
            m,
            n,
            k,
            Some(stream),
        )
    }

    fn project_x(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        t: usize,
        prompt: bool,
        stream: &GpuStream,
    ) -> Result<GdpProjections, String> {
        let e = self.cfg.n_embd;
        if t == 0 || x.len() < t * e {
            return Err("GDP projection: empty or undersized x".into());
        }
        if prompt && t >= 32 {
            return self.project_prompt(layer, x, t, stream);
        }
        nano_profile::span_begin("gdp_q8_x", stream);
        let x_q8 = self.quantize_q8_1(x, t, e, stream)?;
        nano_profile::span_end(stream);
        self.project_q8(layer, &x_q8, t, None, stream)
    }

    fn alloc_projections(&self, t: usize) -> Result<GdpProjections, String> {
        let (h, d, dv, r) = (self.h, self.d, self.dv, self.r);
        Ok(GdpProjections {
            q_raw: DeviceBuf::<f32>::alloc(t * h * d)?,
            k_raw: DeviceBuf::<f32>::alloc(t * r * h * d)?,
            v_raw: DeviceBuf::<f32>::alloc(t * r * h * dv)?,
            gate: DeviceBuf::<f32>::alloc(t * h * dv)?,
            beta_lin: DeviceBuf::<f32>::alloc(t * r * h)?,
            alpha_lin: DeviceBuf::<f32>::alloc(t * h)?,
        })
    }

    /// The six input projections in one launch.
    fn project_q8(
        &self,
        layer: usize,
        x_q8: &DeviceBuf<u8>,
        t: usize,
        extra: Option<gpu::QuantGemv<'_>>,
        stream: &GpuStream,
    ) -> Result<GdpProjections, String> {
        let w = self.layer(layer)?;
        let mut p = self.alloc_projections(t)?;
        nano_profile::span_begin("gdp_proj", stream);
        let jobs = [
            (&w.k, &mut p.k_raw),
            (&w.v, &mut p.v_raw),
            (&w.q, &mut p.q_raw),
            (&w.gate, &mut p.gate),
            (&w.beta, &mut p.beta_lin),
            (&w.alpha, &mut p.alpha_lin),
        ]
        .map(|(w, y)| gpu::QuantGemv {
            x_q8,
            w: &w.data,
            exec_type: w.exec_type,
            n: w.rows,
            k: w.cols,
            y,
        });
        let mut jobs: Vec<_> = jobs.into_iter().chain(extra).collect();
        gpu::quant_gemv_multi_f32(&mut jobs, t, Some(stream))?;
        nano_profile::span_end(stream);
        Ok(p)
    }

    fn project_prompt(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        t: usize,
        stream: &GpuStream,
    ) -> Result<GdpProjections, String> {
        let w = self.layer(layer)?;
        let mut p = self.alloc_projections(t)?;
        let max_elems = [&w.q, &w.k, &w.v, &w.gate, &w.beta, &w.alpha]
            .into_iter()
            .map(|m| m.rows * m.cols)
            .max()
            .unwrap_or(0);
        let mut scratch = DeviceBuf::<u16>::alloc(max_elems)?;
        w.q.matmul_prompt_wmma(x, &mut p.q_raw, t, &mut scratch, Some(stream))?;
        w.k.matmul_prompt_wmma(x, &mut p.k_raw, t, &mut scratch, Some(stream))?;
        w.v.matmul_prompt_wmma(x, &mut p.v_raw, t, &mut scratch, Some(stream))?;
        w.gate.matmul_prompt_wmma(x, &mut p.gate, t, &mut scratch, Some(stream))?;
        w.beta.matmul_prompt_wmma(x, &mut p.beta_lin, t, &mut scratch, Some(stream))?;
        w.alpha.matmul_prompt_wmma(x, &mut p.alpha_lin, t, &mut scratch, Some(stream))?;
        Ok(p)
    }

    #[allow(clippy::too_many_arguments)]
    fn prep_into(
        &self,
        layer: usize,
        q_raw: &DeviceBuf<f32>,
        k_raw: &DeviceBuf<f32>,
        v_raw: &DeviceBuf<f32>,
        beta_lin: &DeviceBuf<f32>,
        alpha_lin: &DeviceBuf<f32>,
        t: usize,
        conv_in: Option<&DeviceBuf<f32>>,
        conv_out: &mut DeviceBuf<f32>,
        prepared: &mut GdpPrepared,
        prompt: bool,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let w = self.layer(layer)?;
        gpu::nano_gdp_prep_f32(
            q_raw,
            k_raw,
            v_raw,
            beta_lin,
            alpha_lin,
            &w.conv_w,
            conv_in,
            &w.a,
            &w.dt_b,
            &mut prepared.q_norm,
            &mut prepared.k_norm,
            &mut prepared.v,
            &mut prepared.beta,
            &mut prepared.g,
            conv_out,
            t,
            self.h,
            GDP_L2_EPS,
            self.cfg.ssm_decay_min,
            prompt,
            Some(stream),
        )
    }

    fn prepare_inputs(
        &self,
        layer: usize,
        proj: &GdpProjections,
        t: usize,
        conv_in: Option<&DeviceBuf<f32>>,
        conv_out: &mut DeviceBuf<f32>,
        prompt: bool,
        stream: &GpuStream,
    ) -> Result<GdpPrepared, String> {
        let h = self.h;
        let d = self.d;
        let dv = self.dv;
        let r = self.r;
        let mut prepared = GdpPrepared {
            q_norm: DeviceBuf::<f32>::alloc(t * h * d)?,
            k_norm: DeviceBuf::<f32>::alloc(t * r * h * d)?,
            v: DeviceBuf::<f32>::alloc(t * r * h * dv)?,
            beta: DeviceBuf::<f32>::alloc(t * r * h)?,
            g: DeviceBuf::<f32>::alloc(t * h)?,
        };
        nano_profile::span_begin("gdp_prep", stream);
        self.prep_into(
            layer,
            &proj.q_raw,
            &proj.k_raw,
            &proj.v_raw,
            &proj.beta_lin,
            &proj.alpha_lin,
            t,
            conv_in,
            conv_out,
            &mut prepared,
            prompt,
            stream,
        )?;
        nano_profile::span_end(stream);
        Ok(prepared)
    }

    /// Output gate and projection of the prompt path.
    fn finish(
        &self,
        layer: usize,
        proj: &GdpProjections,
        gdp_out: &DeviceBuf<f32>,
        t: usize,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let w = self.layer(layer)?;
        let h = self.h;
        let dv = self.dv;
        let e = self.cfg.n_embd;
        let mut gated = DeviceBuf::<f32>::alloc(t * h * dv)?;
        nano_profile::span_begin("gdp_post", stream);
        gpu::nano_gdp_post_f32(
            gdp_out,
            &proj.gate,
            &w.ssm_norm,
            &mut gated,
            t,
            h,
            self.cfg.rms_eps,
            Some(stream),
        )?;
        nano_profile::span_end(stream);
        let mut updates = DeviceBuf::<f32>::alloc(t * e)?;
        let mut scratch = DeviceBuf::<u16>::alloc(w.output.rows * w.output.cols)?;
        w.output
            .matmul_prompt_wmma(&gated, &mut updates, t, &mut scratch, Some(stream))?;
        Ok(updates)
    }

    fn apply_and_finish(
        &self,
        layer: usize,
        proj: &GdpProjections,
        prepared: &GdpPrepared,
        t: usize,
        state_in: Option<&DeviceBuf<f32>>,
        state_out: &mut DeviceBuf<f32>,
        stream: &GpuStream,
        gdp_out: &mut DeviceBuf<f32>,
    ) -> Result<DeviceBuf<f32>, String> {
        let h = self.h;
        nano_profile::span_begin("gdp_apply", stream);
        gpu::nano_gdp_apply_f32(
            &prepared.q_norm,
            &prepared.k_norm,
            &prepared.v,
            &prepared.beta,
            &prepared.g,
            state_in,
            state_out,
            gdp_out,
            t,
            h,
            self.scale(),
            Some(stream),
        )?;
        nano_profile::span_end(stream);
        self.finish(layer, proj, gdp_out, t, stream)
    }

    /// Everything between the input projections and the output projection, in
    /// one launch.  Decode, verify and prefix commit all use this kernel, so
    /// their states are bitwise equal.
    #[allow(clippy::too_many_arguments)]
    fn core(
        &self,
        layer: usize,
        inputs: &gpu::GdpCoreInputs<'_>,
        gate: Option<&DeviceBuf<f32>>,
        t: usize,
        conv_in: Option<&DeviceBuf<f32>>,
        conv_out: &mut DeviceBuf<f32>,
        state_in: Option<&DeviceBuf<f32>>,
        state_out: &mut DeviceBuf<f32>,
        stream: &GpuStream,
    ) -> Result<Option<DeviceBuf<u8>>, String> {
        let w = self.layer(layer)?;
        let mut q8 = match gate {
            Some(_) => Some(DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(t * self.h * self.dv))?),
            None => None,
        };
        let output = match (gate, q8.as_mut()) {
            (Some(gate), Some(q8)) => Some(gpu::GdpCoreOutput {
                gate,
                ssm_norm: &w.ssm_norm,
                q8,
            }),
            _ => None,
        };
        nano_profile::span_begin("gdp_core", stream);
        gpu::nano_gdp_core_f32(
            inputs,
            conv_in,
            conv_out,
            state_in,
            state_out,
            output,
            t,
            self.h,
            GDP_L2_EPS,
            self.cfg.ssm_decay_min,
            self.scale(),
            self.cfg.rms_eps,
            Some(stream),
        )?;
        nano_profile::span_end(stream);
        Ok(q8)
    }

    /// Launch the projections of `t` tokens, together with `extra`.
    pub(crate) fn begin_run(
        &self,
        layer: usize,
        x_q8: &DeviceBuf<u8>,
        t: usize,
        extra: Option<gpu::QuantGemv<'_>>,
        stream: &GpuStream,
    ) -> Result<GdpRun, String> {
        Ok(GdpRun {
            layer,
            t,
            proj: self.project_q8(layer, x_q8, t, extra, stream)?,
            gated: None,
            scratch: None,
            state_version: 0,
        })
    }

    /// Launch the recurrence.  A verify batch leaves the state of `state`
    /// alone and writes the new one into its scratch buffers.
    pub(crate) fn core_run(
        &self,
        run: &mut GdpRun,
        state: &mut GdpLayerState,
        verify: bool,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let w = self.layer(run.layer)?;
        let inputs = run.proj.core_inputs(w);
        let gate = Some(&run.proj.gate);
        run.state_version = state.version;
        run.gated = if verify {
            let mut scratch_state = match state.verify_state.take() {
                Some(buf) => buf,
                None => DeviceBuf::<f32>::alloc(self.h * GDP_DV * GDP_D)?,
            };
            let mut scratch_conv = match state.verify_conv.take() {
                Some(buf) => buf,
                None => DeviceBuf::<f32>::alloc((self.kernel - 1) * self.channels)?,
            };
            let gated = self.core(
                run.layer,
                &inputs,
                gate,
                run.t,
                Some(&state.conv),
                &mut scratch_conv,
                Some(&state.state),
                &mut scratch_state,
                stream,
            )?;
            run.scratch = Some((scratch_state, scratch_conv));
            gated
        } else {
            let gated = self.core(
                run.layer,
                &inputs,
                gate,
                run.t,
                None,
                &mut state.conv,
                None,
                &mut state.state,
                stream,
            )?;
            state.version = state.version.wrapping_add(1);
            gated
        };
        Ok(())
    }

    /// Launch the output projection: the stream update of the layer.
    pub(crate) fn output_run(
        &self,
        run: &mut GdpRun,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        self.output(run.layer, run.t, run.gated.take(), stream)
    }

    fn output(
        &self,
        layer: usize,
        t: usize,
        gated: Option<DeviceBuf<u8>>,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let gated = gated.ok_or("GDP core returned no output")?;
        let w = self.layer(layer)?;
        let e = self.cfg.n_embd;
        let mut updates = DeviceBuf::<f32>::alloc(t * e)?;
        nano_profile::span_begin("gdp_proj_out", stream);
        self.matmul_q8(&gated, &w.output, &mut updates, t, e, self.h * self.dv, stream)?;
        nano_profile::span_end(stream);
        Ok(updates)
    }

    fn scale(&self) -> f32 {
        1.0 / (self.d as f32).sqrt()
    }

    /// Decode one token, updating `state` and its conv tail in place.
    pub fn decode(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        state: &mut GdpLayerState,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        if x.len() < self.cfg.n_embd {
            return Err("GDP decode: x must contain one token".into());
        }
        let x_q8 = self.quantize_q8_1(x, 1, self.cfg.n_embd, stream)?;
        self.decode_q8(layer, &x_q8, state, stream)
    }

    /// [`Self::decode`] for an input that is already Q8_1.
    pub fn decode_q8(
        &self,
        layer: usize,
        x_q8: &DeviceBuf<u8>,
        state: &mut GdpLayerState,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let mut run = self.begin_run(layer, x_q8, 1, None, stream)?;
        self.core_run(&mut run, state, false, stream)?;
        self.output_run(&mut run, stream)
    }

    /// Run projections and the conv/normalization step for one token without
    /// touching the real state.  The conv result is written to `scratch_conv`.
    pub fn debug_prepare(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        state: &mut GdpLayerState,
        stream: &GpuStream,
    ) -> Result<GdpDebug, String> {
        if x.len() < self.cfg.n_embd {
            return Err("GDP debug_prepare: x must contain one token".into());
        }
        let proj = self.project_x(layer, x, 1, false, stream)?;
        let GdpLayerState { conv: real_conv, .. } = state;
        let mut scratch_conv =
            DeviceBuf::<f32>::alloc((self.kernel - 1) * self.channels)?;
        let prepared =
            self.prepare_inputs(layer, &proj, 1, Some(real_conv), &mut scratch_conv, false, stream)?;
        Ok(GdpDebug {
            q_raw: proj.q_raw,
            k_raw: proj.k_raw,
            v_raw: proj.v_raw,
            beta_lin: proj.beta_lin,
            alpha_lin: proj.alpha_lin,
            q_norm: prepared.q_norm,
            k_norm: prepared.k_norm,
            v: prepared.v,
            beta: prepared.beta,
            g: prepared.g,
        })
    }

    /// Run one GDP token against scratch state and return the state read-out,
    /// gated/normed vector and final layer update.
    pub fn debug_token(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        state: &mut GdpLayerState,
        stream: &GpuStream,
    ) -> Result<GdpDebugToken, String> {
        if x.len() < self.cfg.n_embd {
            return Err("GDP debug_token: x must contain one token".into());
        }
        let proj = self.project_x(layer, x, 1, false, stream)?;
        let GdpLayerState {
            state: real_state,
            conv: real_conv,
            verify_state,
            verify_conv,
            ..
        } = state;
        let mut scratch_state = match verify_state.take() {
            Some(buf) => buf,
            None => DeviceBuf::<f32>::alloc(self.h * GDP_DV * GDP_D)?,
        };
        let mut scratch_conv = match verify_conv.take() {
            Some(buf) => buf,
            None => DeviceBuf::<f32>::alloc((self.kernel - 1) * self.channels)?,
        };
        let prepared =
            self.prepare_inputs(layer, &proj, 1, Some(real_conv), &mut scratch_conv, false, stream)?;
        let mut gdp_out = DeviceBuf::<f32>::alloc(self.h * self.dv)?;
        gpu::nano_gdp_apply_f32(
            &prepared.q_norm,
            &prepared.k_norm,
            &prepared.v,
            &prepared.beta,
            &prepared.g,
            Some(real_state),
            &mut scratch_state,
            &mut gdp_out,
            1,
            self.h,
            self.scale(),
            Some(stream),
        )?;
        let w = self.layer(layer)?;
        let mut gated = DeviceBuf::<f32>::alloc(self.h * self.dv)?;
        gpu::nano_gdp_post_f32(
            &gdp_out,
            &proj.gate,
            &w.ssm_norm,
            &mut gated,
            1,
            self.h,
            self.cfg.rms_eps,
            Some(stream),
        )?;
        let gated_q8 = self.quantize_q8_1(&gated, 1, self.h * self.dv, stream)?;
        let mut update = DeviceBuf::<f32>::alloc(self.cfg.n_embd)?;
        self.matmul_q8(
            &gated_q8,
            &w.output,
            &mut update,
            1,
            self.cfg.n_embd,
            self.h * self.dv,
            stream,
        )?;
        Ok(GdpDebugToken {
            gate: proj.gate,
            gdp_out,
            gated,
            update,
        })
    }

    fn long_batch_impl(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        t: usize,
        state: &mut GdpLayerState,
        stream: &GpuStream,
        prompt: bool,
    ) -> Result<DeviceBuf<f32>, String> {
        let e = self.cfg.n_embd;
        if t == 0 || x.len() < t * e {
            return Err("GDP long_batch: x has too few tokens".into());
        }
        let proj = self.project_x(layer, x, t, prompt, stream)?;
        let result = {
            let GdpLayerState {
                state: real_state,
                conv: real_conv,
                ..
            } = state;
            if prompt && t >= 32 {
                let prepared =
                    self.prepare_inputs(layer, &proj, t, None, real_conv, prompt, stream)?;
                let mut gdp_out = DeviceBuf::<f32>::alloc(t * self.h * self.dv)?;
                self.apply_and_finish(
                    layer,
                    &proj,
                    &prepared,
                    t,
                    None,
                    real_state,
                    stream,
                    &mut gdp_out,
                )
            } else {
                self.core(
                    layer,
                    &proj.core_inputs(self.layer(layer)?),
                    Some(&proj.gate),
                    t,
                    None,
                    real_conv,
                    None,
                    real_state,
                    stream,
                )
                .and_then(|gated| self.output(layer, t, gated, stream))
            }
        };
        if result.is_ok() {
            state.version = state.version.wrapping_add(1);
        }
        result
    }

    /// Exact register-resident path shared by decode/verify checkers.  It keeps
    /// the Q8_1 dense projections and serial preparation so a long batch is
    /// bitwise equal to token-by-token decode.
    pub fn long_batch(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        t: usize,
        state: &mut GdpLayerState,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        self.long_batch_impl(layer, x, t, state, stream, false)
    }

    /// Prompt-only variant using WMMA dense projections and parallel
    /// preparation; the state recurrence is still the row-parallel register
    /// scan, so the order of the token loop is unchanged.
    pub fn long_batch_prompt(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        t: usize,
        state: &mut GdpLayerState,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        self.long_batch_impl(layer, x, t, state, stream, true)
    }

    /// Tentative multi-token verification.  Real state and conv stay untouched;
    /// the tentative state/conv are owned by the returned plan.
    pub fn prepare_verify(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        t: usize,
        state: &mut GdpLayerState,
        stream: &GpuStream,
    ) -> Result<GdpVerifyPlan, String> {
        let e = self.cfg.n_embd;
        if t == 0 || t > crate::nano_full::VERIFY_LIMIT || x.len() < t * e {
            return Err(format!(
                "GDP prepare_verify expects 1..={} tokens, got {t}",
                crate::nano_full::VERIFY_LIMIT
            ));
        }
        let x_q8 = self.quantize_q8_1(x, t, e, stream)?;
        self.prepare_verify_q8(layer, &x_q8, t, state, stream)
    }

    /// [`Self::prepare_verify`] for an input that is already Q8_1.
    pub fn prepare_verify_q8(
        &self,
        layer: usize,
        x_q8: &DeviceBuf<u8>,
        t: usize,
        state: &mut GdpLayerState,
        stream: &GpuStream,
    ) -> Result<GdpVerifyPlan, String> {
        if t == 0 || t > crate::nano_full::VERIFY_LIMIT {
            return Err(format!(
                "GDP prepare_verify expects 1..={} tokens, got {t}",
                crate::nano_full::VERIFY_LIMIT
            ));
        }
        let mut run = self.begin_run(layer, x_q8, t, None, stream)?;
        self.core_run(&mut run, state, true, stream)?;
        let updates = self.output_run(&mut run, stream)?;
        run.into_plan(updates)
    }

    /// Commit the accepted prefix of a verification plan to the real state.
    /// `k == 0` leaves state and conv untouched but still consumes the plan.
    /// The tentative `updates` in the plan are not changed.  This is not
    /// transactional: if a kernel fails after prep has written conv, state and
    /// conv can be partially advanced and the layer state must be reloaded.
    pub fn commit_verify_prefix(
        &self,
        layer: usize,
        plan: &mut GdpVerifyPlan,
        k: usize,
        state: &mut GdpLayerState,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if plan.committed {
            return Err("verification plan was already committed".into());
        }
        if state.version != plan.state_version {
            return Err(
                "verification plan was prepared for a different state; prepare a new plan".into(),
            );
        }
        if k > plan.tokens {
            return Err(format!(
                "commit prefix {k} exceeds verified token count {}",
                plan.tokens
            ));
        }
        if k == 0 {
            if let Some(s) = plan.scratch_state.take() {
                state.verify_state = Some(s);
            }
            if let Some(c) = plan.scratch_conv.take() {
                state.verify_conv = Some(c);
            }
            plan.committed = true;
            return Ok(());
        }
        if k == plan.tokens {
            if let Some(mut s) = plan.scratch_state.take() {
                std::mem::swap(&mut state.state, &mut s);
                state.verify_state = Some(s);
            }
            if let Some(mut c) = plan.scratch_conv.take() {
                std::mem::swap(&mut state.conv, &mut c);
                state.verify_conv = Some(c);
            }
            plan.committed = true;
            state.version = state.version.wrapping_add(1);
            return Ok(());
        }
        {
            let GdpVerifyPlan {
                q_raw,
                k_raw,
                v_raw,
                beta_lin,
                alpha_lin,
                ..
            } = plan;
            let GdpLayerState {
                state: real_state,
                conv: real_conv,
                ..
            } = state;
            let w = self.layer(layer)?;
            let inputs = gpu::GdpCoreInputs {
                q_raw,
                k_raw,
                v_raw,
                beta_lin,
                alpha_lin,
                conv_w: &w.conv_w,
                a: &w.a,
                dt_b: &w.dt_b,
            };
            self.core(layer, &inputs, None, k, None, real_conv, None, real_state, stream)?;
        }
        if let Some(s) = plan.scratch_state.take() {
            state.verify_state = Some(s);
        }
        if let Some(c) = plan.scratch_conv.take() {
            state.verify_conv = Some(c);
        }
        plan.committed = true;
        state.version = state.version.wrapping_add(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    const D: usize = 128;
    const DV: usize = 64;
    const R: usize = 3;

    /// Mirrors the CPU GDP recurrence for one head.  The GPU kernel splits a
    /// row across four threads, but the CPU formula row loop is the authority
    /// for the row-independence property used by that split.
    fn cpu_step_head(
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        beta: &[f32],
        g: f32,
        out: &mut [f32],
    ) {
        let decay = g.exp();
        for x in state.iter_mut() {
            *x *= decay;
        }
        let scale = 1.0 / (D as f32).sqrt();
        for step in 0..R {
            let kk = &k[step * D..(step + 1) * D];
            for j in 0..D {
                let mut dot = 0.0f32;
                for i in 0..D {
                    dot += state[j * D + i] * kk[i];
                }
                let value = if j < DV {
                    v[step * DV + j]
                } else {
                    0.0
                };
                let delta = (value - dot) * beta[step];
                for i in 0..D {
                    state[j * D + i] += kk[i] * delta;
                }
            }
            if step == R - 1 {
                for j in 0..DV {
                    let mut dot = 0.0f32;
                    for i in 0..D {
                        dot += state[j * D + i] * q[i];
                    }
                    out[j] = dot * scale;
                }
            }
        }
    }

    fn pattern(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed);
                ((v & 0xFFFF) as f32 / 32_768.0) - 1.0
            })
            .collect()
    }

    #[test]
    fn gdp_state_rows_are_independent() {
        let q = pattern(D, 1);
        let k = pattern(R * D, 2);
        let v = pattern(R * DV, 3);
        let beta = vec![0.25f32, 0.5, 0.75];
        let g = -0.3f32;
        let base_state = pattern(D * D, 4);

        let mut base = base_state.clone();
        let mut base_out = vec![0.0f32; DV];
        cpu_step_head(&mut base, &q, &k, &v, &beta, g, &mut base_out);

        for &row in &[5usize, 70] {
            let mut perturbed = base_state.clone();
            for i in 0..D {
                perturbed[row * D + i] += 0.25;
            }
            let mut out = vec![0.0f32; DV];
            cpu_step_head(&mut perturbed, &q, &k, &v, &beta, g, &mut out);

            for j in 0..D {
                let a = &base[j * D..(j + 1) * D];
                let b = &perturbed[j * D..(j + 1) * D];
                let same = a
                    .iter()
                    .zip(b.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits());
                if j == row {
                    assert!(!same, "the perturbed row {j} should change");
                } else {
                    assert!(same, "row {j} changed when row {row} was perturbed");
                }
            }
            for j in 0..DV {
                let same = base_out[j].to_bits() == out[j].to_bits();
                if j == row {
                    assert!(!same, "output row {j} should change");
                } else {
                    assert!(same, "output row {j} changed when row {row} was perturbed");
                }
            }
        }
    }
}
