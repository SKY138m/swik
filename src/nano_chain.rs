//! One MoE layer with attention, routed experts and shared expert side by side.
//!
//! The experts need the router's picks and the input from before the attention
//! block; the shared expert needs the output of that block.  So a layer is two
//! chains that meet only in the last stream update.  Each line below is one
//! ordinary launch and the launches that run beside it (see `gpu::beside`):
//!
//! | attention chain              | expert chain                    |
//! |------------------------------|---------------------------------|
//! | projections + latent down    | router, picks to host memory    |
//! | GDP core                     | Q8_K of the latent rows         |
//! | output projection            | experts up + activation         |
//! | stream update, FFN input     | experts down                    |
//! | shared expert up + activation| combine, norm                   |
//! | shared expert down + latent up (one launch)                    |
//! | stream update, inputs of the next layer                        |
//!
//! The host reads the picks while the GPU is still in the first three lines, so
//! it never waits with an empty queue.  Missed experts are copied on their own
//! stream meanwhile and computed after the shared expert.
//!
//! When every expert is in VRAM or in mapped RAM, the host does not take part at
//! all (`NanoMoeModel::begin_gpu_pass`) and all layers are queued at once:
//!
//! | attention chain              | expert chain                    |
//! |------------------------------|---------------------------------|
//! | projections + latent down    | router                          |
//! | GDP core                     | Q8_K, picks grouped by expert   |
//! | output projection            | missed up matrices from RAM     |
//! | stream update, FFN input     | experts up, missed down matrices|
//! | shared expert up + activation| experts down                    |
//! | shared expert down           | combine, norm                   |
//! | latent up                                                      |
//! | stream update, inputs of the next layer                        |

use crate::gpu::{self, Beside, DeviceBuf, GpuStream};
use crate::nano::config::NanoConfig;
use crate::nano_full::{
    NanoFullState, after_attention_tap, capture_tap_attn, layer_reads_tap, split_reads,
};
use crate::nano_gdp::{GdpVerifyPlan, NanoGdpModel};
use crate::mtp_profile;
use crate::nano_gpu::{NanoGpuModel, NanoNormed, NanoWrite};
use crate::nano_moe::NanoMoeModel;
use crate::nano_profile;
use crate::nano_sparse::NanoSparseModel;

/// Most tokens the sparse attention takes in one run of its kernels.
const SPARSE_RUN: usize = 16;

pub(crate) struct Chain<'a> {
    pub cfg: &'a NanoConfig,
    pub gpu: &'a NanoGpuModel,
    pub gdp: &'a NanoGdpModel,
    pub sparse: &'a NanoSparseModel,
    pub moe: &'a mut NanoMoeModel,
    pub state: &'a mut NanoFullState,
    /// Keep the GDP state and return a plan per layer.
    pub verify: bool,
    pub stream: &'a GpuStream,
    /// Optional DFlash target-tap buffer and the target layer ids.
    pub taps_buf: Option<&'a mut DeviceBuf<f32>>,
    pub tap_layers: Option<&'a [usize]>,
}

impl Chain<'_> {
    /// Run MoE layer `il` for `tokens` tokens.  `normed` holds the reads of
    /// [`layer_reads`]; the result holds those of the next layer.
    pub(crate) fn moe_layer(
        &mut self,
        il: usize,
        normed: Vec<NanoNormed>,
        streams: &mut DeviceBuf<f32>,
        tokens: usize,
    ) -> Result<(Vec<NanoNormed>, Option<GdpVerifyPlan>), String> {
        if self.verify {
            mtp_profile::note_moe_layer();
        }
        let stream = self.stream;
        let _beside = Beside::begin(stream);
        let (shortcut, attn_x) = split_reads(normed)?;
        capture_tap_attn(
            self.taps_buf.as_deref_mut(),
            self.tap_layers,
            il,
            &attn_x,
            tokens,
            self.cfg.n_embd,
            stream,
        )?;
        let shortcut = shortcut.ok_or_else(|| format!("layer {il}: missing MoE shortcut"))?;
        let gpu_pass = self.moe.gpu_pass_on();
        let host_begin_run = nano_profile::host_mark();
        let mut run = self.moe.begin_run(il, &shortcut, tokens, self.verify, stream)?;
        nano_profile::host_done("moe_begin_run", host_begin_run);

        let mut plan = None;
        let mut own = None;
        if self.cfg.is_gdp(il) {
            let gdp_state = self
                .state
                .gdp
                .get_mut(il)
                .and_then(|st| st.as_mut())
                .ok_or_else(|| format!("layer {il}: missing GDP state"))?;
            let host_latent_job = nano_profile::host_mark();
            let latent = self.moe.latent_job(&mut run, &shortcut)?;
            nano_profile::host_done("moe_latent_job", host_latent_job);
            gpu::beside_next(stream);
            let host_gdp_begin = nano_profile::host_mark();
            let mut attn = self.gdp.begin_run(il, &attn_x.q8, tokens, Some(latent), stream)?;
            nano_profile::host_done("moe_gdp_begin", host_gdp_begin);
            let host_gdp_core = nano_profile::host_mark();
            self.gdp.core_run(&mut attn, gdp_state, self.verify, stream)?;
            nano_profile::host_done("moe_gdp_core", host_gdp_core);
            gpu::beside_next(stream);
            let host_quant_latent = nano_profile::host_mark();
            self.moe.quant_latent(&mut run, stream)?;
            nano_profile::host_done("moe_quant_latent", host_quant_latent);
            if gpu_pass {
                gpu::beside_next(stream);
                let host_plan_experts = nano_profile::host_mark();
                self.moe.plan_experts(&mut run, stream)?;
                nano_profile::host_done("moe_plan_experts", host_plan_experts);
            }
            let host_gdp_output = nano_profile::host_mark();
            let out = self.gdp.output_run(&mut attn, stream)?;
            nano_profile::host_done("moe_gdp_output", host_gdp_output);
            if self.verify {
                plan = Some(attn.into_plan(out)?);
            } else {
                own = Some(out);
            }
            if gpu_pass {
                let host_fetch_planned = nano_profile::host_mark();
                self.moe.fetch_planned(&run, stream)?;
                nano_profile::host_done("moe_fetch_planned", host_fetch_planned);
            } else {
                self.moe.take_picks(&mut run, stream)?;
                self.moe.hits_up(&mut run, true, stream)?;
                self.moe.start_copies(&mut run)?;
            }
        } else {
            let cache = self
                .state
                .kv
                .layer_mut(il)
                .ok_or_else(|| format!("layer {il}: missing sparse KV cache"))?;
            let host_latent_job = nano_profile::host_mark();
            let latent = self.moe.latent_job(&mut run, &shortcut)?;
            nano_profile::host_done("moe_latent_job", host_latent_job);
            gpu::beside_next(stream);
            let host_quant_gemv = nano_profile::host_mark();
            gpu::quant_gemv_multi_f32(&mut [latent], tokens, Some(stream))?;
            nano_profile::host_done("moe_quant_gemv", host_quant_gemv);
            if tokens <= SPARSE_RUN {
                // Its first launch is the projection of `attn_x`.
                gpu::beside_next(stream);
            }
            let host_sparse_forward = nano_profile::host_mark();
            own = Some(self.sparse.forward_normed(il, &attn_x, tokens, cache, stream)?);
            nano_profile::host_done("moe_sparse_forward", host_sparse_forward);
            // Beside the output projection; the latent rows ended long before.
            gpu::beside_next(stream);
            let host_quant_latent = nano_profile::host_mark();
            self.moe.quant_latent(&mut run, stream)?;
            nano_profile::host_done("moe_quant_latent", host_quant_latent);
            if gpu_pass {
                gpu::beside_next(stream);
                let host_plan_experts = nano_profile::host_mark();
                self.moe.plan_experts(&mut run, stream)?;
                nano_profile::host_done("moe_plan_experts", host_plan_experts);
            } else {
                self.moe.take_picks(&mut run, stream)?;
                self.moe.start_copies(&mut run)?;
            }
        }

        let update = plan.as_ref().map(|p| &p.updates).or(own.as_ref()).ok_or("no attention update")?;
        let write = Some(NanoWrite::attn(il, update));
        let tap_layers = self.tap_layers.unwrap_or(&[]);
        let host_gpu_step = nano_profile::host_mark();
        let mut ffn =
            self.gpu
                .step(streams, write, &after_attention_tap(self.cfg, il, tap_layers), tokens, stream)?;
        nano_profile::host_done("moe_gpu_step", host_gpu_step);
        if gpu_pass {
            if self.cfg.is_gdp(il) {
                gpu::beside_next(stream);
                let host_planned_up = nano_profile::host_mark();
                self.moe.planned_up(&mut run, stream)?;
                nano_profile::host_done("moe_planned_up", host_planned_up);
            } else {
                let host_fetch_planned = nano_profile::host_mark();
                self.moe.fetch_planned(&run, stream)?;
                nano_profile::host_done("moe_fetch_planned", host_fetch_planned);
            }
        } else if !self.cfg.is_gdp(il) {
            // The latent rows were quantized one launch later than above.
            self.moe.hits_up(&mut run, true, stream)?;
        } else {
            self.moe.hits_down(&mut run, true, stream)?;
        }
        let ffn_x = ffn.pop().ok_or("missing FFN input")?;
        let host_finish = nano_profile::host_mark();
        let update = if gpu_pass {
            self.moe.finish_planned(self.gpu, run, &ffn_x.q8, stream)?
        } else {
            self.moe.finish_run(self.gpu, run, &ffn_x.q8, stream)?.0
        };
        nano_profile::host_done(
            if gpu_pass { "moe_finish_planned" } else { "moe_finish_run" },
            host_finish,
        );
        let write = Some(NanoWrite::ffn(il, &update));
        let host_gpu_step = nano_profile::host_mark();
        let next = self.gpu.step(
            streams,
            write,
            &layer_reads_tap(self.cfg, il + 1, tap_layers),
            tokens,
            stream,
        )?;
        nano_profile::host_done("moe_gpu_step", host_gpu_step);
        Ok((next, plan))
    }
}
