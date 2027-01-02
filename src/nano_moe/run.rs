//! The routed-expert half of a MoE layer in steps, so that `nano_chain.rs` can
//! queue each step beside the attention kernels.
//!
//! One token and a verify batch take the same steps with the same kernels.
//! They differ in where a missed expert goes: a decoded token's experts move
//! into VRAM slots, those of a verify batch mostly pass through scratch slots.

use super::*;
use crate::gpu::{CombineWeights, ExpertItems, ExpertMatrix, HostMail, HostPicks};
use crate::mtp_profile;
use crate::warehouse::{GpuPromotion, SLOT_REBALANCE_BUDGET};

/// Router buffers and copy events for up to `tokens` tokens per batch.
pub(super) struct PickBufs {
    tokens: usize,
    used: usize,
    scratch: gpu::RouterScratch,
    ids_dev: DeviceBuf<u32>,
    probs_dev: DeviceBuf<f32>,
    /// Expert ids, then probabilities, written by the router kernel.
    mail: HostMail,
    copied: GpuEvent,
    copied_late: GpuEvent,
}

impl PickBufs {
    pub(super) fn new(
        tokens: usize,
        used: usize,
        n_expert: usize,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let cap = tokens * used;
        Ok(Self {
            tokens,
            used,
            scratch: gpu::RouterScratch::new(tokens, n_expert, Some(stream))?,
            ids_dev: DeviceBuf::alloc(cap)?,
            probs_dev: DeviceBuf::alloc(cap)?,
            mail: HostMail::new(cap * 8)?,
            copied: GpuEvent::new()?,
            copied_late: GpuEvent::new()?,
        })
    }

    /// Env-gated route-prediction hook: wait for the router result and read it.
    pub(super) fn route_router_ids(
        &mut self,
        used: usize,
        stream: &GpuStream,
    ) -> Result<Vec<u32>, String> {
        self.mail.wait(stream)?;
        Ok(self.mail.values::<u32>(0, used).to_vec())
    }
}

/// Missed experts of one pass whose copies from RAM are queued.
struct RamPass {
    ram: VerifyGroupSubset,
    ssd: VerifyGroupSubset,
    ptrs: Vec<u64>,
    scratch_used: usize,
}

/// A forward pass whose layers the GPU runs without waiting for the host: it
/// groups the picks itself and reads missed experts from RAM.  The host looks
/// at the picks once the pass has ended.
#[derive(Default)]
pub(super) struct GpuPass {
    pub(super) on: bool,
    verify: bool,
    tokens: usize,
    /// Room of each mail, and one mail per layer: expert ids, probabilities.
    mail_tokens: usize,
    mails: Vec<HostMail>,
    /// Copies missed experts beside the pass; the inner None: the system runs
    /// one stream at a time.
    fetch: Option<Option<gpu::PassFetch>>,
    /// This pass uses it.
    fetching: bool,
    /// Each MoE layer has its own scratch region, so promotions can read the
    /// missed experts back from VRAM after the pass.
    per_layer_scratch: bool,
    /// Done once the experts that the last pass moved are in their slots.
    promoted: Option<GpuEvent>,
    /// Nothing has waited for `promoted` on the host yet.
    pub(super) promoting: bool,
}

impl GpuPass {
    /// Env-gated route-prediction hook: wait for one layer's router result.
    pub(super) fn route_router_ids(
        &mut self,
        layer: usize,
        used: usize,
        stream: &GpuStream,
    ) -> Result<Vec<u32>, String> {
        let mail = self
            .mails
            .get_mut(layer)
            .ok_or_else(|| format!("route-predict: no mail for layer {layer}"))?;
        mail.wait(stream)?;
        Ok(mail.values::<u32>(0, used).to_vec())
    }
}

/// One MoE layer in flight.
pub(crate) struct MoeRun {
    layer: usize,
    tokens: usize,
    verify: bool,
    /// Synchronize around the copies and fill `times`.
    pub(crate) measure: bool,
    pub(crate) times: MoeTimings,
    latent: DeviceBuf<f32>,
    q8_latent: DeviceBuf<u8>,
    /// Expert outputs `[tokens * used][d]`.
    down: DeviceBuf<f32>,
    ids: Vec<u32>,
    weights: Vec<f32>,
    all_ids: Vec<u32>,
    hit: VerifyGroupSubset,
    hit_base: Vec<u64>,
    hit_act: Option<DeviceBuf<u8>>,
    miss: VerifyGroupSubset,
    cpu_miss: VerifyGroupSubset,
    /// `cpu_miss` running on the CPU helper; dropping it waits for the helper.
    cpu_ticket: Option<CpuTicket>,
    first_pass: Option<RamPass>,
    copies_queued: bool,
    plan: Option<gpu::ExpertPlan>,
}

fn item_numbers(n: usize) -> Vec<u32> {
    (0..n as u32).collect()
}

impl NanoMoeModel {
    /// True when a decoded token may use [`MoeRun`]: no CPU overlap, captured
    /// graph or diagnostic replaces the plain GPU path.
    pub(crate) fn runs_on_gpu_only(&self, layer: usize) -> bool {
        !self.overlap_enabled()
            && self.cpu_experts.is_none()
            && !self.force_resident
            && self.expert_graphs.get(layer).is_none_or(|g| g.is_none())
    }

    fn pick_bufs(&mut self, verify: bool, stream: &GpuStream) -> Result<&mut PickBufs, String> {
        if verify {
            self.ensure_verify_runtime(stream)?;
            return self.verify.as_mut().map(|v| &mut v.picks).ok_or("verify buffers are missing".into());
        }
        Ok(&mut self.decode_picks)
    }

    fn matrices(&self, layer: usize) -> Result<(&NanoMoeLayer, ExpertMatrix, ExpertMatrix), String> {
        let l = self
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .ok_or_else(|| format!("layer {layer} is not a MoE layer"))?;
        let (d, f) = (self.cfg.moe_latent_size, self.cfg.n_ff_exp[layer]);
        let up = ExpertMatrix {
            ggml_type: l.up_dtype.to_u32(),
            block_bytes: l.up_dtype.type_size_bytes(),
            offset: 0,
            rows: f,
            cols: d,
        };
        let down = ExpertMatrix {
            ggml_type: l.down_dtype.to_u32(),
            block_bytes: l.down_dtype.type_size_bytes(),
            offset: l.down_offset,
            rows: d,
            cols: f,
        };
        Ok((l, up, down))
    }

    /// Launch the router; its picks go straight to host memory.
    pub(crate) fn begin_run(
        &mut self,
        layer: usize,
        shortcut: &NanoNormed,
        tokens: usize,
        verify: bool,
        stream: &GpuStream,
    ) -> Result<MoeRun, String> {
        let (used, d) = (self.cfg.n_expert_used, self.cfg.moe_latent_size);
        let bias_on_logits = self.cfg.router_bias_on_logits;
        self.matrices(layer)?;
        let cap = self.pick_bufs(verify, stream)?.tokens;
        if tokens == 0 || tokens > cap {
            return Err(format!("a MoE batch takes 1..={cap} tokens, got {tokens}"));
        }
        let l = self.layers[layer].as_ref().unwrap();
        let p = match self.verify.as_mut() {
            Some(v) if verify => &mut v.picks,
            _ => &mut self.decode_picks,
        };
        let pass = &mut self.gpu_pass;
        let (mail, room) = if pass.on {
            (pass.mails.get_mut(layer).ok_or("layer has no mail")?, pass.mail_tokens)
        } else {
            (&mut p.mail, p.tokens)
        };
        let (flag, value) = mail.next();
        let marks = match pass.fetch.as_mut() {
            Some(Some(f)) if pass.on && pass.fetching => Some(f.marks(layer)?),
            _ => None,
        };
        let host = HostPicks {
            ids: mail.device_at(0) as *mut u32,
            probs: mail.device_at(room * p.used * 4) as *mut f32,
            flag,
            value,
            picked: marks.map_or(std::ptr::null_mut(), |m| m.picked),
            pass: marks.map_or(0, |m| m.pass),
        };
        gpu::nano_router_flagged_f32(
            shortcut.f32()?,
            &l.gate,
            &l.bias,
            &mut p.scratch,
            &mut p.probs_dev,
            &mut p.ids_dev,
            host,
            tokens,
            used,
            bias_on_logits,
            Some(stream),
        )?;
        if pass.on && pass.fetching && !verify && tokens == 1 {
            if let (Some(prefetch), Some(Some(fetch))) = (self.prefetch.as_mut(), pass.fetch.as_mut())
            {
                prefetch.predict(layer, shortcut, &self.layers, fetch, stream)?;
            }
        }
        self.route_predict_after_router(layer, shortcut, tokens, verify, stream)?;
        Ok(MoeRun {
            layer,
            tokens,
            verify,
            measure: false,
            times: MoeTimings::default(),
            latent: DeviceBuf::alloc(tokens * d)?,
            q8_latent: DeviceBuf::alloc(tokens * d / 256 * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?,
            down: DeviceBuf::alloc(tokens * used * d)?,
            ids: Vec::new(),
            weights: Vec::new(),
            all_ids: Vec::new(),
            hit: VerifyGroupSubset::default(),
            hit_base: Vec::new(),
            hit_act: None,
            miss: VerifyGroupSubset::default(),
            cpu_miss: VerifyGroupSubset::default(),
            cpu_ticket: None,
            first_pass: None,
            copies_queued: false,
            plan: None,
        })
    }

    /// The latent projection, to be launched with other products.
    pub(crate) fn latent_job<'a>(
        &'a self,
        run: &'a mut MoeRun,
        shortcut: &'a NanoNormed,
    ) -> Result<gpu::QuantGemv<'a>, String> {
        let l = self.layers[run.layer].as_ref().ok_or("layer has no experts")?;
        Ok(gemv_job((&shortcut.q8, &l.latent_down, &mut run.latent)))
    }

    /// Q8_K rows of the latent projection, and a host copy when the CPU may
    /// compute some experts.  The first launch keeps the caller's `beside`.
    pub(crate) fn quant_latent(&mut self, run: &mut MoeRun, stream: &GpuStream) -> Result<(), String> {
        let n = run.latent.len();
        gpu::nano_q8k_f32(&run.latent, &mut run.q8_latent, n / 256, Some(stream))?;
        if run.verify && self.verify_cpu.is_some() {
            let v = self.verify.as_mut().ok_or("verify buffers are missing")?;
            gpu::beside_next(stream);
            gpu::publish_f32(&run.latent, n, &mut v.cpu_latent, stream)?;
        }
        Ok(())
    }

    /// Wait for the router and sort its picks into resident experts and misses.
    pub(crate) fn take_picks(&mut self, run: &mut MoeRun, stream: &GpuStream) -> Result<(), String> {
        let t = Instant::now();
        let cfg = &self.cfg;
        let n = run.tokens * cfg.n_expert_used;
        let p = match self.verify.as_mut() {
            Some(v) if run.verify => &mut v.picks,
            _ => &mut self.decode_picks,
        };
        let wait_mark = mtp_profile::span_begin(stream, mtp_profile::SpanKind::RouterWait);
        let wait_result = p.mail.wait(stream);
        mtp_profile::span_end(wait_mark, stream, 0);
        wait_result?;
        let waited = t.elapsed().as_secs_f64();
        nano_profile::note_host("router_wait", waited);
        run.times.router_s += waited;
        run.ids = p.mail.values::<u32>(0, n).to_vec();
        let groups = group_verify_experts(
            &run.ids,
            p.mail.values::<f32>(p.tokens * p.used * 4, n),
            run.tokens,
            cfg.n_expert_used,
            cfg.n_expert,
            cfg.expert_weights_norm,
            cfg.expert_weights_scale,
        )?;
        if let Some(v) = self.verify.as_mut().filter(|_| run.verify) {
            v.prof_router_wait_s += waited;
            if verify_profile_enabled() {
                v.prof_verify_layers += 1;
                v.prof_verify_tokens += run.tokens as u64;
                v.prof_union_experts += groups.group_expert_ids.len() as u64;
            }
        }
        let layer = run.layer as u32;
        (run.hit, run.miss) =
            split_verify_groups_by_residency(&groups, |id| self.warehouse.vram_addr(layer, id).is_some());
        run.hit_base = self.addresses(layer, &run.hit)?;
        run.weights = groups.combine_weights;
        run.all_ids = groups.group_expert_ids;
        Ok(())
    }

    fn addresses(&self, layer: u32, part: &VerifyGroupSubset) -> Result<Vec<u64>, String> {
        part.group_expert_ids
            .iter()
            .map(|&id| {
                self.warehouse
                    .vram_addr(layer, id)
                    .ok_or_else(|| format!("layer {layer} expert {id} is not in VRAM"))
            })
            .collect()
    }

    fn launch_up(
        &self,
        run: &MoeRun,
        part: &VerifyGroupSubset,
        base: &[u64],
        beside: bool,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<u8>, String> {
        let (_, up, _) = self.matrices(run.layer)?;
        let n = part.item_token.len();
        let mut act = DeviceBuf::alloc(n * up.rows / 256 * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
        let slots = item_numbers(n);
        let items =
            ExpertItems { base, counts: &part.group_counts, rows: &part.item_token, slots: &slots };
        nano_profile::span_begin("moe_expert_up", stream);
        let profile_mark = mtp_profile::span_begin(stream, mtp_profile::SpanKind::Expert);
        let result = gpu::expert_up_act(&run.q8_latent, &mut act, up, items, beside, stream);
        mtp_profile::span_end(profile_mark, stream, 0);
        result?;
        nano_profile::span_end(stream);
        Ok(act)
    }

    fn launch_down(
        &self,
        layer: usize,
        act: &DeviceBuf<u8>,
        out: &mut DeviceBuf<f32>,
        part: &VerifyGroupSubset,
        base: &[u64],
        beside: bool,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let (_, _, down) = self.matrices(layer)?;
        let rows = item_numbers(part.item_token.len());
        let items =
            ExpertItems { base, counts: &part.group_counts, rows: &rows, slots: &part.item_out_slot };
        nano_profile::span_begin("moe_expert_down", stream);
        let profile_mark = mtp_profile::span_begin(stream, mtp_profile::SpanKind::Expert);
        let result = gpu::expert_down(act, out, down, items, beside, stream);
        mtp_profile::span_end(profile_mark, stream, 0);
        result?;
        nano_profile::span_end(stream);
        Ok(())
    }

    /// First half of the resident experts.
    pub(crate) fn hits_up(&self, run: &mut MoeRun, beside: bool, stream: &GpuStream) -> Result<(), String> {
        if !run.hit_base.is_empty() {
            run.hit_act = Some(self.launch_up(run, &run.hit, &run.hit_base, beside, stream)?);
        }
        Ok(())
    }

    /// Second half of the resident experts.
    pub(crate) fn hits_down(&self, run: &mut MoeRun, beside: bool, stream: &GpuStream) -> Result<(), String> {
        if let Some(act) = run.hit_act.take() {
            self.launch_down(run.layer, &act, &mut run.down, &run.hit, &run.hit_base, beside, stream)?;
        }
        Ok(())
    }

    /// Count the selection and queue the copies that need no SSD read.  They
    /// run on their own stream beside the compute kernels: the picks of this
    /// layer prove that every earlier reader of its slots has ended.
    pub(crate) fn start_copies(&mut self, run: &mut MoeRun) -> Result<(), String> {
        let t = Instant::now();
        let layer = run.layer as u32;
        if run.verify {
            if mtp_profile::enabled() {
                let has_ssd = run.miss.group_expert_ids.iter().any(|&id| {
                    self.warehouse.is_ram_resident(layer, id) != Some(true)
                });
                mtp_profile::note_ssd_miss(has_ssd);
            }
            self.init_verify_scratch();
            let v = self.verify.as_ref().ok_or("verify buffers are missing")?;
            let n_miss = run.miss.group_expert_ids.len();
            if v.scratch_slots.is_some() && (n_miss <= v.scratch_cap || self.verify_tokens > 8) {
                let miss = std::mem::take(&mut run.miss);
                (run.cpu_miss, run.miss) = self.split_cpu_misses(run.layer, &run.all_ids, miss);
                let first = run.miss.passes(self.verify.as_ref().unwrap().scratch_cap).swap_remove(0);
                run.first_pass = Some(self.queue_ram_pass(run, &first, true)?);
                run.cpu_ticket = self.start_cpu_misses(run.layer, &run.cpu_miss, run.tokens)?;
            }
        } else {
            let in_ram = |id| self.warehouse.is_ram_or_vram_resident(layer, id) == Some(true);
            if run.miss.group_expert_ids.iter().all(|&id| in_ram(id)) {
                self.load_slots(run)?;
            }
        }
        nano_profile::note_host("ensure_experts", t.elapsed().as_secs_f64());
        Ok(())
    }

    /// Move the missed experts of a run into VRAM slots.
    fn load_slots(&mut self, run: &mut MoeRun) -> Result<(), String> {
        let layer = run.layer as u32;
        let stream = Some(&self.router_stream);
        if run.verify {
            let per_token: Vec<&[u32]> = run.ids.chunks(self.cfg.n_expert_used).collect();
            self.warehouse.ensure_experts_verify_batch(layer, &run.all_ids, &per_token, stream)?;
        } else {
            self.warehouse.ensure_experts_nosync(layer, &run.ids, stream)?;
        }
        if !run.miss.group_expert_ids.is_empty() {
            let p = match self.verify.as_ref() {
                Some(v) if run.verify => &v.picks,
                _ => &self.decode_picks,
            };
            p.copied.record(stream)?;
            self.copies_open = true;
        }
        run.copies_queued = true;
        Ok(())
    }

    fn queue_ram_pass(
        &mut self,
        run: &MoeRun,
        miss: &VerifyGroupSubset,
        first: bool,
    ) -> Result<RamPass, String> {
        let t = Instant::now();
        let layer = run.layer as u32;
        let (ram, ssd) = split_verify_subset_by_residency(miss, |id| {
            self.warehouse.is_ram_or_vram_resident(layer, id).unwrap_or(false)
        });
        let v = self.verify.as_mut().ok_or("verify buffers are missing")?;
        let base = v.scratch_slots.as_ref().ok_or("verify scratch is missing")?.device_ptr() as u64;
        // Selections are recorded once per batch.
        let per_token: Vec<&[u32]> =
            if first { run.ids.chunks(self.cfg.n_expert_used).collect() } else { Vec::new() };
        let copy_mark = mtp_profile::span_begin(&self.router_stream, mtp_profile::SpanKind::Copy);
        let copy_result = self.warehouse.ensure_experts_verify_ram(
            layer,
            &run.all_ids,
            &per_token,
            &promotable(&ram),
            base,
            v.scratch_stride,
            v.scratch_cap,
            Some(&self.router_stream),
        );
        mtp_profile::span_end(copy_mark, &self.router_stream, 0);
        let (ptrs, scratch_used) = copy_result?;
        if !ram.group_expert_ids.is_empty() {
            v.picks.copied.record(Some(&self.router_stream))?;
        }
        v.prof_ensure_host_s += t.elapsed().as_secs_f64();
        v.prof_miss_groups += miss.group_expert_ids.len() as u64;
        v.prof_miss_items += miss.item_token.len() as u64;
        Ok(RamPass { ram, ssd, ptrs, scratch_used })
    }

    /// Both halves of missed experts once `late` or `copied` has passed.
    fn launch_missed(
        &mut self,
        run: &mut MoeRun,
        part: &VerifyGroupSubset,
        base: &[u64],
        late: bool,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if part.group_expert_ids.is_empty() {
            return Ok(());
        }
        let p = match self.verify.as_ref() {
            Some(v) if run.verify => &v.picks,
            _ => &self.decode_picks,
        };
        let copied = if late { &p.copied_late } else { &p.copied };
        if run.measure {
            let t = Instant::now();
            copied.synchronize()?;
            run.times.copy_s += t.elapsed().as_secs_f64();
        }
        if !copied.is_complete()? {
            let wait_mark = mtp_profile::span_begin(stream, mtp_profile::SpanKind::CopyWait);
            let wait_result = copied.wait_on_stream(stream);
            mtp_profile::span_end(wait_mark, stream, 0);
            wait_result?;
        }
        let act = self.launch_up(run, part, base, true, stream)?;
        self.launch_down(run.layer, &act, &mut run.down, part, base, false, stream)
    }

    fn run_misses(&mut self, run: &mut MoeRun, stream: &GpuStream) -> Result<(), String> {
        let layer = run.layer as u32;
        if run.miss.group_expert_ids.is_empty() && run.cpu_miss.group_expert_ids.is_empty() {
            return Ok(());
        }
        let Some(first) = run.first_pass.take() else {
            if !run.copies_queued {
                // SSD reads block here, after everything independent was queued.
                let t = Instant::now();
                self.load_slots(run)?;
                let host_s = t.elapsed().as_secs_f64();
                run.times.copy_s += host_s;
                if let Some(v) = self.verify.as_mut().filter(|_| run.verify) {
                    v.prof_ensure_host_s += host_s;
                    v.prof_miss_groups += run.miss.group_expert_ids.len() as u64;
                    v.prof_miss_items += run.miss.item_token.len() as u64;
                }
            }
            let miss = std::mem::take(&mut run.miss);
            let base = self.addresses(layer, &miss)?;
            return self.launch_missed(run, &miss, &base, false, stream);
        };
        let miss = std::mem::take(&mut run.miss);
        let mut pass = first;
        let cap = self.verify.as_ref().map_or(1, |v| v.scratch_cap);
        let parts = miss.passes(cap);
        for (i, part) in parts.iter().enumerate() {
            if i > 0 {
                // More misses than scratch slots (long batches only): the GPU
                // finishes one pass before its slots are reused.
                stream.sync()?;
                pass = self.queue_ram_pass(run, part, false)?;
            }
            self.launch_missed(run, &pass.ram, &pass.ptrs, false, stream)?;
            if i == 0 {
                // The helper's job is collected after the SSD reads below.
                if run.cpu_ticket.is_none() && !run.cpu_miss.group_expert_ids.is_empty() {
                    let cpu_miss = std::mem::take(&mut run.cpu_miss);
                    self.compute_cpu_misses(run.layer, &cpu_miss, run.tokens, &mut run.down, stream)?;
                }
            }
            // NVMe reads while the GPU computes the experts above.
            let t = Instant::now();
            let v = self.verify.as_mut().ok_or("verify buffers are missing")?;
            let base = v.scratch_slots.as_ref().ok_or("verify scratch is missing")?.device_ptr() as u64;
            let copy_mark =
                mtp_profile::span_begin(&self.router_stream, mtp_profile::SpanKind::Copy);
            let copy_result = self.warehouse.ensure_experts_verify_ssd(
                layer,
                &run.all_ids,
                &promotable(&pass.ssd),
                base,
                v.scratch_stride,
                v.scratch_cap,
                pass.scratch_used,
                Some(&self.router_stream),
            );
            mtp_profile::span_end(copy_mark, &self.router_stream, 0);
            let ptrs = copy_result?;
            v.prof_ensure_host_s += t.elapsed().as_secs_f64();
            if !pass.ssd.group_expert_ids.is_empty() {
                v.picks.copied_late.record(Some(&self.router_stream))?;
            }
            self.launch_missed(run, &pass.ssd, &ptrs, true, stream)?;
        }
        if let Some(ticket) = run.cpu_ticket.take() {
            let cpu_miss = std::mem::take(&mut run.cpu_miss);
            self.finish_cpu_misses(ticket, &cpu_miss, &mut run.down, stream)?;
        }
        Ok(())
    }

    /// Shared expert, missed experts, combination and latent up projection.
    pub(crate) fn finish_run(
        &mut self,
        gpu: &NanoGpuModel,
        mut run: MoeRun,
        x_shared_q8: &DeviceBuf<u8>,
        stream: &GpuStream,
    ) -> Result<(NanoUpdate, MoeTimings), String> {
        let (d, used, tokens) = (self.cfg.moe_latent_size, self.cfg.n_expert_used, run.tokens);
        let f = self.cfg.n_ff_exp[run.layer];
        let shared = gpu.moe_weights(run.layer)?;
        let mut shared_act = DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(tokens * f))?;
        nano_profile::span_begin("moe_shared_up", stream);
        gpu::quant_gemv_act_q8_1(
            x_shared_q8,
            &shared.up_shared.data,
            shared.up_shared.exec_type,
            &mut shared_act,
            tokens,
            shared.up_shared.rows,
            shared.up_shared.cols,
            stream,
        )?;
        nano_profile::span_end(stream);

        // Hits whose up projection ran beside the last stream update; the
        // combination then waits one launch more.
        let hits_late = run.hit_act.is_some();
        self.hits_down(&mut run, true, stream)?;

        let no_miss = run.miss.group_expert_ids.is_empty() && run.cpu_miss.group_expert_ids.is_empty();
        let mut shared_out = None;
        if !no_miss || hits_late {
            shared_out = Some(quant_matmul_from_q8(&shared_act, &shared.down_shared, tokens, stream)?);
            self.run_misses(&mut run, stream)?;
        }
        if no_miss {
            gpu::beside_next(stream);
        }
        let l = self.layers[run.layer].as_ref().ok_or("layer has no experts")?;
        let mut routed_q8 = DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(tokens * d))?;
        nano_profile::span_begin("moe_combine_norm", stream);
        gpu::nano_combine_norm_q8(
            &run.down,
            None,
            CombineWeights::Host(&run.weights),
            &l.routed_norm,
            &mut routed_q8,
            tokens,
            used,
            d,
            self.cfg.rms_eps,
            Some(stream),
        )?;
        nano_profile::span_end(stream);
        nano_profile::span_begin("moe_out", stream);
        let (a, b) = match shared_out {
            Some(a) => (a, quant_matmul_from_q8(&routed_q8, &l.latent_up, tokens, stream)?),
            None => quant_matmul_pair_from_q8(
                (&shared_act, &shared.down_shared),
                (&routed_q8, &l.latent_up),
                tokens,
                stream,
            )?,
        };
        nano_profile::span_end(stream);
        Ok((NanoUpdate { a: a.into(), b: Some(b.into()) }, run.times))
    }

    /// End what the last forward pass left running.  Everything that moves
    /// experts or starts another pass comes after this.
    pub(crate) fn start_pass(&mut self) -> Result<(), String> {
        self.warehouse.ensure_copy_ok()?;
        self.gpu_pass.on = false;
        self.settle_copies()
    }

    /// Env-gated profiler hook: record the verify origins on the compute and
    /// copy streams.  No synchronization is performed.
    pub(crate) fn mtp_profile_verify_begin(&self, stream: &GpuStream) {
        mtp_profile::verify_begin(stream, &self.router_stream);
    }

    /// Env-gated profiler hook: record the verify-end compute event.
    pub(crate) fn mtp_profile_verify_end(&self, stream: &GpuStream) {
        mtp_profile::verify_end(stream);
    }

    /// Let the GPU run the next pass alone, if it can reach every expert.
    /// Call [`Self::start_pass`] first and [`Self::finish_gpu_pass`] after.
    pub(crate) fn begin_gpu_pass(
        &mut self,
        tokens: usize,
        verify: bool,
        stream: &GpuStream,
    ) -> Result<bool, String> {
        let pass = self.try_begin_gpu_pass(tokens, verify, stream);
        if !matches!(pass, Ok(true)) {
            // The ordinary path is about to use the slots and tables.  Let any
            // previous token's promotion copies finish first.
            self.wait_promotions()?;
        }
        pass
    }

    /// Wait on the host for the promotion copies of the last pass.
    pub(crate) fn wait_promotions(&mut self) -> Result<(), String> {
        self.warehouse.ensure_copy_ok()?;
        if self.gpu_pass.promoting {
            self.warehouse
                .sync_copies(&self.router_stream, "promotion or slot-move copy sync failed")?;
            self.gpu_pass.promoting = false;
        }
        Ok(())
    }

    /// A pass that returns an error while copies are still pending must not
    /// let a later successful sync make the caller trust that state.
    pub(crate) fn note_pass_error(&mut self, context: &str) {
        if self.gpu_pass.promoting || self.copies_open {
            self.warehouse.fail_closed(
                context,
                "copy completion was not confirmed before the error",
            );
        }
    }

    fn try_begin_gpu_pass(
        &mut self,
        tokens: usize,
        verify: bool,
        stream: &GpuStream,
    ) -> Result<bool, String> {
        let layers = self.layers.len();
        let plain = self.verify_cpu.is_none()
            && (0..layers).all(|il| self.runs_on_gpu_only(il));
        let used = self.cfg.n_expert_used;
        if !plain || tokens * used > gpu::PLAN_ITEMS {
            note_gpu_pass_declined("cpu path or batch too wide");
            return Ok(false);
        }
        self.ensure_verify_runtime(stream)?;
        self.init_verify_scratch();
        if self.verify.as_ref().is_none_or(|v| v.scratch_slots.is_none()) {
            note_gpu_pass_declined("no VRAM for the miss scratch");
            return Ok(false);
        }
        let host_refresh = nano_profile::host_mark();
        let refreshed = self.warehouse.refresh_gpu_table(!self.gpu_pass.promoting)?;
        nano_profile::host_done("refresh_gpu_table", host_refresh);
        if !refreshed {
            note_gpu_pass_declined("an expert is in neither VRAM nor RAM");
            return Ok(false);
        }
        let per_layer_scratch = !verify
            && tokens == 1
            && used <= gpu::PLAN_COPIES
            && self.verify.as_ref().is_some_and(|v| v.scratch_per_layer);
        let pass = &mut self.gpu_pass;
        if pass.mails.len() != layers || pass.mail_tokens < self.verify_tokens {
            pass.mail_tokens = self.verify_tokens;
            pass.mails = (0..layers)
                .map(|_| HostMail::new(self.verify_tokens * used * 8))
                .collect::<Result<_, _>>()?;
        }
        (pass.on, pass.verify, pass.tokens) = (true, verify, tokens);
        pass.fetching = false;
        pass.per_layer_scratch = per_layer_scratch;
        if pass.fetch.is_none() {
            pass.fetch = Some(gpu::PassFetch::new(stream)?);
        }
        // The streams wait before their kernels start.  A kernel that polls for
        // the copies can keep them from running: Windows may hold one stream
        // back until the kernel of the other has ended.
        if let Some(event) = pass.promoted.as_ref().filter(|_| pass.promoting) {
            event.wait_on_stream(stream)?;
        }
        if self.gpu_pass.fetch.as_ref().is_some_and(|f| f.is_some()) {
            let host_pass_fetch = nano_profile::host_mark();
            let homes = (0..layers)
                .map(|il| {
                    let moe = self.layers[il].is_some();
                    moe.then(|| self.warehouse.expert_homes(il as u32)).transpose()
                })
                .collect::<Result<Vec<_>, _>>()?;
            let scratch = (0..layers)
                .map(|il| {
                    if self.layers[il].is_some() {
                        self.plan_scratch(il, per_layer_scratch)
                    } else {
                        Ok(gpu::ScratchSlots { base: 0, stride: 0, count: 0 })
                    }
                })
                .collect::<Result<Vec<_>, String>>()?;
            let v = self.verify.as_ref().ok_or("verify buffers are missing")?;
            let pre = match self.prefetch.as_mut() {
                Some(prefetch) if !verify && tokens == 1 => prefetch.pass_args(v.scratch_stride)?,
                _ => gpu::Prefetch::default(),
            };
            let p = if verify { &v.picks } else { &self.decode_picks };
            let spec = (verify && self.spec_miss.applies(tokens))
                .then_some((&p.probs_dev, used, self.spec_miss));
            let pass = &mut self.gpu_pass;
            let after = pass.promoted.as_ref().filter(|_| pass.promoting);
            if let Some(Some(fetch)) = pass.fetch.as_mut() {
                pass.fetching =
                    fetch.launch(&p.ids_dev, tokens * used, &homes, &scratch, after, spec, pre)?;
                if !pass.fetching {
                    pass.per_layer_scratch = false;
                }
            }
            nano_profile::host_done("pass_fetch_launch", host_pass_fetch);
        } else {
            self.gpu_pass.per_layer_scratch = false;
        }
        Ok(true)
    }

    /// VRAM slots for the missed experts of the layer that runs.  With
    /// `per_layer`, every MoE layer owns one region large enough for the
    /// misses of a single token.
    fn plan_scratch(&self, layer: usize, per_layer: bool) -> Result<gpu::ScratchSlots, String> {
        let v = self.verify.as_ref().ok_or("verify buffers are missing")?;
        let slots = v.scratch_slots.as_ref().ok_or("verify scratch is missing")?;
        let base = slots.device_ptr() as u64;
        if !per_layer {
            return Ok(gpu::ScratchSlots {
                base,
                stride: v.scratch_stride,
                count: v.scratch_cap,
            });
        }
        if !v.scratch_per_layer || layer >= self.layers.len() || self.layers[layer].is_none() {
            return Err("expert scratch region is not available".into());
        }
        let region = self.layers.iter().take(layer).filter(|l| l.is_some()).count();
        let count = self.cfg.n_expert_used.min(gpu::PLAN_COPIES);
        let offset = region
            .checked_mul(count)
            .and_then(|n| n.checked_mul(v.scratch_stride))
            .ok_or("expert scratch offset overflow")?;
        Ok(gpu::ScratchSlots {
            base: base + offset as u64,
            stride: v.scratch_stride,
            count,
        })
    }

    /// The counters of the copy kernel, if it ever ran.
    pub(super) fn gpu_pass_stats(&self) -> Result<Option<gpu::PrefetchStats>, String> {
        match &self.gpu_pass.fetch {
            Some(Some(fetch)) => fetch.stats().map(Some),
            _ => Ok(None),
        }
    }

    pub(super) fn gpu_pass_counts(&self) -> (u64, u64) {
        match &self.gpu_pass.fetch {
            Some(Some(fetch)) => fetch.pass_counts(),
            _ => (0, 0),
        }
    }

    pub(crate) fn gpu_pass_on(&self) -> bool {
        self.gpu_pass.on
    }

    /// Group the picks on the GPU.  May run beside anything but the router.
    pub(crate) fn plan_experts(&mut self, run: &mut MoeRun, stream: &GpuStream) -> Result<(), String> {
        let scratch = if self.gpu_pass.fetching {
            self.plan_scratch(run.layer, self.gpu_pass.per_layer_scratch)?
        } else {
            gpu::ScratchSlots { base: 0, stride: 0, count: 0 }
        };
        let marks = match self.gpu_pass.fetch.as_mut() {
            Some(Some(f)) if self.gpu_pass.fetching => Some(f.marks(run.layer)?),
            _ => None,
        };
        let v = self.verify.as_ref().ok_or("verify buffers are missing")?;
        let p = if run.verify { &v.picks } else { &self.decode_picks };
        let spec = (run.verify && self.spec_miss.applies(run.tokens)).then(|| gpu::SpecPlan {
            rule: self.spec_miss,
            sel: p.scratch.sel_ptr(),
            prob_all: p.scratch.prob_ptr(),
            down_out: run.down.as_mut_ptr(),
            n_expert: self.cfg.n_expert,
            d: self.cfg.moe_latent_size,
        });
        run.plan = Some(gpu::ExpertPlan::launch(
            &p.ids_dev,
            &p.probs_dev,
            self.warehouse.expert_homes(run.layer as u32)?,
            scratch,
            run.tokens,
            self.cfg.n_expert_used,
            self.cfg.expert_weights_norm,
            self.cfg.expert_weights_scale,
            marks,
            spec,
            stream,
        )?);
        Ok(())
    }

    /// Fetch the up matrices that [`Self::plan_experts`] misses, beside the
    /// launch before, unless the copies of this pass run on their own.
    pub(crate) fn fetch_planned(&self, run: &MoeRun, stream: &GpuStream) -> Result<(), String> {
        self.fetch_matrices(run, false, stream)
    }

    fn fetch_matrices(&self, run: &MoeRun, down: bool, stream: &GpuStream) -> Result<(), String> {
        let plan = run.plan.as_ref().ok_or("the experts have no plan")?;
        if plan.fetches_itself() {
            return Ok(());
        }
        gpu::beside_next(stream);
        nano_profile::span_begin("moe_expert_fetch", stream);
        plan.fetch(down, stream)?;
        nano_profile::span_end(stream);
        Ok(())
    }

    /// First half of all experts, after [`Self::fetch_planned`].  The down
    /// matrices are fetched beside it.
    pub(crate) fn planned_up(&self, run: &mut MoeRun, stream: &GpuStream) -> Result<(), String> {
        let (_, up, _) = self.matrices(run.layer)?;
        let plan = run.plan.as_ref().ok_or("the experts have no plan")?;
        nano_profile::span_begin("moe_expert_up", stream);
        let profile_mark = mtp_profile::span_begin(stream, mtp_profile::SpanKind::Expert);
        let result = plan.up_act(&run.q8_latent, up, stream);
        mtp_profile::span_end(profile_mark, stream, 0);
        run.hit_act = Some(result?);
        nano_profile::span_end(stream);
        self.fetch_matrices(run, true, stream)
    }

    fn planned_down(&self, run: &mut MoeRun, stream: &GpuStream) -> Result<(), String> {
        let (_, _, down) = self.matrices(run.layer)?;
        let plan = run.plan.as_ref().ok_or("the experts have no plan")?;
        let act = run.hit_act.take().ok_or("the experts have no activations")?;
        nano_profile::span_begin("moe_expert_down", stream);
        let profile_mark = mtp_profile::span_begin(stream, mtp_profile::SpanKind::Expert);
        let result = plan.down(&act, &mut run.down, down, stream);
        mtp_profile::span_end(profile_mark, stream, 0);
        result?;
        nano_profile::span_end(stream);
        Ok(())
    }

    /// [`Self::finish_run`] for a planned layer.
    pub(crate) fn finish_planned(
        &mut self,
        gpu: &NanoGpuModel,
        mut run: MoeRun,
        x_shared_q8: &DeviceBuf<u8>,
        stream: &GpuStream,
    ) -> Result<NanoUpdate, String> {
        let (d, used, tokens) = (self.cfg.moe_latent_size, self.cfg.n_expert_used, run.tokens);
        let shared = gpu.moe_weights(run.layer)?;
        let mut shared_act =
            DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(tokens * self.cfg.n_ff_exp[run.layer]))?;
        gpu::quant_gemv_act_q8_1(
            x_shared_q8,
            &shared.up_shared.data,
            shared.up_shared.exec_type,
            &mut shared_act,
            tokens,
            shared.up_shared.rows,
            shared.up_shared.cols,
            stream,
        )?;
        let early = run.hit_act.is_some();
        gpu::beside_next(stream);
        if early {
            self.planned_down(&mut run, stream)?;
        } else {
            self.planned_up(&mut run, stream)?;
        }
        let a = quant_matmul_from_q8(&shared_act, &shared.down_shared, tokens, stream)?;
        gpu::beside_next(stream);
        if !early {
            self.planned_down(&mut run, stream)?;
        }
        let l = self.layers[run.layer].as_ref().ok_or("layer has no experts")?;
        let plan = run.plan.as_ref().ok_or("the experts have no plan")?;
        let mut routed_q8 = DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(tokens * d))?;
        nano_profile::span_begin("moe_combine_norm", stream);
        gpu::nano_combine_norm_q8(
            &run.down,
            None,
            CombineWeights::Device(&plan.weights),
            &l.routed_norm,
            &mut routed_q8,
            tokens,
            used,
            d,
            self.cfg.rms_eps,
            Some(stream),
        )?;
        nano_profile::span_end(stream);
        let b = quant_matmul_from_q8(&routed_q8, &l.latent_up, tokens, stream)?;
        Ok(NanoUpdate { a: a.into(), b: Some(b.into()) })
    }

    /// After the pass has ended: record its picks and move experts that were
    /// used often enough into VRAM while the host goes on.  A verify batch
    /// counts its picks when its tokens are committed.
    pub(crate) fn finish_gpu_pass(&mut self, stream: &GpuStream) -> Result<(), String> {
        let result = self.finish_gpu_pass_inner(stream);
        if result.is_err() {
            let pending_copies = self.gpu_pass.promoting || self.copies_open;
            // Some layers may already have queued copies.
            let _ = self.warehouse.sync_copies(
                &self.router_stream,
                "cleanup after failed GPU pass sync failed",
            );
            if pending_copies {
                self.warehouse.fail_closed(
                    "GPU pass failed with queued expert copies",
                    "copy completion was not trusted after the pass error",
                );
            }
            self.gpu_pass.promoting = false;
        }
        result
    }

    fn finish_gpu_pass_inner(&mut self, stream: &GpuStream) -> Result<(), String> {
        if !std::mem::take(&mut self.gpu_pass.on) {
            return Ok(());
        }
        // Verify passes rebalance too; their observations count once the
        // accepted prefix is known (commit_verify).
        if self.warehouse.config().slot_rebalance {
            self.warehouse.maybe_update_slot_targets();
        }
        let host_finish_sync = nano_profile::host_mark();
        stream.sync()?;
        nano_profile::host_done("finish_sync_wait", host_finish_sync);
        let per_layer_scratch = self.gpu_pass.per_layer_scratch;
        self.gpu_pass.per_layer_scratch = false;
        let mut scratch_valid = false;
        if std::mem::take(&mut self.gpu_pass.fetching) {
            let host_end_pass = nano_profile::host_mark();
            if let Some(Some(fetch)) = &mut self.gpu_pass.fetch {
                let keep = fetch.end_pass()?;
                scratch_valid = per_layer_scratch && !fetch.lost_this_pass();
                if !keep {
                    self.gpu_pass.fetch = Some(None);
                }
            }
            nano_profile::host_done("finish_fetch_end_pass", host_end_pass);
        }
        let scratch_regions: Vec<Option<gpu::ScratchSlots>> = if scratch_valid {
            (0..self.layers.len())
                .map(|il| {
                    if self.layers[il].is_some() {
                        self.plan_scratch(il, true).map(Some)
                    } else {
                        Ok(None)
                    }
                })
                .collect::<Result<_, String>>()?
        } else {
            vec![None; self.layers.len()]
        };
        let t = Instant::now();
        let used = self.cfg.n_expert_used;
        let (tokens, room) = (self.gpu_pass.tokens, self.gpu_pass.mail_tokens);
        self.gpu_pass.promoting = false;
        const PROMO_BUDGET: usize = 24;
        let mut promo_left = PROMO_BUDGET;
        if !self.gpu_pass.verify {
            self.warehouse.begin_deferred_observe();
        }
        let rebalance = self.warehouse.config().slot_rebalance;
        let mut protected_by_block = if rebalance {
            vec![Vec::new(); self.layers.len()]
        } else {
            Vec::new()
        };
        let mut promoted_blocks = if rebalance {
            vec![false; self.layers.len()]
        } else {
            Vec::new()
        };
        struct LayerPlan {
            layer: u32,
            unique_ids: Vec<u32>,
            promotions: Vec<GpuPromotion>,
        }
        let mut plans: Vec<LayerPlan> = Vec::with_capacity(self.layers.len());
        let mut moe_layers = 0;
        let mut prof_miss_groups = 0u64;
        let mut prof_miss_items = 0u64;
        let profile_verify = self.gpu_pass.verify;
        let spec_counted = profile_verify && self.spec_miss.applies(tokens);
        if spec_counted {
            self.spec_stats.passes += 1;
        }
        for il in 0..self.layers.len() {
            if self.layers[il].is_none() {
                continue;
            }
            moe_layers += 1;
            let layer = il as u32;
            let mail = &mut self.gpu_pass.mails[il];
            let host_mail_wait = nano_profile::host_mark();
            mail.wait(stream)?;
            nano_profile::host_done("finish_mail_wait", host_mail_wait);
            let host_group = nano_profile::host_mark();
            let ids = mail.values::<u32>(0, tokens * used);
            let groups = group_verify_experts(
                ids,
                mail.values::<f32>(room * used * 4, tokens * used),
                tokens,
                used,
                self.cfg.n_expert,
                self.cfg.expert_weights_norm,
                self.cfg.expert_weights_scale,
            )?;
            let (_, miss) =
                split_verify_groups_by_residency(&groups, |id| self.warehouse.vram_addr(layer, id).is_some());
            if spec_counted {
                let probs = mail.values::<f32>(room * used * 4, tokens * used);
                note_spec_layer(
                    &self.warehouse,
                    &mut self.spec_stats,
                    self.spec_miss,
                    used,
                    layer,
                    ids,
                    probs,
                    tokens,
                    &miss,
                );
            }
            if profile_verify && mtp_profile::enabled() {
                let has_ssd = miss.group_expert_ids.iter().any(|&id| {
                    self.warehouse.is_ram_resident(layer, id) != Some(true)
                });
                mtp_profile::note_ssd_miss(has_ssd);
            }
            nano_profile::host_done("finish_group", host_group);
            let host_prep = nano_profile::host_mark();
            let per_token: Vec<&[u32]> = ids.chunks(used).collect();
            let mut scratch_by_expert: Vec<(u32, u64)> = Vec::new();
            if let Some(scratch) = scratch_regions[il] {
                let mut seen: Vec<u32> = Vec::new();
                let mut copy = 0usize;
                for &id in ids {
                    if seen.contains(&id) {
                        continue;
                    }
                    seen.push(id);
                    if self.warehouse.vram_addr(layer, id).is_none() {
                        if copy < scratch.count {
                            scratch_by_expert.push((
                                id,
                                scratch.base + copy as u64 * scratch.stride as u64,
                            ));
                        }
                        copy += 1;
                    }
                }
            }
            let promotions: Vec<GpuPromotion> = promotable(&miss)
                .into_iter()
                .map(|(expert, may_move)| GpuPromotion {
                    expert,
                    may_move,
                    scratch: scratch_by_expert
                        .iter()
                        .find_map(|&(id, addr)| (id == expert).then_some(addr)),
                })
                .collect();
            let unique_ids = groups.group_expert_ids;
            nano_profile::host_done("finish_prep", host_prep);
            if rebalance {
                let host_settle = nano_profile::host_mark();
                self.warehouse.record_gpu_layer_observations(
                    layer,
                    &unique_ids,
                    &per_token,
                    promotions.len(),
                )?;
                nano_profile::host_done("finish_settle", host_settle);
                protected_by_block[il] = unique_ids.clone();
                promoted_blocks[il] = !promotions.is_empty();
                plans.push(LayerPlan { layer, unique_ids, promotions });
            } else {
                let host_settle = nano_profile::host_mark();
                let moved = self.warehouse.settle_gpu_layer(
                    layer,
                    &unique_ids,
                    &per_token,
                    &promotions,
                    Some(&self.router_stream),
                    promo_left,
                )?;
                nano_profile::host_done("finish_settle", host_settle);
                promo_left = promo_left.saturating_sub(moved);
                self.gpu_pass.promoting |= moved > 0;
            }
            prof_miss_groups += miss.group_expert_ids.len() as u64;
            prof_miss_items += miss.item_token.len() as u64;
        }
        if moe_layers > 0 && self.verify.is_none() {
            return Err("verify buffers are missing".into());
        }
        if rebalance {
            let (moved, changed_blocks) = self.warehouse.rebalance_slots_pass(
                &promoted_blocks,
                &protected_by_block,
                Some(&self.router_stream),
                SLOT_REBALANCE_BUDGET,
            )?;
            if moved > 0 {
                let changed_tables = changed_blocks.len();
                self.gpu_pass.promoting = true;
                eprintln!(
                    "[slot-rebalance] moved {moved} slots, {changed_tables} donor tables"
                );
            }
        }
        for plan in plans {
            if plan.promotions.is_empty() {
                continue;
            }
            let moved = self.warehouse.apply_gpu_layer_promotions(
                plan.layer,
                &plan.unique_ids,
                &plan.promotions,
                Some(&self.router_stream),
                promo_left,
            )?;
            promo_left = promo_left.saturating_sub(moved);
            self.gpu_pass.promoting |= moved > 0;
        }
        if self.gpu_pass.promoting {
            if self.gpu_pass.promoted.is_none() {
                self.gpu_pass.promoted = Some(GpuEvent::new()?);
            }
            let event = self.gpu_pass.promoted.as_ref().ok_or("no promotion event")?;
            event.record(Some(&self.router_stream))?;
        }
        if !self.gpu_pass.verify {
            let host_observe = nano_profile::host_mark();
            self.warehouse.apply_deferred_observe_tokens(1, moe_layers)?;
            nano_profile::host_done("finish_observe_tokens", host_observe);
        }
        if let Some(v) = self.verify.as_mut() {
            v.prof_miss_groups += prof_miss_groups;
            v.prof_miss_items += prof_miss_items;
        }
        let host_s = t.elapsed().as_secs_f64();
        nano_profile::note_host("ensure_experts", host_s);
        if let Some(v) = self.verify.as_mut() {
            v.prof_ensure_host_s += host_s;
        }
        Ok(())
    }

    /// A whole MoE layer with nothing beside it.
    pub(super) fn run_layer(
        &mut self,
        gpu: &NanoGpuModel,
        layer: usize,
        x_shared_q8: &DeviceBuf<u8>,
        shortcut: &NanoNormed,
        tokens: usize,
        verify: bool,
        stream: &GpuStream,
        timing: Option<&mut MoeTimings>,
    ) -> Result<NanoUpdate, String> {
        let started = Instant::now();
        let _beside = gpu::Beside::begin(stream);
        let mut run = self.begin_run(layer, shortcut, tokens, verify, stream)?;
        run.measure = timing.is_some();
        gpu::beside_next(stream);
        gpu::quant_gemv_multi_f32(&mut [self.latent_job(&mut run, shortcut)?], tokens, Some(stream))?;
        self.quant_latent(&mut run, stream)?;
        self.take_picks(&mut run, stream)?;
        self.hits_up(&mut run, false, stream)?;
        self.start_copies(&mut run)?;
        self.hits_down(&mut run, false, stream)?;
        let (update, mut times) = self.finish_run(gpu, run, x_shared_q8, stream)?;
        if let Some(sink) = timing {
            stream.sync()?;
            times.expert_s = (started.elapsed().as_secs_f64() - times.router_s - times.copy_s).max(0.0);
            sink.router_s += times.router_s;
            sink.copy_s += times.copy_s;
            sink.expert_s += times.expert_s;
        }
        Ok(update)
    }

    /// Wait for copies that no finished kernel has waited for.  Host memory
    /// they read or write may be given back afterwards.
    pub(crate) fn settle_copies(&mut self) -> Result<(), String> {
        if std::mem::take(&mut self.copies_open) {
            self.warehouse
                .sync_copies(&self.router_stream, "queued expert copy sync failed")?;
        }
        Ok(())
    }
}

/// Missed experts with the note whether they may move into a VRAM slot: those
/// of the first verified tokens, because later tokens are often rejected.
fn promotable(miss: &VerifyGroupSubset) -> Vec<(u32, bool)> {
    miss.group_expert_ids
        .iter()
        .zip(&miss.group_offsets)
        .map(|(&id, &at)| (id, (miss.item_token[at as usize] as usize) < VERIFY_PROMOTE_TOKENS))
        .collect()
}

/// Host mirror of the [`gpu::SpecMiss`] rule for one verify layer, for the
/// copy counters.  `miss` lists the picked experts outside VRAM.
#[allow(clippy::too_many_arguments)]
fn note_spec_layer(
    warehouse: &ExpertWarehouse,
    st: &mut SpecMissStats,
    rule: gpu::SpecMiss,
    used: usize,
    layer: u32,
    ids: &[u32],
    probs: &[f32],
    tokens: usize,
    miss: &VerifyGroupSubset,
) {
    let sums: Vec<f32> = (0..tokens)
        .map(|t| probs[t * used..(t + 1) * used].iter().sum::<f32>().max(6.103515625e-5))
        .collect();
    let big = |i: usize| !rule.on() || i < used || probs[i] / sums[i / used] >= rule.min_weight;
    let bytes = warehouse.expert_homes(layer).map_or(0, |h| (h.up_bytes + h.down_bytes) as u64);
    for &id in &miss.group_expert_ids {
        st.missed += 1;
        if (0..ids.len()).any(|i| ids[i] == id && big(i)) {
            st.fetched += 1;
            st.fetched_bytes += bytes;
        } else {
            st.dropped_picks += ids.iter().filter(|&&x| x == id).count() as u64;
        }
    }
}

/// `SWIK_DEBUG_GPU_PASS=1`: report the first few times the GPU pass is declined
/// and the host path runs instead.
fn note_gpu_pass_declined(why: &str) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static SEEN: AtomicU32 = AtomicU32::new(0);
    if std::env::var("SWIK_DEBUG_GPU_PASS").is_ok_and(|v| !v.is_empty() && v != "0")
        && SEEN.fetch_add(1, Ordering::Relaxed) < 5
    {
        eprintln!("[gpu-pass] declined: {why}");
    }
}
