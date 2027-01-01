//! Lightweight, environment-gated MTP verify-round profile.
//!
//! Enabled only by `SWIK_MTP_ROUND_PROFILE`.  Event pairs are recorded on the
//! compute stream (expert work, CPU and router waits, copy waits) and on the
//! copy stream (expert H2D copies).  They are never synchronized inside the
//! round.  Once a round's existing verify path has synchronized the streams,
//! the events are read and the round is folded into the totals.  The final
//! averages are printed by [`print_summary`].
//!
//! All durations are milliseconds.  The copy/CPU/GPU overlap figures are
//! derived from interval positions: the compute and copy origins are recorded
//! together at the start of the verify batch, and CPU intervals use host time
//! from that same point.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::time::Instant;

use crate::gpu::{GpuEvent, GpuStream};

const ENV: &str = "SWIK_MTP_ROUND_PROFILE";
/// First rounds after the prompt are excluded from the averages.
const WARMUP_ROUNDS: u64 = 8;

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var(ENV)
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpanKind {
    /// Routed expert up/down kernels on the compute stream.
    Expert,
    /// Expert H2D work on the copy stream.
    Copy,
    /// CPU expert computation (host time; the event pair gives GPU idle).
    Cpu,
    /// Host wait for router picks (host time; event pair gives GPU idle).
    RouterWait,
    /// Host wait for the latent rows sent to the CPU.
    CpuLatentWait,
    /// Compute-stream wait for a copy event.
    CopyWait,
}

impl SpanKind {
    fn on_copy_stream(self) -> bool {
        matches!(self, Self::Copy)
    }

    fn is_idle_window(self) -> bool {
        matches!(self, Self::Cpu | Self::RouterWait | Self::CpuLatentWait)
    }
}

/// A start event recorded before a GPU operation, with the host time.
pub struct Mark {
    kind: SpanKind,
    start: GpuEvent,
    host_start: Instant,
}

struct SpanRec {
    kind: SpanKind,
    start: GpuEvent,
    end: GpuEvent,
    host_start: Instant,
    host_end: Instant,
    count: u64,
}

struct RoundData {
    active: bool,
    failed: bool,
    compute_origin: Option<GpuEvent>,
    copy_origin: Option<GpuEvent>,
    origin_host: Option<Instant>,
    verify_end: Option<GpuEvent>,
    /// The GPU-only pass fetches experts on its own stream.  These two events
    /// bracket that kernel; the compute origin positions it in the timeline.
    pass_copy_origin: Option<GpuEvent>,
    pass_copy_end: Option<GpuEvent>,
    spans: Vec<SpanRec>,
    verify_tail_wait_ms: f64,
    moe_layers: u64,
    ssd_layers: u64,
    round_has_ssd: bool,
}

impl RoundData {
    fn new(active: bool) -> Self {
        Self {
            active,
            failed: false,
            compute_origin: None,
            copy_origin: None,
            origin_host: None,
            verify_end: None,
            pass_copy_origin: None,
            pass_copy_end: None,
            spans: Vec::new(),
            verify_tail_wait_ms: 0.0,
            moe_layers: 0,
            ssd_layers: 0,
            round_has_ssd: false,
        }
    }
}

#[derive(Default)]
struct Totals {
    seen: u64,
    warmup_skipped: u64,
    rounds: u64,
    incomplete_rounds: u64,
    incomplete_spans: u64,
    round_ms: f64,
    draft_ms: f64,
    verify_ms: f64,
    host_other_ms: f64,
    gpu_span_ms: f64,
    gpu_busy_ms: f64,
    gpu_expert_ms: f64,
    gpu_other_ms: f64,
    gpu_idle_ms: f64,
    copy_wait_ms: f64,
    copy_busy_ms: f64,
    h2d_bytes: u64,
    cpu_expert_ms: f64,
    cpu_experts: u64,
    copy_gpu_ms: f64,
    cpu_gpu_ms: f64,
    cpu_copy_ms: f64,
    nothing_ms: f64,
    router_wait_ms: f64,
    cpu_latent_wait_ms: f64,
    verify_tail_wait_ms: f64,
    moe_layers: u64,
    ssd_layers: u64,
    rounds_with_ssd: u64,
    ssd_bytes: u64,
    ssd_reads: u64,
}

thread_local! {
    static ROUND: RefCell<RoundData> = RefCell::new(RoundData::new(false));
    static TOTALS: RefCell<Totals> = RefCell::new(Totals::default());
}

/// Data handed to [`round_end`] from the caller's `RoundRecord`.
pub struct RoundEnd {
    pub round_ms: f64,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub h2d_bytes: u64,
    pub ssd_bytes: u64,
    pub ssd_reads: u64,
}

pub fn round_active() -> bool {
    if !enabled() {
        return false;
    }
    ROUND.with(|round| round.borrow().active)
}

/// Reset the per-round state.  `active` is false for suffix-copy rounds.
pub fn round_begin(active: bool) {
    if !enabled() {
        return;
    }
    ROUND.with(|round| *round.borrow_mut() = RoundData::new(active));
}

/// Record the verify-round origins.  The caller has already run `start_pass`,
/// and the draft's existing sync left the compute stream idle; the copy
/// stream is idle after the same pass settles its copies.
pub fn verify_begin(compute: &GpuStream, copy: &GpuStream) {
    if !enabled() {
        return;
    }
    let ready = ROUND.with(|round| {
        let round = round.borrow();
        round.active && !round.failed && round.compute_origin.is_none()
    });
    if !ready {
        return;
    }
    let compute_origin = match GpuEvent::new() {
        Ok(event) => event,
        Err(_) => {
            ROUND.with(|round| round.borrow_mut().failed = true);
            return;
        }
    };
    let copy_origin = match GpuEvent::new() {
        Ok(event) => event,
        Err(_) => {
            ROUND.with(|round| round.borrow_mut().failed = true);
            return;
        }
    };
    if compute_origin.record(Some(compute)).is_err() || copy_origin.record(Some(copy)).is_err() {
        ROUND.with(|round| round.borrow_mut().failed = true);
        return;
    }
    let host_now = Instant::now();
    ROUND.with(|round| {
        let mut round = round.borrow_mut();
        round.compute_origin = Some(compute_origin);
        round.copy_origin = Some(copy_origin);
        round.origin_host = Some(host_now);
    });
}

/// Record the final compute-stream event.  Called just before the existing
/// verify stream sync; the event is read only after that sync.
pub fn verify_end(compute: &GpuStream) {
    if !enabled() {
        return;
    }
    let can_record = ROUND.with(|round| {
        let round = round.borrow();
        round.active
            && !round.failed
            && round.compute_origin.is_some()
            && round.verify_end.is_none()
    });
    if !can_record {
        return;
    }
    let event = match GpuEvent::new() {
        Ok(event) => event,
        Err(_) => {
            ROUND.with(|round| round.borrow_mut().failed = true);
            return;
        }
    };
    if event.record(Some(compute)).is_err() {
        ROUND.with(|round| round.borrow_mut().failed = true);
        return;
    }
    ROUND.with(|round| round.borrow_mut().verify_end = Some(event));
}

/// Start the GPU-only pass-fetch copy span on the fetch stream.
pub fn pass_copy_begin(stream: &GpuStream) -> bool {
    if !enabled() {
        return false;
    }
    let ready = ROUND.with(|round| {
        let round = round.borrow();
        round.active
            && !round.failed
            && round.compute_origin.is_some()
            && round.pass_copy_origin.is_none()
    });
    if !ready {
        return false;
    }
    let origin = match GpuEvent::new() {
        Ok(event) => event,
        Err(_) => {
            ROUND.with(|round| round.borrow_mut().failed = true);
            return false;
        }
    };
    if origin.record(Some(stream)).is_err() {
        ROUND.with(|round| round.borrow_mut().failed = true);
        return false;
    }
    ROUND.with(|round| round.borrow_mut().pass_copy_origin = Some(origin));
    true
}

/// End the GPU-only pass-fetch copy span (the event queues after the kernel).
pub fn pass_copy_end(stream: &GpuStream) {
    if !enabled() {
        return;
    }
    let ready = ROUND.with(|round| {
        let round = round.borrow();
        round.active
            && !round.failed
            && round.pass_copy_origin.is_some()
            && round.pass_copy_end.is_none()
    });
    if !ready {
        return;
    }
    let end = match GpuEvent::new() {
        Ok(event) => event,
        Err(_) => {
            ROUND.with(|round| round.borrow_mut().failed = true);
            return;
        }
    };
    if end.record(Some(stream)).is_err() {
        ROUND.with(|round| round.borrow_mut().failed = true);
        return;
    }
    ROUND.with(|round| round.borrow_mut().pass_copy_end = Some(end));
}

/// Begin an event pair.  Returns `None` when the profile is off or inactive.
pub fn span_begin(stream: &GpuStream, kind: SpanKind) -> Option<Mark> {
    if !enabled() {
        return None;
    }
    let ready = ROUND.with(|round| {
        let round = round.borrow();
        round.active
            && !round.failed
            && round.compute_origin.is_some()
            && round.copy_origin.is_some()
    });
    if !ready {
        return None;
    }
    let start = GpuEvent::new().ok()?;
    if start.record(Some(stream)).is_err() {
        ROUND.with(|round| round.borrow_mut().failed = true);
        return None;
    }
    Some(Mark {
        kind,
        start,
        host_start: Instant::now(),
    })
}

/// End an event pair.  No stream synchronization is performed here.
pub fn span_end(mark: Option<Mark>, stream: &GpuStream, count: u64) {
    let Some(mark) = mark else {
        return;
    };
    if !enabled() {
        return;
    }
    let end = match GpuEvent::new() {
        Ok(event) => event,
        Err(_) => {
            ROUND.with(|round| round.borrow_mut().failed = true);
            return;
        }
    };
    if end.record(Some(stream)).is_err() {
        ROUND.with(|round| round.borrow_mut().failed = true);
        return;
    }
    let host_end = Instant::now();
    ROUND.with(|round| {
        let mut round = round.borrow_mut();
        if !round.active || round.failed {
            return;
        }
        round.spans.push(SpanRec {
            kind: mark.kind,
            start: mark.start,
            end,
            host_start: mark.host_start,
            host_end,
            count,
        });
    });
}

/// Host time around the final verify wait.  No extra GPU event is recorded:
/// this wait is for work that is already in flight.
pub fn host_tail_begin() -> Option<Instant> {
    if !enabled() {
        return None;
    }
    ROUND.with(|round| {
        let round = round.borrow();
        (round.active && !round.failed).then(Instant::now)
    })
}

pub fn host_tail_end(start: Option<Instant>) {
    let Some(start) = start else {
        return;
    };
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    ROUND.with(|round| {
        let mut round = round.borrow_mut();
        if round.active && !round.failed {
            round.verify_tail_wait_ms += elapsed_ms;
        }
    });
}

/// Count one MoE verify layer.
pub fn note_moe_layer() {
    if !enabled() {
        return;
    }
    ROUND.with(|round| {
        let mut round = round.borrow_mut();
        if round.active && !round.failed {
            round.moe_layers += 1;
        }
    });
}

/// Record one MoE verify layer's SSD-miss flag.  Used only for the SSD layer
/// count and ratio.
pub fn note_ssd_miss(has_ssd: bool) {
    if !enabled() {
        return;
    }
    ROUND.with(|round| {
        let mut round = round.borrow_mut();
        if !round.active || round.failed {
            return;
        }
        if has_ssd {
            round.ssd_layers += 1;
            round.round_has_ssd = true;
        }
    });
}

fn merge(mut intervals: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    intervals.retain(|&(start, end)| {
        start.is_finite() && end.is_finite() && end > start
    });
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(intervals.len());
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            if end > last.1 {
                last.1 = end;
            }
            continue;
        }
        merged.push((start, end));
    }
    merged
}

fn measure(intervals: &[(f64, f64)]) -> f64 {
    intervals.iter().map(|&(start, end)| (end - start).max(0.0)).sum()
}

fn clipped(intervals: &[(f64, f64)], lo: f64, hi: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(intervals.len());
    for &(start, end) in intervals {
        let start = start.max(lo);
        let end = end.min(hi);
        if end > start {
            out.push((start, end));
        }
    }
    merge(out)
}

fn intersect(left: &[(f64, f64)], right: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for &(a0, a1) in left {
        for &(b0, b1) in right {
            let lo = a0.max(b0);
            let hi = a1.min(b1);
            if hi > lo {
                out.push((lo, hi));
            }
        }
    }
    merge(out)
}

fn subtract(base: &[(f64, f64)], cut: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for &(base_start, base_end) in base {
        let mut at = base_start;
        for &(cut_start, cut_end) in cut {
            if cut_end <= at || cut_start >= base_end {
                continue;
            }
            if cut_start > at {
                out.push((at, cut_start.min(base_end)));
            }
            at = at.max(cut_end);
            if at >= base_end {
                break;
            }
        }
        if at < base_end {
            out.push((at, base_end));
        }
    }
    merge(out)
}

fn event_time(origin: &GpuEvent, event: &GpuEvent) -> Option<f64> {
    if !event.is_complete().ok()? {
        return None;
    }
    let ms = GpuEvent::elapsed_ms(origin, event).ok()? as f64;
    ms.is_finite().then_some(ms)
}

/// Finish one round after the existing verify synchronization and fold it
/// into the totals.  All event reads happen here, once per round.
pub fn round_end(end: RoundEnd) {
    if !enabled() {
        return;
    }
    let data = ROUND.with(|round| std::mem::replace(&mut *round.borrow_mut(), RoundData::new(false)));
    if !data.active || data.failed {
        return;
    }
    let (Some(compute_origin), Some(copy_origin), Some(origin_host), Some(verify_end)) = (
        data.compute_origin.as_ref(),
        data.copy_origin.as_ref(),
        data.origin_host,
        data.verify_end.as_ref(),
    ) else {
        TOTALS.with(|totals| {
            let mut totals = totals.borrow_mut();
            totals.seen += 1;
            totals.incomplete_rounds += 1;
        });
        return;
    };

    // Verify GPU span, measured from the origin event recorded at the start
    // of the verify batch to the event queued just before its final sync.
    let Some(gpu_span_ms) = event_time(compute_origin, verify_end) else {
        TOTALS.with(|totals| {
            let mut totals = totals.borrow_mut();
            totals.seen += 1;
            totals.incomplete_rounds += 1;
        });
        return;
    };

    let mut idle = Vec::new();
    let mut copy_wait = Vec::new();
    let mut expert = Vec::new();
    let mut copy = Vec::new();
    let mut cpu = Vec::new();
    let mut cpu_ms = 0.0;
    let mut cpu_experts = 0u64;
    let mut router_wait_ms = 0.0;
    let mut cpu_latent_wait_ms = 0.0;
    let mut incomplete_spans = 0u64;

    for span in &data.spans {
        let origin = if span.kind.on_copy_stream() {
            copy_origin
        } else {
            compute_origin
        };
        let start = match event_time(origin, &span.start) {
            Some(v) => v,
            None => {
                incomplete_spans += 1;
                continue;
            }
        };
        let stop = match event_time(origin, &span.end) {
            Some(v) => v,
            None => {
                incomplete_spans += 1;
                continue;
            }
        };
        if !stop.is_finite() || !start.is_finite() || stop < start {
            incomplete_spans += 1;
            continue;
        }
        match span.kind {
            SpanKind::Cpu => {
                idle.push((start, stop));
                let host_start = span
                    .host_start
                    .saturating_duration_since(origin_host)
                    .as_secs_f64()
                    * 1000.0;
                let host_end = span
                    .host_end
                    .saturating_duration_since(origin_host)
                    .as_secs_f64()
                    * 1000.0;
                cpu.push((host_start, host_end));
                cpu_ms += (span.host_end - span.host_start).as_secs_f64() * 1000.0;
                cpu_experts += span.count;
            }
            SpanKind::RouterWait => {
                idle.push((start, stop));
                router_wait_ms += (span.host_end - span.host_start).as_secs_f64() * 1000.0;
            }
            SpanKind::CpuLatentWait => {
                idle.push((start, stop));
                cpu_latent_wait_ms +=
                    (span.host_end - span.host_start).as_secs_f64() * 1000.0;
            }
            SpanKind::CopyWait => copy_wait.push((start, stop)),
            SpanKind::Expert => expert.push((start, stop)),
            SpanKind::Copy => copy.push((start, stop)),
        }
    }

    if let (Some(origin), Some(end)) = (&data.pass_copy_origin, &data.pass_copy_end) {
        let complete = origin.is_complete().ok().unwrap_or(false)
            && end.is_complete().ok().unwrap_or(false);
        let mut recorded = false;
        if complete {
            if let (Ok(offset), Ok(duration)) = (
                GpuEvent::elapsed_ms(compute_origin, origin),
                GpuEvent::elapsed_ms(origin, end),
            ) {
                let start = offset as f64;
                let stop = start + duration as f64;
                if start.is_finite() && stop.is_finite() && stop >= start {
                    copy.push((start, stop));
                    recorded = true;
                }
            }
        }
        if !recorded {
            incomplete_spans += 1;
        }
    }

    let window = vec![(0.0, gpu_span_ms)];
    let idle = clipped(&merge(idle), 0.0, gpu_span_ms);
    let copy_wait = clipped(&merge(copy_wait), 0.0, gpu_span_ms);
    let cut = merge([idle.clone(), copy_wait.clone()].concat());
    let gpu_busy = subtract(&window, &cut);
    let expert_all = clipped(&merge(expert), 0.0, gpu_span_ms);
    let expert_busy = intersect(&expert_all, &gpu_busy);
    let copy_all = merge(copy);
    let cpu_all = merge(cpu);
    let copy_win = clipped(&copy_all, 0.0, gpu_span_ms);
    let cpu_win = clipped(&cpu_all, 0.0, gpu_span_ms);
    let copy_gpu = intersect(&copy_win, &gpu_busy);
    let cpu_gpu = intersect(&cpu_win, &gpu_busy);
    let cpu_copy = intersect(&cpu_win, &copy_win);
    let all_busy = merge([gpu_busy.clone(), copy_win.clone(), cpu_win.clone()].concat());
    let all_busy = clipped(&all_busy, 0.0, gpu_span_ms);
    let nothing_ms = (gpu_span_ms - measure(&all_busy)).max(0.0);

    let gpu_busy_ms = measure(&gpu_busy);
    let gpu_expert_ms = measure(&expert_busy);
    let gpu_other_ms = (gpu_busy_ms - gpu_expert_ms).max(0.0);
    let gpu_idle_ms = measure(&cut);
    let copy_wait_ms = measure(&copy_wait);
    let copy_busy_ms = measure(&copy_win);
    let cpu_copy_ms = measure(&cpu_copy);
    let host_other_ms = (end.round_ms - end.draft_ms - end.verify_ms).max(0.0);

    TOTALS.with(|totals| {
        let mut totals = totals.borrow_mut();
        totals.seen += 1;
        if totals.seen <= WARMUP_ROUNDS {
            totals.warmup_skipped += 1;
            return;
        }
        totals.rounds += 1;
        totals.incomplete_spans += incomplete_spans;
        totals.round_ms += end.round_ms;
        totals.draft_ms += end.draft_ms;
        totals.verify_ms += end.verify_ms;
        totals.host_other_ms += host_other_ms;
        totals.gpu_span_ms += gpu_span_ms;
        totals.gpu_busy_ms += gpu_busy_ms;
        totals.gpu_expert_ms += gpu_expert_ms;
        totals.gpu_other_ms += gpu_other_ms;
        totals.gpu_idle_ms += gpu_idle_ms;
        totals.copy_wait_ms += copy_wait_ms;
        totals.copy_busy_ms += copy_busy_ms;
        totals.h2d_bytes += end.h2d_bytes;
        totals.cpu_expert_ms += cpu_ms;
        totals.cpu_experts += cpu_experts;
        totals.copy_gpu_ms += measure(&copy_gpu);
        totals.cpu_gpu_ms += measure(&cpu_gpu);
        totals.cpu_copy_ms += cpu_copy_ms;
        totals.nothing_ms += nothing_ms;
        totals.router_wait_ms += router_wait_ms;
        totals.cpu_latent_wait_ms += cpu_latent_wait_ms;
        totals.verify_tail_wait_ms += data.verify_tail_wait_ms;
        totals.moe_layers += data.moe_layers;
        totals.ssd_layers += data.ssd_layers;
        totals.rounds_with_ssd += u64::from(data.round_has_ssd);
        totals.ssd_bytes += end.ssd_bytes;
        totals.ssd_reads += end.ssd_reads;
    });
}

/// Print the averaged profile and clear it.
pub fn print_summary() {
    let totals = TOTALS.with(|totals| std::mem::take(&mut *totals.borrow_mut()));
    if totals.seen == 0 {
        return;
    }
    if totals.rounds == 0 {
        println!(
            "[mtp-round-prof] rounds=0 seen={} warmup_skipped={} incomplete_rounds={}",
            totals.seen, totals.warmup_skipped, totals.incomplete_rounds
        );
        return;
    }
    let n = totals.rounds as f64;
    println!(
        "[mtp-round-prof] rounds={} seen={} warmup_skipped={} incomplete_rounds={} incomplete_spans={}",
        totals.rounds,
        totals.seen,
        totals.warmup_skipped,
        totals.incomplete_rounds,
        totals.incomplete_spans
    );
    println!(
        "[mtp-round-prof] avg round={:.3}ms draft={:.3}ms verify={:.3}ms host_other={:.3}ms | critical_path=round",
        totals.round_ms / n,
        totals.draft_ms / n,
        totals.verify_ms / n,
        totals.host_other_ms / n
    );
    println!(
        "[mtp-round-prof] copy busy={:.3}ms h2d={:.3}MiB/round total={:.3}GiB",
        totals.copy_busy_ms / n,
        totals.h2d_bytes as f64 / n / (1024.0 * 1024.0),
        totals.h2d_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "[mtp-round-prof] gpu span={:.3}ms busy={:.3}ms expert={:.3}ms other={:.3}ms idle={:.3}ms copy_wait={:.3}ms",
        totals.gpu_span_ms / n,
        totals.gpu_busy_ms / n,
        totals.gpu_expert_ms / n,
        totals.gpu_other_ms / n,
        totals.gpu_idle_ms / n,
        totals.copy_wait_ms / n
    );
    println!(
        "[mtp-round-prof] cpu expert={:.3}ms experts={:.3}/round | host waits router={:.3}ms cpu_latent={:.3}ms verify_tail={:.3}ms",
        totals.cpu_expert_ms / n,
        totals.cpu_experts as f64 / n,
        totals.router_wait_ms / n,
        totals.cpu_latent_wait_ms / n,
        totals.verify_tail_wait_ms / n
    );
    println!(
        "[mtp-round-prof] overlaps derived: copy&gpu={:.3}ms cpu&gpu={:.3}ms cpu&copy={:.3}ms nothing={:.3}ms",
        totals.copy_gpu_ms / n,
        totals.cpu_gpu_ms / n,
        totals.cpu_copy_ms / n,
        totals.nothing_ms / n
    );
    let layer_ratio = if totals.moe_layers > 0 {
        100.0 * totals.ssd_layers as f64 / totals.moe_layers as f64
    } else {
        0.0
    };
    println!(
        "[mtp-round-prof] layers moe={:.3}/round ssd_miss_layers={:.3}/round ratio={:.2}% rounds_with_ssd={} ssd={:.3}MiB/round reads={:.3}/round",
        totals.moe_layers as f64 / n,
        totals.ssd_layers as f64 / n,
        layer_ratio,
        totals.rounds_with_ssd,
        totals.ssd_bytes as f64 / n / (1024.0 * 1024.0),
        totals.ssd_reads as f64 / n
    );
    println!(
        "[mtp-round-prof] note: measured GPU span runs from verify origin to the event queued before its existing final sync; busy subtracts CPU/router/latent-wait idle and copy waits; other GPU is derived; copy/CPU/GPU overlaps are derived from aligned event and host intervals; the GPU-only copy is the pass-fetch kernel span; the draft is timed on the host and is not part of the GPU span"
    );
}
