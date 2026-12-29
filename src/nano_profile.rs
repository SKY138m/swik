//! Lightweight decode profile for Task 17.
//!
//! The ROCm kernel profiler is not installed on this PC, so this module keeps
//! two cheap observations instead: HIP event spans around the large decode
//! groups and a kernel-name launch counter fed from `gpu::check_hip`.  Both
//! are no-ops unless a command enables the profile.
//!
//! Event spans are GPU-only intervals; host waits (router D2H, warehouse
//! copies, stream sync) are outside them.  `end_token` synchronizes once so
//! the span elapsed times can be read.  Profile-mode wall time therefore
//! includes an extra token-boundary sync; use a normal run for A/B speed.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::gpu::{GpuEvent, GpuStream};

static ENABLED: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Default)]
struct GroupStat {
    spans: u64,
    time_s: f64,
}

struct Span {
    name: &'static str,
    start: GpuEvent,
    end: GpuEvent,
}

struct OpenSpan {
    name: &'static str,
    start: GpuEvent,
}

#[derive(Default)]
struct ProfileData {
    token_active: bool,
    token_start: Option<Instant>,
    open: Option<OpenSpan>,
    spans: Vec<Span>,
    token_kernel_counts: BTreeMap<String, u64>,
    kernel_totals: BTreeMap<String, u64>,
    group_totals: BTreeMap<&'static str, GroupStat>,
    tokens: u64,
    total_wall_s: f64,
    total_gpu_s: f64,
}

thread_local! {
    static DATA: RefCell<ProfileData> = RefCell::new(ProfileData::default());
}

fn is_kernel_name(name: &str) -> bool {
    !(name.starts_with("event_")
        || name.starts_with("stream_")
        || name.starts_with("memcpy")
        || name.starts_with("hip_"))
}

/// Turn on profiling and discard any earlier samples.
pub fn enable() {
    ENABLED.store(true, Ordering::SeqCst);
    DATA.with(|data| *data.borrow_mut() = ProfileData::default());
}

pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Start a decode token.  Called once from `forward_token_impl`.
pub fn begin_token() {
    if !is_enabled() {
        return;
    }
    DATA.with(|data| {
        let mut data = data.borrow_mut();
        data.token_active = true;
        data.token_start = Some(Instant::now());
        data.open = None;
        data.spans.clear();
        data.token_kernel_counts.clear();
    });
}

/// Start a GPU-only group span.  Nested spans are ignored.
pub fn span_begin(name: &'static str, stream: &GpuStream) {
    if !is_enabled() {
        return;
    }
    DATA.with(|data| {
        let mut data = data.borrow_mut();
        if !data.token_active || data.open.is_some() {
            return;
        }
        if let Ok(event) = GpuEvent::new()
            && event.record(Some(stream)).is_ok()
        {
            data.open = Some(OpenSpan { name, start: event });
        }
    });
}

/// Close the current GPU-only group span.
pub fn span_end(stream: &GpuStream) {
    if !is_enabled() {
        return;
    }
    DATA.with(|data| {
        let mut data = data.borrow_mut();
        let Some(open) = data.open.take() else {
            return;
        };
        if let Ok(end) = GpuEvent::new()
            && end.record(Some(stream)).is_ok()
        {
            data.spans.push(Span {
                name: open.name,
                start: open.start,
                end,
            });
        }
    });
}

/// Count one successful GPU FFI call by its `check_hip` context name.
pub fn note_kernel(name: &str) {
    if !is_enabled() || !is_kernel_name(name) {
        return;
    }
    DATA.with(|data| {
        let mut data = data.borrow_mut();
        if !data.token_active {
            return;
        }
        *data
            .token_kernel_counts
            .entry(name.to_string())
            .or_insert(0) += 1;
    });
}

/// Finish a decode token, sync once, and fold its spans into the averages.
/// Called once from `forward_token_impl`.
pub fn end_token(stream: &GpuStream) {
    if !is_enabled() {
        return;
    }
    let _ = stream.sync();
    DATA.with(|data| {
        let mut data = data.borrow_mut();
        if !data.token_active {
            return;
        }
        data.token_active = false;
        // An unbalanced span is dropped rather than attributed incorrectly.
        data.open = None;
        let mut gpu_s = 0.0;
        let spans = std::mem::take(&mut data.spans);
        for span in spans {
            if let Ok(ms) = GpuEvent::elapsed_ms(&span.start, &span.end) {
                let secs = ms as f64 / 1000.0;
                gpu_s += secs;
                let group = data.group_totals.entry(span.name).or_default();
                group.spans += 1;
                group.time_s += secs;
            }
        }
        data.total_gpu_s += gpu_s;
        if let Some(start) = data.token_start.take() {
            data.total_wall_s += start.elapsed().as_secs_f64();
        }
        let counts = std::mem::take(&mut data.token_kernel_counts);
        for (name, count) in counts {
            *data.kernel_totals.entry(name).or_insert(0) += count;
        }
        data.tokens += 1;
    });
}

/// Print the accumulated profile and clear it.  Safe to call when disabled.
pub fn print_summary() {
    if !ENABLED.swap(false, Ordering::SeqCst) {
        return;
    }
    let snapshot = DATA.with(|data| {
        let data = data.borrow();
        if data.tokens == 0 {
            return None;
        }
        Some((
            data.tokens,
            data.total_wall_s,
            data.total_gpu_s,
            data.group_totals.clone(),
            data.kernel_totals.clone(),
        ))
    });
    DATA.with(|data| *data.borrow_mut() = ProfileData::default());
    let Some((tokens, wall_s, gpu_s, groups, kernels)) = snapshot else {
        return;
    };
    let denom = tokens as f64;
    println!(
        "[gpu-prof] tokens={} avg_wall={:.3}ms avg_gpu_groups={:.3}ms host_gap={:.3}ms",
        tokens,
        wall_s * 1000.0 / denom,
        gpu_s * 1000.0 / denom,
        (wall_s - gpu_s) * 1000.0 / denom
    );
    let mut groups: Vec<(&'static str, GroupStat)> = groups.into_iter().collect();
    groups.sort_by(|a, b| {
        b.1.time_s
            .partial_cmp(&a.1.time_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (name, group) in groups {
        println!(
            "[gpu-prof] group {:<22} spans={:>6.2}/tok time={:>8.3}ms/tok avg={:>7.3}ms",
            name,
            group.spans as f64 / denom,
            group.time_s * 1000.0 / denom,
            group.time_s * 1000.0 / group.spans as f64
        );
    }
    let total_kernels: u64 = kernels.values().sum();
    println!(
        "[gpu-prof] ffi_calls_total={} per_token={:.2}",
        total_kernels,
        total_kernels as f64 / denom
    );
    let mut kernels: Vec<(String, u64)> = kernels.into_iter().collect();
    kernels.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (name, count) in kernels {
        println!(
            "[gpu-prof] kernel {:<48} {:>7.2}/tok  ({})",
            name,
            count as f64 / denom,
            count
        );
    }
    println!(
        "[gpu-prof] note: ffi_calls_total counts successful FFI kernel-wrapper calls, not actual GPU dispatches; graph_launch is one call for a layer's kernels and memcpy calls are excluded. Spans are GPU-only event intervals; host gaps include router D2H, expert copies, allocations and one end-of-token sync"
    );
}
