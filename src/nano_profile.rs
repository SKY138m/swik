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
    start: usize,
    end: usize,
    depth: usize,
}

struct OpenSpan {
    name: &'static str,
    start: usize,
}

#[derive(Default)]
struct ProfileData {
    token_active: bool,
    token_start: Option<Instant>,
    open: Vec<OpenSpan>,
    spans: Vec<Span>,
    token_kernel_counts: BTreeMap<String, u64>,
    kernel_totals: BTreeMap<String, u64>,
    group_totals: BTreeMap<&'static str, GroupStat>,
    host_totals: BTreeMap<&'static str, (u64, f64)>,
    // One pair of events per span is created once and then re-recorded for
    // every token.  Creating and destroying two HIP events for each of the
    // ~900 decode spans cost several milliseconds of host time per token and
    // showed up as GPU idle bubbles inside the measured spans.
    event_pool: Vec<GpuEvent>,
    events_used: usize,
    tokens: u64,
    total_wall_s: f64,
    total_gpu_s: f64,
}

thread_local! {
    static DATA: RefCell<ProfileData> = RefCell::new(ProfileData::default());
}

static HOST_ENABLED: AtomicBool = AtomicBool::new(false);

/// Host-only decode timing, enabled by `SWIK_NANO_HOST_PROFILE`.  It never
/// records GPU events or synchronizes a stream, so it can run without the
/// extra end-of-token sync that the GPU profile needs.
#[derive(Default)]
struct HostProfileData {
    token_active: bool,
    token_start: Option<Instant>,
    tokens: u64,
    total_wall_s: f64,
    items: BTreeMap<&'static str, (u64, f64)>,
    spans: BTreeMap<&'static str, (u64, f64)>,
    open_spans: Vec<(&'static str, Instant)>,
    kernel_counts: BTreeMap<String, u64>,
}

thread_local! {
    static HOST_DATA: RefCell<HostProfileData> = RefCell::new(HostProfileData::default());
}

fn is_kernel_name(name: &str) -> bool {
    !(name.starts_with("event_")
        || name.starts_with("stream_")
        || name.starts_with("memcpy")
        || name.starts_with("hip_"))
}

fn top_only_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SWIK_NANO_PROFILE_TOP_ONLY")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

fn record_pooled(data: &mut ProfileData, stream: &GpuStream) -> Option<usize> {
    let index = data.events_used;
    if index < data.event_pool.len() {
        if data.event_pool[index].record(Some(stream)).is_ok() {
            data.events_used += 1;
            return Some(index);
        }
        return None;
    }
    let event = GpuEvent::new().ok()?;
    event.record(Some(stream)).ok()?;
    data.event_pool.push(event);
    data.events_used += 1;
    Some(index)
}

/// Turn on profiling and discard any earlier samples.
pub fn enable() {
    ENABLED.store(true, Ordering::SeqCst);
    DATA.with(|data| *data.borrow_mut() = ProfileData::default());
}

pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

fn host_enabled() -> bool {
    HOST_ENABLED.load(Ordering::Relaxed)
}

fn host_record(name: &'static str, secs: f64) {
    if !host_enabled() || !secs.is_finite() || secs < 0.0 {
        return;
    }
    HOST_DATA.with(|data| {
        let mut data = data.borrow_mut();
        if !data.token_active {
            return;
        }
        let entry = data.items.entry(name).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += secs;
    });
}

/// Start host-only decode timing after the same warmup as the GPU profile.
/// The environment variable is read once; unset means every timer stays inert.
pub fn host_profile_start() {
    if host_enabled() {
        return;
    }
    let enabled = std::env::var("SWIK_NANO_HOST_PROFILE")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false);
    if !enabled {
        return;
    }
    HOST_DATA.with(|data| *data.borrow_mut() = HostProfileData::default());
    HOST_ENABLED.store(true, Ordering::SeqCst);
}

/// Start one host-timed decode token.
pub fn host_begin_token() {
    if !host_enabled() {
        return;
    }
    HOST_DATA.with(|data| {
        let mut data = data.borrow_mut();
        data.token_active = true;
        data.token_start = Some(Instant::now());
        data.open_spans.clear();
    });
}

/// Finish one host-timed decode token.
pub fn host_end_token() {
    if !host_enabled() {
        return;
    }
    HOST_DATA.with(|data| {
        let mut data = data.borrow_mut();
        if let Some(start) = data.token_start.take() {
            data.total_wall_s += start.elapsed().as_secs_f64();
            data.tokens += 1;
        }
        data.token_active = false;
        data.open_spans.clear();
    });
}

/// Start a nested host interval.  Returns `None` when host timing is off.
#[inline]
pub fn host_mark() -> Option<Instant> {
    if host_enabled() {
        Some(Instant::now())
    } else {
        None
    }
}

/// Record one host interval started by [`host_mark`].
pub fn host_done(name: &'static str, start: Option<Instant>) {
    if let Some(start) = start {
        host_record(name, start.elapsed().as_secs_f64());
    }
}

fn host_span_begin(name: &'static str) {
    if !host_enabled() {
        return;
    }
    HOST_DATA.with(|data| {
        let mut data = data.borrow_mut();
        if !data.token_active {
            return;
        }
        data.open_spans.push((name, Instant::now()));
    });
}

fn host_span_end() {
    if !host_enabled() {
        return;
    }
    HOST_DATA.with(|data| {
        let mut data = data.borrow_mut();
        let Some((name, start)) = data.open_spans.pop() else {
            return;
        };
        if !data.token_active {
            return;
        }
        let entry = data.spans.entry(name).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += start.elapsed().as_secs_f64();
    });
}

fn host_kernel(name: &str) {
    if !host_enabled() || !is_kernel_name(name) {
        return;
    }
    HOST_DATA.with(|data| {
        let mut data = data.borrow_mut();
        if !data.token_active {
            return;
        }
        *data.kernel_counts.entry(name.to_string()).or_insert(0) += 1;
    });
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
        data.open.clear();
        data.spans.clear();
        data.events_used = 0;
        data.token_kernel_counts.clear();
    });
}

/// Start a GPU-only group span.  Spans may be nested; each pair is recorded
/// separately so a parent group can be broken down without changing callers.
pub fn span_begin(name: &'static str, stream: &GpuStream) {
    host_span_begin(name);
    if !is_enabled() {
        return;
    }
    DATA.with(|data| {
        let mut data = data.borrow_mut();
        if !data.token_active || data.open.len() >= 64 {
            return;
        }
        if top_only_enabled() && !data.open.is_empty() {
            // Keep the span stack balanced without recording an event pair
            // for a nested span.
            data.open.push(OpenSpan {
                name,
                start: usize::MAX,
            });
            return;
        }
        if let Some(start) = record_pooled(&mut data, stream) {
            data.open.push(OpenSpan { name, start });
        }
    });
}

/// Close the current GPU-only group span.
pub fn span_end(stream: &GpuStream) {
    host_span_end();
    if !is_enabled() {
        return;
    }
    DATA.with(|data| {
        let mut data = data.borrow_mut();
        let Some(open) = data.open.pop() else {
            return;
        };
        if open.start == usize::MAX {
            return;
        }
        let depth = data.open.len() + 1;
        if let Some(end) = record_pooled(&mut data, stream) {
            data.spans.push(Span {
                name: open.name,
                start: open.start,
                end,
                depth,
            });
        }
    });
}

/// Record a host-side wait or setup interval for the current token.  This is
/// the complement of the GPU event spans and exists only for `--gpu-profile`.
pub fn note_host(name: &'static str, secs: f64) {
    host_record(name, secs);
    if !is_enabled() || !secs.is_finite() || secs < 0.0 {
        return;
    }
    DATA.with(|data| {
        let mut data = data.borrow_mut();
        if !data.token_active {
            return;
        }
        let entry = data.host_totals.entry(name).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += secs;
    });
}

/// Count one successful GPU FFI call by its `check_hip` context name.
pub fn note_kernel(name: &str) {
    host_kernel(name);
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
        // Unbalanced spans are dropped rather than attributed incorrectly.
        data.open.clear();
        let mut gpu_s = 0.0;
        let spans = std::mem::take(&mut data.spans);
        for span in spans {
            if span.start < data.events_used
                && span.end < data.events_used
                && let Ok(ms) =
                    GpuEvent::elapsed_ms(&data.event_pool[span.start], &data.event_pool[span.end])
            {
                let secs = ms as f64 / 1000.0;
                // Nested spans are reported individually but only top-level
                // spans count toward the token's GPU total; otherwise the
                // host gap (wall - GPU) would subtract a span twice.
                if span.depth == 1 {
                    gpu_s += secs;
                }
                let group = data.group_totals.entry(span.name).or_default();
                group.spans += 1;
                group.time_s += secs;
            }
        }
        data.events_used = 0;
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
            data.host_totals.clone(),
        ))
    });
    DATA.with(|data| *data.borrow_mut() = ProfileData::default());
    let Some((tokens, wall_s, gpu_s, groups, kernels, host)) = snapshot else {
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
    let mut host: Vec<(&'static str, (u64, f64))> = host.into_iter().collect();
    host.sort_by(|a, b| {
        b.1.1
            .partial_cmp(&a.1.1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (name, (count, time_s)) in host {
        println!(
            "[gpu-prof] host  {:<22} calls={:>6.2}/tok time={:>8.3}ms/tok avg={:>7.3}ms",
            name,
            count as f64 / denom,
            time_s * 1000.0 / denom,
            time_s * 1000.0 / count as f64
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

/// Print and clear the host-only profile.  Safe to call when disabled.
pub fn print_host_summary() {
    if !HOST_ENABLED.swap(false, Ordering::SeqCst) {
        return;
    }
    let snapshot = HOST_DATA.with(|data| {
        let data = data.borrow();
        if data.tokens == 0 {
            return None;
        }
        Some((
            data.tokens,
            data.total_wall_s,
            data.items.clone(),
            data.spans.clone(),
            data.kernel_counts.clone(),
        ))
    });
    HOST_DATA.with(|data| *data.borrow_mut() = HostProfileData::default());
    let Some((tokens, wall_s, items, spans, kernels)) = snapshot else {
        return;
    };
    let denom = tokens as f64;
    println!(
        "[host-prof] tokens={} avg_wall={:.3}ms",
        tokens,
        wall_s * 1000.0 / denom
    );
    let mut items: Vec<(&'static str, (u64, f64))> = items.into_iter().collect();
    items.sort_by(|a, b| {
        b.1.1
            .partial_cmp(&a.1.1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (name, (count, time_s)) in items {
        println!(
            "[host-prof] item  {:<30} calls={:>7.2}/tok time={:>8.3}ms/tok avg={:>7.3}ms",
            name,
            count as f64 / denom,
            time_s * 1000.0 / denom,
            time_s * 1000.0 / count as f64
        );
    }
    let mut spans: Vec<(&'static str, (u64, f64))> = spans.into_iter().collect();
    spans.sort_by(|a, b| {
        b.1.1
            .partial_cmp(&a.1.1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (name, (count, time_s)) in spans {
        println!(
            "[host-prof] span  {:<30} spans={:>6.2}/tok time={:>8.3}ms/tok avg={:>7.3}ms",
            name,
            count as f64 / denom,
            time_s * 1000.0 / denom,
            time_s * 1000.0 / count as f64
        );
    }
    let total_kernels: u64 = kernels.values().sum();
    println!(
        "[host-prof] ffi_calls_total={} per_token={:.2}",
        total_kernels,
        total_kernels as f64 / denom
    );
    let mut kernels: Vec<(String, u64)> = kernels.into_iter().collect();
    kernels.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (name, count) in kernels {
        println!(
            "[host-prof] kernel {:<48} {:>7.2}/tok  ({})",
            name,
            count as f64 / denom,
            count
        );
    }
    println!(
        "[host-prof] note: host-only timings; no GPU events or extra stream syncs. Span times include nested calls where the source nests them."
    );
}
