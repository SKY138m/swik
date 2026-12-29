//! GPU-side probe: PCIe expert transfers (both real paths), combined CPU+PCIe
//! throughput, and the GPU -> CPU -> GPU flag round trip.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::gpu::{self, DeviceBuf, GpuEvent, GpuStream, HostPinnedBuf};

use super::cpu::CpuExpertKernel;
use super::rules::{EXPERT_AVG_BYTES, GIB};
use super::system::{CpuUsageSnapshot, other_cpu_pct};

pub fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

/// Identify the card from the real CU count plus VRAM size; the gfx target
/// and driver name alone are not enough (RX 9070 vs 9070 XT; R9700 shares 64
/// CUs with the 9070 XT but has 32 GiB). The name is only used when it
/// explicitly names one of the known boards.
pub fn gpu_model_label(
    driver_name: &str,
    arch: &str,
    cu_count: i32,
    vram_bytes: u64,
) -> String {
    let upper = driver_name.to_uppercase();
    let gib = vram_bytes as f64 / GIB as f64;
    let near = |lo: f64, hi: f64| gib >= lo && gib <= hi;
    if upper.contains("R9700") {
        return "Radeon PRO R9700".to_string();
    }
    if upper.contains("9060") {
        return "Radeon RX 9060 XT".to_string();
    }
    match (cu_count, near(15.0, 17.0), near(30.0, 34.0), near(7.5, 9.5)) {
        (56, true, _, _) => "Radeon RX 9070".to_string(),
        (64, true, _, _) => "Radeon RX 9070 XT".to_string(),
        (64, _, true, _) => "Radeon PRO R9700".to_string(),
        (48, true, _, _) => "Radeon RX 9070 GRE".to_string(),
        (32, true, _, _) | (32, _, _, true) => "Radeon RX 9060 XT".to_string(),
        _ => format!("{driver_name} ({arch}, {cu_count} CU, {gib:.1} GiB)"),
    }
}

#[cfg(target_os = "linux")]
fn pcie_generation(speed: &str) -> Option<&'static str> {
    let gts = speed.split_whitespace().next()?.parse::<f64>().ok()?;
    Some(match gts.round() as i32 {
        3 => "PCIe 1.x",
        5 => "PCIe 2.0",
        8 => "PCIe 3.0",
        16 => "PCIe 4.0",
        32 => "PCIe 5.0",
        64 => "PCIe 6.0",
        _ => return None,
    })
}

#[cfg(target_os = "linux")]
fn read_sysfs_abs(dir: &std::path::Path, name: &str) -> Option<String> {
    std::fs::read_to_string(dir.join(name))
        .ok()
        .map(|s| s.trim().to_string())
}

struct PciePathInfo {
    /// Slowest currently negotiated link along the GPU-to-host path.
    effective_current: String,
    /// Slowest maximum capability along the GPU-to-host path.
    effective_max: String,
    /// What the GPU endpoint itself reports as its current link.
    endpoint_current: String,
}

#[cfg(target_os = "linux")]
fn link_speed_gts(speed: &str) -> Option<f64> {
    speed.split_whitespace().next()?.parse::<f64>().ok()
}

#[cfg(target_os = "linux")]
fn format_link(speed_gts: f64, width: u32) -> String {
    let speed = format!("{speed_gts:.1} GT/s");
    match pcie_generation(&speed) {
        Some(g) => format!("{g} x{width} ({speed} x{width})"),
        None => format!("{speed} x{width}"),
    }
}

/// Walk the resolved sysfs path from the GPU endpoint to the host bridge and
/// take the slowest link on the path. The endpoint often reports a 5.0 link
/// even when the host root port negotiates PCIe 3.0; the path minimum is what
/// the transfer actually uses.
#[cfg(target_os = "linux")]
fn pcie_path_info(pci_bus_id: &str) -> PciePathInfo {
    let endpoint = format!("/sys/bus/pci/devices/{pci_bus_id}");
    let resolved = std::fs::canonicalize(&endpoint).unwrap_or_else(|_| std::path::PathBuf::from(&endpoint));
    let mut cur_min_speed = f64::INFINITY;
    let mut cur_min_width = u32::MAX;
    let mut max_min_speed = f64::INFINITY;
    let mut max_min_width = u32::MAX;
    let mut endpoint_current = "unknown".to_string();
    let mut found = false;
    let mut dir = Some(resolved.as_path());
    while let Some(d) = dir {
        let cur_speed = read_sysfs_abs(d, "current_link_speed");
        let max_speed = read_sysfs_abs(d, "max_link_speed");
        if cur_speed.is_some() || max_speed.is_some() {
            let cur_w = read_sysfs_abs(d, "current_link_width")
                .and_then(|v| v.parse::<u32>().ok());
            let max_w = read_sysfs_abs(d, "max_link_width")
                .and_then(|v| v.parse::<u32>().ok());
            if let Some(s) = cur_speed.as_deref().and_then(link_speed_gts) {
                cur_min_speed = cur_min_speed.min(s);
                if let Some(w) = cur_w {
                    cur_min_width = cur_min_width.min(w);
                }
                if !found {
                    endpoint_current = format_link(s, cur_w.unwrap_or(0));
                }
                found = true;
            }
            if let Some(s) = max_speed.as_deref().and_then(link_speed_gts) {
                max_min_speed = max_min_speed.min(s);
                if let Some(w) = max_w {
                    max_min_width = max_min_width.min(w);
                }
            }
        }
        dir = d.parent();
    }
    let effective_current = if cur_min_speed.is_finite() && cur_min_width != u32::MAX {
        format_link(cur_min_speed, cur_min_width)
    } else {
        "unknown".to_string()
    };
    let effective_max = if max_min_speed.is_finite() && max_min_width != u32::MAX {
        format_link(max_min_speed, max_min_width)
    } else {
        "unknown".to_string()
    };
    PciePathInfo {
        effective_current,
        effective_max,
        endpoint_current,
    }
}

#[cfg(not(target_os = "linux"))]
fn pcie_path_info(_pci_bus_id: &str) -> PciePathInfo {
    PciePathInfo {
        effective_current: "unknown".to_string(),
        effective_max: "unknown".to_string(),
        endpoint_current: "unknown".to_string(),
    }
}

/// True compute-unit count from KFD topology. On RDNA4 HIP's
/// `multiProcessorCount` reports 28 for a 56-CU RX 9070, so the driver value
/// cannot be used directly to tell RX 9070 (56 CU) from RX 9070 XT (64 CU).
#[cfg(target_os = "linux")]
fn kfd_cu_count(pci_bus_id: &str) -> Option<i32> {
    let mut parts = pci_bus_id.split(|c| c == ':' || c == '.');
    let domain = u32::from_str_radix(parts.next()?, 16).ok()?;
    let bus = u32::from_str_radix(parts.next()?, 16).ok()?;
    let dev = u32::from_str_radix(parts.next()?, 16).ok()?;
    let func = parts.next()?.parse::<u32>().ok()?;
    let location = ((domain & 0xffff) << 16) | (bus << 8) | (dev << 3) | func;
    let dir = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes").ok()?;
    for ent in dir.flatten() {
        let text = std::fs::read_to_string(ent.path().join("properties")).ok()?;
        let mut loc = None;
        let mut simd_count = None;
        let mut simd_per_cu = None;
        let mut gfx = None;
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let key = it.next().unwrap_or("");
            let val = it.next().and_then(|v| v.parse::<u64>().ok());
            match key {
                "location_id" => loc = val,
                "simd_count" => simd_count = val,
                "simd_per_cu" => simd_per_cu = val,
                "gfx_target_version" => gfx = val,
                _ => {}
            }
        }
        if gfx.unwrap_or(0) == 0 || loc != Some(location as u64) {
            continue;
        }
        let count = simd_count?;
        let per_cu = simd_per_cu?;
        if per_cu > 0 {
            return Some((count / per_cu) as i32);
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn kfd_cu_count(_pci_bus_id: &str) -> Option<i32> {
    None
}

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub driver_name: String,
    pub model: String,
    pub arch: String,
    pub cu_count: i32,
    pub vram_bytes: u64,
    pub pci_bus_id: String,
    /// Slowest current link along the GPU-to-host path.
    pub pcie_link: String,
    /// Slowest maximum link capability along the GPU-to-host path.
    pub pcie_max_link: String,
    /// What the GPU endpoint alone reports (often much higher than the path).
    pub pcie_endpoint_link: String,
    pub rocm_version: String,
    pub driver_version: String,
    pub kernel_release: String,
}

pub fn gpu_info(device_id: i32) -> Result<GpuInfo, String> {
    let dev = gpu::init_device(device_id)?;
    let (rt, drv) = gpu::hip_versions().unwrap_or((0, 0));
    let bus = gpu::pci_bus_id(device_id).unwrap_or_else(|_| "unknown".to_string());
    let pcie = pcie_path_info(&bus);
    let kernel_release = crate::platform::os_release();
    let raw_cu = dev.cu_count;
    let cu_count = kfd_cu_count(&bus).unwrap_or_else(|| {
        if dev.arch.starts_with("gfx120") {
            raw_cu * 2
        } else {
            raw_cu
        }
    });
    Ok(GpuInfo {
        model: gpu_model_label(&dev.name, &dev.arch, cu_count, dev.total_mem_bytes as u64),
        driver_name: dev.name,
        arch: dev.arch,
        cu_count,
        vram_bytes: dev.total_mem_bytes as u64,
        pci_bus_id: bus,
        pcie_link: pcie.effective_current,
        pcie_max_link: pcie.effective_max,
        pcie_endpoint_link: pcie.endpoint_current,
        rocm_version: format_hip_version(rt),
        driver_version: format_hip_version(drv),
        kernel_release,
    })
}

fn format_hip_version(v: i32) -> String {
    if v <= 0 {
        return "unknown".to_string();
    }
    let major = v / 10_000_000;
    let minor = (v % 10_000_000) / 100_000;
    let patch = v % 100_000;
    format!("{major}.{minor}.{patch}")
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PcieSampleSet {
    pub samples: Vec<f64>,
    pub best_gbs: f64,
    pub spread: f64,
    pub other_cpu_pct: f64,
    pub temporary: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PcieMeasurement {
    pub l_staging: Option<PcieSampleSet>,
    pub l_direct: Option<PcieSampleSet>,
    pub s_staging: Option<PcieSampleSet>,
    pub s_direct: Option<PcieSampleSet>,
    /// CPU and PCIe portions of the best combined sample (GB/s).
    pub s_staging_r_gbs: Option<f64>,
    pub s_staging_l_gbs: Option<f64>,
    pub s_direct_r_gbs: Option<f64>,
    pub s_direct_l_gbs: Option<f64>,
    pub pinned_ram_bytes: u64,
    pub staging_ring: usize,
    pub errors: Vec<String>,
    pub temporary: bool,
}

pub struct PcieOptions {
    pub samples: usize,
    pub l_chunks: usize,
    pub s_target_ms: u64,
    pub staging_buffers: usize,
    pub pinned_bytes: usize,
}

impl Default for PcieOptions {
    fn default() -> Self {
        Self {
            samples: 3,
            l_chunks: 512,
            s_target_ms: 350,
            staging_buffers: 12,
            pinned_bytes: 256 << 20,
        }
    }
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn spread_pct(samples: &[f64]) -> f64 {
    let min = samples.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = samples.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if min > 0.0 {
        (max - min) / min * 100.0
    } else {
        0.0
    }
}

fn make_sample_set(samples: Vec<f64>, other_cpu_pct: f64) -> PcieSampleSet {
    let best_gbs = samples.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let spread = spread_pct(&samples);
    let temporary = spread > 10.0 || other_cpu_pct > 20.0;
    PcieSampleSet {
        samples,
        best_gbs,
        spread,
        other_cpu_pct,
        temporary,
    }
}

/// Stage pageable RAM through a ring of pinned buffers and send each 2.09 MB
/// chunk to VRAM asynchronously. Both the staging copy and the PCIe time are
/// included in the measured throughput.
fn transfer_staging(
    stream: &GpuStream,
    dev_base: *mut c_void,
    pinned: &mut [HostPinnedBuf],
    events: &mut [GpuEvent],
    src: &[u8],
    n_chunks: usize,
    state: &mut u64,
) -> Result<(), String> {
    let ring = pinned.len();
    let chunk = pinned[0].len();
    let n_src = src.len() / chunk;
    if n_src == 0 {
        return Err("source buffer too small for a staging chunk".to_string());
    }
    for i in 0..n_chunks {
        let slot = i % ring;
        if i >= ring {
            events[slot].synchronize()?;
        }
        let off = (next_u64(state) % n_src as u64) as usize * chunk;
        let dst = pinned[slot].as_mut_ptr();
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(off), dst, chunk);
        }
        let dev_ptr = unsafe { (dev_base as *mut u8).add(slot * chunk) as *mut c_void };
        gpu::memcpy_h2d_async(
            dev_ptr,
            pinned[slot].as_ptr() as *const c_void,
            chunk,
            Some(stream),
        )?;
        events[slot].record(Some(stream))?;
    }
    stream.sync()?;
    Ok(())
}

/// Send from pinned RAM straight to VRAM, one 2.09 MB copy per chunk.
fn transfer_direct(
    stream: &GpuStream,
    dev_base: *mut c_void,
    pinned_src: &[u8],
    ring: usize,
    n_chunks: usize,
    state: &mut u64,
) -> Result<(), String> {
    let chunk = EXPERT_AVG_BYTES as usize;
    let n_src = pinned_src.len() / chunk;
    if n_src == 0 {
        return Err("pinned source buffer too small for one chunk".to_string());
    }
    for i in 0..n_chunks {
        let off = (next_u64(state) % n_src as u64) as usize * chunk;
        let slot = i % ring;
        let dev_ptr = unsafe { (dev_base as *mut u8).add(slot * chunk) as *mut c_void };
        let src_ptr = unsafe { pinned_src.as_ptr().add(off) as *const c_void };
        gpu::memcpy_h2d_async(dev_ptr, src_ptr, chunk, Some(stream))?;
        // Keep the command queue bounded on long runs.
        if (i + 1) % 256 == 0 {
            stream.sync()?;
        }
    }
    stream.sync()?;
    Ok(())
}

fn measure_l(
    kind: TransferKind,
    samples: usize,
    chunks: usize,
    chunk: usize,
    stream: &GpuStream,
    dev_base: *mut c_void,
    pinned: &mut [HostPinnedBuf],
    events: &mut [GpuEvent],
    src: &[u8],
    pinned_src: Option<&[u8]>,
    ring: usize,
    snapshot: &dyn Fn() -> CpuUsageSnapshot,
    ncpu: usize,
) -> Result<PcieSampleSet, String> {
    let mut rates = Vec::with_capacity(samples);
    let mut other_max = 0.0f64;
    for s in 0..samples {
        let mut state = 0x1111_0000 + (s as u64) * 0x101 + kind as u64;
        let before = snapshot();
        let t0 = Instant::now();
        match kind {
            TransferKind::Staging => {
                transfer_staging(stream, dev_base, pinned, events, src, chunks, &mut state)?
            }
            TransferKind::Direct => {
                let p = pinned_src.ok_or("pinned RAM not available")?;
                transfer_direct(stream, dev_base, p, ring, chunks, &mut state)?
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let other = other_cpu_pct(before, snapshot(), elapsed, ncpu);
        other_max = other_max.max(other);
        rates.push(chunks as f64 * chunk as f64 / elapsed.max(1e-9) / 1e9);
    }
    Ok(make_sample_set(rates, other_max))
}

#[derive(Clone, Copy)]
enum TransferKind {
    Staging,
    Direct,
}

impl TransferKind {
    fn as_u64(self) -> u64 {
        match self {
            TransferKind::Staging => 1,
            TransferKind::Direct => 2,
        }
    }
}

struct CombinedSample {
    cpu_gbs: f64,
    pcie_gbs: f64,
    s_gbs: f64,
    elapsed_secs: f64,
}

/// Run CPU expert compute and PCIe transfers at the same time for roughly
/// `target_ms`. Returns the combined throughput S and its components.
fn s_one_sample(
    kind: TransferKind,
    n_chunks: usize,
    cpu_kernel: &dyn CpuExpertKernel,
    cpu_threads: usize,
    weights: &[u8],
    x: &[i8],
    chunk: usize,
    stream: &GpuStream,
    dev_base: *mut c_void,
    pinned: &mut [HostPinnedBuf],
    events: &mut [GpuEvent],
    pinned_src: Option<&[u8]>,
    ring: usize,
    seed: u64,
) -> Result<CombinedSample, String> {
    let chunk_blocks = chunk / super::cpu::IQ2S_BLOCK_BYTES;
    let chunk_bytes = chunk_blocks * super::cpu::IQ2S_BLOCK_BYTES;
    let n_src = weights.len() / chunk_bytes;
    if n_src == 0 {
        return Err("weight buffer too small for a combined sample".to_string());
    }
    let stop = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(cpu_threads + 1));
    let result = std::thread::scope(|scope| -> Result<CombinedSample, String> {
        let mut handles = Vec::with_capacity(cpu_threads);
        for tid in 0..cpu_threads {
            let stop = Arc::clone(&stop);
            let barrier = Arc::clone(&barrier);
            handles.push(scope.spawn(move || -> (u64, f32) {
                let mut state = seed
                    ^ (tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ 0xA5A5_5A5A_1234_5678;
                let mut out = vec![0f32; 1];
                let mut bytes = 0u64;
                barrier.wait();
                while !stop.load(Ordering::Relaxed) {
                    let idx = (next_u64(&mut state) % n_src as u64) as usize;
                    let off = idx * chunk_bytes;
                    out[0] = 0.0;
                    cpu_kernel.blocks(
                        &weights[off..off + chunk_bytes],
                        chunk_blocks,
                        x,
                        1,
                        &mut out,
                    );
                    bytes += chunk_bytes as u64;
                }
                std::hint::black_box(out[0]);
                (bytes, out[0])
            }));
        }
        barrier.wait();
        let mut state = seed ^ 0xF00D_BEEF;
        let t0 = Instant::now();
        // Do not use `?` before `stop` is set: workers must always be told to
        // stop before the scope waits for them.
        let transfer = match kind {
            TransferKind::Staging => {
                transfer_staging(stream, dev_base, pinned, events, weights, n_chunks, &mut state)
            }
            TransferKind::Direct => match pinned_src {
                Some(p) => transfer_direct(stream, dev_base, p, ring, n_chunks, &mut state),
                None => Err("pinned RAM not available".to_string()),
            },
        };
        let t1 = Instant::now();
        stop.store(true, Ordering::Relaxed);
        let joined: Vec<(u64, f32)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        transfer?;
        let elapsed = (t1 - t0).as_secs_f64().max(1e-9);
        let cpu_bytes: u64 = joined.iter().map(|(b, _)| *b).sum();
        let pcie_bytes = n_chunks as u64 * chunk as u64;
        Ok(CombinedSample {
            cpu_gbs: cpu_bytes as f64 / elapsed / 1e9,
            pcie_gbs: pcie_bytes as f64 / elapsed / 1e9,
            s_gbs: (cpu_bytes + pcie_bytes) as f64 / elapsed / 1e9,
            elapsed_secs: elapsed,
        })
    });
    result
}

fn measure_s(
    kind: TransferKind,
    samples: usize,
    target_ms: u64,
    cpu_kernel: &dyn CpuExpertKernel,
    cpu_threads: usize,
    weights: &[u8],
    x: &[i8],
    chunk: usize,
    stream: &GpuStream,
    dev_base: *mut c_void,
    pinned: &mut [HostPinnedBuf],
    events: &mut [GpuEvent],
    pinned_src: Option<&[u8]>,
    ring: usize,
    snapshot: &dyn Fn() -> CpuUsageSnapshot,
    ncpu: usize,
) -> Result<(PcieSampleSet, f64, f64), String> {
    let mut s_rates = Vec::with_capacity(samples);
    let mut cpu_rates = Vec::with_capacity(samples);
    let mut pcie_rates = Vec::with_capacity(samples);
    let mut other_max = 0.0f64;
    // Pilot sample: warm up clocks and measure the actual combined PCIe rate
    // (which is much lower on the staging path because of the extra copies),
    // then size the measured samples so each lasts about `target_ms`.
    let pilot = s_one_sample(
        kind,
        128,
        cpu_kernel,
        cpu_threads,
        weights,
        x,
        chunk,
        stream,
        dev_base,
        pinned,
        events,
        pinned_src,
        ring,
        0x8000 + kind.as_u64(),
    )?;
    let target_bytes = pilot.pcie_gbs * 1e9 * (target_ms as f64 / 1000.0);
    let n_chunks = (target_bytes / chunk as f64).ceil().clamp(64.0, 1_000_000.0) as usize;
    for s in 0..samples {
        let before = snapshot();
        let sample = s_one_sample(
            kind,
            n_chunks,
            cpu_kernel,
            cpu_threads,
            weights,
            x,
            chunk,
            stream,
            dev_base,
            pinned,
            events,
            pinned_src,
            ring,
            0x9000 + s as u64 * 37 + kind.as_u64(),
        )?;
        let after = snapshot();
        let other = other_cpu_pct(before, after, sample.elapsed_secs, ncpu);
        other_max = other_max.max(other);
        s_rates.push(sample.s_gbs);
        cpu_rates.push(sample.cpu_gbs);
        pcie_rates.push(sample.pcie_gbs);
    }
    let best_idx = s_rates
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let set = make_sample_set(s_rates, other_max);
    Ok((set, cpu_rates[best_idx], pcie_rates[best_idx]))
}

fn measure_latency(
    stream: &GpuStream,
    iters: i32,
    samples: usize,
) -> Result<(f64, Vec<f64>), String> {
    // The kernel uses flag 0 for the request and flag 32 (128 bytes later)
    // for the reply, so the two directions are on different cache lines.
    const REPLY: usize = 32;
    let flags = HostPinnedBuf::alloc(4096, true)?;
    let dev_flags = flags.device_ptr()?;
    let host_addr = flags.as_ptr() as usize;
    let mut rates = Vec::with_capacity(samples);
    for s in 0..=samples {
        let host_ptr = host_addr as *const AtomicI32;
        unsafe {
            (&*host_ptr.add(0)).store(0, Ordering::SeqCst);
            (&*host_ptr.add(REPLY)).store(0, Ordering::SeqCst);
        }
        let barrier = Arc::new(Barrier::new(2));
        let abort = Arc::new(AtomicBool::new(false));
        let abort_thread = Arc::clone(&abort);
        let barrier_thread = Arc::clone(&barrier);
        let us = std::thread::scope(|scope| -> Result<f64, String> {
            let handle = scope.spawn(move || -> Result<(), String> {
                let flags = host_addr as *const AtomicI32;
                let deadline = Instant::now() + Duration::from_secs(2);
                let mut spins = 0u32;
                barrier_thread.wait();
                for i in 1..=iters {
                    loop {
                        if abort_thread.load(Ordering::Relaxed) {
                            return Err("aborted".to_string());
                        }
                        if unsafe { (&*flags.add(0)).load(Ordering::Acquire) } == i {
                            break;
                        }
                        spins = spins.wrapping_add(1);
                        if spins & 0x3ff == 0 && Instant::now() > deadline {
                            unsafe {
                                (&*flags.add(REPLY)).store(-1, Ordering::Release)
                            };
                            return Err("round-trip timed out".to_string());
                        }
                        std::hint::spin_loop();
                    }
                    unsafe { (&*flags.add(REPLY)).store(i, Ordering::Release) };
                }
                Ok(())
            });
            barrier.wait();
            let t0 = Instant::now();
            let launched = gpu::probe_roundtrip_launch(dev_flags, iters, Some(stream));
            let synced = launched.and_then(|_| stream.sync());
            let elapsed = t0.elapsed().as_secs_f64();
            if synced.is_err() {
                abort.store(true, Ordering::Relaxed);
                unsafe { (&*host_ptr.add(REPLY)).store(-1, Ordering::Release) };
            }
            let joined = handle.join().unwrap();
            synced?;
            joined?;
            Ok(elapsed * 1e6 / iters as f64)
        })?;
        if s > 0 {
            // Sample 0 warms up the kernel and the host-mapped flags.
            rates.push(us);
        }
    }
    let best = rates.iter().cloned().fold(f64::INFINITY, f64::min);
    Ok((best, rates))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencyMeasurement {
    pub best_us: Option<f64>,
    pub samples: Vec<f64>,
    pub spread: f64,
    pub temporary: bool,
    pub error: Option<String>,
}

/// The extra round-trip measurement made by an explicit `swik probe`.
pub fn latency_probe(device_id: i32, iters: i32, samples: usize) -> LatencyMeasurement {
    let mut out = LatencyMeasurement {
        best_us: None,
        samples: Vec::new(),
        spread: 0.0,
        temporary: false,
        error: None,
    };
    if let Err(e) = gpu::init_device(device_id) {
        out.error = Some(format!("GPU init: {e}"));
        return out;
    }
    let stream = match GpuStream::new() {
        Ok(s) => s,
        Err(e) => {
            out.error = Some(format!("stream: {e}"));
            return out;
        }
    };
    match measure_latency(&stream, iters, samples) {
        Ok((best, rates)) => {
            out.spread = spread_pct(&rates);
            out.temporary = out.spread > 10.0;
            out.best_us = Some(best);
            out.samples = rates;
        }
        Err(e) => out.error = Some(e),
    }
    out
}

/// Measure L and S for the staging and pinned-RAM paths.
pub fn measure_pcie(
    device_id: i32,
    weights: &[u8],
    x: &[i8],
    cpu_kernel: &dyn CpuExpertKernel,
    cpu_threads: usize,
    opts: &PcieOptions,
    ncpu: usize,
    snapshot: &dyn Fn() -> CpuUsageSnapshot,
) -> Result<PcieMeasurement, String> {
    let chunk = EXPERT_AVG_BYTES as usize;
    let dev_info = gpu::init_device(device_id)?;
    let stream = GpuStream::new()?;

    let mut errors = Vec::new();

    // Staging ring: allocate as many pinned chunks and VRAM slots as possible.
    let mut ring = opts.staging_buffers.clamp(1, 12);
    let mut pinned_stage;
    let dev_buf;
    loop {
        let mut pinned = Vec::new();
        let mut ok = true;
        for _ in 0..ring {
            match HostPinnedBuf::alloc(chunk, false) {
                Ok(b) => pinned.push(b),
                Err(e) => {
                    errors.push(format!("staging pinned alloc ({ring} buffers): {e}"));
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            ring /= 2;
            if ring == 0 {
                return Err("no pinned staging buffers available".to_string());
            }
            continue;
        }
        match DeviceBuf::<u8>::alloc(chunk * ring) {
            Ok(b) => {
                pinned_stage = pinned;
                dev_buf = Some(b);
                break;
            }
            Err(e) => {
                errors.push(format!("staging VRAM alloc ({ring} slots): {e}"));
                ring /= 2;
                if ring == 0 {
                    return Err("no VRAM staging slots available".to_string());
                }
            }
        }
    }
    let mut dev_buf = dev_buf.unwrap();
    let dev_base = dev_buf.device_ptr_mut();
    let mut events = Vec::with_capacity(ring);
    for _ in 0..ring {
        events.push(GpuEvent::new()?);
    }

    // Pinned RAM for the direct path.
    let mut pinned_ram: Option<HostPinnedBuf> = None;
    let mut pinned_ram_bytes = 0u64;
    let max_pin = opts.pinned_bytes.min(weights.len());
    let mut sizes = vec![max_pin];
    let mut s = max_pin / 2;
    while s >= chunk && sizes.len() < 6 {
        sizes.push(s);
        s /= 2;
    }
    for size in sizes {
        if size < chunk {
            continue;
        }
        let size = size / chunk * chunk;
        match HostPinnedBuf::alloc(size, false) {
            Ok(mut p) => {
                p.as_mut_slice().copy_from_slice(&weights[..size]);
                pinned_ram_bytes = size as u64;
                pinned_ram = Some(p);
                break;
            }
            Err(e) => errors.push(format!("pinned RAM alloc {size} bytes: {e}")),
        }
    }

    // Warm up the link (it may be in a low-power state).
    {
        let mut state = 0xABCD_0001;
        transfer_staging(
            &stream,
            dev_base,
            &mut pinned_stage,
            &mut events,
            weights,
            ring * 4,
            &mut state,
        )?;
        if let Some(ref pinned) = pinned_ram {
            let mut warm_state = 0xABCD_0002u64;
            transfer_direct(
                &stream,
                dev_base,
                pinned.as_slice(),
                ring,
                ring * 4,
                &mut warm_state,
            )?;
        }
    }

    let l_staging = measure_l(
        TransferKind::Staging,
        opts.samples,
        opts.l_chunks,
        chunk,
        &stream,
        dev_base,
        &mut pinned_stage,
        &mut events,
        weights,
        None,
        ring,
        snapshot,
        ncpu,
    )?;
    let l_direct = if pinned_ram.is_some() {
        Some(measure_l(
            TransferKind::Direct,
            opts.samples,
            opts.l_chunks,
            chunk,
            &stream,
            dev_base,
            &mut pinned_stage,
            &mut events,
            weights,
            pinned_ram.as_ref().map(|p| p.as_slice()),
            ring,
            snapshot,
            ncpu,
        )?)
    } else {
        None
    };

    // Combined CPU + PCIe on both paths.
    let (s_staging, s_staging_r, s_staging_l) = measure_s(
        TransferKind::Staging,
        opts.samples,
        opts.s_target_ms,
        cpu_kernel,
        cpu_threads,
        weights,
        x,
        chunk,
        &stream,
        dev_base,
        &mut pinned_stage,
        &mut events,
        None,
        ring,
        snapshot,
        ncpu,
    )?;
    let s_direct_info = if let (Some(_), Some(pinned)) = (&l_direct, &pinned_ram) {
        let (set, r, l) = measure_s(
            TransferKind::Direct,
            opts.samples,
            opts.s_target_ms,
            cpu_kernel,
            cpu_threads,
            weights,
            x,
            chunk,
            &stream,
            dev_base,
            &mut pinned_stage,
            &mut events,
            Some(pinned.as_slice()),
            ring,
            snapshot,
            ncpu,
        )?;
        Some((set, r, l))
    } else {
        None
    };

    let temporary = l_staging.temporary
        || l_direct.as_ref().is_some_and(|x| x.temporary)
        || s_staging.temporary
        || s_direct_info.as_ref().is_some_and(|(x, _, _)| x.temporary);

    let (s_direct, s_direct_r, s_direct_l) = match s_direct_info {
        Some((set, r, l)) => (Some(set), Some(r), Some(l)),
        None => (None, None, None),
    };
    let _ = dev_info;
    Ok(PcieMeasurement {
        l_staging: Some(l_staging),
        l_direct,
        s_staging: Some(s_staging),
        s_direct,
        s_staging_r_gbs: Some(s_staging_r),
        s_staging_l_gbs: Some(s_staging_l),
        s_direct_r_gbs: s_direct_r,
        s_direct_l_gbs: s_direct_l,
        pinned_ram_bytes,
        staging_ring: ring,
        errors,
        temporary,
    })
}
