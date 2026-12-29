//! System helpers for the PC probe: CPU topology, CPU load, RAM capacity and
//! a RAM-read bandwidth benchmark. Linux uses `/proc` and `/sys`; Windows uses
//! the platform helpers in `crate::platform`.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use super::rules::GIB;

#[derive(Debug, Clone)]
pub struct CpuInfo {
    pub model: String,
    pub physical_cores: usize,
    pub logical_cpus: usize,
    pub flags: String,
}

pub fn cpu_info() -> CpuInfo {
    #[cfg(target_os = "linux")]
    {
        let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let mut model = String::new();
        let mut flags = String::new();
        for line in cpuinfo.lines() {
            if model.is_empty() {
                if let Some(rest) = line.strip_prefix("model name") {
                    if let Some(v) = rest.split_once(':') {
                        model = v.1.trim().to_string();
                    }
                }
            }
            if flags.is_empty() {
                if let Some(rest) = line.strip_prefix("flags") {
                    if let Some(v) = rest.split_once(':') {
                        flags = v.1.trim().to_string();
                    }
                }
            }
            if !model.is_empty() && !flags.is_empty() {
                break;
            }
        }
        if model.is_empty() {
            model = "unknown CPU".to_string();
        }
        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let physical_cores =
            physical_core_count().unwrap_or_else(|| (logical_cpus / 2).max(1));
        CpuInfo {
            model,
            physical_cores,
            logical_cpus,
            flags,
        }
    }
    #[cfg(windows)]
    {
        let model = std::env::var("PROCESSOR_IDENTIFIER")
            .unwrap_or_else(|_| "unknown CPU".to_string());
        let flags = crate::platform::cpu_feature_flags();
        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let physical_cores =
            physical_core_count().unwrap_or_else(|| (logical_cpus / 2).max(1));
        CpuInfo {
            model,
            physical_cores,
            logical_cpus,
            flags,
        }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let physical_cores =
            physical_core_count().unwrap_or_else(|| (logical_cpus / 2).max(1));
        CpuInfo {
            model: "unknown CPU".to_string(),
            physical_cores,
            logical_cpus,
            flags: crate::platform::cpu_feature_flags(),
        }
    }
}

#[cfg(target_os = "linux")]
fn physical_core_count() -> Option<usize> {
    let dir = fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut cores = std::collections::HashSet::new();
    for ent in dir.flatten() {
        let name = ent.file_name();
        let name = name.to_string_lossy();
        let Some(rest) = name.strip_prefix("cpu") else {
            continue;
        };
        if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let base = ent.path().join("topology");
        let pkg = fs::read_to_string(base.join("physical_package_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        let core = fs::read_to_string(base.join("core_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        if let (Some(p), Some(c)) = (pkg, core) {
            cores.insert((p, c));
        }
    }
    if cores.is_empty() {
        None
    } else {
        Some(cores.len())
    }
}

#[cfg(windows)]
fn physical_core_count() -> Option<usize> {
    crate::platform::physical_core_count()
}

#[cfg(not(any(target_os = "linux", windows)))]
fn physical_core_count() -> Option<usize> {
    None
}

/// Thread counts to try: physical cores minus one, and three smaller values.
pub fn thread_candidates(physical_cores: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for back in 1..=4 {
        let n = physical_cores.saturating_sub(back);
        if n >= 1 && !out.contains(&n) {
            out.push(n);
        }
    }
    if out.is_empty() {
        out.push(1);
    }
    out
}

// ---------------------------------------------------------------------------
// Other-process CPU usage
// ---------------------------------------------------------------------------

/// CPU time counters sampled at one instant. The busy seconds are summed over
/// all logical CPUs; the self seconds are this process's user+system time.
#[derive(Debug, Clone, Copy)]
pub struct CpuUsageSnapshot {
    pub total_busy_secs: f64,
    pub self_cpu_secs: f64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[cfg(target_os = "linux")]
const CLOCK_PROCESS_CPUTIME_ID: i32 = 2;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
}

#[cfg(target_os = "linux")]
fn process_cpu_secs() -> f64 {
    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    let rc = unsafe { clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &mut ts) };
    if rc != 0 {
        return 0.0;
    }
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

#[cfg(target_os = "linux")]
pub fn cpu_usage_snapshot() -> CpuUsageSnapshot {
    let stat = fs::read_to_string("/proc/stat").unwrap_or_default();
    let mut total_busy_jiffies = 0u64;
    for line in stat.lines() {
        if !line.starts_with("cpu ") {
            continue;
        }
        let vals: Vec<u64> = line
            .split_whitespace()
            .skip(1)
            .filter_map(|v| v.parse().ok())
            .collect();
        // user nice system idle iowait irq softirq steal guest guest_nice
        let busy = vals.iter().take(3).sum::<u64>()
            + vals.get(5).copied().unwrap_or(0)
            + vals.get(6).copied().unwrap_or(0)
            + vals.get(7).copied().unwrap_or(0);
        total_busy_jiffies += busy;
        break;
    }
    // USER_HZ is 100 on Linux x86_64, so one jiffy is 10 ms.
    CpuUsageSnapshot {
        total_busy_secs: total_busy_jiffies as f64 * 0.01,
        self_cpu_secs: process_cpu_secs(),
    }
}

#[cfg(windows)]
pub fn cpu_usage_snapshot() -> CpuUsageSnapshot {
    use std::ffi::c_void;

    #[repr(C)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    impl FileTime {
        fn secs(&self) -> f64 {
            let ticks = ((self.high as u64) << 32) | self.low as u64;
            ticks as f64 * 1e-7
        }
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemTimes(
            idle: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GetProcessTimes(
            process: *mut c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
    }

    let mut idle = FileTime { low: 0, high: 0 };
    let mut kernel = FileTime { low: 0, high: 0 };
    let mut user = FileTime { low: 0, high: 0 };
    let system_ok = unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) };
    let total_busy_secs = if system_ok != 0 {
        (kernel.secs() - idle.secs()).max(0.0) + user.secs()
    } else {
        0.0
    };

    let mut _creation = FileTime { low: 0, high: 0 };
    let mut _exit = FileTime { low: 0, high: 0 };
    let mut process_kernel = FileTime { low: 0, high: 0 };
    let mut process_user = FileTime { low: 0, high: 0 };
    let process_ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut _creation,
            &mut _exit,
            &mut process_kernel,
            &mut process_user,
        )
    };
    let self_cpu_secs = if process_ok != 0 {
        process_kernel.secs() + process_user.secs()
    } else {
        0.0
    };
    CpuUsageSnapshot {
        total_busy_secs,
        self_cpu_secs,
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn cpu_usage_snapshot() -> CpuUsageSnapshot {
    CpuUsageSnapshot {
        total_busy_secs: 0.0,
        self_cpu_secs: 0.0,
    }
}

/// Percentage of total CPU capacity used by other processes during a window.
pub fn other_cpu_pct(
    before: CpuUsageSnapshot,
    after: CpuUsageSnapshot,
    elapsed_secs: f64,
    ncpu: usize,
) -> f64 {
    let capacity = elapsed_secs * ncpu as f64;
    if capacity <= 0.0 {
        return 0.0;
    }
    let busy = (after.total_busy_secs - before.total_busy_secs).max(0.0);
    let own = (after.self_cpu_secs - before.self_cpu_secs).max(0.0);
    ((busy - own) / capacity).clamp(0.0, 1.0) * 100.0
}

// ---------------------------------------------------------------------------
// RAM capacity and RAM-read bandwidth
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct RamInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

pub fn ram_info() -> RamInfo {
    let info = crate::platform::memory_info();
    RamInfo {
        total_bytes: info.total_bytes,
        available_bytes: info.available_bytes,
    }
}

/// Read a buffer once and return the GB/s reached, summed over threads.
/// Each thread walks its own slice with independent 64-bit accumulators. The
/// buffer must be larger than the last-level cache (the probe passes its
/// 512 MiB IQ2_S buffer).
pub fn ram_read_sample(
    buffer: &[u8],
    threads: usize,
    duration_ms: u64,
    seed: u64,
) -> f64 {
    let threads = threads.max(1).min(buffer.len().max(1));
    let duration = Duration::from_millis(duration_ms);
    let n_u64 = buffer.len() / 8;
    let per_thread = (n_u64 / threads).max(1);

    let rates: Vec<f64> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for tid in 0..threads {
            let bytes = &buffer[..n_u64 * 8];
            handles.push(scope.spawn(move || {
                let start_idx = tid * per_thread;
                let end_idx = if tid + 1 == threads {
                    n_u64
                } else {
                    (start_idx + per_thread).min(n_u64)
                };
                let mut s0 = 0u64;
                let mut s1 = 0u64;
                let mut s2 = 0u64;
                let mut s3 = 0u64;
                let mut read_bytes = 0u64;
                let start = Instant::now();
                let mut rot = seed ^ (tid as u64);
                while start.elapsed() < duration {
                    // Walk a window of the thread's slice, rotating the start
                    // each pass so the access pattern is not identical.
                    let len = end_idx - start_idx;
                    let offset = (rot as usize) % len;
                    rot = rot.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let mut i = start_idx + offset;
                    let stop = end_idx;
                    const STEP: usize = 4;
                    while i + STEP <= stop {
                        let p = unsafe { bytes.as_ptr().add(i * 8) as *const u64 };
                        s0 ^= unsafe { p.read() };
                        s1 ^= unsafe { p.add(1).read() };
                        s2 ^= unsafe { p.add(2).read() };
                        s3 ^= unsafe { p.add(3).read() };
                        i += STEP;
                        read_bytes += (STEP * 8) as u64;
                    }
                    if i < stop {
                        while i < stop {
                            let p = unsafe { bytes.as_ptr().add(i * 8) as *const u64 };
                            s0 ^= unsafe { p.read() };
                            i += 1;
                            read_bytes += 8;
                        }
                    }
                }
                let elapsed = start.elapsed().as_secs_f64();
                std::hint::black_box(s0 ^ s1.rotate_left(17) ^ s2.rotate_left(33) ^ s3);
                read_bytes as f64 / elapsed.max(1e-9) / 1e9
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    rates.into_iter().sum()
}

/// 0.3 s RAM check used on every startup.
pub fn ram_boot_check(buffer: &[u8], threads: usize) -> f64 {
    ram_read_sample(buffer, threads, 300, 0xA11CE)
}

/// Model mount point and block device, for the fingerprint.
pub fn drive_for_path(path: &Path) -> (String, String, String) {
    #[cfg(target_os = "linux")]
    {
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let canon_str = canon.to_string_lossy().to_string();
        let mounts = fs::read_to_string("/proc/self/mounts").unwrap_or_default();
        let mut best: Option<(usize, String, String, String)> = None;
        for line in mounts.lines() {
            let mut it = line.split_whitespace();
            let (Some(dev), Some(mount), Some(fs)) = (it.next(), it.next(), it.next()) else {
                continue;
            };
            let mount = unescape_mount(mount);
            let dev = unescape_mount(dev);
            let is_prefix = canon_str == mount
                || (canon_str.starts_with(&mount)
                    && (mount.ends_with('/')
                        || canon_str.as_bytes().get(mount.len()) == Some(&b'/')));
            if is_prefix && best.as_ref().is_none_or(|(len, _, _, _)| mount.len() > *len) {
                best = Some((mount.len(), dev, mount, fs.to_string()));
            }
        }
        match best {
            Some((_, dev, mount, fs)) => (dev, mount, fs),
            None => ("unknown".to_string(), "/".to_string(), "unknown".to_string()),
        }
    }
    #[cfg(windows)]
    {
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        crate::platform::volume_for_path(&canon).unwrap_or_else(|| {
            ("unknown".to_string(), "\\".to_string(), "unknown".to_string())
        })
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = path;
        ("unknown".to_string(), "/".to_string(), "unknown".to_string())
    }
}

#[cfg(target_os = "linux")]
fn unescape_mount(s: &str) -> String {
    s.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
}

pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_candidates_shape() {
        assert_eq!(thread_candidates(12), vec![11, 10, 9, 8]);
        assert_eq!(thread_candidates(2), vec![1]);
        assert_eq!(thread_candidates(1), vec![1]);
    }

    #[test]
    fn ram_read_reports_positive_rate() {
        let mut buf = vec![0u8; 64 << 20];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i & 0xff) as u8;
        }
        let gbs = ram_read_sample(&buf, 4, 50, 1);
        assert!(gbs > 1.0, "RAM read rate {gbs} GB/s");
    }

    #[test]
    #[ignore]
    fn bench_ram_threads() {
        let buf = vec![0x5au8; 512 << 20];
        for threads in [6usize, 8, 12] {
            for dur in [100u64, 200] {
                let rates: Vec<String> = (0..3)
                    .map(|s| {
                        format!(
                            "{:.1}",
                            ram_read_sample(&buf, threads, dur, 0x100 + s)
                        )
                    })
                    .collect();
                println!("threads={threads} dur={dur}ms: {}", rates.join(" / "));
            }
        }
    }
}
