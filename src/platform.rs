//! OS-specific runtime helpers.
//!
//! All Linux/Unix-only and Windows-only runtime code lives in this module so
//! the rest of the crate can use one API. Linux keeps the original behavior;
//! Windows uses minimal Win32 FFI without adding dependencies.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;

/// Page size used by the warehouse and the SSD probe.
pub const PAGE_SIZE: usize = 4096;

/// Put the Windows console into UTF-8 mode so Korean and em-dash output is
/// rendered correctly. No-op elsewhere.
#[cfg(windows)]
pub fn init_console() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleOutputCP(code_page: u32) -> i32;
        fn SetConsoleCP(code_page: u32) -> i32;
    }
    const CP_UTF8: u32 = 65001;
    unsafe {
        SetConsoleOutputCP(CP_UTF8);
        SetConsoleCP(CP_UTF8);
    }
}

#[cfg(not(windows))]
pub fn init_console() {}

#[derive(Debug, Clone, Copy, Default)]
pub struct MemoryInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct CpuGroupInfo {
    pub cpus: Vec<usize>,
    pub physical_cores: usize,
}

#[derive(Debug, Clone, Default)]
pub struct CpuTopologyInfo {
    pub logical_cpus: usize,
    pub physical_cores: usize,
    pub groups: Vec<CpuGroupInfo>,
}

/// Returns the current local `(month, day)` as `(1..=12, 1..=31)` if available.
#[cfg(unix)]
pub fn local_month_day() -> Option<(u32, u32)> {
    use std::time::{SystemTime, UNIX_EPOCH};

    #[repr(C)]
    struct Tm {
        tm_sec: i32,
        tm_min: i32,
        tm_hour: i32,
        tm_mday: i32,
        tm_mon: i32,
        tm_year: i32,
        tm_wday: i32,
        tm_yday: i32,
        tm_isdst: i32,
        tm_gmtoff: isize,
        tm_zone: *const i8,
    }
    unsafe extern "C" {
        fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
    }

    let dur = SystemTime::now().duration_since(UNIX_EPOCH).ok()?;
    let secs = dur.as_secs() as i64;
    let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
    let ptr = unsafe { localtime_r(&secs, tm.as_mut_ptr()) };
    if ptr.is_null() {
        return None;
    }
    let tm = unsafe { tm.assume_init() };
    Some(((tm.tm_mon + 1) as u32, tm.tm_mday as u32))
}

#[cfg(windows)]
pub fn local_month_day() -> Option<(u32, u32)> {
    #[repr(C)]
    struct SystemTime {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        milliseconds: u16,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLocalTime(time: *mut SystemTime);
    }
    let mut st = SystemTime {
        year: 0,
        month: 0,
        day_of_week: 0,
        day: 0,
        hour: 0,
        minute: 0,
        second: 0,
        milliseconds: 0,
    };
    unsafe { GetLocalTime(&mut st) };
    Some((st.month as u32, st.day as u32))
}

#[cfg(not(any(unix, windows)))]
pub fn local_month_day() -> Option<(u32, u32)> {
    None
}

/// Total and currently available physical memory.
#[cfg(target_os = "linux")]
pub fn memory_info() -> MemoryInfo {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let value = |key: &str| -> u64 {
        text.lines()
            .find_map(|line| {
                let rest = line.strip_prefix(key)?;
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                Some(kb * 1024)
            })
            .unwrap_or(0)
    };
    MemoryInfo {
        total_bytes: value("MemTotal:"),
        available_bytes: value("MemAvailable:"),
    }
}

#[cfg(windows)]
pub fn memory_info() -> MemoryInfo {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        MemoryInfo::default()
    } else {
        MemoryInfo {
            total_bytes: status.ull_total_phys,
            available_bytes: status.ull_avail_phys,
        }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn memory_info() -> MemoryInfo {
    MemoryInfo::default()
}

/// Human-readable OS release string used in the probe fingerprint.
#[cfg(target_os = "linux")]
pub fn os_release() -> String {
    std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .unwrap_or_default()
        .trim()
        .to_string()
}

#[cfg(windows)]
pub fn os_release() -> String {
    #[repr(C)]
    struct OsVersionInfoW {
        dw_os_version_info_size: u32,
        dw_major_version: u32,
        dw_minor_version: u32,
        dw_build_number: u32,
        dw_platform_id: u32,
        sz_csd_version: [u16; 128],
    }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn RtlGetVersion(info: *mut OsVersionInfoW) -> i32;
    }
    let mut info = OsVersionInfoW {
        dw_os_version_info_size: std::mem::size_of::<OsVersionInfoW>() as u32,
        dw_major_version: 0,
        dw_minor_version: 0,
        dw_build_number: 0,
        dw_platform_id: 0,
        sz_csd_version: [0; 128],
    };
    let status = unsafe { RtlGetVersion(&mut info) };
    if status == 0 {
        format!(
            "Windows {}.{}.{}",
            info.dw_major_version, info.dw_minor_version, info.dw_build_number
        )
    } else {
        "Windows".to_string()
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn os_release() -> String {
    "unknown".to_string()
}

/// Base cache directory. Callers append `swik/pc_probe.json`.
#[cfg(target_os = "linux")]
pub fn cache_dir() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return Some(PathBuf::from(home).join(".cache"));
        }
    }
    None
}

#[cfg(windows)]
pub fn cache_dir() -> Option<PathBuf> {
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        if !local.is_empty() {
            return Some(PathBuf::from(local));
        }
    }
    if let Some(roaming) = std::env::var_os("APPDATA") {
        if !roaming.is_empty() {
            return Some(PathBuf::from(roaming));
        }
    }
    if let Some(profile) = std::env::var_os("USERPROFILE") {
        if !profile.is_empty() {
            return Some(PathBuf::from(profile).join("AppData").join("Local"));
        }
    }
    None
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn cache_dir() -> Option<PathBuf> {
    None
}

/// Resident set size of this process, when the OS exposes it.
#[cfg(target_os = "linux")]
pub fn process_rss_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[cfg(windows)]
pub fn process_rss_bytes() -> Option<u64> {
    use std::ffi::c_void;

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let mut counters: ProcessMemoryCounters = unsafe { std::mem::zeroed() };
    counters.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
    let ok = unsafe {
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb)
    };
    if ok == 0 {
        None
    } else {
        Some(counters.working_set_size as u64)
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn process_rss_bytes() -> Option<u64> {
    None
}

/// Used swap bytes. Windows page-file accounting is not exposed here.
#[cfg(target_os = "linux")]
pub fn swap_used_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let value = |key: &str| -> Option<u64> {
        text.lines().find_map(|line| {
            let rest = line.strip_prefix(key)?;
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            Some(kb * 1024)
        })
    };
    Some(value("SwapTotal:")?.saturating_sub(value("SwapFree:")?))
}

#[cfg(not(target_os = "linux"))]
pub fn swap_used_bytes() -> Option<u64> {
    None
}

/// Positional read that works on Unix and Windows.
#[cfg(unix)]
pub fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    file.read_at(buf, offset)
}

#[cfg(windows)]
pub fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: *mut c_void,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn ReadFile(
            file: *mut c_void,
            buffer: *mut c_void,
            bytes_to_read: u32,
            bytes_read: *mut u32,
            overlapped: *mut Overlapped,
        ) -> i32;
    }

    let len = u32::try_from(buf.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "read buffer is larger than u32::MAX",
        )
    })?;
    let mut overlapped = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: offset as u32,
        offset_high: (offset >> 32) as u32,
        event: std::ptr::null_mut(),
    };
    // The handle is synchronous, so ReadFile blocks and returns the byte
    // count. Each call supplies its own OVERLAPPED offset, so concurrent
    // callers do not depend on the shared file pointer.
    let mut read = 0u32;
    let ok = unsafe {
        ReadFile(
            file.as_raw_handle() as *mut c_void,
            buf.as_mut_ptr() as *mut c_void,
            len,
            &mut read,
            &mut overlapped,
        )
    };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(read as usize)
    }
}

#[cfg(not(any(unix, windows)))]
pub fn read_at(_file: &File, _buf: &mut [u8], _offset: u64) -> io::Result<usize> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "positional reads are not implemented on this OS",
    ))
}

/// Open a file for direct (unbuffered) reads. Callers must align offsets and
/// buffers to the device sector size and fall back to buffered reads on error.
#[cfg(target_os = "linux")]
pub fn open_direct(path: &Path) -> io::Result<File> {
    const O_DIRECT: i32 = 0o40000;
    OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(path)
}

#[cfg(windows)]
pub fn open_direct(path: &Path) -> io::Result<File> {
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING)
        .open(path)
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn open_direct(_path: &Path) -> io::Result<File> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "direct I/O is not implemented on this OS",
    ))
}

pub fn direct_io_name() -> &'static str {
    #[cfg(target_os = "linux")]
    {
        "O_DIRECT"
    }
    #[cfg(windows)]
    {
        "FILE_FLAG_NO_BUFFERING"
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        "direct I/O"
    }
}

/// Ask the OS to use transparent huge pages for this range. Best effort.
#[cfg(target_os = "linux")]
pub unsafe fn hint_hugepage(ptr: *mut u8, len: usize) {
    const MADV_HUGEPAGE: i32 = 14;
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    let _ = unsafe { madvise(ptr as *mut std::ffi::c_void, len, MADV_HUGEPAGE) };
}

#[cfg(not(target_os = "linux"))]
pub unsafe fn hint_hugepage(_ptr: *mut u8, _len: usize) {}

/// Release the contents of a page-aligned range. Best effort.
#[cfg(target_os = "linux")]
pub unsafe fn discard_pages(ptr: *mut u8, len: usize) {
    const MADV_DONTNEED: i32 = 4;
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    let _ = unsafe { madvise(ptr as *mut std::ffi::c_void, len, MADV_DONTNEED) };
}

#[cfg(not(target_os = "linux"))]
pub unsafe fn discard_pages(_ptr: *mut u8, _len: usize) {}

/// Pin the calling thread to `cpu`. Best effort; callers treat an error as
/// "running unpinned" rather than failing the pool.
#[cfg(target_os = "linux")]
pub fn pin_current_thread(cpu: usize) -> Result<(), String> {
    const CPU_MASK_BITS: usize = 1024;
    const CPU_MASK_WORD_BITS: usize = 64;
    const CPU_MASK_WORDS: usize = CPU_MASK_BITS / CPU_MASK_WORD_BITS;

    #[repr(C)]
    struct CpuMask {
        words: [u64; CPU_MASK_WORDS],
    }
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuMask) -> i32;
    }
    if cpu >= CPU_MASK_BITS {
        return Err(format!(
            "cpu {cpu} does not fit in the {CPU_MASK_BITS}-bit affinity mask"
        ));
    }
    let mut mask = CpuMask {
        words: [0; CPU_MASK_WORDS],
    };
    mask.words[cpu / CPU_MASK_WORD_BITS] |= 1u64 << (cpu % CPU_MASK_WORD_BITS);
    let rc = unsafe {
        sched_setaffinity(
            0,
            std::mem::size_of::<CpuMask>(),
            &mask as *const CpuMask,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(format!(
            "sched_setaffinity(cpu {cpu}) failed: {}",
            std::io::Error::last_os_error()
        ))
    }
}

#[cfg(windows)]
pub fn pin_current_thread(cpu: usize) -> Result<(), String> {
    use std::ffi::c_void;

    #[repr(C)]
    struct GroupAffinity {
        mask: usize,
        group: u16,
        reserved: [u16; 3],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadGroupAffinity(
            thread: *mut c_void,
            group_affinity: *const GroupAffinity,
            previous_group_affinity: *mut GroupAffinity,
        ) -> i32;
    }
    let bits = usize::BITS as usize;
    let affinity = GroupAffinity {
        mask: 1usize << (cpu % bits),
        group: (cpu / bits) as u16,
        reserved: [0; 3],
    };
    let ok = unsafe {
        SetThreadGroupAffinity(GetCurrentThread(), &affinity, std::ptr::null_mut())
    };
    if ok != 0 {
        Ok(())
    } else {
        Err(format!(
            "SetThreadGroupAffinity(cpu {cpu}) failed: {}",
            std::io::Error::last_os_error()
        ))
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn pin_current_thread(_cpu: usize) -> Result<(), String> {
    Err("cpu pinning is only implemented on Linux and Windows".to_string())
}

/// CPU topology for Windows. Linux callers keep using sysfs directly.
#[cfg(windows)]
pub fn cpu_topology_info() -> Option<CpuTopologyInfo> {
    use std::collections::{BTreeMap, HashSet};
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr;

    #[repr(C)]
    struct Slpi {
        processor_mask: usize,
        relationship: i32,
        // The union is 16 bytes and 8-byte aligned on x64. Using u64 words
        // keeps the same offset as the Win32 SYSTEM_LOGICAL_PROCESSOR_INFORMATION.
        union: [u64; 2],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformation(buffer: *mut c_void, return_length: *mut u32) -> i32;
        fn GetActiveProcessorCount(group_number: u16) -> u32;
    }

    let mut len = 0u32;
    unsafe { GetLogicalProcessorInformation(ptr::null_mut(), &mut len) };
    if len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    let ok = unsafe {
        GetLogicalProcessorInformation(buf.as_mut_ptr() as *mut c_void, &mut len)
    };
    if ok == 0 {
        return None;
    }
    let entry_size = size_of::<Slpi>();
    if entry_size == 0 {
        return None;
    }
    let count = (len as usize) / entry_size;
    let mut core_masks: Vec<usize> = Vec::new();
    let mut l3_unified: Vec<usize> = Vec::new();
    let mut l3_any: Vec<usize> = Vec::new();
    for i in 0..count {
        let entry = unsafe {
            ptr::read_unaligned(buf.as_ptr().add(i * entry_size) as *const Slpi)
        };
        match entry.relationship {
            0 => core_masks.push(entry.processor_mask),
            2 => {
                // CACHE_DESCRIPTOR: CacheSize (0..4), Type (4..8), Level (8),
                // Associativity (9), LineSize (10..12).
                let cache_type = (entry.union[0] >> 32) as i32;
                let level = (entry.union[1] & 0xff) as u8;
                if level == 3 {
                    l3_any.push(entry.processor_mask);
                    if cache_type == 0 {
                        l3_unified.push(entry.processor_mask);
                    }
                }
            }
            _ => {}
        }
    }

    let logical = unsafe { GetActiveProcessorCount(0xFFFF) } as usize;
    let logical = if logical == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        logical
    };
    let mut core_of_cpu: BTreeMap<usize, usize> = BTreeMap::new();
    for (core_id, mask) in core_masks.iter().enumerate() {
        for cpu in 0..usize::BITS as usize {
            if (*mask >> cpu) & 1 != 0 {
                core_of_cpu.insert(cpu, core_id);
            }
        }
    }
    let mut l3_masks = if !l3_unified.is_empty() {
        l3_unified
    } else {
        l3_any
    };
    l3_masks.sort_unstable();
    l3_masks.dedup();
    let mut groups: Vec<CpuGroupInfo> = Vec::new();
    let mut covered: HashSet<usize> = HashSet::new();
    for mask in &l3_masks {
        let mut cpus = Vec::new();
        for cpu in 0..usize::BITS as usize {
            if (*mask >> cpu) & 1 != 0 && cpu < logical {
                cpus.push(cpu);
                covered.insert(cpu);
            }
        }
        if !cpus.is_empty() {
            groups.push(build_group(cpus, &core_of_cpu));
        }
    }
    if groups.is_empty() || covered.len() != logical {
        let cpus: Vec<usize> = (0..logical).collect();
        groups = vec![build_group(cpus, &core_of_cpu)];
    } else {
        groups.sort_by_key(|group| group.cpus.first().copied().unwrap_or(usize::MAX));
    }
    let physical_cores = groups
        .iter()
        .map(|group| group.physical_cores)
        .sum::<usize>()
        .max(1);
    Some(CpuTopologyInfo {
        logical_cpus: logical,
        physical_cores,
        groups,
    })
}

#[cfg(windows)]
fn build_group(
    cpus: Vec<usize>,
    core_of_cpu: &std::collections::BTreeMap<usize, usize>,
) -> CpuGroupInfo {
    use std::collections::BTreeMap;

    let mut by_core: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &cpu in &cpus {
        let core = core_of_cpu.get(&cpu).copied().unwrap_or(cpu);
        by_core.entry(core).or_default().push(cpu);
    }
    let physical_cores = by_core.len().max(1);
    let mut primary = Vec::with_capacity(physical_cores);
    let mut smt = Vec::new();
    for mut siblings in by_core.into_values() {
        siblings.sort_unstable();
        primary.push(siblings[0]);
        smt.extend_from_slice(&siblings[1..]);
    }
    primary.sort_unstable();
    smt.sort_unstable();
    primary.extend(smt);
    CpuGroupInfo {
        cpus: primary,
        physical_cores,
    }
}

#[cfg(not(windows))]
pub fn cpu_topology_info() -> Option<CpuTopologyInfo> {
    None
}

#[cfg(windows)]
pub fn physical_core_count() -> Option<usize> {
    cpu_topology_info().map(|info| info.physical_cores)
}

#[cfg(not(windows))]
pub fn physical_core_count() -> Option<usize> {
    None
}

/// CPU feature names used by the probe fingerprint.
pub fn cpu_feature_flags() -> String {
    #[allow(unused_mut)]
    let mut features = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            features.push("avx2");
        }
        if std::is_x86_feature_detected!("avx512f") {
            features.push("avx512f");
        }
        if std::is_x86_feature_detected!("avx512bw") {
            features.push("avx512bw");
        }
        if std::is_x86_feature_detected!("avx512vnni") {
            features.push("avx512vnni");
        }
        if std::is_x86_feature_detected!("fma") {
            features.push("fma");
        }
    }
    features.join(" ")
}

/// Volume serial, mount root and filesystem name for a path on Windows.
#[cfg(windows)]
pub fn volume_for_path(path: &Path) -> Option<(String, String, String)> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetVolumePathNameW(
            file_name: *const u16,
            volume_path_name: *mut u16,
            buffer_length: u32,
        ) -> i32;
        fn GetVolumeInformationW(
            root_path_name: *const u16,
            volume_name_buffer: *mut u16,
            volume_name_size: u32,
            volume_serial_number: *mut u32,
            maximum_component_length: *mut u32,
            file_system_flags: *mut u32,
            file_system_name_buffer: *mut u16,
            file_system_name_size: u32,
        ) -> i32;
    }

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut root = vec![0u16; 1024];
    let ok = unsafe {
        GetVolumePathNameW(wide.as_ptr(), root.as_mut_ptr(), root.len() as u32)
    };
    if ok == 0 {
        return None;
    }
    let root_len = root.iter().position(|&c| c == 0).unwrap_or(root.len());
    let root_string = String::from_utf16_lossy(&root[..root_len]);
    let mut serial = 0u32;
    let mut fs_buf = vec![0u16; 256];
    let ok = unsafe {
        GetVolumeInformationW(
            root.as_ptr(),
            std::ptr::null_mut(),
            0,
            &mut serial,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            fs_buf.as_mut_ptr(),
            fs_buf.len() as u32,
        )
    };
    let fs = if ok != 0 {
        let len = fs_buf.iter().position(|&c| c == 0).unwrap_or(fs_buf.len());
        String::from_utf16_lossy(&fs_buf[..len])
    } else {
        "unknown".to_string()
    };
    Some((format!("{serial:08X}"), root_string, fs))
}

#[cfg(not(windows))]
pub fn volume_for_path(_path: &Path) -> Option<(String, String, String)> {
    None
}
