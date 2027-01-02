//! Safe Rust wrapper over the HIP C++ FFI boundary (`hip/kernels.h`).
//!
//! All future GPU kernels (RMSNorm, RoPE, Attention, SwiGLU, ...)
//! follow this exact pattern:
//!   1. `DeviceBuf<T>` owns VRAM via RAII.  Small buffers are recycled
//!      through a bounded process-wide cache on drop so per-layer
//!      temporaries do not turn into blocking `hipFree` calls; large buffers
//!      still call `my_hip_free` directly.
//!   2. `GpuStream` owns a `hipStream_t` via RAII (`Drop` calls `my_hip_stream_destroy`).
//!   3. Every kernel wrapper checks shapes/lengths in Rust before launching,
//!      and converts any non-zero HIP error code into a readable `Err(String)`.

mod beside;
pub use beside::*;
mod expert_plan;
pub use expert_plan::*;
mod ffi;
mod nano_fused;
pub use nano_fused::*;
mod nano_prompt;
pub use nano_prompt::*;
pub mod nano_reference;

use std::cell::OnceCell;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use crate::nano::config::KvFormat;

/// Upper bound for device buffers kept for reuse.  Per-layer activations are
/// small; model weights and expert slots are much larger than this and are
/// freed normally.
const DEVICE_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;
/// A single buffer above this size is not cached.
const DEVICE_CACHE_MAX_BUFFER_BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
struct DeviceCache {
    /// Buffers per size, with the time the size was last used.
    free: HashMap<usize, (u64, Vec<usize>)>,
    cached_bytes: usize,
    clock: u64,
}

impl DeviceCache {
    /// Take a buffer of exactly `bytes`, if one is cached.
    fn take(&mut self, bytes: usize) -> Option<usize> {
        self.clock += 1;
        let (used, buffers) = self.free.get_mut(&bytes)?;
        *used = self.clock;
        let ptr = buffers.pop()?;
        self.cached_bytes -= bytes;
        Some(ptr)
    }

    /// Keep a buffer for reuse and return the ones to free.  A full cache lets
    /// go of the sizes unused for longest: those of a long prompt would
    /// otherwise stay and every later drop would wait for the GPU.
    fn put(&mut self, ptr: usize, bytes: usize) -> Vec<usize> {
        if bytes > DEVICE_CACHE_MAX_BUFFER_BYTES {
            return vec![ptr];
        }
        let mut unused = Vec::new();
        while self.cached_bytes + bytes > DEVICE_CACHE_MAX_BYTES {
            let Some(size) = self
                .free
                .iter()
                .min_by_key(|(_, (used, _))| *used)
                .map(|(&size, _)| size)
            else {
                break;
            };
            let buffers = &mut self.free.get_mut(&size).unwrap().1;
            if let Some(old) = buffers.pop() {
                unused.push(old);
                self.cached_bytes -= size;
            }
            if buffers.is_empty() {
                self.free.remove(&size);
            }
        }
        self.clock += 1;
        let entry = self.free.entry(bytes).or_default();
        entry.0 = self.clock;
        entry.1.push(ptr);
        self.cached_bytes += bytes;
        unused
    }
}

fn device_cache() -> MutexGuard<'static, DeviceCache> {
    static CACHE: OnceLock<Mutex<DeviceCache>> = OnceLock::new();
    CACHE
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Free every cached device buffer and return the bytes given back.  Call it
/// when the buffer sizes change for good, such as after a long prompt, so
/// the VRAM of the old sizes can hold other data.  Each `hipFree` waits for
/// the GPU.
pub fn device_cache_release() -> usize {
    let buffers: Vec<(usize, usize)> = {
        let mut cache = device_cache();
        let all = cache
            .free
            .drain()
            .flat_map(|(bytes, (_, ptrs))| ptrs.into_iter().map(move |p| (p, bytes)))
            .collect();
        cache.cached_bytes = 0;
        all
    };
    let mut freed = 0;
    for (ptr, bytes) in buffers {
        free_device(ptr as *mut c_void);
        freed += bytes;
    }
    freed
}

static FREES: AtomicU64 = AtomicU64::new(0);
static FREE_NS: AtomicU64 = AtomicU64::new(0);

/// `hipFree` calls so far and the seconds they took.  Each one waits for the
/// GPU to finish its queued work.
pub fn free_stats() -> (u64, f64) {
    (
        FREES.load(Ordering::Relaxed),
        FREE_NS.load(Ordering::Relaxed) as f64 / 1e9,
    )
}

fn free_device(ptr: *mut c_void) {
    let started = Instant::now();
    let _ = unsafe { ffi::my_hip_free(ptr) };
    FREES.fetch_add(1, Ordering::Relaxed);
    FREE_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Take a cached device pointer of exactly `bytes` capacity, if one exists.
fn device_cache_take(bytes: usize) -> Option<*mut c_void> {
    beside::release_passed();
    device_cache().take(bytes).map(|ptr| ptr as *mut c_void)
}

/// Return a buffer that no launch uses any more.
fn device_cache_give(ptr: *mut c_void, bytes: usize) {
    let unused = device_cache().put(ptr as usize, bytes);
    for ptr in unused {
        free_device(ptr as *mut c_void);
    }
}

/// Convert a HIP status code into `Result<(), String>`.
fn check_hip(err: i32, ctx: &str) -> Result<(), String> {
    if ctx != "hip_malloc" {
        beside::call_done();
    }
    if err == 0 {
        crate::nano_profile::note_kernel(ctx);
        return Ok(());
    }
    let msg = unsafe {
        let p = ffi::my_hip_error_string(err);
        if p.is_null() {
            "unknown HIP error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    Err(format!("HIP error in {ctx}: {msg} (code={err})"))
}

/// Basic properties of the selected ROCm GPU.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub id: i32,
    pub name: String,
    pub arch: String,
    pub total_mem_bytes: usize,
    pub warp_size: i32,
    /// Compute units. RX 9070 has 56, RX 9070 XT has 64; the driver name and
    /// gfx target alone do not tell the two apart.
    pub cu_count: i32,
}

/// Free VRAM on device `device_id` (which must be current), in bytes.
///
/// The HIP runtime does not count everything other processes hold, such as the
/// desktop's buffers, so the smaller of its figure and the driver's is used.
pub fn free_mem_bytes(device_id: i32) -> Result<usize, String> {
    let mut free = 0usize;
    check_hip(unsafe { ffi::my_hip_mem_free(&mut free) }, "mem_free")?;
    Ok(driver_free_bytes(device_id).map_or(free, |d| d.min(free)))
}

#[cfg(target_os = "linux")]
fn driver_free_bytes(device_id: i32) -> Option<usize> {
    let mut buf = [0 as c_char; 32];
    let rc = unsafe { ffi::my_hip_pci_bus_id(device_id, buf.as_mut_ptr(), buf.len() as i32) };
    if rc != 0 {
        return None;
    }
    let id = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().ok()?.to_lowercase();
    let read = |name: &str| -> Option<usize> {
        std::fs::read_to_string(format!("/sys/bus/pci/devices/{id}/{name}"))
            .ok()?
            .trim()
            .parse()
            .ok()
    };
    Some(read("mem_info_vram_total")?.saturating_sub(read("mem_info_vram_used")?))
}

#[cfg(not(target_os = "linux"))]
fn driver_free_bytes(_device_id: i32) -> Option<usize> {
    None
}

/// Select HIP device `device_id` and query its properties.
pub fn init_device(device_id: i32) -> Result<DeviceInfo, String> {
    let mut count = 0i32;
    check_hip(unsafe { ffi::my_hip_device_count(&mut count) }, "device_count")?;
    if count <= 0 {
        return Err("no HIP devices found".to_string());
    }
    if device_id < 0 || device_id >= count {
        return Err(format!(
            "invalid HIP device_id {device_id} (available: 0..{count})"
        ));
    }
    check_hip(unsafe { ffi::my_hip_set_device(device_id) }, "set_device")?;

    let mut name_buf = [0 as c_char; 256];
    let mut arch_buf = [0 as c_char; 128];
    let mut total_mem_bytes = 0usize;
    let mut warp_size = 0i32;
    let mut cu_count = 0i32;

    check_hip(
        unsafe {
            ffi::my_hip_device_info(
                device_id,
                name_buf.as_mut_ptr(),
                name_buf.len(),
                arch_buf.as_mut_ptr(),
                arch_buf.len(),
                &mut total_mem_bytes,
                &mut warp_size,
            )
        },
        "device_info",
    )?;
    check_hip(
        unsafe { ffi::my_hip_device_cu_count(device_id, &mut cu_count) },
        "device_cu_count",
    )?;

    let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let arch = unsafe { CStr::from_ptr(arch_buf.as_ptr()) }
        .to_string_lossy()
        .into_owned();

    Ok(DeviceInfo {
        id: device_id,
        name,
        arch,
        total_mem_bytes,
        warp_size,
        cu_count,
    })
}

/// PCI bus id string (e.g. `0000:29:00.0`) for reading link state from sysfs.
pub fn pci_bus_id(device_id: i32) -> Result<String, String> {
    let mut buf = [0 as c_char; 32];
    let rc = unsafe { ffi::my_hip_pci_bus_id(device_id, buf.as_mut_ptr(), buf.len() as i32) };
    check_hip(rc, "pci_bus_id")?;
    Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned())
    }

/// `(runtime_version, driver_version)` integers from HIP.
pub fn hip_versions() -> Result<(i32, i32), String> {
    let mut rt = 0i32;
    let mut drv = 0i32;
    check_hip(
        unsafe { ffi::my_hip_versions(&mut rt, &mut drv) },
        "hip_versions",
    )?;
    Ok((rt, drv))
}

/// Copy pinned host memory to VRAM asynchronously (or synchronously when
/// `stream` is `None`).
pub fn memcpy_h2d_async(
    dst_dev: *mut c_void,
    src_host: *const c_void,
    bytes: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe { ffi::my_hip_memcpy_h2d(dst_dev, src_host, bytes, stream_ptr(stream)) },
        "memcpy_h2d",
    )
}

/// Copy pinned or pageable host memory from VRAM asynchronously (or
/// synchronously when `stream` is `None`).
/// Copy `count` elements between device buffers on `stream`.
static WMMA_GFX12_SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Whether the current device is one of the RDNA4 parts with the WMMA
/// instruction used by the prompt-only kernels.
pub fn wmma_gfx12_supported() -> bool {
    *WMMA_GFX12_SUPPORTED.get_or_init(|| unsafe {
        ffi::my_hip_wmma_gfx12_supported() != 0
    })
}

pub fn memcpy_d2d<T: GpuScalar>(
    dst: &mut DeviceBuf<T>,
    dst_offset: usize,
    src: &DeviceBuf<T>,
    src_offset: usize,
    count: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let elem = std::mem::size_of::<T>();
    if dst_offset.checked_add(count).is_none_or(|v| v > dst.len())
        || src_offset.checked_add(count).is_none_or(|v| v > src.len())
    {
        return Err("memcpy_d2d range out of bounds".into());
    }
    if count == 0 {
        return Ok(());
    }
    let bytes = count.checked_mul(elem).ok_or("memcpy_d2d byte overflow")?;
    let dst_ptr = unsafe { (dst.as_mut_ptr() as *mut u8).add(dst_offset * elem) };
    let src_ptr = unsafe { (src.as_ptr() as *const u8).add(src_offset * elem) };
    check_hip(
        unsafe {
            ffi::my_hip_memcpy_d2d(
                dst_ptr as *mut c_void,
                src_ptr as *const c_void,
                bytes,
                stream_ptr(stream),
            )
        },
        "memcpy_d2d",
    )
}

/// Copy raw device memory on `stream` (or synchronously when it is `None`).
pub fn memcpy_d2d_async(
    dst_dev: *mut c_void,
    src_dev: *const c_void,
    bytes: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe { ffi::my_hip_memcpy_d2d(dst_dev, src_dev, bytes, stream_ptr(stream)) },
        "memcpy_d2d",
    )
}

pub fn memcpy_d2h_async(
    dst_host: *mut c_void,
    src_dev: *const c_void,
    bytes: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe { ffi::my_hip_memcpy_d2h(dst_host, src_dev, bytes, stream_ptr(stream)) },
        "memcpy_d2h",
    )
}

/// Owned pinned (page-locked) host memory for the probe.
pub struct HostPinnedBuf {
    ptr: *mut c_void,
    bytes: usize,
    /// Address for the GPU, null when the memory is not mapped.
    device: *mut c_void,
}

impl HostPinnedBuf {
    pub fn alloc(bytes: usize, mapped: bool) -> Result<Self, String> {
        let (mut ptr, mut device) = (ptr::null_mut(), ptr::null_mut());
        check_hip(
            unsafe { ffi::my_hip_host_malloc(&mut ptr, &mut device, bytes, mapped as i32) },
            "hip_host_malloc",
        )?;
        Ok(Self {
            ptr,
            bytes,
            device,
        })
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr as *mut u8
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) }
    }

    /// Device pointer for host-mapped pinned memory (only valid when
    /// allocated with `mapped = true`).  An error means that the system granted
    /// plain pinned memory only.
    pub fn device_ptr(&self) -> Result<*mut c_void, String> {
        if self.device.is_null() {
            return Err("host memory is not mapped for the GPU".to_string());
        }
        Ok(self.device)
    }
}

impl Drop for HostPinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { ffi::my_hip_host_free(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Launch the GPU -> CPU -> GPU flag round-trip probe kernel.
pub fn probe_roundtrip_launch(
    flags_dev: *mut c_void,
    iters: i32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe { ffi::my_hip_probe_roundtrip_launch(flags_dev, iters, stream_ptr(stream)) },
        "probe_roundtrip_launch",
    )
}

/// Owned HIP execution stream (`Drop` destroys the stream).
pub struct GpuStream {
    raw: *mut c_void,
    beside: OnceCell<Option<Rc<GpuStream>>>,
}

impl GpuStream {
    pub fn new() -> Result<Self, String> {
        let mut raw = ptr::null_mut();
        check_hip(unsafe { ffi::my_hip_stream_create(&mut raw) }, "stream_create")?;
        Ok(Self { raw, beside: OnceCell::new() })
    }

    /// A stream whose kernels run at the same time as those of this one, if there
    /// is any.  The first call takes some tens of milliseconds and must not come
    /// while this stream records a graph.
    pub fn beside(&self) -> Result<Option<Rc<GpuStream>>, String> {
        if self.beside.get().is_none() {
            let mut scratch = DeviceBuf::<u8>::alloc(64)?;
            // HIP hands out hardware queues in turn.  Hold on to the streams that do
            // not fit until one does, so the next one gets another queue.
            let mut tried = Vec::new();
            let mut found = None;
            while found.is_none() && tried.len() < 8 {
                let candidate = GpuStream::new()?;
                let mut fits = 0;
                check_hip(
                    unsafe {
                        ffi::my_hip_streams_side_by_side(
                            candidate.raw,
                            self.raw,
                            scratch.as_mut_ptr() as *mut u64,
                            &mut fits,
                        )
                    },
                    "streams_side_by_side",
                )?;
                if fits != 0 {
                    found = Some(Rc::new(candidate));
                } else {
                    tried.push(candidate);
                }
            }
            let _ = self.beside.set(found);
        }
        Ok(self.beside.get().cloned().flatten())
    }

    /// A stream with a hardware queue of its own, so that it can wait for
    /// launches of other streams.  None if the system has none.
    pub fn apart() -> Option<Self> {
        let mut raw = ptr::null_mut();
        let created = unsafe { ffi::my_hip_stream_create_apart(&mut raw) };
        (created == 0).then_some(Self { raw, beside: OnceCell::new() })
    }

    pub fn sync(&self) -> Result<(), String> {
        check_hip(unsafe { ffi::my_hip_stream_sync(self.raw) }, "stream_sync")
    }

    /// Wait for all streams on the current device.
    pub fn sync_all() -> Result<(), String> {
        check_hip(unsafe { ffi::my_hip_stream_sync(ptr::null_mut()) }, "device_sync")
    }

    pub fn begin_capture(&self) -> Result<(), String> {
        check_hip(
            unsafe { ffi::my_hip_stream_begin_capture(self.raw) },
            "stream_begin_capture",
        )
    }

    pub fn end_capture_instantiate(&self) -> Result<GpuGraphExec, String> {
        let mut raw = ptr::null_mut();
        check_hip(
            unsafe { ffi::my_hip_stream_end_capture_instantiate(self.raw, &mut raw) },
            "stream_end_capture_instantiate",
        )?;
        Ok(GpuGraphExec { raw })
    }

    pub(crate) fn as_ptr(&self) -> *mut c_void {
        self.raw
    }
}

/// Owned instantiated HIP Graph (`hipGraphExec_t`).
pub struct GpuGraphExec {
    raw: *mut c_void,
}

impl GpuGraphExec {
    pub fn launch(&self, stream: &GpuStream) -> Result<(), String> {
        check_hip(
            unsafe { ffi::my_hip_graph_launch(self.raw, stream.raw) },
            "graph_launch",
        )
    }
}

impl Drop for GpuGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = unsafe { ffi::my_hip_graph_exec_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

impl Drop for GpuStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = unsafe { ffi::my_hip_stream_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

fn stream_ptr(stream: Option<&GpuStream>) -> *mut c_void {
    stream.map_or(ptr::null_mut(), GpuStream::as_ptr)
}

/// Owned HIP event for GPU-side kernel timing (`Drop` destroys the event).
pub struct GpuEvent {
    raw: *mut c_void,
}

impl GpuEvent {
    pub fn new() -> Result<Self, String> {
        let mut raw = ptr::null_mut();
        check_hip(unsafe { ffi::my_hip_event_create(&mut raw) }, "event_create")?;
        Ok(Self { raw })
    }

    pub fn record(&self, stream: Option<&GpuStream>) -> Result<(), String> {
        check_hip(
            unsafe { ffi::my_hip_event_record(self.raw, stream_ptr(stream)) },
            "event_record",
        )
    }

    /// Return true when every operation recorded before this event has
    /// completed.  This never synchronizes the stream.
    pub fn is_complete(&self) -> Result<bool, String> {
        let rc = unsafe { ffi::my_hip_event_query(self.raw) };
        match rc {
            0 => Ok(true),
            1 => Ok(false),
            _ => Err(format!("event_query failed: {rc}")),
        }
    }

    pub fn wait_on_stream(&self, stream: &GpuStream) -> Result<(), String> {
        check_hip(
            unsafe { ffi::my_hip_stream_wait_event(stream.raw, self.raw) },
            "stream_wait_event",
        )
    }

    pub fn elapsed_ms(start: &GpuEvent, end: &GpuEvent) -> Result<f32, String> {
        let mut ms = 0.0f32;
        check_hip(
            unsafe { ffi::my_hip_event_elapsed_ms(&mut ms, start.raw, end.raw) },
            "event_elapsed_ms",
        )?;
        Ok(ms)
    }

    /// Block the host until this event's recorded work has completed.
    pub fn synchronize(&self) -> Result<(), String> {
        check_hip(
            unsafe { ffi::my_hip_event_synchronize(self.raw) },
            "event_synchronize",
        )
    }
}

impl Drop for GpuEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = unsafe { ffi::my_hip_event_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// Marker trait for plain-old-data element types safe to copy between host and GPU.
pub trait GpuScalar: Copy {}
impl GpuScalar for f32 {}
impl GpuScalar for u16 {}
impl GpuScalar for u32 {}
impl GpuScalar for u64 {}
impl GpuScalar for i32 {}
impl GpuScalar for u8 {}
impl GpuScalar for i8 {}

/// `SWIK_VRAM_TRACE=1`: diagnostic that tracks live [`DeviceBuf`] memory and
/// its peak, printed by [`vram_trace`].  Off, it costs one cached flag test.
fn vram_trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SWIK_VRAM_TRACE").is_some_and(|v| !v.is_empty() && v != "0"))
}

#[derive(Default)]
struct VramLive {
    buffers: HashMap<usize, usize>,
    live: usize,
    peak: usize,
}

fn vram_live() -> MutexGuard<'static, VramLive> {
    static LIVE: OnceLock<Mutex<VramLive>> = OnceLock::new();
    LIVE.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// Synchronize the device and trim its default memory pool to nothing.
/// Returns the bytes the pool held before.  Diagnostic.
pub fn trim_default_pool() -> Result<usize, String> {
    let mut reserved = 0usize;
    check_hip(unsafe { ffi::my_hip_trim_default_pool(0, &mut reserved) }, "trim_default_pool")?;
    Ok(reserved)
}

/// VRAM of this process from the DRM fdinfo of its GPU file descriptors
/// (Linux), counting each DRM client once.
fn process_vram_bytes() -> Option<usize> {
    let dir = std::fs::read_dir("/proc/self/fdinfo").ok()?;
    let mut seen = std::collections::HashSet::new();
    let mut total = 0usize;
    for entry in dir.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else { continue };
        let field = |name: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(name))
                .map(|v| v.trim().to_string())
        };
        let Some(client) = field("drm-client-id:") else { continue };
        if !seen.insert(client) {
            continue;
        }
        if let Some(v) = field("drm-memory-vram:") {
            let kib: usize = v.trim_end_matches("KiB").trim().parse().unwrap_or(0);
            total += kib * 1024;
        }
    }
    (!seen.is_empty()).then_some(total)
}

/// With `SWIK_VRAM_TRACE=1`, print free VRAM, the live and peak
/// [`DeviceBuf`] bytes since the previous call, and the largest live sizes.
pub fn vram_trace(label: &str) {
    if !vram_trace_on() {
        return;
    }
    let free = free_mem_bytes(0).unwrap_or(0);
    let mut v = vram_live();
    let mut sizes: HashMap<usize, usize> = HashMap::new();
    for &bytes in v.buffers.values() {
        *sizes.entry(bytes).or_default() += 1;
    }
    let mut sizes: Vec<(usize, usize)> = sizes.into_iter().collect();
    sizes.sort_unstable_by_key(|&(bytes, n)| std::cmp::Reverse(bytes * n));
    let mib = |b: usize| b as f64 / (1 << 20) as f64;
    let top: Vec<String> = sizes
        .iter()
        .take(10)
        .map(|&(bytes, n)| format!("{:.1}MiBx{n}", mib(bytes)))
        .collect();
    eprintln!(
        "[vram] {label}: free {:.0} MiB, process {:.0} MiB, DeviceBuf live {:.0} MiB in {} buffers, peak since last {:.0} MiB, device cache {:.0} MiB; largest {}",
        mib(free),
        mib(process_vram_bytes().unwrap_or(0)),
        mib(v.live),
        v.buffers.len(),
        mib(v.peak),
        mib(device_cache().cached_bytes),
        top.join(" ")
    );
    v.peak = v.live;
}

/// Owned, typed GPU VRAM buffer.  Small buffers are recycled through the
/// bounded device cache on drop; large buffers call `hipFree`.
///
/// The cache is not stream-aware.  The model's transient buffers are all used
/// on its single compute stream, so reuse is ordered after the previous kernel
/// on that stream; the warehouse's copy stream uses its own persistent buffers.
/// Future transient use on multiple streams would need event tracking here.
pub struct DeviceBuf<T: GpuScalar> {
    ptr: *mut c_void,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: GpuScalar> DeviceBuf<T> {
    /// Allocate uninitialized VRAM for `len` elements of `T`.
    pub fn alloc(len: usize) -> Result<Self, String> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or("DeviceBuf byte size overflow")?;
        let mut ptr = ptr::null_mut();
        if bytes > 0 {
            if let Some(cached) = device_cache_take(bytes) {
                ptr = cached;
            } else {
                check_hip(unsafe { ffi::my_hip_malloc(&mut ptr, bytes) }, "hip_malloc")?;
            }
            if vram_trace_on() {
                let mut v = vram_live();
                v.buffers.insert(ptr as usize, bytes);
                v.live += bytes;
                v.peak = v.peak.max(v.live);
            }
        }
        Ok(Self {
            ptr,
            len,
            _marker: PhantomData,
        })
    }

    /// Allocate VRAM and upload `host_data` onto `stream` (or default stream if `None`).
    pub fn from_slice(host_data: &[T], stream: Option<&GpuStream>) -> Result<Self, String> {
        let mut buf = Self::alloc(host_data.len())?;
        buf.copy_from_host(host_data, stream)?;
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn copy_from_host(&mut self, host_data: &[T], stream: Option<&GpuStream>) -> Result<(), String> {
        if host_data.len() != self.len {
            return Err(format!(
                "copy_from_host length mismatch: host={} vs device={}",
                host_data.len(),
                self.len
            ));
        }
        let bytes = self.len * std::mem::size_of::<T>();
        check_hip(
            unsafe {
                ffi::my_hip_memcpy_h2d(
                    self.ptr,
                    host_data.as_ptr() as *const c_void,
                    bytes,
                    stream_ptr(stream),
                )
            },
            "memcpy_h2d",
        )
    }

    pub fn copy_to_host(&self, host_out: &mut [T], stream: Option<&GpuStream>) -> Result<(), String> {
        if host_out.len() != self.len {
            return Err(format!(
                "copy_to_host length mismatch: host={} vs device={}",
                host_out.len(),
                self.len
            ));
        }
        let bytes = self.len * std::mem::size_of::<T>();
        check_hip(
            unsafe {
                ffi::my_hip_memcpy_d2h(
                    host_out.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    bytes,
                    stream_ptr(stream),
                )
            },
            "memcpy_d2h",
        )
    }

    pub fn to_vec(&self, stream: Option<&GpuStream>) -> Result<Vec<T>, String>
    where
        T: Default,
    {
        let mut out = vec![T::default(); self.len];
        self.copy_to_host(&mut out, stream)?;
        // Always synchronize before returning host memory so callers cannot
        // observe partial D2H transfers or miss asynchronous GPU errors.
        match stream {
            Some(s) => s.sync()?,
            None => check_hip(unsafe { ffi::my_hip_stream_sync(ptr::null_mut()) }, "device_sync")?,
        }
        Ok(out)
    }

    /// Copy only the first `len` elements to host and synchronize.  Used when
    /// a batch buffer (for example verify logits) is much larger than the
    /// active rows.
    pub fn to_vec_prefix(&self, len: usize, stream: Option<&GpuStream>) -> Result<Vec<T>, String>
    where
        T: Default,
    {
        if len > self.len {
            return Err(format!(
                "to_vec_prefix length {len} exceeds device buffer length {}",
                self.len
            ));
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![T::default(); len];
        let bytes = len * std::mem::size_of::<T>();
        check_hip(
            unsafe {
                ffi::my_hip_memcpy_d2h(
                    out.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    bytes,
                    stream_ptr(stream),
                )
            },
            "memcpy_d2h",
        )?;
        match stream {
            Some(s) => s.sync()?,
            None => check_hip(unsafe { ffi::my_hip_stream_sync(ptr::null_mut()) }, "device_sync")?,
        }
        Ok(out)
    }

    pub(crate) fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr as *mut T
    }

    /// Raw device pointer (for low-level probe copies and offset arithmetic).
    pub fn device_ptr(&self) -> *const c_void {
        self.ptr
    }

    pub fn device_ptr_mut(&mut self) -> *mut c_void {
        self.ptr
    }
}

impl<T: GpuScalar> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let bytes = self.len * std::mem::size_of::<T>();
            if vram_trace_on() {
                let mut v = vram_live();
                if let Some(b) = v.buffers.remove(&(self.ptr as usize)) {
                    v.live -= b;
                }
            }
            // A large buffer is freed at once, which waits for the GPU.
            if bytes > DEVICE_CACHE_MAX_BUFFER_BYTES || !beside::hold(self.ptr, bytes) {
                device_cache_give(self.ptr, bytes);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

fn validate_matmul_dims(
    x_len: usize,
    w_len: usize,
    y_len: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(i32, i32, i32), String> {
    if x_len < m * k {
        return Err(format!("matmul X too small: got {x_len}, need >= {m}*{k}"));
    }
    if w_len != n * k {
        return Err(format!("matmul W len mismatch: got {w_len}, expected {n}*{k}"));
    }
    if y_len < m * n {
        return Err(format!("matmul Y too small: got {y_len}, need >= {m}*{n}"));
    }
    let m32 = i32::try_from(m).map_err(|_| "M overflows i32")?;
    let n32 = i32::try_from(n).map_err(|_| "N overflows i32")?;
    let k32 = i32::try_from(k).map_err(|_| "K overflows i32")?;
    Ok((m32, n32, k32))
}

/// Multi-token GPU matmul (pure F32): `Y[M, N] = X[M, K] * W[N, K]^T`.
pub fn matmul_f32(
    x: &DeviceBuf<f32>,
    w: &DeviceBuf<f32>,
    y: &mut DeviceBuf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let (m32, n32, k32) = validate_matmul_dims(x.len(), w.len(), y.len(), m, n, k)?;
    check_hip(
        unsafe {
            ffi::my_hip_matmul_f32(
                x.as_ptr(),
                w.as_ptr(),
                y.as_mut_ptr(),
                m32,
                n32,
                k32,
                stream_ptr(stream),
            )
        },
        "matmul_f32",
    )
}

/// Multi-token GPU matmul (F16 weight x F32 input -> F32 output, F32 acc).
pub fn matmul_w16a32(
    x: &DeviceBuf<f32>,
    w_f16: &DeviceBuf<u16>,
    y: &mut DeviceBuf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || n == 0 || k == 0 {
        return Err("matmul_wmma dims must be > 0".into());
    }
    if x.len() < m * k || w_f16.len() < n * k || y.len() < m * n {
        return Err(format!(
            "matmul_wmma buffer too small: x={}, w={}, y={}, need m={m}, n={n}, k={k}",
            x.len(), w_f16.len(), y.len()
        ));
    }
    let m32 = i32::try_from(m).map_err(|_| "m overflow")?;
    let n32 = i32::try_from(n).map_err(|_| "n overflow")?;
    let k32 = i32::try_from(k).map_err(|_| "k overflow")?;
    check_hip(
        unsafe {
            ffi::my_hip_matmul_w16a32(
                x.as_ptr(),
                w_f16.as_ptr(),
                y.as_mut_ptr(),
                m32,
                n32,
                k32,
                stream_ptr(stream),
            )
        },
        "matmul_w16a32",
    )
}

/// Multi-token GPU matmul (F16 weight x F16 input -> F16 output, F32 acc).
pub fn matmul_f16(
    x_f16: &DeviceBuf<u16>,
    w_f16: &DeviceBuf<u16>,
    y_f16: &mut DeviceBuf<u16>,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let (m32, n32, k32) = validate_matmul_dims(x_f16.len(), w_f16.len(), y_f16.len(), m, n, k)?;
    check_hip(
        unsafe {
            ffi::my_hip_matmul_f16(
                x_f16.as_ptr(),
                w_f16.as_ptr(),
                y_f16.as_mut_ptr(),
                m32,
                n32,
                k32,
                stream_ptr(stream),
            )
        },
        "matmul_f16",
    )
}

/// Convert F32 array to F16 on GPU.
pub fn f32_to_f16(
    src: &DeviceBuf<f32>,
    dst_f16: &mut DeviceBuf<u16>,
    n_elems: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if src.len() < n_elems || dst_f16.len() < n_elems {
        return Err("f32_to_f16 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_f32_to_f16(
                src.as_ptr(),
                dst_f16.as_mut_ptr(),
                i64::try_from(n_elems).map_err(|_| "n_elems overflow")?,
                stream_ptr(stream),
            )
        },
        "f32_to_f16",
    )
}

/// Double-buffered 128x128x32 RDNA4 WMMA GEMM: X(f16) * W(f16)^T -> Y(f32).
pub fn matmul_wmma_f16_f32(
    x_f16: &DeviceBuf<u16>,
    w_f16: &DeviceBuf<u16>,
    y: &mut DeviceBuf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || n == 0 || k == 0 {
        return Err("matmul_wmma_f16_f32 dims must be > 0".into());
    }
    if x_f16.len() < m * k || w_f16.len() < n * k || y.len() < m * n {
        return Err(format!(
            "matmul_wmma_f16_f32 buffer too small: x={}, w={}, y={}, need m={m}, n={n}, k={k}",
            x_f16.len(), w_f16.len(), y.len()
        ));
    }
    let m32 = i32::try_from(m).map_err(|_| "m overflow")?;
    let n32 = i32::try_from(n).map_err(|_| "n overflow")?;
    let k32 = i32::try_from(k).map_err(|_| "k overflow")?;
    check_hip(
        unsafe {
            ffi::my_hip_matmul_wmma_f16_f32(
                x_f16.as_ptr(),
                w_f16.as_ptr(),
                y.as_mut_ptr(),
                m32,
                n32,
                k32,
                stream_ptr(stream),
            )
        },
        "matmul_wmma_f16_f32",
    )
}

/// Quantize F16 array to per-256-block signed int8 + float32 scales on GPU.
pub fn quantize_f16_to_i8_blk256(
    src_f16: &DeviceBuf<u16>,
    dst_i8: &mut DeviceBuf<i8>,
    dst_scales: &mut DeviceBuf<f32>,
    n_elems: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_elems == 0 || n_elems % 256 != 0 {
        return Err("quantize_f16_to_i8_blk256 n_elems must be non-zero multiple of 256".into());
    }
    if src_f16.len() < n_elems || dst_i8.len() < n_elems || dst_scales.len() < n_elems / 256 {
        return Err("quantize_f16_to_i8_blk256 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_quantize_f16_to_i8_blk256(
                src_f16.as_ptr(),
                dst_i8.as_mut_ptr(),
                dst_scales.as_mut_ptr(),
                i64::try_from(n_elems).map_err(|_| "n_elems overflow")?,
                stream_ptr(stream),
            )
        },
        "quantize_f16_to_i8_blk256",
    )
}

/// RDNA4 IU8 WMMA GEMM (128x128x128, per-256-block scales): X(i8) * W(i8)^T -> Y(f32).
/// `w_scratch_u16` is reused as raw `int8_t` storage (needs `w_scratch_u16.len() * 2 >= n * k`).
#[allow(clippy::too_many_arguments)]
pub fn matmul_wmma_i8_blk256_f32_scratch(
    x_i8: &DeviceBuf<i8>,
    x_scales: &DeviceBuf<f32>,
    w_scratch_u16: &DeviceBuf<u16>,
    w_scales: &DeviceBuf<f32>,
    y: &mut DeviceBuf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || n == 0 || k == 0 || k % 256 != 0 {
        return Err("matmul_wmma_i8_blk256_f32 dims invalid".into());
    }
    let n_blk = k / 256;
    if x_i8.len() < m * k
        || x_scales.len() < m * n_blk
        || w_scratch_u16.len() * 2 < n * k
        || w_scales.len() < n * n_blk
        || y.len() < m * n
    {
        return Err("matmul_wmma_i8_blk256_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_matmul_wmma_i8_blk256_f32(
                x_i8.as_ptr(),
                x_scales.as_ptr(),
                w_scratch_u16.as_ptr() as *const i8,
                w_scales.as_ptr(),
                y.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_wmma_i8_blk256_f32",
    )
}

/// Fused SwiGLU directly into per-256-block signed int8 + float32 scales (+ optional sum16).
pub fn swiglu_to_i8_blk256(
    gate: &DeviceBuf<f32>,
    up: &DeviceBuf<f32>,
    out_i8: &mut DeviceBuf<i8>,
    out_scales: &mut DeviceBuf<f32>,
    out_sum16: Option<&mut DeviceBuf<f32>>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n == 0 || n % 256 != 0 {
        return Err("swiglu_to_i8_blk256 n must be multiple of 256".into());
    }
    if gate.len() < n || up.len() < n || out_i8.len() < n || out_scales.len() < n / 256 {
        return Err("swiglu_to_i8_blk256 buffer too small".into());
    }
    let s16_ptr = match out_sum16 {
        Some(b) => {
            if b.len() < n / 16 { return Err("swiglu_to_i8_blk256 sum16 too small".into()); }
            b.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_swiglu_to_i8_blk256(
                gate.as_ptr(),
                up.as_ptr(),
                out_i8.as_mut_ptr(),
                out_scales.as_mut_ptr(),
                s16_ptr,
                i64::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "swiglu_to_i8_blk256",
    )
}

/// Fused sigmoid elementwise gate directly into per-256-block signed int8 + float32 scales (+ optional sum16).
pub fn sigmoid_elem_gate_to_i8_blk256(
    attn_out: &DeviceBuf<f32>,
    gate: &DeviceBuf<f32>,
    out_i8: &mut DeviceBuf<i8>,
    out_scales: &mut DeviceBuf<f32>,
    out_sum16: Option<&mut DeviceBuf<f32>>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n == 0 || n % 256 != 0 {
        return Err("sigmoid_elem_gate_to_i8_blk256 n must be multiple of 256".into());
    }
    if attn_out.len() < n || gate.len() < n || out_i8.len() < n || out_scales.len() < n / 256 {
        return Err("sigmoid_elem_gate_to_i8_blk256 buffer too small".into());
    }
    let s16_ptr = match out_sum16 {
        Some(b) => {
            if b.len() < n / 16 { return Err("sigmoid_elem_gate_to_i8_blk256 sum16 too small".into()); }
            b.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_sigmoid_elem_gate_to_i8_blk256(
                attn_out.as_ptr(),
                gate.as_ptr(),
                out_i8.as_mut_ptr(),
                out_scales.as_mut_ptr(),
                s16_ptr,
                i64::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "sigmoid_elem_gate_to_i8_blk256",
    )
}

/// Fused post-norm + residual add + next RMSNorm directly to per-256-block int8 + float32 scales (+ optional sum16).
#[allow(clippy::too_many_arguments)]
pub fn post_norm_add_rms_norm_eps_to_i8_blk256(
    x: &mut DeviceBuf<f32>,
    delta: &DeviceBuf<f32>,
    post_weight: &DeviceBuf<f32>,
    next_weight: &DeviceBuf<f32>,
    norm_out_i8: &mut DeviceBuf<i8>,
    norm_out_scales: &mut DeviceBuf<f32>,
    norm_out_sum16: Option<&mut DeviceBuf<f32>>,
    n_rows: usize,
    dim: usize,
    post_eps: f32,
    next_eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_rows == 0 || dim == 0 || dim % 256 != 0 {
        return Err("post_norm_add_rms_norm_eps_to_i8_blk256 invalid dims".into());
    }
    let n = n_rows * dim;
    if x.len() < n || delta.len() < n || post_weight.len() < dim || next_weight.len() < dim
        || norm_out_i8.len() < n || norm_out_scales.len() < n / 256
    {
        return Err("post_norm_add_rms_norm_eps_to_i8_blk256 buffer too small".into());
    }
    let s16_ptr = match norm_out_sum16 {
        Some(b) => {
            if b.len() < n / 16 { return Err("post_norm_add_rms_norm_eps_to_i8_blk256 sum16 too small".into()); }
            b.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_post_norm_add_rms_norm_eps_to_i8_blk256(
                x.as_mut_ptr(),
                delta.as_ptr(),
                post_weight.as_ptr(),
                next_weight.as_ptr(),
                norm_out_i8.as_mut_ptr(),
                norm_out_scales.as_mut_ptr(),
                s16_ptr,
                i32::try_from(n_rows).map_err(|_| "n_rows overflow")?,
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                post_eps,
                next_eps,
                stream_ptr(stream),
            )
        },
        "post_norm_add_rms_norm_eps_to_i8_blk256",
    )
}

/// RDNA4 WMMA matmul: casts X(f32)->fp16 in LDS, W(f16) -> Y(f32), F32 acc.
pub fn matmul_wmma(
    x: &DeviceBuf<f32>,
    w_f16: &DeviceBuf<u16>,
    y: &mut DeviceBuf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || n == 0 || k == 0 {
        return Err("matmul_wmma dims must be > 0".into());
    }
    if x.len() < m * k || w_f16.len() < n * k || y.len() < m * n {
        return Err(format!(
            "matmul_wmma buffer too small: x={}, w={}, y={}, need m={m}, n={n}, k={k}",
            x.len(), w_f16.len(), y.len()
        ));
    }
    let m32 = i32::try_from(m).map_err(|_| "m overflow")?;
    let n32 = i32::try_from(n).map_err(|_| "n overflow")?;
    let k32 = i32::try_from(k).map_err(|_| "k overflow")?;
    check_hip(
        unsafe {
            ffi::my_hip_matmul_wmma(
                x.as_ptr(),
                w_f16.as_ptr(),
                y.as_mut_ptr(),
                m32,
                n32,
                k32,
                stream_ptr(stream),
            )
        },
        "matmul_wmma",
    )
}

/// Fused M==1 FFN gate + up + SwiGLU GEMV on GPU.
pub fn ffn_gate_up_swiglu_gemv_w16a32(
    x: &DeviceBuf<f32>,
    w_gate_f16: &DeviceBuf<u16>,
    w_up_f16: &DeviceBuf<u16>,
    out: &mut DeviceBuf<f32>,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < k || w_gate_f16.len() != n * k || w_up_f16.len() != n * k || out.len() < n {
        return Err("ffn_gate_up_swiglu_gemv_w16a32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_ffn_gate_up_swiglu_gemv_w16a32(
                x.as_ptr(),
                w_gate_f16.as_ptr(),
                w_up_f16.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "ffn_gate_up_swiglu_gemv_w16a32",
    )
}

/// Fused multi-token FFN gate + up + SwiGLU WMMA on GPU.
pub fn ffn_gate_up_swiglu_wmma(
    x: &DeviceBuf<f32>,
    w_gate_f16: &DeviceBuf<u16>,
    w_up_f16: &DeviceBuf<u16>,
    out: &mut DeviceBuf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < m * k || w_gate_f16.len() != n * k || w_up_f16.len() != n * k || out.len() < m * n {
        return Err("ffn_gate_up_swiglu_wmma buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_ffn_gate_up_swiglu_wmma(
                x.as_ptr(),
                w_gate_f16.as_ptr(),
                w_up_f16.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "ffn_gate_up_swiglu_wmma",
    )
}

/// Dequantize a quantized row of `n_elems` elements on GPU into F32.
pub fn dequantize_row_f32(
    src: &DeviceBuf<u8>,
    dst: &mut DeviceBuf<f32>,
    ggml_type: u32,
    n_elems: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if dst.len() < n_elems {
        return Err("dequantize_row_f32 dst too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_dequantize_row_f32(
                src.as_ptr(),
                dst.as_mut_ptr(),
                ggml_type as i32,
                i32::try_from(n_elems).map_err(|_| "n_elems overflow")?,
                stream_ptr(stream),
            )
        },
        "dequantize_row_f32",
    )
}

/// Fast wave32 parallel dequantization on GPU into F16 (for RDNA4 WMMA prefill).
pub fn dequantize_row_f16(
    src: &DeviceBuf<u8>,
    dst_f16: &mut DeviceBuf<u16>,
    ggml_type: u32,
    n_elems: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if dst_f16.len() < n_elems {
        return Err("dequantize_row_f16 dst too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_dequantize_row_f16(
                src.as_ptr(),
                dst_f16.as_mut_ptr(),
                ggml_type as i32,
                i64::try_from(n_elems).map_err(|_| "n_elems overflow")?,
                stream_ptr(stream),
            )
        },
        "dequantize_row_f16",
    )
}

/// Fast wave32 parallel dequantization on GPU into per-256-block int8 + float32 scales.
/// Reuses `dst_scratch_u16` as raw `int8_t` storage (`dst_scratch_u16.len() * 2 >= n_elems`).
pub fn dequantize_row_i8_blk256_scratch(
    src: &DeviceBuf<u8>,
    dst_scratch_u16: &mut DeviceBuf<u16>,
    dst_scales: &mut DeviceBuf<f32>,
    ggml_type: u32,
    n_elems: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_elems == 0 || n_elems % 256 != 0 {
        return Err("dequantize_row_i8_blk256 n_elems must be multiple of 256".into());
    }
    if dst_scratch_u16.len() * 2 < n_elems || dst_scales.len() < n_elems / 256 {
        return Err("dequantize_row_i8_blk256 dst too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_dequantize_row_i8_blk256(
                src.as_ptr(),
                dst_scratch_u16.as_mut_ptr() as *mut i8,
                dst_scales.as_mut_ptr(),
                ggml_type as i32,
                i64::try_from(n_elems).map_err(|_| "n_elems overflow")?,
                stream_ptr(stream),
            )
        },
        "dequantize_row_i8_blk256",
    )
}

/// Quantized matmul with F32 activations & accumulation: `Y[m, n] = X[m, k] * dequant(W[n, k])^T`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_f32(
    x: &DeviceBuf<f32>,
    w: &DeviceBuf<u8>,
    y: &mut DeviceBuf<f32>,
    ggml_type: u32,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < m * k || y.len() < m * n {
        return Err("matmul_quant_f32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_f32(
                x.as_ptr(),
                w.as_ptr(),
                y.as_mut_ptr(),
                ggml_type as i32,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_quant_f32",
    )
}

/// Quantize F32 activation vector `[n_elems]` into Q8_1 blocks (40 bytes per 32 floats).
pub fn quantize_q8_1_f32(
    x: &DeviceBuf<f32>,
    out_q8_1: &mut DeviceBuf<u8>,
    n_elems: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < n_elems || out_q8_1.len() < (n_elems / 32) * 40 {
        return Err("quantize_q8_1_f32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_quantize_q8_1_f32(
                x.as_ptr(),
                out_q8_1.as_mut_ptr(),
                i32::try_from(n_elems).map_err(|_| "n_elems overflow")?,
                stream_ptr(stream),
            )
        },
        "quantize_q8_1_f32",
    )
}

/// Lossless GPU weight repacker for zero-LUT peak-bandwidth RDNA4 GEMV.
pub fn repack_quant(
    src: &DeviceBuf<u8>,
    dst: &mut DeviceBuf<u8>,
    src_type: u32,
    dst_type: u32,
    n_rows: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_repack_quant(
                src.as_ptr(),
                dst.as_mut_ptr(),
                src_type as i32,
                dst_type as i32,
                i32::try_from(n_rows).map_err(|_| "n_rows overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "repack_quant",
    )
}

/// Fast M==1 Q8_1 + RDNA4 sudot4 + LDS-LUT quantized GEMV for all 13 GGML types.
pub fn matmul_quant_q8_1_f32(
    x_q8_1: &DeviceBuf<u8>,
    w: &DeviceBuf<u8>,
    y: &mut DeviceBuf<f32>,
    ggml_type: u32,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x_q8_1.len() < (k / 32) * 40 || y.len() < n {
        return Err("matmul_quant_q8_1_f32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_q8_1_f32(
                x_q8_1.as_ptr(),
                w.as_ptr(),
                y.as_mut_ptr(),
                ggml_type as i32,
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_quant_q8_1_f32",
    )
}

/// Fused Q8_0 KV projection (`attn_k` + `attn_v` in 1 launch).
#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_q8_1_kv_q8_0_f32(
    x_q8_1: &DeviceBuf<u8>,
    wk: &DeviceBuf<u8>,
    wv: &DeviceBuf<u8>,
    yk: &mut DeviceBuf<f32>,
    yv: &mut DeviceBuf<f32>,
    kv_dim: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_q8_1_kv_q8_0_f32(
                x_q8_1.as_ptr(),
                wk.as_ptr(),
                wv.as_ptr(),
                yk.as_mut_ptr(),
                yv.as_mut_ptr(),
                i32::try_from(kv_dim).map_err(|_| "kv_dim overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_quant_q8_1_kv_q8_0_f32",
    )
}

/// One matrix of [`glimmer_gemv_q8_1_f32`]: `y[n] = w[n, k] * x[k]`.
pub struct GemvPart<'a> {
    pub w: &'a DeviceBuf<u8>,
    pub ggml_type: u32,
    pub n: usize,
    pub y: &'a mut DeviceBuf<f32>,
}

/// Up to four matrices times the same Q8_1 activations, in one launch.
/// `lanes8` picks the lane layout of Q4_K and IQ4_XS, which decides the last bits.
pub fn glimmer_gemv_q8_1_f32(
    x_q8_1: &DeviceBuf<u8>,
    parts: &mut [GemvPart<'_>],
    lanes8: bool,
    k: usize,
    warmer: &mut GlimmerWarmer,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x_q8_1.len() < (k / 32) * 40 || parts.iter().any(|p| p.y.len() < p.n) {
        return Err("glimmer_gemv_q8_1_f32 buffer size mismatch".into());
    }
    let raw = warmer.plan_launch(parts)?;
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_gemv_q8_1_f32(
                x_q8_1.as_ptr(),
                raw.as_ptr(),
                raw.len() as i32,
                lanes8 as i32,
                i32::try_from(k).map_err(|_| "k overflow")?,
                warmer.state.as_mut_ptr() as *mut u64,
                stream_ptr(stream),
            )
        },
        "glimmer_gemv_q8_1_f32",
    )
}

/// Bytes of 256 columns of 16 activation vectors, `X16` of `hip/glimmer_gemm_rows.h`.
pub const X16_BYTES: usize = 4736;

/// Up to four interleaved matrices times the same 16 activation vectors, in one launch.
pub fn glimmer_gemm_x16(
    x: &DeviceBuf<u8>,
    parts: &mut [GemvPart<'_>],
    k: usize,
    warmer: &mut GlimmerWarmer,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < k / 256 * X16_BYTES || parts.iter().any(|p| p.y.len() < 16 * p.n) {
        return Err("glimmer_gemm_x16 buffer size mismatch".into());
    }
    // Waves enough to keep VRAM busy.
    let tiles: usize = parts.iter().map(|p| p.n / 16).sum();
    let mut slices = 1;
    while tiles * slices < 900 && slices < 8 {
        slices *= 2;
    }
    let raw = warmer.plan_launch(parts)?;
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_gemm_x16(
                x.as_ptr() as *const _,
                raw.as_ptr(),
                raw.len() as i32,
                i32::try_from(k).map_err(|_| "k overflow")?,
                slices as i32,
                warmer.state.as_mut_ptr() as *mut u64,
                stream_ptr(stream),
            )
        },
        "glimmer_gemm_x16",
    )
}

/// Weight type of [`glimmer_high_bits`], for the plan of a warmer.
const IQ4_HIGH: u32 = 51;
/// Tiles of 16 rows that [`GlimmerShortHead`] multiplies in full at most.
const SHORT_TILES: usize = 1024;

/// The high two bits of the codes of an interleaved IQ4_XS matrix of `n` rows and `k` columns.
pub fn glimmer_high_bits(w: &DeviceBuf<u8>, n: usize, k: usize, stream: Option<&GpuStream>) -> Result<DeviceBuf<u8>, String> {
    if n % 16 != 0 || k % 256 != 0 || w.len() != n * k / 256 * 136 {
        return Err("glimmer_high_bits invalid matrix".into());
    }
    let mut high = DeviceBuf::<u8>::alloc(n * k / 256 * 72)?;
    check_hip(
        unsafe { ffi::my_hip_glimmer_high_bits(w.as_ptr(), high.as_mut_ptr(), n as i32, k as i32, stream_ptr(stream)) },
        "glimmer_high_bits",
    )?;
    Ok(high)
}

/// Finds the best tokens of 16 vectors with the high bits of an output matrix, and
/// multiplies only their rows in full.
pub struct GlimmerShortHead {
    best: DeviceBuf<f32>,
    list: DeviceBuf<i32>,
    y: DeviceBuf<f32>,
}

impl GlimmerShortHead {
    /// Words that [`GlimmerStepIo`] needs for the list of tiles.
    pub const WORDS: usize = SHORT_TILES;

    pub fn new(n_vocab: usize) -> Result<Self, String> {
        Ok(Self {
            best: DeviceBuf::alloc(n_vocab)?,
            list: DeviceBuf::alloc(1 + SHORT_TILES + n_vocab.div_ceil(16))?,
            y: DeviceBuf::alloc(16 * SHORT_TILES * 16)?,
        })
    }

    /// Logits of the best rows of the interleaved IQ4_XS matrix `w` (`n` rows, `k`
    /// columns) for the first `rows` vectors.  The list of tiles goes to word `at`
    /// of the results of `io`.  Returns 16 rows of [`Self::row_len`] logits;
    /// [`GlimmerStepIo::short_token`] turns their columns into tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        x: &DeviceBuf<u8>,
        w: &DeviceBuf<u8>,
        high: &DeviceBuf<u8>,
        [n, k]: [usize; 2],
        rows: usize,
        io: &GlimmerStepIo,
        at: usize,
        warmer: &mut GlimmerWarmer,
        stream: Option<&GpuStream>,
    ) -> Result<&DeviceBuf<f32>, String> {
        if x.len() < k / 256 * X16_BYTES
            || w.len() != n * k / 256 * 136
            || high.len() != n * k / 256 * 72
            || self.best.len() < n
            || self.list.len() < 1 + SHORT_TILES + n / 16
            || io.host.len() / 4 < io.out + at + SHORT_TILES
        {
            return Err("glimmer_short_head buffer size mismatch".into());
        }
        let plan = warmer.plan_launch(&mut [GemvPart { w: high, y: &mut self.best, ggml_type: IQ4_HIGH, n }])?;
        let host_list = unsafe { (io.host.device_ptr()? as *mut i32).add(io.out + at) };
        check_hip(
            unsafe {
                ffi::my_hip_glimmer_short_head(
                    x.as_ptr() as *const _, w.as_ptr(), high.as_ptr(), n as i32, k as i32, rows as i32, self.best.as_mut_ptr(),
                    self.list.as_mut_ptr(), host_list, self.y.as_mut_ptr(), warmer.state.as_mut_ptr() as *mut u64, plan[0].at,
                    stream_ptr(stream),
                )
            },
            "glimmer_short_head",
        )?;
        Ok(&self.y)
    }

    pub const fn row_len() -> usize {
        SHORT_TILES * 16
    }
}

/// All of attention between its weight products, for 16 tokens of a draft tree.
/// `tree`: depths and masks; `None` for consecutive tokens that all see each other.
/// `window`: `None` attends to everything, without RoPE.
#[allow(clippy::too_many_arguments)]
pub fn glimmer_tree_attention(
    [q, k, v]: [&DeviceBuf<f32>; 3],
    gate: Option<&DeviceBuf<f32>>,
    q_norm: &DeviceBuf<f32>,
    k_norm: &DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    out: &mut DeviceBuf<u8>,
    d_pos: &DeviceBuf<i32>,
    tree: Option<[&DeviceBuf<i32>; 2]>,
    n_heads: usize,
    n_kv_heads: usize,
    window: Option<usize>,
    freq_base: f32,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let (q_dim, kv_dim) = (n_heads * 128, n_kv_heads * 128);
    if q.len() < 16 * q_dim
        || gate.is_some_and(|g| g.len() < 16 * q_dim)
        || k.len() < 16 * kv_dim
        || v.len() < 16 * kv_dim
        || q_norm.len() < 128
        || k_norm.len() < 128
        || out.len() < q_dim / 256 * X16_BYTES
        || d_pos.len() < 1
        || tree.iter().flatten().any(|b| b.len() < 16)
    {
        return Err("glimmer_tree_attention buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_tree_attention(
                q.as_ptr(), k.as_ptr(), v.as_ptr(), q_norm.as_ptr(), k_norm.as_ptr(), k_cache.as_mut_ptr(), v_cache.as_mut_ptr(),
                gate.map_or(ptr::null(), |g| g.as_ptr()), out.as_mut_ptr() as *mut _, d_pos.as_ptr(), tree.map_or(ptr::null(), |t| t[0].as_ptr()), tree.map_or(ptr::null(), |t| t[1].as_ptr()),
                n_heads as i32, n_kv_heads as i32, window.unwrap_or(0) as i32, freq_base, eps, stream_ptr(stream),
            )
        },
        "glimmer_tree_attention",
    )
}

/// The drafter's convolution of 16 tokens before a branch, as X16 blocks.
pub fn glimmer_draft_conv(
    x: &DeviceBuf<f32>,
    delta: &DeviceBuf<f32>,
    base: &DeviceBuf<f32>,
    out: &mut DeviceBuf<u8>,
    dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < 16 * dim || delta.len() < 16 * 1664 || base.len() < 4 * dim || out.len() < dim / 256 * X16_BYTES {
        return Err("glimmer_draft_conv buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_draft_conv(
                x.as_ptr(), delta.as_ptr(), base.as_ptr(), out.as_mut_ptr() as *mut _, dim as i32, stream_ptr(stream),
            )
        },
        "glimmer_draft_conv",
    )
}

/// `x += conv(branch)`, then `rms_norm(x) * weight` as floats and as X16 blocks.
/// Vector `t` of the result is that of token `t + skip`.
#[allow(clippy::too_many_arguments)]
pub fn glimmer_draft_post(
    x: &mut DeviceBuf<f32>,
    branch: &DeviceBuf<f32>,
    delta: &DeviceBuf<f32>,
    base: &DeviceBuf<f32>,
    weight: &DeviceBuf<f32>,
    out_f32: &mut DeviceBuf<f32>,
    out: &mut DeviceBuf<u8>,
    dim: usize,
    eps: f32,
    skip: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if [x.len(), branch.len(), out_f32.len()].iter().any(|&n| n < 16 * dim)
        || delta.len() < 16 * 1664
        || base.len() < 4 * dim
        || weight.len() < dim
        || out.len() < dim / 256 * X16_BYTES
    {
        return Err("glimmer_draft_post buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_draft_post(
                x.as_mut_ptr(), branch.as_ptr(), delta.as_ptr(), base.as_ptr(), weight.as_ptr(), out_f32.as_mut_ptr(),
                out.as_mut_ptr() as *mut _, dim as i32, eps, skip as i32, stream_ptr(stream),
            )
        },
        "glimmer_draft_post",
    )
}

/// 16 rows of `k` floats as X16 blocks: the given `rows`, or the first 16.
pub fn glimmer_to_x16(
    src: &DeviceBuf<f32>,
    rows: Option<&DeviceBuf<i32>>,
    x: &mut DeviceBuf<u8>,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if src.len() < 16 * k || x.len() < k / 256 * X16_BYTES || rows.is_some_and(|r| r.len() < 16) {
        return Err("glimmer_to_x16 buffer size mismatch".into());
    }
    let rows = rows.map_or(ptr::null(), |r| r.as_ptr());
    check_hip(
        unsafe { ffi::my_hip_glimmer_to_x16(src.as_ptr(), rows, x.as_mut_ptr() as *mut _, k as i32, stream_ptr(stream)) },
        "glimmer_to_x16",
    )
}

/// Norm and RoPE of 16 keys from position `pos` on, and their rows of the KV cache.
#[allow(clippy::too_many_arguments)]
pub fn glimmer_context_kv(
    [k, v]: [&DeviceBuf<f32>; 2],
    k_norm: &DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    pos: &DeviceBuf<i32>,
    n_kv_heads: usize,
    freq_base: f32,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let n = 16 * n_kv_heads * 128;
    if k.len() < n || v.len() < n || k_norm.len() < 128 || k_cache.len() < n || v_cache.len() < n || pos.len() < 1 {
        return Err("glimmer_context_kv buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_context_kv(
                k.as_ptr(), v.as_ptr(), k_norm.as_ptr(), k_cache.as_mut_ptr(), v_cache.as_mut_ptr(), pos.as_ptr(),
                n_kv_heads as i32, freq_base, eps, stream_ptr(stream),
            )
        },
        "glimmer_context_kv",
    )
}

/// `silu(a) * b`, or `a * sigmoid(b)` with `gate`, of 16 vectors of `k` floats as X16 blocks.
pub fn glimmer_mul_to_x16(
    a: &DeviceBuf<f32>,
    b: &DeviceBuf<f32>,
    x: &mut DeviceBuf<u8>,
    k: usize,
    gate: bool,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if a.len() < 16 * k || b.len() < 16 * k || x.len() < k / 256 * X16_BYTES {
        return Err("glimmer_mul_to_x16 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_mul_to_x16(
                a.as_ptr(), b.as_ptr(), x.as_mut_ptr() as *mut _, k as i32, gate as i32, stream_ptr(stream),
            )
        },
        "glimmer_mul_to_x16",
    )
}

/// `x += rms_norm(delta) * post_weight`, then `rms_norm(x) * next_weight` as X16 blocks.
#[allow(clippy::too_many_arguments)]
pub fn glimmer_post_norm_x16(
    x: &mut DeviceBuf<f32>,
    delta: &DeviceBuf<f32>,
    post_weight: &DeviceBuf<f32>,
    next_weight: &DeviceBuf<f32>,
    out: &mut DeviceBuf<u8>,
    dim: usize,
    post_eps: f32,
    next_eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < 16 * dim
        || delta.len() < 16 * dim
        || post_weight.len() < dim
        || next_weight.len() < dim
        || out.len() < dim / 256 * X16_BYTES
    {
        return Err("glimmer_post_norm_x16 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_post_norm_x16(
                x.as_mut_ptr(), delta.as_ptr(), post_weight.as_ptr(), next_weight.as_ptr(), out.as_mut_ptr() as *mut _,
                dim as i32, post_eps, next_eps, stream_ptr(stream),
            )
        },
        "glimmer_post_norm_x16",
    )
}

/// Keeps VRAM busy between the weight products of a decode step: a small kernel
/// on a second stream reads the start of the next matrices into the last-level
/// cache.  It only reads, so answers do not depend on it.
pub struct GlimmerWarmer {
    /// `None` when no stream can run beside the step; then nothing is warmed.
    stream: Option<Rc<GpuStream>>,
    plan: Vec<ffi::SwikWarmLaunch>,
    bytes: u64,
    plan_dev: Option<DeviceBuf<u8>>,
    state: DeviceBuf<u8>,
    groups: usize,
}

impl GlimmerWarmer {
    /// Record the plan by passing this to every weight product of the step.
    /// `groups` workgroups read; more of them get in the way of the products.
    pub fn new(max_launches: usize, groups: usize) -> Result<Self, String> {
        let state = DeviceBuf::<u8>::alloc((9 + max_launches) * 8)?;
        Ok(Self { stream: None, plan: Vec::new(), bytes: 0, plan_dev: None, state, groups })
    }

    /// Add a launch to the plan.  Returns its matrices as the kernels take them.
    fn plan_launch(&mut self, parts: &mut [GemvPart<'_>]) -> Result<Vec<ffi::SwikGemvPart>, String> {
        let mut launch = ffi::SwikWarmLaunch { at: self.bytes, bytes: 0, w: [ptr::null(); 4], size: [0; 4] };
        let raw = parts
            .iter_mut()
            .enumerate()
            .map(|(i, p)| {
                let at = launch.at + launch.bytes;
                *launch.w.get_mut(i).ok_or("more than four matrices")? = p.w.as_ptr();
                launch.size[i] = p.w.len() as u64;
                launch.bytes += launch.size[i];
                Ok(ffi::SwikGemvPart {
                    w: p.w.as_ptr(),
                    y: p.y.as_mut_ptr(),
                    qt: p.ggml_type as i32,
                    n: i32::try_from(p.n).map_err(|_| "n overflow")?,
                    at,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if self.plan.len() + 8 >= self.state.len() / 8 {
            return Err("too many launches for the warmer".into());
        }
        self.bytes += launch.bytes;
        self.plan.push(launch);
        Ok(raw)
    }

    /// Forget the plan, to record another one for steps on `decode`.  No step may
    /// be running.
    pub fn clear(&mut self, decode: &GpuStream) -> Result<(), String> {
        self.stream = decode.beside()?;
        if let Some(stream) = &self.stream {
            stream.sync()?;
        }
        self.plan.clear();
        self.bytes = 0;
        self.plan_dev = None;
        Ok(())
    }

    /// Warm for the step that was just launched.
    pub fn launch(&mut self) -> Result<(), String> {
        let Some(stream) = &self.stream else { return Ok(()) };
        if self.plan_dev.is_none() {
            let raw = unsafe {
                std::slice::from_raw_parts(self.plan.as_ptr() as *const u8, std::mem::size_of_val(&self.plan[..]))
            };
            self.plan_dev = Some(DeviceBuf::from_slice(raw, Some(stream))?);
            stream.sync()?;
        }
        let plan = self.plan_dev.as_ref().map_or(ptr::null(), |p| p.as_ptr());
        check_hip(
            unsafe {
                ffi::my_hip_glimmer_warm(
                    plan as *const ffi::SwikWarmLaunch,
                    self.plan.len() as i32,
                    self.state.as_mut_ptr() as *mut u64,
                    self.groups as i32,
                    stream.as_ptr(),
                )
            },
            "glimmer_warm",
        )?;
        // Nothing waits for this stream, so its launches have to be sent off:
        // "not ready" is the answer to expect.
        let _ = unsafe { ffi::my_hip_stream_query(stream.as_ptr()) };
        Ok(())
    }
}

impl Drop for GlimmerWarmer {
    fn drop(&mut self) {
        // The buffers go back to a pool that other streams take from.
        if let Some(stream) = &self.stream {
            let _ = stream.sync();
        }
    }
}

/// What a Glimmer step gets from the host and gives back, in pinned memory that
/// the GPU reads and writes itself.  Copies from and to ordinary memory leave the
/// GPU idle between two steps.
pub struct GlimmerStepIo {
    host: HostPinnedBuf,
    out: usize, // offset of the results after the tokens
}

impl GlimmerStepIo {
    // In 32-bit words: 16 tokens that come back, the position, 16 depths, 16 masks.
    const POS: usize = 16;
    const ROWS: usize = 64;

    /// For `n` floats of embedding rows, and `out` words of results besides tokens.
    pub fn new(n: usize, out: usize) -> Result<Self, String> {
        Ok(Self { host: HostPinnedBuf::alloc((Self::ROWS + n + out) * 4, true)?, out: Self::ROWS + n })
    }

    /// Record the kernel that brings the input of a step into VRAM.  `tree`: the
    /// depths and masks of a draft tree.
    pub fn record_input(
        &self,
        d_pos: &mut DeviceBuf<i32>,
        tree: Option<[&mut DeviceBuf<i32>; 2]>,
        x: &mut DeviceBuf<f32>,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        let n = self.out - Self::ROWS;
        if d_pos.len() < 1 || x.len() < n || tree.iter().flatten().any(|b| b.len() < 16) {
            return Err("glimmer_step_input invalid buffer lengths".into());
        }
        let base = self.host.device_ptr()? as *const i32;
        let [depths, masks] = tree.map_or([ptr::null_mut(); 2], |t| t.map(|b| b.as_mut_ptr()));
        check_hip(
            unsafe {
                ffi::my_hip_glimmer_step_input(
                    base.add(Self::POS),
                    base.add(Self::ROWS) as *const f32,
                    d_pos.as_mut_ptr(),
                    depths,
                    masks,
                    x.as_mut_ptr(),
                    i32::try_from(n).map_err(|_| "n_embd overflow")?,
                    stream_ptr(stream),
                )
            },
            "glimmer_step_input",
        )
    }

    /// Record the choice of the next token of each of `rows` rows of `logits`;
    /// [`Self::tokens`] reads them.
    pub fn record_argmax(
        &self,
        logits: &DeviceBuf<f32>,
        rows: usize,
        n_vocab: usize,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        if rows > 16 || logits.len() < rows * n_vocab {
            return Err("glimmer step argmax invalid buffer lengths".into());
        }
        let (rows, n) = (rows as i32, i32::try_from(n_vocab).map_err(|_| "n overflow")?);
        let out = self.host.device_ptr()? as *mut i32;
        check_hip(
            unsafe { ffi::my_hip_argmax_batch_f32(logits.as_ptr(), out, rows, n, stream_ptr(stream)) },
            "argmax_batch_f32",
        )
    }

    /// Record the 16 best tokens of each row and their logits: `rows * 16` words
    /// each at the start of [`Self::results`].
    pub fn record_top16(
        &self,
        logits: &DeviceBuf<f32>,
        rows: usize,
        n_vocab: usize,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        if logits.len() < rows * n_vocab || self.host.len() / 4 < self.out + rows * 32 {
            return Err("glimmer step top16 invalid buffer lengths".into());
        }
        let ids = unsafe { (self.host.device_ptr()? as *mut i32).add(self.out) };
        check_hip(
            unsafe {
                ffi::my_hip_topk16_logits_f32(
                    logits.as_ptr(), ids, ids.add(rows * 16) as *mut f32, rows as i32,
                    i32::try_from(n_vocab).map_err(|_| "n overflow")?, 1.0, 0.0, stream_ptr(stream),
                )
            },
            "topk16_logits_f32",
        )
    }

    /// Record a copy of the first `n` floats of `src` to word `at` of [`Self::results`].
    pub fn record_copy(&self, src: &DeviceBuf<f32>, n: usize, at: usize, stream: Option<&GpuStream>) -> Result<(), String> {
        if src.len() < n || self.host.len() / 4 < self.out + at + n {
            return Err("glimmer step copy invalid buffer lengths".into());
        }
        let out = unsafe { (self.host.device_ptr()? as *mut f32).add(self.out + at) };
        check_hip(unsafe { ffi::my_hip_copy_f32(src.as_ptr(), out, 0, n as i32, stream_ptr(stream)) }, "copy_f32")
    }

    fn words(&mut self) -> &mut [u32] {
        let n = self.host.len() / 4;
        unsafe { std::slice::from_raw_parts_mut(self.host.as_mut_ptr() as *mut u32, n) }
    }

    /// Set the input of the next step.  No step may be running.
    pub fn set_input(&mut self, pos: i32, tree: Option<[&[i32]; 2]>, rows: &[f32]) -> Result<(), String> {
        let end = self.out;
        let host = self.words();
        if end - Self::ROWS != rows.len() || tree.iter().flatten().any(|t| t.len() != 16) {
            return Err("glimmer step input has the wrong length".into());
        }
        host[Self::POS] = pos as u32;
        for (i, &v) in tree.iter().flatten().flat_map(|t| t.iter()).enumerate() {
            host[Self::POS + 1 + i] = v as u32;
        }
        for (h, v) in host[Self::ROWS..end].iter_mut().zip(rows) {
            *h = v.to_bits();
        }
        Ok(())
    }

    /// Wait for the step on `stream` and return its tokens.
    pub fn tokens(&self, stream: &GpuStream) -> Result<[i32; 16], String> {
        stream.sync()?;
        Ok(unsafe { std::ptr::read_volatile(self.host.as_ptr() as *const [i32; 16]) })
    }

    /// The token of column `i` of the logits of [`GlimmerShortHead::record`], with
    /// the list of tiles at the start of `list`.
    pub fn short_token(list: &[u32], i: usize) -> usize {
        list[i / 16] as usize * 16 + i % 16
    }

    /// Wait for the step on `stream` and return its results besides tokens.
    pub fn results(&mut self, stream: &GpuStream) -> Result<&[u32], String> {
        stream.sync()?;
        let at = self.out;
        Ok(&self.words()[at..])
    }
}

/// Fused M==1 post_norm(post_eps) + residual_add + next_rms_norm(next_eps) + Q8_1 quantize.
#[allow(clippy::too_many_arguments)]
pub fn post_norm_add_rms_norm_eps_q8_1_f32(
    x: &mut DeviceBuf<f32>,
    delta: &DeviceBuf<f32>,
    post_weight: &DeviceBuf<f32>,
    next_weight: &DeviceBuf<f32>,
    out_q8_1: &mut DeviceBuf<u8>,
    dim: usize,
    post_eps: f32,
    next_eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_post_norm_add_rms_norm_eps_q8_1_f32(
                x.as_mut_ptr(),
                delta.as_ptr(),
                post_weight.as_ptr(),
                next_weight.as_ptr(),
                out_q8_1.as_mut_ptr(),
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                post_eps,
                next_eps,
                stream_ptr(stream),
            )
        },
        "post_norm_add_rms_norm_eps_q8_1_f32",
    )
}

/// Fused elementwise sigmoid gate + Q8_1 quantize.
pub fn sigmoid_elem_gate_q8_1_f32(
    attn_out: &DeviceBuf<f32>,
    gate: &DeviceBuf<f32>,
    out_q8_1: &mut DeviceBuf<u8>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_sigmoid_elem_gate_q8_1_f32(
                attn_out.as_ptr(),
                gate.as_ptr(),
                out_q8_1.as_mut_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "sigmoid_elem_gate_q8_1_f32",
    )
}

/// Fused SwiGLU + Q8_1 quantize.
pub fn swiglu_q8_1_f32(
    gate: &DeviceBuf<f32>,
    up: &DeviceBuf<f32>,
    out_q8_1: &mut DeviceBuf<u8>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_swiglu_q8_1_f32(
                gate.as_ptr(),
                up.as_ptr(),
                out_q8_1.as_mut_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "swiglu_q8_1_f32",
    )
}

/// Fused M==1 Glimmer QK-Norm + optional Interleaved RoPE + KV cache write.
#[allow(clippy::too_many_arguments)]
pub fn glimmer_qk_norm_rope_kv_dev_f32(
    q: &mut DeviceBuf<f32>,
    k_in: &DeviceBuf<f32>,
    v_in: &DeviceBuf<f32>,
    q_norm: &DeviceBuf<f32>,
    k_norm: &DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    is_swa: bool,
    freq_base: f32,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_qk_norm_rope_kv_dev_f32(
                q.as_mut_ptr(),
                k_in.as_ptr(),
                v_in.as_ptr(),
                q_norm.as_ptr(),
                k_norm.as_ptr(),
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
                d_pos.as_ptr(),
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                if is_swa { 1 } else { 0 },
                freq_base,
                eps,
                stream_ptr(stream),
            )
        },
        "glimmer_qk_norm_rope_kv_dev_f32",
    )
}

/// Multi-row RMSNorm (`out` may alias `x` via `rms_norm_f32_inplace`).
pub fn rms_norm_f32(
    x: &DeviceBuf<f32>,
    weight: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    n_rows: usize,
    dim: usize,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < n_rows * dim || out.len() < n_rows * dim || weight.len() != dim {
        return Err(format!(
            "rms_norm_f32 dim mismatch: x={} out={} w={} expected n_rows={n_rows} dim={dim}",
            x.len(),
            out.len(),
            weight.len()
        ));
    }
    let nr = i32::try_from(n_rows).map_err(|_| "n_rows overflows i32")?;
    let d = i32::try_from(dim).map_err(|_| "dim overflows i32")?;
    check_hip(
        unsafe {
            ffi::my_hip_rms_norm_f32(
                x.as_ptr(),
                weight.as_ptr(),
                out.as_mut_ptr(),
                nr,
                d,
                eps,
                stream_ptr(stream),
            )
        },
        "rms_norm_f32",
    )
}

/// In-place multi-row RMSNorm (used for per-head QK-Norm and post-norms).
pub fn rms_norm_f32_inplace(
    x: &mut DeviceBuf<f32>,
    weight: &DeviceBuf<f32>,
    n_rows: usize,
    dim: usize,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < n_rows * dim || weight.len() != dim {
        return Err(format!(
            "rms_norm_f32_inplace dim mismatch: x={} w={} expected n_rows={n_rows} dim={dim}",
            x.len(),
            weight.len()
        ));
    }
    let nr = i32::try_from(n_rows).map_err(|_| "n_rows overflows i32")?;
    let d = i32::try_from(dim).map_err(|_| "dim overflows i32")?;
    let ptr = x.as_mut_ptr();
    check_hip(
        unsafe {
            ffi::my_hip_rms_norm_f32(
                ptr as *const f32,
                weight.as_ptr(),
                ptr,
                nr,
                d,
                eps,
                stream_ptr(stream),
            )
        },
        "rms_norm_f32_inplace",
    )
}

/// Weightless in-place RMSNorm (`weight == NULL`, e.g. Glimmer `embd_norm`).
pub fn rms_norm_no_weight_f32_inplace(
    x: &mut DeviceBuf<f32>,
    n_rows: usize,
    dim: usize,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < n_rows * dim {
        return Err("rms_norm_no_weight_f32_inplace buffer too small".into());
    }
    let ptr = x.as_mut_ptr();
    check_hip(
        unsafe {
            ffi::my_hip_rms_norm_f32(
                ptr as *const f32,
                std::ptr::null(),
                ptr,
                i32::try_from(n_rows).map_err(|_| "n_rows overflow")?,
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                eps,
                stream_ptr(stream),
            )
        },
        "rms_norm_no_weight_f32_inplace",
    )
}

/// Fused residual add + RMSNorm: `x += delta; norm_out = rms_norm(x, weight, eps)`.
#[allow(clippy::too_many_arguments)]
pub fn add_rms_norm_f32(
    x: &mut DeviceBuf<f32>,
    delta: &DeviceBuf<f32>,
    weight: &DeviceBuf<f32>,
    norm_out: &mut DeviceBuf<f32>,
    n_rows: usize,
    dim: usize,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < n_rows * dim
        || delta.len() < n_rows * dim
        || norm_out.len() < n_rows * dim
        || weight.len() != dim
    {
        return Err("add_rms_norm_f32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_add_rms_norm_f32(
                x.as_mut_ptr(),
                delta.as_ptr(),
                weight.as_ptr(),
                norm_out.as_mut_ptr(),
                i32::try_from(n_rows).map_err(|_| "n_rows overflow")?,
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                eps,
                stream_ptr(stream),
            )
        },
        "add_rms_norm_f32",
    )
}

/// Fused post-norm + residual add + optional next RMSNorm on GPU.
#[allow(clippy::too_many_arguments)]
pub fn post_norm_add_rms_norm_f32(
    x: &mut DeviceBuf<f32>,
    delta: &DeviceBuf<f32>,
    post_weight: &DeviceBuf<f32>,
    next_weight: Option<&DeviceBuf<f32>>,
    norm_out: Option<&mut DeviceBuf<f32>>,
    n_rows: usize,
    dim: usize,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < n_rows * dim || delta.len() < n_rows * dim || post_weight.len() != dim {
        return Err("post_norm_add_rms_norm_f32 buffer size mismatch".into());
    }
    let (nw_ptr, out_ptr) = match (next_weight, norm_out) {
        (Some(nw), Some(out)) => {
            if nw.len() != dim || out.len() < n_rows * dim {
                return Err("post_norm_add_rms_norm_f32 next buffer size mismatch".into());
            }
            (nw.as_ptr(), out.as_mut_ptr())
        }
        (None, None) => (std::ptr::null(), std::ptr::null_mut()),
        _ => return Err("post_norm_add_rms_norm_f32 next_weight/norm_out mismatch".into()),
    };
    check_hip(
        unsafe {
            ffi::my_hip_post_norm_add_rms_norm_f32(
                x.as_mut_ptr(),
                delta.as_ptr(),
                post_weight.as_ptr(),
                nw_ptr,
                out_ptr,
                i32::try_from(n_rows).map_err(|_| "n_rows overflow")?,
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                eps,
                stream_ptr(stream),
            )
        },
        "post_norm_add_rms_norm_f32",
    )
}

/// Fused Q+K+V+gate split + QK-Norm + NeoX RoPE + KV-cache write (head_dim == 128).
#[allow(clippy::too_many_arguments)]
pub fn qkvg_post_f32(
    qkvg: &DeviceBuf<f32>,
    q_norm: &DeviceBuf<f32>,
    k_norm: &DeviceBuf<f32>,
    freq_factors: Option<&DeviceBuf<f32>>,
    q_out: &mut DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    gate_out: &mut DeviceBuf<f32>,
    m: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_dims: usize,
    freq_base: f32,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let stride = q_dim + 2 * kv_dim + n_heads;
    if qkvg.len() < m * stride
        || q_out.len() < m * q_dim
        || k_cache.len() < (pos_start + m) * kv_dim
        || v_cache.len() < (pos_start + m) * kv_dim
        || gate_out.len() < m * n_heads
        || q_norm.len() != head_dim
        || k_norm.len() != head_dim
    {
        return Err("qkvg_post_f32 buffer size mismatch".into());
    }
    let ff_ptr = freq_factors.map_or(std::ptr::null(), |b| b.as_ptr());
    check_hip(
        unsafe {
            ffi::my_hip_qkvg_post_f32(
                qkvg.as_ptr(),
                q_norm.as_ptr(),
                k_norm.as_ptr(),
                ff_ptr,
                q_out.as_mut_ptr(),
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
                gate_out.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(pos_start).map_err(|_| "pos_start overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(n_dims).map_err(|_| "n_dims overflow")?,
                freq_base,
                eps,
                stream_ptr(stream),
            )
        },
        "qkvg_post_f32",
    )
}

/// Device-pos variant of `qkvg_post_f32` for M == 1 HIP Graph capture (`*d_pos`).
#[allow(clippy::too_many_arguments)]
pub fn qkvg_post_dev_f32(
    qkvg: &DeviceBuf<f32>,
    q_norm: &DeviceBuf<f32>,
    k_norm: &DeviceBuf<f32>,
    freq_factors: Option<&DeviceBuf<f32>>,
    q_out: &mut DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    gate_out: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_dims: usize,
    freq_base: f32,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let ff_ptr = freq_factors.map_or(std::ptr::null(), |b| b.as_ptr());
    check_hip(
        unsafe {
            ffi::my_hip_qkvg_post_dev_f32(
                qkvg.as_ptr(),
                q_norm.as_ptr(),
                k_norm.as_ptr(),
                ff_ptr,
                q_out.as_mut_ptr(),
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
                gate_out.as_mut_ptr(),
                d_pos.as_ptr(),
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(n_dims).map_err(|_| "n_dims overflow")?,
                freq_base,
                eps,
                stream_ptr(stream),
            )
        },
        "qkvg_post_dev_f32",
    )
}

/// Interleaved (NORM) RoPE in-place on `[m, n_heads, head_dim]` for positions `pos_start..pos_start+m`.
#[allow(clippy::too_many_arguments)]
pub fn rope_norm_f32(
    x: &mut DeviceBuf<f32>,
    freq_factors: Option<&DeviceBuf<f32>>,
    m: usize,
    n_heads: usize,
    head_dim: usize,
    n_dims: usize,
    pos_start: usize,
    freq_base: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < m * n_heads * head_dim {
        return Err("rope_norm_f32 buffer too small".into());
    }
    let ff_ptr = freq_factors.map_or(std::ptr::null(), |b| b.as_ptr());
    check_hip(
        unsafe {
            ffi::my_hip_rope_norm_f32(
                x.as_mut_ptr(),
                ff_ptr,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(n_dims).map_err(|_| "n_dims overflow")?,
                i32::try_from(pos_start).map_err(|_| "pos_start overflow")?,
                freq_base,
                stream_ptr(stream),
            )
        },
        "rope_norm_f32",
    )
}

/// Elementwise sigmoid gate: `out[i] *= sigmoid(gate[i])`.
pub fn sigmoid_elem_gate_f32(
    out: &mut DeviceBuf<f32>,
    gate: &DeviceBuf<f32>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if out.len() < n || gate.len() < n {
        return Err("sigmoid_elem_gate_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_sigmoid_elem_gate_f32(
                out.as_mut_ptr(),
                gate.as_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "sigmoid_elem_gate_f32",
    )
}

/// Fused SwiGLU -> F16 output for prefill WMMA.
pub fn swiglu_to_f16(
    gate: &DeviceBuf<f32>,
    up: &DeviceBuf<f32>,
    out_f16: &mut DeviceBuf<u16>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if gate.len() < n || up.len() < n || out_f16.len() < n {
        return Err("swiglu_to_f16 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_swiglu_to_f16(
                gate.as_ptr(),
                up.as_ptr(),
                out_f16.as_mut_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "swiglu_to_f16",
    )
}

/// Fused elementwise sigmoid attention gate -> F16 output for prefill WMMA.
pub fn sigmoid_elem_gate_to_f16(
    attn_out: &DeviceBuf<f32>,
    gate: &DeviceBuf<f32>,
    out_f16: &mut DeviceBuf<u16>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if attn_out.len() < n || gate.len() < n || out_f16.len() < n {
        return Err("sigmoid_elem_gate_to_f16 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_sigmoid_elem_gate_to_f16(
                attn_out.as_ptr(),
                gate.as_ptr(),
                out_f16.as_mut_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "sigmoid_elem_gate_to_f16",
    )
}

/// Fused post_norm(post_eps) + residual_add + next_rms_norm(next_eps) -> F16 output (for WMMA prefill).
#[allow(clippy::too_many_arguments)]
pub fn post_norm_add_rms_norm_eps_to_f16(
    x: &mut DeviceBuf<f32>,
    delta: &DeviceBuf<f32>,
    post_weight: &DeviceBuf<f32>,
    next_weight: Option<&DeviceBuf<f32>>,
    norm_out_f16: Option<&mut DeviceBuf<u16>>,
    n_rows: usize,
    dim: usize,
    post_eps: f32,
    next_eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < n_rows * dim || delta.len() < n_rows * dim || post_weight.len() < dim {
        return Err("post_norm_add_rms_norm_eps_to_f16 buffer too small".into());
    }
    let nw_ptr = match next_weight {
        Some(w) => {
            if w.len() < dim {
                return Err("post_norm_add_rms_norm_eps_to_f16 next_weight too small".into());
            }
            w.as_ptr()
        }
        None => std::ptr::null(),
    };
    let out_ptr = match norm_out_f16 {
        Some(o) => {
            if o.len() < n_rows * dim {
                return Err("post_norm_add_rms_norm_eps_to_f16 norm_out_f16 too small".into());
            }
            o.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_post_norm_add_rms_norm_eps_to_f16(
                x.as_mut_ptr(),
                delta.as_ptr(),
                post_weight.as_ptr(),
                nw_ptr,
                out_ptr,
                i32::try_from(n_rows).map_err(|_| "n_rows overflow")?,
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                post_eps,
                next_eps,
                stream_ptr(stream),
            )
        },
        "post_norm_add_rms_norm_eps_to_f16",
    )
}

/// Small-batch (M = 1..64) Q8_1 quantized GEMM sharing W across M tokens in registers.
#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_q8_1_batch_f32(
    x_q8_1: &DeviceBuf<u8>,
    w: &DeviceBuf<u8>,
    y: &mut DeviceBuf<f32>,
    ggml_type: u32,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || n == 0 || k == 0 || y.len() < m * n {
        return Err("matmul_quant_q8_1_batch_f32 invalid dims or dst too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_q8_1_batch_f32(
                x_q8_1.as_ptr(),
                w.as_ptr(),
                y.as_mut_ptr(),
                ggml_type as i32,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_quant_q8_1_batch_f32",
    )
}

/// Batch-invariant variant of [`matmul_quant_q8_1_batch_f32`]: one token and
/// several tokens use the same reduction order, so the same row is bitwise
/// identical regardless of the batch size.
#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_q8_1_batch_consistent_f32(
    x_q8_1: &DeviceBuf<u8>,
    w: &DeviceBuf<u8>,
    y: &mut DeviceBuf<f32>,
    ggml_type: u32,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || n == 0 || k == 0 || y.len() < m * n {
        return Err("matmul_quant_q8_1_batch_consistent_f32 invalid dims or dst too small".into());
    }
    if k % 32 != 0 || x_q8_1.len() < m * (k / 32) * 40 {
        return Err("matmul_quant_q8_1_batch_consistent_f32 x_q8_1 too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_quant_gemv_f32(
                x_q8_1.as_ptr(),
                w.as_ptr(),
                y.as_mut_ptr(),
                ggml_type as i32,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_quant_q8_1_batch_consistent_f32",
    )
}

/// Weighted sum of hyper-connection streams: `out[t,i] = sum_s read_w[s] *
/// streams[t,s,i]`.
pub fn nano_read_streams_f32(
    streams: &DeviceBuf<f32>,
    read_w: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    m: usize,
    n_streams: usize,
    dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || n_streams == 0 || dim == 0
        || streams.len() < m * n_streams * dim
        || read_w.len() != n_streams
        || out.len() < m * dim
    {
        return Err("nano_read_streams_f32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_read_streams_f32(
                streams.as_ptr(),
                read_w.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_streams).map_err(|_| "n_streams overflow")?,
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_read_streams_f32",
    )
}

/// Fused hyper-connection read + RMSNorm.  The unfused path is
/// [`nano_read_streams_f32`] followed by [`rms_norm_f32`].
pub fn nano_read_streams_rmsnorm_f32(
    streams: &DeviceBuf<f32>,
    read_w: &DeviceBuf<f32>,
    weight: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    m: usize,
    n_streams: usize,
    dim: usize,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || n_streams == 0 || dim == 0
        || streams.len() < m * n_streams * dim
        || read_w.len() != n_streams
        || weight.len() != dim
        || out.len() < m * dim
    {
        return Err("nano_read_streams_rmsnorm_f32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_read_streams_rmsnorm_f32(
                streams.as_ptr(),
                read_w.as_ptr(),
                weight.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_streams).map_err(|_| "n_streams overflow")?,
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                eps,
                stream_ptr(stream),
            )
        },
        "nano_read_streams_rmsnorm_f32",
    )
}

/// Write an update vector back into the three hyper-connection streams.
pub fn nano_write_streams_f32(
    streams: &DeviceBuf<f32>,
    mix: &DeviceBuf<f32>,
    write_w: &DeviceBuf<f32>,
    update: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    m: usize,
    n_streams: usize,
    dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || n_streams == 0 || dim == 0
        || streams.len() < m * n_streams * dim
        || mix.len() != n_streams * n_streams
        || write_w.len() != n_streams
        || update.len() < m * dim
        || out.len() < m * n_streams * dim
    {
        return Err("nano_write_streams_f32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_write_streams_f32(
                streams.as_ptr(),
                mix.as_ptr(),
                write_w.as_ptr(),
                update.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_streams).map_err(|_| "n_streams overflow")?,
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_write_streams_f32",
    )
}

/// In-place hyper-connection write for the prompt path.  All input stream
/// values for a position are read before the outputs overwrite them.
pub fn nano_write_streams_inplace_f32(
    streams: &mut DeviceBuf<f32>,
    mix: &DeviceBuf<f32>,
    write_w: &DeviceBuf<f32>,
    update: &DeviceBuf<f32>,
    m: usize,
    n_streams: usize,
    dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0
        || n_streams == 0
        || n_streams > 8
        || dim == 0
        || streams.len() < m * n_streams * dim
        || mix.len() != n_streams * n_streams
        || write_w.len() != n_streams
        || update.len() < m * dim
    {
        return Err("nano_write_streams_inplace_f32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_write_streams_inplace_f32(
                streams.as_mut_ptr(),
                mix.as_ptr(),
                write_w.as_ptr(),
                update.as_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_streams).map_err(|_| "n_streams overflow")?,
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_write_streams_inplace_f32",
    )
}

/// NemoChonk relu-square activation `relu(16*tanh(x/16))^2`.
pub fn nano_relu_sqr_f32(
    x: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n == 0 || x.len() < n || out.len() < n {
        return Err("nano_relu_sqr_f32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_relu_sqr_f32(
                x.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_relu_sqr_f32",
    )
}

/// Fused relu-square + Q8_1 quantization.
pub fn nano_relu_sqr_q8_1_f32(
    x: &DeviceBuf<f32>,
    out_q8_1: &mut DeviceBuf<u8>,
    n_elems: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_elems == 0 || n_elems % 32 != 0 || x.len() < n_elems || out_q8_1.len() < (n_elems / 32) * 40 {
        return Err("nano_relu_sqr_q8_1_f32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_relu_sqr_q8_1_f32(
                x.as_ptr(),
                out_q8_1.as_mut_ptr(),
                i32::try_from(n_elems).map_err(|_| "n_elems overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_relu_sqr_q8_1_f32",
    )
}

/// GDP convolution, silu, q/k L2 normalization, beta and decay preparation.
/// Buffers are laid out per token with head-major q/k/v rows; see
/// `hip/nano_gdp.hip`.
pub fn nano_gdp_prep_f32(
    q_raw: &DeviceBuf<f32>,
    k_raw: &DeviceBuf<f32>,
    v_raw: &DeviceBuf<f32>,
    beta_lin: &DeviceBuf<f32>,
    alpha_lin: &DeviceBuf<f32>,
    conv_w: &DeviceBuf<f32>,
    conv_in: Option<&DeviceBuf<f32>>,
    a: &DeviceBuf<f32>,
    dt_b: &DeviceBuf<f32>,
    q_norm: &mut DeviceBuf<f32>,
    k_norm: &mut DeviceBuf<f32>,
    v_out: &mut DeviceBuf<f32>,
    beta_out: &mut DeviceBuf<f32>,
    g_out: &mut DeviceBuf<f32>,
    conv_out: &mut DeviceBuf<f32>,
    t: usize,
    h: usize,
    l2_eps: f32,
    decay_min: f32,
    parallel: bool,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    const D: usize = 128;
    const DV: usize = 64;
    const R: usize = 3;
    const KERNEL: usize = 4;
    let per_head = D + R * (D + DV);
    let channels = h * per_head;
    let q_n = t * h * D;
    let kv_n = t * R * h * (D + DV);
    let conv_n = (KERNEL - 1) * channels;
    let conv_in_ok = match conv_in {
        Some(buf) => buf.len() >= conv_n,
        None => conv_out.len() >= conv_n,
    };
    if t == 0
        || h == 0
        || q_raw.len() < q_n
        || k_raw.len() < t * R * h * D
        || v_raw.len() < t * R * h * DV
        || beta_lin.len() < t * R * h
        || alpha_lin.len() < t * h
        || conv_w.len() < channels * KERNEL
        || !conv_in_ok
        || a.len() < h
        || dt_b.len() < h
        || q_norm.len() < q_n
        || k_norm.len() < t * R * h * D
        || v_out.len() < t * R * h * DV
        || beta_out.len() < t * R * h
        || g_out.len() < t * h
        || conv_out.len() < conv_n
    {
        return Err(format!(
            "nano_gdp_prep_f32 buffer size mismatch (t={t}, h={h}, kv={kv_n})"
        ));
    }
    let conv_in_ptr = match conv_in {
        Some(buf) => buf.as_ptr(),
        None => conv_out.as_ptr(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_nano_gdp_prep_f32(
                q_raw.as_ptr(),
                k_raw.as_ptr(),
                v_raw.as_ptr(),
                beta_lin.as_ptr(),
                alpha_lin.as_ptr(),
                conv_w.as_ptr(),
                conv_in_ptr,
                a.as_ptr(),
                dt_b.as_ptr(),
                q_norm.as_mut_ptr(),
                k_norm.as_mut_ptr(),
                v_out.as_mut_ptr(),
                beta_out.as_mut_ptr(),
                g_out.as_mut_ptr(),
                conv_out.as_mut_ptr(),
                i32::try_from(t).map_err(|_| "t overflow")?,
                i32::try_from(h).map_err(|_| "h overflow")?,
                l2_eps,
                decay_min,
                i32::from(parallel),
                stream_ptr(stream),
            )
        },
        "nano_gdp_prep_f32",
    )
}

/// Apply GDP to `t` tokens.  `state_in` and `state_out` may alias.  The state
/// holds only the 64 observable rows per head, `[head][row][128]`; the 64
/// square-state padding rows that the q read-out never uses are omitted.
pub fn nano_gdp_apply_f32(
    q_norm: &DeviceBuf<f32>,
    k_norm: &DeviceBuf<f32>,
    v: &DeviceBuf<f32>,
    beta: &DeviceBuf<f32>,
    g: &DeviceBuf<f32>,
    state_in: Option<&DeviceBuf<f32>>,
    state_out: &mut DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    t: usize,
    h: usize,
    scale: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    const D: usize = 128;
    const DV: usize = 64;
    const R: usize = 3;
    let state_n = h * D * DV;
    let state_in_ok = match state_in {
        Some(buf) => buf.len() >= state_n,
        None => state_out.len() >= state_n,
    };
    if t == 0
        || h == 0
        || q_norm.len() < t * h * D
        || k_norm.len() < t * R * h * D
        || v.len() < t * R * h * DV
        || beta.len() < t * R * h
        || g.len() < t * h
        || !state_in_ok
        || state_out.len() < state_n
        || out.len() < t * h * DV
    {
        return Err(format!(
            "nano_gdp_apply_f32 buffer size mismatch (t={t}, h={h})"
        ));
    }
    let state_in_ptr = match state_in {
        Some(buf) => buf.as_ptr(),
        None => state_out.as_ptr(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_nano_gdp_apply_f32(
                q_norm.as_ptr(),
                k_norm.as_ptr(),
                v.as_ptr(),
                beta.as_ptr(),
                g.as_ptr(),
                state_in_ptr,
                state_out.as_mut_ptr(),
                out.as_mut_ptr(),
                i32::try_from(t).map_err(|_| "t overflow")?,
                i32::try_from(h).map_err(|_| "h overflow")?,
                scale,
                stream_ptr(stream),
            )
        },
        "nano_gdp_apply_f32",
    )
}

/// GDP output gate and per-head RMSNorm (f64 sum of squares).
pub fn nano_gdp_post_f32(
    out: &DeviceBuf<f32>,
    gate: &DeviceBuf<f32>,
    ssm_norm: &DeviceBuf<f32>,
    gated: &mut DeviceBuf<f32>,
    t: usize,
    h: usize,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    const DV: usize = 64;
    if t == 0
        || h == 0
        || out.len() < t * h * DV
        || gate.len() < t * h * DV
        || ssm_norm.len() < h * DV
        || gated.len() < t * h * DV
    {
        return Err(format!(
            "nano_gdp_post_f32 buffer size mismatch (t={t}, h={h})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_gdp_post_f32(
                out.as_ptr(),
                gate.as_ptr(),
                ssm_norm.as_ptr(),
                gated.as_mut_ptr(),
                i32::try_from(t).map_err(|_| "t overflow")?,
                i32::try_from(h).map_err(|_| "h overflow")?,
                eps,
                stream_ptr(stream),
            )
        },
        "nano_gdp_post_f32",
    )
}

/// LayerNorm with elementwise weight and bias for the sparse-attention
/// indexer.  `x` and `out` are [rows, n]; weight and bias have n values.
pub fn nano_sparse_layernorm_f32(
    x: &DeviceBuf<f32>,
    weight: &DeviceBuf<f32>,
    bias: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    rows: usize,
    n: usize,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if rows == 0
        || n == 0
        || !(eps >= 0.0)
        || x.len() < rows * n
        || weight.len() < n
        || bias.len() < n
        || out.len() < rows * n
    {
        return Err(format!(
            "nano_sparse_layernorm_f32 buffer size mismatch (rows={rows}, n={n})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_layernorm_f32(
                x.as_ptr(),
                weight.as_ptr(),
                bias.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                eps,
                stream_ptr(stream),
            )
        },
        "nano_sparse_layernorm_f32",
    )
}

/// [`nano_sparse_layernorm_f32`] that writes its rows as Q8_1 blocks, and as F32
/// too when `out` is given.
#[allow(clippy::too_many_arguments)]
pub fn nano_sparse_layernorm_q8_f32(
    x: &DeviceBuf<f32>,
    weight: &DeviceBuf<f32>,
    bias: &DeviceBuf<f32>,
    out: Option<&mut DeviceBuf<f32>>,
    out_q8: &mut DeviceBuf<u8>,
    rows: usize,
    n: usize,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if rows == 0
        || n == 0
        || n % 32 != 0
        || !(eps >= 0.0)
        || x.len() < rows * n
        || weight.len() < n
        || bias.len() < n
        || out.as_ref().is_some_and(|o| o.len() < rows * n)
        || out_q8.len() < q8_1_bytes(rows * n)
    {
        return Err(format!(
            "nano_sparse_layernorm_q8_f32 buffer size mismatch (rows={rows}, n={n})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_layernorm_q8_f32(
                x.as_ptr(),
                weight.as_ptr(),
                bias.as_ptr(),
                out.map_or(ptr::null_mut(), |o| o.as_mut_ptr()),
                out_q8.as_mut_ptr(),
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                eps,
                stream_ptr(stream),
            )
        },
        "nano_sparse_layernorm_q8_f32",
    )
}

/// [`nano_sparse_store_kv`] for indexer keys that still need their
/// LayerNorm.  `idx_out` receives the normalized F32 keys.
#[allow(clippy::too_many_arguments)]
pub fn nano_sparse_norm_store_kv(
    k: &DeviceBuf<f32>,
    v: &DeviceBuf<f32>,
    idx_k_raw: &DeviceBuf<f32>,
    norm_w: &DeviceBuf<f32>,
    norm_b: &DeviceBuf<f32>,
    k_table: &DeviceBuf<u64>,
    v_table: &DeviceBuf<u64>,
    idx_table: &DeviceBuf<u64>,
    idx_out: Option<&mut DeviceBuf<f32>>,
    token_start: usize,
    t: usize,
    chunk_size: usize,
    format: KvFormat,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    const KD: usize = 256;
    const VD: usize = 256;
    const ID: usize = 128;
    let last = token_start
        .checked_add(t)
        .ok_or("sparse KV token range overflow")?;
    if t == 0
        || chunk_size == 0
        || !(eps >= 0.0)
        || k.len() < t * KD
        || v.len() < t * VD
        || idx_k_raw.len() < t * ID
        || norm_w.len() < ID
        || norm_b.len() < ID
        || idx_out.as_ref().is_some_and(|o| o.len() < t * ID)
        || [k_table, v_table, idx_table]
            .iter()
            .any(|table| table.len() <= (last - 1) / chunk_size)
    {
        return Err(format!(
            "nano_sparse_norm_store_kv buffer size mismatch (start={token_start}, t={t})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_norm_store_kv(
                k.as_ptr(),
                v.as_ptr(),
                idx_k_raw.as_ptr(),
                norm_w.as_ptr(),
                norm_b.as_ptr(),
                k_table.as_ptr(),
                v_table.as_ptr(),
                idx_table.as_ptr(),
                idx_out.map_or(ptr::null_mut(), |o| o.as_mut_ptr()),
                i32::try_from(token_start).map_err(|_| "token_start overflow")?,
                i32::try_from(t).map_err(|_| "t overflow")?,
                i32::try_from(chunk_size).map_err(|_| "chunk_size overflow")?,
                (format == KvFormat::Fp8) as i32,
                eps,
                stream_ptr(stream),
            )
        },
        "nano_sparse_norm_store_kv",
    )
}

/// Store `t` tokens of K/V/indexer keys in `format` at absolute positions
/// starting at `token_start`.  The three tables contain device addresses of 4096-token
/// chunks; see `SparseKvLayerCache`.
pub fn nano_sparse_store_kv(
    k: &DeviceBuf<f32>,
    v: &DeviceBuf<f32>,
    idx_k: &DeviceBuf<f32>,
    k_table: &DeviceBuf<u64>,
    v_table: &DeviceBuf<u64>,
    idx_table: &DeviceBuf<u64>,
    token_start: usize,
    t: usize,
    chunk_size: usize,
    format: KvFormat,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    const KD: usize = 256;
    const VD: usize = 256;
    const ID: usize = 128;
    if t == 0
        || chunk_size == 0
        || k.len() < t * KD
        || v.len() < t * VD
        || idx_k.len() < t * ID
    {
        return Err(format!(
            "nano_sparse_store_kv buffer size mismatch (t={t})"
        ));
    }
    let last = token_start
        .checked_add(t)
        .ok_or("sparse KV token range overflow")?;
    let last_chunk = (last - 1) / chunk_size;
    if k_table.len() <= last_chunk
        || v_table.len() <= last_chunk
        || idx_table.len() <= last_chunk
    {
        return Err(format!(
            "nano_sparse_store_kv chunk table too short (last chunk {last_chunk})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_store_kv(
                k.as_ptr(),
                v.as_ptr(),
                idx_k.as_ptr(),
                k_table.as_ptr(),
                v_table.as_ptr(),
                idx_table.as_ptr(),
                i32::try_from(token_start).map_err(|_| "token_start overflow")?,
                i32::try_from(t).map_err(|_| "t overflow")?,
                i32::try_from(chunk_size).map_err(|_| "chunk_size overflow")?,
                (format == KvFormat::Fp8) as i32,
                stream_ptr(stream),
            )
        },
        "nano_sparse_store_kv",
    )
}

/// Exact top-k over `queries` score rows, then an ascending sort of the
/// selected cell indices.  `n_allowed` overrides `fixed_n` when supplied.
/// The FFI requires `k` to be a power of two.
pub fn nano_sparse_topk_f32(
    scores: &DeviceBuf<f32>,
    n_allowed: Option<&DeviceBuf<i32>>,
    fixed_n: usize,
    out_indices: &mut DeviceBuf<u32>,
    queries: usize,
    score_stride: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if queries == 0
        || score_stride < k
        || k == 0
        || (k & (k - 1)) != 0
        || scores.len() < queries * score_stride
        || out_indices.len() < queries * k
    {
        return Err(format!(
            "nano_sparse_topk_f32 buffer size mismatch (queries={queries}, stride={score_stride}, k={k})"
        ));
    }
    if let Some(allowed) = n_allowed {
        if allowed.len() < queries {
            return Err("nano_sparse_topk_f32 n_allowed is too short".into());
        }
    } else if fixed_n < k || fixed_n > score_stride {
        return Err(format!(
            "nano_sparse_topk_f32 fixed_n {fixed_n} must be in [{k}, {score_stride}]"
        ));
    }
    let allowed_ptr = match n_allowed {
        Some(buf) => buf.as_ptr(),
        None => ptr::null(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_topk_f32(
                scores.as_ptr(),
                allowed_ptr,
                i32::try_from(fixed_n).map_err(|_| "fixed_n overflow")?,
                out_indices.as_mut_ptr(),
                i32::try_from(queries).map_err(|_| "queries overflow")?,
                i32::try_from(score_stride).map_err(|_| "score_stride overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_sparse_topk_f32",
    )
}

/// Allocate the multi-block top-k scratch once, before the first decode that
/// can use it and outside any graph capture.  The buffer is bound to one
/// stream; another stream falls back to the single-block kernel.
pub fn nano_sparse_topk_multi_prepare(stream: Option<&GpuStream>) -> Result<(), String> {
    check_hip(
        unsafe { ffi::my_hip_nano_sparse_topk_multi_prepare(stream_ptr(stream)) },
        "nano_sparse_topk_multi_prepare",
    )
}

/// Multi-block exact top-k for one query.  The HIP wrapper takes the
/// single-block path when `queries != 1`, `n_allowed` is supplied,
/// `fixed_n <= k`, the scratch is not prepared, or the stream differs from the
/// one that prepared it.
pub fn nano_sparse_topk_multi_f32(
    scores: &DeviceBuf<f32>,
    n_allowed: Option<&DeviceBuf<i32>>,
    fixed_n: usize,
    out_indices: &mut DeviceBuf<u32>,
    queries: usize,
    score_stride: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if queries == 0
        || score_stride < k
        || k == 0
        || (k & (k - 1)) != 0
        || scores.len() < queries * score_stride
        || out_indices.len() < queries * k
    {
        return Err(format!(
            "nano_sparse_topk_multi_f32 buffer size mismatch (queries={queries}, stride={score_stride}, k={k})"
        ));
    }
    if let Some(allowed) = n_allowed {
        if allowed.len() < queries {
            return Err("nano_sparse_topk_multi_f32 n_allowed is too short".into());
        }
    } else if fixed_n < k || fixed_n > score_stride {
        return Err(format!(
            "nano_sparse_topk_multi_f32 fixed_n {fixed_n} must be in [{k}, {score_stride}]"
        ));
    }
    let allowed_ptr = match n_allowed {
        Some(buf) => buf.as_ptr(),
        None => ptr::null(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_topk_multi_f32(
                scores.as_ptr(),
                allowed_ptr,
                i32::try_from(fixed_n).map_err(|_| "fixed_n overflow")?,
                out_indices.as_mut_ptr(),
                i32::try_from(queries).map_err(|_| "queries overflow")?,
                i32::try_from(score_stride).map_err(|_| "score_stride overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_sparse_topk_multi_f32",
    )
}

/// [`nano_sparse_topk_multi_f32`] for row `row` of a `[rows][score_stride]`
/// score matrix, with its `fixed_n` cells, writing row `row` of `out_indices`.
pub fn nano_sparse_topk_multi_row_f32(
    scores: &DeviceBuf<f32>,
    row: usize,
    fixed_n: usize,
    out_indices: &mut DeviceBuf<u32>,
    score_stride: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if score_stride < k
        || k == 0
        || (k & (k - 1)) != 0
        || scores.len() < (row + 1) * score_stride
        || out_indices.len() < (row + 1) * k
        || fixed_n < k
        || fixed_n > score_stride
    {
        return Err(format!(
            "nano_sparse_topk_multi_row_f32 size mismatch (row={row}, stride={score_stride}, k={k}, n={fixed_n})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_topk_multi_f32(
                scores.as_ptr().add(row * score_stride),
                ptr::null(),
                i32::try_from(fixed_n).map_err(|_| "fixed_n overflow")?,
                out_indices.as_mut_ptr().add(row * k),
                1,
                i32::try_from(score_stride).map_err(|_| "score_stride overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_sparse_topk_multi_row_f32",
    )
}

/// Exact top-k with the sampled lower-bound prefilter for long contexts.
/// `candidate_keys` is a temporary buffer of `queries * candidate_capacity`
/// 64-bit entries.  The FFI returns the final indices sorted by cell index.
pub fn nano_sparse_topk_prefilter_f32(
    scores: &DeviceBuf<f32>,
    n_allowed: Option<&DeviceBuf<i32>>,
    fixed_n: usize,
    candidate_keys: &mut DeviceBuf<u64>,
    candidate_capacity: usize,
    out_indices: &mut DeviceBuf<u32>,
    queries: usize,
    score_stride: usize,
    k: usize,
    sample_stride: usize,
    candidate_counts: Option<&mut DeviceBuf<u32>>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if queries == 0
        || score_stride < k
        || k == 0
        || (k & (k - 1)) != 0
        || candidate_capacity == 0
        || sample_stride == 0
        || scores.len() < queries * score_stride
        || candidate_keys.len() < queries * candidate_capacity
        || out_indices.len() < queries * k
    {
        return Err(format!(
            "nano_sparse_topk_prefilter_f32 size mismatch (queries={queries}, stride={score_stride}, k={k}, capacity={candidate_capacity})"
        ));
    }
    if let Some(allowed) = n_allowed {
        if allowed.len() < queries {
            return Err("nano_sparse_topk_prefilter_f32 n_allowed is too short".into());
        }
    } else if fixed_n <= k || fixed_n > score_stride {
        return Err(format!(
            "nano_sparse_topk_prefilter_f32 fixed_n {fixed_n} must be in ({k}, {score_stride}]"
        ));
    }
    let allowed_ptr = match n_allowed {
        Some(buf) => buf.as_ptr(),
        None => ptr::null(),
    };
    let counts_ptr = match candidate_counts {
        Some(buf) => {
            if buf.len() < queries {
                return Err(
                    "nano_sparse_topk_prefilter_f32 candidate_counts is too short".into(),
                );
            }
            buf.as_mut_ptr()
        }
        None => ptr::null_mut(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_topk_prefilter_f32(
                scores.as_ptr(),
                allowed_ptr,
                i32::try_from(fixed_n).map_err(|_| "fixed_n overflow")?,
                candidate_keys.as_mut_ptr(),
                i32::try_from(candidate_capacity).map_err(|_| "candidate_capacity overflow")?,
                out_indices.as_mut_ptr(),
                i32::try_from(queries).map_err(|_| "queries overflow")?,
                i32::try_from(score_stride).map_err(|_| "score_stride overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                i32::try_from(sample_stride).map_err(|_| "sample_stride overflow")?,
                counts_ptr,
                stream_ptr(stream),
            )
        },
        "nano_sparse_topk_prefilter_f32",
    )
}

/// Four-head lightning indexer scores for up to eight query tokens.  `q` is
/// [queries, 4, 128], `weights` is [queries, 4], and the result is
/// [queries, score_stride].  The indexer key chunks are read through
/// `idx_table`.
pub fn nano_sparse_indexer_scores_f32(
    q: &DeviceBuf<f32>,
    weights: &DeviceBuf<f32>,
    idx_table: &DeviceBuf<u64>,
    scores: &mut DeviceBuf<f32>,
    queries: usize,
    score_stride: usize,
    n_total: usize,
    chunk_size: usize,
    format: KvFormat,
    weight_scale: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    const HEADS: usize = 4;
    const DIM: usize = 128;
    if queries == 0
        || queries > 16
        || n_total == 0
        || score_stride < n_total
        || chunk_size == 0
        || q.len() < queries * HEADS * DIM
        || weights.len() < queries * HEADS
        || scores.len() < queries * score_stride
    {
        return Err(format!(
            "nano_sparse_indexer_scores_f32 buffer size mismatch (queries={queries}, n={n_total})"
        ));
    }
    let last_chunk = (n_total - 1) / chunk_size;
    if idx_table.len() <= last_chunk {
        return Err("nano_sparse_indexer_scores_f32 indexer table too short".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_indexer_scores_f32(
                q.as_ptr(),
                weights.as_ptr(),
                idx_table.as_ptr(),
                scores.as_mut_ptr(),
                i32::try_from(queries).map_err(|_| "queries overflow")?,
                i32::try_from(score_stride).map_err(|_| "score_stride overflow")?,
                i32::try_from(n_total).map_err(|_| "n_total overflow")?,
                i32::try_from(chunk_size).map_err(|_| "chunk_size overflow")?,
                (format == KvFormat::Fp8) as i32,
                weight_scale,
                stream_ptr(stream),
            )
        },
        "nano_sparse_indexer_scores_f32",
    )
}

/// Indexer scores of one query over candidate cells: `list[..m]`, then
/// `first_new`, `first_new + 1`, ... up to `n_cand` candidates.  A candidate
/// gets the same score as [`nano_sparse_indexer_scores_f32`] gives its cell.
/// The listed cells must be below `n_total`.
#[allow(clippy::too_many_arguments)]
pub fn nano_sparse_indexer_scores_list_f32(
    q: &DeviceBuf<f32>,
    weights: &DeviceBuf<f32>,
    idx_table: &DeviceBuf<u64>,
    list: &DeviceBuf<u32>,
    m: usize,
    first_new: usize,
    n_cand: usize,
    n_total: usize,
    scores: &mut DeviceBuf<f32>,
    chunk_size: usize,
    format: KvFormat,
    weight_scale: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    const HEADS: usize = 4;
    const DIM: usize = 128;
    if n_cand == 0
        || m > n_cand
        || m > list.len()
        || first_new + (n_cand - m) > n_total
        || chunk_size == 0
        || q.len() < HEADS * DIM
        || weights.len() < HEADS
        || scores.len() < n_cand
        || idx_table.len() <= (n_total - 1) / chunk_size
    {
        return Err(format!(
            "nano_sparse_indexer_scores_list_f32 size mismatch (m={m}, first_new={first_new}, n_cand={n_cand}, n={n_total})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_indexer_scores_list_f32(
                q.as_ptr(),
                weights.as_ptr(),
                idx_table.as_ptr(),
                list.as_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(first_new).map_err(|_| "first_new overflow")?,
                i32::try_from(n_cand).map_err(|_| "n_cand overflow")?,
                scores.as_mut_ptr(),
                i32::try_from(chunk_size).map_err(|_| "chunk_size overflow")?,
                (format == KvFormat::Fp8) as i32,
                weight_scale,
                stream_ptr(stream),
            )
        },
        "nano_sparse_indexer_scores_list_f32",
    )
}

/// Replace the first `k` candidate positions in `selected` by their cells
/// (the candidate order of [`nano_sparse_indexer_scores_list_f32`]).
pub fn nano_sparse_candidates_to_cells_u32(
    selected: &mut DeviceBuf<u32>,
    list: &DeviceBuf<u32>,
    m: usize,
    first_new: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if k == 0 || selected.len() < k || m > list.len() {
        return Err("nano_sparse_candidates_to_cells_u32 size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_candidates_to_cells_u32(
                selected.as_mut_ptr(),
                list.as_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(first_new).map_err(|_| "first_new overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_sparse_candidates_to_cells_u32",
    )
}

/// Add to `count[0]` the number of cells in `a[..k]` that are also in
/// `b[..k]`.  Both lists must be ascending.
pub fn nano_sparse_count_common_u32(
    a: &DeviceBuf<u32>,
    b: &DeviceBuf<u32>,
    k: usize,
    count: &mut DeviceBuf<u32>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if k == 0 || a.len() < k || b.len() < k || count.len() == 0 {
        return Err("nano_sparse_count_common_u32 size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_count_common_u32(
                a.as_ptr(),
                b.as_ptr(),
                i32::try_from(k).map_err(|_| "k overflow")?,
                count.as_mut_ptr(),
                stream_ptr(stream),
            )
        },
        "nano_sparse_count_common_u32",
    )
}

/// Fill dense query rows with `0..n_allowed-1`.  Rows for queries with
/// `n_allowed > k` are left for the top-k kernel.
pub fn nano_sparse_fill_dense_indices_u32(
    n_allowed: Option<&DeviceBuf<i32>>,
    fixed_n: usize,
    out: &mut DeviceBuf<u32>,
    queries: usize,
    stride: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if queries == 0
        || k == 0
        || stride < k
        || out.len() < queries * stride
    {
        return Err(format!(
            "nano_sparse_fill_dense_indices_u32 buffer size mismatch (queries={queries})"
        ));
    }
    if let Some(allowed) = n_allowed {
        if allowed.len() < queries {
            return Err("nano_sparse_fill_dense_indices_u32 n_allowed is too short".into());
        }
    } else if fixed_n == 0 {
        return Err("nano_sparse_fill_dense_indices_u32 fixed_n must be positive".into());
    }
    let allowed_ptr = match n_allowed {
        Some(buf) => buf.as_ptr(),
        None => ptr::null(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_fill_dense_indices_u32(
                allowed_ptr,
                i32::try_from(fixed_n).map_err(|_| "fixed_n overflow")?,
                out.as_mut_ptr(),
                i32::try_from(queries).map_err(|_| "queries overflow")?,
                i32::try_from(stride).map_err(|_| "stride overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_sparse_fill_dense_indices_u32",
    )
}

/// Attention over selected cache cells for one query per row and 16 query
/// heads.  `indices` is [queries, index_stride] and is read up to
/// `n_selected`; None stands for the cells `0..n`, which needs no index list.
/// `n_selected` may be NULL to use `fixed_n_selected`.
pub fn nano_sparse_attention_f32<'a>(
    q: &DeviceBuf<f32>,
    indices: impl Into<Option<&'a DeviceBuf<u32>>>,
    n_selected: Option<&DeviceBuf<i32>>,
    fixed_n_selected: usize,
    k_table: &DeviceBuf<u64>,
    v_table: &DeviceBuf<u64>,
    out: &mut DeviceBuf<f32>,
    queries: usize,
    n_head: usize,
    index_stride: usize,
    chunk_size: usize,
    format: KvFormat,
    scale: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    const DIM: usize = 256;
    const TOP_K: usize = 2048;
    let indices = indices.into();
    if queries == 0
        || n_head == 0
        || index_stride < TOP_K
        || chunk_size == 0
        || q.len() < queries * n_head * DIM
        || out.len() < queries * n_head * DIM
        || indices.is_some_and(|ids| ids.len() < queries * index_stride)
        || k_table.len() == 0
        || v_table.len() == 0
    {
        return Err(format!(
            "nano_sparse_attention_f32 buffer size mismatch (queries={queries}, heads={n_head})"
        ));
    }
    if let Some(ns) = n_selected {
        if ns.len() < queries {
            return Err("nano_sparse_attention_f32 n_selected is too short".into());
        }
    } else if fixed_n_selected == 0 || fixed_n_selected > TOP_K {
        return Err(format!(
            "nano_sparse_attention_f32 fixed_n_selected {fixed_n_selected} must be in [1, {TOP_K}]"
        ));
    }
    let n_selected_ptr = match n_selected {
        Some(buf) => buf.as_ptr(),
        None => ptr::null(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_attention_f32(
                q.as_ptr(),
                indices.map_or(ptr::null(), |ids| ids.as_ptr()),
                n_selected_ptr,
                i32::try_from(fixed_n_selected)
                    .map_err(|_| "fixed_n_selected overflow")?,
                k_table.as_ptr(),
                v_table.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(queries).map_err(|_| "queries overflow")?,
                i32::try_from(n_head).map_err(|_| "n_head overflow")?,
                i32::try_from(index_stride).map_err(|_| "index_stride overflow")?,
                i32::try_from(chunk_size).map_err(|_| "chunk_size overflow")?,
                (format == KvFormat::Fp8) as i32,
                scale,
                stream_ptr(stream),
            )
        },
        "nano_sparse_attention_f32",
    )
}

/// Read-only WMMA attention for prompt chunks.  The model's sparse layers have
/// 16 query heads sharing one 256-wide KV head; one block owns one query.
pub fn nano_sparse_prompt_attention_f32(
    q: &DeviceBuf<f32>,
    indices: &DeviceBuf<u32>,
    n_selected: &DeviceBuf<i32>,
    k_table: &DeviceBuf<u64>,
    v_table: &DeviceBuf<u64>,
    out: &mut DeviceBuf<f32>,
    queries: usize,
    n_head: usize,
    index_stride: usize,
    chunk_size: usize,
    format: KvFormat,
    scale: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    const DIM: usize = 256;
    const TOP_K: usize = 2048;
    if queries == 0
        || n_head != 16
        || index_stride < TOP_K
        || chunk_size == 0
        || q.len() < queries * n_head * DIM
        || out.len() < queries * n_head * DIM
        || indices.len() < queries * index_stride
        || n_selected.len() < queries
        || k_table.len() == 0
        || v_table.len() == 0
    {
        return Err(format!(
            "nano_sparse_prompt_attention_f32 buffer size mismatch (queries={queries}, heads={n_head})"
        ));
    }
    if !wmma_gfx12_supported() {
        return Err("nano_sparse_prompt_attention_f32 requires gfx1200/gfx1201".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_prompt_attention_f32(
                q.as_ptr(),
                indices.as_ptr(),
                n_selected.as_ptr(),
                k_table.as_ptr(),
                v_table.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(queries).map_err(|_| "queries overflow")?,
                i32::try_from(n_head).map_err(|_| "n_head overflow")?,
                i32::try_from(index_stride).map_err(|_| "index_stride overflow")?,
                i32::try_from(chunk_size).map_err(|_| "chunk_size overflow")?,
                (format == KvFormat::Fp8) as i32,
                scale,
                stream_ptr(stream),
            )
        },
        "nano_sparse_prompt_attention_f32",
    )
}

/// Read-only WMMA indexer scores for a prompt micro-chunk (at most 16 queries).
pub fn nano_sparse_indexer_scores_prompt_wmma_f32(
    iq: &DeviceBuf<f32>,
    iw: &DeviceBuf<f32>,
    idx_table: &DeviceBuf<u64>,
    scores: &mut DeviceBuf<f32>,
    queries: usize,
    score_stride: usize,
    n_total: usize,
    chunk_size: usize,
    format: KvFormat,
    indexer_scale: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    const HEADS: usize = 4;
    const DIM: usize = 128;
    if queries == 0
        || queries > 16
        || score_stride < n_total
        || n_total == 0
        || chunk_size == 0
        || iq.len() < queries * HEADS * DIM
        || iw.len() < queries * HEADS
        || scores.len() < queries * score_stride
        || idx_table.len() <= (n_total - 1) / chunk_size
    {
        return Err(format!(
            "nano_sparse_indexer_scores_prompt_wmma_f32 size mismatch (queries={queries}, n={n_total})"
        ));
    }
    if !wmma_gfx12_supported() {
        return Err("nano_sparse_indexer_scores_prompt_wmma_f32 requires gfx1200/gfx1201".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_indexer_scores_prompt_wmma_f32(
                iq.as_ptr(),
                iw.as_ptr(),
                idx_table.as_ptr(),
                scores.as_mut_ptr(),
                i32::try_from(queries).map_err(|_| "queries overflow")?,
                i32::try_from(score_stride).map_err(|_| "score_stride overflow")?,
                i32::try_from(n_total).map_err(|_| "n_total overflow")?,
                i32::try_from(chunk_size).map_err(|_| "chunk_size overflow")?,
                (format == KvFormat::Fp8) as i32,
                indexer_scale,
                stream_ptr(stream),
            )
        },
        "nano_sparse_indexer_scores_prompt_wmma_f32",
    )
}

/// One Q8_K activation block: 256 signed int8 values and one f32 scale.
pub const NANO_MOE_Q8K_BLOCK_ELEMS: usize = 256;
/// Byte size of the Q8_K block layout used by the expert kernels.
pub const NANO_MOE_Q8K_BLOCK_BYTES: usize = 260;

/// Fused routed activation: relu-square then Q8_K quantization.  The output is
/// bitwise identical to `nano_relu_sqr_f32` followed by
/// `nano_moe_quantize_q8k_f32`.
pub fn nano_moe_relu_sqr_q8k_f32(
    x: &DeviceBuf<f32>,
    out: &mut DeviceBuf<u8>,
    n_blocks: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_blocks == 0
        || x.len() < n_blocks * NANO_MOE_Q8K_BLOCK_ELEMS
        || out.len() < n_blocks * NANO_MOE_Q8K_BLOCK_BYTES
    {
        return Err(format!(
            "nano_moe_relu_sqr_q8k_f32 buffer size mismatch (n_blocks={n_blocks})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_act_f32(
                ptr::null(),
                ptr::null_mut(),
                0,
                x.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(n_blocks).map_err(|_| "n_blocks overflow")?,
                1,
                stream_ptr(stream),
            )
        },
        "nano_moe_relu_sqr_q8k_f32",
    )
}

/// Quantize `n_blocks` rows of 256 F32 values into Q8_K blocks.
pub fn nano_moe_quantize_q8k_f32(
    x: &DeviceBuf<f32>,
    out: &mut DeviceBuf<u8>,
    n_blocks: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_blocks == 0
        || x.len() < n_blocks * NANO_MOE_Q8K_BLOCK_ELEMS
        || out.len() < n_blocks * NANO_MOE_Q8K_BLOCK_BYTES
    {
        return Err(format!(
            "nano_moe_quantize_q8k_f32 buffer size mismatch (n_blocks={n_blocks})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_act_f32(
                ptr::null(),
                ptr::null_mut(),
                0,
                x.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(n_blocks).map_err(|_| "n_blocks overflow")?,
                0,
                stream_ptr(stream),
            )
        },
        "nano_moe_quantize_q8k_f32",
    )
}

/// Routed-expert dot products.  `table` is the per-layer expert-id to slot
/// address table.  `down_offset` is 0 for the up matrix and the aligned
/// up-matrix byte offset for the down matrix.
#[allow(clippy::too_many_arguments)]
pub fn nano_moe_expert_dot_f32(
    q8_blocks: &DeviceBuf<u8>,
    table: &DeviceBuf<u64>,
    ids: &DeviceBuf<u32>,
    out: &mut DeviceBuf<f32>,
    used: usize,
    rows: usize,
    n_blocks: usize,
    weight_type: u32,
    block_bytes: usize,
    down_offset: usize,
    q8_choice_stride_blocks: usize,
    n_expert: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let q8_rows = if q8_choice_stride_blocks == 0 {
        n_blocks
    } else {
        used.checked_mul(q8_choice_stride_blocks)
            .ok_or("nano_moe_expert_dot_f32 q8 stride overflow")?
    };
    let q8_needed = q8_rows
        .checked_mul(NANO_MOE_Q8K_BLOCK_BYTES)
        .ok_or("nano_moe_expert_dot_f32 q8 size overflow")?;
    let out_needed = used
        .checked_mul(rows)
        .ok_or("nano_moe_expert_dot_f32 output size overflow")?;
    if used == 0
        || used > n_expert.min(64)
        || rows == 0
        || n_blocks == 0
        || block_bytes == 0
        || q8_choice_stride_blocks > n_blocks
        || table.len() < n_expert
        || ids.len() < used
        || q8_blocks.len() < q8_needed
        || out.len() < out_needed
    {
        return Err(format!(
            "nano_moe_expert_dot_f32 size mismatch (used={used}, rows={rows}, blocks={n_blocks})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_expert_f32(
                q8_blocks.as_ptr(),
                table.as_ptr(),
                ids.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(used).map_err(|_| "used overflow")?,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(n_blocks).map_err(|_| "n_blocks overflow")?,
                i32::try_from(weight_type).map_err(|_| "weight_type overflow")?,
                i32::try_from(down_offset).map_err(|_| "down_offset overflow")?,
                i32::try_from(q8_choice_stride_blocks)
                    .map_err(|_| "q8_choice_stride_blocks overflow")?,
                u64::MAX >> (64 - used),
                stream_ptr(stream),
            )
        },
        "nano_moe_expert_dot_f32",
    )
}

/// Masked variant of [`nano_moe_expert_dot_f32`].  Only choices whose bit is
/// set in `choice_mask` are computed, and their outputs are packed in
/// increasing choice order.
#[allow(clippy::too_many_arguments)]
pub fn nano_moe_expert_dot_masked_f32(
    q8_blocks: &DeviceBuf<u8>,
    table: &DeviceBuf<u64>,
    ids: &DeviceBuf<u32>,
    out: &mut DeviceBuf<f32>,
    used: usize,
    rows: usize,
    n_blocks: usize,
    weight_type: u32,
    block_bytes: usize,
    down_offset: usize,
    q8_choice_stride_blocks: usize,
    choice_mask: u64,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if used == 0 || used > 64 || choice_mask == 0 {
        return Err(format!(
            "nano_moe_expert_dot_masked_f32 invalid choices (used={used}, mask={choice_mask:#x})"
        ));
    }
    let all_bits = if used == 64 {
        u64::MAX
    } else {
        (1u64 << used) - 1
    };
    if choice_mask & !all_bits != 0 {
        return Err("nano_moe_expert_dot_masked_f32 mask exceeds used".into());
    }
    let gpu_choices = choice_mask.count_ones() as usize;
    let q8_rows = if q8_choice_stride_blocks == 0 {
        n_blocks
    } else {
        gpu_choices
            .checked_mul(q8_choice_stride_blocks)
            .ok_or("nano_moe_expert_dot_masked_f32 q8 stride overflow")?
    };
    let q8_needed = q8_rows
        .checked_mul(NANO_MOE_Q8K_BLOCK_BYTES)
        .ok_or("nano_moe_expert_dot_masked_f32 q8 size overflow")?;
    let out_needed = gpu_choices
        .checked_mul(rows)
        .ok_or("nano_moe_expert_dot_masked_f32 output size overflow")?;
    if rows == 0
        || n_blocks == 0
        || block_bytes == 0
        || q8_choice_stride_blocks > n_blocks
        || table.len() < ids.len()
        || ids.len() < used
        || q8_blocks.len() < q8_needed
        || out.len() < out_needed
    {
        return Err(format!(
            "nano_moe_expert_dot_masked_f32 size mismatch (used={used}, rows={rows}, blocks={n_blocks})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_expert_f32(
                q8_blocks.as_ptr(),
                table.as_ptr(),
                ids.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(used).map_err(|_| "used overflow")?,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(n_blocks).map_err(|_| "n_blocks overflow")?,
                i32::try_from(weight_type).map_err(|_| "weight_type overflow")?,
                i32::try_from(down_offset).map_err(|_| "down_offset overflow")?,
                i32::try_from(q8_choice_stride_blocks)
                    .map_err(|_| "q8_choice_stride_blocks overflow")?,
                choice_mask,
                stream_ptr(stream),
            )
        },
        "nano_moe_expert_dot_masked_f32",
    )
}

/// F32 router matvec and deterministic top-k.  `logits` and `probs` are
/// optional diagnostics; only `topk_probs` and `topk_ids` are required.
#[allow(clippy::too_many_arguments)]
pub fn nano_moe_router_f32(
    x: &DeviceBuf<f32>,
    gate: &DeviceBuf<f32>,
    bias: &DeviceBuf<f32>,
    topk_probs: &mut DeviceBuf<f32>,
    topk_ids: &mut DeviceBuf<u32>,
    logits: Option<&mut DeviceBuf<f32>>,
    probs: Option<&mut DeviceBuf<f32>>,
    n_embd: usize,
    n_expert: usize,
    used: usize,
    bias_on_logits: bool,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_embd == 0
        || n_expert == 0
        || n_expert > 512
        || used == 0
        || used > n_expert
        || x.len() < n_embd
        || gate.len() < n_embd * n_expert
        || bias.len() < n_expert
        || topk_probs.len() < used
        || topk_ids.len() < used
        || logits.as_ref().is_some_and(|v| v.len() < n_expert)
        || probs.as_ref().is_some_and(|v| v.len() < n_expert)
    {
        return Err(format!(
            "nano_moe_router_f32 size mismatch (n_embd={n_embd}, n_expert={n_expert}, used={used})"
        ));
    }
    let logits_ptr = match logits {
        Some(b) => b.as_mut_ptr(),
        None => ptr::null_mut(),
    };
    let probs_ptr = match probs {
        Some(b) => b.as_mut_ptr(),
        None => ptr::null_mut(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_router_f32(
                x.as_ptr(),
                gate.as_ptr(),
                bias.as_ptr(),
                topk_probs.as_mut_ptr(),
                topk_ids.as_mut_ptr(),
                logits_ptr,
                probs_ptr,
                i32::try_from(n_embd).map_err(|_| "n_embd overflow")?,
                i32::try_from(n_expert).map_err(|_| "n_expert overflow")?,
                i32::try_from(used).map_err(|_| "used overflow")?,
                bias_on_logits as i32,
                stream_ptr(stream),
            )
        },
        "nano_moe_router_f32",
    )
}

/// Grouped, warp-coalesced, bitwise-exact Q8_K expert dot kernel for verify
/// batches (1..=8 tokens sharing unique experts).
#[allow(clippy::too_many_arguments)]
pub fn nano_moe_expert_dot_grouped_f32(
    q8_blocks: &DeviceBuf<u8>,
    table: &DeviceBuf<u64>,
    group_expert_ids: &DeviceBuf<u32>,
    group_offsets: &DeviceBuf<u32>,
    group_counts: &DeviceBuf<u32>,
    item_q8_row: &DeviceBuf<u32>,
    item_out_slot: &DeviceBuf<u32>,
    out: &mut DeviceBuf<f32>,
    n_groups: usize,
    total_items: usize,
    rows: usize,
    n_blocks: usize,
    weight_type: u32,
    block_bytes: usize,
    down_offset: usize,
    n_expert: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_groups == 0
        || total_items == 0
        || rows == 0
        || n_blocks == 0
        || block_bytes == 0
        || table.len() < n_expert
        || group_expert_ids.len() < n_groups
        || group_offsets.len() < n_groups
        || group_counts.len() < n_groups
        || item_q8_row.len() < total_items
        || item_out_slot.len() < total_items
        || out.len() < total_items * rows
        || q8_blocks.len() < n_blocks * NANO_MOE_Q8K_BLOCK_BYTES
    {
        return Err(format!(
            "nano_moe_expert_dot_grouped_f32 size mismatch (groups={n_groups}, items={total_items}, rows={rows}, blocks={n_blocks})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_expert_grouped_f32(
                q8_blocks.as_ptr(),
                table.as_ptr(),
                group_expert_ids.as_ptr(),
                group_offsets.as_ptr(),
                group_counts.as_ptr(),
                item_q8_row.as_ptr(),
                item_out_slot.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(n_groups).map_err(|_| "n_groups overflow")?,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(n_blocks).map_err(|_| "n_blocks overflow")?,
                i32::try_from(weight_type).map_err(|_| "weight_type overflow")?,
                i32::try_from(block_bytes).map_err(|_| "block_bytes overflow")?,
                i32::try_from(down_offset).map_err(|_| "down_offset overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_moe_expert_dot_grouped_f32",
    )
}

/// Packed-metadata variant of [`nano_moe_expert_dot_grouped_f32`] that reads
/// `group_expert_ids`, `group_offsets`, `group_counts`, `item_token`, and
/// `item_out_slot` from contiguous `slot_stride`-spaced slices of a single
/// `meta_dev` device buffer so the caller uploads all 5 arrays in one DMA.
#[allow(clippy::too_many_arguments)]
pub fn nano_moe_expert_dot_grouped_packed_f32(
    q8_blocks: &DeviceBuf<u8>,
    table: &DeviceBuf<u64>,
    meta_dev: &DeviceBuf<u32>,
    seq_idx_dev: &DeviceBuf<u32>,
    base_slot: usize,
    slot_stride: usize,
    use_seq_gids: bool,
    is_down: bool,
    out: &mut DeviceBuf<f32>,
    n_groups: usize,
    total_items: usize,
    rows: usize,
    n_blocks: usize,
    weight_type: u32,
    block_bytes: usize,
    down_offset: usize,
    n_expert: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_groups == 0
        || total_items == 0
        || rows == 0
        || n_blocks == 0
        || block_bytes == 0
        || table.len() < n_expert
        || meta_dev.len() < (base_slot + 5) * slot_stride
        || seq_idx_dev.len() < total_items.max(n_groups)
        || n_groups > slot_stride
        || total_items > slot_stride
        || out.len() < total_items * rows
        || q8_blocks.len() < n_blocks * NANO_MOE_Q8K_BLOCK_BYTES
    {
        return Err(format!(
            "nano_moe_expert_dot_grouped_packed_f32 size mismatch (groups={n_groups}, items={total_items}, rows={rows}, blocks={n_blocks})"
        ));
    }
    let meta_base = meta_dev.as_ptr();
    let gids_ptr = if use_seq_gids {
        seq_idx_dev.as_ptr()
    } else {
        unsafe { meta_base.add(base_slot * slot_stride) }
    };
    let offs_ptr = unsafe { meta_base.add((base_slot + 1) * slot_stride) };
    let counts_ptr = unsafe { meta_base.add((base_slot + 2) * slot_stride) };
    let (q8_row_ptr, out_slot_ptr) = if is_down {
        (
            seq_idx_dev.as_ptr(),
            unsafe { meta_base.add((base_slot + 4) * slot_stride) },
        )
    } else {
        (
            unsafe { meta_base.add((base_slot + 3) * slot_stride) },
            seq_idx_dev.as_ptr(),
        )
    };
    check_hip(
        unsafe {
            ffi::my_hip_nano_expert_grouped_f32(
                q8_blocks.as_ptr(),
                table.as_ptr(),
                gids_ptr,
                offs_ptr,
                counts_ptr,
                q8_row_ptr,
                out_slot_ptr,
                out.as_mut_ptr(),
                i32::try_from(n_groups).map_err(|_| "n_groups overflow")?,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(n_blocks).map_err(|_| "n_blocks overflow")?,
                i32::try_from(weight_type).map_err(|_| "weight_type overflow")?,
                i32::try_from(block_bytes).map_err(|_| "block_bytes overflow")?,
                i32::try_from(down_offset).map_err(|_| "down_offset overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_moe_expert_dot_grouped_f32",
    )
}

/// Batched top-k expert combine across `tokens` rows in exact choice order.
#[allow(clippy::too_many_arguments)]
pub fn nano_moe_combine_batch_f32(
    down: &DeviceBuf<f32>,
    weights: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    tokens: usize,
    used: usize,
    d: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if tokens == 0
        || used == 0
        || d == 0
        || weights.len() < tokens * used
        || down.len() < tokens * used * d
        || out.len() < tokens * d
    {
        return Err(format!(
            "nano_moe_combine_batch_f32 size mismatch (tokens={tokens}, used={used}, d={d})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_combine_batch_f32(
                down.as_ptr(),
                weights.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(tokens).map_err(|_| "tokens overflow")?,
                i32::try_from(used).map_err(|_| "used overflow")?,
                i32::try_from(d).map_err(|_| "d overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_moe_combine_batch_f32",
    )
}

/// Combine top-k expert down outputs in top-k order.
pub fn nano_moe_combine_f32(
    down: &DeviceBuf<f32>,
    weights: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    used: usize,
    d: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if used == 0
        || d == 0
        || weights.len() < used
        || down.len() < used * d
        || out.len() < d
    {
        return Err(format!(
            "nano_moe_combine_f32 size mismatch (used={used}, d={d})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_combine_f32(
                down.as_ptr(),
                weights.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(used).map_err(|_| "used overflow")?,
                i32::try_from(d).map_err(|_| "d overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_moe_combine_f32",
    )
}

pub fn nano_moe_gather_rows_f32(
    src: &DeviceBuf<f32>,
    indices: &DeviceBuf<u32>,
    dst: &mut DeviceBuf<f32>,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if rows == 0 || cols == 0 || indices.len() < rows
        || src.len() < cols || dst.len() < rows * cols
    {
        return Err("nano_moe_gather_rows_f32 size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_gather_rows_f32(
                src.as_ptr(),
                indices.as_ptr(),
                dst.as_mut_ptr(),
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(cols).map_err(|_| "cols overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_moe_gather_rows_f32",
    )
}

pub fn nano_moe_scatter_add_scaled_rows_f32(
    src: &DeviceBuf<f32>,
    indices: &DeviceBuf<u32>,
    weights: &DeviceBuf<f32>,
    dst: &mut DeviceBuf<f32>,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if rows == 0 || cols == 0 || indices.len() < rows || weights.len() < rows
        || src.len() < rows * cols || dst.len() < cols
    {
        return Err("nano_moe_scatter_add_scaled_rows_f32 size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_scatter_add_scaled_rows_f32(
                src.as_ptr(),
                indices.as_ptr(),
                weights.as_ptr(),
                dst.as_mut_ptr(),
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(cols).map_err(|_| "cols overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_moe_scatter_add_scaled_rows_f32",
    )
}

pub fn nano_moe_zero_f32(
    out: &mut DeviceBuf<f32>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n == 0 || out.len() < n {
        return Err("nano_moe_zero_f32 size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_zero_f32(
                out.as_mut_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_moe_zero_f32",
    )
}

/// MXFP4 expert matrix-vector multiply for the MTP draft block.  `table`
/// holds one device pointer per resident expert; `ids` selects `used` rows.
#[allow(clippy::too_many_arguments)]
pub fn nano_mtp_mxfp4_expert_dot_f32(
    x: &DeviceBuf<f32>,
    table: &DeviceBuf<u64>,
    ids: &DeviceBuf<u32>,
    out: &mut DeviceBuf<f32>,
    used: usize,
    rows: usize,
    n_blocks: usize,
    relu_sqr: bool,
    x_expert_stride: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if used == 0
        || rows == 0
        || n_blocks == 0
        || x.len()
            < n_blocks
                .saturating_mul(32)
                .saturating_add(used.saturating_sub(1).saturating_mul(x_expert_stride))
        || table.len() < used
        || ids.len() < used
        || out.len() < used * rows
    {
        return Err(format!(
            "nano_mtp_mxfp4_expert_dot_f32 size mismatch (used={used}, rows={rows}, blocks={n_blocks})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_mtp_mxfp4_expert_dot_f32(
                x.as_ptr(),
                table.as_ptr(),
                ids.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(used).map_err(|_| "used overflow")?,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(n_blocks).map_err(|_| "n_blocks overflow")?,
                relu_sqr as i32,
                i32::try_from(x_expert_stride).map_err(|_| "x_expert_stride overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_mtp_mxfp4_expert_dot_f32",
    )
}

/// Compute normalized/scaled MoE combine weights on GPU directly from router
/// `probs[used]`.
pub fn nano_mtp_combine_weights_f32(
    probs: &DeviceBuf<f32>,
    weights: &mut DeviceBuf<f32>,
    used: usize,
    do_norm: bool,
    scale: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if used == 0 || probs.len() < used || weights.len() < used {
        return Err("nano_mtp_combine_weights_f32 size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_mtp_combine_weights_f32(
                probs.as_ptr(),
                weights.as_mut_ptr(),
                i32::try_from(used).map_err(|_| "used overflow")?,
                do_norm as i32,
                scale,
                stream_ptr(stream),
            )
        },
        "nano_mtp_combine_weights_f32",
    )
}

/// Single-block GPU argmax + top-2 logit margin (`best1 - best2`).
pub fn nano_mtp_argmax_top2_f32(
    logits: &DeviceBuf<f32>,
    out_id: &mut DeviceBuf<i32>,
    out_margin: &mut DeviceBuf<f32>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if logits.len() == 0 || out_id.len() < 1 || out_margin.len() < 1 {
        return Err("nano_mtp_argmax_top2_f32 invalid buffer lengths".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_mtp_argmax_top2_f32(
                logits.as_ptr(),
                i32::try_from(logits.len()).map_err(|_| "logits len overflow")?,
                out_id.as_mut_ptr(),
                out_margin.as_mut_ptr(),
                stream_ptr(stream),
            )
        },
        "nano_mtp_argmax_top2_f32",
    )
}

/// Dequantize a raw row-major quantized matrix from a device pointer into
/// per-256-block int8 + float32 scales.  Used for expert WMMA.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_ptr_i8_blk256(
    src: *const u8,
    dst_i8: &mut DeviceBuf<i8>,
    dst_scales: &mut DeviceBuf<f32>,
    ggml_type: u32,
    n_elems: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if src.is_null() || n_elems == 0 || n_elems % 256 != 0 {
        return Err("dequantize_ptr_i8_blk256 invalid arguments".into());
    }
    if dst_i8.len() < n_elems || dst_scales.len() < n_elems / 256 {
        return Err("dequantize_ptr_i8_blk256 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_dequantize_row_i8_blk256(
                src,
                dst_i8.as_mut_ptr(),
                dst_scales.as_mut_ptr(),
                ggml_type as i32,
                i64::try_from(n_elems).map_err(|_| "n_elems overflow")?,
                stream_ptr(stream),
            )
        },
        "dequantize_ptr_i8_blk256",
    )
}

/// Expert WMMA over an owned int8 weight scratch buffer.
#[allow(clippy::too_many_arguments)]
pub fn matmul_wmma_i8_blk256_f32_i8(
    x_i8: &DeviceBuf<i8>,
    x_scales: &DeviceBuf<f32>,
    w_i8: &DeviceBuf<i8>,
    w_scales: &DeviceBuf<f32>,
    y: &mut DeviceBuf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || n == 0 || k == 0 || k % 256 != 0 {
        return Err("matmul_wmma_i8_blk256_f32_i8 invalid dims".into());
    }
    let n_blk = k / 256;
    if x_i8.len() < m * k || x_scales.len() < m * n_blk
        || w_i8.len() < n * k || w_scales.len() < n * n_blk
        || y.len() < m * n
    {
        return Err("matmul_wmma_i8_blk256_f32_i8 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_matmul_wmma_i8_blk256_f32(
                x_i8.as_ptr(),
                x_scales.as_ptr(),
                w_i8.as_ptr(),
                w_scales.as_ptr(),
                y.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_wmma_i8_blk256_f32_i8",
    )
}

/// Publish a completed overlap ring-buffer slot with a system-scope release
/// store.  `flag` is a device pointer to mapped pinned host memory.
pub fn nano_moe_flag_release(
    flag: *mut i32,
    value: i32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe { ffi::my_hip_nano_moe_flag_release(flag, value, stream_ptr(stream)) },
        "nano_moe_flag_release",
    )
}

/// List, per row of `logits`, up to `cap` tokens at most `window` below the
/// row's best token.  Rows of `out` hold `2 * (cap + 1)` words.
#[allow(clippy::too_many_arguments)]
pub fn shortlist_f32(
    logits: &DeviceBuf<f32>,
    best: &DeviceBuf<i32>,
    out: &mut DeviceBuf<u32>,
    m: usize,
    n_vocab: usize,
    cap: usize,
    window: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if logits.len() < m * n_vocab || best.len() < m || out.len() < m * 2 * (cap + 1) {
        return Err("shortlist_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_shortlist_f32(
                logits.as_ptr(),
                best.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_vocab).map_err(|_| "n_vocab overflow")?,
                i32::try_from(cap).map_err(|_| "cap overflow")?,
                window,
                stream_ptr(stream),
            )
        },
        "shortlist_f32",
    )
}

/// Batch argmax over [m, n_vocab] F32 logits -> [m] int32 token IDs.
pub fn argmax_batch_f32(
    logits: &DeviceBuf<f32>,
    out_ids: &mut DeviceBuf<i32>,
    m: usize,
    n_vocab: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if logits.len() < m * n_vocab || out_ids.len() < m {
        return Err("argmax_batch_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_argmax_batch_f32(
                logits.as_ptr(),
                out_ids.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_vocab).map_err(|_| "n_vocab overflow")?,
                stream_ptr(stream),
            )
        },
        "argmax_batch_f32",
    )
}

/// Per-row Top-16 over [m, n_vocab] logits with logit_scale + softcap applied to winners.
#[allow(clippy::too_many_arguments)]
pub fn topk16_logits_f32(
    logits: &DeviceBuf<f32>,
    out_ids: &mut DeviceBuf<i32>,
    out_scores: &mut DeviceBuf<f32>,
    m: usize,
    n_vocab: usize,
    scale: f32,
    softcap: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if logits.len() < m * n_vocab || out_ids.len() < m * 16 || out_scores.len() < m * 16 {
        return Err("topk16_logits_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_topk16_logits_f32(
                logits.as_ptr(),
                out_ids.as_mut_ptr(),
                out_scores.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_vocab).map_err(|_| "n_vocab overflow")?,
                scale,
                softcap,
                stream_ptr(stream),
            )
        },
        "topk16_logits_f32",
    )
}

/// Per-row Top-`top_k` (<= 32) over [m, n_vocab] logits with logit_scale +
/// softcap applied to winners.
#[allow(clippy::too_many_arguments)]
pub fn topk_logits_f32(
    logits: &DeviceBuf<f32>,
    out_ids: &mut DeviceBuf<i32>,
    out_scores: &mut DeviceBuf<f32>,
    m: usize,
    n_vocab: usize,
    top_k: usize,
    scale: f32,
    softcap: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if top_k == 0 || top_k > 32 {
        return Err(format!("topk_logits_f32 supports 1..=32 candidates, got {top_k}"));
    }
    if logits.len() < m * n_vocab
        || out_ids.len() < m * top_k
        || out_scores.len() < m * top_k
    {
        return Err("topk_logits_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_topk_logits_f32(
                logits.as_ptr(),
                out_ids.as_mut_ptr(),
                out_scores.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_vocab).map_err(|_| "n_vocab overflow")?,
                i32::try_from(top_k).map_err(|_| "top_k overflow")?,
                scale,
                softcap,
                stream_ptr(stream),
            )
        },
        "topk_logits_f32",
    )
}

/// Copy hidden state [m, dim] into tap buffer [m, n_taps * dim] at slice `tap_idx`.
pub fn copy_tap_f32(
    src: &DeviceBuf<f32>,
    taps: &mut DeviceBuf<f32>,
    m: usize,
    dim: usize,
    tap_idx: usize,
    n_taps: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if src.len() < m * dim || taps.len() < m * n_taps * dim {
        return Err("copy_tap_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_copy_tap_f32(
                src.as_ptr(),
                taps.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                i32::try_from(tap_idx).map_err(|_| "tap_idx overflow")?,
                i32::try_from(n_taps).map_err(|_| "n_taps overflow")?,
                stream_ptr(stream),
            )
        },
        "copy_tap_f32",
    )
}

/// DFlash-2 grouped conv (side = 0).
#[allow(clippy::too_many_arguments)]
pub fn dflash_conv_f32(
    x: &DeviceBuf<f32>,
    delta: &DeviceBuf<f32>,
    base: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    rows: usize,
    h: usize,
    side: usize,
    ck: usize,
    cg: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if ck == 0 || cg == 0 || h % cg != 0 {
        return Err(format!("dflash_conv_f32 bad conv shape: h={h} ck={ck} cg={cg}"));
    }
    let ng = h / cg;
    let delta_dim = 2 * ck * ng;
    if x.len() < rows * h
        || delta.len() < rows * delta_dim
        || base.len() < 2 * ck * h
        || out.len() < rows * h
    {
        return Err("dflash_conv_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_dflash_conv_f32(
                x.as_ptr(),
                delta.as_ptr(),
                base.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(h).map_err(|_| "h overflow")?,
                i32::try_from(side).map_err(|_| "side overflow")?,
                i32::try_from(ck).map_err(|_| "ck overflow")?,
                i32::try_from(cg).map_err(|_| "cg overflow")?,
                stream_ptr(stream),
            )
        },
        "dflash_conv_f32",
    )
}

/// DFlash-2 grouped conv (side = 1) + residual add + optional RMSNorm (rows >= norm_start).
#[allow(clippy::too_many_arguments)]
pub fn dflash_conv_add_rms_norm_f32(
    res_io: &mut DeviceBuf<f32>,
    branch: &DeviceBuf<f32>,
    delta: &DeviceBuf<f32>,
    base: &DeviceBuf<f32>,
    norm_w: &DeviceBuf<f32>,
    out_norm: &mut DeviceBuf<f32>,
    rows: usize,
    h: usize,
    side: usize,
    eps: f32,
    norm_start: usize,
    ck: usize,
    cg: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if ck == 0 || cg == 0 || h % cg != 0 {
        return Err(format!(
            "dflash_conv_add_rms_norm_f32 bad conv shape: h={h} ck={ck} cg={cg}"
        ));
    }
    let ng = h / cg;
    let delta_dim = 2 * ck * ng;
    if res_io.len() < rows * h
        || branch.len() < rows * h
        || delta.len() < rows * delta_dim
        || base.len() < 2 * ck * h
    {
        return Err("dflash_conv_add_rms_norm_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_dflash_conv_add_rms_norm_f32(
                res_io.as_mut_ptr(),
                branch.as_ptr(),
                delta.as_ptr(),
                base.as_ptr(),
                norm_w.as_ptr(),
                out_norm.as_mut_ptr(),
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(h).map_err(|_| "h overflow")?,
                i32::try_from(side).map_err(|_| "side overflow")?,
                eps,
                i32::try_from(norm_start).map_err(|_| "norm_start overflow")?,
                i32::try_from(ck).map_err(|_| "ck overflow")?,
                i32::try_from(cg).map_err(|_| "cg overflow")?,
                stream_ptr(stream),
            )
        },
        "dflash_conv_add_rms_norm_f32",
    )
}

/// Non-causal DFlash-2 GQA attention over [start_pos .. kv_len - 1] (head_dim == 128).
#[allow(clippy::too_many_arguments)]
pub fn attention_dflash_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    kv_len: usize,
    m: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_attention_dflash_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(kv_len).map_err(|_| "kv_len overflow")?,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(swa_window).map_err(|_| "swa_window overflow")?,
                stream_ptr(stream),
            )
        },
        "attention_dflash_f32",
    )
}

/// Logit scaling + softcap: `logits[i] = softcap * tanh((logits[i] * scale) / softcap)`.
pub fn logit_scale_softcap_f32(
    logits: &mut DeviceBuf<f32>,
    n: usize,
    scale: f32,
    softcap: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if logits.len() < n {
        return Err("logit_scale_softcap_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_logit_scale_softcap_f32(
                logits.as_mut_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                scale,
                softcap,
                stream_ptr(stream),
            )
        },
        "logit_scale_softcap_f32",
    )
}

/// Fused post-norm + residual add + optional next RMSNorm with separate epsilons.
#[allow(clippy::too_many_arguments)]
pub fn post_norm_add_rms_norm_eps_f32(
    x: &mut DeviceBuf<f32>,
    delta: &DeviceBuf<f32>,
    post_weight: &DeviceBuf<f32>,
    next_weight: Option<&DeviceBuf<f32>>,
    norm_out: Option<&mut DeviceBuf<f32>>,
    n_rows: usize,
    dim: usize,
    post_eps: f32,
    next_eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let (nw_ptr, out_ptr) = match (next_weight, norm_out) {
        (Some(nw), Some(out)) => (nw.as_ptr(), out.as_mut_ptr()),
        (None, None) => (std::ptr::null(), std::ptr::null_mut()),
        _ => return Err("post_norm_add_rms_norm_eps_f32 next mismatch".into()),
    };
    check_hip(
        unsafe {
            ffi::my_hip_post_norm_add_rms_norm_eps_f32(
                x.as_mut_ptr(),
                delta.as_ptr(),
                post_weight.as_ptr(),
                nw_ptr,
                out_ptr,
                i32::try_from(n_rows).map_err(|_| "n_rows overflow")?,
                i32::try_from(dim).map_err(|_| "dim overflow")?,
                post_eps,
                next_eps,
                stream_ptr(stream),
            )
        },
        "post_norm_add_rms_norm_eps_f32",
    )
}

/// Device-pos Interleaved (NORM) RoPE for HIP Graph capture.
#[allow(clippy::too_many_arguments)]
pub fn rope_norm_dev_f32(
    x: &mut DeviceBuf<f32>,
    freq_factors: Option<&DeviceBuf<f32>>,
    m: usize,
    n_heads: usize,
    head_dim: usize,
    n_dims: usize,
    d_pos: &DeviceBuf<i32>,
    freq_base: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let ff_ptr = freq_factors.map_or(std::ptr::null(), |b| b.as_ptr());
    check_hip(
        unsafe {
            ffi::my_hip_rope_norm_dev_f32(
                x.as_mut_ptr(),
                ff_ptr,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(n_dims).map_err(|_| "n_dims overflow")?,
                d_pos.as_ptr(),
                freq_base,
                stream_ptr(stream),
            )
        },
        "rope_norm_dev_f32",
    )
}

/// Device-pos KV cache write for HIP Graph capture.
pub fn kv_cache_write_dev_f32(
    k_in: &DeviceBuf<f32>,
    v_in: &DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    kv_dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_kv_cache_write_dev_f32(
                k_in.as_ptr(),
                v_in.as_ptr(),
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
                d_pos.as_ptr(),
                i32::try_from(kv_dim).map_err(|_| "kv_dim overflow")?,
                stream_ptr(stream),
            )
        },
        "kv_cache_write_dev_f32",
    )
}

/// Glimmer M==1 between two weight products (head_dim == 128): QK norm, RoPE with
/// `swa_window`, the KV cache row, attention, elementwise sigmoid gate -> Q8_1.
#[allow(clippy::too_many_arguments)]
pub fn glimmer_attention_decode_q8_1_f32(
    q: &DeviceBuf<f32>,
    k_in: &DeviceBuf<f32>,
    v_in: &DeviceBuf<f32>,
    q_norm: &DeviceBuf<f32>,
    k_norm: &DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    elem_gate: &DeviceBuf<f32>,
    out_q8_1: &mut DeviceBuf<u8>,
    d_pos: &DeviceBuf<i32>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: Option<usize>,
    freq_base: f32,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let swa = i32::try_from(swa_window.unwrap_or(0)).map_err(|_| "swa overflow")?;
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_attention_decode_q8_1_f32(
                q.as_ptr(),
                k_in.as_ptr(),
                v_in.as_ptr(),
                q_norm.as_ptr(),
                k_norm.as_ptr(),
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
                elem_gate.as_ptr(),
                out_q8_1.as_mut_ptr(),
                d_pos.as_ptr(),
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                swa,
                freq_base,
                eps,
                stream_ptr(stream),
            )
        },
        "glimmer_attention_decode_q8_1_f32",
    )
}

/// Device-pos decode attention (no head gate) for HIP Graph capture.
#[allow(clippy::too_many_arguments)]
pub fn attention_step_dev_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: Option<usize>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let swa = i32::try_from(swa_window.unwrap_or(0)).map_err(|_| "swa overflow")?;
    check_hip(
        unsafe {
            ffi::my_hip_attention_step_dev_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                out.as_mut_ptr(),
                d_pos.as_ptr(),
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                swa,
                stream_ptr(stream),
            )
        },
        "attention_step_dev_f32",
    )
}

/// In-place NeoX RoPE on `[m, n_heads, head_dim]` for positions `pos_start..pos_start+m`.
#[allow(clippy::too_many_arguments)]
pub fn rope_neox_f32(
    x: &mut DeviceBuf<f32>,
    freq_factors: Option<&DeviceBuf<f32>>,
    m: usize,
    n_heads: usize,
    head_dim: usize,
    n_dims: usize,
    pos_start: usize,
    freq_base: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < m * n_heads * head_dim {
        return Err(format!(
            "rope_neox_f32 len mismatch: got {}, expected {}",
            x.len(),
            m * n_heads * head_dim
        ));
    }
    let ff_ptr = match freq_factors {
        Some(ff) => {
            if ff.len() < n_dims / 2 {
                return Err(format!(
                    "rope_neox_f32 freq_factors too short: {} < {}",
                    ff.len(),
                    n_dims / 2
                ));
            }
            ff.as_ptr()
        }
        None => ptr::null(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_rope_neox_f32(
                x.as_mut_ptr(),
                ff_ptr,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(n_dims).map_err(|_| "n_dims overflow")?,
                i32::try_from(pos_start).map_err(|_| "pos_start overflow")?,
                freq_base,
                stream_ptr(stream),
            )
        },
        "rope_neox_f32",
    )
}

/// Single-token causal ShortConv1D step (updates `state` in-place).
pub fn shortconv_step_f32(
    bcx: &DeviceBuf<f32>,
    conv_weight: &DeviceBuf<f32>,
    state: &mut DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    n_embd: usize,
    l_cache: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let d_conv = l_cache.saturating_sub(1);
    if bcx.len() < 3 * n_embd
        || conv_weight.len() != n_embd * l_cache
        || state.len() != n_embd * d_conv
        || out.len() < n_embd
    {
        return Err(format!(
            "shortconv_step_f32 dim mismatch: bcx={} w={} state={} out={} (n_embd={n_embd}, l_cache={l_cache})",
            bcx.len(),
            conv_weight.len(),
            state.len(),
            out.len()
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_shortconv_step_f32(
                bcx.as_ptr(),
                conv_weight.as_ptr(),
                state.as_mut_ptr(),
                out.as_mut_ptr(),
                i32::try_from(n_embd).map_err(|_| "n_embd overflow")?,
                i32::try_from(l_cache).map_err(|_| "l_cache overflow")?,
                stream_ptr(stream),
            )
        },
        "shortconv_step_f32",
    )
}

/// Write K and V for position `pos` into the GPU KV cache.
pub fn kv_cache_write_f32(
    k_in: &DeviceBuf<f32>,
    v_in: &DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    pos: usize,
    kv_dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if k_in.len() < kv_dim || v_in.len() < kv_dim {
        return Err("kv_cache_write_f32 input shorter than kv_dim".into());
    }
    if (pos + 1) * kv_dim > k_cache.len() || (pos + 1) * kv_dim > v_cache.len() {
        return Err(format!("kv_cache_write_f32 out of bounds at pos={pos}"));
    }
    check_hip(
        unsafe {
            ffi::my_hip_kv_cache_write_f32(
                k_in.as_ptr(),
                v_in.as_ptr(),
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
                i32::try_from(pos).map_err(|_| "pos overflow")?,
                i32::try_from(kv_dim).map_err(|_| "kv_dim overflow")?,
                stream_ptr(stream),
            )
        },
        "kv_cache_write_f32",
    )
}

/// Single-token GQA + optional SWA attention on GPU.
#[allow(clippy::too_many_arguments)]
pub fn attention_step_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: Option<usize>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    if q.len() < q_dim || out.len() < q_dim {
        return Err("attention_step_f32 q/out len mismatch".into());
    }
    if (pos + 1) * kv_dim > k_cache.len() || (pos + 1) * kv_dim > v_cache.len() {
        return Err(format!("attention_step_f32 KV cache too small for pos={pos}"));
    }
    check_hip(
        unsafe {
            ffi::my_hip_attention_step_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(pos).map_err(|_| "pos overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(swa_window.unwrap_or(0)).map_err(|_| "swa_window overflow")?,
                stream_ptr(stream),
            )
        },
        "attention_step_f32",
    )
}

/// Apply a per-head sigmoid gate in-place on `attn_out [n_heads, head_dim]`.
pub fn sigmoid_head_gate_f32(
    attn_out: &mut DeviceBuf<f32>,
    gate_logits: &DeviceBuf<f32>,
    n_heads: usize,
    head_dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if attn_out.len() < n_heads * head_dim || gate_logits.len() < n_heads {
        return Err("sigmoid_head_gate_f32 dim mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_sigmoid_head_gate_f32(
                attn_out.as_mut_ptr(),
                gate_logits.as_ptr(),
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                stream_ptr(stream),
            )
        },
        "sigmoid_head_gate_f32",
    )
}

/// Decode one row of an F16 embedding table `[n_vocab, n_embd]` into `out_f32 [n_embd]`.
pub fn embed_lookup_f16(
    table_f16: &DeviceBuf<u16>,
    out_f32: &mut DeviceBuf<f32>,
    token_id: usize,
    n_embd: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if out_f32.len() < n_embd || (token_id + 1) * n_embd > table_f16.len() {
        return Err(format!(
            "embed_lookup_f16 bounds error: token_id={token_id} n_embd={n_embd} table={}",
            table_f16.len()
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_embed_lookup_f16(
                table_f16.as_ptr(),
                out_f32.as_mut_ptr(),
                i32::try_from(token_id).map_err(|_| "token_id overflow")?,
                i32::try_from(n_embd).map_err(|_| "n_embd overflow")?,
                stream_ptr(stream),
            )
        },
        "embed_lookup_f16",
    )
}

/// Elementwise SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_f32(
    gate: &DeviceBuf<f32>,
    up: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let n = gate.len();
    if up.len() != n || out.len() != n {
        return Err("swiglu_f32 length mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_swiglu_f32(
                gate.as_ptr(),
                up.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "swiglu_f32",
    )
}

/// Fused decode attention + per-head sigmoid gate (head_dim == 128).
#[allow(clippy::too_many_arguments)]
pub fn attention_step_gated_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    gate_logits: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: Option<usize>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    if q.len() < q_dim
        || out.len() < q_dim
        || gate_logits.len() < n_heads
        || k_cache.len() < (pos + 1) * kv_dim
        || v_cache.len() < (pos + 1) * kv_dim
    {
        return Err("attention_step_gated_f32 buffer size mismatch".into());
    }
    let swa = i32::try_from(swa_window.unwrap_or(0)).map_err(|_| "swa overflow")?;
    check_hip(
        unsafe {
            ffi::my_hip_attention_step_gated_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                gate_logits.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(pos).map_err(|_| "pos overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                swa,
                stream_ptr(stream),
            )
        },
        "attention_step_gated_f32",
    )
}

/// Device-pos variant of `attention_step_gated_f32` for M == 1 HIP Graph capture (`*d_pos`).
#[allow(clippy::too_many_arguments)]
pub fn attention_step_gated_dev_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    gate_logits: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: Option<usize>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let swa = i32::try_from(swa_window.unwrap_or(0)).map_err(|_| "swa overflow")?;
    check_hip(
        unsafe {
            ffi::my_hip_attention_step_gated_dev_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                gate_logits.as_ptr(),
                out.as_mut_ptr(),
                d_pos.as_ptr(),
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                swa,
                stream_ptr(stream),
            )
        },
        "attention_step_gated_dev_f32",
    )
}

/// Fused prefill Q4-tiled attention + per-head sigmoid gate (head_dim == 128).
#[allow(clippy::too_many_arguments)]
pub fn attention_batch_gated_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    gate_logits: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    pos_start: usize,
    m: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: Option<usize>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    if q.len() < m * q_dim
        || out.len() < m * q_dim
        || gate_logits.len() < m * n_heads
        || k_cache.len() < (pos_start + m) * kv_dim
        || v_cache.len() < (pos_start + m) * kv_dim
    {
        return Err("attention_batch_gated_f32 buffer size mismatch".into());
    }
    let swa = i32::try_from(swa_window.unwrap_or(0)).map_err(|_| "swa overflow")?;
    check_hip(
        unsafe {
            ffi::my_hip_attention_batch_gated_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                gate_logits.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(pos_start).map_err(|_| "pos_start overflow")?,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                swa,
                stream_ptr(stream),
            )
        },
        "attention_batch_gated_f32",
    )
}

/// Residual addition: `dst[i] += src[i]`.
pub fn add_inplace_f32(
    dst: &mut DeviceBuf<f32>,
    src: &DeviceBuf<f32>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let n = dst.len();
    if src.len() != n {
        return Err("add_inplace_f32 length mismatch".into());
    }
    add_inplace_prefix_f32(dst, src, n, stream)
}

/// Residual addition over the first `n` elements: `dst[i] += src[i]`.
pub fn add_inplace_prefix_f32(
    dst: &mut DeviceBuf<f32>,
    src: &DeviceBuf<f32>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if dst.len() < n || src.len() < n {
        return Err(format!(
            "add_inplace_prefix_f32 length mismatch: dst={} src={} need={n}",
            dst.len(),
            src.len()
        ));
    }
    if n == 0 {
        return Ok(());
    }
    check_hip(
        unsafe {
            ffi::my_hip_add_inplace_f32(
                dst.as_mut_ptr(),
                src.as_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "add_inplace_f32",
    )
}

/// Argmax on GPU: writes the index of the largest element of `data` into `out_idx[0]`.
pub fn argmax_f32(
    data: &DeviceBuf<f32>,
    out_idx: &mut DeviceBuf<i32>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if out_idx.len() < 1 || data.len() == 0 {
        return Err("argmax_f32 invalid buffer lengths".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_argmax_f32(
                data.as_ptr(),
                out_idx.as_mut_ptr(),
                i32::try_from(data.len()).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "argmax_f32",
    )
}

/// Copy `n` elements from `src[src_offset..src_offset+n]` into `dst[0..n]` on GPU.
pub fn copy_f32(
    src: &DeviceBuf<f32>,
    dst: &mut DeviceBuf<f32>,
    src_offset: usize,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if src_offset + n > src.len() || n > dst.len() {
        return Err("copy_f32 out of bounds".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_copy_f32(
                src.as_ptr(),
                dst.as_mut_ptr(),
                i32::try_from(src_offset).map_err(|_| "src_offset overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "copy_f32",
    )
}

/// Copy `host_data` into the first `host_data.len()` elements of `dst` on GPU.
pub fn copy_prefix_h2d<T: GpuScalar>(
    dst: &mut DeviceBuf<T>,
    host_data: &[T],
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if host_data.len() > dst.len() {
        return Err("copy_prefix_h2d: host_data exceeds device buffer".into());
    }
    let bytes = host_data.len() * std::mem::size_of::<T>();
    check_hip(
        unsafe {
            ffi::my_hip_memcpy_h2d(
                dst.as_mut_ptr() as *mut c_void,
                host_data.as_ptr() as *const c_void,
                bytes,
                stream_ptr(stream),
            )
        },
        "copy_prefix_h2d",
    )
}

/// Copy `src` into the first `src.len()` elements of `dst` through a bounded
/// pinned staging buffer.  The GPU copy only ever reads pinned host memory;
/// the staging buffer is reused only after the preceding copy has completed
/// and is synchronized before it is freed.  Chunks are at most 64 MiB.
fn copy_slice_pinned<T: GpuScalar>(
    dst: &mut DeviceBuf<T>,
    src: &[T],
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let element_bytes = std::mem::size_of::<T>();
    if src.is_empty() {
        return Ok(());
    }
    const CHUNK: usize = 64 * 1024 * 1024;
    let chunk_elems = (CHUNK / element_bytes).max(1);
    let mut staging =
        HostPinnedBuf::alloc(src.len().min(chunk_elems) * element_bytes, false)?;
    let mut pending: Option<GpuEvent> = None;
    let result = (|| -> Result<(), String> {
        for (i, chunk) in src.chunks(chunk_elems).enumerate() {
            if let Some(ev) = pending.take() {
                ev.synchronize()?;
            }
            let bytes = chunk.len() * element_bytes;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    chunk.as_ptr() as *const u8,
                    staging.as_mut_ptr(),
                    bytes,
                );
            }
            let ev = GpuEvent::new()?;
            memcpy_h2d_async(
                unsafe { dst.as_mut_ptr().add(i * chunk_elems) } as *mut c_void,
                staging.as_ptr() as *const c_void,
                bytes,
                stream,
            )?;
            if let Err(e) = ev.record(stream) {
                if let Some(s) = stream {
                    let _ = s.sync();
                }
                return Err(e);
            }
            pending = Some(ev);
        }
        Ok(())
    })();
    if let Some(ev) = pending {
        let _ = ev.synchronize();
    }
    result
}

/// Copy a typed slice into a new device buffer through pinned staging.
pub fn upload_slice_pinned<T: GpuScalar>(
    src: &[T],
    stream: Option<&GpuStream>,
) -> Result<DeviceBuf<T>, String> {
    let mut dst = DeviceBuf::<T>::alloc(src.len())?;
    copy_slice_pinned(&mut dst, src, stream)?;
    Ok(dst)
}

/// Overwrite the leading elements of an existing device buffer through pinned
/// staging.  The call waits for the staged copies before returning, so a
/// short-lived staging buffer is safe; callers that need the copy ordered on
/// the stream without a host wait should keep a persistent pinned buffer.
pub fn copy_from_host_pinned<T: GpuScalar>(
    dst: &mut DeviceBuf<T>,
    src: &[T],
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if src.len() > dst.len() {
        return Err("copy_from_host_pinned: host_data exceeds device buffer".into());
    }
    copy_slice_pinned(dst, src, stream)
}

/// Copy a byte slice into a new device buffer through a bounded pinned
/// staging buffer.  The source may be an mmap'd tensor or ordinary pageable
/// memory; the GPU copy only ever reads pinned host memory.
pub fn upload_bytes_pinned(
    src: &[u8],
    stream: Option<&GpuStream>,
) -> Result<DeviceBuf<u8>, String> {
    upload_slice_pinned(src, stream)
}

/// Pinned host staging whose lifetime outlives an asynchronous H2D copy.
///
/// Copy the source into [`stage`](Self::stage), issue the H2D copy, then
/// [`record`](Self::record) after the copy.  The guard does not wait before
/// returning, so kernels enqueued after the copy keep the GPU busy; its
/// `Drop` waits for the recorded event before freeing the pinned buffers.
/// Recording again replaces the event position, and the last recorded copy
/// implies all earlier same-stream copies have completed.
pub struct PinnedUpload {
    hosts: Vec<HostPinnedBuf>,
    event: Option<GpuEvent>,
    recorded: bool,
}

impl PinnedUpload {
    pub fn new() -> Result<Self, String> {
        Ok(Self {
            hosts: Vec::new(),
            event: None,
            recorded: false,
        })
    }

    /// Copy `src` into a newly allocated pinned host buffer owned by this
    /// guard and return its pointer for the H2D copy.
    pub fn stage<T: GpuScalar>(&mut self, src: &[T]) -> Result<*const c_void, String> {
        let bytes = src
            .len()
            .checked_mul(std::mem::size_of::<T>())
            .ok_or("PinnedUpload size overflow")?;
        let mut host = HostPinnedBuf::alloc(bytes.max(1), false)?;
        if bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr() as *const u8,
                    host.as_mut_ptr(),
                    bytes,
                );
            }
        }
        // Create the event only when staging is used.  Decode passes through
        // this guard with no selection arrays, so it should not create an
        // unused HIP event on every layer.
        if self.event.is_none() {
            self.event = Some(GpuEvent::new()?);
        }
        let ptr = host.as_ptr() as *const c_void;
        self.hosts.push(host);
        Ok(ptr)
    }

    /// Record the completion event after the most recently issued copy.
    pub fn record(&mut self, stream: Option<&GpuStream>) -> Result<(), String> {
        let event = self
            .event
            .as_ref()
            .ok_or("PinnedUpload::record called before stage")?;
        if let Err(e) = event.record(stream) {
            // The copy may already be in flight; wait for the stream before
            // the caller's error path releases the pinned buffers.
            if let Some(s) = stream {
                let _ = s.sync();
            }
            return Err(e);
        }
        self.recorded = true;
        Ok(())
    }
}

impl Drop for PinnedUpload {
    fn drop(&mut self) {
        if self.recorded {
            if let Some(event) = self.event.as_ref() {
                let _ = event.synchronize();
            }
        }
    }
}

/// Batched F16 embedding lookup for `m` token IDs stored in `token_ids_dev`.
pub fn embed_lookup_batch_f16(
    table_f16: &DeviceBuf<u16>,
    token_ids_dev: &DeviceBuf<i32>,
    out_f32: &mut DeviceBuf<f32>,
    m: usize,
    n_embd: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if token_ids_dev.len() < m || out_f32.len() < m * n_embd {
        return Err("embed_lookup_batch_f16 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_embed_lookup_batch_f16(
                table_f16.as_ptr(),
                token_ids_dev.as_ptr(),
                out_f32.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_embd).map_err(|_| "n_embd overflow")?,
                stream_ptr(stream),
            )
        },
        "embed_lookup_batch_f16",
    )
}

/// Batched causal ShortConv1D over `m` tokens (updates `state` in-place).
#[allow(clippy::too_many_arguments)]
pub fn shortconv_batch_f32(
    bcx: &DeviceBuf<f32>,
    conv_weight: &DeviceBuf<f32>,
    state: &mut DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    m: usize,
    n_embd: usize,
    l_cache: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let d_conv = l_cache.saturating_sub(1);
    if bcx.len() < m * 3 * n_embd
        || conv_weight.len() != n_embd * l_cache
        || state.len() != n_embd * d_conv
        || out.len() < m * n_embd
    {
        return Err("shortconv_batch_f32 buffer size mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_shortconv_batch_f32(
                bcx.as_ptr(),
                conv_weight.as_ptr(),
                state.as_mut_ptr(),
                out.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_embd).map_err(|_| "n_embd overflow")?,
                i32::try_from(l_cache).map_err(|_| "l_cache overflow")?,
                stream_ptr(stream),
            )
        },
        "shortconv_batch_f32",
    )
}

thread_local! {
    static KV_LAYOUT_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// How one layer's KV cache is stored.  Same meaning as `KvLayout` in `hip/kv_store.h`.
#[derive(Clone, Copy, Debug)]
pub struct KvLayout {
    /// FP16 scales of 32 elements each; null for F32.
    pub k_scale: *mut u16,
    pub v_scale: *mut u16,
    /// 0 = F32, 1 = Q8, 2 = Q4.
    pub fmt: i32,
    /// Ring positions, 0 = one slot per position.
    pub cap: i32,
}

impl KvLayout {
    /// F32 in a ring of `cap` positions, or with 0 in one slot per position.
    pub fn f32(cap: usize) -> Self {
        Self { k_scale: ptr::null_mut(), v_scale: ptr::null_mut(), fmt: 0, cap: cap as i32 }
    }

    fn is_default(&self) -> bool {
        self.fmt == 0 && self.cap == 0
    }

    /// Makes the KV kernels launched while the guard lives use this layout.
    /// `kv_cache_write_batch_*`, `attention_batch_*`, `attention_tree_dev_f32`,
    /// `glimmer_attention_decode_q8_1_f32`, `glimmer_tree_attention` and
    /// `glimmer_context_kv` follow it; no other KV kernel may run meanwhile.
    pub fn bind(self) -> KvLayoutGuard {
        unsafe { ffi::my_hip_set_kv_layout(self.k_scale, self.v_scale, self.fmt, self.cap) };
        KV_LAYOUT_ACTIVE.with(|a| a.set(!self.is_default()));
        KvLayoutGuard(())
    }
}

pub struct KvLayoutGuard(());

impl Drop for KvLayoutGuard {
    fn drop(&mut self) {
        unsafe { ffi::my_hip_set_kv_layout(ptr::null_mut(), ptr::null_mut(), 0, 0) };
        KV_LAYOUT_ACTIVE.with(|a| a.set(false));
    }
}

/// Whether a buffer of `len` F32 holds positions `0..end`; always true while a
/// ring or quantized layout is bound, whose buffers the session sizes itself.
fn kv_holds(len: usize, end: usize, kv_dim: usize) -> bool {
    KV_LAYOUT_ACTIVE.with(|a| a.get()) || end * kv_dim <= len
}

/// Write `m` tokens of K and V starting at `pos_start` into the GPU KV cache.
#[allow(clippy::too_many_arguments)]
pub fn kv_cache_write_batch_f32(
    k_in: &DeviceBuf<f32>,
    v_in: &DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    pos_start: usize,
    m: usize,
    kv_dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if k_in.len() < m * kv_dim
        || v_in.len() < m * kv_dim
        || !kv_holds(k_cache.len(), pos_start + m, kv_dim)
        || !kv_holds(v_cache.len(), pos_start + m, kv_dim)
    {
        return Err("kv_cache_write_batch_f32 bounds error".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_kv_cache_write_batch_f32(
                k_in.as_ptr(),
                v_in.as_ptr(),
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
                i32::try_from(pos_start).map_err(|_| "pos_start overflow")?,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(kv_dim).map_err(|_| "kv_dim overflow")?,
                stream_ptr(stream),
            )
        },
        "kv_cache_write_batch_f32",
    )
}

/// Batched causal GQA + optional SWA attention for `m` tokens at `pos_start..pos_start+m`.
#[allow(clippy::too_many_arguments)]
pub fn attention_batch_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    pos_start: usize,
    m: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: Option<usize>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    if q.len() < m * q_dim
        || out.len() < m * q_dim
        || !kv_holds(k_cache.len(), pos_start + m, kv_dim)
        || !kv_holds(v_cache.len(), pos_start + m, kv_dim)
    {
        return Err("attention_batch_f32 bounds error".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_attention_batch_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(pos_start).map_err(|_| "pos_start overflow")?,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(swa_window.unwrap_or(0)).map_err(|_| "swa_window overflow")?,
                stream_ptr(stream),
            )
        },
        "attention_batch_f32",
    )
}

/// Batched per-head sigmoid gate on `attn_out [m, n_heads, head_dim]`.
pub fn sigmoid_head_gate_batch_f32(
    attn_out: &mut DeviceBuf<f32>,
    gate_logits: &DeviceBuf<f32>,
    m: usize,
    n_heads: usize,
    head_dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if attn_out.len() < m * n_heads * head_dim || gate_logits.len() < m * n_heads {
        return Err("sigmoid_head_gate_batch_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_sigmoid_head_gate_batch_f32(
                attn_out.as_mut_ptr(),
                gate_logits.as_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                stream_ptr(stream),
            )
        },
        "sigmoid_head_gate_batch_f32",
    )
}

/// Elementwise SwiGLU on the first `n` elements of `gate`, `up`, `out`.
pub fn swiglu_n_f32(
    gate: &DeviceBuf<f32>,
    up: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if gate.len() < n || up.len() < n || out.len() < n {
        return Err("swiglu_n_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_swiglu_f32(
                gate.as_ptr(),
                up.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "swiglu_n_f32",
    )
}

/// Residual add on the first `n` elements: `dst[0..n] += src[0..n]`.
pub fn add_inplace_n_f32(
    dst: &mut DeviceBuf<f32>,
    src: &DeviceBuf<f32>,
    n: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if dst.len() < n || src.len() < n {
        return Err("add_inplace_n_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_add_inplace_f32(
                dst.as_mut_ptr(),
                src.as_ptr(),
                i32::try_from(n).map_err(|_| "n overflow")?,
                stream_ptr(stream),
            )
        },
        "add_inplace_n_f32",
    )
}

/// Repack quantized weights from row-major to Tile16 (+0 B VRAM, 16-row coalesced).
pub fn repack_tile16(
    src: &DeviceBuf<u8>,
    dst: &mut DeviceBuf<u8>,
    quant_type: u32,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if src.len() != dst.len() {
        return Err("repack_tile16 length mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_repack_tile16(
                src.as_ptr(),
                dst.as_mut_ptr(),
                quant_type as i32,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(cols).map_err(|_| "cols overflow")?,
                stream_ptr(stream),
            )
        },
        "repack_tile16",
    )
}

/// Repack row-major quantized weights into the lane-contiguous IL layout
/// (same byte size as row-major).
pub fn repack_il(
    src: &DeviceBuf<u8>,
    dst: &mut DeviceBuf<u8>,
    quant_type: u32,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if src.len() != dst.len() {
        return Err("repack_il length mismatch".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_repack_il(
                src.as_ptr(),
                dst.as_mut_ptr(),
                quant_type as i32,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(cols).map_err(|_| "cols overflow")?,
                stream_ptr(stream),
            )
        },
        "repack_il",
    )
}

/// Unpack IL weights back to the Tile16 layout (same byte size).
pub fn unpack_il_tile16(
    src: &DeviceBuf<u8>,
    dst: &mut DeviceBuf<u16>,
    quant_type: u32,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if dst.len() < src.len() / 2 {
        return Err("unpack_il_tile16 dst too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_unpack_il_tile16(
                src.as_ptr(),
                dst.as_mut_ptr(),
                quant_type as i32,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(cols).map_err(|_| "cols overflow")?,
                stream_ptr(stream),
            )
        },
        "unpack_il_tile16",
    )
}

/// Unpack IL weights to a raw Tile16 destination pointer (crate-internal scratch use).
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_il_tile16_ptr(
    src: &DeviceBuf<u8>,
    dst_t16: *mut u16,
    quant_type: u32,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_unpack_il_tile16(
                src.as_ptr(),
                dst_t16,
                quant_type as i32,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(cols).map_err(|_| "cols overflow")?,
                stream_ptr(stream),
            )
        },
        "unpack_il_tile16",
    )
}

/// RDNA4 FP16 WMMA quantized GEMM for M = 1..16 tokens over Tile16 weights.
#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_wmma16_f16(
    x_f16: &DeviceBuf<u16>,
    w_t16: &DeviceBuf<u8>,
    y: &mut DeviceBuf<f32>,
    splitk_scratch: Option<&mut DeviceBuf<f32>>,
    quant_type: u32,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x_f16.len() < m * k || y.len() < m * n {
        return Err(format!(
            "matmul_quant_wmma16_f16 buffer too small: x={} y={} m={m} n={n} k={k}",
            x_f16.len(),
            y.len()
        ));
    }
    let sk_ptr = match splitk_scratch {
        Some(buf) => buf.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_wmma16_f16(
                x_f16.as_ptr(),
                w_t16.as_ptr(),
                y.as_mut_ptr(),
                sk_ptr,
                quant_type as i32,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_quant_wmma16_f16",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_wmma16_f16_il(
    x_f16: &DeviceBuf<u16>,
    w_il: &DeviceBuf<u8>,
    y: &mut DeviceBuf<f32>,
    splitk_scratch: Option<&mut DeviceBuf<f32>>,
    quant_type: u32,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || m > 16 || n == 0 || n % 16 != 0 || k == 0 || k % 256 != 0 {
        return Err("matmul_quant_wmma16_f16_il invalid dims".into());
    }
    if x_f16.len() < m * k || y.len() < m * n {
        return Err(format!(
            "matmul_quant_wmma16_f16_il buffer too small: x={} y={} m={m} n={n} k={k}",
            x_f16.len(),
            y.len()
        ));
    }
    let sk_ptr = match splitk_scratch {
        Some(buf) => buf.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_wmma16_f16_il(
                x_f16.as_ptr(),
                w_il.as_ptr(),
                y.as_mut_ptr(),
                sk_ptr,
                quant_type as i32,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_quant_wmma16_f16_il",
    )
}

/// Dequantize Tile16 weights to row-major F16 (for Prefill WMMA in Tile16 mode).
pub fn dequantize_tile16_row_f16(
    w_t16: &DeviceBuf<u8>,
    dst_f16: &mut DeviceBuf<u16>,
    quant_type: u32,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if dst_f16.len() < rows * cols {
        return Err("dequantize_tile16_row_f16 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_dequantize_tile16_row_f16(
                w_t16.as_ptr(),
                dst_f16.as_mut_ptr(),
                quant_type as i32,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(cols).map_err(|_| "cols overflow")?,
                stream_ptr(stream),
            )
        },
        "dequantize_tile16_row_f16",
    )
}

/// Dequantize Tile16 weights from a raw pointer into the F16 scratch buffer.
pub(crate) fn dequantize_tile16_row_f16_ptr(
    w_t16: *const u8,
    dst_f16: &mut DeviceBuf<u16>,
    quant_type: u32,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if dst_f16.len() < rows * cols {
        return Err("dequantize_tile16_row_f16_ptr buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_dequantize_tile16_row_f16(
                w_t16,
                dst_f16.as_mut_ptr(),
                quant_type as i32,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(cols).map_err(|_| "cols overflow")?,
                stream_ptr(stream),
            )
        },
        "dequantize_tile16_row_f16",
    )
}

/// Dequantize Tile16 weights into row-major per-256-block int8 + float32 scales.
/// Reuses `dst_scratch_u16` as raw `int8_t` storage.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_tile16_row_i8_blk256_scratch(
    w_t16: &DeviceBuf<u8>,
    dst_scratch_u16: &mut DeviceBuf<u16>,
    dst_scales: &mut DeviceBuf<f32>,
    quant_type: u32,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if rows == 0 || rows % 16 != 0 || cols == 0 || cols % 256 != 0 {
        return Err("dequantize_tile16_row_i8_blk256 invalid dims".into());
    }
    let n_elems = rows * cols;
    if dst_scratch_u16.len() * 2 < n_elems || dst_scales.len() < n_elems / 256 {
        return Err("dequantize_tile16_row_i8_blk256 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_dequantize_tile16_row_i8_blk256(
                w_t16.as_ptr(),
                dst_scratch_u16.as_mut_ptr() as *mut i8,
                dst_scales.as_mut_ptr(),
                quant_type as i32,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(cols).map_err(|_| "cols overflow")?,
                stream_ptr(stream),
            )
        },
        "dequantize_tile16_row_i8_blk256",
    )
}

/// Dequantize Tile16 weights from a raw pointer into the int8 scratch buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequantize_tile16_row_i8_blk256_ptr(
    w_t16: *const u8,
    dst_scratch_u16: &mut DeviceBuf<u16>,
    dst_scales: &mut DeviceBuf<f32>,
    quant_type: u32,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if rows == 0 || rows % 16 != 0 || cols == 0 || cols % 256 != 0 {
        return Err("dequantize_tile16_row_i8_blk256 invalid dims".into());
    }
    let n_elems = rows * cols;
    if dst_scratch_u16.len() * 2 < n_elems || dst_scales.len() < n_elems / 256 {
        return Err("dequantize_tile16_row_i8_blk256 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_dequantize_tile16_row_i8_blk256(
                w_t16,
                dst_scratch_u16.as_mut_ptr() as *mut i8,
                dst_scales.as_mut_ptr(),
                quant_type as i32,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(cols).map_err(|_| "cols overflow")?,
                stream_ptr(stream),
            )
        },
        "dequantize_tile16_row_i8_blk256",
    )
}

/// Quantize F32 array to per-256-block signed int8 + float32 scales + per-16-elem float sums.
pub fn quantize_f32_to_i8_blk256_sum16(
    src: &DeviceBuf<f32>,
    dst_i8: &mut DeviceBuf<i8>,
    dst_scales: &mut DeviceBuf<f32>,
    dst_sum16: &mut DeviceBuf<f32>,
    n_elems: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_elems == 0 || n_elems % 256 != 0 {
        return Err("quantize_f32_to_i8_blk256_sum16 n_elems must be multiple of 256".into());
    }
    if src.len() < n_elems
        || dst_i8.len() < n_elems
        || dst_scales.len() < n_elems / 256
        || dst_sum16.len() < n_elems / 16
    {
        return Err("quantize_f32_to_i8_blk256_sum16 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_quantize_f32_to_i8_blk256_sum16(
                src.as_ptr(),
                dst_i8.as_mut_ptr(),
                dst_scales.as_mut_ptr(),
                dst_sum16.as_mut_ptr(),
                i64::try_from(n_elems).map_err(|_| "n_elems overflow")?,
                stream_ptr(stream),
            )
        },
        "quantize_f32_to_i8_blk256_sum16",
    )
}

/// RDNA4 IU8 WMMA Verify-16 kernel (1..16 tokens, Tile16 weights, Split-K).
#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_wmma16_i8(
    x_i8: &DeviceBuf<i8>,
    x_scales: &DeviceBuf<f32>,
    x_sum16: &DeviceBuf<f32>,
    w_t16: &DeviceBuf<u8>,
    y: &mut DeviceBuf<f32>,
    splitk_scratch: Option<&mut DeviceBuf<f32>>,
    quant_type: u32,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || m > 16 || n == 0 || n % 16 != 0 || k == 0 || k % 256 != 0 {
        return Err("matmul_quant_wmma16_i8 invalid dims".into());
    }
    if x_i8.len() < m * k
        || x_scales.len() < m * (k / 256)
        || x_sum16.len() < m * (k / 16)
        || y.len() < m * n
    {
        return Err("matmul_quant_wmma16_i8 buffer too small".into());
    }
    let sk_ptr = splitk_scratch.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_wmma16_i8(
                x_i8.as_ptr(),
                x_scales.as_ptr(),
                x_sum16.as_ptr(),
                w_t16.as_ptr(),
                y.as_mut_ptr(),
                sk_ptr,
                quant_type as i32,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_quant_wmma16_i8",
    )
}

/// RDNA4 IU8 WMMA Verify-16 kernel over the lane-contiguous IL layout.
#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_wmma16_i8_il(
    x_i8: &DeviceBuf<i8>,
    x_scales: &DeviceBuf<f32>,
    x_sum16: &DeviceBuf<f32>,
    w_il: &DeviceBuf<u8>,
    y: &mut DeviceBuf<f32>,
    splitk_scratch: Option<&mut DeviceBuf<f32>>,
    quant_type: u32,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if m == 0 || m > 16 || n == 0 || n % 16 != 0 || k == 0 || k % 256 != 0 {
        return Err("matmul_quant_wmma16_i8_il invalid dims".into());
    }
    if x_i8.len() < m * k
        || x_scales.len() < m * (k / 256)
        || x_sum16.len() < m * (k / 16)
        || y.len() < m * n
    {
        return Err("matmul_quant_wmma16_i8_il buffer too small".into());
    }
    let sk_ptr = splitk_scratch.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_wmma16_i8_il(
                x_i8.as_ptr(),
                x_scales.as_ptr(),
                x_sum16.as_ptr(),
                w_il.as_ptr(),
                y.as_mut_ptr(),
                sk_ptr,
                quant_type as i32,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n).map_err(|_| "n overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_quant_wmma16_i8_il",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rope_norm_tree_dev_f32(
    x: &mut DeviceBuf<f32>,
    freq_factors: Option<&DeviceBuf<f32>>,
    m: usize,
    n_heads: usize,
    head_dim: usize,
    n_dims: usize,
    d_pos: &DeviceBuf<i32>,
    d_depths: &DeviceBuf<i32>,
    freq_base: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let ff = freq_factors.map_or(std::ptr::null(), |b| b.as_ptr());
    check_hip(
        unsafe {
            ffi::my_hip_rope_norm_tree_dev_f32(
                x.as_mut_ptr(),
                ff,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(n_dims).map_err(|_| "n_dims overflow")?,
                d_pos.as_ptr(),
                d_depths.as_ptr(),
                freq_base,
                stream_ptr(stream),
            )
        },
        "rope_norm_tree_dev_f32",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_tree_dev_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    d_depths: &DeviceBuf<i32>,
    d_tree_mask: &DeviceBuf<i32>,
    m: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: Option<usize>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_attention_tree_dev_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                out.as_mut_ptr(),
                d_pos.as_ptr(),
                d_depths.as_ptr(),
                d_tree_mask.as_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                swa_window.map_or(0, |w| w as i32),
                stream_ptr(stream),
            )
        },
        "attention_tree_dev_f32",
    )
}

/// Addresses of the K and V caches of all layers, for kernels that work on all of them.
pub struct KvCacheTable(DeviceBuf<u64>, usize);

impl KvCacheTable {
    pub fn new(k_caches: &[DeviceBuf<f32>], v_caches: &[DeviceBuf<f32>]) -> Result<Self, String> {
        let all = || k_caches.iter().chain(v_caches);
        let at: Vec<u64> = all().map(|c| c.as_ptr() as u64).collect();
        Ok(Self(DeviceBuf::from_slice(&at, None)?, all().map(|c| c.len()).min().unwrap_or(0)))
    }
}

/// The same for caches of which some are rings or quantized.
pub struct KvRowsTable(DeviceBuf<u64>, usize);

impl KvRowsTable {
    /// The K and V caches and the layout of every layer, which must outlive the table.
    pub fn new(layers: &[(&DeviceBuf<f32>, &DeviceBuf<f32>, KvLayout)], kv_dim: usize) -> Result<Self, String> {
        const WORDS: usize = std::mem::size_of::<ffi::SwikKvRows>() / 8;
        let mut at = Vec::with_capacity(2 * layers.len() * WORDS);
        for (k, v, l) in layers {
            let words = kv_dim / [1, 4, 8][l.fmt as usize];
            for (data, scale) in [(k, l.k_scale), (v, l.v_scale)] {
                let row = ffi::SwikKvRows { data: data.as_ptr() as *mut f32, scale, words: words as i32, cap: l.cap };
                // Two pointers and two i32 have no padding.
                at.extend(unsafe { std::mem::transmute::<ffi::SwikKvRows, [u64; WORDS]>(row) });
            }
        }
        Ok(Self(DeviceBuf::from_slice(&at, None)?, 2 * layers.len()))
    }

    /// `compact_kv_rows_f32` for these caches.  The caller checks that they hold the rows.
    pub fn compact(&self, pos_start: usize, src_idx: &[i32], kv_dim: usize, stream: Option<&GpuStream>) -> Result<(), String> {
        if src_idx.len() <= 1 {
            return Ok(());
        }
        if !src_idx.iter().enumerate().all(|(k, &s)| s >= k as i32) {
            return Err("compact_kv_layout invalid rows".into());
        }
        check_hip(
            unsafe {
                ffi::my_hip_compact_kv_layout(
                    self.0.as_ptr() as *const ffi::SwikKvRows,
                    self.1 as i32,
                    i32::try_from(pos_start).map_err(|_| "pos overflow")?,
                    src_idx.as_ptr(),
                    i32::try_from(src_idx.len()).map_err(|_| "n_keep overflow")?,
                    i32::try_from(kv_dim).map_err(|_| "kv_dim overflow")?,
                    stream_ptr(stream),
                )
            },
            "compact_kv_layout",
        )
    }
}

/// Move the rows `pos_start + src_idx[k]` of every cache to `pos_start + k`.  `src_idx`
/// ascends.  The caches of `table` must be alive.
pub fn compact_kv_rows_f32(
    table: &KvCacheTable,
    pos_start: usize,
    src_idx: &[i32],
    kv_dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if src_idx.len() <= 1 {
        return Ok(());
    }
    if !src_idx.iter().enumerate().all(|(k, &s)| s >= k as i32 && (pos_start + s as usize + 1) * kv_dim <= table.1) {
        return Err("compact_kv_rows_f32 invalid rows".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_compact_kv_rows_f32(
                table.0.as_ptr() as *const *mut f32,
                table.0.len() as i32,
                i32::try_from(pos_start).map_err(|_| "pos overflow")?,
                src_idx.as_ptr(),
                i32::try_from(src_idx.len()).map_err(|_| "n_keep overflow")?,
                i32::try_from(kv_dim).map_err(|_| "kv_dim overflow")?,
                stream_ptr(stream),
            )
        },
        "compact_kv_rows_f32",
    )
}

pub fn compact_rows_f32(
    buf: &mut DeviceBuf<f32>,
    src_idx: &[i32],
    row_len: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if src_idx.len() <= 1 {
        return Ok(());
    }
    check_hip(
        unsafe {
            ffi::my_hip_compact_rows_f32(
                buf.as_mut_ptr(),
                src_idx.as_ptr(),
                i32::try_from(src_idx.len()).map_err(|_| "n_keep overflow")?,
                i32::try_from(row_len).map_err(|_| "row_len overflow")?,
                stream_ptr(stream),
            )
        },
        "compact_rows_f32",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rope_neox_dev_f32(
    x: &mut DeviceBuf<f32>,
    freq_factors: Option<&DeviceBuf<f32>>,
    m: usize,
    n_heads: usize,
    head_dim: usize,
    n_dims: usize,
    d_pos: &DeviceBuf<i32>,
    freq_base: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let ff = freq_factors.map_or(std::ptr::null(), |b| b.as_ptr());
    check_hip(
        unsafe {
            ffi::my_hip_rope_neox_dev_f32(
                x.as_mut_ptr(),
                ff,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(n_dims).map_err(|_| "n_dims overflow")?,
                d_pos.as_ptr(),
                freq_base,
                stream_ptr(stream),
            )
        },
        "rope_neox_dev_f32",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn kv_cache_write_batch_dev_f32(
    k_in: &DeviceBuf<f32>,
    v_in: &DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    m: usize,
    kv_dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_kv_cache_write_batch_dev_f32(
                k_in.as_ptr(),
                v_in.as_ptr(),
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
                d_pos.as_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(kv_dim).map_err(|_| "kv_dim overflow")?,
                stream_ptr(stream),
            )
        },
        "kv_cache_write_batch_dev_f32",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_batch_dev_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    m: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: Option<usize>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_attention_batch_dev_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                out.as_mut_ptr(),
                d_pos.as_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(swa_window.unwrap_or(0)).map_err(|_| "swa overflow")?,
                stream_ptr(stream),
            )
        },
        "attention_batch_dev_f32",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_dflash_dev_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    m: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_attention_dflash_dev_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                out.as_mut_ptr(),
                d_pos.as_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(swa_window).map_err(|_| "swa overflow")?,
                stream_ptr(stream),
            )
        },
        "attention_dflash_dev_f32",
    )
}

/// Where a DFlash-2 block or K/V chunk starts: a host value, or a device word
/// that a captured graph reads at every launch.
#[derive(Clone, Copy)]
pub enum DflashPos<'a> {
    Host(usize),
    Device(&'a DeviceBuf<i32>),
}

impl DflashPos<'_> {
    fn args(self) -> Result<(i32, *const i32), String> {
        Ok(match self {
            Self::Host(pos) => (
                i32::try_from(pos).map_err(|_| "position overflow")?,
                std::ptr::null(),
            ),
            Self::Device(buf) => (0, buf.as_ptr()),
        })
    }
}

/// Write `m` rows of K/V so that position `p` lands in slot `p & ring_mask`.
#[allow(clippy::too_many_arguments)]
pub fn dflash_ring_write_f32(
    k_in: &DeviceBuf<f32>,
    v_in: &DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    pos: DflashPos<'_>,
    m: usize,
    kv_dim: usize,
    ring_mask: i32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    // A ring must hold every slot; a linear cache must hold the written range.
    let slots = match (ring_mask, pos) {
        (i32::MAX, DflashPos::Host(p)) => p + m,
        (i32::MAX, DflashPos::Device(_)) => m,
        _ => ring_mask as usize + 1,
    };
    if k_in.len() < m * kv_dim
        || v_in.len() < m * kv_dim
        || slots * kv_dim > k_cache.len()
        || slots * kv_dim > v_cache.len()
    {
        return Err("dflash_ring_write_f32 bounds error".into());
    }
    let (pos_start, d_pos) = pos.args()?;
    check_hip(
        unsafe {
            ffi::my_hip_dflash_ring_write_f32(
                k_in.as_ptr(),
                v_in.as_ptr(),
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
                pos_start,
                d_pos,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(kv_dim).map_err(|_| "kv_dim overflow")?,
                ring_mask,
                stream_ptr(stream),
            )
        },
        "dflash_ring_write_f32",
    )
}

/// Causal DFlash-2 attention: row `t` of the block sits at `pos + t` and sees
/// the keys `(pos + t - window, pos + t]` (`window == 0`: everything so far).
#[allow(clippy::too_many_arguments)]
pub fn attention_dflash_causal_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    pos: DflashPos<'_>,
    m: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    window: usize,
    ring_mask: i32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if q.len() < m * n_heads * head_dim || out.len() < m * n_heads * head_dim {
        return Err("attention_dflash_causal_f32 bounds error".into());
    }
    let (block_pos, d_pos) = pos.args()?;
    check_hip(
        unsafe {
            ffi::my_hip_attention_dflash_causal_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                out.as_mut_ptr(),
                block_pos,
                d_pos,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::try_from(window).map_err(|_| "window overflow")?,
                ring_mask,
                stream_ptr(stream),
            )
        },
        "attention_dflash_causal_f32",
    )
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[test]
    fn a_full_cache_drops_the_sizes_unused_for_longest() {
        let mut cache = DeviceCache::default();
        // A long prompt fills the cache with sizes that decoding never asks for.
        for i in 0..16 {
            assert!(cache.put(100 + i, 8 * MIB - i).is_empty());
        }
        // Decoding brings its own sizes: old ones go, new ones are reused.
        assert_eq!(cache.put(1, MIB), vec![100]);
        assert!(cache.put(2, 2 * MIB).is_empty());
        for _ in 0..50 {
            assert_eq!(cache.take(MIB), Some(1));
            assert_eq!(cache.take(2 * MIB), Some(2));
            assert!(cache.put(1, MIB).is_empty());
            assert!(cache.put(2, 2 * MIB).is_empty());
        }
        assert!(cache.cached_bytes <= DEVICE_CACHE_MAX_BYTES);
    }

    #[test]
    fn a_buffer_over_the_limit_is_freed() {
        let mut cache = DeviceCache::default();
        assert_eq!(cache.put(7, DEVICE_CACHE_MAX_BUFFER_BYTES + 1), vec![7]);
        assert_eq!(cache.cached_bytes, 0);
    }
}
