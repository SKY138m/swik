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

mod ffi;

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::sync::{Mutex, OnceLock};

/// Upper bound for device buffers kept for reuse.  Per-layer activations are
/// small; model weights and expert slots are much larger than this and are
/// freed normally.
const DEVICE_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;
/// A single buffer above this size is not cached.
const DEVICE_CACHE_MAX_BUFFER_BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
struct DeviceCache {
    free: HashMap<usize, Vec<usize>>,
    cached_bytes: usize,
}

fn device_cache() -> &'static Mutex<DeviceCache> {
    static CACHE: OnceLock<Mutex<DeviceCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(DeviceCache::default()))
}

/// Take a cached device pointer of exactly `bytes` capacity, if one exists.
fn device_cache_take(bytes: usize) -> Option<*mut c_void> {
    if bytes == 0 || bytes > DEVICE_CACHE_MAX_BUFFER_BYTES {
        return None;
    }
    let mut cache = device_cache().lock().unwrap_or_else(|e| e.into_inner());
    let slot = cache.free.get_mut(&bytes)?;
    let ptr = slot.pop()?;
    if slot.is_empty() {
        cache.free.remove(&bytes);
    }
    cache.cached_bytes = cache.cached_bytes.saturating_sub(bytes);
    Some(ptr as *mut c_void)
}

/// Return a buffer to the cache.  Returns `false` when the caller should
/// release it with `hipFree` instead (too large, or cache is full).
fn device_cache_put(ptr: *mut c_void, bytes: usize) -> bool {
    if ptr.is_null() || bytes == 0 || bytes > DEVICE_CACHE_MAX_BUFFER_BYTES {
        return false;
    }
    let mut cache = device_cache().lock().unwrap_or_else(|e| e.into_inner());
    if cache.cached_bytes.saturating_add(bytes) > DEVICE_CACHE_MAX_BYTES {
        return false;
    }
    cache
        .free
        .entry(bytes)
        .or_default()
        .push(ptr as usize);
    cache.cached_bytes += bytes;
    true
}

/// Convert a HIP status code into `Result<(), String>`.
fn check_hip(err: i32, ctx: &str) -> Result<(), String> {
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
    mapped: bool,
}

impl HostPinnedBuf {
    pub fn alloc(bytes: usize, mapped: bool) -> Result<Self, String> {
        let mut ptr = ptr::null_mut();
        check_hip(
            unsafe { ffi::my_hip_host_malloc(&mut ptr, bytes, mapped as i32) },
            "hip_host_malloc",
        )?;
        Ok(Self {
            ptr,
            bytes,
            mapped,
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
    /// allocated with `mapped = true`).
    pub fn device_ptr(&self) -> Result<*mut c_void, String> {
        if !self.mapped {
            return Err("HostPinnedBuf was not allocated as mapped".to_string());
        }
        let mut dev = ptr::null_mut();
        check_hip(
            unsafe { ffi::my_hip_host_get_device_pointer(&mut dev, self.ptr) },
            "hip_host_get_device_pointer",
        )?;
        Ok(dev)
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
}

impl GpuStream {
    pub fn new() -> Result<Self, String> {
        let mut raw = ptr::null_mut();
        check_hip(unsafe { ffi::my_hip_stream_create(&mut raw) }, "stream_create")?;
        Ok(Self { raw })
    }

    pub fn sync(&self) -> Result<(), String> {
        check_hip(unsafe { ffi::my_hip_stream_sync(self.raw) }, "stream_sync")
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
            if !device_cache_put(self.ptr, bytes) {
                let _ = unsafe { ffi::my_hip_free(self.ptr) };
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

/// Single-launch fused Q + K + V + Gate GEMV (mixed quant types).
#[allow(clippy::too_many_arguments)]
pub fn glimmer_gemv_qkvg_q8_1_f32(
    x_q8_1: &DeviceBuf<u8>,
    wq: &DeviceBuf<u8>, qt_q: u32, n_q: usize, yq: &mut DeviceBuf<f32>,
    wk: &DeviceBuf<u8>, qt_k: u32, n_k: usize, yk: &mut DeviceBuf<f32>,
    wv: &DeviceBuf<u8>, qt_v: u32, n_v: usize, yv: &mut DeviceBuf<f32>,
    wg: &DeviceBuf<u8>, qt_g: u32, n_g: usize, yg: &mut DeviceBuf<f32>,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_gemv_qkvg_q8_1_f32(
                x_q8_1.as_ptr(),
                wq.as_ptr(), qt_q as i32, n_q as i32, yq.as_mut_ptr(),
                wk.as_ptr(), qt_k as i32, n_k as i32, yk.as_mut_ptr(),
                wv.as_ptr(), qt_v as i32, n_v as i32, yv.as_mut_ptr(),
                wg.as_ptr(), qt_g as i32, n_g as i32, yg.as_mut_ptr(),
                k as i32,
                stream_ptr(stream),
            )
        },
        "glimmer_gemv_qkvg_q8_1_f32",
    )
}

/// Specialized FFN Gate + Up + SwiGLU -> Q8_1 (1 launch when homo, 2 launches when mixed).
#[allow(clippy::too_many_arguments)]
pub fn glimmer_gemv_ffn_swiglu_q8_1_f32(
    x_q8_1: &DeviceBuf<u8>,
    w_gate: &DeviceBuf<u8>, qt_gate: u32,
    w_up: &DeviceBuf<u8>, qt_up: u32,
    gate_tmp_f32: &mut DeviceBuf<f32>,
    out_q8_1: &mut DeviceBuf<u8>,
    n_ff: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_glimmer_gemv_ffn_swiglu_q8_1_f32(
                x_q8_1.as_ptr(),
                w_gate.as_ptr(), qt_gate as i32,
                w_up.as_ptr(), qt_up as i32,
                gate_tmp_f32.as_mut_ptr(),
                out_q8_1.as_mut_ptr(),
                n_ff as i32,
                k as i32,
                stream_ptr(stream),
            )
        },
        "glimmer_gemv_ffn_swiglu_q8_1_f32",
    )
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
            ffi::my_hip_matmul_quant_q8_1_batch_consistent_f32(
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

/// Store `t` tokens of FP16 K/V/indexer keys at absolute positions starting
/// at `token_start`.  The three tables contain device addresses of 4096-token
/// chunks; see `SparseKvLayerCache`.
pub fn nano_sparse_store_kv_f16(
    k: &DeviceBuf<f32>,
    v: &DeviceBuf<f32>,
    idx_k: &DeviceBuf<f32>,
    k_table: &DeviceBuf<u64>,
    v_table: &DeviceBuf<u64>,
    idx_table: &DeviceBuf<u64>,
    token_start: usize,
    t: usize,
    chunk_size: usize,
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
            "nano_sparse_store_kv_f16 buffer size mismatch (t={t})"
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
            "nano_sparse_store_kv_f16 chunk table too short (last chunk {last_chunk})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_sparse_store_kv_f16(
                k.as_ptr(),
                v.as_ptr(),
                idx_k.as_ptr(),
                k_table.as_ptr(),
                v_table.as_ptr(),
                idx_table.as_ptr(),
                i32::try_from(token_start).map_err(|_| "token_start overflow")?,
                i32::try_from(t).map_err(|_| "t overflow")?,
                i32::try_from(chunk_size).map_err(|_| "chunk_size overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_sparse_store_kv_f16",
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
                weight_scale,
                stream_ptr(stream),
            )
        },
        "nano_sparse_indexer_scores_f32",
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
/// `n_selected`.  `n_selected` may be NULL to use `fixed_n_selected`.
pub fn nano_sparse_attention_f32(
    q: &DeviceBuf<f32>,
    indices: &DeviceBuf<u32>,
    n_selected: Option<&DeviceBuf<i32>>,
    fixed_n_selected: usize,
    k_table: &DeviceBuf<u64>,
    v_table: &DeviceBuf<u64>,
    out: &mut DeviceBuf<f32>,
    queries: usize,
    n_head: usize,
    index_stride: usize,
    chunk_size: usize,
    scale: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    const DIM: usize = 256;
    const TOP_K: usize = 2048;
    if queries == 0
        || n_head == 0
        || index_stride < TOP_K
        || chunk_size == 0
        || q.len() < queries * n_head * DIM
        || out.len() < queries * n_head * DIM
        || indices.len() < queries * index_stride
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
                indices.as_ptr(),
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
            ffi::my_hip_nano_moe_relu_sqr_q8k_f32(
                x.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(n_blocks).map_err(|_| "n_blocks overflow")?,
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
            ffi::my_hip_nano_moe_quantize_q8k_f32(
                x.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(n_blocks).map_err(|_| "n_blocks overflow")?,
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
        || used > n_expert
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
            ffi::my_hip_nano_moe_expert_dot_f32(
                q8_blocks.as_ptr(),
                table.as_ptr(),
                ids.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(used).map_err(|_| "used overflow")?,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(n_blocks).map_err(|_| "n_blocks overflow")?,
                i32::try_from(weight_type).map_err(|_| "weight_type overflow")?,
                i32::try_from(block_bytes).map_err(|_| "block_bytes overflow")?,
                i32::try_from(down_offset).map_err(|_| "down_offset overflow")?,
                i32::try_from(q8_choice_stride_blocks)
                    .map_err(|_| "q8_choice_stride_blocks overflow")?,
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
            ffi::my_hip_nano_moe_expert_dot_masked_f32(
                q8_blocks.as_ptr(),
                table.as_ptr(),
                ids.as_ptr(),
                out.as_mut_ptr(),
                i32::try_from(used).map_err(|_| "used overflow")?,
                i32::try_from(rows).map_err(|_| "rows overflow")?,
                i32::try_from(n_blocks).map_err(|_| "n_blocks overflow")?,
                i32::try_from(weight_type).map_err(|_| "weight_type overflow")?,
                i32::try_from(block_bytes).map_err(|_| "block_bytes overflow")?,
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

/// Split router for Task 17: multi-block gate matvec plus deterministic top-k.
/// `logits` and `probs` are persistent scratch buffers of at least `n_expert`
/// values.  The output is bitwise identical to [`nano_moe_router_f32`].
#[allow(clippy::too_many_arguments)]
pub fn nano_moe_router_split_f32(
    x: &DeviceBuf<f32>,
    gate: &DeviceBuf<f32>,
    bias: &DeviceBuf<f32>,
    logits: &mut DeviceBuf<f32>,
    probs: &mut DeviceBuf<f32>,
    topk_probs: &mut DeviceBuf<f32>,
    topk_ids: &mut DeviceBuf<u32>,
    n_embd: usize,
    n_expert: usize,
    used: usize,
    bias_on_logits: bool,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if n_embd == 0
        || n_embd % 4 != 0
        || n_expert == 0
        || n_expert > 512
        || used == 0
        || used > n_expert
        || x.len() < n_embd
        || gate.len() < n_embd * n_expert
        || bias.len() < n_expert
        || logits.len() < n_expert
        || probs.len() < n_expert
        || topk_probs.len() < used
        || topk_ids.len() < used
    {
        return Err(format!(
            "nano_moe_router_split_f32 size mismatch (n_embd={n_embd}, n_expert={n_expert}, used={used})"
        ));
    }
    if let Some(s) = stream {
        crate::nano_profile::span_begin("router_logits", s);
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_router_logits_f32(
                x.as_ptr(),
                gate.as_ptr(),
                logits.as_mut_ptr(),
                probs.as_mut_ptr(),
                i32::try_from(n_embd).map_err(|_| "n_embd overflow")?,
                i32::try_from(n_expert).map_err(|_| "n_expert overflow")?,
                stream_ptr(stream),
            )
        },
        "nano_moe_router_logits_f32",
    )?;
    if let Some(s) = stream {
        crate::nano_profile::span_end(s);
    }
    if let Some(s) = stream {
        crate::nano_profile::span_begin("router_topk", s);
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_router_topk_f32(
                logits.as_ptr(),
                probs.as_ptr(),
                bias.as_ptr(),
                topk_probs.as_mut_ptr(),
                topk_ids.as_mut_ptr(),
                i32::try_from(n_expert).map_err(|_| "n_expert overflow")?,
                i32::try_from(used).map_err(|_| "used overflow")?,
                bias_on_logits as i32,
                stream_ptr(stream),
            )
        },
        "nano_moe_router_topk_f32",
    )?;
    if let Some(s) = stream {
        crate::nano_profile::span_end(s);
    }
    Ok(())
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

/// Batch router.  One block per token and the same per-token scalar
/// accumulation order as [`nano_moe_router_f32`].
#[allow(clippy::too_many_arguments)]
pub fn nano_moe_router_batch_f32(
    x: &DeviceBuf<f32>,
    gate: &DeviceBuf<f32>,
    bias: &DeviceBuf<f32>,
    topk_probs: &mut DeviceBuf<f32>,
    topk_ids: &mut DeviceBuf<u32>,
    tokens: usize,
    n_embd: usize,
    n_expert: usize,
    used: usize,
    bias_on_logits: bool,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if tokens == 0 || n_embd == 0 || n_expert == 0 || n_expert > 512
        || used == 0 || used > n_expert
        || x.len() < tokens * n_embd
        || gate.len() < n_embd * n_expert
        || bias.len() < n_expert
        || topk_probs.len() < tokens * used
        || topk_ids.len() < tokens * used
    {
        return Err(format!(
            "nano_moe_router_batch_f32 size mismatch (tokens={tokens}, n_embd={n_embd}, n_expert={n_expert}, used={used})"
        ));
    }
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_router_batch_f32(
                x.as_ptr(),
                gate.as_ptr(),
                bias.as_ptr(),
                topk_probs.as_mut_ptr(),
                topk_ids.as_mut_ptr(),
                i32::try_from(tokens).map_err(|_| "tokens overflow")?,
                i32::try_from(n_embd).map_err(|_| "n_embd overflow")?,
                i32::try_from(n_expert).map_err(|_| "n_expert overflow")?,
                i32::try_from(used).map_err(|_| "used overflow")?,
                bias_on_logits as i32,
                stream_ptr(stream),
            )
        },
        "nano_moe_router_batch_f32",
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

/// Combine packed GPU down outputs with CPU down outputs in mapped pinned
/// memory, in the original top-k order.  The kernel acquires the CPU flag and
/// waits for `expected_flag` when any choice is CPU-computed.
#[allow(clippy::too_many_arguments)]
pub fn nano_moe_combine_split_f32(
    gpu_down: &DeviceBuf<f32>,
    cpu_down: *const f32,
    weights: &DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    gpu_mask: u64,
    used: usize,
    d: usize,
    cpu_flag: Option<*mut i32>,
    expected_flag: i32,
    max_spins: i32,
    status: Option<*mut i32>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if used == 0 || used > 64 || d == 0 || weights.len() < used || out.len() < d {
        return Err(format!(
            "nano_moe_combine_split_f32 size mismatch (used={used}, d={d})"
        ));
    }
    let all_bits = if used == 64 {
        u64::MAX
    } else {
        (1u64 << used) - 1
    };
    if gpu_mask & !all_bits != 0 {
        return Err("nano_moe_combine_split_f32 mask exceeds used".into());
    }
    if cpu_down.is_null() && (all_bits & !gpu_mask) != 0 {
        return Err("nano_moe_combine_split_f32 missing CPU output".into());
    }
    if (gpu_mask != 0) && gpu_down.len() < (gpu_mask.count_ones() as usize) * d {
        return Err("nano_moe_combine_split_f32 GPU output too small".into());
    }
    if (all_bits & !gpu_mask) != 0 && cpu_flag.is_none() {
        return Err("nano_moe_combine_split_f32 CPU flag is required".into());
    }
    let cpu_flag = cpu_flag.unwrap_or(ptr::null_mut());
    let status = status.unwrap_or(ptr::null_mut());
    check_hip(
        unsafe {
            ffi::my_hip_nano_moe_combine_split_f32(
                gpu_down.as_ptr(),
                cpu_down,
                weights.as_ptr(),
                out.as_mut_ptr(),
                gpu_mask,
                i32::try_from(used).map_err(|_| "used overflow")?,
                i32::try_from(d).map_err(|_| "d overflow")?,
                cpu_flag,
                expected_flag,
                max_spins,
                status,
                stream_ptr(stream),
            )
        },
        "nano_moe_combine_split_f32",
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

/// Batch argmax over [m, n_vocab] F32 logits -> [m] int32 token IDs.
/// 2-pass parallel per-row argmax over `[m, n_vocab]` logits.
/// `scratch` must have at least `m * ceil(n_vocab / 1024) * 2` f32 elements (8 bytes per block).
pub fn argmax_batch_fast_f32(
    logits: &DeviceBuf<f32>,
    scratch: &mut DeviceBuf<f32>,
    out_ids: &mut DeviceBuf<i32>,
    m: usize,
    n_vocab: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let blocks_per_row = (n_vocab + 1023) / 1024;
    if logits.len() < m * n_vocab || out_ids.len() < m || scratch.len() < m * blocks_per_row * 2 {
        return Err("argmax_batch_fast_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_argmax_batch_fast_f32(
                logits.as_ptr(),
                scratch.as_mut_ptr() as *mut c_void,
                out_ids.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_vocab).map_err(|_| "n_vocab overflow")?,
                stream_ptr(stream),
            )
        },
        "argmax_batch_fast_f32",
    )
}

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
/// 2-pass parallel per-row Top-16 over `[m, n_vocab]` logits.
/// `scratch` must have at least `m * 32 * 16 * 2` f32 elements (8 bytes per partial).
#[allow(clippy::too_many_arguments)]
pub fn topk16_logits_fast_f32(
    logits: &DeviceBuf<f32>,
    scratch: &mut DeviceBuf<f32>,
    out_ids: &mut DeviceBuf<i32>,
    out_scores: &mut DeviceBuf<f32>,
    m: usize,
    n_vocab: usize,
    scale: f32,
    softcap: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if logits.len() < m * n_vocab
        || scratch.len() < m * 32 * 16 * 2
        || out_ids.len() < m * 16
        || out_scores.len() < m * 16
    {
        return Err("topk16_logits_fast_f32 buffer too small".into());
    }
    check_hip(
        unsafe {
            ffi::my_hip_topk16_logits_fast_f32(
                logits.as_ptr(),
                scratch.as_mut_ptr() as *mut c_void,
                out_ids.as_mut_ptr(),
                out_scores.as_mut_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_vocab).map_err(|_| "n_vocab overflow")?,
                scale,
                softcap,
                stream_ptr(stream),
            )
        },
        "topk16_logits_fast_f32",
    )
}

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
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if x.len() < rows * h || delta.len() < rows * 1664 || base.len() < 4 * h || out.len() < rows * h {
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
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if res_io.len() < rows * h || branch.len() < rows * h || delta.len() < rows * 1664 || base.len() < 4 * h {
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

/// Fused Glimmer M==1 attention + elementwise sigmoid gate -> Q8_1 (head_dim == 128).
#[allow(clippy::too_many_arguments)]
pub fn glimmer_attention_step_gate_q8_1_dev_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    elem_gate: &DeviceBuf<f32>,
    out_q8_1: &mut DeviceBuf<u8>,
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
            ffi::my_hip_glimmer_attention_step_gate_q8_1_dev_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                elem_gate.as_ptr(),
                out_q8_1.as_mut_ptr(),
                d_pos.as_ptr(),
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                swa,
                stream_ptr(stream),
            )
        },
        "glimmer_attention_step_gate_q8_1_dev_f32",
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

/// Makes the KV kernels launched while it lives use a ring and/or quantized
/// layout instead of one F32 slot per position.  `kv_cache_write_batch_*`,
/// the batch and tree attention kernels, the fused verify writer and path
/// compaction honour it; the other KV kernels must not run while it lives.
pub struct KvLayoutGuard(());

impl KvLayoutGuard {
    /// `fmt`: 0 = F32, 1 = Q8, 2 = Q4; `cap`: ring positions, 0 = no ring.
    /// The scale pointers may be null for F32.
    pub fn bind(k_scale: *mut u16, v_scale: *mut u16, fmt: i32, cap: i32) -> Self {
        unsafe { ffi::my_hip_set_kv_layout(k_scale, v_scale, fmt, cap) };
        KV_LAYOUT_ACTIVE.with(|a| a.set(fmt != 0 || cap > 0));
        Self(())
    }
}

impl Drop for KvLayoutGuard {
    fn drop(&mut self) {
        unsafe { ffi::my_hip_set_kv_layout(std::ptr::null_mut(), std::ptr::null_mut(), 0, 0) };
        KV_LAYOUT_ACTIVE.with(|a| a.set(false));
    }
}

/// Whether a buffer of `len` F32 holds positions `0..end`; always true while a
/// non-default layout is bound, whose buffers the session sizes itself.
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

/// One matrix in a fused IL IU8 projection dispatch.
#[derive(Clone, Copy)]
pub struct FusedIlOp {
    pub w: *const u8,
    pub y: *mut f32,
    pub n: usize,
    pub qt: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_wmma16_i8_il_fused(
    x_i8: &DeviceBuf<i8>,
    x_scales: &DeviceBuf<f32>,
    x_sum16: &DeviceBuf<f32>,
    ops: &[FusedIlOp],
    m: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if ops.is_empty() || ops.len() > 4 || m == 0 || m > 16 || k == 0 || k % 256 != 0 {
        return Err("matmul_quant_wmma16_i8_il_fused invalid args".into());
    }
    if x_i8.len() < m * k
        || x_scales.len() < m * (k / 256)
        || x_sum16.len() < m * (k / 16)
    {
        return Err("matmul_quant_wmma16_i8_il_fused activation buffer too small".into());
    }
    let mut w = [std::ptr::null::<u8>(); 4];
    let mut y = [std::ptr::null_mut::<f32>(); 4];
    let mut n = [0i32; 4];
    let mut qt = [0i32; 4];
    for (i, op) in ops.iter().enumerate() {
        if op.w.is_null() || op.y.is_null() {
            return Err("matmul_quant_wmma16_i8_il_fused null op".into());
        }
        w[i] = op.w;
        y[i] = op.y;
        n[i] = i32::try_from(op.n).map_err(|_| "n overflow")?;
        qt[i] = i32::try_from(op.qt).map_err(|_| "qt overflow")?;
    }
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_wmma16_i8_il_fused(
                x_i8.as_ptr(),
                x_scales.as_ptr(),
                x_sum16.as_ptr(),
                w[0], y[0], n[0], qt[0],
                w[1], y[1], n[1], qt[1],
                w[2], y[2], n[2], qt[2],
                w[3], y[3], n[3], qt[3],
                ops.len() as i32,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_quant_wmma16_i8_il_fused",
    )
}

/// RDNA4 IU8 WMMA Verify-32 kernel (1..32 tokens) over lane-contiguous IL weights.
#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_wmma32_i8_il(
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
    if m == 0 || m > 32 || n == 0 || n % 16 != 0 || k == 0 || k % 256 != 0 {
        return Err("matmul_quant_wmma32_i8_il invalid dims".into());
    }
    if x_i8.len() < m * k
        || x_scales.len() < m * (k / 256)
        || x_sum16.len() < m * (k / 16)
        || y.len() < m * n
    {
        return Err("matmul_quant_wmma32_i8_il buffer too small".into());
    }
    let sk_ptr = splitk_scratch.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_wmma32_i8_il(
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
        "matmul_quant_wmma32_i8_il",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_wmma32_i8_il_fused(
    x_i8: &DeviceBuf<i8>,
    x_scales: &DeviceBuf<f32>,
    x_sum16: &DeviceBuf<f32>,
    ops: &[FusedIlOp],
    m: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if ops.is_empty() || ops.len() > 4 || m == 0 || m > 32 || k == 0 || k % 256 != 0 {
        return Err("matmul_quant_wmma32_i8_il_fused invalid args".into());
    }
    if x_i8.len() < m * k
        || x_scales.len() < m * (k / 256)
        || x_sum16.len() < m * (k / 16)
    {
        return Err("matmul_quant_wmma32_i8_il_fused activation buffer too small".into());
    }
    let mut w = [std::ptr::null::<u8>(); 4];
    let mut y = [std::ptr::null_mut::<f32>(); 4];
    let mut n = [0i32; 4];
    let mut qt = [0i32; 4];
    for (i, op) in ops.iter().enumerate() {
        if op.w.is_null() || op.y.is_null() {
            return Err("matmul_quant_wmma32_i8_il_fused null op".into());
        }
        w[i] = op.w;
        y[i] = op.y;
        n[i] = i32::try_from(op.n).map_err(|_| "n overflow")?;
        qt[i] = i32::try_from(op.qt).map_err(|_| "qt overflow")?;
    }
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_wmma32_i8_il_fused(
                x_i8.as_ptr(),
                x_scales.as_ptr(),
                x_sum16.as_ptr(),
                w[0], y[0], n[0], qt[0],
                w[1], y[1], n[1], qt[1],
                w[2], y[2], n[2], qt[2],
                w[3], y[3], n[3], qt[3],
                ops.len() as i32,
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(k).map_err(|_| "k overflow")?,
                stream_ptr(stream),
            )
        },
        "matmul_quant_wmma32_i8_il_fused",
    )
}

/// Fused DFlash QK-Norm + NeoX RoPE + KV cache write (head_dim == 128; q == None for K+V only).
#[allow(clippy::too_many_arguments)]
pub fn dflash_qk_norm_rope_kv_dev_f32(
    q: Option<&mut DeviceBuf<f32>>,
    k_in: &DeviceBuf<f32>,
    v_in: &DeviceBuf<f32>,
    q_norm: Option<&DeviceBuf<f32>>,
    k_norm: &DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    m: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    freq_base: f32,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let q_ptr = q.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
    let qn_ptr = q_norm.map_or(std::ptr::null(), |b| b.as_ptr());
    check_hip(
        unsafe {
            ffi::my_hip_dflash_qk_norm_rope_kv_dev_f32(
                q_ptr,
                k_in.as_ptr(),
                v_in.as_ptr(),
                qn_ptr,
                k_norm.as_ptr(),
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
                d_pos.as_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                freq_base,
                eps,
                stream_ptr(stream),
            )
        },
        "dflash_qk_norm_rope_kv_dev_f32",
    )
}

/// Fused QK-Norm + optional SWA interleaved RoPE + KV cache write for Glimmer verify tree (`head_dim == 128`).
#[allow(clippy::too_many_arguments)]
pub fn glimmer_verify_qk_norm_rope_kv_tree_dev_f32(
    q: &mut DeviceBuf<f32>,
    k_in: &DeviceBuf<f32>,
    v_in: &DeviceBuf<f32>,
    q_norm: &DeviceBuf<f32>,
    k_norm: &DeviceBuf<f32>,
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    d_depths: &DeviceBuf<i32>,
    m: usize,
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
            ffi::my_hip_glimmer_verify_qk_norm_rope_kv_tree_dev_f32(
                q.as_mut_ptr(),
                k_in.as_ptr(),
                v_in.as_ptr(),
                q_norm.as_ptr(),
                k_norm.as_ptr(),
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
                d_pos.as_ptr(),
                d_depths.as_ptr(),
                i32::try_from(m).map_err(|_| "m overflow")?,
                i32::try_from(n_heads).map_err(|_| "n_heads overflow")?,
                i32::try_from(n_kv_heads).map_err(|_| "n_kv_heads overflow")?,
                i32::try_from(head_dim).map_err(|_| "head_dim overflow")?,
                i32::from(is_swa),
                freq_base,
                eps,
                stream_ptr(stream),
            )
        },
        "glimmer_verify_qk_norm_rope_kv_tree_dev_f32",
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

#[allow(clippy::too_many_arguments)]
pub fn attention_tree_sig_gate_i8_dev_f32(
    q: &DeviceBuf<f32>,
    k_cache: &DeviceBuf<f32>,
    v_cache: &DeviceBuf<f32>,
    elem_gate: &DeviceBuf<f32>,
    out_i8: &mut DeviceBuf<i8>,
    out_scales: &mut DeviceBuf<f32>,
    out_sum16: Option<&mut DeviceBuf<f32>>,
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
    let sum16_ptr = match out_sum16 {
        Some(b) => b.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    check_hip(
        unsafe {
            ffi::my_hip_attention_tree_sig_gate_i8_dev_f32(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                elem_gate.as_ptr(),
                out_i8.as_mut_ptr(),
                out_scales.as_mut_ptr(),
                sum16_ptr,
                d_pos.as_ptr(),
                d_depths.as_ptr(),
                d_tree_mask.as_ptr(),
                m as i32,
                n_heads as i32,
                n_kv_heads as i32,
                head_dim as i32,
                swa_window.unwrap_or(0) as i32,
                stream_ptr(stream),
            )
        },
        "attention_tree_sig_gate_i8_dev_f32",
    )
}

pub fn compact_kv_rows_f32(
    k_cache: &mut DeviceBuf<f32>,
    v_cache: &mut DeviceBuf<f32>,
    pos_start: usize,
    src_idx: &[i32],
    kv_dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    if src_idx.len() <= 1 {
        return Ok(());
    }
    check_hip(
        unsafe {
            ffi::my_hip_compact_kv_rows_f32(
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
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

#[allow(clippy::too_many_arguments)]
pub fn post_norm_add_rms_norm_splitk_eps_to_i8_blk256(
    x: &mut DeviceBuf<f32>,
    delta_parts: &DeviceBuf<f32>,
    post_weight: &DeviceBuf<f32>,
    next_weight: &DeviceBuf<f32>,
    norm_out_i8: &mut DeviceBuf<i8>,
    norm_out_scales: &mut DeviceBuf<f32>,
    norm_out_sum16: Option<&mut DeviceBuf<f32>>,
    n_rows: usize,
    dim: usize,
    nsk: i32,
    post_eps: f32,
    next_eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    let s16 = norm_out_sum16
        .map(|b| b.as_mut_ptr())
        .unwrap_or(std::ptr::null_mut());
    check_hip(
        unsafe {
            ffi::my_hip_post_norm_add_rms_norm_splitk_eps_to_i8_blk256(
                x.as_mut_ptr(),
                delta_parts.as_ptr(),
                post_weight.as_ptr(),
                next_weight.as_ptr(),
                norm_out_i8.as_mut_ptr(),
                norm_out_scales.as_mut_ptr(),
                s16,
                n_rows as i32,
                dim as i32,
                nsk,
                post_eps,
                next_eps,
                stream_ptr(stream),
            )
        },
        "post_norm_add_rms_norm_splitk_eps_to_i8_blk256",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_wmma16_i8_il_nosum(
    x_i8: &DeviceBuf<i8>,
    x_scales: &DeviceBuf<f32>,
    x_sum16: &DeviceBuf<f32>,
    w_il: &DeviceBuf<u8>,
    y: &mut DeviceBuf<f32>,
    splitk_scratch: &mut DeviceBuf<f32>,
    quant_type: u32,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<i32, String> {
    let mut nsk = 1i32;
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_wmma16_i8_il_nosum(
                x_i8.as_ptr(),
                x_scales.as_ptr(),
                x_sum16.as_ptr(),
                w_il.as_ptr(),
                y.as_mut_ptr(),
                splitk_scratch.as_mut_ptr(),
                quant_type as i32,
                m as i32,
                n as i32,
                k as i32,
                &mut nsk,
                stream_ptr(stream),
            )
        },
        "matmul_quant_wmma16_i8_il_nosum",
    )?;
    Ok(nsk)
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_quant_wmma32_i8_il_nosum(
    x_i8: &DeviceBuf<i8>,
    x_scales: &DeviceBuf<f32>,
    x_sum16: &DeviceBuf<f32>,
    w_il: &DeviceBuf<u8>,
    y: &mut DeviceBuf<f32>,
    splitk_scratch: &mut DeviceBuf<f32>,
    quant_type: u32,
    m: usize,
    n: usize,
    k: usize,
    stream: Option<&GpuStream>,
) -> Result<i32, String> {
    let mut nsk = 1i32;
    check_hip(
        unsafe {
            ffi::my_hip_matmul_quant_wmma32_i8_il_nosum(
                x_i8.as_ptr(),
                x_scales.as_ptr(),
                x_sum16.as_ptr(),
                w_il.as_ptr(),
                y.as_mut_ptr(),
                splitk_scratch.as_mut_ptr(),
                quant_type as i32,
                m as i32,
                n as i32,
                k as i32,
                &mut nsk,
                stream_ptr(stream),
            )
        },
        "matmul_quant_wmma32_i8_il_nosum",
    )?;
    Ok(nsk)
}

pub fn dflash_repack_q4_k(
    src: &DeviceBuf<u8>,
    dst: &mut DeviceBuf<u8>,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_repack_q4_k(
                src.as_ptr(),
                dst.as_mut_ptr(),
                rows as i32,
                cols as i32,
                stream_ptr(stream),
            )
        },
        "dflash_repack_q4_k",
    )
}

pub fn dflash_repack_bf16(
    src: &DeviceBuf<u16>,
    dst: &mut DeviceBuf<u8>,
    rows: usize,
    cols: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_repack_bf16(
                src.as_ptr(),
                dst.as_mut_ptr(),
                rows as i32,
                cols as i32,
                stream_ptr(stream),
            )
        },
        "dflash_repack_bf16",
    )
}

pub fn dflash_rms_bf16(
    x: &DeviceBuf<f32>,
    w: &DeviceBuf<f32>,
    y_f32: &mut DeviceBuf<f32>,
    y_bf16: &mut DeviceBuf<u16>,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_rms_bf16(
                x.as_ptr(),
                w.as_ptr(),
                y_f32.as_mut_ptr(),
                y_bf16.as_mut_ptr(),
                eps,
                stream_ptr(stream),
            )
        },
        "dflash_rms_bf16",
    )
}

pub fn dflash_output_norm_15(
    x: &DeviceBuf<f32>,
    w: &DeviceBuf<f32>,
    y_f32: &mut DeviceBuf<f32>,
    y_f16: &mut DeviceBuf<u16>,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_output_norm_15(
                x.as_ptr(),
                w.as_ptr(),
                y_f32.as_mut_ptr(),
                y_f16.as_mut_ptr(),
                eps,
                stream_ptr(stream),
            )
        },
        "dflash_output_norm_15",
    )
}

pub fn dflash_bf16_conv_proj(
    x_bf16: &DeviceBuf<u16>,
    w_packed: &DeviceBuf<u8>,
    parts: &mut DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_bf16_conv_proj(
                x_bf16.as_ptr(),
                w_packed.as_ptr(),
                parts.as_mut_ptr(),
                out.as_mut_ptr(),
                stream_ptr(stream),
            )
        },
        "dflash_bf16_conv_proj",
    )
}

pub fn dflash_conv_half(
    x: &DeviceBuf<f32>,
    dyn_w: &DeviceBuf<f32>,
    base: &DeviceBuf<f32>,
    y_f16: &mut DeviceBuf<u16>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_conv_half(
                x.as_ptr(),
                dyn_w.as_ptr(),
                base.as_ptr(),
                y_f16.as_mut_ptr(),
                stream_ptr(stream),
            )
        },
        "dflash_conv_half",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dflash_qkv16_fused(
    x_f16: &DeviceBuf<u16>,
    w_q: &DeviceBuf<u8>,
    w_k: &DeviceBuf<u8>,
    w_v: &DeviceBuf<u8>,
    q_norm: &DeviceBuf<f32>,
    k_norm: &DeviceBuf<f32>,
    q_out: &mut DeviceBuf<f32>,
    k_ring_f16: &mut DeviceBuf<u16>,
    v_ring_f16: &mut DeviceBuf<u16>,
    d_pos: &DeviceBuf<i32>,
    parts: &mut DeviceBuf<f32>,
    freq_base: f32,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_qkv16_fused(
                x_f16.as_ptr(),
                w_q.as_ptr(),
                w_k.as_ptr(),
                w_v.as_ptr(),
                q_norm.as_ptr(),
                k_norm.as_ptr(),
                q_out.as_mut_ptr(),
                k_ring_f16.as_mut_ptr(),
                v_ring_f16.as_mut_ptr(),
                d_pos.as_ptr(),
                parts.as_mut_ptr(),
                freq_base,
                eps,
                stream_ptr(stream),
            )
        },
        "dflash_qkv16_fused",
    )
}

pub fn dflash_att_half(
    q: &DeviceBuf<f32>,
    k_ring_f16: &DeviceBuf<u16>,
    v_ring_f16: &DeviceBuf<u16>,
    out_f16: &mut DeviceBuf<u16>,
    d_pos: &DeviceBuf<i32>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_att_half(
                q.as_ptr(),
                k_ring_f16.as_ptr(),
                v_ring_f16.as_ptr(),
                out_f16.as_mut_ptr(),
                d_pos.as_ptr(),
                stream_ptr(stream),
            )
        },
        "dflash_att_half",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dflash_out16_conv_add(
    x_f16: &DeviceBuf<u16>,
    w_q4k: &DeviceBuf<u8>,
    dyn_w: &DeviceBuf<f32>,
    base: &DeviceBuf<f32>,
    residual: &mut DeviceBuf<f32>,
    parts: &mut DeviceBuf<f32>,
    k_dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_out16_conv_add(
                x_f16.as_ptr(),
                w_q4k.as_ptr(),
                dyn_w.as_ptr(),
                base.as_ptr(),
                residual.as_mut_ptr(),
                parts.as_mut_ptr(),
                k_dim as i32,
                stream_ptr(stream),
            )
        },
        "dflash_out16_conv_add",
    )
}

pub fn dflash_gate_up16(
    x_f16: &DeviceBuf<u16>,
    w_gate: &DeviceBuf<u8>,
    w_up: &DeviceBuf<u8>,
    out_f16: &mut DeviceBuf<u16>,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_gate_up16(
                x_f16.as_ptr(),
                w_gate.as_ptr(),
                w_up.as_ptr(),
                out_f16.as_mut_ptr(),
                stream_ptr(stream),
            )
        },
        "dflash_gate_up16",
    )
}

pub fn dflash_fc_v16_q4_k(
    x_f16: &DeviceBuf<u16>,
    w_fc: &DeviceBuf<u8>,
    parts: &mut DeviceBuf<f32>,
    out: &mut DeviceBuf<f32>,
    t_rows: usize,
    k_dim: usize,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_fc_v16_q4_k(
                x_f16.as_ptr(),
                w_fc.as_ptr(),
                parts.as_mut_ptr(),
                out.as_mut_ptr(),
                t_rows as i32,
                k_dim as i32,
                stream_ptr(stream),
            )
        },
        "dflash_fc_v16_q4_k",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dflash_inject_kv_grouped(
    x_f16: &DeviceBuf<u16>,
    w_k_ptrs: &[*const u8; 5],
    w_v_ptrs: &[*const u8; 5],
    k_norm_ptrs: &[*const f32; 5],
    k_ring_ptrs: &[*mut u16; 5],
    v_ring_ptrs: &[*mut u16; 5],
    parts: &mut DeviceBuf<f32>,
    d_pos: &DeviceBuf<i32>,
    t_rows: usize,
    freq_base: f32,
    eps: f32,
    stream: Option<&GpuStream>,
) -> Result<(), String> {
    check_hip(
        unsafe {
            ffi::my_hip_dflash_inject_kv_grouped(
                x_f16.as_ptr(),
                w_k_ptrs.as_ptr(),
                w_v_ptrs.as_ptr(),
                k_norm_ptrs.as_ptr(),
                k_ring_ptrs.as_ptr(),
                v_ring_ptrs.as_ptr(),
                parts.as_mut_ptr(),
                d_pos.as_ptr(),
                t_rows as i32,
                freq_base,
                eps,
                stream_ptr(stream),
            )
        },
        "dflash_inject_kv_grouped",
    )
}
