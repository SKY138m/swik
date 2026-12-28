//! Safe Rust wrapper over the HIP C++ FFI boundary (`hip/kernels.h`).
//!
//! All future GPU kernels (RMSNorm, RoPE, ShortConv, Attention, SwiGLU, ...)
//! follow this exact pattern:
//!   1. `DeviceBuf<T>` owns VRAM via RAII (`Drop` calls `my_hip_free`).
//!   2. `GpuStream` owns a `hipStream_t` via RAII (`Drop` calls `my_hip_stream_destroy`).
//!   3. Every kernel wrapper checks shapes/lengths in Rust before launching,
//!      and converts any non-zero HIP error code into a readable `Err(String)`.

mod ffi;

use std::ffi::{CStr, c_char, c_void};
use std::marker::PhantomData;
use std::ptr;

/// Convert a HIP status code into `Result<(), String>`.
fn check_hip(err: i32, ctx: &str) -> Result<(), String> {
    if err == 0 {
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
    })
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
impl GpuScalar for i32 {}
impl GpuScalar for u8 {}
impl GpuScalar for i8 {}

/// Owned, typed GPU VRAM buffer (`Drop` calls `hipFree`).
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
            check_hip(unsafe { ffi::my_hip_malloc(&mut ptr, bytes) }, "hip_malloc")?;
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

    pub(crate) fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr as *mut T
    }
}

impl<T: GpuScalar> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { ffi::my_hip_free(self.ptr) };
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

/// Apply LFM3 per-head sigmoid gate in-place on `attn_out [n_heads, head_dim]`.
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
        || (pos_start + m) * kv_dim > k_cache.len()
        || (pos_start + m) * kv_dim > v_cache.len()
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
        || (pos_start + m) * kv_dim > k_cache.len()
        || (pos_start + m) * kv_dim > v_cache.len()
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
