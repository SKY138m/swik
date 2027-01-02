//! Launches that run beside each other, and results the GPU writes straight
//! into host memory.
//!
//! An ordinary launch waits until everything before it on the stream has ended.
//! [`beside_next`] takes that wait away from one launch: it starts next to the
//! launches queued since the last ordinary one, and the next ordinary launch
//! waits for all of them.  Independent kernels therefore share one trip through
//! the queue without being fused.
//!
//! Buffers need care then.  A dropped [`DeviceBuf`] is normally reused by the
//! next allocation, which is safe while launches run one after another.
//! [`Beside`] holds dropped buffers back until an ordinary launch has passed.

use super::{DeviceBuf, GpuStream, HostPinnedBuf, NANO_MOE_Q8K_BLOCK_BYTES, check_hip, ffi, q8_1_bytes};
use std::cell::RefCell;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

struct State {
    stream: *mut c_void,
    /// (ordinary launches before the drop, bytes, pointer)
    held: Vec<(u64, usize, usize)>,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

/// While alive, [`beside_next`] works on `stream` for this thread.
pub struct Beside<'a> {
    owner: bool,
    _stream: PhantomData<(&'a GpuStream, *mut c_void)>,
}

impl<'a> Beside<'a> {
    /// `SWIK_ORDERED_LAUNCHES=1` keeps every launch ordinary.
    pub fn begin(stream: &'a GpuStream) -> Self {
        static OFF: OnceLock<bool> = OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var("SWIK_ORDERED_LAUNCHES").is_ok_and(|v| v == "1"));
        let owner = !off
            && STATE.with_borrow_mut(|s| {
                let free = s.is_none();
                if free {
                    *s = Some(State { stream: stream.as_ptr(), held: Vec::new() });
                }
                free
            });
        Self { owner, _stream: PhantomData }
    }
}

impl Drop for Beside<'_> {
    fn drop(&mut self) {
        if self.owner {
            unsafe { ffi::my_hip_beside_cancel() };
            // Every later launch is ordinary, so all buffers are free again.
            let held = STATE.with_borrow_mut(|s| s.take()).map_or(Vec::new(), |s| s.held);
            for (_, bytes, ptr) in held {
                super::device_cache_give(ptr as *mut c_void, bytes);
            }
        }
    }
}

/// Let the next GPU call's kernel on `stream` run beside the ones queued since the last
/// ordinary launch.  The caller promises that it neither reads what they write
/// nor writes what they read.  Without a [`Beside`] this does nothing.
pub fn beside_next(stream: &GpuStream) {
    let on = STATE.with_borrow(|s| s.as_ref().is_some_and(|s| s.stream == stream.as_ptr()));
    if on {
        unsafe { ffi::my_hip_beside_next(stream.as_ptr()) };
    }
}

/// A permission from [`beside_next`] lasts for one GPU call, used or not.
pub(super) fn call_done() {
    unsafe { ffi::my_hip_beside_cancel() };
}

/// Take a dropped buffer into custody.  False when launches are ordinary.
pub(super) fn hold(ptr: *mut c_void, bytes: usize) -> bool {
    STATE.with_borrow_mut(|s| match s {
        Some(s) => {
            let passed = unsafe { ffi::my_hip_ordered_launches(s.stream) };
            s.held.push((passed, bytes, ptr as usize));
            true
        }
        None => false,
    })
}

/// Give back the buffers whose last users ended before the newest ordinary
/// launch started.
pub(super) fn release_passed() {
    let free = STATE.with_borrow_mut(|s| {
        let Some(s) = s else {
            return Vec::new();
        };
        let passed = unsafe { ffi::my_hip_ordered_launches(s.stream) };
        let n = s.held.partition_point(|&(at, _, _)| at < passed);
        s.held.drain(..n).collect()
    });
    for (_, bytes, ptr) in free {
        super::device_cache_give(ptr as *mut c_void, bytes);
    }
}

/// Host memory that a kernel fills and then flags.  The host polls the flag, so
/// a result needs no copy, no event and no second stream.  Where the system
/// grants no mapped memory, the kernel fills VRAM and [`Self::wait`] copies it.
pub struct HostMail {
    buf: HostPinnedBuf,
    staged: Option<DeviceBuf<u8>>,
    device: *mut u8,
    sent: u32,
}

const MAIL_HEADER: usize = 64;

impl HostMail {
    pub fn new(bytes: usize) -> Result<Self, String> {
        let mut buf = HostPinnedBuf::alloc(MAIL_HEADER + bytes, true)?;
        buf.as_mut_slice().fill(0);
        let mut staged = None;
        let device = match buf.device_ptr() {
            Ok(device) => device as *mut u8,
            Err(_) => staged.insert(DeviceBuf::<u8>::alloc(buf.len())?).as_mut_ptr(),
        };
        Ok(Self { buf, staged, device, sent: 0 })
    }

    /// Start the next letter: (device address of the flag, its value).
    pub fn next(&mut self) -> (*mut u32, u32) {
        self.sent = if self.sent == u32::MAX { 1 } else { self.sent + 1 };
        (self.device as *mut u32, self.sent)
    }

    /// Device address of byte `at` of the contents.
    pub fn device_at(&self, at: usize) -> *mut c_void {
        assert!(MAIL_HEADER + at < self.buf.len());
        unsafe { self.device.add(MAIL_HEADER + at) as *mut c_void }
    }

    /// Wait until the letter started last has arrived.  `stream` is the one its
    /// kernel was launched on.
    pub fn wait(&mut self, stream: &GpuStream) -> Result<(), String> {
        if let Some(staged) = &self.staged {
            let to = self.buf.as_mut_ptr() as *mut c_void;
            super::memcpy_d2h_async(to, staged.device_ptr(), self.buf.len(), Some(stream))?;
            stream.sync()?;
        }
        let flag = unsafe { AtomicU32::from_ptr(self.buf.as_ptr() as *mut u32) };
        // Asking the stream submits work the runtime may still hold back
        // (Windows) and reports a GPU error; it is slower than reading memory.
        let mut ask = Instant::now() + Duration::from_micros(if cfg!(windows) { 0 } else { 500 });
        loop {
            for _ in 0..64 {
                if flag.load(Ordering::Acquire) == self.sent {
                    return Ok(());
                }
                std::hint::spin_loop();
            }
            if Instant::now() < ask {
                continue;
            }
            let state = unsafe { ffi::my_hip_stream_query(stream.as_ptr()) };
            if state < 0 {
                return check_hip(-state, "stream_query");
            }
            if state == 0 && flag.load(Ordering::Acquire) != self.sent {
                return Err("a kernel ended without delivering its result".into());
            }
            ask = Instant::now() + Duration::from_micros(200);
        }
    }

    /// For readers on another thread: the host address of the flag, the value
    /// the letter started last sets it to, and the host address of the
    /// contents.  None when the letter goes through a staging copy, which only
    /// [`Self::wait`] can complete.
    pub fn letter(&self) -> Option<(*const u32, u32, *const u8)> {
        if self.staged.is_some() {
            return None;
        }
        let base = self.buf.as_ptr();
        Some((base as *const u32, self.sent, unsafe { base.add(MAIL_HEADER) }))
    }

    /// `n` values from byte `at`, after [`Self::wait`].
    pub fn values<T: super::GpuScalar>(&self, at: usize, n: usize) -> &[T] {
        let size = std::mem::size_of::<T>();
        assert!(at % size == 0 && MAIL_HEADER + at + n * size <= self.buf.len());
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().add(MAIL_HEADER + at) as *const T, n) }
    }
}

fn dim(value: usize, name: &str) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{name} overflow"))
}

/// Copy `n` floats into `mail` (from byte 0) with a kernel.
pub fn publish_f32(
    src: &DeviceBuf<f32>,
    n: usize,
    mail: &mut HostMail,
    stream: &GpuStream,
) -> Result<(), String> {
    if n == 0 || src.len() < n || MAIL_HEADER + n * 4 > mail.buf.len() {
        return Err(format!("publish_f32: {n} values"));
    }
    let (flag, value) = mail.next();
    let dst = mail.device_at(0) as *mut f32;
    check_hip(
        unsafe {
            ffi::my_hip_nano_publish_f32(src.as_ptr(), dst, dim(n, "n")?, flag, value, stream.as_ptr())
        },
        "nano_publish_f32",
    )
}

/// `relu(16 tanh(x * w^T / 16))^2` of `m` Q8_1 rows, stored as Q8_1.
#[allow(clippy::too_many_arguments)]
pub fn quant_gemv_act_q8_1(
    x_q8: &DeviceBuf<u8>,
    w: &DeviceBuf<u8>,
    exec_type: u32,
    out_q8: &mut DeviceBuf<u8>,
    m: usize,
    n: usize,
    k: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    if m == 0 || x_q8.len() < q8_1_bytes(m * k) || out_q8.len() < q8_1_bytes(m * n) {
        return Err(format!("quant_gemv_act_q8_1 size mismatch (m={m}, n={n}, k={k})"));
    }
    check_hip(
        unsafe {
            ffi::my_hip_quant_gemv_act_q8_1(
                x_q8.as_ptr(),
                w.as_ptr(),
                out_q8.as_mut_ptr(),
                dim(exec_type as usize, "exec_type")?,
                dim(m, "m")?,
                dim(n, "n")?,
                dim(k, "k")?,
                stream.as_ptr(),
            )
        },
        "quant_gemv_act_q8_1",
    )
}

/// Experts of one launch: group `g` has the matrix at `base[g]` and the next
/// `counts[g]` items; item `i` reads activation row `rows[i]` and writes slot
/// `slots[i]`.
#[derive(Clone, Copy)]
pub struct ExpertItems<'a> {
    pub base: &'a [u64],
    pub counts: &'a [u32],
    pub rows: &'a [u32],
    pub slots: &'a [u32],
}

/// Matrix of the experts of one layer.
#[derive(Clone, Copy)]
pub struct ExpertMatrix {
    pub ggml_type: u32,
    pub block_bytes: usize,
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
}

/// Most groups and items that fit the arguments of one launch.
const BATCH_CAP: usize = 160;

fn expert_batch(
    q8: &DeviceBuf<u8>,
    out: *mut c_void,
    out_rows: usize,
    w: ExpertMatrix,
    e: ExpertItems<'_>,
    up_act: bool,
    beside: bool,
    stream: &GpuStream,
) -> Result<(), String> {
    let blocks = w.cols / 256;
    let items = e.rows.len();
    let q8_rows = q8.len() / (blocks.max(1) * NANO_MOE_Q8K_BLOCK_BYTES);
    if e.base.is_empty()
        || e.base.len() != e.counts.len()
        || e.slots.len() != items
        || e.counts.iter().map(|&c| c as usize).sum::<usize>() != items
        || e.rows.iter().any(|&r| r as usize >= q8_rows)
        || e.slots.iter().any(|&s| s as usize >= out_rows)
    {
        return Err(format!("expert batch: {} groups, {items} items", e.base.len()));
    }
    let (mut group, mut item) = (0, 0);
    let mut beside = beside;
    while group < e.base.len() {
        let (first_group, first_item) = (group, item);
        while group < e.base.len()
            && group - first_group < BATCH_CAP
            && item - first_item + e.counts[group] as usize <= BATCH_CAP
        {
            item += e.counts[group] as usize;
            group += 1;
        }
        if group == first_group {
            return Err(format!("expert batch: {} tokens share an expert", e.counts[group]));
        }
        if beside {
            beside_next(stream);
        }
        // Parts of one batch write different slots.
        beside = true;
        check_hip(
            unsafe {
                ffi::my_hip_nano_expert_batch(
                    q8.as_ptr(),
                    out,
                    e.base[first_group..].as_ptr(),
                    e.counts[first_group..].as_ptr(),
                    e.rows[first_item..].as_ptr(),
                    e.slots[first_item..].as_ptr(),
                    dim(group - first_group, "groups")?,
                    dim(w.rows, "rows")?,
                    dim(blocks, "blocks")?,
                    dim(w.ggml_type as usize, "type")?,
                    dim(w.block_bytes, "block bytes")?,
                    dim(w.offset, "offset")?,
                    up_act as i32,
                    stream.as_ptr(),
                )
            },
            "nano_expert_batch",
        )?;
    }
    Ok(())
}

/// Up projection, activation and Q8_K; slot `s` of `out` holds `w.rows` values.
/// `beside`: run beside the launches queued since the last ordinary one.
pub fn expert_up_act(
    q8: &DeviceBuf<u8>,
    out: &mut DeviceBuf<u8>,
    w: ExpertMatrix,
    items: ExpertItems<'_>,
    beside: bool,
    stream: &GpuStream,
) -> Result<(), String> {
    let slots = out.len() / (w.rows / 256 * NANO_MOE_Q8K_BLOCK_BYTES).max(1);
    expert_batch(q8, out.device_ptr_mut(), slots, w, items, true, beside, stream)
}

/// Down projection; slot `s` of `out` holds `w.rows` floats.
pub fn expert_down(
    q8: &DeviceBuf<u8>,
    out: &mut DeviceBuf<f32>,
    w: ExpertMatrix,
    items: ExpertItems<'_>,
    beside: bool,
    stream: &GpuStream,
) -> Result<(), String> {
    let slots = out.len() / w.rows.max(1);
    expert_batch(q8, out.device_ptr_mut(), slots, w, items, false, beside, stream)
}
