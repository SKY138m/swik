//! Pinned host ring buffers for CPU/GPU expert overlap.
//!
//! Each slot has:
//! * router outputs (`topk_ids`, `topk_probs`) and the routed latent input
//!   (`latent`), written by an asynchronous D2H copy and published with a
//!   system-scope release store from the GPU;
//! * a CPU result buffer (`cpu_down`) plus its own flag, written by the CPU
//!   workers and read by the GPU combine kernel with a system-scope acquire
//!   load;
//! * a status word used by the combine kernel to report a wait timeout.
//!
//! Flags live in separate 128-byte cache lines.  All allocations are
//! device-mappable pinned host memory (`hipHostMalloc` with the mapped flag),
//! so neither the GPU nor the CPU goes through a pageable staging copy.

use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};

use crate::gpu::HostPinnedBuf;

const SLOT_ALIGN: usize = 64;
const FLAG_BYTES: usize = 128;
const CONTENTION_SAMPLE: Duration = Duration::from_millis(50);

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// Host-mapped ring used for one model's overlap path.
pub struct OverlapRing {
    slots: usize,
    used: usize,
    d: usize,
    router_flags: HostPinnedBuf,
    cpu_flags: HostPinnedBuf,
    status_flags: HostPinnedBuf,
    router_ids: HostPinnedBuf,
    router_probs: HostPinnedBuf,
    latent: HostPinnedBuf,
    cpu_down: HostPinnedBuf,
    data_stride: usize,
    latent_offset: usize,
    cpu_stride: usize,
}

impl OverlapRing {
    pub fn new(used: usize, d: usize, slots: usize) -> Result<Self, String> {
        if used == 0 || used > 64 || d == 0 || slots == 0 {
            return Err(format!(
                "overlap ring needs 1..=64 choices, d>0 and slots>0 (used={used}, d={d}, slots={slots})"
            ));
        }
        let ids_bytes = used * std::mem::size_of::<u32>();
        let probs_bytes = used * std::mem::size_of::<f32>();
        let latent_bytes = d * std::mem::size_of::<f32>();
        let probs_offset = align_up(ids_bytes, 16);
        let latent_offset = align_up(probs_offset + probs_bytes, 16);
        let data_stride = align_up(latent_offset + latent_bytes, SLOT_ALIGN);
        let cpu_stride = align_up(used * d * std::mem::size_of::<f32>(), SLOT_ALIGN);
        let mut router_flags = HostPinnedBuf::alloc(slots * FLAG_BYTES, true)?;
        let mut cpu_flags = HostPinnedBuf::alloc(slots * FLAG_BYTES, true)?;
        let mut status_flags = HostPinnedBuf::alloc(slots * FLAG_BYTES, true)?;
        router_flags.as_mut_slice().fill(0);
        cpu_flags.as_mut_slice().fill(0);
        status_flags.as_mut_slice().fill(0);
        let mut router_ids = HostPinnedBuf::alloc(slots * data_stride, true)?;
        let mut router_probs = HostPinnedBuf::alloc(slots * data_stride, true)?;
        let mut latent = HostPinnedBuf::alloc(slots * data_stride, true)?;
        let mut cpu_down = HostPinnedBuf::alloc(slots * cpu_stride, true)?;
        router_ids.as_mut_slice().fill(0);
        router_probs.as_mut_slice().fill(0);
        latent.as_mut_slice().fill(0);
        cpu_down.as_mut_slice().fill(0);
        Ok(Self {
            slots,
            used,
            d,
            router_flags,
            cpu_flags,
            status_flags,
            router_ids,
            router_probs,
            latent,
            cpu_down,
            data_stride,
            latent_offset,
            cpu_stride,
        })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn slot_for(&self, sequence: u64) -> usize {
        (sequence as usize) % self.slots
    }

    fn router_flag_host(&self, slot: usize) -> *const AtomicI32 {
        unsafe { self.router_flags.as_ptr().add(slot * FLAG_BYTES) as *const AtomicI32 }
    }

    fn cpu_flag_host(&self, slot: usize) -> *const AtomicI32 {
        unsafe { self.cpu_flags.as_ptr().add(slot * FLAG_BYTES) as *const AtomicI32 }
    }

    fn status_host(&self, slot: usize) -> *const AtomicI32 {
        unsafe { self.status_flags.as_ptr().add(slot * FLAG_BYTES) as *const AtomicI32 }
    }

    fn mapped_offset(buf: &HostPinnedBuf, offset: usize) -> Result<*mut u8, String> {
        let base = buf.device_ptr()? as *mut u8;
        Ok(unsafe { base.add(offset) })
    }

    pub fn router_flag_dev(&self, slot: usize) -> Result<*mut i32, String> {
        Ok(Self::mapped_offset(&self.router_flags, slot * FLAG_BYTES)? as *mut i32)
    }

    pub fn cpu_flag_dev(&self, slot: usize) -> Result<*mut i32, String> {
        Ok(Self::mapped_offset(&self.cpu_flags, slot * FLAG_BYTES)? as *mut i32)
    }

    pub fn status_dev(&self, slot: usize) -> Result<*mut i32, String> {
        Ok(Self::mapped_offset(&self.status_flags, slot * FLAG_BYTES)? as *mut i32)
    }

    pub fn cpu_down_dev(&self, slot: usize) -> Result<*const f32, String> {
        Ok(Self::mapped_offset(&self.cpu_down, slot * self.cpu_stride)? as *const f32)
    }

    /// Device addresses of the slot's expert ids and probabilities, so that the
    /// router writes them itself instead of two readback copies.
    pub fn router_out_dev(&self, slot: usize) -> Result<(*mut u32, *mut f32), String> {
        Ok((
            Self::mapped_offset(&self.router_ids, slot * self.data_stride)? as *mut u32,
            Self::mapped_offset(&self.router_probs, slot * self.data_stride)? as *mut f32,
        ))
    }

    pub fn router_ids_host(&self, slot: usize) -> *mut u32 {
        unsafe {
            self.router_ids
                .as_ptr()
                .add(slot * self.data_stride) as *mut u32
        }
    }

    pub fn router_probs_host(&self, slot: usize) -> *mut f32 {
        unsafe {
            self.router_probs
                .as_ptr()
                .add(slot * self.data_stride) as *mut f32
        }
    }

    pub fn latent_host(&self, slot: usize) -> *mut f32 {
        unsafe {
            self.latent
                .as_ptr()
                .add(slot * self.data_stride + self.latent_offset) as *mut f32
        }
    }

    pub fn cpu_down_host(&self, slot: usize) -> *mut f32 {
        unsafe {
            self.cpu_down
                .as_ptr()
                .add(slot * self.cpu_stride) as *mut f32
        }
    }

    pub fn used(&self) -> usize {
        self.used
    }

    pub fn d(&self) -> usize {
        self.d
    }

    /// Publish a GPU-written router slot.  Called after the D2H copies and the
    /// flag-release kernel have been queued on the compute stream.
    pub fn publish_router_flag(
        &self,
        slot: usize,
        value: i32,
        stream: &crate::gpu::GpuStream,
    ) -> Result<(), String> {
        let flag = self.router_flag_dev(slot)?;
        crate::gpu::nano_moe_flag_release(flag, value, Some(stream))
    }

    /// Wait for the GPU-published router result with a wall-clock timeout.
    pub fn wait_router(&self, slot: usize, expected: i32, timeout: Duration) -> Result<(), String> {
        let flag = self.router_flag_host(slot);
        let deadline = Instant::now() + timeout;
        let mut spins = 0u32;
        loop {
            // SAFETY: the mapped allocation is aligned and lives as long as
            // this ring.  The GPU publishes with a system-scope release store.
            if unsafe { (&*flag).load(Ordering::Acquire) } == expected {
                return Ok(());
            }
            spins = spins.wrapping_add(1);
            if spins < 2000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
                if spins % 64 == 0 {
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "overlap router slot {slot} timed out waiting for flag {expected}"
                ));
            }
        }
    }

    /// Publish CPU results to the GPU.  The CPU writes happen before the
    /// system-wide fence and release store; the combine kernel acquire-loads
    /// the same word with system scope.
    pub fn publish_cpu_flag(&self, slot: usize, value: i32) {
        let flag = self.cpu_flag_host(slot);
        std::sync::atomic::fence(Ordering::SeqCst);
        unsafe { (&*flag).store(value, Ordering::Release) };
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    /// Reset the GPU wait-timeout status before launching a combine.
    pub fn reset_status(&self, slot: usize) {
        let status = self.status_host(slot);
        std::sync::atomic::fence(Ordering::SeqCst);
        unsafe { (&*status).store(0, Ordering::Release) };
    }

    pub fn status(&self, slot: usize) -> i32 {
        let status = self.status_host(slot);
        unsafe { (&*status).load(Ordering::Acquire) }
    }

    pub fn cpu_ready(&self, slot: usize, expected: i32) -> bool {
        let flag = self.cpu_flag_host(slot);
        unsafe { (&*flag).load(Ordering::Acquire) == expected }
    }

    /// Copy the router slot's host data into normal Rust values.  Call only
    /// after [`wait_router`] succeeded.
    pub fn router_data(&self, slot: usize, used: usize, d: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let ids = unsafe {
            std::slice::from_raw_parts(self.router_ids_host(slot), used).to_vec()
        };
        let probs = unsafe {
            std::slice::from_raw_parts(self.router_probs_host(slot), used).to_vec()
        };
        let latent = unsafe { std::slice::from_raw_parts(self.latent_host(slot), d).to_vec() };
        (ids, probs, latent)
    }
}

/// Detects other programs using much of the host CPU while subtracting swik's
/// own process CPU time.  The controller uses this as a temporary override
/// (all misses to PCIe) without changing its adaptive base share.
pub struct OtherCpuLoad {
    last_time: Instant,
    last_total: u64,
    last_busy: u64,
    last_self: u64,
    ewma: f64,
    contended: bool,
    initialized: bool,
    samples: u64,
}

impl OtherCpuLoad {
    pub fn new() -> Self {
        Self {
            last_time: Instant::now(),
            last_total: 0,
            last_busy: 0,
            last_self: 0,
            ewma: 0.0,
            contended: false,
            initialized: false,
            samples: 0,
        }
    }

    pub fn contended(&self) -> bool {
        self.contended
    }

    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// Read the machine-wide CPU counters at most once per 50 ms and update
    /// the contention state.  Returns the current state.
    pub fn sample(&mut self) -> bool {
        if self.last_time.elapsed() < CONTENTION_SAMPLE {
            return self.contended;
        }
        self.last_time = Instant::now();
        let Some((total, busy)) = read_proc_stat() else {
            return self.contended;
        };
        let Some(own) = read_self_cpu() else {
            return self.contended;
        };
        if !self.initialized {
            self.last_total = total;
            self.last_busy = busy;
            self.last_self = own;
            self.initialized = true;
            return self.contended;
        }
        let dt = total.saturating_sub(self.last_total);
        let db = busy.saturating_sub(self.last_busy);
        let ds = own.saturating_sub(self.last_self);
        self.last_total = total;
        self.last_busy = busy;
        self.last_self = own;
        if dt == 0 {
            return self.contended;
        }
        self.samples += 1;
        // db and ds are CPU-jiffy sums over all CPUs; dt is the capacity
        // (busy + idle) over the interval.  So the ratio is "how much of the
        // whole machine other programs used", not a fraction of busy time.
        let other_busy = db.saturating_sub(ds);
        let ratio = other_busy as f64 / dt as f64;
        self.ewma = if self.samples == 1 {
            ratio
        } else {
            0.5 * self.ewma + 0.5 * ratio
        };
        if !self.contended && self.ewma > 0.45 {
            self.contended = true;
        } else if self.contended && self.ewma < 0.35 {
            self.contended = false;
        }
        self.contended
    }
}

fn parse_proc_stat(text: &str) -> Option<(u64, u64)> {
    let line = text.lines().find(|l| l.starts_with("cpu "))?;
    let vals: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .take(8)
        .map(|v| v.parse().ok())
        .collect::<Option<Vec<_>>>()?;
    if vals.len() < 8 {
        return None;
    }
    let busy = vals[0] + vals[1] + vals[2] + vals[5] + vals[6] + vals[7];
    let total = busy + vals[3] + vals[4];
    Some((total, busy))
}

fn parse_self_cpu(text: &str) -> Option<u64> {
    let close = text.rfind(')')?;
    let rest: Vec<&str> = text[close + 1..].split_whitespace().collect();
    if rest.len() < 13 {
        return None;
    }
    let utime: u64 = rest[11].parse().ok()?;
    let stime: u64 = rest[12].parse().ok()?;
    Some(utime + stime)
}

fn read_proc_stat() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/stat").ok()?;
    parse_proc_stat(&text)
}

fn read_self_cpu() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/stat").ok()?;
    parse_self_cpu(&text)
}

#[cfg(test)]
mod cpu_load_tests {
    use super::*;

    #[test]
    fn proc_stat_parses_busy_and_total() {
        let (total, busy) = parse_proc_stat("cpu  10 2 3 20 4 1 2 1 0 0\n").unwrap();
        assert_eq!(busy, 10 + 2 + 3 + 1 + 2 + 1);
        assert_eq!(total, busy + 20 + 4);
    }

    #[test]
    fn self_stat_skips_the_parenthesized_command() {
        let text = "123 (a b) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14";
        // After the closing ')' the fields are: S(3), 1(4), 2(5), 3(6),
        // 4(7), 5(8), 6(9), 7(10), 8(11), 9(12), 10(13), 11(14), 12(15).
        assert_eq!(parse_self_cpu(text), Some(11 + 12));
    }
}
