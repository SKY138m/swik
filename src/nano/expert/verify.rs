//! CPU share of the missed experts of a speculative verify batch.
//!
//! A missed expert that would not stay in VRAM costs a PCIe copy that is used
//! once.  Computing some of them on the CPU meanwhile shortens the copy queue.
//!
//! [`VerifyCpu::start`] hands the work to a helper thread, which waits for the
//! latent rows and runs the worker pool while the caller goes on queueing GPU
//! work; [`VerifyCpu::finish`] collects it.  The helper sleeps between jobs.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::gguf::GgmlType;
use crate::nano::expert::kernels::MAX_TOKENS;
use crate::nano::expert::pool::{ExpertPool, WorkItem};
use crate::nano::expert::{expert_forward, CpuKernel};

/// One missed expert and the batch entries that selected it.
pub struct CpuMiss<'a> {
    pub up: &'a [u8],
    pub down: &'a [u8],
    /// Row in the latent batch and row in the output, per entry.
    pub items: Vec<(usize, usize)>,
}

/// Shape and formats of a layer's experts.
#[derive(Clone, Copy)]
pub struct ExpertShape {
    pub up_dtype: GgmlType,
    pub down_dtype: GgmlType,
    pub d: usize,
    pub f: usize,
}

/// Up to [`MAX_TOKENS`] entries of one expert.
struct Task<'a> {
    kernel: CpuKernel,
    shape: ExpertShape,
    miss: &'a CpuMiss<'a>,
    items: &'a [(usize, usize)],
    latent: &'a [f32],
    done: Mutex<Result<Vec<f32>, String>>,
}

impl WorkItem for Task<'_> {
    fn run(&self, _worker: usize) {
        let ExpertShape { up_dtype, down_dtype, d, f } = self.shape;
        let mut latent = Vec::with_capacity(self.items.len() * d);
        for &(row, _) in self.items {
            latent.extend_from_slice(&self.latent[row * d..(row + 1) * d]);
        }
        let mut out = vec![0.0f32; latent.len()];
        let result = expert_forward(
            self.kernel,
            up_dtype,
            down_dtype,
            d,
            f,
            self.miss.up,
            self.miss.down,
            None,
            &latent,
            self.items.len(),
            None,
            &mut out,
        );
        if let Ok(mut done) = self.done.lock() {
            *done = result.map(|()| out);
        }
    }
}

/// Compute `misses` on `pool`; row `r` of `out` receives the entries whose
/// output row is `r`.  Returns the number of rounds of tasks.
fn compute(
    kernel: CpuKernel,
    pool: &ExpertPool,
    threads: usize,
    shape: ExpertShape,
    misses: &[CpuMiss<'_>],
    latent: &[f32],
    out: &mut [f32],
) -> Result<usize, String> {
    let tasks: Vec<Task<'_>> = misses
        .iter()
        .flat_map(|miss| miss.items.chunks(MAX_TOKENS).map(move |items| (miss, items)))
        .map(|(miss, items)| Task {
            kernel,
            shape,
            miss,
            items,
            latent,
            done: Mutex::new(Err("CPU expert was not computed".into())),
        })
        .collect();
    pool.run(&tasks)?;
    let d = shape.d;
    let rounds = tasks.len().div_ceil(threads);
    for task in tasks {
        let rows = task.done.into_inner().map_err(|_| "CPU expert worker panicked")??;
        for (&(_, to), row) in task.items.iter().zip(rows.chunks_exact(d)) {
            out[to * d..(to + 1) * d].copy_from_slice(row);
        }
    }
    Ok(rounds)
}

/// Where the helper finds the latent rows: host memory that a GPU kernel
/// fills, then sets `*flag` to `want` with release order.
#[derive(Clone, Copy)]
pub struct LatentMail {
    pub flag: *const u32,
    pub want: u32,
    pub rows: *const f32,
    pub len: usize,
}

/// One expert of an asynchronous job, by address.
struct RawMiss {
    up: (*const u8, usize),
    down: (*const u8, usize),
    items: Vec<(usize, usize)>,
}

/// (compute seconds, rounds) or the error.
type JobResult = Result<(f64, usize), String>;

struct Job {
    shape: ExpertShape,
    misses: Vec<RawMiss>,
    latent: LatentMail,
    out: (*mut f32, usize),
    cancel: Arc<AtomicBool>,
    done: SyncSender<JobResult>,
}

// SAFETY: the addresses stay valid until the job's ticket has received its
// result (`CpuTicket::wait` or its drop), and only the helper touches `out`
// in the meantime.
unsafe impl Send for Job {}

/// Longest wait for the latent rows before the helper gives up.
const LATENT_TIMEOUT: Duration = Duration::from_secs(10);

fn run_job(kernel: CpuKernel, pool: &ExpertPool, threads: usize, job: &Job) -> JobResult {
    // SAFETY: see `Job`; the flag is a u32 in pinned host memory.
    let flag = unsafe { AtomicU32::from_ptr(job.latent.flag as *mut u32) };
    let deadline = Instant::now() + LATENT_TIMEOUT;
    let mut spins = 0u32;
    while flag.load(Ordering::Acquire) != job.latent.want {
        if job.cancel.load(Ordering::Acquire) {
            return Err("CPU experts were cancelled".into());
        }
        spins = spins.wrapping_add(1);
        if spins % 1024 == 0 && Instant::now() > deadline {
            return Err("the latent rows for the CPU experts never arrived".into());
        }
        std::hint::spin_loop();
    }
    let started = Instant::now();
    // SAFETY: see `Job`; the acquire load above orders the reads of the rows.
    let latent = unsafe { std::slice::from_raw_parts(job.latent.rows, job.latent.len) };
    let out = unsafe { std::slice::from_raw_parts_mut(job.out.0, job.out.1) };
    let misses: Vec<CpuMiss<'_>> = job
        .misses
        .iter()
        .map(|m| CpuMiss {
            up: unsafe { std::slice::from_raw_parts(m.up.0, m.up.1) },
            down: unsafe { std::slice::from_raw_parts(m.down.0, m.down.1) },
            items: m.items.clone(),
        })
        .collect();
    let rounds = compute(kernel, pool, threads, job.shape, &misses, latent, out)?;
    Ok((started.elapsed().as_secs_f64(), rounds))
}

struct Helper {
    jobs: Option<Sender<Job>>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for Helper {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// A job handed to the helper.  Dropping it before [`VerifyCpu::finish`]
/// cancels the job and waits until the helper no longer reads its memory.
pub struct CpuTicket {
    cancel: Arc<AtomicBool>,
    done: Option<Receiver<JobResult>>,
    misses: usize,
}

impl CpuTicket {
    fn wait(&mut self) -> JobResult {
        let done = self.done.take().ok_or("CPU experts were already collected")?;
        done.recv().map_err(|_| "the CPU expert helper stopped".to_string())?
    }
}

impl Drop for CpuTicket {
    fn drop(&mut self) {
        if let Some(done) = self.done.take() {
            self.cancel.store(true, Ordering::Release);
            let _ = done.recv();
        }
    }
}

/// Worker pool and the measured speeds that decide the split.
pub struct VerifyCpu {
    kernel: CpuKernel,
    pool: Arc<ExpertPool>,
    threads: usize,
    copy_bytes_s: f64,
    /// Seconds in which every worker finishes one task; 0 before the first.
    round_s: f64,
    pub computed: u64,
    helper: Option<Helper>,
}

impl VerifyCpu {
    pub fn new(kernel: CpuKernel, pool: Arc<ExpertPool>, threads: usize, copy_bytes_s: f64) -> Self {
        Self {
            kernel,
            pool,
            threads: threads.max(1),
            copy_bytes_s,
            round_s: 0.0,
            computed: 0,
            helper: None,
        }
    }

    fn note_rounds(&mut self, seconds: f64, rounds: usize, misses: usize) {
        if rounds > 0 {
            let s = seconds / rounds as f64;
            self.round_s = if self.round_s == 0.0 { s } else { 0.9 * self.round_s + 0.1 * s };
        }
        self.computed += misses as u64;
    }

    fn helper(&mut self) -> Result<&Sender<Job>, String> {
        if self.helper.is_none() {
            let (jobs, queue) = mpsc::channel::<Job>();
            let (kernel, pool, threads) = (self.kernel, self.pool.clone(), self.threads);
            let handle = std::thread::Builder::new()
                .name("cpu-experts".into())
                .spawn(move || {
                    // Sleeps in recv() between jobs.
                    while let Ok(job) = queue.recv() {
                        let result = run_job(kernel, &pool, threads, &job);
                        let _ = job.done.send(result);
                    }
                })
                .map_err(|e| format!("CPU expert helper: {e}"))?;
            self.helper = Some(Helper { jobs: Some(jobs), handle: Some(handle) });
        }
        self.helper
            .as_ref()
            .and_then(|h| h.jobs.as_ref())
            .ok_or_else(|| "CPU expert helper is gone".to_string())
    }

    /// Start `misses` on the helper thread.  It waits for `latent` to arrive,
    /// then fills `out` as [`Self::run`] does.
    ///
    /// # Safety
    ///
    /// The expert bytes, `latent.rows`, `latent.flag` and `out` must stay valid
    /// and `out` untouched by anyone else until the ticket has been passed to
    /// [`Self::finish`] or dropped.
    pub unsafe fn start(
        &mut self,
        shape: ExpertShape,
        misses: &[CpuMiss<'_>],
        latent: LatentMail,
        out: (*mut f32, usize),
    ) -> Result<CpuTicket, String> {
        let cancel = Arc::new(AtomicBool::new(false));
        let (done, result) = mpsc::sync_channel(1);
        let job = Job {
            shape,
            misses: misses
                .iter()
                .map(|m| RawMiss {
                    up: (m.up.as_ptr(), m.up.len()),
                    down: (m.down.as_ptr(), m.down.len()),
                    items: m.items.clone(),
                })
                .collect(),
            latent,
            out,
            cancel: cancel.clone(),
            done,
        };
        self.helper()?
            .send(job)
            .map_err(|_| "the CPU expert helper stopped".to_string())?;
        Ok(CpuTicket { cancel, done: Some(result), misses: misses.len() })
    }

    /// Wait for a job of [`Self::start`].  Only its compute time counts toward
    /// the speed that decides the split.
    pub fn finish(&mut self, mut ticket: CpuTicket) -> Result<(), String> {
        let (seconds, rounds) = ticket.wait()?;
        self.note_rounds(seconds, rounds, ticket.misses);
        Ok(())
    }

    /// How many of the misses the CPU takes.  `entries` holds the entry counts
    /// of those it may take, in the order they are taken, `copies` counts all
    /// RAM misses, and each copy moves `bytes`.
    pub fn share(&mut self, entries: &[usize], copies: usize, bytes: usize) -> usize {
        if self.round_s == 0.0 {
            // One round of work gives the first measurement.
            return entries.len().min(copies / 2).min(self.threads);
        }
        let copy_s = bytes as f64 / self.copy_bytes_s;
        let mut best = (copies as f64 * copy_s, 0);
        let mut tasks = 0usize;
        for (i, n) in entries.iter().enumerate() {
            tasks += n.div_ceil(MAX_TOKENS);
            let cpu_s = tasks.div_ceil(self.threads) as f64 * self.round_s;
            let time = cpu_s.max((copies - (i + 1).min(copies)) as f64 * copy_s);
            if time < best.0 {
                best = (time, i + 1);
            }
        }
        if best.1 == 0 {
            // Try again some time after a busy CPU made it look slow.
            self.round_s *= 0.999;
        }
        best.1
    }

    /// Compute `misses` from the latent rows; row `r` of `out` receives the
    /// entries whose output row is `r`.
    pub fn run(
        &mut self,
        shape: ExpertShape,
        misses: &[CpuMiss<'_>],
        latent: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let started = Instant::now();
        let rounds = compute(self.kernel, &self.pool, self.threads, shape, misses, latent, out)?;
        self.note_rounds(started.elapsed().as_secs_f64(), rounds, misses.len());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu(threads: usize) -> VerifyCpu {
        let pool = Arc::new(ExpertPool::new(1).unwrap());
        VerifyCpu::new(CpuKernel::fastest_available(), pool, threads, 10e9)
    }

    #[test]
    fn share_balances_both_sides() {
        let mut c = cpu(4);
        assert_eq!(c.share(&[1; 10], 10, 1_000_000), 4);
        assert_eq!(c.share(&[1; 10], 1, 1_000_000), 0);
        // A copy takes 0.1 ms and four tasks take 0.31 ms.
        c.round_s = 0.31e-3;
        assert_eq!(c.share(&[1; 10], 10, 1_000_000), 4);
        assert_eq!(c.share(&[1; 2], 10, 1_000_000), 2);
        // Eight entries of one expert are two tasks.
        assert_eq!(c.share(&[8; 5], 10, 1_000_000), 4);
        assert_eq!(c.share(&[], 10, 1_000_000), 0);
        c.round_s = 5e-3;
        assert_eq!(c.share(&[1; 10], 10, 1_000_000), 0);
        assert!(c.round_s < 5e-3);
    }

    #[test]
    fn rows_match_single_expert_calls() {
        let shape = ExpertShape {
            up_dtype: GgmlType::IQ2S,
            down_dtype: GgmlType::IQ2S,
            d: 256,
            f: 256,
        };
        // A block starts with its scale, here 1.0 as f16.
        let bytes = 256 * shape.up_dtype.type_size_bytes();
        let weights = |seed: usize| -> Vec<u8> {
            let size = shape.up_dtype.type_size_bytes();
            (0..bytes)
                .map(|i| match i % size {
                    0 => 0,
                    1 => 0x3c,
                    k => (k * 31 + i / size * 7 + seed) as u8,
                })
                .collect()
        };
        let (up, down) = (weights(1), weights(2));
        let latent: Vec<f32> = (0..6 * 256).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let miss = CpuMiss {
            up: &up,
            down: &down,
            items: (0..6).map(|t| (t, 6 - t)).collect(),
        };
        let mut c = cpu(1);
        let mut out = vec![7.0f32; 7 * 256];
        c.run(shape, &[miss], &latent, &mut out).unwrap();
        assert!(out[..256].iter().all(|&v| v == 7.0));
        assert!(c.round_s > 0.0 && c.computed == 1);
        for t in 0..6 {
            let mut want = vec![0.0f32; 256];
            expert_forward(
                c.kernel, shape.up_dtype, shape.down_dtype, 256, 256, &up, &down, None,
                &latent[t * 256..(t + 1) * 256], 1, None, &mut want,
            )
            .unwrap();
            assert!(want.iter().any(|&v| v != 0.0));
            assert_eq!(out[(6 - t) * 256..(7 - t) * 256], want);
        }
    }
}
