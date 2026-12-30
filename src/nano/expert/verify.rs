//! CPU share of the missed experts of a speculative verify batch.
//!
//! A missed expert that would not stay in VRAM costs a PCIe copy that is used
//! once.  Computing some of them on the CPU meanwhile shortens the copy queue.

use std::sync::{Arc, Mutex};
use std::time::Instant;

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

/// Worker pool and the measured speeds that decide the split.
pub struct VerifyCpu {
    kernel: CpuKernel,
    pool: Arc<ExpertPool>,
    threads: usize,
    copy_bytes_s: f64,
    /// Seconds in which every worker finishes one task; 0 before the first.
    round_s: f64,
    pub computed: u64,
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
        }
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
        let tasks: Vec<Task<'_>> = misses
            .iter()
            .flat_map(|miss| miss.items.chunks(MAX_TOKENS).map(move |items| (miss, items)))
            .map(|(miss, items)| Task {
                kernel: self.kernel,
                shape,
                miss,
                items,
                latent,
                done: Mutex::new(Err("CPU expert was not computed".into())),
            })
            .collect();
        self.pool.run(&tasks)?;
        let d = shape.d;
        let rounds = tasks.len().div_ceil(self.threads);
        for task in tasks {
            let rows = task.done.into_inner().map_err(|_| "CPU expert worker panicked")??;
            for (&(_, to), row) in task.items.iter().zip(rows.chunks_exact(d)) {
                out[to * d..(to + 1) * d].copy_from_slice(row);
            }
        }
        if rounds > 0 {
            let s = started.elapsed().as_secs_f64() / rounds as f64;
            self.round_s = if self.round_s == 0.0 { s } else { 0.9 * self.round_s + 0.1 * s };
        }
        self.computed += misses.len() as u64;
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
