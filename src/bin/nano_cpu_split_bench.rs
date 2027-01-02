//! Latency of a few CPU experts with their rows split over the worker pool.
//!
//! One "layer" computes `E` experts for `T` tokens: up rows are split over the
//! workers, then activation and Q8_K quantization, then down rows split over
//! the workers.  Experts cycle through a pool larger than the L3 cache, so the
//! weights come from RAM as they would for a missed expert.  Random weights:
//! this measures speed, not answers.
//!
//! Usage: `nano_cpu_split_bench [--threads N] [--tokens T] [--experts 1,2,3,5]
//! [--reps N] [--chunk ROWS]`.

use std::cell::UnsafeCell;
use std::time::Instant;

use swik::gguf::GgmlType;
use swik::nano::expert::activation::relu_sqr;
use swik::nano::expert::kernels::{dot_row, MAX_TOKENS};
use swik::nano::expert::pool::{ExpertPool, WorkItem};
use swik::nano::expert::CpuKernel;
use swik::nano::quant::{quantize_q8k, Q8KBlock, QK_K};

const D: usize = 768;
const F: usize = 4096;
const POOL: usize = 96;
const DTYPE: GgmlType = GgmlType::IQ2S;

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn random_matrix(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let bs = DTYPE.type_size_bytes();
    let n_blocks = cols / QK_K;
    let mut out = vec![0u8; rows * n_blocks * bs];
    let mut state = seed;
    for chunk in out.chunks_mut(8) {
        let v = next_u64(&mut state).to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
    for b in 0..rows * n_blocks {
        out[b * bs] = 0x00;
        out[b * bs + 1] = 0x3c;
    }
    out
}

struct Shared<T>(UnsafeCell<T>);
// SAFETY: tasks write disjoint rows; the pool joins before the owner reads.
unsafe impl<T> Sync for Shared<T> {}

struct Rows<'a> {
    /// Expert matrices, input Q8_K rows and output of each expert.
    mats: &'a [&'a [u8]],
    q8: &'a [Vec<Q8KBlock>],
    out: &'a [Shared<Vec<f32>>],
    expert: usize,
    rows: std::ops::Range<usize>,
    /// Output length per token (F for up, D for down) and input blocks.
    width: usize,
    blocks: usize,
    tokens: usize,
}

impl WorkItem for Rows<'_> {
    fn run(&self, _worker: usize) {
        let row_bytes = self.blocks * DTYPE.type_size_bytes();
        let mat = self.mats[self.expert];
        // SAFETY: see `Shared`.
        let out = unsafe { &mut *self.out[self.expert].0.get() };
        let mut tmp = [0.0f32; MAX_TOKENS];
        for r in self.rows.clone() {
            let row = &mat[r * row_bytes..(r + 1) * row_bytes];
            dot_row(CpuKernel::Avx2, DTYPE, row, &self.q8[self.expert], self.blocks, self.tokens, &mut tmp)
                .unwrap();
            for t in 0..self.tokens {
                out[t * self.width + r] = tmp[t];
            }
        }
    }
}

fn parse_list(v: &str) -> Vec<usize> {
    v.split(',').map(|s| s.trim().parse().expect("bad number")).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone());
    let threads: usize = opt("--threads").map_or(11, |v| v.parse().unwrap());
    let tokens: usize = opt("--tokens").map_or(2, |v| v.parse().unwrap());
    let experts = opt("--experts").map_or(vec![1, 2, 3, 5], |v| parse_list(&v));
    let reps: usize = opt("--reps").map_or(200, |v| v.parse().unwrap());
    let chunk: usize = opt("--chunk").map_or(64, |v| v.parse().unwrap());
    assert!(tokens >= 1 && tokens <= MAX_TOKENS);

    let pool = ExpertPool::new(threads).expect("pool");
    let ups: Vec<Vec<u8>> = (0..POOL).map(|e| random_matrix(F, D, 11 + e as u64)).collect();
    let downs: Vec<Vec<u8>> = (0..POOL).map(|e| random_matrix(D, F, 777 + e as u64)).collect();
    let mut state = 5u64;
    let latent: Vec<f32> = (0..tokens * D)
        .map(|_| (next_u64(&mut state) % 2_000_000) as f32 / 1_000_000.0 - 1.0)
        .collect();
    let q8_latent = quantize_q8k(&latent).unwrap();
    let expert_bytes = ups[0].len() + downs[0].len();
    println!(
        "[split-bench] threads={threads} pinned={} tokens={tokens} chunk={chunk} expert_bytes={expert_bytes} pool={POOL}",
        pool.pinned()
    );
    let mut next = 0usize;
    for &e in &experts {
        let mut times = Vec::with_capacity(reps);
        for rep in 0..reps + 10 {
            let ids: Vec<usize> = (0..e).map(|i| (next + i) % POOL).collect();
            next = (next + e) % POOL;
            let started = Instant::now();
            // Up rows.
            let up_mats: Vec<&[u8]> = ids.iter().map(|&i| ups[i].as_slice()).collect();
            let q8s: Vec<Vec<Q8KBlock>> = (0..e).map(|_| q8_latent.clone()).collect();
            let up_out: Vec<Shared<Vec<f32>>> =
                (0..e).map(|_| Shared(UnsafeCell::new(vec![0.0f32; tokens * F]))).collect();
            let mut tasks = Vec::new();
            for x in 0..e {
                for start in (0..F).step_by(chunk) {
                    tasks.push(Rows {
                        mats: &up_mats,
                        q8: &q8s,
                        out: &up_out,
                        expert: x,
                        rows: start..(start + chunk).min(F),
                        width: F,
                        blocks: D / QK_K,
                        tokens,
                    });
                }
            }
            pool.run(&tasks).unwrap();
            drop(tasks);
            // Activation and Q8_K.
            let act_q8: Vec<Vec<Q8KBlock>> = up_out
                .into_iter()
                .map(|s| {
                    let mut v = s.0.into_inner();
                    for x in v.iter_mut() {
                        *x = relu_sqr(*x);
                    }
                    quantize_q8k(&v).unwrap()
                })
                .collect();
            // Down rows.
            let down_mats: Vec<&[u8]> = ids.iter().map(|&i| downs[i].as_slice()).collect();
            let down_out: Vec<Shared<Vec<f32>>> =
                (0..e).map(|_| Shared(UnsafeCell::new(vec![0.0f32; tokens * D]))).collect();
            let mut tasks = Vec::new();
            let down_chunk = (chunk / 2).max(8);
            for x in 0..e {
                for start in (0..D).step_by(down_chunk) {
                    tasks.push(Rows {
                        mats: &down_mats,
                        q8: &act_q8,
                        out: &down_out,
                        expert: x,
                        rows: start..(start + down_chunk).min(D),
                        width: D,
                        blocks: F / QK_K,
                        tokens,
                    });
                }
            }
            pool.run(&tasks).unwrap();
            drop(tasks);
            let secs = started.elapsed().as_secs_f64();
            std::hint::black_box(&down_out);
            if rep >= 10 {
                times.push(secs);
            }
        }
        times.sort_by(f64::total_cmp);
        let p = |q: f64| times[((times.len() - 1) as f64 * q) as usize] * 1e6;
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "[split-bench] experts={e} tokens={tokens} mean_us={:.1} p50_us={:.1} p90_us={:.1} gbs={:.2}",
            mean * 1e6,
            p(0.5),
            p(0.9),
            (e * expert_bytes) as f64 / mean / 1e9
        );
    }
}
