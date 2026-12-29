//! CPU MoE expert throughput benchmark.
//!
//! Measures the AVX2 expert kernels and the worker pool on deterministic
//! random weights (the benchmark is about speed, not model answers):
//!
//! * `full`  - `expert_forward` per expert (up + activation + Q8_K quantize +
//!             down) using one whole expert per [`WorkItem`], 1..=4 tokens.
//! * `dot`   - `kernels::dot_row` for every row of the up and down matrices
//!             with pre-quantized dense Q8_K inputs, isolating weight
//!             decode+dot from activation/quantization.
//! * `copy`  - down matrix (768x4096): original `dot_row` per row vs the
//!             unpacked column-major `dot_rows_unpacked` copy, for a dense and
//!             a ~84%-zero-column Q8_K activation (1 token), including a
//!             bitwise comparison and the full-thread aggregate.
//!
//! Output is a compact machine-readable line per measurement (e.g.
//! `full format=IQ2_S threads=11 tokens=1 gbs=... us_per_expert=...`) plus
//! human-readable matrices.  Only this binary is benchmark code; the expert
//! library modules are used as-is.
//!
//! Usage: `nano_cpu_expert_bench [--formats F1,F2,...]
//! [--threads 1,2,4,6,8,11] [--tokens 1,2,3,4] [--experts 64] [--reps 3]
//! [--only full|dot|copy]`.

use std::cell::UnsafeCell;
use std::hint::black_box;
use std::time::Instant;

use swik::gguf::GgmlType;
use swik::nano::expert::copy::{build_unpacked_down, dot_rows_unpacked, unpacked_down_bytes};
use swik::nano::expert::kernels::{dot_row, MAX_TOKENS};
use swik::nano::expert::pool::{CpuTopology, ExpertPool, WorkItem};
use swik::nano::expert::{expert_forward, CpuKernel};
use swik::nano::quant::{quantize_q8k, Q8KBlock, QK_K};

/// Latent width of the Mistral 5 Nano experts.
const D: usize = 768;
/// Expert width (up rows / down columns).
const F: usize = 4096;
/// Up matrix blocks per row: 768 / 256.
const UP_BLOCKS: usize = D / QK_K;
/// Down matrix blocks per row: 4096 / 256.
const DOWN_BLOCKS: usize = F / QK_K;
/// The benchmark targets the AVX2 kernel; AVX-512 is not required.
const KERNEL: CpuKernel = CpuKernel::Avx2;

/// Name/type pairs for the six expert formats, in report order.
const FORMATS: [(&str, GgmlType); 6] = [
    ("IQ1_M", GgmlType::IQ1M),
    ("IQ2_XXS", GgmlType::IQ2XXS),
    ("IQ2_XS", GgmlType::IQ2XS),
    ("IQ2_S", GgmlType::IQ2S),
    ("IQ3_XXS", GgmlType::IQ3XXS),
    ("IQ3_S", GgmlType::IQ3S),
];

const DEFAULT_THREADS: &[usize] = &[1, 2, 3, 4, 6, 8, 9, 10, 11, 12];
const DEFAULT_TOKENS: &[usize] = &[1, 2, 3, 4];
const DEFAULT_EXPERTS: usize = 64;
const DEFAULT_REPS: usize = 3;

// ---------------------------------------------------------------------------
// Deterministic inputs
// ---------------------------------------------------------------------------

/// SplitMix64 step, the same generator style as the expert kernel tests.
#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fill `buf` with deterministic pseudo-random bytes (8 bytes per draw).
fn fill_random(buf: &mut [u8], state: &mut u64) {
    let mut chunks = buf.chunks_exact_mut(8);
    for chunk in &mut chunks {
        let v = next_u64(state).to_le_bytes();
        chunk.copy_from_slice(&v);
    }
    let rest = chunks.into_remainder();
    if !rest.is_empty() {
        let v = next_u64(state).to_le_bytes();
        rest.copy_from_slice(&v[..rest.len()]);
    }
}

/// Make the per-block `d` finite, exactly like the kernel/forward test helpers.
///
/// IQ2/IQ3 formats store `d` as f16 at bytes 0..2: 1.0 is 0x3c00 -> `00 3c`.
/// IQ1_M packs its block scale in the high nibbles of bytes 49/51/53/55; force
/// those to the 0x3c00 pattern (byte 49 high nibble 3, byte 51 high nibble c,
/// bytes 53/55 high nibble 0).
fn set_finite_block_scale(dtype: GgmlType, block: &mut [u8]) {
    if dtype == GgmlType::IQ1M {
        block[49] = (block[49] & 0x0f) | 0x30;
        block[51] = (block[51] & 0x0f) | 0xc0;
        block[53] &= 0x0f;
        block[55] &= 0x0f;
    } else {
        block[0] = 0x00;
        block[1] = 0x3c;
    }
}

/// One random packed matrix of `rows` rows x `cols` columns in `dtype`.
fn random_matrix(dtype: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let block_bytes = dtype.type_size_bytes();
    let n_blocks = cols / QK_K;
    let row_bytes = n_blocks * block_bytes;
    let mut out = vec![0u8; rows * row_bytes];
    let mut state = seed;
    fill_random(&mut out, &mut state);
    for row in 0..rows {
        for b in 0..n_blocks {
            let base = (row * n_blocks + b) * block_bytes;
            set_finite_block_scale(dtype, &mut out[base..base + block_bytes]);
        }
    }
    out
}

/// One distinct up (optionally) and down matrix per expert.
struct ExpertMat {
    up: Vec<u8>,
    down: Vec<u8>,
}

fn generate_experts(dtype: GgmlType, experts: usize, need_up: bool, seed: u64) -> Vec<ExpertMat> {
    let mut mats = Vec::with_capacity(experts);
    for expert in 0..experts {
        let mut state = seed ^ (expert as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        state = next_u64(&mut state);
        let up_seed = next_u64(&mut state);
        let down_seed = next_u64(&mut state);
        let up = if need_up {
            random_matrix(dtype, F, D, up_seed)
        } else {
            Vec::new()
        };
        let down = random_matrix(dtype, D, F, down_seed);
        mats.push(ExpertMat { up, down });
    }
    mats
}

/// Deterministic latent in [-1.5, 1.5], token-major.
fn make_latent(tokens: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..tokens * d)
        .map(|_| {
            let r = (next_u64(&mut state) % 2_000_000) as f32 / 1_000_000.0 - 1.0;
            r * 1.5
        })
        .collect()
}

/// Dense Q8_K input: `tokens * blocks_per_token` blocks of uniform random f32
/// values in [-0.75, 0.75], each quantized independently (same distribution
/// as the kernel tests' `q8_blocks` helper with `zero_groups = false`).
fn dense_q8(tokens: usize, blocks_per_token: usize, seed: u64) -> Vec<Q8KBlock> {
    let mut state = seed;
    let mut out = Vec::with_capacity(tokens * blocks_per_token);
    for _ in 0..tokens * blocks_per_token {
        let mut x = [0.0f32; QK_K];
        for v in &mut x {
            let r = (next_u64(&mut state) % 2_000_000) as f32 / 1_000_000.0 - 1.0;
            *v = r * 0.75;
        }
        out.extend(quantize_q8k(&x).unwrap());
    }
    out
}

/// Dense Q8_K input for the down projection, returning the blocks and the
/// number of exactly-zero q values (to show the input really is dense).
fn dense_q8_token(cols: usize, seed: u64) -> (Vec<Q8KBlock>, usize, usize) {
    let blocks = dense_q8(1, cols / QK_K, seed);
    let zero = blocks
        .iter()
        .map(|b| b.qs.iter().filter(|&&q| q == 0).count())
        .sum();
    let total = blocks.len() * QK_K;
    (blocks, zero, total)
}

/// One-token Q8_K activation for the down projection with a deterministic
/// random zero-column mask: each of the `cols` columns is zero with
/// probability `zero_percent` percent, otherwise uniform in [-0.75, 0.75].
///
/// Returns the blocks, the number of zero q values after quantization and the
/// total number of columns.
fn sparse_q8_token(
    cols: usize,
    zero_percent: u64,
    seed: u64,
) -> (Vec<Q8KBlock>, usize, usize) {
    let mut state = seed;
    let mut out = Vec::with_capacity(cols / QK_K);
    let mut zero = 0usize;
    let mut total = 0usize;
    for _ in 0..cols / QK_K {
        let mut x = [0.0f32; QK_K];
        loop {
            let mut any = false;
            for v in &mut x {
                if next_u64(&mut state) % 100 < zero_percent {
                    *v = 0.0;
                } else {
                    let r = (next_u64(&mut state) % 2_000_000) as f32 / 1_000_000.0 - 1.0;
                    *v = r * 0.75;
                    any = true;
                }
            }
            if any {
                break;
            }
        }
        let blocks = quantize_q8k(&x).unwrap();
        total += blocks.len() * QK_K;
        for b in &blocks {
            zero += b.qs.iter().filter(|&&q| q == 0).count();
        }
        out.extend(blocks);
    }
    (out, zero, total)
}

// ---------------------------------------------------------------------------
// Full-expert work items
// ---------------------------------------------------------------------------

/// One expert per work item: the pool claims whole items and work-steals
/// across experts.  `out` is a per-task scratch buffer touched only by the
/// worker that runs this item, so no output synchronization is needed.
struct FullTask<'a> {
    dtype: GgmlType,
    up: &'a [u8],
    down: &'a [u8],
    latent: &'a [f32],
    tokens: usize,
    out: UnsafeCell<Vec<f32>>,
}

// SAFETY: every field is shareable (`&[u8]`, `&[f32]`, `usize`, enum) except
// `out`, which the pool touches only while its owning item is being executed;
// an item is claimed by at most one worker per `ExpertPool::run`, and `run`
// blocks until all items finish before the same tasks are run again.
unsafe impl Sync for FullTask<'_> {}

impl WorkItem for FullTask<'_> {
    fn run(&self, _worker: usize) {
        // SAFETY: see the `Sync` impl above; no other worker accesses this
        // task's output while it runs, and the benchmark is single-threaded
        // between `ExpertPool::run` calls.
        let out = unsafe { &mut *self.out.get() };
        expert_forward(
            KERNEL,
            self.dtype,
            self.dtype,
            D,
            F,
            self.up,
            self.down,
            None,
            self.latent,
            self.tokens,
            None,
            out,
        )
        .expect("expert_forward failed");
    }
}

// ---------------------------------------------------------------------------
// Dot-only work items
// ---------------------------------------------------------------------------

/// Dot-only work item: every row of up (3 blocks) and down (16 blocks)
/// against pre-quantized Q8_K inputs; one expert per item.
struct DotTask<'a> {
    dtype: GgmlType,
    up: &'a [u8],
    down: &'a [u8],
    q8_up: &'a [Q8KBlock],
    q8_down: &'a [Q8KBlock],
    tokens: usize,
    /// Per-task sink so the dot results cannot be optimized away.
    sink: UnsafeCell<f32>,
}

// SAFETY: same reasoning as `FullTask`; `sink` is per-item and only updated by
// the worker executing the item.
unsafe impl Sync for DotTask<'_> {}

impl WorkItem for DotTask<'_> {
    fn run(&self, _worker: usize) {
        let block_bytes = self.dtype.type_size_bytes();
        let up_row_bytes = UP_BLOCKS * block_bytes;
        let down_row_bytes = DOWN_BLOCKS * block_bytes;
        let mut tmp = [0.0f32; MAX_TOKENS];
        for r in 0..F {
            let row = &self.up[r * up_row_bytes..(r + 1) * up_row_bytes];
            dot_row(
                KERNEL,
                self.dtype,
                row,
                self.q8_up,
                UP_BLOCKS,
                self.tokens,
                &mut tmp,
            )
            .expect("up dot_row failed");
        }
        for r in 0..D {
            let row = &self.down[r * down_row_bytes..(r + 1) * down_row_bytes];
            dot_row(
                KERNEL,
                self.dtype,
                row,
                self.q8_down,
                DOWN_BLOCKS,
                self.tokens,
                &mut tmp,
            )
            .expect("down dot_row failed");
        }
        // SAFETY: per-item sink, single worker per item (see `Sync` impl).
        let sink = unsafe { &mut *self.sink.get() };
        *sink += tmp[0];
    }
}

// ---------------------------------------------------------------------------
// Down-projection original/copy comparison
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyMode {
    Orig,
    Copy,
}

impl CopyMode {
    fn name(self) -> &'static str {
        match self {
            CopyMode::Orig => "orig",
            CopyMode::Copy => "copy",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputKind {
    Dense,
    Sparse,
}

impl InputKind {
    fn name(self) -> &'static str {
        match self {
            InputKind::Dense => "dense",
            InputKind::Sparse => "sparse",
        }
    }
}

/// Compute all `D` down rows with the original packed kernel, one `dot_row`
/// per row (16 blocks, 1 token).
fn down_dot_orig(dtype: GgmlType, down: &[u8], q8: &[Q8KBlock], out: &mut [f32]) {
    let row_bytes = DOWN_BLOCKS * dtype.type_size_bytes();
    for r in 0..D {
        let row = &down[r * row_bytes..(r + 1) * row_bytes];
        dot_row(KERNEL, dtype, row, q8, DOWN_BLOCKS, 1, &mut out[r..r + 1])
            .expect("down dot_row failed");
    }
}

/// Compute all `D` down rows from the unpacked column-major copy.
fn down_dot_copy(dtype: GgmlType, copy: &[u8], q8: &[Q8KBlock], out: &mut [f32]) {
    dot_rows_unpacked(KERNEL, dtype, D, F, copy, q8, 1, out).expect("dot_rows_unpacked failed");
}

/// One down matrix per work item for the full-thread copy comparison.
struct CopyTask<'a> {
    dtype: GgmlType,
    mode: CopyMode,
    down: &'a [u8],
    copy: &'a [u8],
    q8: &'a [Q8KBlock],
    out: UnsafeCell<Vec<f32>>,
}

// SAFETY: same reasoning as `FullTask`; `out` is per-item scratch.
unsafe impl Sync for CopyTask<'_> {}

impl WorkItem for CopyTask<'_> {
    fn run(&self, _worker: usize) {
        // SAFETY: per-item output buffer (see `Sync` impl).
        let out = unsafe { &mut *self.out.get() };
        match self.mode {
            CopyMode::Orig => down_dot_orig(self.dtype, self.down, self.q8, out),
            CopyMode::Copy => down_dot_copy(self.dtype, self.copy, self.q8, out),
        }
    }
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Only {
    Full,
    Dot,
    Copy,
    All,
}

impl Only {
    fn full(self) -> bool {
        matches!(self, Only::Full | Only::All)
    }
    fn dot(self) -> bool {
        matches!(self, Only::Dot | Only::All)
    }
    fn copy(self) -> bool {
        matches!(self, Only::Copy | Only::All)
    }
}

struct Config {
    formats: Vec<(&'static str, GgmlType)>,
    threads: Vec<usize>,
    tokens: Vec<usize>,
    experts: usize,
    reps: usize,
    only: Only,
}

fn print_usage() {
    eprintln!(
        "Usage: nano_cpu_expert_bench [--formats F1,F2,...] [--threads 1,2,4,6,8,11]\n\
         \x20                          [--tokens 1,2,3,4] [--experts 64] [--reps 3]\n\
         \x20                          [--only full|dot|copy]\n\
         Formats: IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S\n\
         Default: all six formats, threads 1,2,3,4,6,8,9,10,11,12, tokens 1..=4,\n\
         64 experts, 3 best-of reps after one warmup, all three tables."
    );
}

fn parse_formats(text: &str) -> Result<Vec<(&'static str, GgmlType)>, String> {
    let mut out: Vec<(&'static str, GgmlType)> = Vec::new();
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let key: String = part
            .chars()
            .filter(|c| *c != '_' && *c != '-' && *c != ' ')
            .collect::<String>()
            .to_ascii_uppercase();
        let found = FORMATS.iter().find(|(name, _)| {
            let candidate: String = name
                .chars()
                .filter(|c| *c != '_' && *c != '-' && *c != ' ')
                .collect::<String>()
                .to_ascii_uppercase();
            candidate == key
        });
        match found {
            Some(spec) => {
                if !out.iter().any(|(_, dtype)| *dtype == spec.1) {
                    out.push(*spec);
                }
            }
            None => {
                return Err(format!(
                    "--formats: unknown format {part:?} (expected IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S)"
                ));
            }
        }
    }
    if out.is_empty() {
        return Err("--formats: empty format list".to_string());
    }
    Ok(out)
}

fn parse_usize_list(flag: &str, text: &str) -> Result<Vec<usize>, String> {
    let mut out: Vec<usize> = Vec::new();
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let value: usize = part
            .parse()
            .map_err(|_| format!("{flag}: invalid number {part:?}"))?;
        if value == 0 {
            return Err(format!("{flag}: values must be >= 1"));
        }
        if !out.contains(&value) {
            out.push(value);
        }
    }
    if out.is_empty() {
        return Err(format!("{flag}: empty list"));
    }
    Ok(out)
}

fn option_value(
    flag: &str,
    inline: Option<String>,
    args: &mut impl Iterator<Item = String>,
) -> Result<String, String> {
    match inline {
        Some(value) => Ok(value),
        None => args
            .next()
            .ok_or_else(|| format!("missing value for {flag}")),
    }
}

fn parse_args() -> Result<Config, String> {
    let mut formats: Vec<(&'static str, GgmlType)> = FORMATS.to_vec();
    let mut threads: Vec<usize> = DEFAULT_THREADS.to_vec();
    let mut tokens: Vec<usize> = DEFAULT_TOKENS.to_vec();
    let mut experts = DEFAULT_EXPERTS;
    let mut reps = DEFAULT_REPS;
    let mut only = Only::All;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
            None => (arg.clone(), None),
        };
        match flag.as_str() {
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            "--formats" => {
                let value = option_value(&flag, inline, &mut args)?;
                formats = parse_formats(&value)?;
            }
            "--threads" => {
                let value = option_value(&flag, inline, &mut args)?;
                threads = parse_usize_list(&flag, &value)?;
            }
            "--tokens" => {
                let value = option_value(&flag, inline, &mut args)?;
                tokens = parse_usize_list(&flag, &value)?;
            }
            "--experts" => {
                let value = option_value(&flag, inline, &mut args)?;
                experts = value
                    .parse()
                    .map_err(|_| format!("--experts: invalid number {value:?}"))?;
                if experts == 0 {
                    return Err("--experts: must be >= 1".to_string());
                }
            }
            "--reps" => {
                let value = option_value(&flag, inline, &mut args)?;
                reps = value
                    .parse()
                    .map_err(|_| format!("--reps: invalid number {value:?}"))?;
                if reps == 0 {
                    return Err("--reps: must be >= 1".to_string());
                }
            }
            "--only" => {
                let value = option_value(&flag, inline, &mut args)?;
                only = match value.as_str() {
                    "full" => Only::Full,
                    "dot" => Only::Dot,
                    "copy" => Only::Copy,
                    "all" => Only::All,
                    other => {
                        return Err(format!(
                            "--only: expected full, dot, copy or all, got {other:?}"
                        ));
                    }
                };
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    for &tokens_count in &tokens {
        if tokens_count > MAX_TOKENS {
            return Err(format!(
                "--tokens: {tokens_count} exceeds the kernel maximum {MAX_TOKENS}"
            ));
        }
    }
    Ok(Config {
        formats,
        threads,
        tokens,
        experts,
        reps,
        only,
    })
}

// ---------------------------------------------------------------------------
// Timing helpers and table printing
// ---------------------------------------------------------------------------

/// Run `tasks` once as warmup, then `reps` times and return the best (minimum)
/// wall time in seconds.
fn best_run<W: WorkItem>(pool: &ExpertPool, tasks: &[W], reps: usize) -> f64 {
    pool.run(tasks).expect("warmup ExpertPool::run failed");
    let mut best = f64::INFINITY;
    for _ in 0..reps.max(1) {
        let start = Instant::now();
        pool.run(tasks).expect("ExpertPool::run failed");
        let elapsed = start.elapsed().as_secs_f64();
        if elapsed < best {
            best = elapsed;
        }
    }
    best
}

/// Time the original packed down projection (one matrix, 1 token), best of
/// `reps` after one warmup.
fn time_down_orig(
    dtype: GgmlType,
    down: &[u8],
    q8: &[Q8KBlock],
    reps: usize,
) -> f64 {
    let mut out = vec![0.0f32; D];
    down_dot_orig(dtype, down, q8, &mut out);
    black_box(&out);
    let mut best = f64::INFINITY;
    for _ in 0..reps.max(1) {
        out.fill(0.0);
        let start = Instant::now();
        down_dot_orig(dtype, down, q8, &mut out);
        let elapsed = start.elapsed().as_secs_f64();
        black_box(&out);
        if elapsed < best {
            best = elapsed;
        }
    }
    best
}

/// Time the unpacked-copy down projection (one matrix, 1 token), best of
/// `reps` after one warmup.
fn time_down_copy(dtype: GgmlType, copy: &[u8], q8: &[Q8KBlock], reps: usize) -> f64 {
    let mut out = vec![0.0f32; D];
    down_dot_copy(dtype, copy, q8, &mut out);
    black_box(&out);
    let mut best = f64::INFINITY;
    for _ in 0..reps.max(1) {
        out.fill(0.0);
        let start = Instant::now();
        down_dot_copy(dtype, copy, q8, &mut out);
        let elapsed = start.elapsed().as_secs_f64();
        black_box(&out);
        if elapsed < best {
            best = elapsed;
        }
    }
    best
}

/// Print a tokens x threads matrix with `prec` decimals.
fn print_matrix(tokens: &[usize], threads: &[usize], values: &[Vec<f64>], prec: usize) {
    print!("{:>14}", "tokens\\threads");
    for &threads_count in threads {
        print!(" {:>9}", threads_count);
    }
    println!();
    for (row, &tokens_count) in tokens.iter().enumerate() {
        print!("{:>14}", tokens_count);
        for col in 0..threads.len() {
            print!(" {:>9.*}", prec, values[row][col]);
        }
        println!();
    }
}

fn print_pool_meta(threads: usize, pool: &ExpertPool, printed: &mut Vec<usize>) {
    if !printed.contains(&threads) {
        printed.push(threads);
        println!(
            "meta pool threads={threads} pinned={} cpus={:?}",
            pool.pinned(),
            pool.worker_cpus()
        );
    }
}

// ---------------------------------------------------------------------------
// Full-expert table
// ---------------------------------------------------------------------------

fn run_full(
    cfg: &Config,
    format_name: &str,
    dtype: GgmlType,
    mats: &[ExpertMat],
    up_bytes: usize,
    down_bytes: usize,
    printed_pools: &mut Vec<usize>,
) {
    let expert_bytes = up_bytes + down_bytes;
    let max_tokens = cfg.tokens.iter().copied().max().unwrap_or(1);
    let latent = make_latent(max_tokens, D, 0xF00D_BEEF_CAFE_0001);
    let mut tasks_by_token: Vec<Vec<FullTask>> = Vec::with_capacity(cfg.tokens.len());
    for &tokens in &cfg.tokens {
        let latent_slice = &latent[..tokens * D];
        let tasks = mats
            .iter()
            .map(|mat| FullTask {
                dtype,
                up: &mat.up,
                down: &mat.down,
                latent: latent_slice,
                tokens,
                out: UnsafeCell::new(vec![0.0f32; tokens * D]),
            })
            .collect();
        tasks_by_token.push(tasks);
    }

    let mut gbs_matrix = vec![vec![0.0f64; cfg.threads.len()]; cfg.tokens.len()];
    let mut us_matrix = vec![vec![0.0f64; cfg.threads.len()]; cfg.tokens.len()];
    for (thread_col, &threads) in cfg.threads.iter().enumerate() {
        let pool = ExpertPool::new(threads).unwrap_or_else(|error| {
            eprintln!("error: ExpertPool::new({threads}) failed: {error}");
            std::process::exit(1);
        });
        print_pool_meta(threads, &pool, printed_pools);
        for (token_row, &tokens) in cfg.tokens.iter().enumerate() {
            let best = best_run(&pool, &tasks_by_token[token_row], cfg.reps);
            let gbs = expert_bytes as f64 * cfg.experts as f64 / best / 1e9;
            let us_per_expert = best * 1e6 / cfg.experts as f64;
            gbs_matrix[token_row][thread_col] = gbs;
            us_matrix[token_row][thread_col] = us_per_expert;
            println!(
                "full format={format_name} threads={threads} tokens={tokens} experts={} \
                 gbs={gbs:.3} us_per_expert={us_per_expert:.3} wall_ms={:.3}",
                cfg.experts,
                best * 1e3
            );
        }
        drop(pool);
    }
    println!(
        "full format={format_name} up_dtype={format_name} down_dtype={format_name} \
         experts={} reps={} (best) -- GB/s = (up+down packed weight bytes) / wall time:",
        cfg.experts, cfg.reps
    );
    print_matrix(&cfg.tokens, &cfg.threads, &gbs_matrix, 2);
    println!("full format={format_name} -- us per expert (wall time / experts):");
    print_matrix(&cfg.tokens, &cfg.threads, &us_matrix, 1);
}

// ---------------------------------------------------------------------------
// Dot-only table
// ---------------------------------------------------------------------------

fn run_dot(
    cfg: &Config,
    format_name: &str,
    dtype: GgmlType,
    mats: &[ExpertMat],
    up_bytes: usize,
    down_bytes: usize,
    printed_pools: &mut Vec<usize>,
) {
    let expert_bytes = up_bytes + down_bytes;
    let q8_pairs: Vec<(Vec<Q8KBlock>, Vec<Q8KBlock>)> = cfg
        .tokens
        .iter()
        .enumerate()
        .map(|(index, &tokens)| {
            let seed = 0xABCD_EF01_2345_6789u64 ^ ((index as u64 + 1) * 0x9E37_79B9_7F4A_7C15);
            (
                dense_q8(tokens, UP_BLOCKS, seed ^ 0x1111_1111),
                dense_q8(tokens, DOWN_BLOCKS, seed ^ 0x2222_2222),
            )
        })
        .collect();
    let mut tasks_by_token: Vec<Vec<DotTask>> = Vec::with_capacity(cfg.tokens.len());
    for (index, &tokens) in cfg.tokens.iter().enumerate() {
        let (q8_up, q8_down) = &q8_pairs[index];
        let tasks = mats
            .iter()
            .map(|mat| DotTask {
                dtype,
                up: &mat.up,
                down: &mat.down,
                q8_up,
                q8_down,
                tokens,
                sink: UnsafeCell::new(0.0f32),
            })
            .collect();
        tasks_by_token.push(tasks);
    }

    let mut gbs_matrix = vec![vec![0.0f64; cfg.threads.len()]; cfg.tokens.len()];
    let mut us_matrix = vec![vec![0.0f64; cfg.threads.len()]; cfg.tokens.len()];
    for (thread_col, &threads) in cfg.threads.iter().enumerate() {
        let pool = ExpertPool::new(threads).unwrap_or_else(|error| {
            eprintln!("error: ExpertPool::new({threads}) failed: {error}");
            std::process::exit(1);
        });
        print_pool_meta(threads, &pool, printed_pools);
        for (token_row, &tokens) in cfg.tokens.iter().enumerate() {
            let best = best_run(&pool, &tasks_by_token[token_row], cfg.reps);
            let gbs = expert_bytes as f64 * cfg.experts as f64 / best / 1e9;
            let us_per_expert = best * 1e6 / cfg.experts as f64;
            gbs_matrix[token_row][thread_col] = gbs;
            us_matrix[token_row][thread_col] = us_per_expert;
            println!(
                "dot format={format_name} threads={threads} tokens={tokens} experts={} \
                 gbs={gbs:.3} us_per_expert={us_per_expert:.3} wall_ms={:.3}",
                cfg.experts,
                best * 1e3
            );
        }
        drop(pool);
    }
    println!(
        "dot format={format_name} dtype={format_name} experts={} reps={} (best) -- \
         GB/s = (up+down packed weight bytes) / wall time; Q8_K inputs are DENSE \
         (up: {UP_BLOCKS} blocks/token, down: {DOWN_BLOCKS} blocks/token); \
         excludes activation+quantize:",
        cfg.experts, cfg.reps
    );
    print_matrix(&cfg.tokens, &cfg.threads, &gbs_matrix, 2);
    println!("dot format={format_name} -- us per expert (wall time / experts):");
    print_matrix(&cfg.tokens, &cfg.threads, &us_matrix, 1);
}

// ---------------------------------------------------------------------------
// Down-projection copy comparison
// ---------------------------------------------------------------------------

fn make_copy_tasks<'a>(
    dtype: GgmlType,
    mats: &'a [ExpertMat],
    copies: &'a [Vec<u8>],
    q8: &'a [Q8KBlock],
    mode: CopyMode,
) -> Vec<CopyTask<'a>> {
    mats.iter()
        .enumerate()
        .map(|(index, mat)| CopyTask {
            dtype,
            mode,
            down: &mat.down,
            copy: if mode == CopyMode::Copy {
                &copies[index]
            } else {
                &[]
            },
            q8,
            out: UnsafeCell::new(vec![0.0f32; D]),
        })
        .collect()
}

fn run_copy(
    cfg: &Config,
    format_name: &str,
    dtype: GgmlType,
    mats: &[ExpertMat],
    down_bytes: usize,
    printed_pools: &mut Vec<usize>,
) {
    let copy_bytes = unpacked_down_bytes(dtype, D, F).expect("unpacked_down_bytes failed");
    println!(
        "copy_bytes format={format_name} bytes={copy_bytes} packed_down_bytes={down_bytes}"
    );

    // Unpacked copy for every expert: [0] is used for the one-matrix
    // measurements and bitwise comparison, the rest fill the full-thread run.
    let mut copies: Vec<Vec<u8>> = Vec::with_capacity(mats.len());
    for mat in mats {
        let mut copy = vec![0u8; copy_bytes];
        build_unpacked_down(dtype, D, F, &mat.down, &mut copy)
            .expect("build_unpacked_down failed");
        copies.push(copy);
    }
    let down = &mats[0].down;
    let copy = &copies[0];

    struct CopyRow {
        input: &'static str,
        threads: usize,
        mode: &'static str,
        us: f64,
        gbs: f64,
        raw_gbs: f64,
    }
    let mut rows: Vec<CopyRow> = Vec::new();

    // One-matrix measurements and bitwise comparison.  Sparse uses an 84%
    // random zero-column mask; dense has no mask.
    for input in [InputKind::Dense, InputKind::Sparse] {
        let (q8, zero, total) = match input {
            InputKind::Dense => dense_q8_token(F, 0xDDDD_0001),
            InputKind::Sparse => sparse_q8_token(F, 84, 0x5555_0001),
        };
        println!(
            "copy_input format={format_name} input={} zero_cols={:.2}% columns={total}",
            input.name(),
            100.0 * zero as f64 / total as f64
        );
        let mut out_orig = vec![0.0f32; D];
        let mut out_copy = vec![0.0f32; D];
        down_dot_orig(dtype, down, &q8, &mut out_orig);
        down_dot_copy(dtype, copy, &q8, &mut out_copy);
        let bitwise = out_orig.len() == out_copy.len()
            && out_orig
                .iter()
                .zip(&out_copy)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        println!(
            "copy_check format={format_name} input={} bitwise={} outputs={}",
            input.name(),
            if bitwise { "equal" } else { "DIFFER" },
            D
        );

        let orig_secs = time_down_orig(dtype, down, &q8, cfg.reps);
        let copy_secs = time_down_copy(dtype, copy, &q8, cfg.reps);
        let orig_us = orig_secs * 1e6;
        let copy_us = copy_secs * 1e6;
        let orig_gbs = down_bytes as f64 / orig_secs / 1e9;
        let copy_gbs = down_bytes as f64 / copy_secs / 1e9;
        let copy_raw_gbs = copy_bytes as f64 / copy_secs / 1e9;
        println!(
            "copy format={format_name} input={} mode=orig threads=1 experts=1 \
             gbs={orig_gbs:.3} us={orig_us:.2}",
            input.name()
        );
        println!(
            "copy format={format_name} input={} mode=copy threads=1 experts=1 \
             gbs={copy_gbs:.3} raw_gbs={copy_raw_gbs:.3} us={copy_us:.2}",
            input.name()
        );
        rows.push(CopyRow {
            input: input.name(),
            threads: 1,
            mode: "orig",
            us: orig_us,
            gbs: orig_gbs,
            raw_gbs: orig_gbs,
        });
        rows.push(CopyRow {
            input: input.name(),
            threads: 1,
            mode: "copy",
            us: copy_us,
            gbs: copy_gbs,
            raw_gbs: copy_raw_gbs,
        });
    }

    // Full-thread aggregate: one down matrix per expert, all experts in the
    // pool, same original-vs-copy comparison for both inputs.
    let full_threads = cfg.threads.iter().copied().max().unwrap_or(1);
    let pool = ExpertPool::new(full_threads).unwrap_or_else(|error| {
        eprintln!("error: ExpertPool::new({full_threads}) failed: {error}");
        std::process::exit(1);
    });
    print_pool_meta(full_threads, &pool, printed_pools);
    for input in [InputKind::Dense, InputKind::Sparse] {
        let (q8, _zero, _total) = match input {
            InputKind::Dense => dense_q8_token(F, 0xDDDD_0001),
            InputKind::Sparse => sparse_q8_token(F, 84, 0x5555_0001),
        };
        for mode in [CopyMode::Orig, CopyMode::Copy] {
            let tasks = make_copy_tasks(dtype, mats, &copies, &q8, mode);
            let best = best_run(&pool, &tasks, cfg.reps);
            let total_packed = down_bytes as f64 * mats.len() as f64;
            let gbs = total_packed / best / 1e9;
            let raw_gbs = if mode == CopyMode::Copy {
                copy_bytes as f64 * mats.len() as f64 / best / 1e9
            } else {
                gbs
            };
            let us_per_matrix = best * 1e6 / mats.len() as f64;
            println!(
                "copy_full format={format_name} input={} mode={} threads={full_threads} \
                 experts={} gbs={gbs:.3} raw_gbs={raw_gbs:.3} us_per_matrix={us_per_matrix:.2} \
                 wall_ms={:.3}",
                input.name(),
                mode.name(),
                mats.len(),
                best * 1e3
            );
            rows.push(CopyRow {
                input: input.name(),
                threads: full_threads,
                mode: mode.name(),
                us: us_per_matrix,
                gbs,
                raw_gbs,
            });
        }
    }
    drop(pool);

    println!(
        "copy format={format_name} summary -- down 768x4096, 1 token, packed bytes={down_bytes}, \
         unpacked copy bytes={copy_bytes}; gbs uses packed bytes, raw_gbs uses copy bytes \
         (copy mode reads the copy); us is per matrix (single-matrix wall time, or full-thread \
         wall time / experts):"
    );
    println!(
        "  {:<7} {:>7} {:<5} {:>10} {:>13} {:>12}",
        "input", "threads", "mode", "us", "GB/s(packed)", "GB/s(raw)"
    );
    for row in &rows {
        println!(
            "  {:<7} {:>7} {:<5} {:>10.2} {:>13.3} {:>12.3}",
            row.input, row.threads, row.mode, row.us, row.gbs, row.raw_gbs
        );
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let cfg = match parse_args() {
        Ok(cfg) => cfg,
        Err(error) => {
            eprintln!("error: {error}");
            eprintln!();
            print_usage();
            std::process::exit(2);
        }
    };
    if !KERNEL.available() {
        eprintln!("error: the AVX2 kernel is not available on this CPU");
        std::process::exit(1);
    }
    let topology = CpuTopology::detect();
    for &threads in &cfg.threads {
        if threads > topology.logical_cpus {
            eprintln!(
                "error: --threads {threads} exceeds the {} online logical CPUs",
                topology.logical_cpus
            );
            std::process::exit(2);
        }
    }

    println!("# nano_cpu_expert_bench: CPU MoE expert throughput, kernel=avx2");
    println!(
        "# geometry: latent d={D}, expert width f={F}; up = {F} rows x {D} cols \
         ({UP_BLOCKS} blocks/row), down = {D} rows x {F} cols ({DOWN_BLOCKS} blocks/row)"
    );
    println!(
        "# per-format tables use the SAME format for up and down; deterministic random \
         matrices; {} experts; best of {} reps after 1 warmup",
        cfg.experts, cfg.reps
    );
    println!(
        "# topology: physical_cores={} logical_cpus={} l3_groups={}",
        topology.physical_cores,
        topology.logical_cpus,
        topology.groups.len()
    );
    println!(
        "# bytes basis: full/dot gbs = (up+down packed weight bytes)/wall; copy gbs = packed \
         down bytes/wall (raw_gbs = copy bytes/wall)"
    );

    let mut printed_pools: Vec<usize> = Vec::new();
    for (format_index, &(format_name, dtype)) in cfg.formats.iter().enumerate() {
        let need_up = cfg.only.full() || cfg.only.dot();
        let seed = 0x1234_5678_9ABC_DEF0u64
            ^ ((format_index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        println!(
            "meta format={format_name} dtype={dtype:?} block_bytes={} experts={}",
            dtype.type_size_bytes(),
            cfg.experts
        );
        let mats = generate_experts(dtype, cfg.experts, need_up, seed);
        let up_bytes = F * UP_BLOCKS * dtype.type_size_bytes();
        let down_bytes = D * DOWN_BLOCKS * dtype.type_size_bytes();
        if cfg.only.full() {
            run_full(
                &cfg,
                format_name,
                dtype,
                &mats,
                up_bytes,
                down_bytes,
                &mut printed_pools,
            );
        }
        if cfg.only.dot() {
            run_dot(
                &cfg,
                format_name,
                dtype,
                &mats,
                up_bytes,
                down_bytes,
                &mut printed_pools,
            );
        }
        if cfg.only.copy() {
            run_copy(
                &cfg,
                format_name,
                dtype,
                &mats,
                down_bytes,
                &mut printed_pools,
            );
        }
        drop(mats);
    }
}
