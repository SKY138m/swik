//! CPU expert-compute probe.
//!
//! The probe used to carry its own IQ2_S-only kernels. The CPU expert kernels replaced them
//! with the real expert kernels in `crate::nano::expert`, so the stored
//! thread count and kernel choice are measured with the code the engine uses.
//!
//! The benchmark buffer is a sequence of IQ2_S weight blocks; one 2.09 MB
//! chunk is handled as one packed row.  Every weight block sees the same
//! 256-element Q8_K block (the probe's historical contract), expressed with
//! `dot_row_strided(qstride = 1, bstride = 0)`.  The model itself uses the
//! per-block Q8_K layout (`dot_row`).  The multi-token measurement uses four
//! tokens, the largest batch the CPU expert kernels reuse in one weight decode.

use std::hint::black_box;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

#[cfg(test)]
use super::iq2s_tables::IQ2S_GRID;
use super::rules::{CpuChoice, CpuConfig, EXPERT_AVG_BYTES, GIB, choose_cpu_config};
use super::system::{CpuUsageSnapshot, other_cpu_pct};
use crate::gguf::GgmlType;
use crate::nano::expert::CpuKernel;
use crate::nano::expert::kernels::{dot_row_strided, MAX_TOKENS};
use crate::nano::quant::{Q8KBlock, QK_K};

pub const IQ2S_BLOCK_BYTES: usize = 82;
pub const IQ2S_BLOCK_WEIGHTS: usize = 256;
pub const IQ2S_SUBBLOCK_WEIGHTS: usize = 32;
/// One-token and four-token measurements; four is the CPU expert batch maximum.
pub const MAX_BENCH_TOKENS: usize = MAX_TOKENS;

/// One CPU expert-compute backend, tested through the historical `blocks`
/// interface (a sequence of IQ2_S blocks sharing one Q8_K activation block).
pub trait CpuExpertKernel: Send + Sync {
    fn name(&self) -> &'static str;

    /// Add the dot products of `n_blocks` consecutive IQ2_S blocks with
    /// `tokens` int8 input vectors into `out[0..tokens]`.
    ///
    /// `x` has layout `[token][256]` int8. The caller zeroes `out`.
    fn blocks(
        &self,
        weights: &[u8],
        n_blocks: usize,
        x: &[i8],
        tokens: usize,
        out: &mut [f32],
    );
}

/// A sample is the weight bytes read per second, summed over all threads.
pub fn expert_us(gbs: f64) -> f64 {
    if gbs <= 0.0 {
        return f64::INFINITY;
    }
    EXPERT_AVG_BYTES as f64 / (gbs * 1e9) * 1e6
}

pub fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

/// Adapter from the probe's synthetic block API to the CPU expert IQ2_S kernel.
struct TaskKernel {
    kind: CpuKernel,
}

impl TaskKernel {
    fn new(kind: CpuKernel) -> Self {
        Self { kind }
    }
}

impl CpuExpertKernel for TaskKernel {
    fn name(&self) -> &'static str {
        self.kind.name()
    }

    fn blocks(&self, weights: &[u8], n_blocks: usize, x: &[i8], tokens: usize, out: &mut [f32]) {
        assert!(tokens >= 1 && tokens <= MAX_BENCH_TOKENS);
        assert!(weights.len() >= n_blocks * IQ2S_BLOCK_BYTES);
        assert!(x.len() >= tokens * QK_K);
        assert!(out.len() >= tokens);
        let row = &weights[..n_blocks * IQ2S_BLOCK_BYTES];
        let mut q8 = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let mut qs = [0i8; QK_K];
            qs.copy_from_slice(&x[t * QK_K..(t + 1) * QK_K]);
            // The synthetic weight blocks have d = 1.0; a Q8_K block with
            // d = 1.0 keeps the benchmark's integer work unchanged.
            q8.push(Q8KBlock { d: 1.0, qs });
        }
        dot_row_strided(
            self.kind,
            GgmlType::IQ2S,
            row,
            &q8,
            n_blocks,
            1,
            0,
            tokens,
            out,
        )
        .unwrap_or_else(|e| panic!("{} probe kernel failed: {e}", self.name()));
    }
}

/// Kernels available on this CPU, in the probe's historical order.
pub fn available_kernels() -> Vec<Box<dyn CpuExpertKernel>> {
    let mut out: Vec<Box<dyn CpuExpertKernel>> = Vec::new();
    for kind in [CpuKernel::Avx2, CpuKernel::Avx512] {
        if kind.available() {
            out.push(Box::new(TaskKernel::new(kind)));
        }
    }
    if out.is_empty() {
        out.push(Box::new(TaskKernel::new(CpuKernel::Scalar)));
    }
    out
}

/// Recreate a kernel by name (used when only the PCIe group is re-measured
/// on a later run and the CPU choice comes from the cache).
pub fn kernel_by_name(name: &str) -> Option<Box<dyn CpuExpertKernel>> {
    let kind = CpuKernel::parse(name)?;
    if kind == CpuKernel::Scalar || kind.available() {
        Some(Box::new(TaskKernel::new(kind)))
    } else {
        None
    }
}

/// Deterministic pseudo-random bytes for self-tests and benchmark data.
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Build a buffer of valid IQ2_S blocks. The per-block `d` is set to 1.0 so
/// the self-test never sees NaNs; the remaining bytes are random and still
/// decode to valid grid entries (all 10-bit indices exist).
pub fn make_weight_buffer(target_bytes: usize) -> (Vec<u8>, usize) {
    let n_blocks = (target_bytes / IQ2S_BLOCK_BYTES).max(1);
    let mut v = vec![0u8; n_blocks * IQ2S_BLOCK_BYTES];
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    for chunk in v.chunks_exact_mut(8) {
        chunk.copy_from_slice(&next_u64(&mut state).to_le_bytes());
    }
    // f16 1.0 = 0x3C00.
    for b in 0..n_blocks {
        v[b * IQ2S_BLOCK_BYTES] = 0x00;
        v[b * IQ2S_BLOCK_BYTES + 1] = 0x3c;
    }
    (v, n_blocks)
}

pub fn make_x(tokens: usize) -> Vec<i8> {
    let mut v = vec![0i8; tokens * IQ2S_BLOCK_WEIGHTS];
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    for byte in v.iter_mut() {
        *byte = ((next_u64(&mut state) >> 56) as i8) >> 1; // -64..63
    }
    v
}

/// Compare a kernel against the slow CPU expert scalar kernel on random blocks.
/// The CPU expert kernels promise bitwise equality, so this check is exact.
pub fn verify_kernel(kernel: &dyn CpuExpertKernel) -> Result<(), String> {
    let (weights, n_blocks) = make_weight_buffer(64 * IQ2S_BLOCK_BYTES);
    let n = n_blocks.min(64);
    let weights = &weights[..n * IQ2S_BLOCK_BYTES];
    let reference = TaskKernel::new(CpuKernel::Scalar);
    for tokens in 1..=MAX_BENCH_TOKENS {
        let x = make_x(tokens);
        let mut want = vec![0f32; tokens];
        reference.blocks(weights, n, &x, tokens, &mut want);
        let mut got = vec![0f32; tokens];
        kernel.blocks(weights, n, &x, tokens, &mut got);
        for t in 0..tokens {
            if want[t].to_bits() != got[t].to_bits() {
                return Err(format!(
                    "{} kernel self-test failed at tokens={tokens}, token={t}: scalar={} got={}",
                    kernel.name(),
                    want[t],
                    got[t]
                ));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Benchmarking
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleSet {
    pub samples: Vec<f64>,
    /// Fastest of the three samples (highest GB/s).
    pub best_gbs: f64,
    pub spread: f64,
    pub temporary: bool,
    pub other_cpu_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuConfigMeasurement {
    pub kernel: String,
    pub threads: usize,
    pub r1: SampleSet,
    /// Historical field name (`r32`); the CPU expert path measures the four-token batch.
    pub r32: SampleSet,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuMeasurement {
    pub configs: Vec<CpuConfigMeasurement>,
    pub choice: Option<CpuChoice>,
    pub verified: Vec<(String, bool)>,
    pub unavailable_kernels: Vec<String>,
}

impl CpuMeasurement {
    pub fn is_temporary(&self) -> bool {
        match &self.choice {
            Some(ch) => self
                .configs
                .iter()
                .filter(|c| c.kernel == ch.kernel && c.threads == ch.threads)
                .any(|c| c.r1.temporary || c.r32.temporary),
            None => self
                .configs
                .iter()
                .any(|c| c.r1.temporary || c.r32.temporary),
        }
    }
}

fn spread_pct(samples: &[f64]) -> f64 {
    let min = samples.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = samples.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if min > 0.0 {
        (max - min) / min * 100.0
    } else {
        0.0
    }
}

fn run_cpu_sample(
    kernel: &dyn CpuExpertKernel,
    weights: &[u8],
    x: &[i8],
    tokens: usize,
    threads: usize,
    duration_ms: u64,
    seed: u64,
) -> (f64, f32) {
    let chunk_blocks = (EXPERT_AVG_BYTES as usize / IQ2S_BLOCK_BYTES).max(1);
    let n_chunks = weights.len() / (chunk_blocks * IQ2S_BLOCK_BYTES);
    assert!(n_chunks > 0, "weight buffer too small");
    let chunk_bytes = chunk_blocks * IQ2S_BLOCK_BYTES;
    let duration = Duration::from_millis(duration_ms);

    let results: Vec<(u64, f64, f32)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let weights = weights;
            let x = x;
            handles.push(scope.spawn(move || {
                let mut state = seed ^ (tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let mut out = vec![0f32; tokens];
                let mut bytes = 0u64;
                let start = Instant::now();
                while start.elapsed() < duration {
                    let idx = (next_u64(&mut state) % n_chunks as u64) as usize;
                    let off = idx * chunk_bytes;
                    let slice = &weights[off..off + chunk_bytes];
                    out.fill(0.0);
                    kernel.blocks(slice, chunk_blocks, x, tokens, &mut out);
                    bytes += chunk_bytes as u64;
                }
                let elapsed = start.elapsed().as_secs_f64();
                black_box(out.iter().sum::<f32>());
                (bytes, elapsed, out.iter().sum::<f32>())
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut gbs = 0.0f64;
    let mut check = 0.0f32;
    for (bytes, elapsed, sum) in &results {
        gbs += *bytes as f64 / (*elapsed).max(1e-9) / 1e9;
        check += *sum;
    }
    (gbs, check)
}

pub struct CpuProbeOptions {
    pub threads_candidates: Vec<usize>,
    pub sample_ms: u64,
    pub samples: usize,
}

impl Default for CpuProbeOptions {
    fn default() -> Self {
        Self {
            threads_candidates: vec![3, 2, 1],
            sample_ms: 30,
            samples: 3,
        }
    }
}

/// Run the CPU probe: every available SIMD kernel x thread count x {1, 4}
/// tokens, `samples` times each, keeping the fastest sample.
pub fn measure_cpu(
    weights: &[u8],
    opts: &CpuProbeOptions,
    ncpu: usize,
    snapshot: &dyn Fn() -> CpuUsageSnapshot,
) -> CpuMeasurement {
    let kernels = available_kernels();
    let mut verified = Vec::new();
    let mut usable: Vec<Box<dyn CpuExpertKernel>> = Vec::new();
    for k in kernels {
        match verify_kernel(k.as_ref()) {
            Ok(()) => {
                verified.push((k.name().to_string(), true));
                usable.push(k);
            }
            Err(e) => {
                verified.push((k.name().to_string(), false));
                eprintln!("[swik probe] {e}; disabling this kernel");
            }
        }
    }
    let mut unavailable = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if !std::is_x86_feature_detected!("avx2") {
            unavailable.push("avx2".to_string());
        }
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni"))
        {
            unavailable.push("avx512".to_string());
        }
    }

    let x = make_x(MAX_BENCH_TOKENS);
    // Warm up CPU frequency and RAM before the measured samples.
    if let Some(k) = usable.first() {
        let max_threads = opts.threads_candidates.iter().copied().max().unwrap_or(1);
        let _ = run_cpu_sample(k.as_ref(), weights, &x, 4, max_threads, 100, 0x7777);
        let _ = run_cpu_sample(k.as_ref(), weights, &x, 1, max_threads, 100, 0x7778);
    }
    let mut configs = Vec::new();
    for k in &usable {
        for &threads in &opts.threads_candidates {
            let mut r1_samples = Vec::with_capacity(opts.samples);
            let mut r4_samples = Vec::with_capacity(opts.samples);
            let mut other_pct_max = 0.0f64;
            for sample in 0..opts.samples {
                // One-kernel config measures both widths; take the CPU use
                // window across the pair of four-token / one-token samples.
                let before = snapshot();
                let t0 = Instant::now();
                let (g4, _) = run_cpu_sample(
                    k.as_ref(),
                    weights,
                    &x,
                    4,
                    threads,
                    opts.sample_ms,
                    0x1000 + sample as u64,
                );
                let (g1, _) = run_cpu_sample(
                    k.as_ref(),
                    weights,
                    &x,
                    1,
                    threads,
                    opts.sample_ms,
                    0x2000 + sample as u64,
                );
                let elapsed = t0.elapsed().as_secs_f64();
                let other = other_cpu_pct(before, snapshot(), elapsed, ncpu);
                other_pct_max = other_pct_max.max(other);
                r1_samples.push(g1);
                r4_samples.push(g4);
            }
            let best1 = r1_samples.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let best4 = r4_samples.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let spread1 = spread_pct(&r1_samples);
            let spread4 = spread_pct(&r4_samples);
            let temporary =
                spread1 > 10.0 || spread4 > 10.0 || other_pct_max > 20.0;
            configs.push(CpuConfigMeasurement {
                kernel: k.name().to_string(),
                threads,
                r1: SampleSet {
                    samples: r1_samples,
                    best_gbs: best1,
                    spread: spread1,
                    temporary,
                    other_cpu_pct: other_pct_max,
                },
                r32: SampleSet {
                    samples: r4_samples,
                    best_gbs: best4,
                    spread: spread4,
                    temporary,
                    other_cpu_pct: other_pct_max,
                },
            });
        }
    }
    let configs_for_rules: Vec<CpuConfig> = configs
        .iter()
        .map(|c| CpuConfig {
            kernel: c.kernel.clone(),
            threads: c.threads,
            r1_gbs: c.r1.best_gbs,
            r32_gbs: c.r32.best_gbs,
        })
        .collect();
    let choice = choose_cpu_config(&configs_for_rules);
    CpuMeasurement {
        configs,
        choice,
        verified,
        unavailable_kernels: unavailable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_table_matches_header() {
        let header = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("hip/quant_tables.h"),
        )
        .expect("read hip/quant_tables.h");
        let start = header
            .find("iq2s_grid[1024]")
            .expect("iq2s_grid in header");
        let rest = &header[start..];
        let end = rest.find("};").expect("end of iq2s_grid");
        let body = &rest[..end];
        let mut vals = Vec::new();
        for tok in body.split(|c: char| c.is_whitespace() || c == ',' || c == '{') {
            if tok.len() == 18 && tok.starts_with("0x") {
                vals.push(u64::from_str_radix(&tok[2..], 16).unwrap());
            }
        }
        assert_eq!(vals.len(), 1024, "parsed {} grid entries", vals.len());
        assert_eq!(&vals[..], &IQ2S_GRID[..]);
    }

    #[test]
    fn avx2_kernel_matches_scalar() {
        let kernels = available_kernels();
        assert!(!kernels.is_empty());
        for k in kernels {
            verify_kernel(k.as_ref()).unwrap_or_else(|e| panic!("{e}"));
        }
    }

    #[test]
    fn expert_time_formula() {
        let us = expert_us(2_093_056.0 / 1e9);
        assert!(us > 999_000.0 && us < 1_001_000.0);
        let us = expert_us(32.0);
        assert!((us - 65.4).abs() < 0.2, "{us}");
    }

    #[test]
    #[ignore]
    fn bench_cpu_quick() {
        let (weights, _) = make_weight_buffer(512 << 20);
        let opts = CpuProbeOptions {
            threads_candidates: vec![11, 10],
            sample_ms: 100,
            samples: 2,
        };
        let m = measure_cpu(
            &weights,
            &opts,
            super::super::system::cpu_info().logical_cpus,
            &super::super::system::cpu_usage_snapshot,
        );
        for c in &m.configs {
            println!(
                "{} x {}: 1t {:.1} GB/s, 4t {:.1} GB/s",
                c.kernel, c.threads, c.r1.best_gbs, c.r32.best_gbs
            );
        }
    }
}
