//! CPU/GPU expert kernel verification binary.
//!
//! Modes:
//!   activation  GPU `nano_relu_sqr_f32` vs `expert::relu_sqr` on captures
//!   q8quant     GPU `nano_moe_quantize_q8k_f32` vs `quant::quantize_q8k`
//!   random      random valid expert matrices, GPU vs CPU kernels/copy path
//!   real        reference captures and GGUF expert weights, isolated and full chain
//!   all         activation + q8quant + random + real
//!
//! Every comparison is done on `to_bits()`; the first differing values are
//! printed and any mismatch makes the process exit nonzero.  The CPU reference
//! is always `quant::dot_row_q8k` (directly or through `CpuKernel::Scalar`).
//! The GPU and CPU dot comparisons use identical Q8_K bytes unless the mode
//! is explicitly testing the quantizer or the full GPU chain.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;

use swik::gguf::GgmlType;
use swik::gpu::{self, DeviceBuf, GpuStream};
use swik::nano::cpu::NanoCpuModel;
use swik::nano::expert::copy::{build_unpacked_down, dot_rows_unpacked, unpacked_down_bytes};
use swik::nano::expert::kernels::{dot_row, MAX_TOKENS};
use swik::nano::expert::{expert_forward, relu_sqr, CpuKernel};
use swik::nano::quant::{self, Q8KBlock, QK_K};

const DEFAULT_MODEL: &str =
    "models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf";
const DEFAULT_CAPTURES: &str = "runs/nano_cpu/captures";

// Model geometry of NemoChonk-Nano-95B (used by the model-independent random
// mode): moe_latent_size = 768 and n_ff_exp = 4096.
const RANDOM_D: usize = 768;
const RANDOM_F: usize = 4096;

const EXPERT_FORMATS: [GgmlType; 6] = [
    GgmlType::IQ1M,
    GgmlType::IQ2XXS,
    GgmlType::IQ2XS,
    GgmlType::IQ2S,
    GgmlType::IQ3XXS,
    GgmlType::IQ3S,
];

const MAX_SAMPLES: usize = 4;
const Q8_BYTES: usize = gpu::NANO_MOE_Q8K_BLOCK_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Activation,
    Random,
    Real,
    Q8Quant,
    All,
}

impl Mode {
    fn parse(s: &str) -> Option<Mode> {
        match s {
            "activation" => Some(Mode::Activation),
            "random" => Some(Mode::Random),
            "real" => Some(Mode::Real),
            "q8quant" => Some(Mode::Q8Quant),
            "all" => Some(Mode::All),
            _ => None,
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Mode::Activation => "activation",
            Mode::Random => "random",
            Mode::Real => "real",
            Mode::Q8Quant => "q8quant",
            Mode::All => "all",
        }
    }
}

struct Options {
    mode: Mode,
    model: String,
    captures: PathBuf,
    rows: usize,
    layers: Option<usize>,
    tokens: usize,
    kernels: Vec<CpuKernel>,
}

enum ParseOutcome {
    Help,
    Run(Options),
}

fn print_help() {
    println!(
        "usage: nano_cpu_expert_check <activation|random|real|q8quant|all> [options]\n\
         \n\
         options:\n\
           --model PATH      GGUF model (default $SWIK_MODEL or {DEFAULT_MODEL})\n\
           --captures DIR    reference capture root (default {DEFAULT_CAPTURES})\n\
           --rows N          max rows compared per up/down matrix (default all)\n\
           --layers N        first N MoE layers (default all)\n\
           --tokens N        loop token counts 1..=N, N in 1..={MAX_TOKENS} (default {MAX_TOKENS})\n\
           --kernel SPEC     scal|avx2|avx512|all (default all available)\n\
         \n\
         modes:\n\
           activation  GPU relu_sqr vs CPU relu_sqr on captured ffn_moe_up arrays\n\
           q8quant     GPU Q8_K quantizer bytes vs CPU quantize_q8k\n\
           random      all six expert formats, GPU vs CPU kernels and down-copy path\n\
           real        reference real experts: isolated dots and full GPU/CPU chains\n\
           all         activation, q8quant, random and real\n\
         \n\
         Mismatches are compared with to_bits(); any mismatch exits nonzero."
    );
}

fn parse_usize(name: &str, value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|_| format!("invalid --{name} value {value:?}"))
}

fn parse_args() -> Result<ParseOutcome, String> {
    let mut mode: Option<Mode> = None;
    let mut model = std::env::var("SWIK_MODEL")
        .unwrap_or_else(|_| DEFAULT_MODEL.to_string());
    let mut captures = PathBuf::from(DEFAULT_CAPTURES);
    let mut rows = usize::MAX;
    let mut layers: Option<usize> = None;
    let mut tokens = MAX_TOKENS;
    let mut kernel_spec = "all".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            return Ok(ParseOutcome::Help);
        }
        if let Some(rest) = arg.strip_prefix("--") {
            let (key, inline) = match rest.split_once('=') {
                Some((k, v)) => (k, Some(v.to_string())),
                None => (rest, None),
            };
            let value = match inline {
                Some(v) => v,
                None => args
                    .next()
                    .ok_or_else(|| format!("option --{key} requires a value"))?,
            };
            match key {
                "model" => model = value,
                "captures" => captures = PathBuf::from(value),
                "rows" => {
                    rows = parse_usize("rows", &value)?;
                    if rows == 0 {
                        return Err("--rows must be at least 1".into());
                    }
                }
                "layers" => {
                    let n = parse_usize("layers", &value)?;
                    if n == 0 {
                        return Err("--layers must be at least 1".into());
                    }
                    layers = Some(n);
                }
                "tokens" => {
                    tokens = parse_usize("tokens", &value)?;
                    if tokens == 0 || tokens > MAX_TOKENS {
                        return Err(format!("--tokens must be in 1..={MAX_TOKENS}"));
                    }
                }
                "kernel" => {
                    if value.is_empty() {
                        return Err("--kernel requires a value".into());
                    }
                    kernel_spec = value;
                }
                _ => return Err(format!("unknown option --{key}")),
            }
        } else if mode.is_none() {
            mode = Some(Mode::parse(&arg).ok_or_else(|| {
                format!("unknown mode {arg:?}; expected activation|random|real|q8quant|all")
            })?);
        } else {
            return Err(format!("unexpected argument {arg:?}"));
        }
    }
    let mode = mode.ok_or_else(|| {
        "missing mode: activation|random|real|q8quant|all".to_string()
    })?;
    let kernels = select_kernels(&kernel_spec)?;
    Ok(ParseOutcome::Run(Options {
        mode,
        model,
        captures,
        rows,
        layers,
        tokens,
        kernels,
    }))
}

fn select_kernels(spec: &str) -> Result<Vec<CpuKernel>, String> {
    if spec == "all" {
        Ok([CpuKernel::Scalar, CpuKernel::Avx2, CpuKernel::Avx512]
            .into_iter()
            .filter(|k| k.available())
            .collect())
    } else {
        let kernel = match spec {
            "scal" | "scalar" => CpuKernel::Scalar,
            "avx2" => CpuKernel::Avx2,
            "avx512" => CpuKernel::Avx512,
            other => {
                return Err(format!(
                    "unknown kernel {other:?}; expected scal|avx2|avx512|all"
                ))
            }
        };
        if !kernel.available() {
            return Err(format!(
                "requested CPU kernel {} is not available on this CPU",
                kernel.name()
            ));
        }
        Ok(vec![kernel])
    }
}

fn available_kernels() -> Vec<CpuKernel> {
    [CpuKernel::Scalar, CpuKernel::Avx2, CpuKernel::Avx512]
        .into_iter()
        .filter(|k| k.available())
        .collect()
}

fn kidx(kernel: CpuKernel) -> usize {
    match kernel {
        CpuKernel::Scalar => 0,
        CpuKernel::Avx2 => 1,
        CpuKernel::Avx512 => 2,
    }
}

#[derive(Clone, Default)]
struct KernelCounts {
    dot_comp: [usize; 3],
    dot_mis: [usize; 3],
    fwd_comp: [usize; 3],
    fwd_mis: [usize; 3],
    copy_comp: [usize; 3],
    copy_mis: [usize; 3],
}

impl KernelCounts {
    fn add(&mut self, other: &KernelCounts) {
        for i in 0..3 {
            self.dot_comp[i] += other.dot_comp[i];
            self.dot_mis[i] += other.dot_mis[i];
            self.fwd_comp[i] += other.fwd_comp[i];
            self.fwd_mis[i] += other.fwd_mis[i];
            self.copy_comp[i] += other.copy_comp[i];
            self.copy_mis[i] += other.copy_mis[i];
        }
    }

    fn used(&self, i: usize) -> bool {
        self.dot_comp[i] + self.fwd_comp[i] + self.copy_comp[i] > 0
    }

    fn mismatches(&self) -> usize {
        (0..3)
            .map(|i| self.dot_mis[i] + self.fwd_mis[i] + self.copy_mis[i])
            .sum()
    }
}

fn print_kernel_lines(
    tag: &str,
    kernels: &[CpuKernel],
    counts: &KernelCounts,
    with_forward: bool,
) -> Result<(), String> {
    for &kernel in kernels {
        if !kernel.available() {
            return Err(format!(
                "selected CPU kernel {} is not available",
                kernel.name()
            ));
        }
        let i = kidx(kernel);
        let used = counts.used(i);
        if with_forward {
            println!(
                "[{tag}] kernel={} available={} used={} dot={}/{} forward={}/{} copy={}/{}",
                kernel.name(),
                kernel.available(),
                used,
                counts.dot_mis[i],
                counts.dot_comp[i],
                counts.fwd_mis[i],
                counts.fwd_comp[i],
                counts.copy_mis[i],
                counts.copy_comp[i],
            );
        } else {
            println!(
                "[{tag}] kernel={} available={} used={} dot={}/{} copy={}/{}",
                kernel.name(),
                kernel.available(),
                used,
                counts.dot_mis[i],
                counts.dot_comp[i],
                counts.copy_mis[i],
                counts.copy_comp[i],
            );
        }
        if kernel == CpuKernel::Avx512 && !used {
            return Err("kernel=avx512 was selected but no comparison executed it".into());
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Bitwise comparison helpers
// ---------------------------------------------------------------------------

fn ordered_bits(x: f32) -> u32 {
    let bits = x.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

fn ulp_distance(a: f32, b: f32) -> Option<u64> {
    if a.to_bits() == b.to_bits() {
        Some(0)
    } else if a.is_nan() || b.is_nan() {
        None
    } else {
        let oa = ordered_bits(a) as i64;
        let ob = ordered_bits(b) as i64;
        Some((oa - ob).unsigned_abs())
    }
}

#[derive(Clone, Default)]
struct BitDiff {
    total: usize,
    mismatches: usize,
    max_ulp: u64,
    max_abs: f64,
    nonfinite: usize,
    samples: Vec<String>,
}

impl BitDiff {
    fn record<F: FnOnce() -> String>(&mut self, got: f32, want: f32, ctx: F) {
        self.total += 1;
        if got.to_bits() == want.to_bits() {
            return;
        }
        self.mismatches += 1;
        let ulp = ulp_distance(got, want);
        match ulp {
            Some(u) => {
                if u > self.max_ulp {
                    self.max_ulp = u;
                }
            }
            None => self.nonfinite += 1,
        }
        let abs = (got as f64 - want as f64).abs();
        if abs.is_finite() && abs > self.max_abs {
            self.max_abs = abs;
        }
        if self.samples.len() < MAX_SAMPLES {
            self.samples.push(format!(
                "{} got={} ({:#010x}) want={} ({:#010x}) ulp={} abs={:.6e}",
                ctx(),
                got,
                got.to_bits(),
                want,
                want.to_bits(),
                ulp.map(|u| u.to_string()).unwrap_or_else(|| "nan".into()),
                abs,
            ));
        }
    }

    fn absorb(&mut self, other: &BitDiff) {
        self.total += other.total;
        self.mismatches += other.mismatches;
        if other.max_ulp > self.max_ulp {
            self.max_ulp = other.max_ulp;
        }
        if other.max_abs > self.max_abs {
            self.max_abs = other.max_abs;
        }
        self.nonfinite += other.nonfinite;
        for s in &other.samples {
            if self.samples.len() < MAX_SAMPLES {
                self.samples.push(s.clone());
            }
        }
    }

    fn max_ulp_display(&self) -> String {
        if self.nonfinite > 0 {
            format!("{}(+{} nonfinite)", self.max_ulp, self.nonfinite)
        } else {
            self.max_ulp.to_string()
        }
    }
}

#[derive(Clone, Default)]
struct ByteDiff {
    cases: usize,
    bad_cases: usize,
    total_bytes: usize,
    mismatched_bytes: usize,
    samples: Vec<String>,
}

impl ByteDiff {
    fn record_case(&mut self, label: &str, got: &[u8], want: &[u8]) {
        self.cases += 1;
        self.total_bytes += want.len();
        if got.len() != want.len() {
            self.bad_cases += 1;
            self.mismatched_bytes += want.len().max(got.len());
            if self.samples.len() < MAX_SAMPLES {
                self.samples.push(format!(
                    "{label}: length mismatch got={} want={}",
                    got.len(),
                    want.len()
                ));
            }
            return;
        }
        let mut bad = 0usize;
        let mut first: Option<usize> = None;
        for i in 0..want.len() {
            if got[i] != want[i] {
                bad += 1;
                if first.is_none() {
                    first = Some(i);
                }
            }
        }
        self.mismatched_bytes += bad;
        if bad > 0 {
            self.bad_cases += 1;
            if self.samples.len() < MAX_SAMPLES {
                let i = first.unwrap();
                let block = i / Q8_BYTES;
                let within = i % Q8_BYTES;
                let mut s = format!(
                    "{label}: {bad}/{} bytes differ, first block={block} off={within} gpu={:#04x} cpu={:#04x}",
                    want.len(),
                    got[i],
                    want[i]
                );
                if within < 4 {
                    let g = u32::from_le_bytes([got[i], got[i + 1], got[i + 2], got[i + 3]]);
                    let c =
                        u32::from_le_bytes([want[i], want[i + 1], want[i + 2], want[i + 3]]);
                    s.push_str(&format!(" d_gpu={:#010x} d_cpu={:#010x}", g, c));
                }
                self.samples.push(s);
            }
        }
    }

}

fn print_bit_samples(tag: &str, name: &str, diff: &BitDiff) {
    if diff.mismatches == 0 {
        return;
    }
    println!(
        "[{tag}] {name}: mismatches={} total={} max_ulp={} max_abs={:.6e}",
        diff.mismatches,
        diff.total,
        diff.max_ulp_display(),
        diff.max_abs
    );
    for s in &diff.samples {
        println!("[{tag}]   sample {s}");
    }
}

fn print_byte_samples(tag: &str, name: &str, diff: &ByteDiff) {
    if diff.mismatched_bytes == 0 {
        return;
    }
    println!(
        "[{tag}] {name}: bad_cases={}/{} mismatched_bytes={}/{}",
        diff.bad_cases, diff.cases, diff.mismatched_bytes, diff.total_bytes
    );
    for s in &diff.samples {
        println!("[{tag}]   sample {s}");
    }
}

// ---------------------------------------------------------------------------
// Data and GPU helpers
// ---------------------------------------------------------------------------

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn random_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            let r = (next_u64(&mut state) % 2_000_000) as f32 / 1_000_000.0 - 1.0;
            r * scale
        })
        .collect()
}

/// Random bytes for a valid matrix of `dtype` (`rows` x `cols`).
///
/// The block scale is forced to f16 1.0 for every format except IQ1_M, whose
/// packed s16 scale bits are forced to 0x3c00 exactly like the kernel tests.
fn make_matrix(dtype: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let bs = dtype.type_size_bytes();
    let n_blocks = cols / QK_K;
    let mut state = seed;
    let mut out = vec![0u8; rows * n_blocks * bs];
    for r in 0..rows {
        for b in 0..n_blocks {
            let base = (r * n_blocks + b) * bs;
            for v in &mut out[base..base + bs] {
                *v = next_u64(&mut state) as u8;
            }
            if dtype == GgmlType::IQ1M {
                out[base + 49] = (out[base + 49] & 0x0f) | 0x30;
                out[base + 51] = (out[base + 51] & 0x0f) | 0xc0;
                out[base + 53] &= 0x0f;
                out[base + 55] &= 0x0f;
            } else {
                out[base] = 0x00;
                out[base + 1] = 0x3c;
            }
        }
    }
    out
}

fn q8_blocks_to_bytes(blocks: &[Q8KBlock]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() * Q8_BYTES);
    for b in blocks {
        out.extend_from_slice(&b.d.to_le_bytes());
        for &q in &b.qs {
            out.push(q as u8);
        }
    }
    out
}

fn cpu_q8k_bytes(x: &[f32]) -> Result<(Vec<u8>, usize), String> {
    let blocks = quant::quantize_q8k(x)?;
    Ok((q8_blocks_to_bytes(&blocks), blocks.len()))
}

fn load_f32_file(path: &Path, expected: Option<usize>) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "{}: byte length {} is not a multiple of 4",
            path.display(),
            bytes.len()
        ));
    }
    let n = bytes.len() / 4;
    if let Some(expected) = expected {
        if n != expected {
            return Err(format!(
                "{}: expected {expected} f32 values, got {n}",
                path.display()
            ));
        }
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn load_u32_file(path: &Path, expected: Option<usize>) -> Result<Vec<u32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "{}: byte length {} is not a multiple of 4",
            path.display(),
            bytes.len()
        ));
    }
    let n = bytes.len() / 4;
    if let Some(expected) = expected {
        if n != expected {
            return Err(format!(
                "{}: expected {expected} u32 values, got {n}",
                path.display()
            ));
        }
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn capture_dirs(root: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for name in ["capital_pos5", "water_pos5"] {
        let dir = root.join(name);
        if dir.is_dir() {
            out.push((name.to_string(), dir));
        }
    }
    out
}

fn capture_layer_ids(dir: &Path, prefix: &str) -> Result<Vec<usize>, String> {
    let mut ids = Vec::new();
    for entry in
        fs::read_dir(dir).map_err(|e| format!("failed to read {}: {e}", dir.display()))?
    {
        let entry = entry.map_err(|e| format!("failed to read {}: {e}", dir.display()))?;
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(rest) = name.strip_prefix(prefix) {
            if let Some(num) = rest.strip_suffix(".bin") {
                if let Ok(id) = num.parse::<usize>() {
                    ids.push(id);
                }
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

fn gpu_relu_sqr_buf(
    x_dev: &DeviceBuf<f32>,
    n: usize,
    stream: &GpuStream,
) -> Result<(DeviceBuf<f32>, Vec<f32>), String> {
    let mut out_dev = DeviceBuf::<f32>::alloc(n)?;
    gpu::nano_relu_sqr_f32(x_dev, &mut out_dev, n, Some(stream))?;
    let host = out_dev.to_vec(Some(stream))?;
    Ok((out_dev, host))
}

fn gpu_relu_sqr_dev(
    x: &[f32],
    stream: &GpuStream,
) -> Result<(DeviceBuf<f32>, Vec<f32>), String> {
    if x.is_empty() {
        return Err("relu_sqr input is empty".into());
    }
    let x_dev = DeviceBuf::from_slice(x, Some(stream))?;
    gpu_relu_sqr_buf(&x_dev, x.len(), stream)
}

fn gpu_quantize_q8k_dev(
    x: &[f32],
    stream: &GpuStream,
) -> Result<(DeviceBuf<u8>, Vec<u8>, usize), String> {
    if x.is_empty() || x.len() % QK_K != 0 {
        return Err(format!(
            "quantize input length {} is not a positive multiple of {QK_K}",
            x.len()
        ));
    }
    let n_blocks = x.len() / QK_K;
    let x_dev = DeviceBuf::from_slice(x, Some(stream))?;
    let mut out_dev = DeviceBuf::<u8>::alloc(n_blocks * Q8_BYTES)?;
    gpu::nano_moe_quantize_q8k_f32(&x_dev, &mut out_dev, n_blocks, Some(stream))?;
    let host = out_dev.to_vec(Some(stream))?;
    Ok((out_dev, host, n_blocks))
}

#[allow(clippy::too_many_arguments)]
fn gpu_dot_dev(
    q8_dev: &DeviceBuf<u8>,
    table: &DeviceBuf<u64>,
    ids: &DeviceBuf<u32>,
    used: usize,
    rows: usize,
    n_blocks: usize,
    dtype: GgmlType,
    block_bytes: usize,
    down_offset: usize,
    q8_choice_stride_blocks: usize,
    n_expert: usize,
    stream: &GpuStream,
) -> Result<(DeviceBuf<f32>, Vec<f32>), String> {
    let mut out = DeviceBuf::<f32>::alloc(used * rows)?;
    gpu::nano_moe_expert_dot_f32(
        q8_dev,
        table,
        ids,
        &mut out,
        used,
        rows,
        n_blocks,
        dtype.to_u32(),
        block_bytes,
        down_offset,
        q8_choice_stride_blocks,
        n_expert,
        Some(stream),
    )?;
    let host = out.to_vec(Some(stream))?;
    Ok((out, host))
}

#[allow(clippy::too_many_arguments)]
fn gpu_dot_bytes(
    q8_bytes: &[u8],
    table: &DeviceBuf<u64>,
    ids: &DeviceBuf<u32>,
    used: usize,
    rows: usize,
    n_blocks: usize,
    dtype: GgmlType,
    block_bytes: usize,
    down_offset: usize,
    q8_choice_stride_blocks: usize,
    n_expert: usize,
    stream: &GpuStream,
) -> Result<Vec<f32>, String> {
    let q8_dev = DeviceBuf::from_slice(q8_bytes, Some(stream))?;
    let (_, host) = gpu_dot_dev(
        &q8_dev,
        table,
        ids,
        used,
        rows,
        n_blocks,
        dtype,
        block_bytes,
        down_offset,
        q8_choice_stride_blocks,
        n_expert,
        stream,
    )?;
    Ok(host)
}

/// The host-libm activation used by the historical reference CPU captures.
/// The CPU expert path aligned `expert::relu_sqr` with the GPU device `tanhf` lowering,
/// so this helper is kept only to reproduce the old CPU capture bytes.
#[inline]
fn relu_sqr_libm(x: f32) -> f32 {
    let y = 16.0 * (x / 16.0).tanh();
    let r = if y > 0.0 { y } else { 0.0 };
    r * r
}

/// Slow CPU reference for a full expert forward, using `quant::dot_row_q8k`
/// and `expert::relu_sqr` directly.  Rows are independent and are evaluated
/// in parallel, but the arithmetic per row is the scalar reference order.
#[allow(clippy::too_many_arguments)]
fn slow_expert_forward(
    up_dtype: GgmlType,
    down_dtype: GgmlType,
    d: usize,
    f: usize,
    up: &[u8],
    down: &[u8],
    latent: &[f32],
    tokens: usize,
    up_out: &mut [f32],
    down_out: &mut [f32],
) -> Result<(), String> {
    if tokens == 0 || tokens > MAX_TOKENS {
        return Err(format!("slow reference supports 1..={MAX_TOKENS} tokens"));
    }
    if d % 256 != 0 || f % 256 != 0 {
        return Err("slow reference needs dimensions divisible by 256".into());
    }
    if latent.len() != tokens * d {
        return Err("slow reference latent length mismatch".into());
    }
    let up_blocks = d / QK_K;
    let up_row_bytes = quant::row_bytes(up_dtype, d)?;
    let down_row_bytes = quant::row_bytes(down_dtype, f)?;
    if up.len() != f * up_row_bytes || down.len() != d * down_row_bytes {
        return Err("slow reference matrix byte size mismatch".into());
    }
    if up_out.len() < tokens * f || down_out.len() < tokens * d {
        return Err("slow reference output length mismatch".into());
    }
    let q_latent = quant::quantize_q8k(latent)?;
    let up_rows: Vec<Vec<f32>> = (0..tokens)
        .into_par_iter()
        .map(|t| {
            let q = &q_latent[t * up_blocks..(t + 1) * up_blocks];
            (0..f)
                .into_par_iter()
                .map(|r| {
                    quant::dot_row_q8k(
                        up_dtype,
                        &up[r * up_row_bytes..(r + 1) * up_row_bytes],
                        q,
                    )
                })
                .collect::<Result<Vec<f32>, String>>()
        })
        .collect::<Result<Vec<Vec<f32>>, String>>()?;
    for t in 0..tokens {
        up_out[t * f..(t + 1) * f].copy_from_slice(&up_rows[t]);
    }
    let q_acts: Vec<Vec<Q8KBlock>> = up_rows
        .iter()
        .map(|v| {
            let act: Vec<f32> = v.iter().map(|&x| relu_sqr(x)).collect();
            quant::quantize_q8k(&act)
        })
        .collect::<Result<Vec<Vec<Q8KBlock>>, String>>()?;
    let down_rows: Vec<Vec<f32>> = (0..tokens)
        .into_par_iter()
        .map(|t| {
            let q = &q_acts[t];
            (0..d)
                .into_par_iter()
                .map(|r| {
                    quant::dot_row_q8k(
                        down_dtype,
                        &down[r * down_row_bytes..(r + 1) * down_row_bytes],
                        q,
                    )
                })
                .collect::<Result<Vec<f32>, String>>()
        })
        .collect::<Result<Vec<Vec<f32>>, String>>()?;
    for t in 0..tokens {
        down_out[t * d..(t + 1) * d].copy_from_slice(&down_rows[t]);
    }
    Ok(())
}

fn reference_dot_rows(
    dtype: GgmlType,
    matrix: &[u8],
    rows: usize,
    row_bytes: usize,
    n_blocks: usize,
    q8: &[Q8KBlock],
    tokens: usize,
) -> Result<Vec<f32>, String> {
    if matrix.len() < rows * row_bytes {
        return Err("reference_dot_rows matrix too small".into());
    }
    let per_token: Vec<Vec<f32>> = (0..tokens)
        .into_par_iter()
        .map(|t| {
            let q = &q8[t * n_blocks..(t + 1) * n_blocks];
            (0..rows)
                .into_par_iter()
                .map(|r| {
                    quant::dot_row_q8k(
                        dtype,
                        &matrix[r * row_bytes..(r + 1) * row_bytes],
                        q,
                    )
                })
                .collect::<Result<Vec<f32>, String>>()
        })
        .collect::<Result<Vec<Vec<f32>>, String>>()?;
    let mut out = Vec::with_capacity(tokens * rows);
    for v in per_token {
        out.extend_from_slice(&v);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Mode: activation
// ---------------------------------------------------------------------------

fn run_activation(opts: &Options, stream: &GpuStream) -> Result<bool, String> {
    let t0 = Instant::now();
    let dirs = capture_dirs(&opts.captures);
    if dirs.is_empty() {
        return Err(format!(
            "no capital_pos5 or water_pos5 capture directory under {}",
            opts.captures.display()
        ));
    }
    let mut total = BitDiff::default();
    let mut examples: Vec<String> = Vec::new();
    let mut files = 0usize;
    let mut layers_seen = 0usize;
    for (dir_name, dir) in &dirs {
        let mut ids = capture_layer_ids(dir, "ffn_moe_up-")?;
        if let Some(n) = opts.layers {
            ids.truncate(n);
        }
        if ids.is_empty() {
            println!("[activation] {dir_name}: no ffn_moe_up captures");
            continue;
        }
        for &il in &ids {
            let path = dir.join(format!("ffn_moe_up-{il}.bin"));
            let x = load_f32_file(&path, None)?;
            if x.is_empty() {
                return Err(format!("{}: empty activation capture", path.display()));
            }
            let (_, got) = gpu_relu_sqr_dev(&x, stream)?;
            if got.len() != x.len() {
                return Err(format!(
                    "{}: GPU returned {} values, expected {}",
                    path.display(),
                    got.len(),
                    x.len()
                ));
            }
            let mut file_diff = BitDiff::default();
            for i in 0..x.len() {
                let want = relu_sqr(x[i]);
                let g = got[i];
                if examples.len() < 3 {
                    examples.push(format!(
                        "dir={dir_name} layer={il} i={i} x={} ({:#010x}) cpu={} ({:#010x}) gpu={} ({:#010x})",
                        x[i],
                        x[i].to_bits(),
                        want,
                        want.to_bits(),
                        g,
                        g.to_bits()
                    ));
                }
                file_diff.record(g, want, || {
                    format!(
                        "dir={dir_name} layer={il} i={i} x={} ({:#010x})",
                        x[i],
                        x[i].to_bits()
                    )
                });
            }
            total.absorb(&file_diff);
            files += 1;
            layers_seen += 1;
            println!(
                "[activation] {dir_name} layer {il:>2}: elements={} mismatches={}/{} max_ulp={} max_abs={:.6e}",
                x.len(),
                file_diff.mismatches,
                file_diff.total,
                file_diff.max_ulp_display(),
                file_diff.max_abs
            );
        }
    }
    println!("[activation] examples (x, cpu relu_sqr, gpu relu_sqr):");
    for e in &examples {
        println!("[activation]   {e}");
    }
    print_bit_samples("activation", "activation", &total);
    println!(
        "[activation] summary: files={} layers={} elements={} mismatches={}/{} max_ulp={} max_abs={:.6e} nonfinite={} elapsed={:.2}s",
        files,
        layers_seen,
        total.total,
        total.mismatches,
        total.total,
        total.max_ulp_display(),
        total.max_abs,
        total.nonfinite,
        t0.elapsed().as_secs_f64()
    );

    // Random and boundary inputs.  The real captures are mostly in the
    // polynomial range, so this covers the exp2/reciprocal range, huge/tiny
    // magnitudes, NaNs and both branch-boundary values.
    let mut state = 0x0123_4567_89ab_cdefu64;
    let mut xr: Vec<f32> = Vec::with_capacity(525_000);
    for _ in 0..131_072 {
        let u = next_u64(&mut state);
        let r = (u >> 40) as f32 / 16_777_216.0; // [0, 1)
        xr.push(r * 32.0 - 16.0);
        let u = next_u64(&mut state);
        let r = (u >> 40) as f32 / 16_777_216.0;
        xr.push(r * 200.0 - 100.0);
        let u = next_u64(&mut state);
        xr.push(f32::from_bits(u as u32));
        let u = next_u64(&mut state);
        xr.push(f32::from_bits((u as u32) & 0x807f_ffff)); // subnormals
    }
    for bits in [
        0x0000_0000u32, 0x8000_0000, 0x0000_0001, 0x8000_0001, 0x007f_ffff,
        0x807f_ffff, 0x0080_0000, 0x8080_0000, 0x3f80_0000, 0xbf80_0000,
        0x411f_ffff, 0x4120_0000, 0x4120_0001, 0xc11f_ffff, 0xc120_0000,
        0xc120_0001, 0x417f_ffff, 0x4180_0000, 0x4180_0001, 0x4180_0002,
        0x4200_0000, 0x42c8_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x7f80_0000,
        0xff80_0000, 0x7fc0_0000, 0xffc0_0000, 0x7f80_0001, 0xff80_0001,
    ] {
        xr.push(f32::from_bits(bits));
    }
    let (_, got_r) = gpu_relu_sqr_dev(&xr, stream)?;
    let mut random_diff = BitDiff::default();
    for i in 0..xr.len() {
        let want = relu_sqr(xr[i]);
        random_diff.record(got_r[i], want, || {
            format!(
                "random i={i} x={} ({:#010x})",
                xr[i],
                xr[i].to_bits()
            )
        });
    }
    print_bit_samples("activation-random", "random activation", &random_diff);
    println!(
        "[activation-random] elements={} mismatches={}/{} max_ulp={} max_abs={:.6e} nonfinite={} elapsed={:.2}s",
        random_diff.total,
        random_diff.mismatches,
        random_diff.total,
        random_diff.max_ulp_display(),
        random_diff.max_abs,
        random_diff.nonfinite,
        t0.elapsed().as_secs_f64()
    );
    let ok = total.mismatches == 0 && random_diff.mismatches == 0;
    println!("[activation] {}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}

// ---------------------------------------------------------------------------
// Mode: q8quant
// ---------------------------------------------------------------------------

fn check_q8_case(
    label: &str,
    x: &[f32],
    diff: &mut ByteDiff,
    stream: &GpuStream,
) -> Result<(), String> {
    let (want, n_blocks) = cpu_q8k_bytes(x)?;
    let (_, got, gpu_blocks) = gpu_quantize_q8k_dev(x, stream)?;
    if gpu_blocks != n_blocks || got.len() != want.len() {
        return Err(format!(
            "{label}: block/byte count mismatch gpu_blocks={gpu_blocks} cpu_blocks={n_blocks} gpu_bytes={} cpu_bytes={}",
            got.len(),
            want.len()
        ));
    }
    let before = diff.mismatched_bytes;
    diff.record_case(label, &got, &want);
    println!(
        "[q8quant] {label:<34} blocks={n_blocks:<4} mismatched_bytes={}/{}",
        diff.mismatched_bytes - before,
        want.len()
    );
    Ok(())
}

fn run_q8quant(opts: &Options, stream: &GpuStream) -> Result<bool, String> {
    let t0 = Instant::now();
    let cpu = NanoCpuModel::open(Path::new(&opts.model))?;
    let cfg = &cpu.cfg;
    let dirs = capture_dirs(&opts.captures);
    let mut layers: Vec<usize> = (0..cfg.n_layer).filter(|&il| cfg.is_moe(il)).collect();
    if let Some(n) = opts.layers {
        layers.truncate(n);
    }
    let mut diff = ByteDiff::default();
    let mut real_cases = 0usize;
    if dirs.is_empty() {
        println!("[q8quant] no capture directories found; running random vectors only");
    }
    for (dir_name, dir) in &dirs {
        for &il in &layers {
            let f = cfg.n_ff_exp[il];
            let shortcut_path = dir.join(format!("moe_shortcut-{il}.bin"));
            if !shortcut_path.is_file() {
                println!(
                    "[q8quant] {dir_name} layer {il}: missing {}, skipped",
                    shortcut_path.display()
                );
                continue;
            }
            let shortcut = load_f32_file(&shortcut_path, Some(cfg.n_embd))?;
            let latent = cpu.moe_latent(il, &shortcut)?;
            check_q8_case(
                &format!("{dir_name} layer {il:>2} latent"),
                &latent,
                &mut diff,
                stream,
            )?;
            real_cases += 1;

            let up_path = dir.join(format!("ffn_moe_up-{il}.bin"));
            let up = load_f32_file(&up_path, Some(f * cfg.n_expert_used))?;
            let act: Vec<f32> = up.iter().map(|&v| relu_sqr(v)).collect();
            check_q8_case(
                &format!("{dir_name} layer {il:>2} act"),
                &act,
                &mut diff,
                stream,
            )?;
            real_cases += 1;
        }
    }

    // Random vectors and a few edge cases.
    let mut cases: Vec<(String, Vec<f32>)> = Vec::new();
    for (i, (blocks, scale)) in [(1usize, 2.5f32), (3, 1.75), (5, 0.9), (16, 0.5)]
        .into_iter()
        .enumerate()
    {
        cases.push((
            format!("random_{blocks}blocks"),
            random_vec(
                blocks * QK_K,
                0x1234_5678_9abc_def0u64.wrapping_add(i as u64 * 0x9e37_79b9),
                scale,
            ),
        ));
    }
    cases.push(("halfway".into(), {
        let mut v = vec![0.0f32; QK_K];
        v[0] = 127.0;
        for i in 1..=32 {
            let x = i as f32 - 0.5;
            v[i] = if i % 2 == 0 { x } else { -x };
        }
        v
    }));
    cases.push(("zeros".into(), vec![0.0f32; QK_K]));
    cases.push(("tiny".into(), vec![1.0e-30f32; QK_K * 2]));
    cases.push(("huge".into(), vec![1.0e30f32; QK_K * 2]));
    for (label, x) in &cases {
        check_q8_case(label, x, &mut diff, stream)?;
    }

    print_byte_samples("q8quant", "quantizer", &diff);
    let ok = diff.mismatched_bytes == 0;
    println!(
        "[q8quant] summary: real_vectors={} random_cases={} cases={} bad_cases={}/{} bytes={} mismatched_bytes={}/{} elapsed={:.2}s",
        real_cases,
        cases.len(),
        diff.cases,
        diff.bad_cases,
        diff.cases,
        diff.total_bytes,
        diff.mismatched_bytes,
        diff.total_bytes,
        t0.elapsed().as_secs_f64()
    );
    println!("[q8quant] {}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}

// ---------------------------------------------------------------------------
// Mode: random
// ---------------------------------------------------------------------------

fn run_random(opts: &Options, stream: &GpuStream) -> Result<bool, String> {
    let t0 = Instant::now();
    let max_tokens = opts.tokens.min(MAX_TOKENS);
    let up_blocks = RANDOM_D / QK_K;
    let down_blocks = RANDOM_F / QK_K;
    let mut total_gpu_up = BitDiff::default();
    let mut total_gpu_down = BitDiff::default();
    let mut total_kernel_up: [BitDiff; 3] = std::array::from_fn(|_| BitDiff::default());
    let mut total_kernel_down: [BitDiff; 3] = std::array::from_fn(|_| BitDiff::default());
    let mut total_copy_down: [BitDiff; 3] = std::array::from_fn(|_| BitDiff::default());
    let mut total_counts = KernelCounts::default();

    for (fi, &dtype) in EXPERT_FORMATS.iter().enumerate() {
        let rows_up = RANDOM_F.min(opts.rows);
        let rows_down = RANDOM_D.min(opts.rows);
        let up_row_bytes = quant::row_bytes(dtype, RANDOM_D)?;
        let down_row_bytes = quant::row_bytes(dtype, RANDOM_F)?;
        let up = make_matrix(dtype, rows_up, RANDOM_D, 0x1111_0000u64 ^ (fi as u64) * 0x100);
        let down = make_matrix(
            dtype,
            rows_down,
            RANDOM_F,
            0x2222_0000u64 ^ (fi as u64) * 0x100,
        );
        let copy_len = unpacked_down_bytes(dtype, rows_down, RANDOM_F)?;
        let mut copy = vec![0u8; copy_len];
        build_unpacked_down(dtype, rows_down, RANDOM_F, &down, &mut copy)?;

        // Slot: up rows followed by the aligned down rows, as the model lays
        // out one expert slot.  For a single matrix the table has one entry
        // and expert id 0.
        let up_per = rows_up * up_row_bytes;
        let down_per = rows_down * down_row_bytes;
        let down_off = (up_per + 15) & !15;
        let slot_len = down_off + down_per;
        let mut slot = vec![0u8; slot_len];
        slot[..up_per].copy_from_slice(&up);
        slot[down_off..down_off + down_per].copy_from_slice(&down);
        let slot_buf = DeviceBuf::from_slice(&slot, Some(stream))?;
        let table = DeviceBuf::from_slice(&[slot_buf.device_ptr() as u64], Some(stream))?;
        let ids = DeviceBuf::from_slice(&[0u32], Some(stream))?;

        let mut fmt_gpu_up = BitDiff::default();
        let mut fmt_gpu_down = BitDiff::default();
        let mut fmt_kernel_up: [BitDiff; 3] = std::array::from_fn(|_| BitDiff::default());
        let mut fmt_kernel_down: [BitDiff; 3] = std::array::from_fn(|_| BitDiff::default());
        let mut fmt_copy_down: [BitDiff; 3] = std::array::from_fn(|_| BitDiff::default());
        let mut fmt_counts = KernelCounts::default();

        for tokens in 1..=max_tokens {
            let latent = random_vec(
                tokens * RANDOM_D,
                0x3333_0000u64 ^ (fi as u64) * 0x1000 ^ tokens as u64,
                1.5,
            );
            let act = random_vec(
                tokens * RANDOM_F,
                0x4444_0000u64 ^ (fi as u64) * 0x1000 ^ tokens as u64,
                0.9,
            );
            let q_latent = quant::quantize_q8k(&latent)?;
            let q_act = quant::quantize_q8k(&act)?;
            let q_latent_bytes = q8_blocks_to_bytes(&q_latent);
            let q_act_bytes = q8_blocks_to_bytes(&q_act);
            let ref_up = reference_dot_rows(
                dtype,
                &up,
                rows_up,
                up_row_bytes,
                up_blocks,
                &q_latent,
                tokens,
            )?;
            let ref_down = reference_dot_rows(
                dtype,
                &down,
                rows_down,
                down_row_bytes,
                down_blocks,
                &q_act,
                tokens,
            )?;

            // GPU: one call per token with the same single slot.
            for t in 0..tokens {
                let qb_up = &q_latent_bytes
                    [t * up_blocks * Q8_BYTES..(t + 1) * up_blocks * Q8_BYTES];
                let got_up = gpu_dot_bytes(
                    qb_up,
                    &table,
                    &ids,
                    1,
                    rows_up,
                    up_blocks,
                    dtype,
                    dtype.type_size_bytes(),
                    0,
                    0,
                    1,
                    stream,
                )?;
                for r in 0..rows_up {
                    let want = ref_up[t * rows_up + r];
                    let got = got_up[r];
                    fmt_gpu_up.record(got, want, || {
                        format!(
                            "{dtype:?} tokens={tokens} token={t} gpu up row={r}"
                        )
                    });
                }
                let qb_down =
                    &q_act_bytes[t * down_blocks * Q8_BYTES..(t + 1) * down_blocks * Q8_BYTES];
                let got_down = gpu_dot_bytes(
                    qb_down,
                    &table,
                    &ids,
                    1,
                    rows_down,
                    down_blocks,
                    dtype,
                    dtype.type_size_bytes(),
                    down_off,
                    0,
                    1,
                    stream,
                )?;
                for r in 0..rows_down {
                    let want = ref_down[t * rows_down + r];
                    let got = got_down[r];
                    fmt_gpu_down.record(got, want, || {
                        format!(
                            "{dtype:?} tokens={tokens} token={t} gpu down row={r}"
                        )
                    });
                }
            }

            for &kernel in &opts.kernels {
                let ki = kidx(kernel);
                // Direct CPU kernel, up.
                for r in 0..rows_up {
                    let row = &up[r * up_row_bytes..(r + 1) * up_row_bytes];
                    let mut tmp = [0.0f32; MAX_TOKENS];
                    dot_row(kernel, dtype, row, &q_latent, up_blocks, tokens, &mut tmp)?;
                    for t in 0..tokens {
                        let want = ref_up[t * rows_up + r];
                        let got = tmp[t];
                        fmt_counts.dot_comp[ki] += 1;
                        if got.to_bits() != want.to_bits() {
                            fmt_counts.dot_mis[ki] += 1;
                        }
                        fmt_kernel_up[ki].record(got, want, || {
                            format!(
                                "{dtype:?} kernel={} tokens={tokens} token={t} up row={r}",
                                kernel.name()
                            )
                        });
                    }
                }
                // Direct CPU kernel, down.
                for r in 0..rows_down {
                    let row = &down[r * down_row_bytes..(r + 1) * down_row_bytes];
                    let mut tmp = [0.0f32; MAX_TOKENS];
                    dot_row(
                        kernel,
                        dtype,
                        row,
                        &q_act,
                        down_blocks,
                        tokens,
                        &mut tmp,
                    )?;
                    for t in 0..tokens {
                        let want = ref_down[t * rows_down + r];
                        let got = tmp[t];
                        fmt_counts.dot_comp[ki] += 1;
                        if got.to_bits() != want.to_bits() {
                            fmt_counts.dot_mis[ki] += 1;
                        }
                        fmt_kernel_down[ki].record(got, want, || {
                            format!(
                                "{dtype:?} kernel={} tokens={tokens} token={t} down row={r}",
                                kernel.name()
                            )
                        });
                    }
                }
                // Unpacked down copy path.
                let mut out = vec![0.0f32; tokens * rows_down];
                dot_rows_unpacked(
                    kernel,
                    dtype,
                    rows_down,
                    RANDOM_F,
                    &copy,
                    &q_act,
                    tokens,
                    &mut out,
                )?;
                for t in 0..tokens {
                    for r in 0..rows_down {
                        let want = ref_down[t * rows_down + r];
                        let got = out[t * rows_down + r];
                        fmt_counts.copy_comp[ki] += 1;
                        if got.to_bits() != want.to_bits() {
                            fmt_counts.copy_mis[ki] += 1;
                        }
                        fmt_copy_down[ki].record(got, want, || {
                            format!(
                                "{dtype:?} kernel={} tokens={tokens} token={t} copy down row={r}",
                                kernel.name()
                            )
                        });
                    }
                }
            }
        }

        let fmt_bad = fmt_gpu_up.mismatches
            + fmt_gpu_down.mismatches
            + fmt_kernel_up.iter().map(|d| d.mismatches).sum::<usize>()
            + fmt_kernel_down.iter().map(|d| d.mismatches).sum::<usize>()
            + fmt_copy_down.iter().map(|d| d.mismatches).sum::<usize>();
        println!(
            "[random] {dtype:?} up_rows={rows_up} down_rows={rows_down} tokens=1..={max_tokens} gpu_up={}/{} gpu_down={}/{} {}",
            fmt_gpu_up.mismatches,
            fmt_gpu_up.total,
            fmt_gpu_down.mismatches,
            fmt_gpu_down.total,
            if fmt_bad == 0 { "OK" } else { "MISMATCH" }
        );
        for &kernel in &opts.kernels {
            let ki = kidx(kernel);
            println!(
                "[random] {dtype:?} kernel={} dot={}/{} copy={}/{}",
                kernel.name(),
                fmt_counts.dot_mis[ki],
                fmt_counts.dot_comp[ki],
                fmt_counts.copy_mis[ki],
                fmt_counts.copy_comp[ki]
            );
        }

        total_gpu_up.absorb(&fmt_gpu_up);
        total_gpu_down.absorb(&fmt_gpu_down);
        for ki in 0..3 {
            total_kernel_up[ki].absorb(&fmt_kernel_up[ki]);
            total_kernel_down[ki].absorb(&fmt_kernel_down[ki]);
            total_copy_down[ki].absorb(&fmt_copy_down[ki]);
        }
        total_counts.add(&fmt_counts);
    }

    print_bit_samples("random", "gpu up", &total_gpu_up);
    print_bit_samples("random", "gpu down", &total_gpu_down);
    for &kernel in &opts.kernels {
        let ki = kidx(kernel);
        print_bit_samples("random", &format!("kernel={} up", kernel.name()), &total_kernel_up[ki]);
        print_bit_samples(
            "random",
            &format!("kernel={} down", kernel.name()),
            &total_kernel_down[ki],
        );
        print_bit_samples(
            "random",
            &format!("kernel={} copy down", kernel.name()),
            &total_copy_down[ki],
        );
    }
    print_kernel_lines("random", &opts.kernels, &total_counts, false)?;

    let bad = total_gpu_up.mismatches
        + total_gpu_down.mismatches
        + total_counts.mismatches();
    let f32_total = total_gpu_up.total
        + total_gpu_down.total
        + (0..3)
            .map(|ki| {
                total_kernel_up[ki].total
                    + total_kernel_down[ki].total
                    + total_copy_down[ki].total
            })
            .sum::<usize>();
    let ok = bad == 0;
    println!(
        "[random] summary: formats={} up_rows={} down_rows={} tokens=1..={max_tokens} f32_values={} mismatches={} gpu_mismatches={} kernel_mismatches={} elapsed={:.2}s",
        EXPERT_FORMATS.len(),
        RANDOM_F.min(opts.rows),
        RANDOM_D.min(opts.rows),
        f32_total,
        bad,
        total_gpu_up.mismatches + total_gpu_down.mismatches,
        total_counts.mismatches(),
        t0.elapsed().as_secs_f64()
    );
    println!("[random] {}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}

// ---------------------------------------------------------------------------
// Mode: real
// ---------------------------------------------------------------------------

struct RealTotals {
    iso_gpu_up: BitDiff,
    iso_gpu_down: BitDiff,
    iso_kernel_up: [BitDiff; 3],
    iso_kernel_down: [BitDiff; 3],
    iso_copy_down: [BitDiff; 3],
    fwd_up: [BitDiff; 3],
    fwd_down: [BitDiff; 3],
    fwd_copy_up: [BitDiff; 3],
    fwd_copy_down: [BitDiff; 3],
    chain_up: BitDiff,
    chain_act: BitDiff,
    chain_down: BitDiff,
    chain_q8_latent: ByteDiff,
    chain_q8_act: ByteDiff,
    act_iso: BitDiff,
    q8_act_iso: ByteDiff,
    capture_up: BitDiff,
    capture_down: BitDiff,
    counts: KernelCounts,
    layers: usize,
    experts: usize,
    tokens: usize,
    formats: Vec<String>,
}

impl RealTotals {
    fn new() -> Self {
        RealTotals {
            iso_gpu_up: BitDiff::default(),
            iso_gpu_down: BitDiff::default(),
            iso_kernel_up: std::array::from_fn(|_| BitDiff::default()),
            iso_kernel_down: std::array::from_fn(|_| BitDiff::default()),
            iso_copy_down: std::array::from_fn(|_| BitDiff::default()),
            fwd_up: std::array::from_fn(|_| BitDiff::default()),
            fwd_down: std::array::from_fn(|_| BitDiff::default()),
            fwd_copy_up: std::array::from_fn(|_| BitDiff::default()),
            fwd_copy_down: std::array::from_fn(|_| BitDiff::default()),
            chain_up: BitDiff::default(),
            chain_act: BitDiff::default(),
            chain_down: BitDiff::default(),
            chain_q8_latent: ByteDiff::default(),
            chain_q8_act: ByteDiff::default(),
            act_iso: BitDiff::default(),
            q8_act_iso: ByteDiff::default(),
            capture_up: BitDiff::default(),
            capture_down: BitDiff::default(),
            counts: KernelCounts::default(),
            layers: 0,
            experts: 0,
            tokens: 0,
            formats: Vec::new(),
        }
    }

    fn aggregate(&self) -> AggCounts {
        let mut a = AggCounts::default();
        for d in [&self.iso_gpu_up, &self.iso_gpu_down] {
            bit_acc(&mut a, d);
        }
        for arr in [
            &self.iso_kernel_up,
            &self.iso_kernel_down,
            &self.iso_copy_down,
            &self.fwd_up,
            &self.fwd_down,
            &self.fwd_copy_up,
            &self.fwd_copy_down,
        ] {
            for d in arr {
                bit_acc(&mut a, d);
            }
        }
        for d in [&self.chain_up, &self.chain_act, &self.chain_down, &self.act_iso] {
            bit_acc(&mut a, d);
        }
        for d in [&self.chain_q8_latent, &self.chain_q8_act, &self.q8_act_iso] {
            a.q8_bytes += d.total_bytes;
            a.q8_bad += d.mismatched_bytes;
        }
        for d in [&self.capture_up, &self.capture_down] {
            a.capture_total += d.total;
            a.capture_bad += d.mismatches;
        }
        a
    }
}

#[derive(Clone, Copy, Default)]
struct AggCounts {
    f32_total: usize,
    f32_bad: usize,
    q8_bytes: usize,
    q8_bad: usize,
    capture_total: usize,
    capture_bad: usize,
}

fn bit_acc(a: &mut AggCounts, d: &BitDiff) {
    a.f32_total += d.total;
    a.f32_bad += d.mismatches;
}

fn run_real(opts: &Options, stream: &GpuStream) -> Result<bool, String> {
    let t0 = Instant::now();
    let cpu = NanoCpuModel::open(Path::new(&opts.model))?;
    let cfg = &cpu.cfg;
    let gguf = &cpu.gguf;
    let base = opts.captures.join("capital_pos5");
    if !base.is_dir() {
        return Err(format!(
            "capture directory {} not found (real mode requires capital_pos5)",
            base.display()
        ));
    }
    let d = cfg.moe_latent_size;
    let n_expert = cfg.n_expert;
    let used_cap = cfg.n_expert_used;
    let max_tokens = opts.tokens.min(MAX_TOKENS);
    if d % QK_K != 0 {
        return Err(format!(
            "moe_latent_size {d} is not a multiple of {QK_K}"
        ));
    }
    let mut layers: Vec<usize> = (0..cfg.n_layer).filter(|&il| cfg.is_moe(il)).collect();
    if let Some(n) = opts.layers {
        layers.truncate(n);
    }
    if layers.is_empty() {
        return Err("no MoE layers selected".into());
    }
    let mut totals = RealTotals::new();
    totals.tokens = max_tokens;
    let up_blocks = d / QK_K;

    for &il in &layers {
        let a0 = totals.aggregate();
        let f = cfg.n_ff_exp[il];
        if f == 0 || f % QK_K != 0 {
            return Err(format!(
                "layer {il}: expert width {f} is not a positive multiple of {QK_K}"
            ));
        }
        let down_blocks = f / QK_K;
        let up_name = format!("blk.{il}.ffn_up_exps.weight");
        let down_name = format!("blk.{il}.ffn_down_exps.weight");
        let up_info = gguf.tensor_info(&up_name)?;
        let down_info = gguf.tensor_info(&down_name)?;
        if up_info.dims != vec![d, f, n_expert] {
            return Err(format!("{up_name}: unexpected dims {:?}", up_info.dims));
        }
        if down_info.dims != vec![f, d, n_expert] {
            return Err(format!("{down_name}: unexpected dims {:?}", down_info.dims));
        }
        let up_dtype = up_info.dtype;
        let down_dtype = down_info.dtype;
        if !totals.formats.contains(&format!("{:?}", up_dtype)) {
            totals.formats.push(format!("{:?}", up_dtype));
        }
        if !totals.formats.contains(&format!("{:?}", down_dtype)) {
            totals.formats.push(format!("{:?}", down_dtype));
        }
        let up_bytes = gguf.tensor_bytes(up_info);
        let down_bytes = gguf.tensor_bytes(down_info);
        let up_per = up_info.byte_size() / n_expert;
        let down_per = down_info.byte_size() / n_expert;
        if up_info.byte_size() != up_per * n_expert
            || down_info.byte_size() != down_per * n_expert
        {
            return Err(format!("layer {il}: expert tensor byte size mismatch"));
        }
        let up_row_bytes = quant::row_bytes(up_dtype, d)?;
        let down_row_bytes = quant::row_bytes(down_dtype, f)?;
        if up_row_bytes * f != up_per || down_row_bytes * d != down_per {
            return Err(format!(
                "layer {il}: expert row byte geometry mismatch (up_row={up_row_bytes}, down_row={down_row_bytes})"
            ));
        }
        let down_off = (up_per + 15) & !15;
        let slot_len = down_off + down_per;

        let shortcut =
            load_f32_file(&base.join(format!("moe_shortcut-{il}.bin")), Some(cfg.n_embd))?;
        let latent = cpu.moe_latent(il, &shortcut)?;
        if latent.len() != d {
            return Err(format!(
                "layer {il}: latent length {} != {d}",
                latent.len()
            ));
        }
        let topk_path = base.join(format!("ffn_moe_topk-{il}.bin"));
        let topk = load_u32_file(&topk_path, Some(used_cap))?;
        let mut experts: Vec<u32> = topk.into_iter().take(2).collect();
        experts.push((n_expert - 1) as u32);
        let n_choices = experts.len();
        for &e in &experts {
            if e as usize >= n_expert {
                return Err(format!("layer {il}: expert id {e} out of range"));
            }
        }
        let captured_up =
            load_f32_file(&base.join(format!("ffn_moe_up-{il}.bin")), Some(used_cap * f))?;
        let captured_down =
            load_f32_file(&base.join(format!("ffn_moe_down-{il}.bin")), Some(used_cap * d))?;

        // One device slot per selected expert, table indexed by expert id.
        let mut table_host = vec![0u64; n_expert];
        let mut slot_owners: Vec<DeviceBuf<u8>> = Vec::with_capacity(n_choices);
        for &expert in &experts {
            let e = expert as usize;
            let mut slot = vec![0u8; slot_len];
            slot[..up_per].copy_from_slice(&up_bytes[e * up_per..(e + 1) * up_per]);
            slot[down_off..down_off + down_per]
                .copy_from_slice(&down_bytes[e * down_per..(e + 1) * down_per]);
            let buf = DeviceBuf::from_slice(&slot, Some(stream))?;
            table_host[e] = buf.device_ptr() as u64;
            slot_owners.push(buf);
        }
        let table = DeviceBuf::from_slice(&table_host, Some(stream))?;
        let ids = DeviceBuf::from_slice(&experts, Some(stream))?;

        let up_slices: Vec<&[u8]> = experts
            .iter()
            .map(|&e| {
                let e = e as usize;
                &up_bytes[e * up_per..(e + 1) * up_per]
            })
            .collect();
        let down_slices: Vec<&[u8]> = experts
            .iter()
            .map(|&e| {
                let e = e as usize;
                &down_bytes[e * down_per..(e + 1) * down_per]
            })
            .collect();

        // Full unpacked down copies for the full forward checks.
        let mut full_copies: Vec<Vec<u8>> = Vec::with_capacity(n_choices);
        for ci in 0..n_choices {
            let copy_bytes = unpacked_down_bytes(down_dtype, d, f)?;
            let mut copy = vec![0u8; copy_bytes];
            build_unpacked_down(down_dtype, d, f, down_slices[ci], &mut copy)?;
            full_copies.push(copy);
        }
        let rows_up = f.min(opts.rows);
        let rows_down = d.min(opts.rows);
        // The isolated down-copy comparison can use the same row subset
        // geometry as the other isolated checks.
        let small_copies: Option<Vec<Vec<u8>>> = if rows_down < d {
            let copy_bytes = unpacked_down_bytes(down_dtype, rows_down, f)?;
            let mut v = Vec::with_capacity(n_choices);
            for ci in 0..n_choices {
                let mut copy = vec![0u8; copy_bytes];
                build_unpacked_down(
                    down_dtype,
                    rows_down,
                    f,
                    &down_slices[ci][..rows_down * down_row_bytes],
                    &mut copy,
                )?;
                v.push(copy);
            }
            Some(v)
        } else {
            None
        };
        let iso_copy = |ci: usize| -> &[u8] {
            match small_copies.as_ref() {
                Some(v) => v[ci].as_slice(),
                None => full_copies[ci].as_slice(),
            }
        };

        // Real Q8_K inputs: latent from the model latent-down projection, and
        // activation = relu_sqr of the captured up arrays for the two real
        // top-k choices.  The last expert (n_expert - 1) has no capture; its
        // isolated down check reuses choice 0's captured activation.  Its full
        // chain uses its own computed activation below.
        let q_latent = quant::quantize_q8k(&latent)?;
        if q_latent.len() != up_blocks {
            return Err(format!(
                "layer {il}: latent quantized to {} blocks, expected {up_blocks}",
                q_latent.len()
            ));
        }
        let q_latent_bytes = q8_blocks_to_bytes(&q_latent);
        let n_cap_choices = n_choices.min(used_cap).min(2).max(1);
        if n_cap_choices > used_cap {
            return Err(format!(
                "layer {il}: capture has {used_cap} choices, need {n_cap_choices}"
            ));
        }
        let mut q_act_sources: Vec<Vec<Q8KBlock>> = Vec::with_capacity(n_cap_choices);
        for ci in 0..n_cap_choices {
            let act: Vec<f32> = captured_up[ci * f..(ci + 1) * f]
                .iter()
                .map(|&v| relu_sqr(v))
                .collect();
            q_act_sources.push(quant::quantize_q8k(&act)?);
        }
        let act_choice: Vec<usize> = (0..n_choices)
            .map(|ci| if ci < n_cap_choices { ci } else { 0 })
            .collect();
        let mut q_act_iso_bytes =
            Vec::with_capacity(n_choices * down_blocks * Q8_BYTES);
        for ci in 0..n_choices {
            q_act_iso_bytes
                .extend_from_slice(&q8_blocks_to_bytes(&q_act_sources[act_choice[ci]]));
        }

        // Slow CPU reference for the full chain of each selected expert.
        let mut ref_ups: Vec<Vec<f32>> = Vec::with_capacity(n_choices);
        let mut ref_downs: Vec<Vec<f32>> = Vec::with_capacity(n_choices);
        for ci in 0..n_choices {
            let mut up_ref = vec![0.0f32; f];
            let mut down_ref = vec![0.0f32; d];
            slow_expert_forward(
                up_dtype,
                down_dtype,
                d,
                f,
                up_slices[ci],
                down_slices[ci],
                &latent,
                1,
                &mut up_ref,
                &mut down_ref,
            )?;
            ref_ups.push(up_ref);
            ref_downs.push(down_ref);
        }

        // Isolated GPU up/down dots use the exact CPU Q8_K bytes.
        let gpu_iso_up = gpu_dot_bytes(
            &q_latent_bytes,
            &table,
            &ids,
            n_choices,
            rows_up,
            up_blocks,
            up_dtype,
            up_dtype.type_size_bytes(),
            0,
            0,
            n_expert,
            stream,
        )?;
        for ci in 0..n_choices {
            for r in 0..rows_up {
                totals.iso_gpu_up.record(
                    gpu_iso_up[ci * rows_up + r],
                    ref_ups[ci][r],
                    || format!("layer {il} iso gpu up expert {} row {r}", experts[ci]),
                );
            }
        }
        let ref_iso_down: Vec<Vec<f32>> = (0..n_choices)
            .into_par_iter()
            .map(|ci| {
                let q = &q_act_sources[act_choice[ci]];
                let slice = down_slices[ci];
                (0..rows_down)
                    .into_par_iter()
                    .map(|r| {
                        quant::dot_row_q8k(
                            down_dtype,
                            &slice[r * down_row_bytes..(r + 1) * down_row_bytes],
                            q,
                        )
                    })
                    .collect::<Result<Vec<f32>, String>>()
            })
            .collect::<Result<Vec<Vec<f32>>, String>>()?;
        let gpu_iso_down = gpu_dot_bytes(
            &q_act_iso_bytes,
            &table,
            &ids,
            n_choices,
            rows_down,
            down_blocks,
            down_dtype,
            down_dtype.type_size_bytes(),
            down_off,
            down_blocks,
            n_expert,
            stream,
        )?;
        for ci in 0..n_choices {
            for r in 0..rows_down {
                totals.iso_gpu_down.record(
                    gpu_iso_down[ci * rows_down + r],
                    ref_iso_down[ci][r],
                    || format!("layer {il} iso gpu down expert {} row {r}", experts[ci]),
                );
            }
        }

        // Full GPU chain, starting from the real latent f32.
        let (q_lat_dev, q_lat_gpu, _) = gpu_quantize_q8k_dev(&latent, stream)?;
        let (up_gpu_dev, up_gpu) = gpu_dot_dev(
            &q_lat_dev,
            &table,
            &ids,
            n_choices,
            f,
            up_blocks,
            up_dtype,
            up_dtype.type_size_bytes(),
            0,
            0,
            n_expert,
            stream,
        )?;
        let (act_gpu_dev, act_gpu) =
            gpu_relu_sqr_buf(&up_gpu_dev, n_choices * f, stream)?;
        let (_q8_act_gpu_dev, q8_act_gpu, _) =
            gpu_quantize_q8k_dev(&act_gpu, stream)?;
        let (_down_gpu_dev, down_gpu) = gpu_dot_dev(
            &_q8_act_gpu_dev,
            &table,
            &ids,
            n_choices,
            d,
            down_blocks,
            down_dtype,
            down_dtype.type_size_bytes(),
            down_off,
            down_blocks,
            n_expert,
            stream,
        )?;
        let _ = act_gpu_dev;

        for ci in 0..n_choices {
            for r in 0..f {
                let want = ref_ups[ci][r];
                totals.chain_up.record(up_gpu[ci * f + r], want, || {
                    format!("layer {il} chain gpu up expert {} row {r}", experts[ci])
                });
                totals.chain_act.record(
                    act_gpu[ci * f + r],
                    relu_sqr(want),
                    || format!("layer {il} chain gpu act expert {} row {r}", experts[ci]),
                );
            }
            for r in 0..d {
                let want = ref_downs[ci][r];
                totals.chain_down.record(down_gpu[ci * d + r], want, || {
                    format!("layer {il} chain gpu down expert {} row {r}", experts[ci])
                });
            }
        }
        let ref_up_all: Vec<f32> = ref_ups.iter().flatten().copied().collect();
        let ref_act_all: Vec<f32> = ref_up_all.iter().map(|&v| relu_sqr(v)).collect();
        let cpu_q8_act = quant::quantize_q8k(&ref_act_all)?;
        let cpu_q8_act_bytes = q8_blocks_to_bytes(&cpu_q8_act);
        totals.chain_q8_latent.record_case(
            &format!("layer {il} chain q8 latent"),
            &q_lat_gpu,
            &q_latent_bytes,
        );
        totals.chain_q8_act.record_case(
            &format!("layer {il} chain q8 act"),
            &q8_act_gpu,
            &cpu_q8_act_bytes,
        );

        // Decomposition: apply GPU activation and GPU quantization to the
        // CPU reference inputs, isolating implementation differences from
        // input differences in the full chain.
        let (_act_iso_dev, act_iso_gpu) = gpu_relu_sqr_dev(&ref_up_all, stream)?;
        for i in 0..ref_up_all.len() {
            totals.act_iso.record(act_iso_gpu[i], ref_act_all[i], || {
                format!("layer {il} act_iso idx {i}")
            });
        }
        let (_q8_act_iso_dev, q8_act_iso_gpu, _) =
            gpu_quantize_q8k_dev(&ref_act_all, stream)?;
        totals.q8_act_iso.record_case(
            &format!("layer {il} q8 act iso"),
            &q8_act_iso_gpu,
            &cpu_q8_act_bytes,
        );

        // Verify the historical reference CPU captures.  The up captures are
        // pre-activation, so the current slow reference still reproduces
        // them.  The down captures were produced by the old CPU path with
        // host-libm tanh; the CPU expert path changed expert::relu_sqr to the GPU device
        // lowering, so use the old formula here only for this historical
        // capture comparison.
        for ci in 0..n_cap_choices {
            for r in 0..f {
                totals.capture_up.record(
                    ref_ups[ci][r],
                    captured_up[ci * f + r],
                    || format!("layer {il} capture up choice {ci} row {r}"),
                );
            }
            let capture_act: Vec<f32> = captured_up[ci * f..(ci + 1) * f]
                .iter()
                .map(|&v| relu_sqr_libm(v))
                .collect();
            let q_capture_act = quant::quantize_q8k(&capture_act)?;
            for r in 0..d {
                let row = &down_slices[ci][r * down_row_bytes..(r + 1) * down_row_bytes];
                let want = quant::dot_row_q8k(down_dtype, row, &q_capture_act)?;
                totals.capture_down.record(
                    want,
                    captured_down[ci * d + r],
                    || format!("layer {il} capture down choice {ci} row {r}"),
                );
            }
        }

        // CPU kernels and expert_forward for token counts 1..=max_tokens.
        // The real latent is repeated for multi-token checks; every token row
        // must equal the single-token reference.
        for tokens in 1..=max_tokens {
            let mut q_latent_rep = Vec::with_capacity(tokens * up_blocks);
            for _ in 0..tokens {
                q_latent_rep.extend_from_slice(&q_latent);
            }
            let q_act_reps: Vec<Vec<Q8KBlock>> = (0..n_choices)
                .map(|ci| {
                    let mut v = Vec::with_capacity(tokens * down_blocks);
                    for _ in 0..tokens {
                        v.extend_from_slice(&q_act_sources[act_choice[ci]]);
                    }
                    v
                })
                .collect();
            let latent_tokens = {
                let mut v = Vec::with_capacity(tokens * d);
                for _ in 0..tokens {
                    v.extend_from_slice(&latent);
                }
                v
            };
            for &kernel in &opts.kernels {
                let ki = kidx(kernel);
                // Isolated up dots.
                for ci in 0..n_choices {
                    for r in 0..rows_up {
                        let row =
                            &up_slices[ci][r * up_row_bytes..(r + 1) * up_row_bytes];
                        let mut tmp = [0.0f32; MAX_TOKENS];
                        dot_row(
                            kernel,
                            up_dtype,
                            row,
                            &q_latent_rep,
                            up_blocks,
                            tokens,
                            &mut tmp,
                        )?;
                        for t in 0..tokens {
                            let want = ref_ups[ci][r];
                            let got = tmp[t];
                            totals.counts.dot_comp[ki] += 1;
                            if got.to_bits() != want.to_bits() {
                                totals.counts.dot_mis[ki] += 1;
                            }
                            totals.iso_kernel_up[ki].record(got, want, || {
                                format!(
                                    "layer {il} kernel={} tokens={tokens} token={t} iso up expert {} row {r}",
                                    kernel.name(),
                                    experts[ci]
                                )
                            });
                        }
                    }
                }
                // Isolated down dots.
                for ci in 0..n_choices {
                    let q = &q_act_reps[ci];
                    for r in 0..rows_down {
                        let row =
                            &down_slices[ci][r * down_row_bytes..(r + 1) * down_row_bytes];
                        let mut tmp = [0.0f32; MAX_TOKENS];
                        dot_row(
                            kernel,
                            down_dtype,
                            row,
                            q,
                            down_blocks,
                            tokens,
                            &mut tmp,
                        )?;
                        for t in 0..tokens {
                            let want = ref_iso_down[ci][r];
                            let got = tmp[t];
                            totals.counts.dot_comp[ki] += 1;
                            if got.to_bits() != want.to_bits() {
                                totals.counts.dot_mis[ki] += 1;
                            }
                            totals.iso_kernel_down[ki].record(got, want, || {
                                format!(
                                    "layer {il} kernel={} tokens={tokens} token={t} iso down expert {} row {r}",
                                    kernel.name(),
                                    experts[ci]
                                )
                            });
                        }
                    }
                }
                // Isolated down-copy path.
                for ci in 0..n_choices {
                    let q = &q_act_reps[ci];
                    let mut out = vec![0.0f32; tokens * rows_down];
                    dot_rows_unpacked(
                        kernel,
                        down_dtype,
                        rows_down,
                        f,
                        iso_copy(ci),
                        q,
                        tokens,
                        &mut out,
                    )?;
                    for t in 0..tokens {
                        for r in 0..rows_down {
                            let want = ref_iso_down[ci][r];
                            let got = out[t * rows_down + r];
                            totals.counts.copy_comp[ki] += 1;
                            if got.to_bits() != want.to_bits() {
                                totals.counts.copy_mis[ki] += 1;
                            }
                            totals.iso_copy_down[ki].record(got, want, || {
                                format!(
                                    "layer {il} kernel={} tokens={tokens} token={t} iso copy down expert {} row {r}",
                                    kernel.name(),
                                    experts[ci]
                                )
                            });
                        }
                    }
                }
                // Full expert forward, both packed down and unpacked copy.
                for ci in 0..n_choices {
                    for use_copy in [false, true] {
                        let mut up_out = vec![0.0f32; tokens * f];
                        let mut down_out = vec![0.0f32; tokens * d];
                        let down_arg: &[u8] = if use_copy { &[] } else { down_slices[ci] };
                        let copy_arg: Option<&[u8]> = if use_copy {
                            Some(full_copies[ci].as_slice())
                        } else {
                            None
                        };
                        expert_forward(
                            kernel,
                            up_dtype,
                            down_dtype,
                            d,
                            f,
                            up_slices[ci],
                            down_arg,
                            copy_arg,
                            &latent_tokens,
                            tokens,
                            Some(&mut up_out),
                            &mut down_out,
                        )?;
                        for t in 0..tokens {
                            for r in 0..f {
                                let want = ref_ups[ci][r];
                                let got = up_out[t * f + r];
                                if use_copy {
                                    totals.counts.copy_comp[ki] += 1;
                                    if got.to_bits() != want.to_bits() {
                                        totals.counts.copy_mis[ki] += 1;
                                    }
                                    totals.fwd_copy_up[ki].record(got, want, || {
                                        format!(
                                            "layer {il} kernel={} tokens={tokens} token={t} copy fwd up expert {} row {r}",
                                            kernel.name(),
                                            experts[ci]
                                        )
                                    });
                                } else {
                                    totals.counts.fwd_comp[ki] += 1;
                                    if got.to_bits() != want.to_bits() {
                                        totals.counts.fwd_mis[ki] += 1;
                                    }
                                    totals.fwd_up[ki].record(got, want, || {
                                        format!(
                                            "layer {il} kernel={} tokens={tokens} token={t} fwd up expert {} row {r}",
                                            kernel.name(),
                                            experts[ci]
                                        )
                                    });
                                }
                            }
                            for r in 0..d {
                                let want = ref_downs[ci][r];
                                let got = down_out[t * d + r];
                                if use_copy {
                                    totals.counts.copy_comp[ki] += 1;
                                    if got.to_bits() != want.to_bits() {
                                        totals.counts.copy_mis[ki] += 1;
                                    }
                                    totals.fwd_copy_down[ki].record(got, want, || {
                                        format!(
                                            "layer {il} kernel={} tokens={tokens} token={t} copy fwd down expert {} row {r}",
                                            kernel.name(),
                                            experts[ci]
                                        )
                                    });
                                } else {
                                    totals.counts.fwd_comp[ki] += 1;
                                    if got.to_bits() != want.to_bits() {
                                        totals.counts.fwd_mis[ki] += 1;
                                    }
                                    totals.fwd_down[ki].record(got, want, || {
                                        format!(
                                            "layer {il} kernel={} tokens={tokens} token={t} fwd down expert {} row {r}",
                                            kernel.name(),
                                            experts[ci]
                                        )
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        let a1 = totals.aggregate();
        let layer_f32_bad = a1.f32_bad - a0.f32_bad;
        let layer_q8_bad = a1.q8_bad - a0.q8_bad;
        let layer_cap_bad = a1.capture_bad - a0.capture_bad;
        let layer_bad = layer_f32_bad + layer_q8_bad + layer_cap_bad;
        println!(
            "[real] layer {il:>2} up={up_dtype:?} down={down_dtype:?} experts={experts:?} rows_up={rows_up} rows_down={rows_down} tokens=1..={max_tokens} f32={}/{} q8_bytes={}/{} capture={}/{} {}",
            layer_f32_bad,
            a1.f32_total - a0.f32_total,
            layer_q8_bad,
            a1.q8_bytes - a0.q8_bytes,
            layer_cap_bad,
            a1.capture_total - a0.capture_total,
            if layer_bad == 0 { "OK" } else { "MISMATCH" }
        );
        totals.layers += 1;
        if n_choices > totals.experts {
            totals.experts = n_choices;
        }
    }

    // Global summary.
    println!(
        "[real] summary: layers={} experts_per_layer={} formats={:?} tokens=1..={}",
        totals.layers, totals.experts, totals.formats, max_tokens
    );
    println!(
        "[real] isolated gpu: up={}/{} down={}/{}",
        totals.iso_gpu_up.mismatches,
        totals.iso_gpu_up.total,
        totals.iso_gpu_down.mismatches,
        totals.iso_gpu_down.total
    );
    print_kernel_lines("real", &opts.kernels, &totals.counts, true)?;
    println!(
        "[real] chain gpu: up={}/{} act={}/{} down={}/{}",
        totals.chain_up.mismatches,
        totals.chain_up.total,
        totals.chain_act.mismatches,
        totals.chain_act.total,
        totals.chain_down.mismatches,
        totals.chain_down.total
    );
    println!(
        "[real] chain q8 bytes: latent={}/{} act={}/{}",
        totals.chain_q8_latent.mismatched_bytes,
        totals.chain_q8_latent.total_bytes,
        totals.chain_q8_act.mismatched_bytes,
        totals.chain_q8_act.total_bytes
    );
    println!(
        "[real] decompose: act_iso={}/{} q8_act_iso={}/{}B",
        totals.act_iso.mismatches,
        totals.act_iso.total,
        totals.q8_act_iso.mismatched_bytes,
        totals.q8_act_iso.total_bytes
    );
    println!(
        "[real] capture check (host-libm path): up={}/{} down={}/{}",
        totals.capture_up.mismatches,
        totals.capture_up.total,
        totals.capture_down.mismatches,
        totals.capture_down.total
    );
    for &kernel in &opts.kernels {
        let ki = kidx(kernel);
        print_bit_samples(
            "real",
            &format!("kernel={} iso up", kernel.name()),
            &totals.iso_kernel_up[ki],
        );
        print_bit_samples(
            "real",
            &format!("kernel={} iso down", kernel.name()),
            &totals.iso_kernel_down[ki],
        );
        print_bit_samples(
            "real",
            &format!("kernel={} iso copy down", kernel.name()),
            &totals.iso_copy_down[ki],
        );
        print_bit_samples(
            "real",
            &format!("kernel={} fwd up", kernel.name()),
            &totals.fwd_up[ki],
        );
        print_bit_samples(
            "real",
            &format!("kernel={} fwd down", kernel.name()),
            &totals.fwd_down[ki],
        );
        print_bit_samples(
            "real",
            &format!("kernel={} copy fwd up", kernel.name()),
            &totals.fwd_copy_up[ki],
        );
        print_bit_samples(
            "real",
            &format!("kernel={} copy fwd down", kernel.name()),
            &totals.fwd_copy_down[ki],
        );
    }
    print_bit_samples("real", "iso gpu up", &totals.iso_gpu_up);
    print_bit_samples("real", "iso gpu down", &totals.iso_gpu_down);
    print_bit_samples("real", "chain gpu up", &totals.chain_up);
    print_bit_samples("real", "chain gpu act", &totals.chain_act);
    print_bit_samples("real", "chain gpu down", &totals.chain_down);
    print_bit_samples("real", "decompose act_iso", &totals.act_iso);
    print_bit_samples("real", "capture up", &totals.capture_up);
    print_bit_samples("real", "capture down", &totals.capture_down);
    print_byte_samples("real", "chain q8 latent", &totals.chain_q8_latent);
    print_byte_samples("real", "chain q8 act", &totals.chain_q8_act);
    print_byte_samples("real", "decompose q8 act iso", &totals.q8_act_iso);

    let mut bad = 0usize;
    bad += totals.iso_gpu_up.mismatches + totals.iso_gpu_down.mismatches;
    bad += totals.counts.mismatches();
    bad += totals.chain_up.mismatches
        + totals.chain_act.mismatches
        + totals.chain_down.mismatches;
    bad += totals.chain_q8_latent.mismatched_bytes
        + totals.chain_q8_act.mismatched_bytes;
    bad += totals.act_iso.mismatches + totals.q8_act_iso.mismatched_bytes;
    bad += totals.capture_up.mismatches + totals.capture_down.mismatches;
    let ok = bad == 0;
    println!(
        "[real] summary: mismatches={} elapsed={:.2}s",
        bad,
        t0.elapsed().as_secs_f64()
    );
    println!("[real] {}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn run_mode(opts: &Options, stream: &GpuStream) -> Result<bool, String> {
    match opts.mode {
        Mode::Activation => run_activation(opts, stream),
        Mode::Q8Quant => run_q8quant(opts, stream),
        Mode::Random => run_random(opts, stream),
        Mode::Real => run_real(opts, stream),
        Mode::All => unreachable!("all is dispatched separately"),
    }
}

fn real_main() -> Result<i32, String> {
    let opts = match parse_args()? {
        ParseOutcome::Help => {
            print_help();
            return Ok(0);
        }
        ParseOutcome::Run(opts) => opts,
    };
    let available = available_kernels();
    println!(
        "cpu kernels available: {}",
        available
            .iter()
            .map(|k| k.name())
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "cpu kernels selected: {}",
        opts.kernels
            .iter()
            .map(|k| k.name())
            .collect::<Vec<_>>()
            .join(" ")
    );
    for kernel in [CpuKernel::Avx2, CpuKernel::Avx512] {
        if !kernel.available() {
            println!("cpu kernel {} not available: skipped", kernel.name());
        }
    }
    let stream = GpuStream::new()?;
    if opts.mode == Mode::All {
        let modes: [(&str, fn(&Options, &GpuStream) -> Result<bool, String>); 4] = [
            ("activation", run_activation),
            ("q8quant", run_q8quant),
            ("random", run_random),
            ("real", run_real),
        ];
        let mut ok = true;
        let mut summary = Vec::new();
        for (tag, func) in modes {
            let pass = match func(&opts, &stream) {
                Ok(pass) => pass,
                Err(e) => {
                    println!("[{tag}] FAIL: {e}");
                    false
                }
            };
            if !pass {
                ok = false;
            }
            summary.push(format!("{tag}={}", if pass { "PASS" } else { "FAIL" }));
        }
        println!("[all] summary: {}", summary.join(" "));
        println!("[all] {}", if ok { "PASS" } else { "FAIL" });
        return Ok(if ok { 0 } else { 1 });
    }
    let tag = opts.mode.tag();
    match run_mode(&opts, &stream) {
        Ok(true) => Ok(0),
        Ok(false) => Ok(1),
        Err(e) => {
            println!("[{tag}] FAIL: {e}");
            Ok(1)
        }
    }
}

fn main() {
    let code = match real_main() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    };
    std::process::exit(code);
}
