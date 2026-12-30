//! Runs the Nano prompt kernels next to the ones they replaced, on random data
//! of the real sizes, and compares every bit.  Needs a GPU but no model.
//!
//! Usage: nano_prompt_check [tokens] [timing runs]

use std::time::Instant;
use swik::gpu::{self, DeviceBuf, ExpertPrompt, ExpertRows, ExpertShape, GpuStream, PromptLists};

type R<T> = Result<T, String>;

const EMBD: usize = 3072;
const D: usize = 768;
const F: usize = 4096;
const USED: usize = 10;

struct Rng(u64);

impl Rng {
    fn u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    fn f32s(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| lo + (hi - lo) * (self.u32() as f64 / u32::MAX as f64) as f32).collect()
    }
    fn f16s(&mut self, n: usize) -> Vec<u16> {
        // Random sign and mantissa, magnitudes from 2^-8 to 2^-4.
        (0..n).map(|_| ((self.u32() & 0x83ff) | ((7 + self.u32() % 4) << 10)) as u16).collect()
    }
    fn blocks(&mut self, n: usize, bytes: usize) -> Vec<u8> {
        let mut v: Vec<u8> = (0..n * bytes).map(|_| self.u32() as u8).collect();
        for block in v.chunks_exact_mut(bytes) {
            let f16 = 0x1400 + (self.u32() % 0x1000) as u16;
            block[..2].copy_from_slice(&f16.to_le_bytes());
            if bytes == 84 {
                // q2_k keeps its two scales at the end.
                block[80..82].copy_from_slice(&f16.to_le_bytes());
                block[82..84].copy_from_slice(&f16.to_le_bytes());
            }
            if bytes == 56 {
                // iq1_m spreads its scale over the top bits of four words.
                block[55] = block[55] & 0x0f | 0x10;
            }
        }
        v
    }
}

fn time(stream: &GpuStream, runs: usize, mut f: impl FnMut() -> R<()>) -> R<f64> {
    f()?;
    stream.sync()?;
    let t = Instant::now();
    for _ in 0..runs {
        f()?;
    }
    stream.sync()?;
    Ok(t.elapsed().as_secs_f64() * 1e3 / runs.max(1) as f64)
}

fn report(name: &str, a: &[f32], b: &[f32], old_ms: f64, new_ms: f64) -> bool {
    let diff = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let ok = diff == 0 && a.len() == b.len() && a.iter().all(|v| v.is_finite());
    println!(
        "{:4} {name}: {diff} of {} values differ, {old_ms:.3} ms -> {new_ms:.3} ms",
        if ok { "ok" } else { "FAIL" },
        a.len()
    );
    ok
}

fn check_dense(rng: &mut Rng, m: usize, n: usize, k: usize, runs: usize, s: &GpuStream) -> R<bool> {
    let x = DeviceBuf::from_slice(&rng.f32s(m * k, -3.0, 3.0), Some(s))?;
    let w = DeviceBuf::from_slice(&rng.f16s(n * k), Some(s))?;
    let (mut a, mut b) = (DeviceBuf::alloc(m * n)?, DeviceBuf::alloc(m * n)?);
    let old_ms = time(s, runs, || gpu::matmul_wmma(&x, &w, &mut a, m, n, k, Some(s)))?;
    let new_ms = time(s, runs, || gpu::matmul_prompt_f32(&x, &w, &mut b, m, n, k, s))?;
    let (a, b) = (a.to_vec(Some(s))?, b.to_vec(Some(s))?);
    Ok(report(&format!("dense {m}x{n}x{k}"), &a, &b, old_ms, new_ms))
}

/// One expert after another, as the prompt pass did before `ExpertPrompt`.
fn experts_one_by_one(
    latent: &DeviceBuf<f32>,
    shape: ExpertShape,
    experts: &[ExpertRows<'_>],
    out: &mut DeviceBuf<f32>,
    s: &GpuStream,
) -> R<()> {
    const CAP: usize = 1024;
    let st = Some(s);
    let ExpertShape { d, f, up_type, down_type, down_offset } = shape;
    let (mut x, mut up) = (DeviceBuf::alloc(CAP * d)?, DeviceBuf::alloc(CAP * f)?);
    let (mut act, mut down) = (DeviceBuf::alloc(CAP * f)?, DeviceBuf::alloc(CAP * d)?);
    let (mut x8, mut xs, mut x16) =
        (DeviceBuf::alloc(CAP * d)?, DeviceBuf::alloc(CAP * d / 256)?, DeviceBuf::alloc(CAP * d / 16)?);
    let (mut a8, mut as_, mut a16) =
        (DeviceBuf::alloc(CAP * f)?, DeviceBuf::alloc(CAP * f / 256)?, DeviceBuf::alloc(CAP * f / 16)?);
    let (mut u8_, mut us) = (DeviceBuf::alloc(f * d)?, DeviceBuf::alloc(f * d / 256)?);
    let (mut d8, mut ds) = (DeviceBuf::alloc(f * d)?, DeviceBuf::alloc(f * d / 256)?);
    for e in experts {
        let at = e.address as usize;
        gpu::dequantize_ptr_i8_blk256(at as *const u8, &mut u8_, &mut us, up_type, f * d, st)?;
        gpu::dequantize_ptr_i8_blk256((at + down_offset) as *const u8, &mut d8, &mut ds, down_type, f * d, st)?;
        for rows in e.rows.chunks(CAP) {
            let m = rows.len();
            let (ids, weights): (Vec<u32>, Vec<f32>) = rows.iter().copied().unzip();
            let ids = DeviceBuf::from_slice(&ids, st)?;
            let weights = DeviceBuf::from_slice(&weights, st)?;
            gpu::nano_moe_gather_rows_f32(latent, &ids, &mut x, m, d, st)?;
            gpu::quantize_f32_to_i8_blk256_sum16(&x, &mut x8, &mut xs, &mut x16, m * d, st)?;
            gpu::matmul_wmma_i8_blk256_f32_i8(&x8, &xs, &u8_, &us, &mut up, m, f, d, st)?;
            gpu::nano_relu_sqr_f32(&up, &mut act, m * f, st)?;
            gpu::quantize_f32_to_i8_blk256_sum16(&act, &mut a8, &mut as_, &mut a16, m * f, st)?;
            gpu::matmul_wmma_i8_blk256_f32_i8(&a8, &as_, &d8, &ds, &mut down, m, d, f, st)?;
            gpu::nano_moe_scatter_add_scaled_rows_f32(&down, &ids, &weights, out, m, d, st)?;
        }
    }
    Ok(())
}

fn check_experts(
    rng: &mut Rng,
    tokens: usize,
    n_expert: usize,
    (name, ty, bytes): (&str, u32, usize),
    runs: usize,
    s: &GpuStream,
) -> R<bool> {
    let half = (F * D / 256 * bytes).next_multiple_of(16);
    let w = rng.blocks(2 * n_expert * half / bytes + 1, bytes);
    // Block starts inside an expert must line up with the random blocks above.
    let mut raw = vec![0u8; 2 * n_expert * half];
    for (i, part) in raw.chunks_exact_mut(half).enumerate() {
        let len = F * D / 256 * bytes;
        part[..len].copy_from_slice(&w[i * len..(i + 1) * len]);
    }
    let w = DeviceBuf::from_slice(&raw, Some(s))?;
    let latent = DeviceBuf::from_slice(&rng.f32s(tokens * D, -1.0, 1.0), Some(s))?;
    // Expert 0 is popular, the last one gets a single token.
    let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_expert];
    for t in 0..tokens as u32 {
        let first = rng.u32() as usize % (n_expert - 1);
        for i in 0..USED.min(n_expert - 1) {
            let e = if i == 0 { 0 } else { (first + i) % (n_expert - 1) };
            if rows[e].last().is_none_or(|r| r.0 != t) {
                rows[e].push((t, rng.f32s(1, 0.01, 0.4)[0]));
            }
        }
    }
    rows[n_expert - 1].push((tokens as u32 / 2, 0.25));
    let base = w.device_ptr() as u64;
    let experts: Vec<ExpertRows<'_>> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.is_empty())
        .map(|(e, r)| ExpertRows { address: base + (2 * e * half) as u64, rows: r })
        .collect();
    let items: usize = rows.iter().map(Vec::len).sum();
    let shape = ExpertShape { d: D, f: F, up_type: ty, down_type: ty, down_offset: half };
    let (mut a, mut b) = (DeviceBuf::alloc(tokens * D)?, DeviceBuf::alloc(tokens * D)?);
    let old_ms = time(s, runs, || {
        gpu::nano_moe_zero_f32(&mut a, tokens * D, Some(s))?;
        experts_one_by_one(&latent, shape, &experts, &mut a, s)
    })?;
    let mut lists = PromptLists::default();
    let new_ms = time(s, runs, || {
        gpu::nano_moe_zero_f32(&mut b, tokens * D, Some(s))?;
        ExpertPrompt::new(&latent, tokens, items, shape, &mut lists, s)?.run(&experts, &mut b, s)
    })?;
    let (a, b) = (a.to_vec(Some(s))?, b.to_vec(Some(s))?);
    Ok(report(&format!("{} experts {name}, {items} items", experts.len()), &a, &b, old_ms, new_ms))
}

fn main() -> R<()> {
    let arg = |i: usize, default: usize| match std::env::args().nth(i) {
        Some(v) => v.parse().map_err(|e| format!("argument {i}: {e}")),
        None => Ok(default),
    };
    let (tokens, runs) = (arg(1, 8192)?, arg(2, 5)?);
    if tokens < 2 {
        return Err("tokens must be at least 2".into());
    }
    let s = GpuStream::new()?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut ok = true;
    for (n, k) in [(9216, EMBD), (EMBD, EMBD), (24, EMBD), (EMBD, D), (D, EMBD)] {
        ok &= check_dense(&mut rng, tokens, n, k, runs, &s)?;
    }
    let n_expert = (tokens / 16).clamp(12, 256);
    for ty in [
        ("iq2_xxs", 16u32, 66usize),
        ("iq2_xs", 17, 74),
        ("iq3_xxs", 18, 98),
        ("iq3_s", 21, 110),
        ("iq2_s", 22, 82),
        ("iq1_m", 29, 56),
        ("q2_k", 10, 84),
    ] {
        ok &= check_experts(&mut rng, tokens, n_expert, ty, runs, &s)?;
    }
    if !ok {
        return Err("comparisons failed".into());
    }
    println!("NANO PROMPT CHECK PASSED");
    Ok(())
}
