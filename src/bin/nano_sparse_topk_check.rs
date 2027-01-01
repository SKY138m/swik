//! Compare the single-block and multi-block exact top-k kernels.
//!
//! The decode dispatch now selects the multi-block path at n >= 16384; this
//! binary exercises both kernels directly so the comparison does not depend
//! on that dispatch.  Every output is compared element by element on random
//! and heavily tied scores at the requested context lengths, plus an optional
//! raw score file dumped from a real decode, and the per-call GPU time is
//! reported.
//!
//! Usage: nano_sparse_topk_check [timing repeats] [scores.f32]

#[cfg(not(feature = "hip"))]
fn main() {
    eprintln!("nano_sparse_topk_check requires the hip feature");
    std::process::exit(2);
}

#[cfg(feature = "hip")]
use swik::gpu::{self, DeviceBuf, GpuEvent, GpuStream};

#[cfg(feature = "hip")]
type R<T> = Result<T, String>;

#[cfg(feature = "hip")]
const K: usize = 2048;
#[cfg(feature = "hip")]
const PATTERNS: [&str; 3] = ["random", "few-values", "all-equal"];

#[cfg(feature = "hip")]
fn next_u32(state: &mut u64) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 32) as u32
}

#[cfg(feature = "hip")]
fn make_scores(n: usize, pattern: &str, seed: u64) -> Vec<f32> {
    let mut state = seed;
    match pattern {
        "random" => (0..n)
            .map(|_| {
                let u = (next_u32(&mut state) % 1_000_000) as f32 / 500_000.0 - 1.0;
                u
            })
            .collect(),
        "few-values" => {
            const VALUES: [f32; 8] = [-3.0, -1.25, -0.0, 0.0, 0.25, 0.5, 1.5, 4.0];
            (0..n)
                .map(|_| VALUES[(next_u32(&mut state) as usize) % VALUES.len()])
                .collect()
        }
        "all-equal" => vec![0.25f32; n],
        other => panic!("unknown pattern {other}"),
    }
}

#[cfg(feature = "hip")]
fn time_us<F>(stream: &GpuStream, reps: usize, mut call: F) -> R<f64>
where
    F: FnMut() -> R<()>,
{
    call()?;
    stream.sync()?;
    let start = GpuEvent::new()?;
    let end = GpuEvent::new()?;
    start.record(Some(stream))?;
    for _ in 0..reps {
        call()?;
    }
    end.record(Some(stream))?;
    stream.sync()?;
    let ms = GpuEvent::elapsed_ms(&start, &end)? as f64;
    Ok(ms * 1000.0 / reps.max(1) as f64)
}

#[cfg(feature = "hip")]
fn compare_case(
    label: &str,
    scores: &[f32],
    n: usize,
    reps: usize,
    stream: &GpuStream,
) -> R<bool> {
    let scores_dev = DeviceBuf::from_slice(scores, Some(stream))?;
    let sentinel = vec![0xDEAD_BEEFu32; K];
    let mut old_out = DeviceBuf::from_slice(&sentinel, Some(stream))?;
    let mut new_out = DeviceBuf::from_slice(&sentinel, Some(stream))?;

    gpu::nano_sparse_topk_f32(
        &scores_dev,
        None,
        n,
        &mut old_out,
        1,
        n,
        K,
        Some(stream),
    )?;
    gpu::nano_sparse_topk_multi_f32(
        &scores_dev,
        None,
        n,
        &mut new_out,
        1,
        n,
        K,
        Some(stream),
    )?;
    stream.sync()?;

    let old = old_out.to_vec(Some(stream))?;
    let new = new_out.to_vec(Some(stream))?;
    let diff = old.iter().zip(&new).position(|(a, b)| a != b);

    let old_us = time_us(stream, reps, || {
        gpu::nano_sparse_topk_f32(
            &scores_dev,
            None,
            n,
            &mut old_out,
            1,
            n,
            K,
            Some(stream),
        )
    })?;
    let new_us = time_us(stream, reps, || {
        gpu::nano_sparse_topk_multi_f32(
            &scores_dev,
            None,
            n,
            &mut new_out,
            1,
            n,
            K,
            Some(stream),
        )
    })?;
    let speedup = if new_us > 0.0 { old_us / new_us } else { 0.0 };
    match diff {
        None => println!(
            "{label}: MATCH   old={old_us:8.1} us  new={new_us:8.1} us  speedup={speedup:5.2}x"
        ),
        Some(at) => println!(
            "{label}: MISMATCH at {at} (old={} new={})  old={old_us:8.1} us  new={new_us:8.1} us",
            old[at], new[at]
        ),
    }
    Ok(diff.is_none())
}

#[cfg(feature = "hip")]
fn main() -> R<()> {
    let reps = match std::env::args().nth(1) {
        Some(v) => v.parse::<usize>().map_err(|e| format!("timing repeats: {e}"))?,
        None => 200,
    };
    if reps == 0 {
        return Err("timing repeats must be > 0".into());
    }
    let score_file = std::env::args().nth(2);

    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    gpu::nano_sparse_topk_multi_prepare(Some(&stream))?;
    println!(
        "[nano_sparse_topk_check] {} ({}) | k={} | reps={}",
        dev.name, dev.arch, K, reps
    );

    let mut failed = 0usize;
    let mut cases = 0usize;
    for &n in &[2049usize, 50_000, 100_000, 110_000] {
        for (pi, pattern) in PATTERNS.iter().enumerate() {
            let scores = make_scores(
                n,
                pattern,
                0x9e37_79b9_7f4a_7c15 ^ n as u64 ^ ((pi as u64) << 40),
            );
            let label = format!("n={n:>6} {pattern:>10}");
            if !compare_case(&label, &scores, n, reps, &stream)? {
                failed += 1;
            }
            cases += 1;
        }
    }

    if let Some(path) = score_file {
        let bytes = std::fs::read(&path).map_err(|e| format!("read {path}: {e}"))?;
        if bytes.len() % 4 != 0 || bytes.len() == 0 {
            return Err(format!(
                "{path}: expected a raw little-endian f32 array, got {} bytes",
                bytes.len()
            ));
        }
        let n = bytes.len() / 4;
        if n <= K {
            return Err(format!("{path}: {n} scores is not above k={K}"));
        }
        let scores: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let label = format!("real n={n:>6}");
        if !compare_case(&label, &scores, n, reps, &stream)? {
            failed += 1;
        }
        cases += 1;
    }

    println!(
        "summary: {} cases, {} mismatches{}",
        cases,
        failed,
        if failed == 0 { " -> PASS" } else { " -> FAIL" }
    );
    if failed != 0 {
        return Err(format!("{failed} of {cases} top-k cases differed"));
    }
    Ok(())
}
