//! Clean GPU benchmark for `swik` (analogous to `llama-bench`: 1 warmup + N timed reps).
//!
//! Runs full 24-layer inference + final norm + LM head + argmax on every repetition,
//! with zero caching or shortcuts.

use std::path::PathBuf;
use std::time::Instant;

use swik::gguf::GgufFile;
use swik::gpu::{self, GpuStream};
use swik::gpu_model::{GpuLfm3Model, GpuLfm3State};
use swik::model::Lfm3Model;

fn bench_prefill(
    model: &GpuLfm3Model,
    stream: &GpuStream,
    prompt_len: usize,
    reps: usize,
) -> Result<(), String> {
    let tokens: Vec<usize> = (0..prompt_len).map(|i| 100 + (i % 1000)).collect();
    let mut state = GpuLfm3State::new(&model.cfg, prompt_len + 16, prompt_len, stream)?;

    // 1 warmup run (brings GPU clock out of 734 MHz idle state, matching llama-bench)
    let _ = model.forward_batch(&tokens, 0, &mut state, stream, true)?;
    stream.sync()?;

    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        let _ = model.forward_batch(&tokens, 0, &mut state, stream, true)?;
        stream.sync()?;
        times.push(t0.elapsed().as_secs_f64());
    }
    let avg = times.iter().sum::<f64>() / reps as f64;
    let best = times.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "  pp{:<4} | avg = {:8.1} tok/s ({:5.2} ms) | best = {:8.1} tok/s ({:5.2} ms)",
        prompt_len,
        prompt_len as f64 / avg,
        avg * 1000.0,
        prompt_len as f64 / best,
        best * 1000.0,
    );
    Ok(())
}

fn bench_decode(
    model: &GpuLfm3Model,
    stream: &GpuStream,
    gen_len: usize,
    reps: usize,
) -> Result<(), String> {
    let mut state = GpuLfm3State::new(&model.cfg, gen_len + 32, 16, stream)?;

    // Warmup
    let mut tok = model
        .forward_batch(&[1, 100, 200, 300], 0, &mut state, stream, true)?
        .unwrap();
    for step in 0..16 {
        tok = model
            .forward_token(tok, 4 + step, &mut state, stream, true)?
            .unwrap();
    }
    stream.sync()?;

    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let mut cur = model
            .forward_batch(&[1], 0, &mut state, stream, true)?
            .unwrap();
        stream.sync()?;
        let t0 = Instant::now();
        for step in 0..gen_len {
            cur = model
                .forward_token(cur, 1 + step, &mut state, stream, true)?
                .unwrap();
        }
        stream.sync()?;
        times.push(t0.elapsed().as_secs_f64());
    }
    let avg = times.iter().sum::<f64>() / reps as f64;
    let best = times.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "  tg{:<4} | avg = {:8.2} tok/s ({:5.2} ms/tok) | best = {:8.2} tok/s ({:5.2} ms/tok)",
        gen_len,
        gen_len as f64 / avg,
        avg * 1000.0 / gen_len as f64,
        gen_len as f64 / best,
        best * 1000.0 / gen_len as f64,
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model_path = PathBuf::from(
        args.get(1)
            .cloned()
            .ok_or("usage: bench_gpu <model.gguf> [reps] [all|pp|tg]")?,
    );
    let reps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
    let mode = args.get(3).map(String::as_str).unwrap_or("all");

    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    let gguf = GgufFile::open(&model_path)?;
    let cpu_model = Lfm3Model::load(&gguf)?;
    let gpu_model = GpuLfm3Model::from_cpu(&cpu_model, &stream)?;
    println!(
        "[swik bench_gpu] {} ({}, wave={}) | reps={} | mode={}",
        dev.name, dev.arch, dev.warp_size, reps, mode
    );

    match mode {
        "all" => {
            bench_prefill(&gpu_model, &stream, 128, reps)?;
            bench_prefill(&gpu_model, &stream, 378, reps)?;
            bench_prefill(&gpu_model, &stream, 512, reps)?;
            bench_prefill(&gpu_model, &stream, 2048, reps)?;
            bench_decode(&gpu_model, &stream, 256, reps)?;
        }
        "pp128" => bench_prefill(&gpu_model, &stream, 128, reps)?,
        "pp378" => bench_prefill(&gpu_model, &stream, 378, reps)?,
        "pp512" => bench_prefill(&gpu_model, &stream, 512, reps)?,
        "pp2048" => bench_prefill(&gpu_model, &stream, 2048, reps)?,
        "tg256" => bench_decode(&gpu_model, &stream, 256, reps)?,
        other => return Err(format!("unknown mode: {other}").into()),
    }
    Ok(())
}
