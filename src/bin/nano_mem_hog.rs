//! Hold RAM or VRAM for a fixed duration while another Nano process runs.
//!
//! Usage:
//!   nano_mem_hog ram  --gib 10  --seconds 600
//!   nano_mem_hog vram --gib 1.5 --seconds 600
//!
//! The RAM mode touches every byte of an anonymous allocation.  The VRAM mode
//! allocates device memory, zeroes it with a GPU kernel, and holds it until
//! the requested time has passed.

use std::thread::sleep;
use std::time::{Duration, Instant};

use swik::gpu::{self, DeviceBuf, GpuStream};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

fn value(args: &[String], name: &str, default: Option<f64>) -> Result<f64, String> {
    let pos = args.iter().position(|a| a == name);
    match pos {
        Some(i) => args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {name}"))?
            .parse::<f64>()
            .map_err(|_| format!("invalid value for {name}")),
        None => default.ok_or_else(|| format!("{name} is required")),
    }
}

fn hold_ram(gib: f64, seconds: u64) -> Result<(), String> {
    let bytes = (gib * GIB) as usize;
    let mut data: Vec<u8> = Vec::new();
    data.try_reserve_exact(bytes)
        .map_err(|e| format!("RAM hog: cannot reserve {gib} GiB: {e}"))?;
    data.resize(bytes, 1);
    let touched = bytes.div_ceil(4096);
    println!(
        "ram-hog ready: {:.3} GiB anonymous memory, {} pages, pid {}",
        bytes as f64 / GIB,
        touched,
        std::process::id()
    );
    sleep(Duration::from_secs(seconds));
    println!("ram-hog exiting: {:.3} GiB", bytes as f64 / GIB);
    drop(data);
    Ok(())
}

fn hold_vram(gib: f64, seconds: u64) -> Result<(), String> {
    let bytes = (gib * GIB) as usize;
    if bytes % std::mem::size_of::<f32>() != 0 {
        return Err("VRAM hog size must be a multiple of 4 bytes".into());
    }
    let stream = GpuStream::new()?;
    let before = gpu::free_mem_bytes(0)?;
    let n = bytes / std::mem::size_of::<f32>();
    let mut data = DeviceBuf::<f32>::alloc(n)?;
    gpu::nano_moe_zero_f32(&mut data, n, Some(&stream))?;
    stream.sync()?;
    let after = gpu::free_mem_bytes(0)?;
    println!(
        "vram-hog ready: {:.3} GiB device memory, free {:.3} -> {:.3} GiB, pid {}",
        bytes as f64 / GIB,
        before as f64 / GIB,
        after as f64 / GIB,
        std::process::id()
    );
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(seconds) {
        sleep(Duration::from_millis(500));
    }
    println!("vram-hog exiting: free {:.3} GiB", gpu::free_mem_bytes(0)? as f64 / GIB);
    drop(data);
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().ok_or("usage: nano_mem_hog ram|vram --gib F --seconds N")?;
    let gib = value(&args[1..], "--gib", None)?;
    let seconds = value(&args[1..], "--seconds", Some(600.0))?;
    if gib <= 0.0 || seconds < 0.0 {
        return Err("--gib and --seconds must be non-negative".into());
    }
    match mode.as_str() {
        "ram" => hold_ram(gib, seconds as u64),
        "vram" => hold_vram(gib, seconds as u64),
        other => Err(format!("unknown mode {other:?}; expected ram or vram")),
    }
}
