//! Direct-I/O random-read probe for the model's SSD.

use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Barrier};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::rules::EXPERT_AVG_BYTES;
use super::system::{CpuUsageSnapshot, other_cpu_pct};

const ALIGN: usize = crate::platform::PAGE_SIZE;

pub fn read_bytes() -> usize {
    // 2.09 MB rounded up to a 4 KiB multiple (511 * 4096 = 2,093,056).
    ((EXPERT_AVG_BYTES as usize + ALIGN - 1) / ALIGN) * ALIGN
}

struct AlignedBuf {
    v: Vec<u8>,
    off: usize,
    len: usize,
}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        let v = vec![0u8; len + ALIGN];
        let base = v.as_ptr() as usize;
        let off = (ALIGN - (base % ALIGN)) % ALIGN;
        Self { v, off, len }
    }

    fn slice_mut(&mut self) -> &mut [u8] {
        &mut self.v[self.off..self.off + self.len]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SsdConcurrency {
    pub concurrency: usize,
    pub samples: Vec<f64>,
    /// Fastest of the three samples.
    pub best_gbs: f64,
    pub spread: f64,
    pub other_cpu_pct: f64,
    pub temporary: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SsdMeasurement {
    pub path: String,
    pub file_bytes: u64,
    pub read_bytes: usize,
    pub requests_per_sample: usize,
    pub concurrency: Vec<SsdConcurrency>,
    pub temporary: bool,
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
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

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> Result<(), String> {
    let mut done = 0usize;
    while done < buf.len() {
        match crate::platform::read_at(file, &mut buf[done..], offset + done as u64) {
            Ok(0) => return Err(format!("short read at offset {offset}")),
            Ok(n) => {
                done += n;
                if done < buf.len() {
                    // Direct I/O requires every retry to stay aligned. A
                    // partial read would make the next buffer unaligned, so
                    // treat it as a failed direct read.
                    return Err(format!(
                        "short read at offset {offset}: got {done} of {} bytes",
                        buf.len()
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read failed at offset {offset}: {e}")),
        }
    }
    Ok(())
}

/// Measure one concurrency level. `requests` is the total number of 2.09 MB
/// reads in the sample; each thread handles `requests / concurrency` of them
/// as fast as it can (so multiple requests are in flight at once).
fn sample_concurrency(
    path: &Path,
    file_bytes: u64,
    concurrency: usize,
    requests: usize,
    seed: u64,
    snapshot: &dyn Fn() -> CpuUsageSnapshot,
    ncpu: usize,
) -> Result<(f64, f64), String> {
    let chunk = read_bytes();
    let max_off = (file_bytes.saturating_sub(chunk as u64)) / ALIGN as u64;
    if max_off == 0 {
        return Err("model file is smaller than one 2.09 MB expert".to_string());
    }
    let file = crate::platform::open_direct(path).map_err(|e| {
        format!(
            "open {} with {}: {e}",
            path.display(),
            crate::platform::direct_io_name()
        )
    })?;
    let barrier = Arc::new(Barrier::new(concurrency + 1));
    let (results, elapsed, before): (Vec<Result<u64, String>>, f64, CpuUsageSnapshot) =
        std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for tid in 0..concurrency {
            let barrier = Arc::clone(&barrier);
            let file = &file;
            let path = path.to_path_buf();
            handles.push(scope.spawn(move || -> Result<u64, String> {
                let mut state = seed
                    ^ (tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ 0xD1B5_4A32_D192_ED03;
                let per = requests / concurrency;
                let mut buf = AlignedBuf::new(chunk);
                // One untimed read per thread warms the drive queue and the
                // aligned buffer pages before the barrier.
                let warm_off = (next_u64(&mut state) % max_off) * ALIGN as u64;
                let warm = read_exact_at(file, buf.slice_mut(), warm_off)
                    .map_err(|e| format!("{e} ({})", path.display()));
                barrier.wait();
                warm?;
                for _ in 0..per {
                    let off = (next_u64(&mut state) % max_off) * ALIGN as u64;
                    read_exact_at(file, buf.slice_mut(), off)
                        .map_err(|e| format!("{e} ({})", path.display()))?;
                    // Touch the last byte so the compiler cannot discard the read.
                    std::hint::black_box(buf.slice_mut()[chunk - 1]);
                }
                Ok((per * chunk) as u64)
            }));
        }
        barrier.wait();
        let before = snapshot();
        let t0 = Instant::now();
        let res = handles.into_iter().map(|h| h.join().unwrap()).collect();
        (res, t0.elapsed().as_secs_f64(), before)
    });
    let other = other_cpu_pct(before, snapshot(), elapsed, ncpu);
    let mut bytes = 0u64;
    for r in results {
        bytes += r?;
    }
    let gbs = bytes as f64 / elapsed.max(1e-9) / 1e9;
    Ok((gbs, other))
}

pub struct SsdOptions {
    pub samples: usize,
    pub requests_per_sample: usize,
    pub concurrency: Vec<usize>,
}

impl Default for SsdOptions {
    fn default() -> Self {
        Self {
            samples: 3,
            requests_per_sample: 160,
            concurrency: vec![1, 4, 8],
        }
    }
}

pub fn measure_ssd(
    path: &Path,
    opts: &SsdOptions,
    snapshot: &dyn Fn() -> CpuUsageSnapshot,
    ncpu: usize,
) -> Result<SsdMeasurement, String> {
    let file_bytes = std::fs::metadata(path)
        .map_err(|e| format!("metadata {}: {e}", path.display()))?
        .len();
    if file_bytes < read_bytes() as u64 {
        return Err(format!(
            "{} is only {} bytes; cannot read 2.09 MB per request",
            path.display(),
            file_bytes
        ));
    }
    let chunk = read_bytes();
    let mut out = Vec::new();
    for &concurrency in &opts.concurrency {
        if opts.requests_per_sample < concurrency {
            return Err(format!(
                "requests_per_sample {} < concurrency {concurrency}",
                opts.requests_per_sample
            ));
        }
        let mut samples = Vec::new();
        let mut other_max = 0.0f64;
        for s in 0..opts.samples {
            let (gbs, other) = sample_concurrency(
                path,
                file_bytes,
                concurrency,
                opts.requests_per_sample,
                0x5511 + (s as u64) * 17 + concurrency as u64,
                snapshot,
                ncpu,
            )?;
            other_max = other_max.max(other);
            samples.push(gbs);
        }
        let best_gbs = samples.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let spread = spread_pct(&samples);
        let temporary = spread > 10.0 || other_max > 20.0;
        out.push(SsdConcurrency {
            concurrency,
            samples,
            best_gbs,
            spread,
            other_cpu_pct: other_max,
            temporary,
        });
    }
    let temporary = out.iter().any(|c| c.temporary);
    Ok(SsdMeasurement {
        path: path.display().to_string(),
        file_bytes,
        read_bytes: chunk,
        requests_per_sample: opts.requests_per_sample,
        concurrency: out,
        temporary,
    })
}
