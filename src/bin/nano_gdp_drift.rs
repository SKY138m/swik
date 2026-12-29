//! GDP state recurrence validation and 32K state drift check.
//!
//! Usage:
//!   nano_gdp_drift <Nano.gguf> validate <layer> <pos1-dir> ... <pos5-dir>
//!   nano_gdp_drift <Nano.gguf> drift <layer> [--tokens 32768] [--chunk 1024]
//!                  [--g-dir <capture-dir> ...]
//!
//! `validate` feeds CPU-captured GDP prep inputs to both a sequential CPU
//! recurrence and the GPU state kernel, so projection quantization is removed
//! from the state-kernel comparison.  `drift` runs a synthetic prepped input
//! stream for one GDP layer over a long context, comparing the register-resident
//! GPU state with a sequential CPU recurrence at checkpoints.  `--g-dir`
//! replaces the synthetic g values with captured per-head values.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use swik::gpu::{self, DeviceBuf, GpuStream};
use swik::nano::cpu::NanoCpuModel;

const D: usize = 128;
const DV: usize = 64;
const R: usize = 3;

struct Capture {
    files: HashMap<String, PathBuf>,
}

impl Capture {
    fn open(dir: &Path) -> Result<Self, String> {
        let manifest = fs::read_to_string(dir.join("manifest.tsv"))
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut files = HashMap::new();
        for line in manifest.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.len() == 4 {
                files.insert(fields[0].to_string(), dir.join(fields[3]));
            }
        }
        Ok(Self { files })
    }

    fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let path = self
            .files
            .get(name)
            .ok_or_else(|| format!("capture is missing {name}"))?;
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() % 4 != 0 {
            return Err(format!("{}: byte size is not a multiple of 4", path.display()));
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xv = x as f64;
        let yv = y as f64;
        num += (xv - yv) * (xv - yv);
        den += yv * yv;
    }
    if den > 0.0 { (num / den).sqrt() } else { num.sqrt() }
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn observable_state(full: &[f32], h: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(h * DV * D);
    for head in 0..h {
        let base = head * D * D;
        out.extend_from_slice(&full[base..base + DV * D]);
    }
    out
}

/// Sequential CPU GDP state recurrence.  `state` is [head][rows][i]; q/k/v/beta/g
/// use the same layouts as the GPU kernel.  The CPU/ggml square state uses
/// rows=128, while the GPU stores only the 64 observable rows.  The final q
/// read-out is not needed for state evolution.
fn cpu_gdp_state_apply(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    g: &[f32],
    tokens: usize,
    h: usize,
    rows: usize,
) {
    state
        .par_chunks_mut(rows * D)
        .enumerate()
        .for_each(|(head, hstate)| {
            for t in 0..tokens {
                let decay = g[t * h + head].exp();
                if decay != 1.0 {
                    for x in hstate.iter_mut() {
                        *x *= decay;
                    }
                }
                for step in 0..R {
                    let b = beta[t * R * h + head + h * step];
                    let kbase = t * R * h * D + step * h * D + head * D;
                    let vbase = t * R * h * DV + step * h * DV + head * DV;
                    let kk = &k[kbase..kbase + D];
                    for j in 0..rows {
                        let row = &mut hstate[j * D..(j + 1) * D];
                        let mut dot = 0.0f32;
                        for i in 0..D {
                            dot += row[i] * kk[i];
                        }
                        let value = if j < DV { v[vbase + j] } else { 0.0 };
                        let delta = (value - dot) * b;
                        for i in 0..D {
                            row[i] += kk[i] * delta;
                        }
                    }
                }
            }
        });
    // q is not used by the state evolution; keep the argument in the
    // signature so callers validate all prep buffers.
    let _ = q;
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as u32;
        (u as f32) * (1.0 / 16_777_216.0)
    }

    fn signed(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

fn fill_norm(rng: &mut Rng, dst: &mut [f32]) {
    let mut sum = 0.0f32;
    for x in dst.iter_mut() {
        let v = rng.signed();
        *x = v;
        sum += v * v;
    }
    let inv = if sum > 0.0 { 1.0 / sum.sqrt() } else { 0.0 };
    for x in dst.iter_mut() {
        *x *= inv;
    }
}

fn make_chunk(
    rng: &mut Rng,
    tokens: usize,
    h: usize,
    token_offset: usize,
    g_pattern: Option<(&[f32], usize)>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut q = vec![0.0f32; tokens * h * D];
    let mut k = vec![0.0f32; tokens * R * h * D];
    let mut v = vec![0.0f32; tokens * R * h * DV];
    let mut beta = vec![0.0f32; tokens * R * h];
    let mut g = vec![0.0f32; tokens * h];
    for t in 0..tokens {
        for head in 0..h {
            let qbase = t * h * D + head * D;
            fill_norm(rng, &mut q[qbase..qbase + D]);
            for step in 0..R {
                let kbase = t * R * h * D + step * h * D + head * D;
                fill_norm(rng, &mut k[kbase..kbase + D]);
                let vbase = t * R * h * DV + step * h * DV + head * DV;
                for j in 0..DV {
                    v[vbase + j] = rng.signed() * 0.5;
                }
                beta[t * R * h + head + h * step] = 0.05 + 0.9 * rng.unit();
            }
            g[t * h + head] = match g_pattern {
                Some((pattern, positions)) => {
                    pattern[((token_offset + t) % positions) * h + head]
                }
                None => -0.02 - 0.5 * rng.unit(),
            };
        }
    }
    (q, k, v, beta, g)
}

fn run_validate(
    cpu: &NanoCpuModel,
    layer: usize,
    dirs: &[PathBuf],
) -> Result<(), String> {
    let h = cpu.cfg.ssm_group_count;
    let stream = GpuStream::new()?;
    let caps: Vec<Capture> = dirs
        .iter()
        .map(|d| Capture::open(d))
        .collect::<Result<Vec<_>, _>>()?;
    let full_state_n = h * D * D;
    let mut cpu_states = Vec::with_capacity(5);
    for (p, cap) in caps.iter().enumerate() {
        let st = cap.f32(&format!("gdp_state-{layer}"))?;
        if st.len() != full_state_n {
            return Err(format!(
                "position {p}: state length {} expected {full_state_n}",
                st.len()
            ));
        }
        cpu_states.push(st);
    }
    let mut q4 = Vec::new();
    let mut k4 = Vec::new();
    let mut v4 = Vec::new();
    let mut beta4 = Vec::new();
    let mut g4 = Vec::new();
    for p in 1..5 {
        q4.extend_from_slice(&caps[p].f32(&format!("gdp_q_norm-{layer}"))?);
        k4.extend_from_slice(&caps[p].f32(&format!("gdp_k_norm-{layer}"))?);
        v4.extend_from_slice(&caps[p].f32(&format!("gdp_v-{layer}"))?);
        beta4.extend_from_slice(&caps[p].f32(&format!("gdp_beta-{layer}"))?);
        g4.extend_from_slice(&caps[p].f32(&format!("gdp_g-{layer}"))?);
    }
    if q4.len() != 4 * h * D
        || k4.len() != 4 * R * h * D
        || v4.len() != 4 * R * h * DV
        || beta4.len() != 4 * R * h
        || g4.len() != 4 * h
    {
        return Err("captured GDP prep buffers have unexpected sizes".into());
    }

    let mut ref_state = cpu_states[0].clone();
    let mut ref_vs_cpu = 0.0f64;
    let mut worst_ref = String::new();
    for p in 0..4 {
        let t = 1usize;
        cpu_gdp_state_apply(
            &mut ref_state,
            &q4[p * h * D..(p + 1) * h * D],
            &k4[p * R * h * D..(p + 1) * R * h * D],
            &v4[p * R * h * DV..(p + 1) * R * h * DV],
            &beta4[p * R * h..(p + 1) * R * h],
            &g4[p * h..(p + 1) * h],
            t,
            h,
            D,
        );
        let r = rel_l2(&ref_state, &cpu_states[p + 1]);
        if r > ref_vs_cpu {
            ref_vs_cpu = r;
            worst_ref = format!("token {}", p + 1);
        }
    }
    let gpu_state_initial = observable_state(&cpu_states[0], h);
    let mut gpu_state = DeviceBuf::from_slice(&gpu_state_initial, Some(&stream))?;
    let qd = DeviceBuf::from_slice(&q4, Some(&stream))?;
    let kd = DeviceBuf::from_slice(&k4, Some(&stream))?;
    let vd = DeviceBuf::from_slice(&v4, Some(&stream))?;
    let bd = DeviceBuf::from_slice(&beta4, Some(&stream))?;
    let gd = DeviceBuf::from_slice(&g4, Some(&stream))?;
    let mut out = DeviceBuf::<f32>::alloc(4 * h * DV)?;
    gpu::nano_gdp_apply_f32(
        &qd,
        &kd,
        &vd,
        &bd,
        &gd,
        None,
        &mut gpu_state,
        &mut out,
        4,
        h,
        1.0 / (D as f32).sqrt(),
        Some(&stream),
    )?;
    let gpu_final = gpu_state.to_vec(Some(&stream))?;
    let cpu_final = observable_state(&cpu_states[4], h);
    let ref_final = observable_state(&ref_state, h);
    let gpu_vs_cpu = rel_l2(&gpu_final, &cpu_final);
    let gpu_vs_ref = rel_l2(&gpu_final, &ref_final);
    println!("layer={layer} captured prep inputs, four tokens:");
    println!(
        "  CPU sequential recurrence vs CPU state capture: max_rel_l2={ref_vs_cpu:.6e} (worst {worst_ref})"
    );
    println!(
        "  GPU state kernel (same CPU prep) vs CPU capture: max_rel_l2={gpu_vs_cpu:.6e} (4 tokens)"
    );
    println!(
        "  GPU state kernel vs CPU sequential recurrence: max_rel_l2={gpu_vs_ref:.6e}, max_abs={:.6e}",
        max_abs(&gpu_final, &ref_final)
    );
    if ref_vs_cpu > 1e-5 {
        return Err("CPU recurrence reference does not match the captured CPU state".into());
    }
    Ok(())
}

fn run_drift(
    cpu: &NanoCpuModel,
    layer: usize,
    tokens: usize,
    chunk: usize,
    g_pattern: Option<Vec<f32>>,
    g_positions: usize,
) -> Result<(), String> {
    let h = cpu.cfg.ssm_group_count;
    let stream = GpuStream::new()?;
    let state_n = h * DV * D;
    let mut cpu_state = vec![0.0f32; state_n];
    let mut gpu_state = DeviceBuf::from_slice(&cpu_state, Some(&stream))?;
    let mut rng = Rng(0x1234_5678_9ABC_DEF0 ^ (layer as u64));
    let mut out = DeviceBuf::<f32>::alloc(chunk * h * DV)?;
    let g_source = if g_pattern.is_some() {
        "captured g values, synthetic q/k/v/beta"
    } else {
        "synthetic g (range -0.52..-0.02), synthetic q/k/v/beta"
    };
    println!(
        "layer={layer} prepped inputs: tokens={tokens} chunk={chunk} heads={h}; {g_source}"
    );
    let mut done = 0usize;
    let mut next_report = 0usize;
    while done < tokens {
        let t = (tokens - done).min(chunk);
        let (q, k, v, beta, g) = make_chunk(
            &mut rng,
            t,
            h,
            done,
            g_pattern.as_deref().map(|p| (p, g_positions)),
        );
        let qd = DeviceBuf::from_slice(&q, Some(&stream))?;
        let kd = DeviceBuf::from_slice(&k, Some(&stream))?;
        let vd = DeviceBuf::from_slice(&v, Some(&stream))?;
        let bd = DeviceBuf::from_slice(&beta, Some(&stream))?;
        let gd = DeviceBuf::from_slice(&g, Some(&stream))?;
        if out.len() < t * h * DV {
            out = DeviceBuf::<f32>::alloc(t * h * DV)?;
        }
        gpu::nano_gdp_apply_f32(
            &qd,
            &kd,
            &vd,
            &bd,
            &gd,
            None,
            &mut gpu_state,
            &mut out,
            t,
            h,
            1.0 / (D as f32).sqrt(),
            Some(&stream),
        )?;
        cpu_gdp_state_apply(&mut cpu_state, &q, &k, &v, &beta, &g, t, h, DV);
        done += t;
        if done >= next_report || done == tokens {
            let gpu_host = gpu_state.to_vec(Some(&stream))?;
            println!(
                "  tokens={done:6}: rel_l2={:.6e} max_abs={:.6e}",
                rel_l2(&gpu_host, &cpu_state),
                max_abs(&gpu_host, &cpu_state)
            );
            next_report = done + 8192;
        }
    }
    let gpu_host = gpu_state.to_vec(Some(&stream))?;
    let final_rel = rel_l2(&gpu_host, &cpu_state);
    println!(
        "final: tokens={tokens} rel_l2={:.6e} max_abs={:.6e}",
        final_rel,
        max_abs(&gpu_host, &cpu_state)
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model_path = PathBuf::from(args.next().ok_or("missing model path")?);
    let mode = args.next().ok_or("missing mode: validate or drift")?;
    let layer: usize = args
        .next()
        .ok_or("missing layer")?
        .parse()
        .map_err(|_| "bad layer")?;
    let cpu = NanoCpuModel::open(&model_path)?;
    if !cpu.cfg.is_gdp(layer) {
        return Err(format!("layer {layer} is not a GDP layer"));
    }
    if cpu.cfg.ssm_state_size != D
        || cpu.cfg.ssm_inner_size / cpu.cfg.ssm_group_count != DV
        || cpu.cfg.ssm_conv_kernel != 4
    {
        return Err("unsupported GDP dimensions".into());
    }
    if mode == "validate" {
        let mut dirs = Vec::new();
        for _ in 0..5 {
            dirs.push(PathBuf::from(
                args.next().ok_or("validate needs five capture directories")?,
            ));
        }
        return run_validate(&cpu, layer, &dirs);
    }
    if mode != "drift" {
        return Err("mode must be validate or drift".into());
    }
    let mut tokens = 32768usize;
    let mut chunk = 1024usize;
    let mut g_dirs = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--tokens" => {
                tokens = args
                    .next()
                    .ok_or("missing --tokens value")?
                    .parse()
                    .map_err(|_| "bad --tokens value")?;
            }
            "--chunk" => {
                chunk = args
                    .next()
                    .ok_or("missing --chunk value")?
                    .parse()
                    .map_err(|_| "bad --chunk value")?;
            }
            "--g-dir" => {
                g_dirs.push(PathBuf::from(
                    args.next().ok_or("missing --g-dir value")?,
                ));
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let g_pattern = if g_dirs.is_empty() {
        None
    } else {
        let h = cpu.cfg.ssm_group_count;
        let mut pattern = Vec::with_capacity(g_dirs.len() * h);
        for dir in &g_dirs {
            let cap = Capture::open(dir)?;
            let g = cap.f32(&format!("gdp_g-{layer}"))?;
            if g.len() != h {
                return Err(format!(
                    "{}: gdp_g-{layer} has {} values, expected {h}",
                    dir.display(),
                    g.len()
                ));
            }
            pattern.extend_from_slice(&g);
        }
        Some(pattern)
    };
    run_drift(&cpu, layer, tokens, chunk, g_pattern, g_dirs.len())
}
