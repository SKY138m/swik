//! Direct single-expert comparison helper.
//!
//! Reads a real captured router shortcut, computes the CPU expert latent and
//! one selected expert's full up/down output, verifies that recomputation
//! matches the captured full-layer expert tensors, and optionally compares
//! against up/down files produced by ggml CPU on the same activation.

use std::fs;
use std::path::{Path, PathBuf};

use swik::nano::cpu::NanoCpuModel;

fn load_f32(path: &Path, expected: usize) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() != expected * 4 {
        return Err(format!(
            "{}: expected {} f32 values, got {} bytes",
            path.display(),
            expected,
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn load_i32(path: &Path, expected: usize) -> Result<Vec<i32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() != expected * 4 {
        return Err(format!(
            "{}: expected {} i32 values, got {} bytes",
            path.display(),
            expected,
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn write_f32(path: &Path, data: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn hex_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut h = 0xcbf29ce484222325u64;
    for b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    Ok(format!("{h:016x}"))
}

struct Stats {
    exact: usize,
    total: usize,
    max_abs: f64,
    rel_l2: f64,
}

fn compare(cpu: &[f32], ggml: &[f32]) -> Stats {
    let mut exact = 0usize;
    let mut max_abs = 0.0f64;
    let mut diff2 = 0.0f64;
    let mut norm2 = 0.0f64;
    for (a, b) in cpu.iter().zip(ggml.iter()) {
        if a.to_bits() == b.to_bits() {
            exact += 1;
        }
        let d = (*a as f64) - (*b as f64);
        diff2 += d * d;
        norm2 += (*a as f64) * (*a as f64);
        if d.abs() > max_abs {
            max_abs = d.abs();
        }
    }
    Stats {
        exact,
        total: cpu.len(),
        max_abs,
        rel_l2: (diff2 / norm2.max(1e-300)).sqrt(),
    }
}

fn require(args: &[String], name: &str) -> Result<String, String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args
                .get(i + 1)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"));
        }
        i += 1;
    }
    Err(format!("missing required option {name}"))
}

fn option(args: &[String], name: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args.get(i + 1).cloned();
        }
        i += 1;
    }
    None
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = PathBuf::from(require(&args, "--model")?);
    let capture = PathBuf::from(option(&args, "--capture").unwrap_or_else(|| {
        "runs/nano_cpu/captures/capital_pos5".to_string()
    }));
    let layer: usize = require(&args, "--layer")?
        .parse()
        .map_err(|e| format!("bad --layer: {e}"))?;
    let choice: usize = require(&args, "--choice")?
        .parse()
        .map_err(|e| format!("bad --choice: {e}"))?;

    let cpu = NanoCpuModel::open(&model)?;
    let cfg = &cpu.cfg;
    let e = cfg.n_embd;
    let d = cfg.moe_latent_size;
    let f = cfg.n_ff_exp[layer];
    let used = cfg.n_expert_used;
    if choice >= used {
        return Err(format!("choice {choice} >= n_expert_used {used}"));
    }

    let routed = load_f32(&capture.join(format!("moe_shortcut-{layer}.bin")), e)?;
    let topk = load_i32(&capture.join(format!("ffn_moe_topk-{layer}.bin")), used)?;
    let cap_up = load_f32(&capture.join(format!("ffn_moe_up-{layer}.bin")), used * f)?;
    let cap_down = load_f32(&capture.join(format!("ffn_moe_down-{layer}.bin")), used * d)?;

    let latent = cpu.moe_latent(layer, &routed)?;
    let mut all_cpu_exact = 0usize;
    let mut selected_up = None;
    let mut selected_down = None;
    let mut selected_expert = 0usize;
    for c in 0..used {
        let expert = topk[c] as usize;
        let (up, down) = cpu.moe_expert(layer, &latent, expert)?;
        let up_exact = up
            .iter()
            .zip(&cap_up[c * f..(c + 1) * f])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let down_exact = down
            .iter()
            .zip(&cap_down[c * d..(c + 1) * d])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        if up_exact && down_exact {
            all_cpu_exact += 1;
        }
        if c == choice {
            selected_expert = expert;
            selected_up = Some(up);
            selected_down = Some(down);
        }
    }
    let up = selected_up.ok_or("selected choice missing")?;
    let down = selected_down.ok_or("selected choice missing")?;
    println!(
        "[expert] layer={layer} choice={choice} expert={selected_expert} latent={} topk_bits={all_cpu_exact}/{used}",
        hex_file(&capture.join(format!("moe_shortcut-{layer}.bin")))?
    );
    if all_cpu_exact != used {
        return Err(format!(
            "recomputed CPU experts do not match the captured full-layer outputs: {all_cpu_exact}/{used}"
        ));
    }

    if let Some(path) = option(&args, "--latent-out") {
        let path = PathBuf::from(path);
        write_f32(&path, &latent)?;
        println!("[expert] wrote latent {} f32 to {}", latent.len(), path.display());
    }
    if let Some(path) = option(&args, "--cpu-up-out") {
        let path = PathBuf::from(path);
        write_f32(&path, &up)?;
        println!("[expert] wrote cpu up {} f32 to {}", up.len(), path.display());
    }
    if let Some(path) = option(&args, "--cpu-down-out") {
        let path = PathBuf::from(path);
        write_f32(&path, &down)?;
        println!("[expert] wrote cpu down {} f32 to {}", down.len(), path.display());
    }

    let ggml_up = option(&args, "--ggml-up");
    let ggml_down = option(&args, "--ggml-down");
    if ggml_up.is_some() != ggml_down.is_some() {
        return Err("--ggml-up and --ggml-down must be given together".into());
    }
    if let (Some(up_path), Some(down_path)) = (ggml_up, ggml_down) {
        let up_path = PathBuf::from(up_path);
        let down_path = PathBuf::from(down_path);
        let ggml_up_v = load_f32(&up_path, f)?;
        let ggml_down_v = load_f32(&down_path, d)?;
        let u = compare(&up, &ggml_up_v);
        let dn = compare(&down, &ggml_down_v);
        println!(
            "[expert] ggml up: exact={}/{} max|d|={:.6e} relL2={:.6e}",
            u.exact, u.total, u.max_abs, u.rel_l2
        );
        println!(
            "[expert] ggml down: exact={}/{} max|d|={:.6e} relL2={:.6e}",
            dn.exact, dn.total, dn.max_abs, dn.rel_l2
        );
    }
    Ok(())
}
