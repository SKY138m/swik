//! First GPU kernel verification harness: HIP multi-token matmul vs CPU reference.
//!
//! Uses REAL intermediate activations dumped from the CPU golden oracle (`Lfm3Model`)
//! so upstream layer errors never mix into the matmul comparison.
//!
//! Tests both single-token (`M = 1`, decode) and multi-token (`M = prompt_len`, prefill)
//! across representative LFM3 projection shapes, measuring relative error for:
//!   - F32    : W(f32) * X(f32) -> Y(f32)  (F32 acc)
//!   - W16A32 : W(f16) * X(f32) -> Y(f32)  (F32 acc, native GGUF F16 weights)
//!   - F16    : W(f16) * X(f16) -> Y(f16)  (F32 acc, pure F16 I/O)

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use half::f16;
use swik::gguf::{GgmlType, GgufFile};
use swik::gpu::{self, DeviceBuf, GpuStream};
use swik::inspect::Inspector;
use swik::model::{Lfm3Model, Lfm3State};
use swik::ops;
use swik::tensor::MatrixView;
use swik::tokenizer::Tokenizer;

const TOL_REL_L2_F32: f64 = 1e-6;
const TOL_REL_L2_W16A32: f64 = 1e-6;
const TOL_REL_L2_F16: f64 = 5e-4;

struct CaseSpec {
    label: &'static str,
    weight_name: &'static str,
    input_hook: &'static str, // file suffix inside dump dir: step{pos:04}_{input_hook}.f32
}

const CASES: &[CaseSpec] = &[
    CaseSpec {
        label: "L00 shortconv.in_proj",
        weight_name: "blk.0.shortconv.in_proj.weight",
        input_hook: "L00_operator_norm",
    },
    CaseSpec {
        label: "L02 attn_q",
        weight_name: "blk.2.attn_q.weight",
        input_hook: "L02_operator_norm",
    },
    CaseSpec {
        label: "L02 attn_gate",
        weight_name: "blk.2.attn_gate.weight",
        input_hook: "L02_operator_norm",
    },
    CaseSpec {
        label: "L00 ffn_gate",
        weight_name: "blk.0.ffn_gate.weight",
        input_hook: "L00_ffn_norm",
    },
    CaseSpec {
        label: "lm_head (tied embd)",
        weight_name: "token_embd.weight",
        input_hook: "result_norm",
    },
];

struct ErrorMetrics {
    rel_l2: f64,
    max_abs: f64,
    rel_max_vs_inf: f64, // max_abs / max_i(|ref_i|)
    rmse: f64,
    cos: f64,
}

fn compute_metrics(gpu_y: &[f32], cpu_y: &[f32]) -> ErrorMetrics {
    assert_eq!(gpu_y.len(), cpu_y.len());
    let mut sum_diff_sq = 0.0f64;
    let mut sum_ref_sq = 0.0f64;
    let mut sum_gpu_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut max_ref = 0.0f64;

    for (&g, &c) in gpu_y.iter().zip(cpu_y.iter()) {
        let gd = g as f64;
        let cd = c as f64;
        let d = (gd - cd).abs();
        if d > max_abs {
            max_abs = d;
        }
        if cd.abs() > max_ref {
            max_ref = cd.abs();
        }
        sum_diff_sq += d * d;
        sum_ref_sq += cd * cd;
        sum_gpu_sq += gd * gd;
        dot += gd * cd;
    }

    let n = cpu_y.len() as f64;
    let rel_l2 = if sum_ref_sq > 0.0 {
        (sum_diff_sq / sum_ref_sq).sqrt()
    } else {
        0.0
    };
    let rel_max_vs_inf = if max_ref > 0.0 {
        max_abs / max_ref
    } else {
        0.0
    };
    let rmse = (sum_diff_sq / n).sqrt();
    let cos = if sum_ref_sq > 0.0 && sum_gpu_sq > 0.0 {
        dot / (sum_ref_sq.sqrt() * sum_gpu_sq.sqrt())
    } else {
        0.0
    };

    ErrorMetrics {
        rel_l2,
        max_abs,
        rel_max_vs_inf,
        rmse,
        cos,
    }
}

fn read_f32_file(path: &Path) -> Result<Vec<f32>, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("invalid f32 file length: {}", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn load_weight_f16_bits(w: &MatrixView<'_>) -> Result<Vec<u16>, String> {
    if w.dtype != GgmlType::F16 {
        return Err(format!(
            "expected F16 weight for {}, got {:?}",
            w.name, w.dtype
        ));
    }
    Ok(w.data
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut model_path = std::env::var("SWIK_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("LFM3-1.7B-F16.gguf"));
    let mut prompt = "Explain how a transformer inference engine works step by step.".to_string();
    let mut device_id = 0i32;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-m" | "--model" => {
                model_path = PathBuf::from(args.next().ok_or("missing --model")?);
            }
            "-p" | "--prompt" => {
                prompt = args.next().ok_or("missing --prompt")?;
            }
            "--device" => {
                device_id = args
                    .next()
                    .ok_or("missing --device")?
                    .parse::<i32>()
                    .map_err(|e| format!("invalid --device: {e}"))?;
            }
            other => return Err(format!("unknown arg: {other}")),
        }
    }

    // 1. Initialize HIP device & stream
    let dev = gpu::init_device(device_id)?;
    let stream = GpuStream::new()?;
    println!(
        "[GPU] device={} name=\"{}\" arch={} vram={:.2} GiB warp_size={}",
        dev.id,
        dev.name,
        dev.arch,
        dev.total_mem_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        dev.warp_size
    );

    // 2. Load CPU golden model and collect real multi-token inputs via Inspector
    let gguf = GgufFile::open(&model_path)?;
    let model = Lfm3Model::load(&gguf)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let prompt_tokens = tok.encode(&prompt, None);
    let m_multi = prompt_tokens.len();
    println!(
        "[CPU] prompt=\"{prompt}\" -> {m_multi} tokens (testing M=1 and M={m_multi})"
    );

    let tmp_dir = std::env::temp_dir().join(format!("swik_hip_test_{}", std::process::id()));
    let layers: HashSet<usize> = [0usize, 2usize].into_iter().collect();
    let mut inspector = Inspector::new(false, Some(tmp_dir.clone()), None, Some(layers))?;
    let mut state = Lfm3State::new(&model.cfg, m_multi + 2);

    for (pos, &tid) in prompt_tokens.iter().enumerate() {
        let _ = model.forward_token(tid, pos, &mut state, &mut inspector);
    }
    inspector.finish()?;

    // 3. Compare GPU HIP matmul (F32, W16A32, F16) against CPU reference on real inputs
    println!();
    println!(
        "{:<22} | {:>12} | {:<6} | {:>10} | {:>10} | {:>10} | {:>10} | {:>12}",
        "Projection", "Shape [M,N,K]", "Mode", "rel_l2", "max/inf", "max_abs", "rmse", "cos"
    );
    println!("{}", "-".repeat(112));

    for case in CASES {
        let w_view = MatrixView::from_gguf(&gguf, case.weight_name)?;
        let n = w_view.rows;
        let k = w_view.cols;

        // Gather real [m_multi, k] activations from CPU dump
        let mut x_all = Vec::with_capacity(m_multi * k);
        for pos in 0..m_multi {
            let p = tmp_dir.join(format!("step{pos:04}_{}.f32", case.input_hook));
            let row = read_f32_file(&p)?;
            assert_eq!(row.len(), k);
            x_all.extend_from_slice(&row);
        }

        // Upload weight once in F32 and in native F16
        let w_f16_bits = load_weight_f16_bits(&w_view)?;
        let w_f32: Vec<f32> = w_f16_bits
            .iter()
            .map(|&bits| f16::from_bits(bits).to_f32())
            .collect();

        let d_w_f32 = DeviceBuf::from_slice(&w_f32, Some(&stream))?;
        let d_w_f16 = DeviceBuf::from_slice(&w_f16_bits, Some(&stream))?;

        for &m in &[1usize, m_multi] {
            let x_slice = &x_all[..m * k];

            // Exact CPU golden output Y_cpu[m, n] from the exact same input slice
            let mut y_cpu = vec![0.0f32; m * n];
            for tok_idx in 0..m {
                ops::matvec(
                    &w_view,
                    &x_slice[tok_idx * k..(tok_idx + 1) * k],
                    &mut y_cpu[tok_idx * n..(tok_idx + 1) * n],
                );
            }

            let shape_str = format!("[{m},{n},{k}]");

            // --- Mode 1: F32 (W:f32 * X:f32 -> Y:f32, F32 acc) ---
            let d_x_f32 = DeviceBuf::from_slice(x_slice, Some(&stream))?;
            let mut d_y_f32 = DeviceBuf::<f32>::alloc(m * n)?;
            gpu::matmul_f32(&d_x_f32, &d_w_f32, &mut d_y_f32, m, n, k, Some(&stream))?;
            stream.sync()?;
            let y_gpu_f32 = d_y_f32.to_vec(Some(&stream))?;
            stream.sync()?;
            let m_f32 = compute_metrics(&y_gpu_f32, &y_cpu);
            println!(
                "{:<22} | {:>12} | {:<6} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {:>12.10}",
                case.label, shape_str, "F32",
                m_f32.rel_l2, m_f32.rel_max_vs_inf, m_f32.max_abs, m_f32.rmse, m_f32.cos
            );
            if m_f32.rel_l2 > TOL_REL_L2_F32 {
                return Err(format!(
                    "FAIL {} {} F32: rel_l2={:.3e} > {:.1e}",
                    case.label, shape_str, m_f32.rel_l2, TOL_REL_L2_F32
                ));
            }

            // --- Mode 2: W16A32 (W:f16 * X:f32 -> Y:f32, F32 acc) ---
            gpu::matmul_w16a32(&d_x_f32, &d_w_f16, &mut d_y_f32, m, n, k, Some(&stream))?;
            stream.sync()?;
            let y_gpu_w16a32 = d_y_f32.to_vec(Some(&stream))?;
            stream.sync()?;
            let m_w16 = compute_metrics(&y_gpu_w16a32, &y_cpu);
            println!(
                "{:<22} | {:>12} | {:<6} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {:>12.10}",
                "", shape_str, "W16A32",
                m_w16.rel_l2, m_w16.rel_max_vs_inf, m_w16.max_abs, m_w16.rmse, m_w16.cos
            );
            if m_w16.rel_l2 > TOL_REL_L2_W16A32 {
                return Err(format!(
                    "FAIL {} {} W16A32: rel_l2={:.3e} > {:.1e}",
                    case.label, shape_str, m_w16.rel_l2, TOL_REL_L2_W16A32
                ));
            }

            // --- Mode 3: F16 (W:f16 * X:f16 -> Y:f16, F32 acc) ---
            let x_f16_bits: Vec<u16> = x_slice.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            let d_x_f16 = DeviceBuf::from_slice(&x_f16_bits, Some(&stream))?;
            let mut d_y_f16 = DeviceBuf::<u16>::alloc(m * n)?;
            gpu::matmul_f16(&d_x_f16, &d_w_f16, &mut d_y_f16, m, n, k, Some(&stream))?;
            stream.sync()?;
            let y_gpu_f16_bits = d_y_f16.to_vec(Some(&stream))?;
            stream.sync()?;
            let y_gpu_f16: Vec<f32> = y_gpu_f16_bits
                .iter()
                .map(|&bits| f16::from_bits(bits).to_f32())
                .collect();
            let m_f16 = compute_metrics(&y_gpu_f16, &y_cpu);
            println!(
                "{:<22} | {:>12} | {:<6} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {:>12.10}",
                "", shape_str, "F16",
                m_f16.rel_l2, m_f16.rel_max_vs_inf, m_f16.max_abs, m_f16.rmse, m_f16.cos
            );
            if m_f16.rel_l2 > TOL_REL_L2_F16 {
                return Err(format!(
                    "FAIL {} {} F16: rel_l2={:.3e} > {:.1e}",
                    case.label, shape_str, m_f16.rel_l2, TOL_REL_L2_F16
                ));
            }
        }
        println!("{}", "-".repeat(112));
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    println!(
        "\nPASS: all matmul checks passed (rel_l2 <= {:.1e} for F32/W16A32, <= {:.1e} for F16)",
        TOL_REL_L2_F32, TOL_REL_L2_F16
    );
    Ok(())
}
