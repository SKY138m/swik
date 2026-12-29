//! One-off stage comparison for a shared expert: CPU Q8_K path, GPU Q8_1 path,
//! and an unquantized F32 reference.
//!
//! Usage:
//!   nano_diag <Nano.gguf> <position>:<capture-dir> <MoE-layer>
//!   nano_diag <Nano.gguf> <position>:<capture-dir> out <cpu-logits.swiklog>
//!   nano_diag <Nano.gguf> <position>:<capture-dir> gdp <GDP-layer>

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use swik::gpu::{self, DeviceBuf, GpuStream};
use swik::glimmer_gpu::GpuQuantMatrix;
use swik::nano::cpu::NanoCpuModel;
use swik::nano::quant;
use swik::nano_gpu::NanoGpuModel;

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
            .ok_or_else(|| format!("capture lacks {name}"))?;
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    if den > 0.0 { (num / den).sqrt() } else { 0.0 }
}

fn report(name: &str, test: &[f32], reference: &[f32]) {
    println!("{name:<44} | rel_l2={:.6e}", rel_l2(test, reference));
}

// Mirrors the private relu_sqr in src/nano/cpu.rs; keep the two definitions in
// sync if the activation formula changes.
fn relu_sqr(x: f32) -> f32 {
    let y = 16.0 * (x / 16.0).tanh();
    let r = if y > 0.0 { y } else { 0.0 };
    r * r
}

fn f32_matvec(
    gguf: &swik::gguf::GgufFile,
    name: &str,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let info = gguf.tensor_info(name)?;
    if info.dims.len() != 2 || info.dims[0] != x.len() {
        return Err(format!("{name}: unexpected dims {:?}", info.dims));
    }
    let cols = info.dims[0];
    let rows = info.dims[1];
    let row_bytes = quant::row_bytes(info.dtype, cols)?;
    let bytes = gguf.tensor_bytes(info);
    let values: Vec<f32> = (0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |buf, r| {
                quant::dequantize_row(
                    info.dtype,
                    &bytes[r * row_bytes..(r + 1) * row_bytes],
                    buf,
                )
                .expect("dequantize row");
                let mut sum = 0.0f32;
                for (&w, &v) in buf.iter().zip(x.iter()) {
                    sum += w * v;
                }
                sum
            },
        )
        .collect();
    Ok(values)
}

fn q8k_matvec(
    gguf: &swik::gguf::GgufFile,
    name: &str,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let info = gguf.tensor_info(name)?;
    if info.dims.len() != 2 || info.dims[0] != x.len() {
        return Err(format!("{name}: unexpected dims {:?}", info.dims));
    }
    let cols = info.dims[0];
    let rows = info.dims[1];
    let row_bytes = quant::row_bytes(info.dtype, cols)?;
    let bytes = gguf.tensor_bytes(info);
    let q = quant::quantize_q8k(x)?;
    (0..rows)
        .into_par_iter()
        .map(|r| {
            quant::dot_row_q8k(
                info.dtype,
                &bytes[r * row_bytes..(r + 1) * row_bytes],
                &q,
            )
        })
        .collect()
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn read_swiklog_row(path: &Path, pos: usize, n_vocab: usize) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 20 || &bytes[..8] != b"SWIKLOG1" {
        return Err(format!("{}: bad SWIKLOG1 header", path.display()));
    }
    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let version = u32_at(8);
    if version != 1 {
        return Err(format!("{}: unsupported SWIKLOG1 version {version}", path.display()));
    }
    let n_tokens = u32_at(12) as usize;
    let file_vocab = u32_at(16) as usize;
    if file_vocab != n_vocab || pos >= n_tokens {
        return Err(format!(
            "{}: n_vocab={file_vocab} (want {n_vocab}), pos={pos}, n_tokens={n_tokens}",
            path.display()
        ));
    }
    let off = 20 + 4 * n_tokens + 4 * pos * n_vocab;
    if off + 4 * n_vocab > bytes.len() {
        return Err(format!("{}: logits row is outside the file", path.display()));
    }
    Ok(bytes[off..off + 4 * n_vocab]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model_path = PathBuf::from(args.next().ok_or("missing model path")?);
    let spec = args.next().ok_or("missing <pos>:<capture-dir>")?;
    let (pos, dir) = spec.split_once(':').ok_or("bad position:dir")?;
    let pos: usize = pos.parse().map_err(|_| "bad position")?;
    let dir = PathBuf::from(dir);
    let mode = args.next().ok_or("missing layer or 'out'")?;

    let _dev = swik::gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    let cpu = NanoCpuModel::open(&model_path)?;
    let cap = Capture::open(&dir)?;
    let n_embd = cpu.cfg.n_embd;

    if mode == "gdp" {
        let layer: usize = args.next().ok_or("missing GDP layer")?.parse().map_err(|_| "bad layer")?;
        if !cpu.cfg.is_gdp(layer) {
            return Err(format!("layer {layer} is not GDP"));
        }
        let weight = format!("blk.{layer}.attn_output.weight");
        let gated = cap.f32(&format!("gdp_gated_norm-{layer}"))?;
        let cpu_update = cap.f32(&format!("attn_update-{layer}"))?;
        let f32_out = f32_matvec(&cpu.gguf, &weight, &gated)?;
        let cpu_out = q8k_matvec(&cpu.gguf, &weight, &gated)?;
        let matrix = GpuQuantMatrix::upload(&cpu.gguf, &weight, &stream)?;
        let gated_d = DeviceBuf::from_slice(&gated, Some(&stream))?;
        let k = gated.len();
        let mut q8 = DeviceBuf::<u8>::alloc((k / 32) * 40)?;
        gpu::quantize_q8_1_f32(&gated_d, &mut q8, k, Some(&stream))?;
        let mut gpu_out_d = DeviceBuf::<f32>::alloc(n_embd)?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &q8,
            &matrix.data,
            &mut gpu_out_d,
            matrix.exec_type,
            1,
            n_embd,
            k,
            Some(&stream),
        )?;
        let gpu_out = gpu_out_d.to_vec(Some(&stream))?;
        println!("layer={layer} position={pos} attn_output k={k} n_embd={n_embd}");
        report("attn_output: CPU Q8_K vs F32", &cpu_out, &f32_out);
        report("attn_output: GPU Q8_1 (same input) vs F32", &gpu_out, &f32_out);
        report("attn_output: CPU vs GPU (same input)", &cpu_out, &gpu_out);
        report("attn_output: CPU captured vs recomputed", &cpu_update, &cpu_out);
        return Ok(());
    }

    let model = NanoGpuModel::from_cpu(&cpu, &stream)?;

    if mode == "out" {
        let logits_path = PathBuf::from(args.next().ok_or("missing CPU logits path")?);
        let n_vocab = cpu.cfg.n_vocab;
        let result_norm = cap.f32("result_norm")?;
        let cpu_logits = read_swiklog_row(&logits_path, pos, n_vocab)?;
        let norm_d = DeviceBuf::from_slice(&result_norm, Some(&stream))?;
        let mut q8 = DeviceBuf::<u8>::alloc((n_embd / 32) * 40)?;
        gpu::quantize_q8_1_f32(&norm_d, &mut q8, n_embd, Some(&stream))?;
        let mut logits_d = DeviceBuf::<f32>::alloc(n_vocab)?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &q8,
            &model.output.data,
            &mut logits_d,
            model.output.exec_type,
            1,
            n_vocab,
            n_embd,
            Some(&stream),
        )?;
        let gpu_logits = logits_d.to_vec(Some(&stream))?;
        let f32_logits = f32_matvec(&cpu.gguf, "output.weight", &result_norm)?;
        println!("output layer position={pos} n_vocab={n_vocab}");
        report("logits: CPU Q8_K vs F32", &cpu_logits, &f32_logits);
        report("logits: GPU Q8_1 vs F32", &gpu_logits, &f32_logits);
        report("logits: CPU vs GPU", &cpu_logits, &gpu_logits);
        println!(
            "top1 CPU==F32: {} | GPU==F32: {} | CPU==GPU: {}",
            argmax(&cpu_logits) == argmax(&f32_logits),
            argmax(&gpu_logits) == argmax(&f32_logits),
            argmax(&cpu_logits) == argmax(&gpu_logits)
        );
        return Ok(());
    }

    let layer: usize = mode.parse().map_err(|_| "bad layer")?;
    let n_ff = cpu.cfg.n_ff_exp[layer];
    let moe = model.layers[layer]
        .moe
        .as_ref()
        .ok_or("layer is not MoE")?;
    let x = cap.f32(&format!("ffn_norm_out-{layer}"))?;
    let cpu_up = cap.f32(&format!("shared_up-{layer}"))?;
    let cpu_act = cap.f32(&format!("shared_act-{layer}"))?;
    let cpu_down = cap.f32(&format!("shared_down-{layer}"))?;
    println!("layer={layer} position={pos} n_embd={n_embd} n_ff={n_ff}");

    // F32 reference.
    let f32_up = f32_matvec(
        &cpu.gguf,
        &format!("blk.{layer}.ffn_up_shexp.weight"),
        &x,
    )?;
    let f32_act: Vec<f32> = f32_up.iter().map(|&v| relu_sqr(v)).collect();
    let f32_down = f32_matvec(
        &cpu.gguf,
        &format!("blk.{layer}.ffn_down_shexp.weight"),
        &f32_act,
    )?;

    // GPU Q8_1 stages from the CPU-captured input.
    let xd = DeviceBuf::from_slice(&x, Some(&stream))?;
    let mut q8_x = DeviceBuf::<u8>::alloc((n_embd / 32) * 40)?;
    gpu::quantize_q8_1_f32(&xd, &mut q8_x, n_embd, Some(&stream))?;
    let mut up_d = DeviceBuf::<f32>::alloc(n_ff)?;
    gpu::matmul_quant_q8_1_batch_consistent_f32(
        &q8_x,
        &moe.up_shared.data,
        &mut up_d,
        moe.up_shared.exec_type,
        1,
        n_ff,
        n_embd,
        Some(&stream),
    )?;
    let gpu_up = up_d.to_vec(Some(&stream))?;
    let mut act_d = DeviceBuf::<f32>::alloc(n_ff)?;
    gpu::nano_relu_sqr_f32(&up_d, &mut act_d, n_ff, Some(&stream))?;
    let gpu_act = act_d.to_vec(Some(&stream))?;
    let mut q8_act = DeviceBuf::<u8>::alloc((n_ff / 32) * 40)?;
    gpu::quantize_q8_1_f32(&act_d, &mut q8_act, n_ff, Some(&stream))?;
    let mut down_d = DeviceBuf::<f32>::alloc(n_embd)?;
    gpu::matmul_quant_q8_1_batch_consistent_f32(
        &q8_act,
        &moe.down_shared.data,
        &mut down_d,
        moe.down_shared.exec_type,
        1,
        n_embd,
        n_ff,
        Some(&stream),
    )?;
    let gpu_down = down_d.to_vec(Some(&stream))?;

    // Isolate the down projection with the same F32 activation.
    let f32_act_d = DeviceBuf::from_slice(&f32_act, Some(&stream))?;
    let mut q8_f32_act = DeviceBuf::<u8>::alloc((n_ff / 32) * 40)?;
    gpu::quantize_q8_1_f32(
        &f32_act_d,
        &mut q8_f32_act,
        n_ff,
        Some(&stream),
    )?;
    let mut down_from_f32_d = DeviceBuf::<f32>::alloc(n_embd)?;
    gpu::matmul_quant_q8_1_batch_consistent_f32(
        &q8_f32_act,
        &moe.down_shared.data,
        &mut down_from_f32_d,
        moe.down_shared.exec_type,
        1,
        n_embd,
        n_ff,
        Some(&stream),
    )?;
    let gpu_down_from_f32 = down_from_f32_d.to_vec(Some(&stream))?;
    let cpu_down_from_f32 = q8k_matvec(
        &cpu.gguf,
        &format!("blk.{layer}.ffn_down_shexp.weight"),
        &f32_act,
    )?;

    println!("\nCPU vs F32 / GPU vs F32:");
    report("up: CPU vs F32", &cpu_up, &f32_up);
    report("up: GPU vs F32", &gpu_up, &f32_up);
    report("up: CPU vs GPU", &cpu_up, &gpu_up);
    report("act: CPU vs F32", &cpu_act, &f32_act);
    report("act: GPU vs F32", &gpu_act, &f32_act);
    report("act: CPU vs GPU", &cpu_act, &gpu_act);
    report("down(full): CPU vs F32", &cpu_down, &f32_down);
    report("down(full): GPU vs F32", &gpu_down, &f32_down);
    report("down(full): CPU vs GPU", &cpu_down, &gpu_down);
    report(
        "down(same F32 act): CPU Q8_K vs F32",
        &cpu_down_from_f32,
        &f32_down,
    );
    report(
        "down(same F32 act): GPU Q8_1 vs F32",
        &gpu_down_from_f32,
        &f32_down,
    );
    report(
        "down(same F32 act): CPU vs GPU",
        &cpu_down_from_f32,
        &gpu_down_from_f32,
    );
    Ok(())
}
