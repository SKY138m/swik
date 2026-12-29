//! GPU checks for the routed-expert kernels.
//!
//! Modes:
//!   quant     Q8_K quantization bits against `quant::quantize_q8k`
//!   experts   expert up/down bitwise against `quant::dot_row_q8k`
//!   router    router top-k and raw weights against reference captures
//!   layer     one MoE layer against CPU captures using the slot pool
//!   fusion    fused relu-square+Q8_K bytes against the separate kernels
//!   all       quant, fusion, experts and router
//!
//! The expert check compares GPU integer-rule dots against the CPU reference
//! on the same Q8_K bytes, so it isolates the expert kernel from the
//! quantization kernel.  The `quant` mode tests the quantizer separately.
//!
//! `experts`, `router` and `layer` require `--model PATH`; the capture modes
//! use `--captures DIR` (default `runs/nano_cpu/captures`).  `quant` needs no
//! model.  The check never writes files.

use std::fs;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use swik::gguf::{GgmlType, GgufFile};
use swik::gpu::{self, DeviceBuf, GpuStream};
use swik::nano::config::NanoConfig;
use swik::nano::cpu::{LayerCapture, NanoCpuModel};
use swik::nano::quant::{self, QK_K};
use swik::nano_gpu::NanoGpuModel;
use swik::nano_moe::{MoeTimings, NanoMoeModel};
use swik::warehouse::WarehouseConfig;

fn next_u32(state: &mut u64) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 32) as u32
}

fn make_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            let u = (next_u32(&mut state) % 2_000_000) as f32 / 1_000_000.0 - 1.0;
            u * scale
        })
        .collect()
}

fn cpu_q8k_bytes(x: &[f32]) -> Result<Vec<u8>, String> {
    let blocks = quant::quantize_q8k(x)?;
    let mut out = Vec::with_capacity(blocks.len() * gpu::NANO_MOE_Q8K_BLOCK_BYTES);
    for b in &blocks {
        out.extend_from_slice(&b.d.to_le_bytes());
        for &q in &b.qs {
            out.push(q as u8);
        }
    }
    Ok(out)
}

fn run_quant(stream: &GpuStream) -> Result<(), String> {
    let mut cases: Vec<(&str, Vec<f32>)> = Vec::new();
    let mut s = 0x1234_5678_9abc_def0u64;
    for n_blocks in [1usize, 3, 5, 16] {
        let n = n_blocks * QK_K;
        let mut v = make_vec(n, s, 2.5);
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        // Push the largest magnitude away from the first element.
        let big_at = n / 3 + 7;
        v[big_at] = -40.0;
        cases.push((Box::leak(format!("random_{n_blocks}").into_boxed_str()), v));

        let mut tie = make_vec(n, s, 0.5);
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        tie[17] = 7.25;
        tie[n / 2 + 1] = -7.25;
        cases.push((Box::leak(format!("tie_{n_blocks}").into_boxed_str()), tie));
    }
    // With max = 127.0 the reciprocal is exactly -1.0, so each v maps to
    // -v and values of the form v + 0.5 test round-to-nearest-even.
    let mut halfway = vec![0.0f32; QK_K];
    halfway[0] = 127.0;
    for i in 1..=32 {
        let v = i as f32 - 0.5;
        halfway[i] = if i % 2 == 0 { v } else { -v };
    }
    cases.push(("halfway", halfway));
    cases.push(("zeros", vec![0.0f32; QK_K]));
    cases.push(("tiny", vec![1.0e-30f32; QK_K * 2]));
    cases.push(("huge", vec![1.0e30f32; QK_K * 2]));

    let stride = gpu::NANO_MOE_Q8K_BLOCK_BYTES;
    let mut failures = 0usize;
    for (name, x) in &cases {
        let n_blocks = x.len() / QK_K;
        let x_dev = DeviceBuf::from_slice(x, Some(stream))?;
        let mut q8_dev = DeviceBuf::<u8>::alloc(n_blocks * stride)?;
        gpu::nano_moe_quantize_q8k_f32(&x_dev, &mut q8_dev, n_blocks, Some(stream))?;
        let got = q8_dev.to_vec(Some(stream))?;
        let want = cpu_q8k_bytes(x)?;
        let mut first = None;
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            if a != b {
                first = Some(i);
                break;
            }
        }
        match first {
            None => println!("[quant] {name:<12} OK ({} blocks)", n_blocks),
            Some(i) => {
                failures += 1;
                let block = i / stride;
                let within = i % stride;
                println!(
                    "[quant] {name:<12} MISMATCH first at block {block} byte {within}: gpu={:#04x} cpu={:#04x}",
                    got[i], want[i]
                );
                if within < 4 {
                    let g = f32::from_le_bytes([got[i], got[i + 1], got[i + 2], got[i + 3]]);
                    let c = f32::from_le_bytes([want[i], want[i + 1], want[i + 2], want[i + 3]]);
                    println!("        d gpu={g} ({:#010x}) cpu={c} ({:#010x})", g.to_bits(), c.to_bits());
                }
            }
        }
    }
    if failures == 0 {
        println!("[quant] PASS");
        Ok(())
    } else {
        Err(format!("[quant] FAIL: {failures} mismatching cases"))
    }
}

fn run_fusion(stream: &GpuStream) -> Result<(), String> {
    // relu-square outputs are non-negative, so a maximum-abs block with a
    // negative signed maximum cannot occur.  The all-nonpositive blocks test
    // the zero path; positive ties test the lower-index tie break.
    let mut cases: Vec<(&str, Vec<f32>)> = Vec::new();
    let n = 4 * 256;
    let mut mixed = make_vec(n, 0x0f17_5eed_1234_9876u64, 12.0);
    for i in 256..512 {
        mixed[i] = 0.0;
    }
    for i in 512..768 {
        mixed[i] = 0.0;
    }
    mixed[512 + 3] = 4.0;
    mixed[512 + 200] = 4.0;
    mixed[512 + 17] = 2.0;
    for i in 768..1024 {
        mixed[i] = -1.0 - (i - 768) as f32 * 0.01;
    }
    cases.push(("mixed_4blocks", mixed));
    let mut sat = vec![64.0f32; 2 * 256];
    sat[256 + 5] = 0.0;
    sat[256 + 100] = 100.0;
    sat[256 + 150] = 100.0;
    cases.push(("saturation_ties", sat));

    let mut total_bytes = 0usize;
    let mut total_mismatches = 0usize;
    for (name, host) in cases {
        if host.len() % 256 != 0 {
            return Err("fusion check input is not a multiple of 256".into());
        }
        let n_blocks = host.len() / 256;
        let x = DeviceBuf::from_slice(&host, Some(stream))?;
        let mut act = DeviceBuf::<f32>::alloc(host.len())?;
        gpu::nano_relu_sqr_f32(&x, &mut act, host.len(), Some(stream))?;
        let mut separate =
            DeviceBuf::<u8>::alloc(n_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
        gpu::nano_moe_quantize_q8k_f32(&act, &mut separate, n_blocks, Some(stream))?;
        let mut fused = DeviceBuf::<u8>::alloc(n_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
        gpu::nano_moe_relu_sqr_q8k_f32(&x, &mut fused, n_blocks, Some(stream))?;
        let a = separate.to_vec(Some(stream))?;
        let b = fused.to_vec(Some(stream))?;
        let mismatches = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x != y)
            .count();
        total_bytes += a.len();
        total_mismatches += mismatches;
        println!(
            "[fusion] {name}: blocks={n_blocks} bytes={} mismatches={mismatches}",
            a.len()
        );
    }
    println!(
        "[fusion] total bytes={total_bytes}, mismatches={total_mismatches}"
    );
    if total_mismatches != 0 {
        return Err(format!(
            "fused relu-square+Q8_K differs from separate kernels in {total_mismatches} bytes"
        ));
    }
    Ok(())
}

fn aligned_up(bytes: usize) -> usize {
    (bytes + 15) & !15
}

fn check_expert_layer(
    cfg: &NanoConfig,
    gguf: &GgufFile,
    layer: usize,
    experts: &[u32],
    seed: u64,
    stream: &GpuStream,
) -> Result<(usize, usize), String> {
    let d = cfg.moe_latent_size;
    let f = cfg.n_ff_exp[layer];
    let n_expert = cfg.n_expert;
    let up_name = format!("blk.{layer}.ffn_up_exps.weight");
    let down_name = format!("blk.{layer}.ffn_down_exps.weight");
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
    let up_bytes = gguf.tensor_bytes(up_info);
    let down_bytes = gguf.tensor_bytes(down_info);
    let up_per = up_info.byte_size() / n_expert;
    let down_per = down_info.byte_size() / n_expert;
    let down_off = aligned_up(up_per);
    let slot_len = down_off + down_per;
    let up_row_bytes = quant::row_bytes(up_dtype, d)?;
    let down_row_bytes = quant::row_bytes(down_dtype, f)?;
    if up_row_bytes * f != up_per || down_row_bytes * d != down_per {
        return Err(format!("layer {layer}: per-expert row byte mismatch"));
    }

    // Build per-choice host slots and the address table. Each selected expert
    // gets its own slot so a wrong table lookup is visible.
    let mut table_host = vec![0u64; n_expert];
    let mut slot_owners: Vec<DeviceBuf<u8>> = Vec::new();
    for &expert in experts {
        let e = expert as usize;
        let mut slot = vec![0u8; slot_len];
        let up_start = e * up_per;
        let down_start = e * down_per;
        slot[..up_per].copy_from_slice(&up_bytes[up_start..up_start + up_per]);
        slot[down_off..down_off + down_per]
            .copy_from_slice(&down_bytes[down_start..down_start + down_per]);
        let buf = DeviceBuf::from_slice(&slot, Some(stream))?;
        table_host[e] = buf.device_ptr() as u64;
        slot_owners.push(buf);
    }
    let table = DeviceBuf::from_slice(&table_host, Some(stream))?;
    let ids_host: Vec<u32> = experts.to_vec();
    let ids = DeviceBuf::from_slice(&ids_host, Some(stream))?;

    // Shared Q8_K inputs: up sees d elements, down sees f elements.
    let x_up = make_vec(d, seed ^ (layer as u64) << 8, 1.75);
    let x_down = make_vec(f, seed.wrapping_add(layer as u64) ^ 0x55aa, 0.9);
    let q_up_cpu = quant::quantize_q8k(&x_up)?;
    let q_down_cpu = quant::quantize_q8k(&x_down)?;
    let q_up_bytes = cpu_q8k_bytes(&x_up)?;
    let q_down_bytes = cpu_q8k_bytes(&x_down)?;
    let q_up_dev = DeviceBuf::from_slice(&q_up_bytes, Some(stream))?;
    let q_down_dev = DeviceBuf::from_slice(&q_down_bytes, Some(stream))?;

    let mut mismatches = 0usize;
    let mut total_rows = 0usize;

    for (role, dtype, q8_blocks, q8_dev, rows, n_blocks, block_bytes, down_offset, row_bytes, slot_src) in [
        ("up", up_dtype, &q_up_cpu, &q_up_dev, f, d / QK_K, up_dtype.type_size_bytes(), 0usize, up_row_bytes, &up_bytes),
        ("down", down_dtype, &q_down_cpu, &q_down_dev, d, f / QK_K, down_dtype.type_size_bytes(), down_off, down_row_bytes, &down_bytes),
    ] {
        let mut out = DeviceBuf::<f32>::alloc(experts.len() * rows)?;
        gpu::nano_moe_expert_dot_f32(
            q8_dev,
            &table,
            &ids,
            &mut out,
            experts.len(),
            rows,
            n_blocks,
            dtype.to_u32(),
            block_bytes,
            down_offset,
            0,
            n_expert,
            Some(stream),
        )?;
        let got = out.to_vec(Some(stream))?;
        // CPU reference from the same Q8_K bytes that the GPU used.
        let cpu: Result<Vec<Vec<f32>>, String> = experts
            .iter()
            .map(|&expert| {
                let e = expert as usize;
                let start = e * (if role == "up" { up_per } else { down_per });
                let slice = &slot_src[start..start + rows * row_bytes];
                (0..rows)
                    .into_par_iter()
                    .map(|r| {
                        quant::dot_row_q8k(dtype, &slice[r * row_bytes..(r + 1) * row_bytes], q8_blocks)
                    })
                    .collect::<Result<Vec<f32>, String>>()
            })
            .collect();
        let cpu = cpu?;
        for (ci, &expert) in experts.iter().enumerate() {
            total_rows += rows;
            for r in 0..rows {
                let g = got[ci * rows + r];
                let c = cpu[ci][r];
                if g.to_bits() != c.to_bits() {
                    mismatches += 1;
                    if mismatches <= 8 {
                        println!(
                            "[experts] layer {layer} {role} expert {expert} row {r}: gpu={g} ({:#010x}) cpu={c} ({:#010x})",
                            g.to_bits(),
                            c.to_bits()
                        );
                    }
                }
            }
        }
    }
    Ok((total_rows, mismatches))
}

fn run_experts(stream: &GpuStream, model_path: &str, capture_root: &str) -> Result<(), String> {
    let t0 = Instant::now();
    let cpu = NanoCpuModel::open(Path::new(model_path))?;
    let cfg = &cpu.cfg;
    let gguf = &cpu.gguf;
    let mut layers = Vec::new();
    let mut formats: Vec<String> = Vec::new();
    for il in 0..cfg.n_layer {
        if !cfg.is_moe(il) {
            continue;
        }
        let up = gguf.tensor_info(&format!("blk.{il}.ffn_up_exps.weight"))?.dtype;
        let down = gguf.tensor_info(&format!("blk.{il}.ffn_down_exps.weight"))?.dtype;
        for f in [up, down] {
            let name = format!("{:?}", f);
            if !formats.contains(&name) {
                formats.push(name);
            }
        }
        layers.push((il, up, down));
    }
    formats.sort();
    println!(
        "[experts] {} MoE layers, formats: {:?}",
        layers.len(),
        formats
    );

    // Use real reference selected experts for this capture, plus the last expert.
    let capture = Path::new(capture_root).join("capital_pos5");
    let mut mismatches = 0usize;
    let mut total_rows = 0usize;
    for (idx, &(il, up_dtype, down_dtype)) in layers.iter().enumerate() {
        let topk_path = capture.join(format!("ffn_moe_topk-{il}.bin"));
        let bytes = fs::read(&topk_path)
            .map_err(|e| format!("failed to read {}: {e}", topk_path.display()))?;
        let mut experts: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        experts.truncate(2);
        experts.push((cfg.n_expert - 1) as u32);
        let (rows, bad) = check_expert_layer(
            cfg,
            gguf,
            il,
            &experts,
            0x9e37_79b9_7f4a_7c15u64.wrapping_add(idx as u64),
            stream,
        )?;
        total_rows += rows;
        mismatches += bad;
        println!(
            "[experts] layer {il:>2} up={up_dtype:?} down={down_dtype:?} experts={experts:?} rows={rows} mismatches={bad}"
        );
    }
    if mismatches == 0 {
        println!(
            "[experts] PASS: {total_rows} f32 outputs bitwise equal to CPU in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    } else {
        Err(format!(
            "[experts] FAIL: {mismatches}/{total_rows} f32 outputs differ"
        ))
    }
}

fn load_f32_file(path: &Path, expected: usize) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if bytes.len() != expected * 4 {
        return Err(format!(
            "{}: expected {} bytes, got {}",
            path.display(),
            expected * 4,
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn load_u32_file(path: &Path, expected: usize) -> Result<Vec<u32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if bytes.len() != expected * 4 {
        return Err(format!(
            "{}: expected {} bytes, got {}",
            path.display(),
            expected * 4,
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn cpu_router_topk(
    logits: &[f32],
    bias: &[f32],
    used: usize,
    bias_on_logits: bool,
) -> (Vec<u32>, Vec<f32>) {
    let probs: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
    let sel: Vec<f32> = (0..logits.len())
        .map(|i| {
            if bias_on_logits {
                logits[i] + bias[i]
            } else {
                probs[i] + bias[i]
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        sel[b]
            .partial_cmp(&sel[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    (
        order[..used].iter().map(|&i| i as u32).collect(),
        order[..used].iter().map(|&i| probs[i]).collect(),
    )
}

fn run_router(stream: &GpuStream, model_path: &str, capture_root: &str) -> Result<(), String> {
    let t0 = Instant::now();
    let cpu = NanoCpuModel::open(Path::new(model_path))?;
    let cfg = &cpu.cfg;
    let gguf = &cpu.gguf;
    let n_embd = cfg.n_embd;
    let n_expert = cfg.n_expert;
    let used = cfg.n_expert_used;

    // Synthetic tie tests: zero gate gives every logit 0 and prob 0.5.
    let mut tie_failures = 0usize;
    for (case, bias_host) in [
        ("all_equal", vec![0.0f32; n_expert]),
        (
            "scattered_ties",
            {
                let mut b = vec![-1.0f32; n_expert];
                b[300] = 5.0;
                b[100] = 5.0;
                b[400] = 5.0;
                b
            },
        ),
    ] {
        let gate = DeviceBuf::from_slice(&vec![0.0f32; n_embd * n_expert], Some(stream))?;
        let bias = DeviceBuf::from_slice(&bias_host, Some(stream))?;
        let x = DeviceBuf::from_slice(&vec![0.0f32; n_embd], Some(stream))?;
        let mut topk_probs = DeviceBuf::<f32>::alloc(used)?;
        let mut topk_ids = DeviceBuf::<u32>::alloc(used)?;
        let mut logits = DeviceBuf::<f32>::alloc(n_expert)?;
        let mut probs = DeviceBuf::<f32>::alloc(n_expert)?;
        gpu::nano_moe_router_f32(
            &x,
            &gate,
            &bias,
            &mut topk_probs,
            &mut topk_ids,
            Some(&mut logits),
            Some(&mut probs),
            n_embd,
            n_expert,
            used,
            cfg.router_bias_on_logits,
            Some(stream),
        )?;
        let got_ids = topk_ids.to_vec(Some(stream))?;
        let logits_v = logits.to_vec(Some(stream))?;
        let probs_v = probs.to_vec(Some(stream))?;
        let bias_v = bias_host;
        let (want_ids, want_probs) = cpu_router_topk(&logits_v, &bias_v, used, cfg.router_bias_on_logits);
        let got_probs = topk_probs.to_vec(Some(stream))?;
        let mut split_topk_probs = DeviceBuf::<f32>::alloc(used)?;
        let mut split_topk_ids = DeviceBuf::<u32>::alloc(used)?;
        let mut split_logits = DeviceBuf::<f32>::alloc(n_expert)?;
        let mut split_probs = DeviceBuf::<f32>::alloc(n_expert)?;
        gpu::nano_moe_router_split_f32(
            &x,
            &gate,
            &bias,
            &mut split_logits,
            &mut split_probs,
            &mut split_topk_probs,
            &mut split_topk_ids,
            n_embd,
            n_expert,
            used,
            cfg.router_bias_on_logits,
            Some(stream),
        )?;
        let split_ids_v = split_topk_ids.to_vec(Some(stream))?;
        let split_probs_v = split_probs.to_vec(Some(stream))?;
        let split_logits_v = split_logits.to_vec(Some(stream))?;
        let split_ok = got_ids == split_ids_v
            && logits_v.iter().zip(&split_logits_v).all(|(a, b)| a.to_bits() == b.to_bits())
            && probs_v.iter().zip(&split_probs_v).all(|(a, b)| a.to_bits() == b.to_bits());
        let ids_ok = got_ids == want_ids;
        let probs_ok = got_probs
            .iter()
            .zip(&want_probs)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        if !ids_ok || !probs_ok || !split_ok {
            tie_failures += 1;
            println!("[router] tie {case}: FAIL ids_ok={ids_ok} probs_ok={probs_ok} split_ok={split_ok} got={got_ids:?} want={want_ids:?}");
        } else {
            println!("[router] tie {case}: OK topk={got_ids:?}");
        }
    }

    let prompts = [
        "capital_pos2",
        "capital_pos3",
        "capital_pos4",
        "capital_pos5",
        "water_pos2",
        "water_pos3",
        "water_pos4",
        "water_pos5",
    ];
    let mut cases = 0usize;
    let mut id_mismatch_cases = 0usize;
    let mut weight_bit_mismatch_cases = 0usize;
    let mut split_bit_mismatch_cases = 0usize;
    let mut id_mismatch_rows = 0usize;
    let mut max_weight_diff = 0.0f64;
    let mut max_weight_rel = 0.0f64;
    for il in 0..cfg.n_layer {
        if !cfg.is_moe(il) {
            continue;
        }
        let gate_info = gguf.tensor_info(&format!("blk.{il}.ffn_gate_inp.weight"))?;
        let bias_info = gguf.tensor_info(&format!("blk.{il}.exp_probs_b.bias"))?;
        if gate_info.dims != vec![n_embd, n_expert] || gate_info.dtype != GgmlType::F32 {
            return Err(format!("layer {il}: gate dims/type {:?} {:?}", gate_info.dims, gate_info.dtype));
        }
        if bias_info.dims != vec![n_expert] || bias_info.dtype != GgmlType::F32 {
            return Err(format!("layer {il}: bias dims/type {:?} {:?}", bias_info.dims, bias_info.dtype));
        }
        let gate_bytes = gguf.tensor_bytes(gate_info);
        let gate_host: Vec<f32> = gate_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let bias_bytes = gguf.tensor_bytes(bias_info);
        let bias_host: Vec<f32> = bias_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let gate = DeviceBuf::from_slice(&gate_host, Some(stream))?;
        let bias = DeviceBuf::from_slice(&bias_host, Some(stream))?;
        for dir in prompts {
            let base = Path::new(capture_root).join(dir);
            let x = load_f32_file(&base.join(format!("moe_shortcut-{il}.bin")), n_embd)?;
            let want_topk = load_u32_file(&base.join(format!("ffn_moe_topk-{il}.bin")), used)?;
            let want_weights =
                load_f32_file(&base.join(format!("ffn_moe_weights-{il}.bin")), used)?;
            let x_dev = DeviceBuf::from_slice(&x, Some(stream))?;
            let mut topk_probs = DeviceBuf::<f32>::alloc(used)?;
            let mut topk_ids = DeviceBuf::<u32>::alloc(used)?;
            let mut logits = DeviceBuf::<f32>::alloc(n_expert)?;
            let mut probs = DeviceBuf::<f32>::alloc(n_expert)?;
            gpu::nano_moe_router_f32(
                &x_dev,
                &gate,
                &bias,
                &mut topk_probs,
                &mut topk_ids,
                Some(&mut logits),
                Some(&mut probs),
                n_embd,
                n_expert,
                used,
                cfg.router_bias_on_logits,
                Some(stream),
            )?;
            let got_ids = topk_ids.to_vec(Some(stream))?;
            let got_weights = topk_probs.to_vec(Some(stream))?;
            let got_logits = logits.to_vec(Some(stream))?;
            let got_probs = probs.to_vec(Some(stream))?;
            let mut split_topk_probs = DeviceBuf::<f32>::alloc(used)?;
            let mut split_topk_ids = DeviceBuf::<u32>::alloc(used)?;
            let mut split_logits = DeviceBuf::<f32>::alloc(n_expert)?;
            let mut split_probs = DeviceBuf::<f32>::alloc(n_expert)?;
            gpu::nano_moe_router_split_f32(
                &x_dev,
                &gate,
                &bias,
                &mut split_logits,
                &mut split_probs,
                &mut split_topk_probs,
                &mut split_topk_ids,
                n_embd,
                n_expert,
                used,
                cfg.router_bias_on_logits,
                Some(stream),
            )?;
            let split_ids = split_topk_ids.to_vec(Some(stream))?;
            let split_weights = split_topk_probs.to_vec(Some(stream))?;
            let split_logits_v = split_logits.to_vec(Some(stream))?;
            let split_probs_v = split_probs.to_vec(Some(stream))?;
            let split_ok = got_ids == split_ids
                && got_weights.iter().zip(&split_weights).all(|(a, b)| a.to_bits() == b.to_bits())
                && got_logits.iter().zip(&split_logits_v).all(|(a, b)| a.to_bits() == b.to_bits())
                && got_probs.iter().zip(&split_probs_v).all(|(a, b)| a.to_bits() == b.to_bits());
            if !split_ok {
                split_bit_mismatch_cases += 1;
            }
            cases += 1;
            if got_ids != want_topk {
                id_mismatch_cases += 1;
                id_mismatch_rows += got_ids
                    .iter()
                    .zip(&want_topk)
                    .filter(|(a, b)| a != b)
                    .count();
                if id_mismatch_cases <= 10 {
                    println!(
                        "[router] {dir} layer {il}: topk gpu={got_ids:?} capture={want_topk:?}"
                    );
                }
            }
            let mut row_bad = false;
            for (g, w) in got_weights.iter().zip(&want_weights) {
                let diff = (g - w).abs() as f64;
                let rel = diff / (w.abs() as f64).max(1e-12);
                if g.to_bits() != w.to_bits() {
                    row_bad = true;
                }
                if diff.is_finite() && diff > max_weight_diff {
                    max_weight_diff = diff;
                }
                if rel.is_finite() && rel > max_weight_rel {
                    max_weight_rel = rel;
                }
            }
            if row_bad {
                weight_bit_mismatch_cases += 1;
            }
        }
    }
    println!(
        "[router] {cases} (prompt,layer) cases: topk mismatches {id_mismatch_cases} cases / {id_mismatch_rows} rows; weight bitwise mismatches {weight_bit_mismatch_cases} cases; split-router bit mismatches {split_bit_mismatch_cases} cases; max |dw|={max_weight_diff:.3e} rel={max_weight_rel:.3e} ({:.2}s)",
        t0.elapsed().as_secs_f64()
    );
    if tie_failures > 0 || id_mismatch_cases > 0 || split_bit_mismatch_cases > 0 {
        return Err(format!(
            "[router] FAIL: tie_failures={tie_failures}, topk_mismatch_cases={id_mismatch_cases}, split_bit_mismatch_cases={split_bit_mismatch_cases}"
        ));
    }
    println!("[router] PASS (top-k ids and order match all captures)");
    Ok(())
}

fn run_layer(stream: &GpuStream, model_path: &str, capture_root: &str) -> Result<(), String> {
    let t0 = Instant::now();
    let cpu = NanoCpuModel::open(Path::new(model_path))?;
    let cfg = cpu.cfg.clone();
    let n_embd = cfg.n_embd;
    let gpu = NanoGpuModel::from_cpu(&cpu, stream)?;
    let mut moe = NanoMoeModel::from_cpu(&cpu, 1000, WarehouseConfig::vram_only(), stream)?;
    let plan = moe.slot_plan();
    println!(
        "[layer] {} MoE layers, slots per layer: {:?}, total slot bytes {:.3} GiB, setup {:.2}s",
        plan.len(),
        plan.iter().map(|(_, cap, _)| *cap).collect::<Vec<_>>(),
        moe.slot_bytes_total() as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    let mut total_out = 0usize;
    let mut all_exact = 0usize;
    let mut worst_rel = 0.0f64;
    let mut worst_layer = 0usize;
    let mut cpu_capture_bad = 0usize;
    for dir in ["capital_pos2", "water_pos5"] {
        let base = Path::new(capture_root).join(dir);
        for il in 0..cfg.n_layer {
            if !cfg.is_moe(il) {
                continue;
            }
            let x = load_f32_file(&base.join(format!("ffn_norm_out-{il}.bin")), n_embd)?;
            let routed = load_f32_file(&base.join(format!("moe_shortcut-{il}.bin")), n_embd)?;
            let expected = load_f32_file(&base.join(format!("ffn_update-{il}.bin")), n_embd)?;
            let mut cap = LayerCapture::default();
            let cpu_out = cpu.moe_layer(il, &x, &routed, Some(&mut cap), None)?;
            if cpu_out
                .iter()
                .zip(&expected)
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                cpu_capture_bad += 1;
            }
            let x_dev = DeviceBuf::from_slice(&x, Some(stream))?;
            let routed_dev = DeviceBuf::from_slice(&routed, Some(stream))?;
            let mut mt = MoeTimings::default();
            let got = moe.moe_layer(
                &gpu,
                il,
                &x_dev,
                &routed_dev,
                stream,
                Some(&mut mt),
            )?;
            let got_v = got.to_vec(Some(stream))?;
            total_out += got_v.len();
            let mut exact = 0usize;
            let mut diff2 = 0.0f64;
            let mut norm2 = 0.0f64;
            let mut max_abs = 0.0f64;
            for (g, c) in got_v.iter().zip(&cpu_out) {
                if g.to_bits() == c.to_bits() {
                    exact += 1;
                }
                let d = (*g as f64) - (*c as f64);
                diff2 += d * d;
                norm2 += (*c as f64) * (*c as f64);
                if d.abs() > max_abs {
                    max_abs = d.abs();
                }
            }
            all_exact += exact;
            let rel = (diff2 / norm2.max(1e-300)).sqrt();
            if rel > worst_rel {
                worst_rel = rel;
                worst_layer = il;
            }
            println!(
                "[layer] {dir} layer {il:>2}: exact {exact}/{}, max|d|={max_abs:.3e}, relL2={rel:.3e}, topk={:?}",
                got_v.len(),
                cap.topk.as_deref().unwrap_or(&[])
            );
        }
    }
    println!(
        "[layer] total exact {all_exact}/{total_out}, worst relL2 {worst_rel:.3e} at layer {worst_layer}, CPU-vs-capture mismatching layers {cpu_capture_bad} ({:.2}s)",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn option(args: &[String], name: &str) -> Result<Option<String>, String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args
                .get(i + 1)
                .cloned()
                .map(Some)
                .ok_or_else(|| format!("missing value after {name}"));
        }
        i += 1;
    }
    Ok(None)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("all");
    let model = option(&args, "--model")?;
    let captures = option(&args, "--captures")?.unwrap_or_else(|| "runs/nano_cpu/captures".into());
    let stream = GpuStream::new()?;
    let need_model = || {
        model
            .as_deref()
            .ok_or_else(|| "this mode requires --model PATH".to_string())
    };
    match mode {
        "quant" => run_quant(&stream),
        "experts" => run_experts(&stream, need_model()?, &captures),
        "router" => run_router(&stream, need_model()?, &captures),
        "layer" => run_layer(&stream, need_model()?, &captures),
        "fusion" => run_fusion(&stream),
        "all" => {
            run_quant(&stream)?;
            run_fusion(&stream)?;
            run_experts(&stream, need_model()?, &captures)?;
            run_router(&stream, need_model()?, &captures)
        }
        "help" | "-h" | "--help" | "" => {
            println!(
                "usage: nano_moe_check [quant|fusion|experts|router|layer|all] --model PATH [--captures DIR]"
            );
            Ok(())
        }
        other => Err(format!(
            "unknown mode `{other}` (use quant|fusion|experts|router|layer|all)"
        )),
    }
}
