//! Per-kernel HIP vs CPU golden-oracle verification suite.
//!
//! Runs each non-matmul GPU kernel on real activations captured from `Lfm3Model`
//! and asserts `rel_l2 <= 1e-6`.

use std::path::PathBuf;

use swik::gguf::GgufFile;
use swik::gpu::{self, DeviceBuf, GpuStream};
use swik::inspect::Inspector;
use swik::model::{LayerOp, Lfm3Model, Lfm3State};
use swik::ops;
use swik::tokenizer::Tokenizer;

const TOL_REL_L2: f64 = 1e-6;

fn rel_l2(gpu: &[f32], cpu: &[f32]) -> (f64, f64) {
    assert_eq!(gpu.len(), cpu.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&g, &c) in gpu.iter().zip(cpu.iter()) {
        let d = (g as f64 - c as f64).abs();
        if d > max_abs {
            max_abs = d;
        }
        num += d * d;
        den += (c as f64) * (c as f64);
    }
    let rl2 = if den > 0.0 { (num / den).sqrt() } else { 0.0 };
    (rl2, max_abs)
}

fn check_case(name: &str, gpu: &[f32], cpu: &[f32]) -> Result<(), String> {
    let (rl2, ma) = rel_l2(gpu, cpu);
    println!("  {name:<36} | rel_l2={rl2:.3e} | max_abs={ma:.3e}");
    if rl2 > TOL_REL_L2 {
        return Err(format!("FAIL {name}: rel_l2={rl2:.3e} > {TOL_REL_L2:.1e}"));
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let model_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .or_else(|| std::env::var("SWIK_MODEL").ok().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("LFM3-1.7B-F16.gguf"));

    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    println!("[GPU] {} ({}, wave={})", dev.name, dev.arch, dev.warp_size);

    let gguf = GgufFile::open(&model_path)?;
    let model = Lfm3Model::load(&gguf)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let prompt_tokens = tok.encode(
        "Explain how a transformer inference engine works step by step.",
        None,
    );
    let m = prompt_tokens.len();

    // Capture real hidden vectors across the 11 prompt tokens.
    let mut state = Lfm3State::new(&model.cfg, m + 2);
    let mut insp = Inspector::disabled();
    let mut embeds = Vec::with_capacity(m * model.cfg.n_embd);
    let mut l02_q_raw = Vec::with_capacity(m * model.cfg.n_head * model.cfg.head_dim);

    for (pos, &tid) in prompt_tokens.iter().enumerate() {
        let mut e = vec![0.0f32; model.cfg.n_embd];
        model.tok_embd.decode_row(tid, &mut e);
        embeds.extend_from_slice(&e);
        let _ = model.forward_token(tid, pos, &mut state, &mut insp);
        // After forward_token, compute raw Q from layer 2's attn_q on final state.x as a realistic [16, 128] input.
        if let LayerOp::Attention { q_proj, .. } = &model.layers[2].op {
            let mut q = vec![0.0f32; model.cfg.n_head * model.cfg.head_dim];
            ops::matvec(q_proj, &state.x, &mut q);
            l02_q_raw.extend_from_slice(&q);
        }
    }

    // === 1. RMSNorm (full hidden dim=2048, M=1 and M=11, plus per-head in-place dim=128) ===
    println!("\n[TEST] rms_norm_f32");
    let eps = model.cfg.rms_eps;
    let d_w0 = DeviceBuf::from_slice(&model.layers[0].attn_norm, Some(&stream))?;
    for &rows in &[1usize, m] {
        let x_in = &embeds[..rows * model.cfg.n_embd];
        let mut y_cpu = vec![0.0f32; rows * model.cfg.n_embd];
        for r in 0..rows {
            let s = r * model.cfg.n_embd;
            ops::rms_norm(
                &x_in[s..s + model.cfg.n_embd],
                &model.layers[0].attn_norm,
                eps,
                &mut y_cpu[s..s + model.cfg.n_embd],
            );
        }
        let d_x = DeviceBuf::from_slice(x_in, Some(&stream))?;
        let mut d_y = DeviceBuf::<f32>::alloc(y_cpu.len())?;
        gpu::rms_norm_f32(&d_x, &d_w0, &mut d_y, rows, model.cfg.n_embd, eps, Some(&stream))?;
        let y_gpu = d_y.to_vec(Some(&stream))?;
        check_case(&format!("rms_norm [rows={rows}, dim=2048]"), &y_gpu, &y_cpu)?;
    }

    if let LayerOp::Attention { q_norm, .. } = &model.layers[2].op {
        let n_rows = m * model.cfg.n_head;
        let head_dim = model.cfg.head_dim;
        let mut y_cpu = vec![0.0f32; n_rows * head_dim];
        for r in 0..n_rows {
            let s = r * head_dim;
            ops::rms_norm(&l02_q_raw[s..s + head_dim], q_norm, eps, &mut y_cpu[s..s + head_dim]);
        }
        let mut d_q = DeviceBuf::from_slice(&l02_q_raw, Some(&stream))?;
        let d_qn = DeviceBuf::from_slice(q_norm, Some(&stream))?;
        gpu::rms_norm_f32_inplace(&mut d_q, &d_qn, n_rows, head_dim, eps, Some(&stream))?;
        let y_gpu = d_q.to_vec(Some(&stream))?;
        check_case(
            &format!("rms_norm_inplace [rows={n_rows}, dim=128]"),
            &y_gpu,
            &y_cpu,
        )?;
    }

    // === 2. NeoX RoPE (Full Attn with partial rope_freqs + SWA Attn without freq_factors) ===
    println!("\n[TEST] rope_neox_f32");
    let head_dim = model.cfg.head_dim;
    let n_head = model.cfg.n_head;
    let n_rot = model.cfg.n_rot;
    let d_rf = match &model.rope_freqs {
        Some(rf) => Some(DeviceBuf::from_slice(rf, Some(&stream))?),
        None => None,
    };

    for &(label, pos_start, freq_base, use_rf) in &[
        ("Full RoPE (pos=0..11, 1M+rf)", 0usize, model.cfg.rope_freq_base, true),
        ("Full RoPE (pos=377, 1M+rf)", 377usize, model.cfg.rope_freq_base, true),
        ("SWA RoPE  (pos=0..11, 10k)", 0usize, model.cfg.rope_freq_base_swa, false),
        ("SWA RoPE  (pos=377, 10k)", 377usize, model.cfg.rope_freq_base_swa, false),
    ] {
        let tok_count = if pos_start == 0 { m } else { 1 };
        let n_elems = tok_count * n_head * head_dim;
        let mut cpu_q = l02_q_raw[..n_elems].to_vec();
        let rf_slice = if use_rf { model.rope_freqs.as_deref() } else { None };
        for t in 0..tok_count {
            let s = t * n_head * head_dim;
            ops::rope_neox(
                &mut cpu_q[s..s + n_head * head_dim],
                n_head,
                head_dim,
                n_rot,
                pos_start + t,
                freq_base,
                rf_slice,
            );
        }
        let mut d_q = DeviceBuf::from_slice(&l02_q_raw[..n_elems], Some(&stream))?;
        gpu::rope_neox_f32(
            &mut d_q,
            if use_rf { d_rf.as_ref() } else { None },
            tok_count,
            n_head,
            head_dim,
            n_rot,
            pos_start,
            freq_base,
            Some(&stream),
        )?;
        let gpu_q = d_q.to_vec(Some(&stream))?;
        check_case(label, &gpu_q, &cpu_q)?;
    }

    // === 3. ShortConv1D (11 sequential steps verifying state shift & 7-tap conv) ===
    println!("\n[TEST] shortconv_step_f32");
    if let LayerOp::ShortConv {
        in_proj,
        conv_weight,
        ..
    } = &model.layers[0].op
    {
        let n_embd = model.cfg.n_embd;
        let l_cache = model.cfg.shortconv_l_cache;
        let d_conv = l_cache - 1;
        let mut cpu_state = vec![0.0f32; n_embd * d_conv];
        let mut d_state = DeviceBuf::from_slice(&cpu_state, Some(&stream))?;
        let d_cw = DeviceBuf::from_slice(conv_weight, Some(&stream))?;
        let mut d_bcx = DeviceBuf::<f32>::alloc(3 * n_embd)?;
        let mut d_out = DeviceBuf::<f32>::alloc(n_embd)?;

        let mut norm_buf = vec![0.0f32; n_embd];
        let mut bcx = vec![0.0f32; 3 * n_embd];
        let mut conv_out = vec![0.0f32; n_embd];
        let mut cpu_gated = vec![0.0f32; n_embd];

        for t in 0..m {
            let e = &embeds[t * n_embd..(t + 1) * n_embd];
            ops::rms_norm(e, &model.layers[0].attn_norm, eps, &mut norm_buf);
            ops::matvec(in_proj, &norm_buf, &mut bcx);
            ops::shortconv_step(&bcx, conv_weight, l_cache, &mut cpu_state, &mut conv_out, &mut cpu_gated);

            d_bcx.copy_from_host(&bcx, Some(&stream))?;
            gpu::shortconv_step_f32(&d_bcx, &d_cw, &mut d_state, &mut d_out, n_embd, l_cache, Some(&stream))?;
            if t == 0 || t == m - 1 {
                let gpu_gated = d_out.to_vec(Some(&stream))?;
                check_case(&format!("shortconv_step (t={t}, l_cache={l_cache})"), &gpu_gated, &cpu_gated)?;
            }
        }
        let gpu_state = d_state.to_vec(Some(&stream))?;
        check_case("shortconv final state [2048x6]", &gpu_state, &cpu_state)?;
    }

    // === 4. Attention (Full + SWA-256 at pos=300 > 256) & Per-Head Sigmoid Gate ===
    println!("\n[TEST] attention_step_f32 + sigmoid_head_gate_f32");
    {
        let n_kv = 4usize;
        let kv_dim = n_kv * head_dim;
        let q_dim = n_head * head_dim;
        let seq_len = 301usize; // pos = 300 exercises SWA window eviction (300 >= 256)!
        let pos = seq_len - 1;

        // Build deterministic realistic KV cache by tiling real activations + slight position variation.
        let mut k_cache = vec![0.0f32; seq_len * kv_dim];
        let mut v_cache = vec![0.0f32; seq_len * kv_dim];
        for p in 0..seq_len {
            let src = &l02_q_raw[(p % m) * q_dim..];
            let scale = 0.25f32 + 0.001f32 * (p as f32);
            for i in 0..kv_dim {
                k_cache[p * kv_dim + i] = src[i] * scale;
                v_cache[p * kv_dim + i] = src[kv_dim + i] * 0.5f32;
            }
        }
        let q_vec = l02_q_raw[..q_dim].to_vec();

        let d_q = DeviceBuf::from_slice(&q_vec, Some(&stream))?;
        let d_kc = DeviceBuf::from_slice(&k_cache, Some(&stream))?;
        let d_vc = DeviceBuf::from_slice(&v_cache, Some(&stream))?;
        let mut d_aout = DeviceBuf::<f32>::alloc(q_dim)?;

        for &(label, swa) in &[
            ("Full Attention (pos=300, GQA 16/4)", None),
            ("SWA-256 Attention (pos=300, GQA 16/4)", Some(256usize)),
        ] {
            let mut cpu_out = vec![0.0f32; q_dim];
            ops::attention_step(&q_vec, &k_cache, &v_cache, pos, n_head, n_kv, head_dim, swa, &mut cpu_out);
            gpu::attention_step_f32(&d_q, &d_kc, &d_vc, &mut d_aout, pos, n_head, n_kv, head_dim, swa, Some(&stream))?;
            let gpu_out = d_aout.to_vec(Some(&stream))?;
            check_case(label, &gpu_out, &cpu_out)?;
        }

        // Per-head sigmoid gate
        let gate_logits: Vec<f32> = (0..n_head).map(|h| -1.5f32 + 0.2f32 * (h as f32)).collect();
        let mut cpu_gated = d_aout.to_vec(Some(&stream))?;
        let mut probs = vec![0.0f32; n_head];
        ops::sigmoid_head_gate(&mut cpu_gated, &gate_logits, n_head, head_dim, &mut probs);

        let d_gl = DeviceBuf::from_slice(&gate_logits, Some(&stream))?;
        gpu::sigmoid_head_gate_f32(&mut d_aout, &d_gl, n_head, head_dim, Some(&stream))?;
        let gpu_gated = d_aout.to_vec(Some(&stream))?;
        check_case("sigmoid_head_gate [16x128]", &gpu_gated, &cpu_gated)?;
    }

    // === 5. Elementwise: embed_lookup_f16, swiglu_f32, add_inplace_f32, argmax_f32 ===
    println!("\n[TEST] elementwise (embed_lookup, swiglu, add_inplace, argmax)");
    {
        let n_embd = model.cfg.n_embd;
        // embed_lookup_f16 on real tok_embd table
        let embd_bits: Vec<u16> = model
            .tok_embd
            .data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let d_embd = DeviceBuf::from_slice(&embd_bits, Some(&stream))?;
        let mut d_row = DeviceBuf::<f32>::alloc(n_embd)?;
        let tid = prompt_tokens[0];
        gpu::embed_lookup_f16(&d_embd, &mut d_row, tid, n_embd, Some(&stream))?;
        let gpu_row = d_row.to_vec(Some(&stream))?;
        check_case("embed_lookup_f16 [2048]", &gpu_row, &embeds[..n_embd])?;

        // swiglu_f32 on real FFN gate/up outputs (dim = 7680)
        let n_ff = model.cfg.n_ff;
        let mut gate = vec![0.0f32; n_ff];
        let mut up = vec![0.0f32; n_ff];
        let mut cpu_sw = vec![0.0f32; n_ff];
        ops::matvec(&model.layers[0].ffn_gate, &state.x, &mut gate);
        ops::matvec(&model.layers[0].ffn_up, &state.x, &mut up);
        ops::swiglu(&gate, &up, &mut cpu_sw);

        let d_g = DeviceBuf::from_slice(&gate, Some(&stream))?;
        let d_u = DeviceBuf::from_slice(&up, Some(&stream))?;
        let mut d_sw = DeviceBuf::<f32>::alloc(n_ff)?;
        gpu::swiglu_f32(&d_g, &d_u, &mut d_sw, Some(&stream))?;
        let gpu_sw = d_sw.to_vec(Some(&stream))?;
        check_case("swiglu_f32 [7680]", &gpu_sw, &cpu_sw)?;

        // add_inplace_f32
        let mut cpu_add = embeds[..n_embd].to_vec();
        ops::add_inplace(&mut cpu_add, &embeds[n_embd..2 * n_embd]);
        let mut d_a = DeviceBuf::from_slice(&embeds[..n_embd], Some(&stream))?;
        let d_b = DeviceBuf::from_slice(&embeds[n_embd..2 * n_embd], Some(&stream))?;
        gpu::add_inplace_f32(&mut d_a, &d_b, Some(&stream))?;
        let gpu_add = d_a.to_vec(Some(&stream))?;
        check_case("add_inplace_f32 [2048]", &gpu_add, &cpu_add)?;

        // argmax_f32 on real 128,000 logits
        let cpu_top = ops::argmax(&state.logits).0;
        let d_logits = DeviceBuf::from_slice(&state.logits, Some(&stream))?;
        let mut d_idx = DeviceBuf::<i32>::alloc(1)?;
        gpu::argmax_f32(&d_logits, &mut d_idx, Some(&stream))?;
        let gpu_top = d_idx.to_vec(Some(&stream))?[0] as usize;
        println!("  {:<36} | cpu={} gpu={}", "argmax_f32 [128000]", cpu_top, gpu_top);
        if cpu_top != gpu_top {
            return Err(format!("FAIL argmax_f32: cpu={cpu_top} != gpu={gpu_top}"));
        }
    }

    println!("\nPASS: all kernel checks passed (rel_l2 <= {TOL_REL_L2:.1e})");
    Ok(())
}
