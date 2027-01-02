//! Direct checks for the generalized DFlash-2 kernels.
//!
//! `conv` compares the grouped causal-in-block conv and the fused
//! conv+residual+RMSNorm kernel with a CPU reference for both shapes:
//! Glimmer (`kernel=2`, `H=6656`, `group=16`) and Nano (`kernel=4`, `H=3072`,
//! `group=16`).
//!
//! `topk` compares the generalized Top-K logits kernel with a CPU sort for
//! both selector sizes (16 and 32).
//!
//! `attn` checks the causal DFlash-2 attention over a ring K/V cache against a
//! CPU reference, at positions before, across and far past a ring wrap.
//!
//! Usage:
//!   nano_dflash_check [conv|topk|attn|all]

use swik::gpu::{self, DeviceBuf, DflashPos, GpuStream};

fn next_u32(state: &mut u64) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 32) as u32
}

fn make_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| (next_u32(&mut state) % 2_000_000) as f32 / 1_000_000.0 - 1.0)
        .collect()
}

fn stats(got: &[f32], want: &[f32]) -> (f32, f64) {
    let mut max_abs = 0.0f32;
    let mut norm_want = 0.0f64;
    let mut norm_diff = 0.0f64;
    for (a, b) in got.iter().zip(want.iter()) {
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        norm_want += (*b as f64) * (*b as f64);
        norm_diff += (d as f64) * (d as f64);
    }
    let rel = if norm_want > 0.0 {
        (norm_diff / norm_want).sqrt()
    } else {
        0.0
    };
    (max_abs, rel)
}

fn conv_rows(
    x: &[f32],
    delta: &[f32],
    base: &[f32],
    rows: usize,
    h: usize,
    side: usize,
    ck: usize,
    cg: usize,
    out: &mut [f32],
) {
    let ng = h / cg;
    let dstride = 2 * ck * ng;
    for b in 0..rows {
        for c in 0..h {
            let g = c / cg;
            let mut v = 0.0f32;
            for tap in 0..ck {
                if tap > b {
                    break;
                }
                let w = base[(side * ck + tap) * h + c]
                    + delta[b * dstride + side * ck * ng + tap * ng + g];
                v = w.mul_add(x[(b - tap) * h + c], v);
            }
            out[b * h + c] = v;
        }
    }
}

fn check_conv(stream: &GpuStream, label: &str, h: usize, ck: usize, cg: usize) -> Result<(), String> {
    const ROWS: usize = 16;
    let ng = h / cg;
    let delta_dim = 2 * ck * ng;
    let x = make_vec(ROWS * h, 0x1234 + h as u64);
    let delta = make_vec(ROWS * delta_dim, 0x5678 + ck as u64);
    let base = make_vec(2 * ck * h, 0x9abc + cg as u64);

    let x_dev = DeviceBuf::from_slice(&x, Some(stream))?;
    let delta_dev = DeviceBuf::from_slice(&delta, Some(stream))?;
    let base_dev = DeviceBuf::from_slice(&base, Some(stream))?;
    let mut out_dev = DeviceBuf::<f32>::alloc(ROWS * h)?;
    gpu::dflash_conv_f32(
        &x_dev,
        &delta_dev,
        &base_dev,
        &mut out_dev,
        ROWS,
        h,
        0,
        ck,
        cg,
        Some(stream),
    )?;
    let got = out_dev.to_vec(Some(stream))?;
    let mut want = vec![0.0f32; ROWS * h];
    conv_rows(&x, &delta, &base, ROWS, h, 0, ck, cg, &mut want);
    let (max_abs, rel) = stats(&got, &want);
    println!("[conv] {label} plain h={h} ck={ck} cg={cg} max_abs={max_abs:.3e} rel_l2={rel:.3e}");
    if rel > 1e-5 || max_abs > 1e-3 {
        return Err(format!("{label} plain conv differs from CPU reference"));
    }

    let res_in = make_vec(ROWS * h, 0xdef0 + h as u64);
    let branch = make_vec(ROWS * h, 0x1357 + h as u64);
    let norm_w = make_vec(h, 0x2468 + h as u64);
    let eps = 1e-5f32;
    let norm_start = 1usize;
    let mut res_dev = DeviceBuf::from_slice(&res_in, Some(stream))?;
    let branch_dev = DeviceBuf::from_slice(&branch, Some(stream))?;
    let norm_dev = DeviceBuf::from_slice(&norm_w, Some(stream))?;
    let mut out_norm_dev = DeviceBuf::<f32>::alloc(ROWS * h)?;
    gpu::dflash_conv_add_rms_norm_f32(
        &mut res_dev,
        &branch_dev,
        &delta_dev,
        &base_dev,
        &norm_dev,
        &mut out_norm_dev,
        ROWS,
        h,
        1,
        eps,
        norm_start,
        ck,
        cg,
        Some(stream),
    )?;
    let res_got = res_dev.to_vec(Some(stream))?;
    let norm_got = out_norm_dev.to_vec(Some(stream))?;
    let mut branch_out = vec![0.0f32; ROWS * h];
    conv_rows(&branch, &delta, &base, ROWS, h, 1, ck, cg, &mut branch_out);
    let mut res_want = vec![0.0f32; ROWS * h];
    for i in 0..res_want.len() {
        res_want[i] = res_in[i] + branch_out[i];
    }
    let (res_max, res_rel) = stats(&res_got, &res_want);
    let n_keep = ROWS - norm_start;
    let mut norm_want = vec![0.0f32; n_keep * h];
    for r in 0..n_keep {
        let row = &res_want[(r + norm_start) * h..(r + norm_start + 1) * h];
        let ss: f32 = row.iter().map(|v| v * v).sum();
        let inv = (ss / h as f32 + eps).sqrt().recip();
        for c in 0..h {
            norm_want[r * h + c] = row[c] * inv * norm_w[c];
        }
    }
    let (norm_max, norm_rel) = stats(&norm_got[..n_keep * h], &norm_want);
    println!(
        "[conv] {label} fused h={h} ck={ck} cg={cg} res_max_abs={res_max:.3e} res_rel_l2={res_rel:.3e} norm_max_abs={norm_max:.3e} norm_rel_l2={norm_rel:.3e}"
    );
    if res_rel > 1e-5 || res_max > 1e-3 || norm_rel > 1e-4 || norm_max > 1e-3 {
        return Err(format!("{label} fused conv differs from CPU reference"));
    }
    Ok(())
}

fn check_topk(stream: &GpuStream, top_k: usize) -> Result<(), String> {
    const M: usize = 3;
    const N_VOCAB: usize = 1024;
    let logits = make_vec(M * N_VOCAB, 0xabcdef + top_k as u64);
    let logits_dev = DeviceBuf::from_slice(&logits, Some(stream))?;
    let mut ids_dev = DeviceBuf::<i32>::alloc(M * top_k)?;
    let mut scores_dev = DeviceBuf::<f32>::alloc(M * top_k)?;
    gpu::topk_logits_f32(
        &logits_dev,
        &mut ids_dev,
        &mut scores_dev,
        M,
        N_VOCAB,
        top_k,
        1.0,
        0.0,
        Some(stream),
    )?;
    let ids = ids_dev.to_vec(Some(stream))?;
    let scores = scores_dev.to_vec(Some(stream))?;
    let mut max_abs = 0.0f32;
    for row in 0..M {
        let base = row * N_VOCAB;
        let mut order: Vec<usize> = (0..N_VOCAB).collect();
        order.sort_by(|&a, &b| {
            logits[base + b]
                .total_cmp(&logits[base + a])
                .then_with(|| a.cmp(&b))
        });
        for k in 0..top_k {
            let got_id = ids[row * top_k + k] as usize;
            let want_id = order[k];
            if got_id != want_id {
                return Err(format!(
                    "topk {top_k} row {row} slot {k}: got id {got_id}, want {want_id}"
                ));
            }
            let d = (scores[row * top_k + k] - logits[base + want_id]).abs();
            max_abs = max_abs.max(d);
        }
    }
    println!("[topk] k={top_k} rows={M} vocab={N_VOCAB} ids exact, max_score_abs={max_abs:.3e}");
    if max_abs > 1e-6 {
        return Err(format!("topk {top_k} scores differ"));
    }
    Ok(())
}

fn check_topk16_wrapper(stream: &GpuStream) -> Result<(), String> {
    const M: usize = 1;
    const N_VOCAB: usize = 128;
    let logits = make_vec(M * N_VOCAB, 0x5555);
    let logits_dev = DeviceBuf::from_slice(&logits, Some(stream))?;
    let mut ids_dev = DeviceBuf::<i32>::alloc(M * 16)?;
    let mut scores_dev = DeviceBuf::<f32>::alloc(M * 16)?;
    gpu::topk16_logits_f32(
        &logits_dev,
        &mut ids_dev,
        &mut scores_dev,
        M,
        N_VOCAB,
        1.0,
        0.0,
        Some(stream),
    )?;
    let ids = ids_dev.to_vec(Some(stream))?;
    let mut order: Vec<usize> = (0..N_VOCAB).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    for k in 0..16 {
        if ids[k] as usize != order[k] {
            return Err(format!("topk16 wrapper slot {k} mismatch"));
        }
    }
    println!("[topk] k=16 kernel wrapper ids exact");
    Ok(())
}

fn check_attn(stream: &GpuStream, block_pos: usize, window: usize) -> Result<(), String> {
    const M: usize = 16;
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 128;
    const KV: usize = NKV * HD;
    let slots = (window + 4 * M).next_power_of_two();
    let mask = slots as i32 - 1;

    let q: Vec<f32> = make_vec(M * NH * HD, 0x71 + block_pos as u64);
    // One row per position, small enough that the softmax stays spread out.
    let row = |pos: usize, salt: u64| -> Vec<f32> {
        make_vec(KV, salt + 7919 * pos as u64)
            .into_iter()
            .map(|v| v * 0.4)
            .collect()
    };
    let mut k_cache = DeviceBuf::<f32>::alloc(slots * KV)?;
    let mut v_cache = DeviceBuf::<f32>::alloc(slots * KV)?;
    let first = block_pos.saturating_sub(window + M);
    let end = block_pos + M;
    let mut pos = first;
    while pos < end {
        let n = (end - pos).min(M);
        let k: Vec<f32> = (pos..pos + n).flat_map(|p| row(p, 0x1111)).collect();
        let v: Vec<f32> = (pos..pos + n).flat_map(|p| row(p, 0x2222)).collect();
        let k_dev = DeviceBuf::from_slice(&k, Some(stream))?;
        let v_dev = DeviceBuf::from_slice(&v, Some(stream))?;
        gpu::dflash_ring_write_f32(
            &k_dev,
            &v_dev,
            &mut k_cache,
            &mut v_cache,
            DflashPos::Host(pos),
            n,
            KV,
            mask,
            Some(stream),
        )?;
        pos += n;
    }

    let q_dev = DeviceBuf::from_slice(&q, Some(stream))?;
    let mut out_dev = DeviceBuf::<f32>::alloc(M * NH * HD)?;
    let pos_dev = DeviceBuf::from_slice(&[block_pos as i32], Some(stream))?;
    gpu::attention_dflash_causal_f32(
        &q_dev,
        &k_cache,
        &v_cache,
        &mut out_dev,
        DflashPos::Device(&pos_dev),
        M,
        NH,
        NKV,
        HD,
        window,
        mask,
        Some(stream),
    )?;
    let got = out_dev.to_vec(Some(stream))?;

    let keys: Vec<Vec<f32>> = (first..end).map(|p| row(p, 0x1111)).collect();
    let vals: Vec<Vec<f32>> = (first..end).map(|p| row(p, 0x2222)).collect();
    let mut want = vec![0.0f32; M * NH * HD];
    for t in 0..M {
        let q_pos = block_pos + t;
        let start = if window > 0 { (q_pos + 1).saturating_sub(window) } else { 0 };
        for h in 0..NH {
            let kv_h = h / (NH / NKV);
            let qv = &q[(t * NH + h) * HD..(t * NH + h + 1) * HD];
            let scores: Vec<f64> = (start..=q_pos)
                .map(|p| {
                    let k = &keys[p - first][kv_h * HD..(kv_h + 1) * HD];
                    qv.iter().zip(k).map(|(a, b)| (*a * *b) as f64).sum::<f64>()
                        / (HD as f64).sqrt()
                })
                .collect();
            let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f64 = weights.iter().sum();
            let out = &mut want[(t * NH + h) * HD..(t * NH + h + 1) * HD];
            for (w, p) in weights.iter().zip(start..=q_pos) {
                let v = &vals[p - first][kv_h * HD..(kv_h + 1) * HD];
                for (o, x) in out.iter_mut().zip(v) {
                    *o += (*w / total) as f32 * x;
                }
            }
        }
    }
    let (max_abs, rel) = stats(&got, &want);
    println!("[attn] causal block_pos={block_pos} window={window} ring={slots} max_abs={max_abs:.3e} rel_l2={rel:.3e}");
    if rel > 1e-3 || max_abs > 1e-3 {
        return Err(format!("causal attention at {block_pos} differs from CPU reference"));
    }
    Ok(())
}

fn check_attn_all(stream: &GpuStream) -> Result<(), String> {
    // empty context, partial window, ring wrap, far into a 262K context
    for pos in [0usize, 5, 1000, 2047, 4090, 8193, 261_000] {
        check_attn(stream, pos, 2048)?;
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("all");
    let stream = GpuStream::new()?;
    match mode {
        "conv" => {
            check_conv(&stream, "nano", 3072, 4, 16)?;
            check_conv(&stream, "glimmer", 6656, 2, 16)?;
        }
        "topk" => {
            check_topk(&stream, 16)?;
            check_topk(&stream, 32)?;
            check_topk16_wrapper(&stream)?;
        }
        "attn" => check_attn_all(&stream)?,
        "all" => {
            check_conv(&stream, "nano", 3072, 4, 16)?;
            check_conv(&stream, "glimmer", 6656, 2, 16)?;
            check_topk(&stream, 16)?;
            check_topk(&stream, 32)?;
            check_topk16_wrapper(&stream)?;
            check_attn_all(&stream)?;
        }
        other => return Err(format!("unknown mode {other} (use conv, topk, attn, or all)")),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
