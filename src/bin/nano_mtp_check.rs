//! Direct checks for the MTP draft block.
//!
//! Modes:
//!   mxfp4  MXFP4 expert up/down matrix-vector kernels against the CPU
//!          dequantization reference, including relu^2.
//!
//!   observe batched verify+commit usage counters against ordinary decode
//!
//! Usage:
//!   nano_mtp_check mxfp4 --model <mtp.gguf> [--expert N]
//!   nano_mtp_check observe --model <main.gguf> --tokens TOKENS.json

use std::time::Instant;

use swik::gguf::{GgmlType, GgufFile};
use swik::nano::cpu::NanoCpuModel;
use swik::nano_full::NanoFullModel;
use swik::nano_mtp::{MtpLoadOptions, NanoMtpModel};
use swik::nano::quant;
use swik::gpu::{self, DeviceBuf, GpuStream};
use swik::warehouse::WarehouseConfig;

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

fn arg(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
}

fn check_expert(
    gguf: &GgufFile,
    expert: usize,
    tensor: &str,
    x: &[f32],
    cols: usize,
    rows: usize,
    relu_sqr: bool,
    stream: &GpuStream,
) -> Result<(), String> {
    let info = gguf.tensor_info(tensor)?;
    if info.dtype != GgmlType::MXFP4 {
        return Err(format!("{tensor}: expected MXFP4, got {:?}", info.dtype));
    }
    if info.dims.len() != 3 || info.dims[0] != cols || info.dims[1] != rows {
        return Err(format!("{tensor}: unexpected dims {:?}", info.dims));
    }
    let n_expert = info.dims[2];
    if expert >= n_expert {
        return Err(format!("expert {expert} is outside {tensor} ({n_expert})"));
    }
    let row_bytes = quant::row_bytes(GgmlType::MXFP4, cols)?;
    let expert_bytes = rows * row_bytes;
    let raw = gguf.tensor_bytes(info);
    let start = expert * expert_bytes;
    let expert_raw = &raw[start..start + expert_bytes];

    let mut reference = vec![0.0f32; rows];
    let mut row = vec![0.0f32; cols];
    for r in 0..rows {
        let packed = &expert_raw[r * row_bytes..(r + 1) * row_bytes];
        quant::dequantize_row(GgmlType::MXFP4, packed, &mut row)?;
        let mut dot = 0.0f32;
        for j in 0..cols {
            dot += row[j] * x[j];
        }
        if relu_sqr {
            let y = 16.0f32 * (dot * 0.0625f32).tanh();
            dot = if y > 0.0 { y * y } else { 0.0 };
        }
        reference[r] = dot;
    }

    let x_dev = DeviceBuf::from_slice(x, Some(stream))?;
    let raw_dev = DeviceBuf::from_slice(expert_raw, Some(stream))?;
    let table = DeviceBuf::from_slice(&[raw_dev.device_ptr() as u64], Some(stream))?;
    let ids = DeviceBuf::from_slice(&[0u32], Some(stream))?;
    let mut out = DeviceBuf::<f32>::alloc(rows)?;
    let t0 = Instant::now();
    gpu::nano_mtp_mxfp4_expert_dot_f32(
        &x_dev,
        &table,
        &ids,
        &mut out,
       1,
       rows,
       cols / 32,
       relu_sqr,
       0,
       Some(stream),
    )?;
    let got = out.to_vec(Some(stream))?;
    stream.sync()?;
    let elapsed = t0.elapsed().as_secs_f64();

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut norm_ref = 0.0f32;
    let mut norm_diff = 0.0f32;
    for (a, b) in reference.iter().zip(got.iter()) {
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        if *a != 0.0 {
            max_rel = max_rel.max(d / a.abs());
        }
        norm_ref += a * a;
        norm_diff += d * d;
    }
    let rel_l2 = if norm_ref > 0.0 {
        (norm_diff / norm_ref).sqrt()
    } else {
        0.0
    };
    println!(
        "[mxfp4] {tensor} expert={expert} shape={rows}x{cols} relu_sqr={relu_sqr} \
         max_abs={max_abs:.3e} max_rel={max_rel:.3e} rel_l2={rel_l2:.3e} \
         gpu={:.3} ms",
        elapsed * 1000.0
    );
    if max_abs == 0.0 || rel_l2 <= 1e-5 {
        Ok(())
    } else {
        Err(format!(
            "{tensor}: MXFP4 kernel differs from CPU reference (max_abs={max_abs}, rel_l2={rel_l2})"
        ))
    }
}

fn check_multi_down(gguf: &GgufFile, stream: &GpuStream) -> Result<(), String> {
    let tensor = "blk.40.ffn_down_exps.weight";
    let info = gguf.tensor_info(tensor)?;
    if info.dtype != GgmlType::MXFP4 {
        return Err(format!("{tensor}: expected MXFP4, got {:?}", info.dtype));
    }
    let cols = 4096usize;
    let rows = 768usize;
    let row_bytes = quant::row_bytes(GgmlType::MXFP4, cols)?;
    let expert_bytes = rows * row_bytes;
    let raw = gguf.tensor_bytes(info);
    let experts = [0usize, 1usize];
    let x0 = make_vec(cols, 0x1111_2222_3333_4444);
    let x1 = make_vec(cols, 0x5555_6666_7777_8888);
    let mut x_all = Vec::with_capacity(2 * cols);
    x_all.extend_from_slice(&x0);
    x_all.extend_from_slice(&x1);
    let mut host_raw = Vec::with_capacity(2 * expert_bytes);
    for &id in &experts {
        let start = id * expert_bytes;
        host_raw.extend_from_slice(&raw[start..start + expert_bytes]);
    }
    let x_dev = DeviceBuf::from_slice(&x_all, Some(stream))?;
    let raw_dev = DeviceBuf::from_slice(&host_raw, Some(stream))?;
    let mut ptrs = [0u64; 2];
    ptrs[0] = raw_dev.device_ptr() as u64;
    ptrs[1] = raw_dev.device_ptr() as u64 + expert_bytes as u64;
    let table = DeviceBuf::from_slice(&ptrs, Some(stream))?;
    let ids = DeviceBuf::from_slice(&[0u32, 1u32], Some(stream))?;
    let mut out = DeviceBuf::<f32>::alloc(2 * rows)?;
    gpu::nano_mtp_mxfp4_expert_dot_f32(
        &x_dev,
        &table,
        &ids,
        &mut out,
        2,
        rows,
        cols / 32,
        false,
        cols,
        Some(stream),
    )?;
    let got = out.to_vec(Some(stream))?;
    stream.sync()?;
    let mut row = vec![0.0f32; cols];
    let mut max_abs = 0.0f32;
    for (slot, (&id, x)) in experts.iter().zip([&x0, &x1]).enumerate() {
        let start = id * expert_bytes;
        for r in 0..rows {
            let packed = &raw[start + r * row_bytes..start + (r + 1) * row_bytes];
            quant::dequantize_row(GgmlType::MXFP4, packed, &mut row)?;
            let mut dot = 0.0f32;
            for j in 0..cols {
                dot += row[j] * x[j];
            }
            max_abs = max_abs.max((dot - got[slot * rows + r]).abs());
        }
    }
    println!(
        "[mxfp4] multi-expert down experts=0,1 ragged x max_abs={max_abs:.3e}"
    );
    if max_abs <= 1e-4 {
        Ok(())
    } else {
        Err(format!(
            "multi-expert MXFP4 down output differs from CPU reference (max_abs={max_abs})"
        ))
    }
}

fn read_tokens_json(path: &str) -> Result<(Vec<u32>, Vec<u32>), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {path}: {e}"))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let arr = value
        .get("all_tokens")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{path}: missing all_tokens"))?;
    let all: Vec<u32> = arr
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| format!("{path}: bad token id"))
        })
        .collect::<Result<_, _>>()?;
    let prompt_len = value
        .get("prompt_tokens")
        .and_then(|v| v.as_array())
        .map(|v| v.len())
        .unwrap_or(0);
    Ok((all, vec![prompt_len as u32]))
}

fn argmax(x: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

fn prefill_prompt(
    model: &mut NanoFullModel,
    prompt: &[u32],
    stream: &GpuStream,
) -> Result<u32, String> {
    let mut next_token = None;
    if prompt.len() > 100 {
        let step = model.forward_prompt_chunk(prompt, false, true, false, stream)?;
        next_token = step.next_token;
    } else {
        for (i, &token) in prompt.iter().enumerate() {
            let last = i + 1 == prompt.len();
            let step = model.forward_token(token, false, last, false, stream)?;
            if last {
                next_token = step.next_token;
            }
        }
    }
    next_token.ok_or("prefill produced no next token".into())
}

fn check_verify(args: &[String]) -> Result<(), String> {
    let model_path = arg(args, "--model").ok_or("--model is required")?;
    let tokens_path = arg(args, "--tokens").ok_or("--tokens is required")?;
    let slots = arg(args, "--expert-slots")
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --expert-slots: {v}")))
        .transpose()?
        .unwrap_or(5000);
    let batch = arg(args, "--batch")
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --batch: {v}")))
        .transpose()?
        .unwrap_or(4);
    let rollout = args.iter().any(|a| a == "--rollout");
    let rollout_accept = arg(args, "--rollout-accept")
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --rollout-accept: {v}")))
        .transpose()?
        .unwrap_or(batch);
    if rollout && (rollout_accept == 0 || rollout_accept > batch) {
        return Err("--rollout-accept must be 1..=--batch".into());
    }
    if batch == 0 || batch > 8 {
        return Err("--batch must be 1..=8".into());
    }
    let (all, prompt_meta) = read_tokens_json(&tokens_path)?;
    let prompt_len = prompt_meta[0] as usize;
    if prompt_len == 0 || prompt_len + batch + 1 > all.len() {
        return Err(format!(
            "{tokens_path}: need prompt plus {batch}+1 tokens, prompt_len={prompt_len}, total={}",
            all.len()
        ));
    }
    let prompt = &all[..prompt_len];
    let candidates = &all[prompt_len..prompt_len + batch];
    let extra = all[prompt_len + batch];
    let max_tokens = if rollout {
        all.len() + 8
    } else {
        prompt_len + batch + 8
    };

    let stream = GpuStream::new()?;
    let cpu = NanoCpuModel::open(std::path::Path::new(&model_path))?;
    let mut model = NanoFullModel::from_cpu(
        cpu,
        slots,
        max_tokens,
        WarehouseConfig::vram_only(),
        &stream,
    )?;
    println!(
        "[verify] model={} prompt={} batch={} slots={}",
        model_path, prompt_len, batch, model.moe.slot_total
    );

    if rollout {
        prefill_prompt(&mut model, prompt, &stream)?;
        let vocab = model.cfg.n_vocab;
        let mut off = prompt_len;
        let mut checked = 0usize;
        let mut mismatches = 0usize;
        while off < all.len() {
            let take = batch.min(all.len() - off);
            let mut plan = model.forward_verify(&all[off..off + take], &stream)?;
            let commit = rollout_accept.min(take);
            let pred = argmax(&plan.logits[(commit - 1) * vocab..commit * vocab]);
            if off + commit < all.len() {
                let expected = all[off + commit];
                checked += 1;
                if pred != expected {
                    mismatches += 1;
                    println!(
                        "[rollout] mismatch at position {}: batch_next={} expected={}",
                        off + commit,
                        pred,
                        expected
                    );
                }
            }
            model.commit_verify(&mut plan, commit, &stream)?;
            off += commit;
        }
        println!(
            "[rollout] processed {} answer tokens in batches of {} committing {}, checked={checked} mismatches={mismatches}",
            all.len() - prompt_len,
            batch
            , rollout_accept
        );
        if mismatches != 0 {
            return Err("batched rollout changed a greedy token".into());
        }
        return Ok(());
    }

    let mut prefill_and_measure = |model: &mut NanoFullModel, use_batch: bool| -> Result<(Vec<Vec<f32>>, Vec<f32>, u32, Vec<f32>), String> {
        prefill_prompt(model, prompt, &stream)?;
        let result = if use_batch {
            let mut plan = model.forward_verify(candidates, &stream)?;
            let vocab = model.cfg.n_vocab;
            let rows = (0..batch)
                .map(|i| plan.logits[i * vocab..(i + 1) * vocab].to_vec())
                .collect::<Vec<_>>();
            let hidden = plan.hidden.clone();
            model.commit_verify(&mut plan, batch, &stream)?;
            (rows, hidden)
        } else {
            let mut rows = Vec::with_capacity(batch);
            let mut hidden = Vec::with_capacity(batch * model.cfg.n_embd);
            for &token in candidates {
                let step = model.forward_token_hidden(token, true, true, false, &stream)?;
                rows.push(step.logits.ok_or("missing sequential logits")?);
                hidden.extend_from_slice(
                    &step.hidden.ok_or("missing sequential hidden")?,
                );
            }
            (rows, hidden)
        };
        let extra_step = model.forward_token(extra, true, true, false, &stream)?;
        Ok((
            result.0,
            result.1,
            extra_step.next_token.ok_or("extra token produced no next")?,
            extra_step.logits.ok_or("extra token produced no logits")?,
        ))
    };

    let (batch_logits, batch_hidden, batch_extra, batch_extra_logits) =
        prefill_and_measure(&mut model, true)?;
    model.reset_state(&stream)?;
    let (token_logits, token_hidden, token_extra, token_extra_logits) =
        prefill_and_measure(&mut model, false)?;

    let mut max_abs = 0.0f32;
    let mut max_mean = 0.0f32;
    let mut argmax_mismatch = 0usize;
    for (i, (a, b)) in batch_logits.iter().zip(token_logits.iter()).enumerate() {
        let mut sum = 0.0f64;
        for (x, y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum += d as f64;
        }
        let mean = (sum / a.len() as f64) as f32;
        max_mean = max_mean.max(mean);
        let aa = argmax(a);
        let bb = argmax(b);
        if aa != bb {
            argmax_mismatch += 1;
        }
        println!(
            "[verify] row {i}: batch_argmax={aa} token_argmax={bb} max_abs={:.6} mean_abs={:.6}",
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max),
            mean
        );
    }
    let mut extra_max = 0.0f32;
    for (x, y) in batch_extra_logits.iter().zip(token_extra_logits.iter()) {
        extra_max = extra_max.max((x - y).abs());
    }
    println!(
        "[verify] rows={batch} argmax_mismatches={argmax_mismatch} max_abs={max_abs:.6} max_mean_abs={max_mean:.6}"
    );
    let n_embd = model.cfg.n_embd;
    let mut hidden_max = 0.0f32;
    for i in 0..batch {
        let mut row_max = 0.0f32;
        for (x, y) in batch_hidden[i * n_embd..(i + 1) * n_embd]
            .iter()
            .zip(token_hidden[i * n_embd..(i + 1) * n_embd].iter())
        {
            row_max = row_max.max((x - y).abs());
        }
        hidden_max = hidden_max.max(row_max);
        println!("[verify] hidden row {i}: max_abs={row_max:.6}");
    }
    println!(
        "[verify] after commit: batch_next={batch_extra} token_next={token_extra} extra_max_abs={extra_max:.6}"
    );
    if argmax_mismatch != 0 || batch_extra != token_extra || hidden_max > 1e-3 {
        Err("batch verification changed greedy tokens versus sequential decode".into())
    } else {
        Ok(())
    }
}

/// Compare the usage counters after a batched verify+commit with ordinary
/// token-by-token decode of the same accepted tokens.  Rejected candidates
/// must not change use_count/fast/slow or the token clock.
fn check_observe(args: &[String]) -> Result<(), String> {
    let model_path = arg(args, "--model").ok_or("--model is required")?;
    let tokens_path = arg(args, "--tokens").ok_or("--tokens is required")?;
    let slots = arg(args, "--expert-slots")
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --expert-slots: {v}")))
        .transpose()?
        .unwrap_or(5000);
    let (all, prompt_meta) = read_tokens_json(&tokens_path)?;
    let prompt_len = prompt_meta[0] as usize;
    if prompt_len == 0 || all.len() < 70 {
        return Err(format!(
            "{tokens_path}: need a prompt and at least 70 tokens for the observation check"
        ));
    }
    let stream = GpuStream::new()?;
    let cpu = NanoCpuModel::open(std::path::Path::new(&model_path))?;
    let mut model = NanoFullModel::from_cpu(
        cpu,
        slots,
        all.len() + 8,
        WarehouseConfig::vram_only(),
        &stream,
    )?;
    let cases = [
        (prompt_len, 4usize, 1usize, "prompt/k=1"),
        (prompt_len, 4, 2, "prompt/k=2"),
        (prompt_len, 4, 4, "prompt/k=4"),
        (62usize, 4, 4, "prefix62/k=4 decay"),
        (63usize, 2, 2, "prefix63/k=2 decay"),
    ];
    for (prefix, chunk, accept, label) in cases {
        if prefix + chunk > all.len() || accept == 0 || accept > chunk {
            return Err(format!("observe case {label} is out of range"));
        }
        model.reset_state(&stream)?;
        model.moe.reset_counts();
        for &token in &all[..prefix] {
            let _ = model.forward_token(token, false, false, false, &stream)?;
        }
        let mut plan = model.forward_verify(&all[prefix..prefix + chunk], &stream)?;
        model.commit_verify(&mut plan, accept, &stream)?;
        let batch = model.moe.warehouse.usage_snapshot();

        model.reset_state(&stream)?;
        model.moe.reset_counts();
        for &token in &all[..prefix] {
            let _ = model.forward_token(token, false, false, false, &stream)?;
        }
        for &token in &all[prefix..prefix + accept] {
            let _ = model.forward_token(token, false, false, false, &stream)?;
        }
        let seq = model.moe.warehouse.usage_snapshot();

        let mut mismatches = 0usize;
        if batch.entries.len() != seq.entries.len() {
            mismatches += 1;
        } else {
            for (a, b) in batch.entries.iter().zip(seq.entries.iter()) {
                if a != b {
                    mismatches += 1;
                }
            }
        }
        println!(
            "[observe] {label}: prefix={prefix} chunk={chunk} accept={accept} batch_clock={} seq_clock={} batch_state_clock={} seq_state_clock={} entry_mismatches={mismatches}",
            batch.token_clock,
            seq.token_clock,
            batch.state_clock,
            seq.state_clock
        );
        if mismatches != 0 || batch.token_clock != seq.token_clock {
            return Err(format!(
                "observation mismatch for {label}: token_clock {} vs {}, entry mismatches {mismatches}",
                batch.token_clock, seq.token_clock
            ));
        }
    }
    Ok(())
}

fn check_fresh_mtp(args: &[String]) -> Result<(), String> {
    let model_path = arg(args, "--model").ok_or("--model is required")?;
    let mtp_path = arg(args, "--mtp").ok_or("--mtp is required")?;
    let tokens_path = arg(args, "--tokens").ok_or("--tokens is required")?;
    let processed_n = arg(args, "--processed")
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --processed: {v}")))
        .transpose()?
        .unwrap_or(3);
    let slots = arg(args, "--expert-slots")
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --expert-slots: {v}")))
        .transpose()?
        .unwrap_or(5000);
    let (all, prompt_meta) = read_tokens_json(&tokens_path)?;
    let prompt_len = prompt_meta[0] as usize;
    let total = prompt_len + processed_n;
    if prompt_len == 0 || total + 1 >= all.len() {
        return Err(format!(
            "{tokens_path}: need prompt + processed + current + expected, prompt_len={prompt_len}, total={}",
            all.len()
        ));
    }
    let stream = GpuStream::new()?;
    let cpu = NanoCpuModel::open(std::path::Path::new(&model_path))?;
    let options = MtpLoadOptions {
        expert_ids: (0..512u32).collect(),
        calibration: false,
        kv_tokens: 512,
        own_embedding: args.iter().any(|a| a == "--own-head"),
        own_output: args.iter().any(|a| a == "--own-head"),
    };
    let mtp = NanoMtpModel::from_path(std::path::Path::new(&mtp_path), options, &stream)?;
    let mut model = NanoFullModel::from_cpu_with_mtp(
        cpu,
        slots,
        all.len() + 8,
        WarehouseConfig::vram_only(),
        Some(mtp),
        &stream,
    )?;
    let e = model.cfg.n_embd;
    let mut hidden_rows = Vec::with_capacity(total * e);
    for &token in &all[..total] {
        let step = model.forward_token_hidden(token, false, false, false, &stream)?;
        hidden_rows.extend_from_slice(&step.hidden.ok_or("missing target hidden")?);
    }
    let current = all[total];
    let step = model.forward_token_hidden(current, false, true, false, &stream)?;
    let target_next = step.next_token.ok_or("target produced no next token")?;
    let mut mtp_holder = model.mtp.take().ok_or("missing MTP model")?;
    mtp_holder.reset_cache(&stream)?;
    for p in 1..total {
        let h = &hidden_rows[(p - 1) * e..p * e];
        let token = all[p];
        let _ = mtp_holder.forward_step(&model.gpu, &model.cpu.gguf, h, token, false, &stream)?;
    }
    let h_last = &hidden_rows[(total - 1) * e..total * e];
    let query = mtp_holder.forward_step(
        &model.gpu,
        &model.cpu.gguf,
        h_last,
        current,
        true,
        &stream,
    )?;
    let logits = query.logits.as_ref().ok_or("MTP produced no logits")?;
    let (mtp_next, margin) = top2_margin_local(logits);
    println!(
        "[fresh] prompt={prompt_len} processed={processed_n} current={current} target_next={target_next} mtp_next={mtp_next} margin={margin:.6}"
    );
    if mtp_next != target_next {
        println!("[fresh] MTP query does not match the target next token");
    }
    Ok(())
}

fn dequant_tensor_row(
    gguf: &GgufFile,
    name: &str,
    row: usize,
    cols: usize,
) -> Result<Vec<f32>, String> {
    let info = gguf.tensor_info(name)?;
    let row_bytes = quant::row_bytes(info.dtype, cols)?;
    let bytes = gguf.tensor_bytes(info);
    let start = row * row_bytes;
    if start + row_bytes > bytes.len() {
        return Err(format!("{name}: row {row} is outside the tensor"));
    }
    let mut out = vec![0.0f32; cols];
    quant::dequantize_row(info.dtype, &bytes[start..start + row_bytes], &mut out)?;
    Ok(out)
}

fn row_diff_stats(reference: &[f32], other: &[f32]) -> (f32, f32, f32, f32) {
    let mut max_abs = 0.0f32;
    let mut abs_sum = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut ref2 = 0.0f64;
    let mut other2 = 0.0f64;
    for (&a, &b) in reference.iter().zip(other.iter()) {
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        abs_sum += d as f64;
        ref_sq += (a as f64) * (a as f64);
        diff_sq += (d as f64) * (d as f64);
        dot += (a as f64) * (b as f64);
        ref2 += (a as f64) * (a as f64);
        other2 += (b as f64) * (b as f64);
    }
    let mean_abs = (abs_sum / reference.len() as f64) as f32;
    let rel_l2 = if ref_sq > 0.0 {
        (diff_sq / ref_sq).sqrt() as f32
    } else {
        0.0
    };
    let cosine = if ref2 > 0.0 && other2 > 0.0 {
        (dot / (ref2.sqrt() * other2.sqrt())) as f32
    } else {
        1.0
    };
    (max_abs, mean_abs, rel_l2, cosine)
}

fn check_heads(args: &[String]) -> Result<(), String> {
    let model_path = arg(args, "--model").ok_or("--model is required")?;
    let mtp_path = arg(args, "--mtp").ok_or("--mtp is required")?;
    let rows = arg(args, "--rows")
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --rows: {v}")))
        .transpose()?
        .unwrap_or(64);
    if rows == 0 {
        return Err("--rows must be positive".into());
    }
    let main = GgufFile::open(&model_path)?;
    let mtp = GgufFile::open(&mtp_path)?;
    let main_info = main.tensor_info("token_embd.weight")?;
    let e = main_info.dims[0];
    let vocab = main_info.dims[1];
    let step = (vocab / rows).max(1);

    let mut emb_max = 0.0f32;
    let mut emb_mean = 0.0f32;
    let mut emb_rel = 0.0f32;
    let mut emb_cos = 0.0f32;
    let mut out_max = 0.0f32;
    let mut out_mean = 0.0f32;
    let mut out_rel = 0.0f32;
    let mut out_cos = 0.0f32;
    let mut n = 0usize;
    for i in 0..rows {
        let token = (i * step).min(vocab - 1);
        let a = swik::nano_gpu::nano_embedding_row(&main, e, token as u32)?;
        let b = swik::nano_gpu::nano_embedding_row(&mtp, e, token as u32)?;
        let (mx, mean, rel, cos) = row_diff_stats(&a, &b);
        emb_max = emb_max.max(mx);
        emb_mean += mean;
        emb_rel += rel;
        emb_cos += cos;

        let a = dequant_tensor_row(&main, "output.weight", token, e)?;
        let b = dequant_tensor_row(&mtp, "output.weight", token, e)?;
        let (mx, mean, rel, cos) = row_diff_stats(&a, &b);
        out_max = out_max.max(mx);
        out_mean += mean;
        out_rel += rel;
        out_cos += cos;
        n += 1;
    }
    println!(
        "[heads] embedding rows={n} max_abs={emb_max:.5} mean_abs={:.5} mean_rel_l2={:.5} mean_cosine={:.5}",
        emb_mean / n as f32,
        emb_rel / n as f32,
        emb_cos / n as f32
    );
    println!(
        "[heads] output rows={n} max_abs={out_max:.5} mean_abs={:.5} mean_rel_l2={:.5} mean_cosine={:.5}",
        out_mean / n as f32,
        out_rel / n as f32,
        out_cos / n as f32
    );
    Ok(())
}

fn top2_margin_local(logits: &[f32]) -> (u32, f32) {
    let mut first = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > first {
            second = first;
            first = v;
            best = i;
        } else if v > second {
            second = v;
        }
    }
    (best as u32, first - second)
}

fn check_grouped_moe(args: &[String]) -> Result<(), String> {
    let model_path = arg(args, "--model").ok_or("--model is required")?;
    let stream = GpuStream::new()?;
    let cpu = NanoCpuModel::open(std::path::Path::new(&model_path))?;
    let cfg = cpu.cfg.clone();
    let e = cfg.n_embd;
    let d = cfg.moe_latent_size;
    let n_expert = cfg.n_expert;
    let used = cfg.n_expert_used;
    let tokens = 4usize;

    // 1. Check router_batch_fast vs 4x nano_moe_router_f32 on the first MoE layer.
    let first_moe = (0..cfg.n_layer)
        .find(|&il| cfg.is_moe(il))
        .ok_or("no MoE layer in model")?;
    let x_host = make_vec(tokens * e, 0x1111_aaaa_2222_bbbb);
    let x_dev = DeviceBuf::from_slice(&x_host, Some(&stream))?;
    let (_, gate_host) =
        swik::tensor::load_tensor_f32(&cpu.gguf, &format!("blk.{first_moe}.ffn_gate_inp.weight"))?;
    let (_, bias_host) =
        swik::tensor::load_tensor_f32(&cpu.gguf, &format!("blk.{first_moe}.exp_probs_b.bias"))?;
    let gate_dev = DeviceBuf::from_slice(&gate_host, Some(&stream))?;
    let bias_dev = DeviceBuf::from_slice(&bias_host, Some(&stream))?;
    let mut sel_dev = DeviceBuf::<f32>::alloc(tokens * n_expert)?;
    let mut prob_dev = DeviceBuf::<f32>::alloc(tokens * n_expert)?;
    let mut b_probs = DeviceBuf::<f32>::alloc(tokens * used)?;
    let mut b_ids = DeviceBuf::<u32>::alloc(tokens * used)?;
    gpu::nano_moe_router_batch_fast_f32(
        &x_dev, &gate_dev, &bias_dev, &mut sel_dev, &mut prob_dev,
        &mut b_probs, &mut b_ids, tokens, e, n_expert, used,
        cfg.router_bias_on_logits, Some(&stream),
    )?;
    let got_ids = b_ids.to_vec(Some(&stream))?;
    let got_probs = b_probs.to_vec(Some(&stream))?;
    let mut router_id_diff = 0usize;
    let mut router_prob_max = 0.0f32;
    for t in 0..tokens {
        let xt = DeviceBuf::from_slice(&x_host[t * e..(t + 1) * e], Some(&stream))?;
        let mut r_probs = DeviceBuf::<f32>::alloc(used)?;
        let mut r_ids = DeviceBuf::<u32>::alloc(used)?;
        gpu::nano_moe_router_f32(
            &xt, &gate_dev, &bias_dev, &mut r_probs, &mut r_ids, None, None,
            e, n_expert, used, cfg.router_bias_on_logits, Some(&stream),
        )?;
        let ri = r_ids.to_vec(Some(&stream))?;
        let rp = r_probs.to_vec(Some(&stream))?;
        for k in 0..used {
            if ri[k] != got_ids[t * used + k] {
                router_id_diff += 1;
            }
            router_prob_max = router_prob_max.max((rp[k] - got_probs[t * used + k]).abs());
        }
    }
    println!("[grouped] router: id_diff={router_id_diff} prob_max_abs={router_prob_max:.6e}");
    if router_id_diff != 0 || router_prob_max != 0.0 {
        return Err(format!(
            "router_batch_fast mismatch: id_diff={router_id_diff} prob_max={router_prob_max}"
        ));
    }

    // 1b. Check warp Q8_K quantize + fused relu_sqr_q8k_warp vs scalar/nightly kernels.
    let q_in = make_vec(16 * 256, 0x5555_6666_7777_8888);
    let q_dev = DeviceBuf::from_slice(&q_in, Some(&stream))?;
    let mut q_ref = DeviceBuf::<u8>::alloc(16 * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
    let mut q_warp = DeviceBuf::<u8>::alloc(16 * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
    gpu::nano_moe_quantize_q8k_f32(&q_dev, &mut q_ref, 16, Some(&stream))?;
    gpu::nano_moe_quantize_q8k_warp_f32(&q_dev, &mut q_warp, 16, Some(&stream))?;
    let qr = q_ref.to_vec(Some(&stream))?;
    let qw = q_warp.to_vec(Some(&stream))?;
    let q_diff = qr.iter().zip(qw.iter()).filter(|(a, b)| a != b).count();
    let mut rq_ref = DeviceBuf::<u8>::alloc(16 * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
    let mut rq_warp = DeviceBuf::<u8>::alloc(16 * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
    gpu::nano_moe_relu_sqr_q8k_f32(&q_dev, &mut rq_ref, 16, Some(&stream))?;
    gpu::nano_moe_relu_sqr_q8k_warp_f32(&q_dev, &mut rq_warp, 16, Some(&stream))?;
    let rqr = rq_ref.to_vec(Some(&stream))?;
    let rqw = rq_warp.to_vec(Some(&stream))?;
    let rq_diff = rqr.iter().zip(rqw.iter()).filter(|(a, b)| a != b).count();
    println!("[grouped] q8k_warp byte_diff={q_diff} relu_sqr_q8k_warp byte_diff={rq_diff}");
    if q_diff != 0 || rq_diff != 0 {
        return Err(format!("q8k warp mismatch: q_diff={q_diff} rq_diff={rq_diff}"));
    }

    // 2. Check grouped_dot vs nano_moe_expert_dot_f32 for every unique (up_dtype, down_dtype) pair across layers.
    let mut seen_dtypes = std::collections::HashSet::new();
    for il in 0..cfg.n_layer {
        if !cfg.is_moe(il) {
            continue;
        }
        let f = cfg.n_ff_exp[il];
        let up_info = cpu.gguf.tensor_info(&format!("blk.{il}.ffn_up_exps.weight"))?;
        let down_info = cpu.gguf.tensor_info(&format!("blk.{il}.ffn_down_exps.weight"))?;
        if !seen_dtypes.insert((up_info.dtype, down_info.dtype)) {
            continue;
        }
        let up_bytes = up_info.byte_size() / n_expert;
        let down_bytes = down_info.byte_size() / n_expert;
        let slot_bytes = up_bytes + down_bytes;
        let n_test_exps = 3usize;
        let mut slot_host = vec![0u8; n_test_exps * slot_bytes];
        let up_raw = cpu.gguf.tensor_bytes(up_info);
        let down_raw = cpu.gguf.tensor_bytes(down_info);
        for ei in 0..n_test_exps {
            slot_host[ei * slot_bytes..ei * slot_bytes + up_bytes]
                .copy_from_slice(&up_raw[ei * up_bytes..(ei + 1) * up_bytes]);
            slot_host[ei * slot_bytes + up_bytes..(ei + 1) * slot_bytes]
                .copy_from_slice(&down_raw[ei * down_bytes..(ei + 1) * down_bytes]);
        }
        let slots_dev = DeviceBuf::from_slice(&slot_host, Some(&stream))?;
        let mut table_host = vec![0u64; n_expert];
        for ei in 0..n_test_exps {
            table_host[ei] = slots_dev.device_ptr() as u64 + (ei * slot_bytes) as u64;
        }
        let table_dev = DeviceBuf::from_slice(&table_host, Some(&stream))?;

        let lat_host = make_vec(tokens * d, 0x3333_4444_5555_6666 + il as u64);
        let lat_dev = DeviceBuf::from_slice(&lat_host, Some(&stream))?;
        let up_blocks = d / 256;
        let down_blocks = f / 256;
        let mut q8_lat =
            DeviceBuf::<u8>::alloc(tokens * up_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
        gpu::nano_moe_quantize_q8k_warp_f32(&lat_dev, &mut q8_lat, tokens * up_blocks, Some(&stream))?;

        let g_ids = DeviceBuf::from_slice(&[0u32, 1, 2], Some(&stream))?;
        let g_offs = DeviceBuf::from_slice(&[0u32, 3, 6], Some(&stream))?;
        let g_cnts = DeviceBuf::from_slice(&[3u32, 3, 2], Some(&stream))?;
        let it_tok = DeviceBuf::from_slice(&[0u32, 2, 3, 0, 1, 3, 1, 2], Some(&stream))?;
        let it_slot = DeviceBuf::from_slice(&[0u32, 4, 6, 1, 2, 7, 3, 5], Some(&stream))?;
        let mut g_up = DeviceBuf::<f32>::alloc(8 * f)?;
        gpu::nano_moe_expert_dot_grouped_f32(
            &q8_lat, &table_dev, &g_ids, &g_offs, &g_cnts, &it_tok, &it_slot,
            &mut g_up, 3, 8, f, up_blocks,
            up_info.dtype.to_u32(), up_info.dtype.type_size_bytes(), 0, n_expert, Some(&stream),
        )?;
        let g_up_host = g_up.to_vec(Some(&stream))?;

        let per_tok = [[0u32, 1], [1, 2], [0, 2], [0, 1]];
        let mut up_max = 0.0f32;
        let mut ref_up_all = vec![0.0f32; 8 * f];
        for t in 0..tokens {
            let mut q8_t = DeviceBuf::<u8>::alloc(up_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
            let lat_t = DeviceBuf::from_slice(&lat_host[t * d..(t + 1) * d], Some(&stream))?;
            gpu::nano_moe_quantize_q8k_f32(&lat_t, &mut q8_t, up_blocks, Some(&stream))?;
            let ids_t = DeviceBuf::from_slice(&per_tok[t], Some(&stream))?;
            let mut ref_up = DeviceBuf::<f32>::alloc(2 * f)?;
            gpu::nano_moe_expert_dot_f32(
                &q8_t, &table_dev, &ids_t, &mut ref_up, 2, f, up_blocks,
                up_info.dtype.to_u32(), up_info.dtype.type_size_bytes(), 0, 0, n_expert, Some(&stream),
            )?;
            let ru = ref_up.to_vec(Some(&stream))?;
            for k in 0..2 * f {
                let idx = t * 2 * f + k;
                ref_up_all[idx] = ru[k];
                up_max = up_max.max((ru[k] - g_up_host[idx]).abs());
            }
        }

        let act_dev = DeviceBuf::from_slice(&ref_up_all, Some(&stream))?;
        let mut q8_act =
            DeviceBuf::<u8>::alloc(8 * down_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
        gpu::nano_moe_quantize_q8k_warp_f32(&act_dev, &mut q8_act, 8 * down_blocks, Some(&stream))?;
        let mut g_down = DeviceBuf::<f32>::alloc(8 * d)?;
        gpu::nano_moe_expert_dot_grouped_f32(
            &q8_act, &table_dev, &g_ids, &g_offs, &g_cnts, &it_slot, &it_slot,
            &mut g_down, 3, 8, d, down_blocks,
            down_info.dtype.to_u32(), down_info.dtype.type_size_bytes(), up_bytes, n_expert, Some(&stream),
        )?;
        let g_down_host = g_down.to_vec(Some(&stream))?;
        let mut down_max = 0.0f32;
        for t in 0..tokens {
            let act_t =
                DeviceBuf::from_slice(&ref_up_all[t * 2 * f..(t + 1) * 2 * f], Some(&stream))?;
            let mut q8_t =
                DeviceBuf::<u8>::alloc(2 * down_blocks * gpu::NANO_MOE_Q8K_BLOCK_BYTES)?;
            gpu::nano_moe_quantize_q8k_f32(&act_t, &mut q8_t, 2 * down_blocks, Some(&stream))?;
            let ids_t = DeviceBuf::from_slice(&per_tok[t], Some(&stream))?;
            let mut ref_down = DeviceBuf::<f32>::alloc(2 * d)?;
            gpu::nano_moe_expert_dot_f32(
                &q8_t, &table_dev, &ids_t, &mut ref_down, 2, d, down_blocks,
                down_info.dtype.to_u32(), down_info.dtype.type_size_bytes(), up_bytes, down_blocks, n_expert, Some(&stream),
            )?;
            let rd = ref_down.to_vec(Some(&stream))?;
            for k in 0..2 * d {
                down_max = down_max.max((rd[k] - g_down_host[t * 2 * d + k]).abs());
            }
        }
        println!(
            "[grouped] layer={il:2} up={:?} max_abs={up_max:.6e} | down={:?} max_abs={down_max:.6e}",
            up_info.dtype, down_info.dtype
        );
        if up_max != 0.0 || down_max != 0.0 {
            return Err(format!(
                "layer {il} grouped dot mismatch: up_max={up_max} down_max={down_max}"
            ));
        }
    }

    // 3. Compare full moe_layer_verify vs 4x moe_layer on the first MoE layer.
    let mut model = NanoFullModel::from_cpu(
        cpu,
        5000,
        64,
        WarehouseConfig::vram_only(),
        &stream,
    )?;
    let x_sh = make_vec(tokens * e, 0xaaaa_1111_bbbb_2222);
    let x_rt = make_vec(tokens * e, 0xcccc_3333_dddd_4444);
    let x_sh_dev = DeviceBuf::from_slice(&x_sh, Some(&stream))?;
    let x_rt_dev = DeviceBuf::from_slice(&x_rt, Some(&stream))?;
    let batch_out = model
        .moe
        .moe_layer_verify(&model.gpu, first_moe, &x_sh_dev, &x_rt_dev, tokens, &stream)?
        .to_vec(Some(&stream))?;
    let mut seq_out = Vec::with_capacity(tokens * e);
    for t in 0..tokens {
        let s_t = DeviceBuf::from_slice(&x_sh[t * e..(t + 1) * e], Some(&stream))?;
        let r_t = DeviceBuf::from_slice(&x_rt[t * e..(t + 1) * e], Some(&stream))?;
        let o_t = model
            .moe
            .moe_layer(&model.gpu, first_moe, &s_t, &r_t, &stream, None)?
            .to_vec(Some(&stream))?;
        seq_out.extend_from_slice(&o_t);
    }
    let mut moe_max = 0.0f32;
    for (a, b) in batch_out.iter().zip(seq_out.iter()) {
        moe_max = moe_max.max((a - b).abs());
    }
    let sh_batch = model
        .gpu
        .shared_expert(first_moe, &x_sh_dev, tokens, true, &stream)?
        .to_vec(Some(&stream))?;
    let mut sh_max = 0.0f32;
    for t in 0..tokens {
        let s_t = DeviceBuf::from_slice(&x_sh[t * e..(t + 1) * e], Some(&stream))?;
        let o_t = model
            .gpu
            .shared_expert(first_moe, &s_t, 1, true, &stream)?
            .to_vec(Some(&stream))?;
        for k in 0..e {
            sh_max = sh_max.max((sh_batch[t * e + k] - o_t[k]).abs());
        }
    }
    println!(
        "[grouped] full moe_layer_verify vs 4x moe_layer (l={first_moe}): max_abs={moe_max:.6e} (shared_expert max_abs={sh_max:.6e})"
    );
    if moe_max != 0.0 || sh_max != 0.0 {
        return Err(format!(
            "moe_layer_verify mismatch: moe_max={moe_max} sh_max={sh_max}"
        ));
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).ok_or(
        "usage: nano_mtp_check mxfp4 --model <mtp.gguf> [--expert N] | verify --model <main.gguf> --tokens TOKENS.json | observe --model <main.gguf> --tokens TOKENS.json | fresh --model <main.gguf> --mtp <mtp.gguf> --tokens TOKENS.json --processed N | heads --model <main.gguf> --mtp <mtp.gguf> [--rows N] | grouped --model <main.gguf>",
    )?;
    if mode == "verify" {
        check_verify(&args)?;
        println!("NANO MTP CHECK PASSED");
        return Ok(());
    }
    if mode == "observe" {
        check_observe(&args)?;
        println!("NANO MTP CHECK PASSED");
        return Ok(());
    }
    if mode == "fresh" {
        check_fresh_mtp(&args)?;
        return Ok(());
    }
    if mode == "heads" {
        check_heads(&args)?;
        return Ok(());
    }
    if mode == "grouped" {
        check_grouped_moe(&args)?;
        println!("NANO MTP CHECK PASSED");
        return Ok(());
    }
    if mode != "mxfp4" {
        return Err(format!("unknown mode `{mode}`"));
    }
    let model = arg(&args, "--model").ok_or("--model is required")?;
    let expert = arg(&args, "--expert")
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --expert: {v}")))
        .transpose()?
        .unwrap_or(0);
    let gguf = GgufFile::open(&model)?;
    let stream = GpuStream::new()?;

    // Up: [d=768] -> [f=4096], relu^2 happens after the up projection.
    let x_up = make_vec(768, 0x1234_5678_9abc_def0);
    check_expert(
        &gguf,
        expert,
        "blk.40.ffn_up_exps.weight",
        &x_up,
        768,
        4096,
        true,
        &stream,
    )?;
    check_multi_down(&gguf, &stream)?;
    // Down: [f=4096] -> [d=768].
    let x_down = make_vec(4096, 0x0fed_cba9_8765_4321);
    check_expert(
        &gguf,
        expert,
        "blk.40.ffn_down_exps.weight",
        &x_down,
        4096,
        768,
        false,
        &stream,
    )?;
    println!("NANO MTP CHECK PASSED");
    Ok(())
}
