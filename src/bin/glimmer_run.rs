//! Glimmer 1.5 30B GPU runner & verification CLI.
//!
//! Supports exact `--tokens <id,id,...>`, `--max-layers <L>`, `--dump-logits <file>`,
//! `--dump-x <file>`, and greedy generation (`--max-tokens <N>`).

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use swik::dflash::{DFlashModel, DFlashState, SuffixDrafter};
use swik::gguf::GgufFile;
use swik::glimmer_gpu::{GlimmerGpuModel, GlimmerGpuState};
use swik::gpu::{self, DeviceBuf, GpuStream};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut model_path: Option<PathBuf> = None;
    let mut tokens: Vec<usize> = vec![200000, 9906]; // BOS + "Hello" fallback
    let mut max_tokens: usize = 1;
    let mut max_layers: Option<usize> = None;
    let mut dump_logits: Option<PathBuf> = None;
    let mut dump_x: Option<PathBuf> = None;
    let mut dump_all_top1: Option<PathBuf> = None;
    let mut prefill_chunk: usize = 3072;
    let mut do_profile = false;
    let mut draft_path: Option<PathBuf> = None;
    let mut draft_k: usize = 15;
    let mut use_suffix = false;
    let mut stop_eos = false;
    let mut no_tree = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-m" | "--model" => model_path = Some(PathBuf::from(args.next().ok_or("missing --model")?)),
            "--tokens" => {
                let raw = args.next().ok_or("missing --tokens")?;
                tokens = raw
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "-n" | "--max-tokens" => {
                max_tokens = args.next().ok_or("missing --max-tokens")?.parse()?;
            }
            "--max-layers" => {
                max_layers = Some(args.next().ok_or("missing --max-layers")?.parse()?);
            }
            "--prefill-chunk" => {
                prefill_chunk = args.next().ok_or("missing --prefill-chunk")?.parse()?;
            }
            "--dump-logits" => {
                dump_logits = Some(PathBuf::from(args.next().ok_or("missing --dump-logits")?));
            }
            "--dump-x" => {
                dump_x = Some(PathBuf::from(args.next().ok_or("missing --dump-x")?));
            }
            "--dump-all-top1" => {
                dump_all_top1 = Some(PathBuf::from(args.next().ok_or("missing --dump-all-top1")?));
            }
            "--profile" => {
                do_profile = true;
            }
            "--draft" => {
                draft_path = Some(PathBuf::from(args.next().ok_or("missing --draft")?));
            }
            "--draft-k" => {
                draft_k = args.next().ok_or("missing --draft-k")?.parse()?;
            }
            "--suffix" => {
                use_suffix = true;
            }
            "--stop-eos" => {
                stop_eos = true;
            }
            "--no-tree" => {
                no_tree = true;
            }
            other => return Err(format!("unknown arg: {other}").into()),
        }
    }

    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    let t_load = Instant::now();
    let model_path = model_path.ok_or("missing required --model <path.gguf>")?;
    let gguf = GgufFile::open(&model_path)?;
    let mut eos_ids: Vec<usize> = Vec::new();
    if stop_eos {
        for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
            if let Ok(id) = gguf.get_usize(key) {
                if !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }
        }
        if eos_ids.is_empty() {
            eos_ids.extend_from_slice(&[200_001, 200_008]);
        }
    }
    let is_eos = |tok: usize| -> bool { stop_eos && eos_ids.contains(&tok) };
    let use_tile16 = (draft_path.is_some() || use_suffix) && std::env::var_os("SWIK_VERIFY_Q8_1").is_none();
    let model = GlimmerGpuModel::load_with_tile16(&gguf, use_tile16, &stream)?;
    let max_seq = tokens.len() + max_tokens + 32;
    let chunk = prefill_chunk.min(tokens.len()).max(1);
    let mut state = GlimmerGpuState::new(&model.cfg, max_seq, chunk.max(16))?;

    let mut dflash: Option<(DFlashModel, DFlashState, DeviceBuf<f32>)> = if let Some(ref dp) = draft_path {
        let t_df = Instant::now();
        let df_gguf = GgufFile::open(dp)?;
        let df_model = DFlashModel::load(&df_gguf, &model, &stream)?;
        let df_state = DFlashState::new(&df_model.cfg, model.cfg.n_vocab, max_seq)?;
        let tap_cap = chunk.max(16) * df_model.cfg.target_layers.len() * model.cfg.n_embd;
        let taps_buf = DeviceBuf::<f32>::alloc(tap_cap)?;
        eprintln!(
            "[glimmer_run] loaded DFlash-2 ({} layers, k={}) in {:.2}s",
            df_model.cfg.n_layer,
            draft_k,
            t_df.elapsed().as_secs_f32()
        );
        Some((df_model, df_state, taps_buf))
    } else {
        None
    };

    eprintln!(
        "[glimmer_run] {} ({}) loaded {} layers in {:.2}s (token_embd in host RAM, n_embd={}, n_vocab={})",
        dev.name,
        dev.arch,
        model.cfg.n_layer,
        t_load.elapsed().as_secs_f32(),
        model.cfg.n_embd,
        model.cfg.n_vocab
    );

    // Prefill
    let t_pre = Instant::now();
    let mut pos = 0usize;
    let mut first_next = 0usize;
    while pos < tokens.len() {
        let end = (pos + chunk).min(tokens.len());
        let is_last = end == tokens.len();
        if let Some((ref df_model, ref mut df_state, ref mut taps_buf)) = dflash {
            let tap_layers = df_model.cfg.target_layers.clone();
            if let Some(tok) = model.forward_batch_with_taps(
                &tokens[pos..end],
                pos,
                &mut state,
                &stream,
                is_last && max_layers.is_none(),
                max_layers,
                Some((taps_buf, &tap_layers)),
            )? {
                first_next = tok;
            }
            df_model.ingest_taps(taps_buf, end - pos, pos, df_state, &stream)?;
        } else if let Some(tok) = model.forward_batch(
            &tokens[pos..end],
            pos,
            &mut state,
            &stream,
            is_last && max_layers.is_none(),
            max_layers,
        )? {
            first_next = tok;
        }
        pos = end;
    }
    let pre_s = t_pre.elapsed().as_secs_f32();
    eprintln!(
        "[glimmer prefill] {} tokens in {:.3}s ({:.1} tok/s)",
        tokens.len(),
        pre_s,
        tokens.len() as f32 / pre_s.max(1e-6)
    );

    if let Some(ref xp) = dump_x {
        let x_vec = state.x.to_vec(Some(&stream))?;
        let last_row = &x_vec[(tokens.len().min(chunk) - 1) * model.cfg.n_embd
            ..tokens.len().min(chunk) * model.cfg.n_embd];
        let mut f = File::create(xp)?;
        for &v in last_row {
            f.write_all(&v.to_le_bytes())?;
        }
        eprintln!("[glimmer_run] dumped x[last] ({} floats) to {}", last_row.len(), xp.display());
    }

    if let Some(ref tp) = dump_all_top1 {
        let m_tot = tokens.len().min(chunk);
        let n_embd = model.cfg.n_embd;
        let x_vec = state.x.to_vec(Some(&stream))?;
        let mut ids = Vec::with_capacity(m_tot);
        for i in 0..m_tot {
            gpu::copy_prefix_h2d(&mut state.last_x_buf, &x_vec[i * n_embd..(i + 1) * n_embd], Some(&stream))?;
            gpu::rms_norm_f32(
                &state.last_x_buf,
                &model.output_norm,
                &mut state.last_norm_buf,
                1,
                n_embd,
                model.cfg.rms_eps,
                Some(&stream),
            )?;
            gpu::matmul_quant_f32(
                &state.last_norm_buf,
                &model.output_weight.data,
                &mut state.logits,
                model.output_weight.exec_type,
                1,
                model.output_weight.rows,
                model.output_weight.cols,
                Some(&stream),
            )?;
            gpu::argmax_f32(&state.logits, &mut state.next_token_idx, Some(&stream))?;
            let id = state.next_token_idx.to_vec(Some(&stream))?[0];
            ids.push(id);
        }
        let mut f = File::create(tp)?;
        for (idx, id) in ids.iter().enumerate() {
            if idx > 0 { write!(f, ",")?; }
            write!(f, "{id}")?;
        }
        eprintln!("[glimmer_run] dumped {m_tot} all-pos top1 IDs to {}", tp.display());
        return Ok(());
    }

    if max_layers.is_some() {
        return Ok(());
    }

    if let Some(ref lp) = dump_logits {
        let logits = state.logits.to_vec(Some(&stream))?;
        let mut f = File::create(lp)?;
        for &v in &logits {
            f.write_all(&v.to_le_bytes())?;
        }
        // Print top-5 logits
        let mut idx: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        idx.sort_by(|a, b| b.1.total_cmp(&a.1));
        eprint!("[glimmer top5]");
        for &(id, val) in idx.iter().take(5) {
            eprint!(" {id}={val:.4}");
        }
        eprintln!();
    }

    if do_profile {
        if std::env::var_os("SWIK_VERIFY_PROF").is_some() {
            model.profile_verify16_step(first_next, pos, &mut state, &stream)?;
        } else {
            model.profile_decode_step(first_next, pos, &mut state, &stream)?;
        }
        return Ok(());
    }

    let mut generated = Vec::with_capacity(max_tokens);
    if max_tokens > 0 {
        generated.push(first_next);
        let t_dec = Instant::now();
        let mut cur = first_next;
        if dflash.is_some() || use_suffix {
            let mut suffix = SuffixDrafter::new(&tokens);
            suffix.push(cur, true);
            let mut rounds = 0usize;
            let mut total_accepted = 0usize;
            let mut total_drafted = 0usize;
            let mut suffix_rounds = 0usize;
            let spec_prof = std::env::var("SWIK_SPEC_PROF").is_ok();
            let teacher_force: Option<Vec<usize>> = std::env::var("SWIK_TEACHER_FORCE").ok().map(|s| {
                s.split(',').filter_map(|p| p.trim().parse::<usize>().ok()).collect()
            });
            let mut tf_idx: usize = 0; // index of `cur` inside teacher_force
            if let Some(ref tf) = teacher_force {
                if !tf.is_empty() {
                    cur = tf[0];
                }
            }
            let mut tf_acc_target = 0usize;
            let mut t_prop_s = 0.0f64;
            let mut t_ver_s = 0.0f64;
            let mut t_ing_s = 0.0f64;

            while generated.len() < max_tokens {
                let rem = max_tokens - generated.len();
                let max_d = rem.saturating_sub(1).min(draft_k).min(15);
                if max_d == 0 {
                    let preds = model.forward_verify_batch(&[cur], pos, &mut state, &stream, None)?;
                    cur = preds[0];
                    generated.push(cur);
                    break;
                }

                // 1. Propose draft tree (default) or linear chain (--no-tree / Suffix / teacher-force)
                let t0 = Instant::now();
                let mut from_suffix = false;
                let use_tree_now = !no_tree && teacher_force.is_none();
                let tree = if use_suffix {
                    if let Some(stoks) = suffix.peek(max_d) {
                        from_suffix = true;
                        suffix_rounds += 1;
                        swik::dflash::DraftTree::from_linear(cur, &stoks)
                    } else if let Some((ref df_model, ref mut df_state, _)) = dflash {
                        suffix.tick_dflash();
                        if use_tree_now {
                            df_model.propose_tree(cur, pos, max_d, &model, df_state, &stream)?
                        } else {
                            let toks = df_model.propose(cur, pos, max_d, &model, df_state, &stream)?;
                            swik::dflash::DraftTree::from_linear(cur, &toks)
                        }
                    } else {
                        swik::dflash::DraftTree::from_linear(cur, &[])
                    }
                } else if let Some((ref df_model, ref mut df_state, _)) = dflash {
                    if use_tree_now {
                        df_model.propose_tree(cur, pos, max_d, &model, df_state, &stream)?
                    } else {
                        let toks = df_model.propose(cur, pos, max_d, &model, df_state, &stream)?;
                        swik::dflash::DraftTree::from_linear(cur, &toks)
                    }
                } else {
                    swik::dflash::DraftTree::from_linear(cur, &[])
                };
                if spec_prof {
                    stream.sync()?;
                    t_prop_s += t0.elapsed().as_secs_f64();
                }

                if tree.tokens.len() <= 1 {
                    // Fallback single-token step
                    if let Some((ref df_model, ref mut df_state, ref mut taps_buf)) = dflash {
                        let tap_layers = df_model.cfg.target_layers.clone();
                        let preds = model.forward_verify_batch(&[cur], pos, &mut state, &stream, Some((taps_buf, &tap_layers)))?;
                        df_model.ingest_taps(taps_buf, 1, pos, df_state, &stream)?;
                        cur = preds[0];
                    } else {
                        cur = model.forward_batch(&[cur], pos, &mut state, &stream, true, None)?.unwrap();
                    }
                    pos += 1;
                    generated.push(cur);
                    suffix.push(cur, true);
                    continue;
                }

                // 2. Verify tree (root + up to 15 tree nodes) in ONE target batch pass!
                let t1 = Instant::now();
                let preds = if let Some((ref df_model, _, ref mut taps_buf)) = dflash {
                    let tap_layers = df_model.cfg.target_layers.clone();
                    model.forward_verify_tree(&tree.tokens, &tree.depths, &tree.masks, pos, &mut state, &stream, Some((taps_buf, &tap_layers)))?
                } else {
                    model.forward_verify_tree(&tree.tokens, &tree.depths, &tree.masks, pos, &mut state, &stream, None)?
                };
                if spec_prof {
                    stream.sync()?;
                    t_ver_s += t1.elapsed().as_secs_f64();
                }

                // 3. Exact lossless greedy tree verification (or teacher-forcing along fixed ground-truth trajectory)
                let (acc_toks, acc_path, bonus_pred) = if let Some(ref tf) = teacher_force {
                    let draft_toks = &tree.tokens[1..];
                    let mut n_acc = 0usize;
                    for i in 0..draft_toks.len() {
                        if tf_idx + 1 + i < tf.len() && draft_toks[i] == tf[tf_idx + 1 + i] {
                            n_acc += 1;
                        } else {
                            break;
                        }
                    }
                    for i in 0..draft_toks.len() {
                        if preds[i] == draft_toks[i] {
                            tf_acc_target += 1;
                        } else {
                            break;
                        }
                    }
                    let path: Vec<i32> = (0..=(n_acc as i32)).collect();
                    (draft_toks[..n_acc].to_vec(), path, preds[n_acc])
                } else {
                    tree.walk_greedy(&preds)
                };
                let n_acc = acc_toks.len();
                let n_commit = n_acc + 1;
                let t2 = Instant::now();
                // Compact KV cache & DFlash taps if the accepted tree path branched away from [0..n_commit)
                model.compact_kv_path(pos, &acc_path, &mut state, &stream)?;
                if let Some((ref df_model, ref mut df_state, ref mut taps_buf)) = dflash {
                    let is_contig = acc_path.iter().enumerate().all(|(k, &s)| s == k as i32);
                    if !is_contig {
                        let tap_row_len = df_model.cfg.target_layers.len() * model.cfg.n_embd;
                        gpu::compact_rows_f32(taps_buf, &acc_path, tap_row_len, Some(&stream))?;
                    }
                    df_model.ingest_taps(taps_buf, n_commit, pos, df_state, &stream)?;
                }
                if spec_prof {
                    stream.sync()?;
                    t_ing_s += t2.elapsed().as_secs_f64();
                }
                if from_suffix {
                    suffix.note_outcome(n_acc);
                }
                rounds += 1;
                total_accepted += n_acc;
                total_drafted += tree.tokens.len() - 1;

                let mut hit_eos = false;
                for &t in &acc_toks {
                    if generated.len() < max_tokens {
                        generated.push(t);
                        suffix.push(t, true);
                        if is_eos(t) {
                            hit_eos = true;
                            break;
                        }
                    }
                }
                let bonus = if let Some(ref tf) = teacher_force {
                    tf_idx += n_commit;
                    if tf_idx < tf.len() { tf[tf_idx] } else { bonus_pred }
                } else {
                    bonus_pred
                };
                if !hit_eos && generated.len() < max_tokens {
                    generated.push(bonus);
                    suffix.push(bonus, true);
                    if is_eos(bonus) {
                        hit_eos = true;
                    }
                }
                cur = bonus;
                pos += n_commit;
                if hit_eos {
                    break;
                }
            }
            let dec_s = t_dec.elapsed().as_secs_f32();
            if generated.len() > 1 {
                let avg_mtp = if rounds > 0 {
                    (total_accepted + rounds) as f32 / rounds as f32
                } else {
                    1.0
                };
                if teacher_force.is_some() {
                    let tgt_mtp = if rounds > 0 { (tf_acc_target + rounds) as f32 / rounds as f32 } else { 1.0 };
                    eprintln!(
                        "[teacher_force] rounds={} gt_acc={}/{} (gt_mtp={:.2}) tgt_acc={}/{} (tgt_mtp={:.2})",
                        rounds, total_accepted, total_drafted, avg_mtp, tf_acc_target, total_drafted, tgt_mtp
                    );
                }
                eprintln!(
                    "[glimmer decode] {} tokens in {:.3}s ({:.2} tok/s) [spec: rounds={}, suffix={}, acc={}/{}, mtp={:.2}]",
                    generated.len() - 1,
                    dec_s,
                    (generated.len() - 1) as f32 / dec_s.max(1e-6),
                    rounds,
                    suffix_rounds,
                    total_accepted,
                    total_drafted,
                    avg_mtp
                );
                if spec_prof && rounds > 0 {
                    let r = rounds as f64;
                    eprintln!(
                        "[spec prof] avg/round: propose={:.2}ms verify={:.2}ms ingest={:.2}ms total={:.2}ms",
                        t_prop_s * 1000.0 / r,
                        t_ver_s * 1000.0 / r,
                        t_ing_s * 1000.0 / r,
                        (t_prop_s + t_ver_s + t_ing_s) * 1000.0 / r,
                    );
                }
            }
        } else {
            for _ in 1..max_tokens {
                cur = model
                    .forward_batch(&[cur], pos, &mut state, &stream, true, None)?
                    .unwrap();
                pos += 1;
                generated.push(cur);
                if is_eos(cur) {
                    break;
                }
            }
            let dec_s = t_dec.elapsed().as_secs_f32();
            if generated.len() > 1 {
                eprintln!(
                    "[glimmer decode] {} tokens in {:.3}s ({:.2} tok/s)",
                    generated.len() - 1,
                    dec_s,
                    (generated.len() - 1) as f32 / dec_s.max(1e-6)
                );
            }
        }
    }

    let tok_str: Vec<String> = generated.iter().map(|t| t.to_string()).collect();
    println!("[generated_tokens] ({}): [{}]", generated.len(), tok_str.join(","));
    Ok(())
}
