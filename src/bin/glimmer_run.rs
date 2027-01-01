//! Glimmer 1.5 30B GPU runner & verification CLI.
//!
//! Supports exact `--tokens <id,id,...>`, `--max-layers <L>`, `--dump-logits <file>`,
//! `--dump-x <file>`, and greedy generation (`--max-tokens <N>`).

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use swik::dflash::{DFlashModel, DFlashState};
use swik::gguf::GgufFile;
use swik::engine::{greedy_decode, pick_one, spec_decode, Architecture, Model, Select};
use swik::glimmer_gpu::{GlimmerGpuModel, GlimmerGpuWorkspace};
use swik::glimmer_model::GlimmerModel;
use swik::glimmer_spec::{DFlashRuntime, GlimmerDrafter};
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
    let mut tf_dump: Option<PathBuf> = None;
    let mut tf_prefix: usize = 0;
    let mut tf_width: usize = 16;
    let mut prefill_chunk: usize = 3072;
    let mut do_profile = false;
    let mut draft_path: Option<PathBuf> = None;
    let mut draft_k: usize = 31;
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
            "--tf-dump" => {
                tf_dump = Some(PathBuf::from(args.next().ok_or("missing --tf-dump")?));
            }
            "--tf-prefix" => {
                tf_prefix = args.next().ok_or("missing --tf-prefix")?.parse()?;
            }
            "--tf-width" => {
                tf_width = args.next().ok_or("missing --tf-width")?.parse()?;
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
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    Architecture::from_name(arch)?;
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
    let use_tile16 = (draft_path.is_some() || use_suffix || (tf_dump.is_some() && tf_width > 1))
        && std::env::var_os("SWIK_VERIFY_Q8_1").is_none();
    let model = GlimmerGpuModel::load_with_tile16(&gguf, use_tile16, &stream)?;
    let max_seq = tokens.len() + max_tokens + 64;
    let prefill_len = if tf_dump.is_some() && tf_prefix > 0 && tf_prefix < tokens.len() {
        tf_prefix
    } else {
        tokens.len()
    };
    let chunk = prefill_chunk.min(prefill_len).max(1);

    let mut dflash: Option<DFlashRuntime> = if let Some(ref dp) = draft_path {
        let t_df = Instant::now();
        let df_gguf = GgufFile::open(dp)?;
        let df_model = DFlashModel::load(&df_gguf, &model, &stream)?;
        let df_state = DFlashState::new(&df_model.cfg, model.cfg.n_vocab, max_seq)?;
        let tap_cap = chunk.max(32) * df_model.cfg.target_layers.len() * model.cfg.n_embd;
        let taps = DeviceBuf::<f32>::alloc(tap_cap)?;
        eprintln!(
            "[glimmer_run] loaded DFlash-2 ({} layers, k={}) in {:.2}s",
            df_model.cfg.n_layer,
            draft_k,
            t_df.elapsed().as_secs_f32()
        );
        Some(DFlashRuntime { model: df_model, state: df_state, taps })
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

    // The model adapter owns the workspace; each use creates only a session.
    let workspace = GlimmerGpuWorkspace::new(&model.cfg, chunk.max(32))?;
    let mut engine = GlimmerModel::new(&model, &stream, chunk, workspace);
    let mut session = engine.new_session(max_seq)?;
    let use_spec = dflash.is_some() || use_suffix;

    // Prefill.  The normal greedy path goes through the model-independent
    // Model trait; profiling and tap/dump paths keep the GPU-specific calls.
    let use_generic = !use_spec && !do_profile && tf_dump.is_none()
        && dump_x.is_none() && dump_all_top1.is_none() && max_layers.is_none()
        && dump_logits.is_none();
    let t_pre = Instant::now();
    let mut pos = 0usize;
    let mut first_next = 0usize;
    if use_generic {
        let out = engine.prefill(&mut session, &tokens[..prefill_len], Select::Greedy)?;
        first_next = pick_one(out)?;
        pos = prefill_len;
    } else {
        while pos < prefill_len {
            let end = (pos + chunk).min(prefill_len);
            let is_last = end == prefill_len;
            if let Some(ref mut df) = dflash {
                let tap_layers = df.model.cfg.target_layers.clone();
                if let Some(tok) = engine.forward_chunk(
                    &mut session,
                    &tokens[pos..end],
                    pos,
                    is_last && max_layers.is_none(),
                    max_layers,
                    Some((&mut df.taps, &tap_layers)),
                )? {
                    first_next = tok;
                }
                df.model.ingest_taps(&df.taps, end - pos, pos, &mut df.state, &stream)?;
            } else if let Some(tok) = engine.forward_chunk(
                &mut session,
                &tokens[pos..end],
                pos,
                is_last && max_layers.is_none(),
                max_layers,
                None,
            )? {
                first_next = tok;
            }
            pos = end;
        }
        session.pos = prefill_len;
    }
    let pre_s = t_pre.elapsed().as_secs_f32();
    eprintln!(
        "[glimmer prefill] {} tokens in {:.3}s ({:.1} tok/s)",
        prefill_len,
        pre_s,
        prefill_len as f32 / pre_s.max(1e-6)
    );

    if let Some(ref tf_path) = tf_dump {
        let n_vocab = model.cfg.n_vocab;
        let lscale = model.cfg.logit_scale;
        let scap = model.cfg.logit_softcap;
        let mut f = File::create(tf_path)?;
        let mut n_dumped = 0usize;
        let mut off = prefill_len;
        let mut row_buf = vec![0.0f32; n_vocab];
        while off < tokens.len() {
            if tf_width <= 1 {
                let _ = model.forward_batch(&tokens[off..off + 1], pos, &mut engine.run(&mut session), &stream, true, None)?;
                let raw = engine.work.logits.to_vec(Some(&stream))?;
                for i in 0..n_vocab {
                    let v = raw[i];
                    row_buf[i] = if scap > 0.0 {
                        scap * ((v * lscale) / scap).tanh()
                    } else {
                        v * lscale
                    };
                }
                let bytes = unsafe {
                    std::slice::from_raw_parts(row_buf.as_ptr() as *const u8, n_vocab * 4)
                };
                f.write_all(bytes)?;
                pos += 1;
                off += 1;
                n_dumped += 1;
            } else {
                let m = (tokens.len() - off).min(tf_width.min(32));
                let depths: Vec<i32> = (0..m as i32).collect();
                let masks: Vec<i32> = (0..m).map(|i| {
                    if i == 31 { -1i32 } else { ((1u32 << (i + 1)) - 1) as i32 }
                }).collect();
                let _ = model.forward_verify_tree(
                    &tokens[off..off + m],
                    &depths,
                    &masks,
                    pos,
                    &mut engine.run(&mut session),
                    &stream,
                    None,
                )?;
                let all_raw = engine.work.verify_logits.to_vec(Some(&stream))?;
                for r in 0..m {
                    let raw = &all_raw[r * n_vocab..(r + 1) * n_vocab];
                    for i in 0..n_vocab {
                        let v = raw[i];
                        row_buf[i] = if scap > 0.0 {
                            scap * ((v * lscale) / scap).tanh()
                        } else {
                            v * lscale
                        };
                    }
                    let bytes = unsafe {
                        std::slice::from_raw_parts(row_buf.as_ptr() as *const u8, n_vocab * 4)
                    };
                    f.write_all(bytes)?;
                }
                pos += m;
                off += m;
                n_dumped += m;
            }
        }
        eprintln!(
            "[glimmer tf_dump] dumped {} positions (width={}, n_vocab={}) to {}",
            n_dumped,
            tf_width,
            n_vocab,
            tf_path.display()
        );
        return Ok(());
    }

    if let Some(ref xp) = dump_x {
        let x_vec = engine.work.x.to_vec(Some(&stream))?;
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
        let x_vec = engine.work.x.to_vec(Some(&stream))?;
        let mut ids = Vec::with_capacity(m_tot);
        for i in 0..m_tot {
            gpu::copy_prefix_h2d(&mut engine.work.last_x_buf, &x_vec[i * n_embd..(i + 1) * n_embd], Some(&stream))?;
            gpu::rms_norm_f32(
                &engine.work.last_x_buf,
                &model.output_norm,
                &mut engine.work.last_norm_buf,
                1,
                n_embd,
                model.cfg.rms_eps,
                Some(&stream),
            )?;
            gpu::matmul_quant_f32(
                &engine.work.last_norm_buf,
                &model.output_weight.data,
                &mut engine.work.logits,
                model.output_weight.exec_type,
                1,
                model.output_weight.rows,
                model.output_weight.cols,
                Some(&stream),
            )?;
            gpu::argmax_f32(&engine.work.logits, &mut engine.work.next_token_idx, Some(&stream))?;
            let id = engine.work.next_token_idx.to_vec(Some(&stream))?[0];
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
        let logits = engine.work.logits.to_vec(Some(&stream))?;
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
            model.profile_verify16_step(first_next, pos, &mut engine.run(&mut session), &stream)?;
        } else {
            model.profile_decode_step(first_next, pos, &mut engine.run(&mut session), &stream)?;
        }
        return Ok(());
    }

    let mut generated = Vec::with_capacity(max_tokens);
    if max_tokens > 0 {
        generated.push(first_next);
        let t_dec = Instant::now();
        if use_spec {
            let spec_prof = std::env::var("SWIK_SPEC_PROF").is_ok();
            let teacher_force: Option<Vec<usize>> = std::env::var("SWIK_TEACHER_FORCE").ok().map(|s| {
                s.split(',').filter_map(|p| p.trim().parse::<usize>().ok()).collect()
            });
            let mut drafter =
                GlimmerDrafter::new(&tokens, use_suffix, dflash.take(), teacher_force, spec_prof);
            let (toks, stats) = spec_decode(
                &mut engine,
                &mut session,
                &mut drafter,
                first_next,
                max_tokens,
                draft_k,
                no_tree,
                |t| is_eos(t),
                |_| {},
            )?;
            generated = toks;
            let dec_s = t_dec.elapsed().as_secs_f32();
            if generated.len() > 1 {
                let avg_mtp = if stats.rounds > 0 {
                    (stats.accepted + stats.rounds) as f32 / stats.rounds as f32
                } else {
                    1.0
                };
                drafter.print_teacher_force(&stats, generated.len());
                eprintln!(
                    "[glimmer decode] {} tokens in {:.3}s ({:.2} tok/s) [spec: rounds={}, suffix={}, acc={}/{}, mtp={:.2}]",
                    generated.len() - 1,
                    dec_s,
                    (generated.len() - 1) as f32 / dec_s.max(1e-6),
                    stats.rounds,
                    drafter.suffix_rounds(),
                    stats.accepted,
                    stats.drafted,
                    avg_mtp
                );
                drafter.print_profile(&stats);
            }
        } else if use_generic {
            generated = greedy_decode(
                &mut engine,
                &mut session,
                first_next,
                max_tokens,
                |t| is_eos(t),
                |_| {},
            )?;
            let dec_s = t_dec.elapsed().as_secs_f32();
            if generated.len() > 1 {
                eprintln!(
                    "[glimmer decode] {} tokens in {:.3}s ({:.2} tok/s)",
                    generated.len() - 1,
                    dec_s,
                    (generated.len() - 1) as f32 / dec_s.max(1e-6)
                );
            }
        } else {
            // Debug-dump paths (--dump-x/--dump-logits) keep the old loop.
            let mut cur = first_next;
            for _ in 1..max_tokens {
                cur = engine
                    .forward_chunk(&mut session, &[cur], pos, true, None, None)?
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
