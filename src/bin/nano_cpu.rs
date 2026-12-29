//! Slow CPU reference runner for NemoChonk.
//!
//! Reads a token list written by the llama.cpp reference harness, evaluates
//! the tokens one at a time, optionally writes SWIKLOG1 logits and captures
//! the per-layer intermediates at one target position.

use std::path::PathBuf;
use std::time::Instant;

use serde_json::Value;

use swik::nano::cpu::{
    write_capture, write_capture_parts, write_swiklog1, NanoCapture, NanoCpuModel, NanoCpuState,
};

fn usage() -> &'static str {
    "nano_cpu: slow CPU reference for NemoChonk

Usage:
  nano_cpu -m <model.gguf> --tokens <tokens.json> [options]

Options:
  -m, --model <path>       Main NemoChonk GGUF (not the MTP file)
      --tokens <path>      JSON with all_tokens (and optionally prompt_tokens,
                           answer_tokens) written by the reference harness
      --logits-out <path>  Write SWIKLOG1 logits for positions >= --logits-from
      --logits-from <n>    First position whose output logits are computed
                           (default: 0; earlier rows are written as NaN)
      --capture-at <pos>   Capture this 0-based token position
      --capture-dir <dir>  Directory for the capture and manifest.tsv
      --capture-parts      With --capture-at, also write the extra attention,
                           MoE and FFN intermediates (appended to manifest.tsv)
      --capture-gdp        With --capture-at, also write GDP projections,
                           normalized inputs, state read-out and the GDP state
                           and conv tail at the capture position.  Implies
                           --capture-parts and appends GDP rows to manifest.tsv.
      --capture-sparse     With --capture-at, also write the sparse-attention
                           q/k/v, indexer keys, indexer q/weights/scores,
                           selected-cell indices and attention output.  Implies
                           --capture-parts and appends sparse rows to manifest.tsv.
      --no-logits          Do not compute output logits (even if --logits-out
                           is absent)
  -h, --help               Show this help

Every token is evaluated in order by the same forward_token loop.  There is no
batch path; a multiple-token input is a sequence of one-token steps."
}

fn json_u32_array(value: &Value, key: &str) -> Result<Vec<u32>, String> {
    let arr = value
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("tokens file is missing integer array `{key}`"))?;
    arr.iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| format!("tokens file has a non-u32 value in `{key}`"))
        })
        .collect()
}

fn read_tokens(path: &PathBuf) -> Result<(Vec<u32>, Option<Vec<u32>>, Option<Vec<u32>>), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read tokens file {}: {e}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| format!("failed to parse tokens file {}: {e}", path.display()))?;
    let prompt = match value.get("prompt_tokens") {
        Some(_) => Some(json_u32_array(&value, "prompt_tokens")?),
        None => None,
    };
    let answer = match value.get("answer_tokens") {
        Some(_) => Some(json_u32_array(&value, "answer_tokens")?),
        None => None,
    };
    let all = match value.get("all_tokens") {
        Some(_) => json_u32_array(&value, "all_tokens")?,
        None => {
            let mut v = prompt
                .clone()
                .ok_or_else(|| "tokens file has neither `all_tokens` nor `prompt_tokens`".to_string())?;
            v.extend_from_slice(
                answer
                    .as_deref()
                    .ok_or_else(|| "tokens file has no `answer_tokens`".to_string())?,
            );
            v
        }
    };
    Ok((all, prompt, answer))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut model: Option<PathBuf> = None;
    let mut tokens_path: Option<PathBuf> = None;
    let mut logits_out: Option<PathBuf> = None;
    let mut logits_from: usize = 0;
    let mut capture_at: Option<usize> = None;
    let mut capture_dir: Option<PathBuf> = None;
    let mut capture_parts = false;
    let mut capture_gdp = false;
    let mut capture_sparse = false;
    let mut no_logits = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            "-m" | "--model" => {
                model = Some(PathBuf::from(
                    args.next().ok_or("missing value for --model")?,
                ));
            }
            "--tokens" => {
                tokens_path = Some(PathBuf::from(
                    args.next().ok_or("missing value for --tokens")?,
                ));
            }
            "--logits-out" => {
                logits_out = Some(PathBuf::from(
                    args.next().ok_or("missing value for --logits-out")?,
                ));
            }
            "--logits-from" => {
                logits_from = args
                    .next()
                    .ok_or("missing value for --logits-from")?
                    .parse()
                    .map_err(|_| "invalid --logits-from value")?;
            }
            "--capture-at" => {
                capture_at = Some(
                    args.next()
                        .ok_or("missing value for --capture-at")?
                        .parse()
                        .map_err(|_| "invalid --capture-at value")?,
                );
            }
            "--capture-dir" => {
                capture_dir = Some(PathBuf::from(
                    args.next().ok_or("missing value for --capture-dir")?,
                ));
            }
            "--capture-parts" => capture_parts = true,
            "--capture-gdp" => capture_gdp = true,
            "--capture-sparse" => capture_sparse = true,
            "--no-logits" => no_logits = true,
            other => return Err(format!("unknown argument `{other}` (try --help)")),
        }
    }

    let model = model.ok_or("missing --model")?;
    let tokens_path = tokens_path.ok_or("missing --tokens")?;
    if no_logits {
        logits_out = None;
    }
    if logits_out.is_none() && capture_at.is_none() {
        return Err("nothing to do: pass --logits-out and/or --capture-at".to_string());
    }
    if capture_at.is_some() != capture_dir.is_some() {
        return Err("--capture-at and --capture-dir must be used together".to_string());
    }
    if capture_parts && capture_at.is_none() {
        return Err("--capture-parts requires --capture-at and --capture-dir".to_string());
    }
    if capture_gdp {
        if capture_at.is_none() {
            return Err("--capture-gdp requires --capture-at and --capture-dir".to_string());
        }
        capture_parts = true;
    }
    if capture_sparse {
        if capture_at.is_none() {
            return Err("--capture-sparse requires --capture-at and --capture-dir".to_string());
        }
        capture_parts = true;
    }

    let (all_tokens, prompt_tokens, answer_tokens) = read_tokens(&tokens_path)?;
    if all_tokens.is_empty() {
        return Err("tokens file contains no tokens".to_string());
    }
    if let Some(p) = capture_at {
        if p >= all_tokens.len() {
            return Err(format!(
                "--capture-at {p} is outside the {} tokens",
                all_tokens.len()
            ));
        }
    }

    let t0 = Instant::now();
    let model = NanoCpuModel::open(&model)?;
    eprintln!(
        "[nano_cpu] loaded {} layers, embd {}, vocab {} in {:.2}s",
        model.cfg.n_layer,
        model.cfg.n_embd,
        model.cfg.n_vocab,
        t0.elapsed().as_secs_f64()
    );
    if let (Some(p), Some(a)) = (&prompt_tokens, &answer_tokens) {
        eprintln!(
            "[nano_cpu] {} prompt tokens, {} answer tokens, {} total",
            p.len(),
            a.len(),
            all_tokens.len()
        );
    }

    let mut state: NanoCpuState = model.new_state();
    let mut capture = if capture_at.is_some() {
        Some(if capture_parts {
            NanoCapture::new_with_parts(model.cfg.n_layer)
        } else {
            NanoCapture::new(model.cfg.n_layer)
        })
    } else {
        None
    };
    if capture_gdp {
        let cap = capture
            .as_mut()
            .ok_or("internal error: capture was not created")?;
        cap.gdp = true;
    }
    if capture_sparse {
        let cap = capture
            .as_mut()
            .ok_or("internal error: capture was not created")?;
        cap.sparse = true;
    }
    let mut rows: Vec<Option<Vec<f32>>> = Vec::with_capacity(all_tokens.len());
    let t1 = Instant::now();
    for (pos, &token) in all_tokens.iter().enumerate() {
        let want_capture = capture_at == Some(pos);
        let want_logits = logits_out.is_some() && pos >= logits_from;
        let cap = if want_capture {
            capture.as_mut()
        } else {
            None
        };
        let logits = model.forward_token(&mut state, token, cap, want_logits)?;
        if logits_out.is_some() {
            rows.push(if want_logits { logits } else { None });
        }
        eprintln!(
            "[nano_cpu] {}/{} token {} pos {} {:.2}s",
            pos + 1,
            all_tokens.len(),
            token,
            pos,
            t1.elapsed().as_secs_f64()
        );
    }
    eprintln!(
        "[nano_cpu] forward done in {:.2}s",
        t1.elapsed().as_secs_f64()
    );

    if let Some(path) = logits_out {
        write_swiklog1(&path, &all_tokens, model.cfg.n_vocab, &rows)?;
        eprintln!("[nano_cpu] wrote {}", path.display());
    }
    if let (Some(pos), Some(dir)) = (capture_at, capture_dir) {
        let cap = capture
            .as_ref()
            .ok_or("internal error: capture was not created")?;
        if capture_parts {
            write_capture_parts(&dir, cap, &model.cfg)?;
        } else {
            write_capture(&dir, cap, &model.cfg)?;
        }
        eprintln!(
            "[nano_cpu] capture at position {pos} written to {}",
            dir.display()
        );
    }
    Ok(())
}
