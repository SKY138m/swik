//! GPU checks for the engine split: shared workspace across sessions,
//! session-keyed decode/verify graphs, and full logits from prefill/decode/verify.

use std::fs;
use std::path::PathBuf;

use swik::engine::{greedy_decode, pick_one, Model, Out, Select, VerifyBatch};
use swik::gguf::GgufFile;
use swik::glimmer_gpu::{GlimmerGpuModel, GlimmerGpuWorkspace};
use swik::glimmer_model::GlimmerModel;
use swik::gpu::{self, GpuStream};

fn parse_tokens(s: &str) -> Result<Vec<usize>, String> {
    let v: Vec<usize> = s
        .split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse::<usize>().map_err(|e| format!("bad token {x:?}: {e}")))
        .collect::<Result<_, _>>()?;
    if v.is_empty() {
        return Err("empty token list".into());
    }
    Ok(v)
}

fn argmax(v: &[f32]) -> Result<usize, String> {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
        .ok_or_else(|| "empty logits".into())
}

fn token_hash(tokens: &[usize]) -> u64 {
    tokens.iter().fold(0xcbf29ce484222325u64, |h, &t| {
        (h ^ t as u64).wrapping_mul(0x100000001b3)
    })
}

fn logits_as_bytes(logits: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(logits.len() * 4);
    for v in logits {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

struct Cli {
    mode: String,
    model: Option<PathBuf>,
    tokens: Option<Vec<usize>>,
    tokens_a: Option<Vec<usize>>,
    tokens_b: Option<Vec<usize>>,
    expected: Option<PathBuf>,
    chunk: Option<usize>,
    steps: usize,
    tile16: bool,
}

fn parse_cli() -> Result<Cli, String> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or("usage: glimmer_engine_check <logits|shared> ...")?;
    let mut cli = Cli {
        mode,
        model: None,
        tokens: None,
        tokens_a: None,
        tokens_b: None,
        expected: None,
        chunk: None,
        steps: 8,
        tile16: false,
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => cli.model = Some(PathBuf::from(args.next().ok_or("missing --model value")?)),
            "--tokens" => cli.tokens = Some(parse_tokens(&args.next().ok_or("missing --tokens value")?)?),
            "--tokens-a" => cli.tokens_a = Some(parse_tokens(&args.next().ok_or("missing --tokens-a value")?)?),
            "--tokens-b" => cli.tokens_b = Some(parse_tokens(&args.next().ok_or("missing --tokens-b value")?)?),
            "--expected" => cli.expected = Some(PathBuf::from(args.next().ok_or("missing --expected value")?)),
            "--chunk" => cli.chunk = Some(args.next().ok_or("missing --chunk value")?.parse().map_err(|e| format!("bad --chunk: {e}"))?),
            "--steps" => cli.steps = args.next().ok_or("missing --steps value")?.parse().map_err(|e| format!("bad --steps: {e}"))?,
            "--tile16" => cli.tile16 = true,
            other => return Err(format!("unknown arg: {other}")),
        }
    }
    Ok(cli)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_cli()?;
    let model_path = cli.model.clone().ok_or("missing --model")?;
    let gguf = GgufFile::open(&model_path)?;
    let _dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    let model = GlimmerGpuModel::load_with_tile16(&gguf, cli.tile16, &stream)?;
    let n_vocab = model.cfg.n_vocab;

    match cli.mode.as_str() {
        "logits" => {
            let tokens = cli.tokens.clone().ok_or("logits mode needs --tokens")?;
            let chunk = cli.chunk.unwrap_or(tokens.len()).max(1);
            let max_batch = chunk.max(16);
            let max_seq = tokens.len() + 64;
            let workspace = GlimmerGpuWorkspace::new(&model.cfg, max_batch)?;
            let mut engine = GlimmerModel::new(&model, &stream, chunk, workspace);
            let mut a = engine.new_session(max_seq)?;
            let mut b = engine.new_session(max_seq)?;

            let out = engine.prefill(&mut a, &tokens, Select::Logits)?;
            let logits = match out {
                Out::Logits(v) => v,
                _ => return Err("prefill did not return logits".into()),
            };
            if logits.len() != n_vocab {
                return Err(format!("prefill logits len {} != n_vocab {n_vocab}", logits.len()).into());
            }
            if let Some(ref path) = cli.expected {
                let expected = fs::read(path)?;
                let got = logits_as_bytes(&logits);
                let equal = expected == got;
                println!("[logits] expected_bitwise_equal={equal} expected_bytes={} got_bytes={}", expected.len(), got.len());
                if !equal {
                    return Err(format!("prefill logits differ from {}", path.display()).into());
                }
            }
            let top = argmax(&logits)?;
            let greedy_first = pick_one(engine.prefill(&mut b, &tokens, Select::Greedy)?)?;
            println!("[logits] prompt_tokens={} chunk={} tile16={} prefill_top1={} prefill_greedy={}", tokens.len(), chunk, cli.tile16, top, greedy_first);
            if top != greedy_first {
                return Err("prefill logits argmax differs from greedy token".into());
            }

            let dlogits = match engine.decode(&mut a, top, Select::Logits)? {
                Out::Logits(v) => v,
                _ => return Err("decode did not return logits".into()),
            };
            let dtop = argmax(&dlogits)?;
            let dgreedy = pick_one(engine.decode(&mut b, top, Select::Greedy)?)?;
            println!("[logits] decode_top1={} decode_greedy={}", dtop, dgreedy);
            if dtop != dgreedy {
                return Err("decode logits argmax differs from greedy token".into());
            }

            let pos_a = engine.position(&a);
            let pos_b = engine.position(&b);
            if pos_a != pos_b {
                return Err(format!("session positions differ: {pos_a} vs {pos_b}").into());
            }
            let batch: Vec<usize> = (0..16).map(|i| (top + i * 7) % n_vocab).collect();
            let vb = VerifyBatch { tokens: batch.clone(), pos: pos_a, depths: None, masks: None };
            let vouts = engine.verify(&mut a, &vb, Select::Logits)?;
            let vgreedy = engine.verify(&mut b, &vb, Select::Greedy)?;
            if vouts.len() != 16 || vgreedy.len() != 16 {
                return Err("verify row count mismatch".into());
            }
            let mut matched = 0usize;
            for (i, (out, g)) in vouts.iter().zip(vgreedy.iter()).enumerate() {
                let row = match out {
                    Out::Logits(v) => v,
                    _ => return Err(format!("verify row {i} is not logits").into()),
                };
                if row.len() != n_vocab {
                    return Err(format!("verify row {i} len {}", row.len()).into());
                }
                let gid = pick_one(g.clone())?;
                if argmax(row)? == gid {
                    matched += 1;
                }
            }
            println!("[logits] verify_rows=16 top1_matches_greedy={matched} pos={pos_a}");
            if matched != 16 {
                return Err("verify logits argmax differs from greedy ids".into());
            }
        }
        "shared" => {
            let tokens_a = cli.tokens_a.clone().ok_or("shared mode needs --tokens-a")?;
            let tokens_b = cli.tokens_b.clone().ok_or("shared mode needs --tokens-b")?;
            let chunk = cli.chunk.unwrap_or(tokens_a.len().max(tokens_b.len())).max(1);
            let max_batch = chunk.max(16);
            let max_seq = tokens_a.len().max(tokens_b.len()) + cli.steps + 64;
            let workspace = GlimmerGpuWorkspace::new(&model.cfg, max_batch)?;
            let mut engine = GlimmerModel::new(&model, &stream, chunk, workspace);
            let steps = cli.steps;

            if cli.tile16 {
                // m=16 verify uses a captured HIP graph that embeds KV pointers.
                let mut b1 = engine.new_session(max_seq)?;
                let mut a1 = engine.new_session(max_seq)?;
                let mut b2 = engine.new_session(max_seq)?;
                let mut a2 = engine.new_session(max_seq)?;
                let batch: Vec<usize> = (0..16).map(|i| (589 + i * 13) % n_vocab).collect();

                let prefill_b = |eng: &mut GlimmerModel<'_, '_>, s: &mut swik::glimmer_gpu::GlimmerGpuSession| -> Result<(), String> {
                    let _ = eng.prefill(s, &tokens_b, Select::Greedy)?;
                    Ok(())
                };
                let prefill_a = |eng: &mut GlimmerModel<'_, '_>, s: &mut swik::glimmer_gpu::GlimmerGpuSession| -> Result<(), String> {
                    let _ = eng.prefill(s, &tokens_a, Select::Greedy)?;
                    Ok(())
                };
                let verify_ids = |eng: &mut GlimmerModel<'_, '_>, s: &mut swik::glimmer_gpu::GlimmerGpuSession, pos: usize| -> Result<Vec<usize>, String> {
                    let vb = VerifyBatch { tokens: batch.clone(), pos, depths: None, masks: None };
                    let outs = eng.verify(s, &vb, Select::Greedy)?;
                    outs.into_iter().map(pick_one).collect()
                };

                prefill_b(&mut engine, &mut b1)?;
                let pos_b = engine.position(&b1);
                let ids_b_ref = verify_ids(&mut engine, &mut b1, pos_b)?;

                prefill_a(&mut engine, &mut a1)?;
                let pos_a = engine.position(&a1);
                let ids_a = verify_ids(&mut engine, &mut a1, pos_a)?;

                prefill_b(&mut engine, &mut b2)?;
                let ids_b_after = verify_ids(&mut engine, &mut b2, pos_b)?;

                prefill_a(&mut engine, &mut a2)?;
                let ids_a_after = verify_ids(&mut engine, &mut a2, pos_a)?;

                println!(
                    "[shared] verify tile16=true b_ref={:#x} a={:#x} b_after={:#x} a_after={:#x}",
                    token_hash(&ids_b_ref),
                    token_hash(&ids_a),
                    token_hash(&ids_b_after),
                    token_hash(&ids_a_after)
                );
                if ids_b_ref == ids_a {
                    return Err("different prompts produced identical verify ids; prompt choice cannot test session keys".into());
                }
                if ids_b_after != ids_b_ref {
                    return Err("session B verify result changed after session A ran".into());
                }
                if ids_a_after != ids_a {
                    return Err("session A verify result changed after session B ran".into());
                }
            } else {
                // Decode uses the captured decode graph.  Run B first, then A,
                // then a fresh B and A; the results must depend only on the
                // session, not on which graph was captured last.
                let mut b1 = engine.new_session(max_seq)?;
                let first_b = pick_one(engine.prefill(&mut b1, &tokens_b, Select::Greedy)?)?;
                let toks_b_ref = greedy_decode(&mut engine, &mut b1, first_b, steps + 1, |_| false, |_| {})?;

                let mut a1 = engine.new_session(max_seq)?;
                let first_a = pick_one(engine.prefill(&mut a1, &tokens_a, Select::Greedy)?)?;
                let toks_a = greedy_decode(&mut engine, &mut a1, first_a, steps + 1, |_| false, |_| {})?;

                let mut b2 = engine.new_session(max_seq)?;
                let first_b2 = pick_one(engine.prefill(&mut b2, &tokens_b, Select::Greedy)?)?;
                let toks_b_after = greedy_decode(&mut engine, &mut b2, first_b2, steps + 1, |_| false, |_| {})?;

                let mut a2 = engine.new_session(max_seq)?;
                let first_a2 = pick_one(engine.prefill(&mut a2, &tokens_a, Select::Greedy)?)?;
                let toks_a_after = greedy_decode(&mut engine, &mut a2, first_a2, steps + 1, |_| false, |_| {})?;

                println!(
                    "[shared] decode tile16=false b_ref={:#x}({} tokens) a={:#x}({}) b_after={:#x}({}) a_after={:#x}({})",
                    token_hash(&toks_b_ref),
                    toks_b_ref.len(),
                    token_hash(&toks_a),
                    toks_a.len(),
                    token_hash(&toks_b_after),
                    toks_b_after.len(),
                    token_hash(&toks_a_after),
                    toks_a_after.len()
                );
                if toks_b_ref == toks_a {
                    return Err("different prompts produced identical decode ids; prompt choice cannot test session keys".into());
                }
                if toks_b_after != toks_b_ref {
                    return Err("session B decode result changed after session A ran".into());
                }
                if toks_a_after != toks_a {
                    return Err("session A decode result changed after session B ran".into());
                }
            }
            println!("[shared] workspace shared across sessions and results stable");
        }
        other => return Err(format!("unknown mode: {other}").into()),
    }
    Ok(())
}
