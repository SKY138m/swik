//! F32-reference quality evaluator for Glimmer verify paths.
//!
//! Two stages:
//!   verify_eval ref  ...  # build an F32 reference trajectory and prompt KV cache
//!   verify_eval eval ...  # evaluate IU8 / FP16 / Q8_1 / qkvg-fused / F32 verify logits
//!
//! `ref` prefills the prompt in F32, generates a short greedy continuation in F32,
//! saves the prompt-only KV cache, restores it, and records F32 m=16 verify logits
//! for that continuation. `eval` loads the same prompt KV cache into any precision
//! mode and records its m=16 verify logits for the same tokens. Comparing the two
//! logits files isolates the verify step while holding the prompt context fixed.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use swik::gguf::GgufFile;
use swik::glimmer_gpu::{GlimmerGpuModel, GlimmerGpuState};
use swik::gpu::{self, GpuStream};

const KV_MAGIC: &[u8; 8] = b"SWIKKV01";

fn read_tokens(path: &Path) -> Result<Vec<usize>, String> {
    let s = std::fs::read_to_string(path)
        .map_err(|e| format!("read tokens {}: {e}", path.display()))?;
    s.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<usize>().map_err(|e| format!("bad token {t:?}: {e}")))
        .collect()
}

fn write_tokens(path: &Path, tokens: &[usize]) -> Result<(), String> {
    let s = tokens
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(",");
    std::fs::write(path, s).map_err(|e| format!("write tokens {}: {e}", path.display()))
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes())
        .map_err(|e| format!("write u64: {e}"))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("read u64: {e}"))?;
    Ok(u64::from_le_bytes(b))
}

fn write_f32s<W: Write>(w: &mut W, data: &[f32]) -> Result<(), String> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * size_of::<f32>())
    };
    w.write_all(bytes).map_err(|e| format!("write f32s: {e}"))
}

fn read_f32s<R: Read>(r: &mut R, n: usize) -> Result<Vec<f32>, String> {
    let mut v = vec![0.0f32; n];
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * size_of::<f32>())
    };
    r.read_exact(bytes).map_err(|e| format!("read f32s: {e}"))?;
    Ok(v)
}

fn write_logits(path: &Path, data: &[f32]) -> Result<(), String> {
    let mut f = File::create(path)
        .map_err(|e| format!("create logits {}: {e}", path.display()))?;
    write_f32s(&mut f, data)
}

fn write_kv(
    path: &Path,
    state: &GlimmerGpuState,
    stream: &GpuStream,
    max_seq_len: usize,
    kv_dim: usize,
    context_len: usize,
) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("create kv {}: {e}", path.display()))?;
    f.write_all(KV_MAGIC).map_err(|e| format!("write kv magic: {e}"))?;
    write_u64(&mut f, state.session.k_caches.len() as u64)?;
    write_u64(&mut f, max_seq_len as u64)?;
    write_u64(&mut f, kv_dim as u64)?;
    write_u64(&mut f, context_len as u64)?;
    for il in 0..state.session.k_caches.len() {
        let k = state.session.k_caches[il]
            .to_vec(Some(stream))
            .map_err(|e| format!("read k cache: {e}"))?;
        write_f32s(&mut f, &k)?;
        let v = state.session.v_caches[il]
            .to_vec(Some(stream))
            .map_err(|e| format!("read v cache: {e}"))?;
        write_f32s(&mut f, &v)?;
    }
    Ok(())
}

fn read_kv_header(path: &Path) -> Result<(usize, usize, usize, usize), String> {
    let mut f = File::open(path).map_err(|e| format!("open kv {}: {e}", path.display()))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(|e| format!("read kv magic: {e}"))?;
    if &magic != KV_MAGIC {
        return Err(format!("bad kv magic in {}", path.display()));
    }
    let n_layer = read_u64(&mut f)? as usize;
    let max_seq_len = read_u64(&mut f)? as usize;
    let kv_dim = read_u64(&mut f)? as usize;
    let context_len = read_u64(&mut f)? as usize;
    Ok((n_layer, max_seq_len, kv_dim, context_len))
}

fn load_kv(
    path: &Path,
    state: &mut GlimmerGpuState,
    stream: &GpuStream,
    max_seq_len: usize,
    kv_dim: usize,
) -> Result<usize, String> {
    let (n_layer, h_max_seq, h_kv_dim, context_len) = read_kv_header(path)?;
    if n_layer != state.session.k_caches.len() || h_max_seq != max_seq_len || h_kv_dim != kv_dim {
        return Err(format!(
            "kv header mismatch: file (layers={n_layer}, max_seq={h_max_seq}, kv_dim={h_kv_dim}) vs expected (layers={}, max_seq={max_seq_len}, kv_dim={kv_dim})",
            state.session.k_caches.len()
        ));
    }
    let n_elems = max_seq_len
        .checked_mul(kv_dim)
        .ok_or("kv size overflow")?;
    let mut f = File::open(path).map_err(|e| format!("open kv {}: {e}", path.display()))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(|e| format!("read kv magic: {e}"))?;
    for _ in 0..4 {
        let _ = read_u64(&mut f)?;
    }
    for il in 0..state.session.k_caches.len() {
        let k = read_f32s(&mut f, n_elems)?;
        state.session.k_caches[il]
            .copy_from_host(&k, Some(stream))
            .map_err(|e| format!("upload k cache: {e}"))?;
        let v = read_f32s(&mut f, n_elems)?;
        state.session.v_caches[il]
            .copy_from_host(&v, Some(stream))
            .map_err(|e| format!("upload v cache: {e}"))?;
    }
    stream.sync().map_err(|e| format!("kv sync: {e}"))?;
    Ok(context_len)
}

fn clear_mode_env() {
    for key in [
        "SWIK_VERIFY_FP16",
        "SWIK_VERIFY_Q8_1",
        "SWIK_VERIFY_F32",
        "SWIK_VERIFY_QKVG",
        "SWIK_VERIFY_IL",
        "SWIK_PREFILL_FP16",
        "SWIK_PREFILL_F32",
    ] {
        // The process is single-threaded while mode selection runs.
        unsafe { std::env::remove_var(key) };
    }
}

fn set_env(key: &str, value: &str) {
    unsafe { std::env::set_var(key, value) };
}

fn mode_from_name(name: &str) -> Result<(&'static str, bool), String> {
    match name {
        "iu8" => Ok(("iu8", true)),
        "qkvg" => Ok(("qkvg", true)),
        "fp16" => Ok(("fp16", true)),
        "q8_1" => Ok(("q8_1", false)),
        "f32" => Ok(("f32", false)),
        other => Err(format!("unknown mode {other:?}; expected iu8, qkvg, fp16, q8_1 or f32")),
    }
}

fn configure_mode(mode: &str) -> Result<bool, String> {
    let (mode, use_tile16) = mode_from_name(mode)?;
    clear_mode_env();
    match mode {
        "iu8" => set_env("SWIK_VERIFY_QKVG", "0"),
        "qkvg" => set_env("SWIK_VERIFY_QKVG", "1"),
        "fp16" => set_env("SWIK_VERIFY_FP16", "1"),
        "q8_1" => set_env("SWIK_VERIFY_Q8_1", "1"),
        "f32" => set_env("SWIK_VERIFY_F32", "1"),
        _ => return Err("unreachable mode".into()),
    }
    Ok(use_tile16)
}

fn configure_ref() {
    clear_mode_env();
    set_env("SWIK_VERIFY_F32", "1");
    set_env("SWIK_PREFILL_F32", "1");
}

fn require_arg(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next().ok_or_else(|| format!("missing value for {flag}"))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().ok_or("usage: verify_eval <ref|eval> ...")?;
    match cmd.as_str() {
        "ref" => run_ref(args),
        "eval" => run_eval(args),
        other => Err(format!("unknown subcommand {other:?}; expected ref or eval")),
    }
}

fn run_ref(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut prompt_path: Option<PathBuf> = None;
    let mut out_tokens: Option<PathBuf> = None;
    let mut out_logits: Option<PathBuf> = None;
    let mut out_kv: Option<PathBuf> = None;
    let mut steps: usize = 16;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model_path = Some(PathBuf::from(require_arg(&mut args, &arg)?)),
            "--prompt" => prompt_path = Some(PathBuf::from(require_arg(&mut args, &arg)?)),
            "--steps" => {
                steps = require_arg(&mut args, &arg)?
                    .parse()
                    .map_err(|e| format!("bad --steps: {e}"))?;
            }
            "--out-tokens" => out_tokens = Some(PathBuf::from(require_arg(&mut args, &arg)?)),
            "--out-logits" => out_logits = Some(PathBuf::from(require_arg(&mut args, &arg)?)),
            "--out-kv" => out_kv = Some(PathBuf::from(require_arg(&mut args, &arg)?)),
            other => return Err(format!("unknown ref arg: {other}")),
        }
    }
    if steps == 0 || steps > 16 {
        return Err("--steps must be 1..=16".into());
    }
    let model_path = model_path.ok_or("missing --model")?;
    let prompt_path = prompt_path.ok_or("missing --prompt")?;
    let out_tokens = out_tokens.ok_or("missing --out-tokens")?;
    let out_logits = out_logits.ok_or("missing --out-logits")?;
    let out_kv = out_kv.ok_or("missing --out-kv")?;

    configure_ref();
    let prompt = read_tokens(&prompt_path)?;
    if prompt.is_empty() {
        return Err("prompt is empty".into());
    }

    let _dev = gpu::init_device(0).map_err(|e| format!("init_device: {e}"))?;
    let stream = GpuStream::new().map_err(|e| format!("stream: {e}"))?;
    let t_load = Instant::now();
    let gguf = GgufFile::open(&model_path)
        .map_err(|e| format!("open model {}: {e}", model_path.display()))?;
    // Reference mode always uses the raw (non-Tile16, non-IL) weight layout so
    // matmul_quant_f32 sees the native quantized rows.
    let model = GlimmerGpuModel::load_with_tile16(&gguf, false, &stream)
        .map_err(|e| format!("load model: {e}"))?;
    eprintln!(
        "[verify_eval] ref model loaded in {:.2}s",
        t_load.elapsed().as_secs_f32()
    );

    let max_seq = prompt.len() + steps + 32;
    let max_batch = prompt.len().max(16);
    let mut state = GlimmerGpuState::new(&model.cfg, max_seq, max_batch)
        .map_err(|e| format!("state: {e}"))?;

    let t_prefill = Instant::now();
    let first = model
        .forward_batch(&prompt, 0, &mut state.run(), &stream, true, None)
        .map_err(|e| format!("prefill: {e}"))?
        .ok_or("prefill did not return a next token")?;
    eprintln!(
        "[verify_eval] F32 prefilled {} tokens in {:.2}s",
        prompt.len(),
        t_prefill.elapsed().as_secs_f32()
    );

    let kv_dim = model.cfg.n_head_kv * model.cfg.head_dim;
    write_kv(&out_kv, &state, &stream, max_seq, kv_dim, prompt.len())?;

    // Generate `steps` greedy tokens with the F32 verify path. For step i we
    // feed token i at pos prompt.len()+i; its logits predict token i+1.
    let t_gen = Instant::now();
    let mut batch = Vec::with_capacity(steps);
    let mut cur = first;
    for i in 0..steps {
        batch.push(cur);
        if i + 1 < steps {
            let next = model
                .forward_verify_tree(
                    &[cur],
                    &[0],
                    &[1],
                    prompt.len() + i,
                    &mut state.run(),
                    &stream,
                    None,
                )
                .map_err(|e| format!("generate token {}: {e}", i + 1))?;
            cur = next[0];
        }
    }
    write_tokens(&out_tokens, &batch)?;
    eprintln!(
        "[verify_eval] generated {} F32 tokens in {:.2}s",
        steps,
        t_gen.elapsed().as_secs_f32()
    );

    // Restore the prompt-only KV cache and compute the F32 m<=16 verify logits
    // for the generated continuation in the same batch shape used by eval modes.
    load_kv(&out_kv, &mut state, &stream, max_seq, kv_dim)?;
    let depths: Vec<i32> = (0..steps as i32).collect();
    let masks: Vec<i32> = (0..steps).map(|i| (1i32 << (i + 1)) - 1).collect();
    let t_ref = Instant::now();
    model
        .forward_verify_tree(&batch, &depths, &masks, prompt.len(), &mut state.run(), &stream, None)
        .map_err(|e| format!("F32 reference verify: {e}"))?;
    gpu::logit_scale_softcap_f32(
        &mut state.work.verify_logits,
        steps * model.cfg.n_vocab,
        model.cfg.logit_scale,
        model.cfg.logit_softcap,
        Some(&stream),
    )
    .map_err(|e| format!("logit transform: {e}"))?;
    let all_logits = state
        .work.verify_logits
        .to_vec(Some(&stream))
        .map_err(|e| format!("read ref logits: {e}"))?;
    let logits = &all_logits[..steps * model.cfg.n_vocab];
    write_logits(&out_logits, logits)?;
    eprintln!(
        "[verify_eval] F32 ref verify {} tokens in {:.2}s (logits {:.1} MiB)",
        steps,
        t_ref.elapsed().as_secs_f32(),
        (logits.len() * size_of::<f32>()) as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn run_eval(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut mode: Option<String> = None;
    let mut kv_path: Option<PathBuf> = None;
    let mut batch_path: Option<PathBuf> = None;
    let mut out_logits: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model_path = Some(PathBuf::from(require_arg(&mut args, &arg)?)),
            "--mode" => mode = Some(require_arg(&mut args, &arg)?),
            "--kv" => kv_path = Some(PathBuf::from(require_arg(&mut args, &arg)?)),
            "--batch" => batch_path = Some(PathBuf::from(require_arg(&mut args, &arg)?)),
            "--out-logits" => out_logits = Some(PathBuf::from(require_arg(&mut args, &arg)?)),
            other => return Err(format!("unknown eval arg: {other}")),
        }
    }
    let model_path = model_path.ok_or("missing --model")?;
    let mode = mode.ok_or("missing --mode")?;
    let kv_path = kv_path.ok_or("missing --kv")?;
    let batch_path = batch_path.ok_or("missing --batch")?;
    let out_logits = out_logits.ok_or("missing --out-logits")?;

    let use_tile16 = configure_mode(&mode)?;
    let batch = read_tokens(&batch_path)?;
    if batch.len() != 16 {
        return Err(format!(
            "--eval expects exactly 16 batch tokens, got {}",
            batch.len()
        ));
    }

    let (n_layer, max_seq, kv_dim, context_len) = read_kv_header(&kv_path)?;
    let _dev = gpu::init_device(0).map_err(|e| format!("init_device: {e}"))?;
    let stream = GpuStream::new().map_err(|e| format!("stream: {e}"))?;
    let t_load = Instant::now();
    let gguf = GgufFile::open(&model_path)
        .map_err(|e| format!("open model {}: {e}", model_path.display()))?;
    let model = GlimmerGpuModel::load_with_tile16(&gguf, use_tile16, &stream)
        .map_err(|e| format!("load model: {e}"))?;
    let model_kv_dim = model.cfg.n_head_kv * model.cfg.head_dim;
    if model.cfg.n_layer != n_layer || model_kv_dim != kv_dim {
        return Err(format!(
            "kv/model shape mismatch: kv layers={n_layer} kv_dim={kv_dim}, model layers={} kv_dim={model_kv_dim}",
            model.cfg.n_layer
        ));
    }
    let mut state = GlimmerGpuState::new(&model.cfg, max_seq, 16)
        .map_err(|e| format!("state: {e}"))?;
    load_kv(&kv_path, &mut state, &stream, max_seq, kv_dim)?;
    eprintln!(
        "[verify_eval] mode={mode} loaded in {:.2}s; context={} tokens",
        t_load.elapsed().as_secs_f32(),
        context_len
    );

    let depths: Vec<i32> = (0..16).collect();
    let masks: Vec<i32> = (0..16).map(|i| (1i32 << (i + 1)) - 1).collect();
    let t_verify = Instant::now();
    model
        .forward_verify_tree(&batch, &depths, &masks, context_len, &mut state.run(), &stream, None)
        .map_err(|e| format!("verify: {e}"))?;
    gpu::logit_scale_softcap_f32(
        &mut state.work.verify_logits,
        16 * model.cfg.n_vocab,
        model.cfg.logit_scale,
        model.cfg.logit_softcap,
        Some(&stream),
    )
    .map_err(|e| format!("logit transform: {e}"))?;
    let all_logits = state
        .work.verify_logits
        .to_vec(Some(&stream))
        .map_err(|e| format!("read logits: {e}"))?;
    write_logits(&out_logits, &all_logits[..16 * model.cfg.n_vocab])?;
    eprintln!(
        "[verify_eval] mode={mode} verify 16 tokens in {:.2}s",
        t_verify.elapsed().as_secs_f32()
    );
    Ok(())
}
