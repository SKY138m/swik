//! Prompt-cache validation for the Nano server backend.
//!
//! Usage:
//!   nano_cache_check --model PATH --mode kld [options]
//!   nano_cache_check --model PATH --mode scenarios [options]
//!   nano_cache_check --model PATH --mode restart [options]
//!   nano_cache_check --model PATH --mode drafter [options] (--mtp-model PATH | --dflash-model PATH)
//!   nano_cache_check --model PATH --mode 262k [options]

use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use swik::nano::KvFormat;
use swik::nano::cpu::NanoCpuModel;
use swik::nano_spec::SpecConfig;
use swik::sampling::SamplingParams;
use swik::server::engine::{BackendRequest, BackendStats, BackendStepControl, ChatBackend};
use swik::server::nano_backend::{NanoBackendConfig, NanoChatBackend};
use swik::server::nano_prompt_cache::{
    gib_bytes, PromptCacheConfig, DEFAULT_CHECKPOINT_INTERVAL, DEFAULT_MAX_CHECKPOINTS,
};
use swik::server::template::ReasoningEffort;
use swik::tokenizer::Tokenizer;
use swik::warehouse::ReplacePolicy;

struct Args {
    model: PathBuf,
    prompt_file: PathBuf,
    mode: String,
    tokens: usize,
    ctx: usize,
    kv: KvFormat,
    interval: usize,
    checkpoints: usize,
    ram_gib: f64,
    disk_gib: f64,
    state_dir: Option<PathBuf>,
    mtp_model: Option<PathBuf>,
    dflash_model: Option<PathBuf>,
    prefill_chunk: usize,
    no_prefill_batch: bool,
    no_prompt_cache: bool,
    steps: usize,
    expert_slots: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            model: PathBuf::new(),
            prompt_file: PathBuf::from("prompt.txt"),
            mode: "kld".into(),
            tokens: 8192,
            ctx: 16384,
            kv: KvFormat::Fp8,
            interval: DEFAULT_CHECKPOINT_INTERVAL,
            checkpoints: DEFAULT_MAX_CHECKPOINTS,
            ram_gib: 2.0,
            disk_gib: 8.0,
            state_dir: None,
            mtp_model: None,
            dflash_model: None,
            prefill_chunk: 2048,
            no_prefill_batch: false,
            no_prompt_cache: false,
            steps: 4,
            expert_slots: 4950,
        }
    }
}

fn opt(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|arg| arg == name)
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut out = Args::default();
    if let Some(value) = opt(args, "--model") {
        out.model = PathBuf::from(value);
    }
    if out.model.as_os_str().is_empty() {
        return Err("--model PATH is required".into());
    }
    if let Some(value) = opt(args, "--prompt-file") {
        out.prompt_file = PathBuf::from(value);
    }
    if let Some(value) = opt(args, "--mode") {
        out.mode = value;
    }
    if let Some(value) = opt(args, "--tokens") {
        out.tokens = value.parse().map_err(|_| format!("invalid --tokens: {value}"))?;
    }
    if let Some(value) = opt(args, "--ctx") {
        out.ctx = value.parse().map_err(|_| format!("invalid --ctx: {value}"))?;
    }
    if let Some(value) = opt(args, "--kv") {
        out.kv = KvFormat::parse(&value)?;
    }
    if let Some(value) = opt(args, "--interval") {
        out.interval = value
            .parse()
            .map_err(|_| format!("invalid --interval: {value}"))?;
    }
    if let Some(value) = opt(args, "--checkpoints") {
        out.checkpoints = value
            .parse()
            .map_err(|_| format!("invalid --checkpoints: {value}"))?;
    }
    if let Some(value) = opt(args, "--ram-gib") {
        out.ram_gib = value
            .parse()
            .map_err(|_| format!("invalid --ram-gib: {value}"))?;
    }
    if let Some(value) = opt(args, "--disk-gib") {
        out.disk_gib = value
            .parse()
            .map_err(|_| format!("invalid --disk-gib: {value}"))?;
    }
    if let Some(value) = opt(args, "--state-dir") {
        out.state_dir = Some(PathBuf::from(value));
    }
    if let Some(value) = opt(args, "--mtp-model") {
        out.mtp_model = Some(PathBuf::from(value));
    }
    if let Some(value) = opt(args, "--dflash-model") {
        out.dflash_model = Some(PathBuf::from(value));
    }
    if let Some(value) = opt(args, "--prefill-chunk") {
        out.prefill_chunk = value
            .parse()
            .map_err(|_| format!("invalid --prefill-chunk: {value}"))?;
    }
    if let Some(value) = opt(args, "--steps") {
        out.steps = value
            .parse()
            .map_err(|_| format!("invalid --steps: {value}"))?;
    }
    if let Some(value) = opt(args, "--expert-slots") {
        out.expert_slots = value
            .parse()
            .map_err(|_| format!("invalid --expert-slots: {value}"))?;
    }
    out.no_prefill_batch = flag(args, "--no-prefill-batch");
    out.no_prompt_cache = flag(args, "--no-prompt-cache");
    Ok(out)
}

fn tokenizer_for(model_path: &Path) -> Result<Tokenizer, String> {
    let cpu = NanoCpuModel::open(model_path)?;
    Tokenizer::from_gguf(&cpu.gguf)
}

fn token_stream(tokenizer: &Tokenizer, path: &Path) -> Result<Vec<u32>, String> {
    let text = fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let tokens = tokenizer.encode(&text, Some(false));
    if tokens.is_empty() {
        return Err(format!("{} produced no tokens", path.display()));
    }
    Ok(tokens.into_iter().map(|token| token as u32).collect())
}

fn make_prompt(
    tokenizer: &Tokenizer,
    path: &Path,
    want: usize,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    let mut tokens = token_stream(tokenizer, path)?;
    if let Some(bos) = tokenizer.bos_id {
        tokens.insert(0, bos as u32);
    }
    let original = tokens.clone();
    while tokens.len() < want + 64 {
        tokens.extend_from_slice(&original);
    }
    if want + 64 > tokens.len() {
        return Err(format!("not enough prompt tokens for {want}"));
    }
    let base = tokens[..want].to_vec();
    let extra = tokens[want..want + 64].to_vec();
    Ok((base, extra))
}

fn backend_config(
    args: &Args,
    ctx: usize,
    cache: PromptCacheConfig,
) -> NanoBackendConfig {
    let mtp_requested = args.mtp_model.is_some();
    let dflash_requested = args.dflash_model.is_some();
    let spec = if dflash_requested {
        SpecConfig {
            auto: false,
            width: 4,
            suffix: true,
            dflash: true,
            ..Default::default()
        }
    } else if mtp_requested {
        SpecConfig {
            auto: false,
            width: 2,
            suffix: true,
            ..Default::default()
        }
    } else {
        SpecConfig::default()
    };
    NanoBackendConfig {
        model_path: args.model.clone(),
        served_model_name: None,
        device: 0,
        ctx_size: ctx,
        kv_format: args.kv,
        expert_slots: args.expert_slots,
        prefill_chunk: args.prefill_chunk,
        no_prefill_batch: args.no_prefill_batch,
        cpu_experts: false,
        cpu_threads: None,
        cpu_kernel: None,
        pcie_share: None,
        pcie_initial: None,
        ram_experts_gib: None,
        pinned_ram: None,
        direct_io: true,
        cpu_copies: true,
        preload_ram: false,
        replace: ReplacePolicy::Score,
        freeze_placement: false,
        slot_rebalance: false,
        counts_file: None,
        default_counts: None,
        warm_start: true,
        mtp_model: if dflash_requested {
            None
        } else {
            args.mtp_model.clone()
        },
        mtp_enabled: !dflash_requested && args.mtp_model.is_some(),
        spec,
        mtp_experts: 512,
        mtp_counts: None,
        mtp_expert_ids: None,
        mtp_kv: 4096,
        mtp_prefill: 2048,
        mtp_own_head: false,
        mtp_cpu_share: false,
        dflash_model: if dflash_requested {
            args.dflash_model.clone()
        } else {
            None
        },
        default_sampling: SamplingParams::greedy(),
        default_reasoning_effort: ReasoningEffort::High,
        prompt_cache: cache,
    }
}

fn cache_config(args: &Args, ram_limit_bytes: u64, disk_dir: Option<PathBuf>) -> Result<PromptCacheConfig, String> {
    Ok(PromptCacheConfig {
        enabled: !args.no_prompt_cache,
        checkpoint_interval: args.interval,
        max_checkpoints: args.checkpoints,
        ram_limit_bytes,
        disk_dir,
        disk_limit_bytes: gib_bytes(args.disk_gib)?,
    })
}

fn generate(
    backend: &mut NanoChatBackend,
    prompt: &[u32],
    system_end: Option<usize>,
    max_tokens: usize,
    cancel: &AtomicBool,
) -> Result<(BackendStats, Vec<usize>, f64), String> {
    let request = BackendRequest {
        prompt_tokens: prompt.iter().map(|&token| token as usize).collect(),
        max_tokens,
        sampling: SamplingParams::greedy(),
        ignore_eos: false,
        system_prompt_tokens: system_end,
    };
    let mut tokens = Vec::new();
    let mut first_token_secs = 0.0f64;
    let start = Instant::now();
    let stats = backend.generate(&request, cancel, &mut |token, _| {
        if tokens.is_empty() {
            first_token_secs = start.elapsed().as_secs_f64();
        }
        tokens.push(token);
        Ok(BackendStepControl::Continue)
    })?;
    Ok((stats, tokens, first_token_secs))
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits
        .iter()
        .map(|&value| (value as f64 - max).exp())
        .sum();
    let log_sum = sum.ln();
    logits
        .iter()
        .map(|&value| value as f64 - max - log_sum)
        .collect()
}

fn kl_divergence(p: &[f32], q: &[f32]) -> f64 {
    if p.len() != q.len() {
        return f64::INFINITY;
    }
    let lp = log_softmax(p);
    let lq = log_softmax(q);
    lp.iter()
        .zip(&lq)
        .map(|(a, b)| a.exp() * (a - b))
        .sum()
}

fn mean_kld(cached: &[Vec<f32>], reference: &[Vec<f32>]) -> (f64, f64) {
    let mut forward = 0.0;
    let mut backward = 0.0;
    let rows = cached.len().min(reference.len());
    for row in 0..rows {
        forward += kl_divergence(&cached[row], &reference[row]);
        backward += kl_divergence(&reference[row], &cached[row]);
    }
    let rows = rows.max(1) as f64;
    (forward / rows, backward / rows)
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn collect_cached(
    backend: &mut NanoChatBackend,
    prompt: &[u32],
    system_end: Option<usize>,
    steps: &[u32],
    warm: Option<&[u32]>,
) -> Result<(Vec<Vec<f32>>, usize), String> {
    if let Some(warm) = warm {
        backend.debug_cached_prefill(warm, system_end)?;
    }
    let (first, reuse) = backend.debug_cached_prefill_reuse(prompt, system_end)?;
    let mut rows = Vec::with_capacity(steps.len() + 1);
    rows.push(first);
    for &token in steps {
        rows.push(backend.debug_cached_step(token)?);
    }
    Ok((rows, reuse))
}

fn collect_reference(
    backend: &mut NanoChatBackend,
    prompt: &[u32],
    steps: &[u32],
) -> Result<Vec<Vec<f32>>, String> {
    let first = backend.debug_reference_prefill(prompt)?;
    let mut rows = Vec::with_capacity(steps.len() + 1);
    rows.push(first);
    for &token in steps {
        rows.push(backend.debug_reference_step(token)?);
    }
    Ok(rows)
}

fn check_kld(
    backend: &mut NanoChatBackend,
    name: &str,
    prompt: &[u32],
    system_end: Option<usize>,
    steps: &[u32],
    warm: Option<&[u32]>,
    min_reuse: usize,
) -> Result<f64, String> {
    backend.debug_clear_cache();
    let (cached, reuse) = collect_cached(backend, prompt, system_end, steps, warm)?;
    if reuse < min_reuse {
        return Err(format!(
            "{name}: reused only {reuse} tokens, expected at least {min_reuse}"
        ));
    }
    let reference = collect_reference(backend, prompt, steps)?;
    let (forward, backward) = mean_kld(&cached, &reference);
    println!(
        "[kld] {name}: reuse={reuse} rows={} KL(cached||ref)={forward:.6} KL(ref||cached)={backward:.6}",
        cached.len()
    );
    if !(forward <= 0.01 && backward <= 0.01) {
        return Err(format!(
            "{name}: KLD {forward:.6}/{backward:.6} exceeds 0.01"
        ));
    }
    Ok(forward.max(backward))
}

fn run_kld(
    backend: &mut NanoChatBackend,
    base: &[u32],
    extra: &[u32],
    steps: &[u32],
    anchor: usize,
    interval: usize,
) -> Result<(), String> {
    let mut cont = base.to_vec();
    cont.extend_from_slice(&extra[..16]);
    let mut branch = base.to_vec();
    let branch_at = (base.len() * 5) / 8;
    for index in branch_at..branch.len() {
        let candidate = extra[index % extra.len()];
        branch[index] = if candidate != base[index] {
            candidate
        } else {
            base[index].wrapping_add(1) % 100_000
        };
    }
    let anchor_pos = anchor.min(base.len().saturating_sub(2)).max(1);
    let anchor = Some(anchor_pos);
    check_kld(
        backend,
        "same prompt (recompute last token)",
        base,
        anchor,
        steps,
        Some(base),
        base.len() - 1,
    )?;
    check_kld(
        backend,
        "continuation",
        &cont,
        anchor,
        steps,
        Some(base),
        base.len(),
    )?;
    let mut expected_reuse = anchor_pos;
    let mut multiple = interval;
    while multiple <= branch_at {
        expected_reuse = multiple;
        multiple += interval;
    }
    let reuse_min = expected_reuse.max(1);
    check_kld(
        backend,
        "mid-prompt branch",
        &branch,
        anchor,
        steps,
        Some(base),
        reuse_min,
    )?;
    Ok(())
}

fn run_scenarios(
    backend: &mut NanoChatBackend,
    base: &[u32],
    extra: &[u32],
    steps: &[u32],
    anchor: usize,
) -> Result<(), String> {
    let anchor = Some(anchor.min(base.len().saturating_sub(2)).max(1));
    let mut second = base[..4096.min(base.len())].to_vec();
    for (index, token) in second.iter_mut().enumerate().skip(8) {
        let candidate = extra[index % extra.len()];
        *token = if candidate != base[index] {
            candidate
        } else {
            base[index].wrapping_add(1) % 100_000
        };
    }
    let mut a2 = base.to_vec();
    a2.extend_from_slice(&extra[..16]);

    // A -> B -> A
    backend.debug_clear_cache();
    let cancel = AtomicBool::new(false);
    let (_, toks_a, _) = generate(backend, base, anchor, 1, &cancel)?;
    let (_, toks_b, _) = generate(backend, &second, anchor, 1, &cancel)?;
    println!(
        "[scenario] A/B generated first tokens {:?} {:?}; now returning to A",
        toks_a, toks_b
    );
    let (cached, reuse) = collect_cached(backend, &a2, anchor, steps, None)?;
    if reuse < base.len() {
        return Err(format!(
            "A-B-A: restored with reuse {reuse}, expected at least {}",
            base.len()
        ));
    }
    let reference = collect_reference(backend, &a2, steps)?;
    let (forward, backward) = mean_kld(&cached, &reference);
    println!("[scenario] A-B-A: reuse={reuse} KL={forward:.6}/{backward:.6}");
    if forward > 0.01 || backward > 0.01 {
        return Err(format!("A-B-A KLD {forward:.6}/{backward:.6} exceeds 0.01"));
    }

    // Cancel during a long prompt, then retry.
    backend.debug_clear_cache();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_setter = cancel.clone();
    let handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(100));
        cancel_setter.store(true, Ordering::Relaxed);
    });
    let (cancel_stats, _, _) = generate(backend, base, anchor, 4, cancel.as_ref())?;
    handle.join().map_err(|_| "cancel thread panicked".to_string())?;
    if !cancel_stats.stopped_on_cancel {
        return Err("cancelled request did not stop on cancel".into());
    }
    if backend.prompt_cache_has_active() {
        return Err("cancelled request left an active cache state".into());
    }
    let retry_cancel = AtomicBool::new(false);
    let (retry_stats, retry_tokens, _) = generate(backend, base, anchor, 2, &retry_cancel)?;
    if retry_stats.stopped_on_cancel || retry_tokens.is_empty() {
        return Err("retry after cancel produced no token".into());
    }
    let reference_logits = backend.debug_reference_prefill(base)?;
    let expected = argmax(&reference_logits);
    println!(
        "[scenario] cancel/retry: cancelled={} retry_cancelled={} first={} expected={} completion={}",
        cancel_stats.stopped_on_cancel,
        retry_stats.stopped_on_cancel,
        retry_tokens[0],
        expected,
        retry_stats.completion_tokens
    );
    if retry_tokens[0] != expected {
        return Err(format!(
            "retry first token {} differs from fresh reference {}",
            retry_tokens[0], expected
        ));
    }
    Ok(())
}

fn check_permissions(dir: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(dir)
            .map_err(|error| format!("{}: {error}", dir.display()))?
            .permissions()
            .mode()
            & 0o777;
        if mode != 0o700 {
            return Err(format!("{} has mode {mode:o}, expected 700", dir.display()));
        }
        let mut files = 0;
        for entry in fs::read_dir(dir).map_err(|error| format!("{}: {error}", dir.display()))? {
            let entry = entry.map_err(|error| error.to_string())?;
            if !entry.path().is_file() {
                continue;
            }
            files += 1;
            let mode = entry
                .metadata()
                .map_err(|error| error.to_string())?
                .permissions()
                .mode()
                & 0o777;
            if mode != 0o600 {
                return Err(format!(
                    "{} has mode {mode:o}, expected 600",
                    entry.path().display()
                ));
            }
        }
        if files == 0 {
            return Err(format!("{} has no saved state file", dir.display()));
        }
        println!("[restart] {files} state file(s), directory mode 700, files mode 600");
    }
    Ok(())
}

fn run_restart(
    args: &Args,
    _tokenizer: &Tokenizer,
    base: &[u32],
    extra: &[u32],
    steps: &[u32],
    anchor: usize,
) -> Result<(), String> {
    let dir = args.state_dir.clone().unwrap_or_else(|| {
        std::env::temp_dir().join(format!(
            "swik-prompt-cache-check-{}",
            std::process::id()
        ))
    });
    if dir.exists() {
        fs::remove_dir_all(&dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    }
    let cache = PromptCacheConfig {
        enabled: true,
        checkpoint_interval: args.interval,
        max_checkpoints: args.checkpoints,
        ram_limit_bytes: 1024 * 1024,
        disk_dir: Some(dir.clone()),
        disk_limit_bytes: gib_bytes(args.disk_gib)?,
    };
    let anchor = Some(anchor.min(base.len().saturating_sub(2)).max(1));
    let mut second = base[..4096.min(base.len())].to_vec();
    for (index, token) in second.iter_mut().enumerate().skip(8) {
        let candidate = extra[index % extra.len()];
        *token = if candidate != base[index] {
            candidate
        } else {
            base[index].wrapping_add(1) % 100_000
        };
    }
    let mut third = base[..4096.min(base.len())].to_vec();
    for (index, token) in third.iter_mut().enumerate().skip(12) {
        let candidate = extra[(index + 7) % extra.len()];
        *token = if candidate != base[index] {
            candidate
        } else {
            base[index].wrapping_add(2) % 100_000
        };
    }
    let mut a2 = base.to_vec();
    a2.extend_from_slice(&extra[..16]);
    let mut b2 = second.clone();
    b2.extend_from_slice(&extra[..16]);

    {
        let mut backend1 = NanoChatBackend::load(&backend_config(args, args.ctx, cache.clone()))?;
        if !backend1.prompt_cache_active() {
            return Err("restart test: prompt cache is not active".into());
        }
        let cancel = AtomicBool::new(false);
        let _ = generate(&mut backend1, base, anchor, 1, &cancel)?;
        let _ = generate(&mut backend1, &second, anchor, 1, &cancel)?;
        let _ = generate(&mut backend1, &third, anchor, 1, &cancel)?;
        check_permissions(&dir)?;
    }

    // A different KV format must refuse the saved state.
    {
        let other_args = Args {
            kv: KvFormat::F16,
            ..clone_args(args)
        };
        let mut other =
            NanoChatBackend::load(&backend_config(&other_args, args.ctx, cache.clone()))?;
        let (_, reuse) = other.debug_cached_prefill_reuse(&a2, anchor)?;
        if reuse != 0 {
            return Err(format!(
                "f16 backend reused {reuse} tokens from an fp8 state file"
            ));
        }
        println!("[restart] f16 backend ignored the fp8 state (reuse=0)");
    }
    {
        let mut backend = NanoChatBackend::load(&backend_config(args, args.ctx, cache.clone()))?;
        let (cached, reuse) = collect_cached(&mut backend, &a2, anchor, steps, None)?;
        if reuse < base.len() {
            return Err(format!(
                "restart: restored from SSD with reuse {reuse}, expected at least {}",
                base.len()
            ));
        }
        let reference = collect_reference(&mut backend, &a2, steps)?;
        let (forward, backward) = mean_kld(&cached, &reference);
        println!("[restart] restored from SSD: reuse={reuse} KL={forward:.6}/{backward:.6}");
        if forward > 0.01 || backward > 0.01 {
            return Err(format!(
                "restart KLD {forward:.6}/{backward:.6} exceeds 0.01"
            ));
        }

        // The remaining saved state belongs to B.  Corrupt its payload; the
        // request must fall back to a cold start instead of failing.
        let mut remaining: Vec<PathBuf> = fs::read_dir(&dir)
            .map_err(|error| format!("{}: {error}", dir.display()))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.is_file())
            .collect();
        remaining.sort();
        if remaining.len() != 1 {
            return Err(format!(
                "restart: expected one remaining state file, found {}",
                remaining.len()
            ));
        }
        let corrupt_path = remaining.remove(0);
        {
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&corrupt_path)
                .map_err(|error| format!("{}: {error}", corrupt_path.display()))?;
            let len = file
                .metadata()
                .map_err(|error| format!("{}: {error}", corrupt_path.display()))?
                .len();
            if len < 8 {
                return Err("restart: state file is too small to corrupt".into());
            }
            let at = len - 5;
            let mut byte = [0u8; 1];
            file.seek(SeekFrom::Start(at)).unwrap();
            file.read_exact(&mut byte).unwrap();
            byte[0] ^= 0xff;
            file.seek(SeekFrom::Start(at)).unwrap();
            file.write_all(&byte).unwrap();
            file.sync_all().unwrap();
        }
        let (_, corrupt_reuse) = collect_cached(&mut backend, &b2, anchor, &steps[..0], None)?;
        if corrupt_reuse != 0 {
            return Err(format!(
                "restart: corrupt state was reused for {corrupt_reuse} tokens"
            ));
        }
        if corrupt_path.exists() {
            return Err("restart: corrupt state file was not removed".into());
        }
        println!("[restart] corrupt state file fell back to a cold start (reuse=0)");
    }
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

fn clone_args(args: &Args) -> Args {
    Args {
        model: args.model.clone(),
        prompt_file: args.prompt_file.clone(),
        mode: args.mode.clone(),
        tokens: args.tokens,
        ctx: args.ctx,
        kv: args.kv,
        interval: args.interval,
        checkpoints: args.checkpoints,
        ram_gib: args.ram_gib,
        disk_gib: args.disk_gib,
        state_dir: args.state_dir.clone(),
        mtp_model: args.mtp_model.clone(),
        dflash_model: args.dflash_model.clone(),
        prefill_chunk: args.prefill_chunk,
        no_prefill_batch: args.no_prefill_batch,
        no_prompt_cache: args.no_prompt_cache,
        steps: args.steps,
        expert_slots: args.expert_slots,
    }
}

fn run_drafter(
    backend: &mut NanoChatBackend,
    base: &[u32],
    anchor: usize,
) -> Result<(), String> {
    if backend.prompt_cache_active() {
        return Err("drafter backend unexpectedly enabled the prompt cache".into());
    }
    let cancel = AtomicBool::new(false);
    let anchor = Some(anchor.min(base.len().saturating_sub(2)).max(1));
    let (first, tokens1, _) = generate(backend, base, anchor, 3, &cancel)?;
    let (second, tokens2, _) = generate(backend, base, anchor, 3, &cancel)?;
    println!(
        "[drafter] cache_active={} tokens1={:?} tokens2={:?} completion={}/{}",
        backend.prompt_cache_active(),
        tokens1,
        tokens2,
        first.completion_tokens,
        second.completion_tokens
    );
    if tokens1 != tokens2 {
        return Err("drafter output changed between identical requests".into());
    }
    Ok(())
}

fn run_262k(
    args: &Args,
    _tokenizer: &Tokenizer,
    base: &[u32],
    extra: &[u32],
    anchor: usize,
) -> Result<(), String> {
    let cache = cache_config(args, gib_bytes(args.ram_gib)?, args.state_dir.clone())?;
    let mut backend = NanoChatBackend::load(&backend_config(args, 262_144, cache))?;
    let cancel = AtomicBool::new(false);
    let anchor = Some(anchor.min(base.len().saturating_sub(2)).max(1));
    let (cold, _, cold_ttft) = generate(&mut backend, base, anchor, 1, &cancel)?;
    println!(
        "[262k] cold: prompt={} prompt_secs={:.2} ttft={:.2}",
        base.len(),
        cold.prompt_secs,
        cold_ttft
    );
    let (repeat, _, repeat_ttft) = generate(&mut backend, base, anchor, 1, &cancel)?;
    println!(
        "[262k] same prompt: prompt_secs={:.2} ttft={:.2}",
        repeat.prompt_secs, repeat_ttft
    );
    let mut next = base.to_vec();
    next.extend_from_slice(&extra[..8]);
    let (warm, _, warm_ttft) = generate(&mut backend, &next, anchor, 1, &cancel)?;
    println!(
        "[262k] continuation ({} -> {}): prompt_secs={:.2} ttft={:.2}",
        base.len(),
        next.len(),
        warm.prompt_secs,
        warm_ttft
    );
    if cold_ttft <= warm_ttft {
        return Err(format!(
            "262K cache did not speed up the first token ({cold_ttft:.2}s -> {warm_ttft:.2}s)"
        ));
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let args = parse_args(&raw)?;
    let tokenizer = tokenizer_for(&args.model)?;
    let (base, extra) = make_prompt(&tokenizer, &args.prompt_file, args.tokens)?;
    let steps = &extra[..args.steps.min(extra.len())];
    let anchor = (args.tokens / 16).clamp(1, args.tokens.saturating_sub(2));

    match args.mode.as_str() {
        "kld" => {
            let cache = cache_config(&args, gib_bytes(args.ram_gib)?, None)?;
            let mut backend =
                NanoChatBackend::load(&backend_config(&args, args.ctx, cache))?;
            if !backend.prompt_cache_active() {
                return Err("prompt cache is not active".into());
            }
            run_kld(&mut backend, &base, &extra, steps, anchor, args.interval)?;
        }
        "scenarios" => {
            let cache = cache_config(&args, gib_bytes(args.ram_gib)?, None)?;
            let mut backend =
                NanoChatBackend::load(&backend_config(&args, args.ctx, cache))?;
            run_scenarios(&mut backend, &base, &extra, steps, anchor)?;
        }
        "restart" => {
            run_restart(&args, &tokenizer, &base, &extra, steps, anchor)?;
        }
        "drafter" => {
            if args.mtp_model.is_none() && args.dflash_model.is_none() {
                return Err("--mode drafter needs --mtp-model or --dflash-model".into());
            }
            let cache = cache_config(&args, gib_bytes(args.ram_gib)?, None)?;
            let mut backend =
                NanoChatBackend::load(&backend_config(&args, args.ctx, cache))?;
            run_drafter(&mut backend, &base, anchor)?;
        }
        "262k" => {
            run_262k(&args, &tokenizer, &base, &extra, anchor)?;
        }
        other => return Err(format!("unknown --mode {other}")),
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("nano_cache_check: error: {error}");
        std::process::exit(1);
    }
}
