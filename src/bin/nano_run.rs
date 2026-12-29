//! Full NemoChonk (Nano) GPU runner.
//!
//! Modes:
//!   tokenize      show tokenizer output for a prompt (no GPU model load)
//!   generate      run a prompt and greedily write answer tokens
//!   eval-tokens   replay all tokens in a tokens.json and write SWIKLOG1 logits
//!
//! Prompts use the Nano chat wrapper
//! `[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]...[/INST]`
//! unless `--raw` is given.  The tokenizer adds BOS and parses special tokens
//! exactly like the llama.cpp reference run.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use swik::gguf::GgufFile;
use swik::probe::{default_cache_path, load_cache};
use swik::gpu::GpuStream;
use swik::nano::cpu::{NanoCpuModel, write_swiklog1};
use swik::nano::expert::copy::unpacked_down_bytes;
use swik::nano::expert::CpuKernel;
use swik::nano::layout::NanoLayout;
use swik::nano_full::{FullTimings, NanoFullModel};
use swik::tokenizer::Tokenizer;
use swik::warehouse::{
    CountsConfig, ExpertPart, ExpertSpec, ExpertWarehouse, LayerConfig, ReplacePolicy,
    WarehouseConfig,
    default_ram_expert_limit, default_ram_pressure_thresholds,
};

const QUESTIONS: &str = "benchmarks/expert_usage/questions.json";

fn usage() -> &'static str {
    "usage:\n  nano_run tokenize --model PATH --prompt TEXT [--raw] [--reasoning-effort low]\n  nano_run generate --model PATH --prompt TEXT [--out-dir DIR] [--n-gen N] [--expert-slots N] [--ctx N] [--prefill-chunk N] [--no-prefill-batch] [--timing] [--raw] [--reasoning-effort low] [--cpu-experts] [--cpu-threads N] [--cpu-kernel NAME] [--pcie-share PCT] [--pcie-initial PCT] [--replace lru|score] [--freeze-placement] [--counts-file PATH] [--default-counts PATH] [--no-warm-start] [--warehouse-status]\n  nano_run eval-tokens --model PATH --tokens TOKENS.json --logits-out LOGITS.swiklog [--expert-slots N] [--ctx N] [--timing] [--timeline] [--hit-timeline] [--warmup] [--cpu-experts] [--cpu-threads N] [--cpu-kernel NAME] [--pcie-share PCT] [--pcie-initial PCT] [--replace lru|score] [--freeze-placement] [--counts-file PATH] [--default-counts PATH] [--no-warm-start] [--prompt-tokens N] [--warehouse-status]\n  nano_run prefill --model PATH --tokens TOKENS.json [--logits-out FILE] [--prefill-chunk N] [--no-prefill-batch] [--expert-slots N] [--ctx N] [--timing] [--replace lru|score] [--counts-file PATH] [--default-counts PATH] [--no-warm-start] [--warehouse-status]\n  --cpu-experts runs VRAM-resident experts on the GPU and missed experts on the CPU while the GPU computes attention; --pcie-share PCT freezes that percentage of misses to the GPU, --pcie-initial PCT sets only the adaptive starting value, and without either the stored PC share is the initial adaptive value\n  --timeline prints one overlap timeline line per eval token; --hit-timeline prints VRAM hit counts every 128 tokens; --timing alone prints the token-average phase and overlap summary\n  --warmup runs one GPU-only pass over the token list before resetting state and measuring, so the VRAM/RAM cache is warm (used for hit-rate tests)\n  --cpu-threads/--cpu-kernel override the stored PC probe choice\n  --replace selects VRAM replacement (default score; lru is also available); --freeze-placement keeps the loaded placement and requires --cpu-experts (frozen misses go to CPU); --counts-file loads/saves decayed expert counts (fallback --default-counts) and warm-starts placement; --prompt-tokens marks the prompt length for a one-shot replan\n  --prefill-chunk N reads N prompt tokens per batch (default 8192 for generate, 1024 for prefill); prompts of 100 tokens or fewer, and runs with --cpu-experts, use the token-by-token path; --no-prefill-batch forces that path (prefill also accepts it for a last-logits reference run)\n  nano_run warehouse --model PATH [--expert-slots N] [--ram-experts-gib GIB] [--load-all] [--record RECORD.bin]\n  warehouse options: --ram-experts-gib GIB, --pinned-ram, --no-pinned-ram, --direct-io, --no-direct-io, --no-cpu-copies, --preload-ram, --warehouse-status\n  prompt source: --prompt TEXT, --prompt-file PATH, or --question-id ko-01"
}

fn get_opt(args: &[String], name: &str) -> Result<Option<String>, String> {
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

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn parse_usize(args: &[String], name: &str, default: usize) -> Result<usize, String> {
    match get_opt(args, name)? {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid integer for {name}: {v}")),
        None => Ok(default),
    }
}

fn parse_f64_opt(args: &[String], name: &str) -> Result<Option<f64>, String> {
    match get_opt(args, name)? {
        Some(v) => v
            .parse::<f64>()
            .map(Some)
            .map_err(|_| format!("invalid number for {name}: {v}")),
        None => Ok(None),
    }
}

/// Build the warehouse configuration from the CLI options and the PC probe
/// cache.  Pinned RAM is opt-in through the measured startup decision; direct
/// I/O defaults to on.  The RAM limit defaults to the budget rule
/// (bounded by the value stored by `swik probe`).
fn warehouse_config(
    args: &[String],
    cpu: &NanoCpuModel,
    dry_run: bool,
) -> Result<WarehouseConfig, String> {
    let cache = load_cache(&default_cache_path()).0;
    let startup = cache.as_ref().and_then(|c| c.startup.as_ref());
    let ram_info = swik::probe::system::ram_info();
    let (ram_low_water_bytes, ram_target_bytes) =
        default_ram_pressure_thresholds(ram_info.total_bytes);
    if has_flag(args, "--pinned-ram") && has_flag(args, "--no-pinned-ram") {
        return Err("give only one of --pinned-ram and --no-pinned-ram".into());
    }
    if has_flag(args, "--direct-io") && has_flag(args, "--no-direct-io") {
        return Err("give only one of --direct-io and --no-direct-io".into());
    }
    let pinned_ram = if has_flag(args, "--pinned-ram") {
        true
    } else if has_flag(args, "--no-pinned-ram") {
        false
    } else {
        startup.map(|s| s.pin_ram).unwrap_or(false)
    };
    let direct_io = if has_flag(args, "--no-direct-io") {
        false
    } else {
        true
    };
    let ram_limit_bytes = match parse_f64_opt(args, "--ram-experts-gib")? {
        Some(gib) if gib < 0.0 || !gib.is_finite() => {
            return Err(format!("invalid RAM expert limit: {gib} GiB"));
        }
        Some(gib) => (gib * GIB as f64).round() as u64,
        None => {
            let layout = swik::nano::layout::NanoLayout::from_gguf(&cpu.gguf)?;
            let mut limit = default_ram_expert_limit(
                ram_info.total_bytes,
                ram_info.available_bytes,
                layout.expert_total_bytes,
            );
            if let Some(s) = startup {
                if s.ram_experts_bytes > 0 {
                    limit = limit.min(s.ram_experts_bytes);
                }
            }
            limit
        }
    };
    let replace = match get_opt(args, "--replace")? {
        Some(v) => ReplacePolicy::parse(&v)
            .ok_or_else(|| format!("unknown --replace {v:?} (use lru or score)"))?,
        None => ReplacePolicy::Score,
    };
    if has_flag(args, "--freeze-placement") && !has_flag(args, "--cpu-experts") {
        return Err(
            "--freeze-placement requires --cpu-experts: frozen misses are served on the CPU instead of replacing VRAM slots"
                .into(),
        );
    }
    let counts_file = get_opt(args, "--counts-file")?;
    let default_counts = get_opt(args, "--default-counts")?;
    if default_counts.is_some() && counts_file.is_none() && !dry_run {
        return Err("--default-counts requires --counts-file".into());
    }
    let counts = counts_file.map(|path| CountsConfig {
        path: PathBuf::from(path),
        default_path: default_counts
            .map(PathBuf::from)
            .or_else(|| Some(PathBuf::from("benchmarks/expert_usage/default_counts.json"))),
        warm_start: !has_flag(args, "--no-warm-start"),
    });
    Ok(WarehouseConfig {
        ram_limit_bytes,
        pinned_ram,
        direct_io,
        dry_run,
        cpu_copies: !has_flag(args, "--no-cpu-copies"),
        preload_all_ram: has_flag(args, "--preload-ram"),
        ram_low_water_bytes,
        ram_target_bytes,
        psi_some_limit_pct: 10.0,
        replace,
        freeze_placement: has_flag(args, "--freeze-placement"),
        counts,
    })
}

/// Configure overlapped CPU/GPU expert execution.  The thread count and kernel
/// default to the stored first-run PC measurement; `--cpu-threads`,
/// `--cpu-kernel` and `--pcie-share` override them.  The stored PCIe share is
/// the initial value of the adaptive controller unless `--pcie-share` freezes
/// it.
fn configure_cpu_experts_from_args(
    args: &[String],
    model: &mut NanoFullModel,
    stream: &GpuStream,
) -> Result<(), String> {
    let pcie_arg = get_opt(args, "--pcie-share")?;
    let pcie_initial_arg = get_opt(args, "--pcie-initial")?;
    if !has_flag(args, "--cpu-experts") {
        if get_opt(args, "--cpu-threads")?.is_some()
            || get_opt(args, "--cpu-kernel")?.is_some()
            || pcie_arg.is_some()
            || pcie_initial_arg.is_some()
        {
            return Err(
                "--cpu-threads/--cpu-kernel/--pcie-share/--pcie-initial require --cpu-experts".into(),
            );
        }
        return Ok(());
    }
    let cache = load_cache(&default_cache_path()).0;
    let startup = cache.as_ref().and_then(|c| c.startup.as_ref());
    let kernel_name = match get_opt(args, "--cpu-kernel")? {
        Some(v) => v,
        None => match startup {
            Some(s) => s.cpu_kernel.clone(),
            None => CpuKernel::fastest_available().name().to_string(),
        },
    };
    let kernel = CpuKernel::parse(&kernel_name)
        .ok_or_else(|| format!("unknown CPU kernel {kernel_name:?} (use scalar, avx2 or avx512)"))?;
    if !kernel.available() {
        return Err(format!(
            "CPU kernel {} is not available on this CPU",
            kernel.name()
        ));
    }
    let threads = match get_opt(args, "--cpu-threads")? {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid --cpu-threads: {v}"))?,
        None => match startup {
            Some(s) => s.cpu_threads,
            None => {
                let info = swik::probe::system::cpu_info();
                info.physical_cores.saturating_sub(1).max(1)
            }
        },
    };
    if threads == 0 {
        return Err("--cpu-threads must be at least 1".into());
    }
    if pcie_arg.is_some() && pcie_initial_arg.is_some() {
        return Err("give only one of --pcie-share and --pcie-initial".into());
    }
    let (pcie_share, pcie_fixed) = match pcie_arg {
        Some(v) => {
            let pct = v
                .parse::<f64>()
                .map_err(|_| format!("invalid --pcie-share: {v}"))?;
            if !pct.is_finite() || !(0.0..=100.0).contains(&pct) {
                return Err("--pcie-share must be between 0 and 100".into());
            }
            (pct.round() as u32, true)
        }
        None => match pcie_initial_arg {
            Some(v) => {
                let pct = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --pcie-initial: {v}"))?;
                if !pct.is_finite() || !(0.0..=100.0).contains(&pct) {
                    return Err("--pcie-initial must be between 0 and 100".into());
                }
                (pct.round() as u32, false)
            }
            None => (startup.map(|s| s.pcie_share_pct).unwrap_or(15), false),
        },
    };
    let checked = model.moe.validate_cpu_activation(stream)?;
    eprintln!("[cpu] activation parity check: {checked} fixed inputs match GPU");
    model
        .moe
        .configure_cpu_experts(kernel, threads, pcie_share, pcie_fixed)?;
    if let Some(rt) = model.moe.cpu_experts.as_ref() {
        eprintln!(
            "[cpu] expert compute: kernel={} threads={} pinned={} l3_groups={} worker_cpus={:?}",
            kernel.name(),
            threads,
            rt.pool.pinned(),
            rt.pool.topology().groups.len(),
            rt.pool.worker_cpus()
        );
    }
    eprintln!(
        "[overlap] pcie share: initial={}% mode={}",
        pcie_share,
        if pcie_fixed { "fixed" } else { "adaptive" }
    );
    Ok(())
}

const GIB: u64 = 1 << 30;

fn chat_prompt(question: &str, effort: &str) -> String {
    format!(
        "[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]{question}[/INST]"
    )
}

fn prompt_source(args: &[String], questions: &Path) -> Result<(String, bool), String> {
    let prompt = get_opt(args, "--prompt")?;
    let prompt_file = get_opt(args, "--prompt-file")?;
    let question_id = get_opt(args, "--question-id")?;
    let sources = usize::from(prompt.is_some())
        + usize::from(prompt_file.is_some())
        + usize::from(question_id.is_some());
    if sources != 1 {
        return Err("give exactly one of --prompt, --prompt-file or --question-id".into());
    }
    if let Some(text) = prompt {
        return Ok((text, false));
    }
    if let Some(path) = prompt_file {
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {path}: {e}"))?;
        return Ok((text, false));
    }
    let id = question_id.unwrap();
    let value: serde_json::Value = {
        let text = fs::read_to_string(questions)
            .map_err(|e| format!("failed to read {}: {e}", questions.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", questions.display()))?
    };
    let questions_arr = value
        .get("questions")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{}: missing questions array", questions.display()))?;
    for q in questions_arr {
        if q.get("id").and_then(|v| v.as_str()) == Some(id.as_str()) {
            let prompt = q
                .get("prompt")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("question {id} has no prompt"))?
                .to_string();
            return Ok((prompt, true));
        }
    }
    Err(format!("question {id} not found in {}", questions.display()))
}

fn render_prompt(question: &str, raw: bool, effort: &str) -> String {
    if raw {
        question.to_string()
    } else {
        chat_prompt(question, effort)
    }
}

struct TimingAccum {
    sum: FullTimings,
    steps: usize,
}

impl TimingAccum {
    fn new() -> Self {
        Self {
            sum: FullTimings::default(),
            steps: 0,
        }
    }

    fn add(&mut self, t: &FullTimings) {
        self.sum.gdp_s += t.gdp_s;
        self.sum.attention_s += t.attention_s;
        self.sum.router_s += t.router_s;
        self.sum.copy_s += t.copy_s;
        self.sum.experts_s += t.experts_s;
        self.sum.output_s += t.output_s;
        self.sum.other_s += t.other_s;
        self.sum.total_s += t.total_s;
        self.sum.overlap.add(&t.overlap);
        self.steps += 1;
    }

    fn average(&self) -> FullTimings {
        if self.steps == 0 {
            return FullTimings::default();
        }
        let inv = 1.0 / self.steps as f64;
        let mut overlap = self.sum.overlap;
        overlap.scale(inv);
        FullTimings {
            gdp_s: self.sum.gdp_s * inv,
            attention_s: self.sum.attention_s * inv,
            router_s: self.sum.router_s * inv,
            copy_s: self.sum.copy_s * inv,
            experts_s: self.sum.experts_s * inv,
            output_s: self.sum.output_s * inv,
            other_s: self.sum.other_s * inv,
            total_s: self.sum.total_s * inv,
            overlap,
        }
    }
}

fn timings_json(t: &FullTimings) -> serde_json::Value {
    let o = &t.overlap;
    serde_json::json!({
        "total_ms": t.total_s * 1e3,
        "router_ms": t.router_s * 1e3,
        "copy_ms": t.copy_s * 1e3,
        "experts_ms": t.experts_s * 1e3,
        "gdp_ms": t.gdp_s * 1e3,
        "attention_ms": t.attention_s * 1e3,
        "output_ms": t.output_s * 1e3,
        "other_ms": t.other_s * 1e3,
        "overlap_layers": o.layers,
        "overlap_vram_hits": o.vram_hits,
        "overlap_misses": o.misses,
        "overlap_gpu_experts": o.gpu_experts,
        "overlap_pcie_experts": o.pcie_experts,
        "overlap_cpu_experts": o.cpu_experts,
        "overlap_probes": o.probes,
        "overlap_cpu_late_layers": o.cpu_late_layers,
        "overlap_gpu_late_layers": o.gpu_late_layers,
        "overlap_contended_layers": o.contended_layers,
        "overlap_cpu_work_ms": o.cpu_work_s * 1e3,
        "overlap_host_wait_ms": o.host_wait_s * 1e3,
        "overlap_gpu_idle_wait_ms": o.gpu_idle_wait_s * 1e3,
        "overlap_gpu_work_ms": o.gpu_work_s * 1e3,
        "overlap_gpu_router_ms": o.gpu_router_s * 1e3,
        "overlap_gpu_attention_ms": o.gpu_attn_s * 1e3,
        "overlap_gpu_experts_ms": o.gpu_experts_s * 1e3,
        "overlap_gpu_combine_ms": o.gpu_combine_s * 1e3,
        "overlap_overlap_ms": o.overlap_s * 1e3,
        "overlap_ratio": o.overlap_ratio(),
    })
}

fn print_timing(label: &str, avg: &FullTimings) {
    let ms = 1e3;
    println!(
        "[timing] {label}: avg total {:.3} ms | router {:.3} | copy {:.3} | experts {:.3} | gdp {:.3} | attention {:.3} | output {:.3} | other {:.3}",
        avg.total_s * ms,
        avg.router_s * ms,
        avg.copy_s * ms,
        avg.experts_s * ms,
        avg.gdp_s * ms,
        avg.attention_s * ms,
        avg.output_s * ms,
        avg.other_s * ms
    );
    let o = &avg.overlap;
    if o.layers > 0 {
        println!(
            "[overlap] {label}: layers {} | hits {} misses {} | gpu {} pcie {} cpu {} probes {} | cpu_late {} gpu_late {}",
            o.layers,
            o.vram_hits,
            o.misses,
            o.gpu_experts,
            o.pcie_experts,
            o.cpu_experts,
            o.probes,
            o.cpu_late_layers,
            o.gpu_late_layers
        );
        println!(
            "[overlap] {label}: cpu_work {:.3} ms | gpu_work {:.3} ms | host_wait {:.3} ms | gpu_idle {:.3} ms | overlap {:.3} ms ({:.1}%) | outside_gpu {:.3} ms",
            o.cpu_work_s * ms,
            o.gpu_work_s * ms,
            o.host_wait_s * ms,
            o.gpu_idle_wait_s * ms,
            o.overlap_s * ms,
            o.overlap_ratio() * 100.0,
            (avg.total_s - o.gpu_work_s).max(0.0) * ms
        );
        println!(
            "[overlap] {label}: gpu router {:.3} ms | attention {:.3} ms | experts {:.3} ms | combine {:.3} ms",
            o.gpu_router_s * ms,
            o.gpu_attn_s * ms,
            o.gpu_experts_s * ms,
            o.gpu_combine_s * ms
        );
    }
}

fn print_overlap_summary(model: &NanoFullModel) {
    if let Some((share, fixed, stats)) = model.moe.overlap_pcie_summary() {
        println!(
            "[overlap] final share {:.1}% mode={} | layers={} misses={} pcie={} cpu={} probes={} increases={} decreases={}",
            share,
            if fixed { "fixed" } else { "adaptive" },
            stats.layers,
            stats.misses,
            stats.pcie_experts,
            stats.cpu_experts,
            stats.probes,
            stats.increases,
            stats.decreases
        );
    }
}

fn cmd_tokenize(args: &[String]) -> Result<(), String> {
    let model_path = get_opt(args, "--model")?.ok_or("--model is required")?;
    let (question, _) = prompt_source(args, Path::new(QUESTIONS))?;
    let raw = has_flag(args, "--raw");
    let effort = get_opt(args, "--reasoning-effort")?.unwrap_or_else(|| "low".into());
    let rendered = render_prompt(&question, raw, &effort);
    let gguf = GgufFile::open(&model_path)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let tokens = tokenizer.encode(&rendered, None);
    println!(
        "{}",
        serde_json::json!({
            "rendered_prompt": rendered,
            "n_prompt_tokens": tokens.len(),
            "prompt_tokens": tokens,
        })
    );
    Ok(())
}

fn cmd_generate(args: &[String]) -> Result<(), String> {
    let model_path = get_opt(args, "--model")?.ok_or("--model is required")?;
    let (question, _) = prompt_source(args, Path::new(QUESTIONS))?;
    let raw = has_flag(args, "--raw");
    let effort = get_opt(args, "--reasoning-effort")?.unwrap_or_else(|| "low".into());
    let rendered = render_prompt(&question, raw, &effort);
    let n_gen = parse_usize(args, "--n-gen", 24)?;
    let slots = parse_usize(args, "--expert-slots", 1000)?;
    let timing = has_flag(args, "--timing");
    let show_warehouse = has_flag(args, "--warehouse-status");
    let out_dir = get_opt(args, "--out-dir")?;
    let ctx_opt = get_opt(args, "--ctx")?
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --ctx: {v}")))
        .transpose()?;
    let prefill_chunk = match get_opt(args, "--prefill-chunk")? {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid --prefill-chunk: {v}"))?,
        None => 8192,
    };
    if prefill_chunk == 0 {
        return Err("--prefill-chunk must be >= 1".into());
    }

    let t_load = Instant::now();
    let cpu = NanoCpuModel::open(Path::new(&model_path))?;
    let tokenizer = Tokenizer::from_gguf(&cpu.gguf)?;
    let prompt_tokens = tokenizer.encode(&rendered, None);
    let max_needed = prompt_tokens.len() + n_gen + 16;
    let max_tokens = match ctx_opt {
        Some(v) if v < max_needed => {
            return Err(format!(
                "--ctx {v} is too small for {} prompt tokens and {n_gen} generated tokens",
                prompt_tokens.len()
            ))
        }
        Some(v) => v,
        None => max_needed,
    };
    let eos = tokenizer.eos_id;
    let warehouse_cfg = warehouse_config(args, &cpu, false)?;
    let stream = GpuStream::new()?;
    let mut model = NanoFullModel::from_cpu(cpu, slots, max_tokens, warehouse_cfg, &stream)?;
    configure_cpu_experts_from_args(args, &mut model, &stream)?;
    let slot_bytes = model.moe.slot_bytes_total();
    let free_bytes = swik::gpu::free_mem_bytes(0).unwrap_or(0);
    println!(
        "[model] loaded in {:.2}s, expert slots {} ({:.3} GiB), free VRAM {:.3} GiB, max_tokens {}, prompt {} tokens",
        t_load.elapsed().as_secs_f64(),
        model.moe.slot_total,
        slot_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        max_tokens,
        prompt_tokens.len()
    );

    let mut prompt_timings = TimingAccum::new();
    let mut decode_timings = TimingAccum::new();
    let prompt_start = Instant::now();
    let mut next_token = None;
    let batch_prompt = prompt_tokens.len() > 100
        && !has_flag(args, "--cpu-experts")
        && !has_flag(args, "--no-prefill-batch");
    if batch_prompt {
        let n_chunks = prompt_tokens.len().div_ceil(prefill_chunk);
        for (ci, part) in prompt_tokens.chunks(prefill_chunk).enumerate() {
            let last = ci + 1 == n_chunks;
            let part_u32: Vec<u32> = part
                .iter()
                .map(|&t| u32::try_from(t).map_err(|_| "prompt token id overflows u32"))
                .collect::<Result<_, _>>()?;
            let step = model.forward_prompt_chunk(&part_u32, false, last, timing, &stream)?;
            if timing {
                prompt_timings.add(&step.timings);
            }
            if last {
                next_token = step.next_token;
            }
        }
    } else {
        for (i, &token) in prompt_tokens.iter().enumerate() {
            let last = i + 1 == prompt_tokens.len();
            let token = u32::try_from(token).map_err(|_| "prompt token id overflows u32")?;
            let step = model.forward_token(token, false, last, timing, &stream)?;
            if timing {
                prompt_timings.add(&step.timings);
            }
            if last {
                next_token = step.next_token;
            }
        }
    }
    let prompt_secs = prompt_start.elapsed().as_secs_f64();
    let boundary_start = Instant::now();
    let replanned = model.moe.prompt_boundary(&stream)?;
    let prompt_boundary_secs = boundary_start.elapsed().as_secs_f64();
    if replanned > 0 {
        eprintln!("[counts] prompt boundary replanned placement ({replanned} RAM experts loaded)");
    }
    let mut current = next_token.ok_or("prompt produced no next token")? as usize;

    let mut answer_tokens: Vec<usize> = Vec::new();
    let mut stopped_on_eog = false;
    let mut stop_reason = "length";
    let decode_start = Instant::now();
    let mut decode_steps = 0usize;
    while answer_tokens.len() < n_gen {
        if eos.is_some_and(|e| current == e) {
            stopped_on_eog = true;
            stop_reason = "eog";
            break;
        }
        answer_tokens.push(current);
        if answer_tokens.len() >= n_gen {
            break;
        }
        let token = u32::try_from(current).map_err(|_| "answer token id overflows u32")?;
        let step = model.forward_token(token, false, true, timing, &stream)?;
        if timing {
            decode_timings.add(&step.timings);
        }
        decode_steps += 1;
        current = step.next_token.ok_or("generation produced no next token")? as usize;
    }
    model.moe.save_counts()?;
    let decode_secs = decode_start.elapsed().as_secs_f64();
    let mut all_tokens = prompt_tokens.clone();
    all_tokens.extend_from_slice(&answer_tokens);
    let generated_text = tokenizer.decode(&answer_tokens);

    let mut decode_avg = decode_timings.average();
    if timing {
        print_timing("decode", &decode_avg);
        let prompt_avg = prompt_timings.average();
        print_timing("prompt", &prompt_avg);
    } else {
        decode_avg = FullTimings::default();
    }
    print_overlap_summary(&model);
    println!(
        "[generate] n_prompt={} n_generated={} stop_reason={} prompt_time={:.3}s prompt_boundary={:.3}s decode_time={:.3}s decode_steps={}",
        prompt_tokens.len(),
        answer_tokens.len(),
        stop_reason,
        prompt_secs,
        prompt_boundary_secs,
        decode_secs,
        decode_steps
    );
    println!("[generate] generated_text: {generated_text}");

    if let Some(dir) = out_dir {
        let dir = PathBuf::from(dir);
        fs::create_dir_all(&dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
        fs::write(dir.join("generated.txt"), &generated_text)
            .map_err(|e| format!("failed to write generated.txt: {e}"))?;
        let json = serde_json::json!({
            "model": model_path,
            "prompt": question,
            "rendered_prompt": rendered,
            "prompt_tokens": prompt_tokens,
            "answer_tokens": answer_tokens,
            "all_tokens": all_tokens,
            "n_prompt_tokens": prompt_tokens.len(),
            "n_generated": answer_tokens.len(),
            "n_gen_requested": n_gen,
            "stop_reason": stop_reason,
            "stopped_on_eog": stopped_on_eog,
            "expert_slots": model.moe.slot_total,
            "expert_slots_requested": slots,
            "slot_bytes": slot_bytes,
            "max_tokens": max_tokens,
            "generated_text": generated_text,
            "timing": timing,
            "prompt_time_s": prompt_secs,
            "prompt_boundary_s": prompt_boundary_secs,
            "ttft_s": prompt_secs + prompt_boundary_secs,
            "decode_time_s": decode_secs,
            "decode_steps": decode_steps,
            "decode_avg_ms": timings_json(&decode_avg),
            "prompt_avg_ms": timings_json(&prompt_timings.average()),
        });
        fs::write(
            dir.join("tokens.json"),
            serde_json::to_string_pretty(&json).unwrap() + "\n",
        )
        .map_err(|e| format!("failed to write tokens.json: {e}"))?;
        println!("[generate] wrote {}", dir.display());
    }
    if show_warehouse {
        print!("{}", model.moe.warehouse.format_status());
        println!("{}", model.moe.warehouse.format_stats());
    }
    Ok(())
}

/// One recorded token sequence in the `SWIKEXP1` format.
struct ExpertRecord {
    layer_ids: Vec<u32>,
    n_experts: usize,
    n_used: usize,
    n_total: usize,
    experts: Vec<u16>,
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_expert_record(path: &str) -> Result<ExpertRecord, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    if bytes.len() < 36 || &bytes[..8] != b"SWIKEXP1" {
        return Err(format!("{path}: not a SWIKEXP1 expert record"));
    }
    let version = read_u32_le(&bytes, 8);
    if version != 1 {
        return Err(format!("{path}: unsupported record version {version}"));
    }
    let n_layers = read_u32_le(&bytes, 12) as usize;
    let n_experts = read_u32_le(&bytes, 16) as usize;
    let n_used = read_u32_le(&bytes, 20) as usize;
    let n_prompt = read_u32_le(&bytes, 24) as usize;
    let n_generated = read_u32_le(&bytes, 28) as usize;
    let n_total = read_u32_le(&bytes, 32) as usize;
    if n_total != n_prompt + n_generated {
        return Err(format!(
            "{path}: total {n_total} != prompt {n_prompt} + generated {n_generated}"
        ));
    }
    let ids_off = 36usize;
    let data_off = ids_off + n_layers * 4;
    let n_values = n_total
        .checked_mul(n_layers)
        .and_then(|v| v.checked_mul(n_used))
        .ok_or_else(|| format!("{path}: record size overflow"))?;
    let data_end = data_off
        .checked_add(n_values * 2)
        .ok_or_else(|| format!("{path}: record size overflow"))?;
    if bytes.len() < data_end {
        return Err(format!(
            "{path}: truncated record ({} bytes, need {data_end})",
            bytes.len()
        ));
    }
    let mut layer_ids = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let v = read_u32_le(&bytes, ids_off + i * 4) as i32;
        if v < 0 {
            return Err(format!("{path}: negative layer id {v}"));
        }
        layer_ids.push(v as u32);
    }
    let mut experts = Vec::with_capacity(n_values);
    for i in 0..n_values {
        let off = data_off + i * 2;
        let v = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        if v as usize >= n_experts {
            return Err(format!(
                "{path}: expert {v} out of range for n_experts={n_experts}"
            ));
        }
        experts.push(v);
    }
    Ok(ExpertRecord {
        layer_ids,
        n_experts,
        n_used,
        n_total,
        experts,
    })
}

fn cmd_warehouse(args: &[String]) -> Result<(), String> {
    let model_path = get_opt(args, "--model")?.ok_or("--model is required")?;
    let slots = parse_usize(args, "--expert-slots", 1000)?;
    let cpu = NanoCpuModel::open(Path::new(&model_path))?;
    let cfg = cpu.cfg.clone();
    let layout = NanoLayout::from_gguf(&cpu.gguf)?;
    let n_moe = (0..cfg.n_layer).filter(|&il| cfg.is_moe(il)).count();
    if n_moe == 0 {
        return Err("model has no MoE layers".into());
    }
    if slots < n_moe * cfg.n_expert_used {
        return Err(format!(
            "expert slot total {slots} is below {n_moe} layers x {} used experts",
            cfg.n_expert_used
        ));
    }
    let base_slots = slots / n_moe;
    let extra_slots = slots % n_moe;
    let mut layer_configs = Vec::with_capacity(n_moe);
    let mut layer_index = 0usize;
    for il in 0..cfg.n_layer {
        if !cfg.is_moe(il) {
            continue;
        }
        let capacity = base_slots + usize::from(layer_index < extra_slots);
        layer_index += 1;
        layer_configs.push(LayerConfig {
            layer: il as u32,
            slot_capacity: capacity,
        });
    }
    let mut down_dtypes = std::collections::HashMap::new();
    for il in 0..cfg.n_layer {
        if !cfg.is_moe(il) {
            continue;
        }
        let info = cpu
            .gguf
            .tensor_info(&format!("blk.{il}.ffn_down_exps.weight"))?;
        down_dtypes.insert(il, info.dtype);
    }
    let mut specs = Vec::with_capacity(layout.experts.len());
    for e in &layout.experts {
        let up_bytes = usize::try_from(e.up_bytes)
            .map_err(|_| "expert up size overflows usize".to_string())?;
        let down_bytes = usize::try_from(e.down_bytes)
            .map_err(|_| "expert down size overflows usize".to_string())?;
        specs.push(ExpertSpec {
            layer: e.layer as u32,
            expert: e.expert as u32,
            up: ExpertPart {
                file_offset: e.up_offset,
                bytes: up_bytes,
            },
            down: ExpertPart {
                file_offset: e.down_offset,
                bytes: down_bytes,
            },
            cpu_copy_bytes: unpacked_down_bytes(
                *down_dtypes
                    .get(&e.layer)
                    .ok_or_else(|| format!("missing down dtype for layer {}", e.layer))?,
                cfg.moe_latent_size,
                cfg.n_ff_exp[e.layer],
            )?,
        });
    }
    let warehouse_cfg = warehouse_config(args, &cpu, true)?;
    let mut wh = ExpertWarehouse::new(None, specs, layer_configs, warehouse_cfg, None)?;
    println!(
        "[warehouse] plan: model={} experts={} expert_bytes={:.3} GiB slots={} pinned={} direct_io={} cpu_copies={} preload={}",
        model_path,
        wh.expert_count(),
        wh.total_expert_bytes() as f64 / GIB as f64,
        slots,
        wh.config().pinned_ram,
        wh.config().direct_io,
        wh.config().cpu_copies,
        wh.config().preload_all_ram
    );
    if wh.config().preload_all_ram {
        let loaded = wh.preload_all_to_ram(None)?;
        if loaded != wh.expert_count() {
            return Err(format!(
                "preload loaded {loaded} of {} experts",
                wh.expert_count()
            ));
        }
    }
    let record_path = get_opt(args, "--record")?;
    let load_all = has_flag(args, "--load-all");
    if load_all && record_path.is_some() {
        return Err("give only one of --load-all and --record".into());
    }
    let stats_before = wh.stats().clone();
    if let Some(path) = record_path {
        let rec = read_expert_record(&path)?;
        if rec.n_experts != cfg.n_expert {
            return Err(format!(
                "{path}: record has {} experts but model has {}",
                rec.n_experts, cfg.n_expert
            ));
        }
        let stride = rec.layer_ids.len() * rec.n_used;
        for t in 0..rec.n_total {
            for (li, &layer) in rec.layer_ids.iter().enumerate() {
                let start = t * stride + li * rec.n_used;
                let ids: Vec<u32> = rec.experts[start..start + rec.n_used]
                    .iter()
                    .map(|&v| v as u32)
                    .collect();
                wh.ensure_experts(layer, &ids, None)?;
            }
        }
        println!(
            "[warehouse] simulated record {}: {} tokens, {} layers",
            path,
            rec.n_total,
            rec.layer_ids.len()
        );
    } else {
        // Default (and explicit --load-all): simulate loading every expert
        // once in layer order.  This shows which experts the RAM budget and
        // VRAM slots can hold after a full sweep.
        for e in &layout.experts {
            wh.ensure_experts(e.layer as u32, &[e.expert as u32], None)?;
        }
        println!(
            "[warehouse] simulated loading all {} experts",
            layout.experts.len()
        );
    }
    let stats_after = wh.stats().clone();
    println!(
        "[warehouse] simulation delta: ensure_calls={} ssd_reads={} ssd_bytes={:.3} GiB d2h_bytes={:.3} GiB ram_evictions={} vram_loads={}",
        stats_after.ensure_calls.saturating_sub(stats_before.ensure_calls),
        stats_after.ssd_reads.saturating_sub(stats_before.ssd_reads),
        (stats_after.ssd_bytes.saturating_sub(stats_before.ssd_bytes)) as f64 / GIB as f64,
        (stats_after.d2h_bytes.saturating_sub(stats_before.d2h_bytes)) as f64 / GIB as f64,
        stats_after.ram_evictions.saturating_sub(stats_before.ram_evictions),
        stats_after.vram_loads.saturating_sub(stats_before.vram_loads)
    );
    print!("{}", wh.format_status());
    println!("{}", wh.format_stats());
    Ok(())
}

fn cmd_eval_tokens(args: &[String]) -> Result<(), String> {
    let model_path = get_opt(args, "--model")?.ok_or("--model is required")?;
    let tokens_path = get_opt(args, "--tokens")?.ok_or("--tokens is required")?;
    let logits_out = get_opt(args, "--logits-out")?.ok_or("--logits-out is required")?;
    let slots = parse_usize(args, "--expert-slots", 1000)?;
    let timeline = has_flag(args, "--timeline");
    let hit_timeline = has_flag(args, "--hit-timeline");
    let timing = has_flag(args, "--timing") || timeline;
    let warmup = has_flag(args, "--warmup");
    let show_warehouse = has_flag(args, "--warehouse-status");
    let ctx_opt = get_opt(args, "--ctx")?
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --ctx: {v}")))
        .transpose()?;
    let prompt_tokens_opt = get_opt(args, "--prompt-tokens")?
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --prompt-tokens: {v}")))
        .transpose()?;

    let text = fs::read_to_string(&tokens_path)
        .map_err(|e| format!("failed to read {tokens_path}: {e}"))?;
    let tokens_json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{tokens_path}: {e}"))?;
    let all_tokens: Vec<u32> = tokens_json
        .get("all_tokens")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{tokens_path}: missing all_tokens"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| format!("{tokens_path}: invalid token id"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if all_tokens.is_empty() {
        return Err(format!("{tokens_path}: all_tokens is empty"));
    }
    let max_tokens = match ctx_opt {
        Some(v) if v < all_tokens.len() => {
            return Err(format!(
                "--ctx {v} is smaller than {} tokens in the file",
                all_tokens.len()
            ))
        }
        Some(v) => v,
        None => all_tokens.len(),
    };

    let t_load = Instant::now();
    let cpu = NanoCpuModel::open(Path::new(&model_path))?;
    let n_vocab = cpu.cfg.n_vocab;
    let warehouse_cfg = warehouse_config(args, &cpu, false)?;
    let stream = GpuStream::new()?;
    let mut model = NanoFullModel::from_cpu(cpu, slots, max_tokens, warehouse_cfg, &stream)?;
    configure_cpu_experts_from_args(args, &mut model, &stream)?;
    let slot_bytes = model.moe.slot_bytes_total();
    let free_bytes = swik::gpu::free_mem_bytes(0).unwrap_or(0);
    println!(
        "[model] loaded in {:.2}s, expert slots {} ({:.3} GiB), free VRAM {:.3} GiB, max_tokens {}, replay {} tokens",
        t_load.elapsed().as_secs_f64(),
        model.moe.slot_total,
        slot_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        max_tokens,
        all_tokens.len()
    );
    let mut rows: Vec<Option<Vec<f32>>> = Vec::with_capacity(all_tokens.len());
    let mut acc = TimingAccum::new();
    if warmup {
        model.moe.set_overlap_paused(true);
        model.reset_state(&stream)?;
        for &token in &all_tokens {
            let _ = model.forward_token(token, false, false, false, &stream)?;
            let _ = model.moe.sample_cpu_contention();
        }
        stream.sync()?;
        model.reset_state(&stream)?;
        model.moe.set_overlap_paused(false);
        model.moe.reset_counts();
        println!("[warmup] one GPU-only pass over {} tokens completed; state reset", all_tokens.len());
    }
    let t_run = Instant::now();
    let mut hit_window_hits = 0u64;
    let mut hit_window_calls = 0u64;
    let mut hit_window_start = 0usize;
    let used_per_token = model.moe.expert_used_per_token() as u64;
    for (token_index, &token) in all_tokens.iter().enumerate() {
        let before_stats = if hit_timeline {
            Some(model.moe.warehouse_stats())
        } else {
            None
        };
        let step = model.forward_token(token, true, false, timing, &stream)?;
        let logits = step.logits.ok_or("eval step produced no logits")?;
        if logits.len() != n_vocab {
            return Err(format!(
                "logits length {} does not match n_vocab {n_vocab}",
                logits.len()
            ));
        }
        if logits.iter().any(|v| !v.is_finite()) {
            return Err("GPU logits contain a non-finite value".into());
        }
        rows.push(Some(logits));
        if timing {
            acc.add(&step.timings);
        }
        if timeline {
            let o = &step.timings.overlap;
            let share = model
                .moe
                .overlap_pcie_summary()
                .map(|(share, _, _)| share)
                .unwrap_or(0.0);
            println!(
                "[timeline] token {} total {:.2} ms | share {:.1}% | gpu_work {:.2} | outside_gpu {:.2} | cpu_work {:.2} | host_wait {:.2} | gpu_idle {:.2} | overlap {:.2} ({:.1}%) | hits {} misses {} pcie {} cpu {} | cpu_late {} gpu_late {} probes {} contended {}",
                token_index,
                step.timings.total_s * 1e3,
                share,
                o.gpu_work_s * 1e3,
                (step.timings.total_s - o.gpu_work_s).max(0.0) * 1e3,
                o.cpu_work_s * 1e3,
                o.host_wait_s * 1e3,
                o.gpu_idle_wait_s * 1e3,
                o.overlap_s * 1e3,
                o.overlap_ratio() * 100.0,
                o.vram_hits,
                o.misses,
                o.pcie_experts,
                o.cpu_experts,
                o.cpu_late_layers,
                o.gpu_late_layers,
                o.probes,
                o.contended_layers
            );
        }
        let after_stats = if hit_timeline {
            Some(model.moe.warehouse_stats())
        } else {
            None
        };
        if prompt_tokens_opt == Some(token_index + 1) {
            let loaded = model.moe.prompt_boundary(&stream)?;
            eprintln!(
                "[counts] prompt boundary after {} tokens replanned placement ({loaded} RAM experts loaded)",
                token_index + 1
            );
        }
        if let (Some(before), Some(after)) = (before_stats, after_stats) {
            hit_window_hits += after.vram_hits.saturating_sub(before.vram_hits);
            hit_window_calls += after.ensure_calls.saturating_sub(before.ensure_calls);
            if (token_index + 1) % 128 == 0 || token_index + 1 == all_tokens.len() {
                let req = hit_window_calls * used_per_token;
                let pct = if req > 0 {
                    hit_window_hits as f64 * 100.0 / req as f64
                } else {
                    0.0
                };
                println!(
                    "[hit] tokens {}-{}: {}/{} = {:.2}%",
                    hit_window_start + 1,
                    token_index + 1,
                    hit_window_hits,
                    req,
                    pct
                );
                hit_window_hits = 0;
                hit_window_calls = 0;
                hit_window_start = token_index + 1;
            }
        }
    }
    model.moe.save_counts()?;
    let run_secs = t_run.elapsed().as_secs_f64();
    write_swiklog1(Path::new(&logits_out), &all_tokens, n_vocab, &rows)?;
    if timing {
        print_timing("eval", &acc.average());
    }
    print_overlap_summary(&model);
    println!(
        "[eval] wrote {} rows x {} vocab to {} in {:.3}s ({} tokens)",
        rows.len(),
        n_vocab,
        logits_out,
        run_secs,
        all_tokens.len()
    );
    if show_warehouse {
        print!("{}", model.moe.warehouse.format_status());
        println!("{}", model.moe.warehouse.format_stats());
    }
    Ok(())
}

fn cmd_prefill(args: &[String]) -> Result<(), String> {
    let model_path = get_opt(args, "--model")?.ok_or("--model is required")?;
    let tokens_path = get_opt(args, "--tokens")?.ok_or("--tokens is required")?;
    let logits_out = get_opt(args, "--logits-out")?;
    let slots = parse_usize(args, "--expert-slots", 5000)?;
    let chunk = parse_usize(args, "--prefill-chunk", 1024)?;
    if chunk == 0 {
        return Err("--prefill-chunk must be >= 1".into());
    }
    let timing = has_flag(args, "--timing");
    let no_prefill_batch = has_flag(args, "--no-prefill-batch");
    let show_warehouse = has_flag(args, "--warehouse-status");
    let ctx_opt = get_opt(args, "--ctx")?
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --ctx: {v}")))
        .transpose()?;
    let prompt_opt = get_opt(args, "--prompt-tokens")?
        .map(|v| v.parse::<usize>().map_err(|_| format!("invalid --prompt-tokens: {v}")))
        .transpose()?;
    if has_flag(args, "--cpu-experts") {
        return Err(
            "prefill batch path is GPU-only; the CPU/PCIe split is not yet wired into prompt chunks"
                .into(),
        );
    }
    let text = fs::read_to_string(&tokens_path)
        .map_err(|e| format!("failed to read {tokens_path}: {e}"))?;
    let tokens_json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{tokens_path}: {e}"))?;
    let mut all_tokens: Vec<u32> = tokens_json
        .get("all_tokens")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{tokens_path}: missing all_tokens"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| format!("{tokens_path}: invalid token id"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if all_tokens.is_empty() {
        return Err(format!("{tokens_path}: all_tokens is empty"));
    }
    if let Some(n) = prompt_opt {
        if n == 0 || n > all_tokens.len() {
            return Err(format!(
                "--prompt-tokens {n} must be in 1..={} for this file",
                all_tokens.len()
            ));
        }
        all_tokens.truncate(n);
    }
    let max_tokens = match ctx_opt {
        Some(v) if v < all_tokens.len() => {
            return Err(format!(
                "--ctx {v} is smaller than {} prompt tokens",
                all_tokens.len()
            ))
        }
        Some(v) => v,
        None => all_tokens.len().saturating_add(1),
    };

    let t_load = Instant::now();
    let cpu = NanoCpuModel::open(Path::new(&model_path))?;
    let n_vocab = cpu.cfg.n_vocab;
    let warehouse_cfg = warehouse_config(args, &cpu, false)?;
    let stream = GpuStream::new()?;
    let mut model = NanoFullModel::from_cpu(cpu, slots, max_tokens, warehouse_cfg, &stream)?;
    let slot_bytes = model.moe.slot_bytes_total();
    let free_bytes = swik::gpu::free_mem_bytes(0).unwrap_or(0);
    println!(
        "[model] loaded in {:.2}s, expert slots {} ({:.3} GiB), free VRAM {:.3} GiB, max_tokens {}, prompt {} tokens, chunk {}",
        t_load.elapsed().as_secs_f64(),
        model.moe.slot_total,
        slot_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        max_tokens,
        all_tokens.len(),
        chunk
    );

    let t_run = Instant::now();
    let mut total = FullTimings::default();
    let mut next_token = None;
    let mut last_logits = None;
    let n_chunks = if no_prefill_batch {
        all_tokens.len()
    } else {
        all_tokens.len().div_ceil(chunk)
    };
    if no_prefill_batch {
        for (ci, &token) in all_tokens.iter().enumerate() {
            let last = ci + 1 == n_chunks;
            let step = model.forward_token(
                token,
                last && logits_out.is_some(),
                last,
                timing,
                &stream,
            )?;
            total.gdp_s += step.timings.gdp_s;
            total.attention_s += step.timings.attention_s;
            total.router_s += step.timings.router_s;
            total.copy_s += step.timings.copy_s;
            total.experts_s += step.timings.experts_s;
            total.output_s += step.timings.output_s;
            total.other_s += step.timings.other_s;
            total.total_s += step.timings.total_s;
            if last {
                next_token = step.next_token;
                last_logits = step.logits;
            }
        }
    } else {
        for (ci, part) in all_tokens.chunks(chunk).enumerate() {
            let last = ci + 1 == n_chunks;
            let step = model.forward_prompt_chunk(
                part,
                last && logits_out.is_some(),
                last,
                timing,
                &stream,
            )?;
            total.gdp_s += step.timings.gdp_s;
            total.attention_s += step.timings.attention_s;
            total.router_s += step.timings.router_s;
            total.copy_s += step.timings.copy_s;
            total.experts_s += step.timings.experts_s;
            total.output_s += step.timings.output_s;
            total.other_s += step.timings.other_s;
            total.total_s += step.timings.total_s;
            if last {
                next_token = step.next_token;
                last_logits = step.logits;
            }
        }
    }
    stream.sync()?;
    let run_secs = t_run.elapsed().as_secs_f64();
    let tok_s = if run_secs > 0.0 {
        all_tokens.len() as f64 / run_secs
    } else {
        0.0
    };
    if let Some(path) = logits_out.as_ref() {
        let logits = last_logits.ok_or("last chunk produced no logits")?;
        let last_prompt_token = *all_tokens.last().unwrap();
        write_swiklog1(Path::new(path), &[last_prompt_token], n_vocab, &[Some(logits)])?;
    }
    model.moe.save_counts()?;
    if timing {
        print_timing("prompt", &total);
    }
    println!(
        "[prefill] {} tokens in {:.3}s ({:.1} tok/s), chunks {}, next {}{}",
        all_tokens.len(),
        run_secs,
        tok_s,
        n_chunks,
        next_token
            .map(|t| t.to_string())
            .unwrap_or_else(|| "none".into()),
        logits_out
            .as_ref()
            .map(|p| format!(", logits {p}"))
            .unwrap_or_default()
    );
    if show_warehouse {
        print!("{}", model.moe.warehouse.format_status());
        println!("{}", model.moe.warehouse.format_stats());
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("");
    match mode {
        "tokenize" => cmd_tokenize(&args[2..]),
        "generate" => cmd_generate(&args[2..]),
        "eval-tokens" => cmd_eval_tokens(&args[2..]),
        "prefill" => cmd_prefill(&args[2..]),
        "warehouse" => cmd_warehouse(&args[2..]),
        "-h" | "--help" | "help" | "" => {
            println!("{}", usage());
            Ok(())
        }
        other => Err(format!("unknown mode `{other}`\n{}", usage())),
    }
}
