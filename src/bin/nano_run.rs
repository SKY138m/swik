#![recursion_limit = "512"]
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
use std::time::{Duration, Instant};

use swik::dflash::SuffixDrafter;
use swik::gguf::GgufFile;
use swik::probe::{default_cache_path, load_cache};
use swik::gpu::GpuStream;
use swik::nano::config::KvFormat;
use swik::nano::cpu::{NanoCpuModel, write_swiklog1};
use swik::nano::expert::copy::unpacked_down_bytes;
use swik::nano::expert::pcie::PCIE_MISS_SHARE_PCT;
use swik::nano::expert::CpuKernel;
use swik::nano::layout::NanoLayout;
use swik::nano_full::{FullTimings, NanoFullModel};
use swik::nano_mtp::{
    DEFAULT_MTP_EXPERTS, MtpLoadOptions, NanoMtpModel, choose_mtp_expert_tier,
    estimate_mtp_vram_bytes, mtp_expert_fallback_candidates,
};
use swik::tokenizer::Tokenizer;
use swik::warehouse::{
    CountsConfig, ExpertPart, ExpertSpec, ExpertWarehouse, LayerConfig, ReplacePolicy,
    WarehouseConfig,
    default_ram_expert_limit, default_ram_pressure_thresholds,
};

const QUESTIONS: &str = "benchmarks/expert_usage/questions.json";
const DEFAULT_MTP_COUNTS: &str = "benchmarks/nano_cpu/mtp_expert_counts.json";

fn usage() -> &'static str {
    "usage:\n  nano_run tokenize --model PATH --prompt TEXT [--raw] [--reasoning-effort low]\n  nano_run generate --model PATH --prompt TEXT [--out-dir DIR] [--n-gen N] [--progress-seconds N] [--expert-slots N] [--ctx N] [--prefill-chunk N] [--no-prefill-batch] [--share-kv] [--timing] [--hit-timeline] [--defer-prompt-refill] [--gpu-profile] [--moe-graph] [--raw] [--reasoning-effort low] [--cpu-experts] [--cpu-threads N] [--cpu-kernel NAME] [--pcie-share PCT] [--pcie-initial PCT] [--pcie-miss] [--replace lru|score] [--freeze-placement] [--counts-file PATH] [--default-counts PATH] [--no-warm-start] [--warehouse-status]\n  nano_run mtp-calibrate --model PATH --mtp-model PATH --prompts FILE [--limit N] [--expert-slots N] [--mtp-kv N] [--mtp-prefill N] [--out PATH]\n  nano_run eval-tokens --model PATH --tokens TOKENS.json --logits-out LOGITS.swiklog [--expert-slots N] [--ctx N] [--share-kv] [--timing] [--timeline] [--hit-timeline] [--warmup] [--force-resident] [--gpu-profile] [--moe-graph] [--cpu-experts] [--cpu-threads N] [--cpu-kernel NAME] [--pcie-share PCT] [--pcie-initial PCT] [--pcie-miss] [--replace lru|score] [--freeze-placement] [--counts-file PATH] [--default-counts PATH] [--no-warm-start] [--prompt-tokens N] [--warehouse-status]\n  nano_run prefill --model PATH --tokens TOKENS.json [--logits-out FILE] [--prefill-chunk N] [--no-prefill-batch] [--expert-slots N] [--ctx N] [--share-kv] [--timing] [--replace lru|score] [--counts-file PATH] [--default-counts PATH] [--no-warm-start] [--warehouse-status]\n  --cpu-experts runs VRAM-resident experts on the GPU and missed experts on the CPU while the GPU computes attention; --pcie-share PCT freezes that percentage of misses to the GPU, --pcie-initial PCT sets only the adaptive starting value, and without either the stored PC share is the initial adaptive value; --pcie-miss experiments with one of four shares per missed-expert count instead of one adaptive share; it can change greedy answers because the current CPU and GPU expert paths are not bitwise identical on every input\n  --gpu-profile prints event-span group times, kernel launch counts, and host gaps for ordinary decode or eval-tokens (GPU-only path, MTP off); it starts after 8 tokens and adds one token-boundary sync\n  --force-resident (eval-tokens) is the upper-bound diagnostic: after the router returns, non-resident experts are replaced by distinct resident experts, so no RAM/SSD/VRAM expert copy occurs. Answers intentionally differ; use --warmup so each layer has resident experts\n  --moe-graph enables the per-layer MoE expert-compute HIP graphs. It is off by default: on this PC the graph build reduced launches but was slightly slower in unprofiled A/B (results in benchmarks/nano_cpu/README.md)\n  --timeline prints one overlap timeline line per eval token; --hit-timeline prints VRAM hit counts every 128 tokens for eval-tokens and the answer-window total for generate; --timing alone prints the token-average phase and overlap summary\n  --defer-prompt-refill (GPU-only non-MTP generate) emits the first token before the post-prompt VRAM/RAM refill and continues the refill in small slices between decode steps, finishing any remaining copies after the answer; the first token comes sooner but decode is slower and a long answer can end later, so it is off by default\n  --warmup runs one GPU-only pass over the token list before resetting state and measuring, so the VRAM/RAM cache is warm (used for hit-rate tests)\n  --cpu-threads/--cpu-kernel override the stored PC probe choice\n  --replace selects VRAM replacement (default score; lru is also available); --freeze-placement keeps the loaded placement and requires --cpu-experts (frozen misses go to CPU); --counts-file loads/saves decayed expert counts (fallback --default-counts) and warm-starts placement; --prompt-tokens marks the prompt length for a one-shot replan\n  --prefill-chunk N reads N prompt tokens per batch (default 8192 for generate, 1024 for prefill); prompts of 100 tokens or fewer, and runs with --cpu-experts, use the token-by-token path; --no-prefill-batch forces that path (prefill also accepts it for a last-logits reference run)\n  --mtp-model enables MTP drafting; --mtp-draft N fixes the width 1..3 (0 is ordinary decode), --mtp-auto chooses the width and turns drafting off if it is slower, --mtp-experts N limits the draft router to N resident experts from --mtp-counts (default benchmarks/nano_cpu/mtp_expert_counts.json) or --mtp-expert-ids, --mtp-calibrate runs all 512 experts through a scratch buffer and writes counts to --mtp-calibrate-out; --mtp-kv N sets the rolling draft KV (default 512), --mtp-prefill N fills recent prompt pairs into it (default 128), --mtp-own-head uses the MTP file's embedding and output head instead of the target's, --no-mtp-suffix disables the CPU n-gram suffix shortcut, --mtp-suffix-min N requires at least N suffix tokens (default 0 = current draft width), --mtp-suffix-key N requires a matched suffix of N tokens (default 8), --mtp-suffix-only uses only the CPU suffix drafter (no MTP drafting; requires --mtp-model and --mtp-draft >= 1), --mtp-debug prints one line per draft round, and --ignore-eos keeps generating past the EOG token\n  nano_run warehouse --model PATH [--expert-slots N] [--ram-experts-gib GIB] [--load-all] [--record RECORD.bin]\n  warehouse options: --ram-experts-gib GIB, --pinned-ram, --no-pinned-ram, --direct-io, --no-direct-io, --no-cpu-copies, --preload-ram, --warehouse-status\n  prompt source: --prompt TEXT, --prompt-file PATH, or --question-id ko-01"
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

fn want_share_kv(args: &[String]) -> Result<bool, String> {
    let share = has_flag(args, "--share-kv");
    if share && has_flag(args, "--cpu-experts") {
        return Err("--share-kv cannot be combined with --cpu-experts".into());
    }
    if share && get_opt(args, "--mtp-model")?.is_some() {
        return Err("--share-kv cannot be combined with --mtp-model".into());
    }
    Ok(share)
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
        kv_share: None,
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
    let pcie_miss = has_flag(args, "--pcie-miss");
    if !has_flag(args, "--cpu-experts") {
        if get_opt(args, "--cpu-threads")?.is_some()
            || get_opt(args, "--cpu-kernel")?.is_some()
            || pcie_arg.is_some()
            || pcie_initial_arg.is_some()
            || pcie_miss
        {
            return Err(
                "--cpu-threads/--cpu-kernel/--pcie-share/--pcie-initial/--pcie-miss require --cpu-experts"
                    .into(),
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
    if pcie_arg.is_some() && pcie_miss {
        return Err("give only one of --pcie-share and --pcie-miss".into());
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
        .configure_cpu_experts(kernel, threads, pcie_share, pcie_fixed, pcie_miss)?;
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
        if pcie_fixed {
            "fixed"
        } else if pcie_miss {
            "adaptive-miss"
        } else {
            "adaptive"
        }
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
        let mode = if fixed {
            "fixed"
        } else if model.moe.overlap_pcie_is_per_miss() {
            "adaptive-miss"
        } else {
            "adaptive"
        };
        println!(
            "[overlap] final share {:.1}% mode={} | layers={} misses={} pcie={} cpu={} probes={} increases={} decreases={}",
            share,
            mode,
            stats.layers,
            stats.misses,
            stats.pcie_experts,
            stats.cpu_experts,
            stats.probes,
            stats.increases,
            stats.decreases
        );
        for row in model.moe.overlap_pcie_miss_rows() {
            let mut detail = String::new();
            for (index, (samples, mean_ms)) in row.candidates.iter().enumerate() {
                detail.push_str(&format!(
                    " | {:.1}%: n={}",
                    PCIE_MISS_SHARE_PCT[index], samples
                ));
                if let Some(mean_ms) = mean_ms {
                    detail.push_str(&format!(" mean={mean_ms:.3}ms"));
                }
            }
            println!(
                "[pcie-miss] miss={} layers={} chosen={:.1}%{}",
                row.missed,
                row.layers,
                PCIE_MISS_SHARE_PCT[row.chosen],
                detail
            );
        }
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

fn mtp_top_ids(counts: &[u64], n: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..counts.len() as u32).collect();
    order.sort_by(|&a, &b| {
        counts[b as usize]
            .cmp(&counts[a as usize])
            .then_with(|| a.cmp(&b))
    });
    order.into_iter().take(n).collect()
}

fn load_mtp_counts(path: &str, n_expert: usize) -> Result<Vec<u64>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read MTP counts {path}: {e}"))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let arr = value
        .get("counts")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{path}: missing counts array"))?;
    if arr.len() != n_expert {
        return Err(format!(
            "{path}: expected {n_expert} expert counts, got {}",
            arr.len()
        ));
    }
    arr.iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| format!("{path}: count is not a non-negative integer"))
        })
        .collect()
}

fn save_mtp_counts(path: &str, mtp: &NanoMtpModel) -> Result<(), String> {
    let json = serde_json::json!({
        "format": "swik_mtp_expert_counts_v1",
        "n_expert": mtp.expert_selection_counts.len(),
        "calls": mtp.calls,
        "counts": mtp.expert_selection_counts,
        "top64": mtp_top_ids(&mtp.expert_selection_counts, 64),
        "top128": mtp_top_ids(&mtp.expert_selection_counts, 128),
        "top256": mtp_top_ids(&mtp.expert_selection_counts, 256),
    });
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
    }
    fs::write(path, serde_json::to_string_pretty(&json).unwrap() + "\n")
        .map_err(|e| format!("failed to write MTP counts {path}: {e}"))
}

/// Greedy top-1 and the top-1/top-2 logit margin.
fn top2_margin(logits: &[f32]) -> (u32, f32) {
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

fn argmax_slice(x: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

#[derive(Default, Clone, Copy)]
struct SpecWidthStats {
    rounds: u64,
    drafted: u64,
    accepted: u64,
    emitted: u64,
    time_s: f64,
}

/// Exponential moving average of a measured token rate.  Starts at the first
/// sample so a warm ordinary-decode rate can quickly replace a cold probe.
fn update_rate_ema(ema: &mut f64, rate: f64) {
    if rate > 0.0 && rate.is_finite() {
        *ema = if *ema > 0.0 {
            0.8 * *ema + 0.2 * rate
        } else {
            rate
        };
    }
}

#[derive(Default)]
struct SpecStats {
    rounds: u64,
    /// Rounds where the MTP block actually drafted.  Suffix rounds have no
    /// MTP draft and must not advance width exploration or probe schedules.
    mtp_rounds: u64,
    drafted: u64,
    accepted: u64,
    /// Tokens emitted by speculative rounds: always the already-sampled
    /// current token plus accepted drafts.  The bonus token becomes the next
    /// round's current token.
    emitted: u64,
    round_time_s: f64,
    verify_time_s: f64,
    draft_time_s: f64,
    disabled: bool,
    /// Rounds where a full-width CPU n-gram suffix draft replaced MTP.
    suffix_rounds: u64,
    suffix_drafted: u64,
    suffix_accepted: u64,
    suffix_emitted: u64,
    suffix_time_s: f64,
    /// Speculative output in the window since the last ordinary decode probe.
    window_emitted: u64,
    window_time_s: f64,
    /// Ordinary decode tokens and time spent measuring the no-draft baseline.
    auto_probe_tokens: u64,
    auto_probe_time_s: f64,
    by_width: [SpecWidthStats; 4],
}

impl SpecStats {
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        width: usize,
        accepted: usize,
        emitted: u64,
        round_s: f64,
        verify_s: f64,
        draft_s: f64,
        is_suffix: bool,
    ) {
        self.rounds += 1;
        self.drafted += width as u64;
        self.accepted += accepted as u64;
        self.emitted += emitted;
        self.round_time_s += round_s;
        self.verify_time_s += verify_s;
        self.draft_time_s += draft_s;
        // Suffix rounds have no draft cost and must not select an MTP width
        // or decide whether MTP is slower than ordinary decode.
        if !is_suffix {
            self.mtp_rounds += 1;
            self.window_emitted += emitted;
            self.window_time_s += round_s;
            if (1..4).contains(&width) {
                let w = &mut self.by_width[width];
                w.rounds += 1;
                w.drafted += width as u64;
                w.accepted += accepted as u64;
                w.emitted += emitted;
                w.time_s += round_s;
            }
        }
    }
}

fn load_calibration_prompts(path: &str, limit: usize) -> Result<Vec<String>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {path}: {e}"))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let arr = if let Some(a) = value.as_array() {
        a
    } else if let Some(a) = value.get("conversations").and_then(|v| v.as_array()) {
        a
    } else {
        return Err(format!(
            "{path}: expected a JSON list or an object with a conversations list"
        ));
    };
    let mut out = Vec::new();
    for item in arr {
        let prompt = if let Some(s) = item.as_str() {
            s.to_string()
        } else if let Some(s) = item.get("prompt").and_then(|v| v.as_str()) {
            s.to_string()
        } else {
            continue;
        };
        out.push(prompt);
        if limit > 0 && out.len() >= limit {
            break;
        }
    }
    if out.is_empty() {
        return Err(format!("{path}: no prompts found"));
    }
    Ok(out)
}

/// Calibration: run the MTP draft block over the recent prompt
/// context of several conversations with all 512 experts available through a
/// scratch buffer, then save the expert selection counts.
fn cmd_mtp_calibrate(args: &[String]) -> Result<(), String> {
    let model_path = get_opt(args, "--model")?.ok_or("--model is required")?;
    let mtp_path = get_opt(args, "--mtp-model")?.ok_or("--mtp-model is required")?;
    let prompts_path = get_opt(args, "--prompts")?.ok_or("--prompts is required")?;
    let limit = parse_usize(args, "--limit", 24)?;
    let slots = parse_usize(args, "--expert-slots", 5000)?;
    let mtp_kv = parse_usize(args, "--mtp-kv", 4096)?;
    let mtp_prefill = parse_usize(args, "--mtp-prefill", 2048)?;
    let out_path = get_opt(args, "--out")?;
    if mtp_kv == 0 {
        return Err("--mtp-kv must be >= 1".into());
    }
    let prompts = load_calibration_prompts(&prompts_path, limit)?;

    let t_load = Instant::now();
    let cpu = NanoCpuModel::open(Path::new(&model_path))?;
    let tokenizer = Tokenizer::from_gguf(&cpu.gguf)?;
    let tokenized: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            tokenizer
                .encode(&chat_prompt(p, "low"), None)
                .into_iter()
                .map(|t| {
                    u32::try_from(t)
                        .map_err(|_| "prompt token id overflows u32".to_string())
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<_, String>>()?;
    let max_prompt = tokenized.iter().map(Vec::len).max().unwrap_or(0);
    let max_tokens = max_prompt + 16;
    let warehouse_cfg = warehouse_config(args, &cpu, false)?;
    let stream = GpuStream::new()?;
    let mtp = NanoMtpModel::from_path(
        Path::new(&mtp_path),
        MtpLoadOptions {
            expert_ids: Vec::new(),
            calibration: true,
            kv_tokens: mtp_kv,
            own_embedding: false,
            own_output: false,
        },
        &stream,
    )?;
    let mut model = NanoFullModel::from_cpu_with_mtp(
        cpu,
        slots,
        max_tokens,
        warehouse_cfg,
        Some(mtp),
        &stream,
    )?;
    println!(
        "[mtp-calibrate] model loaded in {:.2}s, conversations={}, max_prompt={}, slots={}",
        t_load.elapsed().as_secs_f64(),
        tokenized.len(),
        max_prompt,
        model.moe.slot_total
    );
    let total_start = Instant::now();
    let e = model.cfg.n_embd;
    for (idx, tokens) in tokenized.iter().enumerate() {
        if tokens.is_empty() {
            continue;
        }
        model.reset_state(&stream)?;
        {
            let mtp = model.mtp.as_mut().ok_or("MTP model is missing")?;
            mtp.reset_cache(&stream)?;
        }
        let tail_needed = (mtp_prefill + 1).min(tokens.len());
        let mut hidden_rows: Vec<f32> = Vec::new();
        let prompt_start = Instant::now();
        let batch_prompt = tokens.len() > 100
            && !has_flag(args, "--no-prefill-batch")
            && !has_flag(args, "--cpu-experts");
        if batch_prompt {
            let chunk = parse_usize(args, "--prefill-chunk", 8192)?;
            let n_chunks = tokens.len().div_ceil(chunk);
            for (ci, part) in tokens.chunks(chunk).enumerate() {
                let last = ci + 1 == n_chunks;
                if last && tail_needed > 0 {
                    let tail_request = tail_needed.min(part.len());
                    let (_, tail) = model.forward_prompt_chunk_with_hidden_tail(
                        part,
                        false,
                        false,
                        false,
                        tail_request,
                        &stream,
                    )?;
                    hidden_rows = tail;
                } else {
                    let _ = model.forward_prompt_chunk(part, false, false, false, &stream)?;
                }
            }
        } else {
            let max_elems = tail_needed * e;
            for &token in tokens {
                let step = model.forward_token_hidden(token, false, false, false, &stream)?;
                if let Some(h) = step.hidden {
                    hidden_rows.extend_from_slice(&h);
                    if hidden_rows.len() > max_elems {
                        let remove = hidden_rows.len() - max_elems;
                        hidden_rows.drain(0..remove);
                    }
                }
            }
        }
        let rows = hidden_rows.len() / e;
        let mut entries = 0usize;
        if rows >= 2 && mtp_prefill > 0 {
            let tail_start = tokens.len().saturating_sub(rows);
            let kv_cap = model
                .mtp
                .as_ref()
                .map(|m| m.kv_window.saturating_sub(1))
                .unwrap_or(0);
            let eff = rows.saturating_sub(1).min(mtp_prefill).min(kv_cap);
            let tok_start = tokens.len().saturating_sub(eff);
            {
                let mtp = model.mtp.as_mut().ok_or("MTP model is missing")?;
                let gpu = &model.gpu;
                let gguf = &model.cpu.gguf;
                for p in tok_start..tokens.len() {
                    let Some(row) = (p - 1).checked_sub(tail_start) else {
                        continue;
                    };
                    if row + 1 > rows {
                        continue;
                    }
                    let h = &hidden_rows[row * e..(row + 1) * e];
                    let _ = mtp.forward_step(gpu, gguf, h, tokens[p], false, &stream)?;
                    entries += 1;
                }
            }
        }
        println!(
            "[mtp-calibrate] {}/{} tokens={} hidden_tail={} mtp_entries={} time={:.2}s",
            idx + 1,
            tokenized.len(),
            tokens.len(),
            rows,
            entries,
            prompt_start.elapsed().as_secs_f64()
        );
    }
    let mtp = model.mtp.as_ref().ok_or("MTP model is missing")?;
    let mut total = 0u64;
    for &v in &mtp.expert_selection_counts {
        total += v;
    }
    let order = mtp_top_ids(&mtp.expert_selection_counts, 256);
    println!(
        "[mtp-calibrate] calls={} selections={} total_time={:.2}s",
        mtp.calls,
        total,
        total_start.elapsed().as_secs_f64()
    );
    for n in [64usize, 128, 256] {
        let covered: u64 = order[..n]
            .iter()
            .map(|&id| mtp.expert_selection_counts[id as usize])
            .sum();
        println!(
            "[mtp-calibrate] top-{n} covers {:.2}% of selections",
            100.0 * covered as f64 / total.max(1) as f64
        );
    }
    let out = out_path
        .unwrap_or_else(|| "benchmarks/nano_cpu/mtp_expert_counts.json".into());
    save_mtp_counts(&out, mtp)?;
    println!("[mtp-calibrate] wrote {out}");
    Ok(())
}

fn cmd_generate(args: &[String]) -> Result<(), String> {
    let model_path = get_opt(args, "--model")?.ok_or("--model is required")?;
    let (question, _) = prompt_source(args, Path::new(QUESTIONS))?;
    let raw = has_flag(args, "--raw");
    let effort = get_opt(args, "--reasoning-effort")?.unwrap_or_else(|| "low".into());
    let rendered = render_prompt(&question, raw, &effort);
    let n_gen = parse_usize(args, "--n-gen", 24)?;
    let progress_seconds = parse_usize(args, "--progress-seconds", 0)?;
    let slots = parse_usize(args, "--expert-slots", 1000)?;
    let timing = has_flag(args, "--timing");
    let gpu_profile = has_flag(args, "--gpu-profile");
    let moe_graph = has_flag(args, "--moe-graph");
    let mtp_debug = has_flag(args, "--mtp-debug");
    let show_warehouse = has_flag(args, "--warehouse-status");
    let hit_timeline = has_flag(args, "--hit-timeline");
    let defer_prompt_refill = has_flag(args, "--defer-prompt-refill");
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
    let mtp_model_path = get_opt(args, "--mtp-model")?;
    let mut mtp_auto = has_flag(args, "--mtp-auto");
    let mtp_draft_arg = get_opt(args, "--mtp-draft")?;
    if mtp_draft_arg.as_deref() == Some("auto") {
        mtp_auto = true;
    }
    let mut mtp_width = match mtp_draft_arg.as_deref() {
        Some("auto") => 3,
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid --mtp-draft: {v}"))?,
        None => {
            if mtp_model_path.is_some() || mtp_auto {
                2
            } else {
                0
            }
        }
    };
    if mtp_auto {
        mtp_width = 3;
    }
    if gpu_profile && mtp_width > 0 {
        return Err("--gpu-profile profiles ordinary decode; disable MTP drafting".into());
    }
    if moe_graph && mtp_width > 0 {
        return Err("--moe-graph cannot be combined with MTP drafting".into());
    }
    if gpu_profile && has_flag(args, "--cpu-experts") {
        return Err("--gpu-profile supports the GPU-only decode path, not --cpu-experts".into());
    }
    if moe_graph && has_flag(args, "--cpu-experts") {
        return Err("--moe-graph supports the GPU-only expert path, not --cpu-experts".into());
    }
    if mtp_width > 3 {
        return Err("--mtp-draft must be 0, 1, 2, 3 or auto".into());
    }
    let mtp_calibration = has_flag(args, "--mtp-calibrate");
    if mtp_calibration && mtp_width == 0 {
        return Err("--mtp-calibrate needs MTP drafting (--mtp-draft >= 1)".into());
    }
    let mtp_suffix_only = has_flag(args, "--mtp-suffix-only");
    if mtp_suffix_only && (mtp_width == 0 || mtp_model_path.is_none()) {
        return Err("--mtp-suffix-only requires --mtp-model and --mtp-draft >= 1".into());
    }
    let mtp_prefill = parse_usize(args, "--mtp-prefill", 2048)?;
    let mtp_suffix_min = parse_usize(args, "--mtp-suffix-min", 0)?;
    if mtp_suffix_min > 3 {
        return Err("--mtp-suffix-min must be 0..3 (0 means the current draft width)".into());
    }
    let mtp_suffix_key = parse_usize(args, "--mtp-suffix-key", 8)?;
    if !(2..=64).contains(&mtp_suffix_key) {
        return Err("--mtp-suffix-key must be 2..64".into());
    }
    let mtp_plan = if mtp_model_path.is_some() && mtp_width > 0 {
        let keep_experts = parse_usize(args, "--mtp-experts", DEFAULT_MTP_EXPERTS)?;
        let mtp_kv = parse_usize(args, "--mtp-kv", 4096)?;
        if mtp_kv == 0 {
            return Err("--mtp-kv must be >= 1".into());
        }
        let explicit_ids = if mtp_calibration {
            None
        } else if let Some(list) = get_opt(args, "--mtp-expert-ids")? {
            let parsed = list
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| {
                    s.trim()
                        .parse::<u32>()
                        .map_err(|_| format!("invalid MTP expert id `{s}`"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Some(parsed)
        } else {
            None
        };
        let counts_path = get_opt(args, "--mtp-counts")?;
        Some((
            keep_experts,
            mtp_kv,
            explicit_ids,
            counts_path,
            has_flag(args, "--mtp-own-embedding") || has_flag(args, "--mtp-own-head"),
            has_flag(args, "--mtp-own-output") || has_flag(args, "--mtp-own-head"),
        ))
    } else {
        None
    };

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
    let eos = if has_flag(args, "--ignore-eos") {
        None
    } else {
        tokenizer.eos_id
    };
    let warehouse_cfg = warehouse_config(args, &cpu, false)?;
    let stream = GpuStream::new()?;
    let mtp = match mtp_plan {
        Some((keep_experts, mtp_kv, explicit_ids, counts_path, own_embedding, own_output)) => {
            let path = mtp_model_path.as_ref().unwrap();
            let resolve_ids = |n_experts: usize, stepped_down: bool| -> Result<Vec<u32>, String> {
                if n_experts == 512 {
                    Ok((0..512u32).collect())
                } else if let Some(cp) = counts_path.as_deref() {
                    let counts = load_mtp_counts(cp, 512)?;
                    Ok(mtp_top_ids(&counts, n_experts))
                } else if Path::new(DEFAULT_MTP_COUNTS).exists() {
                    let counts = load_mtp_counts(DEFAULT_MTP_COUNTS, 512)?;
                    Ok(mtp_top_ids(&counts, n_experts))
                } else if stepped_down {
                    eprintln!(
                        "[mtp] warning: {DEFAULT_MTP_COUNTS} not found for {n_experts}-expert VRAM fallback; using experts 0..{n_experts}"
                    );
                    Ok((0..n_experts as u32).collect())
                } else {
                    Err(format!(
                        "--mtp-experts {n_experts} needs --mtp-counts PATH or --mtp-expert-ids LIST (run --mtp-calibrate first, or use 512 for all experts)"
                    ))
                }
            };
            let m = if mtp_calibration || explicit_ids.is_some() {
                let options = MtpLoadOptions {
                    expert_ids: explicit_ids.unwrap_or_default(),
                    calibration: mtp_calibration,
                    kv_tokens: mtp_kv,
                    own_embedding,
                    own_output,
                };
                NanoMtpModel::from_path(Path::new(path), options, &stream)?
            } else {
                let mut initial_tier = keep_experts;
                if let (Ok(free_vram), Ok(layout)) =
                    (swik::gpu::free_mem_bytes(0), NanoLayout::from_gguf(&cpu.gguf))
                {
                    let avg_expert =
                        layout.expert_total_bytes / layout.expert_count().max(1) as u64;
                    let kv_aligned = max_tokens.max(1).div_ceil(4096) * 4096;
                    let kv_bytes =
                        cpu.cfg.kv_bytes_per_token(KvFormat::F16) * kv_aligned as u64;
                    let main_fixed =
                        layout.other_weights_file_bytes() + cpu.cfg.gdp_state_bytes() + kv_bytes;
                    let min_main_slots = slots.min(1000) as u64 * avg_expert;
                    let workspace_reserve = 1u64 << 30;
                    let mtp_budget = (free_vram as u64)
                        .saturating_sub(main_fixed + min_main_slots + workspace_reserve);
                    let chosen =
                        choose_mtp_expert_tier(keep_experts, mtp_budget, mtp_kv, own_output);
                    if chosen < keep_experts {
                        println!(
                            "[mtp] free VRAM {:.3} GiB (MTP budget {:.3} GiB, need {:.3} GiB for {} experts): reducing MTP experts {} -> {}",
                            free_vram as f64 / (1024.0 * 1024.0 * 1024.0),
                            mtp_budget as f64 / (1024.0 * 1024.0 * 1024.0),
                            estimate_mtp_vram_bytes(keep_experts, mtp_kv, own_output) as f64
                                / (1024.0 * 1024.0 * 1024.0),
                            keep_experts,
                            keep_experts,
                            chosen
                        );
                        initial_tier = chosen;
                    }
                }
                let tiers = mtp_expert_fallback_candidates(initial_tier);
                let mut loaded = None;
                let mut last_err = None;
                for (ti, &tier) in tiers.iter().enumerate() {
                    let stepped_down = tier < keep_experts;
                    let expert_ids = resolve_ids(tier, stepped_down)?;
                    let options = MtpLoadOptions {
                        expert_ids,
                        calibration: false,
                        kv_tokens: mtp_kv,
                        own_embedding,
                        own_output,
                    };
                    match NanoMtpModel::from_path(Path::new(path), options, &stream) {
                        Ok(model) => {
                            loaded = Some(model);
                            break;
                        }
                        Err(err) => {
                            if let Some(&next_tier) = tiers.get(ti + 1) {
                                eprintln!(
                                    "[mtp] failed to load {tier} experts ({err}); falling back to {next_tier}"
                                );
                                last_err = Some(err);
                            } else {
                                return Err(err);
                            }
                        }
                    }
                }
                loaded.ok_or_else(|| {
                    last_err.unwrap_or_else(|| "failed to load MTP model".to_string())
                })?
            };
            println!(
                "[mtp] loaded {} (block {}, calibration={}, resident experts {}, KV {}, own head={}, VRAM {:.3} GiB)",
                path,
                m.layer,
                m.calibration,
                m.expert_ids.len(),
                m.kv_window,
                m.own_embedding || m.own_output,
                m.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            Some(m)
        }
        None => None,
    };
    let share_kv = want_share_kv(args)?;
    let mut model = NanoFullModel::from_cpu_with_mtp_shared(
        cpu,
        slots,
        max_tokens,
        warehouse_cfg,
        mtp,
        share_kv,
        &stream,
    )?;
    configure_cpu_experts_from_args(args, &mut model, &stream)?;
    if moe_graph {
        model.enable_expert_graphs(&stream)?;
    }
    let mtp_vram_bytes = model
        .mtp
        .as_ref()
        .map(|m| m.vram_bytes())
        .unwrap_or(0);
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
    let mut last_hidden: Option<Vec<f32>> = None;
    let mut prompt_hidden_rows: Vec<f32> = Vec::new();
    let mtp_prompt_hidden = model.mtp.is_some() && mtp_prefill > 0;
    let max_prompt_hidden_rows = mtp_prefill + 1;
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
            let (step, tail) = if last && mtp_prompt_hidden {
                let tail_request = (mtp_prefill + 1).min(part.len());
                model.forward_prompt_chunk_with_hidden_tail(
                    &part_u32,
                    false,
                    last,
                    timing,
                    tail_request,
                    &stream,
                )?
            } else {
                let step = model.forward_prompt_chunk(&part_u32, false, last, timing, &stream)?;
                (step, Vec::new())
            };
            if !tail.is_empty() {
                prompt_hidden_rows = tail;
            }
            if timing {
                prompt_timings.add(&step.timings);
            }
            if last {
                next_token = step.next_token;
                last_hidden = step.hidden;
            }
        }
    } else {
        for (i, &token) in prompt_tokens.iter().enumerate() {
            let last = i + 1 == prompt_tokens.len();
            let token = u32::try_from(token).map_err(|_| "prompt token id overflows u32")?;
            let want_hidden = model.mtp.is_some() && (last || mtp_prompt_hidden);
            let step = if want_hidden {
                model.forward_token_hidden(token, false, last, timing, &stream)?
            } else {
                model.forward_token(token, false, last, timing, &stream)?
            };
            if want_hidden {
                if let Some(h) = step.hidden.as_ref() {
                    prompt_hidden_rows.extend_from_slice(h);
                    let max_elems = max_prompt_hidden_rows * model.cfg.n_embd;
                    if prompt_hidden_rows.len() > max_elems {
                        let remove = prompt_hidden_rows.len() - max_elems;
                        prompt_hidden_rows.drain(0..remove);
                    }
                }
            }
            if timing {
                prompt_timings.add(&step.timings);
            }
            if last {
                next_token = step.next_token;
                last_hidden = step.hidden;
            }
        }
    }
    // The post-prompt refill finishes before the first token by default, which
    // gives the best decode rate.  --defer-prompt-refill lets ordinary GPU-only
    // decoding emit the first token at once and refill around decode.  MTP and
    // CPU-expert paths always keep the synchronous boundary.
    let deferred_prompt = defer_prompt_refill
        && mtp_width == 0
        && model.moe.cpu_experts.is_none()
        && !mtp_prompt_hidden;
    if defer_prompt_refill && !deferred_prompt {
        eprintln!("[counts] --defer-prompt-refill ignored: it needs the GPU-only path without MTP");
    }
    let mut current = next_token.ok_or("prompt produced no next token")? as usize;
    let mut answer_tokens: Vec<usize> = Vec::new();
    let mut first_emit: Option<Instant> = None;
    let mut second_token_gap_s = 0.0f64;
    let mut stopped_on_eog = false;
    let mut stop_reason = "length";
    if deferred_prompt && n_gen > 0 && !eos.is_some_and(|e| current == e) {
        first_emit = Some(Instant::now());
        answer_tokens.push(current);
    }
    let prompt_secs = prompt_start.elapsed().as_secs_f64();
    let boundary_start = Instant::now();
    let prompt_boundary_secs;
    if deferred_prompt {
        let plan = model.moe.prompt_boundary_deferred(&stream)?;
        prompt_boundary_secs = boundary_start.elapsed().as_secs_f64();
        eprintln!(
            "[counts] prompt boundary deferred: {} VRAM targets ({} missing, {} positive queued), {} RAM prefetch queued",
            plan.vram_targets, plan.vram_missing, plan.vram_pending, plan.ram_order
        );
        // Start returning prompt-borrowed slots immediately after the first
        // token.  The first slice is deliberately small; the rest runs
        // between later decode tokens and finishes after a short answer.
        let _ = model
            .moe
            .prompt_refill_step(&stream, 1, 1, Duration::from_millis(1))?;
    } else {
        let replanned = model.moe.prompt_boundary(&stream)?;
        prompt_boundary_secs = boundary_start.elapsed().as_secs_f64();
        if replanned > 0 {
            eprintln!("[counts] prompt boundary replanned placement ({replanned} RAM experts loaded)");
        }
    }
    let mut mtp_prompt_s = 0.0f64;
    let mut mtp_prompt_entries = 0usize;
    if mtp_prompt_hidden {
        let mtp_prompt_start = Instant::now();
        let e = model.cfg.n_embd;
        let rows = prompt_hidden_rows.len() / e;
        if rows >= 2 {
            let tail_start = prompt_tokens.len().saturating_sub(rows);
            let kv_cap = model
                .mtp
                .as_ref()
                .map(|m| m.kv_window.saturating_sub(1))
                .unwrap_or(0);
            let eff = rows
                .saturating_sub(1)
                .min(mtp_prefill)
                .min(kv_cap);
            let tok_start = prompt_tokens.len().saturating_sub(eff);
            {
                let mtp = model.mtp.as_mut().ok_or("MTP model is missing")?;
                let gpu = &model.gpu;
                let gguf = &model.cpu.gguf;
                for p in tok_start..prompt_tokens.len() {
                    let Some(row) = (p - 1).checked_sub(tail_start) else {
                        continue;
                    };
                    if row + 1 > rows {
                        continue;
                    }
                    let h = &prompt_hidden_rows[row * e..(row + 1) * e];
                    let token = u32::try_from(prompt_tokens[p])
                        .map_err(|_| "prompt token id overflows u32")?;
                    if mtp.calibration {
                        let _ = mtp.forward_step(gpu, gguf, h, token, false, &stream)?;
                    } else {
                        mtp.forward_kv_only(gguf, h, token, &stream)?;
                    }
                    mtp_prompt_entries += 1;
                }
            }
        }
        mtp_prompt_s = mtp_prompt_start.elapsed().as_secs_f64();
        if mtp_prompt_entries > 0 {
            println!(
                "[mtp] prefilled {} recent prompt pairs into the draft KV in {:.3}s",
                mtp_prompt_entries, mtp_prompt_s
            );
        }
    }
    if last_hidden.is_none() && !prompt_hidden_rows.is_empty() {
        let e = model.cfg.n_embd;
        let rows = prompt_hidden_rows.len() / e;
        if rows > 0 {
            last_hidden = Some(prompt_hidden_rows[(rows - 1) * e..rows * e].to_vec());
        }
    }
    let decode_stats_before = if hit_timeline || show_warehouse {
        Some(model.moe.warehouse_stats())
    } else {
        None
    };
    let decode_start = Instant::now();
    let mut decode_steps = 0usize;
    let mut gpu_profile_started = !gpu_profile;
    let mut spec_stats = SpecStats::default();
    spec_stats.disabled = mtp_suffix_only;
    let mut auto_baseline_tok_s: Option<f64> = None;
    let mut auto_suffix_disabled = false;
    let mut suffix_baseline_tok_s = 0.0f64;
    let mut suffix_trial_rounds = 0u64;
    let mut suffix_trial_emitted = 0u64;
    let mut suffix_trial_time_s = 0.0f64;
    let mut auto_disabled_mtp_round: Option<u64> = None;
    let mut auto_disable_mtp_rate_tok_s: Option<f64> = None;
    let mut auto_suffix_disable_rate_tok_s: Option<f64> = None;
    let mut auto_suffix_disable_baseline_tok_s: Option<f64> = None;
    let mut h_pending = last_hidden;
    let prompt_usize: Vec<usize> = prompt_tokens.iter().map(|&t| t as usize).collect();
    let mut suffix_drafter = if model.mtp.is_some()
        && mtp_width > 0
        && !has_flag(args, "--no-mtp-suffix")
    {
        Some(SuffixDrafter::new(&prompt_usize))
    } else {
        None
    };
    if model.mtp.is_some() && mtp_width > 0 && h_pending.is_none() {
        return Err("MTP drafting needs the final prompt hidden state".into());
    }
    if model.mtp.is_some() && mtp_width > 0 {
        // --mtp-auto uses per-step GPU confidence margins (width 1..=3) from
        // the very first round, and periodically runs a short ordinary probe
        // to disable MTP only if sustained speculative throughput trails it.
        let auto_width = 3usize;
        let auto_margin_step0 = 1.5f32;
        let auto_margin_step1 = 2.0f32;
        let mut auto_slow_streak = 0u32;
        while answer_tokens.len() < n_gen {
            if eos.is_some_and(|e| current == e) {
                stopped_on_eog = true;
                stop_reason = "eog";
                break;
            }
            if let Some(s) = suffix_drafter.as_mut() {
                s.push(current, true);
            }
            let mut suffix_only = false;
            if (mtp_auto || mtp_suffix_only) && spec_stats.disabled {
                // Explicit suffix-only mode always uses the suffix drafter.
                // Auto gates suffix rounds after MTP is off when a warm
                // ordinary-decode baseline shows they are slower.
                let suffix_allowed = mtp_suffix_only || !auto_suffix_disabled;
                let suffix_width = mtp_width.max(1).min(3);
                let min_len = if mtp_suffix_min == 0 {
                    suffix_width
                } else {
                    mtp_suffix_min.min(suffix_width)
                };
                let has_suffix = suffix_allowed
                    && suffix_drafter
                        .as_ref()
                        .and_then(|s| s.peek_long(suffix_width, min_len, mtp_suffix_key))
                        .is_some();
                if !has_suffix {
                    answer_tokens.push(current);
                    if answer_tokens.len() >= n_gen {
                        break;
                    }
                    let token = u32::try_from(current)
                        .map_err(|_| "answer token id overflows u32")?;
                    let t0 = Instant::now();
                    let step = model.forward_token(token, false, true, timing, &stream)?;
                    let dt = t0.elapsed().as_secs_f64();
                    if mtp_auto && dt > 0.0 {
                        update_rate_ema(&mut suffix_baseline_tok_s, 1.0 / dt);
                    }
                    if timing {
                        decode_timings.add(&step.timings);
                    }
                    decode_steps += 1;
                    current = step
                        .next_token
                        .ok_or("generation produced no next token")?
                        as usize;
                    if let Some(h) = step.hidden {
                        h_pending = Some(h);
                    }
                    continue;
                }
                // Suffix drafting does not need MTP.  It stays available
                // until a suffix trial is slower than the warm ordinary rate.
                suffix_only = true;
            }
            let target_width = if suffix_only {
                mtp_width.max(1).min(3)
            } else if mtp_auto {
                auto_width
            } else {
                mtp_width
            };
            let round_start = Instant::now();
            let start_cache = if suffix_only {
                0
            } else {
                let mtp = model
                    .mtp
                    .as_mut()
                    .ok_or("MTP model is missing")?;
                mtp.trim_cache_for(target_width + 1, &stream)?;
                mtp.cache_tokens()
            };
            let mut h_mtp = h_pending.clone().ok_or("MTP hidden state is missing")?;
            let mut token_for_mtp = u32::try_from(current)
                .map_err(|_| "answer token id overflows u32")?;
            let mut drafts: Vec<u32> = Vec::with_capacity(target_width);
            let mut draft_margins: Vec<f32> = Vec::with_capacity(target_width);
            let draft_start = Instant::now();
            let mut early_stop = false;
            let mut suffix_used = false;
            if let Some(s) = suffix_drafter.as_ref() {
                let min_len = if mtp_suffix_min == 0 {
                    target_width
                } else {
                    mtp_suffix_min.min(target_width)
                };
                if let Some(stoks) = s.peek_long(target_width, min_len, mtp_suffix_key) {
                    // A long suffix continuation is already known from
                    // history.  It costs no MTP compute; skip the draft block
                    // for this round and catch the MTP KV up after verify.
                    if let Ok(converted) =
                        stoks.iter().map(|&t| u32::try_from(t)).collect::<Result<Vec<_>, _>>()
                    {
                        drafts.extend_from_slice(&converted);
                        draft_margins.resize(drafts.len(), 0.0);
                        suffix_used = true;
                    }
                }
            }
            if !suffix_used && !suffix_only {
                let use_fast_gpu_chain = !mtp_debug && !mtp_calibration;
                for step_idx in 0..target_width {
                    let (draft, margin) = if use_fast_gpu_chain {
                        let mtp = model
                            .mtp
                            .as_mut()
                            .ok_or("MTP model is missing")?;
                        let h_host = if step_idx == 0 {
                            Some(h_mtp.as_slice())
                        } else {
                            None
                        };
                        mtp.forward_draft_step_gpu(
                            &model.gpu,
                            &model.cpu.gguf,
                            h_host,
                            token_for_mtp,
                            mtp_auto,
                            &stream,
                        )?
                    } else {
                        let need_draft_logits = mtp_auto || mtp_debug;
                        let step = {
                            let mtp = model
                                .mtp
                                .as_mut()
                                .ok_or("MTP model is missing")?;
                            mtp.forward_step_with_options(
                                &model.gpu,
                                &model.cpu.gguf,
                                &h_mtp,
                                token_for_mtp,
                                need_draft_logits,
                                true,
                                &stream,
                            )?
                        };
                        let draft = step.next_token.ok_or("MTP produced no draft token")?;
                        let margin = step
                            .logits
                            .as_ref()
                            .map(|logits| top2_margin(logits).1)
                            .unwrap_or(0.0);
                        h_mtp = step.hidden;
                        (draft, margin)
                    };
                    drafts.push(draft);
                    draft_margins.push(margin);
                    token_for_mtp = draft;
                    if mtp_auto && step_idx + 1 < target_width {
                        let threshold = if step_idx == 0 {
                            auto_margin_step0
                        } else {
                            auto_margin_step1
                        };
                        if margin < threshold {
                            early_stop = true;
                            break;
                        }
                    }
                }
            }
            let draft_s = draft_start.elapsed().as_secs_f64();
            let _ = early_stop;
            let mut candidates = Vec::with_capacity(1 + drafts.len());
            candidates.push(
                u32::try_from(current).map_err(|_| "answer token id overflows u32")?,
            );
            candidates.extend_from_slice(&drafts);
            let verify_start = Instant::now();
            let mut plan = model.forward_verify_argmax_timed(&candidates, timing, &stream)?;
            let verify_s = verify_start.elapsed().as_secs_f64();
            if timing {
                decode_timings.add(&plan.timings);
            }
            let target_preds: Vec<u32> = plan.argmax_ids[..drafts.len()].to_vec();
            let mut accepted_drafts = 0usize;
            for (i, &draft) in drafts.iter().enumerate() {
                let pred = target_preds[i];
                if pred == draft {
                    accepted_drafts += 1;
                } else {
                    break;
                }
            }
            let accepted_total = 1 + accepted_drafts;
            let bonus = plan.argmax_ids[accepted_total - 1];
            if mtp_debug {
                println!(
                    "[mtp-round] pos={} cache={} current={} drafts={:?} suffix={} margins={:?} target={:?} accepted={} bonus={}",
                    plan.start_pos,
                    start_cache,
                    current,
                    drafts,
                    suffix_used,
                    draft_margins,
                    target_preds,
                    accepted_drafts,
                    bonus
                );
            }
            let n_embd = model.cfg.n_embd;
            let next_hidden = plan.hidden
                [(accepted_total - 1) * n_embd..accepted_total * n_embd]
                .to_vec();
            model.commit_verify(&mut plan, accepted_total, &stream)?;
            if !suffix_only {
                // Without a suffix draft, the first draft step already
                // appended the entry for the already-sampled current token
                // using the target hidden.  Keep that entry and rebuild later
                // accepted positions with the target hidden rows returned by
                // verification.  A suffix round skipped the draft block, so
                // it rebuilds every accepted token here.  This matches
                // teacher-forced MTP KV and drops the rejected suffix.
                let mtp = model.mtp.as_mut().ok_or("MTP model is missing")?;
                if suffix_used {
                    mtp.truncate_cache(start_cache)?;
                    let h0 = h_pending.as_ref().ok_or("MTP hidden state is missing")?;
                    mtp.forward_kv_only(&model.cpu.gguf, h0, candidates[0], &stream)?;
                    for j in 1..accepted_total {
                        let h = &plan.hidden[(j - 1) * n_embd..j * n_embd];
                        let token = candidates[j];
                        mtp.forward_kv_only(&model.cpu.gguf, h, token, &stream)?;
                    }
                } else {
                    mtp.truncate_cache(start_cache + 1)?;
                    for j in 1..accepted_total {
                        let h = &plan.hidden[(j - 1) * n_embd..j * n_embd];
                        let token = candidates[j];
                        mtp.forward_kv_only(&model.cpu.gguf, h, token, &stream)?;
                    }
                }
            }
            let round_s = round_start.elapsed().as_secs_f64();
            spec_stats.record(
                drafts.len(),
                accepted_drafts,
                accepted_total as u64,
                round_s,
                verify_s,
                draft_s,
                suffix_used,
            );
            if suffix_used {
                spec_stats.suffix_rounds += 1;
                spec_stats.suffix_drafted += drafts.len() as u64;
                spec_stats.suffix_accepted += accepted_drafts as u64;
                spec_stats.suffix_emitted += accepted_total as u64;
                spec_stats.suffix_time_s += round_s;
            }
            if suffix_used && mtp_auto && spec_stats.disabled {
                suffix_trial_rounds += 1;
                suffix_trial_emitted += accepted_total as u64;
                suffix_trial_time_s += round_s;
                if suffix_trial_rounds >= 8 && suffix_trial_time_s > 0.0 {
                    let suffix_rate = suffix_trial_emitted as f64 / suffix_trial_time_s;
                    if suffix_baseline_tok_s > 0.0
                        && suffix_rate < suffix_baseline_tok_s * 0.98
                    {
                        auto_suffix_disabled = true;
                        auto_suffix_disable_rate_tok_s = Some(suffix_rate);
                        auto_suffix_disable_baseline_tok_s = Some(suffix_baseline_tok_s);
                        println!(
                            "[mtp] auto disabled suffix drafting after MTP off: last {} suffix rounds {:.3} tok/s < ordinary {:.3} tok/s",
                            suffix_trial_rounds, suffix_rate, suffix_baseline_tok_s
                        );
                    }
                    suffix_trial_rounds = 0;
                    suffix_trial_emitted = 0;
                    suffix_trial_time_s = 0.0;
                }
            }
            decode_steps += accepted_total;
            h_pending = Some(next_hidden);

            let mut emit = Vec::with_capacity(accepted_total);
            emit.push(
                u32::try_from(current).map_err(|_| "answer token id overflows u32")?,
            );
            emit.extend_from_slice(&drafts[..accepted_drafts]);
            let emitted_before = answer_tokens.len();
            for tok in emit {
                if answer_tokens.len() >= n_gen {
                    break;
                }
                if eos.is_some_and(|e| tok as usize == e) {
                    stopped_on_eog = true;
                    stop_reason = "eog";
                    break;
                }
                answer_tokens.push(tok as usize);
            }
            if let Some(s) = suffix_drafter.as_mut() {
                // current was pushed at the top of the round; history only
                // receives the accepted draft tokens that were emitted.
                let start = (emitted_before + 1).min(answer_tokens.len());
                for &tok in &answer_tokens[start..] {
                    s.push(tok, true);
                }
            }
            if stopped_on_eog || answer_tokens.len() >= n_gen {
                break;
            }
            current = bonus as usize;

            if mtp_auto && !suffix_only {
                // Repeat a short ordinary probe every 128 rounds and smooth it
                // with an EMA so a single lucky 4-token cache-hit burst never
                // falsely disables a faster speculative loop.
                let probe_due =
                    spec_stats.mtp_rounds >= 64 && (spec_stats.mtp_rounds - 64) % 128 == 0;
                if probe_due && !spec_stats.disabled {
                    let mut probe_tokens = 0u64;
                    let mut probe_time = 0.0f64;
                    while probe_tokens < 4 && answer_tokens.len() < n_gen {
                        if eos.is_some_and(|e| current == e) {
                            break;
                        }
                        let token = u32::try_from(current)
                            .map_err(|_| "answer token id overflows u32")?;
                        let h_before = h_pending
                            .clone()
                            .ok_or("MTP hidden state is missing")?;
                        if let Some(s) = suffix_drafter.as_mut() {
                            s.push(current, true);
                        }
                        let t0 = Instant::now();
                        let step = model.forward_token_hidden(
                            token, false, true, timing, &stream,
                        )?;
                        probe_time += t0.elapsed().as_secs_f64();
                        if timing {
                            decode_timings.add(&step.timings);
                        }
                        decode_steps += 1;
                        probe_tokens += 1;
                        answer_tokens.push(current);
                        let next = step
                            .next_token
                            .ok_or("generation produced no next token")?
                            as usize;
                        let next_hidden = step.hidden;
                        // Keep the draft KV aligned for a possible resume.
                        {
                            let mtp = model.mtp.as_mut().ok_or("MTP model is missing")?;
                            mtp.forward_kv_only(&model.cpu.gguf, &h_before, token, &stream)?;
                        }
                        current = next;
                        h_pending = next_hidden;
                    }
                    spec_stats.auto_probe_tokens += probe_tokens;
                    spec_stats.auto_probe_time_s += probe_time;
                    if probe_tokens >= 2 && probe_time > 0.0 {
                        let sample_rate = probe_tokens as f64 / probe_time;
                        let probe_rate = match auto_baseline_tok_s {
                            Some(prev) => 0.7 * prev + 0.3 * sample_rate,
                            None => sample_rate,
                        };
                        auto_baseline_tok_s = Some(probe_rate);
                        let spec_rate = if spec_stats.window_time_s > 0.0 {
                            spec_stats.window_emitted as f64 / spec_stats.window_time_s
                        } else {
                            0.0
                        };
                        if spec_rate > 0.0 && spec_rate < probe_rate * 0.92 {
                            auto_slow_streak += 1;
                            if auto_slow_streak >= 2 {
                                spec_stats.disabled = true;
                                auto_suffix_disabled = false;
                                auto_disabled_mtp_round = Some(spec_stats.mtp_rounds);
                                auto_disable_mtp_rate_tok_s = Some(spec_rate);
                                suffix_baseline_tok_s = probe_rate;
                                suffix_trial_rounds = 0;
                                suffix_trial_emitted = 0;
                                suffix_trial_time_s = 0.0;
                                println!(
                                    "[mtp] auto disabled MTP after {} MTP rounds: recent width {} {:.3} tok/s < ordinary probe {:.3} tok/s",
                                    spec_stats.mtp_rounds, auto_width, spec_rate, probe_rate
                                );
                            }
                        } else {
                            auto_slow_streak = 0;
                        }
                    }
                    spec_stats.window_emitted = 0;
                    spec_stats.window_time_s = 0.0;
                }
            }
        }
    } else {
        let mut need_forward_first =
            deferred_prompt && first_emit.is_some() && !stopped_on_eog && answer_tokens.len() < n_gen;
        let mut last_progress = Instant::now();
        while !stopped_on_eog && answer_tokens.len() < n_gen {
            if !gpu_profile_started && decode_steps >= 8 {
                swik::nano_profile::enable();
                gpu_profile_started = true;
            }
            if need_forward_first {
                need_forward_first = false;
            } else {
                if eos.is_some_and(|e| current == e) {
                    stopped_on_eog = true;
                    stop_reason = "eog";
                    break;
                }
                let emit_at = Instant::now();
                if answer_tokens.is_empty() {
                    first_emit = Some(emit_at);
                } else if answer_tokens.len() == 1 {
                    if let Some(t0) = first_emit {
                        second_token_gap_s = emit_at.duration_since(t0).as_secs_f64();
                    }
                }
                answer_tokens.push(current);
                if answer_tokens.len() >= n_gen {
                    break;
                }
                if deferred_prompt {
                    let _ = model
                        .moe
                        .prompt_refill_step(&stream, 1, 1, Duration::from_millis(1))?;
                }
            }
            let token =
                u32::try_from(current).map_err(|_| "answer token id overflows u32")?;
            let step = model.forward_token(token, false, true, timing, &stream)?;
            if timing {
                decode_timings.add(&step.timings);
            }
            decode_steps += 1;
            current = step.next_token.ok_or("generation produced no next token")? as usize;
            if progress_seconds > 0
                && last_progress.elapsed()
                    >= Duration::from_secs(progress_seconds as u64)
            {
                let elapsed = decode_start.elapsed().as_secs_f64();
                println!(
                    "[progress] generated={} decode_steps={} elapsed={:.1}s decode_tok_s={:.1} free_vram={:.3} GiB",
                    answer_tokens.len(),
                    decode_steps,
                    elapsed,
                    answer_tokens.len() as f64 / elapsed.max(1e-9),
                    swik::gpu::free_mem_bytes(0).unwrap_or(0) as f64
                        / (1024.0 * 1024.0 * 1024.0)
                );
                last_progress = Instant::now();
            }
        }
    }
    let decode_secs = decode_start.elapsed().as_secs_f64();
    if mtp_calibration {
        let out = get_opt(args, "--mtp-calibrate-out")?
            .or(get_opt(args, "--mtp-counts")?)
            .ok_or("--mtp-calibrate needs --mtp-calibrate-out PATH or --mtp-counts PATH")?;
        let mtp = model.mtp.as_ref().ok_or("MTP model is missing")?;
        save_mtp_counts(&out, mtp)?;
        println!("[mtp] wrote calibration counts to {out}");
    }
    model.moe.save_counts()?;
    let mut refill_drain_secs = 0.0f64;
    if deferred_prompt {
        let drain_start = Instant::now();
        let progress = model.moe.finish_prompt_refill(&stream)?;
        refill_drain_secs = drain_start.elapsed().as_secs_f64();
        eprintln!(
            "[counts] prompt refill after answer: VRAM loaded {} (left {}, skipped {}), RAM loaded {} (left {}), drain {:.3}s",
            progress.vram_loaded,
            progress.vram_left,
            progress.vram_skipped,
            progress.ram_loaded,
            progress.ram_left,
            refill_drain_secs
        );
    }
    let first_token_secs = first_emit
        .map(|t| t.duration_since(prompt_start).as_secs_f64())
        .unwrap_or(prompt_secs + prompt_boundary_secs);
    let refill_status = model.moe.prompt_refill_status();
    let (answer_hits, answer_requests, answer_hit_pct) = if let (Some(before), Some(after)) =
        (decode_stats_before.as_ref(), if hit_timeline { Some(model.moe.warehouse_stats()) } else { None })
    {
        let hits = after.vram_hits.saturating_sub(before.vram_hits);
        let calls = after.ensure_calls.saturating_sub(before.ensure_calls);
        let requests = calls.saturating_mul(model.moe.expert_used_per_token() as u64);
        (hits, requests, if requests > 0 { hits as f64 * 100.0 / requests as f64 } else { 0.0 })
    } else {
        (0, 0, 0.0)
    };
    if hit_timeline {
        println!("[hit] answer: {answer_hits}/{answer_requests} = {answer_hit_pct:.2}%");
    }
    if show_warehouse {
        if let Some(before) = decode_stats_before.as_ref() {
            let after = model.moe.warehouse_stats();
            let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
            let dhits = after.vram_hits.saturating_sub(before.vram_hits);
            let dloads = after.vram_loads.saturating_sub(before.vram_loads);
            let hit_pct = if dhits + dloads > 0 {
                100.0 * dhits as f64 / (dhits + dloads) as f64
            } else {
                0.0
            };
            println!(
                "[decode-warehouse] hits={dhits} loads={dloads} ({hit_pct:.2}%) h2d={:.3} GiB d2h={:.3} GiB ssd={:.3} GiB ({} reads, ssd_read={:.3}s, staging_wait={:.3}s) ram_ev={}",
                gib(after.h2d_bytes.saturating_sub(before.h2d_bytes)),
                gib(after.d2h_bytes.saturating_sub(before.d2h_bytes)),
                gib(after.ssd_bytes.saturating_sub(before.ssd_bytes)),
                after.ssd_reads.saturating_sub(before.ssd_reads),
                (after.ssd_read_s - before.ssd_read_s).max(0.0),
                (after.staging_wait_s - before.staging_wait_s).max(0.0),
                after.ram_evictions.saturating_sub(before.ram_evictions),
            );
            let (rw, eh, mg, mi) = model.moe.verify_prof_stats();
            if mg > 0 || rw > 0.0 {
                println!(
                    "[decode-verify-prof] router_wait={:.3}s ensure_host={:.3}s miss_groups={} miss_items={}",
                    rw, eh, mg, mi
                );
            }
        }
    }
    let mut mtp_report = serde_json::Value::Null;
    if let Some(mtp) = model.mtp.as_ref().filter(|_| mtp_width > 0) {
        let s = &spec_stats;
        let acceptance = if s.drafted > 0 {
            s.accepted as f64 / s.drafted as f64
        } else {
            0.0
        };
        let per_round = if s.rounds > 0 {
            s.emitted as f64 / s.rounds as f64
        } else {
            0.0
        };
        let round_tok_s = if s.round_time_s > 0.0 {
            s.emitted as f64 / s.round_time_s
        } else {
            0.0
        };
        println!(
            "[mtp] draft={} auto={} calibration={} suffix_rounds={} suffix_accepted={}/{} rounds={} drafted={} accepted={} acceptance={:.4} confirmed_per_round={:.3} emitted={} round_time={:.3}s draft_time={:.3}s verify_time={:.3}s round_tok_s={:.3} disabled={}",
            mtp_width,
            mtp_auto,
            mtp.calibration,
            s.suffix_rounds,
            s.suffix_accepted,
            s.suffix_drafted,
            s.rounds,
            s.drafted,
            s.accepted,
            acceptance,
            per_round,
            s.emitted,
            s.round_time_s,
            s.draft_time_s,
            s.verify_time_s,
            round_tok_s,
            s.disabled
        );
        for w in 1..=3 {
            let ws = &s.by_width[w];
            if ws.rounds > 0 {
                let wr = if ws.time_s > 0.0 {
                    ws.emitted as f64 / ws.time_s
                } else {
                    0.0
                };
                println!(
                    "[mtp] width {w}: rounds={} drafted={} accepted={} acceptance={:.4} confirmed_per_round={:.3} round_tok_s={:.3}",
                    ws.rounds,
                    ws.drafted,
                    ws.accepted,
                    ws.accepted as f64 / ws.drafted.max(1) as f64,
                    ws.emitted as f64 / ws.rounds as f64,
                    wr
                );
            }
        }
        let mtp_rounds = s.mtp_rounds;
        let mtp_drafted = s.drafted.saturating_sub(s.suffix_drafted);
        let mtp_accepted = s.accepted.saturating_sub(s.suffix_accepted);
        let mtp_emitted = s.emitted.saturating_sub(s.suffix_emitted);
        let mtp_time_s = (s.round_time_s - s.suffix_time_s).max(0.0);
        let mtp_acceptance = if mtp_drafted > 0 {
            mtp_accepted as f64 / mtp_drafted as f64
        } else {
            0.0
        };
        let mtp_confirmed = if mtp_rounds > 0 {
            mtp_emitted as f64 / mtp_rounds as f64
        } else {
            0.0
        };
        let mtp_round_tok_s = if mtp_time_s > 0.0 {
            mtp_emitted as f64 / mtp_time_s
        } else {
            0.0
        };
        println!(
            "[mtp] mtp-only rounds={} drafted={} accepted={} acceptance={:.4} confirmed_per_round={:.3} emitted={} round_time={:.3}s round_tok_s={:.3}",
            mtp_rounds,
            mtp_drafted,
            mtp_accepted,
            mtp_acceptance,
            mtp_confirmed,
            mtp_emitted,
            mtp_time_s,
            mtp_round_tok_s
        );
        println!(
            "[mtp] resident_experts={} calls={} vram_bytes={} own_head_bytes={}",
            mtp.expert_ids.len(),
            mtp.calls,
            mtp_vram_bytes,
            mtp.own_head_bytes
        );
        if mtp.calibration && mtp.calls > 0 {
            let mut order: Vec<u32> = (0..512u32).collect();
            order.sort_by(|&a, &b| {
                mtp.expert_selection_counts[b as usize]
                    .cmp(&mtp.expert_selection_counts[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            let mut total = 0u64;
            for &v in &mtp.expert_selection_counts {
                total += v;
            }
            for n in [64usize, 128, 256] {
                let covered: u64 = order[..n]
                    .iter()
                    .map(|&id| mtp.expert_selection_counts[id as usize])
                    .sum();
                println!(
                    "[mtp] calibration top-{n} covers {:.2}% of {} selections",
                    100.0 * covered as f64 / total.max(1) as f64,
                    total
                );
            }
        }
        mtp_report = serde_json::json!({
            "width_requested": mtp_width,
            "auto": mtp_auto,
            "calibration": mtp.calibration,
            "resident_experts": mtp.expert_ids.len(),
            "calls": mtp.calls,
            "vram_bytes": mtp_vram_bytes,
            "own_head_bytes": mtp.own_head_bytes,
            "rounds": s.rounds,
            "drafted": s.drafted,
            "accepted": s.accepted,
            "acceptance_rate": acceptance,
            "confirmed_per_round": per_round,
            "emitted": s.emitted,
            "round_time_s": s.round_time_s,
            "draft_time_s": s.draft_time_s,
            "verify_time_s": s.verify_time_s,
            "round_tok_s": round_tok_s,
            "mtp_rounds": mtp_rounds,
            "mtp_drafted": mtp_drafted,
            "mtp_accepted": mtp_accepted,
            "mtp_acceptance_rate": mtp_acceptance,
            "mtp_confirmed_per_round": mtp_confirmed,
            "mtp_emitted": mtp_emitted,
            "mtp_time_s": mtp_time_s,
            "mtp_round_tok_s": mtp_round_tok_s,
            "disabled": s.disabled,
            "suffix_rounds": s.suffix_rounds,
            "suffix_drafted": s.suffix_drafted,
            "suffix_accepted": s.suffix_accepted,
            "suffix_emitted": s.suffix_emitted,
            "suffix_time_s": s.suffix_time_s,
            "suffix_min": mtp_suffix_min,
            "suffix_key": mtp_suffix_key,
            "suffix_only": mtp_suffix_only,
            "auto_probe_tokens": s.auto_probe_tokens,
            "auto_probe_time_s": s.auto_probe_time_s,
            "auto_baseline_tok_s": auto_baseline_tok_s,
            "auto_disabled_mtp_round": auto_disabled_mtp_round,
            "auto_disable_mtp_rate_tok_s": auto_disable_mtp_rate_tok_s,
            "auto_suffix_disabled": auto_suffix_disabled,
            "auto_suffix_disable_rate_tok_s": auto_suffix_disable_rate_tok_s,
            "auto_suffix_disable_baseline_tok_s": auto_suffix_disable_baseline_tok_s,
            "suffix_baseline_tok_s": suffix_baseline_tok_s,
            "widths": (1..=3).map(|w| {
                let ws = &s.by_width[w];
                serde_json::json!({
                    "width": w,
                    "rounds": ws.rounds,
                    "drafted": ws.drafted,
                    "accepted": ws.accepted,
                    "acceptance_rate": if ws.drafted > 0 {
                        ws.accepted as f64 / ws.drafted as f64
                    } else {
                        0.0
                    },
                    "confirmed_per_round": if ws.rounds > 0 {
                        ws.emitted as f64 / ws.rounds as f64
                    } else {
                        0.0
                    },
                    "round_tok_s": if ws.time_s > 0.0 {
                        ws.emitted as f64 / ws.time_s
                    } else {
                        0.0
                    },
                })
            }).collect::<Vec<_>>(),
        });
    }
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
        "[generate] n_prompt={} n_generated={} stop_reason={} prompt_time={:.3}s prompt_boundary={:.3}s first_token={:.3}s second_token_gap={:.3}s decode_time={:.3}s decode_steps={}",
        prompt_tokens.len(),
        answer_tokens.len(),
        stop_reason,
        prompt_secs,
        prompt_boundary_secs,
        first_token_secs,
        second_token_gap_s,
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
            "prompt_refill_drain_s": refill_drain_secs,
            "refill_vram_loaded": refill_status.vram_loaded,
            "refill_vram_skipped": refill_status.vram_skipped,
            "refill_ram_loaded": refill_status.ram_loaded,
            "refill_vram_left": refill_status.vram_left,
            "refill_ram_left": refill_status.ram_left,
            "ttft_s": first_token_secs,
            "first_token_s": first_token_secs,
            "second_token_gap_s": second_token_gap_s,
            "decode_time_s": decode_secs,
            "decode_steps": decode_steps,
            "decode_tok_s": if decode_secs > 0.0 { decode_steps as f64 / decode_secs } else { 0.0 },
            "answer_hits": answer_hits,
            "answer_requests": answer_requests,
            "answer_hit_pct": answer_hit_pct,
            "decode_avg_ms": timings_json(&decode_avg),
            "prompt_avg_ms": timings_json(&prompt_timings.average()),
            "mtp": mtp_report,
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
    let force_resident = has_flag(args, "--force-resident");
    let gpu_profile = has_flag(args, "--gpu-profile");
    let moe_graph = has_flag(args, "--moe-graph");
    let show_warehouse = has_flag(args, "--warehouse-status");
    if force_resident && has_flag(args, "--cpu-experts") {
        return Err("--force-resident measures the GPU-only upper bound; disable --cpu-experts".into());
    }
    if gpu_profile && has_flag(args, "--cpu-experts") {
        return Err("--gpu-profile supports the GPU-only path, not --cpu-experts".into());
    }
    if moe_graph && has_flag(args, "--cpu-experts") {
        return Err("--moe-graph supports the GPU-only expert path, not --cpu-experts".into());
    }
    if gpu_profile && timing {
        return Err("--gpu-profile cannot be combined with --timing or --timeline".into());
    }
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
    let share_kv = want_share_kv(args)?;
    let mut model = NanoFullModel::from_cpu_with_mtp_shared(
        cpu,
        slots,
        max_tokens,
        warehouse_cfg,
        None,
        share_kv,
        &stream,
    )?;
    configure_cpu_experts_from_args(args, &mut model, &stream)?;
    if moe_graph {
        model.enable_expert_graphs(&stream)?;
    }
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
        model.moe.reset_stats();
        println!("[warmup] one GPU-only pass over {} tokens completed; state reset", all_tokens.len());
    }
    if force_resident {
        model.moe.set_force_resident(true);
        println!("[force-resident] upper-bound diagnostic enabled: misses are replaced by resident experts, answers intentionally differ");
    }
    let t_run = Instant::now();
    let mut hit_window_hits = 0u64;
    let mut hit_window_calls = 0u64;
    let mut hit_window_start = 0usize;
    let used_per_token = model.moe.expert_used_per_token() as u64;
    let mut gpu_profile_started = !gpu_profile;
    for (token_index, &token) in all_tokens.iter().enumerate() {
        if !gpu_profile_started && token_index >= 8 {
            swik::nano_profile::enable();
            gpu_profile_started = true;
        }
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
    if force_resident {
        let n_moe = model.moe.layers.iter().filter(|l| l.is_some()).count();
        let total = all_tokens.len() as u64 * used_per_token * n_moe as u64;
        println!(
            "[force-resident] replaced {} of {} selected expert slots; no RAM/SSD/VRAM expert copy was made",
            model.moe.force_resident_misses(),
            total
        );
    }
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
    let share_kv = want_share_kv(args)?;
    let mut model = NanoFullModel::from_cpu_with_mtp_shared(
        cpu,
        slots,
        max_tokens,
        warehouse_cfg,
        None,
        share_kv,
        &stream,
    )?;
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
    if timing {
        model.moe.reset_stats();
    }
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
            let t_chunk = Instant::now();
            let step = model.forward_prompt_chunk(
                part,
                last && logits_out.is_some(),
                last,
                timing,
                &stream,
            )?;
            if timing {
                let elapsed = t_chunk.elapsed().as_secs_f64();
                let s = &step.timings;
                eprintln!(
                    "[chunk] {}/{}: {} tokens in {:.3}s ({:.1} tok/s) | total {:.3} | router {:.3} | copy {:.3} | experts {:.3} | gdp {:.3} | attention {:.3} | output {:.3} | other {:.3} | since_start {:.3}s",
                    ci + 1,
                    n_chunks,
                    part.len(),
                    elapsed,
                    part.len() as f64 / elapsed.max(1e-9),
                    s.total_s,
                    s.router_s,
                    s.copy_s,
                    s.experts_s,
                    s.gdp_s,
                    s.attention_s,
                    s.output_s,
                    s.other_s,
                    t_run.elapsed().as_secs_f64()
                );
            }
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
        let ws = model.moe.warehouse_stats();
        let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "[warehouse-profile] ssd_read {:.3}s ({:.3} GiB, {} reads), staging_wait {:.3}s, h2d {:.3} GiB, d2h {:.3} GiB, vram_loads {}, vram_hits {}",
            ws.ssd_read_s,
            gib(ws.ssd_bytes),
            ws.ssd_reads,
            ws.staging_wait_s,
            gib(ws.h2d_bytes),
            gib(ws.d2h_bytes),
            ws.vram_loads,
            ws.vram_hits
        );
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
    let result = match mode {
        "tokenize" => cmd_tokenize(&args[2..]),
        "generate" => cmd_generate(&args[2..]),
        "mtp-calibrate" => cmd_mtp_calibrate(&args[2..]),
        "eval-tokens" => cmd_eval_tokens(&args[2..]),
        "prefill" => cmd_prefill(&args[2..]),
        "warehouse" => cmd_warehouse(&args[2..]),
        "-h" | "--help" | "help" | "" => {
            println!("{}", usage());
            Ok(())
        }
        other => Err(format!("unknown mode `{other}`\n{}", usage())),
    };
    swik::nano_profile::print_summary();
    result
}
