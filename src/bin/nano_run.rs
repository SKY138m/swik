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

use swik::file_copy::FileCopies;
use swik::gguf::GgufFile;
use swik::nano_dflash::NanoDFlash;
use swik::probe::{default_cache_path, load_cache};
use swik::gpu::GpuStream;
use swik::nano::KvFormat;
use swik::nano::cpu::{NanoCpuModel, write_swiklog1};
use swik::nano::expert::copy::unpacked_down_bytes;
use swik::nano::expert::pcie::PCIE_MISS_SHARE_PCT;
use swik::nano::expert::CpuKernel;
use swik::nano::layout::NanoLayout;
use swik::nano_full::{FullTimings, NanoFullModel, VERIFY_LIMIT};
use swik::nano_mtp::{DEFAULT_MTP_EXPERTS, MtpLoadOptions, NanoMtpModel};
use swik::nano_spec::{
    mtp_top_ids, MtpSource, PromptHidden, SpecConfig, SpecModeStats, SpecSession,
    AUTO_SPEC_WIDTH, MAX_DFLASH_WIDTH, PREFER_DFLASH_WHEN_BOTH,
};
use swik::tokenizer::Tokenizer;
use swik::warehouse::{
    CountsConfig, ExpertPart, ExpertSpec, ExpertWarehouse, LayerConfig, ReplacePolicy,
    WarehouseConfig,
    default_ram_expert_limit, default_ram_pressure_thresholds,
};

const QUESTIONS: &str = "benchmarks/expert_usage/questions.json";

fn usage() -> String {
    "usage:\n  nano_run tokenize --model PATH --prompt TEXT [--raw] [--reasoning-effort low]\n  nano_run generate --model PATH --prompt TEXT [--out-dir DIR] [--n-gen N] [--progress-seconds N] [--expert-slots N] [--ctx N] [--kv fp8|f16] [--prefill-chunk N] [--no-prefill-batch] [--share-kv] [--timing] [--hit-timeline] [--decode-latency] [--defer-prompt-refill] [--gpu-profile] [--moe-graph] [--raw] [--reasoning-effort low] [--cpu-experts] [--cpu-threads N] [--cpu-kernel NAME] [--pcie-share PCT] [--pcie-initial PCT] [--pcie-miss] [--replace lru|score] [--freeze-placement] [--counts-file PATH] [--default-counts PATH] [--no-warm-start] [--slot-rebalance] [--warehouse-status] [--prompt-state PATH]\n  nano_run mtp-calibrate --model PATH --mtp-model PATH --prompts FILE [--limit N] [--expert-slots N] [--kv fp8|f16] [--mtp-kv N] [--mtp-prefill N] [--out PATH]\n  nano_run eval-tokens --model PATH --tokens TOKENS.json --logits-out LOGITS.swiklog [--expert-slots N] [--ctx N] [--kv fp8|f16] [--share-kv] [--timing] [--timeline] [--hit-timeline] [--warmup] [--force-resident] [--gpu-profile] [--moe-graph] [--cpu-experts] [--cpu-threads N] [--cpu-kernel NAME] [--pcie-share PCT] [--pcie-initial PCT] [--pcie-miss] [--replace lru|score] [--freeze-placement] [--counts-file PATH] [--default-counts PATH] [--no-warm-start] [--prompt-tokens N] [--slot-rebalance] [--warehouse-status]\n  nano_run prefill --model PATH --tokens TOKENS.json [--logits-out FILE] [--prefill-chunk N] [--no-prefill-batch] [--expert-slots N] [--ctx N] [--kv fp8|f16] [--share-kv] [--timing] [--replace lru|score] [--counts-file PATH] [--default-counts PATH] [--no-warm-start] [--warehouse-status]\n  --cpu-experts runs VRAM-resident experts on the GPU and missed experts on the CPU while the GPU computes attention; --pcie-share PCT freezes that percentage of misses to the GPU, --pcie-initial PCT sets only the adaptive starting value, and without either the stored PC share is the initial adaptive value; --pcie-miss experiments with one of four shares per missed-expert count instead of one adaptive share; it can change greedy answers because the current CPU and GPU expert paths are not bitwise identical on every input\n  --prompt-state PATH (generate, no MTP/DFlash; for repeated measurements) loads the state after the prompt from PATH and skips prefill, or, when PATH does not exist, prefills and saves it; delete the file after changing the prefill kernels\n  --gpu-profile prints event-span group times, kernel launch counts, and host gaps for ordinary decode or eval-tokens (GPU-only path, MTP off); it starts after 8 tokens and adds one token-boundary sync\n  --force-resident (eval-tokens) is the upper-bound diagnostic: after the router returns, non-resident experts are replaced by distinct resident experts, so no RAM/SSD/VRAM expert copy occurs. Answers intentionally differ; use --warmup so each layer has resident experts\n  --moe-graph enables the per-layer MoE expert-compute HIP graphs. It is off by default: on this PC the graph build reduced launches but was slightly slower in unprofiled A/B (results in benchmarks/nano_cpu/README.md)\n  --kv sets the number format of the KV cache: fp8 (default, the format the model was trained with) or f16, which takes twice the memory and matches the F16 reference logits\n  --timeline prints one overlap timeline line per eval token; --hit-timeline prints VRAM hit counts every 128 tokens for eval-tokens and the answer-window total for generate; --timing alone prints the token-average phase and overlap summary\n  --decode-latency (generate, non-MTP) prints per-step decode p50/p95/p99/max, the five slowest steps, and the steps at the 128/384 answer-token target updates; it does not sync the GPU and is available with --slot-rebalance\n  --defer-prompt-refill (GPU-only non-MTP generate) emits the first token before the post-prompt VRAM/RAM refill and continues the refill in small slices between decode steps, finishing any remaining copies after the answer; the first token comes sooner but decode is slower and a long answer can end later, so it is off by default\n  --warmup runs one GPU-only pass over the token list before resetting state and measuring, so the VRAM/RAM cache is warm (used for hit-rate tests)\n  --cpu-threads/--cpu-kernel override the stored PC probe choice\n  --replace selects VRAM replacement (default score; lru is also available); --freeze-placement keeps the loaded placement and requires --cpu-experts (frozen misses go to CPU); --counts-file loads/saves decayed expert counts (fallback --default-counts) and warm-starts placement; --prompt-tokens marks the prompt length for a one-shot replan\n  --slot-rebalance moves whole VRAM expert slots between layers of equal slot stride using answer-token observations (with MTP, the accepted tokens of verify batches); it is off by default, needs the GPU-only decode path, and starts at the load-time equal capacities\n  --prefill-chunk N reads N prompt tokens per batch (default 8192 for generate, 1024 for prefill); prompts of 100 tokens or fewer, and runs with --cpu-experts, use the token-by-token path; --no-prefill-batch forces that path (prefill also accepts it for a last-logits reference run)\n  --mtp-model enables MTP drafting; --mtp-draft N fixes the width 1..3 (0 is ordinary decode), --mtp-auto chooses the width and turns drafting off if it is slower, --mtp-experts N limits the draft router to N resident experts from --mtp-counts (default benchmarks/nano_cpu/mtp_expert_counts.json) or --mtp-expert-ids, --mtp-calibrate runs all 512 experts through a scratch buffer and writes counts to --mtp-calibrate-out; --mtp-kv N sets the rolling draft KV (default 4096), --mtp-prefill N fills recent prompt pairs into it (default 2048), --mtp-own-head uses the MTP file's embedding and output head instead of the target's, --no-mtp-suffix disables the CPU n-gram suffix shortcut, --mtp-cpu-share computes some missed experts on the CPU while others are copied (off by default: CPU and GPU expert results are not bitwise identical on every input and the split follows measured speeds, so greedy answers can change), --mtp-suffix-min N requires at least N suffix tokens (default 0 = current draft width), --mtp-suffix-key N requires a matched suffix of N tokens (default 8), --mtp-suffix-only uses only the CPU suffix drafter (no MTP drafting; requires --mtp-model and --mtp-draft >= 1), --mtp-debug prints one line per draft round, and --ignore-eos keeps generating past the EOG token\n  --dflash-model enables the single-line Nano DFlash-2 drafter; --dflash-draft N fixes the width 1..15 (0 disables it), --dflash-auto chooses the width and truncates by measured acceptance and expected expert misses (default when the model is given), --no-mtp-suffix also disables the suffix shortcut for DFlash, and --dflash-debug prints one line per DFlash round. DFlash requires greedy decoding; when both --mtp-model and --dflash-model are given, the measured faster drafter (MTP) is used by default\n  nano_run warehouse --model PATH [--expert-slots N] [--ram-experts-gib GIB] [--load-all] [--record RECORD.bin]\n  warehouse options: --ram-experts-gib GIB, --ram-reserve-gib GIB (available RAM left to other programs; default 4 GiB, trimmed back to 5), --pinned-ram, --no-pinned-ram, --direct-io, --no-direct-io, --no-cpu-copies, --preload-ram, --warehouse-status\n  prompt source: --prompt TEXT, --prompt-file PATH, or --question-id ko-01"
        .into()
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

/// Open the model file with the KV format of `--kv`.
fn open_model(args: &[String], path: &str) -> Result<NanoCpuModel, String> {
    let mut cpu = NanoCpuModel::open(Path::new(path))?;
    if let Some(format) = get_opt(args, "--kv")? {
        cpu.cfg.kv_format = KvFormat::parse(&format)?;
    }
    Ok(cpu)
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
/// I/O defaults to on.  The RAM limit defaults to the current budget rule,
/// which leaves 4 GiB of available RAM free.
fn warehouse_config(
    args: &[String],
    cpu: &NanoCpuModel,
    dry_run: bool,
) -> Result<WarehouseConfig, String> {
    let cache = load_cache(&default_cache_path()).0;
    let startup = cache.as_ref().and_then(|c| c.startup.as_ref());
    let ram_info = swik::probe::system::ram_info();
    // `--ram-reserve-gib R` leaves R GiB of available RAM to other programs
    // instead of the default 4-5 GiB: the RAM cache is trimmed only when
    // available RAM drops below R, down to R + 0.5.  Its default limit leaves
    // R + 2 GiB available: the process needs about 0.5 GiB beside the cache,
    // and a limit closer to R makes loading trim whole chunks at once.
    let reserve = match parse_f64_opt(args, "--ram-reserve-gib")? {
        Some(gib) if !(0.5..=16.0).contains(&gib) => {
            return Err(format!("--ram-reserve-gib {gib}: use 0.5 to 16"));
        }
        Some(gib) => Some((gib * GIB as f64).round() as u64),
        None => None,
    };
    let (ram_low_water_bytes, ram_target_bytes) = match reserve {
        Some(r) => (r, r + GIB / 2),
        None => default_ram_pressure_thresholds(),
    };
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
            match reserve {
                Some(r) => ram_info
                    .available_bytes
                    .saturating_sub(r + 2 * GIB)
                    .min(layout.expert_total_bytes),
                None => default_ram_expert_limit(
                    ram_info.available_bytes,
                    layout.expert_total_bytes,
                ),
            }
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
    let slot_rebalance = has_flag(args, "--slot-rebalance");
    if slot_rebalance {
        if has_flag(args, "--share-kv") {
            return Err("--slot-rebalance cannot be combined with --share-kv".into());
        }
        if has_flag(args, "--cpu-experts") {
            return Err("--slot-rebalance needs the GPU-only expert path; disable --cpu-experts".into());
        }
        if has_flag(args, "--freeze-placement") {
            return Err("--slot-rebalance cannot be combined with --freeze-placement".into());
        }
        if has_flag(args, "--force-resident") {
            return Err("--slot-rebalance cannot be combined with --force-resident".into());
        }
        if has_flag(args, "--defer-prompt-refill") {
            return Err(
                "--slot-rebalance cannot be combined with --defer-prompt-refill".into(),
            );
        }
        if has_flag(args, "--timing") || has_flag(args, "--timeline") {
            return Err(
                "--slot-rebalance needs the GPU-only pass; use --gpu-profile instead of --timing/--timeline"
                    .into(),
            );
        }
        if get_opt(args, "--dflash-model")?.is_some() {
            return Err("--slot-rebalance cannot be combined with --dflash-model".into());
        }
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
        slot_rebalance,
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

fn print_spec_stats(model: &NanoFullModel) {
    let st = model.moe.spec_stats;
    if st.passes == 0 {
        return;
    }
    let n = st.passes as f64;
    println!(
        "[spec-miss] verify_passes={} missed/pass={:.2} fetched/pass={:.2} fetched_MiB/pass={:.2} dropped_picks/pass={:.2}",
        st.passes,
        st.missed as f64 / n,
        st.fetched as f64 / n,
        st.fetched_bytes as f64 / n / (1024.0 * 1024.0),
        st.dropped_picks as f64 / n
    );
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
    let cpu = open_model(args, &model_path)?;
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
    let mtp_debug = has_flag(args, "--mtp-debug") || has_flag(args, "--dflash-debug");
    let show_warehouse = has_flag(args, "--warehouse-status");
    let hit_timeline = has_flag(args, "--hit-timeline");
    let decode_latency = has_flag(args, "--decode-latency");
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
    let dflash_model_path = get_opt(args, "--dflash-model")?;
    let dflash_draft_arg = get_opt(args, "--dflash-draft")?;
    let mut dflash_auto = has_flag(args, "--dflash-auto");
    let mut dflash_width = match dflash_draft_arg.as_deref() {
        Some("auto") => {
            dflash_auto = true;
            AUTO_SPEC_WIDTH
        }
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid --dflash-draft: {v}"))?,
        None => {
            if dflash_model_path.is_some() {
                dflash_auto = true;
                AUTO_SPEC_WIDTH
            } else {
                0
            }
        }
    };
    if dflash_auto {
        dflash_width = if dflash_width == 0 {
            AUTO_SPEC_WIDTH
        } else {
            dflash_width
        };
    }
    if dflash_width > MAX_DFLASH_WIDTH {
        return Err(format!(
            "--dflash-draft must be 0..{MAX_DFLASH_WIDTH} or auto"
        ));
    }
    if dflash_width > 0
        && (gpu_profile || moe_graph || has_flag(args, "--cpu-experts"))
    {
        return Err("DFlash drafting cannot be combined with --gpu-profile, --moe-graph or --cpu-experts".into());
    }
    let dflash_requested = dflash_model_path.is_some() && dflash_width > 0;
    let mtp_requested = mtp_model_path.is_some() && mtp_width > 0;
    // Both flags select the measured faster drafter for greedy runs.
    let use_dflash =
        dflash_requested && (!mtp_requested || PREFER_DFLASH_WHEN_BOTH);
    if dflash_requested && mtp_requested && !use_dflash {
        println!(
            "[dflash] both drafters were given; using the measured faster MTP default (pass only --dflash-model to run DFlash)"
        );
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
    let spec_config = SpecConfig {
        auto: if use_dflash { dflash_auto } else { mtp_auto },
        width: if use_dflash {
            dflash_width.max(1)
        } else {
            mtp_width.max(1)
        },
        suffix: !has_flag(args, "--no-mtp-suffix"),
        suffix_only: mtp_suffix_only,
        suffix_min: mtp_suffix_min,
        suffix_key: mtp_suffix_key,
        debug: mtp_debug,
        timing,
        dflash: use_dflash,
    };
    let mtp_plan = if mtp_requested && !use_dflash {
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
        let own_head = has_flag(args, "--mtp-own-head");
        Some(MtpSource {
            path: PathBuf::from(mtp_model_path.as_ref().unwrap()),
            experts: keep_experts,
            kv_tokens: mtp_kv,
            expert_ids: explicit_ids,
            counts: counts_path.map(PathBuf::from),
            own_embedding: own_head || has_flag(args, "--mtp-own-embedding"),
            own_output: own_head || has_flag(args, "--mtp-own-output"),
            calibration: mtp_calibration,
        })
    } else {
        None
    };

    let t_load = Instant::now();
    let cpu = open_model(args, &model_path)?;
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
    let mtp = mtp_plan
        .map(|source| {
            source.load(&cpu, slots, max_tokens, 0, &stream, &|line| println!("{line}"))
        })
        .transpose()?;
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
    if let Some(name) = get_opt(args, "--spec-miss")? {
        let mode = swik::gpu::SpecMissMode::parse(&name)
            .ok_or("--spec-miss must be off, skip, renorm or sub")?;
        let min_weight = parse_f64_opt(args, "--spec-miss-min")?.unwrap_or(0.1) as f32;
        if !(0.0..=1.0).contains(&min_weight) {
            return Err("--spec-miss-min must be between 0 and 1".into());
        }
        model.moe.set_spec_miss(swik::gpu::SpecMiss { mode, min_weight });
        println!("[spec-miss] mode={name} min_weight={min_weight}");
    }
    if model.mtp.is_some() {
        model.moe.warehouse.enable_read_ahead()?;
        if has_flag(args, "--mtp-cpu-share") {
            model.moe.enable_verify_cpu(&stream)?;
        }
    }
    if swik::nano_moe::route_predict_enabled() && !model.moe.warehouse.reads_ahead() {
        model.moe.warehouse.enable_read_ahead()?;
    }
    let mut dflash = if use_dflash {
        let path = dflash_model_path.as_deref().unwrap();
        let t_df = Instant::now();
        let df = NanoDFlash::load(
            Path::new(path),
            &model,
            max_tokens,
            VERIFY_LIMIT,
            &stream,
        )?;
        println!(
            "[dflash] loaded {} in {:.2}s (layers={}, conv={}, group={}, window={}, final_rope={}, top_k={}, target_layers={:?})",
            path,
            t_df.elapsed().as_secs_f64(),
            df.model.cfg.n_layer,
            df.model.cfg.conv_kernel,
            df.model.cfg.conv_group,
            df.model.cfg.swa_window,
            df.model.cfg.rope_pattern.last().copied().unwrap_or(true),
            df.model.cfg.selector_top_k,
            df.model.cfg.target_layers
        );
        Some(df)
    } else {
        None
    };
    let dflash_tap_layers = dflash
        .as_ref()
        .map(|d| d.model.cfg.target_layers.clone())
        .unwrap_or_default();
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
    swik::gpu::vram_trace("after load");

    let mut prompt_timings = TimingAccum::new();
    let mut decode_timings = TimingAccum::new();
    let prompt_start = Instant::now();
    let mut next_token = None;
    let mut last_hidden: Option<Vec<f32>> = None;
    let mtp_prompt_hidden = model.mtp.is_some() && mtp_prefill > 0;
    let mut prompt_hidden = PromptHidden::new(
        model.cfg.n_embd,
        if mtp_prompt_hidden { mtp_prefill } else { 0 },
    );
    let batch_prompt = prompt_tokens.len() > 100
        && !has_flag(args, "--cpu-experts")
        && !has_flag(args, "--no-prefill-batch");
    let prompt_state = get_opt(args, "--prompt-state")?.map(PathBuf::from);
    if prompt_state.is_some() && (model.mtp.is_some() || use_dflash) {
        return Err("--prompt-state does not keep drafter state; disable MTP and DFlash".into());
    }
    let state_prompt: Vec<u32> = match prompt_state {
        Some(_) => prompt_tokens
            .iter()
            .map(|&t| u32::try_from(t).map_err(|_| "prompt token id overflows u32"))
            .collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    // 0 marks the token-by-token path.
    let state_chunk = if batch_prompt { prefill_chunk } else { 0 };
    let loaded_state = prompt_state.as_deref().filter(|p| p.exists());
    if let Some(path) = loaded_state {
        next_token = Some(model.load_prompt_state(path, &state_prompt, state_chunk, &stream)?);
        println!(
            "[prompt-state] loaded {} in {:.2}s; prefill skipped",
            path.display(),
            prompt_start.elapsed().as_secs_f64()
        );
    } else if batch_prompt {
        let n_chunks = prompt_tokens.len().div_ceil(prefill_chunk);
        let dflash_from = dflash
            .as_ref()
            .map_or(0, |d| d.first_needed_pos(prompt_tokens.len()));
        for (ci, part) in prompt_tokens.chunks(prefill_chunk).enumerate() {
            let last = ci + 1 == n_chunks;
            let part_u32: Vec<u32> = part
                .iter()
                .map(|&t| u32::try_from(t).map_err(|_| "prompt token id overflows u32"))
                .collect::<Result<_, _>>()?;
            let tail_request = prompt_hidden.wanted(
                ci * prefill_chunk,
                part.len(),
                prompt_tokens.len(),
            );
            let pos0 = model.state.pos;
            let (step, tail, taps) = if dflash.is_some() && pos0 + part_u32.len() > dflash_from {
                let (step, tail, taps) = model.forward_prompt_chunk_with_taps(
                    &part_u32,
                    false,
                    last,
                    timing,
                    tail_request,
                    &dflash_tap_layers,
                    &stream,
                )?;
                (step, tail, Some(taps))
            } else {
                let (step, tail) = model.forward_prompt_chunk_with_hidden_tail(
                    &part_u32,
                    false,
                    last,
                    timing,
                    tail_request,
                    &stream,
                )?;
                (step, tail, None)
            };
            if let (Some(df), Some(taps)) = (dflash.as_mut(), taps.as_ref()) {
                df.ingest_host(taps, part_u32.len(), pos0, &stream)?;
            }
            prompt_hidden.push(&tail);
            swik::gpu::vram_trace(&format!("prefill chunk {ci}"));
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
            let pos0 = model.state.pos;
            let step = if let Some(df) = dflash.as_mut() {
                let step = model.forward_token_with_taps(
                    token,
                    false,
                    last,
                    want_hidden,
                    timing,
                    &mut df.taps,
                    &dflash_tap_layers,
                    &stream,
                )?;
                df.model
                    .ingest_taps(&df.taps, 1, pos0, &mut df.state, &stream)?;
                step
            } else if want_hidden {
                model.forward_token_hidden(token, false, last, timing, &stream)?
            } else {
                model.forward_token(token, false, last, timing, &stream)?
            };
            if want_hidden {
                if let Some(h) = step.hidden.as_ref() {
                    prompt_hidden.push(h);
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
    let mut state_save_time = Duration::ZERO;
    if let (Some(path), None) = (prompt_state.as_deref(), loaded_state) {
        let start = Instant::now();
        let next = next_token.ok_or("prompt produced no next token")?;
        model.save_prompt_state(path, &state_prompt, state_chunk, next, &stream)?;
        state_save_time = start.elapsed();
        println!(
            "[prompt-state] saved {} in {:.2}s",
            path.display(),
            state_save_time.as_secs_f64()
        );
    }
    // The post-prompt refill finishes before the first token by default, which
    // gives the best decode rate.  --defer-prompt-refill lets ordinary GPU-only
    // decoding emit the first token at once and refill around decode.  MTP and
    // CPU-expert paths always keep the synchronous boundary.
    let deferred_prompt = defer_prompt_refill
        && mtp_width == 0
        && !use_dflash
        && model.moe.cpu_experts.is_none()
        && !mtp_prompt_hidden;
    if defer_prompt_refill && !deferred_prompt {
        eprintln!("[counts] --defer-prompt-refill ignored: it needs the GPU-only path without MTP");
    }
    let mut current = next_token.ok_or("prompt produced no next token")? as usize;
    model.moe.prefetch_start(&stream)?;
    model.moe.route_predict_start(
        prompt_tokens.last().copied().map(|token| token as u32),
        &stream,
    )?;
    let mut answer_tokens: Vec<usize> = Vec::new();
    let mut first_emit: Option<Instant> = None;
    let mut second_token_gap_s = 0.0f64;
    let mut stopped_on_eog = false;
    let mut stop_reason = "length";
    if deferred_prompt && n_gen > 0 && !eos.is_some_and(|e| current == e) {
        first_emit = Some(Instant::now());
        answer_tokens.push(current);
    }
    let prompt_secs = (prompt_start.elapsed() - state_save_time).as_secs_f64();
    swik::gpu::vram_trace("prefill done");
    // The cached buffers have prompt-chunk sizes that decode does not use;
    // give their VRAM back before decode sizes its miss scratch.
    let released = swik::gpu::device_cache_release();
    if released > 0 {
        swik::gpu::vram_trace(&format!("released {} MiB of cached prompt buffers", released >> 20));
    }
    if std::env::var_os("SWIK_VRAM_TRACE").is_some_and(|v| !v.is_empty() && v != "0") {
        match swik::gpu::trim_default_pool() {
            Ok(held) => swik::gpu::vram_trace(&format!("default pool held {} MiB, trimmed", held >> 20)),
            Err(e) => eprintln!("[vram] default pool trim failed: {e}"),
        }
    }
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
    if mtp_prompt_hidden {
        let mtp_prompt_start = Instant::now();
        let tokens: Vec<u32> = prompt_tokens
            .iter()
            .map(|&t| u32::try_from(t).map_err(|_| "prompt token id overflows u32"))
            .collect::<Result<_, _>>()?;
        let mtp_prompt_entries = prompt_hidden.prefill(&mut model, &tokens, &stream)?;
        let mtp_prompt_s = mtp_prompt_start.elapsed().as_secs_f64();
        if mtp_prompt_entries > 0 {
            println!(
                "[mtp] prefilled {} recent prompt pairs into the draft KV in {:.3}s",
                mtp_prompt_entries, mtp_prompt_s
            );
        }
    }
    model.moe.set_answer_phase(true);
    let last_hidden = last_hidden.or_else(|| prompt_hidden.last());
    if let Some(forced_path) = get_opt(args, "--teacher-force")? {
        let out = get_opt(args, "--tf-logits-out")?
            .ok_or("--teacher-force needs --tf-logits-out PATH")?;
        let batch = parse_usize(args, "--tf-batch", 1)?;
        if std::env::var("SWIK_DIAG_NO_MISS_COPY").is_ok_and(|v| !v.is_empty() && v != "0") {
            return Err("--teacher-force cannot run with the SWIK_DIAG_NO_MISS_COPY timing diagnostic".into());
        }
        let count = parse_usize(args, "--tf-count", 0)?;
        let reject = has_flag(args, "--tf-reject");
        teacher_force(&mut model, &forced_path, &out, batch, count, reject, &stream)?;
        return model.moe.prefetch_report();
    }
    let frees_before = swik::gpu::free_stats();
    let decode_stats_before = if hit_timeline || show_warehouse {
        Some(model.moe.warehouse_stats())
    } else {
        None
    };
    let decode_start = Instant::now();
    let mut decode_steps = 0usize;
    let mut decode_latency_samples: Vec<f64> = Vec::new();
    let mut gpu_profile_started = !gpu_profile;
    let mut host_profile_started = false;
    let mut spec = None;
    if use_dflash || (model.mtp.is_some() && mtp_width > 0) {
        let prompt: Vec<usize> = prompt_tokens.iter().map(|&t| t as usize).collect();
        let hidden = if use_dflash {
            last_hidden.unwrap_or_else(|| vec![0.0; model.cfg.n_embd])
        } else {
            last_hidden.ok_or("MTP drafting needs the final prompt hidden state")?
        };
        let mut session = SpecSession::new(spec_config, &prompt, hidden)?
            .with_files(FileCopies::default().prepare(&prompt, &tokenizer));
        while answer_tokens.len() < n_gen {
            if eos.is_some_and(|e| current == e) {
                stopped_on_eog = true;
                stop_reason = "eog";
                break;
            }
            let token =
                u32::try_from(current).map_err(|_| "answer token id overflows u32")?;
            let round = if let Some(df) = dflash.as_mut() {
                session.step_dflash_greedy(
                    &mut model,
                    df,
                    token,
                    n_gen - answer_tokens.len(),
                    &stream,
                )?
            } else {
                session.step(&mut model, token, n_gen - answer_tokens.len(), None, &stream)?
            };
            decode_steps += round.steps;
            if let (true, Some(t)) = (timing, round.timings.as_ref()) {
                decode_timings.add(t);
            }
            for (i, &tok) in round.tokens.iter().enumerate() {
                if i > 0 && eos.is_some_and(|e| tok as usize == e) {
                    stopped_on_eog = true;
                    stop_reason = "eog";
                    break;
                }
                answer_tokens.push(tok as usize);
            }
            match round.next {
                Some(next) if !stopped_on_eog => current = next as usize,
                _ => break,
            }
        }
        spec = Some(session);
    } else {
        let mut need_forward_first =
            deferred_prompt && first_emit.is_some() && !stopped_on_eog && answer_tokens.len() < n_gen;
        let mut last_progress = Instant::now();
        while !stopped_on_eog && answer_tokens.len() < n_gen {
            if !gpu_profile_started && decode_steps >= 8 {
                swik::nano_profile::enable();
                gpu_profile_started = true;
            }
            if !host_profile_started && decode_steps >= 8 {
                swik::nano_profile::host_profile_start();
                host_profile_started = true;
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
            let step_start = Instant::now();
            let step = model.forward_token(token, false, true, timing, &stream)?;
            if decode_latency {
                decode_latency_samples.push(step_start.elapsed().as_secs_f64());
            }
            if timing {
                decode_timings.add(&step.timings);
            }
            decode_steps += 1;
            if matches!(decode_steps, 1 | 64 | 1024 | 4000) {
                swik::gpu::vram_trace(&format!("decode step {decode_steps}"));
            }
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
    model.moe.route_predict_report()?;
    model.moe.prefetch_report()?;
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
            let (launch, rw, eh, mg, mi) = model.moe.verify_prof_stats();
            if mg > 0 || rw > 0.0 {
                println!(
                    "[decode-verify-prof] launch={launch:.3}s gpu_wait={:.3}s ensure_host={:.3}s miss_groups={} miss_items={} cpu_experts={}",
                    rw, eh, mg, mi, model.moe.verify_cpu_computed()
                );
            }
            let frees = swik::gpu::free_stats();
            println!(
                "[decode-vram] blocking frees={} ({:.3}s)",
                frees.0 - frees_before.0,
                frees.1 - frees_before.1
            );
        }
    }
    let mut mtp_report = serde_json::Value::Null;
    let mut dflash_report = serde_json::Value::Null;
    if let (Some(mtp), Some(session)) = (model.mtp.as_ref(), spec.as_ref()) {
        let s = &session.stats;
        let mode_report = |m: &SpecModeStats| {
            serde_json::json!({
                "rounds": m.rounds,
                "drafted": m.drafted,
                "accepted": m.accepted,
                "acceptance_rate": m.acceptance(),
                "emitted": m.emitted,
                "time_s": m.time_s,
                "positions": (0..AUTO_SPEC_WIDTH)
                    .filter(|&i| m.position_seen[i] > 0)
                    .map(|i| serde_json::json!({
                        "position": i,
                        "seen": m.position_seen[i],
                        "accepted": m.position_accepted[i],
                        "acceptance_rate": m.position_accepted[i] as f64
                            / m.position_seen[i].max(1) as f64,
                    }))
                    .collect::<Vec<_>>(),
            })
        };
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
        for (w, ws) in s.by_width.iter().enumerate().skip(1) {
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
        if let Some(line) = model.moe.warehouse.read_ahead_summary() {
            println!("{line}");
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
        for (name, mode) in [("greedy", &s.mtp_by_mode[0]), ("sampled", &s.mtp_by_mode[1])]
        {
            if mode.rounds > 0 {
                println!(
                    "[mtp] {name} rounds={} drafted={} accepted={} acceptance={:.4} confirmed_per_round={:.3} emitted={} round_time={:.3}s positions={}",
                    mode.rounds,
                    mode.drafted,
                    mode.accepted,
                    mode.acceptance(),
                    mode.emitted as f64 / mode.rounds as f64,
                    mode.emitted,
                    mode.time_s,
                    mode.position_summary()
                );
            }
        }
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
            "auto_baseline_tok_s": s.auto_baseline_tok_s,
            "auto_disabled_mtp_round": s.auto_disabled_mtp_round,
            "auto_disable_mtp_rate_tok_s": s.auto_disable_mtp_rate_tok_s,
            "auto_suffix_disabled": s.auto_suffix_disabled,
            "auto_suffix_disable_rate_tok_s": s.auto_suffix_disable_rate_tok_s,
            "auto_suffix_disable_baseline_tok_s": s.auto_suffix_disable_baseline_tok_s,
            "suffix_baseline_tok_s": s.suffix_baseline_tok_s,
            "greedy": mode_report(&s.mtp_by_mode[0]),
            "sampled": mode_report(&s.mtp_by_mode[1]),
            "widths": (1..s.by_width.len()).map(|w| {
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
    if let (Some(df), Some(session)) = (dflash.as_ref(), spec.as_ref()) {
        let s = &session.stats;
        let dflash_drafted = s.drafted.saturating_sub(s.suffix_drafted);
        let dflash_accepted = s.accepted.saturating_sub(s.suffix_accepted);
        let dflash_emitted = s.emitted.saturating_sub(s.suffix_emitted);
        let dflash_time_s = (s.round_time_s - s.suffix_time_s).max(0.0);
        let dflash_acceptance = if dflash_drafted > 0 {
            dflash_accepted as f64 / dflash_drafted as f64
        } else {
            0.0
        };
        let dflash_confirmed = if s.dflash_rounds > 0 {
            dflash_emitted as f64 / s.dflash_rounds as f64
        } else {
            0.0
        };
        let dflash_round_tok_s = if dflash_time_s > 0.0 {
            dflash_emitted as f64 / dflash_time_s
        } else {
            0.0
        };
        let mode = &s.dflash_by_mode[0];
        println!(
            "[dflash] rounds={} drafted={} accepted={} acceptance={:.4} confirmed_per_round={:.3} emitted={} round_time={:.3}s draft_time={:.3}s verify_time={:.3}s round_tok_s={:.3} suffix={}/{}",
            s.dflash_rounds,
            dflash_drafted,
            dflash_accepted,
            dflash_acceptance,
            dflash_confirmed,
            dflash_emitted,
            dflash_time_s,
            s.draft_time_s,
            s.verify_time_s,
            dflash_round_tok_s,
            s.suffix_accepted,
            s.suffix_drafted,
        );
        if mode.rounds > 0 {
            println!(
                "[dflash] greedy rounds={} drafted={} accepted={} acceptance={:.4} confirmed_per_round={:.3} emitted={} positions={}",
                mode.rounds,
                mode.drafted,
                mode.accepted,
                mode.acceptance(),
                mode.emitted as f64 / mode.rounds as f64,
                mode.emitted,
                mode.position_summary(),
            );
        }
        dflash_report = serde_json::json!({
            "width_requested": if dflash_auto { AUTO_SPEC_WIDTH } else { dflash_width },
            "auto": dflash_auto,
            "rounds": s.dflash_rounds,
            "drafted": dflash_drafted,
            "accepted": dflash_accepted,
            "acceptance_rate": dflash_acceptance,
            "confirmed_per_round": dflash_confirmed,
            "emitted": dflash_emitted,
            "round_time_s": dflash_time_s,
            "draft_time_s": s.draft_time_s,
            "verify_time_s": s.verify_time_s,
            "round_tok_s": dflash_round_tok_s,
            "suffix_rounds": s.suffix_rounds,
            "suffix_drafted": s.suffix_drafted,
            "suffix_accepted": s.suffix_accepted,
            "suffix_emitted": s.suffix_emitted,
            "suffix_time_s": s.suffix_time_s,
            "greedy": {
                "rounds": mode.rounds,
                "drafted": mode.drafted,
                "accepted": mode.accepted,
                "acceptance_rate": mode.acceptance(),
                "emitted": mode.emitted,
                "time_s": mode.time_s,
                "positions": (0..AUTO_SPEC_WIDTH)
                    .filter(|&i| mode.position_seen[i] > 0)
                    .map(|i| serde_json::json!({
                        "position": i,
                        "seen": mode.position_seen[i],
                        "accepted": mode.position_accepted[i],
                        "acceptance_rate": mode.position_accepted[i] as f64
                            / mode.position_seen[i].max(1) as f64,
                    }))
                    .collect::<Vec<_>>(),
            },
            "widths": (1..s.by_width.len()).map(|w| {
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
            "model": {
                "path": dflash_model_path,
                "layers": df.model.cfg.n_layer,
                "conv_kernel": df.model.cfg.conv_kernel,
                "conv_group": df.model.cfg.conv_group,
                "sliding_window": df.model.cfg.swa_window,
                "rope_pattern": df.model.cfg.rope_pattern,
                "window_pattern": df.model.cfg.window_pattern,
                "selector_top_k": df.model.cfg.selector_top_k,
                "selector_rank": df.model.cfg.selector_rank,
                "target_layers": df.model.cfg.target_layers,
                "mask_id": df.model.cfg.mask_id,
            },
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
    print_spec_stats(&model);
    swik::mtp_profile::print_summary();
    swik::nano_sparse::idx_reuse_report();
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
    if decode_latency && !decode_latency_samples.is_empty() {
        let mut sorted = decode_latency_samples.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| {
            sorted[(((sorted.len() - 1) as f64) * p).round() as usize] * 1000.0
        };
        let at = |step: usize| {
            decode_latency_samples
                .get(step.saturating_sub(1))
                .map_or_else(|| "-".to_string(), |v| format!("{:.3}", v * 1000.0))
        };
        println!(
            "[latency] steps={} p50={:.3}ms p95={:.3}ms p99={:.3}ms max={:.3}ms step128={}ms step129={}ms step384={}ms step385={}ms",
            decode_latency_samples.len(),
            pct(0.50),
            pct(0.95),
            pct(0.99),
            sorted.last().copied().unwrap_or(0.0) * 1000.0,
            at(128),
            at(129),
            at(384),
            at(385),
        );
        let mut ranked: Vec<(usize, f64)> = decode_latency_samples
            .iter()
            .enumerate()
            .map(|(i, &v)| (i + 1, v * 1000.0))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let slowest = ranked
            .iter()
            .take(5)
            .map(|(step, ms)| format!("step{step}={ms:.3}ms"))
            .collect::<Vec<_>>()
            .join(" ");
        println!("[latency-slow] {slowest}");
    }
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
            "dflash": dflash_report,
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

/// Teacher forcing after the prompt: feed the `answer_tokens` of a saved
/// tokens.json and write one SWIKLOG1 row per token (row i is the logits after
/// token i).  `batch` 1 uses single-token decode; a larger batch uses verify
/// batches that are committed whole, the path MTP rounds take.  With
/// `reject`, each verify batch is the true token followed by `batch - 1` wrong
/// drafts; only its first row is written and only the true token is committed,
/// as in a round whose draft was rejected.
#[allow(clippy::too_many_arguments)]
fn teacher_force(
    model: &mut NanoFullModel,
    tokens_path: &str,
    out: &str,
    batch: usize,
    count: usize,
    reject: bool,
    stream: &GpuStream,
) -> Result<(), String> {
    use std::io::{BufWriter, Write};
    let text = fs::read_to_string(tokens_path)
        .map_err(|e| format!("failed to read {tokens_path}: {e}"))?;
    let json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{tokens_path}: {e}"))?;
    let mut ids: Vec<u32> = json
        .get("answer_tokens")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{tokens_path}: missing answer_tokens"))?
        .iter()
        .map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or("invalid token id"))
        .collect::<Result<_, _>>()?;
    if count > 0 {
        ids.truncate(count);
    }
    if ids.is_empty() || batch == 0 {
        return Err("--teacher-force needs tokens and --tf-batch >= 1".into());
    }
    let n_vocab = model.cfg.n_vocab;
    let mut f = BufWriter::with_capacity(
        8 << 20,
        fs::File::create(out).map_err(|e| format!("failed to create {out}: {e}"))?,
    );
    let io = |e: std::io::Error| format!("{out}: {e}");
    f.write_all(b"SWIKLOG1").map_err(io)?;
    for v in [1u32, ids.len() as u32, n_vocab as u32] {
        f.write_all(&v.to_le_bytes()).map_err(io)?;
    }
    for &t in &ids {
        f.write_all(&(t as i32).to_le_bytes()).map_err(io)?;
    }
    let mut write_row = |row: &[f32]| -> Result<(), String> {
        if row.len() != n_vocab {
            return Err(format!("logits row has {} values, expected {n_vocab}", row.len()));
        }
        // SAFETY: f32 has no padding; the file is little-endian like the host.
        let bytes = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * 4) };
        f.write_all(bytes).map_err(io)
    };
    let started = Instant::now();
    let mut at = 0usize;
    while at < ids.len() {
        if reject && batch > 1 {
            // Wrong drafts: the true next token plus 1, 2, ... (mod vocab).
            let truth = ids.get(at + 1).copied().unwrap_or(ids[at]) as usize;
            let mut batch_ids = vec![ids[at]];
            batch_ids.extend((1..batch).map(|k| ((truth + k) % n_vocab) as u32));
            let mut plan = model.forward_verify(&batch_ids, stream)?;
            write_row(&plan.logits[..n_vocab])?;
            model.commit_verify(&mut plan, 1, stream)?;
            at += 1;
            continue;
        }
        let n = batch.min(ids.len() - at);
        if n == 1 && batch == 1 {
            let step = model.forward_token(ids[at], true, true, false, stream)?;
            write_row(&step.logits.ok_or("teacher forcing produced no logits")?)?;
        } else {
            let mut plan = model.forward_verify(&ids[at..at + n], stream)?;
            for row in plan.logits.chunks(n_vocab) {
                write_row(row)?;
            }
            model.commit_verify(&mut plan, n, stream)?;
        }
        at += n;
    }
    drop(write_row);
    f.flush().map_err(io)?;
    let secs = started.elapsed().as_secs_f64();
    print_spec_stats(model);
    swik::nano_sparse::idx_reuse_report();
    println!("[teacher-force] cpu_experts={}", model.moe.verify_cpu_computed());
    println!(
        "[teacher-force] rows={} batch={batch} reject={reject} time={secs:.3}s ({:.1} tok/s) out={out}",
        ids.len(),
        ids.len() as f64 / secs.max(1e-9)
    );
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
    let cpu = open_model(args, &model_path)?;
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
    if prompt_tokens_opt.unwrap_or(0) == 0 {
        model.moe.set_answer_phase(true);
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
            model.moe.set_answer_phase(true);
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
    let cpu = open_model(args, &model_path)?;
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
    swik::nano_profile::print_host_summary();
    result
}
