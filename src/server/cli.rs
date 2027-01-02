//! Command-line entrypoint for `swik serve`.
//!
//! Launches the OpenAI-compatible HTTP/SSE server backed either by a real
//! Mistral 5 Nano GGUF (`--model <path.gguf>`, requires the `hip` feature) or
//! by the CPU-only fake backend (`--fake`) for GPU-free smoke testing.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use crate::nano::KvFormat;
use crate::sampling::SamplingParams;
use crate::server::engine::ServerEngine;
use crate::server::fake::FakeChatBackend;
use crate::server::http::HttpServer;
use crate::server::template::ReasoningEffort;

#[derive(Clone, Debug)]
pub struct ServeArgs {
    pub model: Option<PathBuf>,
    pub fake: bool,
    pub host: String,
    pub port: u16,
    pub served_model_name: Option<String>,
    pub ctx_size: usize,
    /// `--kv fp8|f16` (Nano).
    pub kv_format: KvFormat,
    pub kv_format_set: bool,
    /// `--ctx` was given (Glimmer otherwise sizes the context from free VRAM).
    pub ctx_set: bool,
    pub reasoning_effort: ReasoningEffort,
    pub reasoning_set: bool,
    pub temperature_set: bool,
    pub draft: Option<PathBuf>,
    pub draft_k: usize,
    pub use_suffix: bool,
    pub no_tree: bool,
    /// `--kv q8` (Glimmer); the global layers use Q4 otherwise.
    pub kv_q8: Option<bool>,
    pub sampling: SamplingParams,
    pub device: i32,
    pub expert_slots: usize,
    pub prefill_chunk: usize,
    pub prefill_chunk_set: bool,
    pub no_prefill_batch: bool,
    pub cpu_experts: bool,
    pub cpu_threads: Option<usize>,
    pub cpu_kernel: Option<String>,
    pub pcie_share: Option<f64>,
    pub pcie_initial: Option<f64>,
    pub ram_experts_gib: Option<f64>,
    pub pinned_ram: Option<bool>,
    pub direct_io: bool,
    pub cpu_copies: bool,
    pub preload_ram: bool,
    pub replace: String,
    pub freeze_placement: bool,
    pub slot_rebalance: bool,
    pub counts_file: Option<PathBuf>,
    pub default_counts: Option<PathBuf>,
    pub warm_start: bool,
    pub mtp_model: Option<PathBuf>,
    /// Draft width 1..=3, 0 for no drafting, or `None` to choose per round.
    pub mtp_draft: Option<usize>,
    pub mtp_experts: usize,
    pub mtp_counts: Option<PathBuf>,
    pub mtp_expert_ids: Option<Vec<u32>>,
    pub mtp_kv: usize,
    pub mtp_prefill: usize,
    pub mtp_own_head: bool,
    pub mtp_cpu_share: bool,
    pub mtp_suffix: bool,
    pub dflash_model: Option<PathBuf>,
    /// DFlash draft width 1..=15, 0 for no drafting, or `None` to choose per round.
    pub dflash_draft: Option<usize>,
    pub prompt_cache: bool,
    pub prompt_cache_checkpoints: usize,
    pub prompt_cache_interval: usize,
    pub prompt_cache_ram_gib: f64,
    /// Directory for states spilled out of RAM; off when `None`.
    pub prompt_state_dir: Option<PathBuf>,
    pub prompt_state_disk_gib: f64,
}

impl Default for ServeArgs {
    fn default() -> Self {
        Self {
            model: None,
            fake: false,
            host: "127.0.0.1".into(),
            port: 8080,
            served_model_name: None,
            ctx_size: 32768,
            kv_format: KvFormat::default(),
            kv_format_set: false,
            ctx_set: false,
            reasoning_effort: ReasoningEffort::High,
            reasoning_set: false,
            temperature_set: false,
            draft: None,
            draft_k: 15,
            use_suffix: false,
            no_tree: false,
            sampling: SamplingParams::nano_default(),
            device: 0,
            expert_slots: 14_336,
            prefill_chunk: 8192,
            prefill_chunk_set: false,
            kv_q8: None,
            no_prefill_batch: false,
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
            replace: "score".into(),
            freeze_placement: false,
            slot_rebalance: false,
            counts_file: None,
            default_counts: None,
            warm_start: true,
            mtp_model: None,
            mtp_draft: None,
            mtp_experts: 512,
            mtp_counts: None,
            mtp_expert_ids: None,
            mtp_kv: 4096,
            mtp_prefill: 2048,
            mtp_own_head: false,
            mtp_cpu_share: false,
            mtp_suffix: true,
            dflash_model: None,
            dflash_draft: None,
            prompt_cache: true,
            prompt_cache_checkpoints: 4,
            prompt_cache_interval: 16384,
            prompt_cache_ram_gib: 2.0,
            prompt_state_dir: None,
            prompt_state_disk_gib: 8.0,
        }
    }
}

pub fn usage() -> String {
    "swik serve: OpenAI-compatible HTTP/SSE server for Muse Glimmer 1.5 and Mistral 5 Nano\n\
     \n\
     Usage:\n\
       swik serve --model <path.gguf> [options]\n\
       swik serve --fake [options]             (CPU-only fake backend for testing)\n\
     \n\
     Server options:\n\
       --host <addr>               Bind address (default: 127.0.0.1)\n\
       --port <port>               TCP port (default: 8080)\n\
       --served-model-name <name>  Model ID advertised by /v1/models\n\
       -c, --ctx <N>               Maximum context tokens (default: 32768)\n\
       --reasoning-effort <lvl>    Default reasoning effort: low, high, max (default: high)\n\
       --temperature <f>           Default sampling temperature (default: 1.0)\n\
       --top-p <f>                 Default top-p (default: 1.0)\n\
       --top-k <N>                 Default top-k (default: 0)\n\
       --min-p <f>                 Default min-p (default: 0.005)\n\
     \n\
     Glimmer options (defaults: temperature 0, reasoning xhigh, ctx from free VRAM):\n\
       --draft <path.gguf>         DFlash-2 draft GGUF (used on greedy requests)\n\
       --draft-k <N>               Draft tokens per round (default: 15)\n\
       --suffix                    CPU n-gram suffix drafter\n\
       --no-tree                   Linear drafts only\n\
       --kv <q4|q8>                KV format of the global layers (default q4)\n\
       --prefill-chunk <N>         Default 512 (256 with --kv q8); smaller leaves more room for context\n\
     \n\
     Nano engine options:\n\
       --device <id>               HIP GPU device index (default: 0)\n\
       --kv <fp8|f16>              KV cache number format (default: fp8)\n\
       --expert-slots <N>          Requested VRAM expert slots (default: auto-capped to free VRAM)\n\
       --prefill-chunk <N>         Batched prefill chunk size (default: 8192)\n\
       --no-prefill-batch          Force token-by-token prefill\n\
       --cpu-experts               Enable CPU/GPU expert overlap\n\
       --cpu-threads <N>           CPU worker thread count\n\
       --cpu-kernel <name>         CPU expert kernel (avx2, avx512, scalar)\n\
       --pcie-share <pct>          Fixed PCIe miss share (0..100)\n\
       --pcie-initial <pct>        Initial adaptive PCIe share (0..100)\n\
       --ram-experts-gib <GiB>     RAM expert budget\n\
       --pinned-ram / --no-pinned-ram\n\
       --direct-io / --no-direct-io\n\
       --no-cpu-copies / --preload-ram\n\
       --replace <score|lru>       VRAM replacement policy (default: score)\n\
       --freeze-placement          Freeze VRAM placement (requires --cpu-experts)\n\
       --slot-rebalance            Move expert slots between same-stride layers from answer use; off by default\n\
       --counts-file <path>        Persist expert usage counts\n\
       --default-counts <path>     Warm-start counts fallback\n\
       --no-warm-start             Ignore persisted counts on startup\n\
       --mtp-model <path.gguf>     MTP draft GGUF; enables speculative decoding\n\
       --mtp-auto                  Choose the draft width per round and turn MTP off when it is\n\
                                   slower than ordinary decoding (default)\n\
       --mtp-draft <0..3|auto>     Fixed draft width; 0 disables drafting (default: auto)\n\
       --mtp-experts <N>           Resident MTP experts; steps down to 256/128 when VRAM is short\n\
                                   (default: 512, all of them)\n\
       --mtp-counts <path>         MTP calibration counts JSON for a reduced expert set\n\
       --mtp-expert-ids <a,b,...>  Explicit resident MTP expert IDs\n\
       --mtp-kv <N>                Rolling MTP KV window (default: 4096)\n\
       --mtp-prefill <N>           Prompt pairs prefilled into MTP KV (default: 2048)\n\
       --mtp-own-head              Use MTP file's own embedding/output head\n\
       --mtp-cpu-share             Compute some missed experts on the CPU; answers can change\n\
       --no-mtp-suffix             Disable CPU suffix drafter shortcut\n\
       --dflash-model <path.gguf>  Nano DFlash-2 draft GGUF; greedy speculative decoding\n\
       --dflash-auto               Choose the single-line draft width per round (default)\n\
       --dflash-draft <0..15|auto> Fixed DFlash width; 0 disables drafting\n\
       When both draft models are given, the measured faster one (MTP) is used by default;\n\
       pass only --dflash-model to run DFlash.\n\
     \n\
     Prompt cache options:\n\
       --prompt-cache / --no-prompt-cache\n\
                                   Keep prompt state between requests (default: on).\n\
                                   MTP/DFlash drafting disables it because drafter state is not cached.\n\
       --prompt-cache-checkpoints <N>  GDP checkpoints kept per conversation (default: 4)\n\
       --prompt-cache-interval <N>     Tokens between GDP checkpoints (default: 16384)\n\
       --prompt-cache-ram-gib <GiB>    RAM budget for saved conversations (default: 2)\n\
       --prompt-state-dir <dir>        Save RAM-evicted conversations here; off by default\n\
       --prompt-state-disk-gib <GiB>   Size limit of the state directory (default: 8)"
        .into()
}

pub fn parse_serve_args(args: &[String]) -> Result<ServeArgs, String> {
    let mut cfg = ServeArgs::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match arg {
            "-h" | "--help" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            "-m" | "--model" => cfg.model = Some(PathBuf::from(next(&mut i, arg)?)),
            "--fake" => cfg.fake = true,
            "--host" => cfg.host = next(&mut i, arg)?,
            "--port" => {
                let raw = next(&mut i, arg)?;
                cfg.port = raw
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --port: {raw}"))?;
            }
            "--served-model-name" => cfg.served_model_name = Some(next(&mut i, arg)?),
            "-c" | "--ctx" | "--ctx-size" => {
                let raw = next(&mut i, arg)?;
                cfg.ctx_size = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid {arg}: {raw}"))?;
                cfg.ctx_set = true;
            }
            "--draft" => cfg.draft = Some(PathBuf::from(next(&mut i, arg)?)),
            "--draft-k" => {
                let raw = next(&mut i, arg)?;
                cfg.draft_k = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --draft-k: {raw}"))?;
            }
            "--suffix" => cfg.use_suffix = true,
            "--no-tree" => cfg.no_tree = true,
            "--reasoning-effort" => {
                let raw = next(&mut i, arg)?;
                cfg.reasoning_effort = ReasoningEffort::parse(&raw)?;
                cfg.reasoning_set = true;
            }
            "--temperature" => {
                let raw = next(&mut i, arg)?;
                cfg.sampling.temperature = raw
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --temperature: {raw}"))?;
                cfg.temperature_set = true;
            }
            "--top-p" => {
                let raw = next(&mut i, arg)?;
                cfg.sampling.top_p = raw
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --top-p: {raw}"))?;
            }
            "--top-k" => {
                let raw = next(&mut i, arg)?;
                cfg.sampling.top_k = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --top-k: {raw}"))?;
            }
            "--min-p" => {
                let raw = next(&mut i, arg)?;
                cfg.sampling.min_p = raw
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --min-p: {raw}"))?;
            }
            "--device" => {
                let raw = next(&mut i, arg)?;
                cfg.device = raw
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --device: {raw}"))?;
            }
            "--expert-slots" => {
                let raw = next(&mut i, arg)?;
                cfg.expert_slots = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --expert-slots: {raw}"))?;
            }
            "--prefill-chunk" => {
                let raw = next(&mut i, arg)?;
                cfg.prefill_chunk = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --prefill-chunk: {raw}"))?;
                cfg.prefill_chunk_set = true;
            }
            // Glimmer and Nano store different formats; `check_kv` knows the model.
            "--kv" => match next(&mut i, arg)?.as_str() {
                "q4" => cfg.kv_q8 = Some(false),
                "q8" => cfg.kv_q8 = Some(true),
                raw => {
                    cfg.kv_format = KvFormat::parse(raw)?;
                    cfg.kv_format_set = true;
                }
            },
            "--no-prefill-batch" => cfg.no_prefill_batch = true,
            "--cpu-experts" => cfg.cpu_experts = true,
            "--cpu-threads" => {
                let raw = next(&mut i, arg)?;
                cfg.cpu_threads = Some(
                    raw.parse::<usize>()
                        .map_err(|_| format!("invalid --cpu-threads: {raw}"))?,
                );
            }
            "--cpu-kernel" => cfg.cpu_kernel = Some(next(&mut i, arg)?),
            "--pcie-share" => {
                let raw = next(&mut i, arg)?;
                cfg.pcie_share = Some(
                    raw.parse::<f64>()
                        .map_err(|_| format!("invalid --pcie-share: {raw}"))?,
                );
            }
            "--pcie-initial" => {
                let raw = next(&mut i, arg)?;
                cfg.pcie_initial = Some(
                    raw.parse::<f64>()
                        .map_err(|_| format!("invalid --pcie-initial: {raw}"))?,
                );
            }
            "--ram-experts-gib" | "--ram-experts" => {
                let raw = next(&mut i, arg)?;
                cfg.ram_experts_gib = Some(
                    raw.parse::<f64>()
                        .map_err(|_| format!("invalid {arg}: {raw}"))?,
                );
            }
            "--pinned-ram" => cfg.pinned_ram = Some(true),
            "--no-pinned-ram" => cfg.pinned_ram = Some(false),
            "--direct-io" => cfg.direct_io = true,
            "--no-direct-io" => cfg.direct_io = false,
            "--no-cpu-copies" => cfg.cpu_copies = false,
            "--preload-ram" => cfg.preload_ram = true,
            "--replace" => cfg.replace = next(&mut i, arg)?,
            "--freeze-placement" => cfg.freeze_placement = true,
            "--slot-rebalance" => cfg.slot_rebalance = true,
            "--counts-file" => cfg.counts_file = Some(PathBuf::from(next(&mut i, arg)?)),
            "--default-counts" => cfg.default_counts = Some(PathBuf::from(next(&mut i, arg)?)),
            "--no-warm-start" => cfg.warm_start = false,
            "--mtp-model" => cfg.mtp_model = Some(PathBuf::from(next(&mut i, arg)?)),
            "--mtp-auto" => cfg.mtp_draft = None,
            "--mtp-draft" => {
                let raw = next(&mut i, arg)?;
                cfg.mtp_draft = match raw.as_str() {
                    "auto" => None,
                    _ => Some(
                        raw.parse::<usize>()
                            .ok()
                            .filter(|&n| n <= 3)
                            .ok_or_else(|| {
                                format!("invalid --mtp-draft: {raw} (use 0..3 or auto)")
                            })?,
                    ),
                };
            }
            "--mtp-experts" => {
                let raw = next(&mut i, arg)?;
                cfg.mtp_experts = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --mtp-experts: {raw}"))?;
            }
            "--mtp-counts" => cfg.mtp_counts = Some(PathBuf::from(next(&mut i, arg)?)),
            "--mtp-expert-ids" => {
                let raw = next(&mut i, arg)?;
                let ids: Vec<u32> = raw
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| {
                        s.trim()
                            .parse::<u32>()
                            .map_err(|_| format!("invalid MTP expert id `{s}`"))
                    })
                    .collect::<Result<_, _>>()?;
                cfg.mtp_expert_ids = Some(ids);
            }
            "--mtp-kv" => {
                let raw = next(&mut i, arg)?;
                cfg.mtp_kv = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --mtp-kv: {raw}"))?;
            }
            "--mtp-prefill" => {
                let raw = next(&mut i, arg)?;
                cfg.mtp_prefill = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --mtp-prefill: {raw}"))?;
            }
            "--mtp-own-head" => cfg.mtp_own_head = true,
            "--mtp-cpu-share" => cfg.mtp_cpu_share = true,
            "--no-mtp-suffix" => cfg.mtp_suffix = false,
            "--dflash-model" => cfg.dflash_model = Some(PathBuf::from(next(&mut i, arg)?)),
            "--dflash-auto" => cfg.dflash_draft = None,
            "--dflash-draft" => {
                let raw = next(&mut i, arg)?;
                cfg.dflash_draft = match raw.as_str() {
                    "auto" => None,
                    _ => Some(
                        raw.parse::<usize>()
                            .ok()
                            .filter(|&n| n <= 15)
                            .ok_or_else(|| {
                                format!("invalid --dflash-draft: {raw} (use 0..15 or auto)")
                            })?,
                    ),
                };
            }
            "--prompt-cache" => cfg.prompt_cache = true,
            "--no-prompt-cache" => cfg.prompt_cache = false,
            "--prompt-cache-checkpoints" => {
                let raw = next(&mut i, arg)?;
                cfg.prompt_cache_checkpoints = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --prompt-cache-checkpoints: {raw}"))?;
            }
            "--prompt-cache-interval" => {
                let raw = next(&mut i, arg)?;
                cfg.prompt_cache_interval = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --prompt-cache-interval: {raw}"))?;
            }
            "--prompt-cache-ram-gib" => {
                let raw = next(&mut i, arg)?;
                cfg.prompt_cache_ram_gib = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --prompt-cache-ram-gib: {raw}"))?;
            }
            "--prompt-state-dir" => {
                cfg.prompt_state_dir = Some(PathBuf::from(next(&mut i, arg)?));
            }
            "--prompt-state-disk-gib" => {
                let raw = next(&mut i, arg)?;
                cfg.prompt_state_disk_gib = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --prompt-state-disk-gib: {raw}"))?;
            }
            other => return Err(format!("unknown argument for `swik serve`: {other}")),
        }
        i += 1;
    }

    cfg.sampling.validate()?;
    if cfg.prompt_cache_checkpoints == 0 {
        return Err("--prompt-cache-checkpoints must be >= 1".into());
    }
    if cfg.prompt_cache_interval == 0 {
        return Err("--prompt-cache-interval must be >= 1".into());
    }
    if !cfg.prompt_cache_ram_gib.is_finite() || cfg.prompt_cache_ram_gib < 0.0 {
        return Err(format!(
            "invalid --prompt-cache-ram-gib: {}",
            cfg.prompt_cache_ram_gib
        ));
    }
    if !cfg.prompt_state_disk_gib.is_finite() || cfg.prompt_state_disk_gib < 0.0 {
        return Err(format!(
            "invalid --prompt-state-disk-gib: {}",
            cfg.prompt_state_disk_gib
        ));
    }
    if !cfg.fake && cfg.model.is_none() {
        return Err("provide `--model <path.gguf>` or `--fake`".into());
    }
    if cfg.fake && cfg.model.is_some() {
        return Err("give either `--model` or `--fake`, not both".into());
    }
    if cfg.fake {
        check_kv(&cfg, false)?;
    }
    Ok(cfg)
}

fn check_kv(cfg: &ServeArgs, glimmer: bool) -> Result<(), String> {
    if glimmer && cfg.kv_format_set {
        return Err("--kv fp8 and f16 are for Nano; Glimmer takes q4 or q8".into());
    }
    if !glimmer && cfg.kv_q8.is_some() {
        return Err("--kv q4 and q8 are for Glimmer; Nano takes fp8 or f16".into());
    }
    Ok(())
}

fn is_glimmer(path: &std::path::Path) -> Result<bool, String> {
    let gguf = crate::gguf::GgufFile::open(path)?;
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    Ok(crate::engine::Architecture::from_name(arch).is_ok())
}

#[cfg(feature = "hip")]
fn spawn_glimmer(cfg: &ServeArgs) -> Result<ServerEngine, String> {
    use crate::glimmer_gpu::KvFormat;
    use crate::server::glimmer_backend::{GlimmerBackendConfig, GlimmerChatBackend};

    if cfg.mtp_model.is_some() {
        return Err("--mtp-model is a Nano option; Glimmer uses --draft".into());
    }
    check_kv(cfg, true)?;
    // Drafting only works on greedy requests, so greedy is the default.
    let mut sampling = cfg.sampling;
    if !cfg.temperature_set {
        sampling.temperature = 0.0;
    }
    let glimmer = GlimmerBackendConfig {
        model_path: cfg.model.clone().expect("validated above"),
        served_model_name: cfg.served_model_name.clone(),
        device: cfg.device,
        ctx_size: cfg.ctx_set.then_some(cfg.ctx_size),
        // The prefill buffers grow with the chunk and take VRAM from the context.
        // Q8 needs the smaller chunk to reach 262,144 tokens on 16 GB.
        prefill_chunk: match (cfg.prefill_chunk_set, cfg.kv_q8) {
            (true, _) => cfg.prefill_chunk,
            (false, Some(true)) => 256,
            (false, _) => 512,
        },
        kv: if cfg.kv_q8 == Some(true) { KvFormat::Q8 } else { KvFormat::Q4 },
        draft: cfg.draft.clone(),
        draft_k: cfg.draft_k,
        use_suffix: cfg.use_suffix,
        no_tree: cfg.no_tree,
        default_sampling: sampling,
        default_reasoning_effort: if cfg.reasoning_set {
            cfg.reasoning_effort
        } else {
            ReasoningEffort::XHigh
        },
    };
    ServerEngine::spawn_with(move || {
        let backend = GlimmerChatBackend::load(&glimmer)?;
        Ok(Box::new(backend))
    })
}

#[cfg(not(feature = "hip"))]
fn spawn_glimmer(_cfg: &ServeArgs) -> Result<ServerEngine, String> {
    Err("serving Glimmer requires GPU support (the default `hip` feature)".into())
}

/// Entry point invoked by `swik serve ...`.
pub fn run(args: &[String]) -> i32 {
    match run_inner(args) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn run_inner(args: &[String]) -> Result<(), String> {
    let cfg = parse_serve_args(args)?;

    let engine = if cfg.fake {
        let model_id = cfg
            .served_model_name
            .clone()
            .unwrap_or_else(|| "NemoChonk-Nano-95B-Fake".into());
        let backend = FakeChatBackend::demo(model_id, cfg.ctx_size)
            .with_reasoning_effort(cfg.reasoning_effort);
        ServerEngine::spawn(Box::new(backend))
    } else if is_glimmer(cfg.model.as_deref().expect("validated above"))? {
        spawn_glimmer(&cfg)?
    } else {
        if cfg.draft.is_some() || cfg.use_suffix {
            return Err("--draft and --suffix are Glimmer options; Nano uses --mtp-model".into());
        }
        check_kv(&cfg, false)?;
        #[cfg(feature = "hip")]
        {
            use crate::nano_spec::{
                SpecConfig, AUTO_SPEC_WIDTH, MAX_SPEC_WIDTH, PREFER_DFLASH_WHEN_BOTH,
            };
            use crate::server::nano_backend::{NanoBackendConfig, NanoChatBackend};
            use crate::server::nano_prompt_cache::{gib_bytes, PromptCacheConfig};
            use crate::warehouse::ReplacePolicy;

            let replace = ReplacePolicy::parse(&cfg.replace)
                .ok_or_else(|| format!("unknown --replace {:?} (use score or lru)", cfg.replace))?;
            let mtp_requested = cfg.mtp_model.is_some() && cfg.mtp_draft != Some(0);
            let dflash_requested =
                cfg.dflash_model.is_some() && cfg.dflash_draft != Some(0);
            let use_dflash =
                dflash_requested && (!mtp_requested || PREFER_DFLASH_WHEN_BOTH);
            if dflash_requested && mtp_requested && !use_dflash {
                eprintln!(
                    "[swik serve] both drafters were given; using the measured faster MTP default (pass only --dflash-model to run DFlash)"
                );
            }
            let spec = if use_dflash {
                SpecConfig {
                    auto: cfg.dflash_draft.is_none(),
                    width: cfg
                        .dflash_draft
                        .filter(|&n| n > 0)
                        .unwrap_or(AUTO_SPEC_WIDTH),
                    suffix: cfg.mtp_suffix,
                    dflash: true,
                    ..Default::default()
                }
            } else {
                SpecConfig {
                    auto: cfg.mtp_draft.is_none(),
                    width: cfg.mtp_draft.filter(|&n| n > 0).unwrap_or(MAX_SPEC_WIDTH),
                    suffix: cfg.mtp_suffix,
                    ..Default::default()
                }
            };
            let prompt_cache = PromptCacheConfig {
                enabled: cfg.prompt_cache,
                checkpoint_interval: cfg.prompt_cache_interval,
                max_checkpoints: cfg.prompt_cache_checkpoints,
                ram_limit_bytes: gib_bytes(cfg.prompt_cache_ram_gib)?,
                disk_dir: cfg.prompt_state_dir.clone(),
                disk_limit_bytes: gib_bytes(cfg.prompt_state_disk_gib)?,
            };
            let nano_cfg = NanoBackendConfig {
                model_path: cfg.model.clone().expect("validated above"),
                served_model_name: cfg.served_model_name.clone(),
                device: cfg.device,
                ctx_size: cfg.ctx_size,
                kv_format: cfg.kv_format,
                expert_slots: cfg.expert_slots,
                prefill_chunk: cfg.prefill_chunk,
                no_prefill_batch: cfg.no_prefill_batch,
                cpu_experts: cfg.cpu_experts,
                cpu_threads: cfg.cpu_threads,
                cpu_kernel: cfg.cpu_kernel.clone(),
                pcie_share: cfg.pcie_share,
                pcie_initial: cfg.pcie_initial,
                ram_experts_gib: cfg.ram_experts_gib,
                pinned_ram: cfg.pinned_ram,
                direct_io: cfg.direct_io,
                cpu_copies: cfg.cpu_copies,
                preload_ram: cfg.preload_ram,
                replace,
                freeze_placement: cfg.freeze_placement,
                slot_rebalance: cfg.slot_rebalance,
                counts_file: cfg.counts_file.clone(),
                default_counts: cfg.default_counts.clone(),
                warm_start: cfg.warm_start,
                mtp_model: if use_dflash {
                    None
                } else {
                    cfg.mtp_model.clone()
                },
                mtp_enabled: !use_dflash && cfg.mtp_draft != Some(0),
                dflash_model: if use_dflash {
                    cfg.dflash_model.clone()
                } else {
                    None
                },
                spec,
                mtp_experts: cfg.mtp_experts,
                mtp_counts: cfg.mtp_counts.clone(),
                mtp_expert_ids: cfg.mtp_expert_ids.clone(),
                mtp_kv: cfg.mtp_kv,
                mtp_prefill: cfg.mtp_prefill,
                mtp_own_head: cfg.mtp_own_head,
                mtp_cpu_share: cfg.mtp_cpu_share,
                default_sampling: cfg.sampling,
                default_reasoning_effort: cfg.reasoning_effort,
                prompt_cache,
            };
            ServerEngine::spawn_with(move || {
                let backend = NanoChatBackend::load(&nano_cfg)?;
                Ok(Box::new(backend))
            })?
        }
        #[cfg(not(feature = "hip"))]
        {
            return Err(
                "`swik serve --model` requires GPU support (build with default `hip` feature), or pass `--fake` for CPU-only testing".into(),
            );
        }
    };

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let server = HttpServer::bind(&bind_addr, engine.handle())?;
    let info = engine.handle().model_info();
    eprintln!(
        "[swik serve] listening on http://{} (model={}, ctx={}, default temp={} min_p={} top_p={} top_k={})",
        server.local_addr(),
        info.id,
        info.context_length,
        info.default_sampling.temperature,
        info.default_sampling.min_p,
        info.default_sampling.top_p,
        info.default_sampling.top_k
    );
    let stop = Arc::new(AtomicBool::new(false));
    server.run_until(&stop);
    engine.shutdown();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fake_and_sampling_cli_args() {
        let args: Vec<String> = [
            "--fake",
            "--host",
            "0.0.0.0",
            "--port",
            "9090",
            "--ctx",
            "16384",
            "--reasoning-effort",
            "low",
            "--temperature",
            "0.6",
            "--min-p",
            "0.01",
            "--top-p",
            "0.95",
            "--top-k",
            "40",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let parsed = parse_serve_args(&args).unwrap();
        assert!(parsed.fake);
        assert_eq!(parsed.host, "0.0.0.0");
        assert_eq!(parsed.port, 9090);
        assert_eq!(parsed.ctx_size, 16384);
        assert_eq!(parsed.reasoning_effort, ReasoningEffort::Low);
        assert_eq!(parsed.sampling.temperature, 0.6);
        assert!((parsed.sampling.min_p - 0.01).abs() < 1e-6);
        assert_eq!(parsed.sampling.top_p, 0.95);
        assert_eq!(parsed.sampling.top_k, 40);
    }

    fn parse(args: &[&str]) -> Result<ServeArgs, String> {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        parse_serve_args(&args)
    }

    #[test]
    fn mtp_defaults_match_nano_run_auto() {
        let cfg = parse(&["--fake"]).unwrap();
        assert_eq!(cfg.mtp_draft, None);
        assert_eq!((cfg.mtp_experts, cfg.mtp_kv, cfg.mtp_prefill), (512, 4096, 2048));
        assert!(cfg.mtp_suffix);
        assert!(!cfg.mtp_cpu_share);
        assert!(parse(&["--fake", "--mtp-cpu-share"]).unwrap().mtp_cpu_share);
    }

    #[test]
    fn kv_cache_is_fp8_unless_asked() {
        let kv = |args: &[&str]| parse(args).map(|c| c.kv_format);
        assert_eq!(kv(&["--fake"]), Ok(KvFormat::Fp8));
        assert_eq!(kv(&["--fake", "--kv", "f16"]), Ok(KvFormat::F16));
        assert!(kv(&["--fake", "--kv", "q4"]).is_err());
    }

    #[test]
    fn parses_mtp_draft_widths() {
        let draft = |v: &str| parse(&["--fake", "--mtp-draft", v]).map(|c| c.mtp_draft);
        assert_eq!(draft("auto"), Ok(None));
        assert_eq!(draft("0"), Ok(Some(0)));
        assert_eq!(draft("3"), Ok(Some(3)));
        assert!(draft("4").is_err());
        assert!(draft("x").is_err());
    }

    #[test]
    fn parses_dflash_model_and_widths() {
        let auto = parse(&["--fake", "--dflash-model", "d.gguf"]).unwrap();
        assert_eq!(
            auto.dflash_model.as_deref(),
            Some(std::path::Path::new("d.gguf"))
        );
        assert_eq!(auto.dflash_draft, None);
        let fixed = parse(&["--fake", "--dflash-draft", "7"]).unwrap();
        assert_eq!(fixed.dflash_draft, Some(7));
        assert!(parse(&["--fake", "--dflash-draft", "16"]).is_err());
        assert!(parse(&["--fake", "--dflash-model"]).is_err());
    }

    #[test]
    fn kv_formats_belong_to_one_model() {
        let kv = |raw: &str| parse(&["--model", "m.gguf", "--kv", raw]).unwrap();
        assert!(check_kv(&kv("q8"), true).is_ok() && check_kv(&kv("q8"), false).is_err());
        assert!(check_kv(&kv("fp8"), false).is_ok() && check_kv(&kv("fp8"), true).is_err());
        assert!(check_kv(&parse(&["--model", "m.gguf"]).unwrap(), true).is_ok());
    }

    #[test]
    fn rejects_missing_model_and_fake() {
        assert!(parse_serve_args(&[]).is_err());
    }
}
