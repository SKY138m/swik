#[cfg(feature = "hip")]
use std::io::{self, Write};
use std::path::PathBuf;
#[cfg(feature = "hip")]
use std::time::Instant;

use swik::gguf::GgufFile;
use swik::tokenizer::Tokenizer;

#[cfg_attr(not(feature = "hip"), allow(dead_code))]
struct CliArgs {
    model: PathBuf,
    prompt: Option<String>,
    system: Option<String>,
    raw_prompt: bool,
    tokens: Option<Vec<usize>>,
    max_tokens: usize,
    max_tokens_set: bool,
    ctx_size: Option<usize>,
    reasoning: u32,
    show_thinking: bool,
    bos: Option<bool>,
    ignore_eos: bool,
    print_tokens: bool,
    tokenize_only: bool,
    info_only: bool,
    gpu_device: i32,
    prefill_chunk: Option<usize>,
    draft: Option<PathBuf>,
    draft_k: usize,
    use_suffix: bool,
    no_tree: bool,
    no_probe: bool,
    probe_force: bool,
    probe_cache: Option<PathBuf>,
    pcie_share: Option<f64>,
    ram_experts: Option<f64>,
    cpu_threads: Option<usize>,
    cpu_kernel: Option<String>,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = std::env::args().skip(1);
    let mut model = None;
    let mut prompt = None;
    let mut system = None;
    let mut raw_prompt = false;
    let mut tokens = None;
    let mut max_tokens = 256usize;
    let mut max_tokens_set = false;
    let mut show_thinking = false;
    let mut ctx_size = None;
    // The chat template's own default ("xhigh").
    let mut reasoning = 512;
    let mut bos = None;
    let mut ignore_eos = false;
    let mut print_tokens = false;
    let mut tokenize_only = false;
    let mut info_only = false;
    let mut gpu_device = 0i32;
    let mut prefill_chunk = None;
    let mut draft = None;
    let mut draft_k = 15usize;
    let mut use_suffix = false;
    let mut no_tree = false;
    let mut no_probe = false;
    let mut probe_force = false;
    let mut probe_cache = None;
    let mut pcie_share = None;
    let mut ram_experts = None;
    let mut cpu_threads = None;
    let mut cpu_kernel = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-m" | "--model" => {
                model = Some(PathBuf::from(
                    args.next().ok_or("missing value for --model")?,
                ));
            }
            "-p" | "--prompt" => {
                prompt = Some(args.next().ok_or("missing value for --prompt")?);
            }
            "--system" => {
                system = Some(args.next().ok_or("missing value for --system")?);
            }
            "--raw" | "--no-chat-template" => raw_prompt = true,
            "--tokens" => {
                let raw = args.next().ok_or("missing value for --tokens")?;
                let parsed: Result<Vec<usize>, _> = raw
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.trim().parse::<usize>())
                    .collect();
                tokens = Some(parsed.map_err(|e| format!("invalid --tokens: {e}"))?);
            }
            "-n" | "--max-tokens" => {
                max_tokens_set = true;
                let raw = args.next().ok_or("missing value for --max-tokens")?;
                max_tokens = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-tokens: {e}"))?;
            }
            "--bos" => bos = Some(true),
            "--no-bos" => bos = Some(false),
            "--ignore-eos" => ignore_eos = true,
            "--show-thinking" => show_thinking = true,
            "--reasoning" => {
                reasoning = match args.next().as_deref() {
                    Some("low") => 8,
                    Some("medium") => 32,
                    Some("high") => 256,
                    Some("xhigh") => 512,
                    _ => return Err("--reasoning needs low, medium, high or xhigh".into()),
                };
            }
            "-c" | "--ctx-size" => {
                ctx_size = Some(
                    args.next()
                        .and_then(|v| v.parse::<usize>().ok())
                        .ok_or("--ctx-size needs a number")?,
                );
            }
            "--print-tokens" => print_tokens = true,
            "--tokenize-only" => tokenize_only = true,
            "--info" => info_only = true,
            "--device" => {
                let raw = args.next().ok_or("missing value for --device")?;
                gpu_device = raw
                    .parse::<i32>()
                    .map_err(|e| format!("invalid --device: {e}"))?;
            }
            "--prefill-chunk" => {
                let raw = args.next().ok_or("missing value for --prefill-chunk")?;
                let v = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --prefill-chunk: {e}"))?;
                if v == 0 {
                    return Err("--prefill-chunk must be >= 1".into());
                }
                prefill_chunk = Some(v);
            }
            "--draft" => {
                draft = Some(PathBuf::from(
                    args.next().ok_or("missing value for --draft")?,
                ));
            }
            "--draft-k" => {
                let raw = args.next().ok_or("missing value for --draft-k")?;
                draft_k = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --draft-k: {e}"))?;
            }
            "--suffix" => use_suffix = true,
            "--no-tree" => no_tree = true,
            "--no-probe" => no_probe = true,
            "--probe-force" => probe_force = true,
            "--probe-cache" => {
                probe_cache = Some(PathBuf::from(
                    args.next().ok_or("missing value for --probe-cache")?,
                ));
            }
            "--pcie-share" => {
                let raw = args.next().ok_or("missing value for --pcie-share")?;
                let v: f64 = raw
                    .parse()
                    .map_err(|e| format!("invalid --pcie-share: {e}"))?;
                if !(0.0..=100.0).contains(&v) {
                    return Err("--pcie-share must be between 0 and 100".into());
                }
                pcie_share = Some(v);
            }
            "--ram-experts" => {
                let raw = args.next().ok_or("missing value for --ram-experts")?;
                let v: f64 = raw
                    .parse()
                    .map_err(|e| format!("invalid --ram-experts: {e}"))?;
                if v < 0.0 {
                    return Err("--ram-experts must be >= 0".into());
                }
                ram_experts = Some(v);
            }
            "--cpu-threads" => {
                let raw = args.next().ok_or("missing value for --cpu-threads")?;
                let v: usize = raw
                    .parse()
                    .map_err(|e| format!("invalid --cpu-threads: {e}"))?;
                if v == 0 {
                    return Err("--cpu-threads must be >= 1".into());
                }
                cpu_threads = Some(v);
            }
            "--cpu-kernel" => {
                let raw = args.next().ok_or("missing value for --cpu-kernel")?;
                if !matches!(raw.as_str(), "avx2" | "avx512" | "scalar") {
                    return Err("--cpu-kernel must be avx2, avx512 or scalar".into());
                }
                cpu_kernel = Some(raw);
            }
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let model = model.ok_or("missing required --model <path.gguf>")?;
    Ok(CliArgs {
        model,
        prompt,
        system,
        raw_prompt,
        tokens,
        max_tokens,
        max_tokens_set,
        ctx_size,
        reasoning,
        show_thinking,
        bos,
        ignore_eos,
        print_tokens,
        tokenize_only,
        info_only,
        gpu_device,
        prefill_chunk,
        draft,
        draft_k,
        use_suffix,
        no_tree,
        no_probe,
        probe_force,
        probe_cache,
        pcie_share,
        ram_experts,
        cpu_threads,
        cpu_kernel,
    })
}

fn print_usage() {
    eprintln!(
        "swik: RDNA4 (HIP C++ / Rust) inference engine for Muse Glimmer 1.5 30B\n\
         \n\
         Usage:\n\
           swik --model <path.gguf> --prompt \"Hello\" [options]\n\
         \n\
         Options:\n\
           -m, --model <path>        Path to the Glimmer 1.5 GGUF file\n\
           -p, --prompt <text>       Input prompt text (Glimmer chat template applied by default)\n\
           --system <text>           Optional system prompt (used with Glimmer chat template)\n\
           --raw, --no-chat-template Do not wrap --prompt in the Glimmer chat template\n\
           --tokens <id,id,...>      Feed exact token IDs instead of tokenizing --prompt\n\
           -n, --max-tokens <N>      Stop after N tokens, reasoning included\n\
                                     (default: until the model finishes)\n\
           -c, --ctx-size <N>        Context size in tokens (default: as much as fits\n\
                                     in free VRAM, up to the model's limit)\n\
           --reasoning <level>       How long to think: low, medium, high, xhigh\n\
                                     (default: xhigh)\n\
           --show-thinking           Print the model's reasoning to stderr (Glimmer chat)\n\
           --draft <path.gguf>       DFlash-2 draft GGUF for speculative decoding (Glimmer)\n\
           --draft-k <N>             Draft tokens per speculative round (default: 15)\n\
           --suffix                  Enable CPU n-gram suffix drafter (Glimmer)\n\
           --prefill-chunk <N>       Prefill chunk size (default: 3072)\n\
           --device <id>             HIP GPU device index (default: 0)\n\
           --bos / --no-bos          Force or disable BOS token prepending\n\
           --ignore-eos              Do not stop early on EOS/EOT tokens\n\
           --print-tokens            Print prompt and generated token IDs to stderr\n\
           --tokenize-only           Print encoded prompt token IDs and exit\n\
           --info                    Print model architecture summary and exit\n\
           --no-probe                Skip the PC probe at startup\n\
           --probe-force             Re-measure the PC probe (ignore its cache)\n\
           --probe-cache <path>      PC probe JSON cache path\n\
           --pcie-share <pct>        Override the PCIe share chosen by the probe\n\
           --ram-experts <GiB>       Override the RAM expert budget chosen by the probe\n\
           --cpu-threads <n>         Override the CPU thread count chosen by the probe\n\
           --cpu-kernel <name>       Override the CPU kernel (avx2, avx512, scalar)\n\
         \n\
         Commands:\n\
           swik serve [options]      Start an OpenAI-compatible HTTP/SSE server\n\
                                     for Mistral 5 Nano (swik serve --help)\n\
           swik probe [options]      Measure this PC and print the startup values\n\
                                     (swik probe --help shows its options)\n\
           swik budget [options]     Read a NemoChonk or Qwen4 GGUF and print\n\
                                     the VRAM/RAM/SSD expert placement budget\n\
                                     (swik budget --help shows its options)"
    );
}

fn main() {
    swik::platform::init_console();
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.first().is_some_and(|a| a == "serve") {
        std::process::exit(swik::server::cli::run(&raw_args[1..]));
    }
    if raw_args.first().is_some_and(|a| a == "budget") {
        std::process::exit(swik::nano::cli::run(&raw_args[1..]));
    }
    if raw_args.first().is_some_and(|a| a == "probe") {
        #[cfg(feature = "hip")]
        {
            std::process::exit(swik::probe::cli::run(&raw_args[1..]));
        }
        #[cfg(not(feature = "hip"))]
        {
            eprintln!("error: `swik probe` needs GPU support; build with the `hip` feature");
            std::process::exit(2);
        }
    }
    let cli = parse_args()?;
    maybe_greet();

    #[cfg(feature = "hip")]
    if !cli.info_only && !cli.tokenize_only && !cli.no_probe {
        use swik::probe::startup::Overrides;
        use swik::probe::{RunOptions, default_cache_path};
        let mut overrides = Overrides {
            pcie_share_pct: cli.pcie_share,
            ram_experts_gib: cli.ram_experts,
            cpu_threads: cli.cpu_threads,
            cpu_kernel: cli.cpu_kernel.clone(),
        };
        if let Some(ref k) = overrides.cpu_kernel {
            let available = swik::probe::cpu::available_kernels()
                .iter()
                .any(|x| x.name() == k);
            if !available {
                eprintln!(
                    "[swik probe] --cpu-kernel {k} is not available on this CPU; using the measured kernel"
                );
                overrides.cpu_kernel = None;
            }
        }
        let opts = RunOptions {
            model: Some(cli.model.clone()),
            device: cli.gpu_device,
            cache_path: cli.probe_cache.clone().unwrap_or_else(default_cache_path),
            force: cli.probe_force,
            include_latency: false,
            overrides,
            print_progress: false,
        };
        match swik::probe::ensure_startup(&opts) {
            Ok(outcome) => eprintln!("{}", swik::probe::report::format_compact(&outcome)),
            Err(e) => eprintln!("[swik probe] skipped: {e}"),
        }
    }

    let gguf = GgufFile::open(&cli.model)?;
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let architecture = swik::engine::Architecture::from_name(arch)?;
    let tok = Tokenizer::from_gguf(&gguf)?;

    match architecture {
        swik::engine::Architecture::Glimmer => run_glimmer(&cli, &gguf, &tok),
    }
}

fn maybe_greet() {
    match swik::platform::local_month_day() {
        Some((3, 10)) => eprintln!("Happy birthday, llama.cpp!"),
        Some((9, 24)) => eprintln!("Happy birthday, Strata!"),
        _ => {}
    }
}

#[cfg(feature = "hip")]
fn run_glimmer(cli: &CliArgs, gguf: &GgufFile, tok: &Tokenizer) -> Result<(), String> {
    use swik::chat::{Channel, ChatFilter};
    use swik::dflash::{DFlashModel, DFlashState};
    use swik::engine::{greedy_decode, pick_one, spec_decode, Model, Select};
    use swik::glimmer_gpu::{GlimmerConfig, GlimmerGpuModel, GlimmerGpuState, GlimmerGpuWorkspace};
    use swik::glimmer_model::GlimmerModel;
    use swik::glimmer_spec::{DFlashRuntime, GlimmerDrafter};
    use swik::gpu::{self, DeviceBuf, GpuStream};

    if cli.info_only {
        let cfg = GlimmerConfig::from_gguf(gguf)?;
        eprintln!(
            "Glimmer 1.5: layers={}, embd={}, ff={}, heads={}/{}, head_dim={}, vocab={}, swa={}",
            cfg.n_layer, cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_vocab, cfg.swa_window
        );
        return Ok(());
    }

    let prompt_tokens = match (&cli.tokens, &cli.prompt) {
        (Some(t), _) => t.clone(),
        (None, Some(p)) => {
            if cli.raw_prompt {
                tok.encode(p, cli.bos)
            } else {
                let formatted = Tokenizer::format_glimmer_chat(p, cli.system.as_deref(), cli.reasoning);
                tok.encode(&formatted, Some(cli.bos.unwrap_or(true)))
            }
        }
        (None, None) => return Err("provide either --prompt <text> or --tokens <id,id,...>".into()),
    };

    if prompt_tokens.is_empty() {
        return Err("prompt produced 0 tokens".into());
    }
    if cli.tokenize_only {
        let s: Vec<String> = prompt_tokens.iter().map(|t| t.to_string()).collect();
        println!("{}", s.join(","));
        return Ok(());
    }
    if cli.print_tokens {
        eprintln!("[prompt_tokens] ({}): {:?}", prompt_tokens.len(), prompt_tokens);
    }

    // Chat mode: the prompt was wrapped in the template, so the output is made of
    // messages and only the ones meant for the user go to stdout.
    let chat = cli.tokens.is_none() && !cli.raw_prompt;
    let dev = gpu::init_device(cli.gpu_device)?;
    let stream = GpuStream::new()?;
    let t_load = Instant::now();
    let use_tile16 = cli.draft.is_some() || cli.use_suffix;
    let model = GlimmerGpuModel::load_with_tile16(gguf, use_tile16, &stream)?;
    let chunk = cli.prefill_chunk.unwrap_or(3072).min(prompt_tokens.len()).max(1);
    // Load the draft model first: the context is sized from the VRAM left over.
    let loaded_draft = match cli.draft {
        Some(ref dp) => {
            let t_df = Instant::now();
            let df_gguf = GgufFile::open(dp)?;
            Some((DFlashModel::load(&df_gguf, &model, &stream)?, t_df))
        }
        None => None,
    };

    // KV cache bytes per context token (f32 keys and values).
    let mut kv_bytes = 8 * model.cfg.n_layer * model.cfg.n_head_kv * model.cfg.head_dim;
    if let Some((ref df, _)) = loaded_draft {
        kv_bytes += 8 * df.cfg.n_layer * df.cfg.n_head_kv * df.cfg.head_dim;
    }
    let model_ctx = gguf.get_usize("muse-glimmer.context_length").unwrap_or(usize::MAX);
    let ctx = match cli.ctx_size {
        Some(c) => c.min(model_ctx),
        None => {
            // Measure what the other buffers take by allocating them once for a
            // one-token context, then give the rest to the KV cache.
            let free = gpu::free_mem_bytes(cli.gpu_device)?;
            let scratch = {
                let _state = GlimmerGpuState::new(&model.cfg, 1, chunk.max(16))?;
                let _draft = match loaded_draft {
                    Some((ref df, _)) => {
                        let taps = chunk.max(16) * df.cfg.target_layers.len() * model.cfg.n_embd;
                        Some((DFlashState::new(&df.cfg, model.cfg.n_vocab, 1)?, DeviceBuf::<f32>::alloc(taps)?))
                    }
                    None => None,
                };
                free.saturating_sub(gpu::free_mem_bytes(cli.gpu_device)?)
            };
            // 512 MiB stays free so the desktop keeps drawing, plus 256 MiB for
            // what the runtime allocates while running.
            const RESERVE: usize = 768 << 20;
            (free.saturating_sub(scratch + RESERVE) / kv_bytes).min(model_ctx)
        }
    };
    eprintln!("[swik] context: {ctx} tokens");
    // 32 spare positions hold the draft tree past the last accepted token.
    let room = ctx.saturating_sub(prompt_tokens.len() + 32);
    if room == 0 {
        return Err(format!(
            "the prompt is {} tokens but the context is {ctx}; set a larger one with -c",
            prompt_tokens.len()
        ));
    }
    let max_tokens = if cli.max_tokens_set { cli.max_tokens.min(room) } else { room };
    let context_full = max_tokens == room;
    let max_seq = prompt_tokens.len() + max_tokens + 32;
    let mut dflash: Option<DFlashRuntime> = if let Some((df_model, t_df)) = loaded_draft {
        let df_state = DFlashState::new(&df_model.cfg, model.cfg.n_vocab, max_seq)?;
        let tap_cap = chunk.max(16) * df_model.cfg.target_layers.len() * model.cfg.n_embd;
        let taps = DeviceBuf::<f32>::alloc(tap_cap)?;
        eprintln!(
            "[swik] loaded DFlash-2 ({} layers, k={}) in {:.2}s",
            df_model.cfg.n_layer,
            cli.draft_k,
            t_df.elapsed().as_secs_f32()
        );
        Some(DFlashRuntime { model: df_model, state: df_state, taps })
    } else {
        None
    };

    eprintln!(
        "[swik] {} ({}) loaded Glimmer ({} layers) in {:.2}s",
        dev.name,
        dev.arch,
        model.cfg.n_layer,
        t_load.elapsed().as_secs_f32()
    );

    // One model adapter owns the reusable workspace; the conversation lives in
    // a separate session.  DFlash taps need the GPU-specific prefill chunk.
    let workspace = GlimmerGpuWorkspace::new(&model.cfg, chunk.max(16))?;
    let mut engine = GlimmerModel::new(&model, &stream, chunk, workspace);
    let mut session = engine.new_session(max_seq)?;
    engine.prepare(&mut session, dflash.as_mut())?;
    let use_spec = dflash.is_some() || cli.use_suffix;
    let t_pre = Instant::now();
    let mut pos = 0usize;
    let mut first_next = 0usize;
    if use_spec {
        while pos < prompt_tokens.len() {
            let end = (pos + chunk).min(prompt_tokens.len());
            let is_last = end == prompt_tokens.len();
            if let Some(ref mut df) = dflash {
                let tap_layers = df.model.cfg.target_layers.clone();
                if let Some(t) = engine.forward_chunk(
                    &mut session,
                    &prompt_tokens[pos..end],
                    pos,
                    is_last,
                    None,
                    Some((&mut df.taps, &tap_layers)),
                )? {
                    first_next = t;
                }
                df.model.ingest_taps(&df.taps, end - pos, pos, &mut df.state, &stream)?;
            } else if let Some(t) = engine.forward_chunk(
                &mut session,
                &prompt_tokens[pos..end],
                pos,
                is_last,
                None,
                None,
            )? {
                first_next = t;
            }
            pos = end;
        }
        session.pos = prompt_tokens.len();
    } else {
        let out = engine.prefill(&mut session, &prompt_tokens, Select::Greedy)?;
        first_next = pick_one(out)?;
    }
    let pre_s = t_pre.elapsed().as_secs_f32();
    eprintln!(
        "[prefill] {} tokens in {:.3}s ({:.1} tok/s)",
        prompt_tokens.len(),
        pre_s,
        prompt_tokens.len() as f32 / pre_s.max(1e-6)
    );

    let mut stdout = io::stdout();
    let mut pending_utf8: Vec<u8> = Vec::new();
    let mut filter = ChatFilter::default();
    let mut thinking_seen = false;
    let mut answered = false;
    let mut emit_tok = |tid: usize, out: &mut Vec<u8>, stdout: &mut io::Stdout| {
        if !cli.ignore_eos && tok.is_stop_token(tid) {
            return;
        }
        let bytes = tok.decode_token_bytes(tid);
        if !chat {
            out.extend_from_slice(&bytes);
            flush_valid_utf8(out, stdout);
            return;
        }
        match filter.push(&bytes) {
            Some((Channel::Answer, text)) => {
                if !answered && thinking_seen && cli.show_thinking {
                    eprintln!("\n[answer]");
                }
                answered = true;
                out.extend_from_slice(&text);
                flush_valid_utf8(out, stdout);
            }
            Some((Channel::Thinking, text)) => {
                if !thinking_seen {
                    thinking_seen = true;
                    if cli.show_thinking {
                        eprintln!("[thinking]");
                    } else {
                        eprintln!("생각 중…");
                    }
                }
                if cli.show_thinking {
                    // Tokens can split a character, so write the raw bytes.
                    let _ = io::stderr().write_all(&text);
                }
            }
            None => {}
        }
    };

    let mut generated = Vec::with_capacity(max_tokens);
    if max_tokens > 0 {
        generated.push(first_next);
        emit_tok(first_next, &mut pending_utf8, &mut stdout);
        let hit_first_eos = !cli.ignore_eos && tok.is_stop_token(first_next);

        let t_dec = Instant::now();
        if !hit_first_eos && use_spec {
            let mut drafter =
                GlimmerDrafter::new(&prompt_tokens, cli.use_suffix, dflash.take(), None, false);
            let mut emit = |t: usize| {
                emit_tok(t, &mut pending_utf8, &mut stdout);
            };
            let (toks, stats) = spec_decode(
                &mut engine,
                &mut session,
                &mut drafter,
                first_next,
                max_tokens,
                cli.draft_k,
                cli.no_tree,
                |t| !cli.ignore_eos && tok.is_stop_token(t),
                &mut emit,
            )?;
            generated = toks;
            pending_utf8.extend(filter.finish());
            if !pending_utf8.is_empty() {
                answered = true;
                let _ = stdout.write_all(&pending_utf8);
                pending_utf8.clear();
            }
            let _ = writeln!(stdout);
            let cut = generated.len() >= max_tokens
                && !generated.last().is_some_and(|&t| tok.is_stop_token(t));
            if cut && context_full {
                eprintln!("\n[stopped: the {ctx}-token context is full; set a larger one with -c]");
            } else if cut && chat && !answered {
                eprintln!("\n[no answer yet: the {max_tokens}-token limit was reached while thinking]");
            }
            let dec_s = t_dec.elapsed().as_secs_f32();
            if generated.len() > 1 {
                let avg_mtp = if stats.rounds > 0 {
                    (stats.accepted + stats.rounds) as f32 / stats.rounds as f32
                } else {
                    1.0
                };
                eprintln!(
                    "[decode] {} tokens in {:.3}s ({:.2} tok/s) [spec: rounds={}, suffix={}, acc={}/{}, mtp={:.2}]",
                    generated.len() - 1,
                    dec_s,
                    (generated.len() - 1) as f32 / dec_s.max(1e-6),
                    stats.rounds,
                    drafter.suffix_rounds(),
                    stats.accepted,
                    stats.drafted,
                    avg_mtp
                );
            }
        } else if !hit_first_eos {
            let mut emit = |t: usize| {
                emit_tok(t, &mut pending_utf8, &mut stdout);
            };
            generated = greedy_decode(
                &mut engine,
                &mut session,
                first_next,
                max_tokens,
                |t| !cli.ignore_eos && tok.is_stop_token(t),
                &mut emit,
            )?;
            pending_utf8.extend(filter.finish());
            if !pending_utf8.is_empty() {
                answered = true;
                let _ = stdout.write_all(&pending_utf8);
                pending_utf8.clear();
            }
            let _ = writeln!(stdout);
            let cut = generated.len() >= max_tokens
                && !generated.last().is_some_and(|&t| tok.is_stop_token(t));
            if cut && context_full {
                eprintln!("\n[stopped: the {ctx}-token context is full; set a larger one with -c]");
            } else if cut && chat && !answered {
                eprintln!("\n[no answer yet: the {max_tokens}-token limit was reached while thinking]");
            }
            let dec_s = t_dec.elapsed().as_secs_f32();
            if generated.len() > 1 {
                eprintln!(
                    "[decode] {} tokens in {:.3}s ({:.2} tok/s)",
                    generated.len() - 1,
                    dec_s,
                    (generated.len() - 1) as f32 / dec_s.max(1e-6)
                );
            }
        } else {
            let _ = writeln!(stdout);
        }
    }

    if cli.print_tokens {
        eprintln!("[generated_tokens] ({}): {:?}", generated.len(), generated);
    }
    Ok(())
}

#[cfg(not(feature = "hip"))]
fn run_glimmer(cli: &CliArgs, gguf: &GgufFile, tok: &Tokenizer) -> Result<(), String> {
    if cli.tokenize_only {
        let prompt_tokens = match (&cli.tokens, &cli.prompt) {
            (Some(t), _) => t.clone(),
            (None, Some(p)) => {
                if cli.raw_prompt {
                    tok.encode(p, cli.bos)
                } else {
                    let formatted = Tokenizer::format_glimmer_chat(p, cli.system.as_deref(), cli.reasoning);
                    tok.encode(&formatted, Some(cli.bos.unwrap_or(true)))
                }
            }
            (None, None) => return Err("provide either --prompt <text> or --tokens <id,id,...>".into()),
        };
        let s: Vec<String> = prompt_tokens.iter().map(|t| t.to_string()).collect();
        println!("{}", s.join(","));
        return Ok(());
    }
    let _ = gguf;
    Err("Glimmer 1.5 requires GPU support; build with `cargo build --release` (the `hip` feature is enabled by default)".into())
}

#[cfg(feature = "hip")]
fn flush_valid_utf8(pending: &mut Vec<u8>, stdout: &mut io::Stdout) {
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                let _ = stdout.write_all(s.as_bytes());
                let _ = stdout.flush();
                pending.clear();
                break;
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if valid_up_to > 0 {
                    let _ = stdout.write_all(&pending[..valid_up_to]);
                    let _ = stdout.flush();
                    pending.drain(..valid_up_to);
                }
                if let Some(err_len) = e.error_len() {
                    let _ = stdout.write_all(&pending[..err_len]);
                    let _ = stdout.flush();
                    pending.drain(..err_len);
                } else {
                    break;
                }
            }
        }
    }
}
