//! Real GPU backend wrapping [`NanoFullModel`] (and optional MTP drafting)
//! behind the protocol-independent [`ChatBackend`] trait.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::file_copy::FileCopies;
use crate::nano_dflash::NanoDFlash;
use crate::gpu::{self, GpuStream};
use crate::nano::KvFormat;
use crate::nano::cpu::NanoCpuModel;
use crate::nano::expert::CpuKernel;
use crate::nano::layout::NanoLayout;
use crate::nano_full::NanoFullModel;
use crate::nano_full::VERIFY_LIMIT;
use crate::nano_mtp::NanoMtpModel;
use crate::nano_spec::{MtpSource, PromptHidden, SpecConfig, SpecSession};
use crate::spec_policy::WidthPolicy;
use crate::probe::{default_cache_path, load_cache};
use crate::sampling::{SamplingParams, TokenSampler};
use crate::server::engine::{
    BackendRequest, BackendStats, BackendStepControl, ChatBackend, Dialect, ModelInfo,
};
use crate::server::nano_prompt_cache::{
    prefill_cached, PromptCache, PromptCacheConfig,
};
use crate::server::parser::ControlTokenIds;
use crate::server::template::{ChatPrompt, ReasoningEffort};
use crate::tokenizer::Tokenizer;
use crate::warehouse::{
    default_ram_expert_limit, default_ram_pressure_thresholds, CountsConfig, ReplacePolicy,
    WarehouseConfig,
};

const GIB: u64 = 1 << 30;

/// Configuration for loading a Mistral 5 Nano GGUF into the server backend.
#[derive(Clone, Debug)]
pub struct NanoBackendConfig {
    pub model_path: PathBuf,
    pub served_model_name: Option<String>,
    pub device: i32,
    pub ctx_size: usize,
    pub kv_format: KvFormat,
    pub expert_slots: usize,
    pub prefill_chunk: usize,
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
    pub replace: ReplacePolicy,
    pub freeze_placement: bool,
    pub slot_rebalance: bool,
    pub counts_file: Option<PathBuf>,
    pub default_counts: Option<PathBuf>,
    pub warm_start: bool,
    pub mtp_model: Option<PathBuf>,
    /// Draft with the MTP block when `mtp_model` is loaded.
    pub mtp_enabled: bool,
    pub spec: SpecConfig,
    pub mtp_experts: usize,
    pub mtp_counts: Option<PathBuf>,
    pub mtp_expert_ids: Option<Vec<u32>>,
    pub mtp_kv: usize,
    pub mtp_prefill: usize,
    pub mtp_own_head: bool,
    /// Compute some missed experts on the CPU; answers can change.
    pub mtp_cpu_share: bool,
    /// Nano DFlash-2 drafter path when `spec.dflash` is set.
    pub dflash_model: Option<PathBuf>,
    pub default_sampling: SamplingParams,
    pub default_reasoning_effort: ReasoningEffort,
    pub prompt_cache: PromptCacheConfig,
}

/// GPU-backed Mistral 5 Nano [`ChatBackend`].
pub struct NanoChatBackend {
    info: ModelInfo,
    model: NanoFullModel,
    tokenizer: Tokenizer,
    stream: GpuStream,
    prefill_chunk: usize,
    no_prefill_batch: bool,
    spec: SpecConfig,
    files: FileCopies,
    /// Draft acceptance and costs measured in earlier answers.
    widths: Option<WidthPolicy>,
    mtp_prefill: usize,
    dflash: Option<NanoDFlash>,
    cache: Option<PromptCache>,
}

impl NanoChatBackend {
    pub fn load(cfg: &NanoBackendConfig) -> Result<Self, String> {
        if cfg.prompt_cache.enabled {
            cfg.prompt_cache.validate()?;
        }
        if cfg.freeze_placement && !cfg.cpu_experts {
            return Err("--freeze-placement requires --cpu-experts".into());
        }
        if cfg.prefill_chunk == 0 {
            return Err("--prefill-chunk must be >= 1".into());
        }
        if cfg.slot_rebalance {
            if cfg.cpu_experts {
                return Err(
                    "--slot-rebalance needs the GPU-only expert path; disable --cpu-experts"
                        .into(),
                );
            }
            if cfg.freeze_placement {
                return Err("--slot-rebalance cannot be combined with --freeze-placement".into());
            }
            if cfg.mtp_model.is_some() {
                return Err("--slot-rebalance cannot be combined with --mtp-model".into());
            }
            if cfg.dflash_model.is_some() {
                return Err("--slot-rebalance cannot be combined with --dflash-model".into());
            }
        }

        let dev = gpu::init_device(cfg.device)?;
        let stream = GpuStream::new()?;
        let t_load = Instant::now();
        let mut cpu = NanoCpuModel::open(&cfg.model_path)?;
        cpu.cfg.kv_format = cfg.kv_format;
        let tokenizer = Tokenizer::from_gguf(&cpu.gguf)?;
        let ctx_size = cfg.ctx_size.min(cpu.cfg.context_length);
        if ctx_size < 64 {
            return Err(format!("--ctx {ctx_size} is too small (minimum 64)"));
        }

        let model_id = cfg
            .served_model_name
            .clone()
            .or_else(|| {
                cpu.gguf
                    .metadata
                    .get("general.basename")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            })
            .or_else(|| {
                cfg.model_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_string())
            })
            .unwrap_or_else(|| "mistral-5-nano".into());

        let warehouse_cfg = build_warehouse_config(cfg, &cpu)?;
        let mtp = load_optional_mtp(cfg, &cpu, ctx_size, &stream)?;
        let mut model = NanoFullModel::from_cpu_with_mtp(
            cpu,
            cfg.expert_slots,
            ctx_size,
            warehouse_cfg,
            mtp,
            &stream,
        )?;
        configure_cpu_experts(cfg, &mut model, &stream)?;
        if model.mtp.is_some() {
            model.moe.warehouse.enable_read_ahead()?;
            if cfg.mtp_cpu_share {
                model.moe.enable_verify_cpu(&stream)?;
            }
        }
        let dflash = if cfg.spec.dflash {
            let path = cfg
                .dflash_model
                .as_ref()
                .ok_or("DFlash drafting requires --dflash-model")?;
            let t_df = Instant::now();
            let df = NanoDFlash::load(path, &model, ctx_size, VERIFY_LIMIT, &stream)?;
            eprintln!(
                "[swik serve] [dflash] loaded {} in {:.2}s (layers={}, conv={}, group={}, window={}, top_k={}, target_layers={:?})",
                path.display(),
                t_df.elapsed().as_secs_f64(),
                df.model.cfg.n_layer,
                df.model.cfg.conv_kernel,
                df.model.cfg.conv_group,
                df.model.cfg.swa_window,
                df.model.cfg.selector_top_k,
                df.model.cfg.target_layers,
            );
            Some(df)
        } else {
            None
        };
        if dflash.is_some() {
            model.moe.warehouse.enable_read_ahead()?;
        }
        let cache = if prompt_cache_effective(cfg) {
            Some(PromptCache::new(cfg.prompt_cache.clone(), &model)?)
        } else {
            if cfg.prompt_cache.enabled {
                let reason = if model.mtp.is_some() || dflash.is_some() {
                    "MTP/DFlash drafter state is not cached"
                } else {
                    "prompt cache is off"
                };
                eprintln!("[prompt-cache] disabled: {reason}");
            }
            None
        };

        let slot_gib = model.moe.slot_bytes_total() as f64 / (GIB as f64);
        let free_gib = gpu::free_mem_bytes(cfg.device).unwrap_or(0) as f64 / (GIB as f64);
        eprintln!(
            "[swik serve] {} ({}) loaded {} in {:.2}s | ctx={} slots={} ({:.2} GiB) free={:.2} GiB",
            dev.name,
            dev.arch,
            model_id,
            t_load.elapsed().as_secs_f64(),
            ctx_size,
            model.moe.slot_total,
            slot_gib,
            free_gib
        );

        let info = ModelInfo {
            id: model_id,
            context_length: ctx_size,
            created: ModelInfo::now_unix(),
            default_sampling: cfg.default_sampling,
            default_reasoning_effort: cfg.default_reasoning_effort,
            dialect: Dialect::Nano,
        };

        Ok(Self {
            info,
            model,
            tokenizer,
            stream,
            prefill_chunk: cfg.prefill_chunk,
            no_prefill_batch: cfg.no_prefill_batch,
            spec: cfg.spec.clone(),
            files: FileCopies::default(),
            widths: None,
            mtp_prefill: cfg.mtp_prefill,
            dflash,
            cache,
        })
    }

    /// Whether this backend is running with the prompt cache active.
    pub fn prompt_cache_active(&self) -> bool {
        self.cache.is_some()
    }

    /// Whether the live cache currently owns the model state.
    pub fn prompt_cache_has_active(&self) -> bool {
        self.cache
            .as_ref()
            .is_some_and(|cache| cache.has_active())
    }

    /// Drop all cached prompt states (diagnostic use).
    #[doc(hidden)]
    pub fn debug_clear_cache(&mut self) {
        if let Some(cache) = self.cache.as_mut() {
            cache.clear_all();
        }
    }

    /// Run a prompt through the ordinary, uncached prompt path and return the
    /// last-token logits.  Diagnostic use only; leaves the cache invalidated.
    #[doc(hidden)]
    pub fn debug_reference_prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>, String> {
        if prompt.is_empty() {
            return Err("debug prefill needs at least one token".into());
        }
        if self.model.mtp.is_some() || self.dflash.is_some() {
            return Err("debug prompt paths need a backend without MTP/DFlash".into());
        }
        self.stream.sync()?;
        self.model.reset_cache_state(&self.stream)?;
        if let Some(cache) = self.cache.as_mut() {
            cache.invalidate_active();
        }
        let mut logits = None;
        let batched = prompt.len() > 100 && !self.no_prefill_batch;
        if batched {
            let n_chunks = prompt.len().div_ceil(self.prefill_chunk);
            for (ci, part) in prompt.chunks(self.prefill_chunk).enumerate() {
                let last = ci + 1 == n_chunks;
                let step = self.model.forward_prompt_chunk(
                    part,
                    last,
                    false,
                    false,
                    &self.stream,
                )?;
                if last {
                    logits = step.logits;
                }
            }
        } else {
            for (index, &token) in prompt.iter().enumerate() {
                let last = index + 1 == prompt.len();
                let step = self.model.forward_token(
                    token,
                    last,
                    false,
                    false,
                    &self.stream,
                )?;
                if last {
                    logits = step.logits;
                }
            }
        }
        let _ = self.model.moe.prompt_boundary(&self.stream)?;
        self.model.moe.set_answer_phase(true);
        logits.ok_or_else(|| "reference prompt returned no logits".into())
    }

    /// Run a prompt through the cached prompt path and return the last-token
    /// logits.  Diagnostic use only.
    #[doc(hidden)]
    pub fn debug_cached_prefill(
        &mut self,
        prompt: &[u32],
        system_end: Option<usize>,
    ) -> Result<Vec<f32>, String> {
        Ok(self
            .debug_cached_prefill_reuse(prompt, system_end)?
            .0)
    }

    /// Like [`Self::debug_cached_prefill`], also returning how many prompt
    /// tokens came from a cached state.
    #[doc(hidden)]
    pub fn debug_cached_prefill_reuse(
        &mut self,
        prompt: &[u32],
        system_end: Option<usize>,
    ) -> Result<(Vec<f32>, usize), String> {
        let cancel = AtomicBool::new(false);
        let outcome = {
            let cache = self
                .cache
                .as_mut()
                .ok_or("prompt cache is not active on this backend")?;
            prefill_cached(
                &mut self.model,
                cache,
                prompt,
                system_end,
                true,
                false,
                self.prefill_chunk,
                self.no_prefill_batch,
                &cancel,
                &self.stream,
            )?
        };
        if outcome.cancelled {
            return Err("cached prefill was cancelled".into());
        }
        let _ = self.model.moe.prompt_boundary(&self.stream)?;
        self.model.moe.set_answer_phase(true);
        let logits = outcome
            .logits
            .ok_or_else(|| "cached prefill returned no logits".to_string())?;
        Ok((logits, outcome.reused_tokens))
    }

    /// One diagnostic decode step through the uncached reference path.
    #[doc(hidden)]
    pub fn debug_reference_step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        let step = self
            .model
            .forward_token(token, true, false, false, &self.stream)?;
        step.logits.ok_or_else(|| "reference step returned no logits".into())
    }

    /// One diagnostic decode step through the cached path.
    #[doc(hidden)]
    pub fn debug_cached_step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        let step = self
            .model
            .forward_token(token, true, false, false, &self.stream)?;
        let logits = step
            .logits
            .ok_or_else(|| "cached step returned no logits".to_string())?;
        if let Some(cache) = self.cache.as_mut() {
            if let Err(error) = cache.note_forwarded_token(token, &self.model) {
                cache.invalidate_active();
                return Err(error);
            }
        }
        Ok(logits)
    }

    fn generate_cached(
        &mut self,
        req: &BackendRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(usize, &[u8]) -> Result<BackendStepControl, String>,
    ) -> Result<BackendStats, String> {
        let result = self.generate_cached_inner(req, cancel, on_token);
        match result {
            Ok(stats) => {
                if stats.stopped_on_cancel || cancel.load(Ordering::Relaxed) {
                    if let Some(cache) = self.cache.as_mut() {
                        cache.invalidate_active();
                    }
                    Ok(BackendStats {
                        stopped_on_cancel: true,
                        ..stats
                    })
                } else {
                    Ok(stats)
                }
            }
            Err(error) => {
                if let Some(cache) = self.cache.as_mut() {
                    cache.invalidate_active();
                }
                Err(error)
            }
        }
    }

    fn generate_cached_inner(
        &mut self,
        req: &BackendRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(usize, &[u8]) -> Result<BackendStepControl, String>,
    ) -> Result<BackendStats, String> {
        self.stream.sync()?;
        let greedy = req.sampling.is_greedy();
        let mut sampler = TokenSampler::new(req.sampling)?;
        let prompt_u32: Vec<u32> = req
            .prompt_tokens
            .iter()
            .map(|&token| u32::try_from(token).map_err(|_| "prompt token id overflows u32"))
            .collect::<Result<_, _>>()?;

        let t_pre = Instant::now();
        let outcome = {
            let cache = self
                .cache
                .as_mut()
                .ok_or("prompt cache is not active on this backend")?;
            prefill_cached(
                &mut self.model,
                cache,
                &prompt_u32,
                req.system_prompt_tokens,
                !greedy,
                greedy,
                self.prefill_chunk,
                self.no_prefill_batch,
                cancel,
                &self.stream,
            )?
        };
        let prompt_secs = t_pre.elapsed().as_secs_f64();
        if outcome.cancelled {
            return Ok(BackendStats {
                prompt_tokens: req.prompt_tokens.len(),
                prompt_secs,
                stopped_on_cancel: true,
                cached_tokens: outcome.reused_tokens,
                ..Default::default()
            });
        }
        let _ = self.model.moe.prompt_boundary(&self.stream)?;
        self.model.moe.set_answer_phase(true);
        let mut current = if greedy {
            outcome.next_token.ok_or("prompt produced no next token")? as usize
        } else {
            let logits = outcome.logits.as_deref().ok_or("prefill returned no logits")?;
            sampler.sample_logits(logits)? as usize
        };

        let t_dec = Instant::now();
        let mut completion_tokens = 0usize;
        let mut stopped_on_eos = false;
        let mut stopped_on_cancel = false;
        let mut stopped_on_callback = false;
        let mut track_cache = true;
        while completion_tokens < req.max_tokens {
            if cancel.load(Ordering::Relaxed) {
                stopped_on_cancel = true;
                break;
            }
            if !req.ignore_eos && self.tokenizer.is_stop_token(current) {
                stopped_on_eos = true;
                break;
            }
            completion_tokens += 1;
            let bytes = self.tokenizer.decode_token_bytes(current);
            match on_token(current, &bytes) {
                Ok(BackendStepControl::Continue) => {}
                Ok(BackendStepControl::Stop) => {
                    stopped_on_callback = true;
                    break;
                }
                Err(error) => return Err(error),
            }
            if completion_tokens >= req.max_tokens || cancel.load(Ordering::Relaxed) {
                if cancel.load(Ordering::Relaxed) {
                    stopped_on_cancel = true;
                }
                break;
            }
            let token = u32::try_from(current).map_err(|_| "token id overflows u32")?;
            let step = self.model.forward_token(
                token,
                !greedy,
                greedy,
                false,
                &self.stream,
            )?;
            if track_cache {
                if let Some(cache) = self.cache.as_mut() {
                    if let Err(error) = cache.note_forwarded_token(token, &self.model) {
                        eprintln!("[prompt-cache] {error}; dropping active cache");
                        cache.invalidate_active();
                        track_cache = false;
                    }
                }
            }
            current = if greedy {
                step.next_token.ok_or("decode produced no next token")? as usize
            } else {
                let logits = step.logits.as_deref().ok_or("decode returned no logits")?;
                sampler.sample_logits(logits)? as usize
            };
        }
        if cancel.load(Ordering::Relaxed) {
            stopped_on_cancel = true;
        }
        Ok(BackendStats {
            prompt_tokens: req.prompt_tokens.len(),
            completion_tokens,
            prompt_secs,
            decode_secs: t_dec.elapsed().as_secs_f64(),
            stopped_on_eos,
            stopped_on_cancel,
            stopped_on_callback,
            cached_tokens: outcome.reused_tokens,
            ..Default::default()
        })
    }
}

impl Drop for NanoChatBackend {
    fn drop(&mut self) {
        let _ = self.model.moe.save_counts();
    }
}

impl ChatBackend for NanoChatBackend {
    fn model_info(&self) -> ModelInfo {
        self.info.clone()
    }

    fn tokenize(&self, prompt: &ChatPrompt, add_bos: bool) -> Result<Vec<usize>, String> {
        Ok(prompt.encode(&self.tokenizer, add_bos))
    }

    fn control_token_ids(&self) -> ControlTokenIds {
        ControlTokenIds::from_tokenizer(&self.tokenizer)
    }

    fn generate(
        &mut self,
        req: &BackendRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(usize, &[u8]) -> Result<BackendStepControl, String>,
    ) -> Result<BackendStats, String> {
        if cancel.load(Ordering::Relaxed) {
            return Ok(BackendStats {
                prompt_tokens: req.prompt_tokens.len(),
                stopped_on_cancel: true,
                ..Default::default()
            });
        }

        self.stream.sync()?;
        if self.cache.is_some() {
            return self.generate_cached(req, cancel, on_token);
        }
        self.model.reset_state(&self.stream)?;
        if let Some(mtp) = self.model.mtp.as_mut() {
            mtp.reset_cache(&self.stream)?;
        }

        let greedy = req.sampling.is_greedy();
        let mut sampler = TokenSampler::new(req.sampling)?;
        let use_mtp = self.model.mtp.is_some();
        let use_dflash = self.dflash.is_some() && greedy;
        let use_spec = use_mtp || use_dflash;
        let dflash_tap_layers = self
            .dflash
            .as_ref()
            .map(|d| d.model.cfg.target_layers.clone())
            .unwrap_or_default();
        let mtp_prefill = if use_mtp { self.mtp_prefill } else { 0 };
        let mut prompt_hidden = PromptHidden::new(self.model.cfg.n_embd, mtp_prefill);
        let prompt_u32: Vec<u32> = req
            .prompt_tokens
            .iter()
            .map(|&t| u32::try_from(t).map_err(|_| "prompt token id overflows u32"))
            .collect::<Result<_, _>>()?;

        let t_pre = Instant::now();
        let mut first_token: Option<u32> = None;
        let mut last_hidden: Option<Vec<f32>> = None;
        // Batched prompt chunks use the GPU-only grouped MoE path and bypass
        // the overlap ring safely even when `--cpu-experts` is enabled for
        // decode, keeping multi-thousand-token agent prompts fast.
        let batch_prompt = req.prompt_tokens.len() > 100 && !self.no_prefill_batch;

        if batch_prompt {
            let n_chunks = req.prompt_tokens.len().div_ceil(self.prefill_chunk);
            let dflash_from = self
                .dflash
                .as_ref()
                .map_or(0, |d| d.first_needed_pos(prompt_u32.len()));
            for (ci, part) in prompt_u32.chunks(self.prefill_chunk).enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(BackendStats {
                        prompt_tokens: req.prompt_tokens.len(),
                        prompt_secs: t_pre.elapsed().as_secs_f64(),
                        stopped_on_cancel: true,
                        ..Default::default()
                    });
                }
                let last = ci + 1 == n_chunks;
                let want_logits = last && !greedy;
                let want_next = last && greedy;
                let tail_rows = prompt_hidden.wanted(
                    ci * self.prefill_chunk,
                    part.len(),
                    prompt_u32.len(),
                );
                let pos0 = self.model.state.pos;
                let (step, tail, taps) = if use_dflash && pos0 + part.len() > dflash_from {
                    let (step, tail, taps) = self.model.forward_prompt_chunk_with_taps(
                        part,
                        want_logits,
                        want_next,
                        false,
                        tail_rows,
                        &dflash_tap_layers,
                        &self.stream,
                    )?;
                    (step, tail, Some(taps))
                } else {
                    let (step, tail) = self.model.forward_prompt_chunk_with_hidden_tail(
                        part,
                        want_logits,
                        want_next,
                        false,
                        tail_rows,
                        &self.stream,
                    )?;
                    (step, tail, None)
                };
                if let (Some(df), Some(taps)) = (self.dflash.as_mut(), taps.as_ref()) {
                    df.ingest_host(taps, part.len(), pos0, &self.stream)?;
                }
                prompt_hidden.push(&tail);
                if last {
                    first_token = if greedy {
                        step.next_token
                    } else {
                        let logits = step.logits.as_deref().ok_or("prefill returned no logits")?;
                        Some(sampler.sample_logits(logits)?)
                    };
                    last_hidden = step.hidden;
                }
            }
        } else {
            for (i, &tok_u32) in prompt_u32.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(BackendStats {
                        prompt_tokens: req.prompt_tokens.len(),
                        prompt_secs: t_pre.elapsed().as_secs_f64(),
                        stopped_on_cancel: true,
                        ..Default::default()
                    });
                }
                let last = i + 1 == prompt_u32.len();
                let want_logits = last && !greedy;
                let want_next = last && greedy;
                let want_hidden = use_mtp && (last || mtp_prefill > 0);
                let pos0 = self.model.state.pos;
                let step = if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
                    let step = self.model.forward_token_with_taps(
                        tok_u32,
                        want_logits,
                        want_next,
                        want_hidden,
                        false,
                        &mut df.taps,
                        &dflash_tap_layers,
                        &self.stream,
                    )?;
                    df.model
                        .ingest_taps(&df.taps, 1, pos0, &mut df.state, &self.stream)?;
                    step
                } else if want_hidden {
                    self.model.forward_token_hidden(
                        tok_u32,
                        want_logits,
                        want_next,
                        false,
                        &self.stream,
                    )?
                } else {
                    self.model.forward_token(
                        tok_u32,
                        want_logits,
                        want_next,
                        false,
                        &self.stream,
                    )?
                };
                if want_hidden {
                    if let Some(h) = step.hidden.as_ref() {
                        prompt_hidden.push(h);
                    }
                }
                if last {
                    first_token = if greedy {
                        step.next_token
                    } else {
                        let logits = step.logits.as_deref().ok_or("prefill returned no logits")?;
                        Some(sampler.sample_logits(logits)?)
                    };
                    last_hidden = step.hidden;
                }
            }
        }

        let _ = self.model.moe.prompt_boundary(&self.stream)?;

        prompt_hidden.prefill(&mut self.model, &prompt_u32, &self.stream)?;
        self.model.moe.set_answer_phase(true);

        let prompt_secs = t_pre.elapsed().as_secs_f64();
        let mut current = first_token.ok_or("prompt produced no next token")? as usize;

        let t_dec = Instant::now();
        let mut completion_tokens = 0usize;
        let mut stopped_on_eos = false;
        let mut stopped_on_cancel = false;
        let mut stopped_on_callback = false;

        if use_spec {
            let hidden = last_hidden.or_else(|| prompt_hidden.last());
            let hidden = if use_dflash {
                hidden.unwrap_or_else(|| vec![0.0; self.model.cfg.n_embd])
            } else {
                hidden.ok_or("MTP drafting needs prompt hidden state")?
            };
            let mut spec = SpecSession::new(self.spec.clone(), &req.prompt_tokens, hidden)?
                .with_widths(self.widths.take())
                .with_files(self.files.prepare(&req.prompt_tokens, &self.tokenizer));
            'answer: while completion_tokens < req.max_tokens {
                if cancel.load(Ordering::Relaxed) {
                    stopped_on_cancel = true;
                    break;
                }
                if !req.ignore_eos && self.tokenizer.is_stop_token(current) {
                    stopped_on_eos = true;
                    break;
                }
                let round = if use_dflash {
                    spec.step_dflash_greedy(
                        &mut self.model,
                        self.dflash.as_mut().ok_or("DFlash model is missing")?,
                        u32::try_from(current)
                            .map_err(|_| "token id overflows u32")?,
                        req.max_tokens - completion_tokens,
                        &self.stream,
                    )?
                } else {
                    spec.step(
                        &mut self.model,
                        u32::try_from(current)
                            .map_err(|_| "token id overflows u32")?,
                        req.max_tokens - completion_tokens,
                        (!greedy).then_some(&mut sampler),
                        &self.stream,
                    )?
                };
                for (i, &tok) in round.tokens.iter().enumerate() {
                    let tok = tok as usize;
                    if i > 0 && !req.ignore_eos && self.tokenizer.is_stop_token(tok) {
                        stopped_on_eos = true;
                        break 'answer;
                    }
                    completion_tokens += 1;
                    let bytes = self.tokenizer.decode_token_bytes(tok);
                    if on_token(tok, &bytes)? == BackendStepControl::Stop {
                        stopped_on_callback = true;
                        break 'answer;
                    }
                }
                match round.next {
                    Some(next) => current = next as usize,
                    None => break,
                }
            }
            let secs = t_dec.elapsed().as_secs_f64();
            eprintln!(
                "[swik serve] {}: {completion_tokens} tokens, {:.1} tok/s",
                spec.stats.summary(),
                completion_tokens as f64 / secs.max(1e-9)
            );
            self.widths = spec.into_widths();
            if let Some(line) = self.model.moe.warehouse.read_ahead_summary() {
                eprintln!("[swik serve] {line}");
            }
        } else {
            while completion_tokens < req.max_tokens {
                if cancel.load(Ordering::Relaxed) {
                    stopped_on_cancel = true;
                    break;
                }
                if !req.ignore_eos && self.tokenizer.is_stop_token(current) {
                    stopped_on_eos = true;
                    break;
                }
                completion_tokens += 1;
                let bytes = self.tokenizer.decode_token_bytes(current);
                if on_token(current, &bytes)? == BackendStepControl::Stop {
                    stopped_on_callback = true;
                    break;
                }
                if completion_tokens >= req.max_tokens || cancel.load(Ordering::Relaxed) {
                    if cancel.load(Ordering::Relaxed) {
                        stopped_on_cancel = true;
                    }
                    break;
                }
                let tok_u32 = u32::try_from(current).map_err(|_| "token id overflows u32")?;
                let step = self.model.forward_token(
                    tok_u32,
                    !greedy,
                    greedy,
                    false,
                    &self.stream,
                )?;
                current = if greedy {
                    step.next_token.ok_or("decode produced no next token")? as usize
                } else {
                    let logits = step.logits.as_deref().ok_or("decode returned no logits")?;
                    sampler.sample_logits(logits)? as usize
                };
            }
        }

        Ok(BackendStats {
            prompt_tokens: req.prompt_tokens.len(),
            completion_tokens,
            prompt_secs,
            decode_secs: t_dec.elapsed().as_secs_f64(),
            stopped_on_eos,
            stopped_on_cancel,
            stopped_on_callback,
            ..Default::default()
        })
    }
}

fn build_warehouse_config(
    cfg: &NanoBackendConfig,
    cpu: &NanoCpuModel,
) -> Result<WarehouseConfig, String> {
    let cache = load_cache(&default_cache_path()).0;
    let startup = cache.as_ref().and_then(|c| c.startup.as_ref());
    let ram_info = crate::probe::system::ram_info();
    let (ram_low_water_bytes, ram_target_bytes) = default_ram_pressure_thresholds();

    let pinned_ram = cfg
        .pinned_ram
        .unwrap_or_else(|| startup.map(|s| s.pin_ram).unwrap_or(false));

    let mut ram_limit_bytes = match cfg.ram_experts_gib {
        Some(gib) if !gib.is_finite() || gib < 0.0 => {
            return Err(format!("invalid --ram-experts-gib: {gib}"));
        }
        Some(gib) => (gib * GIB as f64).round() as u64,
        None => {
            let layout = NanoLayout::from_gguf(&cpu.gguf)?;
            default_ram_expert_limit(
                ram_info.available_bytes,
                layout.expert_total_bytes,
            )
        }
    };
    if prompt_cache_effective(cfg) {
        ram_limit_bytes = ram_limit_bytes.saturating_sub(cfg.prompt_cache.ram_limit_bytes);
    }

    let counts = cfg.counts_file.as_ref().map(|path| CountsConfig {
        path: path.clone(),
        default_path: cfg
            .default_counts
            .clone()
            .or_else(|| Some(PathBuf::from("benchmarks/expert_usage/default_counts.json"))),
        warm_start: cfg.warm_start,
    });

    Ok(WarehouseConfig {
        ram_limit_bytes,
        pinned_ram,
        direct_io: cfg.direct_io,
        dry_run: false,
        cpu_copies: cfg.cpu_copies,
        preload_all_ram: cfg.preload_ram,
        ram_low_water_bytes,
        ram_target_bytes,
        psi_some_limit_pct: 10.0,
        replace: cfg.replace,
        freeze_placement: cfg.freeze_placement,
        slot_rebalance: cfg.slot_rebalance,
        counts,
        kv_share: None,
    })
}

/// Whether the prompt cache can run with the requested drafting setup.
fn prompt_cache_effective(cfg: &NanoBackendConfig) -> bool {
    cfg.prompt_cache.enabled
        && !(cfg.mtp_model.is_some() && cfg.mtp_enabled)
        && !(cfg.spec.dflash && cfg.dflash_model.is_some())
}

fn configure_cpu_experts(
    cfg: &NanoBackendConfig,
    model: &mut NanoFullModel,
    stream: &GpuStream,
) -> Result<(), String> {
    if !cfg.cpu_experts {
        return Ok(());
    }
    let cache = load_cache(&default_cache_path()).0;
    let startup = cache.as_ref().and_then(|c| c.startup.as_ref());
    let kernel_name = cfg
        .cpu_kernel
        .clone()
        .or_else(|| startup.map(|s| s.cpu_kernel.clone()))
        .unwrap_or_else(|| CpuKernel::fastest_available().name().to_string());
    let kernel = CpuKernel::parse(&kernel_name)
        .ok_or_else(|| format!("unknown CPU kernel {kernel_name:?}"))?;
    if !kernel.available() {
        return Err(format!("CPU kernel {} is not available on this CPU", kernel.name()));
    }
    let threads = cfg
        .cpu_threads
        .or_else(|| startup.map(|s| s.cpu_threads))
        .unwrap_or_else(|| {
            let info = crate::probe::system::cpu_info();
            info.physical_cores.saturating_sub(1).max(1)
        })
        .max(1);

    let (pcie_share, pcie_fixed) = if let Some(pct) = cfg.pcie_share {
        (pct.clamp(0.0, 100.0).round() as u32, true)
    } else if let Some(pct) = cfg.pcie_initial {
        (pct.clamp(0.0, 100.0).round() as u32, false)
    } else {
        (startup.map(|s| s.pcie_share_pct).unwrap_or(15), false)
    };

    let checked = model.moe.validate_cpu_activation(stream)?;
    eprintln!("[swik serve] CPU activation parity check: {checked} inputs match GPU");
    model
        .moe
        .configure_cpu_experts(kernel, threads, pcie_share, pcie_fixed, false)?;
    Ok(())
}

fn load_optional_mtp(
    cfg: &NanoBackendConfig,
    cpu: &NanoCpuModel,
    ctx_size: usize,
    stream: &GpuStream,
) -> Result<Option<NanoMtpModel>, String> {
    let Some(path) = cfg.mtp_model.clone().filter(|_| cfg.mtp_enabled) else {
        return Ok(None);
    };
    let source = MtpSource {
        path,
        experts: cfg.mtp_experts,
        kv_tokens: cfg.mtp_kv.max(1),
        expert_ids: cfg.mtp_expert_ids.clone(),
        counts: cfg.mtp_counts.clone(),
        own_embedding: cfg.mtp_own_head,
        own_output: cfg.mtp_own_head,
        calibration: false,
    };
    source
        .load(cpu, cfg.expert_slots, ctx_size, cfg.device, stream, &|line| {
            eprintln!("{line}")
        })
        .map(Some)
}
