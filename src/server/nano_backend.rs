//! Real GPU backend wrapping [`NanoFullModel`] (and optional MTP drafting)
//! behind the protocol-independent [`ChatBackend`] trait.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::dflash::SuffixDrafter;
use crate::gpu::{self, GpuStream};
use crate::nano::cpu::NanoCpuModel;
use crate::nano::expert::CpuKernel;
use crate::nano::layout::NanoLayout;
use crate::nano_full::NanoFullModel;
use crate::nano_mtp::{MtpLoadOptions, NanoMtpModel};
use crate::probe::{default_cache_path, load_cache};
use crate::sampling::{argmax_logits, SamplingParams, TokenSampler};
use crate::server::engine::{
    BackendRequest, BackendStats, BackendStepControl, ChatBackend, ModelInfo,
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
    pub counts_file: Option<PathBuf>,
    pub default_counts: Option<PathBuf>,
    pub warm_start: bool,
    pub mtp_model: Option<PathBuf>,
    pub mtp_draft: usize,
    pub mtp_experts: usize,
    pub mtp_counts: Option<PathBuf>,
    pub mtp_expert_ids: Option<Vec<u32>>,
    pub mtp_kv: usize,
    pub mtp_prefill: usize,
    pub mtp_own_head: bool,
    pub mtp_suffix: bool,
    pub default_sampling: SamplingParams,
    pub default_reasoning_effort: ReasoningEffort,
}

/// GPU-backed Mistral 5 Nano [`ChatBackend`].
pub struct NanoChatBackend {
    info: ModelInfo,
    model: NanoFullModel,
    tokenizer: Tokenizer,
    stream: GpuStream,
    prefill_chunk: usize,
    no_prefill_batch: bool,
    mtp_width: usize,
    mtp_prefill: usize,
    mtp_suffix: bool,
}

impl NanoChatBackend {
    pub fn load(cfg: &NanoBackendConfig) -> Result<Self, String> {
        if cfg.freeze_placement && !cfg.cpu_experts {
            return Err("--freeze-placement requires --cpu-experts".into());
        }
        if cfg.mtp_draft > 3 {
            return Err("--mtp-draft must be 0..=3".into());
        }
        if cfg.prefill_chunk == 0 {
            return Err("--prefill-chunk must be >= 1".into());
        }

        let dev = gpu::init_device(cfg.device)?;
        let stream = GpuStream::new()?;
        let t_load = Instant::now();
        let cpu = NanoCpuModel::open(&cfg.model_path)?;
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
        let mtp = load_optional_mtp(cfg, &stream)?;
        let mut model = NanoFullModel::from_cpu_with_mtp(
            cpu,
            cfg.expert_slots,
            ctx_size,
            warehouse_cfg,
            mtp,
            &stream,
        )?;
        configure_cpu_experts(cfg, &mut model, &stream)?;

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
        };

        Ok(Self {
            info,
            model,
            tokenizer,
            stream,
            prefill_chunk: cfg.prefill_chunk,
            no_prefill_batch: cfg.no_prefill_batch,
            mtp_width: if cfg.mtp_model.is_some() {
                cfg.mtp_draft
            } else {
                0
            },
            mtp_prefill: cfg.mtp_prefill,
            mtp_suffix: cfg.mtp_suffix,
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
        self.model.reset_state(&self.stream)?;
        if let Some(mtp) = self.model.mtp.as_mut() {
            mtp.reset_cache(&self.stream)?;
        }

        let greedy = req.sampling.is_greedy();
        let mut sampler = TokenSampler::new(req.sampling)?;
        let use_mtp = greedy && self.model.mtp.is_some() && self.mtp_width > 0;
        let mtp_prompt_hidden = use_mtp && self.mtp_prefill > 0;
        let max_prompt_hidden_rows = self.mtp_prefill + 1;

        let t_pre = Instant::now();
        let mut first_token: Option<u32> = None;
        let mut last_hidden: Option<Vec<f32>> = None;
        let mut prompt_hidden_rows: Vec<f32> = Vec::new();
        // Batched prompt chunks use the GPU-only grouped MoE path and bypass
        // the overlap ring safely even when `--cpu-experts` is enabled for
        // decode, keeping multi-thousand-token agent prompts fast.
        let batch_prompt = req.prompt_tokens.len() > 100 && !self.no_prefill_batch;

        if batch_prompt {
            let n_chunks = req.prompt_tokens.len().div_ceil(self.prefill_chunk);
            for (ci, part) in req.prompt_tokens.chunks(self.prefill_chunk).enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(BackendStats {
                        prompt_tokens: req.prompt_tokens.len(),
                        prompt_secs: t_pre.elapsed().as_secs_f64(),
                        stopped_on_cancel: true,
                        ..Default::default()
                    });
                }
                let last = ci + 1 == n_chunks;
                let part_u32: Vec<u32> = part
                    .iter()
                    .map(|&t| u32::try_from(t).map_err(|_| "prompt token id overflows u32"))
                    .collect::<Result<_, _>>()?;
                let want_logits = last && !greedy;
                let want_next = last && greedy;
                let (step, tail) = if last && mtp_prompt_hidden {
                    let tail_req = (self.mtp_prefill + 1).min(part.len());
                    self.model.forward_prompt_chunk_with_hidden_tail(
                        &part_u32,
                        want_logits,
                        want_next,
                        false,
                        tail_req,
                        &self.stream,
                    )?
                } else {
                    let step = self.model.forward_prompt_chunk(
                        &part_u32,
                        want_logits,
                        want_next,
                        false,
                        &self.stream,
                    )?;
                    (step, Vec::new())
                };
                if !tail.is_empty() {
                    prompt_hidden_rows = tail;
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
        } else {
            for (i, &token) in req.prompt_tokens.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(BackendStats {
                        prompt_tokens: req.prompt_tokens.len(),
                        prompt_secs: t_pre.elapsed().as_secs_f64(),
                        stopped_on_cancel: true,
                        ..Default::default()
                    });
                }
                let last = i + 1 == req.prompt_tokens.len();
                let tok_u32 = u32::try_from(token).map_err(|_| "prompt token id overflows u32")?;
                let want_logits = last && !greedy;
                let want_next = last && greedy;
                let want_hidden = use_mtp && (last || mtp_prompt_hidden);
                let step = if want_hidden {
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
                        prompt_hidden_rows.extend_from_slice(h);
                        let max_elems = max_prompt_hidden_rows * self.model.cfg.n_embd;
                        if prompt_hidden_rows.len() > max_elems {
                            let remove = prompt_hidden_rows.len() - max_elems;
                            prompt_hidden_rows.drain(0..remove);
                        }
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

        if mtp_prompt_hidden {
            let e = self.model.cfg.n_embd;
            let rows = prompt_hidden_rows.len() / e;
            if rows >= 2 {
                let tail_start = req.prompt_tokens.len().saturating_sub(rows);
                let kv_cap = self
                    .model
                    .mtp
                    .as_ref()
                    .map(|m| m.kv_window.saturating_sub(1))
                    .unwrap_or(0);
                let eff = rows.saturating_sub(1).min(self.mtp_prefill).min(kv_cap);
                let tok_start = req.prompt_tokens.len().saturating_sub(eff);
                let NanoFullModel {
                    gpu,
                    cpu,
                    mtp,
                    ..
                } = &mut self.model;
                if let Some(mtp) = mtp.as_mut() {
                    for p in tok_start..req.prompt_tokens.len() {
                        let Some(row) = (p - 1).checked_sub(tail_start) else {
                            continue;
                        };
                        if row + 1 > rows {
                            continue;
                        }
                        let h = &prompt_hidden_rows[row * e..(row + 1) * e];
                        let tok_u32 = u32::try_from(req.prompt_tokens[p])
                            .map_err(|_| "prompt token id overflows u32")?;
                        let _ = mtp.forward_step(gpu, &cpu.gguf, h, tok_u32, false, &self.stream)?;
                    }
                }
            }
        }
        if last_hidden.is_none() && !prompt_hidden_rows.is_empty() {
            let e = self.model.cfg.n_embd;
            let rows = prompt_hidden_rows.len() / e;
            if rows > 0 {
                last_hidden = Some(prompt_hidden_rows[(rows - 1) * e..rows * e].to_vec());
            }
        }

        let prompt_secs = t_pre.elapsed().as_secs_f64();
        let mut current = first_token.ok_or("prompt produced no next token")? as usize;

        let t_dec = Instant::now();
        let mut completion_tokens = 0usize;
        let mut stopped_on_eos = false;
        let mut stopped_on_cancel = false;
        let mut stopped_on_callback = false;

        if use_mtp {
            let mut h_pending = last_hidden.ok_or("MTP drafting needs prompt hidden state")?;
            let mut suffix = if self.mtp_suffix {
                Some(SuffixDrafter::new(&req.prompt_tokens))
            } else {
                None
            };
            let width = self.mtp_width.clamp(1, 3);
            let e = self.model.cfg.n_embd;
            let vocab = self.model.cfg.n_vocab;

            while completion_tokens < req.max_tokens {
                if cancel.load(Ordering::Relaxed) {
                    stopped_on_cancel = true;
                    break;
                }
                if !req.ignore_eos && self.tokenizer.is_stop_token(current) {
                    stopped_on_eos = true;
                    break;
                }
                if let Some(s) = suffix.as_mut() {
                    s.push(current, true);
                }

                let rem = req.max_tokens - completion_tokens;
                let round_w = width.min(rem.saturating_sub(1));
                if round_w == 0 {
                    completion_tokens += 1;
                    let bytes = self.tokenizer.decode_token_bytes(current);
                    if on_token(current, &bytes)? == BackendStepControl::Stop {
                        stopped_on_callback = true;
                    }
                    break;
                }

                let start_cache = {
                    let mtp = self.model.mtp.as_mut().ok_or("MTP missing")?;
                    mtp.trim_cache_for(round_w + 1, &self.stream)?;
                    mtp.cache_tokens()
                };

                let mut drafts: Vec<u32> = Vec::with_capacity(round_w);
                let mut suffix_used = false;
                if let Some(s) = suffix.as_ref() {
                    if let Some(stoks) = s.peek_long(round_w, round_w, 8) {
                        if let Ok(conv) = stoks
                            .iter()
                            .map(|&t| u32::try_from(t))
                            .collect::<Result<Vec<_>, _>>()
                        {
                            drafts.extend_from_slice(&conv);
                            suffix_used = true;
                        }
                    }
                }
                if !suffix_used {
                    let mut h_mtp = h_pending.clone();
                    let mut tok_mtp = u32::try_from(current).map_err(|_| "token overflows u32")?;
                    for _ in 0..round_w {
                        let step = {
                            let NanoFullModel {
                                gpu,
                                cpu,
                                mtp,
                                ..
                            } = &mut self.model;
                            let mtp = mtp.as_mut().ok_or("MTP missing")?;
                            mtp.forward_step(gpu, &cpu.gguf, &h_mtp, tok_mtp, false, &self.stream)?
                        };
                        let draft = step.next_token.ok_or("MTP produced no draft token")?;
                        drafts.push(draft);
                        h_mtp = step.hidden;
                        tok_mtp = draft;
                    }
                }

                let mut candidates = Vec::with_capacity(1 + drafts.len());
                candidates.push(u32::try_from(current).map_err(|_| "token overflows u32")?);
                candidates.extend_from_slice(&drafts);
                let mut plan = self.model.forward_verify(&candidates, &self.stream)?;
                let mut accepted_drafts = 0usize;
                for (i, &draft) in drafts.iter().enumerate() {
                    let pred = argmax_logits(&plan.logits[i * vocab..(i + 1) * vocab]);
                    if pred == draft {
                        accepted_drafts += 1;
                    } else {
                        break;
                    }
                }
                let accepted_total = 1 + accepted_drafts;
                let bonus = argmax_logits(
                    &plan.logits[(accepted_total - 1) * vocab..accepted_total * vocab],
                ) as usize;
                self.model
                    .commit_verify(&mut plan, accepted_total, &self.stream)?;

                // Sync MTP KV cache to match the accepted prefix.
                if suffix_used {
                    let NanoFullModel {
                        gpu,
                        cpu,
                        mtp,
                        ..
                    } = &mut self.model;
                    if let Some(mtp) = mtp.as_mut() {
                        let _ = mtp.forward_step(
                            gpu,
                            &cpu.gguf,
                            &h_pending,
                            candidates[0],
                            false,
                            &self.stream,
                        )?;
                        for i in 0..accepted_drafts {
                            let h_row = &plan.hidden[i * e..(i + 1) * e];
                            let _ = mtp.forward_step(
                                gpu,
                                &cpu.gguf,
                                h_row,
                                drafts[i],
                                false,
                                &self.stream,
                            )?;
                        }
                    }
                } else if let Some(mtp) = self.model.mtp.as_mut() {
                    mtp.truncate_cache(start_cache + accepted_total)?;
                }

                // Emit `current` and any accepted draft tokens.
                let mut emit_list = Vec::with_capacity(accepted_total);
                emit_list.push(current);
                for &d in &drafts[..accepted_drafts] {
                    emit_list.push(d as usize);
                }
                let mut stop_now = false;
                for (idx, tok) in emit_list.into_iter().enumerate() {
                    if completion_tokens >= req.max_tokens {
                        stop_now = true;
                        break;
                    }
                    if idx > 0 {
                        if !req.ignore_eos && self.tokenizer.is_stop_token(tok) {
                            stopped_on_eos = true;
                            stop_now = true;
                            break;
                        }
                        if let Some(s) = suffix.as_mut() {
                            s.push(tok, true);
                        }
                    }
                    completion_tokens += 1;
                    let bytes = self.tokenizer.decode_token_bytes(tok);
                    if on_token(tok, &bytes)? == BackendStepControl::Stop {
                        stopped_on_callback = true;
                        stop_now = true;
                        break;
                    }
                }
                if stop_now {
                    break;
                }
                h_pending = plan.hidden[(accepted_total - 1) * e..accepted_total * e].to_vec();
                current = bonus;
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
    let (ram_low_water_bytes, ram_target_bytes) =
        default_ram_pressure_thresholds(ram_info.total_bytes);

    let pinned_ram = cfg
        .pinned_ram
        .unwrap_or_else(|| startup.map(|s| s.pin_ram).unwrap_or(false));

    let ram_limit_bytes = match cfg.ram_experts_gib {
        Some(gib) if !gib.is_finite() || gib < 0.0 => {
            return Err(format!("invalid --ram-experts-gib: {gib}"));
        }
        Some(gib) => (gib * GIB as f64).round() as u64,
        None => {
            let layout = NanoLayout::from_gguf(&cpu.gguf)?;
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
        counts,
        kv_share: None,
    })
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
    stream: &GpuStream,
) -> Result<Option<NanoMtpModel>, String> {
    let Some(ref path) = cfg.mtp_model else {
        return Ok(None);
    };
    if cfg.mtp_draft == 0 {
        return Ok(None);
    }
    let expert_ids = if let Some(ref ids) = cfg.mtp_expert_ids {
        ids.clone()
    } else if cfg.mtp_experts == 512 {
        (0..512u32).collect()
    } else if let Some(ref counts_path) = cfg.mtp_counts {
        load_top_mtp_ids(counts_path, cfg.mtp_experts)?
    } else {
        return Err(format!(
            "--mtp-experts {} requires --mtp-counts PATH or --mtp-expert-ids LIST (or 512)",
            cfg.mtp_experts
        ));
    };
    let opts = MtpLoadOptions {
        expert_ids,
        calibration: false,
        kv_tokens: cfg.mtp_kv.max(1),
        own_embedding: cfg.mtp_own_head,
        own_output: cfg.mtp_own_head,
    };
    let m = NanoMtpModel::from_path(path, opts, stream)?;
    Ok(Some(m))
}

fn load_top_mtp_ids(path: &Path, keep: usize) -> Result<Vec<u32>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let val: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let arr = val
        .get("counts")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{}: missing counts array", path.display()))?;
    let counts: Vec<u64> = arr
        .iter()
        .map(|v| v.as_u64().ok_or_else(|| "invalid MTP count".to_string()))
        .collect::<Result<_, _>>()?;
    let mut order: Vec<u32> = (0..counts.len() as u32).collect();
    order.sort_by(|&a, &b| {
        counts[b as usize]
            .cmp(&counts[a as usize])
            .then_with(|| a.cmp(&b))
    });
    order.truncate(keep);
    Ok(order)
}
