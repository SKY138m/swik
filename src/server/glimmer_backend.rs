//! Glimmer 1.5 [`ChatBackend`], with optional DFlash-2 drafting.
//!
//! One conversation's KV cache is kept between requests: the part of the new
//! prompt that matches the cached tokens is not read again.
//!
//! Sliding-window layers keep only a ring over the window.  To allow a rewind
//! further than the ring reaches (a client that drops the last reply's
//! reasoning), the rings are copied to host memory at the end of each prompt.
//! The draft model's KV is a ring of its own, with as much room to rewind.
//!
//! The model, its GGUF and the GPU stream are leaked on load; the server holds
//! them until the process exits.

use std::path::PathBuf;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::dflash::{DFlashModel, DFlashState};
use crate::engine::{greedy_decode, spec_decode, Model, Out, Select};
use crate::gguf::GgufFile;
use crate::glimmer_gpu::{GlimmerGpuModel, GlimmerGpuState, GlimmerGpuSession, GlimmerGpuWorkspace, KvFormat};
use crate::glimmer_model::GlimmerModel;
use crate::glimmer_spec::{DFlashRuntime, GlimmerDrafter};
use crate::gpu::{self, DeviceBuf, GpuStream};
use crate::sampling::{SamplingParams, TokenSampler};
use crate::server::engine::{
    BackendRequest, BackendStats, BackendStepControl, ChatBackend, Dialect, ModelInfo,
};
use crate::server::parser::ControlTokenIds;
use crate::server::template::{ChatPrompt, ReasoningEffort};
use crate::tokenizer::Tokenizer;

/// Spare KV positions that hold the draft tree past the last accepted token.
const DRAFT_ROOM: usize = 32;

#[derive(Clone, Debug)]
pub struct GlimmerBackendConfig {
    pub model_path: PathBuf,
    pub served_model_name: Option<String>,
    pub device: i32,
    /// `None` takes as much context as fits in free VRAM.
    pub ctx_size: Option<usize>,
    pub prefill_chunk: usize,
    /// KV format of the global-attention layers.
    pub kv: KvFormat,
    pub draft: Option<PathBuf>,
    pub draft_k: usize,
    pub use_suffix: bool,
    pub no_tree: bool,
    pub default_sampling: SamplingParams,
    pub default_reasoning_effort: ReasoningEffort,
}

/// Sliding-window rings as they were at the end of a prompt.
struct Checkpoint {
    tokens: Vec<usize>,
    rings: Vec<Vec<f32>>,
    draft_ring: Vec<Vec<f32>>,
    high_water: usize,
}

pub struct GlimmerChatBackend {
    info: ModelInfo,
    tokenizer: Tokenizer,
    engine: GlimmerModel<'static, 'static>,
    session: GlimmerGpuSession,
    dflash: Option<DFlashRuntime>,
    /// Tokens whose KV (target and draft) is at positions `0..cached.len()`.
    cached: Vec<usize>,
    checkpoint: Option<Checkpoint>,
    /// End of the newest position ever written to the rings.
    high_water: usize,
    /// Allocated positions, [`DRAFT_ROOM`] more than the advertised context.
    ctx: usize,
    chunk: usize,
    draft_k: usize,
    use_suffix: bool,
    no_tree: bool,
}

impl GlimmerChatBackend {
    pub fn load(cfg: &GlimmerBackendConfig) -> Result<Self, String> {
        if cfg.prefill_chunk == 0 {
            return Err("--prefill-chunk must be >= 1".into());
        }
        let dev = gpu::init_device(cfg.device)?;
        let stream: &'static GpuStream = Box::leak(Box::new(GpuStream::new()?));
        let t_load = Instant::now();
        let gguf: &'static GgufFile = Box::leak(Box::new(GgufFile::open(&cfg.model_path)?));
        let tokenizer = Tokenizer::from_gguf(gguf)?;
        let use_tile16 = cfg.draft.is_some() || cfg.use_suffix;
        let model: &'static GlimmerGpuModel<'static> = Box::leak(Box::new(
            GlimmerGpuModel::load_with_tile16(gguf, use_tile16, stream)?,
        ));
        let chunk = cfg.prefill_chunk.max(32);
        // The draft model is loaded first: the context is sized from what is left.
        let draft = match cfg.draft {
            Some(ref path) => {
                let g = GgufFile::open(path)?;
                Some(DFlashModel::load(&g, model, stream)?)
            }
            None => None,
        };

        let kv_dim = model.cfg.n_head_kv * model.cfg.head_dim;
        let n_swa = model.cfg.sw_pattern.iter().filter(|&&swa| swa).count();
        let n_global = model.cfg.n_layer - n_swa;
        let ring = GlimmerGpuSession::ring_positions(&model.cfg, chunk);
        let ring_bytes = n_swa * 2 * KvFormat::F32.bytes(kv_dim) * ring;
        let token_bytes = n_global * 2 * cfg.kv.bytes(kv_dim);
        let spare = ring - model.cfg.swa_window;
        let model_ctx = gguf.get_usize("muse-glimmer.context_length").unwrap_or(usize::MAX / 2);
        let max_ctx = model_ctx + DRAFT_ROOM;
        let ctx = match cfg.ctx_size {
            Some(c) => c.min(model_ctx) + DRAFT_ROOM,
            None => {
                let free = gpu::free_mem_bytes(cfg.device)?;
                let scratch = {
                    let _state = GlimmerGpuState::new(&model.cfg, 1, chunk)?;
                    let _draft = match draft {
                        Some(ref df) => {
                            let taps = chunk * df.cfg.target_layers.len() * model.cfg.n_embd;
                            Some((
                                DFlashState::new_ring(&df.cfg, spare)?,
                                DeviceBuf::<f32>::alloc(taps)?,
                            ))
                        }
                        None => None,
                    };
                    free.saturating_sub(gpu::free_mem_bytes(cfg.device)?)
                };
                // 512 MiB stays free for the desktop, 256 MiB for the runtime.
                const RESERVE: usize = 768 << 20;
                (free.saturating_sub(scratch + ring_bytes + RESERVE) / token_bytes).min(max_ctx)
            }
        };
        if ctx < 64 + DRAFT_ROOM {
            return Err(format!("context of {ctx} tokens is too small"));
        }

        let mut dflash = match draft {
            Some(df) => {
                let state = DFlashState::new_ring(&df.cfg, spare)?;
                let taps = DeviceBuf::<f32>::alloc(chunk * df.cfg.target_layers.len() * model.cfg.n_embd)?;
                Some(DFlashRuntime { model: df, state, taps })
            }
            None => None,
        };
        let workspace = GlimmerGpuWorkspace::new(&model.cfg, chunk)?;
        let mut engine = GlimmerModel::new(model, stream, chunk, workspace);
        let mut session = GlimmerGpuSession::new_compact(&model.cfg, ctx, cfg.kv, chunk)?;
        engine.prepare(&mut session, dflash.as_mut())?;

        let model_id = cfg
            .served_model_name
            .clone()
            .or_else(|| {
                gguf.metadata
                    .get("general.basename")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "muse-glimmer".into());

        eprintln!(
            "[swik serve] {} ({}) loaded {} in {:.2}s | ctx={} kv={:?} draft={} suffix={} free={:.2} GiB",
            dev.name,
            dev.arch,
            model_id,
            t_load.elapsed().as_secs_f64(),
            ctx - DRAFT_ROOM,
            cfg.kv,
            if dflash.is_some() { "dflash" } else { "off" },
            cfg.use_suffix,
            gpu::free_mem_bytes(cfg.device).unwrap_or(0) as f64 / (1u64 << 30) as f64
        );

        Ok(Self {
            info: ModelInfo {
                id: model_id,
                context_length: ctx - DRAFT_ROOM,
                created: ModelInfo::now_unix(),
                default_sampling: cfg.default_sampling,
                default_reasoning_effort: cfg.default_reasoning_effort,
                dialect: Dialect::Glimmer,
            },
            tokenizer,
            engine,
            session,
            dflash,
            cached: Vec::new(),
            checkpoint: None,
            high_water: 0,
            ctx,
            chunk,
            draft_k: cfg.draft_k,
            use_suffix: cfg.use_suffix,
            no_tree: cfg.no_tree,
        })
    }

    /// Whether the rings still hold the window a resume at `pos` needs, given
    /// that positions up to `high_water` have been written.
    fn ring_holds(&self, pos: usize, high_water: usize) -> bool {
        let Some(limit) = self.session.rewind_limit(&self.engine.model.cfg) else {
            return true;
        };
        let window = self.engine.model.cfg.swa_window;
        let cap = limit + window - 1;
        (pos + 1).saturating_sub(window) >= high_water.saturating_sub(cap)
    }

    /// How much of `prompt` need not be read again, restoring the ring
    /// checkpoint when the rings moved too far ahead.
    fn reuse_cache(&mut self, cached: &[usize], prompt: &[usize]) -> Result<usize, String> {
        let common = |a: &[usize]| a.iter().zip(prompt).take_while(|(x, y)| x == y).count();
        // Always read at least the last prompt token again.
        let reuse = common(cached).min(prompt.len().saturating_sub(1));
        if self.ring_holds(reuse, self.high_water) {
            if reuse == 0 {
                self.high_water = 0;
            }
            return Ok(reuse);
        }
        if let Some(cp) = self.checkpoint.as_ref() {
            let back = reuse.min(common(&cp.tokens));
            if self.ring_holds(back, cp.high_water) {
                self.session.load_rings(&cp.rings, self.engine.stream)?;
                if let Some(df) = self.dflash.as_mut() {
                    df.state.load_ring(&cp.draft_ring, self.engine.stream)?;
                }
                self.high_water = cp.high_water;
                return Ok(back);
            }
        }
        self.high_water = 0;
        Ok(0)
    }

    /// Read `prompt[from..]`.  Returns the greedy next token and how many
    /// tokens are now cached, which is short of the prompt only on cancel.
    fn prefill(
        &mut self,
        prompt: &[usize],
        from: usize,
        cancel: &AtomicBool,
    ) -> Result<(Option<usize>, usize), String> {
        let mut pos = from;
        let mut next = None;
        while pos < prompt.len() {
            if cancel.load(Ordering::Relaxed) {
                return Ok((None, pos));
            }
            let end = (pos + self.chunk).min(prompt.len());
            let last = end == prompt.len();
            if let Some(df) = self.dflash.as_mut() {
                let layers = df.model.cfg.target_layers.clone();
                next = self.engine.forward_chunk(
                    &mut self.session,
                    &prompt[pos..end],
                    pos,
                    last,
                    None,
                    Some((&mut df.taps, &layers)),
                )?;
                df.model
                    .ingest_taps(&df.taps, end - pos, pos, &mut df.state, self.engine.stream)?;
            } else {
                next = self.engine.forward_chunk(
                    &mut self.session,
                    &prompt[pos..end],
                    pos,
                    last,
                    None,
                    None,
                )?;
            }
            pos = end;
            self.session.pos = pos;
        }
        Ok((next, pos))
    }
}

impl ChatBackend for GlimmerChatBackend {
    fn model_info(&self) -> ModelInfo {
        self.info.clone()
    }

    fn tokenize(&self, prompt: &ChatPrompt, add_bos: bool) -> Result<Vec<usize>, String> {
        Ok(prompt.encode(&self.tokenizer, add_bos))
    }

    /// None: `GlimmerOutputParser` knows its tags by their bytes.
    fn control_token_ids(&self) -> ControlTokenIds {
        ControlTokenIds::default()
    }

    fn generate(
        &mut self,
        req: &BackendRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(usize, &[u8]) -> Result<BackendStepControl, String>,
    ) -> Result<BackendStats, String> {
        let prompt = &req.prompt_tokens;
        let mut stats = BackendStats {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        if cancel.load(Ordering::Relaxed) {
            stats.stopped_on_cancel = true;
            return Ok(stats);
        }
        let greedy = req.sampling.is_greedy();
        let mut sampler = TokenSampler::new(req.sampling)?;

        // Taking `cached` means an error below leaves the cache empty.
        let mut cached = std::mem::take(&mut self.cached);
        if let Some(df) = self.dflash.as_mut() {
            df.state.forget_round();
        }
        let reuse = self.reuse_cache(&cached, prompt)?;
        stats.cached_tokens = reuse;
        self.session.pos = reuse;

        let t_pre = Instant::now();
        let first = if greedy {
            let (next, done) = self.prefill(prompt, reuse, cancel)?;
            if done < prompt.len() {
                cached = prompt[..done].to_vec();
                None
            } else {
                Some(next.ok_or("prefill produced no next token")?)
            }
        } else {
            // Read all but the last token, then the last one with logits.
            let head = &prompt[..prompt.len() - 1];
            let done = if head.len() > reuse {
                self.prefill(head, reuse, cancel)?.1
            } else {
                reuse
            };
            if done < head.len() {
                cached = prompt[..done].to_vec();
                None
            } else {
                let last = prompt[prompt.len() - 1];
                if self.dflash.is_some() {
                    // Feed the draft cache the last token too.
                    self.prefill(prompt, done, cancel)?;
                    self.session.pos = done;
                }
                let next = self.engine.decode(&mut self.session, last, Select::Logits)?;
                let Out::Logits(logits) = next else {
                    return Err("model returned no logits".into());
                };
                Some(sampler.sample_logits(&logits)? as usize)
            }
        };
        // The draft model reads 16 tokens at a time and a check of a draft writes 16
        // rows, so up to `DRAFT_ROOM` positions after the last token are written too.
        self.high_water = self.high_water.max(self.session.pos + DRAFT_ROOM);
        if first.is_some() && self.session.rewind_limit(&self.engine.model.cfg).is_some() {
            self.checkpoint = Some(Checkpoint {
                tokens: prompt.clone(),
                rings: self.session.save_rings(self.engine.stream)?,
                draft_ring: match self.dflash.as_ref() {
                    Some(df) => df.state.save_ring(self.engine.stream)?,
                    None => Vec::new(),
                },
                high_water: self.high_water,
            });
        }
        stats.prompt_secs = t_pre.elapsed().as_secs_f64();
        let Some(first) = first else {
            self.cached = cached;
            stats.stopped_on_cancel = true;
            return Ok(stats);
        };

        let t_dec = Instant::now();
        let max_tokens = req
            .max_tokens
            .min(self.ctx.saturating_sub(prompt.len() + DRAFT_ROOM));
        let halt = Cell::new(false);
        let mut sent = 0usize;
        let mut failed: Option<String> = None;
        let mut on_eos = false;
        let mut on_cancel = false;
        let mut on_callback = false;
        let tokenizer = &self.tokenizer;
        let ignore_eos = req.ignore_eos;
        let mut emit = |t: usize| {
            if halt.get() {
                return;
            }
            if cancel.load(Ordering::Relaxed) {
                on_cancel = true;
                halt.set(true);
            } else if !ignore_eos && tokenizer.is_stop_token(t) {
                on_eos = true;
                halt.set(true);
            } else {
                sent += 1;
                match on_token(t, &tokenizer.decode_token_bytes(t)) {
                    Ok(BackendStepControl::Continue) => {}
                    Ok(BackendStepControl::Stop) => {
                        on_callback = true;
                        halt.set(true);
                    }
                    Err(e) => {
                        failed = Some(e);
                        halt.set(true);
                    }
                }
            }
        };

        // Tokens after the prompt whose KV was written.
        let mut generated = vec![first];
        if max_tokens > 0 {
            emit(first);
        }
        if !halt.get() && max_tokens > 1 {
            if !greedy {
                // Drafting is greedy only.  The draft cache stops at the prompt.
                let mut cur = first;
                for _ in 1..max_tokens {
                    let Out::Logits(logits) =
                        self.engine.decode(&mut self.session, cur, Select::Logits)?
                    else {
                        return Err("model returned no logits".into());
                    };
                    cur = sampler.sample_logits(&logits)? as usize;
                    generated.push(cur);
                    emit(cur);
                    if halt.get() {
                        break;
                    }
                }
            } else if self.dflash.is_some() || self.use_suffix {
                let mut drafter = GlimmerDrafter::new(
                    prompt,
                    self.use_suffix,
                    self.dflash.take(),
                    None,
                    false,
                );
                let result = spec_decode(
                    &mut self.engine,
                    &mut self.session,
                    &mut drafter,
                    first,
                    max_tokens,
                    self.draft_k,
                    self.no_tree,
                    |_| halt.get(),
                    &mut emit,
                );
                let flushed = drafter.flush(self.engine.stream);
                self.dflash = drafter.take_dflash();
                let (tokens, spec) = result?;
                flushed?;
                generated = tokens;
                stats.drafted = spec.drafted;
                stats.accepted = spec.accepted;
            } else {
                generated = greedy_decode(
                    &mut self.engine,
                    &mut self.session,
                    first,
                    max_tokens,
                    |_| halt.get(),
                    &mut emit,
                )?;
            }
        }
        stats.decode_secs = t_dec.elapsed().as_secs_f64();
        if let Some(e) = failed {
            return Err(e);
        }

        let mut kept = prompt.clone();
        if greedy || self.dflash.is_none() {
            kept.extend_from_slice(&generated);
        }
        kept.truncate(self.session.pos);
        self.high_water = self.high_water.max(self.session.pos + DRAFT_ROOM);
        self.cached = kept;

        stats.completion_tokens = sent;
        stats.stopped_on_eos = on_eos;
        stats.stopped_on_cancel = on_cancel;
        stats.stopped_on_callback = on_callback;
        Ok(stats)
    }
}
