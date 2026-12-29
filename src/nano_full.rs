//! Full NemoChonk (Nano) GPU model.
//!
//! The model runs one token at a time through the 40 layers in the same order
//! as `NanoCpuModel::forward_token`:
//!
//! * read the attention input from the three streams;
//! * for MoE layers, read the pre-attention router/latent shortcut;
//! * run GDP or sparse attention and write the update into the streams;
//! * for dense FFN layers run the Q8_1 dense path, and for MoE layers read the
//!   post-attention FFN input, run the routed/shared expert layer and write the
//!   update back;
//! * read the final streams, run the output layer and sample greedily.
//!
//! Routed experts use the CPU integer rules and per-layer slot address tables
//! through [`crate::nano_moe::NanoMoeModel`].  The remaining projections use
//! the existing Q8_1 GPU path; the KL check reports how much that path
//! contributes relative to llama.cpp.

use std::time::Instant;

use crate::gpu::{self, DeviceBuf, GpuStream};
use crate::nano::config::{KvFormat, NanoConfig, GDP_HOUSEHOLDER_COUNT};
use crate::nano::cpu::NanoCpuModel;
use crate::nano_gdp::{GdpLayerState, NanoGdpModel};
use crate::nano_gpu::{NanoGpuModel, nano_embedding_row};
use crate::nano_moe::{BatchMoeTimings, MoeTimings, NanoMoeModel, OverlapTimings};
use crate::nano_sparse::{NanoSparseModel, SparseKvCache};
use crate::warehouse::WarehouseConfig;

/// Wall-clock breakdown of one token, in seconds.
///
/// The buckets partition the whole token: `other_s` is the residual after the
/// named phases, so the sum equals `total_s` up to floating-point rounding.
/// `router_s` includes the pre-attention shortcut read.  `copy_s` is expert
/// H2D copying plus the address-table update and its synchronization.
/// `experts_s` includes latent down/up, routed expert up/down, combine,
/// routed norm, the shared expert, and the MoE FFN stream read/write.
/// `gdp_s` and `attention_s` include the layer's stream read, mixer and write.
/// `output_s` includes the final stream read, output projection and argmax or
/// logits copy.  Timing mode inserts device synchronization at phase
/// boundaries; without it the buckets are not populated.
#[derive(Clone, Copy, Debug, Default)]
pub struct FullTimings {
    pub gdp_s: f64,
    pub attention_s: f64,
    pub router_s: f64,
    pub copy_s: f64,
    pub experts_s: f64,
    pub output_s: f64,
    pub other_s: f64,
    pub total_s: f64,
    /// CPU/GPU overlap timeline (not part of `accounted()`, which
    /// keeps the original phase buckets disjoint).
    pub overlap: OverlapTimings,
}

impl FullTimings {
    pub fn accounted(&self) -> f64 {
        self.gdp_s
            + self.attention_s
            + self.router_s
            + self.copy_s
            + self.experts_s
            + self.output_s
            + self.other_s
    }

    pub fn add_moe(&mut self, moe: MoeTimings) {
        self.router_s += moe.router_s;
        self.copy_s += moe.copy_s;
        self.experts_s += moe.expert_s;
    }
}

/// One token step result.
pub struct FullStep {
    /// Greedy next token when the caller asked for it.
    pub next_token: Option<u32>,
    /// Vocab logits when the caller asked for them.
    pub logits: Option<Vec<f32>>,
    pub timings: FullTimings,
}

/// Recurrent and KV-cache state of one sequence.
pub struct NanoFullState {
    pub gdp: Vec<Option<GdpLayerState>>,
    pub kv: SparseKvCache,
    pub pos: usize,
}

impl NanoFullState {
    pub fn new(
        cfg: &NanoConfig,
        max_tokens: usize,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        if max_tokens == 0 {
            return Err("max_tokens must be positive".into());
        }
        let h = cfg.ssm_group_count;
        let d = cfg.ssm_state_size;
        let dv = cfg.ssm_inner_size / h;
        let r = GDP_HOUSEHOLDER_COUNT;
        let kernel = cfg.ssm_conv_kernel;
        let channels = h * (d + r * (d + dv));
        let mut gdp = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            if cfg.is_gdp(il) {
                gdp.push(Some(GdpLayerState::new_zeroed(h, kernel, channels, stream)?));
            } else {
                gdp.push(None);
            }
        }
        let kv = SparseKvCache::new(cfg, max_tokens, KvFormat::F16, stream)?;
        Ok(Self { gdp, kv, pos: 0 })
    }
}

/// The complete GPU model and its single-sequence state.
pub struct NanoFullModel {
    pub cfg: NanoConfig,
    /// Owns the mmap'd GGUF used for embeddings and expert copies.
    pub cpu: NanoCpuModel,
    pub gpu: NanoGpuModel,
    pub gdp: NanoGdpModel,
    pub sparse: NanoSparseModel,
    pub moe: NanoMoeModel,
    pub state: NanoFullState,
    max_tokens: usize,
    next_idx_dev: DeviceBuf<i32>,
}

impl NanoFullModel {
    /// Build the full model from an opened CPU model.
    ///
    /// `total_slots` is requested as an even split over the MoE layers; the
    /// MoE builder may lower it if free VRAM is short (leaving a 1 GiB
    /// workspace reserve).  `max_tokens` is the capacity of the KV cache (the
    /// longest sequence this model will run).  `warehouse_config` controls
    /// the RAM limit, pinned chunks and direct reads of the expert warehouse.
    pub fn from_cpu(
        cpu: NanoCpuModel,
        total_slots: usize,
        max_tokens: usize,
        warehouse_config: WarehouseConfig,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let cfg = cpu.cfg.clone();
        let gpu = NanoGpuModel::from_cpu(&cpu, stream)?;
        let gdp = NanoGdpModel::from_cpu(&cpu, stream)?;
        let sparse = NanoSparseModel::from_cpu(&cpu, stream)?;
        // Allocate KV and GDP state before the expert slots so the slot cap
        // sees the VRAM that the state has already taken.
        let state = NanoFullState::new(&cfg, max_tokens, stream)?;
        let moe = NanoMoeModel::from_cpu(&cpu, total_slots, warehouse_config, stream)?;
        let next_idx_dev = DeviceBuf::<i32>::alloc(1)?;
        Ok(Self {
            cfg,
            cpu,
            gpu,
            gdp,
            sparse,
            moe,
            state,
            max_tokens,
            next_idx_dev,
        })
    }

    /// Reset the GDP and KV state for a new sequence without reloading weights.
    pub fn reset_state(&mut self, stream: &GpuStream) -> Result<(), String> {
        self.state = NanoFullState::new(&self.cfg, self.max_tokens, stream)?;
        Ok(())
    }

    /// Run one token through the whole trunk.
    ///
    /// `want_logits` copies the vocabulary logits to the host; `want_next`
    /// runs the GPU argmax and copies the single winning id.  When both are
    /// false the output head is skipped, which is useful for prompt tokens
    /// whose logits are not needed.  `timing` adds phase synchronizations and
    /// populates [`FullTimings`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token(
        &mut self,
        token: u32,
        want_logits: bool,
        want_next: bool,
        timing: bool,
        stream: &GpuStream,
    ) -> Result<FullStep, String> {
        let cfg = self.cfg.clone();
        let n_embd = cfg.n_embd;
        let n_stream = cfg.hyper_connections;
        let s = cfg.n_layer;
        if self.state.pos >= self.max_tokens {
            return Err(format!(
                "token position {} exceeds allocated max_tokens {}",
                self.state.pos, self.max_tokens
            ));
        }
        if self.state.pos >= cfg.context_length {
            return Err(format!(
                "token position {} exceeds model context {}",
                self.state.pos, cfg.context_length
            ));
        }
        if self.state.kv.tokens() != self.state.pos {
            return Err(format!(
                "sparse cache has {} tokens but model position is {}",
                self.state.kv.tokens(),
                self.state.pos
            ));
        }

        let NanoFullModel {
            cpu,
            gpu,
            gdp,
            sparse,
            moe,
            state,
            next_idx_dev,
            ..
        } = self;

        if timing {
            stream.sync()?;
        }
        let token_start = Instant::now();
        moe.begin_token();
        let mut timings = FullTimings::default();
        let overlap = moe.overlap_enabled();
        if overlap {
            moe.begin_overlap_token(timing);
        }

        // Embedding: read one row from the mmap'd table and copy it into all
        // three hyper-connection streams.
        let t0 = Instant::now();
        let emb = nano_embedding_row(&cpu.gguf, n_embd, token)?;
        let mut host_streams = Vec::with_capacity(n_stream * n_embd);
        for _ in 0..n_stream {
            host_streams.extend_from_slice(&emb);
        }
        let mut streams = DeviceBuf::from_slice(&host_streams, Some(stream))?;
        if timing {
            stream.sync()?;
            timings.other_s += t0.elapsed().as_secs_f64();
        }

        for il in 0..s {
            // The router and latent input use the streams before attention.
            let shortcut = if cfg.is_moe(il) {
                let t0 = Instant::now();
                let shortcut = gpu.read_moe_shortcut(il, &streams, 1, false, stream)?;
                if overlap {
                    moe.launch_overlap_router(
                        il,
                        &shortcut,
                        stream,
                    )?;
                }
                if timing && !overlap {
                    stream.sync()?;
                    timings.router_s += t0.elapsed().as_secs_f64();
                } else if timing && overlap {
                    timings.router_s += t0.elapsed().as_secs_f64();
                }
                Some(shortcut)
            } else {
                None
            };

            if overlap && cfg.is_moe(il) {
                moe.overlap_attention_start(stream)?;
            }
            let attn_start = Instant::now();
            let attn_x = gpu.read_attn(il, &streams, 1, false, stream)?;
            let update = if cfg.is_gdp(il) {
                let gdp_state = state
                    .gdp
                    .get_mut(il)
                    .and_then(|st| st.as_mut())
                    .ok_or_else(|| format!("layer {il}: missing GDP state"))?;
                gdp.decode(il, &attn_x, gdp_state, stream)?
            } else {
                let cache = state
                    .kv
                    .layer_mut(il)
                    .ok_or_else(|| format!("layer {il}: missing sparse KV cache"))?;
                sparse.forward(il, &attn_x, 1, cache, stream)?
            };
            streams = gpu.write_attn(il, &streams, &update, 1, stream)?;
            if timing && !overlap {
                stream.sync()?;
                let dt = attn_start.elapsed().as_secs_f64();
                if cfg.is_gdp(il) {
                    timings.gdp_s += dt;
                } else {
                    timings.attention_s += dt;
                }
            }

            if cfg.has_ffn(il) {
                if cfg.is_moe(il) {
                    let shortcut_ref = shortcut
                        .as_ref()
                        .ok_or_else(|| format!("layer {il}: missing MoE shortcut"))?;
                    let t0 = Instant::now();
                    let ffn_x = gpu.read_ffn(il, &streams, 1, false, stream)?;
                    if overlap {
                        moe.overlap_attention_end(stream)?;
                    }
                    if timing && !overlap {
                        stream.sync()?;
                        timings.experts_s += t0.elapsed().as_secs_f64();
                    }
                    let mut moe_timings = MoeTimings::default();
                    let ffn_update = if overlap {
                        let router = moe.wait_overlap_router()?;
                        moe.moe_layer_overlap(
                            gpu,
                            il,
                            &ffn_x,
                            router,
                            stream,
                            if timing {
                                Some(&mut moe_timings)
                            } else {
                                None
                            },
                        )?
                    } else {
                        moe.moe_layer(
                            gpu,
                            il,
                            &ffn_x,
                            shortcut_ref,
                            stream,
                            if timing {
                                Some(&mut moe_timings)
                            } else {
                                None
                            },
                        )?
                    };
                    if timing {
                        timings.add_moe(moe_timings);
                    }
                    let t0 = Instant::now();
                    streams = gpu.write_ffn(il, &streams, &ffn_update, 1, stream)?;
                    if timing && !overlap {
                        stream.sync()?;
                        timings.experts_s += t0.elapsed().as_secs_f64();
                    }
                } else {
                    let t0 = Instant::now();
                    let ffn_x = gpu.read_ffn(il, &streams, 1, false, stream)?;
                    let ffn_update = gpu.dense_ffn(il, &ffn_x, 1, true, stream)?;
                    streams = gpu.write_ffn(il, &streams, &ffn_update, 1, stream)?;
                    if timing {
                        stream.sync()?;
                        timings.other_s += t0.elapsed().as_secs_f64();
                    }
                }
            }
        }

        let mut next_token = None;
        let mut logits = None;
        if want_next || want_logits {
            let t0 = Instant::now();
            let result_norm = gpu.read_head(&streams, 1, false, stream)?;
            let logits_dev = gpu.output_logits(&result_norm, 1, stream)?;
            if want_next {
                gpu::argmax_f32(&logits_dev, next_idx_dev, Some(stream))?;
                let ids = next_idx_dev.to_vec(Some(stream))?;
                next_token = Some(ids[0] as u32);
            }
            if want_logits {
                logits = Some(logits_dev.to_vec(Some(stream))?);
            }
            if timing {
                stream.sync()?;
                timings.output_s += t0.elapsed().as_secs_f64();
            }
        }
        state.pos += 1;

        if overlap {
            // One synchronization per token, at the token boundary, keeps the
            // overlap ring and per-layer events alive across tokens without
            // ever synchronizing the compute stream inside a block.
            stream.sync()?;
            moe.check_overlap_status()?;
            if timing {
                timings.overlap = moe.finish_overlap_token()?;
            }
        }

        // The warehouse checks available memory and, on Linux, PSI here.
        // All copies from this token have completed because every
        // ensure_experts call synchronized its stream.
        let pressure_start = Instant::now();
        let _ = moe.warehouse.apply_memory_pressure()?;
        if timing {
            timings.other_s += pressure_start.elapsed().as_secs_f64();
        }

        if timing {
            timings.total_s = token_start.elapsed().as_secs_f64();
            let accounted = timings.accounted();
            if timings.total_s > accounted {
                timings.other_s += timings.total_s - accounted;
            }
        } else {
            timings.total_s = token_start.elapsed().as_secs_f64();
        }
        moe.end_token();
        Ok(FullStep {
            next_token,
            logits,
            timings,
        })
    }

    /// Batched prompt chunk.  All tokens in `tokens` pass through the
    /// model one layer at a time; GDP `long_batch` and sparse attention keep
    /// their batch state, while MoE uses grouped IU8 WMMA over the union of
    /// selected experts.  Only the final token's next-token/logits are
    /// returned.  Token use counters and the prompt-boundary replan
    /// are not updated by this path.
    pub fn forward_prompt_chunk(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        want_next: bool,
        timing: bool,
        stream: &GpuStream,
    ) -> Result<FullStep, String> {
        let n_tokens = tokens.len();
        if n_tokens == 0 {
            return Err("forward_prompt_chunk: empty token chunk".into());
        }
        let cfg = self.cfg.clone();
        let n_embd = cfg.n_embd;
        let n_stream = cfg.hyper_connections;
        if self.state.pos >= self.max_tokens
            || self.state.pos.saturating_add(n_tokens) > self.max_tokens
        {
            return Err(format!(
                "prompt positions {}+{} exceed allocated max_tokens {}",
                self.state.pos, n_tokens, self.max_tokens
            ));
        }
        if self.state.pos.saturating_add(n_tokens) > cfg.context_length {
            return Err(format!(
                "prompt positions {}+{} exceed model context {}",
                self.state.pos, n_tokens, cfg.context_length
            ));
        }
        if self.state.kv.tokens() != self.state.pos {
            return Err(format!(
                "sparse cache has {} tokens but model position is {}",
                self.state.kv.tokens(),
                self.state.pos
            ));
        }

        let NanoFullModel {
            cpu,
            gpu,
            gdp,
            sparse,
            moe,
            state,
            next_idx_dev,
            ..
        } = self;

        if timing {
            stream.sync()?;
        }
        let token_start = Instant::now();
        let mut timings = FullTimings::default();

        // Host embedding lookup for the whole chunk, then one H2D transfer.
        let t0 = Instant::now();
        let mut host_streams =
            Vec::with_capacity(n_tokens * n_stream * n_embd);
        for &token in tokens {
            let emb = nano_embedding_row(&cpu.gguf, n_embd, token)?;
            for _ in 0..n_stream {
                host_streams.extend_from_slice(&emb);
            }
        }
        let mut streams = DeviceBuf::from_slice(&host_streams, Some(stream))?;
        if timing {
            stream.sync()?;
            timings.other_s += t0.elapsed().as_secs_f64();
        }

        let used = cfg.n_expert_used;
        let mut selected = vec![0u32; n_tokens * cfg.n_layer * used];
        for il in 0..cfg.n_layer {
            let shortcut = if cfg.is_moe(il) {
                Some(gpu.read_moe_shortcut(il, &streams, n_tokens, false, stream)?)
            } else {
                None
            };

            let attn_start = Instant::now();
            let attn_x = gpu.read_attn(il, &streams, n_tokens, false, stream)?;
            let update = if cfg.is_gdp(il) {
                let gdp_state = state
                    .gdp
                    .get_mut(il)
                    .and_then(|st| st.as_mut())
                    .ok_or_else(|| format!("layer {il}: missing GDP state"))?;
                gdp.long_batch_prompt(il, &attn_x, n_tokens, gdp_state, stream)?
            } else {
                let cache = state
                    .kv
                    .layer_mut(il)
                    .ok_or_else(|| format!("layer {il}: missing sparse KV cache"))?;
                if n_tokens <= 16 {
                    sparse.forward(il, &attn_x, n_tokens, cache, stream)?
                } else {
                    sparse.forward_prompt(il, &attn_x, n_tokens, cache, stream)?
                }
            };
            streams = gpu.write_attn(il, &streams, &update, n_tokens, stream)?;
            if timing {
                stream.sync()?;
                let dt = attn_start.elapsed().as_secs_f64();
                if cfg.is_gdp(il) {
                    timings.gdp_s += dt;
                } else {
                    timings.attention_s += dt;
                }
            }

            if cfg.has_ffn(il) {
                if cfg.is_moe(il) {
                    let shortcut_ref = shortcut
                        .as_ref()
                        .ok_or_else(|| format!("layer {il}: missing MoE shortcut"))?;
                    let t0 = Instant::now();
                    let ffn_x = gpu.read_ffn(il, &streams, n_tokens, false, stream)?;
                    let mut batch_timings = BatchMoeTimings::default();
                    let ffn_update = moe.moe_layer_batch(
                        gpu,
                        il,
                        &ffn_x,
                        shortcut_ref,
                        n_tokens,
                        stream,
                        Some(selected.as_mut_slice()),
                        cfg.n_layer,
                        if timing { Some(&mut batch_timings) } else { None },
                    )?;
                    streams = gpu.write_ffn(il, &streams, &ffn_update, n_tokens, stream)?;
                    if timing {
                        stream.sync()?;
                        timings.router_s += batch_timings.router_s;
                        timings.copy_s += batch_timings.load_s;
                        timings.experts_s +=
                            batch_timings.expert_s + batch_timings.shared_s + batch_timings.combine_s;
                        timings.other_s += batch_timings.other_s;
                        let measured = batch_timings.router_s
                            + batch_timings.shared_s
                            + batch_timings.load_s
                            + batch_timings.expert_s
                            + batch_timings.combine_s
                            + batch_timings.other_s;
                        let wall = t0.elapsed().as_secs_f64();
                        timings.experts_s += (wall - measured).max(0.0);
                    }
                } else {
                    let t0 = Instant::now();
                    let ffn_x = gpu.read_ffn(il, &streams, n_tokens, false, stream)?;
                    let ffn_update = gpu.dense_ffn(il, &ffn_x, n_tokens, true, stream)?;
                    streams = gpu.write_ffn(il, &streams, &ffn_update, n_tokens, stream)?;
                    if timing {
                        stream.sync()?;
                        timings.other_s += t0.elapsed().as_secs_f64();
                    }
                }
            }
        }

        // Advance the count clock token by token, after the grouped
        // computation.  Each token's layer selections are now in `selected`.
        for token in 0..n_tokens {
            moe.begin_token();
            for il in 0..cfg.n_layer {
                if cfg.is_moe(il) {
                    let off = (token * cfg.n_layer + il) * used;
                    moe.observe_prompt_selections(il, &selected[off..off + used]);
                }
            }
            moe.end_token();
        }

        let mut next_token = None;
        let mut logits = None;
        if want_next || want_logits {
            let t0 = Instant::now();
            let one = n_stream * n_embd;
            let mut last_streams = DeviceBuf::<f32>::alloc(one)?;
            gpu::memcpy_d2d(
                &mut last_streams,
                0,
                &streams,
                (n_tokens - 1) * one,
                one,
                Some(stream),
            )?;
            let result_norm = gpu.read_head(&last_streams, 1, false, stream)?;
            let logits_dev = gpu.output_logits(&result_norm, 1, stream)?;
            if want_next {
                gpu::argmax_f32(&logits_dev, next_idx_dev, Some(stream))?;
                let ids = next_idx_dev.to_vec(Some(stream))?;
                next_token = Some(ids[0] as u32);
            }
            if want_logits {
                logits = Some(logits_dev.to_vec(Some(stream))?);
            }
            if timing {
                stream.sync()?;
                timings.output_s += t0.elapsed().as_secs_f64();
            }
        }
        state.pos += n_tokens;
        if state.kv.tokens() != state.pos {
            return Err(format!(
                "batch prompt left sparse cache at {} tokens, model position {}",
                state.kv.tokens(),
                state.pos
            ));
        }
        if timing {
            timings.total_s = token_start.elapsed().as_secs_f64();
            let accounted = timings.accounted();
            if timings.total_s > accounted {
                timings.other_s += timings.total_s - accounted;
            }
        } else {
            timings.total_s = token_start.elapsed().as_secs_f64();
        }
        Ok(FullStep {
            next_token,
            logits,
            timings,
        })
    }
}
