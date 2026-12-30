//! Speculative decoding for Mistral 5 Nano, shared by `nano_run` and
//! `swik serve`.
//!
//! One [`SpecSession`] owns the drafting state of one answer.  The caller
//! keeps the already-sampled `current` token, asks for one round at a time
//! with [`SpecSession::step`], and receives the tokens confirmed by that round
//! plus the next `current`.  Between rounds the caller is free to stream
//! tokens, check for cancellation, or stop.
//!
//! Drafts come from the MTP block or, when recent text repeats, from the CPU
//! suffix drafter.  The target model verifies every draft, so greedy output is
//! the target's own argmax, and sampled output is drawn from the target's own
//! distribution: each position is sampled from the target row, and a draft
//! token is kept only while it equals that sample.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::dflash::SuffixDrafter;
use crate::gpu::{self, GpuStream};
use crate::nano::config::KvFormat;
use crate::nano::cpu::NanoCpuModel;
use crate::nano::layout::NanoLayout;
use crate::nano_full::{FullTimings, NanoFullModel, VERIFY_MAX_TOKENS};
use crate::nano_mtp::{
    choose_mtp_expert_tier, estimate_mtp_vram_bytes, mtp_expert_fallback_candidates,
    MtpLoadOptions, NanoMtpModel,
};
use crate::sampling::TokenSampler;
use crate::spec_opts::{accepts, copy_after_drafts, CopyLength, CopyResume, SpecOptions, WidthPolicy};

/// Calibration counts used when a reduced MTP expert set has no explicit list.
pub const DEFAULT_MTP_COUNTS: &str = "benchmarks/nano_cpu/mtp_expert_counts.json";
/// Longest MTP draft of one round without `--mtp-wide`.
pub const MAX_SPEC_WIDTH: usize = 3;
/// Longest MTP draft with `--mtp-wide`.
const WIDE_SPEC_WIDTH: usize = 7;
/// `--mtp-auto` stops a draft chain when the top-1/top-2 margin after step 0
/// or step 1 is below these values.
const AUTO_MARGINS: [f32; 2] = [1.5, 2.0];
/// `--mtp-extend`: lowest margin of the draft token before the copied part, and
/// the longest copied part without `--mtp-long-copy`.
const EXTEND_MARGIN: f32 = 2.0;
const EXTEND_MAX: usize = 7;
/// First ordinary-decode probe, the interval between probes, and its length.
const PROBE_FIRST_ROUND: u64 = 64;
const PROBE_INTERVAL: u64 = 128;
const PROBE_TOKENS: u64 = 4;

const GIB: f64 = 1073741824.0;

/// Expert ids ordered by descending count, lowest id first on ties.
pub fn mtp_top_ids(counts: &[u64], n: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..counts.len() as u32).collect();
    order.sort_by(|&a, &b| {
        counts[b as usize]
            .cmp(&counts[a as usize])
            .then_with(|| a.cmp(&b))
    });
    order.truncate(n);
    order
}

/// Read the `counts` array written by `nano_run --mtp-calibrate`.
pub fn load_mtp_counts(path: &Path, n_expert: usize) -> Result<Vec<u64>, String> {
    let shown = path.display();
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read MTP counts {shown}: {e}"))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{shown}: {e}"))?;
    let arr = value
        .get("counts")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{shown}: missing counts array"))?;
    if arr.len() != n_expert {
        return Err(format!(
            "{shown}: expected {n_expert} expert counts, got {}",
            arr.len()
        ));
    }
    arr.iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| format!("{shown}: count is not a non-negative integer"))
        })
        .collect()
}

/// Which MTP file to load and how much of it to keep in VRAM.
#[derive(Clone, Debug)]
pub struct MtpSource {
    pub path: PathBuf,
    /// Requested resident experts (512 keeps all of them).
    pub experts: usize,
    pub kv_tokens: usize,
    pub expert_ids: Option<Vec<u32>>,
    pub counts: Option<PathBuf>,
    pub own_embedding: bool,
    pub own_output: bool,
    pub calibration: bool,
}

impl MtpSource {
    fn options(&self, expert_ids: Vec<u32>) -> MtpLoadOptions {
        MtpLoadOptions {
            expert_ids,
            calibration: self.calibration,
            kv_tokens: self.kv_tokens,
            own_embedding: self.own_embedding,
            own_output: self.own_output,
        }
    }

    fn resolve_ids(&self, n_experts: usize, stepped_down: bool) -> Result<Vec<u32>, String> {
        if n_experts == 512 {
            return Ok((0..512).collect());
        }
        let default = Path::new(DEFAULT_MTP_COUNTS);
        if let Some(path) = self.counts.as_deref() {
            Ok(mtp_top_ids(&load_mtp_counts(path, 512)?, n_experts))
        } else if default.exists() {
            Ok(mtp_top_ids(&load_mtp_counts(default, 512)?, n_experts))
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
    }

    /// Load the draft block.  Without an explicit expert list, the resident
    /// set steps down 512 -> 256 -> 128 when VRAM would not leave room for the
    /// main model, its KV cache for `max_tokens`, and `main_slots` experts.
    pub fn load(
        &self,
        cpu: &NanoCpuModel,
        main_slots: usize,
        max_tokens: usize,
        device: i32,
        stream: &GpuStream,
        log: &dyn Fn(String),
    ) -> Result<NanoMtpModel, String> {
        let model = if self.calibration || self.expert_ids.is_some() {
            let ids = self.expert_ids.clone().unwrap_or_default();
            NanoMtpModel::from_path(&self.path, self.options(ids), stream)?
        } else {
            self.load_tiered(cpu, main_slots, max_tokens, device, stream, log)?
        };
        log(format!(
            "[mtp] loaded {} (block {}, calibration={}, resident experts {}, KV {}, own head={}, VRAM {:.3} GiB)",
            self.path.display(),
            model.layer,
            model.calibration,
            model.expert_ids.len(),
            model.kv_window,
            model.own_embedding || model.own_output,
            model.vram_bytes() as f64 / GIB
        ));
        Ok(model)
    }

    fn load_tiered(
        &self,
        cpu: &NanoCpuModel,
        main_slots: usize,
        max_tokens: usize,
        device: i32,
        stream: &GpuStream,
        log: &dyn Fn(String),
    ) -> Result<NanoMtpModel, String> {
        let mut first_tier = self.experts;
        if let (Ok(free_vram), Ok(layout)) =
            (gpu::free_mem_bytes(device), NanoLayout::from_gguf(&cpu.gguf))
        {
            let avg_expert = layout.expert_total_bytes / layout.expert_count().max(1) as u64;
            let kv_tokens = max_tokens.max(1).div_ceil(4096) * 4096;
            let kv_bytes = cpu.cfg.kv_bytes_per_token(KvFormat::F16) * kv_tokens as u64;
            let main_fixed =
                layout.other_weights_file_bytes() + cpu.cfg.gdp_state_bytes() + kv_bytes;
            let min_main_slots = main_slots.min(1000) as u64 * avg_expert;
            let workspace_reserve = 1u64 << 30;
            let budget = (free_vram as u64)
                .saturating_sub(main_fixed + min_main_slots + workspace_reserve);
            let chosen =
                choose_mtp_expert_tier(self.experts, budget, self.kv_tokens, self.own_output);
            if chosen < self.experts {
                log(format!(
                    "[mtp] free VRAM {:.3} GiB (MTP budget {:.3} GiB, need {:.3} GiB for {} experts): reducing MTP experts {} -> {}",
                    free_vram as f64 / GIB,
                    budget as f64 / GIB,
                    estimate_mtp_vram_bytes(self.experts, self.kv_tokens, self.own_output) as f64
                        / GIB,
                    self.experts,
                    self.experts,
                    chosen
                ));
                first_tier = chosen;
            }
        }
        let tiers = mtp_expert_fallback_candidates(first_tier);
        for (i, &tier) in tiers.iter().enumerate() {
            let ids = self.resolve_ids(tier, tier < self.experts)?;
            match (
                NanoMtpModel::from_path(&self.path, self.options(ids), stream),
                tiers.get(i + 1),
            ) {
                (Ok(model), _) => return Ok(model),
                (Err(err), Some(next)) => eprintln!(
                    "[mtp] failed to load {tier} experts ({err}); falling back to {next}"
                ),
                (Err(err), None) => return Err(err),
            }
        }
        Err("failed to load MTP model".into())
    }
}

/// Final hidden rows of the most recent prompt tokens, collected across
/// prompt chunks.  The MTP cache is filled from them.
pub struct PromptHidden {
    rows: Vec<f32>,
    n_embd: usize,
    keep: usize,
}

impl PromptHidden {
    /// Keep the rows needed for `pairs` `(hidden, next token)` pairs.
    pub fn new(n_embd: usize, pairs: usize) -> Self {
        Self {
            rows: Vec::new(),
            n_embd,
            keep: if pairs > 0 { pairs + 1 } else { 0 },
        }
    }

    /// Hidden rows wanted from the prompt chunk `start..start + len`.
    pub fn wanted(&self, start: usize, len: usize, prompt_len: usize) -> usize {
        let first = prompt_len.saturating_sub(self.keep);
        (start + len).saturating_sub(first.max(start))
    }

    pub fn push(&mut self, rows: &[f32]) {
        self.rows.extend_from_slice(rows);
        let max = self.keep * self.n_embd;
        if self.rows.len() > max {
            self.rows.drain(..self.rows.len() - max);
        }
    }

    pub fn last(&self) -> Option<Vec<f32>> {
        let start = self.rows.len().checked_sub(self.n_embd)?;
        Some(self.rows[start..].to_vec())
    }

    /// Fill the draft KV from the collected rows; returns the pairs added.
    pub fn prefill(
        &self,
        model: &mut NanoFullModel,
        prompt: &[u32],
        batch: bool,
        stream: &GpuStream,
    ) -> Result<usize, String> {
        let NanoFullModel { gpu, cpu, mtp, .. } = model;
        let Some(mtp) = mtp.as_mut() else {
            return Ok(0);
        };
        let e = self.n_embd;
        let rows = self.rows.len() / e;
        if rows == 0 {
            return Ok(0);
        }
        let pairs = rows
            .saturating_sub(1)
            .min(mtp.kv_window.saturating_sub(1));
        // Row `i` holds the state after prompt token `first_row + i`.
        let first_row = prompt.len() - rows;
        if batch && !mtp.calibration {
            // Pair `p` joins the state after token `p - 1` with token `p`.
            let first = rows - 1 - pairs;
            mtp.forward_kv_batch(
                &cpu.gguf,
                &self.rows[first * e..(rows - 1) * e],
                &prompt[prompt.len() - pairs..],
                stream,
            )?;
            return Ok(pairs);
        }
        for p in prompt.len() - pairs..prompt.len() {
            let row = p - 1 - first_row;
            let h = &self.rows[row * e..(row + 1) * e];
            if mtp.calibration {
                mtp.forward_step(gpu, &cpu.gguf, h, prompt[p], false, stream)?;
            } else {
                mtp.forward_kv_only(&cpu.gguf, h, prompt[p], stream)?;
            }
        }
        Ok(pairs)
    }
}

/// Drafting options of one answer.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecConfig {
    /// Stop drafting on low confidence, and turn MTP off when it is measured
    /// to be slower than ordinary decoding.
    pub auto: bool,
    /// Draft width without `auto` (1..=[`MAX_SPEC_WIDTH`]).
    pub width: usize,
    /// Use the CPU suffix drafter when recent text repeats.
    pub suffix: bool,
    /// Use only the suffix drafter.
    pub suffix_only: bool,
    /// Shortest usable suffix draft (0 = the round's draft width).
    pub suffix_min: usize,
    /// History tokens that must match before a suffix draft is used.
    pub suffix_key: usize,
    /// Optional ideas, all off by default.
    pub opts: SpecOptions,
    /// Print one line per round.
    pub debug: bool,
    /// Collect per-phase timings (adds device synchronization).
    pub timing: bool,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            auto: true,
            width: MAX_SPEC_WIDTH,
            suffix: true,
            suffix_only: false,
            suffix_min: 0,
            suffix_key: 8,
            opts: SpecOptions::default(),
            debug: false,
            timing: false,
        }
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct SpecWidthStats {
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub emitted: u64,
    pub time_s: f64,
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

fn rate(tokens: u64, seconds: f64) -> f64 {
    if seconds > 0.0 {
        tokens as f64 / seconds
    } else {
        0.0
    }
}

#[derive(Default, Clone, Debug)]
pub struct SpecStats {
    pub rounds: u64,
    /// Rounds where the MTP block actually drafted.  Suffix rounds have no
    /// MTP draft and must not advance width exploration or probe schedules.
    pub mtp_rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// Tokens emitted by speculative rounds: always the already-sampled
    /// current token plus accepted drafts.  The bonus token becomes the next
    /// round's current token.
    pub emitted: u64,
    pub round_time_s: f64,
    pub verify_time_s: f64,
    pub draft_time_s: f64,
    /// MTP drafting is off (measured slower, or suffix-only mode).
    pub disabled: bool,
    /// Rounds where a CPU n-gram suffix draft replaced MTP.
    pub suffix_rounds: u64,
    pub suffix_drafted: u64,
    pub suffix_accepted: u64,
    pub suffix_emitted: u64,
    pub suffix_time_s: f64,
    /// Speculative output in the window since the last ordinary decode probe.
    pub window_emitted: u64,
    pub window_time_s: f64,
    /// Ordinary decode tokens and time spent measuring the no-draft baseline.
    pub auto_probe_tokens: u64,
    pub auto_probe_time_s: f64,
    pub by_width: [SpecWidthStats; WIDE_SPEC_WIDTH + 1],
    pub auto_baseline_tok_s: Option<f64>,
    pub auto_disabled_mtp_round: Option<u64>,
    pub auto_disable_mtp_rate_tok_s: Option<f64>,
    pub auto_suffix_disabled: bool,
    pub auto_suffix_disable_rate_tok_s: Option<f64>,
    pub auto_suffix_disable_baseline_tok_s: Option<f64>,
    pub suffix_baseline_tok_s: f64,
}

struct RoundRecord {
    width: usize,
    accepted: usize,
    round_s: f64,
    verify_s: f64,
    draft_s: f64,
    suffix: bool,
}

impl SpecStats {
    fn record(&mut self, r: &RoundRecord) {
        let (width, accepted) = (r.width as u64, r.accepted as u64);
        let emitted = 1 + accepted;
        self.rounds += 1;
        self.drafted += width;
        self.accepted += accepted;
        self.emitted += emitted;
        self.round_time_s += r.round_s;
        self.verify_time_s += r.verify_s;
        self.draft_time_s += r.draft_s;
        // Suffix rounds have no draft cost and must not decide whether MTP is
        // slower than ordinary decode.
        if r.suffix {
            self.suffix_rounds += 1;
            self.suffix_drafted += width;
            self.suffix_accepted += accepted;
            self.suffix_emitted += emitted;
            self.suffix_time_s += r.round_s;
        } else {
            self.mtp_rounds += 1;
            self.window_emitted += emitted;
            self.window_time_s += r.round_s;
            if let Some(w) = self.by_width.get_mut(r.width) {
                w.rounds += 1;
                w.drafted += width;
                w.accepted += accepted;
                w.emitted += emitted;
                w.time_s += r.round_s;
            }
        }
    }

    pub fn acceptance(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }

    pub fn confirmed_per_round(&self) -> f64 {
        self.emitted as f64 / self.rounds.max(1) as f64
    }

    pub fn round_tok_s(&self) -> f64 {
        rate(self.emitted, self.round_time_s)
    }

    /// One log line for a finished answer.
    pub fn summary(&self) -> String {
        format!(
            "mtp rounds={} accepted={}/{} ({:.0}%) confirmed/round={:.2} draft={:.2}s verify={:.2}s suffix={}/{} in {} rounds{}",
            self.rounds,
            self.accepted,
            self.drafted,
            100.0 * self.acceptance(),
            self.confirmed_per_round(),
            self.draft_time_s,
            self.verify_time_s,
            self.suffix_accepted,
            self.suffix_drafted,
            self.suffix_rounds,
            if self.disabled { " (mtp off: slower)" } else { "" },
        )
    }
}

/// Tokens confirmed by one [`SpecSession::step`].
pub struct SpecRound {
    /// `current`, then the accepted drafts.
    pub tokens: Vec<u32>,
    /// The next `current`; `None` when the token budget ended with this round.
    pub next: Option<u32>,
    /// Target-model tokens computed and kept.
    pub steps: usize,
    pub timings: Option<FullTimings>,
}

/// Tokens copied from earlier text.
struct SuffixDraft {
    tokens: Vec<u32>,
    /// Where they stand in the token history.
    source: std::ops::Range<usize>,
}

/// Drafting state of one answer.
pub struct SpecSession {
    cfg: SpecConfig,
    pub stats: SpecStats,
    /// Token before `current`.
    prev: u32,
    suffix: Option<SuffixDrafter>,
    /// Present with `--mtp-long-copy`.
    copy_len: Option<CopyLength>,
    /// Present with `--mtp-wide`.
    policy: Option<WidthPolicy>,
    /// Present with `--mtp-copy-resume`.
    copy_resume: Option<CopyResume>,
    /// Target hidden state that produced `current`.
    h_pending: Vec<f32>,
    slow_streak: u32,
    /// Ordinary tokens left in the running probe, and what it measured.
    probe_left: u64,
    probe_tokens: u64,
    probe_time_s: f64,
    suffix_trial_rounds: u64,
    suffix_trial_emitted: u64,
    suffix_trial_time_s: f64,
}

fn check_width(width: usize) -> Result<(), String> {
    if (1..=MAX_SPEC_WIDTH).contains(&width) {
        Ok(())
    } else {
        Err(format!("MTP draft width must be 1..={MAX_SPEC_WIDTH}, got {width}"))
    }
}

/// One ordinary target step.
fn ordinary_step(
    model: &mut NanoFullModel,
    token: u32,
    want_hidden: bool,
    sampler: Option<&mut TokenSampler>,
    timing: bool,
    stream: &GpuStream,
) -> Result<(u32, Option<Vec<f32>>, FullTimings), String> {
    let sampled = sampler.is_some();
    let step = if want_hidden {
        model.forward_token_hidden(token, sampled, !sampled, timing, stream)?
    } else {
        model.forward_token(token, sampled, !sampled, timing, stream)?
    };
    let next = match sampler {
        Some(s) => s.sample_logits(step.logits.as_deref().ok_or("decode returned no logits")?)?,
        None => step.next_token.ok_or("generation produced no next token")?,
    };
    Ok((next, step.hidden, step.timings))
}

impl SpecSession {
    /// `last_hidden` is the target hidden state of the last prompt token.
    pub fn new(cfg: SpecConfig, prompt: &[usize], last_hidden: Vec<f32>) -> Result<Self, String> {
        check_width(cfg.width)?;
        Ok(Self {
            prev: prompt.last().map_or(0, |&t| t as u32),
            suffix: cfg.suffix.then(|| SuffixDrafter::new(prompt)),
            stats: SpecStats {
                disabled: cfg.suffix_only,
                ..Default::default()
            },
            copy_len: (cfg.opts.long_copy > 0).then(|| CopyLength::new(cfg.opts.long_copy)),
            policy: (cfg.auto && cfg.opts.wide > 0).then(WidthPolicy::default),
            copy_resume: cfg.opts.copy_resume.then(CopyResume::default),
            cfg,
            h_pending: last_hidden,
            slow_streak: 0,
            probe_left: 0,
            probe_tokens: 0,
            probe_time_s: 0.0,
            suffix_trial_rounds: 0,
            suffix_trial_emitted: 0,
            suffix_trial_time_s: 0.0,
        })
    }

    fn remember(&mut self, token: u32) {
        if let Some(s) = self.suffix.as_mut() {
            s.push(token as usize, true);
        }
    }

    /// `width` is the round's MTP draft width and the shortest useful draft;
    /// long copies may go on to `limit` tokens.
    fn suffix_draft(&self, width: usize, limit: usize) -> Option<SuffixDraft> {
        let max_len = match &self.copy_len {
            Some(c) => c.get().clamp(width, limit.max(width)),
            None => width,
        };
        let min_len = match self.cfg.suffix_min {
            0 => width,
            n => n.min(width),
        };
        let suffix = self.suffix.as_ref()?;
        let hist = suffix.history();
        let source = suffix
            .find_long(max_len, min_len, self.cfg.suffix_key)
            .or_else(|| self.copy_resume.as_ref()?.find(hist, max_len, min_len))?;
        let tokens = hist[source.clone()]
            .iter()
            .map(|&t| u32::try_from(t).ok())
            .collect::<Option<_>>()?;
        Some(SuffixDraft { tokens, source })
    }

    /// Confirm `current` and as many drafted tokens as the target agrees with.
    /// At most `remaining` tokens are returned.  `sampler` is `None` for
    /// greedy decoding.
    pub fn step(
        &mut self,
        model: &mut NanoFullModel,
        current: u32,
        remaining: usize,
        sampler: Option<&mut TokenSampler>,
        stream: &GpuStream,
    ) -> Result<SpecRound, String> {
        self.remember(current);
        if remaining <= 1 {
            return Ok(SpecRound {
                tokens: vec![current],
                next: None,
                steps: 0,
                timings: None,
            });
        }
        if self.probe_left > 0 {
            return self.probe_step(model, current, sampler, stream);
        }
        let width = if self.cfg.auto && !self.stats.disabled {
            MAX_SPEC_WIDTH.max(self.cfg.opts.wide)
        } else {
            self.cfg.width
        }
        .min(remaining - 1);
        // With MTP off, the suffix drafter stays available until a trial shows
        // that it is slower than the warm ordinary rate.
        let suffix_allowed = self.cfg.suffix_only || !self.stats.auto_suffix_disabled;
        // Most draft tokens that copied text may bring a round to.
        let limit = match self.copy_len {
            Some(_) => model.prepare_wide_verify(self.cfg.opts.long_copy + 1, stream)? - 1,
            None => VERIFY_MAX_TOKENS - 1,
        }
        .min(remaining - 1);
        let suffix_draft = if self.stats.disabled && !suffix_allowed {
            None
        } else {
            self.suffix_draft(width.min(MAX_SPEC_WIDTH), limit)
        };
        if self.stats.disabled && suffix_draft.is_none() {
            let t0 = Instant::now();
            let (next, hidden, timings) =
                ordinary_step(model, current, false, sampler, self.cfg.timing, stream)?;
            if self.cfg.auto {
                let dt = t0.elapsed().as_secs_f64();
                update_rate_ema(&mut self.stats.suffix_baseline_tok_s, rate(1, dt));
            }
            if let Some(h) = hidden {
                self.h_pending = h;
            }
            self.prev = current;
            return Ok(SpecRound {
                tokens: vec![current],
                next: Some(next),
                steps: 1,
                timings: Some(timings),
            });
        }
        self.spec_round(model, current, width, limit, suffix_draft, sampler, stream)
    }

    /// One token of the ordinary-decode probe that `auto` compares MTP with.
    fn probe_step(
        &mut self,
        model: &mut NanoFullModel,
        current: u32,
        sampler: Option<&mut TokenSampler>,
        stream: &GpuStream,
    ) -> Result<SpecRound, String> {
        let t0 = Instant::now();
        let (next, hidden, timings) =
            ordinary_step(model, current, true, sampler, self.cfg.timing, stream)?;
        self.probe_time_s += t0.elapsed().as_secs_f64();
        self.probe_tokens += 1;
        self.probe_left -= 1;
        // Keep the draft KV aligned for the rounds after the probe.
        let mtp = model.mtp.as_mut().ok_or("MTP model is missing")?;
        mtp.forward_kv_only(&model.cpu.gguf, &self.h_pending, current, stream)?;
        self.h_pending = hidden.ok_or("probe returned no hidden state")?;
        if self.probe_left == 0 {
            self.finish_probe();
        }
        self.prev = current;
        Ok(SpecRound {
            tokens: vec![current],
            next: Some(next),
            steps: 1,
            timings: Some(timings),
        })
    }

    fn finish_probe(&mut self) {
        let s = &mut self.stats;
        s.auto_probe_tokens += self.probe_tokens;
        s.auto_probe_time_s += self.probe_time_s;
        let sample = rate(self.probe_tokens, self.probe_time_s);
        // Smooth the probes so one lucky burst of cache hits cannot disable a
        // faster speculative loop.
        let baseline = match s.auto_baseline_tok_s {
            Some(prev) => 0.7 * prev + 0.3 * sample,
            None => sample,
        };
        s.auto_baseline_tok_s = Some(baseline);
        let spec_rate = rate(s.window_emitted, s.window_time_s);
        if spec_rate > 0.0 && spec_rate < baseline * 0.92 {
            self.slow_streak += 1;
            if self.slow_streak >= 2 {
                s.disabled = true;
                s.auto_suffix_disabled = false;
                s.auto_disabled_mtp_round = Some(s.mtp_rounds);
                s.auto_disable_mtp_rate_tok_s = Some(spec_rate);
                s.suffix_baseline_tok_s = baseline;
                eprintln!(
                    "[mtp] auto disabled MTP after {} MTP rounds: recent {:.3} tok/s < ordinary probe {:.3} tok/s",
                    s.mtp_rounds, spec_rate, baseline
                );
            }
        } else {
            self.slow_streak = 0;
        }
        s.window_emitted = 0;
        s.window_time_s = 0.0;
    }

    /// Earlier text that continues `drafts`, up to `limit` draft tokens in all.
    fn extension(&self, drafts: &[u32], limit: usize) -> Option<Vec<u32>> {
        if self.cfg.opts.extend == 0 {
            return None;
        }
        let longest = self.copy_len.as_ref().map_or(EXTEND_MAX, CopyLength::get);
        copy_after_drafts(
            self.suffix.as_ref()?.history(),
            drafts,
            self.cfg.opts.extend,
            longest.min(limit.saturating_sub(drafts.len())),
        )
    }

    /// Draft with the MTP block; the first entry it appends to the draft KV is
    /// the pair for `current`.
    fn mtp_draft(
        &self,
        model: &mut NanoFullModel,
        current: u32,
        width: usize,
        limit: usize,
        stream: &GpuStream,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let NanoFullModel { gpu, cpu, mtp, moe, .. } = model;
        let mtp = mtp.as_mut().ok_or("MTP model is missing")?;
        let mut drafts = Vec::with_capacity(width);
        let mut margins = Vec::with_capacity(width);
        let mut token = current;
        let mut h_host = Some(self.h_pending.clone());
        for step in 0..width {
            let (draft, margin) = if mtp.calibration {
                let h = h_host.take().ok_or("MTP hidden state is missing")?;
                let out =
                    mtp.forward_step_with_options(gpu, &cpu.gguf, &h, token, false, true, stream)?;
                h_host = Some(out.hidden);
                (out.next_token.ok_or("MTP produced no draft token")?, f32::MAX)
            } else {
                // Later steps chain from the hidden state left on the GPU.
                let h = h_host.take();
                let want_margin = self.cfg.auto || self.cfg.debug || self.cfg.opts.extend > 0;
                mtp.forward_draft_step_gpu(
                    gpu,
                    &cpu.gguf,
                    h.as_deref(),
                    token,
                    want_margin,
                    stream,
                )?
            };
            if self.cfg.opts.prefetch {
                moe.warehouse.read_ahead(token, draft);
            }
            drafts.push(draft);
            margins.push(margin);
            token = draft;
            if margin >= EXTEND_MARGIN {
                if let Some(more) = self.extension(&drafts, limit) {
                    drafts.extend(more);
                    break;
                }
            }
            let go_on = match &self.policy {
                Some(p) => p.go_on(&margins),
                None => !self.cfg.auto || AUTO_MARGINS.get(step).is_none_or(|&t| margin >= t),
            };
            if !go_on {
                break;
            }
        }
        Ok((drafts, margins))
    }

    fn spec_round(
        &mut self,
        model: &mut NanoFullModel,
        current: u32,
        width: usize,
        limit: usize,
        suffix_draft: Option<SuffixDraft>,
        mut sampler: Option<&mut TokenSampler>,
        stream: &GpuStream,
    ) -> Result<SpecRound, String> {
        let use_mtp = !self.stats.disabled;
        let round_start = Instant::now();
        let start_cache = if use_mtp {
            let mtp = model.mtp.as_mut().ok_or("MTP model is missing")?;
            let entries = 1 + suffix_draft.as_ref().map_or(width, |d| d.tokens.len());
            mtp.trim_cache_for(entries, stream)?;
            mtp.cache_tokens()
        } else {
            0
        };
        let draft_start = Instant::now();
        if self.cfg.opts.prefetch {
            let w = &mut model.moe.warehouse;
            w.begin_read_ahead();
            w.read_ahead(self.prev, current);
            let copied = suffix_draft.as_ref().map_or(&[][..], |d| &d.tokens);
            let mut prev = current;
            for &token in copied {
                w.read_ahead(prev, token);
                prev = token;
            }
        }
        let suffix = suffix_draft.is_some();
        let source = suffix_draft.as_ref().map(|d| d.source.clone());
        let (drafts, margins) = match suffix_draft {
            Some(d) => (d.tokens, Vec::new()),
            None => self.mtp_draft(model, current, width, limit, stream)?,
        };
        let draft_s = draft_start.elapsed().as_secs_f64();

        let mut candidates = Vec::with_capacity(1 + drafts.len());
        candidates.push(current);
        candidates.extend_from_slice(&drafts);
        if self.cfg.opts.prefetch {
            model.moe.warehouse.note_verify_tokens(self.prev, &candidates);
        }
        let verify_start = Instant::now();
        let margin = self.cfg.opts.accept_margin;
        let mut plan = if sampler.is_some() || margin > 0.0 {
            model.forward_verify_sampled(&candidates, self.cfg.timing, stream)?
        } else {
            model.forward_verify_argmax_timed(&candidates, self.cfg.timing, stream)?
        };
        let verify_s = verify_start.elapsed().as_secs_f64();

        let mut accepted = 0usize;
        let bonus = loop {
            let token = match sampler.as_deref_mut() {
                Some(s) => s.sample_logits(model.verify_logits(&plan, accepted)?)?,
                None => plan.argmax_ids[accepted],
            };
            let Some(&draft) = drafts.get(accepted) else {
                break token;
            };
            let near = margin > 0.0
                && accepts(model.verify_logits(&plan, accepted)?, token, draft, margin);
            if draft != token && !near {
                break token;
            }
            accepted += 1;
        };
        let kept = 1 + accepted;
        if self.cfg.debug {
            println!(
                "[mtp-round] pos={} cache={} current={} drafts={:?} suffix={} margins={:?} target={:?} accepted={} bonus={}",
                plan.start_pos, start_cache, current, drafts, suffix, margins,
                plan.argmax_ids, accepted, bonus
            );
        }
        let e = model.cfg.n_embd;
        model.commit_verify(&mut plan, kept, stream)?;
        if use_mtp {
            // Rebuild the draft KV of every kept token from the target hidden
            // rows.  The first MTP draft step already did so for `current`.
            let mtp = model.mtp.as_mut().ok_or("MTP model is missing")?;
            let gguf = &model.cpu.gguf;
            let ready = usize::from(!suffix);
            mtp.truncate_cache(start_cache + ready)?;
            if self.cfg.opts.batch_kv && ready < kept {
                let mut rows = Vec::with_capacity((kept - ready) * e);
                if ready == 0 {
                    rows.extend_from_slice(&self.h_pending);
                }
                rows.extend_from_slice(&plan.hidden[ready.saturating_sub(1) * e..(kept - 1) * e]);
                mtp.forward_kv_batch(gguf, &rows, &candidates[ready..kept], stream)?;
            }
            let single = if self.cfg.opts.batch_kv { kept } else { ready };
            for j in single..kept {
                let h = match j {
                    0 => self.h_pending.as_slice(),
                    _ => &plan.hidden[(j - 1) * e..j * e],
                };
                mtp.forward_kv_only(gguf, h, candidates[j], stream)?;
            }
        }
        self.h_pending = plan.hidden[accepted * e..kept * e].to_vec();
        let record = RoundRecord {
            width: drafts.len(),
            accepted,
            round_s: round_start.elapsed().as_secs_f64(),
            verify_s,
            draft_s,
            suffix,
        };
        self.stats.record(&record);
        // Copied tokens after the MTP part say nothing about the MTP block.
        if let (Some(p), true) = (&mut self.policy, margins.len() == drafts.len()) {
            p.record(&margins, accepted, draft_s, verify_s);
        }
        if let (true, Some(c)) = (suffix, self.copy_len.as_mut()) {
            c.update(record.width, accepted);
        }
        if self.cfg.auto && self.stats.disabled {
            self.judge_suffix(&record);
        }
        if self.cfg.auto && !self.stats.disabled && !suffix {
            let n = self.stats.mtp_rounds;
            if n >= PROBE_FIRST_ROUND && (n - PROBE_FIRST_ROUND) % PROBE_INTERVAL == 0 {
                self.probe_left = PROBE_TOKENS;
                self.probe_tokens = 0;
                self.probe_time_s = 0.0;
            }
        }
        candidates.truncate(kept);
        for &token in &candidates[1..] {
            self.remember(token);
        }
        self.prev = candidates[accepted];
        if let (Some(source), Some(r), Some(s)) = (source, &mut self.copy_resume, &self.suffix) {
            r.note(source, accepted, s.history().len());
        }
        Ok(SpecRound {
            tokens: candidates,
            next: Some(bonus),
            steps: kept,
            timings: Some(plan.timings),
        })
    }

    /// With MTP off, compare every 8 suffix rounds with the ordinary rate.
    fn judge_suffix(&mut self, r: &RoundRecord) {
        self.suffix_trial_rounds += 1;
        self.suffix_trial_emitted += 1 + r.accepted as u64;
        self.suffix_trial_time_s += r.round_s;
        if self.suffix_trial_rounds < 8 {
            return;
        }
        let measured = rate(self.suffix_trial_emitted, self.suffix_trial_time_s);
        let baseline = self.stats.suffix_baseline_tok_s;
        if baseline > 0.0 && measured < baseline * 0.98 {
            self.stats.auto_suffix_disabled = true;
            self.stats.auto_suffix_disable_rate_tok_s = Some(measured);
            self.stats.auto_suffix_disable_baseline_tok_s = Some(baseline);
            eprintln!(
                "[mtp] auto disabled suffix drafting after MTP off: last {} suffix rounds {:.3} tok/s < ordinary {:.3} tok/s",
                self.suffix_trial_rounds, measured, baseline
            );
        }
        self.suffix_trial_rounds = 0;
        self.suffix_trial_emitted = 0;
        self.suffix_trial_time_s = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(width: usize, accepted: usize, round_s: f64, suffix: bool) -> RoundRecord {
        RoundRecord {
            width,
            accepted,
            round_s,
            verify_s: round_s,
            draft_s: 0.0,
            suffix,
        }
    }

    fn session(cfg: SpecConfig) -> SpecSession {
        SpecSession::new(cfg, &[1, 2, 3], vec![0.0; 4]).unwrap()
    }

    #[test]
    fn prompt_rows_are_collected_across_chunks() {
        let mut p = PromptHidden::new(1, 4);
        // Ten prompt tokens in chunks of 4, 4 and 2: rows 5..10 are needed.
        assert_eq!(p.wanted(0, 4, 10), 0);
        assert_eq!(p.wanted(4, 4, 10), 3);
        assert_eq!(p.wanted(8, 2, 10), 2);
        p.push(&[5.0, 6.0, 7.0]);
        p.push(&[8.0, 9.0]);
        assert_eq!(p.rows, vec![5.0, 6.0, 7.0, 8.0, 9.0]);
        p.push(&[10.0]);
        assert_eq!(p.rows, vec![6.0, 7.0, 8.0, 9.0, 10.0]);
        assert_eq!(p.last(), Some(vec![10.0]));
        assert_eq!(PromptHidden::new(1, 0).wanted(0, 4, 4), 0);
        assert_eq!(PromptHidden::new(1, 4).last(), None);
    }

    #[test]
    fn suffix_rounds_stay_out_of_mtp_statistics() {
        let mut s = SpecStats::default();
        s.record(&record(3, 2, 0.1, false));
        s.record(&record(3, 3, 0.1, true));
        assert_eq!((s.rounds, s.mtp_rounds, s.suffix_rounds), (2, 1, 1));
        assert_eq!((s.emitted, s.suffix_emitted, s.window_emitted), (7, 4, 3));
        assert_eq!(s.by_width[3].rounds, 1);
    }

    #[test]
    fn mtp_is_disabled_only_after_two_slow_windows() {
        let mut s = session(SpecConfig::default());
        for expect in [false, true] {
            for _ in 0..10 {
                s.stats.record(&record(3, 0, 0.1, false));
            }
            s.probe_tokens = 4;
            s.probe_time_s = 0.1;
            s.finish_probe();
            assert_eq!(s.stats.disabled, expect);
        }
        assert_eq!(s.stats.auto_disabled_mtp_round, Some(20));
    }

    #[test]
    fn slow_suffix_rounds_are_disabled_after_mtp() {
        let mut s = session(SpecConfig::default());
        s.stats.suffix_baseline_tok_s = 40.0;
        for _ in 0..8 {
            s.judge_suffix(&record(3, 0, 0.1, true));
        }
        assert!(s.stats.auto_suffix_disabled);
    }

    #[test]
    fn width_is_validated() {
        let cfg = SpecConfig {
            width: 0,
            ..Default::default()
        };
        assert!(SpecSession::new(cfg, &[], Vec::new()).is_err());
    }
}
