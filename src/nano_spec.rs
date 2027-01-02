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
use crate::mtp_profile;
use crate::nano_dflash::NanoDFlash;
use crate::gpu::{self, GpuStream};
use crate::nano::cpu::NanoCpuModel;
use crate::nano::layout::NanoLayout;
use crate::nano_full::{FullTimings, NanoFullModel, VERIFY_MAX_TOKENS};
use crate::nano_mtp::{
    choose_mtp_expert_tier, estimate_mtp_vram_bytes, mtp_expert_fallback_candidates,
    MtpLoadOptions, NanoMtpModel,
};
use crate::sampling::{SampledDist, TokenSampler};
use crate::spec_policy::{
    common_tail, copy_after_drafts_scored, draft_head_rows, find_in_files, CopyAcceptance,
    CopyDraft, CopyLength, CopyResume, CopySource, WidthPolicy,
};
use crate::warehouse::ExpertWarehouse;

/// Calibration counts used when a reduced MTP expert set has no explicit list.
pub const DEFAULT_MTP_COUNTS: &str = "benchmarks/nano_cpu/mtp_expert_counts.json";
/// Longest fixed MTP draft of one round.
pub const MAX_SPEC_WIDTH: usize = 3;
/// Longest MTP draft that `--mtp-auto` may choose.
pub const AUTO_SPEC_WIDTH: usize = 7;
/// Longest single-line DFlash draft (the block has 15 prediction rows).
pub const MAX_DFLASH_WIDTH: usize = 15;
/// Both draft models supplied: use DFlash only when it is the faster one.
/// The IQ2_S code/English/Korean runs measured MTP faster on all three, so
/// MTP stays the default when both `--mtp-model` and `--dflash-model` are
/// given.  Omit the MTP flag to use DFlash.
pub const PREFER_DFLASH_WHEN_BOTH: bool = false;
/// Longest copy of earlier text in one round.
const COPY_MAX: usize = 31;
/// Tokens, MTP drafts included, that must match earlier text before a draft
/// continues with that text, and the lowest margin of the last MTP token.
const EXTEND_KEY: usize = 5;
const EXTEND_MARGIN: f32 = 2.0;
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
            let kv_bytes = cpu.cfg.kv_bytes_per_token(cpu.cfg.kv_format) * kv_tokens as u64;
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
        if !mtp.calibration {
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
            mtp.forward_step(gpu, &cpu.gguf, h, prompt[p], false, stream)?;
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
    /// Print one line per round.
    pub debug: bool,
    /// Collect per-phase timings (adds device synchronization).
    pub timing: bool,
    /// The session drafts with DFlash instead of MTP.
    pub dflash: bool,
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
            debug: false,
            timing: false,
            dflash: false,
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

/// Acceptance of MTP drafts, split by greedy versus sampled decoding and by
/// draft position in a round.
#[derive(Default, Clone, Copy, Debug)]
pub struct SpecModeStats {
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub emitted: u64,
    pub time_s: f64,
    pub position_seen: [u64; AUTO_SPEC_WIDTH],
    pub position_accepted: [u64; AUTO_SPEC_WIDTH],
}

impl SpecModeStats {
    fn record(&mut self, width: usize, accepted: usize, round_s: f64, position_width: usize) {
        self.rounds += 1;
        self.drafted += width as u64;
        self.accepted += accepted as u64;
        self.emitted += 1 + accepted as u64;
        self.time_s += round_s;
        for i in 0..position_width.min(AUTO_SPEC_WIDTH) {
            if i > accepted {
                break;
            }
            self.position_seen[i] += 1;
            if i < accepted {
                self.position_accepted[i] += 1;
            }
        }
    }

    pub fn acceptance(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }

    /// `position:accepted/seen` for every judged position.
    pub fn position_summary(&self) -> String {
        self.position_seen
            .iter()
            .enumerate()
            .filter(|(_, seen)| **seen > 0)
            .map(|(i, seen)| format!("{i}:{}/{}", self.position_accepted[i], seen))
            .collect::<Vec<_>>()
            .join(",")
    }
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
    pub by_width: [SpecWidthStats; AUTO_SPEC_WIDTH + 1],
    /// MTP-only acceptance, separated so greedy and sampled policies do not
    /// share one statistic (or one WidthPolicy table).
    pub mtp_by_mode: [SpecModeStats; 2],
    pub auto_baseline_tok_s: Option<f64>,
    pub auto_disabled_mtp_round: Option<u64>,
    pub auto_disable_mtp_rate_tok_s: Option<f64>,
    pub auto_suffix_disabled: bool,
    pub auto_suffix_disable_rate_tok_s: Option<f64>,
    pub auto_suffix_disable_baseline_tok_s: Option<f64>,
    pub suffix_baseline_tok_s: f64,
    /// Single-line DFlash rounds.
    pub dflash_rounds: u64,
    /// DFlash acceptance, separated by greedy/sampled.
    pub dflash_by_mode: [SpecModeStats; 2],
}

struct RoundRecord {
    width: usize,
    /// Drafts verified from the MTP block; copied extensions do not add
    /// positions to the position-resolved table.
    mtp_width: usize,
    accepted: usize,
    round_s: f64,
    verify_s: f64,
    draft_s: f64,
    suffix: bool,
    sampled: bool,
    dflash: bool,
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
        } else if r.dflash {
            self.dflash_rounds += 1;
            self.window_emitted += emitted;
            self.window_time_s += r.round_s;
            if let Some(w) = self.by_width.get_mut(r.width) {
                w.rounds += 1;
                w.drafted += width;
                w.accepted += accepted;
                w.emitted += emitted;
                w.time_s += r.round_s;
            }
            self.dflash_by_mode[usize::from(r.sampled)]
                .record(r.width, r.accepted, r.round_s, r.mtp_width);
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
            self.mtp_by_mode[usize::from(r.sampled)]
                .record(r.width, r.accepted, r.round_s, r.mtp_width);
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
        let (label, mode_tables) = if self.dflash_rounds > 0 {
            ("dflash", &self.dflash_by_mode)
        } else {
            ("mtp", &self.mtp_by_mode)
        };
        let modes = ["greedy", "sampled"]
            .iter()
            .zip(mode_tables)
            .filter(|(_, mode)| mode.rounds > 0)
            .map(|(name, mode)| {
                format!(
                    "{name}={}/{} positions={}",
                    mode.accepted,
                    mode.drafted,
                    mode.position_summary()
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "{label} rounds={} accepted={}/{} ({:.0}%) confirmed/round={:.2} draft={:.2}s verify={:.2}s suffix={}/{} in {} rounds{} {}",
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
            modes,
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
    source: CopySource,
}

struct MtpDraft {
    tokens: Vec<u32>,
    margins: Vec<f32>,
    /// Draft distribution of each MTP token; `None` for greedy drafts and
    /// tokens appended from earlier text.
    distributions: Vec<Option<SampledDist>>,
    /// Where an extension by earlier text came from.
    extension: Option<CopySource>,
}

/// Target rows waiting to be appended to the MTP KV after copy-only rounds.
#[derive(Clone, Debug, Default)]
struct MtpKvQueue {
    hidden: Vec<f32>,
    tokens: Vec<u32>,
}

impl MtpKvQueue {
    fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    fn push(
        &mut self,
        hidden: &[f32],
        tokens: &[u32],
        n_embd: usize,
        kv_window: usize,
    ) {
        debug_assert_eq!(hidden.len(), tokens.len() * n_embd);
        if tokens.is_empty() {
            return;
        }
        self.hidden.extend_from_slice(hidden);
        self.tokens.extend_from_slice(tokens);
        if self.tokens.len() > kv_window {
            let drop = self.tokens.len() - kv_window;
            self.tokens.drain(..drop);
            self.hidden.drain(..drop * n_embd);
        }
    }
}

/// Drafting state of one answer.
pub struct SpecSession {
    cfg: SpecConfig,
    pub stats: SpecStats,
    /// Token before `current`.
    prev: u32,
    suffix: Option<SuffixDrafter>,
    /// Texts of the prompt in other forms the answer may repeat.
    files: Vec<Vec<usize>>,
    copy_len: CopyLength,
    copy_resume: CopyResume,
    copy_accept: CopyAcceptance,
    mtp_kv_pending: MtpKvQueue,
    /// Draft width chosen per round; absent with a fixed width.
    policy: Option<WidthPolicy>,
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

fn check_width(width: usize, dflash: bool) -> Result<(), String> {
    let max = if dflash { MAX_DFLASH_WIDTH } else { MAX_SPEC_WIDTH };
    if (1..=max).contains(&width) {
        Ok(())
    } else {
        Err(format!("draft width must be 1..={max}, got {width}"))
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

/// How many drafted tokens to verify.  Sampled verification must not drop
/// drafts after seeing their tokens: `keep` depends on token margins and
/// expert misses, so truncating there would change the proposal distribution
/// from the `q` used by rejection sampling and bias the target distribution.
fn keep_verified_drafts(
    policy: &WidthPolicy,
    margins: &[f32],
    misses: &[f64],
    drafted: usize,
    sampled: bool,
) -> usize {
    if sampled {
        drafted
    } else {
        policy.keep(margins, misses, false)
    }
}

impl SpecSession {
    /// `last_hidden` is the target hidden state of the last prompt token.
    pub fn new(cfg: SpecConfig, prompt: &[usize], last_hidden: Vec<f32>) -> Result<Self, String> {
        check_width(cfg.width, cfg.dflash)?;
        Ok(Self {
            prev: prompt.last().map_or(0, |&t| t as u32),
            suffix: cfg.suffix.then(|| SuffixDrafter::new(prompt)),
            files: Vec::new(),
            stats: SpecStats {
                disabled: cfg.suffix_only,
                ..Default::default()
            },
            copy_len: CopyLength::new(COPY_MAX),
            copy_resume: CopyResume::default(),
            copy_accept: CopyAcceptance::default(),
            mtp_kv_pending: MtpKvQueue::default(),
            policy: cfg.auto.then(WidthPolicy::default),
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

    /// Also copy from texts prepared by [`crate::file_copy::FileCopies`].
    pub fn with_files(mut self, files: Vec<Vec<usize>>) -> Self {
        self.files = files;
        self
    }

    /// Start from what [`Self::into_widths`] of an earlier answer returned.
    pub fn with_widths(mut self, widths: Option<WidthPolicy>) -> Self {
        if self.policy.is_some() && widths.is_some() {
            self.policy = widths;
        }
        self
    }

    /// Acceptance and costs measured so far.
    pub fn into_widths(self) -> Option<WidthPolicy> {
        self.policy
    }

    fn remember(&mut self, token: u32) {
        if let Some(s) = self.suffix.as_mut() {
            s.push(token as usize, true);
        }
    }

    /// `width` is the round's MTP draft width and the shortest useful draft;
    /// long copies may go on to `limit` tokens.
    fn suffix_draft(&self, width: usize, limit: usize) -> Option<SuffixDraft> {
        let max_len = self.copy_len.get().clamp(width, limit.max(width));
        let min_len = match self.cfg.suffix_min {
            0 => width,
            n => n.min(width),
        };
        let suffix = self.suffix.as_ref()?;
        let hist = suffix.history();
        let key = self.cfg.suffix_key;
        let chat = suffix.find_long(max_len, min_len, key);
        // Line numbers and JSON escapes interrupt a match in the chat, so the
        // source with the longer match is the better one.
        let known = chat
            .as_ref()
            .map_or(0, |r| common_tail(&hist[..r.start], hist, usize::MAX));
        let source = find_in_files(hist, &self.files, known, key, min_len, max_len)
            .or(chat.map(|range| CopySource { file: None, range }))
            .or_else(|| self.copy_resume.find(hist, &self.files, max_len, min_len))?;
        let text = match source.file {
            Some(i) => self.files.get(i)?,
            None => hist,
        };
        let tokens = text[source.range.clone()]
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
            AUTO_SPEC_WIDTH
        } else {
            self.cfg.width
        }
        .min(remaining - 1);
        // With MTP off, the suffix drafter stays available until a trial shows
        // that it is slower than the warm ordinary rate.
        let suffix_allowed = self.cfg.suffix_only || !self.stats.auto_suffix_disabled;
        // Most draft tokens that copied text may bring a round to.
        let limit = if self.suffix.is_some() {
            model.prepare_wide_verify(COPY_MAX + 1, stream)? - 1
        } else {
            VERIFY_MAX_TOKENS - 1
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

    /// One greedy round drafted by the single-line DFlash-2 drafter.
    ///
    /// DFlash proposes `width` rows in one block pass.  `WidthPolicy` still
    /// chooses how many of them are worth verifying from their selector margins
    /// and the expected expert misses.  The target verifies the candidates and
    /// captures its taps; only the committed rows are written back into the
    /// DFlash KV cache, so the next round starts from the target's own context.
    pub fn step_dflash_greedy(
        &mut self,
        model: &mut NanoFullModel,
        dflash: &mut NanoDFlash,
        current: u32,
        remaining: usize,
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
        let start_pos = model.state.pos;
        let mut width = if self.cfg.auto {
            AUTO_SPEC_WIDTH
        } else {
            self.cfg.width
        }
        .min(MAX_DFLASH_WIDTH)
        .min(remaining - 1)
        .max(1);
        let verify_cap = model.prepare_wide_verify(width + 1, stream)?;
        width = width.min(verify_cap.saturating_sub(1)).max(1);
        let copy_cap = if self.suffix.is_some() {
            model.prepare_wide_verify(COPY_MAX + 1, stream)?
        } else {
            verify_cap
        };
        let limit = copy_cap.saturating_sub(1).min(remaining - 1);

        let suffix_allowed = self.cfg.suffix_only || !self.stats.auto_suffix_disabled;
        let suffix_draft = if !self.cfg.suffix || (self.stats.disabled && !suffix_allowed) {
            None
        } else {
            self.suffix_draft(width.min(MAX_SPEC_WIDTH), limit)
        };
        let suffix = suffix_draft.is_some();
        let round_start = Instant::now();
        let draft_start = Instant::now();

        let w = &mut model.moe.warehouse;
        w.begin_read_ahead();
        w.read_ahead(self.prev, current);
        if let Some(d) = suffix_draft.as_ref() {
            let mut prev = current;
            for &token in &d.tokens {
                w.read_ahead(prev, token);
                prev = token;
            }
        }
        let source = suffix_draft.as_ref().map(|d| d.source.clone());
        let (mut drafts, mut margins) = match suffix_draft {
            Some(d) => (d.tokens, Vec::new()),
            None => {
                let (tokens, margins) = dflash.model.propose_with_margins(
                    current as usize,
                    start_pos,
                    width,
                    model,
                    &mut dflash.state,
                    stream,
                )?;
                let tokens = tokens
                    .into_iter()
                    .map(|t| {
                        u32::try_from(t)
                            .map_err(|_| format!("DFlash token id {t} overflows u32"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                (tokens, margins)
            }
        };
        let draft_s = draft_start.elapsed().as_secs_f64();
        let judged = !margins.is_empty() && margins.len() == drafts.len();
        let mut misses = 0.0;
        if let (Some(p), true) = (&self.policy, judged) {
            let mut prev = self.prev;
            let per_token: Vec<f64> = std::iter::once(&current)
                .chain(&drafts)
                .map(|&t| {
                    self.misses(
                        &model.moe.warehouse,
                        std::mem::replace(&mut prev, t),
                        t,
                    )
                })
                .collect();
            // DFlash scores its block rows in one pass, so the usual
            // draft-by-draft `go_on` loop cannot stop the GPU early.  Apply
            // the same decision to the already-scored margins instead, then
            // let `keep` trim the candidate batch once more using miss cost.
            let mut chosen = drafts.len();
            for k in 1..drafts.len() {
                if !p.go_on(&margins[..k], &per_token[..=k], false) {
                    chosen = k;
                    break;
                }
            }
            drafts.truncate(chosen);
            margins.truncate(chosen);
            let keep = keep_verified_drafts(p, &margins, &per_token, drafts.len(), false);
            drafts.truncate(keep);
            margins.truncate(keep);
            misses = per_token[..=keep].iter().sum();
        }

        let mut candidates = Vec::with_capacity(1 + drafts.len());
        candidates.push(current);
        candidates.extend_from_slice(&drafts);
        model.moe.warehouse.note_verify_tokens(self.prev, &candidates);
        let verify_start = Instant::now();
        let tap_layers = dflash.model.cfg.target_layers.clone();
        let mut plan = model.forward_verify_argmax_taps(
            &candidates,
            self.cfg.timing,
            &mut dflash.taps,
            &tap_layers,
            stream,
        )?;
        let verify_s = verify_start.elapsed().as_secs_f64();

        let mut accepted = 0usize;
        let bonus = loop {
            let token = plan.argmax_ids[accepted];
            if drafts.get(accepted) != Some(&token) {
                break token;
            }
            accepted += 1;
        };
        let kept = 1 + accepted;
        if self.cfg.debug {
            println!(
                "[dflash-round] pos={} current={} drafts={:?} suffix={} margins={:?} target={:?} accepted={} bonus={}",
                plan.start_pos, current, drafts, suffix, margins, plan.argmax_ids, accepted, bonus
            );
        }
        let e = model.cfg.n_embd;
        model.commit_verify(&mut plan, kept, stream)?;
        dflash.model.ingest_taps(
            &dflash.taps,
            kept,
            plan.start_pos,
            &mut dflash.state,
            stream,
        )?;
        self.h_pending = plan.hidden[accepted * e..kept * e].to_vec();
        let record = RoundRecord {
            width: drafts.len(),
            mtp_width: margins.len(),
            accepted,
            round_s: round_start.elapsed().as_secs_f64(),
            verify_s,
            draft_s,
            suffix,
            sampled: false,
            dflash: !suffix,
        };
        self.stats.record(&record);
        if std::env::var_os("SWIK_ROUND_LOG").is_some() {
            eprintln!(
                "[round] dflash={} w={} acc={} draft_ms={:.2} verify_ms={:.2} round_ms={:.2} h2d={}",
                u8::from(record.dflash),
                record.width,
                record.accepted,
                record.draft_s * 1e3,
                record.verify_s * 1e3,
                record.round_s * 1e3,
                model.moe.warehouse.stats().h2d_bytes
            );
        }
        if let (Some(p), true) = (&mut self.policy, judged) {
            p.record_dflash(&margins, accepted, draft_s, verify_s, misses);
        }
        if let Some(source) = source.as_ref() {
            let copied = record.width.saturating_sub(margins.len());
            let accepted_copy = accepted.saturating_sub(margins.len()).min(copied);
            self.copy_accept.record(source, copied, accepted_copy);
        }
        if suffix {
            self.copy_len.update(record.width, accepted);
        }
        candidates.truncate(kept);
        for &token in &candidates[1..] {
            self.remember(token);
        }
        self.prev = candidates[accepted];
        if let (Some(source), Some(s)) = (source, &self.suffix) {
            self.copy_resume.note(source, accepted, s.history().len());
        }
        Ok(SpecRound {
            tokens: candidates,
            next: Some(bonus),
            steps: kept,
            timings: Some(plan.timings),
        })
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
        self.flush_mtp_kv(model, stream)?;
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
    fn extension(&self, drafts: &[u32], limit: usize) -> Option<CopyDraft> {
        copy_after_drafts_scored(
            self.suffix.as_ref()?.history(),
            &self.files,
            drafts,
            EXTEND_KEY,
            self.copy_len.get().min(limit.saturating_sub(drafts.len())),
            &self.copy_accept,
        )
    }

    /// Expected misses of `token`; an unknown token counts as an average one.
    fn misses(&self, warehouse: &ExpertWarehouse, prev: u32, token: u32) -> f64 {
        warehouse
            .expected_misses(prev, token)
            .or(self.policy.as_ref().map(|p| p.mean_misses()))
            .unwrap_or(0.0)
    }

    /// Draft with the MTP block; the first entry it appends to the draft KV is
    /// the pair for `current`.  `draws` is a copy of the answer's sampler, and
    /// each draft also returns the distribution it was drawn from so the
    /// verifier can apply standard speculative acceptance.
    #[allow(clippy::too_many_arguments)]
    fn mtp_draft(
        &self,
        model: &mut NanoFullModel,
        current: u32,
        width: usize,
        limit: usize,
        mut draws: Option<TokenSampler>,
        stream: &GpuStream,
    ) -> Result<MtpDraft, String> {
        let NanoFullModel { gpu, cpu, mtp, moe, .. } = model;
        let mtp = mtp.as_mut().ok_or("MTP model is missing")?;
        let hist = self.suffix.as_ref().map_or(&[][..], |s| s.history());
        let head_rows = draft_head_rows(hist, cpu.cfg.n_vocab);
        let mut drafts = Vec::with_capacity(width);
        let mut margins = Vec::with_capacity(width);
        let mut distributions = Vec::with_capacity(width);
        let mut extension = None;
        let sampled = draws.is_some();
        let mut token = current;
        let mut h_host = Some(self.h_pending.clone());
        let mut misses = vec![self.misses(&moe.warehouse, self.prev, current)];
        for _ in 0..width {
            let (draft, margin, distribution) = if mtp.calibration {
                let h = h_host.take().ok_or("MTP hidden state is missing")?;
                let out =
                    mtp.forward_step_with_options(gpu, &cpu.gguf, &h, token, false, true, stream)?;
                h_host = Some(out.hidden);
                (
                    out.next_token.ok_or("MTP produced no draft token")?,
                    f32::MAX,
                    None,
                )
            } else {
                // Later steps chain from the hidden state left on the GPU.
                let h = h_host.take();
                mtp.forward_draft_step_gpu(
                    gpu,
                    &cpu.gguf,
                    h.as_deref(),
                    token,
                    head_rows,
                    draws.as_mut(),
                    stream,
                )?
            };
            moe.warehouse.read_ahead(token, draft);
            misses.push(self.misses(&moe.warehouse, token, draft));
            drafts.push(draft);
            margins.push(margin);
            distributions.push(distribution);
            token = draft;
            if margin >= EXTEND_MARGIN {
                if let Some(more) = self.extension(&drafts, limit) {
                    let extra = more.tokens.len();
                    drafts.extend(more.tokens);
                    distributions.extend(std::iter::repeat_n(None, extra));
                    extension = Some(more.source);
                    break;
                }
            }
            if self
                .policy
                .as_ref()
                .is_some_and(|p| !p.go_on(&margins, &misses, sampled))
            {
                break;
            }
        }
        Ok(MtpDraft {
            tokens: drafts,
            margins,
            distributions,
            extension,
        })
    }

    /// Append target rows deferred during copy rounds, if any.
    fn flush_mtp_kv(
        &mut self,
        model: &mut NanoFullModel,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if self.mtp_kv_pending.is_empty() {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.mtp_kv_pending);
        let NanoFullModel { cpu, mtp, .. } = model;
        let mtp = mtp.as_mut().ok_or("MTP model is missing")?;
        mtp.forward_kv_batch(&cpu.gguf, &pending.hidden, &pending.tokens, stream)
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
        let suffix = suffix_draft.is_some();
        let profile_round = use_mtp && !suffix && mtp_profile::enabled();
        mtp_profile::round_begin(profile_round);
        let verify_prof = std::env::var_os("SWIK_NANO_VERIFY_PROFILE").is_some();
        let wh_round_start = if verify_prof { Some(model.moe.warehouse_stats()) } else { None };
        let round_start = Instant::now();
        let start_cache = if use_mtp {
            if !suffix {
                self.flush_mtp_kv(model, stream)?;
            }
            let mtp = model.mtp.as_mut().ok_or("MTP model is missing")?;
            let entries = 1 + suffix_draft.as_ref().map_or(width, |d| d.tokens.len());
            if !suffix {
                mtp.trim_cache_for(entries, stream)?;
            }
            mtp.cache_tokens()
        } else {
            0
        };
        let draft_start = Instant::now();
        let w = &mut model.moe.warehouse;
        w.begin_read_ahead();
        w.read_ahead(self.prev, current);
        let mut prev = current;
        for &token in suffix_draft.as_ref().map_or(&[][..], |d| &d.tokens) {
            w.read_ahead(prev, token);
            prev = token;
        }
        let source = suffix_draft.as_ref().map(|d| d.source.clone());
        let (mut drafts, mut margins, mut distributions, extension) = match suffix_draft {
            Some(d) => (d.tokens, Vec::new(), Vec::new(), None),
            None => {
                let draws = sampler
                    .as_deref()
                    .map(|s| s.fork_draft(self.stats.rounds + 1));
                let draft = self.mtp_draft(model, current, width, limit, draws, stream)?;
                (
                    draft.tokens,
                    draft.margins,
                    draft.distributions,
                    draft.extension,
                )
            }
        };
        let draft_s = draft_start.elapsed().as_secs_f64();
        let step_s = draft_s / margins.len().max(1) as f64;
        // Copied tokens after the MTP part say nothing about the MTP block.
        let judged = !margins.is_empty() && margins.len() == drafts.len();
        let mut misses = 0.0;
        if let (Some(p), true) = (&self.policy, judged) {
            let mut prev = self.prev;
            let per_token: Vec<f64> = std::iter::once(&current)
                .chain(&drafts)
                .map(|&t| self.misses(&model.moe.warehouse, std::mem::replace(&mut prev, t), t))
                .collect();
            let keep = keep_verified_drafts(
                p,
                &margins,
                &per_token,
                drafts.len(),
                sampler.is_some(),
            );
            drafts.truncate(keep);
            margins.truncate(keep);
            distributions.truncate(keep);
            misses = per_token[..=keep].iter().sum();
        }

        let mut candidates = Vec::with_capacity(1 + drafts.len());
        candidates.push(current);
        candidates.extend_from_slice(&drafts);
        model.moe.warehouse.note_verify_tokens(self.prev, &candidates);
        let verify_snap = if verify_prof {
            Some((model.moe.verify_prof_stats(), model.moe.verify_union_stats(), model.moe.warehouse_stats()))
        } else {
            None
        };
        let profile_before = if profile_round {
            Some(model.moe.warehouse_stats())
        } else {
            None
        };
        let verify_start = Instant::now();
        let mut plan = if let Some(s) = sampler.as_deref() {
            model.forward_verify_sampled(&candidates, s.window(), self.cfg.timing, stream)?
        } else {
            model.forward_verify_argmax_timed(&candidates, self.cfg.timing, stream)?
        };
        let verify_s = verify_start.elapsed().as_secs_f64();
        let profile_after = if profile_round {
            Some(model.moe.warehouse_stats())
        } else {
            None
        };

        let mut accepted = 0usize;
        let bonus = loop {
            match sampler.as_deref_mut() {
                Some(s) => {
                    let target = model.verify_distribution(&plan, accepted, s)?;
                    let Some(&draft) = drafts.get(accepted) else {
                        break s.sample_distribution(&target);
                    };
                    let proposal = distributions
                        .get(accepted)
                        .and_then(|d| d.as_ref())
                        .cloned()
                        .unwrap_or_else(|| SampledDist::delta(draft));
                    if s.accept_draft(&target, &proposal, draft) {
                        accepted += 1;
                    } else {
                        break s.sample_residual(&target, &proposal);
                    }
                }
                None => {
                    let token = plan.argmax_ids[accepted];
                    if drafts.get(accepted) != Some(&token) {
                        break token;
                    }
                    accepted += 1;
                }
            }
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
            if suffix || extension.is_some() {
                // Copy rounds need no draft KV until the next MTP round.  Keep
                // their target rows for then instead of rebuilding the draft
                // KV after every copied passage.
                let window = model.mtp.as_ref().map_or(0, |m| m.kv_window);
                if suffix {
                    let mut rows = Vec::with_capacity(kept * e);
                    rows.extend_from_slice(&self.h_pending);
                    rows.extend_from_slice(&plan.hidden[..(kept - 1) * e]);
                    self.mtp_kv_pending
                        .push(&rows, &candidates[..kept], e, window);
                } else {
                    // The draft step already appended `current`; keep only
                    // that pair and queue the verified rows after it.
                    let mtp = model.mtp.as_mut().ok_or("MTP model is missing")?;
                    mtp.truncate_cache(start_cache + 1)?;
                    let rows = &plan.hidden[..(kept - 1) * e];
                    self.mtp_kv_pending
                        .push(rows, &candidates[1..kept], e, window);
                }
            } else {
                // Rebuild the draft KV of every kept token from the target
                // hidden rows.  The first MTP draft step already did so for
                // `current`.
                let mtp = model.mtp.as_mut().ok_or("MTP model is missing")?;
                let gguf = &model.cpu.gguf;
                let ready = 1usize;
                mtp.truncate_cache(start_cache + ready)?;
                if ready < kept {
                    let rows =
                        &plan.hidden[ready.saturating_sub(1) * e..(kept - 1) * e];
                    mtp.forward_kv_batch(gguf, rows, &candidates[ready..kept], stream)?;
                }
            }
        }
        self.h_pending = plan.hidden[accepted * e..kept * e].to_vec();
        let record = RoundRecord {
            width: drafts.len(),
            mtp_width: margins.len(),
            accepted,
            round_s: round_start.elapsed().as_secs_f64(),
            verify_s,
            draft_s,
            suffix,
            sampled: sampler.is_some(),
            dflash: false,
        };
        if verify_prof {
            let snap = verify_snap.unwrap();
            let wh0 = wh_round_start.unwrap();
            let p_end = model.moe.verify_prof_stats();
            let u_end = model.moe.verify_union_stats();
            let wh_end = model.moe.warehouse_stats();
            let t = &plan.timings;
            println!(
                "[verify-prof] width={} accepted={} kept={} round_ms={:.3} draft_ms={:.3} verify_ms={:.3} total_ms={:.3} | router={:.3} copy={:.3} experts={:.3} gdp={:.3} attn={:.3} output={:.3} other={:.3} | miss_groups={} miss_items={} unique_experts={} moe_layers={} verify_tokens={} | h2d_draft={} h2d_verify={} ssd_verify={} vram_loads_draft={} vram_loads_verify={}",
                record.width, record.accepted, 1 + record.accepted,
                record.round_s * 1e3, record.draft_s * 1e3, record.verify_s * 1e3, t.total_s * 1e3,
                t.router_s * 1e3, t.copy_s * 1e3, t.experts_s * 1e3, t.gdp_s * 1e3,
                t.attention_s * 1e3, t.output_s * 1e3, t.other_s * 1e3,
                p_end.3 - snap.0.3, p_end.4 - snap.0.4,
                u_end.0 - snap.1.0, u_end.1 - snap.1.1, u_end.2 - snap.1.2,
                snap.2.h2d_bytes - wh0.h2d_bytes,
                wh_end.h2d_bytes - snap.2.h2d_bytes,
                wh_end.ssd_bytes - snap.2.ssd_bytes,
                snap.2.vram_loads - wh0.vram_loads,
                wh_end.vram_loads - snap.2.vram_loads,
            );
        }
        self.stats.record(&record);
        if std::env::var_os("SWIK_ROUND_LOG").is_some() {
            eprintln!(
                "[round] dflash={} w={} acc={} draft_ms={:.2} verify_ms={:.2} round_ms={:.2} h2d={}",
                u8::from(record.dflash),
                record.width,
                record.accepted,
                record.draft_s * 1e3,
                record.verify_s * 1e3,
                record.round_s * 1e3,
                model.moe.warehouse.stats().h2d_bytes
            );
        }
        if let (Some(p), true) = (&mut self.policy, judged) {
            p.record(
                &margins,
                accepted,
                step_s,
                verify_s,
                misses,
                sampler.is_some(),
            );
        }
        if let Some(source) = extension.as_ref() {
            let copied = record.width.saturating_sub(margins.len());
            let accepted_copy = accepted.saturating_sub(margins.len()).min(copied);
            self.copy_accept.record(source, copied, accepted_copy);
        }
        if suffix {
            self.copy_len.update(record.width, accepted);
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
        if let (Some(source), Some(s)) = (source, &self.suffix) {
            self.copy_resume.note(source, accepted, s.history().len());
        }
        if profile_round {
            let (h2d_bytes, ssd_bytes, ssd_reads) = match (&profile_before, &profile_after) {
                (Some(before), Some(after)) => (
                    after.h2d_bytes.saturating_sub(before.h2d_bytes),
                    after.ssd_bytes.saturating_sub(before.ssd_bytes),
                    after.ssd_reads.saturating_sub(before.ssd_reads),
                ),
                _ => (0, 0, 0),
            };
            mtp_profile::round_end(mtp_profile::RoundEnd {
                round_ms: record.round_s * 1e3,
                draft_ms: record.draft_s * 1e3,
                verify_ms: record.verify_s * 1e3,
                h2d_bytes,
                ssd_bytes,
                ssd_reads,
            });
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

    #[test]
    fn a_file_without_line_numbers_wins_over_the_listing() {
        // The chat holds lines 10.. and 20.. with numbers 91 and 92 between.
        let mut prompt = vec![91, 10, 11, 12, 13, 14, 15, 16, 17, 92, 20, 21, 22, 23, 1];
        let files = vec![vec![10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23]];
        prompt.extend(10..18);
        let s = SpecSession::new(SpecConfig::default(), &prompt, vec![0.0; 4]).unwrap();
        assert_eq!(s.suffix_draft(3, 7).unwrap().tokens[0], 92);
        let mut s = s.with_files(files);
        // Both match eight tokens so far; one more line decides.
        s.remember(20);
        let d = s.suffix_draft(3, 7).unwrap();
        assert_eq!((d.tokens, d.source.file), (vec![21, 22, 23], Some(0)));
    }

    #[test]
    fn measured_widths_pass_to_the_next_answer() {
        let auto = SpecConfig { auto: true, ..Default::default() };
        let mut first = session(auto.clone());
        for _ in 0..20 {
            first.policy.as_mut().unwrap().record(
                &[1.0],
                0,
                0.002,
                0.02,
                3.0,
                false,
            );
        }
        let next = session(auto).with_widths(first.into_widths());
        assert!(next.policy.as_ref().unwrap().mean_misses() > 1.0);
        let fixed = SpecConfig { auto: false, ..Default::default() };
        assert!(session(fixed).with_widths(next.into_widths()).policy.is_none());
    }

    fn record(width: usize, accepted: usize, round_s: f64, suffix: bool) -> RoundRecord {
        RoundRecord {
            width,
            mtp_width: if suffix { 0 } else { width },
            accepted,
            round_s,
            verify_s: round_s,
            draft_s: 0.0,
            suffix,
            sampled: false,
            dflash: false,
        }
    }

    fn session(cfg: SpecConfig) -> SpecSession {
        SpecSession::new(cfg, &[1, 2, 3], vec![0.0; 4]).unwrap()
    }

    #[test]
    fn dflash_width_and_statistics_are_separate() {
        let cfg = SpecConfig {
            dflash: true,
            width: MAX_DFLASH_WIDTH,
            ..Default::default()
        };
        assert!(SpecSession::new(cfg, &[1], vec![0.0; 4]).is_ok());
        let mut s = session(SpecConfig {
            dflash: true,
            ..Default::default()
        });
        s.stats.record(&RoundRecord {
            width: 2,
            mtp_width: 2,
            accepted: 1,
            round_s: 0.02,
            verify_s: 0.015,
            draft_s: 0.005,
            suffix: false,
            sampled: false,
            dflash: true,
        });
        assert_eq!(s.stats.dflash_rounds, 1);
        assert_eq!(s.stats.mtp_rounds, 0);
        assert_eq!(s.stats.dflash_by_mode[0].accepted, 1);
        assert!(s.stats.summary().starts_with("dflash rounds=1"));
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
        assert_eq!(s.mtp_by_mode[0].rounds, 1);
        assert_eq!(s.mtp_by_mode[0].position_seen[..3], [1, 1, 1]);
        assert_eq!(s.mtp_by_mode[0].position_accepted[..3], [1, 1, 0]);
        assert_eq!(s.mtp_by_mode[1].rounds, 0);
    }

    #[test]
    fn deferred_mtp_kv_keeps_the_newest_pairs() {
        let mut q = MtpKvQueue::default();
        assert!(q.is_empty());
        // Two rows, two columns: row values identify their token.
        q.push(&[3.0, 3.0, 4.0, 4.0], &[3, 4], 2, 3);
        q.push(&[5.0, 5.0, 6.0, 6.0], &[5, 6], 2, 3);
        assert_eq!(q.tokens, [4, 5, 6]);
        assert_eq!(q.hidden, [4.0, 4.0, 5.0, 5.0, 6.0, 6.0]);
    }

    #[test]
    fn greedy_and_sampled_mtp_statistics_are_separate() {
        let mut s = SpecStats::default();
        s.record(&record(2, 1, 0.1, false));
        let mut sampled = record(2, 2, 0.1, false);
        sampled.sampled = true;
        s.record(&sampled);
        assert_eq!((s.mtp_by_mode[0].rounds, s.mtp_by_mode[1].rounds), (1, 1));
        assert_eq!(s.mtp_by_mode[0].accepted, 1);
        assert_eq!(s.mtp_by_mode[1].accepted, 2);
        assert_eq!(s.mtp_by_mode[0].position_seen[..2], [1, 1]);
        assert_eq!(s.mtp_by_mode[1].position_accepted[..2], [1, 1]);
    }

    #[test]
    fn sampled_verification_keeps_every_proposal() {
        let mut p = WidthPolicy::default();
        for _ in 0..200 {
            p.record(&[0.2, 0.2], 0, 0.002, 0.02, 0.0, false);
        }
        let margins = [0.2, 0.2];
        let misses = [0.0, 0.0, 0.0];
        assert!(keep_verified_drafts(&p, &margins, &misses, 2, false) < 2);
        assert_eq!(keep_verified_drafts(&p, &margins, &misses, 2, true), 2);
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
