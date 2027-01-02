//! Prompt-state cache for the Nano server backend.
//!
//! The model has one live sequence.  The GDP layers keep a recurrent state
//! that cannot be rewound, while the sparse-attention KV rows can be truncated.
//! This module keeps cheap GDP checkpoints in RAM, truncates the KV cache to the
//! nearest checkpoint that matches the new prompt, and reads only the suffix
//! that changed.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::gpu::GpuStream;
use crate::nano_full::NanoFullModel;

pub const DEFAULT_CHECKPOINT_INTERVAL: usize = 16 * 1024;
pub const DEFAULT_MAX_CHECKPOINTS: usize = 4;

/// Configuration of the prompt-state cache.
#[derive(Clone, Debug)]
pub struct PromptCacheConfig {
    pub enabled: bool,
    /// GDP checkpoint interval in tokens.
    pub checkpoint_interval: usize,
    /// Upper bound on retained GDP checkpoints of one conversation.
    pub max_checkpoints: usize,
}

impl Default for PromptCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            checkpoint_interval: DEFAULT_CHECKPOINT_INTERVAL,
            max_checkpoints: DEFAULT_MAX_CHECKPOINTS,
        }
    }
}

impl PromptCacheConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.checkpoint_interval == 0 {
            return Err("prompt cache checkpoint interval must be >= 1".into());
        }
        if self.max_checkpoints == 0 {
            return Err("prompt cache keeps at least one checkpoint".into());
        }
        Ok(())
    }
}

#[derive(Clone)]
struct GdpSnapshot {
    layers: Vec<Option<(Vec<f32>, Vec<f32>)>>,
}

#[derive(Clone)]
struct Checkpoint {
    pos: usize,
    gdp: GdpSnapshot,
}

struct ActiveConversation {
    id: u64,
    tokens: Vec<u32>,
    checkpoints: Vec<Checkpoint>,
    anchor: Option<usize>,
    /// Position of the checkpoint at the previous prompt end (N-1).
    prompt_end: usize,
    last_used_ns: u64,
}

impl ActiveConversation {
    fn new(id: u64, now: u64) -> Self {
        Self {
            id,
            tokens: Vec::new(),
            checkpoints: Vec::new(),
            anchor: None,
            prompt_end: 0,
            last_used_ns: now,
        }
    }
}

struct Prepared {
    start: usize,
}

pub struct PrefillOutcome {
    pub next_token: Option<u32>,
    pub logits: Option<Vec<f32>>,
    pub cancelled: bool,
    pub reused_tokens: usize,
}

pub struct PromptCache {
    config: PromptCacheConfig,
    active: Option<ActiveConversation>,
    next_id: u64,
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0)
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn best_position(tokens_len: usize, checkpoints: impl Iterator<Item = usize>, limit: usize) -> usize {
    let mut best = if tokens_len <= limit { tokens_len } else { 0 };
    for pos in checkpoints {
        if pos <= limit && pos > best {
            best = pos;
        }
    }
    best
}

fn snapshot_gdp(model: &mut NanoFullModel, stream: &GpuStream) -> Result<GdpSnapshot, String> {
    model.moe.wait_promotions()?;
    stream.sync()?;
    let mut layers = Vec::with_capacity(model.state.gdp.len());
    for layer in &model.state.gdp {
        match layer {
            Some(layer) => layers.push(Some((
                layer.read_state(stream)?,
                layer.read_conv(stream)?,
            ))),
            None => layers.push(None),
        }
    }
    stream.sync()?;
    Ok(GdpSnapshot { layers })
}

fn restore_gdp(
    model: &mut NanoFullModel,
    snapshot: &GdpSnapshot,
    stream: &GpuStream,
) -> Result<(), String> {
    if snapshot.layers.len() != model.state.gdp.len() {
        return Err(format!(
            "GDP checkpoint has {} layers, model has {}",
            snapshot.layers.len(),
            model.state.gdp.len()
        ));
    }
    model.moe.wait_promotions()?;
    for (layer, saved) in model.state.gdp.iter_mut().zip(&snapshot.layers) {
        match (layer.as_mut(), saved.as_ref()) {
            (Some(layer), Some((state, conv))) => layer.load_state(state, conv, stream)?,
            (None, None) => {}
            _ => return Err("GDP checkpoint does not match the model layers".into()),
        }
    }
    stream.sync()?;
    Ok(())
}

impl PromptCache {
    pub fn new(config: PromptCacheConfig, _model: &NanoFullModel) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            active: None,
            next_id: 1,
        })
    }

    pub fn config(&self) -> &PromptCacheConfig {
        &self.config
    }

    pub fn active_tokens(&self) -> &[u32] {
        self.active.as_ref().map(|active| active.tokens.as_slice()).unwrap_or(&[])
    }

    pub fn has_active(&self) -> bool {
        self.active.is_some()
    }

    fn fresh_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Drop the active state.  The next request starts from scratch.
    pub fn invalidate_active(&mut self) {
        self.active = None;
    }

    /// Drop every saved and active conversation (diagnostic use).
    pub fn clear_all(&mut self) {
        self.active = None;
    }

    fn validate_active(&mut self, model: &NanoFullModel) {
        let invalid = match &self.active {
            Some(active) => {
                model.state.pos != active.tokens.len()
                    || model.state.kv.tokens() != active.tokens.len()
            }
            None => false,
        };
        if invalid {
            eprintln!("[prompt-cache] dropping active state: model position and cache tokens disagree");
            self.invalidate_active();
        }
    }

    fn rollback_active(
        &mut self,
        model: &mut NanoFullModel,
        pos: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let Some(active) = self.active.as_mut() else {
            return Err("prompt cache has no active conversation to rewind".into());
        };
        if pos > active.tokens.len() || pos > model.state.pos {
            return Err(format!(
                "cache rewind to {pos} beyond active state {}",
                active.tokens.len()
            ));
        }
        if pos == active.tokens.len() && active.tokens.len() == model.state.pos {
            active.checkpoints.retain(|checkpoint| checkpoint.pos <= pos);
            return Ok(());
        }
        let checkpoint = active
            .checkpoints
            .iter()
            .find(|checkpoint| checkpoint.pos == pos)
            .ok_or_else(|| format!("no GDP checkpoint at position {pos}"))?;
        restore_gdp(model, &checkpoint.gdp, stream)?;
        model.state.kv.truncate(pos)?;
        model.state.pos = pos;
        active.tokens.truncate(pos);
        active.checkpoints.retain(|checkpoint| checkpoint.pos <= pos);
        if active.prompt_end > pos {
            active.prompt_end = 0;
        }
        if active.anchor.is_some_and(|anchor| anchor > pos) {
            active.anchor = None;
        }
        Ok(())
    }

    fn set_anchor_after_prepare(&mut self, system_end: Option<usize>) {
        let Some(active) = self.active.as_mut() else {
            return;
        };
        active.anchor = match system_end {
            Some(pos)
                if pos > 0
                    && (pos == active.tokens.len()
                        || active.checkpoints.iter().any(|cp| cp.pos == pos)) =>
            {
                Some(pos)
            }
            _ => None,
        };
    }

    fn finish_prompt(&mut self, prompt_len: usize) {
        let Some(active) = self.active.as_mut() else {
            return;
        };
        active.prompt_end = if prompt_len > 1
            && active
                .checkpoints
                .iter()
                .any(|checkpoint| checkpoint.pos == prompt_len - 1)
        {
            prompt_len - 1
        } else {
            prompt_len
        };
        active.last_used_ns = now_ns();
    }

    fn has_checkpoint(&self, pos: usize) -> bool {
        self.active
            .as_ref()
            .is_some_and(|active| active.checkpoints.iter().any(|cp| cp.pos == pos))
    }

    fn add_checkpoint(
        &mut self,
        model: &mut NanoFullModel,
        pos: usize,
        anchor: bool,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let gdp = snapshot_gdp(model, stream)?;
        let Some(active) = self.active.as_mut() else {
            return Err("prompt cache has no active conversation for a checkpoint".into());
        };
        if active.tokens.len() != pos {
            return Err(format!(
                "checkpoint at {pos} but active conversation has {} tokens",
                active.tokens.len()
            ));
        }
        if anchor {
            active.anchor = Some(pos);
        }
        active.checkpoints.retain(|checkpoint| checkpoint.pos != pos);
        active.checkpoints.push(Checkpoint { pos, gdp });
        active.checkpoints.sort_by_key(|checkpoint| checkpoint.pos);
        let max = self.config.max_checkpoints.max(1);
        while active.checkpoints.len() > max {
            let anchor_pos = active.anchor;
            let newest = pos;
            let index = active
                .checkpoints
                .iter()
                .enumerate()
                .filter(|(_, checkpoint)| {
                    Some(checkpoint.pos) != anchor_pos && checkpoint.pos != newest
                })
                .min_by_key(|(_, checkpoint)| checkpoint.pos)
                .map(|(index, _)| index)
                .or_else(|| {
                    active
                        .checkpoints
                        .iter()
                        .enumerate()
                        .filter(|(_, checkpoint)| Some(checkpoint.pos) != anchor_pos)
                        .min_by_key(|(_, checkpoint)| checkpoint.pos)
                        .map(|(index, _)| index)
                });
            let Some(index) = index else {
                break;
            };
            active.checkpoints.remove(index);
        }
        Ok(())
    }

    pub fn append_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        let Some(active) = self.active.as_mut() else {
            return Err("prompt cache has no active conversation".into());
        };
        active.tokens.extend_from_slice(tokens);
        Ok(())
    }

    pub fn note_forwarded_token(
        &mut self,
        token: u32,
        model: &NanoFullModel,
    ) -> Result<(), String> {
        let Some(active) = self.active.as_mut() else {
            return Err("prompt cache has no active conversation".into());
        };
        if model.state.pos != active.tokens.len() + 1 {
            return Err(format!(
                "after forwarding a token the model is at {}, cache expected {}",
                model.state.pos,
                active.tokens.len() + 1
            ));
        }
        active.tokens.push(token);
        Ok(())
    }

    /// Pick the best checkpoint for `prompt`, restore/rewind it, and return the
    /// position from which the new tokens must be read.
    fn prepare(
        &mut self,
        model: &mut NanoFullModel,
        prompt: &[u32],
        system_end: Option<usize>,
        stream: &GpuStream,
    ) -> Result<Prepared, String> {
        if prompt.is_empty() {
            return Err("prompt cache cannot prepare an empty prompt".into());
        }
        self.validate_active(model);
        let n = prompt.len();
        let max_reuse = n - 1;
        let now = now_ns();

        let active = self.active.as_ref().map(|active| {
            let lcp = common_prefix(&active.tokens, prompt);
            let limit = lcp.min(max_reuse);
            let score = best_position(
                active.tokens.len(),
                active.checkpoints.iter().map(|cp| cp.pos),
                limit,
            );
            (score, lcp)
        });
        let (score, lcp) = active.unwrap_or((0, 0));
        if score == 0 {
            self.active = None;
            model.reset_cache_state(stream)?;
            let id = self.fresh_id();
            self.active = Some(ActiveConversation::new(id, now));
            self.set_anchor_after_prepare(system_end);
            eprintln!("[prompt-cache] conversation {id}: cold start for {n} tokens");
            return Ok(Prepared { start: 0 });
        }
        let (id, prompt_end, tokens_len, old_anchor) = {
            let active = self.active.as_ref().expect("scored active state");
            (active.id, active.prompt_end, active.tokens.len(), active.anchor)
        };
        let continuation = lcp >= tokens_len || (prompt_end > 0 && lcp >= prompt_end);
        if continuation {
            self.rollback_active(model, score, stream)?;
            if let Some(active) = self.active.as_mut() {
                active.last_used_ns = now;
            }
            self.set_anchor_after_prepare(system_end);
            eprintln!("[prompt-cache] conversation {id}: reuse {score} of {n} tokens (active)");
            return Ok(Prepared { start: score });
        }
        // A different branch or conversation.  Stage 1 keeps only the active
        // sequence, so the old suffix is discarded after rewinding.
        let cloned: Vec<Checkpoint> = self
            .active
            .as_ref()
            .expect("scored active state")
            .checkpoints
            .iter()
            .filter(|checkpoint| checkpoint.pos <= score)
            .cloned()
            .collect();
        let rollback_checkpoint = cloned
            .iter()
            .find(|checkpoint| checkpoint.pos == score)
            .cloned();
        if score < tokens_len {
            let checkpoint = rollback_checkpoint
                .ok_or_else(|| format!("no checkpoint at branch position {score}"))?;
            restore_gdp(model, &checkpoint.gdp, stream)?;
            model.state.kv.truncate(score)?;
            model.state.pos = score;
        }
        let id = self.fresh_id();
        let anchor = old_anchor.filter(|&anchor| anchor <= score);
        self.active = Some(ActiveConversation {
            id,
            tokens: prompt[..score].to_vec(),
            checkpoints: cloned,
            anchor,
            prompt_end: 0,
            last_used_ns: now,
        });
        self.set_anchor_after_prepare(system_end);
        eprintln!("[prompt-cache] conversation {id}: branch at {score} of {n} tokens");
        Ok(Prepared { start: score })
    }
}

/// Read `prompt` through the cache.  The caller must call [`PromptCache::invalidate_active`]
/// when this returns an error or `cancelled`.
pub fn prefill_cached(
    model: &mut NanoFullModel,
    cache: &mut PromptCache,
    prompt: &[u32],
    system_end: Option<usize>,
    want_logits: bool,
    want_next: bool,
    prefill_chunk: usize,
    no_prefill_batch: bool,
    cancel: &std::sync::atomic::AtomicBool,
    stream: &GpuStream,
) -> Result<PrefillOutcome, String> {
    use std::sync::atomic::Ordering;

    if prefill_chunk == 0 {
        return Err("prefill chunk must be >= 1".into());
    }
    let prepared = match cache.prepare(model, prompt, system_end, stream) {
        Ok(prepared) => prepared,
        Err(error) => {
            cache.invalidate_active();
            return Err(error);
        }
    };
    let start = prepared.start;
    let n = prompt.len();
    let interval = cache.config.checkpoint_interval;

    let mut targets: Vec<usize> = Vec::new();
    let mut pos = if start > 0 && start % interval == 0 {
        start
    } else {
        ((start / interval) + 1) * interval
    };
    while pos <= n - 1 {
        targets.push(pos);
        pos += interval;
    }
    if let Some(anchor) = system_end {
        if anchor > 0 && anchor <= n && !targets.contains(&anchor) {
            targets.push(anchor);
        }
    }
    if n > 1 && !targets.contains(&(n - 1)) {
        targets.push(n - 1);
    }
    targets.retain(|&pos| pos > 0 && pos <= n);
    targets.sort_unstable();
    targets.dedup();
    let pre_targets: Vec<usize> = targets
        .iter()
        .copied()
        .filter(|&pos| pos >= start && pos <= n - 1)
        .collect();

    let mut next_token = None;
    let mut logits = None;
    let mut cancelled = false;
    let mut position = start;

    let checkpoint_at = |cache: &mut PromptCache,
                         model: &mut NanoFullModel,
                         pos: usize,
                         is_anchor: bool|
     -> Result<(), String> {
        cache.add_checkpoint(model, pos, is_anchor, stream)
    };

    // A checkpoint exactly at the resumed position is valid state and must be
    // kept for an exact repeat of the same prompt.
    if pre_targets.contains(&start) && start > 0 && !cache.has_checkpoint(start) {
        let is_anchor = system_end == Some(start);
        if let Err(error) = checkpoint_at(cache, model, start, is_anchor) {
            cache.invalidate_active();
            return Err(error);
        }
    }

    let remaining = n - start;
    let batched = remaining > 100 && !no_prefill_batch;
    let mut target_index = pre_targets.partition_point(|&pos| pos <= start);
    while target_index < pre_targets.len() && pre_targets[target_index] == start {
        target_index += 1;
    }

    if batched {
        while position < n {
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            let next_target = pre_targets
                .get(target_index)
                .copied()
                .unwrap_or(n);
            let end = (position + prefill_chunk).min(next_target).min(n);
            let part = &prompt[position..end];
            let last = end == n;
            let step = model.forward_prompt_chunk(
                part,
                last && want_logits,
                last && want_next,
                false,
                stream,
            );
            let step = match step {
                Ok(step) => step,
                Err(error) => {
                    cache.invalidate_active();
                    return Err(error);
                }
            };
            if let Err(error) = cache.append_tokens(part) {
                cache.invalidate_active();
                return Err(error);
            }
            position = end;
            if targets.contains(&position) && position <= n - 1 {
                let is_anchor = system_end == Some(position);
                if let Err(error) = checkpoint_at(cache, model, position, is_anchor) {
                    cache.invalidate_active();
                    return Err(error);
                }
            }
            if last {
                next_token = step.next_token;
                logits = step.logits;
            }
            while target_index < pre_targets.len() && pre_targets[target_index] <= position {
                target_index += 1;
            }
        }
    } else {
        while position < n {
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            let token = prompt[position];
            let last = position + 1 == n;
            let step = model.forward_token(
                token,
                last && want_logits,
                last && want_next,
                false,
                stream,
            );
            let step = match step {
                Ok(step) => step,
                Err(error) => {
                    cache.invalidate_active();
                    return Err(error);
                }
            };
            if let Err(error) = cache.append_tokens(&[token]) {
                cache.invalidate_active();
                return Err(error);
            }
            position += 1;
            if targets.contains(&position) && position <= n - 1 {
                let is_anchor = system_end == Some(position);
                if let Err(error) = checkpoint_at(cache, model, position, is_anchor) {
                    cache.invalidate_active();
                    return Err(error);
                }
            }
            if last {
                next_token = step.next_token;
                logits = step.logits;
            }
        }
    }

    if cancelled {
        cache.invalidate_active();
        return Ok(PrefillOutcome {
            next_token: None,
            logits: None,
            cancelled: true,
            reused_tokens: start,
        });
    }

    if let Some(anchor) = system_end {
        if anchor == n && targets.contains(&anchor) && !cache.has_checkpoint(anchor) {
            if let Err(error) = checkpoint_at(cache, model, anchor, true) {
                cache.invalidate_active();
                return Err(error);
            }
        }
    }
    cache.finish_prompt(n);
    Ok(PrefillOutcome {
        next_token,
        logits,
        cancelled: false,
        reused_tokens: start,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_position_prefers_the_live_state_only_when_it_fits() {
        assert_eq!(best_position(10, [2, 6, 9].into_iter(), 9), 9);
        assert_eq!(best_position(10, [2, 6, 9].into_iter(), 8), 6);
        assert_eq!(best_position(10, [2, 6, 9].into_iter(), 1), 0);
        assert_eq!(best_position(10, [2, 6, 9].into_iter(), 10), 10);
        assert_eq!(common_prefix(&[1, 2, 3, 4], &[1, 2, 9]), 2);
    }
}
