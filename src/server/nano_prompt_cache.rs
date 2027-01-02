//! Prompt-state cache for the Nano server backend.
//!
//! The model has one live sequence.  The GDP layers keep a recurrent state
//! that cannot be rewound, while the sparse-attention KV rows can be truncated.
//! This module keeps cheap GDP checkpoints in RAM, truncates the KV cache to the
//! nearest checkpoint that matches the new prompt, and reads only the suffix
//! that changed.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::gpu::{self, GpuStream};
use crate::nano_full::NanoFullModel;

pub const DEFAULT_CHECKPOINT_INTERVAL: usize = 16 * 1024;
pub const DEFAULT_MAX_CHECKPOINTS: usize = 4;
pub const DEFAULT_RAM_CACHE_GIB: f64 = 2.0;
const GIB: u64 = 1 << 30;

/// Byte limit of the prompt cache's RAM tier.
pub fn gib_bytes(gib: f64) -> Result<u64, String> {
    if !gib.is_finite() || gib < 0.0 {
        return Err(format!("invalid prompt cache size {gib} GiB"));
    }
    Ok((gib * GIB as f64).round() as u64)
}

/// Configuration of the prompt-state cache.
#[derive(Clone, Debug)]
pub struct PromptCacheConfig {
    pub enabled: bool,
    /// GDP checkpoint interval in tokens.
    pub checkpoint_interval: usize,
    /// Upper bound on retained GDP checkpoints of one conversation.
    pub max_checkpoints: usize,
    /// Total RAM budget for saved conversations and active checkpoints.
    pub ram_limit_bytes: u64,
}

impl Default for PromptCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            checkpoint_interval: DEFAULT_CHECKPOINT_INTERVAL,
            max_checkpoints: DEFAULT_MAX_CHECKPOINTS,
            ram_limit_bytes: (DEFAULT_RAM_CACHE_GIB * GIB as f64) as u64,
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

impl GdpSnapshot {
    fn bytes(&self) -> u64 {
        self.layers
            .iter()
            .flatten()
            .map(|(state, conv)| ((state.len() + conv.len()) * 4) as u64)
            .sum()
    }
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

    fn ram_bytes(&self) -> u64 {
        (self.tokens.len() * 4) as u64
            + self
                .checkpoints
                .iter()
                .map(|checkpoint| checkpoint.gdp.bytes())
                .sum::<u64>()
    }
}

struct RamConversation {
    id: u64,
    tokens: Vec<u32>,
    live_gdp: GdpSnapshot,
    live_kv: Vec<u8>,
    checkpoints: Vec<Checkpoint>,
    anchor: Option<usize>,
    prompt_end: usize,
    last_used_ns: u64,
    bytes: u64,
}

impl RamConversation {
    fn new(
        id: u64,
        tokens: Vec<u32>,
        live_gdp: GdpSnapshot,
        live_kv: Vec<u8>,
        checkpoints: Vec<Checkpoint>,
        anchor: Option<usize>,
        prompt_end: usize,
        last_used_ns: u64,
    ) -> Self {
        let bytes = (tokens.len() * 4) as u64
            + live_gdp.bytes()
            + live_kv.len() as u64
            + checkpoints
                .iter()
                .map(|checkpoint| checkpoint.gdp.bytes())
                .sum::<u64>();
        Self {
            id,
            tokens,
            live_gdp,
            live_kv,
            checkpoints,
            anchor,
            prompt_end,
            last_used_ns,
            bytes,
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
    stored: Vec<RamConversation>,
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

fn snapshot_kv(
    model: &NanoFullModel,
    tokens: usize,
    stream: &GpuStream,
) -> Result<Vec<u8>, String> {
    let spans = model.state.kv.row_spans(tokens)?;
    let total: usize = spans.iter().map(|(_, bytes)| *bytes).sum();
    let mut out = vec![0u8; total];
    let mut offset = 0usize;
    for (addr, bytes) in spans {
        if bytes == 0 {
            continue;
        }
        // SAFETY: `offset + bytes <= out.len()` and the device range belongs
        // to the cache's own chunks.
        unsafe {
            gpu::memcpy_d2h_async(
                out.as_mut_ptr().add(offset).cast(),
                addr as *const _,
                bytes,
                Some(stream),
            )?;
        }
        offset += bytes;
    }
    stream.sync()?;
    Ok(out)
}

fn restore_kv(
    model: &mut NanoFullModel,
    tokens: usize,
    bytes: &[u8],
    stream: &GpuStream,
) -> Result<(), String> {
    model.state.kv.resume_at(tokens, stream)?;
    let spans = model.state.kv.row_spans(tokens)?;
    let total: usize = spans.iter().map(|(_, length)| *length).sum();
    if total != bytes.len() {
        return Err(format!(
            "KV state has {} bytes, expected {total}",
            bytes.len()
        ));
    }
    let mut offset = 0usize;
    for (addr, length) in spans {
        if length == 0 {
            continue;
        }
        // SAFETY: `offset + length <= bytes.len()` and the device range
        // belongs to the cache's own chunks.
        unsafe {
            gpu::memcpy_h2d_async(
                addr as *mut _,
                bytes.as_ptr().add(offset).cast(),
                length,
                Some(stream),
            )?;
        }
        offset += length;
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
            stored: Vec::new(),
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
        let Some(active) = self.active.take() else {
            return;
        };
        self.stored.retain(|entry| entry.id != active.id);
    }

    /// Drop every saved and active conversation (diagnostic use).
    pub fn clear_all(&mut self) {
        self.invalidate_active();
        self.stored.clear();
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

    fn ram_bytes(&self) -> u64 {
        self.stored.iter().map(|entry| entry.bytes).sum::<u64>()
            + self
                .active
                .as_ref()
                .map(|active| active.ram_bytes())
                .unwrap_or(0)
    }

    fn remove_stored_id(&mut self, id: u64) {
        self.stored.retain(|entry| entry.id != id);
    }

    fn trim_ram(&mut self) {
        loop {
            if self.ram_bytes() <= self.config.ram_limit_bytes {
                break;
            }
            let Some(index) = self
                .stored
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.last_used_ns)
                .map(|(index, _)| index)
            else {
                break;
            };
            self.stored.remove(index);
        }
        while self.ram_bytes() > self.config.ram_limit_bytes {
            let Some(active) = self.active.as_mut() else {
                break;
            };
            let anchor = active.anchor;
            let Some(index) = active
                .checkpoints
                .iter()
                .enumerate()
                .filter(|(_, checkpoint)| Some(checkpoint.pos) != anchor)
                .min_by_key(|(_, checkpoint)| checkpoint.pos)
                .map(|(index, _)| index)
            else {
                break;
            };
            active.checkpoints.remove(index);
            if active.prompt_end > 0 && !active.checkpoints.iter().any(|cp| cp.pos == active.prompt_end) {
                active.prompt_end = 0;
            }
        }
    }

    fn spill_active(&mut self, model: &mut NanoFullModel, stream: &GpuStream) -> Result<(), String> {
        let Some(active) = self.active.take() else {
            return Ok(());
        };
        if active.tokens.is_empty() {
            return Ok(());
        }
        if model.state.pos != active.tokens.len()
            || model.state.kv.tokens() != active.tokens.len()
        {
            return Err("cannot save active conversation: model state disagrees with its tokens".into());
        }
        if self.config.ram_limit_bytes == 0 {
            return Ok(());
        }
        let live_gdp = snapshot_gdp(model, stream)?;
        let live_kv = snapshot_kv(model, active.tokens.len(), stream)?;
        let mut checkpoints = active.checkpoints;
        checkpoints.retain(|checkpoint| checkpoint.pos != active.tokens.len());
        let live_pos = active.tokens.len();
        let bytes = (active.tokens.len() * 4) as u64
            + live_gdp.bytes()
            + live_kv.len() as u64
            + checkpoints
                .iter()
                .map(|checkpoint| checkpoint.gdp.bytes())
                .sum::<u64>();
        self.remove_stored_id(active.id);
        let id = active.id;
        let now = now_ns();
        self.stored.push(RamConversation::new(
            id,
            active.tokens,
            live_gdp,
            live_kv,
            checkpoints,
            active.anchor,
            active.prompt_end,
            active.last_used_ns.max(now),
        ));
        eprintln!(
            "[prompt-cache] spilled conversation {id} ({live_pos} tokens, {:.1} MiB) to RAM",
            bytes as f64 / (1024.0 * 1024.0)
        );
        self.trim_ram();
        Ok(())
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
        self.trim_ram();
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

    /// Pick the best cached state for `prompt`, restore/rewind it, and return
    /// the position from which the new tokens must be read.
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

        enum Choice {
            None,
            Active { pos: usize, lcp: usize },
            Stored { index: usize, pos: usize },
        }
        let mut choice = Choice::None;
        let mut best_score = 0usize;
        let mut best_rank = 0u8;
        let mut best_recent = 0u64;

        if let Some(active) = self.active.as_ref() {
            let lcp = common_prefix(&active.tokens, prompt);
            let limit = lcp.min(max_reuse);
            let score = best_position(
                active.tokens.len(),
                active.checkpoints.iter().map(|cp| cp.pos),
                limit,
            );
            if score > 0 {
                choice = Choice::Active { pos: score, lcp };
                best_score = score;
                best_rank = 2;
                best_recent = active.last_used_ns;
            }
        }
        for (index, entry) in self.stored.iter().enumerate() {
            let lcp = common_prefix(&entry.tokens, prompt);
            let limit = lcp.min(max_reuse);
            let score = best_position(
                entry.tokens.len(),
                entry.checkpoints.iter().map(|cp| cp.pos),
                limit,
            );
            if score > best_score
                || (score == best_score
                    && score > 0
                    && (1u8, entry.last_used_ns) > (best_rank, best_recent))
            {
                choice = Choice::Stored { index, pos: score };
                best_score = score;
                best_rank = 1;
                best_recent = entry.last_used_ns;
            }
        }

        match choice {
            Choice::None => {
                let spilled = self.active.is_some();
                self.spill_active(model, stream)?;
                model.reset_cache_state(stream)?;
                let id = self.fresh_id();
                self.active = Some(ActiveConversation::new(id, now));
                self.set_anchor_after_prepare(system_end);
                eprintln!(
                    "[prompt-cache] conversation {id}: cold start for {} tokens{}",
                    n,
                    if spilled { " (previous conversation kept)" } else { "" }
                );
                Ok(Prepared { start: 0 })
            }
            Choice::Active { pos, lcp } => {
                let (id, prompt_end, tokens_len) = {
                    let active = self.active.as_ref().expect("chosen active state");
                    (active.id, active.prompt_end, active.tokens.len())
                };
                let continuation =
                    lcp >= tokens_len || (prompt_end > 0 && lcp >= prompt_end);
                if continuation {
                    self.rollback_active(model, pos, stream)?;
                    if let Some(active) = self.active.as_mut() {
                        active.last_used_ns = now;
                    }
                    self.set_anchor_after_prepare(system_end);
                    eprintln!(
                        "[prompt-cache] conversation {id}: reuse {pos} of {n} tokens (active)",
                    );
                    return Ok(Prepared { start: pos });
                }
                let cloned: Vec<Checkpoint> = self
                    .active
                    .as_ref()
                    .expect("chosen active state")
                    .checkpoints
                    .iter()
                    .filter(|checkpoint| checkpoint.pos <= pos)
                    .cloned()
                    .collect();
                let old_anchor = self.active.as_ref().and_then(|active| active.anchor);
                let rollback_checkpoint = cloned
                    .iter()
                    .find(|checkpoint| checkpoint.pos == pos)
                    .cloned();
                self.spill_active(model, stream)?;
                if pos < tokens_len {
                    let checkpoint = rollback_checkpoint
                        .ok_or_else(|| format!("no checkpoint at branch position {pos}"))?;
                    restore_gdp(model, &checkpoint.gdp, stream)?;
                    model.state.kv.truncate(pos)?;
                    model.state.pos = pos;
                }
                let id = self.fresh_id();
                let anchor = old_anchor.filter(|&anchor| anchor <= pos);
                self.active = Some(ActiveConversation {
                    id,
                    tokens: prompt[..pos].to_vec(),
                    checkpoints: cloned,
                    anchor,
                    prompt_end: 0,
                    last_used_ns: now,
                });
                self.set_anchor_after_prepare(system_end);
                self.trim_ram();
                eprintln!(
                    "[prompt-cache] conversation {id}: branch at {pos} of {n} tokens; old conversation kept"
                );
                Ok(Prepared { start: pos })
            }
            Choice::Stored { index, pos } => {
                let entry = self.stored.remove(index);
                let id = entry.id;
                self.spill_active(model, stream)?;
                let live_pos = entry.tokens.len();
                restore_gdp(model, &entry.live_gdp, stream)?;
                restore_kv(model, live_pos, &entry.live_kv, stream)?;
                model.state.pos = live_pos;
                self.active = Some(ActiveConversation {
                    id,
                    tokens: entry.tokens,
                    checkpoints: entry.checkpoints,
                    anchor: entry.anchor,
                    prompt_end: entry.prompt_end,
                    last_used_ns: now,
                });
                self.rollback_active(model, pos, stream)?;
                self.set_anchor_after_prepare(system_end);
                self.trim_ram();
                eprintln!(
                    "[prompt-cache] conversation {id}: restored from RAM, reuse {pos} of {n} tokens"
                );
                Ok(Prepared { start: pos })
            }
        }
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
