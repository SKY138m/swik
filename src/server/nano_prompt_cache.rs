//! Prompt-state cache for the Nano server backend.
//!
//! The model has one live sequence.  The GDP layers keep a recurrent state
//! that cannot be rewound, while the sparse-attention KV rows can be truncated.
//! This module keeps cheap GDP checkpoints in RAM, truncates the KV cache to the
//! nearest checkpoint that matches the new prompt, and reads only the suffix
//! that changed.  It also keeps complete conversation states (GDP + KV) in RAM
//! and, when configured, on disk.

use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::gpu::{self, GpuStream};
use crate::nano_full::NanoFullModel;

pub const DEFAULT_CHECKPOINT_INTERVAL: usize = 16 * 1024;
pub const DEFAULT_MAX_CHECKPOINTS: usize = 4;
pub const DEFAULT_RAM_CACHE_GIB: f64 = 2.0;
pub const DEFAULT_DISK_CACHE_GIB: f64 = 8.0;
const GIB: u64 = 1 << 30;
const STORE_MAGIC: &[u8; 8] = b"SWIKNPC1";
const STORE_VERSION: u32 = 1;
const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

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
    /// Directory for states pushed out of RAM.  `None` keeps the disk tier off.
    pub disk_dir: Option<PathBuf>,
    pub disk_limit_bytes: u64,
}

impl Default for PromptCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            checkpoint_interval: DEFAULT_CHECKPOINT_INTERVAL,
            max_checkpoints: DEFAULT_MAX_CHECKPOINTS,
            ram_limit_bytes: (DEFAULT_RAM_CACHE_GIB * GIB as f64) as u64,
            disk_dir: None,
            disk_limit_bytes: (DEFAULT_DISK_CACHE_GIB * GIB as f64) as u64,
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

    pub fn ram_limit_gib(&self) -> f64 {
        self.ram_limit_bytes as f64 / GIB as f64
    }
}

/// Anything that must match between the run that saved a state and the one
/// that loads it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct StateKey {
    model_fingerprint: String,
    kv_format: String,
    n_layer: usize,
    n_embd: usize,
    context_length: usize,
    layout_hash: u64,
    gdp_layers: usize,
    gdp_state_len: usize,
    gdp_conv_len: usize,
    kv_bytes_per_token: u64,
}

impl StateKey {
    fn from_model(model: &NanoFullModel) -> Self {
        let cfg = &model.cfg;
        let mut gdp_layers = 0usize;
        let mut gdp_state_len = 0usize;
        let mut gdp_conv_len = 0usize;
        for state in &model.state.gdp {
            if let Some(layer) = state {
                gdp_layers += 1;
                gdp_state_len = layer.state.len();
                gdp_conv_len = layer.conv.len();
            }
        }
        let sparse_layers = model
            .state
            .kv
            .layers
            .iter()
            .filter(|layer| layer.is_some())
            .count();
        let row_bytes = cfg.kv_format.row_bytes(cfg.key_length)
            + cfg.kv_format.row_bytes(cfg.value_length)
            + cfg.kv_format.row_bytes(cfg.indexer_head_size);
        let kv_bytes_per_token = (sparse_layers * row_bytes) as u64;
        let mut h = FNV_OFFSET;
        for value in [
            cfg.n_layer,
            cfg.n_embd,
            cfg.context_length,
            cfg.key_length,
            cfg.value_length,
            cfg.indexer_n_head,
            cfg.indexer_head_size,
            cfg.indexer_top_k,
            cfg.ssm_group_count,
            cfg.ssm_state_size,
            cfg.ssm_inner_size,
            cfg.ssm_conv_kernel,
            cfg.n_expert,
            cfg.n_expert_used,
        ] {
            fnv(&mut h, &(value as u64).to_le_bytes());
        }
        for &heads in &cfg.n_head_kv {
            fnv(&mut h, &(heads as u64).to_le_bytes());
        }
        Self {
            model_fingerprint: model.moe.warehouse.model_fingerprint().to_string(),
            kv_format: cfg.kv_format.as_str().to_string(),
            n_layer: cfg.n_layer,
            n_embd: cfg.n_embd,
            context_length: cfg.context_length,
            layout_hash: h,
            gdp_layers,
            gdp_state_len,
            gdp_conv_len,
            kv_bytes_per_token,
        }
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

struct DiskMeta {
    path: PathBuf,
    id: u64,
    tokens: Vec<u32>,
    live_pos: usize,
    checkpoint_positions: Vec<usize>,
    size: u64,
    last_used_ns: u64,
}

impl DiskMeta {
    fn ram_bytes(&self) -> u64 {
        (self.tokens.len() * 4 + self.checkpoint_positions.len() * 8) as u64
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

struct DiskHeader {
    key: StateKey,
    tokens: Vec<u32>,
    anchor: Option<usize>,
    prompt_end: usize,
    checkpoints: Vec<usize>,
    live_pos: usize,
    live_kv_bytes: u64,
    payload_bytes: u64,
    checksum: u64,
    tokens_hash: u64,
}

struct LoadedDisk {
    tokens: Vec<u32>,
    checkpoints: Vec<Checkpoint>,
    anchor: Option<usize>,
    prompt_end: usize,
}

pub struct PromptCache {
    config: PromptCacheConfig,
    key: StateKey,
    active: Option<ActiveConversation>,
    stored: Vec<RamConversation>,
    disk: Vec<DiskMeta>,
    next_id: u64,
    disk_scan_warned: usize,
}

fn fnv(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash = (*hash ^ byte as u64).wrapping_mul(FNV_PRIME);
    }
}

fn fnv_u64(hash: &mut u64, value: u64) {
    fnv(hash, &value.to_le_bytes());
}

fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut hash = FNV_OFFSET;
    for token in tokens {
        fnv(&mut hash, &token.to_le_bytes());
    }
    hash
}

fn checksum_base(
    tokens: &[u32],
    anchor: Option<usize>,
    prompt_end: usize,
    checkpoints: &[usize],
) -> u64 {
    let mut hash = FNV_OFFSET;
    fnv_u64(&mut hash, tokens.len() as u64);
    for token in tokens {
        fnv(&mut hash, &token.to_le_bytes());
    }
    fnv_u64(&mut hash, anchor.map(|v| v as u64).unwrap_or(u64::MAX));
    fnv_u64(&mut hash, prompt_end as u64);
    fnv_u64(&mut hash, checkpoints.len() as u64);
    for &pos in checkpoints {
        fnv_u64(&mut hash, pos as u64);
    }
    hash
}

fn hash_gdp(hash: &mut u64, snapshot: &GdpSnapshot) {
    for layer in &snapshot.layers {
        if let Some((state, conv)) = layer {
            for &value in state {
                fnv(hash, &value.to_le_bytes());
            }
            for &value in conv {
                fnv(hash, &value.to_le_bytes());
            }
        }
    }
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

fn write_f32s(writer: &mut impl Write, values: &[f32]) -> Result<(), String> {
    let mut buffer = Vec::with_capacity(4096 * 4);
    for chunk in values.chunks(4096) {
        buffer.clear();
        for &value in chunk {
            buffer.extend_from_slice(&value.to_le_bytes());
        }
        writer
            .write_all(&buffer)
            .map_err(|error| format!("prompt cache write: {error}"))?;
    }
    Ok(())
}

fn read_f32s(reader: &mut impl Read, count: usize) -> Result<Vec<f32>, String> {
    let mut bytes = vec![0u8; count * 4];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| format!("prompt cache read: {error}"))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn write_gdp(writer: &mut impl Write, snapshot: &GdpSnapshot) -> Result<(), String> {
    for layer in &snapshot.layers {
        if let Some((state, conv)) = layer {
            write_f32s(writer, state)?;
            write_f32s(writer, conv)?;
        }
    }
    Ok(())
}

fn read_gdp(
    reader: &mut impl Read,
    template: &[Option<()>],
    key: &StateKey,
    hash: &mut u64,
) -> Result<GdpSnapshot, String> {
    let mut layers = Vec::with_capacity(template.len());
    for layer in template {
        if layer.is_some() {
            let state = read_f32s(reader, key.gdp_state_len)?;
            let conv = read_f32s(reader, key.gdp_conv_len)?;
            for &value in &state {
                fnv(hash, &value.to_le_bytes());
            }
            for &value in &conv {
                fnv(hash, &value.to_le_bytes());
            }
            layers.push(Some((state, conv)));
        } else {
            layers.push(None);
        }
    }
    Ok(GdpSnapshot { layers })
}

fn model_template(model: &NanoFullModel) -> Vec<Option<()>> {
    model
        .state
        .gdp
        .iter()
        .map(|layer| layer.as_ref().map(|_| ()))
        .collect()
}

fn put_u32(writer: &mut impl Write, value: u32) -> Result<(), String> {
    writer
        .write_all(&value.to_le_bytes())
        .map_err(|error| format!("prompt cache write: {error}"))
}

fn put_u64(writer: &mut impl Write, value: u64) -> Result<(), String> {
    writer
        .write_all(&value.to_le_bytes())
        .map_err(|error| format!("prompt cache write: {error}"))
}

fn put_str(writer: &mut impl Write, value: &str) -> Result<(), String> {
    let bytes = value.as_bytes();
    put_u64(writer, bytes.len() as u64)?;
    writer
        .write_all(bytes)
        .map_err(|error| format!("prompt cache write: {error}"))
}

fn get_u32(reader: &mut impl Read) -> Result<u32, String> {
    let mut bytes = [0u8; 4];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| format!("prompt cache read: {error}"))?;
    Ok(u32::from_le_bytes(bytes))
}

fn get_u64(reader: &mut impl Read) -> Result<u64, String> {
    let mut bytes = [0u8; 8];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| format!("prompt cache read: {error}"))?;
    Ok(u64::from_le_bytes(bytes))
}

fn get_str(reader: &mut impl Read) -> Result<String, String> {
    let len = get_u64(reader)?;
    if len > (1 << 20) {
        return Err("prompt cache string is too long".into());
    }
    let mut bytes = vec![0u8; len as usize];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| format!("prompt cache read: {error}"))?;
    String::from_utf8(bytes).map_err(|_| "prompt cache string is not UTF-8".into())
}

impl DiskHeader {
    fn write(&self, writer: &mut impl Write) -> Result<(), String> {
        writer
            .write_all(STORE_MAGIC)
            .map_err(|error| format!("prompt cache write: {error}"))?;
        put_u32(writer, STORE_VERSION)?;
        put_str(writer, &self.key.model_fingerprint)?;
        put_str(writer, &self.key.kv_format)?;
        put_u64(writer, self.key.n_layer as u64)?;
        put_u64(writer, self.key.n_embd as u64)?;
        put_u64(writer, self.key.context_length as u64)?;
        put_u64(writer, self.key.layout_hash)?;
        put_u64(writer, self.key.gdp_layers as u64)?;
        put_u64(writer, self.key.gdp_state_len as u64)?;
        put_u64(writer, self.key.gdp_conv_len as u64)?;
        put_u64(writer, self.key.kv_bytes_per_token)?;
        put_u64(writer, self.live_pos as u64)?;
        put_u64(writer, self.anchor.map(|v| v as u64).unwrap_or(u64::MAX))?;
        put_u64(writer, self.prompt_end as u64)?;
        put_u64(writer, self.tokens.len() as u64)?;
        for &token in &self.tokens {
            put_u32(writer, token)?;
        }
        put_u64(writer, self.checkpoints.len() as u64)?;
        for &pos in &self.checkpoints {
            put_u64(writer, pos as u64)?;
        }
        put_u64(writer, self.live_kv_bytes)?;
        put_u64(writer, self.payload_bytes)?;
        put_u64(writer, self.checksum)?;
        put_u64(writer, self.tokens_hash)?;
        Ok(())
    }

    fn read(reader: &mut impl Read, magic_seen: bool) -> Result<Self, String> {
        if !magic_seen {
            let mut magic = [0u8; 8];
            reader
                .read_exact(&mut magic)
                .map_err(|error| format!("prompt cache read: {error}"))?;
            if &magic != STORE_MAGIC {
                return Err("not a prompt cache state file".into());
            }
        }
        let version = get_u32(reader)?;
        if version != STORE_VERSION {
            return Err(format!(
                "prompt cache file version {version}, expected {STORE_VERSION}"
            ));
        }
        let key = StateKey {
            model_fingerprint: get_str(reader)?,
            kv_format: get_str(reader)?,
            n_layer: get_u64(reader)? as usize,
            n_embd: get_u64(reader)? as usize,
            context_length: get_u64(reader)? as usize,
            layout_hash: get_u64(reader)?,
            gdp_layers: get_u64(reader)? as usize,
            gdp_state_len: get_u64(reader)? as usize,
            gdp_conv_len: get_u64(reader)? as usize,
            kv_bytes_per_token: get_u64(reader)?,
        };
        let live_pos = get_u64(reader)? as usize;
        let anchor_raw = get_u64(reader)?;
        let anchor = (anchor_raw != u64::MAX).then_some(anchor_raw as usize);
        let prompt_end = get_u64(reader)? as usize;
        let token_count = get_u64(reader)? as usize;
        if token_count != live_pos || token_count > (1 << 24) {
            return Err(format!(
                "prompt cache token count {token_count} does not match position {live_pos}"
            ));
        }
        let mut tokens = Vec::with_capacity(token_count);
        for _ in 0..token_count {
            tokens.push(get_u32(reader)?);
        }
        let checkpoint_count = get_u64(reader)? as usize;
        if checkpoint_count > (1 << 20) {
            return Err("prompt cache has too many checkpoints".into());
        }
        let mut checkpoints = Vec::with_capacity(checkpoint_count);
        for _ in 0..checkpoint_count {
            let pos = get_u64(reader)? as usize;
            if pos >= live_pos {
                return Err(format!(
                    "prompt cache checkpoint at {pos} is outside {live_pos} tokens"
                ));
            }
            checkpoints.push(pos);
        }
        let live_kv_bytes = get_u64(reader)?;
        let payload_bytes = get_u64(reader)?;
        let checksum = get_u64(reader)?;
        let tokens_hash = get_u64(reader)?;
        if tokens_hash != hash_tokens(&tokens) {
            return Err("prompt cache token list is corrupted".into());
        }
        Ok(Self {
            key,
            tokens,
            anchor,
            prompt_end,
            checkpoints,
            live_pos,
            live_kv_bytes,
            payload_bytes,
            checksum,
            tokens_hash,
        })
    }
}

fn validate_header(header: &DiskHeader, key: &StateKey, file_len: u64, header_len: u64) -> Result<(), String> {
    if header.key != *key {
        return Err("saved for another model, KV format, or layout".into());
    }
    let expected_kv = header.live_pos as u64 * key.kv_bytes_per_token;
    if header.live_kv_bytes != expected_kv {
        return Err(format!(
            "KV block is {} bytes, expected {expected_kv}",
            header.live_kv_bytes
        ));
    }
    let gdp_bytes = (key.gdp_state_len as u64 + key.gdp_conv_len as u64)
        * 4
        * key.gdp_layers as u64;
    let expected_payload = gdp_bytes * (1 + header.checkpoints.len() as u64) + header.live_kv_bytes;
    if header.payload_bytes != expected_payload {
        return Err(format!(
            "payload is {} bytes, expected {expected_payload}",
            header.payload_bytes
        ));
    }
    if file_len != header_len + header.payload_bytes {
        return Err(format!(
            "file length {file_len} does not match header + payload {}+{}",
            header_len, header.payload_bytes
        ));
    }
    if let Some(anchor) = header.anchor {
        if anchor > header.live_pos {
            return Err("system anchor lies beyond the saved state".into());
        }
    }
    if header.prompt_end > header.live_pos {
        return Err("prompt end lies beyond the saved state".into());
    }
    Ok(())
}

fn try_read_header(path: &Path) -> Result<Option<(DiskHeader, u64)>, String> {
    let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    if &magic != STORE_MAGIC {
        return Ok(None);
    }
    let header = DiskHeader::read(&mut reader, true)?;
    let header_len = reader
        .stream_position()
        .map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(Some((header, header_len)))
}

fn secure_dir(path: &Path) -> Result<(), String> {
    fs::create_dir_all(path).map_err(|error| format!("{}: {error}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = fs::metadata(path)
            .map_err(|error| format!("{}: {error}", path.display()))?
            .permissions();
        permissions.set_mode(0o700);
        fs::set_permissions(path, permissions)
            .map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(())
}

fn secure_create(path: &Path) -> Result<File, String> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options
        .open(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = file
            .metadata()
            .map_err(|error| format!("{}: {error}", path.display()))?
            .permissions();
        permissions.set_mode(0o600);
        fs::set_permissions(path, permissions)
            .map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(file)
}

fn is_owned_state_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            name.starts_with("state-") && (name.ends_with(".swik") || name.ends_with(".tmp"))
        })
}

fn is_usable_state_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("state-") && name.ends_with(".swik"))
}

fn read_kv_to_gpu(
    reader: &mut impl Read,
    model: &mut NanoFullModel,
    live_pos: usize,
    bytes: u64,
    checksum: &mut u64,
    stream: &GpuStream,
) -> Result<(), String> {
    model.state.kv.resume_at(live_pos, stream)?;
    let spans = model.state.kv.row_spans(live_pos)?;
    let expected: u64 = spans.iter().map(|(_, length)| *length as u64).sum();
    if expected != bytes {
        return Err(format!(
            "sparse cache wants {expected} bytes, file has {bytes}"
        ));
    }
    let mut buffer = Vec::new();
    for (addr, length) in spans {
        if length == 0 {
            continue;
        }
        buffer.resize(length, 0);
        reader
            .read_exact(&mut buffer)
            .map_err(|error| format!("prompt cache read: {error}"))?;
        fnv(checksum, &buffer);
        // SAFETY: the buffer is kept alive until the copy has completed, and
        // the device range belongs to the cache's own chunks.
        gpu::memcpy_h2d_async(
            addr as *mut _,
            buffer.as_ptr().cast(),
            length,
            Some(stream),
        )?;
        stream.sync()?;
    }
    Ok(())
}

fn load_disk_state(
    path: &Path,
    key: &StateKey,
    model: &mut NanoFullModel,
    stream: &GpuStream,
) -> Result<LoadedDisk, String> {
    let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|error| format!("{}: {error}", path.display()))?
        .len();
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    if &magic != STORE_MAGIC {
        return Err(format!("{} is not a prompt cache state", path.display()));
    }
    let header = DiskHeader::read(&mut reader, true)?;
    let header_len = reader
        .stream_position()
        .map_err(|error| format!("{}: {error}", path.display()))?;
    validate_header(&header, key, file_len, header_len)?;

    let template = model_template(model);
    let mut checksum = checksum_base(
        &header.tokens,
        header.anchor,
        header.prompt_end,
        &header.checkpoints,
    );
    let live_gdp = read_gdp(&mut reader, &template, key, &mut checksum)?;
    read_kv_to_gpu(
        &mut reader,
        model,
        header.live_pos,
        header.live_kv_bytes,
        &mut checksum,
        stream,
    )?;
    let mut checkpoints = Vec::with_capacity(header.checkpoints.len());
    for &pos in &header.checkpoints {
        let gdp = read_gdp(&mut reader, &template, key, &mut checksum)?;
        checkpoints.push(Checkpoint { pos, gdp });
    }
    if checksum != header.checksum {
        return Err(format!(
            "{}: checksum mismatch (file {:#018x}, read {checksum:#018x})",
            path.display(),
            header.checksum
        ));
    }
    restore_gdp(model, &live_gdp, stream)?;
    model.state.pos = header.live_pos;
    Ok(LoadedDisk {
        tokens: header.tokens,
        checkpoints,
        anchor: header.anchor,
        prompt_end: header.prompt_end,
    })
}

impl PromptCache {
    pub fn new(config: PromptCacheConfig, model: &NanoFullModel) -> Result<Self, String> {
        config.validate()?;
        let key = StateKey::from_model(model);
        let mut cache = Self {
            config,
            key,
            active: None,
            stored: Vec::new(),
            disk: Vec::new(),
            next_id: 1,
            disk_scan_warned: 0,
        };
        if let Some(dir) = cache.config.disk_dir.clone() {
            secure_dir(&dir)?;
            let mut disk = Vec::new();
            let mut loaded_states = 0usize;
            let entries = fs::read_dir(&dir).map_err(|error| format!("{}: {error}", dir.display()))?;
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(_) => continue,
                };
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let metadata = match entry.metadata() {
                    Ok(meta) => meta,
                    Err(_) => continue,
                };
                let file_len = metadata.len();
                let last_used_ns = metadata
                    .modified()
                    .ok()
                    .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                    .map(|duration| duration.as_nanos() as u64)
                    .unwrap_or(0);
                let owned = is_owned_state_file(&path);
                let mut loaded = None;
                if is_usable_state_file(&path) {
                    match try_read_header(&path) {
                        Ok(Some((header, header_len))) => {
                            match validate_header(&header, &cache.key, file_len, header_len) {
                                Ok(()) => {
                                    loaded = Some(DiskMeta {
                                        path: path.clone(),
                                        id: 0,
                                        tokens: header.tokens,
                                        live_pos: header.live_pos,
                                        checkpoint_positions: header.checkpoints,
                                        size: file_len,
                                        last_used_ns,
                                    });
                                }
                                Err(reason) => {
                                    if cache.disk_scan_warned < 8 {
                                        eprintln!(
                                            "[prompt-cache] ignoring {}: {reason}",
                                            path.display()
                                        );
                                        cache.disk_scan_warned += 1;
                                    }
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(reason) => {
                            if cache.disk_scan_warned < 8 {
                                eprintln!(
                                    "[prompt-cache] ignoring {}: {reason}",
                                    path.display()
                                );
                                cache.disk_scan_warned += 1;
                            }
                        }
                    }
                }
                if let Some(meta) = loaded {
                    loaded_states += 1;
                    disk.push(meta);
                } else if owned {
                    // Incompatible, incomplete, or corrupt cache files still
                    // count against the directory's size limit and are evicted
                    // oldest-first before new states need room.
                    disk.push(DiskMeta {
                        path,
                        id: 0,
                        tokens: Vec::new(),
                        live_pos: 0,
                        checkpoint_positions: Vec::new(),
                        size: file_len,
                        last_used_ns,
                    });
                }
            }
            disk.sort_by_key(|meta| meta.last_used_ns);
            for meta in &mut disk {
                meta.id = cache.fresh_id();
            }
            cache.disk = disk;
            cache.trim_disk(0);
            if loaded_states > 0 {
                eprintln!(
                    "[prompt-cache] loaded {} saved conversation(s) from {}",
                    loaded_states,
                    dir.display()
                );
            }
        }
        Ok(cache)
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

    fn ram_bytes(&self) -> u64 {
        self.stored.iter().map(|entry| entry.bytes).sum::<u64>()
            + self
                .active
                .as_ref()
                .map(|active| active.ram_bytes())
                .unwrap_or(0)
            + self.disk.iter().map(|meta| meta.ram_bytes()).sum::<u64>()
    }

    /// Drop the active state and any saved copy of the same conversation.
    pub fn invalidate_active(&mut self) {
        let Some(active) = self.active.take() else {
            return;
        };
        self.stored.retain(|entry| entry.id != active.id);
        let mut removed = Vec::new();
        self.disk.retain(|meta| {
            if meta.id == active.id {
                removed.push(meta.path.clone());
                false
            } else {
                true
            }
        });
        for path in removed {
            let _ = fs::remove_file(path);
        }
    }

    /// Drop every saved and active conversation (diagnostic use).
    pub fn clear_all(&mut self) {
        self.invalidate_active();
        self.stored.clear();
        let paths: Vec<PathBuf> = self.disk.drain(..).map(|meta| meta.path).collect();
        for path in paths {
            let _ = fs::remove_file(path);
        }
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

    fn remove_stored_id(&mut self, id: u64) {
        self.stored.retain(|entry| entry.id != id);
    }

    fn remove_disk_id(&mut self, id: u64) {
        let mut removed = Vec::new();
        self.disk.retain(|meta| {
            if meta.id == id {
                removed.push(meta.path.clone());
                false
            } else {
                true
            }
        });
        for path in removed {
            let _ = fs::remove_file(path);
        }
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
            let entry = self.stored.remove(index);
            self.persist_entry(entry);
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

    fn persist_entry(&mut self, entry: RamConversation) {
        let Some(dir) = self.config.disk_dir.clone() else {
            return;
        };
        if self.config.disk_limit_bytes == 0 {
            return;
        }
        let live_pos = entry.tokens.len();
        let checkpoint_positions: Vec<usize> =
            entry.checkpoints.iter().map(|cp| cp.pos).collect();
        let mut checksum = checksum_base(
            &entry.tokens,
            entry.anchor,
            entry.prompt_end,
            &checkpoint_positions,
        );
        hash_gdp(&mut checksum, &entry.live_gdp);
        fnv(&mut checksum, &entry.live_kv);
        for checkpoint in &entry.checkpoints {
            hash_gdp(&mut checksum, &checkpoint.gdp);
        }
        let gdp_bytes = entry.live_gdp.bytes()
            + entry
                .checkpoints
                .iter()
                .map(|cp| cp.gdp.bytes())
                .sum::<u64>();
        let payload_bytes = gdp_bytes + entry.live_kv.len() as u64;
        let header = DiskHeader {
            key: self.key.clone(),
            tokens: entry.tokens.clone(),
            anchor: entry.anchor,
            prompt_end: entry.prompt_end,
            checkpoints: checkpoint_positions.clone(),
            live_pos,
            live_kv_bytes: entry.live_kv.len() as u64,
            payload_bytes,
            checksum,
            tokens_hash: hash_tokens(&entry.tokens),
        };
        let mut header_bytes = Vec::new();
        if let Err(error) = header.write(&mut header_bytes) {
            eprintln!("[prompt-cache] cannot save conversation to SSD: {error}");
            return;
        }
        let file_size = header_bytes.len() as u64 + payload_bytes;
        if file_size > self.config.disk_limit_bytes {
            eprintln!(
                "[prompt-cache] conversation of {:.1} MiB does not fit the {:.1} MiB SSD cache",
                file_size as f64 / (1024.0 * 1024.0),
                self.config.disk_limit_bytes as f64 / (1024.0 * 1024.0)
            );
            return;
        }
        self.trim_disk(file_size);
        let path = dir.join(format!(
            "state-{}-{}-{}.swik",
            entry.id,
            std::process::id(),
            now_ns()
        ));
        let tmp = path.with_extension("tmp");
        let result = (|| -> Result<(), String> {
            let file = secure_create(&tmp)?;
            let mut writer = BufWriter::new(file);
            writer
                .write_all(&header_bytes)
                .map_err(|error| format!("prompt cache write: {error}"))?;
            write_gdp(&mut writer, &entry.live_gdp)?;
            writer
                .write_all(&entry.live_kv)
                .map_err(|error| format!("prompt cache write: {error}"))?;
            for checkpoint in &entry.checkpoints {
                write_gdp(&mut writer, &checkpoint.gdp)?;
            }
            writer
                .flush()
                .map_err(|error| format!("prompt cache write: {error}"))?;
            writer
                .get_ref()
                .sync_all()
                .map_err(|error| format!("prompt cache write: {error}"))?;
            drop(writer);
            fs::rename(&tmp, &path).map_err(|error| format!("{}: {error}", path.display()))?;
            let _ = File::open(&dir).and_then(|directory| directory.sync_all());
            Ok(())
        })();
        if let Err(error) = result {
            let _ = fs::remove_file(&tmp);
            eprintln!("[prompt-cache] cannot save conversation to SSD: {error}");
            return;
        }
        self.disk.push(DiskMeta {
            path,
            id: entry.id,
            tokens: entry.tokens,
            live_pos,
            checkpoint_positions,
            size: file_size,
            last_used_ns: entry.last_used_ns.max(now_ns()),
        });
        eprintln!(
            "[prompt-cache] saved conversation {} to SSD ({:.1} MiB, {live_pos} tokens)",
            entry.id,
            file_size as f64 / (1024.0 * 1024.0)
        );
        self.trim_disk(0);
    }

    fn trim_disk(&mut self, reserve: u64) {
        loop {
            let total: u64 = self.disk.iter().map(|meta| meta.size).sum();
            if total + reserve <= self.config.disk_limit_bytes {
                break;
            }
            let Some(index) = self
                .disk
                .iter()
                .enumerate()
                .min_by_key(|(_, meta)| meta.last_used_ns)
                .map(|(index, _)| index)
            else {
                break;
            };
            let meta = self.disk.remove(index);
            let _ = fs::remove_file(meta.path);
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
        if self.config.ram_limit_bytes == 0 && self.config.disk_dir.is_none() {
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
        self.remove_disk_id(active.id);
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
            Disk { index: usize, pos: usize },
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
        for (index, meta) in self.disk.iter().enumerate() {
            let lcp = common_prefix(&meta.tokens, prompt);
            let limit = lcp.min(max_reuse);
            let score = best_position(
                meta.live_pos,
                meta.checkpoint_positions.iter().copied(),
                limit,
            );
            if score > best_score
                || (score == best_score
                    && score > 0
                    && (0u8, meta.last_used_ns) > (best_rank, best_recent))
            {
                choice = Choice::Disk { index, pos: score };
                best_score = score;
                best_rank = 0;
                best_recent = meta.last_used_ns;
            }
        }

        match choice {
            Choice::None => {
                let old_id = self.active.as_ref().map(|active| active.id);
                self.spill_active(model, stream)?;
                let kept = old_id.is_some_and(|id| {
                    self.stored.iter().any(|entry| entry.id == id)
                        || self.disk.iter().any(|meta| meta.id == id)
                });
                model.reset_cache_state(stream)?;
                let id = self.fresh_id();
                self.active = Some(ActiveConversation::new(id, now));
                self.set_anchor_after_prepare(system_end);
                eprintln!(
                    "[prompt-cache] conversation {id}: cold start for {} tokens{}",
                    n,
                    if kept {
                        " (previous conversation kept)"
                    } else if old_id.is_some() {
                        " (previous conversation dropped)"
                    } else {
                        ""
                    }
                );
                Ok(Prepared {
                    start: 0,
                })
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
                    return Ok(Prepared {
                        start: pos,
                    });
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
                let old_id = id;
                self.spill_active(model, stream)?;
                let kept = self.stored.iter().any(|entry| entry.id == old_id)
                    || self.disk.iter().any(|meta| meta.id == old_id);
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
                    "[prompt-cache] conversation {id}: branch at {pos} of {n} tokens; old conversation {}",
                    if kept { "kept" } else { "dropped" }
                );
                Ok(Prepared {
                    start: pos,
                })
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
                Ok(Prepared {
                    start: pos,
                })
            }
            Choice::Disk { index, pos } => {
                let meta = self.disk.remove(index);
                let id = meta.id;
                let path = meta.path.clone();
                self.spill_active(model, stream)?;
                match load_disk_state(&path, &self.key, model, stream) {
                    Ok(loaded) => {
                        let _ = fs::remove_file(&path);
                        self.active = Some(ActiveConversation {
                            id,
                            tokens: loaded.tokens,
                            checkpoints: loaded.checkpoints,
                            anchor: loaded.anchor,
                            prompt_end: loaded.prompt_end,
                            last_used_ns: now,
                        });
                        self.rollback_active(model, pos, stream)?;
                        self.set_anchor_after_prepare(system_end);
                        self.trim_ram();
                        eprintln!(
                            "[prompt-cache] conversation {id}: restored from SSD, reuse {pos} of {n} tokens"
                        );
                        Ok(Prepared {
                            start: pos,
                        })
                    }
                    Err(error) => {
                        eprintln!(
                            "[prompt-cache] cannot use {}: {error}; starting from scratch",
                            path.display()
                        );
                        let _ = fs::remove_file(&path);
                        model.reset_cache_state(stream)?;
                        let id = self.fresh_id();
                        self.active = Some(ActiveConversation::new(id, now));
                        self.set_anchor_after_prepare(system_end);
                        self.trim_ram();
                        Ok(Prepared { start: 0 })
                    }
                }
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
    model.moe.set_answer_phase(false);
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
            if targets.contains(&position) && position <= n - 1 && position != n {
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
    use std::fs;
    use std::io::Cursor;
    use std::path::PathBuf;

    fn test_key() -> StateKey {
        StateKey {
            model_fingerprint: "abc".into(),
            kv_format: "fp8".into(),
            n_layer: 4,
            n_embd: 64,
            context_length: 1024,
            layout_hash: 9,
            gdp_layers: 1,
            gdp_state_len: 2,
            gdp_conv_len: 2,
            kv_bytes_per_token: 3,
        }
    }

    fn test_header(key: StateKey) -> DiskHeader {
        let tokens = vec![11, 22, 33, 44];
        let checkpoints = vec![2];
        let payload_bytes = (key.gdp_state_len as u64 + key.gdp_conv_len as u64)
            * 4
            * key.gdp_layers as u64
            * (1 + checkpoints.len() as u64)
            + tokens.len() as u64 * key.kv_bytes_per_token;
        DiskHeader {
            tokens_hash: hash_tokens(&tokens),
            checksum: 0,
            key,
            tokens,
            anchor: Some(2),
            prompt_end: 3,
            checkpoints,
            live_pos: 4,
            live_kv_bytes: 12,
            payload_bytes,
        }
    }

    #[test]
    fn disk_header_round_trip_and_validation() {
        let key = test_key();
        let header = test_header(key.clone());
        let mut bytes = Vec::new();
        header.write(&mut bytes).unwrap();
        let header_len = bytes.len() as u64;
        let parsed = {
            let mut cursor = Cursor::new(&bytes);
            let mut magic = [0u8; 8];
            cursor.read_exact(&mut magic).unwrap();
            DiskHeader::read(&mut cursor, true).unwrap()
        };
        assert_eq!(parsed.tokens, header.tokens);
        assert_eq!(parsed.checkpoints, header.checkpoints);
        let file_len = header_len + header.payload_bytes;
        validate_header(&parsed, &key, file_len, header_len).unwrap();
        assert!(validate_header(&parsed, &key, file_len - 1, header_len).is_err());
    }

    #[test]
    fn disk_header_rejects_another_kv_format_and_version() {
        let key = test_key();
        let mut other_key = key.clone();
        other_key.kv_format = "f16".into();
        let header = test_header(other_key);
        let mut bytes = Vec::new();
        header.write(&mut bytes).unwrap();
        let header_len = bytes.len() as u64;
        let parsed = DiskHeader::read(&mut Cursor::new(&bytes), false).unwrap();
        assert!(validate_header(&parsed, &key, header_len + header.payload_bytes, header_len).is_err());

        let mut wrong_version = bytes.clone();
        wrong_version[8..12].copy_from_slice(&(STORE_VERSION + 1).to_le_bytes());
        assert!(DiskHeader::read(&mut Cursor::new(&wrong_version), false).is_err());
    }

    #[test]
    fn best_position_prefers_the_live_state_only_when_it_fits() {
        assert_eq!(best_position(10, [2, 6, 9].into_iter(), 9), 9);
        assert_eq!(best_position(10, [2, 6, 9].into_iter(), 8), 6);
        assert_eq!(best_position(10, [2, 6, 9].into_iter(), 1), 0);
        assert_eq!(best_position(10, [2, 6, 9].into_iter(), 10), 10);
        assert_eq!(common_prefix(&[1, 2, 3, 4], &[1, 2, 9]), 2);
    }

    fn test_cache(
        ram_limit_bytes: u64,
        disk_dir: Option<PathBuf>,
        disk_limit_bytes: u64,
    ) -> PromptCache {
        PromptCache {
            config: PromptCacheConfig {
                enabled: true,
                checkpoint_interval: DEFAULT_CHECKPOINT_INTERVAL,
                max_checkpoints: DEFAULT_MAX_CHECKPOINTS,
                ram_limit_bytes,
                disk_dir,
                disk_limit_bytes,
            },
            key: test_key(),
            active: None,
            stored: Vec::new(),
            disk: Vec::new(),
            next_id: 1,
            disk_scan_warned: 0,
        }
    }

    #[test]
    fn ram_cap_evicts_the_oldest_conversation() {
        let mut cache = test_cache(500, None, 0);
        let empty = || GdpSnapshot { layers: Vec::new() };
        cache.stored.push(RamConversation::new(
            1,
            vec![1; 100],
            empty(),
            Vec::new(),
            Vec::new(),
            None,
            0,
            10,
        ));
        cache.stored.push(RamConversation::new(
            2,
            vec![2; 100],
            empty(),
            Vec::new(),
            Vec::new(),
            None,
            0,
            20,
        ));
        assert_eq!(cache.ram_bytes(), 800);
        cache.trim_ram();
        assert_eq!(cache.stored.len(), 1);
        assert_eq!(cache.stored[0].id, 2);
        assert_eq!(cache.ram_bytes(), 400);
    }

    #[test]
    fn disk_cap_counts_owned_files_and_evicts_oldest() {
        let dir = std::env::temp_dir().join(format!(
            "swik-prompt-cache-unit-{}-disk-cap",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let old = dir.join("state-old.swik");
        let new = dir.join("state-new.swik");
        let temp = dir.join("state-incomplete.tmp");
        let unrelated = dir.join("unrelated.txt");
        for path in [&old, &new, &temp] {
            fs::write(path, [0u8; 10]).unwrap();
        }
        fs::write(&unrelated, [0u8; 100]).unwrap();
        assert!(is_owned_state_file(&old));
        assert!(is_owned_state_file(&temp));
        assert!(is_usable_state_file(&old));
        assert!(!is_usable_state_file(&temp));
        assert!(!is_owned_state_file(&unrelated));

        let mut cache = test_cache(1024, Some(dir.clone()), 25);
        for (index, (path, stamp)) in [(&old, 1), (&new, 2), (&temp, 3)].into_iter().enumerate() {
            cache.disk.push(DiskMeta {
                path: path.clone(),
                id: index as u64 + 1,
                tokens: Vec::new(),
                live_pos: 0,
                checkpoint_positions: Vec::new(),
                size: 10,
                last_used_ns: stamp,
            });
        }
        assert_eq!(cache.disk.iter().map(|meta| meta.size).sum::<u64>(), 30);
        cache.trim_disk(0);
        assert!(!old.exists());
        assert!(new.exists());
        assert!(temp.exists());
        assert!(unrelated.exists(), "unrelated files must not be touched");
        assert_eq!(cache.disk.iter().map(|meta| meta.size).sum::<u64>(), 20);
        let _ = fs::remove_dir_all(&dir);
    }
}
