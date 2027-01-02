//! Model-independent expert warehouse for NemoChonk-style MoE models.
//!
//! The warehouse owns the VRAM slot pools of every MoE layer and a bounded
//! RAM cache.  It knows nothing about a model's tensor names or dimensions:
//! callers pass one [`ExpertSpec`] per (layer, expert) and one slot capacity
//! per layer.  A model can use any number of layers; each expert has an up and
//! a down matrix at absolute file offsets.
//!
//! RAM is kept in 256 MiB chunks.  On Linux pageable chunks are released with
//! `madvise(MADV_DONTNEED)` when an expert is evicted; on Windows the range is
//! left to the allocator and empty chunks are returned when they become empty.
//! Pinned chunks are unpinned when a chunk becomes empty.  With `pinned_ram`
//! the chunks are allocated with HIP host malloc and the expert is copied
//! directly to VRAM; otherwise the transfer goes through one small pinned
//! staging buffer.  SSD reads use direct I/O when the filesystem supports it
//! and fall back to buffered reads otherwise.  The fallback is recorded in the
//! statistics.

use std::alloc::{alloc, dealloc, Layout};
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::expert_ahead::{ExpertPredictor, ReadAhead, ReadFn};
use crate::gpu::{self, DeviceBuf, GpuStream, HostPinnedBuf};

const PAGE: usize = crate::platform::PAGE_SIZE;
const ALIGN: usize = 64;
const RAM_CHUNK_BYTES: usize = 256 << 20;
const GIB: u64 = 1 << 30;

fn fnv1a64(bytes: &[u8], mut h: u64) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn read_exact_at_cross(file: &File, mut buf: &mut [u8], mut offset: u64) -> bool {
    while !buf.is_empty() {
        match crate::platform::read_at(file, buf, offset) {
            Ok(0) => return false,
            Ok(n) => {
                let (_, rest) = buf.split_at_mut(n);
                buf = rest;
                offset += n as u64;
            }
            Err(_) => return false,
        }
    }
    true
}

/// Fast structural model fingerprint.  It hashes the expert geometry and a
/// small sample of the file (first and last 64 KiB) so another model with a
/// different layout or header is not silently given this model's counts.
fn model_fingerprint(model_path: Option<&Path>, specs: &[ExpertSpec]) -> String {
    let mut h = 0xcbf29ce484222325u64;
    h = fnv1a64(&(specs.len() as u64).to_le_bytes(), h);
    for s in specs {
        h = fnv1a64(&s.layer.to_le_bytes(), h);
        h = fnv1a64(&s.expert.to_le_bytes(), h);
        h = fnv1a64(&s.up.file_offset.to_le_bytes(), h);
        h = fnv1a64(&s.up.bytes.to_le_bytes(), h);
        h = fnv1a64(&s.down.file_offset.to_le_bytes(), h);
        h = fnv1a64(&s.down.bytes.to_le_bytes(), h);
        h = fnv1a64(&(s.cpu_copy_bytes as u64).to_le_bytes(), h);
    }
    if let Some(path) = model_path
        && let Ok(mut f) = File::open(path)
        && let Ok(meta) = f.metadata()
    {
        h = fnv1a64(&meta.len().to_le_bytes(), h);
        let mut head = vec![0u8; 64 * 1024];
        if let Ok(n) = f.read(&mut head) {
            h = fnv1a64(&head[..n], h);
        }
        let tail_len = meta.len().min(64 * 1024);
        if tail_len > 0 {
            let mut tail = vec![0u8; tail_len as usize];
            if read_exact_at_cross(&f, &mut tail, meta.len() - tail_len) {
                h = fnv1a64(&tail, h);
            }
        }
    }
    format!("{h:016x}")
}

/// `SWIK_DIAG_NO_MISS_COPY=1`: timing diagnostic that points every expert
/// outside VRAM at a resident one in the GPU table.  Changes answers.
fn no_miss_copy_diag() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("SWIK_DIAG_NO_MISS_COPY").is_ok_and(|v| !v.is_empty() && v != "0");
        if on {
            eprintln!("[diag] SWIK_DIAG_NO_MISS_COPY: GPU passes read resident experts in place of misses; answers differ");
        }
        on
    })
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) / a * a
}

fn align_down(v: usize, a: usize) -> usize {
    v / a * a
}

/// One file slice of an expert.  The warehouse copies `bytes` from
/// `file_offset`; the position inside a VRAM slot is fixed by the warehouse
/// slot geometry.
#[derive(Clone, Copy, Debug)]
pub struct ExpertPart {
    pub file_offset: u64,
    pub bytes: usize,
}

/// One expert in the warehouse.  The down matrix is the second part; the CPU
/// copy also covers the down matrix and is sized by the model.
#[derive(Clone, Debug)]
pub struct ExpertSpec {
    pub layer: u32,
    pub expert: u32,
    pub up: ExpertPart,
    pub down: ExpertPart,
    pub cpu_copy_bytes: usize,
}

impl ExpertSpec {
    pub fn up_bytes(&self) -> usize {
        self.up.bytes
    }

    pub fn down_bytes(&self) -> usize {
        self.down.bytes
    }

    pub fn total_bytes(&self) -> usize {
        self.up.bytes + self.down.bytes
    }

    /// Size of an up and a down allocation inside the RAM arena.  The down
    /// matrix starts at a 64-byte aligned offset so the CPU kernels can use
    /// aligned loads.
    pub fn ram_bytes(&self) -> usize {
        if self.up.bytes == 0 && self.down.bytes == 0 {
            return 0;
        }
        align_up(self.up.bytes, ALIGN) + align_up(self.down.bytes, ALIGN)
    }

    pub fn ram_down_offset(&self) -> usize {
        align_up(self.up.bytes, ALIGN)
    }

    pub fn cpu_copy_ram_bytes(&self) -> usize {
        align_up(self.cpu_copy_bytes, ALIGN)
    }
}

/// One layer's VRAM slot capacity.
#[derive(Clone, Debug)]
pub struct LayerConfig {
    pub layer: u32,
    pub slot_capacity: usize,
}

/// Geometry derived from the expert specs of one layer.
#[derive(Clone, Copy, Debug)]
pub struct LayerGeometry {
    pub up_bytes: usize,
    pub down_bytes: usize,
    pub down_offset: usize,
    pub slot_bytes: usize,
    pub slot_stride: usize,
}

/// Online VRAM replacement policy.  Score evicts the lowest decayed-use-per-
/// byte expert and is the default; LRU keeps the existing last-use order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ReplacePolicy {
    Lru,
    #[default]
    Score,
}

impl ReplacePolicy {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "lru" => Some(Self::Lru),
            "score" => Some(Self::Score),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Lru => "lru",
            Self::Score => "score",
        }
    }
}

/// Persistent expert-use counts.  `path` is both the save target and, when it
/// already exists, the load source.  If it does not exist, `default_path` is
/// tried before starting without a prior placement.
#[derive(Clone, Debug)]
pub struct CountsConfig {
    pub path: PathBuf,
    pub default_path: Option<PathBuf>,
    pub warm_start: bool,
}

/// Warehouse tuning.  `ram_limit_bytes` is a hard limit on allocated RAM
/// (experts, CPU copies and alignment padding).
#[derive(Clone, Debug)]
pub struct KvChunkShareConfig {
    /// Number of 4,096-token KV chunks reserved for the maximum context.
    pub max_chunks: usize,
    /// Bytes in one chunk (one 4,096-token KV slab per sparse layer).
    pub chunk_bytes: usize,
    /// Chunks initially lent to expert layers at zero context.  The rest stay
    /// free for KV until a conversation needs them.
    pub lend_chunks: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct KvChunkAcquire {
    pub base: u64,
    pub evicted_experts: usize,
    pub evicted_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct WarehouseConfig {
    pub ram_limit_bytes: u64,
    pub pinned_ram: bool,
    pub direct_io: bool,
    pub dry_run: bool,
    pub cpu_copies: bool,
    /// Preload every expert into RAM at startup.  Requires the RAM limit to
    /// cover the whole expert total; intended for machines whose budget can
    /// hold all experts.
    pub preload_all_ram: bool,
    pub ram_low_water_bytes: u64,
    pub ram_target_bytes: u64,
    /// Linux `/proc/pressure/memory` `some avg10` threshold in percent.
    /// Ignored on platforms without PSI (Windows).
    pub psi_some_limit_pct: f64,
    /// Online VRAM replacement policy.
    pub replace: ReplacePolicy,
    /// Keep the loaded VRAM placement fixed; no online replacement or
    /// prompt-boundary replan.
    pub freeze_placement: bool,
    /// Rebalance whole VRAM slots between layers of equal slot stride while
    /// the model runs.  Disabled by default.
    pub slot_rebalance: bool,
    /// Optional expert-use counts file for startup placement and saving.
    pub counts: Option<CountsConfig>,
    /// Optional shared KV/expert chunk arena.  `None` keeps the original
    /// per-layer expert pools and lazily allocated KV chunks.
    pub kv_share: Option<KvChunkShareConfig>,
}

impl WarehouseConfig {
    pub fn vram_only() -> Self {
        Self {
            ram_limit_bytes: 0,
            pinned_ram: false,
            direct_io: true,
            dry_run: false,
            cpu_copies: false,
            preload_all_ram: false,
            ram_low_water_bytes: 1_342_177_280,
            ram_target_bytes: 2_147_483_648,
            psi_some_limit_pct: 10.0,
            replace: ReplacePolicy::Score,
            freeze_placement: false,
            slot_rebalance: false,
            counts: None,
            kv_share: None,
        }
    }

    pub fn dry_run(ram_limit_bytes: u64) -> Self {
        Self {
            ram_limit_bytes,
            pinned_ram: false,
            direct_io: false,
            dry_run: true,
            cpu_copies: true,
            preload_all_ram: false,
            ram_low_water_bytes: 1_342_177_280,
            ram_target_bytes: 2_147_483_648,
            psi_some_limit_pct: 10.0,
            replace: ReplacePolicy::Score,
            freeze_placement: false,
            slot_rebalance: false,
            counts: None,
            kv_share: None,
        }
    }
}

/// Default RAM-expert limit: available RAM minus 4 GiB, capped by the total
/// expert bytes.  Total RAM is not a cap: the model may use any RAM that is
/// currently available while leaving 4 GiB of headroom.
pub fn default_ram_expert_limit(available_ram: u64, expert_total: u64) -> u64 {
    let safe = available_ram.saturating_sub(4 * GIB);
    safe.min(expert_total)
}

/// Measured pressure start values for a PC.  The warehouse starts trimming its
/// RAM cache when available RAM drops below 4 GiB and stops when it is back to
/// 5 GiB, leaving 4 GiB of headroom for other programs while letting the cache
/// fill its budget when RAM is otherwise free.  The target is the stop
/// condition; the low-water value is the start condition.
pub fn default_ram_pressure_thresholds() -> (u64, u64) {
    let low = 4 * GIB;
    (low, low.saturating_add(GIB))
}

#[derive(Clone, Debug)]
struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

impl AlignedBuf {
    fn new(len: usize) -> Result<Self, String> {
        let len = align_up(len.max(1), PAGE);
        let layout = Layout::from_size_align(len, PAGE)
            .map_err(|e| format!("RAM layout {len}: {e}"))?;
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            return Err(format!("RAM allocation of {len} bytes failed"));
        }
        unsafe {
            crate::platform::hint_hugepage(ptr, len);
        }
        Ok(Self { ptr, len })
    }

    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Ok(layout) = Layout::from_size_align(self.len, PAGE) {
                unsafe { dealloc(self.ptr, layout) };
            }
            self.ptr = ptr::null_mut();
        }
    }
}

enum ChunkMem {
    Pinned(HostPinnedBuf),
    Pageable(AlignedBuf),
}

impl ChunkMem {
    fn as_ptr(&self) -> *const u8 {
        match self {
            ChunkMem::Pinned(b) => b.as_ptr(),
            ChunkMem::Pageable(b) => b.as_ptr(),
        }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            ChunkMem::Pinned(b) => b.as_mut_ptr(),
            ChunkMem::Pageable(b) => b.as_mut_ptr(),
        }
    }

    fn is_pinned(&self) -> bool {
        matches!(self, ChunkMem::Pinned(_))
    }
}

struct RamChunk {
    mem: ChunkMem,
    len: usize,
    /// start -> length of free byte ranges
    free: BTreeMap<usize, usize>,
}

impl RamChunk {
    fn new(mem: ChunkMem, len: usize) -> Self {
        let mut free = BTreeMap::new();
        free.insert(0, len);
        Self { mem, len, free }
    }

    fn alloc(&mut self, need: usize) -> Option<usize> {
        let (start, len) = self
            .free
            .iter()
            .find(|(_, len)| **len >= need)
            .map(|(&s, &l)| (s, l))?;
        self.free.remove(&start);
        if len > need {
            self.free.insert(start + need, len - need);
        }
        Some(start)
    }

    fn free_range(&mut self, start: usize, len: usize) {
        let mut new_start = start;
        let mut new_len = len;
        if let Some((&p, &pl)) = self.free.range(..new_start).next_back() {
            if p + pl == new_start {
                self.free.remove(&p);
                new_start = p;
                new_len += pl;
            }
        }
        if let Some((&n, &nl)) = self.free.range(new_start..).next() {
            if new_start + new_len == n {
                self.free.remove(&n);
                new_len += nl;
            }
        }
        self.free.insert(new_start, new_len);
    }

    fn is_empty(&self) -> bool {
        self.free.len() == 1 && self.free.get(&0) == Some(&self.len)
    }
}

#[derive(Clone, Copy, Debug)]
struct RamRange {
    chunk: usize,
    offset: usize,
    len: usize,
}

struct RamStore {
    chunks: Vec<Option<RamChunk>>,
    limit: u64,
    capacity: u64,
    live: u64,
    peak: u64,
    pinned_active: bool,
    demo_live: u64,
    demo_capacity: u64,
    dry_run: bool,
}

impl RamStore {
    fn new(limit: u64, pinned: bool, dry_run: bool) -> Self {
        Self {
            chunks: Vec::new(),
            limit,
            capacity: 0,
            live: 0,
            peak: 0,
            pinned_active: pinned && !dry_run,
            demo_live: 0,
            demo_capacity: 0,
            dry_run,
        }
    }

    fn capacity_bytes(&self) -> u64 {
        if self.dry_run {
            self.demo_capacity
        } else {
            self.capacity
        }
    }

    fn live_bytes(&self) -> u64 {
        if self.dry_run {
            self.demo_live
        } else {
            self.live
        }
    }

    fn try_allocate(&mut self, request: usize) -> Result<Option<RamRange>, String> {
        if request == 0 {
            return Ok(None);
        }
        let need = align_up(request, ALIGN);
        if self.dry_run {
            let next = self.demo_live.saturating_add(need as u64);
            if next > self.limit {
                return Ok(None);
            }
            self.demo_live = next;
            self.demo_capacity = self.demo_capacity.max(next);
            self.peak = self.peak.max(next);
            return Ok(Some(RamRange {
                chunk: usize::MAX,
                offset: (next - need as u64) as usize,
                len: need,
            }));
        }
        for i in 0..self.chunks.len() {
            if let Some(chunk) = self.chunks[i].as_mut() {
                if let Some(offset) = chunk.alloc(need) {
                    self.live += need as u64;
                    self.peak = self.peak.max(self.live);
                    return Ok(Some(RamRange {
                        chunk: i,
                        offset,
                        len: need,
                    }));
                }
            }
        }
        let remaining = self.limit.saturating_sub(self.capacity) as usize;
        let new_len = align_down(RAM_CHUNK_BYTES.min(remaining), PAGE);
        if new_len < need {
            return Ok(None);
        }
        let mem = if self.pinned_active {
            // Mapped, so that kernels can fetch missed experts themselves.
            match HostPinnedBuf::alloc(new_len, true) {
                Ok(b) => ChunkMem::Pinned(b),
                Err(_) => {
                    // Pinning can fail when the budget is larger than the
                    // machine's lockable memory.  Keep the warehouse working
                    // with pageable chunks and record the fallback.
                    self.pinned_active = false;
                    ChunkMem::Pageable(AlignedBuf::new(new_len)?)
                }
            }
        } else {
            ChunkMem::Pageable(AlignedBuf::new(new_len)?)
        };
        let mut chunk = RamChunk::new(mem, new_len);
        let offset = chunk.alloc(need).ok_or("new RAM chunk does not fit")?;
        let idx = match self.chunks.iter().position(|c| c.is_none()) {
            Some(i) => i,
            None => {
                self.chunks.push(None);
                self.chunks.len() - 1
            }
        };
        self.chunks[idx] = Some(chunk);
        self.capacity += new_len as u64;
        self.live += need as u64;
        self.peak = self.peak.max(self.live);
        Ok(Some(RamRange {
            chunk: idx,
            offset,
            len: need,
        }))
    }

    fn free(&mut self, range: RamRange) {
        if self.dry_run {
            self.demo_live = self.demo_live.saturating_sub(range.len as u64);
            return;
        }
        let Some(chunk) = self.chunks.get_mut(range.chunk).and_then(|c| c.as_mut()) else {
            return;
        };
        chunk.free_range(range.offset, range.len);
        if let ChunkMem::Pageable(buf) = &chunk.mem {
            let start = align_up(range.offset, PAGE);
            let end = align_down(range.offset + range.len, PAGE);
            if end > start {
                unsafe {
                    crate::platform::discard_pages(
                        buf.as_ptr().add(start) as *mut u8,
                        end - start,
                    );
                }
            }
        }
        self.live = self.live.saturating_sub(range.len as u64);
    }

    /// Drop chunks that have no live allocations.  This is the only operation
    /// that returns pinned memory to HIP and releases an entire pageable
    /// chunk.  It is safe only between transfers (or after the stream has been
    /// synchronized).
    fn trim_empty_chunks(&mut self) -> usize {
        if self.dry_run {
            return 0;
        }
        let mut dropped = 0;
        for i in 0..self.chunks.len() {
            let empty = self.chunks[i].as_ref().is_some_and(RamChunk::is_empty);
            if empty {
                if let Some(chunk) = self.chunks[i].take() {
                    self.capacity = self.capacity.saturating_sub(chunk.len as u64);
                    dropped += 1;
                }
            }
        }
        dropped
    }

    fn range_ptr(&self, range: RamRange) -> Option<*const u8> {
        if self.dry_run {
            return None;
        }
        let chunk = self.chunks.get(range.chunk)?.as_ref()?;
        debug_assert!(range.offset + range.len <= chunk.len);
        Some(unsafe { chunk.mem.as_ptr().add(range.offset) })
    }

    /// GPU address of a range in mapped memory.
    fn range_device(&self, range: RamRange) -> Option<u64> {
        match &self.chunks.get(range.chunk)?.as_ref()?.mem {
            ChunkMem::Pinned(b) => Some(b.device_ptr().ok()? as u64 + range.offset as u64),
            ChunkMem::Pageable(_) => None,
        }
    }

    fn range_ptr_mut(&mut self, range: RamRange) -> Option<*mut u8> {
        if self.dry_run {
            return None;
        }
        let chunk = self.chunks.get_mut(range.chunk)?.as_mut()?;
        debug_assert!(range.offset + range.len <= chunk.len);
        Some(unsafe { chunk.mem.as_mut_ptr().add(range.offset) })
    }

    fn range_is_pinned(&self, range: RamRange) -> bool {
        if self.dry_run {
            return false;
        }
        self.chunks
            .get(range.chunk)
            .and_then(|c| c.as_ref())
            .is_some_and(|c| c.mem.is_pinned())
    }
}

enum StagingBuf {
    Pinned(HostPinnedBuf),
    Pageable(AlignedBuf),
}

impl StagingBuf {
    fn as_ptr(&self) -> *const u8 {
        match self {
            StagingBuf::Pinned(b) => b.as_ptr(),
            StagingBuf::Pageable(b) => b.as_ptr(),
        }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            StagingBuf::Pinned(b) => b.as_mut_ptr(),
            StagingBuf::Pageable(b) => b.as_mut_ptr(),
        }
    }

    fn len(&self) -> usize {
        match self {
            StagingBuf::Pinned(b) => b.len(),
            StagingBuf::Pageable(b) => b.len,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            StagingBuf::Pinned(b) => b.as_mut_slice(),
            StagingBuf::Pageable(b) => b.as_mut_slice(),
        }
    }
}

struct ExpertState {
    vram_slot: Option<u32>,
    ram: Option<RamRange>,
    cpu_copy: Option<RamRange>,
    cpu_copy_ready: bool,
    last_use: u64,
    use_count: u64,
    /// Selections observed while the model is in its answer phase.  Prompt
    /// selections update `use_count` for the replacement policy but not this.
    decode_count: u64,
    miss_count: u64,
    /// Decayed use counters: half-life 64 and 600 tokens.
    fast: f64,
    slow: f64,
}

struct LayerState {
    layer: u32,
    geometry: LayerGeometry,
    slot_capacity: usize,
    slots: Option<DeviceBuf<u8>>,
    table_host: Vec<u64>,
    /// Pinned source for small asynchronous table updates.  Without this the
    /// 8-byte H2D copies would come from pageable memory and HIP may turn
    /// them into blocking copies on the copy stream.
    table_update: Option<HostPinnedBuf>,
    table_dev: Option<DeviceBuf<u64>>,
    owner: Vec<Option<usize>>,
    /// Device address of each allocated slot.  Base slots point into `slots`;
    /// borrowed slots point into a shared KV/expert chunk.  `None` marks a
    /// slot whose borrowed chunk was returned to the KV arena.
    slot_locs: Vec<Option<u64>>,
}

impl LayerState {
    fn slot_addr(&self, slot: usize) -> u64 {
        self.slot_locs
            .get(slot)
            .and_then(|loc| *loc)
            .unwrap_or(1 + slot as u64)
    }
}

#[derive(Clone, Copy, Debug)]
struct ChunkRange {
    layer_pos: usize,
    slot_start: usize,
    slots: usize,
}

#[derive(Clone, Copy, Debug)]
enum ChunkOwner {
    Free,
    Experts(ChunkRange),
    Kv {
        token_chunk: usize,
        origin: Option<ChunkRange>,
    },
}

#[derive(Clone, Debug, Default)]
pub struct WarehouseStats {
    pub ensure_calls: u64,
    pub vram_loads: u64,
    pub vram_hits: u64,
    /// One count per expert matrix read from the file (up and down separately).
    pub ssd_reads: u64,
    pub ssd_bytes: u64,
    /// Host time spent inside file reads for expert matrices.
    pub ssd_read_s: f64,
    /// Host time blocked waiting for a staged H2D copy to finish so its
    /// staging buffer can be reused.
    pub staging_wait_s: f64,
    pub buffered_reads: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub ram_evictions: u64,
    pub cpu_copy_evictions: u64,
    pub cpu_copies_allocated: u64,
    /// Copies whose unpacked contents have been written (they can be used by
    /// the CPU expert kernels).  Copies are filled lazily when first needed.
    pub cpu_copies_filled: u64,
    pub pinned_fallback: bool,
    pub direct_io_fallback: bool,
    pub staging_pageable: bool,
    pub trimmed_chunks: u64,
    pub pressure_runs: u64,
}

/// Snapshot of per-expert usage counters for verification checks.
#[derive(Clone, Debug)]
pub struct UsageSnapshot {
    pub token_clock: u64,
    /// Layer-selection clock; this also advances for rejected candidates.
    pub state_clock: u64,
    /// (use_count, fast, slow) per expert in `specs` order.
    pub entries: Vec<(u64, f64, f64)>,
}

#[derive(Clone, Debug, Default)]
pub struct LayerStatus {
    pub layer: u32,
    pub total: usize,
    pub vram: usize,
    pub ram: usize,
    pub ram_also_vram: usize,
    pub ram_only: usize,
    pub ssd_only: usize,
    pub cpu_copies: usize,
    pub slot_capacity: usize,
}

#[derive(Clone, Debug, Default)]
pub struct WarehouseStatus {
    pub dry_run: bool,
    pub ram_limit_bytes: u64,
    pub ram_capacity_bytes: u64,
    pub ram_live_bytes: u64,
    pub ram_peak_bytes: u64,
    pub pinned_active: bool,
    pub pinned_requested: bool,
    pub direct_io_active: bool,
    pub layers: Vec<LayerStatus>,
    pub stats: WarehouseStats,
}

#[derive(Clone, Debug, Default)]
pub struct PressureReport {
    pub available_before: Option<u64>,
    pub available_after: Option<u64>,
    pub psi_before: Option<f64>,
    pub psi_after: Option<f64>,
    pub evicted_experts: u64,
    pub evicted_cpu_copies: u64,
    pub freed_bytes: u64,
    pub trimmed_chunks: u64,
}

pub struct ExpertWarehouse {
    specs: Vec<ExpertSpec>,
    lookup: HashMap<(u32, u32), usize>,
    layers: Vec<LayerState>,
    layer_pos: HashMap<u32, usize>,
    states: Vec<ExpertState>,
    ram: RamStore,
    /// Address of every expert in VRAM or mapped RAM, a row of `gpu_table_row`
    /// entries per layer, read by the kernels from host memory.
    gpu_table: Option<HostPinnedBuf>,
    gpu_table_row: usize,
    /// Table entry of each expert.
    gpu_table_at: Vec<u32>,
    cfg: WarehouseConfig,
    clock: u64,
    direct_file: Option<File>,
    buffered_file: Option<File>,
    direct_io_active: bool,
    staging: Option<StagingBuf>,
    staging_busy: bool,
    stats: WarehouseStats,
    /// Tokens observed since the current conversation began.  Drives the
    /// 64/600-token count decay and the periodic count-file save.
    token_clock: u64,
    /// Deferred post-prompt refill: highest-score missing VRAM targets first,
    /// followed by the RAM prefetch order.  Filled in small steps so a prompt
    /// answer can start without waiting for the whole refill.
    prompt_vram_pending: VecDeque<(u32, u32)>,
    prompt_vram_target: usize,
    prompt_vram_missing: usize,
    prompt_vram_loaded: usize,
    prompt_vram_skipped: usize,
    prompt_ram_order: Vec<usize>,
    prompt_ram_next: usize,
    prompt_ram_protected: HashSet<usize>,
    prompt_ram_loaded: usize,
    /// Structural fingerprint of the model file used with the counts file.
    model_fingerprint: String,
    model_path: Option<PathBuf>,
    /// Counts loaded from a previous run.  Online counters start at zero for
    /// this conversation, while saved files merge these aged priors with the
    /// current conversation's counts.
    prior_fast: Vec<f64>,
    prior_slow: Vec<f64>,
    /// True when the latest successful load came from the user's saved counts
    /// file rather than the fallback default counts file.
    loaded_from_saved: bool,
    /// When set, expert selections are recorded here instead of being counted
    /// immediately.  Speculative verification uses this to count only the
    /// accepted prefix and ignore rejected draft tokens.
    deferred_observe: Option<Vec<DeferredObservation>>,
    /// Candidate token index for the next deferred observation.  Verification
    /// loops layers outside and tokens inside, so the caller tags each row.
    deferred_token: usize,
    /// Shared KV/expert arena chunks.  Empty when `cfg.kv_share` is `None`.
    kv_chunks: Vec<DeviceBuf<u8>>,
    chunk_owner: Vec<ChunkOwner>,
    /// Cached coldest `ram+vram` victim shortlist (`(idx, key, last_use)`,
    /// reversed so `.pop()` yields the coldest candidate in O(1)).  Only
    /// `ram+vram` entries are cached here so we never evict a `ram_only`
    /// expert while any `ram+vram` copy exists.
    ram_victim_both: Vec<(usize, f64, u64)>,
    /// Experts in VRAM and in RAM at the last look, the most used one last;
    /// looked up again when none of them is left or fits.
    hot_copies: Vec<usize>,
    ram_victim_only: Vec<(usize, f64, u64)>,
    /// Lazily-created parallel `O_DIRECT` SSD reader + dedicated pinned staging
    /// buffer for speculative verification SSD misses (remains `None` when
    /// MTP verify is not used).
    verify_ssd: Option<VerifySsdReader>,
    /// Present while drafting.
    ahead: Option<ExpertAhead>,
    /// Experts the running load has marked resident before their bytes were
    /// read.  A failed load takes these marks back.
    loading: Vec<usize>,
    /// Set when a queued GPU copy cannot be trusted after a synchronization
    /// error.  The model must be reloaded before another request uses it;
    /// owner, RAM and table state may already include the failed copy.
    copy_failed: Option<String>,
    /// Capacity of each layer at load, before any online slot lending.
    slot_initial: Vec<usize>,
    /// Desired capacity per layer, updated from answer-token observations.
    slot_target: Vec<usize>,
    /// State indices of each layer's experts, in spec order.
    layer_states: Vec<Vec<usize>>,
    /// Layer positions grouped by equal slot stride.  Only these layers can
    /// exchange a whole slot without leaving unused bytes inside it.
    slot_groups: Vec<Vec<usize>>,
    /// Answer tokens observed in the current model session.
    answer_tokens: u64,
    /// True between the end of the prompt and the start of the next prompt.
    answer_phase: bool,
    slot_transfers: u64,
    slot_target_updates: u64,
    /// Set by the answer-token checkpoint; consumed on the next GPU pass
    /// before the pass sync so the target recomputation overlaps GPU work.
    slot_target_update_pending: bool,
}

struct AlignedScratch {
    ptr: *mut u8,
    len: usize,
    layout: Layout,
}

unsafe impl Send for AlignedScratch {}

impl AlignedScratch {
    fn new(bytes: usize) -> Result<Self, String> {
        let len = align_up(bytes.max(PAGE), PAGE);
        let layout = Layout::from_size_align(len, PAGE)
            .map_err(|_| format!("invalid aligned scratch layout {len}"))?;
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            return Err(format!("failed to allocate {len}-byte aligned SSD scratch"));
        }
        Ok(Self { ptr, len, layout })
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedScratch {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.ptr, self.layout);
        }
    }
}

#[derive(Clone, Copy)]
struct SsdReadJob {
    file_offset: u64,
    bytes: usize,
    dst: *mut u8,
}

unsafe impl Send for SsdReadJob {}
unsafe impl Sync for SsdReadJob {}

#[derive(Default)]
struct SsdBatchResult {
    reads: u64,
    bytes: u64,
    buffered_reads: u64,
    direct_fallback: bool,
    error: Option<String>,
}

/// Guessing and early reading of SSD experts for speculative verification.
struct ExpertAhead {
    predictor: ExpertPredictor,
    reader: Arc<ReadAhead>,
    /// Token before the running verification, and its tokens.
    verifying: Option<(u32, Vec<u32>)>,
}

struct SsdPoolShared {
    ahead: Option<Arc<ReadAhead>>,
    direct: Option<File>,
    buffered: Option<File>,
    state: Mutex<SsdPoolState>,
    wake_workers: Condvar,
    wake_main: Condvar,
}

struct SsdPoolState {
    generation: u64,
    shutdown: bool,
    jobs: Vec<SsdReadJob>,
    next_job: AtomicUsize,
    active_workers: usize,
    result: SsdBatchResult,
}

fn run_one_ssd_job(
    direct: Option<&File>,
    buffered: Option<&File>,
    ahead: Option<&ReadAhead>,
    scratch: &mut AlignedScratch,
    job: SsdReadJob,
    acc: &mut SsdBatchResult,
) {
    if job.bytes == 0 {
        return;
    }
    if let Some(ahead) = ahead {
        // SAFETY: `dst` is the job's own range of `bytes` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(job.dst, job.bytes) };
        if ahead.take(job.file_offset, dst) {
            acc.reads += 1;
            acc.bytes += job.bytes as u64;
            return;
        }
    }
    if let Some(file) = direct {
        let shift = (job.file_offset % PAGE as u64) as usize;
        let aligned_offset = job.file_offset - shift as u64;
        let read_len = align_up(shift + job.bytes, PAGE);
        if read_len <= scratch.len {
            let buf = scratch.as_mut_slice();
            match crate::platform::read_at(file, &mut buf[..read_len], aligned_offset) {
                Ok(n) if n >= shift + job.bytes => {
                    unsafe {
                        ptr::copy_nonoverlapping(buf.as_ptr().add(shift), job.dst, job.bytes);
                    }
                    acc.reads += 1;
                    acc.bytes += job.bytes as u64;
                    return;
                }
                _ => {
                    acc.direct_fallback = true;
                }
            }
        }
    }
    let Some(file) = buffered else {
        acc.error = Some("warehouse has no model file for parallel SSD read".into());
        return;
    };
    let dst_slice = unsafe { std::slice::from_raw_parts_mut(job.dst, job.bytes) };
    if let Err(e) = ExpertWarehouse::read_exact_at(file, dst_slice, job.file_offset) {
        acc.error = Some(e);
        return;
    }
    acc.reads += 1;
    acc.buffered_reads += 1;
    acc.bytes += job.bytes as u64;
}

/// Least used experts of a layer among which one with a RAM copy is preferred
/// when a missed expert takes a VRAM slot.
const VICTIMS_NEAR: usize = 16;

/// Online slot rebalancing observes answer tokens only, never the prompt.
const SLOT_REBALANCE_FIRST: u64 = 128;
const SLOT_REBALANCE_EVERY: u64 = 256;
/// Keep this many slots in every layer when slots move to another layer.  The
/// engine's smallest supported pool is much lower, but a very small pool makes
/// a batch prompt require many reload passes and has error paths that assume
/// the selected experts fit.
const SLOT_REBALANCE_MIN: usize = 64;
/// Bounds the table updates and flags a single token can queue.
pub(crate) const SLOT_REBALANCE_BUDGET: usize = 24;

/// Threads of a bulk read, and the most experts in one.
const BULK_READERS: usize = 8;
const BULK_EXPERTS: usize = 256;

/// Read many parts at once, for loads that are not part of a verification.
fn read_ssd_jobs(
    direct: Option<&File>,
    buffered: Option<&File>,
    jobs: &[SsdReadJob],
) -> Result<SsdBatchResult, String> {
    let next = AtomicUsize::new(0);
    let scratch_bytes = jobs.iter().map(|j| j.bytes).max().unwrap_or(0) + 2 * PAGE;
    let read = || -> SsdBatchResult {
        let mut done = SsdBatchResult::default();
        let mut scratch = match AlignedScratch::new(scratch_bytes) {
            Ok(scratch) => scratch,
            Err(e) => {
                done.error = Some(e);
                return done;
            }
        };
        while done.error.is_none() {
            let Some(&job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) else {
                break;
            };
            run_one_ssd_job(direct, buffered, None, &mut scratch, job, &mut done);
        }
        done
    };
    let mut all = SsdBatchResult::default();
    thread::scope(|s| {
        let readers: Vec<_> = (0..BULK_READERS.min(jobs.len())).map(|_| s.spawn(read)).collect();
        for reader in readers {
            let Ok(done) = reader.join() else {
                all.error = Some("SSD reader thread panicked".into());
                continue;
            };
            all.reads += done.reads;
            all.bytes += done.bytes;
            all.buffered_reads += done.buffered_reads;
            all.direct_fallback |= done.direct_fallback;
            all.error = all.error.take().or(done.error);
        }
    });
    match all.error.take() {
        Some(e) => Err(e),
        None => Ok(all),
    }
}

/// Persistent 4-way parallel NVMe reader (main thread + 3 worker threads) plus
/// a dedicated pinned staging buffer for uncached cold draft-only SSD misses.
struct VerifySsdReader {
    shared: Arc<SsdPoolShared>,
    main_scratch: AlignedScratch,
    workers: Vec<JoinHandle<()>>,
    staging: HostPinnedBuf,
}

impl VerifySsdReader {
    fn new(
        direct: Option<&File>,
        buffered: Option<&File>,
        scratch_bytes: usize,
        staging_bytes: usize,
        ahead: Option<Arc<ReadAhead>>,
    ) -> Result<Self, String> {
        let direct_clone = match direct {
            Some(f) => Some(f.try_clone().map_err(|e| format!("clone direct file: {e}"))?),
            None => None,
        };
        let buffered_clone = match buffered {
            Some(f) => Some(f.try_clone().map_err(|e| format!("clone buffered file: {e}"))?),
            None => None,
        };
        let main_scratch = AlignedScratch::new(scratch_bytes)?;
        let staging = HostPinnedBuf::alloc(staging_bytes, false)?;
        let shared = Arc::new(SsdPoolShared {
            ahead,
            direct: direct_clone,
            buffered: buffered_clone,
            state: Mutex::new(SsdPoolState {
                generation: 0,
                shutdown: false,
                jobs: Vec::new(),
                next_job: AtomicUsize::new(0),
                active_workers: 0,
                result: SsdBatchResult::default(),
            }),
            wake_workers: Condvar::new(),
            wake_main: Condvar::new(),
        });
        const BG_WORKERS: usize = 2;
        let mut workers = Vec::with_capacity(BG_WORKERS);
        for _ in 0..BG_WORKERS {
            let shared_w = Arc::clone(&shared);
            let mut scratch_w = AlignedScratch::new(scratch_bytes)?;
            let handle = thread::Builder::new()
                .name("swik-ssd-read".into())
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        let jobs_ptr: *const SsdReadJob;
                        let jobs_len: usize;
                        {
                            let mut st = shared_w.state.lock().unwrap();
                            while !st.shutdown && st.generation == seen_gen {
                                st = shared_w.wake_workers.wait(st).unwrap();
                            }
                            if st.shutdown {
                                break;
                            }
                            seen_gen = st.generation;
                            jobs_ptr = st.jobs.as_ptr();
                            jobs_len = st.jobs.len();
                        }
                        let mut local = SsdBatchResult::default();
                        loop {
                            let idx = {
                                let st = shared_w.state.lock().unwrap();
                                st.next_job.fetch_add(1, Ordering::Relaxed)
                            };
                            if idx >= jobs_len {
                                break;
                            }
                            let job = unsafe { *jobs_ptr.add(idx) };
                            run_one_ssd_job(
                                shared_w.direct.as_ref(),
                                shared_w.buffered.as_ref(),
                                shared_w.ahead.as_deref(),
                                &mut scratch_w,
                                job,
                                &mut local,
                            );
                        }
                        let mut st = shared_w.state.lock().unwrap();
                        st.result.reads += local.reads;
                        st.result.bytes += local.bytes;
                        st.result.buffered_reads += local.buffered_reads;
                        st.result.direct_fallback |= local.direct_fallback;
                        if st.result.error.is_none() && local.error.is_some() {
                            st.result.error = local.error;
                        }
                        st.active_workers -= 1;
                        if st.active_workers == 0 {
                            shared_w.wake_main.notify_one();
                        }
                    }
                })
                .map_err(|e| format!("spawn SSD reader worker: {e}"))?;
            workers.push(handle);
        }
        Ok(Self {
            shared,
            main_scratch,
            workers,
            staging,
        })
    }

    fn read_batch(&mut self, jobs: Vec<SsdReadJob>) -> Result<SsdBatchResult, String> {
        if jobs.is_empty() {
            return Ok(SsdBatchResult::default());
        }
        if jobs.len() == 1 {
            let mut local = SsdBatchResult::default();
            run_one_ssd_job(
                self.shared.direct.as_ref(),
                self.shared.buffered.as_ref(),
                self.shared.ahead.as_deref(),
                &mut self.main_scratch,
                jobs[0],
                &mut local,
            );
            if let Some(err) = local.error.take() {
                return Err(err);
            }
            return Ok(local);
        }
        let n_jobs = jobs.len();
        let n_workers = self.workers.len();
        let jobs_ptr: *const SsdReadJob;
        {
            let mut st = self.shared.state.lock().unwrap();
            st.jobs = jobs;
            jobs_ptr = st.jobs.as_ptr();
            st.next_job.store(0, Ordering::Relaxed);
            st.result = SsdBatchResult::default();
            st.active_workers = n_workers;
            st.generation = st.generation.wrapping_add(1);
            self.shared.wake_workers.notify_all();
        }
        // Main thread participates as worker 0 so 2 jobs = 2-way parallel and
        // 4+ jobs = 4-way parallel with zero wasted main-thread wait.
        let mut local = SsdBatchResult::default();
        loop {
            let idx = {
                let st = self.shared.state.lock().unwrap();
                st.next_job.fetch_add(1, Ordering::Relaxed)
            };
            if idx >= n_jobs {
                break;
            }
            let job = unsafe { *jobs_ptr.add(idx) };
            run_one_ssd_job(
                self.shared.direct.as_ref(),
                self.shared.buffered.as_ref(),
                self.shared.ahead.as_deref(),
                &mut self.main_scratch,
                job,
                &mut local,
            );
        }
        let mut st = self.shared.state.lock().unwrap();
        while st.active_workers > 0 {
            st = self.shared.wake_main.wait(st).unwrap();
        }
        st.jobs.clear();
        let mut res = std::mem::take(&mut st.result);
        res.reads += local.reads;
        res.bytes += local.bytes;
        res.buffered_reads += local.buffered_reads;
        res.direct_fallback |= local.direct_fallback;
        if res.error.is_none() && local.error.is_some() {
            res.error = local.error;
        }
        if let Some(err) = res.error.take() {
            return Err(err);
        }
        Ok(res)
    }
}

impl Drop for VerifySsdReader {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap();
            st.shutdown = true;
            self.shared.wake_workers.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

/// Work queued by the deferred post-prompt refill.
#[derive(Clone, Copy, Debug, Default)]
pub struct PromptRefillPlan {
    pub vram_targets: usize,
    pub vram_missing: usize,
    pub vram_pending: usize,
    pub ram_order: usize,
}

/// Refill work that remains after one small refill step.
#[derive(Clone, Copy, Debug, Default)]
pub struct PromptRefillProgress {
    pub vram_left: usize,
    pub ram_left: usize,
    pub vram_loaded: usize,
    pub ram_loaded: usize,
    pub vram_skipped: usize,
}

struct DeferredObservation {
    token: usize,
    selected: Vec<usize>,
    resident: Vec<bool>,
}

/// One missed expert of a GPU pass that may move into a VRAM slot.
#[derive(Clone, Copy, Debug)]
pub struct GpuPromotion {
    pub expert: u32,
    pub may_move: bool,
    /// Address of the expert in the pass scratch.  When set, the promotion
    /// copies it inside VRAM instead of sending it from RAM again.
    pub scratch: Option<u64>,
}

impl ExpertWarehouse {
    pub fn new(
        model_path: Option<&Path>,
        specs: Vec<ExpertSpec>,
        layer_configs: Vec<LayerConfig>,
        cfg: WarehouseConfig,
        stream: Option<&GpuStream>,
    ) -> Result<Self, String> {
        if specs.is_empty() {
            return Err("warehouse requires at least one expert".into());
        }
        if layer_configs.is_empty() {
            return Err("warehouse requires at least one layer".into());
        }
        if !cfg.dry_run && (model_path.is_none() || stream.is_none()) {
            return Err("a real warehouse requires a model path and a GPU stream".into());
        }
        let mut layer_pos = HashMap::new();
        for (i, l) in layer_configs.iter().enumerate() {
            if layer_pos.insert(l.layer, i).is_some() {
                return Err(format!("duplicate warehouse layer {}", l.layer));
            }
        }
        let mut layer_specs: Vec<Vec<usize>> = vec![Vec::new(); layer_configs.len()];
        let mut lookup = HashMap::new();
        for (i, spec) in specs.iter().enumerate() {
            let Some(&pos) = layer_pos.get(&spec.layer) else {
                return Err(format!(
                    "expert spec layer {} has no layer configuration",
                    spec.layer
                ));
            };
            if spec.up.bytes == 0
                || spec.down.bytes == 0
                || spec.up.file_offset.checked_add(spec.up.bytes as u64).is_none()
                || spec.down.file_offset.checked_add(spec.down.bytes as u64).is_none()
            {
                return Err(format!(
                    "layer {} expert {} has invalid parts",
                    spec.layer, spec.expert
                ));
            }
            if lookup.insert((spec.layer, spec.expert), i).is_some() {
                return Err(format!(
                    "duplicate expert {} in layer {}",
                    spec.expert, spec.layer
                ));
            }
            layer_specs[pos].push(i);
        }
        let mut layers = Vec::with_capacity(layer_configs.len());
        for (i, lc) in layer_configs.iter().enumerate() {
            let idxs = &layer_specs[i];
            if idxs.is_empty() {
                return Err(format!("layer {} has no expert specs", lc.layer));
            }
            let first = &specs[idxs[0]];
            let up_bytes = first.up.bytes;
            let down_bytes = first.down.bytes;
            for &idx in idxs {
                let s = &specs[idx];
                if s.up.bytes != up_bytes || s.down.bytes != down_bytes {
                    return Err(format!(
                        "layer {} experts have different matrix sizes",
                        lc.layer
                    ));
                }
            }
            let down_offset = align_up(up_bytes, 16);
            let slot_bytes = down_offset
                .checked_add(down_bytes)
                .ok_or_else(|| format!("layer {} slot size overflow", lc.layer))?;
            let slot_stride = align_up(slot_bytes, 16);
            let max_expert = idxs
                .iter()
                .map(|&idx| specs[idx].expert)
                .max()
                .unwrap_or(0) as usize;
            let table_host = vec![0u64; max_expert + 1];
            let table_update = if cfg.dry_run {
                None
            } else {
                match HostPinnedBuf::alloc(table_host.len() * 8, false) {
                    Ok(mut buf) => {
                        buf.as_mut_slice().fill(0);
                        Some(buf)
                    }
                    Err(_) => None,
                }
            };
            let (slots, table_dev) = if cfg.dry_run {
                (None, None)
            } else {
                let stream = stream.ok_or("missing GPU stream")?;
                let bytes = lc
                    .slot_capacity
                    .checked_mul(slot_stride)
                    .ok_or_else(|| format!("layer {} slot byte overflow", lc.layer))?;
                let slots = if bytes == 0 {
                    None
                } else {
                    Some(DeviceBuf::<u8>::alloc(bytes)?)
                };
                // `table_dev` may come from the device cache.  It is written
                // on the compute stream here; later copy-stream updates of
                // this buffer happen only after the host observes a router
                // flag, which orders all preceding compute-stream work.
                let table_dev = Some(gpu::upload_slice_pinned(&table_host, Some(stream))?);
                (slots, table_dev)
            };
            let slot_locs = {
                let base = slots.as_ref().map(|b| b.device_ptr() as u64);
                (0..lc.slot_capacity)
                    .map(|i| base.map(|b| b + (i * slot_stride) as u64))
                    .collect()
            };
            layers.push(LayerState {
                layer: lc.layer,
                geometry: LayerGeometry {
                    up_bytes,
                    down_bytes,
                    down_offset,
                    slot_bytes,
                    slot_stride,
                },
                slot_capacity: lc.slot_capacity,
                slots,
                table_host,
                table_update,
                table_dev,
                owner: vec![None; lc.slot_capacity],
                slot_locs,
            });
        }

        let max_part = specs
            .iter()
            .map(|s| s.up.bytes.max(s.down.bytes))
            .max()
            .unwrap_or(0);
        let staging_bytes = align_up(max_part + 2 * PAGE, PAGE);
        let (direct_file, buffered_file, direct_io_active) = if cfg.dry_run {
            (None, None, false)
        } else {
            let path = model_path.ok_or("missing model path")?;
            let buffered = File::open(path)
                .map_err(|e| format!("open {}: {e}", path.display()))?;
            let mut direct = None;
            if cfg.direct_io {
                direct = crate::platform::open_direct(path).ok();
            }
            let active = direct.is_some();
            (direct, Some(buffered), active)
        };
        let staging = if cfg.dry_run {
            None
        } else {
            Some(match HostPinnedBuf::alloc(staging_bytes, false) {
                Ok(b) => StagingBuf::Pinned(b),
                Err(_) => StagingBuf::Pageable(AlignedBuf::new(staging_bytes)?),
            })
        };
        let staging_pageable = matches!(staging, Some(StagingBuf::Pageable(_)));
        let states = (0..specs.len())
            .map(|_| ExpertState {
                vram_slot: None,
                ram: None,
                cpu_copy: None,
                cpu_copy_ready: false,
                last_use: 0,
                use_count: 0,
                decode_count: 0,
                miss_count: 0,
                fast: 0.0,
                slow: 0.0,
            })
            .collect();
        let ram = RamStore::new(cfg.ram_limit_bytes, cfg.pinned_ram, cfg.dry_run);
        let mut stats = WarehouseStats::default();
        stats.staging_pageable = staging_pageable;
        if !cfg.dry_run && cfg.direct_io && !direct_io_active {
            stats.direct_io_fallback = true;
        }
        stats.pinned_fallback = cfg.pinned_ram && !ram.pinned_active && !cfg.dry_run;
        let model_fingerprint = model_fingerprint(model_path, &specs);
        let n_experts = specs.len();
        let mut kv_chunks = Vec::new();
        let mut chunk_owner = Vec::new();
        if let Some(share) = cfg.kv_share.as_ref() {
            if cfg.dry_run {
                return Err("shared KV chunks require the live GPU path".into());
            }
            if share.chunk_bytes == 0 || share.chunk_bytes % 16 != 0 {
                return Err(format!(
                    "shared KV chunk size {} is not aligned",
                    share.chunk_bytes
                ));
            }
            if share.lend_chunks > share.max_chunks {
                return Err(format!(
                    "shared KV chunk lend count {} exceeds {} chunks",
                    share.lend_chunks, share.max_chunks
                ));
            }
            for _ in 0..share.max_chunks {
                kv_chunks.push(DeviceBuf::<u8>::alloc(share.chunk_bytes)?);
            }
            chunk_owner = vec![ChunkOwner::Free; share.max_chunks];
        }
        let mut wh = Self {
            specs,
            lookup,
            layers,
            layer_pos,
            states,
            ram,
            gpu_table: None,
            gpu_table_row: 0,
            gpu_table_at: Vec::new(),
            cfg,
            clock: 0,
            direct_file,
            buffered_file,
            direct_io_active,
            staging,
            staging_busy: false,
            stats,
            token_clock: 0,
            prompt_vram_pending: VecDeque::new(),
            prompt_vram_target: 0,
            prompt_vram_missing: 0,
            prompt_vram_loaded: 0,
            prompt_vram_skipped: 0,
            prompt_ram_order: Vec::new(),
            prompt_ram_next: 0,
            prompt_ram_protected: HashSet::new(),
            prompt_ram_loaded: 0,
            model_fingerprint,
            model_path: model_path.map(|p| p.to_path_buf()),
            prior_fast: vec![0.0; n_experts],
            prior_slow: vec![0.0; n_experts],
            loaded_from_saved: false,
            deferred_observe: None,
            deferred_token: 0,
            kv_chunks,
            chunk_owner,
            ram_victim_both: Vec::new(),
            hot_copies: Vec::new(),
            ram_victim_only: Vec::new(),
            verify_ssd: None,
            ahead: None,
            loading: Vec::new(),
            copy_failed: None,
            slot_initial: Vec::new(),
            slot_target: Vec::new(),
            layer_states: layer_specs,
            slot_groups: Vec::new(),
            answer_tokens: 0,
            answer_phase: false,
            slot_transfers: 0,
            slot_target_updates: 0,
            slot_target_update_pending: false,
        };
        if let Some(share) = wh.cfg.kv_share.clone() {
            let n_layers = wh.layers.len();
            for chunk in 0..share.lend_chunks {
                wh.attach_chunk(chunk, chunk % n_layers)?;
            }
        }
        wh.refresh_slot_rebalance_layout();
        Ok(wh)
    }

    pub fn config(&self) -> &WarehouseConfig {
        &self.cfg
    }

    fn slot_rebalance_active(&self) -> bool {
        self.cfg.slot_rebalance && self.cfg.kv_share.is_none()
    }

    fn refresh_slot_rebalance_layout(&mut self) {
        self.slot_initial = self.layers.iter().map(|l| l.slot_capacity).collect();
        self.slot_target = self.slot_initial.clone();
        let mut by_stride: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        for (pos, layer) in self.layers.iter().enumerate() {
            by_stride
                .entry(layer.geometry.slot_stride as i64)
                .or_default()
                .push(pos);
        }
        self.slot_groups = by_stride.into_values().collect();
    }

    /// Enter or leave the answer phase.  Only answer-phase selections feed the
    /// slot-rebalancing counters; prompt selections still feed the replacement
    /// policy through `use_count`.
    pub fn set_answer_phase(&mut self, enabled: bool) {
        self.answer_phase = enabled;
        if !enabled {
            self.slot_target_update_pending = false;
        }
    }

    pub fn answer_phase(&self) -> bool {
        self.answer_phase
    }

    pub fn answer_tokens(&self) -> u64 {
        self.answer_tokens
    }

    pub fn slot_targets(&self) -> &[usize] {
        &self.slot_target
    }

    pub fn slot_initial_capacities(&self) -> &[usize] {
        &self.slot_initial
    }

    pub fn slot_transfers(&self) -> u64 {
        self.slot_transfers
    }

    /// Start a new answer-observation window without changing capacities.
    /// Used after the warm-up and by tests; conversation resets use
    /// [`Self::restore_slot_rebalance_layout`] so the next conversation starts
    /// from the load-time equal split.
    pub fn reset_slot_rebalance_session(&mut self) {
        for st in &mut self.states {
            st.decode_count = 0;
        }
        self.answer_tokens = 0;
        self.answer_phase = false;
        self.slot_target = self.layers.iter().map(|l| l.slot_capacity).collect();
        self.slot_transfers = 0;
        self.slot_target_updates = 0;
        self.slot_target_update_pending = false;
    }

    /// Move whole slots back to the load-time capacities and start a new
    /// answer-observation window.  This runs between conversations, after
    /// promotions have settled, so it is not on a decode path.  Free slots and
    /// residents with a RAM copy are preferred; if a donor has neither, the
    /// coldest resident is copied to RAM (D2H) so the next conversation can
    /// start from the load-time split.  Online decode passes never allow that
    /// D2H.  The table updates are queued on `stream` and synchronized before
    /// this returns, because the caller has no promotion flag to wait on.
    pub fn restore_slot_rebalance_layout(
        &mut self,
        stream: Option<&GpuStream>,
    ) -> Result<usize, String> {
        self.ensure_copy_ok()?;
        if !self.slot_rebalance_active() {
            self.reset_slot_rebalance_session();
            return Ok(0);
        }
        if !self.cfg.dry_run && stream.is_none() {
            return Err("slot restore requires a GPU stream".into());
        }
        if !self.cfg.dry_run {
            if let Some(stream) = stream {
                self.sync_copies(stream, "pre-restore GPU sync failed")?;
            }
        }
        // A failed pass may have left deferred picks that were never applied.
        // The next conversation must not consume them.
        self.deferred_observe = None;
        let initial = self.slot_initial.clone();
        if initial.len() != self.layers.len() {
            return Err("slot restore layout does not match the layers".into());
        }
        self.slot_target = initial.clone();
        let max_block = self
            .layers
            .iter()
            .map(|l| l.layer as usize + 1)
            .max()
            .unwrap_or(0);
        let protected = vec![Vec::new(); max_block];
        let mut donor_changes: BTreeMap<usize, Vec<(u32, u64)>> = BTreeMap::new();
        let mut exhausted: HashSet<usize> = HashSet::new();
        let mut moved = 0usize;
        let groups = self.slot_groups.clone();
        loop {
            let mut progress = false;
            for group in &groups {
                if group.len() <= 1 {
                    continue;
                }
                let donor = group.iter().copied().find(|&p| {
                    self.layers[p].slot_capacity > initial[p] && !exhausted.contains(&p)
                });
                let receiver = group
                    .iter()
                    .copied()
                    .find(|&p| self.layers[p].slot_capacity < initial[p]);
                let (Some(donor), Some(receiver)) = (donor, receiver) else {
                    continue;
                };
                if self.try_lend_one_slot(
                    donor,
                    receiver,
                    &protected,
                    &mut donor_changes,
                    stream,
                    true,
                )? {
                    moved += 1;
                    progress = true;
                } else {
                    exhausted.insert(donor);
                }
            }
            if !progress {
                break;
            }
        }
        if !donor_changes.is_empty() {
            self.ram_victim_only.clear();
            self.ram_victim_both.clear();
        }
        self.update_host_tables(&donor_changes)?;
        let changed = donor_changes.values().filter(|changes| !changes.is_empty()).count();
        if !self.cfg.dry_run {
            if let Some(stream) = stream {
                self.rebuild_layer_tables_from_state(stream)?;
                self.sync_copies(stream, "slot restore table sync failed")?;
            }
        }
        let surplus: usize = self
            .layers
            .iter()
            .enumerate()
            .map(|(p, l)| initial[p].saturating_sub(l.slot_capacity))
            .sum();
        let deficit: usize = self
            .layers
            .iter()
            .enumerate()
            .map(|(p, l)| l.slot_capacity.saturating_sub(initial[p]))
            .sum();
        if moved > 0 || surplus > 0 || deficit > 0 {
            eprintln!(
                "[slot-rebalance] restored equal capacities: moved {moved} slots, {changed} donor tables, below_initial={surplus} above_initial={deficit}"
            );
        }
        self.reset_slot_rebalance_session();
        Ok(moved)
    }

    /// Update the host copy of each donor table.  Called before queueing any
    /// device copy so a failed copy cannot leave another donor's host table
    /// stale.
    fn update_host_tables(
        &mut self,
        donor_changes: &BTreeMap<usize, Vec<(u32, u64)>>,
    ) -> Result<(), String> {
        for (&pos, changes) in donor_changes {
            let layer = &mut self.layers[pos];
            for &(id, addr) in changes {
                let idx = id as usize;
                if idx >= layer.table_host.len() {
                    return Err(format!(
                        "layer {} expert id {id} exceeds table length {}",
                        layer.layer,
                        layer.table_host.len()
                    ));
                }
                layer.table_host[idx] = addr;
            }
        }
        Ok(())
    }

    /// Rebuild every per-layer device table from the authoritative slot
    /// ownership.  Only VRAM-resident experts have a nonzero entry; the global
    /// table handles RAM experts.  The caller must synchronize `stream` before
    /// the table is read.  Used at a conversation boundary to recover from a
    /// partially failed table update or a failed promotion copy without
    /// touching the expert placement.
    fn rebuild_layer_tables_from_state(&mut self, stream: &GpuStream) -> Result<(), String> {
        let specs = &self.specs;
        for layer in &mut self.layers {
            let LayerState {
                table_host,
                table_update,
                table_dev,
                owner,
                slot_locs,
                ..
            } = layer;
            let Some(dev) = table_dev.as_mut() else {
                continue;
            };
            let n = table_host.len();
            if n == 0 {
                continue;
            }
            let base = dev.device_ptr_mut() as *mut c_void;
            table_host.fill(0);
            for (slot, owner) in owner.iter().enumerate() {
                if let Some(idx) = *owner {
                    let expert = specs[idx].expert as usize;
                    if expert < n {
                        table_host[expert] = slot_locs[slot].unwrap_or(0);
                    }
                }
            }
            if let Some(pinned) = table_update.as_mut() {
                let bytes = pinned.as_mut_slice();
                for (i, value) in table_host.iter().enumerate() {
                    bytes[i * 8..i * 8 + 8].copy_from_slice(&value.to_ne_bytes());
                }
                gpu::memcpy_h2d_async(
                    base,
                    pinned.as_ptr() as *const c_void,
                    n * 8,
                    Some(stream),
                )?;
            } else {
                gpu::memcpy_h2d_async(
                    base,
                    table_host.as_ptr() as *const c_void,
                    n * 8,
                    Some(stream),
                )?;
            }
        }
        Ok(())
    }

    /// Update every donor's host table and queue its device entries.  The host
    /// tables are complete before the first device copy is queued.
    fn apply_donor_tables(
        &mut self,
        donor_changes: &BTreeMap<usize, Vec<(u32, u64)>>,
        stream: Option<&GpuStream>,
    ) -> Result<Vec<u32>, String> {
        self.update_host_tables(donor_changes)?;
        let mut changed_blocks = Vec::new();
        for (&pos, changes) in donor_changes {
            if changes.is_empty() {
                continue;
            }
            self.queue_table_changes(pos, &changes, stream)?;
            changed_blocks.push(self.layers[pos].layer);
        }
        Ok(changed_blocks)
    }

    /// Count one accepted answer token (a decode step or an accepted token of
    /// a verify batch) and mark a target update at
    /// the configured checkpoints.  The target computation itself runs on the
    /// next GPU pass before its sync, overlapping the GPU work.
    pub fn note_answer_step(&mut self) {
        if !self.slot_rebalance_active() || !self.answer_phase {
            return;
        }
        self.answer_tokens = self.answer_tokens.saturating_add(1);
        let n = self.answer_tokens;
        if n == SLOT_REBALANCE_FIRST
            || (n > SLOT_REBALANCE_FIRST && (n - SLOT_REBALANCE_FIRST) % SLOT_REBALANCE_EVERY == 0)
        {
            self.slot_target_update_pending = true;
        }
    }

    /// Apply a target update scheduled by [`Self::note_answer_step`], if any.
    /// Called while the next GPU pass is in flight and before it is
    /// synchronized, so the host work is not added to the decode critical path.
    pub fn maybe_update_slot_targets(&mut self) {
        if self.slot_target_update_pending {
            self.slot_target_update_pending = false;
            self.update_slot_targets();
        }
    }

    fn layer_decode_counts(&self, pos: usize) -> Vec<u64> {
        let mut counts: Vec<u64> = self
            .layer_states[pos]
            .iter()
            .map(|&idx| self.states[idx].decode_count)
            .collect();
        counts.sort_unstable_by(|a, b| b.cmp(a));
        counts
    }

    fn update_slot_targets(&mut self) {
        if !self.slot_rebalance_active() {
            return;
        }
        let mut target: Vec<usize> = self.layers.iter().map(|l| l.slot_capacity).collect();
        let counts: Vec<Vec<u64>> = (0..self.layers.len())
            .map(|p| self.layer_decode_counts(p))
            .collect();
        for group in &self.slot_groups {
            if group.len() <= 1 {
                continue;
            }
            let total: usize = group.iter().map(|&p| self.layers[p].slot_capacity).sum();
            let mins: Vec<usize> = group
                .iter()
                .map(|&p| SLOT_REBALANCE_MIN.min(counts[p].len()))
                .collect();
            let min_sum: usize = mins.iter().sum();
            if total < min_sum {
                continue;
            }
            for (i, &p) in group.iter().enumerate() {
                target[p] = mins[i];
            }
            let mut used = min_sum;
            let mut heap = std::collections::BinaryHeap::new();
            for &p in group {
                if target[p] < counts[p].len() {
                    heap.push((counts[p][target[p]], Reverse(target[p]), p));
                }
            }
            while used < total {
                let Some((_count, Reverse(cap), p)) = heap.pop() else {
                    break;
                };
                if cap != target[p] || cap >= counts[p].len() {
                    continue;
                }
                target[p] += 1;
                used += 1;
                if target[p] < counts[p].len() {
                    heap.push((counts[p][target[p]], Reverse(target[p]), p));
                }
            }
        }
        self.slot_target = target;
        self.slot_target_updates += 1;
        eprintln!(
            "[slot-rebalance] answer_tokens={} targets={:?}",
            self.answer_tokens, self.slot_target
        );
    }

    /// Prepare the post-prompt refill without copying anything.  The prompt
    /// answer can be emitted first; [`Self::prompt_refill_step`] then moves
    /// the missing positive-score VRAM targets and refills RAM in small
    /// slices between decode tokens.
    pub fn begin_prompt_refill(
        &mut self,
        _stream: Option<&GpuStream>,
    ) -> Result<PromptRefillPlan, String> {
        self.prompt_vram_pending.clear();
        self.prompt_vram_target = 0;
        self.prompt_vram_missing = 0;
        self.prompt_vram_loaded = 0;
        self.prompt_vram_skipped = 0;
        self.prompt_ram_order.clear();
        self.prompt_ram_next = 0;
        self.prompt_ram_protected.clear();
        self.prompt_ram_loaded = 0;
        if self.cfg.freeze_placement {
            return Ok(PromptRefillPlan::default());
        }
        let vram_plan = self.vram_plan();
        let order = self.expert_order();
        let mut pending: Vec<(f64, u32, u32)> = Vec::new();
        for (pos, ids) in vram_plan.iter().enumerate() {
            let layer = self.layers[pos].layer;
            self.prompt_vram_target += ids.len();
            for &id in ids {
                let Some(&idx) = self.lookup.get(&(layer, id)) else {
                    continue;
                };
                if self.states[idx].vram_slot.is_none() {
                    self.prompt_vram_missing += 1;
                    let score = self.policy_key(idx);
                    // Zero-score slots are already full of an arbitrary
                    // zero-score resident.  Reloading a different zero-score
                    // expert is pure copy work, so leave the current resident.
                    if score > 0.0 {
                        pending.push((score, layer, id));
                    }
                }
            }
        }
        pending.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        self.prompt_vram_pending = pending
            .into_iter()
            .map(|(_, layer, id)| (layer, id))
            .collect();
        let vram_pending = self.prompt_vram_pending.len();
        self.set_lru_ranks(&order);
        self.prompt_ram_order = order;
        Ok(PromptRefillPlan {
            vram_targets: self.prompt_vram_target,
            vram_missing: self.prompt_vram_missing,
            vram_pending,
            ram_order: self.prompt_ram_order.len(),
        })
    }

    /// Perform one bounded slice of the deferred post-prompt refill.  VRAM
    /// targets are loaded highest score first, then the RAM prefetch advances
    /// from its saved cursor.  A target that no longer beats the current
    /// victim is skipped.  A zero time budget means no work; `None` means no
    /// time limit.  The caller must run on the model's compute stream.
    pub fn prompt_refill_step(
        &mut self,
        stream: Option<&GpuStream>,
        max_vram: usize,
        max_ram: usize,
        max_time: Option<Duration>,
    ) -> Result<PromptRefillProgress, String> {
        let start = Instant::now();
        let mut vram_done = 0usize;
        while vram_done < max_vram {
            if max_time.is_some_and(|limit| start.elapsed() >= limit) {
                break;
            }
            let Some((layer, id)) = self.prompt_vram_pending.pop_front() else {
                break;
            };
            let Some(&idx) = self.lookup.get(&(layer, id)) else {
                continue;
            };
            if self.states[idx].vram_slot.is_some() {
                continue;
            }
            // The target's score and the resident set can change while the
            // answer is decoded.  Do not copy an expert that no longer beats
            // the current victim; replacing an equally or more valuable
            // resident would only add a copy and could evict decode-hot state.
            if !self.prompt_vram_target_improves(layer, idx) {
                self.prompt_vram_skipped += 1;
                continue;
            }
            self.ensure_experts_impl(layer, &[id], stream, false, false, true)?;
            if self.states[idx].vram_slot.is_some() {
                self.prompt_vram_loaded += 1;
                vram_done += 1;
            }
        }
        let mut ram_done = 0usize;
        let mut protected = std::mem::take(&mut self.prompt_ram_protected);
        while ram_done < max_ram && self.prompt_ram_next < self.prompt_ram_order.len() {
            if max_time.is_some_and(|limit| start.elapsed() >= limit) {
                break;
            }
            let idx = self.prompt_ram_order[self.prompt_ram_next];
            self.prompt_ram_next += 1;
            protected.insert(idx);
            if self.states[idx].ram.is_some() {
                continue;
            }
            let need = self.specs[idx].ram_bytes();
            if need == 0 {
                continue;
            }
            let Some(range) = self.allocate_ram(need, &protected, stream)? else {
                self.prompt_ram_next = self.prompt_ram_order.len();
                break;
            };
            self.read_expert_into_ram(idx, range, stream)?;
            self.states[idx].ram = Some(range);
            self.prompt_ram_loaded += 1;
            ram_done += 1;
        }
        self.prompt_ram_protected = protected;
        Ok(self.prompt_refill_status())
    }

    /// Finish all queued post-prompt refill work.  Used after a short answer
    /// or at shutdown so the remaining copies still continue.
    pub fn finish_prompt_refill(
        &mut self,
        stream: Option<&GpuStream>,
    ) -> Result<PromptRefillProgress, String> {
        self.prompt_refill_step(stream, usize::MAX, usize::MAX, None)
    }

    pub fn prompt_refill_status(&self) -> PromptRefillProgress {
        PromptRefillProgress {
            vram_left: self.prompt_vram_pending.len(),
            ram_left: self.prompt_ram_order.len().saturating_sub(self.prompt_ram_next),
            vram_loaded: self.prompt_vram_loaded,
            ram_loaded: self.prompt_ram_loaded,
            vram_skipped: self.prompt_vram_skipped,
        }
    }

    /// Whether a missing VRAM target is still worth copying in place of the
    /// expert the replacement policy would evict right now.  An empty slot
    /// always accepts the target; with full slots, an equal or colder target
    /// is skipped rather than causing a copy and a later round trip.
    fn prompt_vram_target_improves(&self, layer: u32, idx: usize) -> bool {
        let Some(&layer_pos) = self.layer_pos.get(&layer) else {
            return false;
        };
        if self.find_free_slot(layer_pos).is_some() {
            return true;
        }
        let mut selected = HashSet::new();
        selected.insert(idx);
        let Some(slot) = self.choose_vram_victim(layer_pos, &selected) else {
            return false;
        };
        let Some(victim) = self.layers[layer_pos].owner[slot] else {
            return true;
        };
        match self.cfg.replace {
            ReplacePolicy::Score => self.policy_key(idx) > self.policy_key(victim),
            ReplacePolicy::Lru => self.states[idx].last_use > self.states[victim].last_use,
        }
    }

    fn policy_key(&self, idx: usize) -> f64 {
        let s = &self.states[idx];
        let score = s.fast + 0.5 * s.slow;
        let bytes = self.specs[idx].total_bytes().max(1) as f64;
        score / bytes
    }

    fn expert_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.specs.len()).collect();
        order.sort_by(|&a, &b| {
            self.policy_key(b)
                .partial_cmp(&self.policy_key(a))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| self.specs[a].layer.cmp(&self.specs[b].layer))
                .then_with(|| self.specs[a].expert.cmp(&self.specs[b].expert))
        });
        order
    }

    fn layer_expert_order(&self, layer: u32) -> Vec<usize> {
        let mut order: Vec<usize> = self
            .specs
            .iter()
            .enumerate()
            .filter(|(_, s)| s.layer == layer)
            .map(|(i, _)| i)
            .collect();
        order.sort_by(|&a, &b| {
            self.policy_key(b)
                .partial_cmp(&self.policy_key(a))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| self.specs[a].expert.cmp(&self.specs[b].expert))
        });
        order
    }

    fn layer_expert_count(&self, pos: usize) -> usize {
        let layer = self.layers[pos].layer;
        self.specs
            .iter()
            .filter(|s| s.layer == layer)
            .map(|s| s.expert as usize + 1)
            .max()
            .unwrap_or(0)
    }

    fn note_selected(&mut self, selected: &[usize]) {
        let count_decode = self.slot_rebalance_active() && self.answer_phase;
        for &idx in selected {
            let resident = self.states[idx].vram_slot.is_some();
            let st = &mut self.states[idx];
            if !resident {
                st.miss_count += 1;
            }
            st.use_count += 1;
            if count_decode {
                st.decode_count += 1;
            }
            st.last_use = self.clock;
            st.fast += 1.0;
            st.slow += 1.0;
        }
    }

    pub fn reset_conversation_counts(&mut self) {
        for st in &mut self.states {
            st.fast = 0.0;
            st.slow = 0.0;
            st.use_count = 0;
            st.miss_count = 0;
        }
        self.token_clock = 0;
        self.reset_slot_rebalance_session();
    }

    /// Record one token's selected experts for a single layer without moving
    /// or re-observing residency.  Used after a grouped prompt chunk so the
    /// decay clock still advances per token.
    pub fn observe_selection_ids(&mut self, layer: u32, ids: &[u32]) {
        // Match `ensure_experts` for decode: one layer selection advances the
        // placement clock, so `last_use` keeps per-layer recency ordering.
        self.clock = self.clock.wrapping_add(1);
        let clock = self.clock;
        for &id in ids {
            if let Some(&idx) = self.lookup.get(&(layer, id)) {
                let st = &mut self.states[idx];
                st.use_count += 1;
                st.last_use = clock;
                st.fast += 1.0;
                st.slow += 1.0;
            }
        }
    }

    /// Start recording selections instead of counting them immediately.
    /// `ensure_experts` still loads residents and updates hit statistics,
    /// but the use counts and miss flags wait until the accepted prefix is
    /// known.  Rejected draft tokens therefore do not affect placement.
    /// Start guessing the experts of drafted tokens and reading them early.
    /// Call it before the first prompt.
    pub fn enable_read_ahead(&mut self) -> Result<(), String> {
        const READERS: usize = 2;
        const BUDGET: usize = 256 << 20;
        const REMEMBERED_TOKENS: usize = 16_384;
        if self.cfg.dry_run || self.ahead.is_some() {
            return Ok(());
        }
        let clone = |f: &Option<File>| -> Result<Option<File>, String> {
            f.as_ref()
                .map(|f| f.try_clone().map_err(|e| format!("clone model file: {e}")))
                .transpose()
        };
        let largest = self
            .specs
            .iter()
            .map(|s| s.up.bytes.max(s.down.bytes))
            .max()
            .unwrap_or(PAGE);
        let mut readers: Vec<ReadFn> = Vec::with_capacity(READERS);
        for _ in 0..READERS {
            let (direct, buffered) = (clone(&self.direct_file)?, clone(&self.buffered_file)?);
            let mut scratch = AlignedScratch::new(align_up(largest + 2 * PAGE, PAGE))?;
            readers.push(Box::new(move |file_offset, bytes| {
                let mut data = vec![0u8; bytes];
                let job = SsdReadJob {
                    file_offset,
                    bytes,
                    dst: data.as_mut_ptr(),
                };
                let mut result = SsdBatchResult::default();
                run_one_ssd_job(
                    direct.as_ref(),
                    buffered.as_ref(),
                    None,
                    &mut scratch,
                    job,
                    &mut result,
                );
                result.error.is_none().then_some(data)
            }));
        }
        self.ahead = Some(ExpertAhead {
            predictor: ExpertPredictor::new(REMEMBERED_TOKENS),
            reader: Arc::new(ReadAhead::new(readers, BUDGET)?),
            verifying: None,
        });
        // The verification reader picks the cache up when it is created.
        self.verify_ssd = None;
        Ok(())
    }

    pub fn reads_ahead(&self) -> bool {
        self.ahead.is_some()
    }

    /// Remember the experts of one prompt token: `(layer, expert ids)`.
    pub fn learn_experts<'a>(
        &mut self,
        prev: Option<u32>,
        token: u32,
        layers: impl Iterator<Item = (u32, &'a [u32])>,
    ) {
        let Some(ahead) = self.ahead.as_mut() else {
            return;
        };
        let mut used = Vec::new();
        for (layer, ids) in layers {
            used.extend(
                ids.iter()
                    .filter_map(|&id| self.lookup.get(&(layer, id)))
                    .map(|&idx| idx as u32),
            );
        }
        ahead.predictor.learn(prev, token, used);
    }

    /// A new round starts: reads guessed for the last one are dropped.
    pub fn begin_read_ahead(&mut self) {
        if let Some(ahead) = &self.ahead {
            ahead.reader.cancel_queued();
        }
    }

    /// Queue the SSD experts that `token` used the last time it was seen.
    pub fn read_ahead(&mut self, prev: u32, token: u32) {
        let Some(ahead) = &self.ahead else {
            return;
        };
        let Some(experts) = ahead.predictor.predict(prev, token) else {
            return;
        };
        for &idx in experts.iter() {
            let (st, spec) = (&self.states[idx as usize], &self.specs[idx as usize]);
            if st.ram.is_none() && st.vram_slot.is_none() {
                ahead.reader.submit(spec.up.file_offset, spec.up.bytes);
                ahead.reader.submit(spec.down.file_offset, spec.down.bytes);
            }
        }
    }

    /// Experts that `token` will probably miss, counted in copies from RAM.
    /// `None` when the token was not seen before.
    pub fn expected_misses(&self, prev: u32, token: u32) -> Option<f64> {
        /// Copies from RAM that take about as long as one SSD read.
        const SSD: f64 = 3.0;
        let experts = self.ahead.as_ref()?.predictor.predict(prev, token)?;
        let missing = experts.iter().map(|&idx| idx as usize).filter(|&idx| {
            self.states[idx].vram_slot.is_none()
        });
        Some(missing.map(|idx| if self.states[idx].ram.is_some() { 1.0 } else { SSD }).sum())
    }

    /// The next verification computes `tokens` after `before`.
    pub fn note_verify_tokens(&mut self, before: u32, tokens: &[u32]) {
        if let Some(ahead) = self.ahead.as_mut() {
            ahead.verifying = Some((before, tokens.to_vec()));
        }
    }

    /// One log line about the reads made early.
    pub fn read_ahead_summary(&self) -> Option<String> {
        let s = self.ahead.as_ref()?.reader.stats();
        Some(format!(
            "[mtp] prefetch: {} expert parts read early, {} used",
            s.read, s.used
        ))
    }

    pub fn begin_deferred_observe(&mut self) {
        self.deferred_observe = Some(Vec::new());
    }

    /// Tag the candidate token index used by subsequent deferred selections.
    pub fn set_deferred_token(&mut self, token: usize) {
        self.deferred_token = token;
    }

    /// Count the recorded layer selections of the accepted candidate tokens
    /// and advance the per-token decay clock once per accepted token.  The
    /// verification loop calls layers outside and tokens inside, so entries
    /// are regrouped by token before applying.  Returns the number of tokens
    /// applied, or an error if an accepted token is missing a layer entry.
    pub fn apply_deferred_observe_tokens(
        &mut self,
        accepted: usize,
        n_moe: usize,
    ) -> Result<usize, String> {
        let Some(buf) = self.deferred_observe.take() else {
            return Ok(0);
        };
        let mut per_token: Vec<Vec<DeferredObservation>> =
            (0..accepted).map(|_| Vec::new()).collect();
        for rec in buf {
            if rec.token < accepted {
                per_token[rec.token].push(rec);
            }
        }
        let verified = self.ahead.as_mut().and_then(|a| a.verifying.take());
        for (token, entries) in per_token.iter().enumerate() {
            if entries.len() != n_moe {
                return Err(format!(
                    "verify observation for accepted token {token} has {} layer entries, expected {n_moe}",
                    entries.len()
                ));
            }
        }
        if let (Some(ahead), Some((before, tokens))) = (self.ahead.as_mut(), verified) {
            let mut prev = before;
            for (&token, entries) in tokens.iter().zip(&per_token) {
                let used = entries.iter().flat_map(|e| &e.selected);
                ahead
                    .predictor
                    .learn(Some(prev), token, used.map(|&idx| idx as u32).collect());
                prev = token;
            }
        }
        let count_decode = self.slot_rebalance_active() && self.answer_phase;
        for entries in per_token {
            self.begin_token();
            for rec in entries {
                self.clock = self.clock.wrapping_add(1);
                let clock = self.clock;
                for (idx, resident) in rec.selected.into_iter().zip(rec.resident) {
                    let st = &mut self.states[idx];
                    if !resident {
                        st.miss_count += 1;
                    }
                    st.use_count += 1;
                    if count_decode {
                        st.decode_count += 1;
                    }
                    st.last_use = clock;
                    st.fast += 1.0;
                    st.slow += 1.0;
                }
            }
            self.end_token();
        }
        Ok(accepted)
    }

    /// Drop any remaining deferred selections (the rejected draft suffix).
    pub fn discard_deferred_observe(&mut self) {
        self.deferred_observe = None;
    }

    /// Identifies the model file and its expert layout, for saved state that
    /// must not be reused with another model.
    pub fn model_fingerprint(&self) -> &str {
        &self.model_fingerprint
    }

    /// The counters that placement and replacement decide from, bit for bit.
    pub fn export_usage(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for v in [self.states.len() as u64, self.token_clock, self.clock] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for (i, st) in self.states.iter().enumerate() {
            for v in [
                st.use_count,
                st.decode_count,
                st.miss_count,
                st.last_use,
                st.fast.to_bits(),
                st.slow.to_bits(),
                self.prior_fast[i].to_bits(),
                self.prior_slow[i].to_bits(),
            ] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Replace the usage counters with ones from [`Self::export_usage`].
    pub fn import_usage(&mut self, bytes: &[u8]) -> Result<(), String> {
        let words: Vec<u64> = bytes
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
            .collect();
        let n = self.states.len();
        if bytes.len() % 8 != 0 || words.len() != 3 + 8 * n || words[0] != n as u64 {
            return Err(format!("expert usage does not fit {n} experts"));
        }
        self.token_clock = words[1];
        self.clock = words[2];
        for (i, w) in words[3..].chunks_exact(8).enumerate() {
            let st = &mut self.states[i];
            st.use_count = w[0];
            st.decode_count = w[1];
            st.miss_count = w[2];
            st.last_use = w[3];
            st.fast = f64::from_bits(w[4]);
            st.slow = f64::from_bits(w[5]);
            self.prior_fast[i] = f64::from_bits(w[6]);
            self.prior_slow[i] = f64::from_bits(w[7]);
        }
        self.ram_victim_both.clear();
        self.ram_victim_only.clear();
        Ok(())
    }

    pub fn usage_snapshot(&self) -> UsageSnapshot {
        UsageSnapshot {
            token_clock: self.token_clock,
            state_clock: self.clock,
            entries: self
                .states
                .iter()
                .map(|st| (st.use_count, st.fast, st.slow))
                .collect(),
        }
    }

    /// Start one model token.  The decay and periodic save happen in
    /// [`Self::end_token`] after the token's selections have been observed.
    pub fn begin_token(&mut self) {
        self.token_clock = self.token_clock.saturating_add(1);
    }

    /// Finish one model token: halves the fast counter every 64 tokens and the
    /// slow counter every 600 tokens, and saves periodically when a counts
    /// file is configured.
    pub fn end_token(&mut self) {
        if self.token_clock % 64 == 0 {
            for st in &mut self.states {
                st.fast *= 0.5;
            }
            self.ram_victim_both.clear();
            self.ram_victim_only.clear();
        }
        if self.token_clock % 600 == 0 {
            for st in &mut self.states {
                st.slow *= 0.5;
            }
            self.ram_victim_both.clear();
            self.ram_victim_only.clear();
        }
        if self.token_clock % 1024 == 0 {
            if let Err(e) = self.save_counts() {
                eprintln!("[counts] periodic save failed: {e}");
            }
        }
    }

    fn set_lru_ranks(&mut self, order: &[usize]) {
        let n = order.len();
        for (rank, &idx) in order.iter().enumerate() {
            // `order` is best-to-worst, so the best expert must get the
            // largest last-use clock and the worst the smallest.
            self.states[idx].last_use = (n - rank) as u64;
        }
        self.clock = n as u64 + 1;
    }

    fn capture_prior_counts(&mut self) {
        self.prior_fast = self.states.iter().map(|st| st.fast).collect();
        self.prior_slow = self.states.iter().map(|st| st.slow).collect();
    }

    fn load_counts_from_json(&mut self, value: &serde_json::Value, saved: bool) -> Result<usize, String> {
        if let Some(fp) = value.get("fingerprint").and_then(|v| v.as_str()) {
            if fp != self.model_fingerprint {
                return Err(format!(
                    "expert counts fingerprint {fp} does not match model {}",
                    self.model_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "<none>".into())
                ));
            }
        } else if saved {
            return Err("saved expert counts have no model fingerprint".into());
        }
        let has_fingerprint = value.get("fingerprint").and_then(|v| v.as_str()).is_some();
        if !has_fingerprint
            && let Some(model) = value.get("model").and_then(|v| v.as_str())
            && let Some(path) = self.model_path.as_ref()
        {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            if model != name {
                return Err(format!(
                    "expert counts were made for model {model}, not {name}"
                ));
            }
        }
        let layer_ids = value
            .get("layer_ids")
            .and_then(|v| v.as_array())
            .ok_or("expert counts missing layer_ids")?;
        let ours: Vec<u64> = self.layers.iter().map(|l| l.layer as u64).collect();
        let theirs: Vec<u64> = layer_ids
            .iter()
            .map(|v| v.as_u64().ok_or("expert counts layer_ids must be integers"))
            .collect::<Result<_, _>>()?;
        if ours != theirs {
            return Err(format!(
                "expert counts layer list {:?} does not match model {:?}",
                theirs, ours
            ));
        }
        if let Some(bytes) = value.get("expert_bytes").and_then(|v| v.as_array()) {
            for (pos, got) in bytes.iter().enumerate() {
                let Some(got) = got.as_u64() else {
                    return Err("expert_bytes must be integers".into());
                };
                if pos >= self.layers.len() {
                    return Err("expert_bytes has too many layers".into());
                }
                let layer = self.layers[pos].layer;
                let want = self
                    .specs
                    .iter()
                    .find(|s| s.layer == layer)
                    .map(|s| s.total_bytes() as u64)
                    .unwrap_or(0);
                if got != want {
                    return Err(format!(
                        "expert counts layer {layer} expert_bytes {got} does not match model {want}"
                    ));
                }
            }
        }
        let (fast_rows, slow_rows): (Vec<Vec<f64>>, Vec<Vec<f64>>) = if let (Some(fast), Some(slow)) =
            (value.get("fast"), value.get("slow"))
        {
            let parse = |v: &serde_json::Value| -> Result<Vec<Vec<f64>>, String> {
                v.as_array()
                    .ok_or("fast/slow counts must be arrays")?
                    .iter()
                    .map(|row| {
                        row.as_array()
                            .ok_or("fast/slow rows must be arrays")?
                            .iter()
                            .map(|x| x.as_f64().ok_or_else(|| "fast/slow values must be numbers".into()))
                            .collect()
                    })
                    .collect()
            };
            (parse(fast)?, parse(slow)?)
        } else if let Some(counts) = value.get("counts") {
            let rows: Vec<Vec<f64>> = counts
                .as_array()
                .ok_or("counts must be an array")?
                .iter()
                .map(|row| {
                    row.as_array()
                        .ok_or("counts rows must be arrays")?
                        .iter()
                        .map(|x| {
                            x.as_f64()
                                .filter(|v| v.is_finite() && *v >= 0.0)
                                .ok_or_else(|| "counts values must be non-negative numbers".into())
                        })
                        .collect()
                })
                .collect::<Result<_, String>>()?;
            (rows.clone(), rows)
        } else {
            return Err("expert counts need fast/slow arrays or counts".into());
        };
        if fast_rows.len() != self.layers.len() || slow_rows.len() != self.layers.len() {
            return Err(format!(
                "expert counts have {} layers, model has {}",
                fast_rows.len(),
                self.layers.len()
            ));
        }
        let mut nonzero = 0usize;
        for pos in 0..self.layers.len() {
            let layer = self.layers[pos].layer;
            let expected = self.layer_expert_count(pos);
            let frow = &fast_rows[pos];
            let srow = &slow_rows[pos];
            if frow.len() != expected || srow.len() != expected {
                return Err(format!(
                    "expert counts layer {layer} has {}/{} experts, model has {expected}",
                    frow.len(),
                    srow.len()
                ));
            }
            for expert in 0..expected {
                let Some(&idx) = self.lookup.get(&(layer, expert as u32)) else {
                    continue;
                };
                let f = frow[expert];
                let s = srow[expert];
                if !f.is_finite() || !s.is_finite() || f < 0.0 || s < 0.0 {
                    return Err(format!(
                        "expert counts layer {layer} expert {expert} must be finite and non-negative"
                    ));
                }
                self.states[idx].fast = f;
                self.states[idx].slow = s;
                if f > 0.0 || s > 0.0 {
                    nonzero += 1;
                }
            }
        }
        Ok(nonzero)
    }

    fn load_counts(&mut self) -> Result<usize, String> {
        let Some(cc) = self.cfg.counts.clone() else {
            return Ok(0);
        };
        self.loaded_from_saved = false;
        let mut candidates: Vec<(PathBuf, bool)> = Vec::new();
        if cc.path.exists() {
            candidates.push((cc.path.clone(), true));
        }
        if let Some(p) = cc.default_path.as_ref().filter(|p| p.exists())
            && !candidates.iter().any(|(q, _)| q == p)
        {
            candidates.push((p.clone(), false));
        }
        if candidates.is_empty() {
            return Ok(0);
        }
        for (path, is_saved) in candidates {
            self.reset_conversation_counts();
            self.clear_prior_counts();
            let loaded = (|| -> Result<usize, String> {
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("read expert counts {}: {e}", path.display()))?;
                let value: serde_json::Value = serde_json::from_str(&text)
                    .map_err(|e| format!("parse expert counts {}: {e}", path.display()))?;
                let saved_schema = value.get("fingerprint").is_some();
                self.load_counts_from_json(&value, is_saved && saved_schema)
            })();
            match loaded {
                Ok(n) => {
                    self.loaded_from_saved = is_saved;
                    return Ok(n);
                }
                Err(e) => eprintln!("[counts] ignoring {}: {e}", path.display()),
            }
        }
        self.reset_conversation_counts();
        self.clear_prior_counts();
        eprintln!("[counts] no usable counts file; starting with no prior placement");
        Ok(0)
    }

    fn clear_prior_counts(&mut self) {
        self.prior_fast.fill(0.0);
        self.prior_slow.fill(0.0);
    }

    /// Per-layer VRAM selection for the current counts.  This must be taken
    /// before the online counts are reset after a warm start.
    fn vram_plan(&self) -> Vec<Vec<u32>> {
        let mut plan = Vec::with_capacity(self.layers.len());
        for pos in 0..self.layers.len() {
            let layer = self.layers[pos].layer;
            let cap = self.layers[pos].slot_capacity;
            let ids = self
                .layer_expert_order(layer)
                .into_iter()
                .take(cap)
                .map(|i| self.specs[i].expert)
                .collect();
            plan.push(ids);
        }
        plan
    }

    /// Fill VRAM and RAM from the loaded/default counts and start a fresh
    /// conversation observation window.  The counts that selected this
    /// startup placement are kept as LRU order but not as current usage.
    pub fn warm_start(&mut self, stream: Option<&GpuStream>) -> Result<usize, String> {
        let Some(cc) = self.cfg.counts.clone() else {
            return Ok(0);
        };
        let nonzero = self.load_counts()?;
        if nonzero == 0 {
            self.reset_conversation_counts();
            return Ok(0);
        }
        let vram_plan = self.vram_plan();
        let order = self.expert_order();
        if self.loaded_from_saved {
            self.capture_prior_counts();
        } else {
            self.clear_prior_counts();
        }
        self.reset_conversation_counts();
        if !cc.warm_start || self.cfg.dry_run {
            return Ok(nonzero);
        }
        for (pos, ids) in vram_plan.iter().enumerate() {
            let layer = self.layers[pos].layer;
            if !ids.is_empty() {
                self.ensure_experts_impl(layer, ids, stream, false, false, true)?;
            }
        }
        self.fill_ram_from_order(&order, stream)?;
        self.set_lru_ranks(&order);
        Ok(nonzero)
    }

    /// Fill RAM in the given best-to-worst order, first with the experts that
    /// are not in VRAM: those are the ones a later miss needs.  Room that is
    /// left gets copies of the VRAM experts, taken from VRAM and worst first, so
    /// that evicting those costs no copy.  Returns the number of experts read from the SSD.
    fn fill_ram_from_order(
        &mut self,
        order: &[usize],
        stream: Option<&GpuStream>,
    ) -> Result<usize, String> {
        let mut protected: HashSet<usize> = HashSet::new();
        let mut loads: Vec<(usize, RamRange)> = Vec::new();
        let mut loaded = 0usize;
        for &idx in order {
            let need = self.specs[idx].ram_bytes();
            if need == 0 || self.states[idx].vram_slot.is_some() {
                continue;
            }
            protected.insert(idx);
            if self.states[idx].ram.is_some() {
                continue;
            }
            let Some(range) = self.allocate_ram(need, &protected, stream)? else {
                break;
            };
            loads.push((idx, range));
            if loads.len() == BULK_EXPERTS {
                loaded += loads.len();
                self.read_experts_into_ram(std::mem::take(&mut loads))?;
            }
        }
        loaded += loads.len();
        self.read_experts_into_ram(loads)?;

        for &idx in order.iter().rev() {
            let Some(slot) = self.states[idx].vram_slot else {
                continue;
            };
            let need = self.specs[idx].ram_bytes();
            if need == 0 || self.states[idx].ram.is_some() {
                continue;
            }
            let Some(range) = self.ram.try_allocate(need)? else {
                break;
            };
            if self.cfg.dry_run {
                self.stats.d2h_bytes += self.specs[idx].total_bytes() as u64;
            } else {
                let layer_pos = self.layer_pos[&self.specs[idx].layer];
                self.enqueue_d2h_expert(idx, layer_pos, slot as usize, range, stream)?;
            }
            self.states[idx].ram = Some(range);
        }
        if let Some(stream) = stream {
            stream.sync()?;
        }
        self.ram_victim_only.clear();
        Ok(loaded)
    }

    /// Read experts from the SSD into their freshly allocated RAM ranges,
    /// several at a time, and mark them resident.  When a read fails all the
    /// ranges are given back.
    fn read_experts_into_ram(&mut self, loads: Vec<(usize, RamRange)>) -> Result<(), String> {
        if loads.is_empty() {
            return Ok(());
        }
        let mut jobs = Vec::with_capacity(loads.len() * 2);
        for &(idx, range) in &loads {
            let spec = &self.specs[idx];
            if self.cfg.dry_run {
                self.stats.ssd_reads += 2;
                self.stats.ssd_bytes += spec.total_bytes() as u64;
                continue;
            }
            let dst = self
                .ram
                .range_ptr_mut(range)
                .ok_or("warehouse RAM range is not available")?;
            for (part, at) in [(&spec.up, 0), (&spec.down, spec.ram_down_offset())] {
                jobs.push(SsdReadJob {
                    file_offset: part.file_offset,
                    bytes: part.bytes,
                    // SAFETY: both parts lie inside the expert's own range.
                    dst: unsafe { dst.add(at) },
                });
            }
        }
        let start = Instant::now();
        let read = read_ssd_jobs(
            self.direct_file.as_ref(),
            self.buffered_file.as_ref(),
            &jobs,
        );
        self.stats.ssd_read_s += start.elapsed().as_secs_f64();
        match read {
            Ok(done) => {
                self.stats.ssd_reads += done.reads;
                self.stats.ssd_bytes += done.bytes;
                self.stats.buffered_reads += done.buffered_reads;
                self.stats.direct_io_fallback |= done.direct_fallback;
            }
            Err(e) => {
                for (_, range) in loads {
                    self.ram.free(range);
                }
                return Err(e);
            }
        }
        for (idx, range) in loads {
            self.states[idx].ram = Some(range);
        }
        self.ram_victim_only.clear();
        Ok(())
    }

    /// Replan all VRAM placements after a prompt from the counts observed so
    /// far, then fill free RAM in descending score/byte order.  This is the
    /// one-shot prompt-boundary reordering, not an online move.
    pub fn replan_after_prompt(&mut self, stream: Option<&GpuStream>) -> Result<usize, String> {
        if self.cfg.freeze_placement {
            return Ok(0);
        }
        if let Some(s) = stream {
            s.sync()?;
        }
        let vram_plan = self.vram_plan();
        let order = self.expert_order();
        for (pos, ids) in vram_plan.iter().enumerate() {
            let layer = self.layers[pos].layer;
            if !ids.is_empty() {
                self.ensure_experts_impl(layer, ids, stream, false, false, true)?;
            }
        }
        let loaded = self.fill_ram_from_order(&order, stream)?;
        self.set_lru_ranks(&order);
        Ok(loaded)
    }

    fn counts_json(&self) -> serde_json::Value {
        let layer_ids: Vec<u64> = self.layers.iter().map(|l| l.layer as u64).collect();
        let expert_bytes: Vec<u64> = self
            .layers
            .iter()
            .map(|l| {
                self.specs
                    .iter()
                    .find(|s| s.layer == l.layer)
                    .map(|s| s.total_bytes() as u64)
                    .unwrap_or(0)
            })
            .collect();
        let mut fast_rows = Vec::with_capacity(self.layers.len());
        let mut slow_rows = Vec::with_capacity(self.layers.len());
        let fast_decay = 2f64.powf(-(self.token_clock as f64) / 64.0);
        let slow_decay = 2f64.powf(-(self.token_clock as f64) / 600.0);
        for (pos, l) in self.layers.iter().enumerate() {
            let n = self.layer_expert_count(pos);
            let mut f = Vec::with_capacity(n);
            let mut s = Vec::with_capacity(n);
            for expert in 0..n {
                let idx = self
                    .lookup
                    .get(&(l.layer, expert as u32))
                    .copied();
                if let Some(idx) = idx {
                    f.push(self.states[idx].fast + self.prior_fast[idx] * fast_decay);
                    s.push(self.states[idx].slow + self.prior_slow[idx] * slow_decay);
                } else {
                    f.push(0.0);
                    s.push(0.0);
                }
            }
            fast_rows.push(f);
            slow_rows.push(s);
        }
        serde_json::json!({
            "schema": "swik_expert_counts_v1",
            "model": self.model_path.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().to_string()),
            "fingerprint": self.model_fingerprint,
            "layer_ids": layer_ids,
            "expert_bytes": expert_bytes,
            "tokens_observed": self.token_clock,
            "fast": fast_rows,
            "slow": slow_rows,
        })
    }

    /// Save current decayed counts to the configured counts file.  No-op when
    /// no counts file was configured.
    pub fn save_counts(&self) -> Result<(), String> {
        let Some(cc) = self.cfg.counts.as_ref() else {
            return Ok(());
        };
        if let Some(parent) = cc.path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create counts directory {}: {e}", parent.display()))?;
        }
        let text = serde_json::to_string(&self.counts_json())
            .map_err(|e| format!("serialize expert counts: {e}"))?;
        let mut tmp = cc.path.clone().into_os_string();
        tmp.push(format!(".tmp.{}", std::process::id()));
        let tmp = PathBuf::from(tmp);
        if let Err(e) = std::fs::write(&tmp, text) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "write expert counts temp {}: {e}",
                tmp.display()
            ));
        }
        if let Err(e) = std::fs::rename(&tmp, &cc.path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "replace expert counts {}: {e}",
                cc.path.display()
            ));
        }
        Ok(())
    }

    pub fn layer_geometry(&self, layer: u32) -> Result<LayerGeometry, String> {
        let pos = self
            .layer_pos
            .get(&layer)
            .copied()
            .ok_or_else(|| format!("layer {layer} is not in the warehouse"))?;
        Ok(self.layers[pos].geometry)
    }

    pub fn layer_table_dev(&self, layer: u32) -> Result<&DeviceBuf<u64>, String> {
        let pos = self
            .layer_pos
            .get(&layer)
            .copied()
            .ok_or_else(|| format!("layer {layer} is not in the warehouse"))?;
        self.layers[pos]
            .table_dev
            .as_ref()
            .ok_or_else(|| format!("layer {layer} has no device address table (dry run?)"))
    }

    /// Host mirror of one layer's expert address table.  `ensure_experts`
    /// updates this alongside the device table, so batch kernels can
    /// read the current slot base for a selected expert.
    pub fn layer_table_host(&self, layer: u32) -> Option<&[u64]> {
        let pos = *self.layer_pos.get(&layer)?;
        Some(&self.layers[pos].table_host)
    }

    pub fn layer_slot_capacity(&self, layer: u32) -> Option<usize> {
        self.layer_pos
            .get(&layer)
            .map(|&p| self.layers[p].slot_capacity)
    }

    pub fn slot_plan(&self) -> Vec<(usize, usize, usize)> {
        self.layers
            .iter()
            .map(|l| {
                (
                    l.layer as usize,
                    l.slot_capacity,
                    l.slot_capacity * l.geometry.slot_stride,
                )
            })
            .collect()
    }

    pub fn slot_bytes_total(&self) -> usize {
        self.slot_plan().iter().map(|(_, _, b)| *b).sum()
    }

    pub fn expert_count(&self) -> usize {
        self.specs.len()
    }

    /// Sum of the up and down bytes of every expert in file/RAM form.
    pub fn total_expert_bytes(&self) -> u64 {
        self.specs
            .iter()
            .map(|s| s.total_bytes() as u64)
            .sum()
    }

    /// Expert bytes that neither the VRAM slot pools nor the RAM budget can
    /// hold.  These stay reachable through the model file and are read on
    /// demand.
    pub fn ssd_spill_bytes(&self) -> u64 {
        self.total_expert_bytes().saturating_sub(
            (self.slot_bytes_total() as u64).saturating_add(self.cfg.ram_limit_bytes),
        )
    }

    /// Read every expert into RAM.  This is used when the RAM budget can hold
    /// the whole model: after this call VRAM misses are restored from RAM and
    /// cause neither SSD reads nor VRAM-to-RAM copies.  Returns the number of
    /// experts newly loaded.  The caller must ensure the RAM limit covers the
    /// missing expert bytes; otherwise the allocation loop would thrash.
    pub fn preload_all_to_ram(&mut self, stream: Option<&GpuStream>) -> Result<usize, String> {
        let missing: u64 = self
            .states
            .iter()
            .enumerate()
            .filter(|(i, st)| st.ram.is_none() && self.specs[*i].ram_bytes() > 0)
            .map(|(i, _)| self.specs[i].ram_bytes() as u64)
            .sum();
        if missing > self.ram.limit {
            return Err(format!(
                "preload needs {:.3} GiB but the RAM limit is {:.3} GiB",
                missing as f64 / GIB as f64,
                self.ram.limit as f64 / GIB as f64
            ));
        }
        if !self.cfg.dry_run {
            // Touching every page would otherwise let the OS decide which
            // process to kill.
            // Keep a 1 GiB reserve for the OS and other programs.
            let available = Self::mem_available_bytes().unwrap_or(0);
            let reserve = GIB;
            if missing.saturating_add(reserve) > available {
                return Err(format!(
                    "preload needs {:.3} GiB plus {:.3} GiB reserve, but only {:.3} GiB is available",
                    missing as f64 / GIB as f64,
                    reserve as f64 / GIB as f64,
                    available as f64 / GIB as f64
                ));
            }
        }
        let mut loaded = 0usize;
        for idx in 0..self.specs.len() {
            if self.states[idx].ram.is_some() || self.specs[idx].ram_bytes() == 0 {
                continue;
            }
            let need = self.specs[idx].ram_bytes();
            let protected = HashSet::new();
            let Some(range) = self.allocate_ram(need, &protected, stream)? else {
                break;
            };
            if self.cfg.dry_run {
                // One count per matrix, matching the live read path.
                self.stats.ssd_reads += 2;
                self.stats.ssd_bytes += self.specs[idx].total_bytes() as u64;
            } else {
                self.read_expert_into_ram(idx, range, stream)?;
            }
            self.states[idx].ram = Some(range);
            loaded += 1;
        }
        if self.cfg.cpu_copies {
            self.try_allocate_cpu_copies(usize::MAX)?;
        }
        Ok(loaded)
    }

    pub fn status(&self) -> WarehouseStatus {
        let mut layers: Vec<LayerStatus> = self
            .layers
            .iter()
            .map(|l| LayerStatus {
                layer: l.layer,
                slot_capacity: l.slot_capacity,
                ..LayerStatus::default()
            })
            .collect();
        let mut by_layer: HashMap<u32, usize> = HashMap::new();
        for (i, l) in self.layers.iter().enumerate() {
            by_layer.insert(l.layer, i);
        }
        for (i, state) in self.states.iter().enumerate() {
            let spec = &self.specs[i];
            let Some(&pos) = by_layer.get(&spec.layer) else {
                continue;
            };
            let ls = &mut layers[pos];
            ls.total += 1;
            let in_vram = state.vram_slot.is_some();
            let in_ram = state.ram.is_some();
            if in_vram {
                ls.vram += 1;
            }
            if in_ram {
                ls.ram += 1;
            }
            if in_vram && in_ram {
                ls.ram_also_vram += 1;
            } else if in_ram {
                ls.ram_only += 1;
            }
            if !in_vram && !in_ram {
                ls.ssd_only += 1;
            }
            if state.cpu_copy.is_some() {
                ls.cpu_copies += 1;
            }
        }
        let mut stats = self.stats.clone();
        stats.pinned_fallback = self.cfg.pinned_ram && !self.ram.pinned_active && !self.cfg.dry_run;
        WarehouseStatus {
            dry_run: self.cfg.dry_run,
            ram_limit_bytes: self.ram.limit,
            ram_capacity_bytes: self.ram.capacity_bytes(),
            ram_live_bytes: self.ram.live_bytes(),
            ram_peak_bytes: self.ram.peak,
            pinned_active: self.ram.pinned_active,
            pinned_requested: self.cfg.pinned_ram,
            direct_io_active: self.direct_io_active,
            layers,
            stats,
        }
    }

    pub fn format_status(&self) -> String {
        let st = self.status();
        let gib = |b: u64| b as f64 / GIB as f64;
        let mut out = format!(
            "warehouse ({}): RAM limit {:.3} GiB, allocated {:.3} GiB, live {:.3} GiB, peak {:.3} GiB; pinned requested={} active={}; direct_io={}\n",
            if st.dry_run { "plan" } else { "live" },
            gib(st.ram_limit_bytes),
            gib(st.ram_capacity_bytes),
            gib(st.ram_live_bytes),
            gib(st.ram_peak_bytes),
            st.pinned_requested,
            st.pinned_active,
            st.direct_io_active
        );
        out.push_str("layer  vram  ram  ram+vram  ram_only  ssd_only  cpu_copy  slots\n");
        for l in &st.layers {
            out.push_str(&format!(
                "{:>5} {:>5} {:>4} {:>8} {:>9} {:>9} {:>9} {:>6}\n",
                l.layer, l.vram, l.ram, l.ram_also_vram, l.ram_only, l.ssd_only, l.cpu_copies, l.slot_capacity
            ));
        }
        out
    }

    pub fn stats(&self) -> &WarehouseStats {
        &self.stats
    }

    /// One-line statistics summary for diagnostics and the warehouse status
    /// command.  Byte counts use binary MiB/GiB.
    pub fn format_stats(&self) -> String {
        let s = &self.stats;
        let gib = |b: u64| b as f64 / GIB as f64;
        format!(
            "warehouse stats: ensure_calls={} vram_loads={} vram_hits={} ssd_reads={} ssd={:.3} GiB buffered_reads={} direct_fallback={} h2d={:.3} GiB d2h={:.3} GiB ram_evictions={} cpu_copy_evictions={} cpu_copies={} cpu_copies_filled={} pinned_fallback={} staging_pageable={} trimmed_chunks={} pressure_runs={}",
            s.ensure_calls,
            s.vram_loads,
            s.vram_hits,
            s.ssd_reads,
            gib(s.ssd_bytes),
            s.buffered_reads,
            s.direct_io_fallback,
            gib(s.h2d_bytes),
            gib(s.d2h_bytes),
            s.ram_evictions,
            s.cpu_copy_evictions,
            s.cpu_copies_allocated,
            s.cpu_copies_filled,
            s.pinned_fallback,
            s.staging_pageable,
            s.trimmed_chunks,
            s.pressure_runs
        )
    }

    pub fn is_vram_resident(&self, layer: u32, expert: u32) -> Option<bool> {
        self.lookup
            .get(&(layer, expert))
            .map(|&i| self.states[i].vram_slot.is_some())
    }

    /// Bytes of one expert's up and down matrices, for the env-gated
    /// route-prediction instrumentation.
    pub fn expert_total_bytes(&self, layer: u32, expert: u32) -> Option<usize> {
        self.lookup
            .get(&(layer, expert))
            .map(|&i| self.specs[i].total_bytes())
    }

    /// Env-gated Stage 2b-0 P2 lookup through the existing route memory.
    pub fn route_predict_choices(
        &self,
        prev: u32,
        token: u32,
        wide: bool,
    ) -> Option<Vec<(u32, u32)>> {
        let ahead = self.ahead.as_ref()?;
        let picks = if wide {
            ahead.predictor.predict_wide(prev, token)
        } else {
            ahead.predictor.predict(prev, token)
        }?;
        Some(
            picks
                .iter()
                .filter_map(|&idx| {
                    self.specs
                        .get(idx as usize)
                        .map(|spec| (spec.layer, spec.expert))
                })
                .collect(),
        )
    }

    /// GPU address of an expert that has a VRAM slot.
    /// Read the experts that are neither in VRAM nor in RAM, in place of RAM
    /// copies of VRAM experts.  False when those do not make enough room.
    fn restore_missing_experts(&mut self) -> Result<bool, String> {
        let (mut missing, mut spare) = (Vec::new(), 0usize);
        for (idx, st) in self.states.iter().enumerate() {
            match (st.vram_slot.is_some(), st.ram.is_some()) {
                (false, false) => missing.push(idx),
                (true, true) => spare += 1,
                _ => {}
            }
        }
        if missing.is_empty() {
            return Ok(true);
        }
        let room = self.ram.limit.saturating_sub(self.ram.live_bytes());
        let need: u64 = missing.iter().map(|&i| self.specs[i].ram_bytes() as u64).sum();
        let spare_bytes = spare as u64 * self.specs[missing[0]].ram_bytes() as u64;
        if need > room + spare_bytes {
            return Ok(false);
        }
        self.hot_copies.clear();
        let mut loads = Vec::with_capacity(missing.len());
        let mut all = true;
        for idx in missing {
            match self.ram_from_copy(self.specs[idx].ram_bytes())? {
                Some(range) => loads.push((idx, range)),
                None => all = false,
            }
        }
        self.read_experts_into_ram(loads)?;
        Ok(all)
    }

    /// RAM for `need` bytes, if necessary that of an expert that is in VRAM as
    /// well.  Experts of different layers differ in size, so the copy given up
    /// is one that is large enough: smaller ones may leave only small gaps.
    /// Copies of the most used experts go first; those stay in VRAM longest.
    fn ram_from_copy(&mut self, need: usize) -> Result<Option<RamRange>, String> {
        if let Some(range) = self.ram.try_allocate(need)? {
            return Ok(Some(range));
        }
        // A single copy of this expert's size may not exist when RAM is tight
        // (for example the larger sparse-layer experts beside smaller GDP
        // ones).  Evict one suitable copy first, otherwise evict more copies
        // until the range fits; these experts stay in VRAM either way.
        for _ in 0..self.states.len().max(1) {
            if self.hot_copies.is_empty() {
                let mut all: Vec<(f64, usize)> = (0..self.states.len())
                    .filter(|&i| self.states[i].vram_slot.is_some() && self.states[i].ram.is_some())
                    .map(|i| (self.policy_key(i), i))
                    .collect();
                all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
                self.hot_copies = all.into_iter().map(|(_, i)| i).collect();
                if self.hot_copies.is_empty() {
                    break;
                }
            }
            let fits = |same: bool| {
                self.hot_copies.iter().rposition(|&i| {
                    let (st, bytes) = (&self.states[i], self.specs[i].ram_bytes());
                    st.vram_slot.is_some()
                        && st.ram.is_some()
                        && if same { bytes == need } else { bytes > need }
                })
            };
            let at = fits(true).or_else(|| fits(false)).or_else(|| {
                self.hot_copies
                    .iter()
                    .rposition(|&i| self.states[i].vram_slot.is_some() && self.states[i].ram.is_some())
            });
            let Some(at) = at else {
                self.hot_copies.clear();
                continue;
            };
            let copy = self.hot_copies.remove(at);
            self.evict_ram_entry(copy, false);
            if let Some(range) = self.ram.try_allocate(need)? {
                return Ok(Some(range));
            }
            self.stats.trimmed_chunks += self.ram.trim_empty_chunks() as u64;
        }
        self.stats.trimmed_chunks += self.ram.trim_empty_chunks() as u64;
        self.ram.try_allocate(need)
    }

    /// Rewrite the table of [`Self::expert_homes`].  False when a kernel could
    /// not reach every expert.  No kernel may be reading the table.
    pub fn refresh_gpu_table(&mut self, restore_missing: bool) -> Result<bool, String> {
        if self.cfg.dry_run {
            return Ok(false);
        }
        if restore_missing && !self.restore_missing_experts()? {
            return Ok(false);
        }
        if self.gpu_table.is_none() {
            self.gpu_table_row = self.layers.iter().map(|l| l.table_host.len()).max().unwrap_or(0);
            let at = |s: &ExpertSpec| self.layer_pos[&s.layer] * self.gpu_table_row + s.expert as usize;
            self.gpu_table_at = self.specs.iter().map(|s| at(s) as u32).collect();
            self.gpu_table =
                Some(HostPinnedBuf::alloc(self.layers.len() * self.gpu_table_row * 8, true)?);
        }
        let table = self.gpu_table.as_mut().ok_or("no expert table")?;
        if table.device_ptr().is_err() {
            return Ok(false);
        }
        // SAFETY: pinned memory is page aligned and holds these entries.
        let entries = unsafe {
            std::slice::from_raw_parts_mut(
                table.as_mut_ptr() as *mut u64,
                self.layers.len() * self.gpu_table_row,
            )
        };
        for (&at, st) in self.gpu_table_at.iter().zip(&self.states) {
            let at = at as usize;
            let addr = match (st.vram_slot, st.ram) {
                (Some(slot), _) => self.layers[at / self.gpu_table_row].slot_addr(slot as usize),
                (None, Some(range)) => match self.ram.range_device(range) {
                    Some(addr) => addr | 1,
                    None => return Ok(false),
                },
                (None, None) => return Ok(false),
            };
            entries[at] = addr;
        }
        if no_miss_copy_diag() {
            // Diagnostic only: every expert outside VRAM points at a VRAM slot
            // of the same layer, so the GPU pass copies nothing.  Answers differ.
            for row in entries.chunks_mut(self.gpu_table_row) {
                if let Some(&vram) = row.iter().find(|&&a| a != 0 && a & 1 == 0) {
                    for a in row.iter_mut().filter(|a| **a & 1 == 1) {
                        *a = vram;
                    }
                }
            }
        }
        Ok(true)
    }

    /// Where kernels find the experts of `layer`, as of the last
    /// [`Self::refresh_gpu_table`].
    pub fn expert_homes(&self, layer: u32) -> Result<gpu::ExpertHomes, String> {
        let pos = *self.layer_pos.get(&layer).ok_or_else(|| format!("layer {layer} is not in the warehouse"))?;
        let table = self.gpu_table.as_ref().ok_or("no expert table")?.device_ptr()? as *const u64;
        let g = self.layers[pos].geometry;
        Ok(gpu::ExpertHomes {
            table: unsafe { table.add(pos * self.gpu_table_row) },
            up_bytes: g.up_bytes,
            down_bytes: g.down_bytes,
            down_offset: g.down_offset,
            host_down_offset: align_up(g.up_bytes, ALIGN),
        })
    }

    pub fn vram_addr(&self, layer: u32, expert: u32) -> Option<u64> {
        let slot = self.states[*self.lookup.get(&(layer, expert))?].vram_slot?;
        Some(self.layers[*self.layer_pos.get(&layer)?].slot_addr(slot as usize))
    }

    pub fn is_ram_or_vram_resident(&self, layer: u32, expert: u32) -> Option<bool> {
        self.lookup
            .get(&(layer, expert))
            .map(|&i| self.states[i].vram_slot.is_some() || self.states[i].ram.is_some())
    }

    /// Replace every selected expert that is not currently in VRAM with a
    /// distinct resident expert of the same layer.  This is the Task 17
    /// 100%-hit upper-bound diagnostic: it deliberately skips eviction, RAM
    /// reads, SSD reads and VRAM copies.  The returned count is the number of
    /// replaced slots.  Answers intentionally differ from the real run.
    pub fn replace_misses_with_resident(
        &mut self,
        layer: u32,
        ids: &mut [u32],
    ) -> Result<usize, String> {
        let pos = self
            .layer_pos
            .get(&layer)
            .copied()
            .ok_or_else(|| format!("layer {layer} is not in the warehouse"))?;
        let mut seen = HashSet::with_capacity(ids.len());
        for &id in ids.iter() {
            let idx = *self
                .lookup
                .get(&(layer, id))
                .ok_or_else(|| format!("layer {layer} has no expert {id}"))?;
            if !seen.insert(idx) {
                return Err(format!("layer {layer}: repeated expert {id} in selection"));
            }
        }
        // Reserve all originally resident selections so a replacement cannot
        // take an id that another slot in this same selection still needs.
        let mut reserved: HashSet<u32> = HashSet::with_capacity(ids.len());
        for &id in ids.iter() {
            let idx = self.lookup[&(layer, id)];
            if self.states[idx].vram_slot.is_some() {
                reserved.insert(id);
            }
        }
        let mut resident_ids: Vec<u32> = self.layers[pos]
            .owner
            .iter()
            .filter_map(|o| *o)
            .filter(|&idx| self.states[idx].vram_slot.is_some())
            .map(|idx| self.specs[idx].expert)
            .collect();
        resident_ids.sort_unstable();
        resident_ids.dedup();
        let selection_len = ids.len();
        let resident_len = resident_ids.len();
        let mut misses = 0usize;
        for id in ids.iter_mut() {
            let idx = self.lookup[&(layer, *id)];
            if self.states[idx].vram_slot.is_some() {
                continue;
            }
            let replacement = resident_ids
                .iter()
                .copied()
                .find(|candidate| !reserved.contains(candidate))
                .ok_or_else(|| {
                    format!(
                        "layer {layer}: force-resident upper bound needs {} distinct resident experts, only {} are in VRAM",
                        selection_len,
                        resident_len
                    )
                })?;
            reserved.insert(replacement);
            *id = replacement;
            misses += 1;
        }
        Ok(misses)
    }

    /// Discard accumulated warehouse counters.  `eval-tokens --warmup` uses
    /// this so measured hit statistics describe the measured pass only.
    pub fn reset_stats(&mut self) {
        self.stats = WarehouseStats::default();
    }

    pub fn is_ram_resident(&self, layer: u32, expert: u32) -> Option<bool> {
        self.lookup
            .get(&(layer, expert))
            .map(|&i| self.states[i].ram.is_some())
    }

    pub fn has_cpu_copy(&self, layer: u32, expert: u32) -> Option<bool> {
        self.lookup
            .get(&(layer, expert))
            .map(|&i| self.states[i].cpu_copy.is_some())
    }

    /// Whether an allocated CPU copy already holds the unpacked down matrix.
    /// Returns `None` when no copy is allocated.
    pub fn cpu_copy_ready(&self, layer: u32, expert: u32) -> Option<bool> {
        self.lookup.get(&(layer, expert)).and_then(|&i| {
            let st = &self.states[i];
            st.cpu_copy.is_some().then_some(st.cpu_copy_ready)
        })
    }

    /// Up and down matrix bytes of an expert from its RAM allocation.
    /// Both slices are `None` until the expert has a RAM copy (or in dry-run
    /// mode, which has no memory).
    pub fn ram_expert_bytes(&self, layer: u32, expert: u32) -> Option<(&[u8], &[u8])> {
        let idx = *self.lookup.get(&(layer, expert))?;
        let spec = &self.specs[idx];
        let range = self.states[idx].ram?;
        let base = self.ram.range_ptr(range)?;
        let up = unsafe { std::slice::from_raw_parts(base, spec.up.bytes) };
        let down = unsafe {
            std::slice::from_raw_parts(base.add(spec.ram_down_offset()), spec.down.bytes)
        };
        Some((up, down))
    }

    /// Contents of an expert's unpacked down copy, if one is allocated.
    pub fn cpu_copy_data(&self, layer: u32, expert: u32) -> Option<&[u8]> {
        let idx = *self.lookup.get(&(layer, expert))?;
        let spec = &self.specs[idx];
        let range = self.states[idx].cpu_copy?;
        let ptr = self.ram.range_ptr(range)?;
        Some(unsafe { std::slice::from_raw_parts(ptr, spec.cpu_copy_bytes) })
    }

    /// Fill an allocated CPU copy from the expert's RAM down matrix.  The
    /// caller supplies the format-specific unpacker through `fill`; the
    /// warehouse stays model-independent.  Returns `Ok(false)` when the expert
    /// has no copy allocated.  On success the copy is marked ready.
    pub fn build_cpu_copy<F>(
        &mut self,
        layer: u32,
        expert: u32,
        fill: F,
    ) -> Result<bool, String>
    where
        F: FnOnce(&[u8], &mut [u8]) -> Result<(), String>,
    {
        let idx = *self
            .lookup
            .get(&(layer, expert))
            .ok_or_else(|| format!("{layer}/{expert} is not in the warehouse"))?;
        if self.cfg.dry_run {
            return Ok(false);
        }
        let Some(copy_range) = self.states[idx].cpu_copy else {
            return Ok(false);
        };
        let Some(ram_range) = self.states[idx].ram else {
            return Err(format!(
                "layer {layer} expert {expert} has a CPU copy but no RAM copy"
            ));
        };
        let spec = self.specs[idx].clone();
        let down_ptr = self
            .ram
            .range_ptr(ram_range)
            .ok_or_else(|| format!("layer {layer} expert {expert}: RAM range is unavailable"))?;
        let copy_ptr = self
            .ram
            .range_ptr_mut(copy_range)
            .ok_or_else(|| format!("layer {layer} expert {expert}: CPU copy range is unavailable"))?;
        // The expert RAM range and the CPU copy range are separate allocations
        // from the same arena, so they never overlap.
        let down = unsafe {
            std::slice::from_raw_parts(down_ptr.add(spec.ram_down_offset()), spec.down.bytes)
        };
        let copy = unsafe { std::slice::from_raw_parts_mut(copy_ptr, spec.cpu_copy_bytes) };
        fill(down, copy)?;
        self.states[idx].cpu_copy_ready = true;
        self.stats.cpu_copies_filled += 1;
        Ok(true)
    }

    /// Copy a resident expert's up and down bytes from VRAM back to the host.
    /// This is a verification helper; it is not used by the model hot path.
    pub fn read_vram_expert(
        &self,
        layer: u32,
        expert: u32,
        stream: &GpuStream,
    ) -> Result<(Vec<u8>, Vec<u8>), String> {
        if self.cfg.dry_run {
            return Err("dry-run warehouse has no VRAM".into());
        }
        let &idx = self
            .lookup
            .get(&(layer, expert))
            .ok_or_else(|| format!("layer {layer} has no expert {expert}"))?;
        let st = &self.states[idx];
        let slot = st
            .vram_slot
            .ok_or_else(|| format!("layer {layer} expert {expert} is not in VRAM"))? as usize;
        let pos = *self
            .layer_pos
            .get(&layer)
            .ok_or_else(|| format!("layer {layer} is not in the warehouse"))?;
        let l = &self.layers[pos];
        let geom = l.geometry;
        let slot_addr = l.slot_addr(slot);
        let spec = &self.specs[idx];
        let mut up = vec![0u8; spec.up.bytes];
        let mut down = vec![0u8; spec.down.bytes];
        gpu::memcpy_d2h_async(
            up.as_mut_ptr() as *mut c_void,
            slot_addr as *const c_void,
            spec.up.bytes,
            Some(stream),
        )?;
        gpu::memcpy_d2h_async(
            down.as_mut_ptr() as *mut c_void,
            (slot_addr + geom.down_offset as u64) as *const c_void,
            spec.down.bytes,
            Some(stream),
        )?;
        stream.sync()?;
        Ok((up, down))
    }

    fn wait_staging(&mut self, stream: Option<&GpuStream>) -> Result<(), String> {
        if self.staging_busy {
            let stream = stream.ok_or("staging is busy but no GPU stream was supplied")?;
            let t0 = Instant::now();
            stream.sync()?;
            self.stats.staging_wait_s += t0.elapsed().as_secs_f64();
            self.staging_busy = false;
        }
        Ok(())
    }

    fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<(), String> {
        while !buf.is_empty() {
            match crate::platform::read_at(file, buf, offset) {
                Ok(0) => {
                    return Err(format!("short read at file offset {offset}"));
                }
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("read at file offset {offset}: {e}")),
            }
        }
        Ok(())
    }

    /// Read one expert matrix into the staging buffer.  Returns the offset in
    /// the staging buffer where the requested bytes begin.
    fn read_into_staging(
        &mut self,
        file_offset: u64,
        bytes: usize,
        stream: Option<&GpuStream>,
    ) -> Result<usize, String> {
        if bytes == 0 {
            return Ok(0);
        }
        self.wait_staging(stream)?;
        let staging = self
            .staging
            .as_mut()
            .ok_or("warehouse has no staging buffer")?;
        if bytes > staging.len() {
            return Err(format!(
                "read {bytes} bytes exceeds staging buffer {}",
                staging.len()
            ));
        }
        if let Some(file) = self.direct_file.as_ref() {
            let shift = (file_offset % PAGE as u64) as usize;
            let aligned_offset = file_offset - shift as u64;
            let read_len = align_up(shift + bytes, PAGE);
            if read_len <= staging.len() {
                let buf = staging.as_mut_slice();
                let t0 = Instant::now();
                let read = crate::platform::read_at(file, &mut buf[..read_len], aligned_offset);
                self.stats.ssd_read_s += t0.elapsed().as_secs_f64();
                match read {
                    Ok(n) if n >= shift + bytes => {
                        self.stats.ssd_reads += 1;
                        self.stats.ssd_bytes += bytes as u64;
                        return Ok(shift);
                    }
                    _ => {
                        // Fall through to the buffered handle.  This is very
                        // rare; it covers a short read near EOF or a direct
                        // read that the filesystem refuses after open.
                        self.stats.direct_io_fallback = true;
                    }
                }
            }
        }
        let file = self
            .buffered_file
            .as_ref()
            .ok_or("warehouse has no model file")?;
        let buf = staging.as_mut_slice();
        let t0 = Instant::now();
        let read = Self::read_exact_at(file, &mut buf[..bytes], file_offset);
        self.stats.ssd_read_s += t0.elapsed().as_secs_f64();
        read?;
        self.stats.ssd_reads += 1;
        self.stats.buffered_reads += 1;
        self.stats.ssd_bytes += bytes as u64;
        Ok(0)
    }

    /// Read one expert into the freshly allocated `range`.  When the read
    /// fails the range is given back, so the caller must not use it.
    fn read_expert_into_ram(
        &mut self,
        idx: usize,
        range: RamRange,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        let read = self.try_read_expert_into_ram(idx, range, stream);
        if read.is_err() {
            // Only the CPU writes here, so no DMA can still be using it.
            self.ram.free(range);
        }
        read
    }

    fn try_read_expert_into_ram(
        &mut self,
        idx: usize,
        range: RamRange,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        let spec = &self.specs[idx];
        let up_bytes = spec.up.bytes;
        let down_offset = spec.ram_down_offset();
        let down_bytes = spec.down.bytes;
        let up_file = spec.up.file_offset;
        let down_file = spec.down.file_offset;

        let shift = self.read_into_staging(up_file, up_bytes, stream)?;
        let src = self
            .staging
            .as_ref()
            .ok_or("warehouse has no staging buffer")?
            .as_ptr();
        let dst = self
            .ram
            .range_ptr_mut(range)
            .ok_or("warehouse RAM range is not available")?;
        unsafe {
            ptr::copy_nonoverlapping(src.add(shift), dst, up_bytes);
        }
        let shift = self.read_into_staging(down_file, down_bytes, stream)?;
        let src = self
            .staging
            .as_ref()
            .ok_or("warehouse has no staging buffer")?
            .as_ptr();
        let dst = self
            .ram
            .range_ptr_mut(range)
            .ok_or("warehouse RAM range is not available")?;
        unsafe {
            ptr::copy_nonoverlapping(src.add(shift), dst.add(down_offset), down_bytes);
        }
        Ok(())
    }

    fn enqueue_h2d_from_ram(
        &mut self,
        idx: usize,
        layer_pos: usize,
        slot: usize,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        let slot_addr = self.layers[layer_pos].slot_addr(slot);
        let down_offset = self.layers[layer_pos].geometry.down_offset;
        self.enqueue_h2d_from_ram_to_addr(idx, slot_addr, down_offset, stream)
    }

    fn enqueue_h2d_from_ram_to_addr(
        &mut self,
        idx: usize,
        dst_addr: u64,
        down_offset: usize,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        let spec = &self.specs[idx];
        let range = self.states[idx]
            .ram
            .ok_or("missing RAM copy for H2D from RAM")?;
        let up_bytes = spec.up.bytes;
        let down_bytes = spec.down.bytes;
        let ram_down = spec.ram_down_offset();
        let pinned = self.ram.range_is_pinned(range);
        let base = self
            .ram
            .range_ptr(range)
            .ok_or("warehouse RAM range is not available")?;

        if pinned {
            let stream_ref = stream.ok_or("H2D copy requires a GPU stream")?;
            if ram_down == down_offset {
                gpu::memcpy_h2d_async(
                    dst_addr as *mut c_void,
                    base as *const c_void,
                    down_offset + down_bytes,
                    Some(stream_ref),
                )?;
            } else {
                gpu::memcpy_h2d_async(
                    dst_addr as *mut c_void,
                    base as *const c_void,
                    up_bytes,
                    Some(stream_ref),
                )?;
                gpu::memcpy_h2d_async(
                    (dst_addr + down_offset as u64) as *mut c_void,
                    unsafe { base.add(ram_down) } as *const c_void,
                    down_bytes,
                    Some(stream_ref),
                )?;
            }
            self.stats.h2d_bytes += (up_bytes + down_bytes) as u64;
            return Ok(());
        }

        // Pageable RAM: stage through the small pinned (or pageable fallback)
        // buffer, one matrix at a time.
        for (src_off, dst_off, nbytes) in [
            (0usize, 0usize, up_bytes),
            (ram_down, down_offset, down_bytes),
        ] {
            self.wait_staging(stream)?;
            let src = unsafe { base.add(src_off) };
            let staging = self
                .staging
                .as_mut()
                .ok_or("warehouse has no staging buffer")?;
            let dst = staging.as_mut_ptr();
            unsafe {
                ptr::copy_nonoverlapping(src, dst, nbytes);
            }
            let stream_ref = stream.ok_or("H2D copy requires a GPU stream")?;
            gpu::memcpy_h2d_async(
                (dst_addr + dst_off as u64) as *mut c_void,
                dst as *const c_void,
                nbytes,
                Some(stream_ref),
            )?;
            self.staging_busy = true;
            self.stats.h2d_bytes += nbytes as u64;
        }
        Ok(())
    }

    fn enqueue_h2d_from_file(
        &mut self,
        idx: usize,
        layer_pos: usize,
        slot: usize,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        let slot_addr = self.layers[layer_pos].slot_addr(slot);
        let down_offset = self.layers[layer_pos].geometry.down_offset;
        self.enqueue_h2d_from_file_to_addr(idx, slot_addr, down_offset, stream)
    }

    fn enqueue_h2d_from_file_to_addr(
        &mut self,
        idx: usize,
        dst_addr: u64,
        down_offset: usize,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        let spec = &self.specs[idx];
        let parts = [
            (spec.up.file_offset, spec.up.bytes, 0usize),
            (spec.down.file_offset, spec.down.bytes, down_offset),
        ];
        for (file_offset, nbytes, dst_off) in parts {
            let shift = self.read_into_staging(file_offset, nbytes, stream)?;
            let src = self
                .staging
                .as_ref()
                .ok_or("warehouse has no staging buffer")?
                .as_ptr();
            let stream_ref = stream.ok_or("H2D copy requires a GPU stream")?;
            gpu::memcpy_h2d_async(
                (dst_addr + dst_off as u64) as *mut c_void,
                unsafe { src.add(shift) } as *const c_void,
                nbytes,
                Some(stream_ref),
            )?;
            self.staging_busy = true;
            self.stats.h2d_bytes += nbytes as u64;
        }
        Ok(())
    }

    /// Copy an expert from its slot into the freshly allocated `range`.  When
    /// the copy cannot be queued the range is given back.
    fn enqueue_d2h_expert(
        &mut self,
        idx: usize,
        layer_pos: usize,
        slot: usize,
        range: RamRange,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        let spec = &self.specs[idx];
        let geom = self.layers[layer_pos].geometry;
        let slot_addr = self.layers[layer_pos].slot_addr(slot);
        let dst = self
            .ram
            .range_ptr_mut(range)
            .ok_or("warehouse RAM range is not available")?;
        let stream_ref = stream.ok_or("D2H copy requires a GPU stream")?;
        let one_piece = spec.ram_down_offset() == geom.down_offset;
        let queued = gpu::memcpy_d2h_async(
            dst as *mut c_void,
            slot_addr as *const c_void,
            if one_piece { geom.down_offset + spec.down.bytes } else { spec.up.bytes },
            Some(stream_ref),
        )
        .and_then(|()| {
            if one_piece {
                return Ok(());
            }
            gpu::memcpy_d2h_async(
                unsafe { dst.add(spec.ram_down_offset()) } as *mut c_void,
                (slot_addr + geom.down_offset as u64) as *const c_void,
                spec.down.bytes,
                Some(stream_ref),
            )
        });
        if let Err(e) = queued {
            // The first half may still be running into the range.
            if Self::drain(stream) {
                self.ram.free(range);
            } else {
                self.fail_closed(
                    "failed to confirm a D2H copy after an enqueue error",
                    "stream synchronization failed",
                );
            }
            return Err(e);
        }
        self.stats.d2h_bytes += (spec.up.bytes + spec.down.bytes) as u64;
        Ok(())
    }

    fn queue_table_changes(
        &mut self,
        layer_pos: usize,
        changes: &[(u32, u64)],
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        if changes.is_empty() {
            return Ok(());
        }
        let layer = &mut self.layers[layer_pos];
        for &(id, addr) in changes {
            let idx = id as usize;
            if idx >= layer.table_host.len() {
                return Err(format!(
                    "layer {} expert id {id} exceeds table length {}",
                    layer.layer,
                    layer.table_host.len()
                ));
            }
            layer.table_host[idx] = addr;
        }
        if self.cfg.dry_run {
            return Ok(());
        }
        let stream = stream.ok_or("table update requires a GPU stream")?;
        let LayerState {
            table_host,
            table_update,
            table_dev,
            ..
        } = layer;
        let dev = table_dev.as_mut().ok_or("layer has no device table")?;
        let base = dev.device_ptr_mut() as usize;
        if let Some(pinned) = table_update.as_mut() {
            let bytes = pinned.as_mut_slice();
            for &(id, _) in changes {
                let idx = id as usize;
                bytes[idx * 8..idx * 8 + 8].copy_from_slice(&table_host[idx].to_ne_bytes());
            }
            for &(id, _) in changes {
                let idx = id as usize;
                let host = unsafe { pinned.as_ptr().add(idx * 8) } as *const c_void;
                gpu::memcpy_h2d_async((base + idx * 8) as *mut c_void, host, 8, Some(stream))?;
            }
        } else {
            for &(id, _) in changes {
                let idx = id as usize;
                let host = &table_host[idx] as *const u64 as *const c_void;
                gpu::memcpy_h2d_async((base + idx * 8) as *mut c_void, host, 8, Some(stream))?;
            }
        }
        Ok(())
    }

    /// Wait for everything queued on `stream`.  `sync` also reports the error
    /// left behind by an earlier failed call, so ask twice before concluding
    /// that the stream itself is broken.
    fn drain(stream: Option<&GpuStream>) -> bool {
        stream.is_none_or(|s| s.sync().is_ok() || s.sync().is_ok())
    }

    /// Record a synchronization failure that leaves queued expert copies in
    /// an unknown state.  Only the first cause is kept for the error message.
    pub(crate) fn fail_closed(&mut self, context: &str, error: &str) {
        if self.copy_failed.is_none() {
            self.copy_failed = Some(format!("{context}: {error}"));
        }
    }

    /// A model whose queued copy could not be confirmed must not serve more
    /// work.  Reloading constructs a fresh warehouse and clears this state.
    pub(crate) fn ensure_copy_ok(&self) -> Result<(), String> {
        if let Some(reason) = &self.copy_failed {
            return Err(format!(
                "GPU copy state is invalid ({reason}); restart the process before another request"
            ));
        }
        Ok(())
    }

    /// Synchronize a stream that may still have expert or table copies in
    /// flight, and fail closed if the copies cannot be confirmed.
    pub(crate) fn sync_copies(&mut self, stream: &GpuStream, context: &str) -> Result<(), String> {
        self.confirm_copies(context, || stream.sync())
    }

    /// Run one copy-completion check and retain the first failure.  Split out
    /// so tests can inject a failed synchronization without a GPU.
    fn confirm_copies<F>(&mut self, context: &str, sync: F) -> Result<(), String>
    where
        F: FnOnce() -> Result<(), String>,
    {
        if let Err(error) = sync() {
            self.fail_closed(context, &error);
            return self.ensure_copy_ok();
        }
        Ok(())
    }

    /// Bring `layer` back to a usable state after a load returned an error
    /// part-way: experts in `loading` lose their marks, slots and RAM, and the
    /// whole GPU pointer table is sent again from the CPU state.
    fn recover_failed_load(&mut self, layer: u32, stream: Option<&GpuStream>) {
        let loading = std::mem::take(&mut self.loading);
        let Some(&layer_pos) = self.layer_pos.get(&layer) else {
            return;
        };
        if !self.cfg.dry_run && stream.is_none() {
            return;
        }
        // Queued copies may still use the ranges and slots released below.
        let drained = Self::drain(stream);
        if !drained {
            self.fail_closed(
                "failed to confirm copies after a load error",
                "stream synchronization failed",
            );
        }
        if drained {
            self.staging_busy = false;
        }
        for idx in loading {
            if let Some(slot) = self.states[idx].vram_slot.take() {
                self.layers[layer_pos].owner[slot as usize] = None;
            }
            if let Some(range) = self.states[idx].ram.take()
                && drained
            {
                self.ram.free(range);
            }
        }
        let members: Vec<usize> = (0..self.specs.len())
            .filter(|&i| self.specs[i].layer == layer)
            .collect();
        let l = &self.layers[layer_pos];
        let table: Vec<(u32, u64)> = members
            .iter()
            .map(|&i| {
                let slot = self.states[i].vram_slot;
                (self.specs[i].expert, slot.map_or(0, |s| l.slot_addr(s as usize)))
            })
            .collect();
        if drained
            && self.queue_table_changes(layer_pos, &table, stream).is_ok()
            && Self::drain(stream)
        {
            return;
        }
        // The GPU itself is failing.  Forget what this layer has in VRAM, and
        // in RAM too when copies may be unfinished.  Such a range stays
        // allocated on purpose: a DMA may still be writing to it.
        self.layers[layer_pos].owner.fill(None);
        self.layers[layer_pos].table_host.fill(0);
        for idx in members {
            self.states[idx].vram_slot = None;
            if !drained {
                self.states[idx].ram = None;
            }
        }
    }

    fn choose_ram_victim(&mut self, protected: &HashSet<usize>) -> Option<(usize, bool)> {
        // Priority: CPU copies, RAM copies of VRAM-resident experts, then
        // other RAM experts.  Within each class use the configured policy.
        let use_lru = matches!(self.cfg.replace, ReplacePolicy::Lru);

        // Fast O(1) cached shortlist for large models (no CPU copies):
        // always strictly prioritize `ram+vram` over `ram_only`.  Only use the
        // `ram_only` shortlist if NO `ram+vram` expert was added since the last
        // full scan (invalidated whenever `ram_victim_only.clear()` is called).
        if !self.cfg.dry_run && !self.cfg.cpu_copies && self.specs.len() >= 256 {
            for attempt in 0..2 {
                while let Some((idx, cached_key, cached_last)) = self.ram_victim_both.pop() {
                    if protected.contains(&idx) {
                        continue;
                    }
                    let st = &self.states[idx];
                    if st.ram.is_none() || st.vram_slot.is_none() {
                        continue;
                    }
                    let cur_key = if use_lru {
                        st.last_use as f64
                    } else {
                        self.policy_key(idx)
                    };
                    if cur_key <= cached_key + 1e-12 && st.last_use <= cached_last {
                        return Some((idx, false));
                    }
                }
                if !self.ram_victim_only.is_empty() {
                    while let Some((idx, cached_key, cached_last)) = self.ram_victim_only.pop() {
                        if protected.contains(&idx) {
                            continue;
                        }
                        let st = &self.states[idx];
                        if st.ram.is_none() || st.vram_slot.is_some() {
                            continue;
                        }
                        let cur_key = if use_lru {
                            st.last_use as f64
                        } else {
                            self.policy_key(idx)
                        };
                        if cur_key <= cached_key + 1e-12 && st.last_use <= cached_last {
                            return Some((idx, false));
                        }
                    }
                }
                if attempt == 1 {
                    break;
                }
                const CACHE_K: usize = 64;
                let mut both: Vec<(usize, f64, u64)> = Vec::new();
                let mut only: Vec<(usize, f64, u64)> = Vec::new();
                for (i, st) in self.states.iter().enumerate() {
                    if st.ram.is_none() || protected.contains(&i) {
                        continue;
                    }
                    let key = if use_lru {
                        st.last_use as f64
                    } else {
                        self.policy_key(i)
                    };
                    if st.vram_slot.is_some() {
                        both.push((i, key, st.last_use));
                    } else if both.is_empty() {
                        only.push((i, key, st.last_use));
                    }
                }
                let cmp_cold = |a: &(usize, f64, u64), b: &(usize, f64, u64)| {
                    a.1.partial_cmp(&b.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.2.cmp(&b.2))
                        .then_with(|| a.0.cmp(&b.0))
                };
                if !both.is_empty() {
                    if both.len() > CACHE_K {
                        both.select_nth_unstable_by(CACHE_K, cmp_cold);
                        both.truncate(CACHE_K);
                    }
                    both.sort_unstable_by(cmp_cold);
                    both.reverse();
                    self.ram_victim_both = both;
                    self.ram_victim_only.clear();
                } else if !only.is_empty() {
                    if only.len() > CACHE_K {
                        only.select_nth_unstable_by(CACHE_K, cmp_cold);
                        only.truncate(CACHE_K);
                    }
                    only.sort_unstable_by(cmp_cold);
                    only.reverse();
                    self.ram_victim_only = only;
                } else {
                    return None;
                }
            }
            return None;
        }

        let mut best_cpu: Option<(usize, f64, u64)> = None;
        let mut best_both: Option<(usize, f64, u64)> = None;
        let mut best_ram: Option<(usize, f64, u64)> = None;
        for (i, st) in self.states.iter().enumerate() {
            let has_cpu = st.cpu_copy.is_some();
            let has_ram = st.ram.is_some();
            if !has_cpu && !has_ram {
                continue;
            }
            if protected.contains(&i) {
                continue;
            }
            let key = if use_lru {
                st.last_use as f64
            } else {
                self.policy_key(i)
            };
            if has_cpu {
                if best_cpu.map_or(true, |(_, k, last)| {
                    key < k || (key == k && st.last_use < last)
                }) {
                    best_cpu = Some((i, key, st.last_use));
                }
            }
            if has_ram && best_cpu.is_none() {
                if st.vram_slot.is_some() {
                    if best_both.map_or(true, |(_, k, last)| {
                        key < k || (key == k && st.last_use < last)
                    }) {
                        best_both = Some((i, key, st.last_use));
                    }
                } else if best_both.is_none()
                    && best_ram.map_or(true, |(_, k, last)| {
                        key < k || (key == k && st.last_use < last)
                    })
                {
                    best_ram = Some((i, key, st.last_use));
                }
            }
        }
        if let Some((i, _, _)) = best_cpu {
            return Some((i, true));
        }
        if let Some((i, _, _)) = best_both {
            return Some((i, false));
        }
        best_ram.map(|(i, _, _)| (i, false))
    }

    fn evict_ram_entry(&mut self, idx: usize, cpu_copy: bool) -> u64 {
        let mut freed = 0u64;
        if cpu_copy {
            if let Some(range) = self.states[idx].cpu_copy.take() {
                freed = range.len as u64;
                self.ram.free(range);
                self.states[idx].cpu_copy_ready = false;
                self.stats.cpu_copy_evictions += 1;
            }
        } else if let Some(range) = self.states[idx].ram.take() {
            freed = range.len as u64;
            self.ram.free(range);
            self.stats.ram_evictions += 1;
        }
        freed
    }

    /// Allocate `need` bytes of RAM, evicting ONLY `ram+vram` duplicate copies
    /// (experts already resident in VRAM) if the arena is full — never evicting
    /// `ram_only` experts.  Used for cold draft-only SSD misses so duplicate
    /// RAM space caches new experts without thrashing hot `ram_only` entries.
    fn allocate_ram_evict_both_only(
        &mut self,
        need: usize,
        protected: &HashSet<usize>,
    ) -> Result<Option<RamRange>, String> {
        if need == 0 {
            return Ok(None);
        }
        if let Some(range) = self.ram.try_allocate(need)? {
            return Ok(Some(range));
        }
        let use_lru = matches!(self.cfg.replace, ReplacePolicy::Lru);
        for _ in 0..8 {
            // Try cached `ram+vram` shortlist first.
            let mut victim: Option<usize> = None;
            while let Some((idx, cached_key, cached_last)) = self.ram_victim_both.pop() {
                if protected.contains(&idx) {
                    continue;
                }
                let st = &self.states[idx];
                if st.ram.is_none() || st.vram_slot.is_none() {
                    continue;
                }
                let cur_key = if use_lru {
                    st.last_use as f64
                } else {
                    self.policy_key(idx)
                };
                if cur_key <= cached_key + 1e-12 && st.last_use <= cached_last {
                    victim = Some(idx);
                    break;
                }
            }
            if victim.is_none() {
                const CACHE_K: usize = 64;
                let mut both: Vec<(usize, f64, u64)> = Vec::new();
                for (i, st) in self.states.iter().enumerate() {
                    if st.ram.is_none() || st.vram_slot.is_none() || protected.contains(&i) {
                        continue;
                    }
                    let key = if use_lru {
                        st.last_use as f64
                    } else {
                        self.policy_key(i)
                    };
                    both.push((i, key, st.last_use));
                }
                if both.is_empty() {
                    return Ok(None);
                }
                let cmp_cold = |a: &(usize, f64, u64), b: &(usize, f64, u64)| {
                    a.1.partial_cmp(&b.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.2.cmp(&b.2))
                        .then_with(|| a.0.cmp(&b.0))
                };
                if both.len() > CACHE_K {
                    both.select_nth_unstable_by(CACHE_K, cmp_cold);
                    both.truncate(CACHE_K);
                }
                both.sort_unstable_by(cmp_cold);
                both.reverse();
                victim = both.pop().map(|(i, _, _)| i);
                self.ram_victim_both = both;
                self.ram_victim_only.clear();
            }
            let Some(idx) = victim else {
                return Ok(None);
            };
            let _ = self.evict_ram_entry(idx, false);
            if let Some(range) = self.ram.try_allocate(need)? {
                return Ok(Some(range));
            }
        }
        Ok(None)
    }

    fn allocate_ram(
        &mut self,
        need: usize,
        protected: &HashSet<usize>,
        stream: Option<&GpuStream>,
    ) -> Result<Option<RamRange>, String> {
        if need == 0 {
            return Ok(None);
        }
        if let Some(range) = self.ram.try_allocate(need)? {
            return Ok(Some(range));
        }
        for _ in 0..self.specs.len().max(1) {
            let Some((idx, cpu)) = self.choose_ram_victim(protected) else {
                break;
            };
            let _ = self.evict_ram_entry(idx, cpu);
            let _ = stream;
            if let Some(range) = self.ram.try_allocate(need)? {
                return Ok(Some(range));
            }
            // Pinned chunks are only released when emptied; try once more
            // after dropping empty chunks.
            self.stats.trimmed_chunks += self.ram.trim_empty_chunks() as u64;
        }
        self.stats.trimmed_chunks += self.ram.trim_empty_chunks() as u64;
        self.ram.try_allocate(need)
    }

    fn try_allocate_cpu_copies(&mut self, max: usize) -> Result<(), String> {
        if !self.cfg.cpu_copies || max == 0 {
            return Ok(());
        }
        if !self.states.iter().all(|s| s.ram.is_some()) {
            return Ok(());
        }
        let mut candidates: Vec<(usize, u64, u64)> = self
            .states
            .iter()
            .enumerate()
            .filter(|(i, s)| s.cpu_copy.is_none() && self.specs[*i].cpu_copy_bytes > 0)
            .map(|(i, s)| (i, s.miss_count, s.last_use))
            .collect();
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)));
        let mut made = 0usize;
        for (idx, _, _) in candidates {
            if made >= max {
                break;
            }
            let need = self.specs[idx].cpu_copy_ram_bytes();
            let Some(range) = self.ram.try_allocate(need)? else {
                break;
            };
            if let Some(ptr) = self.ram.range_ptr_mut(range) {
                unsafe {
                    ptr::write_bytes(ptr, 0, range.len);
                }
            }
            self.states[idx].cpu_copy = Some(range);
            self.states[idx].cpu_copy_ready = false;
            self.stats.cpu_copies_allocated += 1;
            made += 1;
        }
        Ok(())
    }

    /// Pick a non-selected VRAM slot owner to evict under the configured
    /// replacement policy.  The caller must already know there is no empty
    /// slot.
    fn choose_vram_victim(
        &self,
        layer_pos: usize,
        selected: &HashSet<usize>,
    ) -> Option<usize> {
        if self.cfg.freeze_placement {
            return None;
        }
        let l = &self.layers[layer_pos];
        let mut best: Option<(usize, f64, u64)> = None;
        for (slot, owner) in l.owner.iter().enumerate() {
            let Some(v) = *owner else { continue };
            if selected.contains(&v) {
                continue;
            }
            let last = self.states[v].last_use;
            let key = match self.cfg.replace {
                ReplacePolicy::Lru => last as f64,
                ReplacePolicy::Score => self.policy_key(v),
            };
            let better = match best {
                None => true,
                Some((_, bk, bt)) => {
                    key < bk || (key == bk && (last < bt || (last == bt && slot < best.unwrap().0)))
                }
            };
            if better {
                best = Some((slot, key, last));
            }
        }
        best.map(|(slot, _, _)| slot)
    }

    /// VRAM slot, and the expert in it, that a verify miss in RAM may take.
    ///
    /// Under Score replacement, require hysteresis before evicting a resident
    /// expert: avoid D2H churn for 1-hit wonders (`fast + slow == 0`) unless
    /// the victim itself has zero score; otherwise the miss streams through
    /// VRAM scratch with zero eviction and zero D2H.
    fn verify_promotion(
        &self,
        layer_pos: usize,
        new_idx: usize,
        promote_ok: bool,
        selected: &HashSet<usize>,
    ) -> Option<(usize, Option<usize>)> {
        if let Some(slot) = self.find_free_slot(layer_pos) {
            return Some((slot, None));
        }
        if !promote_ok || self.cfg.freeze_placement {
            return None;
        }
        let slot = self.choose_vram_victim(layer_pos, selected)?;
        let victim = self.layers[layer_pos].owner[slot];
        if victim.is_some_and(|v| !self.worth_its_slot(new_idx, v)) {
            return None;
        }
        Some((slot, victim))
    }

    /// Whether a missed expert is used enough to replace `victim` in VRAM.
    fn worth_its_slot(&self, new_idx: usize, victim: usize) -> bool {
        if !matches!(self.cfg.replace, ReplacePolicy::Score) {
            return true;
        }
        let victim_key = self.policy_key(victim);
        let s_new = &self.states[new_idx];
        let post_score = (s_new.fast + 1.0) + 0.5 * (s_new.slow + 1.0);
        let new_key = post_score / self.specs[new_idx].total_bytes().max(1) as f64;
        let victim_has_ram = self.states[victim].ram.is_some();
        let hot_enough = if victim_has_ram {
            (s_new.fast + s_new.slow) > 0.0
        } else {
            (s_new.fast + s_new.slow) >= 1.0
        };
        let min_ratio = if victim_has_ram { 1.0 } else { 1.75 };
        victim_key == 0.0 || (hot_enough && new_key > victim_key * min_ratio)
    }

    /// Record the picks of one layer of a pass that the GPU ran alone, and
    /// queue the exchange of missed experts that are worth a VRAM slot with the
    /// least used ones there.  Each entry says whether the miss may move and
    /// where its data is in the pass scratch, if anywhere.  An expert that
    /// moves up keeps its RAM copy, and one that moves down gets the RAM of
    /// some other VRAM expert's copy, so all experts stay in reach of the GPU.
    /// Returns the number of exchanges.
    pub fn settle_gpu_layer(
        &mut self,
        layer: u32,
        unique_ids: &[u32],
        per_token_ids: &[&[u32]],
        misses: &[GpuPromotion],
        stream: Option<&GpuStream>,
        limit: usize,
    ) -> Result<usize, String> {
        let done = (|| {
            self.record_gpu_layer_observations(layer, unique_ids, per_token_ids, misses.len())?;
            self.try_apply_gpu_layer_promotions(layer, unique_ids, misses, stream, limit)
        })();
        if done.is_err() {
            self.recover_failed_load(layer, stream);
        }
        done
    }

    /// Record the picks and hit statistics of one layer of a pass.  The GPU
    /// pass records every layer with this before any slot moves so a donor
    /// eviction cannot turn a hit observed by the pass into a host-side miss.
    pub fn record_gpu_layer_observations(
        &mut self,
        layer: u32,
        unique_ids: &[u32],
        per_token_ids: &[&[u32]],
        miss_count: usize,
    ) -> Result<(), String> {
        let pos = *self.layer_pos.get(&layer).ok_or_else(|| format!("layer {layer} is not in the warehouse"))?;
        let find = |lookup: &HashMap<(u32, u32), usize>, id: u32| {
            lookup.get(&(layer, id)).copied().ok_or_else(|| format!("layer {layer} has no expert {id}"))
        };
        if let Some(buf) = self.deferred_observe.as_mut() {
            for (token, ids) in per_token_ids.iter().enumerate() {
                let selected: Vec<usize> =
                    ids.iter().map(|&id| find(&self.lookup, id)).collect::<Result<_, _>>()?;
                let resident = selected.iter().map(|&i| self.states[i].vram_slot.is_some()).collect();
                buf.push(DeferredObservation { token, selected, resident });
            }
        }
        self.clock = self.clock.wrapping_add(1);
        self.stats.ensure_calls += 1;
        self.stats.vram_hits += unique_ids.len().saturating_sub(miss_count) as u64;
        let g = self.layers[pos].geometry;
        self.stats.vram_loads += miss_count as u64;
        self.stats.h2d_bytes += (miss_count * (g.up_bytes + g.down_bytes)) as u64;
        Ok(())
    }

    /// Apply the expert promotions planned for one layer.  Observations for
    /// the pass must already have been recorded.
    pub fn apply_gpu_layer_promotions(
        &mut self,
        layer: u32,
        unique_ids: &[u32],
        misses: &[GpuPromotion],
        stream: Option<&GpuStream>,
        limit: usize,
    ) -> Result<usize, String> {
        let done = self.try_apply_gpu_layer_promotions(layer, unique_ids, misses, stream, limit);
        if done.is_err() {
            self.recover_failed_load(layer, stream);
        }
        done
    }

    /// Move whole slots between layers of equal slot stride toward
    /// [`Self::slot_target`].  Observations for the pass must already have been
    /// recorded.  Donors are limited to layers with no planned promotion in
    /// this pass so each layer has at most one table-update batch.  Only free
    /// slots and residents with a RAM copy leave: a capacity transfer adds no
    /// D2H copy.  Returns the number of moved slots and the block ids whose
    /// expert tables changed.
    pub fn rebalance_slots_pass(
        &mut self,
        promoted_blocks: &[bool],
        protected_by_block: &[Vec<u32>],
        stream: Option<&GpuStream>,
        budget: usize,
    ) -> Result<(usize, Vec<u32>), String> {
        if !self.slot_rebalance_active() || self.cfg.freeze_placement || budget == 0 {
            return Ok((0, Vec::new()));
        }
        struct GroupState {
            donors: Vec<(usize, usize)>,
            receivers: Vec<(usize, usize)>,
        }
        let mut groups: Vec<GroupState> = Vec::new();
        for group in &self.slot_groups {
            if group.len() <= 1 {
                continue;
            }
            let mut donors = Vec::new();
            let mut receivers = Vec::new();
            for &pos in group {
                let cap = self.layers[pos].slot_capacity;
                let target = self.slot_target[pos];
                if cap > target {
                    let block = self.layers[pos].layer as usize;
                    if !promoted_blocks.get(block).copied().unwrap_or(true) {
                        donors.push((pos, cap - target));
                    }
                } else if cap < target && self.find_free_slot(pos).is_none() {
                    receivers.push((pos, target - cap));
                }
            }
            if !donors.is_empty() && !receivers.is_empty() {
                groups.push(GroupState { donors, receivers });
            }
        }
        if groups.is_empty() {
            return Ok((0, Vec::new()));
        }

        let mut donor_changes: BTreeMap<usize, Vec<(u32, u64)>> = BTreeMap::new();
        let mut exhausted: HashSet<usize> = HashSet::new();
        let mut moved = 0usize;
        while moved < budget {
            let mut progress = false;
            for gs in &mut groups {
                if moved >= budget {
                    break;
                }
                let Some(di) = gs
                    .donors
                    .iter()
                    .position(|&(pos, left)| left > 0 && !exhausted.contains(&pos))
                else {
                    continue;
                };
                let Some(ri) = gs.receivers.iter().position(|&(_, left)| left > 0) else {
                    continue;
                };
                let donor_pos = gs.donors[di].0;
                let receiver_pos = gs.receivers[ri].0;
                if self.try_lend_one_slot(
                    donor_pos,
                    receiver_pos,
                    protected_by_block,
                    &mut donor_changes,
                    stream,
                    false,
                )? {
                    moved += 1;
                    gs.donors[di].1 -= 1;
                    gs.receivers[ri].1 -= 1;
                    progress = true;
                } else {
                    exhausted.insert(donor_pos);
                }
            }
            if !progress {
                break;
            }
        }

        if !donor_changes.is_empty() {
            self.ram_victim_only.clear();
            self.ram_victim_both.clear();
        }
        let changed_blocks = self.apply_donor_tables(&donor_changes, stream)?;
        if moved > 0 {
            self.slot_transfers += moved as u64;
        }
        Ok((moved, changed_blocks))
    }

    fn try_lend_one_slot(
        &mut self,
        donor_pos: usize,
        receiver_pos: usize,
        protected_by_block: &[Vec<u32>],
        donor_changes: &mut BTreeMap<usize, Vec<(u32, u64)>>,
        stream: Option<&GpuStream>,
        allow_d2h: bool,
    ) -> Result<bool, String> {
        if self.layers[donor_pos].slot_capacity <= self.slot_target[donor_pos]
            || self.layers[receiver_pos].slot_capacity >= self.slot_target[receiver_pos]
        {
            return Ok(false);
        }
        let slot = if let Some(slot) = self.find_free_slot(donor_pos) {
            slot
        } else {
            let block = self.layers[donor_pos].layer as usize;
            let Some(protected) = protected_by_block.get(block) else {
                return Ok(false);
            };
            let mut best: Option<(f64, u64, usize, usize)> = None;
            let mut fallback: Option<(f64, u64, usize, usize)> = None;
            for (slot, owner) in self.layers[donor_pos].owner.iter().enumerate() {
                let Some(idx) = *owner else {
                    continue;
                };
                let expert = self.specs[idx].expert;
                if protected.contains(&expert) {
                    continue;
                }
                let key = match self.cfg.replace {
                    ReplacePolicy::Lru => self.states[idx].last_use as f64,
                    ReplacePolicy::Score => self.policy_key(idx),
                };
                let last = self.states[idx].last_use;
                let target = if self.states[idx].ram.is_some() {
                    &mut best
                } else if allow_d2h {
                    &mut fallback
                } else {
                    continue;
                };
                let better = match *target {
                    None => true,
                    Some((bk, bl, bs, _)) => {
                        key < bk || (key == bk && (last < bl || (last == bl && slot < bs)))
                    }
                };
                if better {
                    *target = Some((key, last, slot, idx));
                }
            }
            let Some((_, _, slot, idx)) = best.or(fallback) else {
                return Ok(false);
            };
            if self.states[idx].ram.is_none() {
                let need = self.specs[idx].ram_bytes();
                let Some(range) = self.ram_from_copy(need)? else {
                    return Ok(false);
                };
                if self.cfg.dry_run {
                    self.stats.d2h_bytes += self.specs[idx].total_bytes() as u64;
                } else {
                    let Some(stream) = stream else {
                        self.ram.free(range);
                        return Err("slot restore D2H requires a GPU stream".into());
                    };
                    if let Err(e) =
                        self.enqueue_d2h_expert(idx, donor_pos, slot, range, Some(stream))
                    {
                        self.ram.free(range);
                        return Err(e);
                    }
                }
                self.states[idx].ram = Some(range);
            }
            let expert = self.specs[idx].expert;
            self.states[idx].vram_slot = None;
            self.layers[donor_pos].owner[slot] = None;
            donor_changes
                .entry(donor_pos)
                .or_default()
                .push((expert, 0));
            slot
        };
        let loc = self.layers[donor_pos].slot_locs[slot];
        let moved_owner = {
            let l = &mut self.layers[donor_pos];
            let _ = l.owner.swap_remove(slot);
            let _ = l.slot_locs.swap_remove(slot);
            l.slot_capacity = l.owner.len();
            l.owner.get(slot).copied().flatten()
        };
        if let Some(idx) = moved_owner {
            self.states[idx].vram_slot = Some(slot as u32);
        }
        let l = &mut self.layers[receiver_pos];
        l.owner.push(None);
        l.slot_locs.push(loc);
        l.slot_capacity = l.owner.len();
        Ok(true)
    }

    fn try_apply_gpu_layer_promotions(
        &mut self,
        layer: u32,
        unique_ids: &[u32],
        misses: &[GpuPromotion],
        stream: Option<&GpuStream>,
        limit: usize,
    ) -> Result<usize, String> {
        let pos = *self.layer_pos.get(&layer).ok_or_else(|| format!("layer {layer} is not in the warehouse"))?;
        let find = |lookup: &HashMap<(u32, u32), usize>, id: u32| {
            lookup.get(&(layer, id)).copied().ok_or_else(|| format!("layer {layer} has no expert {id}"))
        };
        if self.cfg.freeze_placement {
            return Ok(0);
        }

        // Residents that the pass did not use, coldest last; sorted on demand.
        let mut victims: Option<Vec<(f64, u64, usize)>> = None;
        let mut changes = Vec::new();
        let mut moved = 0;
        for cand in misses {
            if moved >= limit {
                break;
            }
            let (id, may_move) = (cand.expert, cand.may_move);
            let idx = find(&self.lookup, id)?;
            let st = &self.states[idx];
            if !may_move || st.vram_slot.is_some() || st.ram.is_none() {
                continue;
            }
            let slot = if let Some(slot) = self.find_free_slot(pos) {
                slot
            } else {
                if victims.is_none() {
                    let used: Vec<usize> =
                        unique_ids.iter().map(|&id| find(&self.lookup, id)).collect::<Result<_, _>>()?;
                    let mut all: Vec<(f64, u64, usize)> = self.layers[pos]
                        .owner
                        .iter()
                        .enumerate()
                        .filter_map(|(slot, owner)| {
                            let v = owner.filter(|v| !used.contains(v))?;
                            let last = self.states[v].last_use;
                            let key = match self.cfg.replace {
                                ReplacePolicy::Lru => last as f64,
                                ReplacePolicy::Score => self.policy_key(v),
                            };
                            Some((key, last, slot))
                        })
                        .collect();
                    all.sort_unstable_by(|a, b| {
                        b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)).then(b.2.cmp(&a.2))
                    });
                    victims = Some(all);
                }
                let left = victims.as_mut().ok_or("no victims")?;
                // Of the least used ones, one with a RAM copy leaves for free.
                let near = left.len().saturating_sub(VICTIMS_NEAR);
                let owner = |at: usize| self.layers[pos].owner[left[at].2];
                let Some(at) = (near..left.len())
                    .rev()
                    .find(|&at| owner(at).is_some_and(|v| self.states[v].ram.is_some()))
                    .or(left.len().checked_sub(1))
                else {
                    break;
                };
                let victim = owner(at).ok_or("empty victim slot")?;
                if !self.worth_its_slot(idx, victim) {
                    continue;
                }
                left.remove(at).2
            };

            if let Some(victim) = self.layers[pos].owner[slot] {
                if self.states[victim].ram.is_none() {
                    let Some(range) = self.ram_from_copy(self.specs[victim].ram_bytes())? else {
                        continue;
                    };
                    if self.cfg.dry_run {
                        self.stats.d2h_bytes += self.specs[victim].total_bytes() as u64;
                    } else {
                        self.enqueue_d2h_expert(victim, pos, slot, range, stream)?;
                    }
                    self.states[victim].ram = Some(range);
                }
                self.states[victim].vram_slot = None;
                changes.push((self.specs[victim].expert, 0));
            }
            let dst_addr = self.layers[pos].slot_addr(slot);
            if let Some(src) = cand.scratch {
                if !self.cfg.dry_run {
                    if src == 0 {
                        return Err("empty scratch promotion source".into());
                    }
                    let stream = stream.ok_or("scratch promotion requires a GPU stream")?;
                    let bytes = self.layers[pos].geometry.slot_bytes;
                    gpu::memcpy_d2d_async(
                        dst_addr as *mut c_void,
                        src as *const c_void,
                        bytes,
                        Some(stream),
                    )?;
                }
            } else if self.cfg.dry_run {
                self.stats.h2d_bytes += self.specs[idx].total_bytes() as u64;
            } else {
                self.enqueue_h2d_from_ram(idx, pos, slot, stream)?;
            }
            self.layers[pos].owner[slot] = Some(idx);
            self.states[idx].vram_slot = Some(slot as u32);
            changes.push((id, dst_addr));
            moved += 1;
        }
        if moved > 0 {
            self.ram_victim_only.clear();
            self.ram_victim_both.clear();
            self.queue_table_changes(pos, &changes, stream)?;
        }
        Ok(moved)
    }

    /// Whether copying this RAM expert for a verify batch would leave nothing
    /// behind in VRAM.
    pub fn verify_copy_is_transient(
        &self,
        layer: u32,
        expert: u32,
        promote_ok: bool,
        all_unique_ids: &[u32],
    ) -> bool {
        let (Some(&pos), Some(&idx)) = (self.layer_pos.get(&layer), self.lookup.get(&(layer, expert)))
        else {
            return false;
        };
        let selected: HashSet<usize> = all_unique_ids
            .iter()
            .filter_map(|&id| self.lookup.get(&(layer, id)).copied())
            .collect();
        self.states[idx].ram.is_some()
            && self.states[idx].vram_slot.is_none()
            && self.verify_promotion(pos, idx, promote_ok, &selected).is_none()
    }

    fn find_free_slot(&self, layer_pos: usize) -> Option<usize> {
        let l = &self.layers[layer_pos];
        l.owner
            .iter()
            .enumerate()
            .find_map(|(slot, owner)| {
                (owner.is_none()
                    && (self.cfg.dry_run
                        || l.slot_locs.get(slot).and_then(|loc| *loc).is_some()))
                .then_some(slot)
            })
    }

    /// Number of active expert slots across all layers (base plus borrowed
    /// KV/expert chunks).
    pub fn slot_total(&self) -> usize {
        self.layers.iter().map(|l| l.slot_capacity).sum()
    }

    fn attach_chunk(&mut self, chunk: usize, layer_pos: usize) -> Result<(), String> {
        let share = self
            .cfg
            .kv_share
            .clone()
            .ok_or("shared KV chunks are not enabled")?;
        if chunk >= self.kv_chunks.len() || chunk >= self.chunk_owner.len() {
            return Err(format!("shared KV chunk {chunk} is out of range"));
        }
        if !matches!(self.chunk_owner[chunk], ChunkOwner::Free) {
            return Err(format!("shared chunk {chunk} is not free"));
        }
        let stride = self.layers[layer_pos].geometry.slot_stride;
        let slots = share.chunk_bytes / stride;
        if slots == 0 {
            return Err(format!(
                "shared chunk {} bytes cannot hold one expert slot of {} bytes",
                share.chunk_bytes, stride
            ));
        }
        let base = self.kv_chunks[chunk].device_ptr() as u64;
        let range = {
            let l = &mut self.layers[layer_pos];
            let start = l.owner.len();
            l.owner.resize(start + slots, None);
            l.slot_locs.resize(start + slots, None);
            for j in 0..slots {
                l.slot_locs[start + j] = Some(base + (j * stride) as u64);
            }
            l.slot_capacity += slots;
            ChunkRange {
                layer_pos,
                slot_start: start,
                slots,
            }
        };
        self.chunk_owner[chunk] = ChunkOwner::Experts(range);
        Ok(())
    }

    fn restore_chunk(&mut self, chunk: usize, range: ChunkRange) -> Result<(), String> {
        let chunk_bytes = self
            .cfg
            .kv_share
            .as_ref()
            .map(|s| s.chunk_bytes)
            .ok_or("shared KV chunks are not enabled")?;
        let base = self.kv_chunks[chunk].device_ptr() as u64;
        let stride = self.layers[range.layer_pos].geometry.slot_stride;
        if range.slots * stride > chunk_bytes {
            return Err("shared chunk slot range exceeds chunk size".into());
        }
        let end = range.slot_start + range.slots;
        let l = &mut self.layers[range.layer_pos];
        if end > l.owner.len() || end > l.slot_locs.len() {
            return Err("shared chunk slot range is out of bounds".into());
        }
        for j in 0..range.slots {
            let slot = range.slot_start + j;
            if l.owner[slot].is_some() || l.slot_locs[slot].is_some() {
                return Err(format!(
                    "shared chunk slot {slot} is still in use while restoring"
                ));
            }
            l.slot_locs[slot] = Some(base + (j * stride) as u64);
        }
        l.slot_capacity += range.slots;
        self.chunk_owner[chunk] = ChunkOwner::Experts(range);
        Ok(())
    }

    /// Take a shared chunk for the KV cache's token chunk `token_chunk`.
    /// Free chunks are used first.  Otherwise the expert-owned chunk with the
    /// lowest sum of expert policy scores is evicted; its experts are copied
    /// to RAM when room exists and discarded otherwise.  The returned chunk is
    /// safe for the KV kernels to overwrite when this returns.
    ///
    /// An error during eviction (for example a failed D2H copy or table
    /// update) can leave the arena partially updated; callers treat it as a
    /// fatal run error and do not continue the token.
    pub fn acquire_kv_chunk(
        &mut self,
        token_chunk: usize,
        stream: Option<&GpuStream>,
    ) -> Result<KvChunkAcquire, String> {
        self.cfg
            .kv_share
            .as_ref()
            .ok_or("shared KV chunks are not enabled")?;
        for (i, owner) in self.chunk_owner.iter().enumerate() {
            if let ChunkOwner::Kv {
                token_chunk: existing,
                ..
            } = owner
            {
                if *existing == token_chunk {
                    return Ok(KvChunkAcquire {
                        base: self.kv_chunks[i].device_ptr() as u64,
                        evicted_experts: 0,
                        evicted_bytes: 0,
                    });
                }
            }
        }
        let chosen = if let Some(chunk) = self
            .chunk_owner
            .iter()
            .position(|o| matches!(o, ChunkOwner::Free))
        {
            chunk
        } else {
            let mut best: Option<(f64, usize, usize)> = None;
            for (chunk, owner) in self.chunk_owner.iter().enumerate() {
                let ChunkOwner::Experts(range) = owner else {
                    continue;
                };
                let l = &self.layers[range.layer_pos];
                let mut score = 0.0f64;
                let mut occupied = 0usize;
                for slot in range.slot_start..range.slot_start + range.slots {
                    if let Some(idx) = l.owner.get(slot).and_then(|o| *o) {
                        score += self.policy_key(idx);
                        occupied += 1;
                    }
                }
                let key = (score, occupied, chunk);
                if best.map_or(true, |(bscore, bocc, bchunk)| {
                    score < bscore
                        || (score == bscore
                            && (occupied < bocc || (occupied == bocc && chunk < bchunk)))
                }) {
                    best = Some(key);
                }
            }
            best.map(|(_, _, chunk)| chunk)
                .ok_or("no free or expert-owned shared chunk is available for KV")?
        };
        let base = self.kv_chunks[chosen].device_ptr() as u64;
        let original = self.chunk_owner[chosen];
        let mut evicted_experts = 0usize;
        let mut evicted_bytes = 0u64;
        let origin = match original {
            ChunkOwner::Free => None,
            ChunkOwner::Experts(range) => Some(range),
            ChunkOwner::Kv { .. } => unreachable!("existing KV chunks were checked above"),
        };
        if let Some(range) = origin {
            let stream_ref = stream.ok_or("evicting a shared chunk requires a GPU stream")?;
            // Drain the compute stream before the RAM D2H copies, table
            // updates and the KV overwrite share the chunk.
            stream_ref.sync()?;
            let layer_pos = range.layer_pos;
            let mut protected_ram: HashSet<usize> = HashSet::new();
            for slot in range.slot_start..range.slot_start + range.slots {
                if let Some(idx) = self.layers[layer_pos].owner.get(slot).and_then(|o| *o) {
                    protected_ram.insert(idx);
                }
            }
            let mut table_changes: Vec<(u32, u64)> = Vec::with_capacity(range.slots);
            for j in 0..range.slots {
                let slot = range.slot_start + j;
                if let Some(idx) = self.layers[layer_pos].owner[slot] {
                    let id = self.specs[idx].expert;
                    table_changes.push((id, 0));
                    evicted_experts += 1;
                    evicted_bytes += self.specs[idx].total_bytes() as u64;
                    if self.states[idx].ram.is_none() {
                        let need = self.specs[idx].ram_bytes();
                        if let Some(ram_range) =
                            self.allocate_ram(need, &protected_ram, Some(stream_ref))?
                        {
                            self.enqueue_d2h_expert(
                                idx,
                                layer_pos,
                                slot,
                                ram_range,
                                Some(stream_ref),
                            )?;
                            self.states[idx].ram = Some(ram_range);
                            protected_ram.insert(idx);
                        }
                    }
                    self.states[idx].vram_slot = None;
                }
                self.layers[layer_pos].owner[slot] = None;
                self.layers[layer_pos].slot_locs[slot] = None;
            }
            self.layers[layer_pos].slot_capacity -= range.slots;
            self.queue_table_changes(layer_pos, &table_changes, Some(stream_ref))?;
            stream_ref.sync()?;
        }
        self.chunk_owner[chosen] = ChunkOwner::Kv {
            token_chunk,
            origin,
        };
        Ok(KvChunkAcquire {
            base,
            evicted_experts,
            evicted_bytes,
        })
    }

    /// Return every KV-owned shared chunk to its expert layer (or to the
    /// free list when it was never lent).  This is the new-conversation
    /// reset: after restoring the slots, top-score experts are filled back
    /// into VRAM.
    pub fn release_kv_chunks(&mut self, stream: Option<&GpuStream>) -> Result<usize, String> {
        if self.cfg.kv_share.is_none() {
            return Ok(0);
        }
        if !self
            .chunk_owner
            .iter()
            .any(|o| matches!(o, ChunkOwner::Kv { .. }))
        {
            return Ok(0);
        }
        if let Some(s) = stream {
            s.sync()?;
        }
        let mut released = 0usize;
        let mut restored = false;
        for chunk in 0..self.chunk_owner.len() {
            let origin = match self.chunk_owner[chunk] {
                ChunkOwner::Kv { origin, .. } => origin,
                _ => continue,
            };
            if let Some(range) = origin {
                self.restore_chunk(chunk, range)?;
                restored = true;
            } else {
                self.chunk_owner[chunk] = ChunkOwner::Free;
            }
            released += 1;
        }
        if restored {
            self.fill_vram_from_scores(stream)?;
        }
        Ok(released)
    }

    /// Fill only the currently free VRAM slots, highest-score experts first.
    /// Unlike `vram_plan`, this does not evict experts that are already
    /// resident; it is used when KV chunks are returned to expert storage at
    /// the start of a new conversation.
    fn fill_vram_from_scores(&mut self, stream: Option<&GpuStream>) -> Result<usize, String> {
        let mut filled = 0usize;
        for pos in 0..self.layers.len() {
            let layer = self.layers[pos].layer;
            let free = {
                let l = &self.layers[pos];
                l.owner
                    .iter()
                    .zip(&l.slot_locs)
                    .filter(|(owner, loc)| owner.is_none() && loc.is_some())
                    .count()
            };
            if free == 0 {
                continue;
            }
            let order = self.layer_expert_order(layer);
            let mut ids = Vec::with_capacity(free);
            for idx in order {
                if self.states[idx].vram_slot.is_none() {
                    ids.push(self.specs[idx].expert);
                    if ids.len() == free {
                        break;
                    }
                }
            }
            if !ids.is_empty() {
                self.ensure_experts_impl(layer, &ids, stream, false, false, true)?;
                filled += ids.len();
            }
        }
        Ok(filled)
    }

    /// Make the selected experts resident in VRAM.  The stream must be the
    /// same stream used by the model's kernels.  The method synchronizes at
    /// the end so copy sources can be safely reused by the next layer.
    pub fn ensure_experts(
        &mut self,
        layer: u32,
        ids: &[u32],
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        self.ensure_experts_impl(layer, ids, stream, true, true, true)
            .map(|_| ())
    }

    /// Prompt-batch residency: load a chunk of experts without
    /// pretending each unique expert was selected by a single token.  Token
    /// usage counts are not advanced here; `ensure_calls`/`vram_hits` still
    /// reflect the actual residency work.
    pub fn ensure_experts_prompt(
        &mut self,
        layer: u32,
        ids: &[u32],
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        self.ensure_experts_impl(layer, ids, stream, false, true, true)
            .map(|_| ())
    }

    /// Make the selected experts resident without synchronizing `stream`
    /// when the copies need no staging buffer.  Returns true when GPU copies
    /// or table updates were queued; the caller queues its expert kernels on
    /// the same stream after them.  Used by the single-token GPU path so the
    /// host does not block on attention and the pending expert copies.
    ///
    /// Caller invariant: the host must not overwrite a pinned RAM source or
    /// a layer's table-update buffer while those queued copies are in flight.
    /// In the single-token path the router event wait guarantees this: the
    /// next layer's router start event is queued after the previous layer's
    /// compute and copies, and the host waits for that event before the next
    /// ensure call.  Without the prefetch event, the fallback router sync
    /// drains the compute stream.
    pub fn ensure_experts_nosync(
        &mut self,
        layer: u32,
        ids: &[u32],
        stream: Option<&GpuStream>,
    ) -> Result<bool, String> {
        self.ensure_experts_impl(layer, ids, stream, true, true, false)
    }

    /// Speculative-verify union residency: record one deferred observation per
    /// candidate token (`0..per_token_ids.len()`) so `commit_verify` counts
    /// only the accepted prefix, then make the deduplicated union `unique_ids`
    /// resident in VRAM in a single pass.
    pub fn ensure_experts_verify_batch(
        &mut self,
        layer: u32,
        unique_ids: &[u32],
        per_token_ids: &[&[u32]],
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        if self.deferred_observe.is_some() {
            for (token, token_ids) in per_token_ids.iter().enumerate() {
                let mut selected = Vec::with_capacity(token_ids.len());
                let mut resident = Vec::with_capacity(token_ids.len());
                for &id in *token_ids {
                    let idx = *self
                        .lookup
                        .get(&(layer, id))
                        .ok_or_else(|| format!("layer {layer} has no expert {id}"))?;
                    selected.push(idx);
                    resident.push(self.states[idx].vram_slot.is_some());
                }
                if let Some(buf) = self.deferred_observe.as_mut() {
                    buf.push(DeferredObservation {
                        token,
                        selected,
                        resident,
                    });
                }
            }
        }
        self.ensure_experts_impl(layer, unique_ids, stream, false, true, false)
            .map(|_| ())
    }

    /// Speculative-verify non-polluting residency using a shared VRAM scratch
    /// buffer (`scratch_base`, `scratch_stride`, `scratch_cap`).
    ///
    /// Records exact per-token deferred observations for `per_token_ids`,
    /// protects all `all_unique_ids` from VRAM/RAM eviction, and for each
    /// `(miss_id, promote_ok)` in `miss_entries`:
    /// - Promotes into a real VRAM slot only when there is an empty slot, or
    ///   when `promote_ok` (selected by accepted token 0) and placement is not
    ///   frozen.
    /// - Otherwise loads transiently into a scratch slot with zero VRAM
    ///   eviction and zero D2H victim writeback, while still caching SSD reads
    ///   into RAM so recurring experts avoid repeat disk I/O.
    ///
    /// Pass 1 of pipelined speculative-verify loading: records exact per-token
    /// deferred observations, counts VRAM hits across `all_unique_ids`, and
    /// enqueues H2D DMAs on `stream` for every RAM-resident miss in
    /// `ram_miss_entries`.  Returns `(ram_ptrs, scratch_used)` so the caller
    /// can launch GPU compute on `ram_miss_entries` immediately while Pass 2
    /// (`ensure_experts_verify_ssd`) performs parallel NVMe reads.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_experts_verify_ram(
        &mut self,
        layer: u32,
        all_unique_ids: &[u32],
        per_token_ids: &[&[u32]],
        ram_miss_entries: &[(u32, bool)],
        scratch_base: u64,
        scratch_stride: usize,
        scratch_cap: usize,
        stream: Option<&GpuStream>,
    ) -> Result<(Vec<u64>, usize), String> {
        let done = self.try_ensure_experts_verify_ram(
            layer,
            all_unique_ids,
            per_token_ids,
            ram_miss_entries,
            scratch_base,
            scratch_stride,
            scratch_cap,
            stream,
        );
        if done.is_err() {
            self.recover_failed_load(layer, stream);
        }
        done
    }

    #[allow(clippy::too_many_arguments)]
    fn try_ensure_experts_verify_ram(
        &mut self,
        layer: u32,
        all_unique_ids: &[u32],
        per_token_ids: &[&[u32]],
        ram_miss_entries: &[(u32, bool)],
        scratch_base: u64,
        scratch_stride: usize,
        scratch_cap: usize,
        stream: Option<&GpuStream>,
    ) -> Result<(Vec<u64>, usize), String> {
        if !self.cfg.dry_run && stream.is_none() {
            return Err("ensure_experts_verify_ram requires a GPU stream".into());
        }
        if self.deferred_observe.is_some() {
            for (token, token_ids) in per_token_ids.iter().enumerate() {
                let mut selected = Vec::with_capacity(token_ids.len());
                let mut resident = Vec::with_capacity(token_ids.len());
                for &id in *token_ids {
                    let idx = *self
                        .lookup
                        .get(&(layer, id))
                        .ok_or_else(|| format!("layer {layer} has no expert {id}"))?;
                    selected.push(idx);
                    resident.push(self.states[idx].vram_slot.is_some());
                }
                if let Some(buf) = self.deferred_observe.as_mut() {
                    buf.push(DeferredObservation {
                        token,
                        selected,
                        resident,
                    });
                }
            }
        }
        self.clock = self.clock.wrapping_add(1);
        let layer_pos = self
            .layer_pos
            .get(&layer)
            .copied()
            .ok_or_else(|| format!("layer {layer} is not in the warehouse"))?;
        let down_offset = self.layers[layer_pos].geometry.down_offset;
        if scratch_stride < self.layers[layer_pos].geometry.slot_bytes {
            return Err(format!(
                "layer {layer}: verify scratch stride {scratch_stride} < slot_bytes {}",
                self.layers[layer_pos].geometry.slot_bytes
            ));
        }

        let mut selected_set = HashSet::with_capacity(all_unique_ids.len());
        for &id in all_unique_ids {
            let idx = *self
                .lookup
                .get(&(layer, id))
                .ok_or_else(|| format!("layer {layer} has no expert {id}"))?;
            selected_set.insert(idx);
            if self.states[idx].vram_slot.is_some() {
                self.stats.vram_hits += 1;
            }
        }
        self.stats.ensure_calls += 1;
        if ram_miss_entries.is_empty() {
            return Ok((Vec::new(), 0));
        }

        let mut protected_ram: HashSet<usize> = selected_set.clone();
        let mut table_changes: Vec<(u32, u64)> = Vec::new();
        let mut out_ptrs = vec![0u64; ram_miss_entries.len()];
        let mut scratch_used = 0usize;
        let mut needs_sync = false;

        for (mi, &(miss_id, promote_ok)) in ram_miss_entries.iter().enumerate() {
            let new_idx = *self
                .lookup
                .get(&(layer, miss_id))
                .ok_or_else(|| format!("layer {layer} has no expert {miss_id}"))?;
            if let Some(slot) = self.states[new_idx].vram_slot {
                out_ptrs[mi] = self.layers[layer_pos].slot_addr(slot as usize);
                continue;
            }
            if self.states[new_idx].ram.is_none() {
                // Defensive fallback if an earlier eviction dropped this entry.
                let slot_addr = if scratch_used < scratch_cap {
                    let dst = scratch_base + (scratch_used * scratch_stride) as u64;
                    scratch_used += 1;
                    if self.cfg.dry_run {
                        self.stats.ssd_reads += 2;
                        self.stats.ssd_bytes += self.specs[new_idx].total_bytes() as u64;
                        self.stats.h2d_bytes += self.specs[new_idx].total_bytes() as u64;
                    } else {
                        self.enqueue_h2d_from_file_to_addr(new_idx, dst, down_offset, stream)?;
                    }
                    dst
                } else {
                    return Err(format!(
                        "layer {layer}: verify scratch capacity {scratch_cap} exceeded"
                    ));
                };
                out_ptrs[mi] = slot_addr;
                self.stats.vram_loads += 1;
                continue;
            }

            let promote_slot = self.verify_promotion(layer_pos, new_idx, promote_ok, &selected_set);

            if let Some((slot, victim_opt)) = promote_slot {
                if let Some(victim) = victim_opt {
                    let victim_id = self.specs[victim].expert;
                    table_changes.push((victim_id, 0));
                    if self.states[victim].ram.is_none() {
                        let need = self.specs[victim].ram_bytes();
                        if let Some(range) =
                            self.allocate_ram(need, &protected_ram, stream)?
                        {
                            if self.cfg.dry_run {
                                self.stats.d2h_bytes +=
                                    self.specs[victim].total_bytes() as u64;
                            } else {
                                self.enqueue_d2h_expert(
                                    victim, layer_pos, slot, range, stream,
                                )?;
                                if !self.ram.range_is_pinned(range) {
                                    needs_sync = true;
                                }
                            }
                            self.states[victim].ram = Some(range);
                            protected_ram.insert(victim);
                        }
                    }
                    self.states[victim].vram_slot = None;
                    self.layers[layer_pos].owner[slot] = None;
                }
                let total_bytes = self.specs[new_idx].total_bytes() as u64;
                if self.cfg.dry_run {
                    self.stats.h2d_bytes += total_bytes;
                } else {
                    self.enqueue_h2d_from_ram(new_idx, layer_pos, slot, stream)?;
                }
                let slot_addr = self.layers[layer_pos].slot_addr(slot);
                self.layers[layer_pos].owner[slot] = Some(new_idx);
                self.states[new_idx].vram_slot = Some(slot as u32);
                self.ram_victim_only.clear();
                table_changes.push((miss_id, slot_addr));
                out_ptrs[mi] = slot_addr;
                self.stats.vram_loads += 1;
            } else {
                if scratch_used >= scratch_cap {
                    return Err(format!(
                        "layer {layer}: verify scratch capacity {scratch_cap} exceeded"
                    ));
                }
                let dst_addr = scratch_base + (scratch_used * scratch_stride) as u64;
                scratch_used += 1;
                let total_bytes = self.specs[new_idx].total_bytes() as u64;
                if self.cfg.dry_run {
                    self.stats.h2d_bytes += total_bytes;
                } else {
                    self.enqueue_h2d_from_ram_to_addr(
                        new_idx,
                        dst_addr,
                        down_offset,
                        stream,
                    )?;
                }
                out_ptrs[mi] = dst_addr;
                self.stats.vram_loads += 1;
            }
        }

        if !table_changes.is_empty() {
            self.queue_table_changes(layer_pos, &table_changes, stream)?;
        }
        if !self.cfg.dry_run && (self.staging_busy || needs_sync) {
            if let Some(stream) = stream {
                stream.sync()?;
            }
            self.staging_busy = false;
        }
        Ok((out_ptrs, scratch_used))
    }

    /// Pass 2 of pipelined speculative-verify loading: runs parallel NVMe
    /// `O_DIRECT` reads for `ssd_miss_entries` while the GPU executes hit +
    /// RAM-miss experts, then enqueues SSD H2D transfers into disjoint scratch
    /// slots starting at `scratch_start` (or promoted VRAM slots).
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_experts_verify_ssd(
        &mut self,
        layer: u32,
        all_unique_ids: &[u32],
        ssd_miss_entries: &[(u32, bool)],
        scratch_base: u64,
        scratch_stride: usize,
        scratch_cap: usize,
        scratch_start: usize,
        stream: Option<&GpuStream>,
    ) -> Result<Vec<u64>, String> {
        let done = self.try_ensure_experts_verify_ssd(
            layer,
            all_unique_ids,
            ssd_miss_entries,
            scratch_base,
            scratch_stride,
            scratch_cap,
            scratch_start,
            stream,
        );
        if done.is_err() {
            self.recover_failed_load(layer, stream);
        }
        self.loading.clear();
        done
    }

    #[allow(clippy::too_many_arguments)]
    fn try_ensure_experts_verify_ssd(
        &mut self,
        layer: u32,
        all_unique_ids: &[u32],
        ssd_miss_entries: &[(u32, bool)],
        scratch_base: u64,
        scratch_stride: usize,
        scratch_cap: usize,
        scratch_start: usize,
        stream: Option<&GpuStream>,
    ) -> Result<Vec<u64>, String> {
        if ssd_miss_entries.is_empty() {
            return Ok(Vec::new());
        }
        if !self.cfg.dry_run && stream.is_none() {
            return Err("ensure_experts_verify_ssd requires a GPU stream".into());
        }
        let layer_pos = self
            .layer_pos
            .get(&layer)
            .copied()
            .ok_or_else(|| format!("layer {layer} is not in the warehouse"))?;
        let down_offset = self.layers[layer_pos].geometry.down_offset;
        let mut selected_set = HashSet::with_capacity(all_unique_ids.len());
        for &id in all_unique_ids {
            let idx = *self
                .lookup
                .get(&(layer, id))
                .ok_or_else(|| format!("layer {layer} has no expert {id}"))?;
            selected_set.insert(idx);
        }
        let mut protected_ram: HashSet<usize> = selected_set.clone();
        let mut table_changes: Vec<(u32, u64)> = Vec::new();
        let mut out_ptrs = vec![0u64; ssd_miss_entries.len()];
        let mut scratch_used = scratch_start;
        let mut needs_sync = false;

        {
            enum SsdPlan {
                Ram {
                    mi: usize,
                    new_idx: usize,
                    promote_slot: Option<usize>,
                    dst_addr: u64,
                },
                VerifyStaging {
                    mi: usize,
                    staging_off: usize,
                    copy_bytes: usize,
                    total_bytes: u64,
                    dst_addr: u64,
                },
                FallbackFile {
                    mi: usize,
                    new_idx: usize,
                    promote_slot: Option<usize>,
                    dst_addr: u64,
                },
            }

            if !self.cfg.dry_run && self.verify_ssd.is_none() {
                let max_part = self
                    .specs
                    .iter()
                    .map(|s| s.up.bytes.max(s.down.bytes))
                    .max()
                    .unwrap_or(PAGE);
                let scratch_bytes = align_up(max_part + 2 * PAGE, PAGE);
                let max_slot = self
                    .layers
                    .iter()
                    .map(|l| l.geometry.slot_stride)
                    .max()
                    .unwrap_or(PAGE);
                let staging_bytes = (8 * max_slot).max(4 << 20);
                self.verify_ssd = Some(VerifySsdReader::new(
                    self.direct_file.as_ref(),
                    self.buffered_file.as_ref(),
                    scratch_bytes,
                    staging_bytes,
                    self.ahead.as_ref().map(|a| Arc::clone(&a.reader)),
                )?);
            }

            let mut plans: Vec<SsdPlan> = Vec::with_capacity(ssd_miss_entries.len());
            let mut jobs: Vec<SsdReadJob> = Vec::with_capacity(ssd_miss_entries.len() * 2);
            let mut verify_staging_used = 0usize;

            for (mi, &(miss_id, promote_ok)) in ssd_miss_entries.iter().enumerate() {
                let new_idx = *self
                    .lookup
                    .get(&(layer, miss_id))
                    .ok_or_else(|| format!("layer {layer} has no expert {miss_id}"))?;
                if let Some(slot) = self.states[new_idx].vram_slot {
                    out_ptrs[mi] = self.layers[layer_pos].slot_addr(slot as usize);
                    continue;
                }

                // Marked resident below, before the read.
                self.loading.push(new_idx);
                let promote_slot: Option<(usize, Option<usize>)> =
                    if let Some(slot) = self.find_free_slot(layer_pos) {
                        Some((slot, None))
                    } else if promote_ok && !self.cfg.freeze_placement {
                        self.choose_vram_victim(layer_pos, &selected_set).and_then(|slot| {
                            let victim_opt = self.layers[layer_pos].owner[slot];
                            match (self.cfg.replace, victim_opt) {
                                (ReplacePolicy::Score, Some(victim)) => {
                                    let victim_key = self.policy_key(victim);
                                    let s_new = &self.states[new_idx];
                                    let post_score =
                                        (s_new.fast + 1.0) + 0.5 * (s_new.slow + 1.0);
                                    let new_key = post_score
                                        / self.specs[new_idx].total_bytes().max(1) as f64;
                                    let victim_has_ram = self.states[victim].ram.is_some();
                                    let hot_enough = if victim_has_ram {
                                        (s_new.fast + s_new.slow) > 0.0
                                    } else {
                                        (s_new.fast + s_new.slow) >= 1.0
                                    };
                                    let min_ratio = if victim_has_ram { 1.0 } else { 1.75 };
                                    if victim_key == 0.0
                                        || (hot_enough && new_key > victim_key * min_ratio)
                                    {
                                        Some((slot, Some(victim)))
                                    } else {
                                        None
                                    }
                                }
                                _ => Some((slot, victim_opt)),
                            }
                        })
                    } else {
                        None
                    };

                let (chosen_slot, dst_addr) = if let Some((slot, victim_opt)) = promote_slot {
                    if let Some(victim) = victim_opt {
                        let victim_id = self.specs[victim].expert;
                        table_changes.push((victim_id, 0));
                        if self.states[victim].ram.is_none() {
                            let need = self.specs[victim].ram_bytes();
                            if let Some(range) =
                                self.allocate_ram(need, &protected_ram, stream)?
                            {
                                if self.cfg.dry_run {
                                    self.stats.d2h_bytes +=
                                        self.specs[victim].total_bytes() as u64;
                                } else {
                                    self.enqueue_d2h_expert(
                                        victim, layer_pos, slot, range, stream,
                                    )?;
                                    if !self.ram.range_is_pinned(range) {
                                        needs_sync = true;
                                    }
                                }
                                self.states[victim].ram = Some(range);
                                protected_ram.insert(victim);
                            }
                        }
                        self.states[victim].vram_slot = None;
                        self.layers[layer_pos].owner[slot] = None;
                    }
                    let slot_addr = self.layers[layer_pos].slot_addr(slot);
                    self.layers[layer_pos].owner[slot] = Some(new_idx);
                    self.states[new_idx].vram_slot = Some(slot as u32);
                    self.ram_victim_only.clear();
                    table_changes.push((miss_id, slot_addr));
                    (Some(slot), slot_addr)
                } else {
                    if scratch_used >= scratch_cap {
                        return Err(format!(
                            "layer {layer}: verify scratch capacity {scratch_cap} exceeded"
                        ));
                    }
                    let dst_addr = scratch_base + (scratch_used * scratch_stride) as u64;
                    scratch_used += 1;
                    (None, dst_addr)
                };

                let spec_ram = self.specs[new_idx].ram_bytes();
                let up_off = self.specs[new_idx].up.file_offset;
                let up_bytes = self.specs[new_idx].up.bytes;
                let down_off_file = self.specs[new_idx].down.file_offset;
                let down_bytes = self.specs[new_idx].down.bytes;
                let ram_down = self.specs[new_idx].ram_down_offset();
                let total_bytes = (up_bytes + down_bytes) as u64;

                let ram_alloc = if spec_ram > 0 {
                    let want_ram_evict = chosen_slot.is_some() || promote_ok;
                    if want_ram_evict {
                        self.allocate_ram(spec_ram, &protected_ram, stream)?
                    } else {
                        self.allocate_ram_evict_both_only(spec_ram, &protected_ram)?
                    }
                } else {
                    None
                };

                if let Some(range) = ram_alloc {
                    self.states[new_idx].ram = Some(range);
                    protected_ram.insert(new_idx);
                    if self.cfg.dry_run {
                        self.stats.ssd_reads += 2;
                        self.stats.ssd_bytes += total_bytes;
                        self.stats.h2d_bytes += total_bytes;
                        out_ptrs[mi] = dst_addr;
                        self.stats.vram_loads += 1;
                    } else {
                        let dst = self
                            .ram
                            .range_ptr_mut(range)
                            .ok_or("warehouse RAM range is not available")?;
                        jobs.push(SsdReadJob {
                            file_offset: up_off,
                            bytes: up_bytes,
                            dst,
                        });
                        jobs.push(SsdReadJob {
                            file_offset: down_off_file,
                            bytes: down_bytes,
                            dst: unsafe { dst.add(ram_down) },
                        });
                        plans.push(SsdPlan::Ram {
                            mi,
                            new_idx,
                            promote_slot: chosen_slot,
                            dst_addr,
                        });
                    }
                } else if self.cfg.dry_run {
                    self.stats.ssd_reads += 2;
                    self.stats.ssd_bytes += total_bytes;
                    self.stats.h2d_bytes += total_bytes;
                    out_ptrs[mi] = dst_addr;
                    self.stats.vram_loads += 1;
                } else {
                    let copy_bytes = down_offset + down_bytes;
                    let aligned_span = align_up(copy_bytes, ALIGN);
                    let staging_cap = self
                        .verify_ssd
                        .as_ref()
                        .map(|v| v.staging.len())
                        .unwrap_or(0);
                    if verify_staging_used + aligned_span <= staging_cap {
                        let staging_off = verify_staging_used;
                        verify_staging_used += aligned_span;
                        let st_ptr = unsafe {
                            self.verify_ssd
                                .as_mut()
                                .unwrap()
                                .staging
                                .as_mut_ptr()
                                .add(staging_off)
                        };
                        jobs.push(SsdReadJob {
                            file_offset: up_off,
                            bytes: up_bytes,
                            dst: st_ptr,
                        });
                        jobs.push(SsdReadJob {
                            file_offset: down_off_file,
                            bytes: down_bytes,
                            dst: unsafe { st_ptr.add(down_offset) },
                        });
                        plans.push(SsdPlan::VerifyStaging {
                            mi,
                            staging_off,
                            copy_bytes,
                            total_bytes,
                            dst_addr,
                        });
                    } else {
                        plans.push(SsdPlan::FallbackFile {
                            mi,
                            new_idx,
                            promote_slot: chosen_slot,
                            dst_addr,
                        });
                    }
                }
            }

            if !jobs.is_empty() {
                let t_ssd = Instant::now();
                let res = self.verify_ssd.as_mut().unwrap().read_batch(jobs)?;
                self.stats.ssd_read_s += t_ssd.elapsed().as_secs_f64();
                self.stats.ssd_reads += res.reads;
                self.stats.ssd_bytes += res.bytes;
                self.stats.buffered_reads += res.buffered_reads;
                if res.direct_fallback {
                    self.stats.direct_io_fallback = true;
                }
            }

            let stream_ref = if !self.cfg.dry_run {
                Some(stream.ok_or("H2D copy requires a GPU stream")?)
            } else {
                None
            };
            for plan in plans {
                match plan {
                    SsdPlan::Ram {
                        mi,
                        new_idx,
                        promote_slot,
                        dst_addr,
                    } => {
                        if let Some(slot) = promote_slot {
                            self.enqueue_h2d_from_ram(new_idx, layer_pos, slot, stream)?;
                        } else {
                            self.enqueue_h2d_from_ram_to_addr(
                                new_idx,
                                dst_addr,
                                down_offset,
                                stream,
                            )?;
                        }
                        out_ptrs[mi] = dst_addr;
                        self.stats.vram_loads += 1;
                    }
                    SsdPlan::VerifyStaging {
                        mi,
                        staging_off,
                        copy_bytes,
                        total_bytes,
                        dst_addr,
                    } => {
                        let src_ptr = unsafe {
                            self.verify_ssd
                                .as_ref()
                                .unwrap()
                                .staging
                                .as_ptr()
                                .add(staging_off)
                        };
                        gpu::memcpy_h2d_async(
                            dst_addr as *mut c_void,
                            src_ptr as *const c_void,
                            copy_bytes,
                            stream_ref,
                        )?;
                        self.stats.h2d_bytes += total_bytes;
                        out_ptrs[mi] = dst_addr;
                        self.stats.vram_loads += 1;
                    }
                    SsdPlan::FallbackFile {
                        mi,
                        new_idx,
                        promote_slot,
                        dst_addr,
                    } => {
                        if let Some(slot) = promote_slot {
                            self.enqueue_h2d_from_file(new_idx, layer_pos, slot, stream)?;
                        } else {
                            self.enqueue_h2d_from_file_to_addr(
                                new_idx,
                                dst_addr,
                                down_offset,
                                stream,
                            )?;
                        }
                        out_ptrs[mi] = dst_addr;
                        self.stats.vram_loads += 1;
                    }
                }
            }
        }

        if !table_changes.is_empty() {
            self.queue_table_changes(layer_pos, &table_changes, stream)?;
        }
        if !self.cfg.dry_run && (self.staging_busy || needs_sync) {
            if let Some(stream) = stream {
                stream.sync()?;
            }
            self.staging_busy = false;
        }
        Ok(out_ptrs)
    }

    fn ensure_experts_impl(
        &mut self,
        layer: u32,
        ids: &[u32],
        stream: Option<&GpuStream>,
        observe: bool,
        record_stats: bool,
        sync_after: bool,
    ) -> Result<bool, String> {
        let done =
            self.try_ensure_experts_impl(layer, ids, stream, observe, record_stats, sync_after);
        if done.is_err() {
            self.recover_failed_load(layer, stream);
        }
        done
    }

    fn try_ensure_experts_impl(
        &mut self,
        layer: u32,
        ids: &[u32],
        stream: Option<&GpuStream>,
        observe: bool,
        record_stats: bool,
        sync_after: bool,
    ) -> Result<bool, String> {
        if !self.cfg.dry_run && stream.is_none() {
            return Err("ensure_experts requires a GPU stream".into());
        }
        self.clock = self.clock.wrapping_add(1);
        let layer_pos = self
            .layer_pos
            .get(&layer)
            .copied()
            .ok_or_else(|| format!("layer {layer} is not in the warehouse"))?;
        let mut selected = Vec::with_capacity(ids.len());
        let mut seen = HashSet::new();
        for &id in ids {
            let idx = *self
                .lookup
                .get(&(layer, id))
                .ok_or_else(|| format!("layer {layer} has no expert {id}"))?;
            if !seen.insert(idx) {
                return Err(format!("layer {layer} selection repeats expert {id}"));
            }
            selected.push(idx);
        }
        if selected.len() > self.layers[layer_pos].slot_capacity {
            return Err(format!(
                "layer {layer}: selected {} experts but only {} VRAM slots",
                selected.len(),
                self.layers[layer_pos].slot_capacity
            ));
        }
        if observe {
            if self.deferred_observe.is_some() {
                let resident: Vec<bool> = selected
                    .iter()
                    .map(|&idx| self.states[idx].vram_slot.is_some())
                    .collect();
                let token = self.deferred_token;
                if let Some(buf) = self.deferred_observe.as_mut() {
                    buf.push(DeferredObservation {
                        token,
                        selected: selected.clone(),
                        resident,
                    });
                }
            } else {
                self.note_selected(&selected);
            }
        }
        // Fast path: every selected expert is already in VRAM.  There
        // is no copy, eviction, table update or stream work for this layer;
        // return before allocating the victim-protection sets and before any
        // synchronization.
        if selected
            .iter()
            .all(|&idx| self.states[idx].vram_slot.is_some())
        {
            if record_stats {
                self.stats.vram_hits += selected.len() as u64;
                self.stats.ensure_calls += 1;
            }
            if self.cfg.cpu_copies {
                self.try_allocate_cpu_copies(8)?;
            }
            return Ok(false);
        }
        let selected_set: HashSet<usize> = selected.iter().copied().collect();
        let mut protected_ram: HashSet<usize> = selected_set.clone();
        let mut queued_gpu_work = false;

        // Many SSD misses, as in a prompt chunk or a refill: read them
        // together.  What RAM has no room for is read one by one below.
        let cold: Vec<usize> = selected
            .iter()
            .copied()
            .filter(|&i| {
                let st = &self.states[i];
                st.vram_slot.is_none() && st.ram.is_none() && self.specs[i].ram_bytes() > 0
            })
            .collect();
        if cold.len() > 1 && !self.cfg.dry_run {
            if let Some(stream) = stream {
                // Copies may still be reading the ranges freed here.
                stream.sync()?;
            }
            for part in cold.chunks(BULK_EXPERTS) {
                let mut loads = Vec::with_capacity(part.len());
                for &idx in part {
                    let need = self.specs[idx].ram_bytes();
                    match self.allocate_ram(need, &protected_ram, stream)? {
                        Some(range) => loads.push((idx, range)),
                        None => break,
                    }
                }
                self.read_experts_into_ram(loads)?;
            }
        }

        for &new_idx in &selected {
            if self.states[new_idx].vram_slot.is_some() {
                if record_stats {
                    self.stats.vram_hits += 1;
                }
                continue;
            }
            // Every non-resident selection either copies an expert or updates
            // a layer table below, so the stream must be drained before the
            // host reuses the staging buffer or publishes the new addresses.
            queued_gpu_work = true;
            let (slot, victim_opt) = if let Some(slot) = self.find_free_slot(layer_pos) {
                (slot, None)
            } else {
                let slot = self.choose_vram_victim(layer_pos, &selected_set).ok_or_else(|| {
                    if self.cfg.freeze_placement {
                        format!(
                            "layer {layer}: placement is frozen and all {} VRAM slots are occupied",
                            self.layers[layer_pos].slot_capacity
                        )
                    } else {
                        format!(
                            "layer {layer}: no evictable VRAM slot (capacity {})",
                            self.layers[layer_pos].slot_capacity
                        )
                    }
                })?;
                (slot, self.layers[layer_pos].owner[slot])
            };
            let mut table_changes: Vec<(u32, u64)> = Vec::new();
            if let Some(victim) = victim_opt {
                let victim_id = self.specs[victim].expert;
                table_changes.push((victim_id, 0));
                // Preserve the victim in RAM if it is not there already and
                // RAM can make room for it.  Do not evict the new expert's RAM
                // copy or any other selected expert's copy.
                if self.states[victim].ram.is_none() {
                    let need = self.specs[victim].ram_bytes();
                    if let Some(range) = self.allocate_ram(need, &protected_ram, stream)? {
                        if self.cfg.dry_run {
                            self.stats.d2h_bytes += self.specs[victim].total_bytes() as u64;
                        } else {
                            self.enqueue_d2h_expert(victim, layer_pos, slot, range, stream)?;
                        }
                        self.states[victim].ram = Some(range);
                        protected_ram.insert(victim);
                    }
                }
                self.states[victim].vram_slot = None;
                self.layers[layer_pos].owner[slot] = None;
            }

            let spec_ram = self.specs[new_idx].ram_bytes();
            let total_bytes = self.specs[new_idx].total_bytes() as u64;
            let mut ram_source = self.states[new_idx].ram;
            if ram_source.is_none() && spec_ram > 0 {
                if let Some(range) =
                    self.allocate_ram(spec_ram, &protected_ram, stream)?
                {
                    if self.cfg.dry_run {
                        self.stats.ssd_reads += 2;
                        self.stats.ssd_bytes += total_bytes;
                    } else {
                        self.read_expert_into_ram(new_idx, range, stream)?;
                    }
                    self.states[new_idx].ram = Some(range);
                    protected_ram.insert(new_idx);
                    ram_source = Some(range);
                }
            }
            if self.cfg.dry_run {
                if ram_source.is_none() {
                    self.stats.ssd_reads += 2;
                    self.stats.ssd_bytes += total_bytes;
                }
                self.stats.h2d_bytes += total_bytes;
            } else if ram_source.is_some() {
                self.enqueue_h2d_from_ram(new_idx, layer_pos, slot, stream)?;
            } else {
                self.enqueue_h2d_from_file(new_idx, layer_pos, slot, stream)?;
            }
            let slot_addr = self.layers[layer_pos].slot_addr(slot);
            self.layers[layer_pos].owner[slot] = Some(new_idx);
            self.states[new_idx].vram_slot = Some(slot as u32);
            self.ram_victim_only.clear();
            table_changes.push((self.specs[new_idx].expert, slot_addr));
            self.queue_table_changes(layer_pos, &table_changes, stream)?;
            if record_stats {
                self.stats.vram_loads += 1;
            }
        }

        if self.cfg.cpu_copies {
            self.try_allocate_cpu_copies(8)?;
        }
        if !self.cfg.dry_run {
            let staging_pending = self.staging_busy;
            let need_sync = staging_pending || (queued_gpu_work && sync_after);
            if need_sync {
                if let Some(stream) = stream {
                    // A layer whose selected experts are all resident
                    // queues no GPU work here.  Synchronizing anyway forced the
                    // host to wait for attention and router kernels on every MoE
                    // layer even when the router result was already available.
                    stream.sync()?;
                }
            }
            if need_sync || !staging_pending {
                // With no staged copy pending, a caller that queues compute
                // on the same stream needs no host wait: stream order already
                // places the expert kernels after the copies and table updates.
                self.staging_busy = false;
            }
        }
        if record_stats {
            self.stats.ensure_calls += 1;
        }
        Ok(queued_gpu_work)
    }

    /// Split ensure: make every selected expert resident in RAM and
    /// only the choices marked in `gpu_mask` resident in VRAM.  The VRAM
    /// loads, evictions and table updates are queued on `stream` (normally a
    /// dedicated copy stream); this method never synchronizes the model's
    /// compute stream.  All selected experts' RAM and CPU copies are protected
    /// from eviction until the next ensure call, so CPU workers can read them
    /// while the GPU works.
    pub fn ensure_experts_overlap(
        &mut self,
        layer: u32,
        ids: &[u32],
        gpu_mask: u64,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        let done = self.try_ensure_experts_overlap(layer, ids, gpu_mask, stream);
        if done.is_err() {
            self.recover_failed_load(layer, stream);
        }
        done
    }

    fn try_ensure_experts_overlap(
        &mut self,
        layer: u32,
        ids: &[u32],
        gpu_mask: u64,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        if ids.is_empty() || ids.len() > 64 {
            return Err(format!(
                "ensure_experts_overlap requires 1..=64 selected experts, got {}",
                ids.len()
            ));
        }
        let all_bits = if ids.len() == 64 {
            u64::MAX
        } else {
            (1u64 << ids.len()) - 1
        };
        if gpu_mask & !all_bits != 0 {
            return Err(format!(
                "ensure_experts_overlap gpu_mask {gpu_mask:#x} exceeds {} selected experts",
                ids.len()
            ));
        }
        if !self.cfg.dry_run && stream.is_none() {
            return Err("ensure_experts_overlap requires a GPU stream".into());
        }
        self.clock = self.clock.wrapping_add(1);
        let layer_pos = self
            .layer_pos
            .get(&layer)
            .copied()
            .ok_or_else(|| format!("layer {layer} is not in the warehouse"))?;
        let mut selected = Vec::with_capacity(ids.len());
        let mut seen = HashSet::new();
        for &id in ids {
            let idx = *self
                .lookup
                .get(&(layer, id))
                .ok_or_else(|| format!("layer {layer} has no expert {id}"))?;
            if !seen.insert(idx) {
                return Err(format!("layer {layer} selection repeats expert {id}"));
            }
            selected.push(idx);
        }
        let gpu_count = gpu_mask.count_ones() as usize;
        if gpu_count > self.layers[layer_pos].slot_capacity {
            return Err(format!(
                "layer {layer}: GPU selection {} experts but only {} VRAM slots",
                gpu_count, self.layers[layer_pos].slot_capacity
            ));
        }
        self.note_selected(&selected);
        let selected_set: HashSet<usize> = selected.iter().copied().collect();
        let mut protected_ram: HashSet<usize> = selected_set.clone();
        let vram_protected: HashSet<usize> = selected
            .iter()
            .enumerate()
            .filter(|(choice, _)| (gpu_mask >> choice) & 1u64 != 0)
            .map(|(_, idx)| *idx)
            .collect();
        let stream_ref = stream;

        // Make the RAM source available for every selected expert first.
        // CPU choices never need a VRAM slot, but PCIe and GPU choices will
        // later copy from these RAM ranges.
        for &idx in &selected {
            if self.states[idx].ram.is_some() {
                continue;
            }
            let need = self.specs[idx].ram_bytes();
            if self.cfg.dry_run {
                self.states[idx].ram = self.allocate_ram(need, &protected_ram, stream_ref)?;
                if self.states[idx].ram.is_some() {
                    self.stats.ssd_reads += 2;
                    self.stats.ssd_bytes += self.specs[idx].total_bytes() as u64;
                }
                continue;
            }
            let Some(range) = self.allocate_ram(need, &protected_ram, stream_ref)? else {
                return Err(format!(
                    "layer {layer} expert {}: no RAM room for selected expert",
                    self.specs[idx].expert
                ));
            };
            self.read_expert_into_ram(idx, range, stream_ref)?;
            self.states[idx].ram = Some(range);
            protected_ram.insert(idx);
        }

        // Load only the GPU/PCIe subset into VRAM.  All selected experts in
        // VRAM stay protected from LRU eviction for the whole layer.
        let mut table_changes: Vec<(u32, u64)> = Vec::new();
        for (choice, &idx) in selected.iter().enumerate() {
            if (gpu_mask >> choice) & 1u64 == 0 {
                continue;
            }
            if self.states[idx].vram_slot.is_some() {
                self.stats.vram_hits += 1;
                continue;
            }
            let (slot, victim_opt) = if let Some(slot) = self.find_free_slot(layer_pos) {
                (slot, None)
            } else {
                let slot = self.choose_vram_victim(layer_pos, &vram_protected).ok_or_else(|| {
                    if self.cfg.freeze_placement {
                        format!(
                            "layer {layer}: placement is frozen and all {} VRAM slots are occupied",
                            self.layers[layer_pos].slot_capacity
                            )
                        } else {
                            format!(
                            "layer {layer}: no evictable VRAM slot (capacity {})",
                            self.layers[layer_pos].slot_capacity
                        )
                    }
                })?;
                (slot, self.layers[layer_pos].owner[slot])
            };
            if let Some(victim) = victim_opt {
                let victim_id = self.specs[victim].expert;
                table_changes.push((victim_id, 0));
                if self.states[victim].ram.is_none() {
                    let need = self.specs[victim].ram_bytes();
                    if let Some(range) = self.allocate_ram(need, &protected_ram, stream_ref)? {
                        if self.cfg.dry_run {
                            self.stats.d2h_bytes += self.specs[victim].total_bytes() as u64;
                        } else {
                            self.enqueue_d2h_expert(victim, layer_pos, slot, range, stream_ref)?;
                        }
                        self.states[victim].ram = Some(range);
                        protected_ram.insert(victim);
                    }
                }
                self.states[victim].vram_slot = None;
                self.layers[layer_pos].owner[slot] = None;
            }
            if self.cfg.dry_run {
                self.stats.h2d_bytes += self.specs[idx].total_bytes() as u64;
            } else {
                self.enqueue_h2d_from_ram(idx, layer_pos, slot, stream_ref)?;
            }
            let slot_addr = self.layers[layer_pos].slot_addr(slot);
            self.layers[layer_pos].owner[slot] = Some(idx);
            self.states[idx].vram_slot = Some(slot as u32);
            self.ram_victim_only.clear();
            table_changes.push((self.specs[idx].expert, slot_addr));
            // Queue this expert's changes now so table updates follow the
            // matching H2D on the copy stream.
            let changes = std::mem::take(&mut table_changes);
            self.queue_table_changes(layer_pos, &changes, stream_ref)?;
            self.stats.vram_loads += 1;
        }
        if self.cfg.cpu_copies {
            self.try_allocate_cpu_copies(8)?;
        }
        self.stats.ensure_calls += 1;
        Ok(())
    }

    fn mem_available_bytes() -> Option<u64> {
        let info = crate::platform::memory_info();
        if info.total_bytes == 0 {
            None
        } else {
            Some(info.available_bytes)
        }
    }

    #[cfg(target_os = "linux")]
    fn psi_some_avg10() -> Option<f64> {
        let text = std::fs::read_to_string("/proc/pressure/memory").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("some ") {
                for field in rest.split_whitespace() {
                    if let Some(v) = field.strip_prefix("avg10=") {
                        return v.parse::<f64>().ok();
                    }
                }
            }
        }
        None
    }

    #[cfg(not(target_os = "linux"))]
    fn psi_some_avg10() -> Option<f64> {
        None
    }

    /// Evict least-recently-used RAM experts when the OS reports low available
    /// memory or rising memory pressure.  Windows has no PSI, so only the
    /// available-memory threshold applies there.  This must be called between
    /// tokens (or after the stream has been synchronized), not while a copy is
    /// in flight.
    pub fn apply_memory_pressure(&mut self) -> Result<Option<PressureReport>, String> {
        let available_before = Self::mem_available_bytes();
        let psi_before = Self::psi_some_avg10();
        let low = available_before.is_some_and(|a| a < self.cfg.ram_low_water_bytes);
        let psi_high = psi_before.is_some_and(|p| p > self.cfg.psi_some_limit_pct);
        if !low && !psi_high {
            return Ok(None);
        }
        if self.states.iter().all(|s| s.ram.is_none() && s.cpu_copy.is_none()) {
            return Ok(None);
        }
        self.stats.pressure_runs += 1;
        let empty = HashSet::new();
        let mut evicted_experts = 0u64;
        let mut evicted_cpu_copies = 0u64;
        let mut freed = 0u64;
        // Pressure is a start condition only.  The stop condition is the
        // available-memory target: `some avg10` decays over about ten seconds,
        // and using it to continue would keep evicting host RAM long after
        // available memory recovered.  Pinned chunks are returned only when a
        // whole chunk is empty, so evict one coldest chunk at a time when
        // pinned RAM is active instead of punching holes across every chunk.
        if self.ram.pinned_active {
            let use_lru = matches!(self.cfg.replace, ReplacePolicy::Lru);
            let n_chunks = self.ram.chunks.len();
            for _ in 0..n_chunks {
                let avail_now = Self::mem_available_bytes().unwrap_or(0);
                if avail_now >= self.cfg.ram_target_bytes {
                    break;
                }
                let mut chunk_has_any = vec![false; n_chunks];
                let mut chunk_ram_only = vec![0usize; n_chunks];
                let mut chunk_cost = vec![0.0f64; n_chunks];
                for (i, st) in self.states.iter().enumerate() {
                    if let Some(r) = st.cpu_copy {
                        if r.chunk < n_chunks {
                            chunk_has_any[r.chunk] = true;
                        }
                    }
                    if let Some(r) = st.ram {
                        if r.chunk < n_chunks {
                            chunk_has_any[r.chunk] = true;
                            if st.vram_slot.is_none() {
                                chunk_ram_only[r.chunk] += 1;
                                let cost = if use_lru {
                                    st.last_use as f64
                                } else {
                                    self.policy_key(i)
                                };
                                chunk_cost[r.chunk] += cost;
                            }
                        }
                    }
                }
                let mut best_chunk: Option<usize> = None;
                for c in 0..n_chunks {
                    if !chunk_has_any[c] {
                        continue;
                    }
                    let better = match best_chunk {
                        None => true,
                        Some(b) => {
                            chunk_cost[c] < chunk_cost[b]
                                || (chunk_cost[c] == chunk_cost[b]
                                    && chunk_ram_only[c] < chunk_ram_only[b])
                        }
                    };
                    if better {
                        best_chunk = Some(c);
                    }
                }
                let Some(victim_chunk) = best_chunk else {
                    break;
                };
                for idx in 0..self.states.len() {
                    if self.states[idx]
                        .cpu_copy
                        .is_some_and(|r| r.chunk == victim_chunk)
                    {
                        freed += self.evict_ram_entry(idx, true);
                        evicted_cpu_copies += 1;
                    }
                    if self.states[idx]
                        .ram
                        .is_some_and(|r| r.chunk == victim_chunk)
                    {
                        freed += self.evict_ram_entry(idx, false);
                        evicted_experts += 1;
                    }
                }
                self.stats.trimmed_chunks += self.ram.trim_empty_chunks() as u64;
            }
            // Prevent immediate `HostPinnedBuf::alloc` -> pressure-trim
            // ping-pong by clamping the pinned arena limit to the surviving
            // chunk capacity.
            let min_cap = RAM_CHUNK_BYTES as u64;
            self.ram.limit = self.ram.limit.min(self.ram.capacity.max(min_cap));
            self.ram_victim_both.clear();
            self.ram_victim_only.clear();
        } else {
            let max_rounds = self.specs.len().max(1);
            for _ in 0..max_rounds {
                let avail_now = Self::mem_available_bytes().unwrap_or(0);
                if avail_now >= self.cfg.ram_target_bytes {
                    break;
                }
                let Some((idx, cpu)) = self.choose_ram_victim(&empty) else {
                    break;
                };
                freed += self.evict_ram_entry(idx, cpu);
                if cpu {
                    evicted_cpu_copies += 1;
                } else {
                    evicted_experts += 1;
                }
                self.stats.trimmed_chunks += self.ram.trim_empty_chunks() as u64;
            }
        }
        let trimmed = self.ram.trim_empty_chunks() as u64;
        self.stats.trimmed_chunks += trimmed;
        let available_after = Self::mem_available_bytes();
        let psi_after = Self::psi_some_avg10();
        Ok(Some(PressureReport {
            available_before,
            available_after,
            psi_before,
            psi_after,
            evicted_experts,
            evicted_cpu_copies,
            freed_bytes: freed,
            trimmed_chunks: trimmed,
        }))
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn make_spec(layer: u32, expert: u32, up: usize, down: usize, copy: usize) -> ExpertSpec {
        ExpertSpec {
            layer,
            expert,
            up: ExpertPart {
                file_offset: 0,
                bytes: up,
            },
            down: ExpertPart {
                file_offset: 0,
                bytes: down,
            },
            cpu_copy_bytes: copy,
        }
    }

    fn small_model(ram_limit: u64) -> ExpertWarehouse {
        let mut specs = Vec::new();
        for layer in 0..2u32 {
            for expert in 0..8u32 {
                specs.push(make_spec(layer, expert, 1 << 20, 1 << 20, 1 << 20));
            }
        }
        let layers = vec![
            LayerConfig { layer: 0, slot_capacity: 4 },
            LayerConfig { layer: 1, slot_capacity: 4 },
        ];
        ExpertWarehouse::new(
            None,
            specs,
            layers,
            WarehouseConfig::dry_run(ram_limit),
            None,
        )
        .unwrap()
    }

    #[test]
    fn prompt_observation_advances_clock_and_counts() {
        let mut wh = small_model(0);
        let before = wh.clock;
        wh.ensure_experts_prompt(0, &[2, 5], None).unwrap();
        for expert in [2u32, 5u32] {
            let idx = *wh.lookup.get(&(0, expert)).unwrap();
            assert_eq!(wh.states[idx].use_count, 0);
            assert_eq!(wh.states[idx].fast, 0.0);
        }
        wh.observe_selection_ids(0, &[2, 5]);
        assert_eq!(wh.clock, before + 2);
        for expert in [2u32, 5u32] {
            let idx = *wh.lookup.get(&(0, expert)).unwrap();
            assert_eq!(wh.states[idx].use_count, 1);
            assert_eq!(wh.states[idx].last_use, before + 2);
            assert_eq!(wh.states[idx].fast, 1.0);
            assert_eq!(wh.states[idx].slow, 1.0);
        }
    }

    #[test]
    fn ssd_spill_reports_bytes_beyond_vram_and_ram() {
        let wh = small_model(0);
        assert_eq!(wh.ssd_spill_bytes(), 16 * 1024 * 1024);
        let roomy = small_model(32 * 1024 * 1024);
        assert_eq!(roomy.ssd_spill_bytes(), 0);
    }

    #[test]
    fn deferred_refill_queues_only_positive_missing_targets() {
        let mut wh = small_model(0);
        let idx0 = *wh.lookup.get(&(0, 0)).unwrap();
        wh.states[idx0].fast = 1.0;
        let plan = wh.begin_prompt_refill(None).unwrap();
        assert_eq!(plan.vram_targets, 8);
        assert_eq!(plan.vram_missing, 8);
        // Layer 0's plan takes expert 0 plus three zero-score fillers; only
        // the positive-score expert is worth loading immediately.
        assert_eq!(plan.vram_pending, 1);
        assert_eq!(plan.ram_order, wh.specs.len());
        assert_eq!(wh.prompt_vram_pending.front().copied(), Some((0, 0)));
        assert_eq!(wh.prompt_ram_next, 0);
    }

    #[test]
    fn deferred_refill_skips_cold_targets_and_loads_hot_ones() {
        let mut wh = small_model(0);
        for (expert, score) in [(0u32, 10.0), (1, 8.0), (2, 6.0), (3, 4.0)] {
            let idx = *wh.lookup.get(&(0, expert)).unwrap();
            wh.states[idx].fast = score;
        }
        wh.begin_prompt_refill(None).unwrap();
        for expert in 4..8u32 {
            let idx = *wh.lookup.get(&(0, expert)).unwrap();
            wh.states[idx].fast = 100.0 + expert as f64;
        }
        wh.ensure_experts_impl(0, &[4, 5, 6, 7], None, false, false, false)
            .unwrap();

        // Expert 0 (score 10) is colder than the worst resident (score 104),
        // so the refill drops it.  Expert 1 is hotter, so it is loaded.
        let idx1 = *wh.lookup.get(&(0, 1)).unwrap();
        wh.states[idx1].fast = 500.0;
        let progress = wh.prompt_refill_step(None, 1, 0, None).unwrap();
        assert_eq!(progress.vram_loaded, 1);
        assert_eq!(progress.vram_skipped, 1);
        assert_eq!(progress.vram_left, 2);
        assert!(wh.states[idx1].vram_slot.is_some());
    }

    #[test]
    fn deferred_observation_keeps_only_accepted_tokens_in_token_order() {
        for accepted in 1..=2usize {
            let mut wh = small_model(0);
            wh.begin_deferred_observe();
            // Same layer-major, token-minor order as forward_verify.
            for layer in 0..2u32 {
                for token in 0..2usize {
                    wh.set_deferred_token(token);
                    wh.ensure_experts(layer, &[token as u32], None).unwrap();
                }
            }
            wh.apply_deferred_observe_tokens(accepted, 2).unwrap();
            assert_eq!(wh.token_clock, accepted as u64);
            for layer in 0..2u32 {
                for token in 0..2usize {
                    let idx = *wh.lookup.get(&(layer, token as u32)).unwrap();
                    let expected = if token < accepted { 1 } else { 0 };
                    assert_eq!(wh.states[idx].use_count, expected);
                    assert_eq!(wh.states[idx].fast, expected as f64);
                }
            }
        }
    }

    #[test]
    fn pressure_thresholds_keep_four_gib_free() {
        assert_eq!(default_ram_pressure_thresholds(), (4 * GIB, 5 * GIB));
    }

    #[test]
    fn dry_ram_limit_and_vram_eviction() {
        let limit = 8 * (1 << 20);
        let mut wh = small_model(limit);
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u32
        };
        for _ in 0..200 {
            for layer in 0..2u32 {
                let mut ids = Vec::new();
                while ids.len() < 4 {
                    let id = next() % 8;
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
                wh.ensure_experts(layer, &ids, None).unwrap();
                for id in ids {
                    assert_eq!(wh.is_vram_resident(layer, id), Some(true));
                }
                let st = wh.status();
                assert!(
                    st.ram_live_bytes <= limit,
                    "RAM live {} > limit {}",
                    st.ram_live_bytes,
                    limit
                );
            }
        }
        let st = wh.status();
        for l in &st.layers {
            assert!(l.vram <= 4);
            assert_eq!(l.total, 8);
            assert_eq!(l.ram + l.vram - l.ram_also_vram + l.ssd_only, l.total);
        }
    }

    #[test]
    fn ram_store_limit_trim_and_reuse() {
        let limit = 4 * (1 << 20) as u64;
        let mut ram = RamStore::new(limit, false, false);
        let a = ram.try_allocate(1 << 20).unwrap().unwrap();
        let b = ram.try_allocate(1 << 20).unwrap().unwrap();
        assert!(ram.try_allocate(3 << 20).unwrap().is_none());
        ram.free(a);
        ram.free(b);
        assert_eq!(ram.live_bytes(), 0);
        assert_eq!(ram.capacity_bytes(), limit);
        assert_eq!(ram.trim_empty_chunks(), 1);
        assert_eq!(ram.capacity_bytes(), 0);
        let c = ram.try_allocate(1 << 20).unwrap().unwrap();
        assert_eq!(c.len, 1 << 20);
        ram.free(c);
    }

    #[test]
    fn dry_cpu_copies_and_pressure_priority() {
        let mut specs = Vec::new();
        for layer in 0..1u32 {
            for expert in 0..4u32 {
                specs.push(make_spec(layer, expert, 1 << 20, 1 << 20, 1 << 20));
            }
        }
        let layers = vec![LayerConfig { layer: 0, slot_capacity: 2 }];
        let mut cfg = WarehouseConfig::dry_run(10 * (1 << 20));
        cfg.ram_low_water_bytes = u64::MAX / 4;
        cfg.ram_target_bytes = u64::MAX / 2;
        let mut wh = ExpertWarehouse::new(None, specs, layers, cfg, None).unwrap();
        for e in 0..4 {
            wh.ensure_experts(0, &[e], None).unwrap();
        }
        // All four experts fit in RAM (8 MiB), leaving 2 MiB for two 1 MiB
        // CPU copies.  The copies are allocated on the next ensure call.
        wh.ensure_experts(0, &[0], None).unwrap();
        let st = wh.status();
        assert_eq!(st.layers[0].ram_also_vram + st.layers[0].ram_only, 4);
        assert!(
            st.layers[0].cpu_copies >= 1,
            "expected at least one CPU copy, got {}",
            st.layers[0].cpu_copies
        );
        let before = wh.status();
        let report = wh.apply_memory_pressure().unwrap();
        assert!(report.is_some(), "test thresholds should force pressure");
        let after = wh.status();
        assert!(
            after.layers[0].cpu_copies < before.layers[0].cpu_copies
                || after.ram_live_bytes < before.ram_live_bytes
        );
    }

    #[test]
    fn dry_full_model_28gib_all_experts_fit() {
        const LAYERS: u32 = 28;
        const EXPERTS: u32 = 512;
        let mut specs = Vec::new();
        for layer in 0..LAYERS {
            for expert in 0..EXPERTS {
                specs.push(make_spec(layer, expert, 1_000_000, 1_000_000, 1_800_000));
            }
        }
        let layers: Vec<LayerConfig> = (0..LAYERS)
            .map(|layer| LayerConfig {
                layer,
                slot_capacity: 212,
            })
            .collect();
        let limit = 28 * GIB;
        let mut wh = ExpertWarehouse::new(
            None,
            specs,
            layers,
            WarehouseConfig::dry_run(limit),
            None,
        )
        .unwrap();
        for layer in 0..LAYERS {
            for expert in 0..EXPERTS {
                wh.ensure_experts(layer, &[expert], None).unwrap();
            }
        }
        let st = wh.status();
        assert!(
            st.ram_live_bytes <= limit,
            "RAM live {} > limit {}",
            st.ram_live_bytes,
            limit
        );
        assert_eq!(st.layers.iter().map(|l| l.ssd_only).sum::<usize>(), 0);
        let ssd_before = st.stats.ssd_reads;
        let d2h_before = st.stats.d2h_bytes;
        for layer in 0..LAYERS {
            wh.ensure_experts(layer, &[511, 0, 255, 128], None).unwrap();
        }
        let after = wh.status();
        assert_eq!(after.stats.ssd_reads, ssd_before);
        assert_eq!(after.stats.d2h_bytes, d2h_before);
        assert_eq!(after.layers.iter().map(|l| l.ssd_only).sum::<usize>(), 0);
    }

    #[test]
    fn counts_roundtrip_and_fingerprint_mismatch() {
        let specs: Vec<ExpertSpec> = (0..2u32)
            .flat_map(|layer| {
                (0..4u32).map(move |expert| make_spec(layer, expert, 1 << 20, 1 << 20, 1 << 20))
            })
            .collect();
        let layers = vec![
            LayerConfig { layer: 0, slot_capacity: 2 },
            LayerConfig { layer: 1, slot_capacity: 2 },
        ];
        let mut wh = ExpertWarehouse::new(
            None,
            specs.clone(),
            layers.clone(),
            WarehouseConfig::dry_run(0),
            None,
        )
        .unwrap();
        // states[0] is layer 0 expert 0; states[5] is layer 1 expert 1.
        wh.states[0].fast = 3.5;
        wh.states[0].slow = 1.25;
        wh.states[5].fast = 0.5;
        wh.states[5].slow = 2.0;
        let json = wh.counts_json();
        let mut wh2 = ExpertWarehouse::new(
            None,
            specs,
            layers,
            WarehouseConfig::dry_run(0),
            None,
        )
        .unwrap();
        assert_eq!(wh2.load_counts_from_json(&json, true).unwrap(), 2);
        assert_eq!(wh2.states[0].fast, 3.5);
        assert_eq!(wh2.states[0].slow, 1.25);
        assert_eq!(wh2.states[5].fast, 0.5);
        assert_eq!(wh2.states[5].slow, 2.0);

        // Reloaded counts become an aged prior for later saves, while the
        // online window starts at zero.
        wh2.capture_prior_counts();
        wh2.reset_conversation_counts();
        wh2.states[0].fast = 1.0;
        wh2.token_clock = 64;
        let merged = wh2.counts_json();
        assert!((merged["fast"][0][0].as_f64().unwrap() - 2.75).abs() < 1e-9);
        assert!((merged["slow"][0][0].as_f64().unwrap() - 1.25 * 2f64.powf(-64.0 / 600.0)).abs() < 1e-9);

        let mut bad = json;
        bad["fingerprint"] = serde_json::Value::String("0000000000000000".into());
        assert!(wh2.load_counts_from_json(&bad, true).is_err());
    }

    #[test]
    fn decay_halves_fast_and_slow_clocks() {
        let mut wh = small_model(0);
        wh.states[0].fast = 8.0;
        wh.states[0].slow = 8.0;
        wh.token_clock = 63;
        wh.begin_token();
        assert_eq!(wh.token_clock, 64);
        assert_eq!(wh.states[0].fast, 8.0);
        wh.end_token();
        assert_eq!(wh.states[0].fast, 4.0);
        assert_eq!(wh.states[0].slow, 8.0);
        wh.token_clock = 599;
        wh.begin_token();
        assert_eq!(wh.token_clock, 600);
        wh.end_token();
        assert_eq!(wh.states[0].fast, 4.0);
        assert_eq!(wh.states[0].slow, 4.0);
    }

    #[test]
    fn lru_ranks_put_best_score_first_and_default_is_score() {
        assert_eq!(ReplacePolicy::default(), ReplacePolicy::Score);
        let mut wh = small_model(0);
        wh.states[0].fast = 1.0;
        wh.states[1].fast = 3.0;
        wh.states[2].fast = 2.0;
        let order = wh.expert_order();
        wh.set_lru_ranks(&order);
        let n = wh.states.len() as u64;
        assert_eq!(wh.states[order[0]].last_use, n);
        assert_eq!(wh.states[order[n as usize - 1]].last_use, 1);
        assert!(wh.states[order[0]].last_use > wh.states[order[1]].last_use);
    }

    #[test]
    fn vram_plan_uses_scores_before_count_reset() {
        let mut wh = small_model(0);
        let idx0 = *wh.lookup.get(&(0, 0)).unwrap();
        let idx7 = *wh.lookup.get(&(0, 7)).unwrap();
        wh.states[idx0].fast = 1.0;
        wh.states[idx7].fast = 10.0;
        let plan = wh.vram_plan();
        assert_eq!(plan[0].len(), 4);
        assert_eq!(plan[0][0], 7, "highest-score expert (not first id) must lead");
        assert!(plan[0].contains(&0));
    }

    #[test]
    fn score_evicts_lowest_score_per_byte_and_freeze_refuses() {
        let specs: Vec<ExpertSpec> = (0..3u32)
            .map(|expert| make_spec(0, expert, 1 << 20, 1 << 20, 1 << 20))
            .collect();
        let layers = vec![LayerConfig { layer: 0, slot_capacity: 2 }];
        let mut cfg = WarehouseConfig::dry_run(0);
        cfg.replace = ReplacePolicy::Score;
        let mut wh = ExpertWarehouse::new(None, specs.clone(), layers.clone(), cfg, None)
            .unwrap();
        wh.ensure_experts(0, &[0, 1], None).unwrap();
        wh.states[0].fast = 1.0;
        wh.states[0].slow = 0.0;
        wh.states[1].fast = 10.0;
        wh.states[1].slow = 0.0;
        wh.ensure_experts(0, &[2], None).unwrap();
        assert!(wh.states[0].vram_slot.is_none());
        assert!(wh.states[1].vram_slot.is_some());
        assert!(wh.states[2].vram_slot.is_some());

        let mut freeze = WarehouseConfig::dry_run(0);
        freeze.freeze_placement = true;
        let mut wh = ExpertWarehouse::new(None, specs, layers, freeze, None).unwrap();
        wh.ensure_experts(0, &[0, 1], None).unwrap();
        let err = wh.ensure_experts(0, &[2], None).unwrap_err();
        assert!(err.contains("frozen"), "{err}");
    }

    /// CPU marks, slot owners, pointer tables and RAM accounting must agree.
    /// With a stream the table on the GPU is read back too.
    fn assert_consistent(wh: &ExpertWarehouse, stream: Option<&GpuStream>) {
        for (pos, l) in wh.layers.iter().enumerate() {
            let mut table = vec![0u64; l.table_host.len()];
            let mut owner = vec![None; l.owner.len()];
            for (i, st) in wh.states.iter().enumerate() {
                if wh.layer_pos[&wh.specs[i].layer] != pos {
                    continue;
                }
                if let Some(slot) = st.vram_slot {
                    table[wh.specs[i].expert as usize] = l.slot_addr(slot as usize);
                    owner[slot as usize] = Some(i);
                }
            }
            assert_eq!(l.owner, owner);
            assert_eq!(l.table_host, table);
            if let Some(dev) = l.table_dev.as_ref() {
                assert_eq!(dev.to_vec(stream).unwrap(), table);
            }
        }
        let held: u64 = wh
            .states
            .iter()
            .flat_map(|s| [s.ram, s.cpu_copy])
            .flatten()
            .map(|r| r.len as u64)
            .sum();
        assert_eq!(wh.ram.live_bytes(), held, "RAM ranges leaked");
    }

    #[test]
    fn failed_verify_load_takes_its_marks_back() {
        let mut wh = small_model(64 << 20);
        wh.ensure_experts(0, &[0, 1, 2], None).unwrap();
        // Expert 3 takes the last free slot, then expert 4 finds no scratch
        // room and fails the call before anything was read.
        let misses = [(3u32, false), (4u32, false)];
        let all = [0u32, 3, 4];
        wh.ensure_experts_verify_ssd(0, &all, &misses, 1 << 40, 4 << 20, 0, 0, None)
            .unwrap_err();
        assert_eq!(wh.is_ram_or_vram_resident(0, 3), Some(false));
        assert_eq!(wh.is_ram_or_vram_resident(0, 4), Some(false));
        assert_eq!(wh.is_vram_resident(0, 0), Some(true));
        assert_consistent(&wh, None);

        wh.ensure_experts_verify_ssd(0, &all, &misses, 1 << 40, 4 << 20, 1, 0, None)
            .unwrap();
        assert_eq!(wh.is_vram_resident(0, 3), Some(true));
        assert_consistent(&wh, None);
    }

    #[test]
    fn failed_verify_ram_pass_keeps_the_table_in_step() {
        let mut wh = small_model(64 << 20);
        wh.ensure_experts(0, &[0, 1, 2], None).unwrap();
        for expert in [3u32, 4] {
            let idx = wh.lookup[&(0, expert)];
            wh.states[idx].ram = wh.ram.try_allocate(wh.specs[idx].ram_bytes()).unwrap();
        }
        // Expert 3 is copied into the last free slot before expert 4 fails.
        let misses = [(3u32, false), (4u32, false)];
        wh.ensure_experts_verify_ram(0, &[3, 4], &[], &misses, 1 << 40, 4 << 20, 0, None)
            .unwrap_err();
        assert_eq!(wh.is_vram_resident(0, 3), Some(true));
        assert_consistent(&wh, None);
    }

    #[test]
    fn ram_is_filled_with_what_vram_lacks_first() {
        // 16 experts of 2 MiB, 8 VRAM slots, and RAM for 10 of them.
        let mut wh = small_model(20 << 20);
        let fits = wh.ram.limit / wh.specs[0].ram_bytes() as u64;
        assert_eq!(fits, 10);
        wh.replan_after_prompt(None).unwrap();
        let state = |wh: &ExpertWarehouse, i: usize| {
            (wh.states[i].vram_slot.is_some(), wh.states[i].ram.is_some())
        };
        let count = |wh: &ExpertWarehouse, want| (0..16).filter(|&i| state(wh, i) == want).count();
        assert_eq!(count(&wh, (false, false)), 0, "experts left on the SSD");
        assert_eq!(count(&wh, (false, true)), 8);
        assert_eq!(count(&wh, (true, true)), 2);
        assert_consistent(&wh, None);
        // From here on no miss reads the SSD, whatever is asked for.
        let reads = wh.stats.ssd_reads;
        for round in 0..20u32 {
            for layer in 0..2 {
                let ids: Vec<u32> = (0..3).map(|k| (round * 3 + k * 5 + layer) % 8).collect();
                wh.ensure_experts(layer, &ids, None).unwrap();
            }
        }
        assert_eq!(wh.stats.ssd_reads, reads);
        assert_consistent(&wh, None);
    }

    /// Exchanges after a GPU pass and memory pressure leave every expert in
    /// VRAM or in RAM, without further SSD reads for the exchanges.
    #[test]
    fn experts_stay_in_reach_of_the_gpu() {
        let mut wh = small_model(20 << 20);
        wh.replan_after_prompt(None).unwrap();
        let lost = |wh: &ExpertWarehouse| {
            wh.states.iter().filter(|s| s.vram_slot.is_none() && s.ram.is_none()).count()
        };
        let (reads, before) = (wh.stats.ssd_reads, wh.stats.d2h_bytes);
        let mut moved = 0;
        for round in 0..120u32 {
            wh.begin_deferred_observe();
            for layer in 0..2 {
                // The favorites change after 20 and 40 rounds.  The last ones
                // stay long enough to be used 1.75 times as often as the rest.
                let first = (round / 20).min(2) * 3 + layer;
                let ids = [first % 8, (first + 1) % 8, round % 8];
                let mut unique = ids.to_vec();
                unique.sort_unstable();
                unique.dedup();
                let misses: Vec<GpuPromotion> = unique
                    .iter()
                    .filter(|&&id| wh.vram_addr(layer, id).is_none())
                    .map(|&id| GpuPromotion { expert: id, may_move: true, scratch: None })
                    .collect();
                moved += wh.settle_gpu_layer(layer, &unique, &[&ids], &misses, None, usize::MAX).unwrap();
            }
            wh.apply_deferred_observe_tokens(1, 2).unwrap();
            assert_eq!(lost(&wh), 0, "round {round}");
        }
        assert!(moved > 0, "no exchange");
        // The coldest VRAM experts have the RAM copies, so few must be written.
        assert!(wh.stats.d2h_bytes < before + moved as u64 * (2 << 20), "{moved} exchanges");
        assert_eq!(wh.stats.ssd_reads, reads);
        for layer in 0..2 {
            for id in [6 + layer, 7 + layer] {
                assert!(wh.vram_addr(layer, id % 8).is_some(), "layer {layer} expert {id}");
            }
        }
        assert_consistent(&wh, None);

        // Take two RAM-only experts away; copies of VRAM experts make room.
        let gone: Vec<usize> =
            (0..16).filter(|&i| wh.states[i].vram_slot.is_none()).take(2).collect();
        for &idx in &gone {
            wh.evict_ram_entry(idx, false);
        }
        assert!(wh.restore_missing_experts().unwrap());
        assert_eq!((lost(&wh), wh.stats.ssd_reads), (0, reads + 4));
        assert_consistent(&wh, None);
    }

    /// Room for a large expert is not made from gaps that small ones leave.
    #[test]
    fn missing_experts_replace_copies_that_are_large_enough() {
        let Ok(stream) = GpuStream::new() else {
            eprintln!("skipped: no GPU");
            return;
        };
        let stream = Some(&stream);
        let mut specs = Vec::new();
        let mut at = 0;
        for (layer, count, bytes) in [(0, 64, 1000), (1, 8, 10_000)] {
            for expert in 0..count {
                let mut spec = make_spec(layer, expert, bytes, bytes, 0);
                (spec.up.file_offset, spec.down.file_offset) = (at, at + bytes as u64);
                at += 2 * bytes as u64;
                specs.push(spec);
            }
        }
        let data: Vec<u8> = (0..at).map(|i| (i * 7 + i / 1000) as u8).collect();
        let file = std::env::temp_dir().join(format!("swik-gaps-{}.bin", std::process::id()));
        std::fs::write(&file, &data).unwrap();
        // RAM for all but one of the large experts.
        let cfg = WarehouseConfig {
            ram_limit_bytes: 69 * 4096,
            pinned_ram: true,
            ..WarehouseConfig::vram_only()
        };
        let layers = vec![
            LayerConfig { layer: 0, slot_capacity: 64 },
            LayerConfig { layer: 1, slot_capacity: 4 },
        ];
        let mut wh = ExpertWarehouse::new(Some(&file), specs, layers, cfg, stream).unwrap();
        let small: Vec<u32> = (0..64).collect();
        wh.ensure_experts(0, &small, stream).unwrap();
        wh.ensure_experts(1, &[0, 1, 2, 3], stream).unwrap();
        let order: Vec<usize> = (0..71).collect();
        wh.fill_ram_from_order(&order, stream).unwrap();
        let missing = |wh: &ExpertWarehouse| {
            let lost = |s: &ExpertState| s.vram_slot.is_none() && s.ram.is_none();
            wh.states.iter().filter(|s| lost(s)).count()
        };
        assert_eq!(missing(&wh), 1);
        assert_eq!(wh.states.iter().filter(|s| s.ram.is_some()).count(), 71);
        // The least used experts are small and lie apart.
        for (i, st) in wh.states.iter_mut().enumerate() {
            // The policy ranks use per byte.
            st.fast = if i >= 64 { 100.0 } else { (i % 8) as f64 };
            st.slow = 0.0;
        }
        assert!(wh.restore_missing_experts().unwrap());
        assert_eq!(missing(&wh), 0);
        assert_eq!(wh.states.iter().filter(|s| s.ram.is_some()).count(), 71);
        let (up, down) = wh.ram_expert_bytes(1, 7).unwrap();
        let from = at as usize - 20_000;
        assert!(*up == data[from..from + 10_000] && *down == data[from + 10_000..]);
        assert_consistent(&wh, stream);
        drop(wh);
        let _ = std::fs::remove_file(&file);
    }

    /// Cut the model file short so that real reads fail, on every load path.
    /// Uses the real copies, so it is skipped without a GPU.
    #[test]
    fn failed_ssd_reads_leave_no_half_loaded_experts() {
        let Ok(stream) = GpuStream::new() else {
            eprintln!("skipped: no GPU");
            return;
        };
        let stream = Some(&stream);
        const UP: usize = 3000;
        const DOWN: usize = 5000;
        let part = |expert: u32, down: bool, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| (i as u32 * 7 + expert * 31 + down as u32 * 101) as u8)
                .collect()
        };
        let mut data = Vec::new();
        let mut specs = Vec::new();
        for expert in 0..8u32 {
            let mut spec = make_spec(0, expert, UP, DOWN, 0);
            spec.up.file_offset = data.len() as u64;
            data.extend(part(expert, false, UP));
            spec.down.file_offset = data.len() as u64;
            data.extend(part(expert, true, DOWN));
            specs.push(spec);
        }
        // Expert 7 keeps its up matrix and loses most of its down matrix.
        let cut = data.len() - DOWN + 100;
        for path in ["verify_ssd", "verify_ram", "ensure", "overlap", "fill_ram"] {
            for pinned in [false, true] {
                let file = std::env::temp_dir().join(format!(
                    "swik-short-read-{}-{path}-{pinned}.bin",
                    std::process::id()
                ));
                std::fs::write(&file, &data[..cut]).unwrap();
                let cfg = WarehouseConfig {
                    ram_limit_bytes: 1 << 20,
                    pinned_ram: pinned,
                    ..WarehouseConfig::vram_only()
                };
                let layers = vec![LayerConfig { layer: 0, slot_capacity: 4 }];
                let mut wh =
                    ExpertWarehouse::new(Some(&file), specs.clone(), layers, cfg, stream).unwrap();
                let scratch = DeviceBuf::<u8>::alloc(8 << 14).unwrap();
                let base = scratch.device_ptr() as u64;
                wh.ensure_experts(0, &[0, 1, 2, 3], stream).unwrap();
                let load = |wh: &mut ExpertWarehouse| match path {
                    // Both evict a cold resident; 6 is readable, 7 is not.
                    "verify_ssd" => {
                        let miss = [(6u32, true), (7u32, true)];
                        let all = [0u32, 6, 7];
                        wh.ensure_experts_verify_ssd(0, &all, &miss, base, 1 << 14, 8, 0, stream)
                            .map(|_| ())
                    }
                    "verify_ram" => {
                        let miss = [(6u32, true), (7u32, true)];
                        let all = [0u32, 6, 7];
                        wh.ensure_experts_verify_ram(0, &all, &[], &miss, base, 1 << 14, 8, stream)
                            .map(|_| ())
                    }
                    "ensure" => wh.ensure_experts(0, &[0, 6, 7], stream),
                    "overlap" => wh.ensure_experts_overlap(0, &[0, 6, 7], 0b111, stream),
                    _ => wh.fill_ram_from_order(&[6, 7], stream).map(|_| ()),
                };
                wh.reset_conversation_counts();
                load(&mut wh).unwrap_err();
                assert_eq!(wh.is_ram_or_vram_resident(0, 7), Some(false), "{path}");
                assert_consistent(&wh, stream);

                // The file is whole again: the same request now works, and
                // everything marked resident holds the right bytes.
                std::fs::write(&file, &data).unwrap();
                load(&mut wh).unwrap();
                wh.ensure_experts(0, &[6, 7], stream).unwrap();
                assert_consistent(&wh, stream);
                for expert in 0..8u32 {
                    let want = (part(expert, false, UP), part(expert, true, DOWN));
                    if wh.is_vram_resident(0, expert) == Some(true) {
                        let got = wh.read_vram_expert(0, expert, stream.unwrap()).unwrap();
                        assert!(got == want, "{path}: VRAM expert {expert}");
                    }
                    if let Some((up, down)) = wh.ram_expert_bytes(0, expert) {
                        assert!(up == want.0 && down == want.1, "{path}: RAM expert {expert}");
                    }
                }
                drop(wh);
                let _ = std::fs::remove_file(&file);
            }
        }
    }

    fn slot_test_model(
        up: usize,
        down: usize,
        experts: u32,
        caps: &[usize],
    ) -> ExpertWarehouse {
        let mut specs = Vec::new();
        for layer in 0..caps.len() as u32 {
            for expert in 0..experts {
                specs.push(make_spec(layer, expert, up, down, 64));
            }
        }
        let layers = caps
            .iter()
            .enumerate()
            .map(|(i, &slot_capacity)| LayerConfig {
                layer: i as u32,
                slot_capacity,
            })
            .collect();
        let mut cfg = WarehouseConfig::dry_run(0);
        cfg.replace = ReplacePolicy::Lru;
        cfg.slot_rebalance = true;
        ExpertWarehouse::new(None, specs, layers, cfg, None).unwrap()
    }

    fn fill_slot_pool(wh: &mut ExpertWarehouse, layer: u32, slots: usize, ram: bool) {
        let pos = *wh.layer_pos.get(&layer).unwrap();
        for slot in 0..slots {
            let idx = *wh.lookup.get(&(layer, slot as u32)).unwrap();
            wh.layers[pos].owner[slot] = Some(idx);
            wh.states[idx].vram_slot = Some(slot as u32);
            wh.states[idx].last_use = slot as u64;
            if ram {
                wh.states[idx].ram = Some(RamRange {
                    chunk: 0,
                    offset: 0,
                    len: 0,
                });
            }
        }
    }

    #[test]
    fn slot_rebalance_targets_use_answer_tokens_only() {
        let mut wh = slot_test_model(1024, 1024, 80, &[70, 70]);
        assert_eq!(wh.slot_groups.len(), 1);
        wh.observe_selection_ids(0, &[0, 1, 2]);
        assert_eq!(wh.states[0].decode_count, 0);
        for expert in 0..76u32 {
            let idx = *wh.lookup.get(&(0, expert)).unwrap();
            wh.states[idx].decode_count = 100;
        }
        wh.set_answer_phase(true);
        for _ in 0..127 {
            wh.note_answer_step();
        }
        assert_eq!(wh.slot_targets(), &[70, 70]);
        wh.note_answer_step();
        assert_eq!(wh.answer_tokens(), 128);
        wh.maybe_update_slot_targets();
        assert_eq!(wh.slot_targets(), &[76, 64]);

        // The next update is 256 answer tokens later.
        for expert in 0..76u32 {
            let idx = *wh.lookup.get(&(0, expert)).unwrap();
            wh.states[idx].decode_count = 0;
            let idx = *wh.lookup.get(&(1, expert)).unwrap();
            wh.states[idx].decode_count = 100;
        }
        for _ in 0..255 {
            wh.note_answer_step();
        }
        assert_eq!(wh.answer_tokens(), 383);
        assert_eq!(wh.slot_targets(), &[76, 64]);
        wh.note_answer_step();
        assert_eq!(wh.answer_tokens(), 384);
        wh.maybe_update_slot_targets();
        assert_eq!(wh.slot_targets(), &[64, 76]);

        wh.observe_selection_ids(1, &[0]);
        let idx = *wh.lookup.get(&(1, 0)).unwrap();
        assert_eq!(wh.states[idx].decode_count, 100);
    }

    #[test]
    fn slot_rebalance_lends_free_slots_only_within_one_stride() {
        let mut wh = slot_test_model(1024, 1024, 80, &[70, 70]);
        fill_slot_pool(&mut wh, 0, 70, false);
        wh.slot_target = vec![76, 64];
        let bytes = wh.slot_bytes_total();
        let protected = vec![Vec::new(), Vec::new()];
        let (moved, changed) = wh
            .rebalance_slots_pass(&[false, false], &protected, None, 24)
            .unwrap();
        assert_eq!(moved, 6);
        assert!(changed.is_empty());
        assert_eq!(wh.layers[0].slot_capacity, 76);
        assert_eq!(wh.layers[1].slot_capacity, 64);
        assert_eq!(wh.slot_bytes_total(), bytes);
        assert_eq!(wh.layers[0].owner.iter().filter(|o| o.is_none()).count(), 6);
        assert_eq!(wh.layers[1].owner.len(), 64);

        // A donor with promotions this pass is left alone.
        let mut wh2 = slot_test_model(1024, 1024, 80, &[70, 70]);
        fill_slot_pool(&mut wh2, 0, 70, false);
        wh2.slot_target = vec![76, 64];
        let (moved, changed) = wh2
            .rebalance_slots_pass(&[false, true], &protected, None, 24)
            .unwrap();
        assert_eq!((moved, changed.len()), (0, 0));

        // A receiver that still has a free slot waits until it fills it.
        let mut wh3 = slot_test_model(1024, 1024, 80, &[70, 70]);
        fill_slot_pool(&mut wh3, 0, 69, false);
        wh3.slot_target = vec![76, 64];
        let (moved, _) = wh3
            .rebalance_slots_pass(&[false, false], &protected, None, 24)
            .unwrap();
        assert_eq!(moved, 0);

        // Different slot strides have no group to exchange slots in.
        let mut specs = Vec::new();
        for expert in 0..80u32 {
            specs.push(make_spec(0, expert, 2048, 1024, 64));
            specs.push(make_spec(1, expert, 1024, 1024, 64));
        }
        let layers = vec![
            LayerConfig { layer: 0, slot_capacity: 70 },
            LayerConfig { layer: 1, slot_capacity: 70 },
        ];
        let mut cfg = WarehouseConfig::dry_run(0);
        cfg.replace = ReplacePolicy::Lru;
        cfg.slot_rebalance = true;
        let mut wh4 = ExpertWarehouse::new(None, specs, layers, cfg, None).unwrap();
        fill_slot_pool(&mut wh4, 0, 70, false);
        wh4.slot_target = vec![76, 64];
        let (moved, _) = wh4
            .rebalance_slots_pass(&[false, false], &protected, None, 24)
            .unwrap();
        assert_eq!(moved, 0);
    }

    #[test]
    fn slot_rebalance_evicts_ram_copies_and_clears_donor_tables() {
        let mut wh = slot_test_model(1024, 1024, 80, &[70, 70]);
        fill_slot_pool(&mut wh, 0, 70, false);
        fill_slot_pool(&mut wh, 1, 70, true);
        for pos in 0..2 {
            for expert in 0..70usize {
                wh.layers[pos].table_host[expert] = 0x1000 + expert as u64;
            }
        }
        let protected = vec![Vec::new(), vec![0, 1, 2]];
        wh.slot_target = vec![76, 64];
        let bytes = wh.slot_bytes_total();
        let (moved, changed) = wh
            .rebalance_slots_pass(&[false, false], &protected, None, 24)
            .unwrap();
        assert_eq!(moved, 6);
        assert_eq!(changed, vec![1]);
        assert_eq!(wh.layers[0].slot_capacity, 76);
        assert_eq!(wh.layers[1].slot_capacity, 64);
        assert_eq!(wh.slot_bytes_total(), bytes);
        for expert in 3..9u32 {
            let idx = *wh.lookup.get(&(1, expert)).unwrap();
            assert!(wh.states[idx].vram_slot.is_none(), "expert {expert}");
            assert!(wh.states[idx].ram.is_some());
            assert_eq!(wh.layers[1].table_host[expert as usize], 0);
        }
        for expert in [0u32, 1, 2, 9, 10] {
            let idx = *wh.lookup.get(&(1, expert)).unwrap();
            assert!(wh.states[idx].vram_slot.is_some(), "expert {expert}");
            assert_ne!(wh.layers[1].table_host[expert as usize], 0);
        }
        for pos in 0..2 {
            for (slot, owner) in wh.layers[pos].owner.iter().enumerate() {
                if let Some(idx) = *owner {
                    assert_eq!(wh.states[idx].vram_slot, Some(slot as u32));
                    assert_eq!(wh.specs[idx].layer, wh.layers[pos].layer);
                }
            }
        }

        // With no RAM copy and no free slot, no D2H is added and no move occurs.
        let mut wh2 = slot_test_model(1024, 1024, 80, &[70, 70]);
        fill_slot_pool(&mut wh2, 0, 70, false);
        fill_slot_pool(&mut wh2, 1, 70, false);
        wh2.slot_target = vec![76, 64];
        let empty = vec![Vec::new(), Vec::new()];
        let (moved, changed) = wh2
            .rebalance_slots_pass(&[false, false], &empty, None, 24)
            .unwrap();
        assert_eq!((moved, changed.len()), (0, 0));
    }

    #[test]
    fn slot_rebalance_counts_only_answer_phase_selections() {
        let mut wh = small_model(0);
        wh.cfg.slot_rebalance = true;
        wh.set_answer_phase(false);
        let idx = *wh.lookup.get(&(0, 2)).unwrap();
        wh.note_selected(&[idx]);
        assert_eq!(wh.states[idx].use_count, 1);
        assert_eq!(wh.states[idx].decode_count, 0);

        wh.set_answer_phase(true);
        wh.note_selected(&[idx]);
        assert_eq!(wh.states[idx].decode_count, 1);
        let before = wh.states[idx].decode_count;
        wh.observe_selection_ids(0, &[2]);
        assert_eq!(wh.states[idx].decode_count, before);
        assert_eq!(wh.states[idx].use_count, 3);

        wh.begin_deferred_observe();
        wh.ensure_experts(0, &[2], None).unwrap();
        wh.ensure_experts(1, &[2], None).unwrap();
        wh.apply_deferred_observe_tokens(1, 2).unwrap();
        assert_eq!(wh.states[idx].decode_count, before + 1);

        wh.slot_target = vec![1, 1];
        wh.reset_slot_rebalance_session();
        assert_eq!(wh.answer_tokens(), 0);
        assert!(!wh.answer_phase());
        assert_eq!(wh.slot_targets(), &[4, 4]);
        assert_eq!(wh.states[idx].decode_count, 0);
        assert_eq!(wh.states[idx].use_count, 4);
    }

    #[test]
    fn slot_rebalance_restores_equal_capacities_without_losing_experts() {
        let mut wh = slot_test_model(1024, 1024, 80, &[70, 70]);
        fill_slot_pool(&mut wh, 0, 70, false);
        fill_slot_pool(&mut wh, 1, 70, true);
        let protected = vec![Vec::new(), Vec::new()];
        wh.slot_target = vec![76, 64];
        let (moved, changed) = wh
            .rebalance_slots_pass(&[false, false], &protected, None, 24)
            .unwrap();
        assert_eq!((moved, changed), (6, vec![1]));
        assert_eq!((wh.layers[0].slot_capacity, wh.layers[1].slot_capacity), (76, 64));

        let restored = wh.restore_slot_rebalance_layout(None).unwrap();
        assert_eq!(restored, 6);
        assert_eq!((wh.layers[0].slot_capacity, wh.layers[1].slot_capacity), (70, 70));
        assert_eq!(wh.slot_targets(), &[70, 70]);
        assert_eq!(wh.slot_transfers(), 0);
        assert!(!wh.answer_phase());
        for layer in 0..2u32 {
            for expert in 0..70u32 {
                let idx = *wh.lookup.get(&(layer, expert)).unwrap();
                assert!(
                    wh.states[idx].vram_slot.is_some() || wh.states[idx].ram.is_some(),
                    "layer {layer} expert {expert} lost both its VRAM slot and its RAM copy"
                );
            }
        }

        // Restoring an already equal layout is a no-op.
        assert_eq!(wh.restore_slot_rebalance_layout(None).unwrap(), 0);
        assert_eq!((wh.layers[0].slot_capacity, wh.layers[1].slot_capacity), (70, 70));
    }

    #[test]
    fn slot_restore_leaves_capacities_unequal_when_no_victim_can_leave() {
        let mut wh = slot_test_model(1024, 1024, 80, &[76, 64]);
        fill_slot_pool(&mut wh, 0, 76, false);
        fill_slot_pool(&mut wh, 1, 64, false);
        // Pretend the load-time split was equal and a previous conversation
        // moved six slots, but every donor resident lacks a RAM copy.
        wh.slot_initial = vec![70, 70];
        wh.slot_target = vec![70, 70];
        let restored = wh.restore_slot_rebalance_layout(None).unwrap();
        assert_eq!(restored, 0);
        assert_eq!((wh.layers[0].slot_capacity, wh.layers[1].slot_capacity), (76, 64));
        // The next session starts from the capacities that actually exist.
        assert_eq!(wh.slot_targets(), &[76, 64]);
        for layer in 0..2u32 {
            for expert in 0..(if layer == 0 { 76 } else { 64 }) {
                let idx = *wh.lookup.get(&(layer, expert)).unwrap();
                assert!(wh.states[idx].vram_slot.is_some());
            }
        }
    }

    #[test]
    fn slot_rebalance_restore_rebuilds_tables_and_copies_ramless_victim() {
        let Ok(stream) = GpuStream::new() else {
            eprintln!("skipped: no GPU");
            return;
        };
        let stream = Some(&stream);
        const UP: usize = 1024;
        const DOWN: usize = 1024;
        let mut data = Vec::new();
        let mut specs = Vec::new();
        for layer in 0..2u32 {
            for expert in 0..8u32 {
                let mut spec = make_spec(layer, expert, UP, DOWN, 0);
                spec.up.file_offset = data.len() as u64;
                data.extend((0..UP).map(|i| (i as u32 * 7 + expert * 31 + layer * 101) as u8));
                spec.down.file_offset = data.len() as u64;
                data.extend((0..DOWN).map(|i| (i as u32 * 11 + expert * 17 + layer * 53) as u8));
                specs.push(spec);
            }
        }
        let file = std::env::temp_dir().join(format!(
            "swik-slot-restore-{}.bin",
            std::process::id()
        ));
        std::fs::write(&file, &data).unwrap();
        let mut cfg = WarehouseConfig {
            ram_limit_bytes: 24 * 1024,
            pinned_ram: false,
            direct_io: false,
            ..WarehouseConfig::vram_only()
        };
        cfg.slot_rebalance = true;
        cfg.replace = ReplacePolicy::Lru;
        let layers = vec![
            LayerConfig { layer: 0, slot_capacity: 4 },
            LayerConfig { layer: 1, slot_capacity: 4 },
        ];
        let mut wh =
            ExpertWarehouse::new(Some(&file), specs, layers, cfg, stream).unwrap();

        // Layer 1 donates two slots with RAM copies; layer 0 receives them.
        wh.ensure_experts(1, &[0, 1, 2, 3], stream).unwrap();
        let l1: Vec<usize> = (0..4u32)
            .map(|e| *wh.lookup.get(&(1, e)).unwrap())
            .collect();
        wh.fill_ram_from_order(&l1, stream).unwrap();
        wh.ensure_experts(0, &[0, 1, 2, 3], stream).unwrap();
        for e in 0..4u32 {
            let idx = *wh.lookup.get(&(0, e)).unwrap();
            if wh.states[idx].ram.is_some() {
                wh.evict_ram_entry(idx, false);
            }
        }
        wh.slot_target = vec![6, 2];
        let protected = vec![Vec::new(); 2];
        let (moved, changed) = wh
            .rebalance_slots_pass(&[false, false], &protected, stream, 24)
            .unwrap();
        assert_eq!((moved, changed), (2, vec![1]));
        assert_eq!((wh.layers[0].slot_capacity, wh.layers[1].slot_capacity), (6, 2));

        // Fill the two new layer-0 slots, then leave every layer-0 resident
        // without a RAM copy.  Restore must perform a D2H for the victims.
        wh.ensure_experts(0, &[4, 5], stream).unwrap();
        for e in 0..6u32 {
            let idx = *wh.lookup.get(&(0, e)).unwrap();
            if wh.states[idx].ram.is_some() {
                wh.evict_ram_entry(idx, false);
            }
        }
        let restored = wh.restore_slot_rebalance_layout(stream).unwrap();
        assert_eq!(restored, 2);
        assert_eq!((wh.layers[0].slot_capacity, wh.layers[1].slot_capacity), (4, 4));
        assert_eq!(wh.slot_targets(), &[4, 4]);
        assert_consistent(&wh, stream);
        for e in 0..6u32 {
            let idx = *wh.lookup.get(&(0, e)).unwrap();
            let st = &wh.states[idx];
            assert!(st.vram_slot.is_some() || st.ram.is_some(), "expert {e} lost both");
            if st.vram_slot.is_none() {
                let (up, down) = wh.ram_expert_bytes(0, e).unwrap();
                let at = e as usize * (UP + DOWN);
                assert!(*up == data[at..at + UP], "layer 0 expert {e} up");
                assert!(*down == data[at + UP..at + UP + DOWN], "layer 0 expert {e} down");
            }
        }
        drop(wh);
        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn queued_copy_sync_failure_blocks_later_use_and_restore() {
        let mut wh = small_model(0);
        wh.ensure_copy_ok().unwrap();
        let first = wh
            .confirm_copies("promotion copy sync failed", || {
                Err("injected stream error".to_string())
            })
            .unwrap_err();
        assert!(first.contains("promotion copy sync failed"));
        assert!(first.contains("injected stream error"));
        assert!(first.contains("restart the process"));

        // A later successful confirmation must not clear the initial failure.
        wh.confirm_copies("retry", || Ok(())).unwrap();

        // A later failure must not replace the first cause or clear the flag.
        wh.fail_closed("another copy failed", "second error");
        let again = wh.ensure_copy_ok().unwrap_err();
        assert!(again.contains("injected stream error"));
        assert!(!again.contains("second error"));
        let restore = wh.restore_slot_rebalance_layout(None).unwrap_err();
        assert!(restore.contains("GPU copy state is invalid"));
    }
}
