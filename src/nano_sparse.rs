//! NemoChonk (Nano) sparse-attention support.
//!
//! This module starts with the chunked KV cache used by the eight
//! sparse-attention layers.  Each layer has three independent caches: K (256),
//! V (256) and indexer K (128).  Rows are allocated in chunks of 4096 tokens;
//! the device address of every chunk is written into a small table so kernels
//! can follow the table instead of a contiguous allocation.
//!
//! Rows are FP8 or FP16 ([`KvFormat`]).  An FP8 chunk holds the E4M3 rows of all
//! its tokens, then one scale byte per 128 values of every row; `KvRows` in
//! `hip/nano_sparse.hip` describes the bytes.
//!
//! The cache is lazy: a chunk is allocated only when a token first lands in
//! it.  Capacity for 262K tokens takes about 1.3 GiB for all eight layers in
//! FP8 and 2.5 GiB in FP16, while short contexts use only the first chunk per
//! layer.

use crate::gpu::{self, DeviceBuf, GpuStream, HostPinnedBuf, PinnedUpload};
use crate::gguf::GgufFile;
use crate::glimmer_gpu::GpuQuantMatrix;
use crate::nano::cpu::NanoCpuModel;
use crate::nano::config::{FP8_KV_GROUP, KvFormat, NanoConfig};
use crate::nano::fp8;
use crate::nano_gpu::NanoNormed;
use crate::nano_profile;
use half::f16;
use std::cell::RefCell;
use std::rc::Rc;

pub const SPARSE_KV_CHUNK: usize = 4096;
pub const SPARSE_KEY_DIM: usize = 256;
pub const SPARSE_VALUE_DIM: usize = 256;
pub const SPARSE_INDEXER_DIM: usize = 128;
/// Chunks per VRAM slab.  ROCm serves a request under 2 MiB from 2 MiB blocks
/// and an FP8 K or V chunk is just over 1 MiB, so chunks allocated one by one
/// take about 1.6 times their size.
const KV_SLAB_CHUNKS: usize = 4;
/// Below this many cells decode keeps the single-block top-k kernel: the
/// multi-block setup (three histogram passes and three selects) is slower
/// there.  The same threshold selects the entry point in `forward_all`.
const MULTI_TOPK_MIN_CELLS: usize = 16_384;

/// `SWIK_VERIFY_MULTI_TOPK=1`: verify batches use the multi-block top-k, one
/// launch sequence per row.
fn verify_multi_topk() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SWIK_VERIFY_MULTI_TOPK").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// `SWIK_IDX_REUSE=N,M`: one-token decode scans all indexer keys only every
/// N tokens.  That scan also keeps its M best cells; the tokens between score
/// only those cells and the ones written since, and pick the top-k among
/// them.  The attention output can differ from the full scan.  Off by
/// default.  `SWIK_IDX_REUSE_DIAG=1` also runs the full scan on those tokens
/// and records how many of its cells the reduced selection kept.
#[derive(Clone, Copy)]
struct IdxReuseConfig {
    every: usize,
    keep: usize,
    diag: bool,
}

fn idx_reuse_config() -> Option<IdxReuseConfig> {
    static CFG: std::sync::OnceLock<Option<IdxReuseConfig>> = std::sync::OnceLock::new();
    *CFG.get_or_init(|| {
        let raw = std::env::var("SWIK_IDX_REUSE").ok().filter(|v| !v.is_empty() && v != "0")?;
        let parsed = raw
            .split_once(',')
            .and_then(|(n, m)| Some((n.trim().parse::<usize>().ok()?, m.trim().parse::<usize>().ok()?)));
        let Some((every, keep)) = parsed.filter(|&(n, m)| n >= 2 && m.is_power_of_two()) else {
            panic!("SWIK_IDX_REUSE={raw}: expected N,M with N >= 2 and M a power of two");
        };
        let diag = std::env::var("SWIK_IDX_REUSE_DIAG").is_ok_and(|v| !v.is_empty() && v != "0");
        eprintln!("[idx-reuse] full scan every {every} tokens, keep {keep} cells, diag {diag}");
        Some(IdxReuseConfig { every, keep, diag })
    })
}

/// Candidate-reuse state of one layer cache.
struct IdxReuse {
    /// The `keep` best cells of the last full scan, ascending.
    list: DeviceBuf<u32>,
    /// Cache length at that scan; `None` until a scan fills `list`.
    full_pos: Option<usize>,
    scores: DeviceBuf<f32>,
    /// Diagnostic only: the full scan's selection and the common count.
    exact: Option<DeviceBuf<u32>>,
    common: Option<DeviceBuf<u32>>,
    /// Value of `common` after the previous check; the device count only grows.
    common_seen: u32,
}

#[derive(Default, Clone, Copy)]
struct RecallStats {
    full: u64,
    reused: u64,
    checked: u64,
    sum: f64,
    min: f64,
}

fn recall_stats() -> std::sync::MutexGuard<'static, std::collections::BTreeMap<usize, RecallStats>> {
    static S: std::sync::OnceLock<std::sync::Mutex<std::collections::BTreeMap<usize, RecallStats>>> =
        std::sync::OnceLock::new();
    S.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// Print the `SWIK_IDX_REUSE` counts and, with the diagnostic, the recall of
/// the full-scan selection per layer.  Prints nothing when reuse is off.
pub fn idx_reuse_report() {
    if idx_reuse_config().is_none() {
        return;
    }
    let stats = recall_stats();
    let (mut sum, mut n, mut min) = (0.0f64, 0u64, f64::INFINITY);
    for (layer, s) in stats.iter() {
        let mean = if s.checked > 0 { s.sum / s.checked as f64 } else { f64::NAN };
        let lmin = if s.checked > 0 { s.min } else { f64::NAN };
        eprintln!(
            "[idx-reuse] layer {layer}: full scans {} reused {} checked {} recall mean {mean:.4} min {lmin:.4}",
            s.full, s.reused, s.checked
        );
        if s.checked > 0 {
            sum += s.sum;
            n += s.checked;
            min = min.min(s.min);
        }
    }
    if n > 0 {
        eprintln!("[idx-reuse] all layers: checked {n} recall mean {:.4} min {min:.4}", sum / n as f64);
    }
}

struct SparseVerifyIdx {
    /// Two halves used in turn.
    pinned: HostPinnedBuf,
    second_half: bool,
    allowed_dev: DeviceBuf<i32>,
    nsel_dev: DeviceBuf<i32>,
}

/// VRAM behind the chunks of one cache, or of all layers of a
/// [`SparseKvCache`].  It grows a slab at a time as the context grows.
struct KvSlabs {
    /// Bytes of one chunk across the layers that share this storage.
    set_bytes: usize,
    max_chunks: usize,
    slabs: Vec<DeviceBuf<u8>>,
}

impl KvSlabs {
    /// Device address of chunk `chunk`'s set, allocating slabs up to it.
    fn set_addr(&mut self, chunk: usize) -> Result<u64, String> {
        while self.slabs.len() <= chunk / KV_SLAB_CHUNKS {
            let first = self.slabs.len() * KV_SLAB_CHUNKS;
            let sets = KV_SLAB_CHUNKS.min(self.max_chunks - first);
            self.slabs.push(DeviceBuf::<u8>::alloc(sets * self.set_bytes)?);
        }
        let slab = self.slabs[chunk / KV_SLAB_CHUNKS].device_ptr() as u64;
        Ok(slab + (chunk % KV_SLAB_CHUNKS * self.set_bytes) as u64)
    }
}

/// One sparse-attention layer's chunked cache.
pub struct SparseKvLayerCache {
    key_length: usize,
    value_length: usize,
    indexer_length: usize,
    chunk_size: usize,
    max_tokens: usize,
    max_chunks: usize,
    format: KvFormat,
    tokens: usize,
    /// Chunk storage, and the byte offset of this layer in each chunk set.
    /// `None` when the shared KV/expert arena owns the storage.
    slabs: Option<(Rc<RefCell<KvSlabs>>, usize)>,
    k_addrs: Vec<u64>,
    v_addrs: Vec<u64>,
    idx_addrs: Vec<u64>,
    k_table: DeviceBuf<u64>,
    v_table: DeviceBuf<u64>,
    idx_table: DeviceBuf<u64>,
    /// Reusable indexer-score workspace for decode/verify.  It grows with the
    /// context, so it is kept here with slack instead of being reallocated at
    /// a new size every token.  The debug path keeps its own owned copy.
    indexer_scores: Option<DeviceBuf<f32>>,
    /// Keeps the pinned address-table staging alive until its copy completes.
    table_upload: Option<PinnedUpload>,
    /// Lazily-allocated pinned + device buffers for multi-token verify (`t = 2..=16`)
    /// so `forward_all` never allocates or syncs per layer.
    verify_idx: Option<SparseVerifyIdx>,
    /// `SWIK_IDX_REUSE` state; `None` while reuse is off.
    idx_reuse: Option<IdxReuse>,
}

impl SparseKvLayerCache {
    pub fn new(
        key_length: usize,
        value_length: usize,
        indexer_length: usize,
        max_tokens: usize,
        format: KvFormat,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let mut cache = Self::new_with_mode(
            key_length,
            value_length,
            indexer_length,
            max_tokens,
            format,
            stream,
        )?;
        let slabs = KvSlabs {
            set_bytes: cache.set_bytes(),
            max_chunks: cache.max_chunks,
            slabs: Vec::new(),
        };
        cache.slabs = Some((Rc::new(RefCell::new(slabs)), 0));
        Ok(cache)
    }

    /// Construct a cache whose chunks are installed from the shared
    /// KV/expert arena.  No chunk memory is allocated here.
    pub fn new_external(
        key_length: usize,
        value_length: usize,
        indexer_length: usize,
        max_tokens: usize,
        format: KvFormat,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        Self::new_with_mode(
            key_length,
            value_length,
            indexer_length,
            max_tokens,
            format,
            stream,
        )
    }

    fn new_with_mode(
        key_length: usize,
        value_length: usize,
        indexer_length: usize,
        max_tokens: usize,
        format: KvFormat,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        if key_length != SPARSE_KEY_DIM
            || value_length != SPARSE_VALUE_DIM
            || indexer_length != SPARSE_INDEXER_DIM
        {
            return Err(format!(
                "unsupported sparse cache widths: key={key_length}, value={value_length}, indexer={indexer_length}"
            ));
        }
        if max_tokens == 0 {
            return Err("sparse KV capacity must be positive".into());
        }
        let chunk_size = SPARSE_KV_CHUNK;
        let max_chunks = max_tokens.div_ceil(chunk_size);
        let zero_table = vec![0u64; max_chunks];
        Ok(Self {
            key_length,
            value_length,
            indexer_length,
            chunk_size,
            max_tokens,
            max_chunks,
            format,
            tokens: 0,
            slabs: None,
            k_addrs: Vec::new(),
            v_addrs: Vec::new(),
            idx_addrs: Vec::new(),
            k_table: gpu::upload_slice_pinned(&zero_table, Some(stream))?,
            v_table: gpu::upload_slice_pinned(&zero_table, Some(stream))?,
            idx_table: gpu::upload_slice_pinned(&zero_table, Some(stream))?,
            indexer_scores: None,
            table_upload: None,
            verify_idx: None,
            idx_reuse: None,
        })
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    pub fn chunk_count(&self) -> usize {
        self.k_addrs.len()
    }

    pub fn format(&self) -> KvFormat {
        self.format
    }

    /// Bytes of one chunk of rows of `width` values.
    fn chunk_bytes(&self, width: usize) -> usize {
        self.chunk_size * self.format.row_bytes(width)
    }

    /// Bytes of one chunk's keys, values and indexer keys.
    fn set_bytes(&self) -> usize {
        [self.key_length, self.value_length, self.indexer_length]
            .map(|width| self.chunk_bytes(width))
            .iter()
            .sum()
    }

    /// Record the addresses of one chunk set starting at `base`.
    fn push_chunk(&mut self, base: u64) {
        let v = base + self.chunk_bytes(self.key_length) as u64;
        self.k_addrs.push(base);
        self.v_addrs.push(v);
        self.idx_addrs.push(v + self.chunk_bytes(self.value_length) as u64);
    }

    /// Take a score workspace with at least `need` elements.  The capacity is
    /// rounded to a power of two so a growing context does not introduce a
    /// new exact allocation size every token.
    fn take_indexer_scores(&mut self, need: usize) -> Result<DeviceBuf<f32>, String> {
        if let Some(buf) = self.indexer_scores.take() {
            if buf.len() >= need {
                return Ok(buf);
            }
            drop(buf);
        }
        let capacity = need.next_power_of_two().max(256);
        DeviceBuf::<f32>::alloc(capacity)
    }

    fn restore_indexer_scores(&mut self, buf: DeviceBuf<f32>) {
        self.indexer_scores = Some(buf);
    }

    pub fn k_table(&self) -> &DeviceBuf<u64> {
        &self.k_table
    }

    pub fn v_table(&self) -> &DeviceBuf<u64> {
        &self.v_table
    }

    pub fn idx_table(&self) -> &DeviceBuf<u64> {
        &self.idx_table
    }

    fn ensure_chunks(&mut self, need_tokens: usize, stream: &GpuStream) -> Result<(), String> {
        if need_tokens > self.max_tokens {
            return Err(format!(
                "sparse cache capacity {need_tokens} exceeds allocated {} tokens",
                self.max_tokens
            ));
        }
        let need_chunks = need_tokens.div_ceil(self.chunk_size);
        if need_chunks > self.max_chunks {
            return Err(format!(
                "sparse cache needs {need_chunks} chunks, table has {}",
                self.max_chunks
            ));
        }
        if need_chunks <= self.chunk_count() {
            return Ok(());
        }
        let Some((slabs, offset)) = self.slabs.clone() else {
            return Err(format!(
                "sparse cache needs {need_chunks} shared chunks but only {} are installed",
                self.chunk_count()
            ));
        };
        for chunk in self.chunk_count()..need_chunks {
            let set = slabs.borrow_mut().set_addr(chunk)?;
            self.push_chunk(set + offset as u64);
        }

        self.refresh_tables(stream)
    }

    fn refresh_tables(&mut self, stream: &GpuStream) -> Result<(), String> {
        let mut k_host = vec![0u64; self.max_chunks];
        let mut v_host = vec![0u64; self.max_chunks];
        let mut idx_host = vec![0u64; self.max_chunks];
        for i in 0..self.k_addrs.len() {
            k_host[i] = self.k_addrs[i];
            v_host[i] = self.v_addrs[i];
            idx_host[i] = self.idx_addrs[i];
        }
        // Wait for the previous refresh before overwriting the pinned staging.
        self.table_upload = None;
        let mut upload = PinnedUpload::new()?;
        let k_ptr = upload.stage(&k_host)?;
        gpu::memcpy_h2d_async(
            self.k_table.device_ptr_mut(),
            k_ptr,
            k_host.len() * std::mem::size_of::<u64>(),
            Some(stream),
        )?;
        upload.record(Some(stream))?;
        let v_ptr = upload.stage(&v_host)?;
        gpu::memcpy_h2d_async(
            self.v_table.device_ptr_mut(),
            v_ptr,
            v_host.len() * std::mem::size_of::<u64>(),
            Some(stream),
        )?;
        upload.record(Some(stream))?;
        let idx_ptr = upload.stage(&idx_host)?;
        gpu::memcpy_h2d_async(
            self.idx_table.device_ptr_mut(),
            idx_ptr,
            idx_host.len() * std::mem::size_of::<u64>(),
            Some(stream),
        )?;
        upload.record(Some(stream))?;
        self.table_upload = Some(upload);
        Ok(())
    }

    /// Claim `tokens` rows of an empty cache, to be filled through [`Self::row_spans`].
    pub(crate) fn resume_at(&mut self, tokens: usize, stream: &GpuStream) -> Result<(), String> {
        self.ensure_chunks(tokens, stream)?;
        self.tokens = tokens;
        Ok(())
    }

    /// `(device address, bytes)` of every run of stored bytes in the first
    /// `tokens` rows, in an order that does not depend on how chunks were
    /// allocated.
    pub(crate) fn row_spans(&self, tokens: usize) -> Result<Vec<(u64, usize)>, String> {
        let mut spans = Vec::new();
        for (addrs, width) in [
            (&self.k_addrs, self.key_length),
            (&self.v_addrs, self.value_length),
            (&self.idx_addrs, self.indexer_length),
        ] {
            for chunk in 0..tokens.div_ceil(self.chunk_size) {
                let base = addrs
                    .get(chunk)
                    .copied()
                    .ok_or_else(|| format!("sparse cache chunk {chunk} is missing"))?;
                let rows = (tokens - chunk * self.chunk_size).min(self.chunk_size);
                for (part, stride) in row_parts(self.format, self.chunk_size, width) {
                    spans.push((base + part as u64, rows * stride));
                }
            }
        }
        Ok(spans)
    }

    /// Install the next shared chunk's three addresses.  Chunks are installed
    /// in token order; the caller owns the storage until it is returned to
    /// the expert arena.
    pub fn install_chunk(
        &mut self,
        chunk: usize,
        k_addr: u64,
        v_addr: u64,
        idx_addr: u64,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if self.slabs.is_some() {
            return Err("install_chunk requires a shared KV cache".into());
        }
        if chunk != self.k_addrs.len() {
            return Err(format!(
                "shared KV chunk {chunk} installed out of order (installed {})",
                self.k_addrs.len()
            ));
        }
        if chunk >= self.max_chunks {
            return Err(format!(
                "shared KV chunk {chunk} exceeds cache table of {} chunks",
                self.max_chunks
            ));
        }
        self.k_addrs.push(k_addr);
        self.v_addrs.push(v_addr);
        self.idx_addrs.push(idx_addr);
        self.refresh_tables(stream)
    }

    /// Check one append and make room for it: its rows and the token count
    /// after it.
    fn append_begin(
        &mut self,
        k: &DeviceBuf<f32>,
        v: &DeviceBuf<f32>,
        idx_k: &DeviceBuf<f32>,
        stream: &GpuStream,
    ) -> Result<(usize, usize), String> {
        if k.len() % self.key_length != 0
            || v.len() != (k.len() / self.key_length) * self.value_length
            || idx_k.len() != (k.len() / self.key_length) * self.indexer_length
        {
            return Err("sparse cache append rows have mismatched widths".into());
        }
        let t = k.len() / self.key_length;
        if t == 0 {
            return Err("sparse cache append received no tokens".into());
        }
        let new_tokens = self
            .tokens
            .checked_add(t)
            .ok_or("sparse cache token count overflow")?;
        self.ensure_chunks(new_tokens, stream)?;
        Ok((t, new_tokens))
    }

    /// Append `t` tokens.  `k`, `v` and `idx_k` are FP32 device rows, each
    /// `[t, width]`.  `idx_k` must already be the LayerNormed indexer key.
    /// The kernel rounds them to the cache format and stores them at the token
    /// positions `self.tokens .. self.tokens + t`.
    pub fn append_device(
        &mut self,
        k: &DeviceBuf<f32>,
        v: &DeviceBuf<f32>,
        idx_k: &DeviceBuf<f32>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let (t, new_tokens) = self.append_begin(k, v, idx_k, stream)?;
        gpu::nano_sparse_store_kv(
            k,
            v,
            idx_k,
            &self.k_table,
            &self.v_table,
            &self.idx_table,
            self.tokens,
            t,
            self.chunk_size,
            self.format,
            Some(stream),
        )?;
        self.tokens = new_tokens;
        Ok(())
    }

    /// [`Self::append_device`] for indexer keys before their LayerNorm, which
    /// runs in the same launch.  `idx_out` receives the normalized F32 keys.
    #[allow(clippy::too_many_arguments)]
    pub fn append_device_raw(
        &mut self,
        k: &DeviceBuf<f32>,
        v: &DeviceBuf<f32>,
        idx_k_raw: &DeviceBuf<f32>,
        norm_w: &DeviceBuf<f32>,
        norm_b: &DeviceBuf<f32>,
        eps: f32,
        idx_out: Option<&mut DeviceBuf<f32>>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let (t, new_tokens) = self.append_begin(k, v, idx_k_raw, stream)?;
        gpu::nano_sparse_norm_store_kv(
            k,
            v,
            idx_k_raw,
            norm_w,
            norm_b,
            &self.k_table,
            &self.v_table,
            &self.idx_table,
            idx_out,
            self.tokens,
            t,
            self.chunk_size,
            self.format,
            eps,
            Some(stream),
        )?;
        self.tokens = new_tokens;
        Ok(())
    }

    /// Keep only the first `tokens` rows.  Storage is not cleared; the next
    /// append overwrites the rejected suffix.  This is the MTP/verify rollback
    /// primitive: KV appends have no side effects outside the cache length.
    pub fn truncate(&mut self, tokens: usize) -> Result<(), String> {
        if tokens > self.tokens {
            return Err(format!(
                "sparse cache truncate to {tokens} exceeds stored {} tokens",
                self.tokens
            ));
        }
        // Rows from `tokens` on will be rewritten; the kept cells must stay
        // below the length.
        if let Some(r) = self.idx_reuse.as_mut() {
            if r.full_pos.is_some_and(|p| p > tokens) {
                r.full_pos = None;
            }
        }
        self.tokens = tokens;
        Ok(())
    }

    /// Claim `tokens` rows of an empty cache, to be filled through [`Self::row_spans`].
    pub fn resume_at(&mut self, tokens: usize, stream: &GpuStream) -> Result<(), String> {
        self.ensure_chunks(tokens, stream)?;
        self.tokens = tokens;
        Ok(())
    }

    /// `(device address, bytes)` of every run of stored bytes in the first
    /// `tokens` rows, in an order that does not depend on how chunks were
    /// allocated.
    pub fn row_spans(&self, tokens: usize) -> Result<Vec<(u64, usize)>, String> {
        if tokens > self.max_tokens {
            return Err(format!(
                "sparse cache span request {tokens} exceeds capacity {}",
                self.max_tokens
            ));
        }
        let mut spans = Vec::new();
        for (chunks, addrs, width) in [
            (&self.k_chunks, &self.k_addrs, self.key_length),
            (&self.v_chunks, &self.v_addrs, self.value_length),
            (&self.idx_chunks, &self.idx_addrs, self.indexer_length),
        ] {
            for chunk in 0..tokens.div_ceil(self.chunk_size) {
                let base = if self.external {
                    addrs.get(chunk).copied()
                } else {
                    chunks.get(chunk).map(|c| c.device_ptr() as u64)
                }
                .ok_or_else(|| format!("sparse cache chunk {chunk} is missing"))?;
                let rows = (tokens - chunk * self.chunk_size).min(self.chunk_size);
                for (part, stride) in row_parts(self.format, self.chunk_size, width) {
                    spans.push((base + part as u64, rows * stride));
                }
            }
        }
        Ok(spans)
    }

    /// Keep only the newest `keep` rows, shifted to positions `0..keep`.
    /// This is used by the MTP draft cache's small rolling window.  Rows are
    /// copied through a temporary device buffer so overlapping moves are safe.
    pub fn keep_last(&mut self, keep: usize, stream: &GpuStream) -> Result<(), String> {
        self.keep_sink_and_last(0, keep, stream)
    }

    /// Keep the first `sink` rows in place (`0..sink`) to preserve BOS/prompt
    /// attention sinks, and shift the newest `total_keep - sink` rows into
    /// positions `sink..total_keep`.  Rows are copied through a temporary
    /// device buffer so overlapping moves are safe.
    pub fn keep_sink_and_last(
        &mut self,
        sink: usize,
        total_keep: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if let Some(r) = self.idx_reuse.as_mut() {
            r.full_pos = None;
        }
        if self.slabs.is_none() {
            return Err("keep_sink_and_last is not supported for shared KV chunks".into());
        }
        if total_keep > self.tokens {
            return Err(format!(
                "sparse cache keep_sink_and_last {total_keep} exceeds stored {} tokens",
                self.tokens
            ));
        }
        if total_keep == self.tokens {
            return Ok(());
        }
        if total_keep == 0 {
            self.tokens = 0;
            return Ok(());
        }
        let sink = sink.min(total_keep);
        let tail = total_keep - sink;
        if tail == 0 {
            self.tokens = sink;
            return Ok(());
        }
        let first = self.tokens - tail;
        let (cs, format) = (self.chunk_size, self.format);
        for (chunks, width) in [
            (&self.k_addrs, self.key_length),
            (&self.v_addrs, self.value_length),
            (&self.idx_addrs, self.indexer_length),
        ] {
            for (base, stride) in row_parts(format, cs, width) {
                move_rows(chunks, base, stride, cs, first, sink, tail, stream)?;
            }
        }
        self.tokens = total_keep;
        Ok(())
    }

    /// Read the stored bytes of one token's row: its values, then its FP8 scale
    /// bytes.  This is intended for checks, not the hot path.
    fn read_row(
        &self,
        addrs: &[u64],
        width: usize,
        token: usize,
        stream: &GpuStream,
    ) -> Result<Vec<u8>, String> {
        if token >= self.tokens {
            return Err(format!(
                "sparse cache token {token} is outside {} stored tokens",
                self.tokens
            ));
        }
        let chunk = token / self.chunk_size;
        let off = token - chunk * self.chunk_size;
        let base = addrs
            .get(chunk)
            .copied()
            .ok_or_else(|| format!("sparse cache chunk {chunk} is missing"))?;
        let mut out = vec![0u8; self.format.row_bytes(width)];
        let mut done = 0;
        for (part, stride) in row_parts(self.format, self.chunk_size, width) {
            let to = &mut out[done..done + stride];
            gpu::memcpy_d2h_async(
                to.as_mut_ptr() as *mut std::ffi::c_void,
                (base + (part + off * stride) as u64) as *const std::ffi::c_void,
                stride,
                Some(stream),
            )?;
            done += stride;
        }
        stream.sync()?;
        Ok(out)
    }

    fn decode_row(&self, row: &[u8], width: usize) -> Vec<f32> {
        match self.format {
            KvFormat::F16 => row
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            KvFormat::Fp8 => {
                let (codes, scales) = row.split_at(width);
                let groups = codes.chunks(FP8_KV_GROUP).zip(scales);
                groups
                    .flat_map(|(group, &scale)| group.iter().map(move |&c| fp8::decode(c, scale)))
                    .collect()
            }
        }
    }

    pub fn read_k_raw(&self, token: usize, stream: &GpuStream) -> Result<Vec<u8>, String> {
        self.read_row(&self.k_addrs, self.key_length, token, stream)
    }

    pub fn read_v_raw(&self, token: usize, stream: &GpuStream) -> Result<Vec<u8>, String> {
        self.read_row(&self.v_addrs, self.value_length, token, stream)
    }

    pub fn read_idx_raw(&self, token: usize, stream: &GpuStream) -> Result<Vec<u8>, String> {
        self.read_row(&self.idx_addrs, self.indexer_length, token, stream)
    }

    pub fn read_k(&self, token: usize, stream: &GpuStream) -> Result<Vec<f32>, String> {
        Ok(self.decode_row(&self.read_k_raw(token, stream)?, self.key_length))
    }

    pub fn read_v(&self, token: usize, stream: &GpuStream) -> Result<Vec<f32>, String> {
        Ok(self.decode_row(&self.read_v_raw(token, stream)?, self.value_length))
    }

    pub fn read_idx(&self, token: usize, stream: &GpuStream) -> Result<Vec<f32>, String> {
        Ok(self.decode_row(&self.read_idx_raw(token, stream)?, self.indexer_length))
    }
}

/// Where the rows of a chunk lie: `(first byte, bytes per row)` of the values,
/// and for FP8 of the scale bytes behind them.
fn row_parts(format: KvFormat, chunk_size: usize, width: usize) -> Vec<(usize, usize)> {
    match format {
        KvFormat::F16 => vec![(0, width * 2)],
        KvFormat::Fp8 => vec![(0, width), (chunk_size * width, width.div_ceil(FP8_KV_GROUP))],
    }
}

/// Copy `count` rows from position `from` to position `to` in one part of a
/// chunk list, through a temporary buffer.
#[allow(clippy::too_many_arguments)]
fn move_rows(
    chunks: &[u64],
    base: usize,
    stride: usize,
    chunk_size: usize,
    from: usize,
    to: usize,
    count: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    let mut tmp =
        DeviceBuf::<u8>::alloc(count.checked_mul(stride).ok_or("cache size overflow")?)?;
    // Runs of rows that stay inside one chunk: (chunk, first byte, row, rows).
    let runs = |start: usize| {
        let mut done = 0;
        std::iter::from_fn(move || {
            let pos = start + done;
            let off = pos % chunk_size;
            let take = (chunk_size - off).min(count - done);
            let run = (pos / chunk_size, base + off * stride, done, take);
            done += take;
            (take > 0).then_some(run)
        })
    };
    for (chunk, byte, row, rows) in runs(from) {
        gpu::memcpy_d2d_async(
            tmp.device_ptr_mut().wrapping_byte_add(row * stride),
            (chunks[chunk] + byte as u64) as *const std::ffi::c_void,
            rows * stride,
            Some(stream),
        )?;
    }
    for (chunk, byte, row, rows) in runs(to) {
        gpu::memcpy_d2d_async(
            (chunks[chunk] + byte as u64) as *mut std::ffi::c_void,
            tmp.device_ptr().wrapping_byte_add(row * stride),
            rows * stride,
            Some(stream),
        )?;
    }
    Ok(())
}

/// Sparse-attention KV caches for all sparse layers of a model.
pub struct SparseKvCache {
    pub cfg: NanoConfig,
    pub layers: Vec<Option<SparseKvLayerCache>>,
    pub max_tokens: usize,
    pub format: KvFormat,
}

impl SparseKvCache {
    /// Bytes of one shared 4,096-token chunk across every sparse layer.
    pub fn shared_chunk_bytes(cfg: &NanoConfig) -> usize {
        let row: usize = [cfg.key_length, cfg.value_length, cfg.indexer_head_size]
            .map(|width| cfg.kv_format.row_bytes(width))
            .iter()
            .sum();
        (0..cfg.n_layer)
            .filter(|&il| !cfg.is_gdp(il))
            .count()
            * SPARSE_KV_CHUNK
            * row
    }

    pub fn new(
        cfg: &NanoConfig,
        max_tokens: usize,
        format: KvFormat,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        Self::new_with_mode(cfg, max_tokens, format, false, stream)
    }

    /// Construct the sparse caches without allocating chunk storage.  The
    /// caller installs chunks from the shared KV/expert arena as the context
    /// grows.
    pub fn new_external(
        cfg: &NanoConfig,
        max_tokens: usize,
        format: KvFormat,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        Self::new_with_mode(cfg, max_tokens, format, true, stream)
    }

    fn new_with_mode(
        cfg: &NanoConfig,
        max_tokens: usize,
        format: KvFormat,
        external: bool,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(cfg.n_layer);
        // One storage for all layers, so that a slab is large.
        let mut slabs = None;
        let mut offset = 0;
        for il in 0..cfg.n_layer {
            if cfg.is_gdp(il) {
                layers.push(None);
            } else {
                let mut cache = SparseKvLayerCache::new_external(
                    cfg.key_length,
                    cfg.value_length,
                    cfg.indexer_head_size,
                    max_tokens,
                    format,
                    stream,
                )?;
                if !external {
                    let shared = slabs.get_or_insert_with(|| {
                        let sparse = (0..cfg.n_layer).filter(|&il| !cfg.is_gdp(il)).count();
                        Rc::new(RefCell::new(KvSlabs {
                            set_bytes: sparse * cache.set_bytes(),
                            max_chunks: cache.max_chunks,
                            slabs: Vec::new(),
                        }))
                    });
                    cache.slabs = Some((shared.clone(), offset));
                    offset += cache.set_bytes();
                }
                layers.push(Some(cache));
            }
        }
        Ok(Self {
            cfg: cfg.clone(),
            layers,
            max_tokens,
            format,
        })
    }

    /// Number of shared chunks installed in every sparse layer.
    pub fn installed_chunks(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .next()
            .map(|l| l.chunk_count())
            .unwrap_or(0)
    }

    /// Install one shared arena chunk for token chunk `chunk`.  The arena
    /// holds one 4,096-token KV slab per sparse layer, in layer order.
    pub fn install_shared_chunk(
        &mut self,
        chunk: usize,
        base: u64,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let mut off = base;
        for layer in self.layers.iter_mut().flatten() {
            let k = off;
            let v = k + layer.chunk_bytes(layer.key_length) as u64;
            let idx = v + layer.chunk_bytes(layer.value_length) as u64;
            layer.install_chunk(chunk, k, v, idx, stream)?;
            off = idx + layer.chunk_bytes(layer.indexer_length) as u64;
        }
        Ok(())
    }

    pub fn layer(&self, layer: usize) -> Option<&SparseKvLayerCache> {
        self.layers.get(layer).and_then(|l| l.as_ref())
    }

    pub fn layer_mut(&mut self, layer: usize) -> Option<&mut SparseKvLayerCache> {
        self.layers.get_mut(layer).and_then(|l| l.as_mut())
    }

    /// Token count of the first sparse layer.  Callers append the same tokens
    /// to every layer, so all caches agree.
    pub fn tokens(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .next()
            .map(|l| l.tokens())
            .unwrap_or(0)
    }

    /// Truncate every sparse layer to `tokens` rows.  Used to roll back a
    /// tentative verification batch to its accepted prefix.
    pub fn truncate(&mut self, tokens: usize) -> Result<(), String> {
        for layer in self.layers.iter_mut().flatten() {
            layer.truncate(tokens)?;
        }
        Ok(())
    }

    /// Claim `tokens` rows in every sparse layer, to be filled through
    /// [`Self::row_spans`].
    pub fn resume_at(&mut self, tokens: usize, stream: &GpuStream) -> Result<(), String> {
        for layer in self.layers.iter_mut().flatten() {
            layer.resume_at(tokens, stream)?;
        }
        Ok(())
    }

    /// Concatenated `(device address, bytes)` runs of every sparse layer for
    /// the first `tokens` rows, in layer order.
    pub fn row_spans(&self, tokens: usize) -> Result<Vec<(u64, usize)>, String> {
        let mut spans = Vec::new();
        for layer in self.layers.iter().flatten() {
            spans.extend(layer.row_spans(tokens)?);
        }
        Ok(spans)
    }
}

struct NanoSparseLayer {
    q: GpuQuantMatrix,
    k: GpuQuantMatrix,
    v: GpuQuantMatrix,
    output: GpuQuantMatrix,
    idx_k: GpuQuantMatrix,
    idx_q_b: GpuQuantMatrix,
    idx_proj: DeviceBuf<f32>,
    idx_k_norm_w: DeviceBuf<f32>,
    idx_k_norm_b: DeviceBuf<f32>,
    idx_q_norm_w: DeviceBuf<f32>,
    idx_q_norm_b: DeviceBuf<f32>,
}

pub struct NanoSparseModel {
    pub cfg: NanoConfig,
    layers: Vec<Option<NanoSparseLayer>>,
    indexer_scale: f32,
    attention_scale: f32,
}

fn load_vec(
    gguf: &GgufFile,
    name: &str,
    stream: &GpuStream,
) -> Result<DeviceBuf<f32>, String> {
    let (_, values) = crate::tensor::load_tensor_f32(gguf, name)?;
    gpu::upload_slice_pinned(&values, Some(stream))
}

fn load_matrix(
    gguf: &GgufFile,
    name: &str,
    stream: &GpuStream,
) -> Result<GpuQuantMatrix, String> {
    GpuQuantMatrix::upload(gguf, name, stream)
}

fn check_len(name: &str, got: usize, want: usize) -> Result<(), String> {
    if got != want {
        return Err(format!("{name}: expected {want} values, got {got}"));
    }
    Ok(())
}

fn check_shape(
    name: &str,
    matrix: &GpuQuantMatrix,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    if matrix.rows != rows || matrix.cols != cols {
        return Err(format!(
            "{name}: expected shape [{rows} x {cols}], got [{} x {}]",
            matrix.rows, matrix.cols
        ));
    }
    Ok(())
}

/// Diagnostic outputs of one sparse layer call.  `k`/`v`/`idx_k` are the F32
/// projection/normalization values before the cache rounds them.
pub struct SparseForwardDebug {
    pub q: DeviceBuf<f32>,
    pub k: DeviceBuf<f32>,
    pub v: DeviceBuf<f32>,
    pub idx_k_raw: DeviceBuf<f32>,
    pub idx_k: DeviceBuf<f32>,
    pub idx_q_norm: Option<DeviceBuf<f32>>,
    pub idx_q: Option<DeviceBuf<f32>>,
    pub idx_w: Option<DeviceBuf<f32>>,
    pub scores: Option<DeviceBuf<f32>>,
    /// Filled by [`NanoSparseModel::forward_debug`] and past top_k tokens.
    pub selected: DeviceBuf<u32>,
    pub n_selected: Vec<i32>,
    pub attn_out: DeviceBuf<f32>,
    pub update: DeviceBuf<f32>,
}

/// Debug-only raw-score capture for the old-vs-new top-k comparison.  When
/// `SWIK_DUMP_TOPK_SCORES` names a file, the first ordinary decode with at
/// least `MULTI_TOPK_MIN_CELLS` cells writes that layer's f32 scores there in
/// little-endian order.  The variable is read once; leaving it unset costs a
/// cached check per sparse decode layer.  Off by default.
fn maybe_dump_topk_scores(
    scores: &DeviceBuf<f32>,
    n_total: usize,
    layer: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};

    static PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static DUMPED: AtomicBool = AtomicBool::new(false);
    if n_total < MULTI_TOPK_MIN_CELLS {
        return Ok(());
    }
    let path = PATH.get_or_init(|| {
        std::env::var_os("SWIK_DUMP_TOPK_SCORES").map(std::path::PathBuf::from)
    });
    let Some(path) = path.as_deref() else {
        return Ok(());
    };
    if DUMPED.swap(true, Ordering::SeqCst) {
        return Ok(());
    }
    let host = scores.to_vec(Some(stream))?;
    let values = host
        .get(..n_total)
        .ok_or_else(|| format!("top-k score dump: have {} values, need {n_total}", host.len()))?;
    let mut bytes = Vec::with_capacity(n_total * std::mem::size_of::<f32>());
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(path, &bytes)
        .map_err(|e| format!("top-k score dump {}: {e}", path.display()))?;
    eprintln!(
        "[topk-dump] layer={layer} n={n_total} bytes={} -> {}",
        bytes.len(),
        path.display()
    );
    Ok(())
}

impl NanoSparseModel {
    pub fn from_cpu(cpu: &NanoCpuModel, stream: &GpuStream) -> Result<Self, String> {
        let cfg = cpu.cfg.clone();
        let e = cfg.n_embd;
        if cfg.key_length != SPARSE_KEY_DIM
            || cfg.value_length != SPARSE_VALUE_DIM
            || cfg.indexer_head_size != SPARSE_INDEXER_DIM
            || cfg.indexer_n_head != 4
            || cfg.indexer_top_k != 2048
        {
            return Err(format!(
                "unsupported sparse attention dimensions: key={}, value={}, indexer={}x{}, top_k={}",
                cfg.key_length,
                cfg.value_length,
                cfg.indexer_n_head,
                cfg.indexer_head_size,
                cfg.indexer_top_k
            ));
        }
        // The multi-block decode top-k uses one device scratch buffer on the
        // compute stream.  Allocate and clear it here, at model load and
        // before any graph capture, so the decode path itself never allocates
        // or memsets.
        gpu::nano_sparse_topk_multi_prepare(Some(stream))?;
        let gguf = &cpu.gguf;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            if cfg.is_gdp(il) {
                layers.push(None);
                continue;
            }
            if cfg.n_head_kv[il] != 1 {
                return Err(format!(
                    "sparse layer {il} has {} KV heads, expected 1",
                    cfg.n_head_kv[il]
                ));
            }
            let q = load_matrix(gguf, &format!("blk.{il}.attn_q.weight"), stream)?;
            let k = load_matrix(gguf, &format!("blk.{il}.attn_k.weight"), stream)?;
            let v = load_matrix(gguf, &format!("blk.{il}.attn_v.weight"), stream)?;
            let output =
                load_matrix(gguf, &format!("blk.{il}.attn_output.weight"), stream)?;
            let idx_k =
                load_matrix(gguf, &format!("blk.{il}.indexer.attn_k.weight"), stream)?;
            let idx_q_b = load_matrix(
                gguf,
                &format!("blk.{il}.indexer.attn_q_b.weight"),
                stream,
            )?;

            check_shape(
                &format!("blk.{il}.attn_q.weight"),
                &q,
                cfg.n_head * cfg.key_length,
                e,
            )?;
            check_shape(
                &format!("blk.{il}.attn_k.weight"),
                &k,
                cfg.key_length,
                e,
            )?;
            check_shape(
                &format!("blk.{il}.attn_v.weight"),
                &v,
                cfg.value_length,
                e,
            )?;
            check_shape(
                &format!("blk.{il}.attn_output.weight"),
                &output,
                e,
                cfg.n_head * cfg.value_length,
            )?;
            check_shape(
                &format!("blk.{il}.indexer.attn_k.weight"),
                &idx_k,
                cfg.indexer_head_size,
                e,
            )?;
            check_shape(
                &format!("blk.{il}.indexer.attn_q_b.weight"),
                &idx_q_b,
                cfg.indexer_head_size * cfg.indexer_n_head,
                e,
            )?;

            let (_, idx_proj) = crate::tensor::load_tensor_f32(
                gguf,
                &format!("blk.{il}.indexer.proj.weight"),
            )?;
            check_len(
                &format!("blk.{il}.indexer.proj.weight"),
                idx_proj.len(),
                cfg.indexer_n_head * e,
            )?;
            let idx_proj = gpu::upload_slice_pinned(&idx_proj, Some(stream))?;

            let idx_k_norm_w =
                load_vec(gguf, &format!("blk.{il}.indexer.k_norm.weight"), stream)?;
            let idx_k_norm_b =
                load_vec(gguf, &format!("blk.{il}.indexer.k_norm.bias"), stream)?;
            let idx_q_norm_w =
                load_vec(gguf, &format!("blk.{il}.indexer.q_norm.weight"), stream)?;
            let idx_q_norm_b =
                load_vec(gguf, &format!("blk.{il}.indexer.q_norm.bias"), stream)?;
            check_len(
                &format!("blk.{il}.indexer.k_norm.weight"),
                idx_k_norm_w.len(),
                cfg.indexer_head_size,
            )?;
            check_len(
                &format!("blk.{il}.indexer.k_norm.bias"),
                idx_k_norm_b.len(),
                cfg.indexer_head_size,
            )?;
            check_len(
                &format!("blk.{il}.indexer.q_norm.weight"),
                idx_q_norm_w.len(),
                e,
            )?;
            check_len(
                &format!("blk.{il}.indexer.q_norm.bias"),
                idx_q_norm_b.len(),
                e,
            )?;

            layers.push(Some(NanoSparseLayer {
                q,
                k,
                v,
                output,
                idx_k,
                idx_q_b,
                idx_proj,
                idx_k_norm_w,
                idx_k_norm_b,
                idx_q_norm_w,
                idx_q_norm_b,
            }));
        }

        let indexer_scale =
            1.0 / ((cfg.indexer_n_head * cfg.indexer_head_size) as f32).sqrt();
        let attention_scale = 1.0 / (cfg.key_length as f32).sqrt();
        Ok(Self {
            cfg,
            layers,
            indexer_scale,
            attention_scale,
        })
    }

    fn quant_matmul_from_q8(
        &self,
        x_q8: &DeviceBuf<u8>,
        w: &GpuQuantMatrix,
        m: usize,
        n: usize,
        k: usize,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let mut y = DeviceBuf::<f32>::alloc(m * n)?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            x_q8,
            &w.data,
            &mut y,
            w.exec_type,
            m,
            n,
            k,
            Some(stream),
        )?;
        Ok(y)
    }

    fn quant_matmul(
        &self,
        x: &DeviceBuf<f32>,
        w: &GpuQuantMatrix,
        m: usize,
        n: usize,
        k: usize,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        if m == 0
            || k % 32 != 0
            || x.len() < m * k
            || w.rows != n
            || w.cols != k
        {
            return Err(format!(
                "sparse quant_matmul size mismatch (m={m}, n={n}, k={k})"
            ));
        }
        let mut x_q8 = DeviceBuf::<u8>::alloc(m * (k / 32) * 40)?;
        gpu::quantize_q8_1_f32(x, &mut x_q8, m * k, Some(stream))?;
        self.quant_matmul_from_q8(&x_q8, w, m, n, k, stream)
    }

    fn forward_all(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        x_q8: Option<&DeviceBuf<u8>>,
        t: usize,
        cache: &mut SparseKvLayerCache,
        force_indexer: bool,
        stream: &GpuStream,
    ) -> Result<SparseForwardDebug, String> {
        let l = self
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .ok_or_else(|| format!("layer {layer} is not a sparse-attention layer"))?;
        let cfg = &self.cfg;
        let e = cfg.n_embd;
        let n_head = cfg.n_head;
        let kd = cfg.key_length;
        let vd = cfg.value_length;
        let idx_heads = cfg.indexer_n_head;
        let idx_dim = cfg.indexer_head_size;
        let top_k = cfg.indexer_top_k;
        if t == 0 || t > 16 {
            return Err(format!("sparse layer expects 1..16 tokens, got {t}"));
        }
        if x.len() < t * e {
            return Err("sparse layer input has too few tokens".into());
        }
        let first_pos = cache.tokens();
        let n_total = first_pos
            .checked_add(t)
            .ok_or("sparse layer token count overflow")?;
        if n_total > cache.max_tokens() {
            return Err(format!(
                "sparse layer needs {n_total} cache tokens, capacity is {}",
                cache.max_tokens()
            ));
        }
        if n_total > cfg.context_length {
            return Err(format!(
                "sparse layer context {n_total} exceeds model context {}",
                cfg.context_length
            ));
        }

        nano_profile::span_begin("sparse_proj", stream);
        let quantized;
        let x_q8 = match x_q8 {
            Some(q8) => q8,
            None => {
                let mut q8 = DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(t * e))?;
                gpu::quantize_q8_1_f32(x, &mut q8, t * e, Some(stream))?;
                quantized = q8;
                &quantized
            }
        };
        // The four projections in one launch.
        let mut q = DeviceBuf::<f32>::alloc(t * n_head * kd)?;
        let mut k = DeviceBuf::<f32>::alloc(t * kd)?;
        let mut v = DeviceBuf::<f32>::alloc(t * vd)?;
        let mut idx_k_raw = DeviceBuf::<f32>::alloc(t * idx_dim)?;
        let mut jobs = [
            (&l.q, &mut q),
            (&l.k, &mut k),
            (&l.v, &mut v),
            (&l.idx_k, &mut idx_k_raw),
        ]
        .map(|(w, y)| gpu::QuantGemv {
            x_q8,
            w: &w.data,
            exec_type: w.exec_type,
            n: w.rows,
            k: w.cols,
            y,
        });
        gpu::quant_gemv_multi_f32(&mut jobs, t, Some(stream))?;
        let mut idx_k = DeviceBuf::<f32>::alloc(t * idx_dim)?;
        nano_profile::span_end(stream);
        nano_profile::span_begin("sparse_cache", stream);
        cache.append_device_raw(
            &k,
            &v,
            &idx_k_raw,
            &l.idx_k_norm_w,
            &l.idx_k_norm_b,
            cfg.layer_norm_eps,
            Some(&mut idx_k),
            stream,
        )?;
        nano_profile::span_end(stream);
        if cache.tokens() != n_total {
            return Err("sparse cache did not advance by the requested tokens".into());
        }

        let indexer_active = n_total > top_k;
        let compute_indexer = indexer_active || force_indexer;
        // SWIK_IDX_REUSE on one-token decode.  `reuse_from` is the cache length
        // of the full scan whose kept cells this token rescores; `None` runs a
        // full scan, which also refills the kept cells.
        if let Some(c) = idx_reuse_config().filter(|c| t == 1 && indexer_active && c.keep <= top_k) {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[idx-reuse] inactive: keep {} is not above top-k {top_k}", c.keep);
            }
        }
        let reuse_cfg = idx_reuse_config().filter(|c| {
            t == 1
                && indexer_active
                && !force_indexer
                && c.keep > top_k
                && n_total >= MULTI_TOPK_MIN_CELLS.max(2 * c.keep)
        });
        let mut reuse_state = match reuse_cfg {
            Some(c) => Some(match cache.idx_reuse.take() {
                Some(r) => r,
                None => IdxReuse {
                    list: DeviceBuf::<u32>::alloc(c.keep)?,
                    full_pos: None,
                    scores: DeviceBuf::<f32>::alloc(c.keep + c.every)?,
                    exact: None,
                    common: None,
                    common_seen: 0,
                },
            }),
            None => None,
        };
        let reuse_from = match (reuse_cfg, reuse_state.as_ref()) {
            (Some(c), Some(r)) => r.full_pos.filter(|&p| p < n_total && n_total - p < c.every),
            _ => None,
        };
        let run_full_scan = reuse_from.is_none() || reuse_cfg.is_some_and(|c| c.diag);
        // Up to top_k tokens every row attends to all its cells, and the
        // attention kernel needs no list for that.
        let listed = compute_indexer;
        let mut selected = DeviceBuf::<u32>::alloc(if listed { t * top_k } else { 1 })?;
        let mut idx_q_norm = None;
        let mut idx_q = None;
        let mut idx_w = None;
        let mut scores = if compute_indexer {
            if force_indexer {
                Some(DeviceBuf::<f32>::alloc(t * n_total)?)
            } else {
                Some(cache.take_indexer_scores(t * n_total)?)
            }
        } else {
            None
        };
        if compute_indexer {
            nano_profile::span_begin("sparse_indexer", stream);
            if force_indexer {
                idx_q_norm = Some(DeviceBuf::<f32>::alloc(t * e)?);
            }
            let mut q_norm_q8 = DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(t * e))?;
            gpu::nano_sparse_layernorm_q8_f32(
                x,
                &l.idx_q_norm_w,
                &l.idx_q_norm_b,
                idx_q_norm.as_mut(),
                &mut q_norm_q8,
                t,
                e,
                cfg.layer_norm_eps,
                Some(stream),
            )?;
            let iq = self.quant_matmul_from_q8(
                &q_norm_q8,
                &l.idx_q_b,
                t,
                idx_heads * idx_dim,
                e,
                stream,
            )?;
            let mut iw = DeviceBuf::<f32>::alloc(t * idx_heads)?;
            gpu::matmul_f32(x, &l.idx_proj, &mut iw, t, idx_heads, e, Some(stream))?;
            if run_full_scan {
                gpu::nano_sparse_indexer_scores_f32(
                    &iq,
                    &iw,
                    cache.idx_table(),
                    scores
                        .as_mut()
                        .ok_or("sparse indexer score workspace is missing")?,
                    t,
                    n_total,
                    n_total,
                    cache.chunk_size(),
                    cache.format(),
                    self.indexer_scale,
                    Some(stream),
                )?;
            }
            if let (Some(from), Some(r)) = (reuse_from, reuse_state.as_mut()) {
                let m = r.list.len();
                gpu::nano_sparse_indexer_scores_list_f32(
                    &iq,
                    &iw,
                    cache.idx_table(),
                    &r.list,
                    m,
                    from,
                    m + (n_total - from),
                    n_total,
                    &mut r.scores,
                    cache.chunk_size(),
                    cache.format(),
                    self.indexer_scale,
                    Some(stream),
                )?;
            }
            if t == 1 && !force_indexer && run_full_scan {
                maybe_dump_topk_scores(
                    scores
                        .as_ref()
                        .ok_or("sparse top-k scores are missing")?,
                    n_total,
                    layer,
                    stream,
                )?;
            }
            idx_q = Some(iq);
            idx_w = Some(iw);
            nano_profile::span_end(stream);
        }

        let mut selected_counts_host: Option<Vec<i32>> = None;
        if t > 1 {
            if cache.verify_idx.is_none() {
                cache.verify_idx = Some(SparseVerifyIdx {
                    pinned: HostPinnedBuf::alloc(64 * std::mem::size_of::<i32>(), false)?,
                    second_half: false,
                    allowed_dev: DeviceBuf::<i32>::alloc(16)?,
                    nsel_dev: DeviceBuf::<i32>::alloc(16)?,
                });
            }
            let vi = cache.verify_idx.as_mut().unwrap();
            // Two calls may be queued before the host waits for the stream.
            vi.second_half = !vi.second_half;
            let host = unsafe {
                (vi.pinned.as_mut_ptr() as *mut i32).add(if vi.second_half { 32 } else { 0 })
            };
            let buf = unsafe { std::slice::from_raw_parts_mut(host, 32) };
            let mut nsel = Vec::with_capacity(t);
            for i in 0..t {
                let allowed = (first_pos + i + 1) as i32;
                let s = ((first_pos + i + 1).min(top_k)) as i32;
                buf[i] = allowed;
                buf[16 + i] = s;
                nsel.push(s);
            }
            selected_counts_host = Some(nsel);
            let bytes = t * std::mem::size_of::<i32>();
            gpu::memcpy_h2d_async(
                vi.allowed_dev.as_mut_ptr() as *mut std::ffi::c_void,
                host as *const std::ffi::c_void,
                bytes,
                Some(stream),
            )?;
            gpu::memcpy_h2d_async(
                vi.nsel_dev.as_mut_ptr() as *mut std::ffi::c_void,
                unsafe { host.add(16) } as *const std::ffi::c_void,
                bytes,
                Some(stream),
            )?;
        }
        let n_allowed_ref = if t > 1 {
            Some(&cache.verify_idx.as_ref().unwrap().allowed_dev)
        } else {
            None
        };
        let nsel_ref = if t > 1 {
            Some(&cache.verify_idx.as_ref().unwrap().nsel_dev)
        } else {
            None
        };
        let fixed_n = if t == 1 { n_total } else { 0 };
        let fixed_n_selected = if t == 1 {
            n_total.min(top_k)
        } else {
            0
        };

        nano_profile::span_begin("sparse_select", stream);
        if indexer_active {
            // Decode is the only path that uses the multi-block scratch, and
            // only above the crossover where its extra launches pay off.
            // Prompt, verify and one-token MTP calls keep the single-block
            // kernel.
            let scores = scores.as_ref().ok_or("sparse top-k scores are missing")?;
            let verify_rows = verify_multi_topk()
                && t > 1
                && (0..t).all(|i| first_pos + i + 1 >= MULTI_TOPK_MIN_CELLS.max(top_k + 1));
            if let (Some(from), Some(r)) = (reuse_from, reuse_state.as_mut()) {
                // Top-k over the candidates, then candidate positions to
                // cells.  Kept cells are ascending and below `from`, the new
                // cells follow, so the cells stay ascending.
                let m = r.list.len();
                let n_cand = m + (n_total - from);
                gpu::nano_sparse_topk_f32(
                    &r.scores,
                    None,
                    n_cand,
                    &mut selected,
                    1,
                    n_cand,
                    top_k,
                    Some(stream),
                )?;
                gpu::nano_sparse_candidates_to_cells_u32(
                    &mut selected,
                    &r.list,
                    m,
                    from,
                    top_k,
                    Some(stream),
                )?;
                if reuse_cfg.is_some_and(|c| c.diag) {
                    if r.exact.is_none() {
                        r.exact = Some(DeviceBuf::<u32>::alloc(top_k)?);
                    }
                    if r.common.is_none() {
                        r.common = Some(DeviceBuf::<u32>::from_slice(&[0u32], None)?);
                        r.common_seen = 0;
                    }
                    let exact = r.exact.as_mut().unwrap();
                    gpu::nano_sparse_topk_multi_f32(
                        scores,
                        None,
                        n_total,
                        exact,
                        1,
                        n_total,
                        top_k,
                        Some(stream),
                    )?;
                    let common = r.common.as_mut().unwrap();
                    gpu::nano_sparse_count_common_u32(
                        &selected,
                        r.exact.as_ref().unwrap(),
                        top_k,
                        common,
                        Some(stream),
                    )?;
                    let total = common.to_vec(Some(stream))?[0];
                    let recall = total.wrapping_sub(r.common_seen) as f64 / top_k as f64;
                    r.common_seen = total;
                    let mut stats = recall_stats();
                    let s = stats.entry(layer).or_insert(RecallStats { min: f64::INFINITY, ..Default::default() });
                    s.checked += 1;
                    s.sum += recall;
                    s.min = s.min.min(recall);
                }
            } else if verify_rows {
                // Opt-in: one multi-block launch per verify row, each with its
                // own causal length.  Same cells as the single-block kernel.
                for i in 0..t {
                    gpu::nano_sparse_topk_multi_row_f32(
                        scores,
                        i,
                        first_pos + i + 1,
                        &mut selected,
                        n_total,
                        top_k,
                        Some(stream),
                    )?;
                }
            } else if t == 1 && n_allowed_ref.is_none() && fixed_n >= MULTI_TOPK_MIN_CELLS {
                gpu::nano_sparse_topk_multi_f32(
                    scores,
                    n_allowed_ref,
                    fixed_n,
                    &mut selected,
                    t,
                    n_total,
                    top_k,
                    Some(stream),
                )?;
            } else {
                // Rows of a verify batch with at most top_k cells get all of them.
                gpu::nano_sparse_topk_f32(
                    scores,
                    n_allowed_ref,
                    fixed_n,
                    &mut selected,
                    t,
                    n_total,
                    top_k,
                    Some(stream),
                )?;
            }
        } else if listed {
            gpu::nano_sparse_fill_dense_indices_u32(
                n_allowed_ref,
                fixed_n,
                &mut selected,
                t,
                top_k,
                top_k,
                Some(stream),
            )?;
        }
        if let (Some(c), Some(mut r)) = (reuse_cfg, reuse_state.take()) {
            if reuse_from.is_none() {
                // Full scan: keep its best cells for the next tokens.
                gpu::nano_sparse_topk_multi_f32(
                    scores.as_ref().ok_or("sparse top-k scores are missing")?,
                    None,
                    n_total,
                    &mut r.list,
                    1,
                    n_total,
                    c.keep,
                    Some(stream),
                )?;
                r.full_pos = Some(n_total);
            }
            let mut stats = recall_stats();
            let s = stats.entry(layer).or_insert(RecallStats { min: f64::INFINITY, ..Default::default() });
            if reuse_from.is_some() {
                s.reused += 1;
            } else {
                s.full += 1;
            }
            cache.idx_reuse = Some(r);
        }
        nano_profile::span_end(stream);

        let mut attn_out = DeviceBuf::<f32>::alloc(t * n_head * vd)?;
        nano_profile::span_begin("sparse_attn_core", stream);
        gpu::nano_sparse_attention_f32(
            &q,
            listed.then_some(&selected),
            nsel_ref,
            fixed_n_selected,
            cache.k_table(),
            cache.v_table(),
            &mut attn_out,
            t,
            n_head,
            top_k,
            cache.chunk_size(),
            cache.format(),
            self.attention_scale,
            Some(stream),
        )?;
        nano_profile::span_end(stream);
        nano_profile::span_begin("sparse_out", stream);
        let update = self.quant_matmul(
            &attn_out,
            &l.output,
            t,
            e,
            n_head * vd,
            stream,
        )?;
        nano_profile::span_end(stream);
        let n_selected = match &selected_counts_host {
            Some(values) => values.clone(),
            None => vec![fixed_n_selected as i32],
        };
        let scores = if force_indexer {
            scores
        } else {
            if let Some(buf) = scores.take() {
                cache.restore_indexer_scores(buf);
            }
            None
        };
        Ok(SparseForwardDebug {
            q,
            k,
            v,
            idx_k_raw,
            idx_k,
            idx_q_norm,
            idx_q,
            idx_w,
            scores,
            selected,
            n_selected,
            attn_out,
            update,
        })
    }

    /// Run one sparse layer for `t` tokens and return only the layer update.
    /// Prompt chunks larger than the decode micro-batch are scored in
    /// 16-query indexer/selection micro-chunks, then one read-only WMMA
    /// attention launch covers the whole chunk.  The selected-cell list and
    /// the K/V tables are only read by the attention kernel.
    pub fn forward_prompt(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        t: usize,
        cache: &mut SparseKvLayerCache,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let l = self
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .ok_or_else(|| format!("layer {layer} is not a sparse-attention layer"))?;
        let cfg = &self.cfg;
        let e = cfg.n_embd;
        let n_head = cfg.n_head;
        let kd = cfg.key_length;
        let vd = cfg.value_length;
        let idx_heads = cfg.indexer_n_head;
        let idx_dim = cfg.indexer_head_size;
        let top_k = cfg.indexer_top_k;
        if t == 0 {
            return Err("sparse prompt layer received no tokens".into());
        }
        if x.len() < t * e {
            return Err("sparse prompt layer input has too few tokens".into());
        }
        let first_pos = cache.tokens();
        let n_total = first_pos
            .checked_add(t)
            .ok_or("sparse prompt layer token count overflow")?;
        if n_total > cache.max_tokens() {
            return Err(format!(
                "sparse prompt layer needs {n_total} cache tokens, capacity is {}",
                cache.max_tokens()
            ));
        }
        if n_total > cfg.context_length {
            return Err(format!(
                "sparse prompt layer context {n_total} exceeds model context {}",
                cfg.context_length
            ));
        }
        if n_head != 16 || kd != SPARSE_KEY_DIM || vd != SPARSE_VALUE_DIM {
            return Err(format!(
                "sparse prompt WMMA geometry requires 16 heads x 256, got {n_head} x {kd}/{vd}"
            ));
        }

        let use_wmma = t >= 32;
        let mut w_scratch = if use_wmma {
            let max_elems = [
                l.q.rows * l.q.cols,
                l.k.rows * l.k.cols,
                l.v.rows * l.v.cols,
                l.idx_k.rows * l.idx_k.cols,
                l.idx_q_b.rows * l.idx_q_b.cols,
                l.output.rows * l.output.cols,
            ]
            .into_iter()
            .max()
            .unwrap_or(0);
            Some(DeviceBuf::<u16>::alloc(max_elems)?)
        } else {
            None
        };
        let q = if let Some(scratch) = w_scratch.as_mut() {
            let mut y = DeviceBuf::<f32>::alloc(t * n_head * kd)?;
            l.q.matmul_prompt_wmma(x, &mut y, t, scratch, Some(stream))?;
            y
        } else {
            self.quant_matmul(x, &l.q, t, n_head * kd, e, stream)?
        };
        let k = if let Some(scratch) = w_scratch.as_mut() {
            let mut y = DeviceBuf::<f32>::alloc(t * kd)?;
            l.k.matmul_prompt_wmma(x, &mut y, t, scratch, Some(stream))?;
            y
        } else {
            self.quant_matmul(x, &l.k, t, kd, e, stream)?
        };
        let v = if let Some(scratch) = w_scratch.as_mut() {
            let mut y = DeviceBuf::<f32>::alloc(t * vd)?;
            l.v.matmul_prompt_wmma(x, &mut y, t, scratch, Some(stream))?;
            y
        } else {
            self.quant_matmul(x, &l.v, t, vd, e, stream)?
        };
        let idx_k_raw = if let Some(scratch) = w_scratch.as_mut() {
            let mut y = DeviceBuf::<f32>::alloc(t * idx_dim)?;
            l.idx_k
                .matmul_prompt_wmma(x, &mut y, t, scratch, Some(stream))?;
            y
        } else {
            self.quant_matmul(x, &l.idx_k, t, idx_dim, e, stream)?
        };
        cache.append_device_raw(
            &k,
            &v,
            &idx_k_raw,
            &l.idx_k_norm_w,
            &l.idx_k_norm_b,
            cfg.layer_norm_eps,
            None,
            stream,
        )?;
        if cache.tokens() != n_total {
            return Err("sparse prompt cache did not advance by the requested tokens".into());
        }

        let allowed_all: Vec<i32> = (0..t)
            .map(|i| (first_pos + i + 1) as i32)
            .collect();
        let nsel_all: Vec<i32> = (0..t)
            .map(|i| ((first_pos + i + 1).min(top_k)) as i32)
            .collect();
        // The full arrays and every subchunk copy read these pinned hosts;
        // one guard keeps them alive until the last copy completes.
        let mut prompt_upload = PinnedUpload::new()?;
        let allowed_ptr = prompt_upload.stage(&allowed_all)?;
        let nsel_ptr = prompt_upload.stage(&nsel_all)?;
        let mut nsel_dev = DeviceBuf::<i32>::alloc(t)?;
        gpu::memcpy_h2d_async(
            nsel_dev.as_mut_ptr() as *mut std::ffi::c_void,
            nsel_ptr,
            t * std::mem::size_of::<i32>(),
            Some(stream),
        )?;
        prompt_upload.record(Some(stream))?;
        let mut selected = DeviceBuf::<u32>::alloc(t * top_k)?;
        let indexer_active = n_total > top_k;
        if indexer_active {
            let mut q_norm = DeviceBuf::<f32>::alloc(t * e)?;
            gpu::nano_sparse_layernorm_f32(
                x,
                &l.idx_q_norm_w,
                &l.idx_q_norm_b,
                &mut q_norm,
                t,
                e,
                cfg.layer_norm_eps,
                Some(stream),
            )?;
            let iq = if let Some(scratch) = w_scratch.as_mut() {
                let mut y = DeviceBuf::<f32>::alloc(t * idx_heads * idx_dim)?;
                l.idx_q_b
                    .matmul_prompt_wmma(&q_norm, &mut y, t, scratch, Some(stream))?;
                y
            } else {
                self.quant_matmul(
                    &q_norm,
                    &l.idx_q_b,
                    t,
                    idx_heads * idx_dim,
                    e,
                    stream,
                )?
            };
            let mut iw = DeviceBuf::<f32>::alloc(t * idx_heads)?;
            gpu::matmul_f32(x, &l.idx_proj, &mut iw, t, idx_heads, e, Some(stream))?;

            for start in (0..t).step_by(16) {
                let mb = (t - start).min(16);
                let mut iq_sub = DeviceBuf::<f32>::alloc(mb * idx_heads * idx_dim)?;
                gpu::memcpy_d2d(
                    &mut iq_sub,
                    0,
                    &iq,
                    start * idx_heads * idx_dim,
                    mb * idx_heads * idx_dim,
                    Some(stream),
                )?;
                let mut iw_sub = DeviceBuf::<f32>::alloc(mb * idx_heads)?;
                gpu::memcpy_d2d(
                    &mut iw_sub,
                    0,
                    &iw,
                    start * idx_heads,
                    mb * idx_heads,
                    Some(stream),
                )?;
                let mut scores = DeviceBuf::<f32>::alloc(mb * n_total)?;
                gpu::nano_sparse_indexer_scores_prompt_wmma_f32(
                    &iq_sub,
                    &iw_sub,
                    cache.idx_table(),
                    &mut scores,
                    mb,
                    n_total,
                    n_total,
                    cache.chunk_size(),
                    cache.format(),
                    self.indexer_scale,
                    Some(stream),
                )?;
                let mut allowed_dev = DeviceBuf::<i32>::alloc(mb)?;
                let byte_offset = start * std::mem::size_of::<i32>();
                gpu::memcpy_h2d_async(
                    allowed_dev.as_mut_ptr() as *mut std::ffi::c_void,
                    unsafe { (allowed_ptr as *const u8).add(byte_offset) }
                        as *const std::ffi::c_void,
                    mb * std::mem::size_of::<i32>(),
                    Some(stream),
                )?;
                prompt_upload.record(Some(stream))?;
                let mut selected_sub = DeviceBuf::<u32>::alloc(mb * top_k)?;
                // A row with at most top_k cells gets all of them.  Longer
                // rows of the same micro-chunk keep their selection.
                gpu::nano_sparse_topk_f32(
                    &scores,
                    Some(&allowed_dev),
                    0,
                    &mut selected_sub,
                    mb,
                    n_total,
                    top_k,
                    Some(stream),
                )?;
                gpu::memcpy_d2d(
                    &mut selected,
                    start * top_k,
                    &selected_sub,
                    0,
                    mb * top_k,
                    Some(stream),
                )?;
            }
        } else {
            gpu::nano_sparse_fill_dense_indices_u32(
                Some(&nsel_dev),
                0,
                &mut selected,
                t,
                top_k,
                top_k,
                Some(stream),
            )?;
        }

        let mut attn_out = DeviceBuf::<f32>::alloc(t * n_head * vd)?;
        let scale_log2 = self.attention_scale * std::f32::consts::LOG2_E;
        gpu::nano_sparse_prompt_attention_f32(
            &q,
            &selected,
            &nsel_dev,
            cache.k_table(),
            cache.v_table(),
            &mut attn_out,
            t,
            n_head,
            top_k,
            cache.chunk_size(),
            cache.format(),
            scale_log2,
            Some(stream),
        )?;
        if let Some(scratch) = w_scratch.as_mut() {
            let mut y = DeviceBuf::<f32>::alloc(t * e)?;
            l.output
                .matmul_prompt_wmma(&attn_out, &mut y, t, scratch, Some(stream))?;
            Ok(y)
        } else {
            self.quant_matmul(&attn_out, &l.output, t, e, n_head * vd, stream)
        }
    }

    /// Run one sparse layer for `t` tokens and return only the layer update.
    pub fn forward(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        t: usize,
        cache: &mut SparseKvLayerCache,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let all = self.forward_all(layer, x, None, t, cache, false, stream)?;
        Ok(all.update)
    }

    /// [`Self::forward_verify`] for rows whose Q8_1 blocks already exist.
    pub fn forward_normed(
        &self,
        layer: usize,
        x: &NanoNormed,
        t: usize,
        cache: &mut SparseKvLayerCache,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        if t > 16 {
            return self.forward_verify(layer, x.f32()?, t, cache, stream);
        }
        let all = self.forward_all(layer, x.f32()?, Some(&x.q8), t, cache, false, stream)?;
        Ok(all.update)
    }

    /// [`Self::forward`] for any number of tokens, in runs of at most 16.
    /// Attention is causal, so the result equals one call.
    pub fn forward_verify(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        t: usize,
        cache: &mut SparseKvLayerCache,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        const RUN: usize = 16;
        if t <= RUN {
            return self.forward(layer, x, t, cache, stream);
        }
        let e = self.cfg.n_embd;
        let mut out = DeviceBuf::<f32>::alloc(t * e)?;
        for first in (0..t).step_by(RUN) {
            let n = RUN.min(t - first);
            let mut part = DeviceBuf::<f32>::alloc(n * e)?;
            gpu::memcpy_d2d(&mut part, 0, x, first * e, n * e, Some(stream))?;
            let update = self.forward(layer, &part, n, cache, stream)?;
            gpu::memcpy_d2d(&mut out, first * e, &update, 0, n * e, Some(stream))?;
        }
        Ok(out)
    }

    /// Run one sparse layer and retain its intermediate tensors for checks.
    /// This computes the indexer even while the context is at most top_k.
    pub fn forward_debug(
        &self,
        layer: usize,
        x: &DeviceBuf<f32>,
        t: usize,
        cache: &mut SparseKvLayerCache,
        stream: &GpuStream,
    ) -> Result<SparseForwardDebug, String> {
        self.forward_all(layer, x, None, t, cache, true, stream)
    }
}
