//! GPU checks for the sparse-attention components.
//!
//! Current modes:
//!   cache  chunked FP16 and FP8 KV/indexer store and chunk-table addressing
//!   topk   exact top-2048 at the required context lengths, including ties
//!   indexer  four-head lightning indexer scores against the CPU reference
//!   attention  selected-cell attention against the CPU reference
//!   model  full sparse layers against CPU captures (positions 2..5)
//!   cross  CPU sparse path vs GPU sparse path with a synthetic prefix cache
//!   long  exact top-k at contexts 2K through 262,144
//!   timing, detail  sparse-layer and component timings; a second argument
//!          picks the KV format (fp8 by default, or f16)
//!   batch  T=8 batch vs sequential single-token decode
//!   prompt WMMA prompt attention/indexer against the scalar reference
//!   all    cache, topk, indexer, attention and prompt WMMA checks

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use half::f16;

use swik::gpu::{self, DeviceBuf, GpuEvent, GpuStream};
use swik::nano::cpu::{LayerParts, NanoCpuModel, NanoCpuState};
use swik::nano::config::KvFormat;
use swik::nano::fp8;
use swik::nano::sparse;
use swik::nano_sparse::{NanoSparseModel, SparseKvCache, SparseKvLayerCache};

fn next_u32(state: &mut u64) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 32) as u32
}

fn make_scores(n: usize, seed: u64, quantize: bool) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let u = (next_u32(&mut state) % 1_000_000) as f32 / 500_000.0 - 1.0;
        out.push(if quantize {
            (u * 32.0).round() / 32.0
        } else {
            u
        });
    }
    out
}

fn cpu_topk_sorted(scores: &[f32], n: usize, k: usize) -> Result<Vec<u32>, String> {
    let mut indices = sparse::select_top_k_full(&scores[..n], k)?;
    indices.sort_unstable();
    Ok(indices)
}

fn gpu_topk_fixed(
    scores: &[f32],
    n: usize,
    k: usize,
    prefilter: bool,
    sample_stride: usize,
    candidate_capacity: usize,
    stream: &GpuStream,
) -> Result<Option<u32>, String> {
    let expected = cpu_topk_sorted(scores, n, k)?;
    let scores_dev = DeviceBuf::from_slice(&scores[..n], Some(stream))?;
    let mut out = DeviceBuf::<u32>::alloc(k)?;
    let candidate_count = if prefilter {
        let mut candidate_keys = DeviceBuf::<u64>::alloc(candidate_capacity)?;
        let mut counts = DeviceBuf::<u32>::alloc(1)?;
        gpu::nano_sparse_topk_prefilter_f32(
            &scores_dev,
            None,
            n,
            &mut candidate_keys,
            candidate_capacity,
            &mut out,
            1,
            n,
            k,
            sample_stride,
            Some(&mut counts),
            Some(stream),
        )?;
        Some(counts.to_vec(Some(stream))?[0])
    } else {
        gpu::nano_sparse_topk_f32(
            &scores_dev,
            None,
            n,
            &mut out,
            1,
            n,
            k,
            Some(stream),
        )?;
        None
    };
    let got = out.to_vec(Some(stream))?;
    if got != expected {
        let first = got
            .iter()
            .zip(&expected)
            .position(|(a, b)| a != b)
            .unwrap_or(got.len());
        return Err(format!(
            "topk mismatch for n={n} prefilter={prefilter} at position {first}"
        ));
    }
    Ok(candidate_count)
}

fn run_topk() -> Result<(), String> {
    let stream = GpuStream::new()?;
    let k = 2048usize;
    for &(n, quantize) in &[
        (2049usize, false),
        (30_000, false),
        (130_001, false),
        (260_000, false),
        (2049, true),
        (30_000, true),
        (130_001, true),
        (260_000, true),
    ] {
        let scores = make_scores(n, 0x1234_5678 + n as u64, quantize);
        let prefilter = n > sparse::PREFILTER_MIN_CONTEXT;
        let count = gpu_topk_fixed(
            &scores,
            n,
            k,
            prefilter,
            sparse::PREFILTER_STRIDE,
            sparse::PREFILTER_MAX_CANDIDATES,
            &stream,
        )?;
        let kind = if quantize { "tie-heavy" } else { "continuous" };
        if let Some(count) = count {
            let samples = n.div_ceil(sparse::PREFILTER_STRIDE);
            let used = samples >= k
                && count as usize >= k
                && count as usize <= sparse::PREFILTER_MAX_CANDIDATES;
            println!(
                "topk n={n:>7} {kind:>10} exact (candidates={count}, {})",
                if used { "prefilter" } else { "fallback" }
            );
        } else {
            println!("topk n={n:>7} {kind:>10} exact (full)");
        }
    }

    // All-equal scores: every cell is a candidate, so the prefilter must fall
    // back to the full radix selection and still apply the tie rule.
    let n = 260_000usize;
    let ties = vec![0.25f32; n];
    let count = gpu_topk_fixed(
        &ties,
        n,
        k,
        true,
        sparse::PREFILTER_STRIDE,
        sparse::PREFILTER_MAX_CANDIDATES,
        &stream,
    )?;
    println!(
        "topk n={n:>7} {:>10} exact (candidates={}, fallback)",
        "all-equal",
        count.unwrap_or(0)
    );

    // Force the remaining fallback conditions: a too-small candidate budget
    // and a sample stride that leaves fewer than k samples.
    let fallback = make_scores(260_000, 0x4444_0001, false);
    let count = gpu_topk_fixed(
        &fallback,
        260_000,
        k,
        true,
        sparse::PREFILTER_STRIDE,
        4096,
        &stream,
    )?;
    println!(
        "topk candidate-budget fallback exact (candidates={})",
        count.unwrap_or(0)
    );
    let count = gpu_topk_fixed(
        &fallback,
        260_000,
        k,
        true,
        128,
        sparse::PREFILTER_MAX_CANDIDATES,
        &stream,
    )?;
    println!(
        "topk sample-count fallback exact (candidates={})",
        count.unwrap_or(0)
    );
    Ok(())
}

fn run_batch_topk() -> Result<(), String> {
    let stream = GpuStream::new()?;
    let k = 2048usize;
    let stride = 30_000usize;
    let allowed = [2049i32, 30_000i32];

    let first = make_scores(stride, 0x1001, false);
    let second = make_scores(stride, 0x2002, true);
    let mut scores = Vec::with_capacity(2 * stride);
    scores.extend_from_slice(&first);
    scores.extend_from_slice(&second);

    let expected0 = cpu_topk_sorted(&first, allowed[0] as usize, k)?;
    let expected1 = cpu_topk_sorted(&second, allowed[1] as usize, k)?;

    let scores_dev = DeviceBuf::from_slice(&scores, Some(&stream))?;
    let allowed_dev = DeviceBuf::from_slice(&allowed, Some(&stream))?;
    let mut out = DeviceBuf::<u32>::alloc(2 * k)?;
    gpu::nano_sparse_topk_f32(
        &scores_dev,
        Some(&allowed_dev),
        0,
        &mut out,
        2,
        stride,
        k,
        Some(&stream),
    )?;
    let got = out.to_vec(Some(&stream))?;
    if got[..k] != expected0[..] {
        return Err("batch topk query 0 (n=2049) mismatch".into());
    }
    if got[k..] != expected1[..] {
        return Err("batch topk query 1 (n=30000) mismatch".into());
    }
    println!("batch topk queries=2 allowed=2049,30000 exact");

    // Long-context batch: both n_allowed entries are far above 130K, so the
    // prefilter path is used with the device-side per-query lengths.
    let long_stride = 262_144usize;
    let long_allowed = [260_000i32, 262_144i32];
    let first = make_scores(long_stride, 0x3001, false);
    let second = make_scores(long_stride, 0x4002, true);
    let mut scores = Vec::with_capacity(2 * long_stride);
    scores.extend_from_slice(&first);
    scores.extend_from_slice(&second);
    let expected0 = cpu_topk_sorted(&first, long_allowed[0] as usize, k)?;
    let expected1 = cpu_topk_sorted(&second, long_allowed[1] as usize, k)?;
    let scores_dev = DeviceBuf::from_slice(&scores, Some(&stream))?;
    let allowed_dev = DeviceBuf::from_slice(&long_allowed, Some(&stream))?;
    let mut out = DeviceBuf::<u32>::alloc(2 * k)?;
    let mut candidate_keys =
        DeviceBuf::<u64>::alloc(2 * sparse::PREFILTER_MAX_CANDIDATES)?;
    let mut counts = DeviceBuf::<u32>::alloc(2)?;
    gpu::nano_sparse_topk_prefilter_f32(
        &scores_dev,
        Some(&allowed_dev),
        0,
        &mut candidate_keys,
        sparse::PREFILTER_MAX_CANDIDATES,
        &mut out,
        2,
        long_stride,
        k,
        sparse::PREFILTER_STRIDE,
        Some(&mut counts),
        Some(&stream),
    )?;
    let got = out.to_vec(Some(&stream))?;
    let counts = counts.to_vec(Some(&stream))?;
    if got[..k] != expected0[..] || got[k..] != expected1[..] {
        return Err("long batch prefilter top-k mismatch".into());
    }
    println!(
        "batch prefilter topk queries=2 allowed=260000,262144 exact (candidates={},{})",
        counts[0], counts[1]
    );
    Ok(())
}

fn random_values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push((next_u32(&mut state) % 1_000_000) as f32 / 500_000.0 - 1.0);
    }
    out
}

/// `values` as a cache in this format returns them.
fn stored(values: &[f32], format: KvFormat) -> Vec<f32> {
    match format {
        KvFormat::F16 => values.iter().map(|&v| f16::from_f32(v).to_f32()).collect(),
        KvFormat::Fp8 => fp8::round_trip(values),
    }
}

fn rel_l2(got: &[f32], expected: &[f32]) -> f32 {
    let mut diff = 0.0f64;
    let mut norm = 0.0f64;
    for (&g, &e) in got.iter().zip(expected) {
        let d = g as f64 - e as f64;
        diff += d * d;
        norm += (e as f64) * (e as f64);
    }
    if norm == 0.0 {
        diff.sqrt() as f32
    } else {
        (diff / norm).sqrt() as f32
    }
}

struct CaptureEntry {
    dtype: String,
    dims: Vec<usize>,
    file: String,
}

struct Capture {
    dir: PathBuf,
    entries: HashMap<String, CaptureEntry>,
}

impl Capture {
    fn open(dir: &Path) -> Result<Self, String> {
        let manifest = fs::read_to_string(dir.join("manifest.tsv"))
            .map_err(|e| format!("failed to read {}/manifest.tsv: {e}", dir.display()))?;
        let mut entries = HashMap::new();
        for line in manifest.lines() {
            if line.is_empty() {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.len() != 4 {
                return Err(format!(
                    "manifest row in {} does not have 4 fields: {line}",
                    dir.display()
                ));
            }
            let dims = fields[2]
                .split(',')
                .map(|d| {
                    d.parse::<usize>()
                        .map_err(|_| format!("bad dimension `{d}` in {}", dir.display()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            entries.insert(
                fields[0].to_string(),
                CaptureEntry {
                    dtype: fields[1].to_string(),
                    dims,
                    file: fields[3].to_string(),
                },
            );
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            entries,
        })
    }

    fn entry(&self, name: &str) -> Result<&CaptureEntry, String> {
        self.entries
            .get(name)
            .ok_or_else(|| format!("{} is missing `{name}`", self.dir.display()))
    }

    fn bytes(&self, name: &str) -> Result<(&CaptureEntry, Vec<u8>), String> {
        let entry = self.entry(name)?;
        let bytes = fs::read(self.dir.join(&entry.file))
            .map_err(|e| format!("failed to read {}/{name}: {e}", self.dir.display()))?;
        let expected: usize = entry.dims.iter().product();
        let elem = match entry.dtype.as_str() {
            "f32" | "i32" => 4,
            other => return Err(format!("{name}: unsupported dtype `{other}`")),
        };
        if bytes.len() != expected * elem {
            return Err(format!(
                "{name}: {} bytes != {expected} x {elem}",
                bytes.len()
            ));
        }
        Ok((entry, bytes))
    }

    fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let (entry, bytes) = self.bytes(name)?;
        if entry.dtype != "f32" {
            return Err(format!("{name}: expected f32, got {}", entry.dtype));
        }
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for c in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }

    fn i32(&self, name: &str) -> Result<Vec<i32>, String> {
        let (entry, bytes) = self.bytes(name)?;
        if entry.dtype != "i32" {
            return Err(format!("{name}: expected i32, got {}", entry.dtype));
        }
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for c in bytes.chunks_exact(4) {
            out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }
}

struct Stat {
    name: &'static str,
    count: usize,
    max_rel: f32,
    max_abs: f32,
    worst: String,
}

impl Stat {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            count: 0,
            max_rel: 0.0,
            max_abs: 0.0,
            worst: String::new(),
        }
    }

    fn add(&mut self, label: String, got: &[f32], expected: &[f32]) -> Result<(), String> {
        if got.len() != expected.len() {
            return Err(format!(
                "{}: length {} != {} ({label})",
                self.name,
                got.len(),
                expected.len()
            ));
        }
        let mut diff = 0.0f64;
        let mut norm = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&g, &e) in got.iter().zip(expected) {
            let d = g as f64 - e as f64;
            diff += d * d;
            norm += (e as f64) * (e as f64);
            max_abs = max_abs.max(d.abs() as f32);
        }
        let rel = if norm > 0.0 {
            (diff / norm).sqrt() as f32
        } else {
            diff.sqrt() as f32
        };
        self.count += 1;
        self.max_abs = self.max_abs.max(max_abs);
        if rel > self.max_rel {
            self.max_rel = rel;
            self.worst = label;
        }
        Ok(())
    }

    fn print(&self) {
        println!(
            "  {:<20} | n={:<5} | max_rel_l2={:.6e} | max_abs={:.6e} | worst: {}",
            self.name, self.count, self.max_rel, self.max_abs, self.worst
        );
    }
}

fn run_indexer(format: KvFormat) -> Result<(), String> {
    let stream = GpuStream::new()?;
    let n_total = 5000usize;
    let queries = 4usize;
    let mut cache =
        SparseKvLayerCache::new(256, 256, 128, n_total, format, &stream)?;

    let idx_keys = random_values(n_total * 128, 0x7001);
    let idx_stored = stored(&idx_keys, format);
    let zeros_k = vec![0.0f32; n_total * 256];
    let zeros_v = zeros_k.clone();
    let k_dev = DeviceBuf::from_slice(&zeros_k, Some(&stream))?;
    let v_dev = DeviceBuf::from_slice(&zeros_v, Some(&stream))?;
    let idx_dev = DeviceBuf::from_slice(&idx_keys, Some(&stream))?;
    cache.append_device(&k_dev, &v_dev, &idx_dev, &stream)?;

    let q = random_values(queries * 4 * 128, 0x7002);
    let weights = random_values(queries * 4, 0x7003);
    let weight_scale = 1.0 / (512.0f32).sqrt();
    let mut expected = Vec::with_capacity(queries);
    for qi in 0..queries {
        let scaled: Vec<f32> = weights[qi * 4..(qi + 1) * 4]
            .iter()
            .map(|&v| v * weight_scale)
            .collect();
        expected.push(sparse::lightning_indexer_scores(
            &q[qi * 512..(qi + 1) * 512],
            &idx_stored,
            &scaled,
            4,
            128,
        )?);
    }

    let q_dev = DeviceBuf::from_slice(&q, Some(&stream))?;
    let w_dev = DeviceBuf::from_slice(&weights, Some(&stream))?;
    let mut scores_dev = DeviceBuf::<f32>::alloc(queries * n_total)?;
    gpu::nano_sparse_indexer_scores_f32(
        &q_dev,
        &w_dev,
        cache.idx_table(),
        &mut scores_dev,
        queries,
        n_total,
        n_total,
        cache.chunk_size(),
        cache.format(),
        weight_scale,
        Some(&stream),
    )?;
    let scores = scores_dev.to_vec(Some(&stream))?;
    let mut worst = 0.0f32;
    for qi in 0..queries {
        let got = &scores[qi * n_total..(qi + 1) * n_total];
        let err = rel_l2(got, &expected[qi]);
        worst = worst.max(err);
        if err > 1e-5 {
            return Err(format!(
                "indexer score query {qi} rel_l2={err:.3e} exceeds 1e-5"
            ));
        }
    }
    println!("indexer {format:?} n={n_total} queries={queries} max_rel_l2={worst:.3e}");

    // Candidate scoring (SWIK_IDX_REUSE): listed cells below `first_new`,
    // then every cell from `first_new`, must get the full scan's bits.
    let first_new = n_total - 37;
    let mut list: Vec<u32> = Vec::new();
    let mut seed = 0x9e37_79b9u32;
    for cell in 0..first_new as u32 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        if seed >> 30 == 0 {
            list.push(cell);
        }
    }
    let m = list.len();
    let n_cand = m + (n_total - first_new);
    let cell_of = |j: usize| if j < m { list[j] as usize } else { first_new + (j - m) };
    let list_dev = DeviceBuf::from_slice(&list, Some(&stream))?;
    let mut cand_dev = DeviceBuf::<f32>::alloc(n_cand)?;
    gpu::nano_sparse_indexer_scores_list_f32(
        &q_dev,
        &w_dev,
        cache.idx_table(),
        &list_dev,
        m,
        first_new,
        n_cand,
        n_total,
        &mut cand_dev,
        cache.chunk_size(),
        cache.format(),
        weight_scale,
        Some(&stream),
    )?;
    let cand = cand_dev.to_vec(Some(&stream))?;
    for (j, got) in cand.iter().enumerate() {
        let want = scores[cell_of(j)];
        if got.to_bits() != want.to_bits() {
            return Err(format!(
                "candidate score {j} (cell {}) {got} != full scan {want}",
                cell_of(j)
            ));
        }
    }
    // Positions to cells, and the common count of two ascending lists.
    let k = 256usize;
    let positions: Vec<u32> = (0..k).map(|i| ((i * n_cand) / k) as u32).collect();
    let mut sel_dev = DeviceBuf::from_slice(&positions, Some(&stream))?;
    gpu::nano_sparse_candidates_to_cells_u32(&mut sel_dev, &list_dev, m, first_new, k, Some(&stream))?;
    let cells = sel_dev.to_vec(Some(&stream))?;
    for (i, &c) in cells.iter().enumerate() {
        if c as usize != cell_of(positions[i] as usize) {
            return Err(format!("candidate {} mapped to cell {c}", positions[i]));
        }
    }
    let other: Vec<u32> = (0..k as u32).map(|i| cells[0] + 2 * i).collect();
    let want_common = cells.iter().filter(|c| other.binary_search(c).is_ok()).count() as u32;
    let other_dev = DeviceBuf::from_slice(&other, Some(&stream))?;
    let mut count_dev = DeviceBuf::from_slice(&[5u32], Some(&stream))?;
    gpu::nano_sparse_count_common_u32(&sel_dev, &other_dev, k, &mut count_dev, Some(&stream))?;
    let got_common = count_dev.to_vec(Some(&stream))?[0];
    if got_common != 5 + want_common {
        return Err(format!("common count {got_common}, expected {}", 5 + want_common));
    }
    println!(
        "indexer candidates {format:?} m={m} new={} bits equal; map ok; common {want_common} ok",
        n_total - first_new
    );
    Ok(())
}

fn run_attention(format: KvFormat) -> Result<(), String> {
    let stream = GpuStream::new()?;
    let n_total = 9200usize;
    let queries = 4usize;
    let k_top = 2048usize;
    let mut cache =
        SparseKvLayerCache::new(256, 256, 128, n_total, format, &stream)?;

    let k_f32 = stored(&random_values(n_total * 256, 0x8001), format);
    let v_f32 = stored(&random_values(n_total * 256, 0x8002), format);
    let idx_zero = vec![0.0f32; n_total * 128];
    let k_dev = DeviceBuf::from_slice(&k_f32, Some(&stream))?;
    let v_dev = DeviceBuf::from_slice(&v_f32, Some(&stream))?;
    let idx_dev = DeviceBuf::from_slice(&idx_zero, Some(&stream))?;
    cache.append_device(&k_dev, &v_dev, &idx_dev, &stream)?;

    let selected: Vec<Vec<u32>> = vec![
        (0..100u32).collect(),
        (0..2048u32).collect(),
        (0..2000u32).collect(),
        (0..2048u32).map(|i| 1000 + 4 * i).collect(),
    ];
    let mut indices = vec![0u32; queries * k_top];
    for (qi, sel) in selected.iter().enumerate() {
        indices[qi * k_top..qi * k_top + sel.len()].copy_from_slice(sel);
    }
    let n_selected = vec![100i32, 2048, 2000, 2048];

    let q = random_values(queries * 16 * 256, 0x8003);
    let scale = 1.0 / (256.0f32).sqrt();
    let mut expected = Vec::with_capacity(queries);
    for qi in 0..queries {
        expected.push(sparse::sparse_attention_indices(
            &q[qi * 16 * 256..(qi + 1) * 16 * 256],
            &k_f32,
            &v_f32,
            16,
            256,
            256,
            scale,
            &selected[qi],
        )?);
    }

    let q_dev = DeviceBuf::from_slice(&q, Some(&stream))?;
    let idx_dev = DeviceBuf::from_slice(&indices, Some(&stream))?;
    let nsel_dev = DeviceBuf::from_slice(&n_selected, Some(&stream))?;
    let mut out = DeviceBuf::<f32>::alloc(queries * 16 * 256)?;
    gpu::nano_sparse_attention_f32(
        &q_dev,
        &idx_dev,
        Some(&nsel_dev),
        0,
        cache.k_table(),
        cache.v_table(),
        &mut out,
        queries,
        16,
        k_top,
        cache.chunk_size(),
        cache.format(),
        scale,
        Some(&stream),
    )?;
    let got = out.to_vec(Some(&stream))?;
    let mut worst = 0.0f32;
    for qi in 0..queries {
        let g = &got[qi * 16 * 256..(qi + 1) * 16 * 256];
        let err = rel_l2(g, &expected[qi]);
        worst = worst.max(err);
        if err > 2e-5 {
            return Err(format!(
                "attention query {qi} rel_l2={err:.3e} exceeds 2e-5"
            ));
        }
    }

    // Also exercise the fixed n_selected path used by single-token decode.
    let mut out0 = DeviceBuf::<f32>::alloc(16 * 256)?;
    gpu::nano_sparse_attention_f32(
        &q_dev,
        &idx_dev,
        None,
        100,
        cache.k_table(),
        cache.v_table(),
        &mut out0,
        1,
        16,
        k_top,
        cache.chunk_size(),
        cache.format(),
        scale,
        Some(&stream),
    )?;
    let got0 = out0.to_vec(Some(&stream))?;
    let err0 = rel_l2(&got0, &expected[0]);
    if err0 > 2e-5 {
        return Err(format!(
            "attention fixed-n query rel_l2={err0:.3e} exceeds 2e-5"
        ));
    }
    println!(
        "attention {format:?} dense=100,dense=2048,dense=2000,selected=2048 max_rel_l2={worst:.3e}"
    );
    Ok(())
}

// Direct checks for the prompt-only WMMA kernels.  The cache is filled in two
// appends (first_pos > 0), selected-cell counts are not multiples of the
// 32-cell tile, and the query counts are not multiples of 16.  K/V/indexer
// values are the rounded cache values so the scalar CPU reference and the
// WMMA kernel see the same inputs.
fn run_prompt_wmma(format: KvFormat) -> Result<(), String> {
    let stream = GpuStream::new()?;
    let n_total = 9200usize;
    let split = 4200usize;
    let k_top = 2048usize;
    let mut cache =
        SparseKvLayerCache::new(256, 256, 128, n_total, format, &stream)?;

    let k_f32 = stored(&random_values(n_total * 256, 0x9101), format);
    let v_f32 = stored(&random_values(n_total * 256, 0x9102), format);
    let idx_raw = random_values(n_total * 128, 0x9103);
    let idx_f32 = stored(&idx_raw, format);
    for (a, b) in [(0usize, split), (split, n_total)] {
        let k_dev = DeviceBuf::from_slice(&k_f32[a * 256..b * 256], Some(&stream))?;
        let v_dev = DeviceBuf::from_slice(&v_f32[a * 256..b * 256], Some(&stream))?;
        let i_dev = DeviceBuf::from_slice(&idx_raw[a * 128..b * 128], Some(&stream))?;
        cache.append_device(&k_dev, &v_dev, &i_dev, &stream)?;
    }

    let iq_queries = 5usize;
    let iq = random_values(iq_queries * 4 * 128, 0x9104);
    let iw = random_values(iq_queries * 4, 0x9105);
    let weight_scale = 1.0f32 / 512.0f32.sqrt();
    let iq_dev = DeviceBuf::from_slice(&iq, Some(&stream))?;
    let iw_dev = DeviceBuf::from_slice(&iw, Some(&stream))?;
    let mut scores_dev = DeviceBuf::<f32>::alloc(iq_queries * n_total)?;
    gpu::nano_sparse_indexer_scores_prompt_wmma_f32(
        &iq_dev,
        &iw_dev,
        cache.idx_table(),
        &mut scores_dev,
        iq_queries,
        n_total,
        n_total,
        cache.chunk_size(),
        cache.format(),
        weight_scale,
        Some(&stream),
    )?;
    let scores = scores_dev.to_vec(Some(&stream))?;
    let mut indexer_rel = 0.0f32;
    let mut indexer_abs = 0.0f32;
    for qi in 0..iq_queries {
        let scaled: Vec<f32> = iw[qi * 4..(qi + 1) * 4]
            .iter()
            .map(|&v| v * weight_scale)
            .collect();
        let expected = sparse::lightning_indexer_scores(
            &iq[qi * 512..(qi + 1) * 512],
            &idx_f32,
            &scaled,
            4,
            128,
        )?;
        let got = &scores[qi * n_total..(qi + 1) * n_total];
        indexer_rel = indexer_rel.max(rel_l2(got, &expected));
        for (g, e) in got.iter().zip(&expected) {
            indexer_abs = indexer_abs.max((g - e).abs());
        }
    }
    if indexer_rel > 1e-4 {
        return Err(format!(
            "prompt WMMA indexer rel_l2={indexer_rel:.3e} exceeds 1e-4"
        ));
    }
    println!(
        "prompt WMMA indexer {format:?} n={n_total} queries={iq_queries} chunks=3 max_rel_l2={indexer_rel:.3e} max_abs={indexer_abs:.3e}"
    );

    let queries = 7usize;
    let selected: Vec<Vec<u32>> = vec![
        vec![0],
        (1..32).collect(),
        (0..32).collect(),
        (0..33).collect(),
        (0..63).collect(),
        (4090..4190).collect(),
        (0..2048).map(|i| 1000 + 4 * i as u32).collect(),
    ];
    let n_selected: Vec<i32> = selected.iter().map(|s| s.len() as i32).collect();
    let mut indices = vec![0u32; queries * k_top];
    for (qi, sel) in selected.iter().enumerate() {
        indices[qi * k_top..qi * k_top + sel.len()].copy_from_slice(sel);
    }
    let q = random_values(queries * 16 * 256, 0x9106);
    let scale = 1.0f32 / 256.0f32.sqrt();
    let mut expected = Vec::with_capacity(queries);
    for qi in 0..queries {
        expected.push(sparse::sparse_attention_indices(
            &q[qi * 16 * 256..(qi + 1) * 16 * 256],
            &k_f32,
            &v_f32,
            16,
            256,
            256,
            scale,
            &selected[qi],
        )?);
    }
    let q_dev = DeviceBuf::from_slice(&q, Some(&stream))?;
    let idx_dev = DeviceBuf::from_slice(&indices, Some(&stream))?;
    let nsel_dev = DeviceBuf::from_slice(&n_selected, Some(&stream))?;
    let mut out = DeviceBuf::<f32>::alloc(queries * 16 * 256)?;
    gpu::nano_sparse_prompt_attention_f32(
        &q_dev,
        &idx_dev,
        &nsel_dev,
        cache.k_table(),
        cache.v_table(),
        &mut out,
        queries,
        16,
        k_top,
        cache.chunk_size(),
        cache.format(),
        scale * std::f32::consts::LOG2_E,
        Some(&stream),
    )?;
    let got = out.to_vec(Some(&stream))?;
    let mut attn_rel = 0.0f32;
    let mut attn_abs = 0.0f32;
    for qi in 0..queries {
        let g = &got[qi * 16 * 256..(qi + 1) * 16 * 256];
        attn_rel = attn_rel.max(rel_l2(g, &expected[qi]));
        for (a, b) in g.iter().zip(&expected[qi]) {
            attn_abs = attn_abs.max((a - b).abs());
        }
    }
    if attn_rel > 1e-4 {
        return Err(format!(
            "prompt WMMA attention rel_l2={attn_rel:.3e} exceeds 1e-4"
        ));
    }
    println!(
        "prompt WMMA attention {format:?} queries={queries} cells=1,31,32,33,63,100,2048 chunks=3 max_rel_l2={attn_rel:.3e} max_abs={attn_abs:.3e}"
    );
    Ok(())
}

fn round_f16(values: &mut [f32]) {
    for value in values {
        *value = f16::from_f32(*value).to_f32();
    }
}

fn run_model(args: &[String]) -> Result<(), String> {
    let mut positional = Vec::new();
    let mut wanted_layers = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--layer" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing value for --layer".into());
                }
                wanted_layers.push(
                    args[i]
                        .parse::<usize>()
                        .map_err(|_| "invalid --layer value")?,
                );
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown argument {other}"));
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }
    if positional.len() != 7 {
        return Err(
            "usage: nano_sparse_check model <Nano.gguf> <pos0-dir> <pos1-dir> <pos2-dir> <pos3-dir> <pos4-dir> <pos5-dir> [--layer <il>]"
                .into(),
        );
    }
    let model_path = PathBuf::from(&positional[0]);
    let caps: Vec<Capture> = positional[1..]
        .iter()
        .map(|p| Capture::open(Path::new(p)))
        .collect::<Result<Vec<_>, _>>()?;

    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    println!(
        "[nano_sparse_check] {} ({}) | loading Nano CPU model...",
        dev.name, dev.arch
    );
    let cpu = NanoCpuModel::open(&model_path)?;
    println!("[nano_sparse_check] loading sparse-attention weights...");
    let model = NanoSparseModel::from_cpu(&cpu, &stream)?;
    let mut cache = SparseKvCache::new(&model.cfg, 262_144, KvFormat::F16, &stream)?;
    let cfg = &model.cfg;
    let e = cfg.n_embd;

    let mut layers: Vec<usize> = if wanted_layers.is_empty() {
        (0..cfg.n_layer)
            .filter(|&il| !cfg.is_gdp(il))
            .collect()
    } else {
        wanted_layers
    };
    for &il in &layers {
        if cfg.is_gdp(il) {
            return Err(format!("layer {il} is not a sparse-attention layer"));
        }
    }
    layers.sort_unstable();
    layers.dedup();
    println!(
        "[nano_sparse_check] sparse layers={} | positions 2..5 compared; positions 0..1 seed the cache",
        layers.len()
    );

    let mut s_q = Stat::new("sp_q");
    let mut s_k = Stat::new("sp_k_f16");
    let mut s_v = Stat::new("sp_v_f16");
    let mut s_idx_k_raw = Stat::new("sp_idx_k_raw");
    let mut s_idx_k = Stat::new("sp_idx_k_f16");
    let mut s_idx_q_norm = Stat::new("sp_idx_q_norm");
    let mut s_idx_q = Stat::new("sp_idx_q");
    let mut s_idx_w = Stat::new("sp_idx_w_scaled");
    let mut s_scores = Stat::new("sp_idx_scores");
    let mut s_attn_out = Stat::new("sp_attn_out");
    let mut s_update = Stat::new("attn_update");
    let idx_scale = 1.0 / ((cfg.indexer_n_head * cfg.indexer_head_size) as f32).sqrt();
    let mut topk_checks = 0usize;

    for &il in &layers {
        let layer_cache = cache
            .layer_mut(il)
            .ok_or_else(|| format!("layer {il} has no sparse cache"))?;
        for p in 0..caps.len() {
            let x_host = caps[p].f32(&format!("attn_norm_out-{il}"))?;
            if x_host.len() != e {
                return Err(format!(
                    "layer {il} pos {p}: attn_norm_out has {} values, expected {e}",
                    x_host.len()
                ));
            }
            let x_dev = DeviceBuf::from_slice(&x_host, Some(&stream))?;
            let dbg = model.forward_debug(il, &x_dev, 1, layer_cache, &stream)?;
            if p < 2 {
                continue;
            }
            let label = format!("layer {il} pos {p}");

            let got = dbg.q.to_vec(Some(&stream))?;
            s_q.add(label.clone(), &got, &caps[p].f32(&format!("sp_q-{il}"))?)?;

            let mut got = dbg.k.to_vec(Some(&stream))?;
            round_f16(&mut got);
            s_k.add(label.clone(), &got, &caps[p].f32(&format!("sp_k-{il}"))?)?;

            let mut got = dbg.v.to_vec(Some(&stream))?;
            round_f16(&mut got);
            s_v.add(label.clone(), &got, &caps[p].f32(&format!("sp_v-{il}"))?)?;

            let got = dbg.idx_k_raw.to_vec(Some(&stream))?;
            s_idx_k_raw.add(
                label.clone(),
                &got,
                &caps[p].f32(&format!("sp_idx_k_raw-{il}"))?,
            )?;

            let mut got = dbg.idx_k.to_vec(Some(&stream))?;
            round_f16(&mut got);
            s_idx_k.add(
                label.clone(),
                &got,
                &caps[p].f32(&format!("sp_idx_k-{il}"))?,
            )?;

            let got = dbg
                .idx_q_norm
                .as_ref()
                .ok_or_else(|| format!("{label}: idx_q_norm is missing"))?
                .to_vec(Some(&stream))?;
            s_idx_q_norm.add(
                label.clone(),
                &got,
                &caps[p].f32(&format!("sp_idx_q_norm-{il}"))?,
            )?;

            let got = dbg
                .idx_q
                .as_ref()
                .ok_or_else(|| format!("{label}: idx_q is missing"))?
                .to_vec(Some(&stream))?;
            s_idx_q.add(
                label.clone(),
                &got,
                &caps[p].f32(&format!("sp_idx_q-{il}"))?,
            )?;

            let raw = dbg
                .idx_w
                .as_ref()
                .ok_or_else(|| format!("{label}: idx_w is missing"))?
                .to_vec(Some(&stream))?;
            let scaled: Vec<f32> = raw.iter().map(|&v| v * idx_scale).collect();
            s_idx_w.add(
                label.clone(),
                &scaled,
                &caps[p].f32(&format!("sp_idx_w-{il}"))?,
            )?;

            let got = dbg
                .scores
                .as_ref()
                .ok_or_else(|| format!("{label}: indexer scores are missing"))?
                .to_vec(Some(&stream))?;
            s_scores.add(
                label.clone(),
                &got,
                &caps[p].f32(&format!("sp_idx_scores-{il}"))?,
            )?;

            let cpu_topk = caps[p].i32(&format!("sp_idx_topk-{il}"))?;
            let gpu_selected = dbg.selected.to_vec(Some(&stream))?;
            if dbg.n_selected.len() != 1
                || dbg.n_selected[0] as usize != cpu_topk.len()
            {
                return Err(format!(
                    "{label}: selected count {:?} does not match CPU top-k length {}",
                    dbg.n_selected,
                    cpu_topk.len()
                ));
            }
            for (i, &cpu_index) in cpu_topk.iter().enumerate() {
                if cpu_index < 0 || gpu_selected[i] != cpu_index as u32 {
                    return Err(format!(
                        "{label}: selected[{i}] = {}, CPU {}",
                        gpu_selected[i], cpu_index
                    ));
                }
            }
            topk_checks += 1;

            let got = dbg.attn_out.to_vec(Some(&stream))?;
            s_attn_out.add(
                label.clone(),
                &got,
                &caps[p].f32(&format!("sp_attn_out-{il}"))?,
            )?;

            let got = dbg.update.to_vec(Some(&stream))?;
            s_update.add(
                label.clone(),
                &got,
                &caps[p].f32(&format!("attn_update-{il}"))?,
            )?;
        }
    }

    println!("\n[CPU comparison, positions 2..5]");
    let stats = [
        &s_q,
        &s_k,
        &s_v,
        &s_idx_k_raw,
        &s_idx_k,
        &s_idx_q_norm,
        &s_idx_q,
        &s_idx_w,
        &s_scores,
        &s_attn_out,
        &s_update,
    ];
    for stat in stats {
        stat.print();
    }
    println!(
        "  dense top-k selection       | n={:<5} | exact",
        topk_checks
    );
    let worst = stats
        .iter()
        .map(|s| s.max_rel)
        .fold(0.0f32, f32::max);
    if worst > 5e-2 {
        return Err(format!(
            "sparse layer comparison max_rel_l2={worst:.3e} exceeds 5e-2"
        ));
    }
    Ok(())
}

fn prefill_random_cache(
    cache: &mut SparseKvLayerCache,
    target: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    let batch = 4096usize;
    while cache.tokens() < target {
        let start = cache.tokens();
        let t = (target - start).min(batch);
        let k = random_values(t * 256, 0x9001u64 ^ start as u64);
        let v = random_values(t * 256, 0x9002u64 ^ start as u64);
        let idx = random_values(t * 128, 0x9003u64 ^ start as u64);
        let k_dev = DeviceBuf::from_slice(&k, Some(stream))?;
        let v_dev = DeviceBuf::from_slice(&v, Some(stream))?;
        let idx_dev = DeviceBuf::from_slice(&idx, Some(stream))?;
        cache.append_device(&k_dev, &v_dev, &idx_dev, stream)?;
    }
    Ok(())
}

fn run_long(args: &[String]) -> Result<(), String> {
    let mut positional = Vec::new();
    let mut wanted_layer = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--layer" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing value for --layer".into());
                }
                wanted_layer = Some(
                    args[i]
                        .parse::<usize>()
                        .map_err(|_| "invalid --layer value")?,
                );
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown argument {other}"));
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }
    if positional.len() != 1 {
        return Err(
            "usage: nano_sparse_check long <Nano.gguf> [--layer <il>]".into(),
        );
    }
    let model_path = PathBuf::from(&positional[0]);
    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    println!(
        "[nano_sparse_check] {} ({}) | loading Nano CPU model...",
        dev.name, dev.arch
    );
    let cpu = NanoCpuModel::open(&model_path)?;
    let model = NanoSparseModel::from_cpu(&cpu, &stream)?;
    let cfg = &model.cfg;
    let layer = match wanted_layer {
        Some(il) => il,
        None => (0..cfg.n_layer)
            .find(|&il| !cfg.is_gdp(il))
            .ok_or("model has no sparse-attention layer")?,
    };
    if cfg.is_gdp(layer) {
        return Err(format!("layer {layer} is not a sparse-attention layer"));
    }
    let contexts = [2_000usize, 2_048, 2_049, 30_000, 260_000, 262_144];
    let max_ctx = *contexts.last().unwrap();
    let mut cache = SparseKvLayerCache::new(
        cfg.key_length,
        cfg.value_length,
        cfg.indexer_head_size,
        max_ctx,
        KvFormat::F16,
        &stream,
    )?;
    let e = cfg.n_embd;
    let top_k = cfg.indexer_top_k;
    println!(
        "[nano_sparse_check] long-context layer {layer}: contexts 2000,2048,2049,30000,260000,262144"
    );
    for &target in &contexts {
        if cache.tokens() > target - 1 {
            return Err(format!(
                "cache has {} tokens, already past target {target}",
                cache.tokens()
            ));
        }
        prefill_random_cache(&mut cache, target - 1, &stream)?;
        let x = random_values(e, 0xA001u64 ^ target as u64);
        let x_dev = DeviceBuf::from_slice(&x, Some(&stream))?;
        let dbg = model.forward_debug(layer, &x_dev, 1, &mut cache, &stream)?;
        if cache.tokens() != target {
            return Err(format!(
                "long-context cache has {} tokens after target {target}",
                cache.tokens()
            ));
        }
        if target <= top_k {
            let got = dbg.selected.to_vec(Some(&stream))?;
            if dbg.n_selected[0] as usize != target {
                return Err(format!(
                    "dense target {target}: n_selected={}",
                    dbg.n_selected[0]
                ));
            }
            for (i, &value) in got[..target].iter().enumerate() {
                if value != i as u32 {
                    return Err(format!(
                        "dense target {target}: selected[{i}]={value}, expected {i}"
                    ));
                }
            }
            println!("context {target:>7}: dense, all cells selected (exact)");
        } else {
            let scores = dbg
                .scores
                .as_ref()
                .ok_or_else(|| format!("target {target}: indexer scores are missing"))?
                .to_vec(Some(&stream))?;
            if scores.len() != target {
                return Err(format!(
                    "target {target}: score buffer has {} values",
                    scores.len()
                ));
            }
            let mut expected = sparse::select_top_k_full(&scores, top_k)?;
            expected.sort_unstable();
            let got = dbg.selected.to_vec(Some(&stream))?;
            if dbg.n_selected[0] as usize != top_k {
                return Err(format!(
                    "target {target}: n_selected={}",
                    dbg.n_selected[0]
                ));
            }
            if got != expected {
                return Err(format!(
                    "target {target}: GPU top-{top_k} differs from CPU sort of the same scores"
                ));
            }
            println!(
                "context {target:>7}: top-{top_k} matches CPU sort of the same scores (exact)"
            );
        }
    }
    println!("LONG CONTEXT CHECK PASSED");
    Ok(())
}

fn prefill_random_all(
    cache: &mut SparseKvCache,
    target: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    let n_layer = cache.cfg.n_layer;
    while cache.tokens() < target {
        let start = cache.tokens();
        let t = (target - start).min(4096);
        let k = random_values(t * 256, 0xB001u64 ^ start as u64);
        let v = random_values(t * 256, 0xB002u64 ^ start as u64);
        let idx = random_values(t * 128, 0xB003u64 ^ start as u64);
        let k_dev = DeviceBuf::from_slice(&k, Some(stream))?;
        let v_dev = DeviceBuf::from_slice(&v, Some(stream))?;
        let idx_dev = DeviceBuf::from_slice(&idx, Some(stream))?;
        for il in 0..n_layer {
            if let Some(layer) = cache.layer_mut(il) {
                layer.append_device(&k_dev, &v_dev, &idx_dev, stream)?;
            }
        }
        let first = cache.tokens();
        for layer in cache.layers.iter().flatten() {
            if layer.tokens() != first {
                return Err("sparse layer caches have different token counts".into());
            }
        }
    }
    Ok(())
}

fn round_all_layers(
    model: &NanoSparseModel,
    cache: &mut SparseKvCache,
    layers: &[usize],
    x: &DeviceBuf<f32>,
    stream: &GpuStream,
) -> Result<(), String> {
    for &il in layers {
        let layer_cache = cache
            .layer_mut(il)
            .ok_or_else(|| format!("layer {il} has no sparse cache"))?;
        let _ = model.forward(il, x, 1, layer_cache, stream)?;
    }
    Ok(())
}

fn run_timing(args: &[String]) -> Result<(), String> {
    if !(1..=2).contains(&args.len()) || args[0].starts_with("--") {
        return Err("usage: nano_sparse_check timing <Nano.gguf> [fp8|f16]".into());
    }
    let format = args.get(1).map_or(Ok(KvFormat::default()), |v| KvFormat::parse(v))?;
    let model_path = PathBuf::from(&args[0]);
    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    println!(
        "[nano_sparse_check] {} ({}) | loading Nano CPU model...",
        dev.name, dev.arch
    );
    let cpu = NanoCpuModel::open(&model_path)?;
    let model = NanoSparseModel::from_cpu(&cpu, &stream)?;
    let cfg = &model.cfg;
    let layers: Vec<usize> = (0..cfg.n_layer)
        .filter(|&il| !cfg.is_gdp(il))
        .collect();
    if layers.is_empty() {
        return Err("model has no sparse-attention layers".into());
    }
    let contexts = [2_000usize, 2_048, 2_049, 30_000, 260_000, 262_144];
    let max_ctx = *contexts.last().unwrap();
    let mut cache = SparseKvCache::new(cfg, max_ctx, format, &stream)?;
    let x = random_values(cfg.n_embd, 0xC001);
    let x_dev = DeviceBuf::from_slice(&x, Some(&stream))?;
    println!(
        "[nano_sparse_check] timing {} sparse layers, {format:?} KV, context length measured after the token is appended",
        layers.len()
    );
    println!(
        "{:>8} | {:>14} | {:>14} | {:>14} | {:>10}",
        "context", "8-layer ms", "layer ms", "wall ms", "indexer GiB"
    );

    for (target_index, &target) in contexts.iter().enumerate() {
        let before_measured = target - 1;
        let current = cache.tokens();
        if current > before_measured {
            return Err(format!(
                "timing cache has {current} tokens, past target {target}"
            ));
        }
        let desired_warm = if target_index == 0 { 20 } else { 2 };
        let prefill_to = before_measured.saturating_sub(desired_warm);
        if current < prefill_to {
            prefill_random_all(&mut cache, prefill_to, &stream)?;
        }
        let current = cache.tokens();
        if current > before_measured {
            return Err(format!(
                "timing cache overshot target {target}: {current} > {before_measured}"
            ));
        }
        let warm = before_measured - current;
        for _ in 0..warm {
            round_all_layers(&model, &mut cache, &layers, &x_dev, &stream)?;
        }
        stream.sync()?;
        if cache.tokens() != before_measured {
            return Err(format!(
                "timing warm-up ended at {} tokens, expected {before_measured}",
                cache.tokens()
            ));
        }

        let e0 = GpuEvent::new()?;
        let e1 = GpuEvent::new()?;
        let wall_start = Instant::now();
        e0.record(Some(&stream))?;
        round_all_layers(&model, &mut cache, &layers, &x_dev, &stream)?;
        e1.record(Some(&stream))?;
        stream.sync()?;
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = GpuEvent::elapsed_ms(&e0, &e1)? as f64;
        for layer in cache.layers.iter().flatten() {
            if layer.tokens() != target {
                return Err(format!(
                    "timing cache ended at {} tokens, expected {target}",
                    layer.tokens()
                ));
            }
        }
        let per_layer = gpu_ms / layers.len() as f64;
        let indexer_bytes = if target > cfg.indexer_top_k {
            target as u64 * 128 * 2 * layers.len() as u64
        } else {
            0
        };
        let indexer_gib = indexer_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "{:>8} | {:>14.4} | {:>14.4} | {:>14.4} | {:>10.4}{}",
            target,
            gpu_ms,
            per_layer,
            wall_ms,
            indexer_gib,
            if target <= cfg.indexer_top_k {
                " (dense)"
            } else {
                ""
            }
        );
    }
    println!("TIMING DONE");
    Ok(())
}

fn time_ms_gpu<F>(
    stream: &GpuStream,
    reps: usize,
    mut f: F,
) -> Result<f64, String>
where
    F: FnMut() -> Result<(), String>,
{
    f()?;
    stream.sync()?;
    let e0 = GpuEvent::new()?;
    let e1 = GpuEvent::new()?;
    e0.record(Some(stream))?;
    for _ in 0..reps {
        f()?;
    }
    e1.record(Some(stream))?;
    stream.sync()?;
    Ok(GpuEvent::elapsed_ms(&e0, &e1)? as f64 / reps as f64)
}

fn run_detail(args: &[String]) -> Result<(), String> {
    if !(1..=2).contains(&args.len()) || args[0].starts_with("--") {
        return Err("usage: nano_sparse_check detail <Nano.gguf> [fp8|f16]".into());
    }
    let format = args.get(1).map_or(Ok(KvFormat::default()), |v| KvFormat::parse(v))?;
    let model_path = PathBuf::from(&args[0]);
    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    println!(
        "[nano_sparse_check] {} ({}) | loading Nano CPU model...",
        dev.name, dev.arch
    );
    let cpu = NanoCpuModel::open(&model_path)?;
    let model = NanoSparseModel::from_cpu(&cpu, &stream)?;
    let cfg = &model.cfg;
    let layers: Vec<usize> = (0..cfg.n_layer)
        .filter(|&il| !cfg.is_gdp(il))
        .collect();
    if layers.is_empty() {
        return Err("model has no sparse-attention layers".into());
    }
    let max_ctx = 262_144usize;
    let mut cache = SparseKvCache::new(cfg, max_ctx, format, &stream)?;
    prefill_random_all(&mut cache, 30_000, &stream)?;

    let q_idx = random_values(4 * 128, 0xD001);
    let w_idx = random_values(4, 0xD002);
    let scores_host = random_values(max_ctx, 0xD003);
    let q_attn = random_values(16 * 256, 0xD004);
    let selected_host: Vec<u32> = (0..2048u32).map(|i| 1000 + 4 * i).collect();
    let q_idx_dev = DeviceBuf::from_slice(&q_idx, Some(&stream))?;
    let w_idx_dev = DeviceBuf::from_slice(&w_idx, Some(&stream))?;
    let scores_dev = DeviceBuf::from_slice(&scores_host, Some(&stream))?;
    let mut scan_scores = DeviceBuf::<f32>::alloc(max_ctx)?;
    let mut topk_out = DeviceBuf::<u32>::alloc(2048)?;
    let q_attn_dev = DeviceBuf::from_slice(&q_attn, Some(&stream))?;
    let selected_dev = DeviceBuf::from_slice(&selected_host, Some(&stream))?;
    let mut attn_out = DeviceBuf::<f32>::alloc(16 * 256)?;
    let idx_scale = 1.0 / ((cfg.indexer_n_head * cfg.indexer_head_size) as f32).sqrt();
    let attn_scale = 1.0 / (cfg.key_length as f32).sqrt();

    for &n_ctx in &[30_000usize, 260_000, 262_144] {
        prefill_random_all(&mut cache, n_ctx, &stream)?;
        let idx_ms = time_ms_gpu(&stream, 2, || {
            for &il in &layers {
                let layer = cache
                    .layer(il)
                    .ok_or_else(|| format!("layer {il} has no sparse cache"))?;
                gpu::nano_sparse_indexer_scores_f32(
                    &q_idx_dev,
                    &w_idx_dev,
                    layer.idx_table(),
                    &mut scan_scores,
                    1,
                    n_ctx,
                    n_ctx,
                    4096,
                    format,
                    idx_scale,
                    Some(&stream),
                )?;
            }
            Ok(())
        })?;
        let topk_full_ms = time_ms_gpu(&stream, 2, || {
            for _ in &layers {
                gpu::nano_sparse_topk_f32(
                    &scores_dev,
                    None,
                    n_ctx,
                    &mut topk_out,
                    1,
                    n_ctx,
                    2048,
                    Some(&stream),
                )?;
            }
            Ok(())
        })?;
        let topk_prefilter_ms = if n_ctx > sparse::PREFILTER_MIN_CONTEXT {
            let capacity = sparse::PREFILTER_MAX_CANDIDATES;
            let mut candidate_keys = DeviceBuf::<u64>::alloc(capacity)?;
            Some(time_ms_gpu(&stream, 2, || {
                for _ in &layers {
                    gpu::nano_sparse_topk_prefilter_f32(
                        &scores_dev,
                        None,
                        n_ctx,
                        &mut candidate_keys,
                        capacity,
                        &mut topk_out,
                        1,
                        n_ctx,
                        2048,
                        sparse::PREFILTER_STRIDE,
                        None,
                        Some(&stream),
                    )?;
                }
                Ok(())
            })?)
        } else {
            None
        };
        let attn_ms = time_ms_gpu(&stream, 2, || {
            for &il in &layers {
                let layer = cache
                    .layer(il)
                    .ok_or_else(|| format!("layer {il} has no sparse cache"))?;
                gpu::nano_sparse_attention_f32(
                    &q_attn_dev,
                    &selected_dev,
                    None,
                    2048,
                    layer.k_table(),
                    layer.v_table(),
                    &mut attn_out,
                    1,
                    16,
                    2048,
                    4096,
                    format,
                    attn_scale,
                    Some(&stream),
                )?;
            }
            Ok(())
        })?;
        let indexer_bytes = n_ctx as u64 * 128 * 2 * layers.len() as u64;
        let gib = indexer_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let gbps = (indexer_bytes as f64 / (idx_ms / 1000.0)) / 1e9;
        match topk_prefilter_ms {
            Some(prefilter_ms) => println!(
                "context {:>7}: indexer {:>8.4} ms ({} layers, {:.4} GiB, {:.1} GB/s), topk full {:>8.4} ms, prefilter {:>8.4} ms, attention {:>8.4} ms",
                n_ctx,
                idx_ms,
                layers.len(),
                gib,
                gbps,
                topk_full_ms,
                prefilter_ms,
                attn_ms
            ),
            None => println!(
                "context {:>7}: indexer {:>8.4} ms ({} layers, {:.4} GiB, {:.1} GB/s), topk full {:>8.4} ms, attention {:>8.4} ms",
                n_ctx,
                idx_ms,
                layers.len(),
                gib,
                gbps,
                topk_full_ms,
                attn_ms
            ),
        }
    }
    println!("DETAIL TIMING DONE");
    Ok(())
}

fn run_batch(args: &[String]) -> Result<(), String> {
    if args.len() != 1 || args[0].starts_with("--") {
        return Err("usage: nano_sparse_check batch <Nano.gguf>".into());
    }
    let model_path = PathBuf::from(&args[0]);
    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    println!(
        "[nano_sparse_check] {} ({}) | loading Nano CPU model...",
        dev.name, dev.arch
    );
    let cpu = NanoCpuModel::open(&model_path)?;
    let model = NanoSparseModel::from_cpu(&cpu, &stream)?;
    let cfg = &model.cfg;
    let layer = (0..cfg.n_layer)
        .find(|&il| !cfg.is_gdp(il))
        .ok_or("model has no sparse-attention layer")?;
    let e = cfg.n_embd;
    for &(first_pos, t) in &[(5000usize, 8usize), (2044usize, 8usize)] {
        let capacity = first_pos + t + 1;
        let mut batch_cache = SparseKvLayerCache::new(
            cfg.key_length,
            cfg.value_length,
            cfg.indexer_head_size,
            capacity,
            KvFormat::F16,
            &stream,
        )?;
        let mut seq_cache = SparseKvLayerCache::new(
            cfg.key_length,
            cfg.value_length,
            cfg.indexer_head_size,
            capacity,
            KvFormat::F16,
            &stream,
        )?;
        prefill_random_cache(&mut batch_cache, first_pos, &stream)?;
        prefill_random_cache(&mut seq_cache, first_pos, &stream)?;
        let x = random_values(t * e, 0xE001u64 ^ first_pos as u64);
        let x_batch = DeviceBuf::from_slice(&x, Some(&stream))?;
        let batch_update = model.forward(layer, &x_batch, t, &mut batch_cache, &stream)?;
        let batch_host = batch_update.to_vec(Some(&stream))?;
        let mut sequential: Vec<Vec<f32>> = Vec::with_capacity(t);
        for i in 0..t {
            let x_i = DeviceBuf::from_slice(&x[i * e..(i + 1) * e], Some(&stream))?;
            let update = model.forward(layer, &x_i, 1, &mut seq_cache, &stream)?;
            sequential.push(update.to_vec(Some(&stream))?);
        }
        for i in 0..t {
            let got = &batch_host[i * e..(i + 1) * e];
            let expected = &sequential[i];
            if got != expected.as_slice() {
                let first = got
                    .iter()
                    .zip(expected)
                    .position(|(a, b)| a != b)
                    .unwrap_or(got.len());
                return Err(format!(
                    "batch first_pos={first_pos} token {i}: update differs at component {first}"
                ));
            }
        }
        if batch_cache.tokens() != first_pos + t
            || seq_cache.tokens() != first_pos + t
        {
            return Err(format!(
                "batch first_pos={first_pos}: cache token counts {} / {}",
                batch_cache.tokens(),
                seq_cache.tokens()
            ));
        }
        let mut cache_checks = 0usize;
        for &token in &[0usize, first_pos - 1, first_pos, first_pos + t - 1] {
            if batch_cache.read_k_raw(token, &stream)? != seq_cache.read_k_raw(token, &stream)?
                || batch_cache.read_v_raw(token, &stream)?
                    != seq_cache.read_v_raw(token, &stream)?
                || batch_cache.read_idx_raw(token, &stream)?
                    != seq_cache.read_idx_raw(token, &stream)?
            {
                return Err(format!(
                    "batch first_pos={first_pos}: cache differs at token {token}"
                ));
            }
            cache_checks += 1;
        }
        println!(
            "batch layer {layer} first_pos={first_pos} T={t}: updates {t}/{t} bitwise; cache rows {cache_checks}/{cache_checks} ({}/{} sparse)",
            (first_pos + 1..=first_pos + t)
                .filter(|&p| p > cfg.indexer_top_k)
                .count(),
            t
        );
    }
    println!("BATCH CHECK PASSED");
    Ok(())
}

fn selected_diff(a: &[u32], b: &[u32]) -> (usize, usize, usize) {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut overlap = 0usize;
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            overlap += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    (overlap, a.len() - overlap, b.len() - overlap)
}

fn run_cross(args: &[String]) -> Result<(), String> {
    let mut positional = Vec::new();
    let mut wanted_layer = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--layer" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing value for --layer".into());
                }
                wanted_layer = Some(
                    args[i]
                        .parse::<usize>()
                        .map_err(|_| "invalid --layer value")?,
                );
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown argument {other}"));
            }
            other => {
                positional.push(other.to_string());
                i += 1;
            }
        }
    }
    if positional.len() != 1 {
        return Err("usage: nano_sparse_check cross <Nano.gguf> [--layer <il>]".into());
    }
    let model_path = PathBuf::from(&positional[0]);
    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    println!(
        "[nano_sparse_check] {} ({}) | loading Nano CPU model...",
        dev.name, dev.arch
    );
    let cpu = NanoCpuModel::open(&model_path)?;
    let model = NanoSparseModel::from_cpu(&cpu, &stream)?;
    let cfg = &model.cfg;
    let layer = match wanted_layer {
        Some(il) => il,
        None => (0..cfg.n_layer)
            .find(|&il| !cfg.is_gdp(il))
            .ok_or("model has no sparse-attention layer")?,
    };
    if layer >= cfg.n_layer || cfg.is_gdp(layer) {
        return Err(format!("layer {layer} is not a sparse-attention layer"));
    }
    println!(
        "[nano_sparse_check] cross-check layer {layer}: synthetic prefix cache, one new token at contexts 2049 and 5000"
    );
    for &target in &[2049usize, 5000] {
        let prefix = target - 1;
        let mut state = NanoCpuState::new(cfg);
        state.pos = prefix;
        let mut cache = SparseKvLayerCache::new(
            cfg.key_length,
            cfg.value_length,
            cfg.indexer_head_size,
            target,
            KvFormat::F16,
            &stream,
        )?;

        let seed_base = (target as u64) << 40;
        let mut pos = 0usize;
        while pos < prefix {
            let t = (prefix - pos).min(4096);
            let k = random_values(t * cfg.key_length, seed_base ^ 0xA101 ^ pos as u64);
            let v = random_values(t * cfg.value_length, seed_base ^ 0xB202 ^ pos as u64);
            let idx = random_values(
                t * cfg.indexer_head_size,
                seed_base ^ 0xC303 ^ pos as u64,
            );
            {
                let kv = state
                    .kv
                    .get_mut(layer)
                    .and_then(Option::as_mut)
                    .ok_or_else(|| format!("layer {layer} has no CPU KV cache"))?;
                kv.k.extend(k.iter().map(|&value| f16::from_f32(value).to_f32()));
                kv.v.extend(v.iter().map(|&value| f16::from_f32(value).to_f32()));
                kv.idx
                    .extend(idx.iter().map(|&value| f16::from_f32(value).to_f32()));
            }
            let k_dev = DeviceBuf::from_slice(&k, Some(&stream))?;
            let v_dev = DeviceBuf::from_slice(&v, Some(&stream))?;
            let idx_dev = DeviceBuf::from_slice(&idx, Some(&stream))?;
            cache.append_device(&k_dev, &v_dev, &idx_dev, &stream)?;
            pos += t;
        }
        if cache.tokens() != prefix {
            return Err(format!(
                "cross-check cache has {} tokens, expected {prefix}",
                cache.tokens()
            ));
        }

        let x = random_values(cfg.n_embd, seed_base ^ 0xD404);
        let mut parts = LayerParts::default();
        let cpu_update = cpu.sparse_attention_layer(layer, &x, &mut state, Some(&mut parts))?;
        let x_dev = DeviceBuf::from_slice(&x, Some(&stream))?;
        let dbg = model.forward_debug(layer, &x_dev, 1, &mut cache, &stream)?;

        let cpu_q = parts.sp_q.as_ref().ok_or("CPU sparse q missing")?;
        let gpu_q = dbg.q.to_vec(Some(&stream))?;
        let cpu_k = parts.sp_k.as_ref().ok_or("CPU sparse k missing")?;
        let mut gpu_k = dbg.k.to_vec(Some(&stream))?;
        round_f16(&mut gpu_k);
        let cpu_v = parts.sp_v.as_ref().ok_or("CPU sparse v missing")?;
        let mut gpu_v = dbg.v.to_vec(Some(&stream))?;
        round_f16(&mut gpu_v);
        let cpu_idx_k = parts.sp_idx_k.as_ref().ok_or("CPU sparse idx_k missing")?;
        let mut gpu_idx_k = dbg.idx_k.to_vec(Some(&stream))?;
        round_f16(&mut gpu_idx_k);
        let cpu_idx_q = parts.sp_idx_q.as_ref().ok_or("CPU sparse idx_q missing")?;
        let gpu_idx_q = dbg
            .idx_q
            .as_ref()
            .ok_or("GPU sparse idx_q missing")?
            .to_vec(Some(&stream))?;
        let cpu_idx_w = parts.sp_idx_w.as_ref().ok_or("CPU sparse idx_w missing")?;
        let idx_scale =
            1.0 / ((cfg.indexer_n_head * cfg.indexer_head_size) as f32).sqrt();
        let gpu_idx_w: Vec<f32> = dbg
            .idx_w
            .as_ref()
            .ok_or("GPU sparse idx_w missing")?
            .to_vec(Some(&stream))?
            .iter()
            .map(|&value| value * idx_scale)
            .collect();
        let cpu_scores = parts.sp_idx_scores.as_ref().ok_or("CPU sparse scores missing")?;
        let gpu_scores = dbg
            .scores
            .as_ref()
            .ok_or("GPU sparse scores missing")?
            .to_vec(Some(&stream))?;
        let gpu_selected = dbg.selected.to_vec(Some(&stream))?;
        let mut expected_from_gpu_scores =
            sparse::select_top_k_full(&gpu_scores, cfg.indexer_top_k)?;
        expected_from_gpu_scores.sort_unstable();
        let gpu_topk_exact = expected_from_gpu_scores == gpu_selected;
        let mut cpu_selected = parts
            .sp_idx_topk
            .clone()
            .ok_or("CPU sparse top-k missing")?;
        cpu_selected.sort_unstable();
        let (overlap, only_cpu, only_gpu) = selected_diff(&cpu_selected, &gpu_selected);
        let cpu_attn = parts
            .sp_attn_out
            .as_ref()
            .ok_or("CPU sparse attention output missing")?;
        let gpu_attn = dbg.attn_out.to_vec(Some(&stream))?;
        let gpu_update = dbg.update.to_vec(Some(&stream))?;
        let kv = state
            .kv
            .get(layer)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("layer {layer} has no CPU KV cache"))?;
        let attn_scale = 1.0 / (cfg.key_length as f32).sqrt();
        // Keep the GPU selection set, but use the CPU q/K/V.  This separates
        // the effect of swapped boundary cells from the attention kernel.
        let cpu_attn_same_selection = sparse::sparse_attention_indices(
            cpu_q,
            &kv.k,
            &kv.v,
            cfg.n_head,
            cfg.key_length,
            cfg.value_length,
            attn_scale,
            &gpu_selected,
        )?;
        // Then use the GPU q, the GPU-selected cells and the GPU-rounded K/V
        // (the synthetic prefix is already identical in both caches).  The
        // remaining difference is only reduction order inside attention.
        let mut gpu_k_ref = kv.k.clone();
        let mut gpu_v_ref = kv.v.clone();
        let last_row = target - 1;
        let k_off = last_row * cfg.key_length;
        let v_off = last_row * cfg.value_length;
        gpu_k_ref[k_off..k_off + cfg.key_length].copy_from_slice(&gpu_k);
        gpu_v_ref[v_off..v_off + cfg.value_length].copy_from_slice(&gpu_v);
        let cpu_attn_gpu_inputs = sparse::sparse_attention_indices(
            &gpu_q,
            &gpu_k_ref,
            &gpu_v_ref,
            cfg.n_head,
            cfg.key_length,
            cfg.value_length,
            attn_scale,
            &gpu_selected,
        )?;

        let q_rel = rel_l2(&gpu_q, cpu_q);
        let k_rel = rel_l2(&gpu_k, cpu_k);
        let v_rel = rel_l2(&gpu_v, cpu_v);
        let idx_k_rel = rel_l2(&gpu_idx_k, cpu_idx_k);
        let idx_q_rel = rel_l2(&gpu_idx_q, cpu_idx_q);
        let idx_w_rel = rel_l2(&gpu_idx_w, cpu_idx_w);
        let scores_rel = rel_l2(&gpu_scores, cpu_scores);
        let attn_rel = rel_l2(&gpu_attn, cpu_attn);
        let update_rel = rel_l2(&gpu_update, &cpu_update);
        let same_selection_rel = rel_l2(&gpu_attn, &cpu_attn_same_selection);
        let matched_kernel_rel = rel_l2(&gpu_attn, &cpu_attn_gpu_inputs);
        println!(
            "cross layer {layer} n={target}: q={q_rel:.3e} k={k_rel:.3e} v={v_rel:.3e} idx_k={idx_k_rel:.3e} idx_q={idx_q_rel:.3e} idx_w={idx_w_rel:.3e} scores={scores_rel:.3e}"
        );
        println!(
            "  selected: GPU top-k vs CPU sort of GPU scores {}; CPU sparse vs GPU overlap {overlap}/{} (only CPU {only_cpu}, only GPU {only_gpu})",
            if gpu_topk_exact { "exact" } else { "MISMATCH" },
            cfg.indexer_top_k
        );
        println!(
            "  end-to-end CPU sparse vs GPU: attention rel_l2={attn_rel:.3e}, layer update rel_l2={update_rel:.3e}"
        );
        println!(
            "  same selection (CPU attention on GPU-selected cells) rel_l2={same_selection_rel:.3e}; matched GPU q/K/V kernel rel_l2={matched_kernel_rel:.3e}"
        );
        if !gpu_topk_exact {
            return Err(format!(
                "n={target}: GPU top-k differs from CPU sort of the same GPU scores"
            ));
        }
        if overlap + 8 < cfg.indexer_top_k {
            return Err(format!(
                "n={target}: only {overlap}/{} cells overlap between the CPU and GPU sparse paths",
                cfg.indexer_top_k
            ));
        }
        // These two bounds are the actual n>2048 attention-path evidence:
        // the same selected cells must agree to the CPU-vs-GPU input error,
        // and with the GPU inputs the reduction order must agree tightly.
        if same_selection_rel > 1e-2 {
            return Err(format!(
                "n={target}: CPU/GPU attention with the same selected cells differs by {same_selection_rel:.3e} (> 1e-2)"
            ));
        }
        if matched_kernel_rel > 1e-4 {
            return Err(format!(
                "n={target}: attention kernel differs from the CPU reference on the same GPU inputs by {matched_kernel_rel:.3e} (> 1e-4)"
            ));
        }
        // Coarse end-to-end sanity cap only.  The 5 boundary cell swaps at
        // 5,000 tokens come from the measured CPU-vs-GPU projection difference,
        // not from the top-k or attention kernels.
        if attn_rel > 1e-1 || update_rel > 1e-1 {
            return Err(format!(
                "n={target}: CPU sparse-path comparison exceeded 1e-1 (attention={attn_rel:.3e}, update={update_rel:.3e})"
            ));
        }
    }
    println!("CROSS CHECK PASSED");
    Ok(())
}

fn cache_row_values(kind: usize, token: usize, dim: usize) -> f32 {
    match kind {
        0 => ((token % 97) as f32) * 0.01 + ((dim % 31) as f32) * 0.001 - 0.5,
        1 => ((token % 89) as f32) * 0.02 - ((dim % 37) as f32) * 0.002 + 0.25,
        _ => ((token % 113) as f32) * 0.015 + ((dim % 29) as f32) * 0.003 - 0.75,
    }
}

fn make_cache_batch(start: usize, t: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut k = vec![0.0f32; t * 256];
    let mut v = vec![0.0f32; t * 256];
    let mut idx = vec![0.0f32; t * 128];
    for local in 0..t {
        let token = start + local;
        for d in 0..256 {
            k[local * 256 + d] = cache_row_values(0, token, d);
            v[local * 256 + d] = cache_row_values(1, token, d);
        }
        for d in 0..128 {
            idx[local * 128 + d] = cache_row_values(2, token, d);
        }
    }
    (k, v, idx)
}

fn expected_row(kind: usize, token: usize, width: usize, format: KvFormat) -> Vec<f32> {
    let row: Vec<f32> = (0..width).map(|d| cache_row_values(kind, token, d)).collect();
    stored(&row, format)
}

fn run_cache(format: KvFormat) -> Result<(), String> {
    let stream = GpuStream::new()?;
    let mut cache = SparseKvLayerCache::new(256, 256, 128, 8192, format, &stream)?;

    let first = 4090usize;
    let (k0, v0, idx0) = make_cache_batch(0, first);
    let k0_dev = DeviceBuf::from_slice(&k0, Some(&stream))?;
    let v0_dev = DeviceBuf::from_slice(&v0, Some(&stream))?;
    let idx0_dev = DeviceBuf::from_slice(&idx0, Some(&stream))?;
    cache.append_device(&k0_dev, &v0_dev, &idx0_dev, &stream)?;
    if cache.tokens() != first || cache.chunk_count() != 1 {
        return Err("cache state after first batch is wrong".into());
    }
    let before_append: Vec<(usize, Vec<u8>, Vec<u8>, Vec<u8>)> = [0usize, 2047, 4089]
        .iter()
        .map(|&token| {
            Ok((
                token,
                cache.read_k_raw(token, &stream)?,
                cache.read_v_raw(token, &stream)?,
                cache.read_idx_raw(token, &stream)?,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let second = 20usize;
    let (k1, v1, idx1) = make_cache_batch(first, second);
    let k1_dev = DeviceBuf::from_slice(&k1, Some(&stream))?;
    let v1_dev = DeviceBuf::from_slice(&v1, Some(&stream))?;
    let idx1_dev = DeviceBuf::from_slice(&idx1, Some(&stream))?;
    cache.append_device(&k1_dev, &v1_dev, &idx1_dev, &stream)?;
    if cache.tokens() != first + second || cache.chunk_count() != 2 {
        return Err("cache state after second batch is wrong".into());
    }
    for (token, k0, v0, idx0) in &before_append {
        if cache.read_k_raw(*token, &stream)? != *k0
            || cache.read_v_raw(*token, &stream)? != *v0
            || cache.read_idx_raw(*token, &stream)? != *idx0
        {
            return Err(format!(
                "appending a new chunk changed earlier token {token}"
            ));
        }
    }

    for &token in &[0usize, 2047, 4089, 4090, 4109] {
        for (kind, name, row) in [
            (0, "K", cache.read_k(token, &stream)?),
            (1, "V", cache.read_v(token, &stream)?),
            (2, "indexer", cache.read_idx(token, &stream)?),
        ] {
            let expected = expected_row(kind, token, row.len(), format);
            if let Some(d) = row.iter().zip(&expected).position(|(a, b)| a != b) {
                return Err(format!("cache {name} mismatch at token {token} dim {d}"));
            }
        }
    }

    // The same 4110 tokens appended in one call must produce identical cache
    // rows, including rows that straddle the 4096-token chunk boundary.
    let mut one_shot = SparseKvLayerCache::new(256, 256, 128, 8192, format, &stream)?;
    let (k_all, v_all, idx_all) = make_cache_batch(0, first + second);
    let k_all_dev = DeviceBuf::from_slice(&k_all, Some(&stream))?;
    let v_all_dev = DeviceBuf::from_slice(&v_all, Some(&stream))?;
    let idx_all_dev = DeviceBuf::from_slice(&idx_all, Some(&stream))?;
    one_shot.append_device(&k_all_dev, &v_all_dev, &idx_all_dev, &stream)?;
    if one_shot.tokens() != first + second || one_shot.chunk_count() != 2 {
        return Err("one-shot cache state is wrong".into());
    }
    for &token in &[0usize, 2047, 4089, 4090, 4109] {
        if cache.read_k_raw(token, &stream)? != one_shot.read_k_raw(token, &stream)?
            || cache.read_v_raw(token, &stream)? != one_shot.read_v_raw(token, &stream)?
            || cache.read_idx_raw(token, &stream)? != one_shot.read_idx_raw(token, &stream)?
        {
            return Err(format!(
                "multi-batch and one-shot caches differ at token {token}"
            ));
        }
    }

    // Shared chunks: the same rows through externally installed storage.
    let mut external =
        SparseKvLayerCache::new_external(256, 256, 128, 8192, format, &stream)?;
    let k_ext0 = DeviceBuf::<u8>::alloc(4096 * format.row_bytes(256))?;
    let v_ext0 = DeviceBuf::<u8>::alloc(4096 * format.row_bytes(256))?;
    let i_ext0 = DeviceBuf::<u8>::alloc(4096 * format.row_bytes(128))?;
    external.install_chunk(
        0,
        k_ext0.device_ptr() as u64,
        v_ext0.device_ptr() as u64,
        i_ext0.device_ptr() as u64,
        &stream,
    )?;
    external.append_device(&k0_dev, &v0_dev, &idx0_dev, &stream)?;
    if external.tokens() != first || external.chunk_count() != 1 {
        return Err("external cache state after first batch is wrong".into());
    }
    let k_ext1 = DeviceBuf::<u8>::alloc(4096 * format.row_bytes(256))?;
    let v_ext1 = DeviceBuf::<u8>::alloc(4096 * format.row_bytes(256))?;
    let i_ext1 = DeviceBuf::<u8>::alloc(4096 * format.row_bytes(128))?;
    external.install_chunk(
        1,
        k_ext1.device_ptr() as u64,
        v_ext1.device_ptr() as u64,
        i_ext1.device_ptr() as u64,
        &stream,
    )?;
    external.append_device(&k1_dev, &v1_dev, &idx1_dev, &stream)?;
    if external.tokens() != first + second || external.chunk_count() != 2 {
        return Err("external cache state after second batch is wrong".into());
    }
    for &token in &[0usize, 2047, 4089, 4090, 4109] {
        if external.read_k_raw(token, &stream)? != one_shot.read_k_raw(token, &stream)?
            || external.read_v_raw(token, &stream)? != one_shot.read_v_raw(token, &stream)?
            || external.read_idx_raw(token, &stream)? != one_shot.read_idx_raw(token, &stream)?
        {
            return Err(format!(
                "external shared cache differs from allocated cache at token {token}"
            ));
        }
    }
    println!("cache {format:?} 4090+20 vs one-shot 4110, 2 chunks, exact; external shared chunks match");
    Ok(())
}

fn both_formats(check: fn(KvFormat) -> Result<(), String>) -> Result<(), String> {
    check(KvFormat::F16)?;
    check(KvFormat::Fp8)
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(String::as_str);
    match mode {
        None | Some("all") => {
            both_formats(run_cache)?;
            run_topk()?;
            run_batch_topk()?;
            both_formats(run_indexer)?;
            both_formats(run_attention)?;
            both_formats(run_prompt_wmma)?;
        }
        Some("cache") => both_formats(run_cache)?,
        Some("topk") => {
            run_topk()?;
            run_batch_topk()?;
        }
        Some("indexer") => both_formats(run_indexer)?,
        Some("attention") => both_formats(run_attention)?,
        Some("prompt") => both_formats(run_prompt_wmma)?,
        Some("model") => run_model(&args[1..])?,
        Some("long") => run_long(&args[1..])?,
        Some("timing") => run_timing(&args[1..])?,
        Some("detail") => run_detail(&args[1..])?,
        Some("batch") => run_batch(&args[1..])?,
        Some("cross") => run_cross(&args[1..])?,
        Some(other) => {
            return Err(format!(
                "unknown mode `{other}` (use cache, topk, indexer, attention, prompt, model, long, timing, detail, batch, cross or all)"
            ))
        }
    }
    println!("NANO SPARSE CHECK PASSED");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
