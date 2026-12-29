//! Stress and memory-limit harness for the expert warehouse.
//!
//! Modes:
//!   stress   synthetic 4-layer model; LRU, SSD, RAM and H2D churn with
//!            byte-for-byte FNV-1a checks of every expert read back
//!   limits   logical 28-layer model backed by a small cycling file; checks
//!            the RAM limit and process RSS over many tokens
//!   hog      allocate anonymous memory, touch every page, then sleep
//!
//! Usage:
//!   nano_warehouse_check [stress|limits|hog] [options]
//!   nano_warehouse_check --help

use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use swik::gpu::GpuStream;
use swik::warehouse::{
    ExpertPart, ExpertSpec, ExpertWarehouse, LayerConfig, WarehouseConfig,
};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

const DEFAULT_SECONDS: u64 = 30;
const DEFAULT_RAM_GIB: f64 = 8.0;
const DEFAULT_SLOTS: usize = 16;
const DEFAULT_TOKENS: u64 = 80;
const DEFAULT_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

const STRESS_LAYERS: u32 = 4;
const STRESS_EXPERTS: u32 = 32;
const STRESS_PART_BYTES: usize = 512 * 1024;
const STRESS_SELECT: usize = 10;
const STRESS_FILE_BYTES: u64 =
    STRESS_LAYERS as u64 * STRESS_EXPERTS as u64 * 2 * STRESS_PART_BYTES as u64;
const STRESS_RAM_LIMIT: u64 = 16 * MIB;

const LIMIT_LAYERS: u32 = 28;
const LIMIT_EXPERTS: u32 = 512;
const LIMIT_PART_BYTES: usize = 1_000_000;
const LIMIT_SELECT: usize = 10;
const LIMIT_FILE_BYTES: u64 = 64_000_000;
const LIMIT_SLOT_STRIDE: u64 = 1 << 20;
const LIMIT_FILE_SLOTS: u64 = 60;
const LIMIT_DIRECT_READ_BYTES: u64 = 1_003_520; // align_up(1_000_000, 4096)
const LIMIT_TOTAL_BYTES: u64 = LIMIT_LAYERS as u64
    * LIMIT_EXPERTS as u64
    * 2
    * LIMIT_PART_BYTES as u64;

const RSS_OVERHEAD_ALLOWANCE: u64 = 512 * MIB;

struct Options {
    file: PathBuf,
    seconds: u64,
    ram_gib: f64,
    slots: usize,
    tokens: u64,
    pinned_ram: bool,
    direct_io: bool,
    reuse_file: bool,
    seed: u64,
    preload: bool,
    gib: Option<f64>,
    ram_low_gib: f64,
    ram_target_gib: f64,
    psi_pct: f64,
}

fn system_pressure_thresholds() -> (f64, f64) {
    let total = swik::platform::memory_info().total_bytes;
    if total == 0 {
        return (1.25, 2.0);
    }
    let low = (total / 4).clamp(1_342_177_280, 8 * GIB);
    (
        low as f64 / GIB as f64,
        low.saturating_add(GIB) as f64 / GIB as f64,
    )
}

impl Default for Options {
    fn default() -> Self {
        let (ram_low_gib, ram_target_gib) = system_pressure_thresholds();
        Self {
            file: PathBuf::from("target/warehouse_check.bin"),
            seconds: DEFAULT_SECONDS,
            ram_gib: DEFAULT_RAM_GIB,
            slots: DEFAULT_SLOTS,
            tokens: DEFAULT_TOKENS,
            pinned_ram: true,
            direct_io: true,
            reuse_file: false,
            seed: DEFAULT_SEED,
            preload: false,
            gib: None,
            ram_low_gib,
            ram_target_gib,
            psi_pct: 10.0,
        }
    }
}

fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.state)
    }
}

fn fnv_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash = (hash ^ byte as u64).wrapping_mul(FNV_PRIME);
    }
    hash
}

fn fnv1a(bytes: &[u8]) -> u64 {
    fnv_update(FNV_OFFSET, bytes)
}

fn pattern_seed(base: u64, tag: u64) -> u64 {
    let mut hash = FNV_OFFSET;
    hash = fnv_update(hash, b"swik-warehouse-check-v1");
    hash = fnv_update(hash, &base.to_le_bytes());
    hash = fnv_update(hash, &tag.to_le_bytes());
    mix64(hash)
}

fn slice_seed(base: u64, layer: u32, expert: u32, down: bool) -> u64 {
    let tag = ((layer as u64) << 33) ^ ((expert as u64) << 1) ^ down as u64;
    pattern_seed(base, tag)
}

fn fill_slice(out: &mut [u8], seed: u64) {
    let mut rng = SplitMix64::new(seed);
    let mut chunks = out.chunks_exact_mut(8);
    for chunk in &mut chunks {
        let value = rng.next();
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    let remainder = chunks.into_remainder();
    if !remainder.is_empty() {
        let value = rng.next();
        remainder.copy_from_slice(&value.to_le_bytes()[..remainder.len()]);
    }
}

fn choose_distinct(rng: &mut SplitMix64, pool: u32, count: usize) -> Vec<u32> {
    let mut picked: Vec<u32> = Vec::with_capacity(count);
    while picked.len() < count {
        let id = (rng.next() % pool as u64) as u32;
        if !picked.contains(&id) {
            picked.push(id);
        }
    }
    picked
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / MIB as f64
}

fn gib_to_bytes(gib: f64) -> Result<u64, String> {
    if !gib.is_finite() || gib <= 0.0 {
        return Err(format!("invalid GiB value {gib}"));
    }
    let bytes = gib * GIB as f64;
    if bytes >= u64::MAX as f64 {
        return Err(format!("GiB value {gib} is too large"));
    }
    Ok(bytes as u64)
}

fn parse_u64(name: &str, text: &str) -> Result<u64, String> {
    let parsed = if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else {
        text.parse::<u64>()
    };
    parsed.map_err(|e| format!("invalid {name} value {text:?}: {e}"))
}

fn parse_usize(name: &str, text: &str) -> Result<usize, String> {
    let value = parse_u64(name, text)?;
    usize::try_from(value).map_err(|_| format!("{name} value {value} is too large"))
}

fn parse_f64(name: &str, text: &str) -> Result<f64, String> {
    text.parse::<f64>()
        .map_err(|e| format!("invalid {name} value {text:?}: {e}"))
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut opts = Options::default();
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].as_str();
        let mut value = |name: &str| -> Result<String, String> {
            let next = index + 1;
            args.get(next)
                .cloned()
                .ok_or_else(|| format!("missing value after {name}"))
                .map(|v| {
                    index = next;
                    v
                })
        };
        match arg {
            "--file" => opts.file = PathBuf::from(value("--file")?),
            "--seconds" => opts.seconds = parse_u64("--seconds", &value("--seconds")?)?,
            "--ram-gib" => opts.ram_gib = parse_f64("--ram-gib", &value("--ram-gib")?)?,
            "--slots" => opts.slots = parse_usize("--slots", &value("--slots")?)?,
            "--tokens" => opts.tokens = parse_u64("--tokens", &value("--tokens")?)?,
            "--pinned-ram" => opts.pinned_ram = true,
            "--no-pinned-ram" => opts.pinned_ram = false,
            "--no-direct-io" => opts.direct_io = false,
            "--reuse-file" => opts.reuse_file = true,
            "--preload" => opts.preload = true,
            "--seed" => opts.seed = parse_u64("--seed", &value("--seed")?)?,
            "--gib" => opts.gib = Some(parse_f64("--gib", &value("--gib")?)?),
            "--ram-low-gib" => {
                opts.ram_low_gib = parse_f64("--ram-low-gib", &value("--ram-low-gib")?)?
            }
            "--ram-target-gib" => {
                opts.ram_target_gib = parse_f64("--ram-target-gib", &value("--ram-target-gib")?)?
            }
            "--psi-pct" => opts.psi_pct = parse_f64("--psi-pct", &value("--psi-pct")?)?,
            other => return Err(format!("unknown option {other:?}")),
        }
        index += 1;
    }
    Ok(opts)
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn target_file_path(path: &Path) -> Result<PathBuf, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("current_dir: {e}"))?;
    let target = normalize_path(&cwd.join("target"));
    let candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    };
    let candidate = normalize_path(&candidate);
    if !candidate.starts_with(&target) {
        return Err(format!(
            "--file {} must be under {}",
            path.display(),
            target.display()
        ));
    }
    Ok(candidate)
}

fn ensure_parent(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create directory {}: {e}", parent.display()))?;
        }
    }
    Ok(())
}

fn file_matches_size(path: &Path, expected: u64) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && m.len() == expected)
        .unwrap_or(false)
}

fn hash_file_slice(file: &File, offset: u64, len: usize) -> Result<u64, String> {
    let mut buf = vec![0u8; len];
    let mut done = 0usize;
    while done < len {
        let n = swik::platform::read_at(file, &mut buf[done..], offset + done as u64)
            .map_err(|e| format!("read at file offset {}: {e}", offset + done as u64))?;
        if n == 0 {
            return Err(format!(
                "short read at file offset {}",
                offset + done as u64
            ));
        }
        done += n;
    }
    Ok(fnv1a(&buf))
}

fn stress_offsets(layer: u32, expert: u32) -> (u64, u64) {
    let index = layer as u64 * STRESS_EXPERTS as u64 + expert as u64;
    let up = index * 2 * STRESS_PART_BYTES as u64;
    let down = up + STRESS_PART_BYTES as u64;
    (up, down)
}

fn prepare_stress_file(
    path: &Path,
    seed: u64,
    reuse_file: bool,
) -> Result<Vec<(u64, u64)>, String> {
    let count = (STRESS_LAYERS * STRESS_EXPERTS) as usize;
    let mut hashes = vec![(0u64, 0u64); count];
    if reuse_file && file_matches_size(path, STRESS_FILE_BYTES) {
        let file =
            File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        for layer in 0..STRESS_LAYERS {
            for expert in 0..STRESS_EXPERTS {
                let (up_offset, down_offset) = stress_offsets(layer, expert);
                let up_hash = hash_file_slice(&file, up_offset, STRESS_PART_BYTES)?;
                let down_hash = hash_file_slice(&file, down_offset, STRESS_PART_BYTES)?;
                hashes[(layer * STRESS_EXPERTS + expert) as usize] = (up_hash, down_hash);
            }
        }
        println!(
            "stress file reused: {} ({} bytes); expected hashes read from file",
            path.display(),
            STRESS_FILE_BYTES
        );
        return Ok(hashes);
    }

    ensure_parent(path)?;
    let mut file =
        File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut buf = vec![0u8; STRESS_PART_BYTES];
    for layer in 0..STRESS_LAYERS {
        for expert in 0..STRESS_EXPERTS {
            let index = (layer * STRESS_EXPERTS + expert) as usize;
            for down in [false, true] {
                fill_slice(&mut buf, slice_seed(seed, layer, expert, down));
                let hash = fnv1a(&buf);
                file.write_all(&buf)
                    .map_err(|e| format!("write {}: {e}", path.display()))?;
                if down {
                    hashes[index].1 = hash;
                } else {
                    hashes[index].0 = hash;
                }
            }
        }
    }
    file.sync_data()
        .map_err(|e| format!("sync {}: {e}", path.display()))?;
    let len = fs::metadata(path)
        .map_err(|e| format!("metadata {}: {e}", path.display()))?
        .len();
    if len != STRESS_FILE_BYTES {
        return Err(format!(
            "{}: expected {} bytes after writing, got {}",
            path.display(),
            STRESS_FILE_BYTES,
            len
        ));
    }
    println!(
        "stress file written: {} ({} bytes, {} layers x {} experts x 2 x {} bytes)",
        path.display(),
        STRESS_FILE_BYTES,
        STRESS_LAYERS,
        STRESS_EXPERTS,
        STRESS_PART_BYTES
    );
    Ok(hashes)
}

fn base_config(ram_limit_bytes: u64, pinned_ram: bool, direct_io: bool) -> WarehouseConfig {
    let mut cfg = WarehouseConfig::vram_only();
    cfg.ram_limit_bytes = ram_limit_bytes;
    cfg.pinned_ram = pinned_ram;
    cfg.direct_io = direct_io;
    cfg.dry_run = false;
    cfg.cpu_copies = false;
    cfg.preload_all_ram = false;
    cfg
}

fn run_stress(opts: &Options) -> Result<(), String> {
    if opts.preload {
        return Err("--preload is only valid in limits mode".into());
    }
    if opts.slots < STRESS_SELECT {
        return Err(format!(
            "--slots {} is too small: stress mode selects {} experts per layer",
            opts.slots, STRESS_SELECT
        ));
    }
    let path = target_file_path(&opts.file)?;
    let expected = prepare_stress_file(&path, opts.seed, opts.reuse_file)?;

    let mut specs = Vec::with_capacity((STRESS_LAYERS * STRESS_EXPERTS) as usize);
    for layer in 0..STRESS_LAYERS {
        for expert in 0..STRESS_EXPERTS {
            let (up_offset, down_offset) = stress_offsets(layer, expert);
            specs.push(ExpertSpec {
                layer,
                expert,
                up: ExpertPart {
                    file_offset: up_offset,
                    bytes: STRESS_PART_BYTES,
                },
                down: ExpertPart {
                    file_offset: down_offset,
                    bytes: STRESS_PART_BYTES,
                },
                cpu_copy_bytes: 0,
            });
        }
    }
    let layer_configs: Vec<LayerConfig> = (0..STRESS_LAYERS)
        .map(|layer| LayerConfig {
            layer,
            slot_capacity: opts.slots,
        })
        .collect();
    let cfg = base_config(STRESS_RAM_LIMIT, opts.pinned_ram, opts.direct_io);
    let stream = GpuStream::new()?;
    let mut warehouse = ExpertWarehouse::new(
        Some(&path),
        specs,
        layer_configs,
        cfg,
        Some(&stream),
    )?;

    let status = warehouse.status();
    println!(
        "stress start: file={} experts={} slots/layer={} ram_limit={:.1} MiB pinned_requested={} pinned_active={} direct_io={} direct_active={} seed={:#x} seconds={}",
        path.display(),
        warehouse.expert_count(),
        opts.slots,
        mib(status.ram_limit_bytes),
        status.pinned_requested,
        status.pinned_active,
        opts.direct_io,
        status.direct_io_active,
        opts.seed,
        opts.seconds
    );

    let mut rng = SplitMix64::new(pattern_seed(opts.seed, 0x5354_5245_5353));
    let start = Instant::now();
    let duration = Duration::from_secs(opts.seconds);
    let mut last_report = Instant::now();
    let mut iterations = 0u64;
    let mut verified = 0u64;
    let mut verify_d2h_bytes = 0u64;

    while start.elapsed() < duration {
        for layer in 0..STRESS_LAYERS {
            let ids = choose_distinct(&mut rng, STRESS_EXPERTS, STRESS_SELECT);
            warehouse.ensure_experts(layer, &ids, Some(&stream))?;
            for &expert in &ids {
                let (up, down) = warehouse.read_vram_expert(layer, expert, &stream)?;
                let got_up = fnv1a(&up);
                let got_down = fnv1a(&down);
                let (want_up, want_down) =
                    expected[(layer * STRESS_EXPERTS + expert) as usize];
                if got_up != want_up {
                    return Err(format!(
                        "hash mismatch layer={layer} expert={expert} matrix=up expected={want_up:016x} got={got_up:016x}"
                    ));
                }
                if got_down != want_down {
                    return Err(format!(
                        "hash mismatch layer={layer} expert={expert} matrix=down expected={want_down:016x} got={got_down:016x}"
                    ));
                }
                verified += 1;
                verify_d2h_bytes += up.len() as u64 + down.len() as u64;
            }
        }
        iterations += 1;
        if last_report.elapsed() >= Duration::from_secs(1) {
            let stats = warehouse.stats();
            println!(
                "stress progress: elapsed={:.1}s iter={} verified={} vram_loads={} ssd_reads={} d2h_verify={:.1} MiB ram_live={:.1} MiB ram_evictions={}",
                start.elapsed().as_secs_f64(),
                iterations,
                verified,
                stats.vram_loads,
                stats.ssd_reads,
                mib(verify_d2h_bytes),
                mib(warehouse.status().ram_live_bytes),
                stats.ram_evictions
            );
            let _ = std::io::stdout().flush();
            last_report = Instant::now();
        }
    }

    let status = warehouse.status();
    let stats = &status.stats;
    // The warehouse counts one SSD read per matrix, so each expert read from
    // the file contributes two reads.  Loads that did not read the file came
    // from RAM.
    let file_expert_loads = stats.ssd_reads / 2;
    let h2d_from_ram_loads = stats.vram_loads.saturating_sub(file_expert_loads);
    let total_d2h_bytes = stats.d2h_bytes.saturating_add(verify_d2h_bytes);
    println!(
        "stress summary: elapsed={:.2}s iterations={} experts_verified={} vram_loads={} vram_hits={} ssd_reads={} ssd={:.1} MiB d2h={:.1} MiB (verify={:.1} MiB, evict={:.1} MiB) h2d_from_ram_loads={} ram_evictions={} ensure_calls={} pinned_active={} direct_io_active={}",
        start.elapsed().as_secs_f64(),
        iterations,
        verified,
        stats.vram_loads,
        stats.vram_hits,
        stats.ssd_reads,
        mib(stats.ssd_bytes),
        mib(total_d2h_bytes),
        mib(verify_d2h_bytes),
        mib(stats.d2h_bytes),
        h2d_from_ram_loads,
        stats.ram_evictions,
        stats.ensure_calls,
        status.pinned_active,
        status.direct_io_active
    );
    println!("{}", warehouse.format_stats());
    println!("{}", warehouse.format_status());
    Ok(())
}

fn limit_file_offset(layer: u32, expert: u32, down: bool) -> u64 {
    let logical = (layer as u64 * LIMIT_EXPERTS as u64 + expert as u64) * 2 + down as u64;
    (logical % LIMIT_FILE_SLOTS) * LIMIT_SLOT_STRIDE
}

fn prepare_limits_file(path: &Path, seed: u64, reuse_file: bool) -> Result<(), String> {
    if reuse_file && file_matches_size(path, LIMIT_FILE_BYTES) {
        println!(
            "limits file reused: {} ({} bytes)",
            path.display(),
            LIMIT_FILE_BYTES
        );
        return Ok(());
    }
    ensure_parent(path)?;
    let mut file =
        File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    const CHUNK: usize = 1 << 20;
    let mut buf = vec![0u8; CHUNK];
    let mut offset = 0u64;
    let mut chunk_index = 0u64;
    while offset < LIMIT_FILE_BYTES {
        let n = (LIMIT_FILE_BYTES - offset).min(CHUNK as u64) as usize;
        let tag = 0x1000_0000_0000_0000u64.wrapping_add(chunk_index);
        fill_slice(&mut buf[..n], pattern_seed(seed, tag));
        file.write_all(&buf[..n])
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        offset += n as u64;
        chunk_index += 1;
    }
    file.sync_data()
        .map_err(|e| format!("sync {}: {e}", path.display()))?;
    let len = fs::metadata(path)
        .map_err(|e| format!("metadata {}: {e}", path.display()))?
        .len();
    if len != LIMIT_FILE_BYTES {
        return Err(format!(
            "{}: expected {} bytes after writing, got {}",
            path.display(),
            LIMIT_FILE_BYTES,
            len
        ));
    }
    println!(
        "limits file written: {} ({} bytes, cycling physical pattern)",
        path.display(),
        LIMIT_FILE_BYTES
    );
    Ok(())
}

fn read_vm_rss_bytes() -> Result<u64, String> {
    swik::platform::process_rss_bytes()
        .ok_or_else(|| "process RSS is unavailable on this OS".to_string())
}

fn run_limits(opts: &Options) -> Result<(), String> {
    if opts.slots < LIMIT_SELECT {
        return Err(format!(
            "--slots {} is too small: limits mode selects {} experts per layer",
            opts.slots, LIMIT_SELECT
        ));
    }
    let ram_limit = gib_to_bytes(opts.ram_gib)?;
    if opts.preload && ram_limit < LIMIT_TOTAL_BYTES {
        return Err(format!(
            "--preload needs at least {:.3} GiB of RAM limit, but --ram-gib {} gives {:.3} GiB",
            LIMIT_TOTAL_BYTES as f64 / GIB as f64,
            opts.ram_gib,
            ram_limit as f64 / GIB as f64
        ));
    }
    let max_direct_end =
        (LIMIT_FILE_SLOTS - 1) * LIMIT_SLOT_STRIDE + LIMIT_DIRECT_READ_BYTES;
    if max_direct_end > LIMIT_FILE_BYTES {
        return Err(format!(
            "internal limits layout error: direct read ends at {max_direct_end}, file is {LIMIT_FILE_BYTES}"
        ));
    }
    let path = target_file_path(&opts.file)?;
    prepare_limits_file(&path, opts.seed, opts.reuse_file)?;

    let mut specs = Vec::with_capacity((LIMIT_LAYERS * LIMIT_EXPERTS) as usize);
    for layer in 0..LIMIT_LAYERS {
        for expert in 0..LIMIT_EXPERTS {
            specs.push(ExpertSpec {
                layer,
                expert,
                up: ExpertPart {
                    file_offset: limit_file_offset(layer, expert, false),
                    bytes: LIMIT_PART_BYTES,
                },
                down: ExpertPart {
                    file_offset: limit_file_offset(layer, expert, true),
                    bytes: LIMIT_PART_BYTES,
                },
                cpu_copy_bytes: 0,
            });
        }
    }
    let layer_configs: Vec<LayerConfig> = (0..LIMIT_LAYERS)
        .map(|layer| LayerConfig {
            layer,
            slot_capacity: opts.slots,
        })
        .collect();
    let mut cfg = base_config(ram_limit, opts.pinned_ram, opts.direct_io);
    cfg.preload_all_ram = opts.preload;

    let stream = GpuStream::new()?;
    let baseline_rss = read_vm_rss_bytes()?;
    let mut warehouse = ExpertWarehouse::new(
        Some(&path),
        specs,
        layer_configs,
        cfg,
        Some(&stream),
    )?;
    let mut max_rss = baseline_rss;
    println!(
        "limits start: file={} experts={} total_expert_bytes={} ({:.3} GiB) layers={} slots/layer={} ram_limit={:.1} MiB ({:.3} GiB) pinned_requested={} pinned_active={} direct_io={} direct_active={} baseline_rss={:.1} MiB preload={} tokens={} seed={:#x}",
        path.display(),
        warehouse.expert_count(),
        warehouse.total_expert_bytes(),
        warehouse.total_expert_bytes() as f64 / GIB as f64,
        LIMIT_LAYERS,
        opts.slots,
        mib(ram_limit),
        ram_limit as f64 / GIB as f64,
        warehouse.status().pinned_requested,
        warehouse.status().pinned_active,
        opts.direct_io,
        warehouse.status().direct_io_active,
        mib(baseline_rss),
        opts.preload,
        opts.tokens,
        opts.seed
    );

    if opts.preload {
        let loaded = warehouse.preload_all_to_ram(Some(&stream))?;
        if loaded != warehouse.expert_count() {
            return Err(format!(
                "preload loaded {} of {} experts",
                loaded,
                warehouse.expert_count()
            ));
        }
        let status = warehouse.status();
        if status.ram_live_bytes > ram_limit {
            return Err(format!(
                "preload ram_live {} bytes exceeds limit {} bytes",
                status.ram_live_bytes, ram_limit
            ));
        }
        let rss = read_vm_rss_bytes()?;
        max_rss = max_rss.max(rss);
        println!(
            "limits preload: experts={} ram_live={:.1} MiB ram_peak={:.1} MiB rss={:.1} MiB",
            loaded,
            mib(status.ram_live_bytes),
            mib(status.ram_peak_bytes),
            mib(rss)
        );
        let _ = std::io::stdout().flush();
    }

    let mut rng = SplitMix64::new(pattern_seed(opts.seed, 0x4c49_4d49_5453));
    let mut max_live = warehouse.status().ram_live_bytes;
    for token in 0..opts.tokens {
        for layer in 0..LIMIT_LAYERS {
            let ids = choose_distinct(&mut rng, LIMIT_EXPERTS, LIMIT_SELECT);
            warehouse.ensure_experts(layer, &ids, Some(&stream))?;
            let live = warehouse.status().ram_live_bytes;
            if live > ram_limit {
                return Err(format!(
                    "ram_live {} bytes exceeds limit {} bytes at token {} layer {}",
                    live, ram_limit, token + 1, layer
                ));
            }
            max_live = max_live.max(live);
        }
        let status = warehouse.status();
        let stats = &status.stats;
        let rss = read_vm_rss_bytes()?;
        max_rss = max_rss.max(rss);
        max_live = max_live.max(status.ram_live_bytes);
        println!(
            "token {:>4}/{} ram_live={:>9.1} MiB ram_peak={:>9.1} MiB rss={:>9.1} MiB ssd_reads={} d2h={:>9.1} MiB vram_loads={}",
            token + 1,
            opts.tokens,
            mib(status.ram_live_bytes),
            mib(status.ram_peak_bytes),
            mib(rss),
            stats.ssd_reads,
            mib(stats.d2h_bytes),
            stats.vram_loads
        );
        let _ = std::io::stdout().flush();
    }

    let status = warehouse.status();
    if status.ram_live_bytes > ram_limit {
        return Err(format!(
            "final ram_live {} bytes exceeds limit {} bytes",
            status.ram_live_bytes, ram_limit
        ));
    }
    let final_rss = read_vm_rss_bytes()?;
    max_rss = max_rss.max(final_rss);
    max_live = max_live.max(status.ram_live_bytes);
    let allowance = baseline_rss
        .saturating_add(ram_limit)
        .saturating_add(RSS_OVERHEAD_ALLOWANCE);
    println!(
        "limits summary: tokens={} baseline_rss={:.1} MiB max_rss={:.1} MiB max_ram_live={:.1} MiB ram_limit={:.1} MiB rss_allowance={:.1} MiB (baseline + limit + 512 MiB) ram_live_within_limit={} rss_within_allowance={}",
        opts.tokens,
        mib(baseline_rss),
        mib(max_rss),
        mib(max_live),
        mib(ram_limit),
        mib(allowance),
        max_live <= ram_limit,
        max_rss <= allowance
    );
    println!("warehouse status: {:?}", status);
    println!("{}", warehouse.format_status());
    println!("{}", warehouse.format_stats());
    if max_rss > allowance {
        return Err(format!(
            "max VmRSS {:.1} MiB exceeds allowance {:.1} MiB (baseline {:.1} MiB + limit {:.1} MiB + 512 MiB)",
            mib(max_rss),
            mib(allowance),
            mib(baseline_rss),
            mib(ram_limit)
        ));
    }
    Ok(())
}

fn swap_used_bytes() -> Option<u64> {
    swik::platform::swap_used_bytes()
}

#[cfg(target_os = "linux")]
fn vmstat_value(key: &str) -> Option<u64> {
    let text = fs::read_to_string("/proc/vmstat").ok()?;
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        if fields.next() == Some(key) {
            return fields.next()?.parse::<u64>().ok();
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn vmstat_value(_key: &str) -> Option<u64> {
    None
}

#[cfg(target_os = "linux")]
fn psi_some_avg10() -> Option<f64> {
    let text = fs::read_to_string("/proc/pressure/memory").ok()?;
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

/// Fill the warehouse with the cycling 28-layer model, then spawn the `hog`
/// child and keep checking for memory pressure. This exercises the same
/// available-memory and Linux PSI checks the model performs after each
/// layer/token. Windows has no PSI/swap accounting, so this mode is Linux-only.
fn run_pressure(opts: &Options) -> Result<(), String> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = opts;
        return Err(
            "pressure mode requires Linux PSI/swap accounting; use stress or limits on Windows"
                .to_string(),
        );
    }
    #[cfg(target_os = "linux")]
    {
    if opts.slots < LIMIT_SELECT {
        return Err(format!(
            "--slots {} is too small: pressure mode selects {} experts per layer",
            opts.slots, LIMIT_SELECT
        ));
    }
    let ram_limit = gib_to_bytes(opts.ram_gib)?;
    let hog_gib = opts.gib.unwrap_or(8.0);
    let _hog_bytes = gib_to_bytes(hog_gib)?;
    let path = target_file_path(&opts.file)?;
    prepare_limits_file(&path, opts.seed, opts.reuse_file)?;
    let mut specs = Vec::with_capacity((LIMIT_LAYERS * LIMIT_EXPERTS) as usize);
    for layer in 0..LIMIT_LAYERS {
        for expert in 0..LIMIT_EXPERTS {
            specs.push(ExpertSpec {
                layer,
                expert,
                up: ExpertPart {
                    file_offset: limit_file_offset(layer, expert, false),
                    bytes: LIMIT_PART_BYTES,
                },
                down: ExpertPart {
                    file_offset: limit_file_offset(layer, expert, true),
                    bytes: LIMIT_PART_BYTES,
                },
                cpu_copy_bytes: 0,
            });
        }
    }
    let layer_configs: Vec<LayerConfig> = (0..LIMIT_LAYERS)
        .map(|layer| LayerConfig {
            layer,
            slot_capacity: opts.slots,
        })
        .collect();
    let mut cfg = base_config(ram_limit, opts.pinned_ram, opts.direct_io);
    cfg.ram_low_water_bytes = gib_to_bytes(opts.ram_low_gib)?;
    cfg.ram_target_bytes = gib_to_bytes(opts.ram_target_gib)?;
    cfg.psi_some_limit_pct = opts.psi_pct;
    let stream = GpuStream::new()?;
    let mut warehouse = ExpertWarehouse::new(
        Some(&path),
        specs,
        layer_configs,
        cfg,
        Some(&stream),
    )?;
    println!(
        "pressure fill start: ram_limit={:.1} MiB pinned_active={} direct_io={} low={:.3} GiB target={:.3} GiB psi={:.2}% tokens<= {}",
        mib(ram_limit),
        warehouse.status().pinned_active,
        warehouse.status().direct_io_active,
        opts.ram_low_gib,
        opts.ram_target_gib,
        opts.psi_pct,
        opts.tokens
    );
    let mut rng = SplitMix64::new(pattern_seed(opts.seed, 0x5052_4553_5355));
    let mut fill_tokens = 0u64;
    for token in 0..opts.tokens {
        for layer in 0..LIMIT_LAYERS {
            let ids = choose_distinct(&mut rng, LIMIT_EXPERTS, LIMIT_SELECT);
            warehouse.ensure_experts(layer, &ids, Some(&stream))?;
        }
        fill_tokens = token + 1;
        let live = warehouse.status().ram_live_bytes;
        println!(
            "pressure fill token {:>3}: ram_live={:.1} MiB peak={:.1} MiB",
            fill_tokens,
            mib(live),
            mib(warehouse.status().ram_peak_bytes)
        );
        let _ = std::io::stdout().flush();
        if live.saturating_add(2 * LIMIT_PART_BYTES as u64) >= ram_limit {
            break;
        }
    }
    let before = warehouse.status();
    let swap_before = swap_used_bytes().ok_or("cannot read swap usage")?;
    let pswpout_before = vmstat_value("pswpout").unwrap_or(0);
    let pswpin_before = vmstat_value("pswpin").unwrap_or(0);
    let psi_before = psi_some_avg10().unwrap_or(0.0);
    println!(
        "pressure ready: fill_tokens={} ram_live={:.1} MiB ram_peak={:.1} MiB swap_used={:.1} MiB mem_available={:.1} MiB psi_some_avg10={:.2}; spawning hog {:.3} GiB for {} s",
        fill_tokens,
        mib(before.ram_live_bytes),
        mib(before.ram_peak_bytes),
        mib(swap_before),
        mib(swik::platform::memory_info().available_bytes),
        psi_before,
        hog_gib,
        opts.seconds
    );
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let mut child = Command::new(exe)
        .arg("hog")
        .arg("--gib")
        .arg(format!("{hog_gib}"))
        .arg("--seconds")
        .arg(format!("{}", opts.seconds))
        .spawn()
        .map_err(|e| format!("spawn hog: {e}"))?;
    println!("pressure: spawned hog pid {}", child.id());
    let _ = std::io::stdout().flush();

    let start = Instant::now();
    let mut last_report = Instant::now();
    let mut polls = 0u64;
    let mut min_available = u64::MAX;
    let mut max_swap = swap_before;
    let timeout = Duration::from_secs(opts.seconds.saturating_add(30));
    loop {
        if let Err(e) = warehouse.apply_memory_pressure() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
        polls += 1;
        let available = swik::platform::memory_info().available_bytes;
        let swap_now = swap_used_bytes().unwrap_or(0);
        let psi_now = psi_some_avg10().unwrap_or(0.0);
        min_available = min_available.min(available);
        max_swap = max_swap.max(swap_now);
        if last_report.elapsed() >= Duration::from_secs(1) {
            let st = warehouse.status();
            println!(
                "pressure t={:.1}s avail={:.1} MiB swap_used={:.1} MiB psi={:.2} ram_live={:.1} MiB pressure_runs={} ram_evictions={}",
                start.elapsed().as_secs_f64(),
                mib(available),
                mib(swap_now),
                psi_now,
                mib(st.ram_live_bytes),
                st.stats.pressure_runs,
                st.stats.ram_evictions
            );
            let _ = std::io::stdout().flush();
            last_report = Instant::now();
        }
        match child.try_wait().map_err(|e| format!("wait hog: {e}"))? {
            Some(_) => break,
            None => {
                if start.elapsed() > timeout {
                    let _ = child.kill();
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
    let status = child.wait().map_err(|e| format!("wait hog: {e}"))?;
    let after = warehouse.status();
    let swap_after = swap_used_bytes().unwrap_or(0);
    let pswpout_after = vmstat_value("pswpout").unwrap_or(0);
    let pswpin_after = vmstat_value("pswpin").unwrap_or(0);
    let psi_after = psi_some_avg10().unwrap_or(0.0);
    println!(
        "pressure summary: polls={} hog_exit={} swap_before={:.1} MiB swap_after={:.1} MiB max_swap={:.1} MiB swap_growth={} MiB pswpout_delta={} pswpin_delta={} psi_before={:.2} psi_after={:.2} min_available={:.1} MiB ram_live_before={:.1} MiB ram_live_after={:.1} MiB pressure_runs={} ram_evictions={} trimmed_chunks={}",
        polls,
        status,
        mib(swap_before),
        mib(swap_after),
        mib(max_swap),
        mib(max_swap.saturating_sub(swap_before)),
        pswpout_after.saturating_sub(pswpout_before),
        pswpin_after.saturating_sub(pswpin_before),
        psi_before,
        psi_after,
        mib(min_available),
        mib(before.ram_live_bytes),
        mib(after.ram_live_bytes),
        after.stats.pressure_runs,
        after.stats.ram_evictions,
        after.stats.trimmed_chunks
    );
    println!("{}", warehouse.format_status());
    println!("{}", warehouse.format_stats());
    if max_swap > swap_before {
        return Err(format!(
            "swap grew by {:.1} MiB during pressure test",
            mib(max_swap.saturating_sub(swap_before))
        ));
    }
    Ok(())
    }
}

fn run_hog(opts: &Options) -> Result<(), String> {
    if opts.preload {
        return Err("--preload is only valid in limits mode".into());
    }
    let gib = opts
        .gib
        .ok_or("hog mode requires --gib F (memory in GiB)")?;
    let bytes = gib_to_bytes(gib)?;
    let bytes = usize::try_from(bytes).map_err(|_| format!("hog size {gib} GiB is too large"))?;
    let mut buf: Vec<u8> = Vec::new();
    buf.try_reserve_exact(bytes)
        .map_err(|e| format!("hog: cannot reserve {gib} GiB: {e}"))?;
    buf.resize(bytes, 0);
    let mut pages = 0u64;
    for offset in (0..bytes).step_by(4096) {
        buf[offset] = 0x5a;
        pages += 1;
    }
    println!("hog pid {}", std::process::id());
    println!(
        "hog ready: {:.3} GiB anonymous memory, {} pages touched, sleeping {} s",
        gib, pages, opts.seconds
    );
    let _ = std::io::stdout().flush();
    std::hint::black_box(&buf);
    std::thread::sleep(Duration::from_secs(opts.seconds));
    std::hint::black_box(&buf);
    println!("hog exiting pid {}", std::process::id());
    Ok(())
}

fn usage(program: &str) -> String {
    format!(
        "usage: {program} [stress|limits|hog] [options]\n\
         \n\
         modes:\n\
         \x20 stress   default; 4 layers x 32 experts, 1 MiB per expert, hash checks\n\
         \x20 limits   logical 28 layers x 512 experts (28.672 GB), small cycling file\n\
         \x20 hog      allocate --gib F GiB, touch every 4 KiB page, sleep --seconds N\n\
         \x20 pressure fill RAM, spawn hog, poll apply_memory_pressure, check swap\n\
         \n\
         options:\n\
         \x20 --file PATH          file under target/ (default target/warehouse_check.bin)\n\
         \x20 --seconds N          stress/hog duration (default {DEFAULT_SECONDS})\n\
         \x20 --ram-gib F          limits mode RAM limit in GiB (default {DEFAULT_RAM_GIB})\n\
         \x20 --slots N            VRAM slots per layer (default {DEFAULT_SLOTS})\n\
         \x20 --tokens N           limits mode token count (default {DEFAULT_TOKENS})\n\
         \x20 --pinned-ram         pinned RAM (default)\n\
         \x20 --no-pinned-ram      pageable RAM\n\
         \x20 --no-direct-io       buffered reads instead of direct I/O\n\
         \x20 --reuse-file         reuse an existing file of the expected size\n\
         \x20 --preload            limits mode: preload all experts into RAM\n\
         \x20 --gib F              hog/pressure memory in GiB\n\
         \x20 --ram-low-gib F      pressure low-water (default max(1.25, min(8, RAM/4)))\n\
         \x20 --ram-target-gib F   pressure eviction target (default low + 1 GiB)\n\
         \x20 --psi-pct F          pressure PSI threshold (default 10.0)\n\
         \x20 --seed U64           deterministic seed (default {DEFAULT_SEED:#x})\n\
         \x20 -h, --help           show this help\n"
    )
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let program = args
        .first()
        .cloned()
        .unwrap_or_else(|| "nano_warehouse_check".into());
    if args.iter().skip(1).any(|arg| arg == "--help" || arg == "-h") {
        print!("{}", usage(&program));
        return Ok(());
    }
    let mut mode = "stress".to_string();
    let mut start = 1usize;
    if let Some(first) = args.get(1) {
        if !first.starts_with('-') {
            mode = first.clone();
            start = 2;
        }
    }
    let opts = parse_options(&args[start..])?;
    match mode.as_str() {
        "stress" => run_stress(&opts),
        "limits" => run_limits(&opts),
        "hog" => run_hog(&opts),
        "pressure" => run_pressure(&opts),
        other => Err(format!(
            "unknown mode {other:?}; expected stress, limits, hog, or pressure"
        )),
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
