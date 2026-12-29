//! `swik probe`: measure this PC, cache the numbers, and choose starting
//! values for the Mistral 5 Nano expert offload.

pub mod cache;
pub mod cli;
pub mod cpu;
pub mod gpu;
#[cfg(test)]
mod iq2s_tables;
pub mod model;
pub mod report;
pub mod rules;
pub mod startup;
pub mod ssd;
pub mod system;

use std::path::PathBuf;
use std::time::Instant;

use serde::Serialize;

pub use cache::{
    CacheData, Deps, Fingerprint, RamGroup, SCHEMA_VERSION, default_cache_path, load_cache,
    save_cache,
};
pub use startup::{Overrides, StartupValues};

use cpu::{CpuMeasurement, CpuProbeOptions};
use gpu::{GpuInfo, LatencyMeasurement, PcieMeasurement, PcieOptions};
use model::ModelInfo;
use rules::{EXPERT_AVG_BYTES, GIB, NANO_EXPERT_TOTAL_BYTES};
use ssd::{SsdMeasurement, SsdOptions};

pub const PROBE_BUFFER_BYTES: usize = 512 << 20;
/// Must match `PROBE_BUFFER_BYTES`: a smaller buffer gets more last-level
/// cache hits and reports a higher RAM bandwidth than the saved measurement.
pub const BOOT_CHECK_BUFFER_BYTES: usize = 512 << 20;
pub const RAM_SAMPLE_MS: u64 = 200;
pub const RAM_SAMPLES: usize = 3;

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub model: Option<PathBuf>,
    pub device: i32,
    pub cache_path: PathBuf,
    pub force: bool,
    pub include_latency: bool,
    pub overrides: Overrides,
    pub print_progress: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            model: None,
            device: 0,
            cache_path: default_cache_path(),
            force: false,
            include_latency: false,
            overrides: Overrides::default(),
            print_progress: false,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ProbeOutcome {
    pub cache_path: String,
    pub cache_loaded: bool,
    pub measured: Vec<String>,
    pub reused: Vec<String>,
    pub skipped: Vec<String>,
    pub errors: Vec<String>,
    pub boot_ram_gbs: Option<f64>,
    pub boot_ram_change_pct: Option<f64>,
    pub ram_changed: bool,
    pub all_in_vram: bool,
    pub elapsed_secs: f64,
    pub updated_unix: u64,
    pub model: ModelInfo,
    pub fingerprint: Fingerprint,
    pub deps: Deps,
    pub cpu: Option<CpuMeasurement>,
    pub ram: Option<RamGroup>,
    pub pcie: Option<PcieMeasurement>,
    pub latency: Option<LatencyMeasurement>,
    pub ssd: Option<SsdMeasurement>,
    pub startup: StartupValues,
}

fn progress(opts: &RunOptions, msg: &str) {
    if opts.print_progress {
        eprintln!("[swik probe] {msg}");
    }
}

fn ram_thread_count(cpu_info: &system::CpuInfo) -> usize {
    cpu_info.physical_cores.clamp(1, 12)
}

fn measure_ram_group(
    buf: &[u8],
    threads: usize,
    ncpu: usize,
) -> RamGroup {
    let mut samples = Vec::with_capacity(RAM_SAMPLES);
    let mut other_max = 0.0f64;
    for s in 0..RAM_SAMPLES {
        let before = system::cpu_usage_snapshot();
        let t0 = Instant::now();
        let gbs = system::ram_read_sample(
            buf,
            threads,
            RAM_SAMPLE_MS,
            0x571C_0000 + s as u64 * 0x101,
        );
        let elapsed = t0.elapsed().as_secs_f64();
        let other = system::other_cpu_pct(before, system::cpu_usage_snapshot(), elapsed, ncpu);
        other_max = other_max.max(other);
        samples.push(gbs);
    }
    let best = samples.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min = samples.iter().cloned().fold(f64::INFINITY, f64::min);
    let spread = if min > 0.0 { (best - min) / min * 100.0 } else { 0.0 };
    RamGroup {
        samples,
        best_gbs: best,
        spread,
        other_cpu_pct: other_max,
        temporary: spread > 10.0 || other_max > 20.0,
        threads,
        buffer_bytes: buf.len() as u64,
    }
}

fn default_kernel_name() -> String {
    cpu::available_kernels()
        .first()
        .map(|k| k.name().to_string())
        .unwrap_or_else(|| "scalar".to_string())
}

/// Run the probe, reusing cached groups whose dependency strings still match.
pub fn run(opts: &RunOptions) -> Result<ProbeOutcome, String> {
    let t_start = Instant::now();
    let mut errors: Vec<String> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut measured: Vec<String> = Vec::new();
    let mut reused: Vec<String> = Vec::new();

    let cpu_info = system::cpu_info();
    let ram_info = system::ram_info();
    let gpu_info: Option<GpuInfo> = match gpu::gpu_info(opts.device) {
        Ok(g) => Some(g),
        Err(e) => {
            errors.push(format!("GPU info: {e}"));
            None
        }
    };
    let (model_info, model_warn) = model::parse_model(opts.model.as_deref());
    if let Some(w) = model_warn {
        errors.push(w);
    }

    // --- Early skip decisions ---------------------------------------------
    let all_in_vram = model_info.known
        && model_info.expert_total_bytes > 0
        && gpu_info.as_ref().is_some_and(|g| {
            g.vram_bytes
                >= model_info
                    .expert_total_bytes
                    .saturating_add(4 * GIB)
        });
    if all_in_vram {
        skipped.push("all experts fit in VRAM: all measurements skipped".to_string());
    }
    let dense_model = model_info.known && model_info.expert_total_bytes == 0;
    if dense_model {
        skipped.push("model has no MoE experts: expert measurements skipped".to_string());
    }
    let ram_budget_pre = rules::choose_ram_experts(
        ram_info.total_bytes,
        ram_info.available_bytes,
        model_info.expert_total_bytes,
    );
    let skip_ssd = all_in_vram
        || model_info.path.is_none()
        || !model_info.known
        || model_info.expert_total_bytes == 0
        || (model_info.known && ram_budget_pre.bytes >= model_info.expert_total_bytes);
    if skip_ssd && !dense_model && !all_in_vram {
        let reason = if all_in_vram {
            "all experts fit in VRAM".to_string()
        } else if model_info.path.is_none() {
            "no model path given".to_string()
        } else if !model_info.known {
            "model file unreadable".to_string()
        } else if model_info.expert_total_bytes == 0 {
            "model has no MoE experts".to_string()
        } else {
            format!(
                "all experts fit in RAM ({:.1} GiB budget >= {:.1} GiB experts)",
                ram_budget_pre.gib,
                model_info.expert_total_bytes as f64 / GIB as f64
            )
        };
        skipped.push(format!("SSD skipped: {reason}"));
    }

    // --- Fingerprint, deps, plan ------------------------------------------
    let mut fp = Fingerprint::build(&cpu_info, gpu_info.as_ref(), ram_info, &model_info, 0.0);
    let deps = Deps::build(&fp);
    let (cached, cache_warn) = load_cache(&opts.cache_path);
    if let Some(w) = cache_warn {
        errors.push(w);
    }
    let cache_loaded = cached.is_some();
    let gpu_ok = gpu_info.is_some();

    let mut need_cpu = true;
    let mut need_ram = true;
    let mut need_pcie = gpu_ok;
    let mut need_latency = opts.include_latency && gpu_ok;
    let mut need_ssd = !skip_ssd && model_info.known && model_info.path.is_some();
    let mut check_boot_ram = false;

    if let Some(c) = &cached {
        let cpu_reusable = c.deps.cpu == deps.cpu
            && c.cpu.is_some()
            && !c.cpu.as_ref().is_some_and(|x| x.is_temporary());
        let ram_reusable = c.deps.ram == deps.ram
            && c.ram.is_some()
            && !c.ram.as_ref().is_some_and(|x| x.temporary);
        let pcie_reusable = c.deps.pcie == deps.pcie
            && c.pcie.is_some()
            && !c.pcie.as_ref().is_some_and(|x| x.temporary);
        let latency_reusable = c.deps.latency == deps.latency
            && c.latency.is_some()
            && !c.latency.as_ref().is_some_and(|x| x.temporary || x.error.is_some());
        let ssd_reusable = c.deps.ssd == deps.ssd
            && c.ssd.is_some()
            && !c.ssd.as_ref().is_some_and(|x| x.temporary);

        need_cpu = opts.force || !cpu_reusable;
        need_ram = opts.force || !ram_reusable;
        need_pcie = gpu_ok && (opts.force || !pcie_reusable);
        need_latency = opts.include_latency && gpu_ok && (opts.force || !latency_reusable);
        need_ssd = !skip_ssd
            && model_info.known
            && model_info.path.is_some()
            && (opts.force || !ssd_reusable);
        // S depends on the CPU speed, so a fresh CPU measurement also needs a
        // fresh combined PCIe measurement.
        if need_cpu && gpu_ok && !all_in_vram && !dense_model {
            need_pcie = true;
        }
        if !opts.force && !need_ram {
            check_boot_ram = true;
        }
    }
    if all_in_vram || dense_model {
        need_cpu = false;
        need_ram = false;
        need_pcie = false;
        need_latency = false;
        need_ssd = false;
        check_boot_ram = false;
    }
    if !gpu_ok {
        need_pcie = false;
        need_latency = false;
        if !all_in_vram {
            skipped.push("PCIe/S skipped: GPU unavailable".to_string());
        }
    }
    if need_ssd && skip_ssd {
        need_ssd = false;
    }

    // --- Probe buffers ----------------------------------------------------
    let mut weights_buf: Option<(Vec<u8>, usize)> = None;
    let mut plain_buf: Option<Vec<u8>> = None;
    if all_in_vram {
        // no measurement buffers
    } else if need_cpu || need_pcie {
        progress(opts, "allocating 512 MiB IQ2_S probe buffer");
        weights_buf = Some(cpu::make_weight_buffer(PROBE_BUFFER_BYTES));
    } else if need_ram || check_boot_ram {
        plain_buf = Some(vec![0x5au8; BOOT_CHECK_BUFFER_BYTES]);
    }

    // --- Every-boot 0.3 s RAM check --------------------------------------
    let mut boot_ram_gbs = None;
    let mut boot_ram_change_pct = None;
    let mut ram_changed = false;
    if check_boot_ram && !all_in_vram {
        if let Some(c) = &cached {
            if let Some(ram) = &c.ram {
                let buf: &[u8] = weights_buf
                    .as_ref()
                    .map(|(v, _)| v.as_slice())
                    .or(plain_buf.as_deref())
                    .unwrap_or(&[]);
                if !buf.is_empty() {
                    progress(opts, "reading RAM for 0.3 s to compare with the saved value");
                    let threads = ram.threads.max(1);
                    let gbs = system::ram_boot_check(buf, threads);
                    let diff = cache::relative_diff_pct(gbs, ram.best_gbs);
                    boot_ram_gbs = Some(gbs);
                    boot_ram_change_pct = Some(diff);
                    if diff > 20.0 {
                        ram_changed = true;
                        errors.push(format!(
                            "RAM read {gbs:.1} GB/s differs from saved {:.1} GB/s by {diff:.0}% (>20%): re-measuring RAM, CPU and PCIe",
                            ram.best_gbs
                        ));
                        need_ram = true;
                        need_cpu = true;
                        if gpu_ok {
                            need_pcie = true;
                        }
                        // The 256 MiB plain buffer cannot feed the CPU/PCIe
                        // probe; replace it with the IQ2_S weight buffer.
                        if weights_buf.is_none() {
                            progress(opts, "allocating 512 MiB IQ2_S probe buffer");
                            plain_buf = None;
                            weights_buf = Some(cpu::make_weight_buffer(PROBE_BUFFER_BYTES));
                        }
                    }
                }
            }
        }
    }
    if need_ram && !all_in_vram && weights_buf.is_none() && plain_buf.is_none() {
        plain_buf = Some(vec![0x5au8; BOOT_CHECK_BUFFER_BYTES]);
    }

    // --- CPU --------------------------------------------------------------
    let mut cpu_group: Option<CpuMeasurement> = None;
    if need_cpu {
        let (weights, _) = weights_buf
            .as_ref()
            .ok_or("CPU probe needs the IQ2_S weight buffer")?;
        progress(opts, "measuring CPU IQ2_S expert compute");
        let cpu_opts = CpuProbeOptions {
            threads_candidates: system::thread_candidates(cpu_info.physical_cores),
            sample_ms: 40,
            samples: 3,
        };
        let m = cpu::measure_cpu(
            weights,
            &cpu_opts,
            cpu_info.logical_cpus,
            &system::cpu_usage_snapshot,
        );
        measured.push("cpu".to_string());
        cpu_group = Some(m);
    } else if let Some(c) = &cached {
        if c.deps.cpu == deps.cpu
            && c.cpu.is_some()
            && !c.cpu.as_ref().is_some_and(|x| x.is_temporary())
        {
            cpu_group = c.cpu.clone();
            reused.push("cpu".to_string());
        }
    }

    // --- RAM --------------------------------------------------------------
    let mut ram_group: Option<RamGroup> = None;
    if need_ram && !all_in_vram {
        let buf: &[u8] = weights_buf
            .as_ref()
            .map(|(v, _)| v.as_slice())
            .or(plain_buf.as_deref())
            .ok_or("RAM probe has no buffer")?;
        let threads = ram_thread_count(&cpu_info);
        progress(opts, &format!("measuring RAM read ({threads} threads)"));
        let g = measure_ram_group(buf, threads, cpu_info.logical_cpus);
        measured.push("ram".to_string());
        ram_group = Some(g);
    } else if let Some(c) = &cached {
        if c.deps.ram == deps.ram
            && c.ram.is_some()
            && !c.ram.as_ref().is_some_and(|x| x.temporary)
        {
            ram_group = c.ram.clone();
            reused.push("ram".to_string());
        }
    }

    // --- PCIe -------------------------------------------------------------
    let mut pcie_group: Option<PcieMeasurement> = None;
    if need_pcie && !all_in_vram {
        let cpu_choice = cpu_group
            .as_ref()
            .and_then(|c| c.choice.as_ref())
            .cloned();
        let (weights, _) = weights_buf
            .as_ref()
            .ok_or("PCIe probe needs the IQ2_S weight buffer")?;
        match cpu_choice {
            None => {
                errors.push(
                    "PCIe/S skipped: no CPU kernel choice available for the combined measurement"
                        .to_string(),
                );
            }
            Some(choice) => {
                let kernel = cpu::kernel_by_name(&choice.kernel);
                match kernel {
                    None => {
                        errors.push(format!(
                            "PCIe/S skipped: CPU kernel {} is not available on this CPU",
                            choice.kernel
                        ));
                    }
                    Some(kernel) => {
                        progress(
                            opts,
                            &format!(
                                "measuring PCIe L/S (staging + pinned RAM), CPU {} x {} threads",
                                choice.kernel, choice.threads
                            ),
                        );
                        let x = cpu::make_x(cpu::MAX_BENCH_TOKENS);
                        let pcie_opts = PcieOptions::default();
                        match gpu::measure_pcie(
                            opts.device,
                            weights,
                            &x,
                            kernel.as_ref(),
                            choice.threads,
                            &pcie_opts,
                            cpu_info.logical_cpus,
                            &system::cpu_usage_snapshot,
                        ) {
                            Ok(m) => {
                                measured.push("pcie".to_string());
                                pcie_group = Some(m);
                            }
                            Err(e) => {
                                errors.push(format!("PCIe/S measurement failed: {e}"));
                            }
                        }
                    }
                }
            }
        }
    }
    if pcie_group.is_none() {
        if let Some(c) = &cached {
            if c.deps.pcie == deps.pcie
                && c.pcie.is_some()
                && !c.pcie.as_ref().is_some_and(|x| x.temporary)
            {
                pcie_group = c.pcie.clone();
                if !measured.iter().any(|m| m == "pcie") {
                    reused.push("pcie".to_string());
                }
            }
        }
    }

    // --- Latency (explicit `swik probe` only) -----------------------------
    let mut latency_group: Option<LatencyMeasurement> = None;
    if opts.include_latency && gpu_ok && !all_in_vram && need_latency {
        progress(opts, "measuring GPU<->CPU flag round trip");
        let m = gpu::latency_probe(opts.device, 256, 3);
        if let Some(ref e) = m.error {
            errors.push(format!("GPU round-trip latency: {e}"));
        }
        measured.push("latency".to_string());
        latency_group = Some(m);
    } else if let Some(c) = &cached {
        if c.deps.latency == deps.latency
            && c.latency.is_some()
            && !c.latency.as_ref().is_some_and(|x| x.temporary || x.error.is_some())
        {
            latency_group = c.latency.clone();
            reused.push("latency".to_string());
        }
    }

    // --- SSD --------------------------------------------------------------
    let mut ssd_group: Option<SsdMeasurement> = None;
    if need_ssd && !skip_ssd && !all_in_vram {
        if let Some(path) = &model_info.path {
            progress(
                opts,
                &format!(
                    "measuring SSD random {} reads",
                    crate::platform::direct_io_name()
                ),
            );
            let ssd_opts = SsdOptions::default();
            match ssd::measure_ssd(
                std::path::Path::new(path),
                &ssd_opts,
                &system::cpu_usage_snapshot,
                cpu_info.logical_cpus,
            ) {
                Ok(m) => {
                    measured.push("ssd".to_string());
                    ssd_group = Some(m);
                }
                Err(e) => errors.push(format!("SSD measurement failed: {e}")),
            }
        }
    }
    if ssd_group.is_none() && !skip_ssd {
        if let Some(c) = &cached {
            if c.deps.ssd == deps.ssd
                && c.ssd.is_some()
                && !c.ssd.as_ref().is_some_and(|x| x.temporary)
            {
                ssd_group = c.ssd.clone();
                if !measured.iter().any(|m| m == "ssd") {
                    reused.push("ssd".to_string());
                }
            }
        }
    }

    // --- Fingerprint RAM speed and startup values --------------------------
    let ram_speed = ram_group
        .as_ref()
        .map(|r| r.best_gbs)
        .or(boot_ram_gbs)
        .unwrap_or(0.0);
    fp.ram_speed_measured_gbs = ram_speed;
    let startup = startup::compute_startup(
        cpu_group.as_ref().and_then(|c| c.choice.as_ref()),
        &default_kernel_name(),
        pcie_group.as_ref(),
        &model_info,
        &cpu_info,
        ram_info.total_bytes,
        ram_info.available_bytes,
        &opts.overrides,
        all_in_vram,
    );
    let updated_unix = cache::unix_now();

    let cache_ssd = ssd_group.clone().or_else(|| {
        cached.as_ref().and_then(|c| {
            if c.deps.ssd == deps.ssd {
                c.ssd.clone()
            } else {
                None
            }
        })
    });
    let data = CacheData {
        schema: SCHEMA_VERSION,
        fingerprint: fp.clone(),
        deps: deps.clone(),
        cpu: cpu_group.clone(),
        ram: ram_group.clone(),
        pcie: pcie_group.clone(),
        latency: latency_group.clone(),
        ssd: cache_ssd,
        startup: Some(startup.clone()),
        updated_unix,
    };
    if let Err(e) = save_cache(&opts.cache_path, &data) {
        errors.push(format!("saving probe cache: {e}"));
    }

    let elapsed_secs = t_start.elapsed().as_secs_f64();
    Ok(ProbeOutcome {
        cache_path: opts.cache_path.display().to_string(),
        cache_loaded,
        measured,
        reused,
        skipped,
        errors,
        boot_ram_gbs,
        boot_ram_change_pct,
        ram_changed,
        all_in_vram,
        elapsed_secs,
        updated_unix,
        model: model_info,
        fingerprint: fp,
        deps,
        cpu: cpu_group,
        ram: ram_group,
        pcie: pcie_group,
        latency: latency_group,
        ssd: ssd_group,
        startup,
    })
}

/// Values used when the engine only needs a quick startup summary. This is
/// the normal `swik` startup path: measure on first boot, then load the cache
/// and do the 0.3 s RAM check.
pub fn ensure_startup(opts: &RunOptions) -> Result<ProbeOutcome, String> {
    let mut o = opts.clone();
    o.include_latency = false;
    run(&o)
}

/// For unit-style checks and reports: the expected Nano expert size.
pub fn expert_avg_bytes() -> u64 {
    EXPERT_AVG_BYTES
}

pub fn nano_expert_total_bytes() -> u64 {
    NANO_EXPERT_TOTAL_BYTES
}
