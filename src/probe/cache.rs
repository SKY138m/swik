//! The single JSON cache: measured values, startup values and the PC
//! fingerprint. Groups are invalidated by comparing per-group dependency
//! strings built from the fingerprint.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::cpu::CpuMeasurement;
use super::gpu::{GpuInfo, LatencyMeasurement, PcieMeasurement};
use super::model::ModelInfo;
use super::ssd::SsdMeasurement;
use super::startup::StartupValues;
use super::system::{CpuInfo, RamInfo};

pub const SCHEMA_VERSION: u32 = 2;
/// Bump when the CPU/RAM/PCIe benchmark kernels or their meaning change.
pub const COMPUTE_CODE_VERSION: u32 = 3;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Fingerprint {
    pub cpu_model: String,
    pub cpu_physical_cores: usize,
    pub cpu_logical_threads: usize,
    /// Only the features that affect kernel availability, sorted.
    pub cpu_features: String,
    pub compute_code_version: u32,
    pub gpu_model: String,
    pub gpu_driver_name: String,
    pub gpu_arch: String,
    pub gpu_cu_count: i32,
    pub vram_bytes: u64,
    pub pci_bus_id: String,
    pub pcie_link: String,
    pub pcie_max_link: String,
    pub pcie_endpoint_link: String,
    pub rocm_version: String,
    pub hip_driver_version: String,
    pub kernel_release: String,
    pub ram_total_bytes: u64,
    pub ram_speed_source: String,
    pub ram_speed_measured_gbs: f64,
    pub model_path: String,
    pub model_drive: String,
    pub model_mount: String,
    pub model_format: String,
    pub model_bytes: u64,
}

impl Fingerprint {
    pub fn build(
        cpu: &CpuInfo,
        gpu: Option<&GpuInfo>,
        ram: RamInfo,
        model: &ModelInfo,
        ram_speed_measured_gbs: f64,
    ) -> Self {
        let wanted = ["avx2", "avx512f", "avx512bw", "avx512vnni", "fma"];
        let mut feats: Vec<&str> = cpu
            .flags
            .split_whitespace()
            .filter(|f| wanted.contains(f))
            .collect();
        feats.sort_unstable();
        let mut feats = feats;
        feats.dedup();
        Self {
            cpu_model: cpu.model.clone(),
            cpu_physical_cores: cpu.physical_cores,
            cpu_logical_threads: cpu.logical_cpus,
            cpu_features: feats.join(","),
            compute_code_version: COMPUTE_CODE_VERSION,
            gpu_model: gpu.map(|g| g.model.clone()).unwrap_or_else(|| "none".into()),
            gpu_driver_name: gpu
                .map(|g| g.driver_name.clone())
                .unwrap_or_else(|| "none".into()),
            gpu_arch: gpu.map(|g| g.arch.clone()).unwrap_or_else(|| "none".into()),
            gpu_cu_count: gpu.map(|g| g.cu_count).unwrap_or(0),
            vram_bytes: gpu.map(|g| g.vram_bytes).unwrap_or(0),
            pci_bus_id: gpu
                .map(|g| g.pci_bus_id.clone())
                .unwrap_or_else(|| "none".into()),
            pcie_link: gpu
                .map(|g| g.pcie_link.clone())
                .unwrap_or_else(|| "none".into()),
            pcie_max_link: gpu
                .map(|g| g.pcie_max_link.clone())
                .unwrap_or_else(|| "none".into()),
            pcie_endpoint_link: gpu
                .map(|g| g.pcie_endpoint_link.clone())
                .unwrap_or_else(|| "none".into()),
            rocm_version: gpu
                .map(|g| g.rocm_version.clone())
                .unwrap_or_else(|| "none".into()),
            hip_driver_version: gpu
                .map(|g| g.driver_version.clone())
                .unwrap_or_else(|| "none".into()),
            kernel_release: gpu
                .map(|g| g.kernel_release.clone())
                .unwrap_or_else(|| "none".into()),
            ram_total_bytes: ram.total_bytes,
            ram_speed_source: "measured".to_string(),
            ram_speed_measured_gbs,
            model_path: model.path.clone().unwrap_or_else(|| "none".into()),
            model_drive: model.drive.clone(),
            model_mount: model.mount.clone(),
            model_format: model.expert_format.clone(),
            model_bytes: model.file_bytes,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Deps {
    pub cpu: String,
    pub ram: String,
    pub pcie: String,
    pub latency: String,
    pub ssd: String,
}

impl Deps {
    pub fn build(fp: &Fingerprint) -> Self {
        let cpu_key = format!(
            "cpu={}|cores={}|threads={}|features={}|ram_total={}|code={}",
            fp.cpu_model,
            fp.cpu_physical_cores,
            fp.cpu_logical_threads,
            fp.cpu_features,
            fp.ram_total_bytes,
            fp.compute_code_version
        );
        let gpu_key = format!(
            "model={}|driver={}|arch={}|cu={}|vram={}|bus={}|pcie_max={}|rocm={}|hip_driver={}|kernel_ms={}",
            fp.gpu_model,
            fp.gpu_driver_name,
            fp.gpu_arch,
            fp.gpu_cu_count,
            fp.vram_bytes,
            fp.pci_bus_id,
            fp.pcie_max_link,
            fp.rocm_version,
            fp.hip_driver_version,
            fp.kernel_release
        );
        let ssd_key = format!(
            "drive={}|mount={}|fs_model={}|bytes={}",
            fp.model_drive, fp.model_mount, fp.model_format, fp.model_bytes
        );
        Self {
            cpu: cpu_key.clone(),
            ram: cpu_key.clone(),
            pcie: format!("{gpu_key}|{cpu_key}"),
            latency: gpu_key,
            ssd: ssd_key,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RamGroup {
    pub samples: Vec<f64>,
    pub best_gbs: f64,
    pub spread: f64,
    pub other_cpu_pct: f64,
    pub temporary: bool,
    pub threads: usize,
    pub buffer_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheData {
    pub schema: u32,
    pub fingerprint: Fingerprint,
    pub deps: Deps,
    pub cpu: Option<CpuMeasurement>,
    pub ram: Option<RamGroup>,
    pub pcie: Option<PcieMeasurement>,
    pub latency: Option<LatencyMeasurement>,
    pub ssd: Option<SsdMeasurement>,
    pub startup: Option<StartupValues>,
    pub updated_unix: u64,
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn default_cache_path() -> PathBuf {
    if let Some(p) = std::env::var_os("SWIK_PROBE_CACHE") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Some(dir) = crate::platform::cache_dir() {
        return dir.join("swik").join("pc_probe.json");
    }
    PathBuf::from("pc_probe.json")
}

pub fn load_cache(path: &Path) -> (Option<CacheData>, Option<String>) {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (None, None),
        Err(e) => return (None, Some(format!("read {}: {e}", path.display()))),
    };
    match serde_json::from_str::<CacheData>(&text) {
        Ok(data) if data.schema == SCHEMA_VERSION => (Some(data), None),
        Ok(data) => (
            None,
            Some(format!(
                "probe cache schema {} != {SCHEMA_VERSION}; re-measuring",
                data.schema
            )),
        ),
        Err(e) => (
            None,
            Some(format!("probe cache {} is invalid ({e}); re-measuring", path.display())),
        ),
    }
}

pub fn save_cache(path: &Path, data: &CacheData) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
    }
    let text = serde_json::to_string_pretty(data)
        .map_err(|e| format!("serialize probe cache: {e}"))?;
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    std::fs::write(&tmp, text).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    // Rust's Windows rename replaces an existing destination. A sharing
    // violation (another process holding the cache open) is reported as an
    // ordinary save error.
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(())
}

pub fn relative_diff_pct(current: f64, saved: f64) -> f64 {
    if saved > 0.0 {
        (current - saved).abs() / saved * 100.0
    } else {
        0.0
    }
}
