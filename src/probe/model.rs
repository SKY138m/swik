//! Model fingerprint information for the probe.
//!
//! The probe only needs enough to fill the PC fingerprint and decide whether
//! the SSD probe can be skipped; the full expert map is built by the budget
//! reader.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::gguf::GgufFile;

use super::rules::{NANO_EXPERT_COUNT, NANO_EXPERT_TOTAL_BYTES, NANO_EXPERT_USED_PER_TOKEN};
use super::system::drive_for_path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub path: Option<String>,
    pub architecture: String,
    pub expert_tensors: usize,
    pub expert_total_bytes: u64,
    pub expert_format: String,
    pub file_bytes: u64,
    pub drive: String,
    pub mount: String,
    pub fs: String,
    /// False when no path was given or the file could not be parsed; in that
    /// case `expert_total_bytes` is the Nano default with `used_nano_default`.
    pub known: bool,
    pub used_nano_default: bool,
}

impl ModelInfo {
    pub fn none() -> Self {
        Self {
            path: None,
            architecture: "none".to_string(),
            expert_tensors: 0,
            expert_total_bytes: NANO_EXPERT_TOTAL_BYTES,
            expert_format: format!(
                "none (Nano default: experts={NANO_EXPERT_COUNT}, used={NANO_EXPERT_USED_PER_TOKEN}, bytes={NANO_EXPERT_TOTAL_BYTES})"
            ),
            file_bytes: 0,
            drive: "none".to_string(),
            mount: "none".to_string(),
            fs: "none".to_string(),
            known: false,
            used_nano_default: true,
        }
    }
}

/// Parse the model file far enough for the fingerprint. Returns the info and
/// an optional warning (e.g. the file could not be opened as GGUF).
pub fn parse_model(path: Option<&Path>) -> (ModelInfo, Option<String>) {
    let Some(path) = path else {
        return (ModelInfo::none(), None);
    };
    let (drive, mount, fs) = drive_for_path(path);
    let file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let mut info = ModelInfo {
        path: Some(path.display().to_string()),
        architecture: "unknown".to_string(),
        expert_tensors: 0,
        expert_total_bytes: 0,
        expert_format: "unknown".to_string(),
        file_bytes,
        drive,
        mount,
        fs,
        known: false,
        used_nano_default: false,
    };
    let gguf = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            info.used_nano_default = true;
            info.expert_total_bytes = NANO_EXPERT_TOTAL_BYTES;
            info.architecture = "unreadable".to_string();
            info.expert_format = "unreadable".to_string();
            return (info, Some(format!("model fingerprint: {e}")));
        }
    };
    info.architecture = gguf
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let mut total = 0u64;
    let mut count = 0usize;
    let mut kinds: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for name in &gguf.tensor_order {
        let is_expert = name.contains("_exps") || name.contains("expert");
        if !is_expert {
            continue;
        }
        if let Some(t) = gguf.tensors.get(name) {
            count += 1;
            total += t.byte_size() as u64;
            *kinds.entry(format!("{:?}", t.dtype)).or_insert(0) += 1;
        }
    }
    let kind_str = kinds
        .iter()
        .map(|(k, n)| format!("{k}:{n}"))
        .collect::<Vec<_>>()
        .join(",");
    info.expert_tensors = count;
    info.expert_total_bytes = total;
    info.known = true;
    info.expert_format = format!(
        "arch={};tensors={count};kinds={};bytes={total}",
        info.architecture, kind_str
    );
    if count == 0 {
        // A dense model (e.g. Glimmer) has no experts, so the RSS probe is
        // skipped and the budget is zero.
        info.expert_format.push_str(";experts=none");
    } else {
        let meta_count = gguf.get_usize("nemochonk.expert_count").ok();
        let meta_used = gguf.get_usize("nemochonk.expert_used_count").ok();
        if let (Some(c), Some(u)) = (meta_count, meta_used) {
            info.expert_format.push_str(&format!(";meta={c}x{u}"));
        }
    }
    (info, None)
}
