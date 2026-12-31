//! Model fingerprint information for the probe.
//!
//! The probe only needs enough to fill the PC fingerprint and decide whether
//! the SSD probe can be skipped; the full expert map is built by the budget
//! reader.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::gguf::GgufFile;

use super::rules::{NANO_EXPERT_COUNT, NANO_EXPERT_USED_PER_TOKEN};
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
    /// False when no path was given or the file could not be parsed.  In that
    /// case the expert total is unknown and is reported as zero.
    pub known: bool,
    /// Kept for probe-cache compatibility.  Model geometry is always read
    /// from the GGUF when available; no fixed expert total is substituted.
    pub used_nano_default: bool,
}

impl ModelInfo {
    pub fn none() -> Self {
        Self {
            path: None,
            architecture: "none".to_string(),
            expert_tensors: 0,
            expert_total_bytes: 0,
            expert_format: format!(
                "none (Nano defaults: experts={NANO_EXPERT_COUNT}, used={NANO_EXPERT_USED_PER_TOKEN})"
            ),
            file_bytes: 0,
            drive: "none".to_string(),
            mount: "none".to_string(),
            fs: "none".to_string(),
            known: false,
            used_nano_default: false,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_model_does_not_assume_iq2s_expert_bytes() {
        let (missing, warning) = parse_model(None);
        assert!(!missing.known);
        assert_eq!(missing.expert_total_bytes, 0);
        assert!(warning.is_none());

        let missing_path = std::env::temp_dir().join(format!(
            "swik-missing-nano-{}.gguf",
            std::process::id()
        ));
        let (unreadable, warning) = parse_model(Some(&missing_path));
        assert!(!unreadable.known);
        assert_eq!(unreadable.expert_total_bytes, 0);
        assert!(warning.is_some());
    }
}
