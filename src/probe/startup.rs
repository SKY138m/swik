//! Turning probe measurements (and explicit overrides) into the startup
//! values used by the engine.

use serde::{Deserialize, Serialize};

use super::gpu::PcieMeasurement;
use super::model::ModelInfo;
use super::rules::{
    CpuChoice, DEFAULT_DRAFT_TOKENS, GIB, PIN_RAM_PCIE_SHARE_PCT, ShareDecision, ShareMode,
    choose_prompt_bundle, choose_ram_experts, pcie_share_rule,
};
use super::system::CpuInfo;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Overrides {
    /// Value of `--pcie-share`, in percent.
    pub pcie_share_pct: Option<f64>,
    /// Value of `--ram-experts`, in GiB.
    pub ram_experts_gib: Option<f64>,
    /// Value of `--cpu-threads`.
    pub cpu_threads: Option<usize>,
    /// Value of `--cpu-kernel` (`avx2`, `avx512`, `scalar`).
    pub cpu_kernel: Option<String>,
}

impl Overrides {
    pub fn is_empty(&self) -> bool {
        self.pcie_share_pct.is_none()
            && self.ram_experts_gib.is_none()
            && self.cpu_threads.is_none()
            && self.cpu_kernel.is_none()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartupValues {
    pub pcie_share_pct: u32,
    pub pcie_share_mode: ShareMode,
    pub pcie_share_reason: String,
    /// "staging" or "pinned": the path the chosen share was measured on.
    pub pcie_path: String,
    pub pcie_share_staging_pct: Option<u32>,
    pub pcie_share_staging_reason: Option<String>,
    pub pcie_share_direct_pct: Option<u32>,
    pub pcie_share_direct_reason: Option<String>,
    pub pin_ram: bool,
    pub pin_reason: String,
    pub cpu_threads: usize,
    pub cpu_threads_reason: String,
    pub cpu_kernel: String,
    pub cpu_kernel_reason: String,
    pub r1_gbs: Option<f64>,
    pub r32_gbs: Option<f64>,
    pub ram_experts_bytes: u64,
    pub ram_experts_gib: f64,
    pub ram_experts_reason: String,
    pub prompt_bundle_tokens: usize,
    pub prompt_bundle_reason: String,
    pub draft_tokens: usize,
    pub draft_reason: String,
    pub overrides_used: Vec<String>,
}

fn staging_decision(r1: Option<f64>, pcie: Option<&PcieMeasurement>) -> Option<ShareDecision> {
    let r = r1?;
    let p = pcie?;
    let l = p.l_staging.as_ref()?.best_gbs;
    let s = p.s_staging.as_ref()?.best_gbs;
    if l > 0.0 && s > 0.0 && r > 0.0 {
        Some(pcie_share_rule(r, l, s))
    } else {
        None
    }
}

fn direct_decision(r1: Option<f64>, pcie: Option<&PcieMeasurement>) -> Option<ShareDecision> {
    let r = r1?;
    let p = pcie?;
    let l = p.l_direct.as_ref()?.best_gbs;
    let s = p.s_direct.as_ref()?.best_gbs;
    if l > 0.0 && s > 0.0 && r > 0.0 {
        Some(pcie_share_rule(r, l, s))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn compute_startup(
    cpu: Option<&CpuChoice>,
    default_kernel: &str,
    pcie: Option<&PcieMeasurement>,
    model: &ModelInfo,
    cpu_info: &CpuInfo,
    ram_total_bytes: u64,
    ram_available_bytes: u64,
    overrides: &Overrides,
    all_in_vram: bool,
) -> StartupValues {
    let r1 = cpu.map(|c| c.r1_gbs);
    let r32 = cpu.map(|c| c.r32_gbs);
    let staging = staging_decision(r1, pcie);
    let direct = direct_decision(r1, pcie);
    let mut overrides_used = Vec::new();

    // --- CPU kernel and thread count -------------------------------------
    let (cpu_kernel, cpu_kernel_reason) = match &overrides.cpu_kernel {
        Some(k) => {
            overrides_used.push(format!("--cpu-kernel {k}"));
            (k.clone(), format!("override --cpu-kernel {k}"))
        }
        None => match cpu {
            Some(c) => (c.kernel.clone(), format!("measured: {}", c.reason)),
            None => (
                default_kernel.to_string(),
                format!("no CPU measurement; default kernel {default_kernel}"),
            ),
        },
    };
    let (cpu_threads, cpu_threads_reason) = match overrides.cpu_threads {
        Some(n) => {
            overrides_used.push(format!("--cpu-threads {n}"));
            (n, format!("override --cpu-threads {n}"))
        }
        None => match cpu {
            Some(c) => (c.threads, format!("measured: {}", c.reason)),
            None => {
                let n = cpu_info.physical_cores.saturating_sub(1).max(1);
                (
                    n,
                    format!("no CPU measurement; physical cores - 1 = {n}"),
                )
            }
        },
    };

    // --- PCIe share, path, and provisional pinning ------------------------
    let no_experts = model.known && model.expert_total_bytes == 0;
    let pcie_share_pct;
    let pcie_share_mode;
    let pcie_share_reason;
    let mut pcie_path = "staging".to_string();
    let mut pin_ram = false;
    let pin_reason;

    if all_in_vram || no_experts {
        pcie_share_pct = 0;
        pcie_share_mode = ShareMode::CpuOnly;
        pcie_share_reason = if no_experts {
            "model has no MoE experts; no CPU/PCIe split".to_string()
        } else {
            "all experts fit in VRAM; no CPU/PCIe split is needed".to_string()
        };
        pin_reason = if no_experts {
            "model has no MoE experts".to_string()
        } else {
            "all experts fit in VRAM".to_string()
        };
    } else if let Some(override_pct) = overrides.pcie_share_pct {
        pcie_share_pct = override_pct.clamp(0.0, 100.0).round() as u32;
        pcie_share_mode = if pcie_share_pct == 0 {
            ShareMode::CpuOnly
        } else if pcie_share_pct == 100 {
            ShareMode::PcieOnly
        } else {
            ShareMode::Split
        };
        pcie_share_reason = format!("override --pcie-share {pcie_share_pct}%");
        overrides_used.push(format!("--pcie-share {pcie_share_pct}%"));
        pin_ram = pcie_share_pct >= PIN_RAM_PCIE_SHARE_PCT;
        pcie_path = if pin_ram && direct.is_some() {
            "pinned".to_string()
        } else {
            "staging".to_string()
        };
        pin_reason = if pin_ram {
            format!(
                "provisional: override share {pcie_share_pct}% >= {PIN_RAM_PCIE_SHARE_PCT}%"
            )
        } else {
            format!(
                "provisional: override share {pcie_share_pct}% < {PIN_RAM_PCIE_SHARE_PCT}%"
            )
        };
    } else {
        // The pin decision picks the path, and the path supplies the share.
        // Start from the pinned-RAM decision: if it reaches the threshold,
        // pin the RAM and use that share. Otherwise use the staging path.
        // The startup probe also compares prompt-read speed before finalizing pinning.
        let stage_pct = staging.as_ref().map(|d| d.pcie_share_pct);
        let direct_pct = direct.as_ref().map(|d| d.pcie_share_pct);
        let mut selected = None;
        let mut selected_path = "staging";
        if let (Some(dp), Some(d)) = (direct_pct, direct.as_ref()) {
            if dp >= PIN_RAM_PCIE_SHARE_PCT {
                pin_ram = true;
                selected = Some(d.clone());
                selected_path = "pinned";
            }
        }
        if selected.is_none() {
            pin_ram = false;
            selected = staging.clone().or_else(|| direct.clone());
            selected_path = "staging";
        }
        pcie_path = selected_path.to_string();
        match selected {
            Some(d) => {
                pcie_share_pct = d.pcie_share_pct;
                pcie_share_mode = d.mode;
                pcie_share_reason = format!("{}: {}", selected_path, d.reason);
            }
            None => {
                pcie_share_pct = 0;
                pcie_share_mode = ShareMode::CpuOnly;
                pcie_share_reason =
                    "no L/S measurement (skipped or failed); CPU only".to_string();
            }
        }
        pin_reason = match (direct_pct, stage_pct) {
            (Some(_), _) if pin_ram => {
                let dp = direct_pct.unwrap_or(0);
                format!(
                    "provisional: pinned-RAM decode share {dp}% >= {PIN_RAM_PCIE_SHARE_PCT}%"
                )
            }
            (Some(dp), Some(sp)) => format!(
                "provisional: pinned-RAM decode share {dp}% < {PIN_RAM_PCIE_SHARE_PCT}% (staging {sp}%)"
            ),
            (Some(dp), None) => format!(
                "provisional: pinned-RAM decode share {dp}% < {PIN_RAM_PCIE_SHARE_PCT}% (staging path not measured)"
            ),
            (None, Some(sp)) => format!(
                "provisional: pinned-RAM path not measured (staging {sp}%)"
            ),
            (None, None) => "provisional: no L/S measurement".to_string(),
        };
    }

    // --- RAM experts ------------------------------------------------------
    let (ram_experts_bytes, ram_experts_reason) = match overrides.ram_experts_gib {
        Some(gib) => {
            let bytes = (gib.max(0.0) * GIB as f64) as u64;
            overrides_used.push(format!("--ram-experts {gib} GiB"));
            (
                bytes,
                format!("override --ram-experts {gib} GiB -> {:.2} GiB", bytes as f64 / GIB as f64),
            )
        }
        None => {
            let c = choose_ram_experts(
                ram_total_bytes,
                ram_available_bytes,
                model.expert_total_bytes,
            );
            let suffix = if model.used_nano_default && model.path.is_none() {
                " (Nano default expert total; no model file given)"
            } else if !model.known {
                " (model unreadable; Nano default expert total)"
            } else {
                ""
            };
            (c.bytes, format!("{}{suffix}", c.reason))
        }
    };

    // --- Prompt bundle and draft length -----------------------------------
    let path_l = pcie.and_then(|p| {
        if pcie_path == "pinned" {
            p.l_direct
                .as_ref()
                .or(p.l_staging.as_ref())
                .map(|x| x.best_gbs)
        } else {
            p.l_staging
                .as_ref()
                .or(p.l_direct.as_ref())
                .map(|x| x.best_gbs)
        }
    });
    let (prompt_bundle_tokens, prompt_bundle_reason) = choose_prompt_bundle(path_l);
    let draft_tokens = DEFAULT_DRAFT_TOKENS;
    let draft_reason = "default (tune 1-3 from acceptance rate)".to_string();

    StartupValues {
        pcie_share_pct,
        pcie_share_mode,
        pcie_share_reason,
        pcie_path,
        pcie_share_staging_pct: staging.as_ref().map(|d| d.pcie_share_pct),
        pcie_share_staging_reason: staging.as_ref().map(|d| d.reason.clone()),
        pcie_share_direct_pct: direct.as_ref().map(|d| d.pcie_share_pct),
        pcie_share_direct_reason: direct.as_ref().map(|d| d.reason.clone()),
        pin_ram,
        pin_reason,
        cpu_threads,
        cpu_threads_reason,
        cpu_kernel,
        cpu_kernel_reason,
        r1_gbs: r1,
        r32_gbs: r32,
        ram_experts_bytes,
        ram_experts_gib: ram_experts_bytes as f64 / GIB as f64,
        ram_experts_reason,
        prompt_bundle_tokens,
        prompt_bundle_reason,
        draft_tokens,
        draft_reason,
        overrides_used,
    }
}
