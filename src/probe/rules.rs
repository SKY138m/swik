//! Pure startup-value rules for the PC probe.
//!
//! Everything in this module is a function of measured numbers (or explicit
//! overrides), so the rules can be checked without a GPU or a model file.

use serde::{Deserialize, Serialize};

pub const GIB: u64 = 1 << 30;
pub const MIB: u64 = 1 << 20;

/// Average Mistral 5 Nano expert size used by the probe (2.09 MB, rounded up
/// to a 4 KiB multiple so the same chunk works for direct I/O and PCIe copies).
pub const EXPERT_AVG_BYTES: u64 = 2_093_056;
/// Sum of all 14,336 expert tensors in the 34.05 GB IQ2_S file.
pub const NANO_EXPERT_TOTAL_BYTES: u64 = 29_909_581_824;
pub const NANO_EXPERT_COUNT: u64 = 14_336;
pub const NANO_EXPERT_USED_PER_TOKEN: u64 = 10;

/// Which side of the CPU/PCIe decision the startup rule picked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShareMode {
    CpuOnly,
    PcieOnly,
    Split,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShareDecision {
    pub mode: ShareMode,
    /// 0 for CPU only, 100 for PCIe only, otherwise the rounded percentage.
    pub pcie_share_pct: u32,
    pub reason: String,
}

/// Decide how much of the RAM-resident expert work goes over PCIe.
///
/// `r` = CPU expert compute GB/s, `l` = PCIe send GB/s, `s` = combined GB/s
/// measured while both run at once. The thresholds (1.1x, 95%, k=2) are the
/// starting points from the Nano design and may be tuned later.
pub fn pcie_share_rule(r: f64, l: f64, s: f64) -> ShareDecision {
    if !(r.is_finite() && l.is_finite() && s.is_finite()) || r <= 0.0 && l <= 0.0 {
        return ShareDecision {
            mode: ShareMode::CpuOnly,
            pcie_share_pct: 0,
            reason: "CPU/PCIe speeds missing or invalid; CPU only".to_string(),
        };
    }
    let (r, l, s) = (r.max(0.0), l.max(0.0), s.max(0.0));
    let fast = r.max(l);
    let slow = r.min(l);
    let combine_limit = 1.1 * fast;
    if s < combine_limit {
        let within_5pct = fast > 0.0 && (fast - slow) <= 0.05 * fast;
        if within_5pct || r >= l {
            return ShareDecision {
                mode: ShareMode::CpuOnly,
                pcie_share_pct: 0,
                reason: format!(
                    "S {s:.1} < 1.1 x max(R {r:.1}, L {l:.1}) = {combine_limit:.1}; CPU is faster or within 5%"
                ),
            };
        }
        return ShareDecision {
            mode: ShareMode::PcieOnly,
            pcie_share_pct: 100,
            reason: format!(
                "S {s:.1} < 1.1 x max(R {r:.1}, L {l:.1}) = {combine_limit:.1}; PCIe is faster"
            ),
        };
    }
    let sum = r + l;
    let k = if s >= 0.95 * sum { 1 } else { 2 };
    let raw = l / (l + k as f64 * r);
    let pct = ((raw * 100.0 / 5.0).round() * 5.0).clamp(0.0, 100.0) as u32;
    let k_reason = if k == 1 {
        format!("S {s:.1} >= 0.95 x (R+L) {sum:.1} -> k=1")
    } else {
        format!("S {s:.1} < 0.95 x (R+L) {sum:.1} -> k=2")
    };
    ShareDecision {
        mode: ShareMode::Split,
        pcie_share_pct: pct,
        reason: format!(
            "{k_reason}; L/(L+{k}*R) = {l:.1}/({l:.1}+{k}*{r:.1}) = {:.1}% -> {pct}% (5% steps)",
            raw * 100.0
        ),
    }
}

/// One measured CPU-kernel/thread-count combination.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuConfig {
    pub kernel: String,
    pub threads: usize,
    pub r1_gbs: f64,
    pub r32_gbs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuChoice {
    pub kernel: String,
    pub threads: usize,
    pub r1_gbs: f64,
    pub r32_gbs: f64,
    pub reason: String,
}

fn kernel_rank(name: &str) -> u8 {
    match name {
        "avx2" => 0,
        "avx512" => 1,
        _ => 2,
    }
}

/// Pick the fastest CPU configuration for one-token decode. Any configuration
/// within 3% of the fastest is accepted; among those the one with fewer
/// threads wins, so other programs keep some cores. Kernel ties prefer AVX2.
pub fn choose_cpu_config(configs: &[CpuConfig]) -> Option<CpuChoice> {
    let best = configs
        .iter()
        .filter(|c| c.r1_gbs.is_finite())
        .max_by(|a, b| a.r1_gbs.total_cmp(&b.r1_gbs))?;
    if best.r1_gbs <= 0.0 {
        return None;
    }
    let cutoff = best.r1_gbs * 0.97;
    let mut candidates: Vec<&CpuConfig> = configs
        .iter()
        .filter(|c| c.r1_gbs.is_finite() && c.r1_gbs >= cutoff)
        .collect();
    candidates.sort_by(|a, b| {
        a.threads
            .cmp(&b.threads)
            .then(kernel_rank(&a.kernel).cmp(&kernel_rank(&b.kernel)))
            .then(b.r1_gbs.total_cmp(&a.r1_gbs))
    });
    let chosen = candidates[0];
    let reason = if chosen.r1_gbs >= best.r1_gbs {
        format!(
            "fastest: {} threads, {} at {:.1} GB/s",
            chosen.threads, chosen.kernel, chosen.r1_gbs
        )
    } else {
        format!(
            "{} threads, {} at {:.1} GB/s is within 3% of best {:.1} GB/s -> fewer threads ({})",
            chosen.threads,
            chosen.kernel,
            chosen.r1_gbs,
            best.r1_gbs,
            best.kernel
        )
    };
    Some(CpuChoice {
        kernel: chosen.kernel.clone(),
        threads: chosen.threads,
        r1_gbs: chosen.r1_gbs,
        r32_gbs: chosen.r32_gbs,
        reason,
    })
}

/// RAM-expert budget: half of total RAM, capped by (available RAM - 4 GiB)
/// and by the model's expert bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RamExpertsChoice {
    pub bytes: u64,
    pub gib: f64,
    pub reason: String,
}

pub fn choose_ram_experts(
    total_ram_bytes: u64,
    available_ram_bytes: u64,
    expert_total_bytes: u64,
) -> RamExpertsChoice {
    if expert_total_bytes == 0 {
        return RamExpertsChoice {
            bytes: 0,
            gib: 0.0,
            reason: "model has no MoE experts".to_string(),
        };
    }
    let half = total_ram_bytes / 2;
    let free_minus_4g = available_ram_bytes.saturating_sub(4 * GIB);
    let bytes = half.min(free_minus_4g).min(expert_total_bytes);
    let who = if bytes == expert_total_bytes && expert_total_bytes <= half {
        "all experts"
    } else if bytes == free_minus_4g && free_minus_4g < half {
        "available RAM - 4 GiB"
    } else {
        "half of total RAM"
    };
    RamExpertsChoice {
        bytes,
        gib: bytes as f64 / GIB as f64,
        reason: format!(
            "min(half RAM {:.1} GiB, available-4GiB {:.1} GiB, experts {:.1} GiB) = {:.1} GiB ({who})",
            half as f64 / GIB as f64,
            free_minus_4g as f64 / GIB as f64,
            expert_total_bytes as f64 / GIB as f64,
            bytes as f64 / GIB as f64
        ),
    }
}

/// Starting PCIe-share thresholds for the RAM pinning hint. The startup probe replaces
/// the final pin decision with a comparison of prompt-read speed as well, so
/// this is deliberately marked provisional in the report.
pub const PIN_RAM_PCIE_SHARE_PCT: u32 = 30;

/// Prompt bundle size from PCIe speed (provisional; GPU time should confirm it
/// the GPU compute time).
pub fn choose_prompt_bundle(l_gbs: Option<f64>) -> (usize, String) {
    match l_gbs {
        Some(l) if l.is_finite() && l > 0.0 => {
            let tokens = if l < 20.0 {
                8192
            } else if l < 40.0 {
                4096
            } else {
                2048
            };
            (
                tokens,
                format!("PCIe L {l:.1} GB/s -> {tokens}-token bundle (provisional; GPU time should confirm it)"),
            )
        }
        _ => (
            8192,
            "PCIe L not measured -> default 8192-token bundle (provisional)".to_string(),
        ),
    }
}

pub const DEFAULT_DRAFT_TOKENS: usize = 2;

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }

    #[test]
    fn design_numeric_cases() {
        let d = pcie_share_rule(32.0, 13.0, 36.0);
        assert_eq!(d.mode, ShareMode::Split);
        assert_eq!(d.pcie_share_pct, 15, "{}", d.reason);

        let d = pcie_share_rule(30.0, 55.0, 54.0);
        assert_eq!(d.mode, ShareMode::PcieOnly);
        assert_eq!(d.pcie_share_pct, 100, "{}", d.reason);

        let d = pcie_share_rule(57.0, 28.0, 52.0);
        assert_eq!(d.mode, ShareMode::CpuOnly);
        assert_eq!(d.pcie_share_pct, 0, "{}", d.reason);
    }

    #[test]
    fn tie_within_5_percent_prefers_cpu() {
        let d = pcie_share_rule(40.0, 39.0, 40.0);
        assert_eq!(d.mode, ShareMode::CpuOnly);
        assert_eq!(d.pcie_share_pct, 0);
        // 5% of 40 is 2, so a difference of 2 is inside the tie window.
        let d = pcie_share_rule(40.0, 38.0, 40.0);
        assert_eq!(d.mode, ShareMode::CpuOnly);
        // A difference of 2.4 is outside the window and PCIe is faster.
        let d = pcie_share_rule(37.6, 40.0, 40.0);
        assert_eq!(d.mode, ShareMode::PcieOnly);
    }

    #[test]
    fn k_one_when_combined_is_efficient() {
        // S = 85 >= 0.95 * 85 -> k=1; 55/(55+30)=64.7% -> 65%.
        let d = pcie_share_rule(30.0, 55.0, 85.0);
        assert_eq!(d.mode, ShareMode::Split);
        assert_eq!(d.pcie_share_pct, 65, "{}", d.reason);
    }

    #[test]
    fn share_rounds_to_five_percent_steps() {
        // S < 0.95*(R+L), so k=2: L/(L+2R) = 10/(10+60)=14.3% -> 15%.
        let d = pcie_share_rule(30.0, 10.0, 36.0);
        assert_eq!(d.pcie_share_pct, 15, "{}", d.reason);
        // 13/(13+64)=16.9% -> 15% (nearest step).
        let d = pcie_share_rule(32.0, 13.0, 36.0);
        assert_eq!(d.pcie_share_pct, 15);
        // 1/(1+200)=0.5% -> 0%, but this branch is a split rule; clamp is safe.
        let d = pcie_share_rule(100.0, 1.0, 90.0);
        assert_eq!(d.pcie_share_pct, 0);
    }

    #[test]
    fn cpu_choice_prefers_fewer_threads_within_3_percent() {
        let configs = vec![
            CpuConfig { kernel: "avx2".into(), threads: 11, r1_gbs: 32.0, r32_gbs: 28.0 },
            CpuConfig { kernel: "avx2".into(), threads: 10, r1_gbs: 31.5, r32_gbs: 28.0 },
            CpuConfig { kernel: "avx2".into(), threads: 9, r1_gbs: 28.0, r32_gbs: 26.0 },
        ];
        let c = choose_cpu_config(&configs).unwrap();
        assert_eq!(c.threads, 10);
        assert_eq!(c.kernel, "avx2");
        // 31.5 is 1.56% below 32, so it is inside 3%.
        assert!(c.reason.contains("within 3%"), "{}", c.reason);
    }

    #[test]
    fn cpu_choice_picks_significantly_fastest() {
        let configs = vec![
            CpuConfig { kernel: "avx2".into(), threads: 11, r1_gbs: 30.0, r32_gbs: 28.0 },
            CpuConfig { kernel: "avx2".into(), threads: 10, r1_gbs: 30.8, r32_gbs: 28.0 },
            CpuConfig { kernel: "avx2".into(), threads: 9, r1_gbs: 28.0, r32_gbs: 26.0 },
        ];
        let c = choose_cpu_config(&configs).unwrap();
        assert_eq!(c.threads, 10);
        assert_eq!(c.r1_gbs, 30.8);
        assert!(c.reason.starts_with("fastest"), "{}", c.reason);
    }

    #[test]
    fn ram_experts_uses_smallest_cap() {
        let total = 30 * GIB;
        let available = 24 * GIB;
        let experts = 28 * GIB;
        let c = choose_ram_experts(total, available, experts);
        assert_eq!(c.bytes, 15 * GIB);
        approx(c.gib, 15.0);
        let c = choose_ram_experts(total, 12 * GIB, experts);
        assert_eq!(c.bytes, 8 * GIB);
        let c = choose_ram_experts(total, available, 4 * GIB);
        assert_eq!(c.bytes, 4 * GIB);
        let c = choose_ram_experts(total, available, 0);
        assert_eq!(c.bytes, 0);
    }

    #[test]
    fn prompt_bundle_thresholds() {
        assert_eq!(choose_prompt_bundle(Some(13.0)).0, 8192);
        assert_eq!(choose_prompt_bundle(Some(28.0)).0, 4096);
        assert_eq!(choose_prompt_bundle(Some(55.0)).0, 2048);
        assert_eq!(choose_prompt_bundle(None).0, 8192);
    }

}
