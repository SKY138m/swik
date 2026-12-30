//! Pure VRAM/RAM/SSD placement budget for a NemoChonk model.
//!
//! The calculation is byte based and independent of a GPU so it can be tested
//! on any machine.  MiB rows are rounded for display and the checks use bytes.

use serde::Serialize;

use super::config::KvFormat;
use super::layout::NanoLayout;

pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

/// Design reserves.  The default reserve is the sum of the desktop and driver
/// rows from the layout design.
pub const DESKTOP_RESERVE_MIB: u64 = 500;
pub const DRIVER_RESERVE_MIB: u64 = 400;
pub const DEFAULT_VRAM_RESERVE_MIB: u64 = DESKTOP_RESERVE_MIB + DRIVER_RESERVE_MIB;
pub const GDP_BUDGET_MIB: u64 = 50;
pub const MTP_BUDGET_MIB: u64 = 520;
pub const MTP_EXPERTS_RESIDENT: usize = 128;
pub const WORKSPACE_BUDGET_MIB: u64 = 300;
pub const RAM_GUARD_BYTES: u64 = 4 * GIB;
pub const DEFAULT_CONTEXT_TOKENS: usize = 32_768;

#[derive(Debug, Clone)]
pub struct BudgetRequest {
    pub vram_total_bytes: u64,
    pub vram_reserve_mib: u64,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub ram_experts_override_bytes: Option<u64>,
    pub context_tokens: usize,
    pub kv_format: KvFormat,
}

#[derive(Debug, Clone)]
pub struct BudgetModel {
    pub file_bytes: u64,
    pub embedding_bytes: u64,
    /// All non-expert, non-embedding file bytes, including header/padding.
    pub other_weights_file_bytes: u64,
    pub expert_total_bytes: u64,
    pub expert_count: usize,
    pub kv_bytes_per_token_f16: u64,
    pub kv_bytes_per_token_fp8: u64,
    pub max_context_tokens: usize,
    pub gdp_state_bytes: u64,
    /// VRAM reserve for the recurrent state and its scratch space.
    pub gdp_budget_mib: u64,
    /// VRAM reserve for MTP draft weights (0 for models without MTP).
    pub mtp_budget_mib: u64,
    pub mtp_experts_resident: usize,
    pub workspace_budget_mib: u64,
    /// When true, the model's host weights are subtracted from the RAM cap
    /// before the 4 GiB guard is applied.
    pub host_weights_in_ram_cap: bool,
}

impl BudgetModel {
    pub fn from_layout(layout: &NanoLayout) -> Self {
        let cfg = &layout.config;
        Self {
            file_bytes: layout.file_bytes,
            embedding_bytes: layout.embedding_bytes,
            other_weights_file_bytes: layout.other_weights_file_bytes(),
            expert_total_bytes: layout.expert_total_bytes,
            expert_count: layout.expert_count(),
            kv_bytes_per_token_f16: cfg.kv_bytes_per_token(KvFormat::F16),
            kv_bytes_per_token_fp8: cfg.kv_bytes_per_token(KvFormat::Fp8),
            max_context_tokens: cfg.context_length,
            gdp_state_bytes: cfg.gdp_state_bytes(),
            gdp_budget_mib: GDP_BUDGET_MIB,
            mtp_budget_mib: MTP_BUDGET_MIB,
            mtp_experts_resident: MTP_EXPERTS_RESIDENT,
            workspace_budget_mib: WORKSPACE_BUDGET_MIB,
            host_weights_in_ram_cap: false,
        }
    }

    fn kv_per_token(&self, format: KvFormat) -> u64 {
        match format {
            KvFormat::F16 => self.kv_bytes_per_token_f16,
            KvFormat::Fp8 => self.kv_bytes_per_token_fp8,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelBudgetSummary {
    pub file_bytes: u64,
    pub embedding_bytes: u64,
    pub other_weights_file_bytes: u64,
    pub expert_total_bytes: u64,
    pub expert_count: usize,
    pub kv_bytes_per_token_f16: u64,
    pub kv_bytes_per_token_fp8: u64,
    pub max_context_tokens: usize,
    pub gdp_state_bytes: u64,
    pub gdp_budget_mib: u64,
    pub mtp_budget_mib: u64,
    pub mtp_experts_resident: usize,
    pub workspace_budget_mib: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BudgetInputs {
    pub vram_total_mib: u64,
    pub vram_total_gib: f64,
    pub vram_reserve_mib: u64,
    pub ram_total_gib: f64,
    pub ram_available_gib: f64,
    pub ram_experts_override_gib: Option<f64>,
    pub context_tokens: usize,
    pub kv_format: KvFormat,
    pub kv_bytes_per_token: u64,
    pub kv_total_bytes: u64,
    pub kv_total_mib: u64,
    pub ram_guard_gib: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VramBudget {
    pub card_mib: u64,
    pub reserve_mib: u64,
    pub reserve_breakdown_mib: Option<[u64; 2]>,
    pub other_weights_mib: u64,
    pub gdp_mib: u64,
    pub mtp_mib: u64,
    pub workspace_mib: u64,
    pub kv_mib: u64,
    /// Space left for main-model experts before clamping to the expert total.
    pub expert_capacity_mib: u64,
    /// Space actually occupied by main-model experts in this budget.
    pub expert_used_mib: u64,
    pub unused_mib: u64,
    /// Fixed costs plus KV exceed the card when this is non-zero.
    pub shortage_mib: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RamBudget {
    pub total_gib: f64,
    pub available_gib: f64,
    pub guard_gib: f64,
    pub safe_cap_gib: f64,
    pub cap_gib: f64,
    pub cap_bytes: u64,
    pub cap_reason: String,
    pub cap_is_override: bool,
    pub cap_exceeds_safe: bool,
    pub cap_exceeds_expert_total: bool,
    pub embedding_gib: f64,
    pub expert_gib: f64,
    pub used_bytes: u64,
    pub used_gib: f64,
    pub available_after_gib: f64,
    pub within_available: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExpertPlacement {
    pub expert_total_gib: f64,
    pub average_expert_bytes: u64,
    pub vram_gib: f64,
    pub vram_slots: usize,
    pub ram_gib: f64,
    pub ram_slots: usize,
    pub ssd_gib: f64,
    pub ssd_slots: usize,
    pub slots_total: usize,
    pub slots_are_approximate: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BudgetChecks {
    pub file_sum_ok: bool,
    pub expert_map_nonempty: bool,
    pub expert_coverage_ok: bool,
    pub vram_rows_ok: bool,
    pub vram_fits_without_shortage: bool,
    pub placement_sum_ok: bool,
    pub ram_within_available: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BudgetPlan {
    pub model: ModelBudgetSummary,
    pub inputs: BudgetInputs,
    pub vram: VramBudget,
    pub ram: RamBudget,
    pub placement: ExpertPlacement,
    pub advice: Vec<String>,
    pub checks: BudgetChecks,
}

impl BudgetPlan {
    pub fn new(model: BudgetModel, req: &BudgetRequest) -> Result<Self, String> {
        if req.vram_total_bytes == 0 {
            return Err("VRAM total must be > 0 (pass --vram-gib when running without a GPU)".into());
        }
        if req.context_tokens == 0 {
            return Err("context length must be > 0".into());
        }
        if req.context_tokens > model.max_context_tokens {
            return Err(format!(
                "context length {} exceeds the model maximum {}",
                req.context_tokens, model.max_context_tokens
            ));
        }
        if model.expert_total_bytes == 0 || model.expert_count == 0 {
            return Err("model has no expert tensors".into());
        }

        let vram_total_mib = bytes_to_mib_round(req.vram_total_bytes);
        let card_mib = vram_total_mib;
        let reserve_mib = req.vram_reserve_mib;
        let kv_bytes_per_token = model.kv_per_token(req.kv_format);
        let kv_total_bytes = kv_bytes_per_token
            .checked_mul(req.context_tokens as u64)
            .ok_or_else(|| "KV byte size overflow".to_string())?;
        let kv_mib = bytes_to_mib_ceil(kv_total_bytes);
        let other_weights_mib = bytes_to_mib_round(model.other_weights_file_bytes);
        let gdp_mib = model.gdp_budget_mib;
        let mtp_mib = model.mtp_budget_mib;
        let workspace_mib = model.workspace_budget_mib;
        let fixed_mib = reserve_mib
            .checked_add(other_weights_mib)
            .and_then(|v| v.checked_add(gdp_mib))
            .and_then(|v| v.checked_add(mtp_mib))
            .and_then(|v| v.checked_add(workspace_mib))
            .ok_or_else(|| "fixed VRAM budget overflow".to_string())?;
        let need_mib = fixed_mib
            .checked_add(kv_mib)
            .ok_or_else(|| "VRAM requirement overflow".to_string())?;
        let shortage_mib = need_mib.saturating_sub(card_mib);
        let expert_capacity_mib = card_mib.saturating_sub(need_mib);
        let expert_capacity_bytes = expert_capacity_mib
            .checked_mul(MIB)
            .ok_or_else(|| "expert VRAM capacity overflow".to_string())?;
        let vram_expert_bytes = expert_capacity_bytes.min(model.expert_total_bytes);
        let expert_used_mib = if vram_expert_bytes == 0 {
            0
        } else {
            bytes_to_mib_ceil(vram_expert_bytes)
        };
        let unused_mib = card_mib.saturating_sub(need_mib.saturating_add(expert_used_mib));

        let safe_cap_bytes = if model.host_weights_in_ram_cap {
            req.ram_available_bytes
                .saturating_sub(RAM_GUARD_BYTES)
                .saturating_sub(model.embedding_bytes)
        } else {
            req.ram_available_bytes.saturating_sub(RAM_GUARD_BYTES)
        };
        let safe_cap_label = if model.host_weights_in_ram_cap {
            "available-4GiB-host weights"
        } else {
            "available-4GiB"
        };
        let half_ram = req.ram_total_bytes / 2;
        let (ram_cap_bytes, cap_reason, cap_is_override, cap_exceeds_expert_total) =
            if let Some(requested) = req.ram_experts_override_bytes {
                let capped = requested.min(model.expert_total_bytes);
                (
                    capped,
                    format!(
                        "override --ram-experts {:.2} GiB{}",
                        requested as f64 / GIB as f64,
                        if requested > model.expert_total_bytes {
                            format!(
                                " (capped at expert total {:.2} GiB)",
                                model.expert_total_bytes as f64 / GIB as f64
                            )
                        } else {
                            String::new()
                        }
                    ),
                    true,
                    requested > model.expert_total_bytes,
                )
            } else {
                let cap = half_ram.min(safe_cap_bytes).min(model.expert_total_bytes);
                let who = if cap == model.expert_total_bytes
                    && model.expert_total_bytes <= half_ram
                    && model.expert_total_bytes <= safe_cap_bytes
                {
                    "all experts"
                } else if cap == safe_cap_bytes && safe_cap_bytes < half_ram {
                    if model.host_weights_in_ram_cap {
                        "available RAM - 4 GiB - host weights"
                    } else {
                        "available RAM - 4 GiB"
                    }
                } else {
                    "half of total RAM"
                };
                (
                    cap,
                    format!(
                        "min(half RAM {:.2} GiB, {safe_cap_label} {:.2} GiB, experts {:.2} GiB) = {:.2} GiB ({who})",
                        half_ram as f64 / GIB as f64,
                        safe_cap_bytes as f64 / GIB as f64,
                        model.expert_total_bytes as f64 / GIB as f64,
                        cap as f64 / GIB as f64
                    ),
                    false,
                    false,
                )
            };
        let cap_exceeds_safe = ram_cap_bytes > safe_cap_bytes;

        let remaining_after_vram = model
            .expert_total_bytes
            .saturating_sub(vram_expert_bytes);
        let ram_expert_bytes = ram_cap_bytes.min(remaining_after_vram);
        let ssd_expert_bytes = remaining_after_vram - ram_expert_bytes;
        let ram_used_bytes = model
            .embedding_bytes
            .checked_add(ram_expert_bytes)
            .ok_or_else(|| "RAM byte use overflow".to_string())?;
        let ram_available_after = req.ram_available_bytes.saturating_sub(ram_used_bytes);
        let ram_within_available = ram_used_bytes <= req.ram_available_bytes;

        let slots = allocate_slots(
            [vram_expert_bytes, ram_expert_bytes, ssd_expert_bytes],
            model.expert_total_bytes,
            model.expert_count,
        );
        let placement = ExpertPlacement {
            expert_total_gib: model.expert_total_bytes as f64 / GIB as f64,
            average_expert_bytes: model.expert_total_bytes / model.expert_count as u64,
            vram_gib: vram_expert_bytes as f64 / GIB as f64,
            vram_slots: slots[0],
            ram_gib: ram_expert_bytes as f64 / GIB as f64,
            ram_slots: slots[1],
            ssd_gib: ssd_expert_bytes as f64 / GIB as f64,
            ssd_slots: slots[2],
            slots_total: slots.iter().sum(),
            slots_are_approximate: true,
        };

        let model_summary = ModelBudgetSummary {
            file_bytes: model.file_bytes,
            embedding_bytes: model.embedding_bytes,
            other_weights_file_bytes: model.other_weights_file_bytes,
            expert_total_bytes: model.expert_total_bytes,
            expert_count: model.expert_count,
            kv_bytes_per_token_f16: model.kv_bytes_per_token_f16,
            kv_bytes_per_token_fp8: model.kv_bytes_per_token_fp8,
            max_context_tokens: model.max_context_tokens,
            gdp_state_bytes: model.gdp_state_bytes,
            gdp_budget_mib: gdp_mib,
            mtp_budget_mib: mtp_mib,
            mtp_experts_resident: model.mtp_experts_resident,
            workspace_budget_mib: workspace_mib,
        };
        let inputs = BudgetInputs {
            vram_total_mib,
            vram_total_gib: vram_total_mib as f64 / 1024.0,
            vram_reserve_mib: reserve_mib,
            ram_total_gib: req.ram_total_bytes as f64 / GIB as f64,
            ram_available_gib: req.ram_available_bytes as f64 / GIB as f64,
            ram_experts_override_gib: req
                .ram_experts_override_bytes
                .map(|v| v as f64 / GIB as f64),
            context_tokens: req.context_tokens,
            kv_format: req.kv_format,
            kv_bytes_per_token,
            kv_total_bytes,
            kv_total_mib: kv_mib,
            ram_guard_gib: RAM_GUARD_BYTES as f64 / GIB as f64,
        };
        let vram = VramBudget {
            card_mib,
            reserve_mib,
            reserve_breakdown_mib: if reserve_mib == DEFAULT_VRAM_RESERVE_MIB {
                Some([DESKTOP_RESERVE_MIB, DRIVER_RESERVE_MIB])
            } else {
                None
            },
            other_weights_mib,
            gdp_mib,
            mtp_mib,
            workspace_mib,
            kv_mib,
            expert_capacity_mib,
            expert_used_mib,
            unused_mib,
            shortage_mib,
        };
        let ram = RamBudget {
            total_gib: req.ram_total_bytes as f64 / GIB as f64,
            available_gib: req.ram_available_bytes as f64 / GIB as f64,
            guard_gib: RAM_GUARD_BYTES as f64 / GIB as f64,
            safe_cap_gib: safe_cap_bytes.min(model.expert_total_bytes) as f64 / GIB as f64,
            cap_gib: ram_cap_bytes as f64 / GIB as f64,
            cap_bytes: ram_cap_bytes,
            cap_reason,
            cap_is_override,
            cap_exceeds_safe,
            cap_exceeds_expert_total,
            embedding_gib: model.embedding_bytes as f64 / GIB as f64,
            expert_gib: ram_expert_bytes as f64 / GIB as f64,
            used_bytes: ram_used_bytes,
            used_gib: ram_used_bytes as f64 / GIB as f64,
            available_after_gib: ram_available_after as f64 / GIB as f64,
            within_available: ram_within_available,
        };

        let vram_rows = fixed_mib
            .checked_add(kv_mib)
            .and_then(|v| v.checked_add(expert_used_mib))
            .and_then(|v| v.checked_add(unused_mib))
            .ok_or_else(|| "VRAM row sum overflow".to_string())?;
        let vram_rows_ok = vram_rows == card_mib.saturating_add(shortage_mib);
        let placement_total = vram_expert_bytes
            .checked_add(ram_expert_bytes)
            .and_then(|v| v.checked_add(ssd_expert_bytes))
            .ok_or_else(|| "placement sum overflow".to_string())?;
        let placement_sum_ok = placement_total == model.expert_total_bytes;
        let file_sum = model
            .embedding_bytes
            .checked_add(model.expert_total_bytes)
            .and_then(|v| v.checked_add(model.other_weights_file_bytes))
            .ok_or_else(|| "file byte sum overflow".to_string())?;
        let checks = BudgetChecks {
            file_sum_ok: file_sum == model.file_bytes,
            expert_map_nonempty: model.expert_count > 0 && model.expert_total_bytes > 0,
            expert_coverage_ok: placement_sum_ok,
            vram_rows_ok,
            vram_fits_without_shortage: shortage_mib == 0,
            placement_sum_ok,
            ram_within_available,
        };

        let advice = build_advice(
            &model,
            req,
            &inputs,
            &vram,
            &ram,
            &placement,
        );

        Ok(Self {
            model: model_summary,
            inputs,
            vram,
            ram,
            placement,
            advice,
            checks,
        })
    }
}

fn build_advice(
    model: &BudgetModel,
    req: &BudgetRequest,
    inputs: &BudgetInputs,
    vram: &VramBudget,
    ram: &RamBudget,
    placement: &ExpertPlacement,
) -> Vec<String> {
    let mut out = Vec::new();
    let ctx = req.context_tokens;
    let ctx32 = DEFAULT_CONTEXT_TOKENS;
    let per_token = inputs.kv_bytes_per_token;
    let fp8_savings_bytes = if req.kv_format == KvFormat::F16 {
        model
            .kv_bytes_per_token_f16
            .saturating_sub(model.kv_bytes_per_token_fp8)
            .saturating_mul(ctx as u64)
    } else {
        0
    };
    let ctx_savings_bytes = if ctx > ctx32 {
        per_token.saturating_mul((ctx - ctx32) as u64)
    } else {
        0
    };
    let reserve_drop_mib = vram.reserve_mib.saturating_sub(DESKTOP_RESERVE_MIB);

    if vram.shortage_mib > 0 {
        let mut parts = vec![format!(
            "VRAM is short by {:.2} GiB before any main-model expert (fixed costs and KV need {:.2} GiB on a {:.2} GiB card)",
            vram.shortage_mib as f64 / 1024.0,
            (vram.card_mib + vram.shortage_mib) as f64 / 1024.0,
            vram.card_mib as f64 / 1024.0
        )];
        if ctx_savings_bytes > 0 {
            parts.push(format!(
                "reduce context to {} (frees {:.2} GiB)",
                format_ctx(ctx32),
                ctx_savings_bytes as f64 / GIB as f64
            ));
        }
        if fp8_savings_bytes > 0 {
            parts.push(format!(
                "use FP8 KV (frees {:.2} GiB at this context)",
                fp8_savings_bytes as f64 / GIB as f64
            ));
        }
        if reserve_drop_mib > 0 {
            parts.push(format!(
                "lower --vram-reserve from {:.0} to {:.0} MiB (frees {:.2} GiB)",
                vram.reserve_mib,
                DESKTOP_RESERVE_MIB,
                reserve_drop_mib as f64 / 1024.0
            ));
        }
        out.push(parts.join("; "));
        let fixed_after = DESKTOP_RESERVE_MIB
            + vram.other_weights_mib
            + vram.gdp_mib
            + vram.mtp_mib
            + vram.workspace_mib;
        let kv_after = bytes_to_mib_ceil(model.kv_bytes_per_token_fp8 * ctx32 as u64);
        let still_short = (fixed_after + kv_after).saturating_sub(vram.card_mib);
        if still_short > 0 {
            out.push(format!(
                "Even with 32K context, FP8 KV and a 500 MiB reserve, VRAM is short by {:.2} GiB; a larger card (or smaller fixed reserves) is needed.",
                still_short as f64 / 1024.0
            ));
        }
    } else {
        let extra_slots = |bytes: u64| -> usize {
            if model.expert_total_bytes == 0 {
                0
            } else {
                ((bytes as u128 * model.expert_count as u128)
                    / model.expert_total_bytes as u128) as usize
            }
        };
        if ctx_savings_bytes > 0 {
            out.push(format!(
                "Reducing context from {} to {} frees {:.2} GiB of KV (~{} more VRAM expert slots).",
                format_ctx(ctx),
                format_ctx(ctx32),
                ctx_savings_bytes as f64 / GIB as f64,
                extra_slots(ctx_savings_bytes)
            ));
        }
        if fp8_savings_bytes > 0 {
            out.push(format!(
                "FP8 KV frees {:.2} GiB at this context (~{} more VRAM expert slots); FP8 is optional and not the default.",
                fp8_savings_bytes as f64 / GIB as f64,
                extra_slots(fp8_savings_bytes)
            ));
        }
        if reserve_drop_mib > 0 {
            out.push(format!(
                "Lowering --vram-reserve from {:.0} to {:.0} MiB frees {:.2} GiB (~{} more VRAM expert slots).",
                vram.reserve_mib,
                DESKTOP_RESERVE_MIB,
                reserve_drop_mib as f64 / 1024.0,
                extra_slots(reserve_drop_mib * MIB)
            ));
        }
        if placement.ssd_gib > 0.0 {
            out.push(format!(
                "SSD spill is {:.2} GiB ({} of {} experts). The RAM cap is {:.2} GiB: {}.",
                placement.ssd_gib, placement.ssd_slots, model.expert_count, ram.cap_gib, ram.cap_reason
            ));
            if ram.cap_is_override {
                if ram.cap_exceeds_safe {
                    out.push(format!(
                        "The --ram-experts override exceeds available-4GiB ({:.2} GiB safe cap); lower it or free RAM.",
                        ram.safe_cap_gib
                    ));
                }
            } else if ram.cap_gib + 0.01 < ram.safe_cap_gib {
                let movable = (ram.safe_cap_gib - ram.cap_gib).min(placement.ssd_gib);
                out.push(format!(
                    "Increasing --ram-experts could move up to {:.2} GiB of the SSD spill into RAM (safe cap {:.2} GiB; current cap {:.2} GiB).",
                    movable, ram.safe_cap_gib, ram.cap_gib
                ));
            } else {
                out.push(
                    "More RAM (or a larger --ram-experts once free RAM allows) is needed to move the SSD spill into RAM.".to_string(),
                );
            }
        } else if placement.vram_slots == model.expert_count {
            out.push("All main-model experts fit in VRAM; RAM and SSD expert storage are not needed.".to_string());
        }
        if !ram.within_available {
            out.push(format!(
                "Embedding + RAM experts use {:.2} GiB but only {:.2} GiB RAM is available; reduce --ram-experts or free RAM.",
                ram.used_gib, ram.available_gib
            ));
        }
    }

    if ctx == model.max_context_tokens && model.max_context_tokens > ctx32 {
        out.push(format!(
            "This is the model's maximum context; KV alone takes {:.2} GiB. A shorter context leaves more room for experts.",
            inputs.kv_total_bytes as f64 / GIB as f64
        ));
    }
    out
}

fn allocate_slots(bytes: [u64; 3], total: u64, count: usize) -> [usize; 3] {
    if total == 0 || count == 0 {
        return [0, 0, 0];
    }
    let mut floors = [0usize; 3];
    let mut rems = [0u128; 3];
    let mut used = 0usize;
    for i in 0..3 {
        let num = bytes[i] as u128 * count as u128;
        floors[i] = (num / total as u128) as usize;
        rems[i] = num % total as u128;
        used += floors[i];
    }
    let mut left = count.saturating_sub(used);
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| rems[b].cmp(&rems[a]));
    for &i in order.iter() {
        if left == 0 {
            break;
        }
        if bytes[i] > 0 && floors[i] < count {
            floors[i] += 1;
            left -= 1;
        }
    }
    // If every byte share was zero except a tiny remainder, this is defensive.
    if left > 0 {
        floors[0] += left;
    }
    floors
}

fn bytes_to_mib_round(bytes: u64) -> u64 {
    (bytes + MIB / 2) / MIB
}

fn bytes_to_mib_ceil(bytes: u64) -> u64 {
    bytes.div_ceil(MIB)
}

pub fn format_ctx(tokens: usize) -> String {
    match tokens {
        32_768 => "32K".to_string(),
        262_144 => "262K".to_string(),
        1_048_576 => "1M".to_string(),
        _ if tokens % 1024 == 0 => format!("{}K", tokens / 1024),
        _ => tokens.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release_model() -> BudgetModel {
        BudgetModel {
            file_bytes: 34_051_706_464,
            embedding_bytes: 1_610_612_736,
            other_weights_file_bytes: 2_531_511_904,
            expert_total_bytes: 29_909_581_824,
            expert_count: 14_336,
            kv_bytes_per_token_f16: 10_240,
            kv_bytes_per_token_fp8: 5_120,
            max_context_tokens: 1_048_576,
            gdp_state_bytes: 28_409_856,
            gdp_budget_mib: GDP_BUDGET_MIB,
            mtp_budget_mib: MTP_BUDGET_MIB,
            mtp_experts_resident: MTP_EXPERTS_RESIDENT,
            workspace_budget_mib: WORKSPACE_BUDGET_MIB,
            host_weights_in_ram_cap: false,
        }
    }

    fn request(vram_mib: u64, ram_gib: u64, ctx: usize, kv: KvFormat) -> BudgetRequest {
        BudgetRequest {
            vram_total_bytes: vram_mib * MIB,
            vram_reserve_mib: DEFAULT_VRAM_RESERVE_MIB,
            ram_total_bytes: ram_gib * GIB,
            ram_available_bytes: ram_gib * GIB,
            ram_experts_override_bytes: None,
            context_tokens: ctx,
            kv_format: kv,
        }
    }

    #[test]
    fn sixteen_gb_card_matches_design_rows() {
        let plan = BudgetPlan::new(release_model(), &request(16_304, 32, 32_768, KvFormat::F16)).unwrap();
        assert_eq!(plan.vram.other_weights_mib, 2414);
        assert_eq!(plan.vram.shortage_mib, 0);
        assert_eq!(plan.vram.expert_capacity_mib, 11_800);
        assert_eq!(plan.vram.expert_used_mib, 11_800);
        assert_eq!(plan.vram.unused_mib, 0);
        assert_eq!(plan.vram.kv_mib, 320);
        assert_eq!(
            plan.vram.reserve_mib
                + plan.vram.other_weights_mib
                + plan.vram.gdp_mib
                + plan.vram.mtp_mib
                + plan.vram.workspace_mib
                + plan.vram.kv_mib
                + plan.vram.expert_used_mib
                + plan.vram.unused_mib,
            plan.vram.card_mib
        );
        assert!(plan.checks.file_sum_ok);
        assert!(plan.checks.vram_rows_ok);
        assert!(plan.checks.placement_sum_ok);
        assert!(plan.checks.ram_within_available);
        assert_eq!(plan.placement.slots_total, 14_336);
        assert!(plan.placement.vram_slots > 5_800 && plan.placement.vram_slots < 6_100);
        assert!(plan.placement.ssd_gib > 0.0);
    }

    #[test]
    fn context_262k_changes_expert_slots() {
        let model = release_model();
        let a = BudgetPlan::new(model.clone(), &request(16_304, 32, 32_768, KvFormat::F16)).unwrap();
        let b = BudgetPlan::new(model, &request(16_304, 32, 262_144, KvFormat::F16)).unwrap();
        assert_eq!(a.vram.kv_mib, 320);
        assert_eq!(b.vram.kv_mib, 2560);
        assert_eq!(a.vram.expert_capacity_mib, 11_800);
        assert_eq!(b.vram.expert_capacity_mib, 9_560);
        assert!(a.placement.vram_slots > b.placement.vram_slots + 500);
        assert!(b.placement.ssd_gib > a.placement.ssd_gib);
        assert!(b.advice.iter().any(|s| s.contains("32K")));
        let c = BudgetPlan::new(release_model(), &request(16_304, 32, 262_144, KvFormat::Fp8)).unwrap();
        assert_eq!(c.vram.kv_mib, 1280);
        assert_eq!(c.vram.expert_capacity_mib, 10_840);
        assert!(c.placement.vram_slots > b.placement.vram_slots);
        assert!(b.advice.iter().any(|s| s.contains("FP8")));
    }

    #[test]
    fn grid_of_cards_and_ram_keeps_all_sums() {
        let model = release_model();
        for vram in [16_304u64, 24_576, 32_768] {
            for ram in [16u64, 32, 64] {
                for ctx in [32_768usize, 262_144] {
                    let plan = BudgetPlan::new(model.clone(), &request(vram, ram, ctx, KvFormat::F16)).unwrap();
                    assert!(plan.checks.file_sum_ok);
                    assert!(plan.checks.vram_rows_ok, "{vram}/{ram}/{ctx}: {plan:?}");
                    assert!(plan.checks.placement_sum_ok);
                    assert!(plan.checks.ram_within_available);
                    assert_eq!(plan.placement.slots_total, model.expert_count);
                }
            }
        }
    }

    #[test]
    fn too_small_card_reports_shortage_and_advice() {
        let plan = BudgetPlan::new(release_model(), &request(4_096, 32, 32_768, KvFormat::F16)).unwrap();
        assert!(plan.vram.shortage_mib > 0);
        assert_eq!(plan.vram.expert_capacity_mib, 0);
        assert!(!plan.checks.vram_fits_without_shortage);
        assert!(plan.checks.vram_rows_ok);
        assert!(plan.advice.iter().any(|s| s.contains("short by")));
        assert!(plan.advice.iter().any(|s| s.contains("32K") || s.contains("FP8")));
    }

    #[test]
    fn unsafe_ram_override_is_flagged() {
        let mut req = request(16_304, 16, 32_768, KvFormat::F16);
        req.ram_available_bytes = 16 * GIB;
        req.ram_experts_override_bytes = Some(14 * GIB);
        let plan = BudgetPlan::new(release_model(), &req).unwrap();
        assert!(plan.ram.cap_is_override);
        assert!(plan.ram.cap_exceeds_safe);
        assert!(plan.ram.used_bytes <= req.ram_available_bytes);
        assert!(plan.advice.iter().any(|s| s.contains("override")));
    }

    #[test]
    fn context_limit_is_enforced() {
        let err = BudgetPlan::new(release_model(), &request(16_304, 32, 1_048_577, KvFormat::F16))
            .unwrap_err();
        assert!(err.contains("exceeds the model maximum"));
    }
}
