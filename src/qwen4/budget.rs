//! Qwen4 VRAM/RAM/SSD placement budget and JSON output.

use std::path::Path;

use serde_json::json;

use crate::gguf::GgufFile;
use crate::nano::budget::{BudgetModel, BudgetPlan, BudgetRequest, GIB};
use crate::nano::config::KvFormat;
use crate::qwen4::layout::{PLE_TABLE_TENSOR, Qwen4Layout};
use crate::qwen4::report::format_plan;

pub struct Qwen4BudgetArgs<'a> {
    pub model: &'a Path,
    pub gguf: &'a GgufFile,
    pub ple: Option<&'a Path>,
    pub vram_total_bytes: u64,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub vram_reserve_mib: u64,
    pub ram_experts_override_bytes: Option<u64>,
    pub context_tokens: usize,
    pub kv_format: KvFormat,
    pub json: bool,
}

pub fn run(args: Qwen4BudgetArgs<'_>) -> Result<(), String> {
    let ple_gguf = match args.ple {
        Some(path) => Some((path, GgufFile::open(path)?)),
        None => None,
    };
    let layout = Qwen4Layout::from_gguf(
        args.model,
        args.gguf,
        ple_gguf.as_ref().map(|(path, gguf)| (*path, gguf)),
    )?;

    let request = BudgetRequest {
        vram_total_bytes: args.vram_total_bytes,
        vram_reserve_mib: args.vram_reserve_mib,
        ram_total_bytes: args.ram_total_bytes,
        ram_available_bytes: args.ram_available_bytes,
        ram_experts_override_bytes: args.ram_experts_override_bytes,
        context_tokens: args.context_tokens,
        kv_format: args.kv_format,
    };
    let plan = BudgetPlan::new(layout.to_budget_model(), &request)?;
    let path_string = args.model.display().to_string();

    if args.json {
        let cfg = &layout.config;
        let mut value =
            serde_json::to_value(&plan).map_err(|e| format!("serialize budget plan: {e}"))?;
        value["model_path"] = json!(path_string);
        value["ple_path"] = json!(layout.ple_path);
        value["architecture"] = json!(cfg.architecture);
        value["structure"] = json!({
            "blocks": cfg.n_layer,
            "file_block_count": cfg.block_count_total,
            "nextn_predict_layers": cfg.nextn_predict_layers,
            "gated_delta_net_layers": cfg.recurrent_layer_count(),
            "sparse_attention_layers": cfg.attention_layer_count(),
            "sparse_attention_layer_indices": cfg.attention_layers(),
            "experts_per_layer": cfg.n_expert,
            "experts_used": cfg.n_expert_used,
            "shared_experts": cfg.n_expert_shared,
            "shared_ffn_length": cfg.shared_ffn_length,
            "expert_ffn_length": cfg.expert_ffn_length,
            "expert_matrices": ["gate", "up", "down"],
            "embedding_length": cfg.n_embd,
            "vocab_size": cfg.vocab_size,
            "attention_heads": cfg.n_head,
            "attention_heads_kv": cfg.n_head_kv,
            "key_length": cfg.key_length,
            "value_length": cfg.value_length,
            "full_attention_interval": cfg.full_attention_interval,
            "indexer_heads": cfg.indexer_head_count,
            "indexer_key_length": cfg.indexer_key_length,
            "indexer_top_k": cfg.indexer_top_k,
            "indexer_cache_rows_per_token": 2,
            "compress_ratios": cfg.compress_ratios,
            "gdn_groups": cfg.ssm_group_count,
            "gdn_state_size": cfg.ssm_state_size,
            "gdn_inner_size": cfg.ssm_inner_size,
            "gdn_conv_kernel": cfg.ssm_conv_kernel,
            "hyper_connections": cfg.hyper_connection_count,
            "hyper_connection_low_rank": cfg.hyper_connection_low_rank,
            "ple_layers": cfg.ple_layers,
            "ple_ngram_size": cfg.ple_ngram_size,
            "ple_heads_per_ngram": cfg.ple_heads_per_ngram,
            "ple_conv_kernel": cfg.ple_conv_kernel,
            "ple_row_dim": cfg.ple_row_dim,
            "ple_table_present": layout.ple_table_present,
            "context_limit": cfg.context_length,
        });
        value["file"] = json!({
            "actual_main_file_bytes": layout.actual_main_file_bytes,
            "actual_ple_file_bytes": layout.actual_ple_file_bytes,
            "plan_file_bytes": layout.file_bytes,
            "tensor_bytes": layout.included_tensor_bytes,
            "token_embedding_bytes": layout.token_embedding_bytes,
            "ple_table_tensor": PLE_TABLE_TENSOR,
            "ple_table_bytes": layout.ple_table_bytes,
            "embedding_bytes": layout.embedding_bytes,
            "expert_bytes": layout.expert_total_bytes,
            "other_weights_file_bytes": layout.other_weights_file_bytes,
            "file_overhead_bytes": layout.overhead_bytes(),
            "mtp_excluded_bytes": layout.mtp_tensor_bytes,
            "mtp_excluded_tensors": layout.mtp_tensor_count,
            "sum_ok": plan.checks.file_sum_ok,
            "categories": layout.categories,
        });
        value["expert_map"] = json!({
            "entries": layout.expert_count,
            "min_bytes": layout.expert_min_bytes,
            "average_bytes": layout.average_expert_bytes(),
            "max_bytes": layout.expert_max_bytes,
            "total_bytes": layout.expert_total_bytes,
            "parts": ["gate", "up", "down"],
            "tsv": null,
        });
        value["design_reserves"] = json!({
            "gdn_state_bytes": cfg.gdn_state_bytes(),
            "gdn_state_budget_mib": plan.vram.gdp_mib,
            "mtp_budget_mib": plan.vram.mtp_mib,
            "workspace_budget_mib": plan.vram.workspace_mib,
            "note": "GDN reserve is ceil(F32 state + conv tail); MTP is excluded; workspace is a design reserve.",
        });
        value["ram_note"] = json!(
            "Host weights (token embedding + PLE table) are subtracted from the safe cap before the 4 GiB guard; RAM experts are additional host RAM."
        );
        println!(
            "{}",
            serde_json::to_string_pretty(&value)
                .map_err(|e| format!("serialize budget output: {e}"))?
        );
    } else {
        println!("{}", format_plan(&layout, &plan, &path_string));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nano::budget::{DEFAULT_VRAM_RESERVE_MIB, MIB};

    fn reference_model() -> BudgetModel {
        // Prepared Qwen4 trunk (main file minus no MTP) plus the PLE table file.
        let main_file = 15_051_128_128u64;
        let ple_file = 21_760_487_616u64;
        let token_embedding = 1_017_118_720u64;
        let ple_table = 21_760_487_424u64;
        let experts = 12_108_955_648u64;
        // Values from qwen4exp metadata and llama.cpp QSA/GDN state shapes.
        BudgetModel {
            file_bytes: main_file + ple_file,
            embedding_bytes: token_embedding + ple_table,
            other_weights_file_bytes: main_file + ple_file - token_embedding - ple_table - experts,
            expert_total_bytes: experts,
            expert_count: 40 * 256,
            kv_bytes_per_token_f16: 25_600,
            kv_bytes_per_token_fp8: 12_800,
            max_context_tokens: 1_048_576,
            gdp_state_bytes: 65_863_680,
            gdp_budget_mib: 63,
            mtp_budget_mib: 0,
            mtp_experts_resident: 0,
            workspace_budget_mib: 300,
            host_weights_in_ram_cap: true,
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
    fn all_experts_fit_in_16gb_at_32k() {
        let plan = BudgetPlan::new(
            reference_model(),
            &request(16_384, 32, 32_768, KvFormat::F16),
        )
        .unwrap();
        assert_eq!(plan.vram.other_weights_mib, 1836);
        assert_eq!(plan.vram.gdp_mib, 63);
        assert_eq!(plan.vram.mtp_mib, 0);
        assert_eq!(plan.vram.kv_mib, 800);
        assert_eq!(plan.vram.expert_used_mib, 11_548);
        assert_eq!(plan.vram.expert_capacity_mib, 12_485);
        assert_eq!(plan.placement.vram_slots, 40 * 256);
        assert_eq!(plan.placement.ram_slots, 0);
        assert_eq!(plan.placement.ssd_slots, 0);
        assert!(plan.checks.file_sum_ok);
        assert!(plan.checks.vram_rows_ok);
        assert!(plan.checks.placement_sum_ok);
        assert!(plan.checks.ram_within_available);
    }

    #[test]
    fn long_context_moves_experts_to_ram_and_keeps_them_out_of_ssd_at_32gb() {
        let plan = BudgetPlan::new(
            reference_model(),
            &request(16_384, 32, 262_144, KvFormat::F16),
        )
        .unwrap();
        assert_eq!(plan.vram.kv_mib, 6_400);
        assert_eq!(plan.vram.expert_capacity_mib, 6_885);
        assert_eq!(plan.vram.expert_used_mib, 6_885);
        assert!(plan.placement.ssd_slots == 0);
        assert_eq!(plan.placement.slots_total, 40 * 256);
        assert!(plan.placement.vram_slots > 5_900 && plan.placement.vram_slots < 6_300);
        assert!(plan.placement.ram_slots > 4_000);
        assert!(plan.checks.file_sum_ok);
        assert!(plan.checks.vram_rows_ok);
        assert!(plan.checks.placement_sum_ok);
        assert!(plan.ram.cap_reason.contains("host weights"));
    }

    #[test]
    fn sixteen_gb_ram_cannot_hold_the_ple_table() {
        let plan = BudgetPlan::new(
            reference_model(),
            &request(16_384, 16, 262_144, KvFormat::F16),
        )
        .unwrap();
        assert!(plan.ram.safe_cap_gib == 0.0);
        assert!(plan.ram.cap_gib == 0.0);
        assert!(plan.placement.ssd_gib > 0.0);
        assert!(!plan.checks.ram_within_available);
        assert!(plan.advice.iter().any(|s| s.contains("SSD spill")));
    }

    #[test]
    fn fp8_kv_frees_room_at_long_context() {
        let f16 = BudgetPlan::new(
            reference_model(),
            &request(16_384, 32, 262_144, KvFormat::F16),
        )
        .unwrap();
        let fp8 = BudgetPlan::new(
            reference_model(),
            &request(16_384, 32, 262_144, KvFormat::Fp8),
        )
        .unwrap();
        assert_eq!(fp8.vram.kv_mib, 3_200);
        assert!(fp8.placement.vram_slots > f16.placement.vram_slots);
        assert!(f16.advice.iter().any(|s| s.contains("FP8")));
    }
}
