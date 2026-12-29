//! Human-readable Qwen4 placement report.

use std::fmt::Write as _;

use crate::nano::budget::{BudgetPlan, GIB, MIB, format_ctx};
use crate::qwen4::layout::{PLE_TABLE_TENSOR, Qwen4Layout};

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

fn mib(bytes: u64) -> u64 {
    (bytes + MIB / 2) / MIB
}

pub fn format_plan(layout: &Qwen4Layout, plan: &BudgetPlan, path: &str) -> String {
    let cfg = &layout.config;
    let mut s = String::new();
    let _ = writeln!(s, "swik budget — Qwen4-35B-A3B structure and placement");
    let _ = writeln!(s, "Model: {path}");
    match &layout.ple_path {
        Some(ple) => {
            let _ = writeln!(s, "PLE file: {ple}");
        }
        None => {
            let _ = writeln!(s, "PLE file: (not supplied)");
        }
    }
    let _ = writeln!(
        s,
        "Architecture: {} | main file {:.2} GiB ({} bytes) | PLE file {:.2} GiB ({} bytes) | plan total {:.2} GiB",
        cfg.architecture,
        gib(layout.actual_main_file_bytes),
        layout.actual_main_file_bytes,
        gib(layout.actual_ple_file_bytes),
        layout.actual_ple_file_bytes,
        gib(layout.file_bytes)
    );
    if !layout.ple_table_present {
        let _ = writeln!(
            s,
            "warning: the per-layer embedding table was not found; pass --ple <second split GGUF> or host RAM is understated."
        );
    }
    let _ = writeln!(s);

    let _ = writeln!(s, "Structure (from GGUF metadata)");
    let _ = writeln!(
        s,
        "  blocks: {} main = Gated DeltaNet {} + sparse attention (QSA) {} | file block_count: {} | MTP draft blocks: {}",
        cfg.n_layer,
        cfg.recurrent_layer_count(),
        cfg.attention_layer_count(),
        cfg.block_count_total,
        cfg.nextn_predict_layers
    );
    let _ = writeln!(
        s,
        "  MoE layers: {} | experts per layer: {} | used per token: {} | shared: {} (width {})",
        cfg.n_layer, cfg.n_expert, cfg.n_expert_used, cfg.n_expert_shared, cfg.shared_ffn_length
    );
    let _ = writeln!(
        s,
        "  expert path: gate + up ({} -> {}) then down ({} -> {}) | 3 matrices per expert",
        cfg.n_embd, cfg.expert_ffn_length, cfg.expert_ffn_length, cfg.n_embd
    );
    let _ = writeln!(
        s,
        "  embedding: {} | attention: {} heads x {} (K), {} (V), {} KV heads | full-attention interval: {}",
        cfg.n_embd,
        cfg.n_head,
        cfg.key_length,
        cfg.value_length,
        cfg.n_head_kv,
        cfg.full_attention_interval
    );
    let _ = writeln!(
        s,
        "  QSA layers: {:?} | indexer: {} x {} (top-k {}), compress ratio 4; raw + pooled key (2 rows/layer/token)",
        cfg.attention_layers(),
        cfg.indexer_head_count,
        cfg.indexer_key_length,
        cfg.indexer_top_k
    );
    let _ = writeln!(
        s,
        "  Gated DeltaNet: {} layers | {} groups x {} state, conv {}, inner {}, dt rank {}",
        cfg.recurrent_layer_count(),
        cfg.ssm_group_count,
        cfg.ssm_state_size,
        cfg.ssm_conv_kernel,
        cfg.ssm_inner_size,
        cfg.ssm_dt_rank
    );
    let _ = writeln!(
        s,
        "  hyper-connections: {} streams, low rank {} | output: embedding {} x vocabulary {}",
        cfg.hyper_connection_count, cfg.hyper_connection_low_rank, cfg.n_embd, cfg.vocab_size
    );
    let _ = writeln!(
        s,
        "  PLE: layers {:?} | n-gram {}, {} heads/ngram, conv {}, row dim {} | table present: {}",
        cfg.ple_layers,
        cfg.ple_ngram_size,
        cfg.ple_heads_per_ngram,
        cfg.ple_conv_kernel,
        cfg.ple_row_dim,
        layout.ple_table_present
    );
    let _ = writeln!(
        s,
        "  KV per token: F16 {} B, FP8 {} B | GDN state: {:.2} MiB ({} layers, F32 state + conv tail)",
        cfg.kv_bytes_per_token(crate::nano::config::KvFormat::F16),
        cfg.kv_bytes_per_token(crate::nano::config::KvFormat::Fp8),
        gib(cfg.gdn_state_bytes()) * 1024.0,
        cfg.recurrent_layer_count()
    );
    let _ = writeln!(s);

    let _ = writeln!(
        s,
        "File check (every plan byte; main file minus MTP payload plus PLE table file)"
    );
    let _ = writeln!(
        s,
        "  {:<42} {:>14} {:>10} {:>9}",
        "item", "bytes", "MiB", "GiB"
    );
    let _ = writeln!(
        s,
        "  {:<42} {:>14} {:>10} {:>9}",
        "-".repeat(42),
        "-".repeat(14),
        "-".repeat(10),
        "-".repeat(9)
    );
    let row = |name: &str, bytes: u64, out: &mut String| {
        let _ = writeln!(
            out,
            "  {:<42} {:>14} {:>10} {:>9.2}",
            name,
            bytes,
            mib(bytes),
            gib(bytes)
        );
    };
    row(
        &format!("experts ({} x {})", cfg.n_layer, cfg.n_expert),
        layout.expert_total_bytes,
        &mut s,
    );
    row(
        &format!(
            "token embedding ({}, host RAM)",
            crate::qwen4::layout::TOKEN_EMBEDDING_TENSOR
        ),
        layout.token_embedding_bytes,
        &mut s,
    );
    row(
        &format!("PLE table ({PLE_TABLE_TENSOR}, host RAM)"),
        layout.ple_table_bytes,
        &mut s,
    );
    row(
        "other weights + file overhead",
        layout.other_weights_file_bytes,
        &mut s,
    );
    row("total plan", layout.file_bytes, &mut s);
    let _ = writeln!(
        s,
        "  file-sum check: {}",
        if plan.checks.file_sum_ok {
            "OK"
        } else {
            "FAILED"
        }
    );
    let _ = writeln!(
        s,
        "  actual main file: {} bytes | MTP block excluded: {} bytes ({} tensors) | PLE file supplied: {} bytes",
        layout.actual_main_file_bytes,
        layout.mtp_tensor_bytes,
        layout.mtp_tensor_count,
        layout.actual_ple_file_bytes
    );
    let _ = writeln!(
        s,
        "  header, metadata, alignment padding (plan files): {} bytes ({:.2} MiB)",
        layout.overhead_bytes(),
        gib(layout.overhead_bytes()) * 1024.0
    );
    let _ = writeln!(
        s,
        "  VRAM weight row (other weights + file overhead): {} MiB",
        plan.vram.other_weights_mib
    );
    let _ = writeln!(s);

    let _ = writeln!(s, "Tensor groups (included main tensors + PLE table)");
    let _ = writeln!(
        s,
        "  {:<42} {:>8} {:>14} {:>10}",
        "group", "tensors", "bytes", "GiB"
    );
    let _ = writeln!(
        s,
        "  {:<42} {:>8} {:>14} {:>10}",
        "-".repeat(42),
        "-".repeat(8),
        "-".repeat(14),
        "-".repeat(10)
    );
    for c in &layout.categories {
        let _ = writeln!(
            s,
            "  {:<42} {:>8} {:>14} {:>10.2}",
            c.name,
            c.tensors,
            c.bytes,
            gib(c.bytes)
        );
    }
    let _ = writeln!(
        s,
        "  {:<42} {:>8} {:>14} {:>10.2}",
        "total included tensors",
        layout.categories.iter().map(|c| c.tensors).sum::<usize>(),
        layout.included_tensor_bytes,
        gib(layout.included_tensor_bytes)
    );
    let _ = writeln!(s);

    let _ = writeln!(
        s,
        "Expert sizes (per layer average; each expert has gate, up and down matrices)"
    );
    let _ = writeln!(
        s,
        "  {} experts: layer-major, expert-major | min {} B | avg {} B ({:.2} MiB) | max {} B",
        layout.expert_count,
        layout.expert_min_bytes,
        layout.average_expert_bytes(),
        layout.average_expert_bytes() as f64 / MIB as f64,
        layout.expert_max_bytes
    );
    let _ = writeln!(s);

    let _ = writeln!(s, "Inputs");
    let _ = writeln!(
        s,
        "  VRAM: {} MiB ({:.2} GiB) | reserve: {} MiB{}",
        plan.inputs.vram_total_mib,
        plan.inputs.vram_total_gib,
        plan.inputs.vram_reserve_mib,
        match plan.vram.reserve_breakdown_mib {
            Some([d, r]) => format!(" (desktop {d} + driver {r})"),
            None => " (custom)".to_string(),
        }
    );
    let _ = writeln!(
        s,
        "  RAM: total {:.2} GiB, available {:.2} GiB, guard {:.2} GiB | context: {} tokens | KV: {}",
        plan.inputs.ram_total_gib,
        plan.inputs.ram_available_gib,
        plan.inputs.ram_guard_gib,
        format_ctx(plan.inputs.context_tokens),
        plan.inputs.kv_format.as_str()
    );
    let _ = writeln!(
        s,
        "  KV per token: {} B | KV total: {} B ({:.2} MiB) | model max context: {}",
        plan.inputs.kv_bytes_per_token,
        plan.inputs.kv_total_bytes,
        plan.inputs.kv_total_mib,
        format_ctx(plan.model.max_context_tokens)
    );
    let _ = writeln!(s);

    let _ = writeln!(s, "VRAM budget");
    let _ = writeln!(s, "  {:<52} {:>10} {:>9}", "item", "MiB", "GiB");
    let _ = writeln!(
        s,
        "  {:<52} {:>10} {:>9}",
        "-".repeat(52),
        "-".repeat(10),
        "-".repeat(9)
    );
    let vram_row = |name: &str, v: u64, out: &mut String| {
        let _ = writeln!(out, "  {:<52} {:>10} {:>9.2}", name, v, v as f64 / 1024.0);
    };
    vram_row("card total", plan.vram.card_mib, &mut s);
    vram_row(
        &format!(
            "reserve{}",
            match plan.vram.reserve_breakdown_mib {
                Some([d, r]) => format!(" (desktop {d} + driver {r})"),
                None => " (custom)".to_string(),
            }
        ),
        plan.vram.reserve_mib,
        &mut s,
    );
    vram_row(
        "other weights + file overhead (always in VRAM)",
        plan.vram.other_weights_mib,
        &mut s,
    );
    vram_row("Gated DeltaNet state + scratch", plan.vram.gdp_mib, &mut s);
    vram_row(
        "MTP (not included in main placement)",
        plan.vram.mtp_mib,
        &mut s,
    );
    vram_row("workspace buffers", plan.vram.workspace_mib, &mut s);
    vram_row(
        &format!(
            "KV ({}, {})",
            format_ctx(plan.inputs.context_tokens),
            plan.inputs.kv_format.as_str()
        ),
        plan.vram.kv_mib,
        &mut s,
    );
    vram_row(
        "main-model experts in VRAM (used)",
        plan.vram.expert_used_mib,
        &mut s,
    );
    vram_row("unused VRAM", plan.vram.unused_mib, &mut s);
    let rows = plan.vram.reserve_mib
        + plan.vram.other_weights_mib
        + plan.vram.gdp_mib
        + plan.vram.mtp_mib
        + plan.vram.workspace_mib
        + plan.vram.kv_mib
        + plan.vram.expert_used_mib
        + plan.vram.unused_mib;
    let _ = writeln!(
        s,
        "  {:<52} {:>10} {:>9.2}",
        "sum of rows",
        rows,
        rows as f64 / 1024.0
    );
    if plan.vram.shortage_mib > 0 {
        let _ = writeln!(
            s,
            "  shortage before experts: {} MiB ({:.2} GiB) — the card is too small for fixed costs + KV",
            plan.vram.shortage_mib,
            plan.vram.shortage_mib as f64 / 1024.0
        );
    }
    let _ = writeln!(
        s,
        "  check: rows + shortage == card: {} | expert capacity before clamp: {} MiB | expert total: {:.2} GiB",
        if plan.checks.vram_rows_ok {
            "OK"
        } else {
            "FAILED"
        },
        plan.vram.expert_capacity_mib,
        gib(layout.expert_total_bytes)
    );
    let _ = writeln!(
        s,
        "  note: the Gated DeltaNet reserve is ceil(F32 state + conv tail); workspace is a design reserve. MTP is excluded."
    );
    let _ = writeln!(s);

    let _ = writeln!(s, "RAM budget");
    let _ = writeln!(
        s,
        "  total {:.2} GiB | available {:.2} GiB | guard {:.2} GiB | safe expert cap {:.2} GiB",
        plan.ram.total_gib, plan.ram.available_gib, plan.ram.guard_gib, plan.ram.safe_cap_gib
    );
    let _ = writeln!(
        s,
        "  expert cap: {:.2} GiB — {}",
        plan.ram.cap_gib, plan.ram.cap_reason
    );
    let _ = writeln!(
        s,
        "  host weights (token embedding + PLE table): {:.2} GiB | RAM experts: {:.2} GiB | used: {:.2} GiB | available after: {:.2} GiB",
        plan.ram.embedding_gib,
        plan.ram.expert_gib,
        plan.ram.used_gib,
        plan.ram.available_after_gib
    );
    let _ = writeln!(
        s,
        "  note: the safe expert cap is available RAM - 4 GiB - host weights; RAM experts are additional host RAM."
    );
    if plan.ram.cap_is_override && plan.ram.cap_exceeds_safe {
        let _ = writeln!(
            s,
            "  warning: --ram-experts is above the safe expert cap ({:.2} GiB)",
            plan.ram.safe_cap_gib
        );
    }
    if !plan.ram.within_available {
        let _ = writeln!(
            s,
            "  warning: host weights + RAM experts exceed available RAM"
        );
    }
    let _ = writeln!(s);

    let _ = writeln!(
        s,
        "Three-tier expert placement (approximately by average expert size)"
    );
    let _ = writeln!(
        s,
        "  {:<8} {:>12} {:>12} {:>10}",
        "tier", "GiB", "experts", "note"
    );
    let _ = writeln!(
        s,
        "  {:<8} {:>12} {:>12} {:>10}",
        "-".repeat(8),
        "-".repeat(12),
        "-".repeat(12),
        "-".repeat(10)
    );
    let _ = writeln!(
        s,
        "  {:<8} {:>12.2} {:>12} {:>10}",
        "VRAM", plan.placement.vram_gib, plan.placement.vram_slots, "GPU"
    );
    let _ = writeln!(
        s,
        "  {:<8} {:>12.2} {:>12} {:>10}",
        "RAM", plan.placement.ram_gib, plan.placement.ram_slots, "CPU/PCIe"
    );
    let _ = writeln!(
        s,
        "  {:<8} {:>12.2} {:>12} {:>10}",
        "SSD", plan.placement.ssd_gib, plan.placement.ssd_slots, "read on use"
    );
    let _ = writeln!(
        s,
        "  total experts: {:.2} GiB, {} experts, average {} B | slot sum: {} | placement-sum check: {}",
        plan.placement.expert_total_gib,
        plan.model.expert_count,
        plan.placement.average_expert_bytes,
        plan.placement.slots_total,
        if plan.checks.placement_sum_ok {
            "OK"
        } else {
            "FAILED"
        }
    );
    let _ = writeln!(
        s,
        "  slots are approximate: each tier's byte share is divided by the average expert size, with the remainder assigned by largest fractional share."
    );
    let _ = writeln!(s);

    if plan.advice.is_empty() {
        let _ = writeln!(s, "Advice: none");
    } else {
        let _ = writeln!(s, "Advice");
        for a in &plan.advice {
            let _ = writeln!(s, "  - {a}");
        }
    }
    let _ = writeln!(s);

    let _ = writeln!(s, "Checks");
    let _ = writeln!(s, "  file sum: {}", plan.checks.file_sum_ok);
    let _ = writeln!(
        s,
        "  expert map nonempty: {}",
        plan.checks.expert_map_nonempty
    );
    let _ = writeln!(s, "  expert coverage: {}", plan.checks.expert_coverage_ok);
    let _ = writeln!(s, "  placement sum: {}", plan.checks.placement_sum_ok);
    let _ = writeln!(s, "  VRAM rows: {}", plan.checks.vram_rows_ok);
    let _ = writeln!(
        s,
        "  VRAM fits without shortage: {}",
        plan.checks.vram_fits_without_shortage
    );
    let _ = writeln!(
        s,
        "  RAM within available: {}",
        plan.checks.ram_within_available
    );
    s
}
