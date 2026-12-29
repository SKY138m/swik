//! Human-readable budget and structure report.

use std::fmt::Write as _;

use super::budget::{format_ctx, BudgetPlan, GIB, MIB};
use super::layout::NanoLayout;

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

fn mib(bytes: u64) -> u64 {
    (bytes + MIB / 2) / MIB
}

fn widths(v: &[usize]) -> String {
    if v.is_empty() {
        "-".to_string()
    } else {
        v.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join("/")
    }
}

pub fn format_plan(layout: &NanoLayout, plan: &BudgetPlan, path: &str) -> String {
    let cfg = &layout.config;
    let mut s = String::new();
    let _ = writeln!(s, "swik budget — NemoChonk structure and placement");
    let _ = writeln!(s, "Model: {path}");
    let _ = writeln!(
        s,
        "Architecture: {} | file {:.2} GiB ({} bytes) | {} tensor bytes",
        "nemochonk",
        gib(layout.file_bytes),
        layout.file_bytes,
        layout.tensor_bytes
    );
    let _ = writeln!(s);

    let _ = writeln!(s, "Structure (from GGUF metadata)");
    let _ = writeln!(
        s,
        "  blocks: {} = GDP {} + sparse-attention {}",
        cfg.n_layer,
        cfg.gdp_layers(),
        cfg.sparse_attention_layers()
    );
    let _ = writeln!(
        s,
        "  MoE layers: {} | experts per layer: {} | used per token: {} | shared: {}",
        cfg.moe_layers(),
        cfg.n_expert,
        cfg.n_expert_used,
        cfg.n_expert_shared
    );
    let _ = writeln!(
        s,
        "  expert path: {} -> {} -> {} | dense FFN layers: {} (hidden {}) | no-FFN layers: {}",
        cfg.moe_latent_size,
        widths(&cfg.expert_ff_widths()),
        cfg.moe_latent_size,
        cfg.dense_layers(),
        widths(&cfg.dense_ff_widths()),
        cfg.no_ffn_layers()
    );
    let _ = writeln!(
        s,
        "  embedding: {} | attention: {} heads x {} (K), {} (V) | sparse KV heads: 1",
        cfg.n_embd, cfg.n_head, cfg.key_length, cfg.value_length
    );
    let _ = writeln!(
        s,
        "  sparse layers: {:?} | indexer: {} x {} (top-k {}), one cached key row/layer",
        (0..cfg.n_layer)
            .filter(|&i| cfg.is_sparse(i))
            .collect::<Vec<_>>(),
        cfg.indexer_n_head,
        cfg.indexer_head_size,
        cfg.indexer_top_k
    );
    let _ = writeln!(
        s,
        "  GDP: {} groups x {} state, conv {} | hyper-connection streams: {}",
        cfg.ssm_group_count, cfg.ssm_state_size, cfg.ssm_conv_kernel, cfg.hyper_connections
    );
    let _ = writeln!(
        s,
        "  KV per token: F16 {} B, FP8 {} B | GDP state: {:.2} MiB (32 layers, FP16 state + conv tail)",
        cfg.kv_bytes_per_token(super::config::KvFormat::F16),
        cfg.kv_bytes_per_token(super::config::KvFormat::Fp8),
        gib(cfg.gdp_state_bytes()) * 1024.0
    );
    let _ = writeln!(s);

    let _ = writeln!(s, "File check (every byte of the main GGUF)");
    let _ = writeln!(s, "  {:<42} {:>14} {:>10} {:>9}", "item", "bytes", "MiB", "GiB");
    let _ = writeln!(s, "  {:<42} {:>14} {:>10} {:>9}", "-".repeat(42), "-".repeat(14), "-".repeat(10), "-".repeat(9));
    let _ = writeln!(
        s,
        "  {:<42} {:>14} {:>10} {:>9.2}",
        format!(
            "experts ({} x {})",
            cfg.moe_layers(),
            cfg.n_expert
        ),
        layout.expert_total_bytes,
        mib(layout.expert_total_bytes),
        gib(layout.expert_total_bytes)
    );
    let _ = writeln!(
        s,
        "  {:<42} {:>14} {:>10} {:>9.2}",
        "embedding (token_embd.weight, host RAM)",
        layout.embedding_bytes,
        mib(layout.embedding_bytes),
        gib(layout.embedding_bytes)
    );
    let _ = writeln!(
        s,
        "  {:<42} {:>14} {:>10} {:>9.2}",
        "trunk + output weights (raw tensors)",
        layout.trunk_bytes + layout.output_bytes,
        mib(layout.trunk_bytes + layout.output_bytes),
        gib(layout.trunk_bytes + layout.output_bytes)
    );
    let _ = writeln!(
        s,
        "  {:<42} {:>14} {:>10} {:>9.2}",
        "header, metadata, alignment padding",
        layout.metadata_bytes,
        mib(layout.metadata_bytes),
        gib(layout.metadata_bytes)
    );
    let _ = writeln!(
        s,
        "  {:<42} {:>14} {:>10} {:>9.2}",
        "total",
        layout.file_bytes,
        mib(layout.file_bytes),
        gib(layout.file_bytes)
    );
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
        "  VRAM weight row (other weights + file overhead): {} MiB; raw trunk+output is {} MiB, so the row is conservative by {} MiB of metadata.",
        plan.vram.other_weights_mib,
        mib(layout.trunk_bytes + layout.output_bytes),
        plan.vram.other_weights_mib.saturating_sub(mib(layout.trunk_bytes + layout.output_bytes))
    );
    let _ = writeln!(s);

    let _ = writeln!(s, "Expert map (absolute file offsets)");
    let _ = writeln!(
        s,
        "  {} experts: layer-major, expert-major | min {} B ({} KiB) | avg {} B ({:.2} MiB) | max {} B ({} KiB)",
        layout.expert_count(),
        layout.expert_min_bytes,
        layout.expert_min_bytes / 1024,
        layout.expert_total_bytes / layout.expert_count().max(1) as u64,
        layout.expert_total_bytes as f64 / layout.expert_count().max(1) as f64 / MIB as f64,
        layout.expert_max_bytes,
        layout.expert_max_bytes / 1024
    );
    let _ = writeln!(
        s,
        "  total mapped: {} B | expert tensor bytes: {} B | map check: {}",
        layout.expert_total_bytes,
        layout.expert_total_bytes,
        if plan.checks.expert_map_nonempty && plan.checks.expert_coverage_ok {
            "OK"
        } else {
            "FAILED"
        }
    );
    let _ = writeln!(
        s,
        "  each expert has two slices: ffn_up_exps (768 x 4096) and ffn_down_exps (4096 x 768); the map stores both offsets and sizes."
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
    let _ = writeln!(s, "  {:<52} {:>10} {:>9}", "-".repeat(52), "-".repeat(10), "-".repeat(9));
    let row = |name: &str, v: u64, out: &mut String| {
        let _ = writeln!(out, "  {:<52} {:>10} {:>9.2}", name, v, v as f64 / 1024.0);
    };
    row("card total", plan.vram.card_mib, &mut s);
    row(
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
    row("other weights + file overhead (always in VRAM)", plan.vram.other_weights_mib, &mut s);
    row("GDP state + rewind", plan.vram.gdp_mib, &mut s);
    row(
        &format!("MTP ({} resident experts, shared embedding/output)", plan.model.mtp_experts_resident),
        plan.vram.mtp_mib,
        &mut s,
    );
    row("workspace buffers", plan.vram.workspace_mib, &mut s);
    row(
        &format!(
            "KV ({}, {})",
            format_ctx(plan.inputs.context_tokens),
            plan.inputs.kv_format.as_str()
        ),
        plan.vram.kv_mib,
        &mut s,
    );
    row("main-model experts in VRAM (used)", plan.vram.expert_used_mib, &mut s);
    row("unused VRAM", plan.vram.unused_mib, &mut s);
    let rows = plan.vram.reserve_mib
        + plan.vram.other_weights_mib
        + plan.vram.gdp_mib
        + plan.vram.mtp_mib
        + plan.vram.workspace_mib
        + plan.vram.kv_mib
        + plan.vram.expert_used_mib
        + plan.vram.unused_mib;
    let _ = writeln!(s, "  {:<52} {:>10} {:>9.2}", "sum of rows", rows, rows as f64 / 1024.0);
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
        if plan.checks.vram_rows_ok { "OK" } else { "FAILED" },
        plan.vram.expert_capacity_mib,
        gib(layout.expert_total_bytes)
    );
    let _ = writeln!(
        s,
        "  note: GDP+rewind, MTP and workspace are design reserves."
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
        "  embedding: {:.2} GiB | RAM experts: {:.2} GiB | used: {:.2} GiB | available after: {:.2} GiB",
        plan.ram.embedding_gib, plan.ram.expert_gib, plan.ram.used_gib, plan.ram.available_after_gib
    );
    let _ = writeln!(
        s,
        "  note: the RAM cap counts experts only; the embedding is additional host RAM, so the 4 GiB guard is shared with embedding and other programs."
    );
    if plan.ram.cap_is_override && plan.ram.cap_exceeds_safe {
        let _ = writeln!(
            s,
            "  warning: --ram-experts is above the available-4GiB safe cap ({:.2} GiB)",
            plan.ram.safe_cap_gib
        );
    }
    if !plan.ram.within_available {
        let _ = writeln!(
            s,
            "  warning: embedding + RAM experts exceed available RAM"
        );
    }
    let _ = writeln!(s);

    let _ = writeln!(s, "Three-tier expert placement (approximately by average expert size)");
    let _ = writeln!(s, "  {:<8} {:>12} {:>12} {:>10}", "tier", "GiB", "experts", "note");
    let _ = writeln!(s, "  {:<8} {:>12} {:>12} {:>10}", "-".repeat(8), "-".repeat(12), "-".repeat(12), "-".repeat(10));
    let _ = writeln!(s, "  {:<8} {:>12.2} {:>12} {:>10}", "VRAM", plan.placement.vram_gib, plan.placement.vram_slots, "GPU");
    let _ = writeln!(s, "  {:<8} {:>12.2} {:>12} {:>10}", "RAM", plan.placement.ram_gib, plan.placement.ram_slots, "CPU/PCIe");
    let _ = writeln!(s, "  {:<8} {:>12.2} {:>12} {:>10}", "SSD", plan.placement.ssd_gib, plan.placement.ssd_slots, "read on use");
    let _ = writeln!(
        s,
        "  total experts: {:.2} GiB, {} experts, average {} B | slot sum: {} | placement-sum check: {}",
        plan.placement.expert_total_gib,
        plan.model.expert_count,
        plan.placement.average_expert_bytes,
        plan.placement.slots_total,
        if plan.checks.placement_sum_ok { "OK" } else { "FAILED" }
    );
    let _ = writeln!(
        s,
        "  slots are approximate: each tier's byte share is divided by the average expert size, with the remainder assigned by largest fractional share. Actual resident experts are chosen by the usage order in the warehouse."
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
    let _ = writeln!(s, "  expert map nonempty: {}", plan.checks.expert_map_nonempty);
    let _ = writeln!(s, "  expert coverage: {}", plan.checks.expert_coverage_ok);
    let _ = writeln!(s, "  placement sum: {}", plan.checks.placement_sum_ok);
    let _ = writeln!(s, "  VRAM rows: {}", plan.checks.vram_rows_ok);
    let _ = writeln!(s, "  VRAM fits without shortage: {}", plan.checks.vram_fits_without_shortage);
    let _ = writeln!(s, "  RAM within available: {}", plan.checks.ram_within_available);
    s
}

/// Short placement section embedded in `swik probe` and the startup report.
pub fn format_probe_section(layout: &NanoLayout, plan: &BudgetPlan) -> String {
    let cfg = &layout.config;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "Nano placement ({} {}): {} blocks = {} GDP + {} sparse; {} MoE layers x {} experts ({} used)",
        format_ctx(plan.inputs.context_tokens),
        plan.inputs.kv_format.as_str(),
        cfg.n_layer,
        cfg.gdp_layers(),
        cfg.sparse_attention_layers(),
        cfg.moe_layers(),
        cfg.n_expert,
        cfg.n_expert_used
    );
    let _ = writeln!(
        s,
        "  file {:.2} GiB = experts {:.2} + embedding {:.2} + other/file {:.2}; structure check: {}",
        gib(layout.file_bytes),
        gib(layout.expert_total_bytes),
        gib(layout.embedding_bytes),
        gib(layout.other_weights_file_bytes()),
        if plan.checks.file_sum_ok { "OK" } else { "FAILED" }
    );
    let _ = writeln!(
        s,
        "  VRAM {} MiB = reserve {} + other {} + GDP {} + MTP {} + workspace {} + KV {} + experts {} + unused {}",
        plan.vram.card_mib,
        plan.vram.reserve_mib,
        plan.vram.other_weights_mib,
        plan.vram.gdp_mib,
        plan.vram.mtp_mib,
        plan.vram.workspace_mib,
        plan.vram.kv_mib,
        plan.vram.expert_used_mib,
        plan.vram.unused_mib
    );
    let _ = writeln!(
        s,
        "  experts: VRAM {:.2} GiB (~{}), RAM {:.2} GiB (~{}), SSD {:.2} GiB (~{}) | slot total {} (approx by average size)",
        plan.placement.vram_gib,
        plan.placement.vram_slots,
        plan.placement.ram_gib,
        plan.placement.ram_slots,
        plan.placement.ssd_gib,
        plan.placement.ssd_slots,
        plan.placement.slots_total
    );
    let _ = writeln!(
        s,
        "  RAM available {:.2} / {:.2} GiB; embedding {:.2} + experts {:.2} = {:.2} GiB -> after {:.2} GiB | expert cap {:.2} GiB",
        plan.ram.available_gib,
        plan.ram.total_gib,
        plan.ram.embedding_gib,
        plan.ram.expert_gib,
        plan.ram.used_gib,
        plan.ram.available_after_gib,
        plan.ram.cap_gib
    );
    let _ = writeln!(
        s,
        "  note: GDP/MTP/workspace are design reserves; the RAM cap counts experts only and the embedding is extra host RAM."
    );
    if plan.advice.is_empty() {
        let _ = writeln!(s, "  advice: none");
    } else {
        for a in &plan.advice {
            let _ = writeln!(s, "  advice: {a}");
        }
    }
    s
}

pub fn format_compact(plan: &BudgetPlan) -> String {
    format!(
        "Nano placement ({} {}): VRAM {:.2} GiB (~{} experts), RAM {:.2} GiB (~{}), SSD {:.2} GiB (~{}) | expert cap VRAM {} MiB, RAM {:.2} GiB",
        format_ctx(plan.inputs.context_tokens),
        plan.inputs.kv_format.as_str(),
        plan.placement.vram_gib,
        plan.placement.vram_slots,
        plan.placement.ram_gib,
        plan.placement.ram_slots,
        plan.placement.ssd_gib,
        plan.placement.ssd_slots,
        plan.vram.expert_used_mib,
        plan.ram.cap_gib
    )
}
