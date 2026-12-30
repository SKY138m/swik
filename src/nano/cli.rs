//! `swik budget`: read a NemoChonk or Qwen4 GGUF and print its placement budget.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde_json::json;

use super::budget::{
    BudgetModel, BudgetPlan, BudgetRequest, GIB, DEFAULT_CONTEXT_TOKENS,
    DEFAULT_VRAM_RESERVE_MIB,
};
use super::config::KvFormat;
use super::layout::NanoLayout;
use super::report::format_plan;

fn usage() -> &'static str {
    r#"swik budget: read a NemoChonk or Qwen4 GGUF and show its VRAM/RAM/SSD placement budget

Usage:
  swik budget -m <model.gguf> [--ple <ple.gguf>] [options]

Options:
  -m, --model <path>          Main GGUF (NemoChonk, or qwen4exp without MTP)
  --ple <path>                Qwen4 per-layer embedding table GGUF (the second
                              split file); host RAM, optional for a prepared
                              trunk that omits the table
  --vram-gib <GiB>            Assume this much VRAM instead of querying the GPU
  --vram-mib <MiB>            Assume this exact usable VRAM instead of querying the GPU
  --ram-gib <GiB>             Assume this much total RAM; available RAM defaults to it
  --available-ram-gib <GiB>   Assume this much currently available RAM
  --vram-reserve <MiB>        Headroom kept free (default: 900 = 500 desktop + 400 driver)
  --ram-experts <GiB>         Override the RAM expert cap (default: min(
                              half RAM, available-4GiB, expert total))
  --ctx <n|32k|262k|1m>       Context length in tokens (default: 32768)
  --kv <f16|fp8>              KV storage format (default: fp8, qwen4exp f16)
  --expert-map <path>         Write all (layer, expert) file offsets as TSV
  --json                      Print the complete plan as JSON
  --device <id>               HIP GPU device for the actual VRAM query (default: 0)
  -h, --help                  Show this help

The expert map has one row per (layer, expert).  For NemoChonk each expert has
an up and a down slice, so both absolute file offsets and both sizes are
written.  Qwen4 experts have gate, up and down matrices; the map is not
written for qwen4exp.
The placement slot counts are approximate and use the average expert size."#
}

pub fn run(args: &[String]) -> i32 {
    match run_inner(args) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            2
        }
    }
}

fn run_inner(args: &[String]) -> Result<(), String> {
    let mut model: Option<PathBuf> = None;
    let mut vram_gib: Option<f64> = None;
    let mut vram_mib: Option<u64> = None;
    let mut ram_gib: Option<f64> = None;
    let mut available_ram_gib: Option<f64> = None;
    let mut vram_reserve_mib: Option<u64> = None;
    let mut ram_experts_gib: Option<f64> = None;
    let mut context_tokens: Option<usize> = None;
    let mut kv_format: Option<KvFormat> = None;
    let mut expert_map: Option<PathBuf> = None;
    let mut ple: Option<PathBuf> = None;
    let mut json = false;
    let mut device = 0i32;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let mut next = |name: &str| -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match arg {
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            "-m" | "--model" => model = Some(PathBuf::from(next(arg)?)),
            "--vram-gib" => vram_gib = Some(parse_positive_f64(&next(arg)?, "--vram-gib")?),
            "--vram-mib" => {
                let raw = next(arg)?;
                let v: u64 = raw
                    .parse()
                    .map_err(|_| format!("invalid value for --vram-mib: {raw}"))?;
                if v == 0 {
                    return Err("--vram-mib must be > 0".to_string());
                }
                vram_mib = Some(v);
            }
            "--ram-gib" => ram_gib = Some(parse_positive_f64(&next(arg)?, "--ram-gib")?),
            "--available-ram-gib" => {
                available_ram_gib = Some(parse_positive_f64(&next(arg)?, "--available-ram-gib")?)
            }
            "--vram-reserve" => {
                let raw = next(arg)?;
                vram_reserve_mib = Some(
                    raw.parse::<u64>()
                        .map_err(|_| format!("invalid value for --vram-reserve: {raw} (MiB)"))?,
                );
            }
            "--ram-experts" => {
                let raw = next(arg)?;
                let v: f64 = raw
                    .parse()
                    .map_err(|_| format!("invalid value for --ram-experts: {raw} (GiB)"))?;
                if !v.is_finite() || v < 0.0 {
                    return Err("--ram-experts must be >= 0".to_string());
                }
                ram_experts_gib = Some(v);
            }
            "--ctx" | "--ctx-size" | "-c" => context_tokens = Some(parse_ctx(&next(arg)?)?),
            "--kv" | "--kv-format" => kv_format = Some(KvFormat::parse(&next(arg)?)?),
            "--expert-map" => expert_map = Some(PathBuf::from(next(arg)?)),
            "--ple" => ple = Some(PathBuf::from(next(arg)?)),
            "--json" => json = true,
            "--device" => {
                let raw = next(arg)?;
                device = raw
                    .parse::<i32>()
                    .map_err(|_| format!("invalid value for --device: {raw}"))?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let model = model.ok_or("missing required -m/--model <path.gguf>")?;
    let path_string = model.display().to_string();
    let gguf = crate::gguf::GgufFile::open(&model)?;
    let architecture = gguf
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let actual_ram = read_ram_info();
    let ram_total_bytes = match ram_gib {
        Some(v) => gib_to_bytes(v),
        None => actual_ram.total_bytes,
    };
    let ram_available_bytes = match available_ram_gib {
        Some(v) => {
            if v > ram_total_bytes as f64 / GIB as f64 {
                return Err(format!(
                    "--available-ram-gib {v} exceeds total RAM {:.2} GiB",
                    ram_total_bytes as f64 / GIB as f64
                ));
            }
            gib_to_bytes(v)
        }
        None => {
            if ram_gib.is_some() {
                ram_total_bytes
            } else {
                actual_ram.available_bytes.min(actual_ram.total_bytes)
            }
        }
    };
    if ram_total_bytes == 0 {
        return Err("could not read total RAM; pass --ram-gib".to_string());
    }

    if vram_gib.is_some() && vram_mib.is_some() {
        return Err("use only one of --vram-gib and --vram-mib".to_string());
    }
    let vram_total_bytes = match (vram_gib, vram_mib) {
        (Some(v), _) => gib_to_bytes(v),
        (_, Some(v)) => v * super::budget::MIB,
        _ => actual_vram_bytes(device)?,
    };
    let vram_reserve_mib = vram_reserve_mib.unwrap_or(DEFAULT_VRAM_RESERVE_MIB);
    let context_tokens = context_tokens.unwrap_or(DEFAULT_CONTEXT_TOKENS);
    let kv_format = kv_format.unwrap_or(if architecture == "qwen4exp" {
        KvFormat::F16
    } else {
        KvFormat::default()
    });
    let ram_override = ram_experts_gib.map(gib_to_bytes);

    if architecture == "qwen4exp" {
        if expert_map.is_some() {
            return Err("--expert-map is not implemented for qwen4exp models".to_string());
        }
        return crate::qwen4::budget::run(crate::qwen4::budget::Qwen4BudgetArgs {
            model: &model,
            gguf: &gguf,
            ple: ple.as_deref(),
            vram_total_bytes,
            ram_total_bytes,
            ram_available_bytes,
            vram_reserve_mib,
            ram_experts_override_bytes: ram_override,
            context_tokens,
            kv_format,
            json,
        });
    }
    if architecture != "nemochonk" {
        return Err(format!(
            "unsupported architecture `{architecture}` for `swik budget` (expected nemochonk or qwen4exp)"
        ));
    }
    if ple.is_some() {
        return Err("--ple is only valid for qwen4exp models".to_string());
    }
    let layout = NanoLayout::from_gguf(&gguf)?;

    let request = BudgetRequest {
        vram_total_bytes,
        vram_reserve_mib,
        ram_total_bytes,
        ram_available_bytes,
        ram_experts_override_bytes: ram_override,
        context_tokens,
        kv_format,
    };
    let plan = BudgetPlan::new(BudgetModel::from_layout(&layout), &request)?;

    if let Some(ref map_path) = expert_map {
        write_expert_map(&layout, map_path)?;
    }

    if json {
        let mut value = serde_json::to_value(&plan)
            .map_err(|e| format!("serialize budget plan: {e}"))?;
        value["model_path"] = json!(path_string);
        value["architecture"] = json!("nemochonk");
        let cfg = &layout.config;
        value["structure"] = json!({
            "blocks": cfg.n_layer,
            "gdp_layers": cfg.gdp_layers(),
            "sparse_attention_layers": cfg.sparse_attention_layers(),
            "moe_layers": cfg.moe_layers(),
            "dense_layers": cfg.dense_layers(),
            "no_ffn_layers": cfg.no_ffn_layers(),
            "experts_per_layer": cfg.n_expert,
            "experts_used": cfg.n_expert_used,
            "shared_experts": cfg.n_expert_shared,
            "moe_latent_size": cfg.moe_latent_size,
            "expert_hidden_sizes": cfg.expert_ff_widths(),
            "dense_hidden_sizes": cfg.dense_ff_widths(),
            "embedding_length": cfg.n_embd,
            "vocab_size": cfg.n_vocab,
            "attention_heads": cfg.n_head,
            "key_length": cfg.key_length,
            "value_length": cfg.value_length,
            "indexer_heads": cfg.indexer_n_head,
            "indexer_key_length": cfg.indexer_head_size,
            "indexer_top_k": cfg.indexer_top_k,
            "gdp_groups": cfg.ssm_group_count,
            "gdp_state_size": cfg.ssm_state_size,
            "hyper_connections": cfg.hyper_connections,
            "context_limit": cfg.context_length,
        });
        value["file"] = json!({
            "file_bytes": layout.file_bytes,
            "tensor_bytes": layout.tensor_bytes,
            "expert_bytes": layout.expert_total_bytes,
            "embedding_bytes": layout.embedding_bytes,
            "trunk_bytes": layout.trunk_bytes,
            "output_bytes": layout.output_bytes,
            "metadata_bytes": layout.metadata_bytes,
            "other_weights_file_bytes": layout.other_weights_file_bytes(),
            "sum_ok": plan.checks.file_sum_ok,
        });
        value["expert_map"] = json!({
            "entries": layout.expert_count(),
            "min_bytes": layout.expert_min_bytes,
            "average_bytes": layout.expert_total_bytes / layout.expert_count().max(1) as u64,
            "max_bytes": layout.expert_max_bytes,
            "total_bytes": layout.expert_total_bytes,
            "tsv": expert_map.as_ref().map(|p| p.display().to_string()),
        });
        value["design_reserves"] = json!({
            "gdp_mib": plan.vram.gdp_mib,
            "mtp_mib": plan.vram.mtp_mib,
            "workspace_mib": plan.vram.workspace_mib,
            "note": "GDP+rewind, MTP and workspace are design reserves.",
        });
        value["ram_note"] = json!(
            "The RAM expert cap counts experts only; the embedding is additional host RAM, so the 4 GiB guard is shared with embedding and other programs."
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

fn parse_positive_f64(raw: &str, name: &str) -> Result<f64, String> {
    let v: f64 = raw
        .parse()
        .map_err(|_| format!("invalid value for {name}: {raw}"))?;
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("{name} must be > 0"));
    }
    Ok(v)
}

fn gib_to_bytes(gib: f64) -> u64 {
    (gib * GIB as f64) as u64
}

fn parse_ctx(raw: &str) -> Result<usize, String> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return Err("empty context length".to_string());
    }
    let (digits, mult) = if let Some(n) = s.strip_suffix('k') {
        (n, 1024u64)
    } else if let Some(n) = s.strip_suffix('m') {
        (n, 1024u64 * 1024)
    } else {
        (s.as_str(), 1u64)
    };
    let n: u64 = digits
        .parse()
        .map_err(|_| format!("invalid context length: {raw}"))?;
    if n == 0 {
        return Err("context length must be > 0".to_string());
    }
    // The release documents call 256 Ki (262,144) tokens "262K"; accept that
    // shorthand as well as the literal 256k spelling.
    let tokens = if s == "262k" {
        262_144
    } else {
        n.checked_mul(mult)
            .ok_or_else(|| "context length overflow".to_string())?
    };
    usize::try_from(tokens).map_err(|_| "context length does not fit usize".to_string())
}

fn write_expert_map(layout: &NanoLayout, path: &Path) -> Result<(), String> {
    let file = File::create(path)
        .map_err(|e| format!("failed to create expert map {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "layer\texpert\tup_offset\tup_bytes\tdown_offset\tdown_bytes\ttotal_bytes"
    )
    .map_err(|e| format!("write expert map: {e}"))?;
    for e in &layout.experts {
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            e.layer,
            e.expert,
            e.up_offset,
            e.up_bytes,
            e.down_offset,
            e.down_bytes,
            e.total_bytes()
        )
        .map_err(|e| format!("write expert map: {e}"))?;
    }
    w.flush()
        .map_err(|e| format!("flush expert map {}: {e}", path.display()))?;
    Ok(())
}

fn read_ram_info() -> crate::platform::MemoryInfo {
    crate::platform::memory_info()
}

fn actual_vram_bytes(device: i32) -> Result<u64, String> {
    #[cfg(feature = "hip")]
    {
        let info = crate::probe::gpu::gpu_info(device).map_err(|e| {
            format!("could not query GPU VRAM ({e}); pass --vram-gib to run without a GPU")
        })?;
        if info.vram_bytes == 0 {
            return Err("GPU reported zero VRAM; pass --vram-gib".to_string());
        }
        Ok(info.vram_bytes)
    }
    #[cfg(not(feature = "hip"))]
    {
        let _ = device;
        Err("this build has no GPU support; pass --vram-gib".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_parser_uses_documented_shorthand() {
        assert_eq!(parse_ctx("32768").unwrap(), 32_768);
        assert_eq!(parse_ctx("32k").unwrap(), 32_768);
        assert_eq!(parse_ctx("262k").unwrap(), 262_144);
        assert_eq!(parse_ctx("256k").unwrap(), 262_144);
        assert_eq!(parse_ctx("1m").unwrap(), 1_048_576);
        assert!(parse_ctx("0").is_err());
        assert!(parse_ctx("abc").is_err());
    }
}
