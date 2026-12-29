//! Qwen4-35B-A3B (qwen4exp) tensor layout and placement model.
//!
//! Only metadata and tensor descriptors are read here; the model graph is not
//! executed.  The resulting [`Qwen4Layout`] feeds the same byte-based
//! VRAM/RAM/SSD budget used by storing experts in the warehouse.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;

use crate::gguf::{GgufFile, TensorInfo};
use crate::nano::budget::{BudgetModel, MIB};
use crate::nano::config::KvFormat;

pub const PLE_TABLE_TENSOR: &str = "per_layer_token_embd.weight";
pub const TOKEN_EMBEDDING_TENSOR: &str = "token_embd.weight";

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub architecture: String,
    /// Main-model blocks; excludes the nextn/MTP draft block.
    pub n_layer: usize,
    pub block_count_total: usize,
    pub nextn_predict_layers: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub expert_ffn_length: usize,
    pub shared_ffn_length: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_dt_rank: usize,
    pub ssm_inner_size: usize,
    pub hyper_connection_count: usize,
    pub hyper_connection_low_rank: usize,
    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub full_attention_interval: usize,
    pub compress_ratios: Vec<usize>,
    pub recurrent_layers: Vec<bool>,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_row_dim: usize,
    pub context_length: usize,
    pub vocab_size: usize,
}

impl Qwen4Config {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing `general.architecture` metadata".to_string())?;
        if arch != "qwen4exp" {
            return Err(format!(
                "unsupported architecture `{arch}` for the Qwen4 reader"
            ));
        }

        let block_count_total = get_usize(gguf, "qwen4exp.block_count")?;
        let nextn_predict_layers = optional_usize(gguf, "qwen4exp.nextn_predict_layers")?;
        if nextn_predict_layers >= block_count_total {
            return Err(format!(
                "qwen4exp nextn_predict_layers={nextn_predict_layers} leaves no main blocks of {block_count_total}"
            ));
        }
        let n_layer = block_count_total - nextn_predict_layers;

        let n_embd = get_usize(gguf, "qwen4exp.embedding_length")?;
        let n_head = get_usize(gguf, "qwen4exp.attention.head_count")?;
        let n_head_kv = get_usize(gguf, "qwen4exp.attention.head_count_kv")?;
        let key_length = get_usize(gguf, "qwen4exp.attention.key_length")?;
        let value_length = get_usize(gguf, "qwen4exp.attention.value_length")?;
        let n_expert = get_usize(gguf, "qwen4exp.expert_count")?;
        let n_expert_used = get_usize(gguf, "qwen4exp.expert_used_count")?;
        let expert_ffn_length = get_usize(gguf, "qwen4exp.expert_feed_forward_length")?;
        let shared_ffn_length = optional_usize(gguf, "qwen4exp.expert_shared_feed_forward_length")?;
        let ssm_conv_kernel = get_usize(gguf, "qwen4exp.ssm.conv_kernel")?;
        let ssm_state_size = get_usize(gguf, "qwen4exp.ssm.state_size")?;
        let ssm_group_count = get_usize(gguf, "qwen4exp.ssm.group_count")?;
        let ssm_dt_rank = get_usize(gguf, "qwen4exp.ssm.time_step_rank")?;
        let ssm_inner_size = get_usize(gguf, "qwen4exp.ssm.inner_size")?;
        let hyper_connection_count = get_usize(gguf, "qwen4exp.hyper_connection.count")?;
        let hyper_connection_low_rank = get_usize(gguf, "qwen4exp.hyper_connection.low_rank")?;
        let indexer_head_count = get_usize(gguf, "qwen4exp.attention.indexer.head_count")?;
        let indexer_key_length = get_usize(gguf, "qwen4exp.attention.indexer.key_length")?;
        let indexer_top_k = get_usize(gguf, "qwen4exp.attention.indexer.top_k")?;
        let full_attention_interval = optional_usize(gguf, "qwen4exp.full_attention_interval")?;
        let context_length = get_usize(gguf, "qwen4exp.context_length")?;

        let mut recurrent_layers = gguf.get_bool_array("qwen4exp.attention.recurrent_layers")?;
        if recurrent_layers.len() < n_layer {
            return Err(format!(
                "qwen4exp.attention.recurrent_layers has {} entries, expected at least {n_layer}",
                recurrent_layers.len()
            ));
        }
        recurrent_layers.truncate(n_layer);

        let mut compress_ratios = match gguf.metadata.get("qwen4exp.attention.compress_ratios") {
            Some(v) => v
                .as_array()
                .ok_or_else(|| "qwen4exp.attention.compress_ratios is not an array".to_string())?
                .iter()
                .map(|x| {
                    x.as_usize()
                        .ok_or_else(|| "invalid compress ratio".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?,
            None => vec![0; n_layer],
        };
        if compress_ratios.len() < n_layer {
            return Err(format!(
                "qwen4exp.attention.compress_ratios has {} entries, expected at least {n_layer}",
                compress_ratios.len()
            ));
        }
        compress_ratios.truncate(n_layer);

        let mut ple_layers = match gguf.metadata.get("qwen4exp.ple.layers") {
            Some(v) => v
                .as_array()
                .ok_or_else(|| "qwen4exp.ple.layers is not an array".to_string())?
                .iter()
                .map(|x| x.as_usize().ok_or_else(|| "invalid PLE layer".to_string()))
                .collect::<Result<Vec<_>, _>>()?,
            None => Vec::new(),
        };
        ple_layers.retain(|&il| il < n_layer);

        let ple_ngram_size = optional_usize(gguf, "qwen4exp.ple.ngram_size")?;
        let ple_heads_per_ngram = optional_usize(gguf, "qwen4exp.ple.heads_per_ngram")?;
        let ple_conv_kernel = optional_usize(gguf, "qwen4exp.ple.conv_kernel")?;
        let ple_row_dim = optional_usize(gguf, "qwen4exp.embedding_length_per_layer_input")?;
        let vocab_size = gguf
            .tensors
            .get(TOKEN_EMBEDDING_TENSOR)
            .and_then(|t| t.dims.get(1).copied())
            .unwrap_or(0);

        if n_layer == 0
            || n_embd == 0
            || n_head == 0
            || n_head_kv == 0
            || key_length == 0
            || value_length == 0
        {
            return Err("Qwen4 config has a zero block/embedding/head dimension".to_string());
        }
        if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert {
            return Err(format!(
                "invalid Qwen4 expert counts: expert_count={n_expert}, expert_used_count={n_expert_used}"
            ));
        }
        if expert_ffn_length == 0 {
            return Err("qwen4exp.expert_feed_forward_length must be > 0".to_string());
        }
        if ssm_group_count == 0 || ssm_state_size == 0 || ssm_inner_size == 0 {
            return Err("invalid Qwen4 Gated DeltaNet dimensions".to_string());
        }
        if indexer_head_count == 0 || indexer_key_length == 0 || indexer_top_k == 0 {
            return Err("invalid Qwen4 QSA indexer dimensions".to_string());
        }
        if !recurrent_layers.iter().any(|&r| r) || recurrent_layers.iter().all(|&r| r) {
            return Err("Qwen4 must have both recurrent and full-attention layers".to_string());
        }

        Ok(Self {
            architecture: arch.to_string(),
            n_layer,
            block_count_total,
            nextn_predict_layers,
            n_embd,
            n_head,
            n_head_kv,
            key_length,
            value_length,
            n_expert,
            n_expert_used,
            n_expert_shared: 1,
            expert_ffn_length,
            shared_ffn_length,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_dt_rank,
            ssm_inner_size,
            hyper_connection_count,
            hyper_connection_low_rank,
            indexer_head_count,
            indexer_key_length,
            indexer_top_k,
            full_attention_interval,
            compress_ratios,
            recurrent_layers,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_row_dim,
            context_length,
            vocab_size,
        })
    }

    pub fn recurrent_layer_count(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&r| r).count()
    }

    pub fn attention_layer_count(&self) -> usize {
        self.n_layer - self.recurrent_layer_count()
    }

    pub fn attention_layers(&self) -> Vec<usize> {
        (0..self.n_layer)
            .filter(|&i| !self.recurrent_layers[i])
            .collect()
    }

    /// QSA caches the raw indexer key and, when compressed, one pooled key beside it.
    pub fn indexer_cache_rows(&self, layer: usize) -> u64 {
        if self.compress_ratios.get(layer).copied().unwrap_or(0) > 0 {
            2
        } else {
            1
        }
    }

    /// Design estimate for the per-token KV and indexer cache footprint.
    ///
    /// This counts the two KV heads and both key/value vectors of each full
    /// attention layer, plus the raw and pooled indexer key rows.  The real
    /// cache type can be FP16 or FP8, so the element size comes from `format`.
    pub fn kv_bytes_per_token(&self, format: KvFormat) -> u64 {
        let mut elements = 0u64;
        for il in 0..self.n_layer {
            if !self.recurrent_layers[il] {
                elements +=
                    self.n_head_kv as u64 * (self.key_length as u64 + self.value_length as u64);
                elements += self.indexer_key_length as u64 * self.indexer_cache_rows(il);
            }
        }
        elements * format.bytes_per_element()
    }

    /// F32 Gated DeltaNet state plus the convolution tail for every recurrent layer.
    pub fn gdn_state_bytes(&self) -> u64 {
        let conv_tail = (self.ssm_conv_kernel.saturating_sub(1) as u64)
            * (self.ssm_inner_size as u64
                + 2 * self.ssm_group_count as u64 * self.ssm_state_size as u64);
        let state = self.ssm_state_size as u64 * self.ssm_inner_size as u64;
        (conv_tail + state) * 4 * self.recurrent_layer_count() as u64
    }

    pub fn gdn_state_budget_mib(&self) -> u64 {
        self.gdn_state_bytes().div_ceil(MIB)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CategoryRow {
    pub name: String,
    pub tensors: usize,
    pub bytes: u64,
}

#[derive(Debug, Clone)]
pub struct Qwen4Layout {
    pub config: Qwen4Config,
    pub main_path: String,
    pub ple_path: Option<String>,
    /// Actual size of the main GGUF on disk.
    pub actual_main_file_bytes: u64,
    /// Actual size of the optional PLE table GGUF.
    pub actual_ple_file_bytes: u64,
    /// Plan file size: main file minus the excluded MTP payload, plus the PLE file.
    pub file_bytes: u64,
    pub mtp_tensor_bytes: u64,
    pub mtp_tensor_count: usize,
    pub included_tensor_bytes: u64,
    pub token_embedding_bytes: u64,
    pub ple_table_bytes: u64,
    pub ple_table_present: bool,
    pub embedding_bytes: u64,
    pub expert_total_bytes: u64,
    pub expert_count: usize,
    pub expert_min_bytes: u64,
    pub expert_max_bytes: u64,
    pub expert_layer_bytes: Vec<u64>,
    pub other_weights_file_bytes: u64,
    pub categories: Vec<CategoryRow>,
}

impl Qwen4Layout {
    pub fn open(main: &Path, ple: Option<&Path>) -> Result<Self, String> {
        let gguf = GgufFile::open(main)?;
        let ple_gguf = match ple {
            Some(path) => Some((path, GgufFile::open(path)?)),
            None => None,
        };
        Self::from_gguf(
            main,
            &gguf,
            ple_gguf.as_ref().map(|(path, gguf)| (*path, gguf)),
        )
    }

    pub fn from_gguf(
        main: &Path,
        gguf: &GgufFile,
        ple_gguf: Option<(&Path, &GgufFile)>,
    ) -> Result<Self, String> {
        let cfg = Qwen4Config::from_gguf(gguf)?;

        let main_has_ple = gguf.tensors.contains_key(PLE_TABLE_TENSOR);
        let ple_file = match ple_gguf {
            Some((path, ple)) => {
                if !ple.tensors.contains_key(PLE_TABLE_TENSOR) {
                    return Err(format!(
                        "PLE file {} does not contain {PLE_TABLE_TENSOR}",
                        path.display()
                    ));
                }
                if ple.tensors.len() != 1 {
                    return Err(format!(
                        "PLE file {} has {} tensors; expected only {PLE_TABLE_TENSOR}",
                        path.display(),
                        ple.tensors.len()
                    ));
                }
                if main_has_ple {
                    return Err(
                        "the main file already contains per_layer_token_embd.weight; do not pass --ple"
                            .to_string(),
                    );
                }
                Some(ple)
            }
            None => None,
        };

        let actual_main_file_bytes = gguf.file_len();
        if actual_main_file_bytes == 0 {
            return Err("main Qwen4 file is empty".to_string());
        }
        let actual_ple_file_bytes = ple_file.map(|p| p.file_len()).unwrap_or(0);

        let mut token_embedding_bytes = 0u64;
        let mut ple_table_bytes = 0u64;
        let mut ple_table_present = false;
        let mut expert_total_bytes = 0u64;
        let mut expert_min_bytes = u64::MAX;
        let mut expert_max_bytes = 0u64;
        let mut expert_layer_bytes = vec![0u64; cfg.n_layer];
        let mut mtp_tensor_bytes = 0u64;
        let mut mtp_tensor_count = 0usize;
        let mut included_tensor_bytes = 0u64;
        let mut category_map: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();

        for name in &gguf.tensor_order {
            let tensor = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("missing tensor descriptor: {name}"))?;
            let bytes = tensor_size(tensor)?;

            if let Some(il) = block_layer(name) {
                if il >= cfg.n_layer {
                    mtp_tensor_bytes = mtp_tensor_bytes
                        .checked_add(bytes)
                        .ok_or_else(|| "MTP tensor byte sum overflow".to_string())?;
                    mtp_tensor_count += 1;
                    continue;
                }
            }

            if name == TOKEN_EMBEDDING_TENSOR {
                token_embedding_bytes = bytes;
                included_tensor_bytes = included_tensor_bytes
                    .checked_add(bytes)
                    .ok_or_else(|| "tensor byte sum overflow".to_string())?;
                add_category(&mut category_map, "token embedding (host RAM)", bytes);
                continue;
            }
            if name == PLE_TABLE_TENSOR {
                ple_table_bytes = bytes;
                ple_table_present = true;
                included_tensor_bytes = included_tensor_bytes
                    .checked_add(bytes)
                    .ok_or_else(|| "tensor byte sum overflow".to_string())?;
                add_category(&mut category_map, "PLE table (host RAM)", bytes);
                continue;
            }

            if let Some(il) = block_layer(name) {
                if expert_part(name).is_some() {
                    expert_layer_bytes[il] = expert_layer_bytes[il]
                        .checked_add(bytes)
                        .ok_or_else(|| "expert layer byte sum overflow".to_string())?;
                    expert_total_bytes = expert_total_bytes
                        .checked_add(bytes)
                        .ok_or_else(|| "expert tensor byte sum overflow".to_string())?;
                    included_tensor_bytes = included_tensor_bytes
                        .checked_add(bytes)
                        .ok_or_else(|| "tensor byte sum overflow".to_string())?;
                    add_category(&mut category_map, "main experts", bytes);
                    continue;
                }
            }

            included_tensor_bytes = included_tensor_bytes
                .checked_add(bytes)
                .ok_or_else(|| "tensor byte sum overflow".to_string())?;
            let category = classify_main_tensor(name);
            add_category(&mut category_map, category, bytes);
        }

        if let Some(ple) = ple_file {
            if let Some(tensor) = ple.tensors.get(PLE_TABLE_TENSOR) {
                let bytes = tensor_size(tensor)?;
                ple_table_bytes = bytes;
                ple_table_present = true;
                included_tensor_bytes = included_tensor_bytes
                    .checked_add(bytes)
                    .ok_or_else(|| "tensor byte sum overflow".to_string())?;
                add_category(&mut category_map, "PLE table (host RAM)", bytes);
            } else {
                return Err(format!("PLE file is missing {PLE_TABLE_TENSOR}"));
            }
        }

        if token_embedding_bytes == 0 {
            return Err(format!(
                "Qwen4 main file is missing {TOKEN_EMBEDDING_TENSOR}"
            ));
        }
        for (il, &bytes) in expert_layer_bytes.iter().enumerate() {
            if bytes == 0 {
                return Err(format!(
                    "Qwen4 layer {il} is missing gate/up/down expert tensors"
                ));
            }
            let per_expert = bytes / cfg.n_expert as u64;
            expert_min_bytes = expert_min_bytes.min(per_expert);
            expert_max_bytes = expert_max_bytes.max(per_expert);
        }
        let expert_count = cfg.n_layer * cfg.n_expert;
        if expert_count == 0 || expert_total_bytes == 0 {
            return Err("Qwen4 file has no main-model expert tensors".to_string());
        }

        let embedding_bytes = token_embedding_bytes
            .checked_add(ple_table_bytes)
            .ok_or_else(|| "embedding byte sum overflow".to_string())?;
        let plan_file_bytes = actual_main_file_bytes
            .checked_sub(mtp_tensor_bytes)
            .ok_or_else(|| "MTP tensor bytes exceed main file size".to_string())?
            .checked_add(actual_ple_file_bytes)
            .ok_or_else(|| "plan file size overflow".to_string())?;
        let known_bytes = embedding_bytes
            .checked_add(expert_total_bytes)
            .ok_or_else(|| "known byte sum overflow".to_string())?;
        let other_weights_file_bytes =
            plan_file_bytes.checked_sub(known_bytes).ok_or_else(|| {
                "Qwen4 tensor bytes exceed the plan file size; check the split files".to_string()
            })?;

        let categories = category_map
            .into_iter()
            .map(|(name, (tensors, bytes))| CategoryRow {
                name: name.to_string(),
                tensors,
                bytes,
            })
            .collect();

        Ok(Self {
            config: cfg,
            main_path: main.display().to_string(),
            ple_path: ple_gguf.map(|(path, _)| path.display().to_string()),
            actual_main_file_bytes,
            actual_ple_file_bytes,
            file_bytes: plan_file_bytes,
            mtp_tensor_bytes,
            mtp_tensor_count,
            included_tensor_bytes,
            token_embedding_bytes,
            ple_table_bytes,
            ple_table_present,
            embedding_bytes,
            expert_total_bytes,
            expert_count,
            expert_min_bytes,
            expert_max_bytes,
            expert_layer_bytes,
            other_weights_file_bytes,
            categories,
        })
    }

    pub fn average_expert_bytes(&self) -> u64 {
        self.expert_total_bytes / self.expert_count.max(1) as u64
    }

    pub fn overhead_bytes(&self) -> u64 {
        self.file_bytes.saturating_sub(self.included_tensor_bytes)
    }

    pub fn to_budget_model(&self) -> BudgetModel {
        let cfg = &self.config;
        BudgetModel {
            file_bytes: self.file_bytes,
            embedding_bytes: self.embedding_bytes,
            other_weights_file_bytes: self.other_weights_file_bytes,
            expert_total_bytes: self.expert_total_bytes,
            expert_count: self.expert_count,
            kv_bytes_per_token_f16: cfg.kv_bytes_per_token(KvFormat::F16),
            kv_bytes_per_token_fp8: cfg.kv_bytes_per_token(KvFormat::Fp8),
            max_context_tokens: cfg.context_length,
            gdp_state_bytes: cfg.gdn_state_bytes(),
            gdp_budget_mib: cfg.gdn_state_budget_mib(),
            mtp_budget_mib: 0,
            mtp_experts_resident: 0,
            workspace_budget_mib: crate::nano::budget::WORKSPACE_BUDGET_MIB,
            host_weights_in_ram_cap: true,
        }
    }
}

pub fn block_layer(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, _) = rest.split_once('.')?;
    layer.parse().ok()
}

fn expert_part(name: &str) -> Option<()> {
    if name.ends_with(".ffn_gate_exps.weight") {
        Some(())
    } else if name.ends_with(".ffn_up_exps.weight") {
        Some(())
    } else if name.ends_with(".ffn_down_exps.weight") {
        Some(())
    } else {
        None
    }
}

fn classify_main_tensor(name: &str) -> &'static str {
    if name == "output.weight" || name.starts_with("output_hc_") {
        "output head + hyper-connection output"
    } else if name.contains(".ffn_gate_inp_shexp.") {
        "shared expert router"
    } else if name.contains(".ffn_gate_inp.") {
        "router"
    } else if name.contains(".ffn_gate_shexp.")
        || name.contains(".ffn_up_shexp.")
        || name.contains(".ffn_down_shexp.")
    {
        "shared expert"
    } else if name.contains(".ssm_") {
        "Gated DeltaNet"
    } else if name.contains(".indexer.") {
        "QSA indexer"
    } else if name.contains(".ple_") {
        "PLE layer weights"
    } else if name.contains(".hc_") {
        "hyper-connections"
    } else if name.contains(".attn_") {
        "attention"
    } else {
        "other main weights"
    }
}

fn add_category(map: &mut BTreeMap<&'static str, (usize, u64)>, name: &'static str, bytes: u64) {
    let entry = map.entry(name).or_insert((0, 0));
    entry.0 += 1;
    entry.1 = entry.1.saturating_add(bytes);
}

fn tensor_size(t: &TensorInfo) -> Result<u64, String> {
    let size = t.byte_size() as u64;
    if size == 0 {
        return Err(format!("tensor {} has zero bytes", t.name));
    }
    Ok(size)
}

fn get_usize(gguf: &GgufFile, key: &str) -> Result<usize, String> {
    gguf.metadata
        .get(key)
        .and_then(|v| v.as_usize())
        .ok_or_else(|| format!("missing or invalid usize metadata key: {key}"))
}

fn optional_usize(gguf: &GgufFile, key: &str) -> Result<usize, String> {
    match gguf.metadata.get(key) {
        Some(v) => v
            .as_usize()
            .ok_or_else(|| format!("invalid usize metadata key: {key}")),
        None => Ok(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_reference_numbers_are_consistent() {
        // Values from the prepared qwen4exp metadata and tensor descriptors.
        let cfg = Qwen4Config {
            architecture: "qwen4exp".to_string(),
            n_layer: 40,
            block_count_total: 40,
            nextn_predict_layers: 0,
            n_embd: 2048,
            n_head: 16,
            n_head_kv: 2,
            key_length: 256,
            value_length: 256,
            n_expert: 256,
            n_expert_used: 8,
            n_expert_shared: 1,
            expert_ffn_length: 512,
            shared_ffn_length: 512,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_dt_rank: 32,
            ssm_inner_size: 4096,
            hyper_connection_count: 4,
            hyper_connection_low_rank: 256,
            indexer_head_count: 4,
            indexer_key_length: 128,
            indexer_top_k: 2048,
            full_attention_interval: 4,
            compress_ratios: (0..40).map(|i| if i % 4 == 3 { 4 } else { 0 }).collect(),
            recurrent_layers: (0..40).map(|i| i % 4 != 3).collect(),
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 8,
            ple_conv_kernel: 4,
            ple_row_dim: 128,
            context_length: 1_048_576,
            vocab_size: 248_320,
        };
        assert_eq!(cfg.recurrent_layer_count(), 30);
        assert_eq!(cfg.attention_layer_count(), 10);
        assert_eq!(cfg.kv_bytes_per_token(KvFormat::F16), 25_600);
        assert_eq!(cfg.kv_bytes_per_token(KvFormat::Fp8), 12_800);
        assert_eq!(cfg.gdn_state_bytes(), 65_863_680);
        assert_eq!(cfg.gdn_state_budget_mib(), 63);
    }
}
