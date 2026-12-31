//! NemoChonk tensor layout, validation, and the per-expert file map.

use std::collections::HashMap;
use std::path::Path;

use crate::gguf::{GgufFile, TensorInfo};

use super::config::{NanoConfig, GDP_HOUSEHOLDER_COUNT};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub dims: Vec<usize>,
}

impl TensorSpec {
    fn new(name: impl Into<String>, dims: impl Into<Vec<usize>>) -> Self {
        Self {
            name: name.into(),
            dims: dims.into(),
        }
    }
}

/// The complete tensor set of a trunk NemoChonk block.
///
/// The MTP draft layer has different tensors and lives in a separate GGUF, so
/// this list intentionally covers the trunk only.
pub fn expected_tensor_specs(cfg: &NanoConfig) -> Vec<TensorSpec> {
    let mut v = Vec::new();
    let s = cfg.hyper_connections;
    let e = cfg.n_embd;
    let vocab = cfg.n_vocab;
    v.push(TensorSpec::new("token_embd.weight", vec![e, vocab]));
    v.push(TensorSpec::new("output.weight", vec![e, vocab]));
    v.push(TensorSpec::new("output_norm.weight", vec![e]));
    v.push(TensorSpec::new("hc_head_read.weight", vec![s]));

    for il in 0..cfg.n_layer {
        let p = format!("blk.{il}.");
        v.push(TensorSpec::new(format!("{p}attn_norm.weight"), vec![e]));
        v.push(TensorSpec::new(format!("{p}hc_attn_read.weight"), vec![s]));
        v.push(TensorSpec::new(format!("{p}hc_attn_write.weight"), vec![s]));
        v.push(TensorSpec::new(
            format!("{p}hc_attn_mix.weight"),
            vec![s, s],
        ));

        if cfg.is_gdp(il) {
            let h = cfg.ssm_group_count;
            let d = h * cfg.ssm_state_size;
            let vv = cfg.ssm_inner_size;
            let r = GDP_HOUSEHOLDER_COUNT;
            let k = cfg.ssm_conv_kernel;
            v.push(TensorSpec::new(format!("{p}attn_q.weight"), vec![e, d]));
            v.push(TensorSpec::new(
                format!("{p}attn_k.weight"),
                vec![e, d * r],
            ));
            v.push(TensorSpec::new(
                format!("{p}attn_v.weight"),
                vec![e, vv * r],
            ));
            v.push(TensorSpec::new(
                format!("{p}attn_output.weight"),
                vec![vv, e],
            ));
            v.push(TensorSpec::new(
                format!("{p}attn_gate.weight"),
                vec![e, vv],
            ));
            v.push(TensorSpec::new(
                format!("{p}ssm_conv1d.weight"),
                vec![k, d + r * (d + vv)],
            ));
            v.push(TensorSpec::new(
                format!("{p}ssm_alpha.weight"),
                vec![e, h],
            ));
            v.push(TensorSpec::new(
                format!("{p}ssm_beta.weight"),
                vec![e, h * r],
            ));
            v.push(TensorSpec::new(format!("{p}ssm_a.weight"), vec![h]));
            v.push(TensorSpec::new(format!("{p}ssm_dt.bias"), vec![h]));
            v.push(TensorSpec::new(
                format!("{p}ssm_norm.weight"),
                vec![vv],
            ));
        } else {
            let kv = cfg.n_head_kv[il];
            v.push(TensorSpec::new(
                format!("{p}attn_q.weight"),
                vec![e, cfg.n_head * cfg.key_length],
            ));
            v.push(TensorSpec::new(
                format!("{p}attn_k.weight"),
                vec![e, kv * cfg.key_length],
            ));
            v.push(TensorSpec::new(
                format!("{p}attn_v.weight"),
                vec![e, kv * cfg.value_length],
            ));
            v.push(TensorSpec::new(
                format!("{p}attn_output.weight"),
                vec![cfg.n_head * cfg.value_length, e],
            ));
            v.push(TensorSpec::new(
                format!("{p}indexer.q_norm.weight"),
                vec![e],
            ));
            v.push(TensorSpec::new(
                format!("{p}indexer.q_norm.bias"),
                vec![e],
            ));
            v.push(TensorSpec::new(
                format!("{p}indexer.k_norm.weight"),
                vec![cfg.indexer_head_size],
            ));
            v.push(TensorSpec::new(
                format!("{p}indexer.k_norm.bias"),
                vec![cfg.indexer_head_size],
            ));
            v.push(TensorSpec::new(
                format!("{p}indexer.attn_q_b.weight"),
                vec![e, cfg.indexer_head_size * cfg.indexer_n_head],
            ));
            v.push(TensorSpec::new(
                format!("{p}indexer.attn_k.weight"),
                vec![e, cfg.indexer_head_size],
            ));
            v.push(TensorSpec::new(
                format!("{p}indexer.proj.weight"),
                vec![e, cfg.indexer_n_head],
            ));
        }

        if !cfg.has_ffn(il) {
            continue;
        }
        v.push(TensorSpec::new(format!("{p}ffn_norm.weight"), vec![e]));
        v.push(TensorSpec::new(format!("{p}hc_ffn_read.weight"), vec![s]));
        v.push(TensorSpec::new(format!("{p}hc_ffn_write.weight"), vec![s]));
        v.push(TensorSpec::new(
            format!("{p}hc_ffn_mix.weight"),
            vec![s, s],
        ));
        if cfg.is_dense_ffn(il) {
            let f = cfg.n_ff[il];
            v.push(TensorSpec::new(format!("{p}ffn_up.weight"), vec![e, f]));
            v.push(TensorSpec::new(format!("{p}ffn_down.weight"), vec![f, e]));
        } else {
            let f = cfg.n_ff_exp[il];
            let d = cfg.moe_latent_size;
            v.push(TensorSpec::new(
                format!("{p}hc_moe_read.weight"),
                vec![s],
            ));
            v.push(TensorSpec::new(
                format!("{p}ffn_pre_exp_norm.weight"),
                vec![e],
            ));
            v.push(TensorSpec::new(
                format!("{p}ffn_gate_inp.weight"),
                vec![e, cfg.n_expert],
            ));
            v.push(TensorSpec::new(
                format!("{p}exp_probs_b.bias"),
                vec![cfg.n_expert],
            ));
            v.push(TensorSpec::new(
                format!("{p}ffn_latent_down.weight"),
                vec![e, d],
            ));
            v.push(TensorSpec::new(
                format!("{p}ffn_latent_up.weight"),
                vec![d, e],
            ));
            v.push(TensorSpec::new(
                format!("{p}ffn_routed_norm.weight"),
                vec![d],
            ));
            v.push(TensorSpec::new(
                format!("{p}ffn_up_exps.weight"),
                vec![d, f, cfg.n_expert],
            ));
            v.push(TensorSpec::new(
                format!("{p}ffn_down_exps.weight"),
                vec![f, d, cfg.n_expert],
            ));
            v.push(TensorSpec::new(
                format!("{p}ffn_up_shexp.weight"),
                vec![e, f],
            ));
            v.push(TensorSpec::new(
                format!("{p}ffn_down_shexp.weight"),
                vec![f, e],
            ));
        }
    }
    v
}

fn compare_expected_dims(
    expected: &[TensorSpec],
    actual: &HashMap<String, Vec<usize>>,
) -> Result<(), String> {
    let expected_map: HashMap<&str, &[usize]> = expected
        .iter()
        .map(|s| (s.name.as_str(), s.dims.as_slice()))
        .collect();
    let mut missing: Vec<&str> = expected_map
        .keys()
        .filter(|n| !actual.contains_key(**n))
        .copied()
        .collect();
    let mut unknown: Vec<&str> = actual
        .keys()
        .filter(|n| !expected_map.contains_key(n.as_str()))
        .map(|s| s.as_str())
        .collect();
    let mut wrong: Vec<String> = Vec::new();
    for (name, dims) in &expected_map {
        if let Some(got) = actual.get(*name) {
            if got.as_slice() != *dims {
                wrong.push(format!("{name}: expected {dims:?}, got {got:?}"));
            }
        }
    }
    missing.sort_unstable();
    unknown.sort_unstable();
    wrong.sort();

    if missing.is_empty() && unknown.is_empty() && wrong.is_empty() {
        return Ok(());
    }
    let mut msg = String::from("NemoChonk tensor set does not match the layout");
    if !missing.is_empty() {
        msg.push_str(&format!("\nmissing tensors ({}):", missing.len()));
        for n in missing {
            msg.push_str("\n  ");
            msg.push_str(n);
        }
    }
    if !unknown.is_empty() {
        msg.push_str(&format!("\nunknown tensors ({}):", unknown.len()));
        for n in unknown {
            msg.push_str("\n  ");
            msg.push_str(n);
        }
    }
    if !wrong.is_empty() {
        msg.push_str(&format!("\nwrong tensor shapes ({}):", wrong.len()));
        for n in wrong {
            msg.push_str("\n  ");
            msg.push_str(&n);
        }
    }
    Err(msg)
}

/// One expert: its up-projection and down-projection are separate contiguous
/// slices in the two expert tensors.  Offsets are absolute file offsets.
#[derive(Debug, Clone)]
pub struct ExpertLocation {
    pub layer: usize,
    pub expert: usize,
    pub up_offset: u64,
    pub up_bytes: u64,
    pub down_offset: u64,
    pub down_bytes: u64,
}

impl ExpertLocation {
    pub fn total_bytes(&self) -> u64 {
        self.up_bytes + self.down_bytes
    }
}

#[derive(Debug, Clone)]
pub struct NanoLayout {
    pub config: NanoConfig,
    pub file_bytes: u64,
    pub data_offset: u64,
    pub tensor_bytes: u64,
    pub embedding_bytes: u64,
    pub output_bytes: u64,
    /// Non-expert, non-embedding, non-output tensor bytes.
    pub trunk_bytes: u64,
    /// Header, metadata, descriptor and alignment bytes (file - tensor data).
    pub metadata_bytes: u64,
    pub experts: Vec<ExpertLocation>,
    pub expert_total_bytes: u64,
    pub expert_min_bytes: u64,
    pub expert_max_bytes: u64,
}

impl NanoLayout {
    pub fn open(path: &Path) -> Result<Self, String> {
        let gguf = GgufFile::open(path)?;
        Self::from_gguf(&gguf)
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let cfg = NanoConfig::from_gguf(gguf)?;
        let expected = expected_tensor_specs(&cfg);
        let actual: HashMap<String, Vec<usize>> = gguf
            .tensors
            .iter()
            .map(|(n, t)| (n.clone(), t.dims.clone()))
            .collect();
        compare_expected_dims(&expected, &actual)?;

        if gguf.tensor_order.len() != gguf.tensors.len() {
            return Err("GGUF contains duplicate tensor names".to_string());
        }

        let file_bytes = gguf.file_len();
        let data_offset = gguf.data_offset as u64;
        let mut tensor_bytes = 0u64;
        for name in &gguf.tensor_order {
            let t = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("missing tensor descriptor: {name}"))?;
            let size = checked_tensor_size(t)?;
            tensor_bytes = tensor_bytes
                .checked_add(size)
                .ok_or_else(|| format!("tensor byte sum overflow at {name}"))?;
            let start = data_offset
                .checked_add(t.offset as u64)
                .ok_or_else(|| format!("tensor offset overflow at {name}"))?;
            let end = start
                .checked_add(size)
                .ok_or_else(|| format!("tensor end overflow at {name}"))?;
            if end > file_bytes {
                return Err(format!(
                    "tensor {name} ends at {end}, past file length {file_bytes}"
                ));
            }
        }
        if tensor_bytes > file_bytes {
            return Err(format!(
                "tensor data ({tensor_bytes} bytes) is larger than the file ({file_bytes} bytes)"
            ));
        }
        let metadata_bytes = file_bytes - tensor_bytes;

        let embedding_bytes = checked_tensor_size(gguf.tensor_info("token_embd.weight")?)?;
        let output_bytes = checked_tensor_size(gguf.tensor_info("output.weight")?)?;
        let mut expert_total_bytes = 0u64;
        let mut trunk_bytes = 0u64;
        for name in &gguf.tensor_order {
            let t = gguf.tensor_info(name)?;
            let size = checked_tensor_size(t)?;
            if name == "token_embd.weight" || name == "output.weight" {
                continue;
            }
            if is_expert_tensor(name) {
                expert_total_bytes = expert_total_bytes
                    .checked_add(size)
                    .ok_or_else(|| format!("expert byte sum overflow at {name}"))?;
            } else {
                trunk_bytes = trunk_bytes
                    .checked_add(size)
                    .ok_or_else(|| format!("trunk byte sum overflow at {name}"))?;
            }
        }

        let mut experts = Vec::with_capacity(cfg.moe_layers() * cfg.n_expert);
        let mut expert_min_bytes = u64::MAX;
        let mut expert_max_bytes = 0u64;
        let mut mapped_total = 0u64;
        for il in 0..cfg.n_layer {
            if !cfg.is_moe(il) {
                continue;
            }
            let up_name = format!("blk.{il}.ffn_up_exps.weight");
            let down_name = format!("blk.{il}.ffn_down_exps.weight");
            let up = gguf.tensor_info(&up_name)?;
            let down = gguf.tensor_info(&down_name)?;
            let up_size = checked_tensor_size(up)?;
            let down_size = checked_tensor_size(down)?;
            let ne = cfg.n_expert as u64;
            if up_size % ne != 0 || down_size % ne != 0 {
                return Err(format!(
                    "layer {il} expert tensors are not divisible into {ne} slices"
                ));
            }
            let up_per = up_size / ne;
            let down_per = down_size / ne;
            let up_base = data_offset + up.offset as u64;
            let down_base = data_offset + down.offset as u64;
            for eid in 0..cfg.n_expert {
                let e = eid as u64;
                let total = up_per + down_per;
                expert_min_bytes = expert_min_bytes.min(total);
                expert_max_bytes = expert_max_bytes.max(total);
                mapped_total = mapped_total
                    .checked_add(total)
                    .ok_or_else(|| format!("expert map byte sum overflow at layer {il} expert {eid}"))?;
                experts.push(ExpertLocation {
                    layer: il,
                    expert: eid,
                    up_offset: up_base + e * up_per,
                    up_bytes: up_per,
                    down_offset: down_base + e * down_per,
                    down_bytes: down_per,
                });
            }
        }
        if mapped_total != expert_total_bytes {
            return Err(format!(
                "expert map total {mapped_total} does not equal expert tensor bytes {expert_total_bytes}"
            ));
        }
        if experts.is_empty() {
            expert_min_bytes = 0;
        }

        let layout = Self {
            config: cfg,
            file_bytes,
            data_offset,
            tensor_bytes,
            embedding_bytes,
            output_bytes,
            trunk_bytes,
            metadata_bytes,
            experts,
            expert_total_bytes,
            expert_min_bytes,
            expert_max_bytes,
        };
        layout.check_file_sum()?;
        Ok(layout)
    }

    pub fn expert_count(&self) -> usize {
        self.experts.len()
    }

    /// Bytes of all non-expert, non-embedding data in the file, including the
    /// header and alignment bytes.  This is the row used by the VRAM budget.
    pub fn other_weights_file_bytes(&self) -> u64 {
        self.file_bytes
            .saturating_sub(self.embedding_bytes)
            .saturating_sub(self.expert_total_bytes)
    }

    pub fn check_file_sum(&self) -> Result<(), String> {
        let sum = self
            .embedding_bytes
            .checked_add(self.expert_total_bytes)
            .and_then(|v| v.checked_add(self.trunk_bytes))
            .and_then(|v| v.checked_add(self.output_bytes))
            .and_then(|v| v.checked_add(self.metadata_bytes))
            .ok_or_else(|| "file byte sum overflow".to_string())?;
        if sum != self.file_bytes {
            return Err(format!(
                "file byte sum {sum} does not equal file length {}",
                self.file_bytes
            ));
        }
        Ok(())
    }
}

fn is_expert_tensor(name: &str) -> bool {
    name.ends_with("ffn_up_exps.weight") || name.ends_with("ffn_down_exps.weight")
}

fn checked_tensor_size(t: &TensorInfo) -> Result<u64, String> {
    let elems = t.num_elements();
    let bs = t.dtype.block_size();
    let ts = t.dtype.type_size_bytes();
    if ts == 0 {
        return Err(format!(
            "unsupported tensor dtype {:?} for {}",
            t.dtype, t.name
        ));
    }
    if bs == 0 || elems % bs != 0 {
        return Err(format!(
            "tensor {} has {elems} elements, not divisible by block size {bs}",
            t.name
        ));
    }
    let blocks = elems / bs;
    blocks
        .checked_mul(ts)
        .map(|v| v as u64)
        .ok_or_else(|| format!("tensor {} byte size overflow", t.name))
}

#[cfg(test)]
pub(crate) fn release_config() -> NanoConfig {
    let mut n_head_kv = vec![0usize; 40];
    for i in [3, 7, 12, 17, 22, 27, 32, 36] {
        n_head_kv[i] = 1;
    }
    let mut n_ff = vec![0usize; 40];
    for i in [0, 1, 38, 39] {
        n_ff[i] = 12288;
    }
    let mut n_ff_exp = vec![0usize; 40];
    for i in [
        3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30,
        32, 33, 34, 36, 37,
    ] {
        n_ff_exp[i] = 4096;
    }
    NanoConfig {
        n_layer: 40,
        n_embd: 3072,
        n_vocab: 262144,
        context_length: 1_048_576,
        n_head: 16,
        n_head_kv,
        key_length: 256,
        value_length: 256,
        kv_format: Default::default(),
        n_expert: 512,
        n_expert_used: 10,
        n_expert_shared: 1,
        n_ff,
        n_ff_exp,
        moe_latent_size: 768,
        indexer_n_head: 4,
        indexer_head_size: 128,
        indexer_top_k: 2048,
        ssm_group_count: 24,
        ssm_state_size: 128,
        ssm_inner_size: 1536,
        ssm_conv_kernel: 4,
        ssm_dt_rank: 24,
        hyper_connections: 3,
        expert_weights_norm: true,
        expert_gating_func: 2,
        router_bias_on_logits: false,
        rms_eps: 1e-5,
        layer_norm_eps: 1e-6,
        expert_weights_scale: 3.16,
        ssm_decay_min: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_tensor_set_has_known_counts() {
        let cfg = release_config();
        let specs = expected_tensor_specs(&cfg);
        assert_eq!(specs.len(), 1048);
        assert_eq!(cfg.gdp_layers(), 32);
        assert_eq!(cfg.sparse_attention_layers(), 8);
        assert_eq!(cfg.moe_layers(), 28);
        assert_eq!(cfg.dense_layers(), 4);
        assert_eq!(cfg.no_ffn_layers(), 8);
        assert_eq!(cfg.dense_ff_widths(), vec![12288]);
        assert_eq!(cfg.expert_ff_widths(), vec![4096]);
        let mut names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), specs.len());
    }

    #[test]
    fn missing_and_unknown_tensors_are_named() {
        let cfg = release_config();
        let mut actual: HashMap<String, Vec<usize>> = expected_tensor_specs(&cfg)
            .into_iter()
            .map(|s| (s.name, s.dims))
            .collect();
        actual.remove("blk.0.attn_norm.weight");
        actual.insert("blk.0.mystery.weight".to_string(), vec![1]);
        let err = compare_expected_dims(&expected_tensor_specs(&cfg), &actual).unwrap_err();
        assert!(err.contains("blk.0.attn_norm.weight"), "{err}");
        assert!(err.contains("blk.0.mystery.weight"), "{err}");
    }

    #[test]
    fn wrong_tensor_shape_is_named() {
        let cfg = release_config();
        let mut actual: HashMap<String, Vec<usize>> = expected_tensor_specs(&cfg)
            .into_iter()
            .map(|s| (s.name, s.dims))
            .collect();
        actual.insert("output.weight".to_string(), vec![3072, 100]);
        let err = compare_expected_dims(&expected_tensor_specs(&cfg), &actual).unwrap_err();
        assert!(err.contains("output.weight"), "{err}");
        assert!(err.contains("expected [3072, 262144]"), "{err}");
    }
}
