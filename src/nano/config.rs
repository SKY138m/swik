//! NemoChonk configuration read from GGUF metadata.
//!
//! This module deliberately reads the model's own metadata instead of
//! hard-coding the released shapes.  `validate` rejects configurations that
//! the current layout reader cannot describe.

use serde::Serialize;

use crate::gguf::GgufFile;

/// Number of Householder steps in one GDP layer (fixed by the architecture).
pub const GDP_HOUSEHOLDER_COUNT: usize = 3;

/// KV cache storage format.  NemoChonk has 8 sparse-attention layers and each
/// layer keeps one K head/V head plus one indexer key row per token.
///
/// `Fp8` is what the model was trained with (`dsa.fp8_kv_cache` and
/// `dsa.fp8_indexer` in its `params.json`): E4M3 values with one power-of-two
/// scale per [`FP8_KV_GROUP`] values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KvFormat {
    F16,
    #[default]
    Fp8,
}

/// Values that share one scale byte in an FP8 cache.
pub const FP8_KV_GROUP: usize = 128;

impl KvFormat {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "fp16" | "bf16" => Ok(Self::F16),
            "fp8" | "f8" | "e4m3" => Ok(Self::Fp8),
            other => Err(format!(
                "unsupported KV format `{other}` (use f16 or fp8)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Fp8 => "fp8",
        }
    }

    pub fn bytes_per_element(self) -> u64 {
        match self {
            Self::F16 => 2,
            Self::Fp8 => 1,
        }
    }

    /// Bytes of one cache row of `width` values, with its FP8 scales.
    pub fn row_bytes(self, width: usize) -> usize {
        match self {
            Self::F16 => width * 2,
            Self::Fp8 => width + width.div_ceil(FP8_KV_GROUP),
        }
    }
}

#[derive(Debug, Clone)]
pub struct NanoConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub context_length: usize,
    pub n_head: usize,
    /// 0 for a GDP layer, 1 for a sparse-attention layer.
    pub n_head_kv: Vec<usize>,
    pub key_length: usize,
    pub value_length: usize,
    /// How the GPU engine stores the sparse-attention cache.  The file does not
    /// say; set it before the model is built to get something else.
    pub kv_format: KvFormat,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub n_ff: Vec<usize>,
    pub n_ff_exp: Vec<usize>,
    pub moe_latent_size: usize,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub ssm_group_count: usize,
    pub ssm_state_size: usize,
    pub ssm_inner_size: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_dt_rank: usize,
    pub hyper_connections: usize,
    pub expert_weights_norm: bool,
    pub expert_gating_func: usize,
    pub router_bias_on_logits: bool,
    /// `nemochonk.attention.layer_norm_rms_epsilon`
    pub rms_eps: f32,
    /// `nemochonk.attention.layer_norm_epsilon` (used by the indexer LayerNorm)
    pub layer_norm_eps: f32,
    /// `nemochonk.expert_weights_scale` (3.16 in the release model)
    pub expert_weights_scale: f32,
    /// Optional `nemochonk.ssm.decay_min`; absent means 0.0 (no clamp).
    pub ssm_decay_min: f32,
}

impl NanoConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        Self::from_gguf_impl(gguf, false)
    }

    /// Read a GGUFs metadata even when it contains MTP draft layers.  The MTP
    /// draft block lives in block `n_layer - 1` of its own file.
    pub fn from_gguf_allow_mtp(gguf: &GgufFile) -> Result<Self, String> {
        Self::from_gguf_impl(gguf, true)
    }

    fn from_gguf_impl(gguf: &GgufFile, allow_mtp: bool) -> Result<Self, String> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing `general.architecture` metadata".to_string())?;
        if arch != "nemochonk" {
            return Err(format!(
                "unsupported architecture `{arch}` for the NemoChonk reader"
            ));
        }

        if !allow_mtp {
            if let Some(mtp) = gguf
            .metadata
            .get("nemochonk.nextn_predict_layers")
            .and_then(|v| v.as_usize())
            {
                if mtp > 0 {
                    return Err(format!(
                        "this file contains {mtp} MTP draft layer(s); pass the main model GGUF to `swik budget`"
                    ));
                }
            }
        }

        let n_layer = get_usize(gguf, "nemochonk.block_count")?;
        let n_embd = get_usize(gguf, "nemochonk.embedding_length")?;
        let context_length = get_usize(gguf, "nemochonk.context_length")?;
        let n_head = get_usize(gguf, "nemochonk.attention.head_count")?;
        let key_length = get_usize(gguf, "nemochonk.attention.key_length")?;
        let value_length = get_usize(gguf, "nemochonk.attention.value_length")?;
        let n_expert = get_usize(gguf, "nemochonk.expert_count")?;
        let n_expert_used = get_usize(gguf, "nemochonk.expert_used_count")?;
        let n_expert_shared = get_usize(gguf, "nemochonk.expert_shared_count")?;
        let moe_latent_size = get_usize(gguf, "nemochonk.moe_latent_size")?;
        let indexer_n_head = get_usize(gguf, "nemochonk.attention.indexer.head_count")?;
        let indexer_head_size = get_usize(gguf, "nemochonk.attention.indexer.key_length")?;
        let indexer_top_k = get_usize(gguf, "nemochonk.attention.indexer.top_k")?;
        let ssm_group_count = get_usize(gguf, "nemochonk.ssm.group_count")?;
        let ssm_state_size = get_usize(gguf, "nemochonk.ssm.state_size")?;
        let ssm_inner_size = get_usize(gguf, "nemochonk.ssm.inner_size")?;
        let ssm_conv_kernel = get_usize(gguf, "nemochonk.ssm.conv_kernel")?;
        let ssm_dt_rank = get_usize(gguf, "nemochonk.ssm.time_step_rank")?;
        let hyper_connections = get_usize(gguf, "nemochonk.hyper_connection.count")?;
        let expert_gating_func = get_usize(gguf, "nemochonk.expert_gating_func")?;

        let n_head_kv = gguf.get_usize_array("nemochonk.attention.head_count_kv")?;
        let n_ff = gguf.get_usize_array("nemochonk.feed_forward_length")?;
        let n_ff_exp = gguf.get_usize_array("nemochonk.expert_feed_forward_length")?;

        if n_layer == 0 || n_embd == 0 || n_head == 0 || key_length == 0 || value_length == 0 {
            return Err("NemoChonk config has a zero block/embedding/head dimension".to_string());
        }
        if n_head_kv.len() != n_layer {
            return Err(format!(
                "nemochonk.attention.head_count_kv has {} entries, expected block_count {n_layer}",
                n_head_kv.len()
            ));
        }
        if n_ff.len() != n_layer {
            return Err(format!(
                "nemochonk.feed_forward_length has {} entries, expected block_count {n_layer}",
                n_ff.len()
            ));
        }
        if n_ff_exp.len() != n_layer {
            return Err(format!(
                "nemochonk.expert_feed_forward_length has {} entries, expected block_count {n_layer}",
                n_ff_exp.len()
            ));
        }
        if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert {
            return Err(format!(
                "invalid NemoChonk expert counts: expert_count={n_expert}, expert_used_count={n_expert_used}"
            ));
        }
        if n_expert_shared != 1 {
            return Err(format!(
                "unsupported NemoChonk shared expert count {n_expert_shared} (expected 1)"
            ));
        }
        if moe_latent_size == 0 {
            return Err("nemochonk.moe_latent_size must be > 0".to_string());
        }
        if indexer_n_head == 0 || indexer_head_size == 0 || indexer_top_k == 0 {
            return Err("invalid NemoChonk indexer dimensions".to_string());
        }
        if ssm_group_count == 0 || ssm_state_size == 0 || ssm_inner_size == 0 {
            return Err("invalid NemoChonk GDP dimensions".to_string());
        }
        if ssm_state_size != 128
            || ssm_dt_rank != ssm_group_count
            || ssm_inner_size != 64 * ssm_group_count
            || ssm_conv_kernel != 4
            || hyper_connections != 3
            || expert_gating_func != 2
        {
            return Err(format!(
                "unsupported NemoChonk mixers: ssm_state_size={ssm_state_size}, \
                 ssm_time_step_rank={ssm_dt_rank}, ssm_inner_size={ssm_inner_size}, \
                 ssm_conv_kernel={ssm_conv_kernel}, hyper_connection.count={hyper_connections}, \
                 expert_gating_func={expert_gating_func}"
            ));
        }
        if ssm_group_count > 256 {
            return Err(format!(
                "unsupported NemoChonk GDP group count {ssm_group_count}"
            ));
        }

        let router_bias_space = gguf
            .metadata
            .get("nemochonk.router_bias_space")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing `nemochonk.router_bias_space` metadata".to_string())?;
        let router_bias_on_logits = match router_bias_space {
            "score" => false,
            "logit" => true,
            other => {
                return Err(format!(
                    "unsupported NemoChonk router bias space `{other}`"
                ))
            }
        };
        let expert_weights_norm = gguf
            .metadata
            .get("nemochonk.expert_weights_norm")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let rms_eps = gguf.get_f32("nemochonk.attention.layer_norm_rms_epsilon")?;
        let layer_norm_eps = gguf.get_f32("nemochonk.attention.layer_norm_epsilon")?;
        let expert_weights_scale = gguf.get_f32("nemochonk.expert_weights_scale")?;
        let ssm_decay_min = gguf
            .metadata
            .get("nemochonk.ssm.decay_min")
            .and_then(|v| v.as_f32())
            .unwrap_or(0.0);

        let mut dense_ff = n_ff.iter().map(|&v| v).filter(|&v| v > 0).collect::<Vec<_>>();
        dense_ff.sort_unstable();
        dense_ff.dedup();
        let mut expert_ff = n_ff_exp
            .iter()
            .map(|&v| v)
            .filter(|&v| v > 0)
            .collect::<Vec<_>>();
        expert_ff.sort_unstable();
        expert_ff.dedup();
        if expert_ff.is_empty() {
            return Err("NemoChonk config has no MoE layers".to_string());
        }
        if dense_ff.len() > 1 {
            return Err(format!(
                "unsupported NemoChonk: dense FFN width varies by layer ({dense_ff:?})"
            ));
        }
        if expert_ff.len() > 1 {
            return Err(format!(
                "unsupported NemoChonk: expert FFN width varies by layer ({expert_ff:?})"
            ));
        }

        for i in 0..n_layer {
            match n_head_kv[i] {
                0 => {}
                1 => {}
                other => {
                    return Err(format!(
                        "unsupported NemoChonk: layer {i} has {other} KV heads (expected 0 or 1)"
                    ))
                }
            }
            if n_ff_exp[i] > 0 && n_ff[i] > 0 {
                return Err(format!(
                    "unsupported NemoChonk: layer {i} has both dense and expert FFN widths"
                ));
            }
        }

        let n_vocab = match gguf.metadata.get("nemochonk.vocab_size").and_then(|v| v.as_usize()) {
            Some(v) => v,
            None => gguf
                .tensors
                .get("token_embd.weight")
                .and_then(|t| t.dims.get(1).copied())
                .ok_or_else(|| {
                    "missing `nemochonk.vocab_size` and token_embd.weight".to_string()
                })?,
        };
        if n_vocab == 0 {
            return Err("NemoChonk vocab size is zero".to_string());
        }

        Ok(Self {
            n_layer,
            n_embd,
            n_vocab,
            context_length,
            n_head,
            n_head_kv,
            key_length,
            value_length,
            kv_format: KvFormat::default(),
            n_expert,
            n_expert_used,
            n_expert_shared,
            n_ff,
            n_ff_exp,
            moe_latent_size,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            ssm_group_count,
            ssm_state_size,
            ssm_inner_size,
            ssm_conv_kernel,
            ssm_dt_rank,
            hyper_connections,
            expert_weights_norm,
            expert_gating_func,
            router_bias_on_logits,
            rms_eps,
            layer_norm_eps,
            expert_weights_scale,
            ssm_decay_min,
        })
    }

    pub fn is_gdp(&self, layer: usize) -> bool {
        self.n_head_kv[layer] == 0
    }

    pub fn is_sparse(&self, layer: usize) -> bool {
        self.n_head_kv[layer] > 0
    }

    pub fn is_moe(&self, layer: usize) -> bool {
        self.n_ff_exp[layer] > 0
    }

    pub fn is_dense_ffn(&self, layer: usize) -> bool {
        self.n_ff_exp[layer] == 0 && self.n_ff[layer] > 0
    }

    pub fn has_ffn(&self, layer: usize) -> bool {
        self.n_ff_exp[layer] > 0 || self.n_ff[layer] > 0
    }

    pub fn gdp_layers(&self) -> usize {
        (0..self.n_layer).filter(|&i| self.is_gdp(i)).count()
    }

    pub fn sparse_attention_layers(&self) -> usize {
        (0..self.n_layer).filter(|&i| self.is_sparse(i)).count()
    }

    pub fn moe_layers(&self) -> usize {
        (0..self.n_layer).filter(|&i| self.is_moe(i)).count()
    }

    pub fn dense_layers(&self) -> usize {
        (0..self.n_layer)
            .filter(|&i| self.is_dense_ffn(i))
            .count()
    }

    pub fn no_ffn_layers(&self) -> usize {
        (0..self.n_layer).filter(|&i| !self.has_ffn(i)).count()
    }

    /// Unique dense FFN widths (empty if there are no dense layers).
    pub fn dense_ff_widths(&self) -> Vec<usize> {
        let mut v = self
            .n_ff
            .iter()
            .copied()
            .filter(|&x| x > 0)
            .collect::<Vec<_>>();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Unique expert FFN widths.
    pub fn expert_ff_widths(&self) -> Vec<usize> {
        let mut v = self
            .n_ff_exp
            .iter()
            .copied()
            .filter(|&x| x > 0)
            .collect::<Vec<_>>();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Total KV bytes per token for the given storage format.
    ///
    /// Every sparse-attention layer has one K head and one V head of
    /// `key_length`/`value_length` elements, plus one indexer key row of
    /// `indexer_head_size` elements.  GDP layers keep a fixed-size state, not
    /// a per-token KV cache.
    pub fn kv_bytes_per_token(&self, format: KvFormat) -> u64 {
        let mut bytes = 0;
        for i in 0..self.n_layer {
            if self.is_sparse(i) {
                bytes += self.n_head_kv[i]
                    * (format.row_bytes(self.key_length) + format.row_bytes(self.value_length));
                bytes += format.row_bytes(self.indexer_head_size);
            }
        }
        bytes as u64
    }

    /// Per-layer GDP state, counted as the FP16 state plus the conv tail.
    pub fn gdp_state_bytes(&self) -> u64 {
        let d = self.ssm_state_size as u64;
        let h = self.ssm_group_count as u64;
        let v = (self.ssm_inner_size / self.ssm_group_count) as u64;
        let r = GDP_HOUSEHOLDER_COUNT as u64;
        let channels = h * (d + r * (d + v));
        let state_elems = h * d * d;
        let conv_tail_elems = (self.ssm_conv_kernel as u64 - 1) * channels;
        (state_elems + conv_tail_elems) * 2 * self.gdp_layers() as u64
    }
}

fn get_usize(gguf: &GgufFile, key: &str) -> Result<usize, String> {
    gguf.metadata
        .get(key)
        .and_then(|v| v.as_usize())
        .ok_or_else(|| format!("missing or invalid usize metadata key: {key}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_sizes_match_the_release_model() {
        let mut n_head_kv = vec![0usize; 40];
        for i in [3, 7, 12, 17, 22, 27, 32, 36] {
            n_head_kv[i] = 1;
        }
        let cfg = NanoConfig {
            n_layer: 40,
            n_embd: 3072,
            n_vocab: 262144,
            context_length: 1_048_576,
            n_head: 16,
            n_head_kv,
            key_length: 256,
            value_length: 256,
            kv_format: KvFormat::default(),
            n_expert: 512,
            n_expert_used: 10,
            n_expert_shared: 1,
            n_ff: vec![0; 40],
            n_ff_exp: vec![0; 40],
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
        };
        assert_eq!(cfg.kv_bytes_per_token(KvFormat::F16), 10_240);
        assert_eq!(cfg.kv_bytes_per_token(KvFormat::Fp8), 5_160);
        assert_eq!(cfg.gdp_state_bytes(), 28_409_856);
    }
}
