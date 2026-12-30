//! Slow, readable CPU reference for NemoChonk.
//!
//! This is deliberately not a fast engine.  It is the calculation rule that
//! later GPU work is compared against: every token is processed separately,
//! every reduction order is written explicitly, and all state changes are
//! visible in this file.
//!
//! Arithmetic rules used here:
//! * All vectors and states are f32.  Matrix/vector products and state updates
//!   do not use fused multiply-add; every `a * b` and every `+` there is a
//!   separate round-to-nearest f32 operation.  RMSNorm and GDP L2 norm sum
//!   their squares in f64 and cast the mean to f32, matching ggml's
//!   `ggml_float` accumulator; other reductions use f32.
//! * A 1-token call and a multi-token call run the same `forward_token` loop
//!   in token order, so every token sees exactly the same state and result.
//! * Weight matrices with 256-element blocks (Q4_K and the IQ family) use the
//!   Q8_K activation rule in `quant.rs`; Q8_0 matrices use Q8_0 activations.
//!   BF16 matrices round the activation to BF16 first, matching ggml's
//!   `vec_dot_type = BF16`.  F32 and F16 weights use f32 activation (this
//!   build has no F16 matrix weights).  Expert up/down products are integer
//!   sums inside each 256-element block.
//! * Reductions run from low to high index unless a sum over experts is
//!   described.  The 10 expert outputs are added in top-k order (the order
//!   returned by the router, descending score).  The shared-expert result is
//!   added after the routed result: `shared + latent_up(norm(routed))`.
//! * RMSNorm is `x_i * rsqrt(mean(x^2) + eps) * w_i`; the sum of squares is
//!   accumulated in f64 and cast to f32 for the mean, like ggml's
//!   `ggml_float` sum.  GDP q/k L2 normalization uses the same construction as
//!   `build_gdn_l2_norm(..., 1e-6f)`: RMSNorm with `eps/n` and a following
//!   `1/sqrt(n)` scale.  SiLU is `x / (1 + exp(-x))`,
//!   sigmoid is `1 / (1 + exp(-x))`, softplus is `x > 20 ? x : log1p(exp(x))`,
//!   tanh is the libm `tanhf`, and the relu-square activation is
//!   `relu(16*tanh(x/16))^2`.
//! * The sparse-attention K/V and indexer-key caches are FP16, the llama.cpp
//!   default and the budget default: after each projection and any
//!   indexer layer norm, each component is rounded to f16 and widened back to
//!   f32 for the indexer and attention dot products.  GDP recurrent state and
//!   conv history stay f32.
//!
//! For short sequences (at most `indexer_top_k` tokens) the sparse-attention
//! indexer does not select anything: llama.cpp returns `nullptr` and all
//! causal positions are attended.  The indexer key row is still computed and
//! cached for every token.  Longer sequences use the four-head lightning
//! indexer, deterministic exact top-k and attention over the selected cells.

use std::cmp::Ordering;
use std::fs;
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use half::{bf16, f16};

use crate::gguf::{GgmlType, GgufFile};
use crate::nano::config::{NanoConfig, GDP_HOUSEHOLDER_COUNT};
use crate::nano::quant::{self, Q8KBlock, Q8_0Block};
use crate::nano::sparse;

pub struct NanoCpuModel {
    pub gguf: GgufFile,
    pub cfg: NanoConfig,
    /// Path the GGUF was opened from.  The expert warehouse reads expert
    /// slices from this file with its own file descriptor (possibly direct I/O).
    pub path: PathBuf,
}

/// Per-layer recurrent state for a GDP layer.
///
/// `state` is `[head][j][i]`, which is the transposed layout used by ggml's
/// gated delta net: `state[head*128*128 + j*128 + i] = S[i][j]`.  `conv` holds
/// the three previous convolution inputs, oldest first, each of length
/// `channels = 24 * (128 + 3*(128 + 64))`.
#[derive(Clone, Debug)]
pub struct GdpState {
    pub state: Vec<f32>,
    pub conv: Vec<f32>,
}

/// Causal K/V rows for one sparse-attention layer.  Although there is one KV
/// head, the K/V rows are stored per token as flat `[tokens][head_dim]`.
/// The values are f32 slots holding f16-rounded values, like llama.cpp's
/// default F16 KV cache.
pub struct KvState {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// FP16-rounded indexer key rows, `[tokens][indexer_head_size]`.
    pub idx: Vec<f32>,
}

pub struct NanoCpuState {
    pub gdp: Vec<Option<GdpState>>,
    pub kv: Vec<Option<KvState>>,
    pub pos: usize,
}

impl NanoCpuState {
    pub fn new(cfg: &NanoConfig) -> Self {
        let mut gdp = (0..cfg.n_layer).map(|_| None).collect::<Vec<_>>();
        let mut kv = (0..cfg.n_layer).map(|_| None).collect::<Vec<_>>();
        let h = cfg.ssm_group_count;
        let d = cfg.ssm_state_size;
        let dv = cfg.ssm_inner_size / h;
        let r = GDP_HOUSEHOLDER_COUNT;
        let channels = h * (d + r * (d + dv));
        for il in 0..cfg.n_layer {
            if cfg.is_gdp(il) {
                gdp[il] = Some(GdpState {
                    state: vec![0.0; h * d * d],
                    conv: vec![0.0; (cfg.ssm_conv_kernel - 1) * channels],
                });
            } else {
                kv[il] = Some(KvState {
                    k: Vec::new(),
                    v: Vec::new(),
                    idx: Vec::new(),
                });
            }
        }
        Self {
            gdp,
            kv,
            pos: 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct LayerCapture {
    /// The three residual streams after this layer, `[stream][embd]`.
    pub streams: Vec<f32>,
    /// Router top-k expert ids, in score order.
    pub topk: Option<Vec<u32>>,
    /// Unbiased sigmoid router probabilities for those ids (before normalization).
    pub weights: Option<Vec<f32>>,
    /// Raw expert up outputs, `[expert_choice][ffn]`.
    pub up: Option<Vec<f32>>,
    /// Expert down outputs before routing weights, `[expert_choice][latent]`.
    pub down: Option<Vec<f32>>,
}

/// Extra per-layer intermediates collected only by the optional
/// `--capture-parts` mode.  Stream arrays stay in the internal
/// `[stream][embd]` layout; `write_capture_parts` transposes them on output.
#[derive(Clone, Debug, Default)]
pub struct LayerParts {
    /// Attention input: `read_streams(hc_attn_read, attn_norm)`.
    pub attn_norm_out: Vec<f32>,
    /// Attention update before it is written into the streams.
    pub attn_update: Vec<f32>,
    /// The three streams immediately after the attention update.
    pub streams_after_attn: Vec<f32>,
    /// MoE router/expert input from the pre-attention streams.
    pub moe_shortcut: Option<Vec<f32>>,
    /// FFN input from the post-attention streams.
    pub ffn_norm_out: Option<Vec<f32>>,
    /// FFN update passed to `write_streams`.
    pub ffn_update: Option<Vec<f32>>,
    pub dense_up: Option<Vec<f32>>,
    pub dense_act: Option<Vec<f32>>,
    pub dense_down: Option<Vec<f32>>,
    pub shared_up: Option<Vec<f32>>,
    pub shared_act: Option<Vec<f32>>,
    pub shared_down: Option<Vec<f32>>,
    /// GDP linear projections before the causal conv and normalization.
    pub gdp_q_raw: Option<Vec<f32>>,
    pub gdp_k_raw: Option<Vec<f32>>,
    pub gdp_v_raw: Option<Vec<f32>>,
    pub gdp_beta_lin: Option<Vec<f32>>,
    pub gdp_alpha_lin: Option<Vec<f32>>,
    /// GDP conv outputs after normalization: q and k are L2-normalized, v is
    /// copied unchanged.  Layout matches the CPU q/k/v buffers.
    pub gdp_q_norm: Option<Vec<f32>>,
    pub gdp_k_norm: Option<Vec<f32>>,
    pub gdp_v: Option<Vec<f32>>,
    pub gdp_beta: Option<Vec<f32>>,
    pub gdp_g: Option<Vec<f32>>,
    /// GDP state read-out before the output gate, and the gated/normed vector
    /// before `attn_output`.
    pub gdp_out: Option<Vec<f32>>,
    pub gdp_gated_norm: Option<Vec<f32>>,
    /// Sparse-attention inputs and intermediates for one captured token.
    /// `sp_k`/`sp_v` are the current token's FP16-rounded cache rows; the
    /// indexer cache rows are separate because they are not used for attention
    /// while the context is at most `indexer_top_k`.
    pub sp_q: Option<Vec<f32>>,
    pub sp_k: Option<Vec<f32>>,
    pub sp_v: Option<Vec<f32>>,
    pub sp_idx_k_raw: Option<Vec<f32>>,
    pub sp_idx_k: Option<Vec<f32>>,
    pub sp_idx_q_norm: Option<Vec<f32>>,
    pub sp_idx_q: Option<Vec<f32>>,
    pub sp_idx_w_raw: Option<Vec<f32>>,
    pub sp_idx_w: Option<Vec<f32>>,
    pub sp_idx_scores: Option<Vec<f32>>,
    /// Selected cells in score order.  For an inactive indexer this is every
    /// causal cell, because the dense path attends all of them.
    pub sp_idx_topk: Option<Vec<u32>>,
    /// Attention output before `attn_output`.
    pub sp_attn_out: Option<Vec<f32>>,
}

#[derive(Clone, Debug, Default)]
pub struct NanoCapture {
    pub layers: Vec<LayerCapture>,
    pub result_norm: Vec<f32>,
    /// Target token embedding, filled only when `parts` is `Some`.
    pub embedding: Vec<f32>,
    /// Extra per-layer tensors for `--capture-parts`; `None` on the default
    /// capture path so that path does not copy them.
    pub parts: Option<Vec<LayerParts>>,
    /// Set by `--capture-gdp`: collect GDP intermediates and snapshot the GDP
    /// state and conv tail at the capture position.
    pub gdp: bool,
    pub gdp_states: Option<Vec<Option<GdpState>>>,
    /// Set by `--capture-sparse`: collect sparse-attention intermediates.
    pub sparse: bool,
}

impl NanoCapture {
    pub fn new(n_layer: usize) -> Self {
        Self {
            layers: (0..n_layer).map(|_| LayerCapture::default()).collect(),
            result_norm: Vec::new(),
            embedding: Vec::new(),
            parts: None,
            gdp: false,
            gdp_states: None,
            sparse: false,
        }
    }

    /// Like `new`, but also collects the extra per-layer intermediates used
    /// by `write_capture_parts`.
    pub fn new_with_parts(n_layer: usize) -> Self {
        Self {
            layers: (0..n_layer).map(|_| LayerCapture::default()).collect(),
            result_norm: Vec::new(),
            embedding: Vec::new(),
            parts: Some((0..n_layer).map(|_| LayerParts::default()).collect()),
            gdp: false,
            gdp_states: None,
            sparse: false,
        }
    }
}

fn write_manifest_row(
    dir: &Path,
    manifest: &mut String,
    name: &str,
    dtype: &str,
    dims: &[usize],
    bytes: &[u8],
) -> Result<(), String> {
    let filename = format!("{name}.bin");
    fs::write(dir.join(&filename), bytes)
        .map_err(|e| format!("failed to write {}: {e}", dir.join(&filename).display()))?;
    let dims_text = dims
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(",");
    manifest.push_str(&format!("{name}\t{dtype}\t{dims_text}\t{filename}\n"));
    Ok(())
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Write the layer captures in the same raw/manifest form used for the
/// llama.cpp reference.  One token is captured.  The internal streams are
/// `[stream][embd]`; the file format is GGML's `[embd][stream]` (ne0 = stream
/// fastest), so `l_out` is transposed here.  Expert tensors are already in
/// top-k-major blocks, which is GGML's layout for `[ffn, 10]` / `[latent, 10]`.
pub fn write_capture(
    dir: &Path,
    capture: &NanoCapture,
    cfg: &NanoConfig,
) -> Result<(), String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create capture dir {}: {e}", dir.display()))?;
    let mut manifest = String::new();
    for (il, layer) in capture.layers.iter().enumerate() {
        if layer.streams.is_empty() {
            return Err(format!("capture layer {il} has no streams"));
        }
        let dims = [cfg.hyper_connections, cfg.n_embd, 1, 1];
        if layer.streams.len() != dims[0] * dims[1] {
            return Err(format!(
                "capture layer {il}: streams length {} != {} x {}",
                layer.streams.len(),
                dims[0],
                dims[1]
            ));
        }
        let mut l_out = Vec::with_capacity(layer.streams.len());
        for i in 0..cfg.n_embd {
            for stream in 0..cfg.hyper_connections {
                l_out.push(layer.streams[stream * cfg.n_embd + i]);
            }
        }
        write_manifest_row(
            dir,
            &mut manifest,
            &format!("l_out-{il}"),
            "f32",
            &dims,
            &f32_bytes(&l_out),
        )?;
    }
    if capture.result_norm.len() != cfg.n_embd {
        return Err(format!(
            "capture result_norm length {} != {}",
            capture.result_norm.len(),
            cfg.n_embd
        ));
    }
    write_manifest_row(
        dir,
        &mut manifest,
        "result_norm",
        "f32",
        &[cfg.n_embd, 1, 1, 1],
        &f32_bytes(&capture.result_norm),
    )?;

    for (il, layer) in capture.layers.iter().enumerate() {
        let topk = match &layer.topk {
            Some(v) => v,
            None => continue,
        };
        if topk.len() != cfg.n_expert_used {
            return Err(format!(
                "capture layer {il}: topk length {} != {}",
                topk.len(),
                cfg.n_expert_used
            ));
        }
        let topk_i32 = topk
            .iter()
            .map(|&v| i32::try_from(v).map_err(|_| format!("expert id {v} too large")))
            .collect::<Result<Vec<_>, _>>()?;
        let mut topk_bytes = Vec::with_capacity(topk.len() * 4);
        for &v in &topk_i32 {
            topk_bytes.extend_from_slice(&v.to_le_bytes());
        }
        write_manifest_row(
            dir,
            &mut manifest,
            &format!("ffn_moe_topk-{il}"),
            "i32",
            &[cfg.n_expert_used, 1, 1, 1],
            &topk_bytes,
        )?;

        let weights = layer
            .weights
            .as_ref()
            .ok_or_else(|| format!("capture layer {il}: missing weights"))?;
        if weights.len() != cfg.n_expert_used {
            return Err(format!(
                "capture layer {il}: weights length {} != {}",
                weights.len(),
                cfg.n_expert_used
            ));
        }
        write_manifest_row(
            dir,
            &mut manifest,
            &format!("ffn_moe_weights-{il}"),
            "f32",
            &[1, cfg.n_expert_used, 1, 1],
            &f32_bytes(weights),
        )?;

        let f = cfg.n_ff_exp[il];
        let d = cfg.moe_latent_size;
        let up = layer
            .up
            .as_ref()
            .ok_or_else(|| format!("capture layer {il}: missing up"))?;
        if up.len() != f * cfg.n_expert_used {
            return Err(format!(
                "capture layer {il}: up length {} != {} x {}",
                up.len(),
                f,
                cfg.n_expert_used
            ));
        }
        write_manifest_row(
            dir,
            &mut manifest,
            &format!("ffn_moe_up-{il}"),
            "f32",
            &[f, cfg.n_expert_used, 1, 1],
            &f32_bytes(up),
        )?;

        let down = layer
            .down
            .as_ref()
            .ok_or_else(|| format!("capture layer {il}: missing down"))?;
        if down.len() != d * cfg.n_expert_used {
            return Err(format!(
                "capture layer {il}: down length {} != {} x {}",
                down.len(),
                d,
                cfg.n_expert_used
            ));
        }
        write_manifest_row(
            dir,
            &mut manifest,
            &format!("ffn_moe_down-{il}"),
            "f32",
            &[d, cfg.n_expert_used, 1, 1],
            &f32_bytes(down),
        )?;
    }
    fs::write(dir.join("manifest.tsv"), manifest)
        .map_err(|e| format!("failed to write capture manifest: {e}"))?;
    Ok(())
}

fn transposed_streams(streams: &[f32], cfg: &NanoConfig) -> Vec<f32> {
    let mut out = Vec::with_capacity(streams.len());
    for i in 0..cfg.n_embd {
        for stream in 0..cfg.hyper_connections {
            out.push(streams[stream * cfg.n_embd + i]);
        }
    }
    out
}

fn write_capture_part(
    dir: &Path,
    manifest: &mut String,
    name: &str,
    dims: &[usize],
    values: &[f32],
) -> Result<(), String> {
    let expected: usize = dims.iter().product();
    if values.len() != expected {
        return Err(format!(
            "capture part {name}: {} values != {expected} from dims {dims:?}",
            values.len()
        ));
    }
    write_manifest_row(dir, manifest, name, "f32", dims, &f32_bytes(values))
}

fn write_capture_part_i32(
    dir: &Path,
    manifest: &mut String,
    name: &str,
    dims: &[usize],
    values: &[u32],
) -> Result<(), String> {
    let expected: usize = dims.iter().product();
    if values.len() != expected {
        return Err(format!(
            "capture part {name}: {} values != {expected} from dims {dims:?}",
            values.len()
        ));
    }
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        let v = i32::try_from(v).map_err(|_| format!("capture part {name}: index {v} too large"))?;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    write_manifest_row(dir, manifest, name, "i32", dims, &bytes)
}

fn require_capture_part<'a>(value: &'a Option<Vec<f32>>, name: &str) -> Result<&'a [f32], String> {
    value
        .as_deref()
        .ok_or_else(|| format!("capture part {name} is missing"))
}

fn captured_parts<'a>(
    capture: &'a mut Option<&mut NanoCapture>,
    il: usize,
) -> Option<&'a mut LayerParts> {
    capture
        .as_deref_mut()?
        .parts
        .as_mut()
        .map(|parts| &mut parts[il])
}

/// Write the default capture followed by the extra one-token intermediates
/// enabled by `--capture-parts`.  The additional rows are appended after the
/// default rows in a deterministic order: `embedding` first, then for every
/// layer the attention inputs/update, MoE shortcut, FFN input/update, dense
/// FFN intermediates and shared-expert intermediates as applicable.
pub fn write_capture_parts(
    dir: &Path,
    capture: &NanoCapture,
    cfg: &NanoConfig,
) -> Result<(), String> {
    write_capture(dir, capture, cfg)?;
    let parts = capture
        .parts
        .as_ref()
        .ok_or("capture was not created with parts enabled")?;
    if parts.len() != cfg.n_layer {
        return Err(format!(
            "capture parts has {} layers, expected {}",
            parts.len(),
            cfg.n_layer
        ));
    }
    let mut manifest = fs::read_to_string(dir.join("manifest.tsv"))
        .map_err(|e| format!("failed to read capture manifest: {e}"))?;
    let gdp_states = if capture.gdp {
        Some(
            capture
                .gdp_states
                .as_ref()
                .ok_or("capture-gdp was requested but no GDP state was snapshotted")?,
        )
    } else {
        None
    };

    write_capture_part(
        dir,
        &mut manifest,
        "embedding",
        &[cfg.n_embd, 1, 1, 1],
        &capture.embedding,
    )?;

    for (il, p) in parts.iter().enumerate() {
        write_capture_part(
            dir,
            &mut manifest,
            &format!("attn_norm_out-{il}"),
            &[cfg.n_embd, 1, 1, 1],
            &p.attn_norm_out,
        )?;
        write_capture_part(
            dir,
            &mut manifest,
            &format!("attn_update-{il}"),
            &[cfg.n_embd, 1, 1, 1],
            &p.attn_update,
        )?;
        let streams = transposed_streams(&p.streams_after_attn, cfg);
        write_capture_part(
            dir,
            &mut manifest,
            &format!("streams_after_attn-{il}"),
            &[cfg.hyper_connections, cfg.n_embd, 1, 1],
            &streams,
        )?;

        if cfg.is_moe(il) {
            let name = format!("moe_shortcut-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.n_embd, 1, 1, 1],
                require_capture_part(&p.moe_shortcut, &name)?,
            )?;
        }
        if cfg.has_ffn(il) {
            let name = format!("ffn_norm_out-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.n_embd, 1, 1, 1],
                require_capture_part(&p.ffn_norm_out, &name)?,
            )?;
            let name = format!("ffn_update-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.n_embd, 1, 1, 1],
                require_capture_part(&p.ffn_update, &name)?,
            )?;
        }
        if cfg.is_dense_ffn(il) {
            let name = format!("dense_up-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.n_ff[il], 1, 1, 1],
                require_capture_part(&p.dense_up, &name)?,
            )?;
            let name = format!("dense_act-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.n_ff[il], 1, 1, 1],
                require_capture_part(&p.dense_act, &name)?,
            )?;
            let name = format!("dense_down-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.n_embd, 1, 1, 1],
                require_capture_part(&p.dense_down, &name)?,
            )?;
        }
        if cfg.is_moe(il) {
            let name = format!("shared_up-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.n_ff_exp[il], 1, 1, 1],
                require_capture_part(&p.shared_up, &name)?,
            )?;
            let name = format!("shared_act-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.n_ff_exp[il], 1, 1, 1],
                require_capture_part(&p.shared_act, &name)?,
            )?;
            let name = format!("shared_down-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.n_embd, 1, 1, 1],
                require_capture_part(&p.shared_down, &name)?,
            )?;
        }
        if let Some(states) = gdp_states {
            if cfg.is_gdp(il) {
                let h = cfg.ssm_group_count;
                let d = cfg.ssm_state_size;
                let dv = cfg.ssm_inner_size / h;
                let r = GDP_HOUSEHOLDER_COUNT;
                let channels = h * (d + r * (d + dv));
                let names: [(&str, &[usize], &Option<Vec<f32>>); 11] = [
                    ("gdp_q_raw", &[h * d], &p.gdp_q_raw),
                    ("gdp_k_raw", &[r * h * d], &p.gdp_k_raw),
                    ("gdp_v_raw", &[r * h * dv], &p.gdp_v_raw),
                    ("gdp_beta_lin", &[r * h], &p.gdp_beta_lin),
                    ("gdp_alpha_lin", &[h], &p.gdp_alpha_lin),
                    ("gdp_q_norm", &[h * d], &p.gdp_q_norm),
                    ("gdp_k_norm", &[r * h * d], &p.gdp_k_norm),
                    ("gdp_v", &[r * h * dv], &p.gdp_v),
                    ("gdp_beta", &[r * h], &p.gdp_beta),
                    ("gdp_g", &[h], &p.gdp_g),
                    ("gdp_out", &[h * dv], &p.gdp_out),
                ];
                for (base, dims, value) in names {
                    let name = format!("{base}-{il}");
                    let full = [dims[0], 1, 1, 1];
                    write_capture_part(
                        dir,
                        &mut manifest,
                        &name,
                        &full,
                        require_capture_part(value, &name)?,
                    )?;
                }
                let name = format!("gdp_gated_norm-{il}");
                write_capture_part(
                    dir,
                    &mut manifest,
                    &name,
                    &[h * dv, 1, 1, 1],
                    require_capture_part(&p.gdp_gated_norm, &name)?,
                )?;
                let st = states[il]
                    .as_ref()
                    .ok_or_else(|| format!("layer {il}: GDP state snapshot is missing"))?;
                if st.state.len() != h * d * d
                    || st.conv.len() != (cfg.ssm_conv_kernel - 1) * channels
                {
                    return Err(format!("layer {il}: GDP state snapshot has wrong size"));
                }
                let name = format!("gdp_state-{il}");
                write_capture_part(
                    dir,
                    &mut manifest,
                    &name,
                    &[d, d, h, 1],
                    &st.state,
                )?;
                let name = format!("gdp_conv-{il}");
                write_capture_part(
                    dir,
                    &mut manifest,
                    &name,
                    &[channels, cfg.ssm_conv_kernel - 1, 1, 1],
                    &st.conv,
                )?;
            }
        }
        if capture.sparse && !cfg.is_gdp(il) {
            let name = format!("sp_q-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.key_length, cfg.n_head, 1, 1],
                require_capture_part(&p.sp_q, &name)?,
            )?;
            let name = format!("sp_k-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.key_length, 1, 1, 1],
                require_capture_part(&p.sp_k, &name)?,
            )?;
            let name = format!("sp_v-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.value_length, 1, 1, 1],
                require_capture_part(&p.sp_v, &name)?,
            )?;
            let name = format!("sp_idx_k_raw-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.indexer_head_size, 1, 1, 1],
                require_capture_part(&p.sp_idx_k_raw, &name)?,
            )?;
            let name = format!("sp_idx_k-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.indexer_head_size, 1, 1, 1],
                require_capture_part(&p.sp_idx_k, &name)?,
            )?;
            let name = format!("sp_idx_q_norm-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.n_embd, 1, 1, 1],
                require_capture_part(&p.sp_idx_q_norm, &name)?,
            )?;
            let name = format!("sp_idx_q-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.indexer_head_size, cfg.indexer_n_head, 1, 1],
                require_capture_part(&p.sp_idx_q, &name)?,
            )?;
            let name = format!("sp_idx_w_raw-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.indexer_n_head, 1, 1, 1],
                require_capture_part(&p.sp_idx_w_raw, &name)?,
            )?;
            let name = format!("sp_idx_w-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.indexer_n_head, 1, 1, 1],
                require_capture_part(&p.sp_idx_w, &name)?,
            )?;
            let name = format!("sp_idx_scores-{il}");
            let scores = require_capture_part(&p.sp_idx_scores, &name)?;
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[scores.len(), 1, 1, 1],
                scores,
            )?;
            let name = format!("sp_idx_topk-{il}");
            let topk = p
                .sp_idx_topk
                .as_deref()
                .ok_or_else(|| format!("capture part {name} is missing"))?;
            write_capture_part_i32(
                dir,
                &mut manifest,
                &name,
                &[topk.len(), 1, 1, 1],
                topk,
            )?;
            let name = format!("sp_attn_out-{il}");
            write_capture_part(
                dir,
                &mut manifest,
                &name,
                &[cfg.value_length, cfg.n_head, 1, 1],
                require_capture_part(&p.sp_attn_out, &name)?,
            )?;
        }
    }
    fs::write(dir.join("manifest.tsv"), manifest)
        .map_err(|e| format!("failed to write capture manifest: {e}"))?;
    Ok(())
}

/// SWIKLOG1 logits file: magic, version, n_tokens, n_vocab, token ids, and one
/// row of vocab logits per token.  Positions the caller did not compute are
/// written as NaN; a reader must inspect the caller's `logits_from` or skip
/// non-finite rows.
pub fn write_swiklog1(
    path: &Path,
    token_ids: &[u32],
    n_vocab: usize,
    rows: &[Option<Vec<f32>>],
) -> Result<(), String> {
    if token_ids.len() != rows.len() {
        return Err(format!(
            "SWIKLOG1: {} token ids but {} logits rows",
            token_ids.len(),
            rows.len()
        ));
    }
    let mut f = BufWriter::new(
        File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?,
    );
    f.write_all(b"SWIKLOG1").map_err(|e| e.to_string())?;
    f.write_all(&1u32.to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&(token_ids.len() as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&(n_vocab as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    for &t in token_ids {
        let v = i32::try_from(t).map_err(|_| format!("token id {t} too large"))?;
        f.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    for row in rows {
        match row {
            Some(values) => {
                if values.len() != n_vocab {
                    return Err(format!(
                        "SWIKLOG1 row has {} logits, expected {n_vocab}",
                        values.len()
                    ));
                }
                for &v in values {
                    f.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
            None => {
                for _ in 0..n_vocab {
                    f.write_all(&f32::NAN.to_le_bytes())
                        .map_err(|e| e.to_string())?;
                }
            }
        }
    }
    f.flush().map_err(|e| e.to_string())?;
    Ok(())
}

enum Activation {
    F32,
    Bf16(Vec<f32>),
    Q8K(Vec<Q8KBlock>),
    Q8_0(Vec<Q8_0Block>),
}

fn is_q8k_weight(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::Q4K
            | GgmlType::IQ1M
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ3XXS
            | GgmlType::IQ3S
            | GgmlType::IQ4XS
    )
}

/// Quantize one activation row the way llama.cpp's CPU `mul_mat` does for the
/// given weight type.  The returned quantization is reused for every output
/// row of the matrix, exactly as in ggml's matmul.
fn activation_for(dtype: GgmlType, x: &[f32]) -> Result<Activation, String> {
    if dtype == GgmlType::Q8_0 {
        Ok(Activation::Q8_0(quant::quantize_q8_0(x)?))
    } else if is_q8k_weight(dtype) {
        Ok(Activation::Q8K(quant::quantize_q8k(x)?))
    } else if dtype == GgmlType::BF16 {
        // ggml's BF16 type has vec_dot_type = BF16: the F32 activation is
        // rounded to BF16 before the dot product.
        Ok(Activation::Bf16(
            x.iter().map(|&v| bf16::from_f32(v).to_f32()).collect(),
        ))
    } else if matches!(dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
        Ok(Activation::F32)
    } else {
        Err(format!("unsupported CPU matmul weight type {dtype:?}"))
    }
}

fn dot_with_activation(
    dtype: GgmlType,
    row: &[u8],
    x: &[f32],
    act: &Activation,
) -> Result<f32, String> {
    match act {
        Activation::F32 => quant::dot_row_f32(dtype, row, x),
        Activation::Bf16(xb) => quant::dot_row_f32(dtype, row, xb),
        Activation::Q8K(q) => quant::dot_row_q8k(dtype, row, q),
        Activation::Q8_0(q) => quant::dot_row_q8_0(dtype, row, q),
    }
}

impl NanoCpuModel {
    pub fn open(path: &Path) -> Result<Self, String> {
        let gguf = GgufFile::open(path)?;
        let cfg = NanoConfig::from_gguf(&gguf)?;
        Ok(Self {
            gguf,
            cfg,
            path: path.to_path_buf(),
        })
    }

    pub fn new_state(&self) -> NanoCpuState {
        NanoCpuState::new(&self.cfg)
    }

    fn load_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        let info = self.gguf.tensor_info(name)?;
        let n = info.num_elements();
        let bytes = self.gguf.tensor_bytes(info);
        let mut out = vec![0.0f32; n];
        quant::dequantize_row(info.dtype, bytes, &mut out)
            .map_err(|e| format!("{name}: {e}"))?;
        Ok(out)
    }

    fn embedding(&self, token: u32) -> Result<Vec<f32>, String> {
        if token as usize >= self.cfg.n_vocab {
            return Err(format!(
                "token id {token} is outside the vocabulary ({})",
                self.cfg.n_vocab
            ));
        }
        let info = self.gguf.tensor_info("token_embd.weight")?;
        if info.dims.len() != 2 || info.dims[0] != self.cfg.n_embd {
            return Err(format!(
                "unexpected token_embd.weight dims {:?}",
                info.dims
            ));
        }
        let row_bytes = quant::row_bytes(info.dtype, info.dims[0])?;
        let bytes = self.gguf.tensor_bytes(info);
        let start = token as usize * row_bytes;
        if start + row_bytes > bytes.len() {
            return Err(format!(
                "token_embd.weight row {token} is outside the tensor"
            ));
        }
        let mut out = vec![0.0f32; self.cfg.n_embd];
        quant::dequantize_row(info.dtype, &bytes[start..start + row_bytes], &mut out)?;
        Ok(out)
    }

    fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let info = self.gguf.tensor_info(name)?;
        if info.dims.len() != 2 {
            return Err(format!("{name}: expected a 2D matrix, got {:?}", info.dims));
        }
        let cols = info.dims[0];
        let rows = info.dims[1];
        if x.len() != cols {
            return Err(format!(
                "{name}: input length {} does not match {cols}",
                x.len()
            ));
        }
        let dtype = info.dtype;
        let act = activation_for(dtype, x)?;
        let row_bytes = quant::row_bytes(dtype, cols)?;
        let bytes = self.gguf.tensor_bytes(info);
        if bytes.len() != rows * row_bytes {
            return Err(format!(
                "{name}: byte size {} does not match {rows} rows of {row_bytes}",
                bytes.len()
            ));
        }
        let parts: Vec<Result<f32, String>> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
                dot_with_activation(dtype, row, x, &act)
            })
            .collect();
        parts.into_iter().collect()
    }

    /// Read the hyper-connection streams: weighted sum across the three
    /// streams, then RMSNorm with the layer's norm weight.
    fn read_streams(
        &self,
        streams: &[f32],
        read_name: &str,
        norm_name: &str,
    ) -> Result<Vec<f32>, String> {
        let s = self.cfg.hyper_connections;
        let e = self.cfg.n_embd;
        if streams.len() != s * e {
            return Err(format!(
                "streams length {} does not match {} x {e}",
                streams.len(),
                s
            ));
        }
        let w = self.load_vec(read_name)?;
        if w.len() != s {
            return Err(format!("{read_name}: expected {s} weights, got {}", w.len()));
        }
        let norm = self.load_vec(norm_name)?;
        if norm.len() != e {
            return Err(format!("{norm_name}: expected {e} weights, got {}", norm.len()));
        }
        let mut sum = vec![0.0f32; e];
        for stream in 0..s {
            let ws = w[stream];
            let base = stream * e;
            for i in 0..e {
                sum[i] += ws * streams[base + i];
            }
        }
        rms_norm_into(&sum, &norm, self.cfg.rms_eps)
    }

    /// Write an update back to the streams:
    /// `new[o] = sum_i mix[i][o] * streams[i] + write[o] * update`.
    fn write_streams(
        &self,
        streams: &mut [f32],
        mix_name: &str,
        write_name: &str,
        update: &[f32],
    ) -> Result<(), String> {
        let s = self.cfg.hyper_connections;
        let e = self.cfg.n_embd;
        if update.len() != e {
            return Err(format!("update length {} does not match {e}", update.len()));
        }
        let mix = self.load_vec(mix_name)?;
        let w = self.load_vec(write_name)?;
        if mix.len() != s * s || w.len() != s {
            return Err(format!(
                "{mix_name}/{write_name}: expected {s}x{s} and {s} weights, got {} and {}",
                mix.len(),
                w.len()
            ));
        }
        let mut new_streams = vec![0.0f32; s * e];
        for out_stream in 0..s {
            let mix_row = out_stream * s;
            let wout = w[out_stream];
            for i in 0..e {
                let mut v = 0.0f32;
                for in_stream in 0..s {
                    v += mix[mix_row + in_stream] * streams[in_stream * e + i];
                }
                new_streams[out_stream * e + i] = v + wout * update[i];
            }
        }
        streams.copy_from_slice(&new_streams);
        Ok(())
    }

    fn dense_ffn(
        &self,
        il: usize,
        x: &[f32],
        parts: Option<&mut LayerParts>,
    ) -> Result<Vec<f32>, String> {
        let up_name = format!("blk.{il}.ffn_up.weight");
        let down_name = format!("blk.{il}.ffn_down.weight");
        let up = self.matvec(&up_name, x)?;
        let act = up.iter().map(|&v| relu_sqr(v)).collect::<Vec<_>>();
        let down = self.matvec(&down_name, &act)?;
        if let Some(p) = parts {
            p.dense_up = Some(up);
            p.dense_act = Some(act);
            p.dense_down = Some(down.clone());
        }
        Ok(down)
    }

    /// Expert input latent (`ffn_latent_down(routed)`) before Q8_K
    /// quantization.  Public for the direct single-expert comparison.
    pub fn moe_latent(&self, il: usize, routed: &[f32]) -> Result<Vec<f32>, String> {
        let name = format!("blk.{il}.ffn_latent_down.weight");
        let latent = self.matvec(&name, routed)?;
        if latent.len() != self.cfg.moe_latent_size {
            return Err(format!(
                "{name}: expected {} outputs, got {}",
                self.cfg.moe_latent_size,
                latent.len()
            ));
        }
        Ok(latent)
    }

    /// Compute one expert's full up and down output from `latent` using the
    /// same Q8_K activation, integer dot and `relu_sqr` rules as `moe_layer`.
    /// Returns `(up_before_activation, down)`.  `expert` is the expert id (not
    /// the router choice position).
    pub fn moe_expert(
        &self,
        il: usize,
        latent: &[f32],
        expert: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let cfg = &self.cfg;
        let d = cfg.moe_latent_size;
        let f = cfg.n_ff_exp[il];
        let n_expert = cfg.n_expert;
        if latent.len() != d {
            return Err(format!(
                "layer {il}: latent length {} != {d}",
                latent.len()
            ));
        }
        if expert >= n_expert {
            return Err(format!(
                "layer {il}: expert {expert} >= n_expert {n_expert}"
            ));
        }
        let up_name = format!("blk.{il}.ffn_up_exps.weight");
        let down_name = format!("blk.{il}.ffn_down_exps.weight");
        let up_info = self.gguf.tensor_info(&up_name)?;
        let down_info = self.gguf.tensor_info(&down_name)?;
        if up_info.dims.len() != 3
            || up_info.dims[0] != d
            || up_info.dims[1] != f
            || up_info.dims[2] != n_expert
        {
            return Err(format!(
                "{up_name}: unexpected dims {:?}",
                up_info.dims
            ));
        }
        if down_info.dims.len() != 3
            || down_info.dims[0] != f
            || down_info.dims[1] != d
            || down_info.dims[2] != n_expert
        {
            return Err(format!(
                "{down_name}: unexpected dims {:?}",
                down_info.dims
            ));
        }
        let up_dtype = up_info.dtype;
        let down_dtype = down_info.dtype;
        if !is_q8k_weight(up_dtype) || !is_q8k_weight(down_dtype) {
            return Err(format!(
                "layer {il}: expert weights must be 256-block IQ/Q4_K types, got {up_dtype:?}/{down_dtype:?}"
            ));
        }
        let up_bytes = self.gguf.tensor_bytes(up_info);
        let down_bytes = self.gguf.tensor_bytes(down_info);
        let up_per_expert = up_info.byte_size() / n_expert;
        let down_per_expert = down_info.byte_size() / n_expert;
        let up_row_bytes = quant::row_bytes(up_dtype, d)?;
        let down_row_bytes = quant::row_bytes(down_dtype, f)?;
        if up_bytes.len() != up_per_expert * n_expert
            || down_bytes.len() != down_per_expert * n_expert
        {
            return Err(format!("layer {il}: expert tensor byte size mismatch"));
        }
        let up_start = expert * up_per_expert;
        let down_start = expert * down_per_expert;
        let up_slice = &up_bytes[up_start..up_start + up_per_expert];
        let down_slice = &down_bytes[down_start..down_start + down_per_expert];

        let q_latent = quant::quantize_q8k(latent)?;
        let up_parts: Vec<Result<f32, String>> = (0..f)
            .into_par_iter()
            .map(|r| {
                let row = &up_slice[r * up_row_bytes..(r + 1) * up_row_bytes];
                quant::dot_row_q8k(up_dtype, row, &q_latent)
            })
            .collect();
        let up = up_parts.into_iter().collect::<Result<Vec<f32>, String>>()?;
        let act = up.iter().map(|&v| relu_sqr(v)).collect::<Vec<_>>();
        let q_act = quant::quantize_q8k(&act)?;
        let down_parts: Vec<Result<f32, String>> = (0..d)
            .into_par_iter()
            .map(|r| {
                let row = &down_slice[r * down_row_bytes..(r + 1) * down_row_bytes];
                quant::dot_row_q8k(down_dtype, row, &q_act)
            })
            .collect();
        let down = down_parts
            .into_iter()
            .collect::<Result<Vec<f32>, String>>()?;
        Ok((up, down))
    }

    /// Compute one MoE layer from the post-attention FFN input (`x`) and the
    /// pre-attention router shortcut (`routed`).  Public so diagnostics can
    /// compare a single GPU MoE layer against the CPU rule on captured inputs.
    pub fn moe_layer(
        &self,
        il: usize,
        x: &[f32],
        routed: &[f32],
        mut capture: Option<&mut LayerCapture>,
        parts: Option<&mut LayerParts>,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let e = cfg.n_embd;
        let d = cfg.moe_latent_size;
        let f = cfg.n_ff_exp[il];
        let n_expert = cfg.n_expert;
        let used = cfg.n_expert_used;
        if x.len() != e || routed.len() != e {
            return Err(format!(
                "layer {il}: shared input/routed length mismatch ({}, {e})",
                x.len()
            ));
        }

        let gate_name = format!("blk.{il}.ffn_gate_inp.weight");
        let bias_name = format!("blk.{il}.exp_probs_b.bias");
        let latent_down_name = format!("blk.{il}.ffn_latent_down.weight");
        let latent_up_name = format!("blk.{il}.ffn_latent_up.weight");
        let routed_norm_name = format!("blk.{il}.ffn_routed_norm.weight");
        let up_exps_name = format!("blk.{il}.ffn_up_exps.weight");
        let down_exps_name = format!("blk.{il}.ffn_down_exps.weight");
        let up_shared_name = format!("blk.{il}.ffn_up_shexp.weight");
        let down_shared_name = format!("blk.{il}.ffn_down_shexp.weight");

        let logits = self.matvec(&gate_name, routed)?;
        if logits.len() != n_expert {
            return Err(format!(
                "{gate_name}: expected {n_expert} outputs, got {}",
                logits.len()
            ));
        }
        let bias = self.load_vec(&bias_name)?;
        if bias.len() != n_expert {
            return Err(format!(
                "{bias_name}: expected {n_expert} values, got {}",
                bias.len()
            ));
        }
        let probs = logits.iter().map(|&v| sigmoid(v)).collect::<Vec<_>>();
        let selection = (0..n_expert)
            .map(|i| {
                if cfg.router_bias_on_logits {
                    logits[i] + bias[i]
                } else {
                    probs[i] + bias[i]
                }
            })
            .collect::<Vec<_>>();
        let mut order = (0..n_expert).collect::<Vec<_>>();
        // ggml argsort_top_k uses descending value; equal scores have no
        // guaranteed order.  Use ascending id as a deterministic tie break.
        order.sort_by(|&a, &b| {
            selection[b]
                .partial_cmp(&selection[a])
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let top = &order[..used];
        let raw_weights = top.iter().map(|&i| probs[i]).collect::<Vec<_>>();

        let combine_weights = if cfg.expert_weights_norm {
            let mut sum = 0.0f32;
            for &w in &raw_weights {
                sum += w;
            }
            let sum = sum.max(6.103515625e-5f32);
            raw_weights
                .iter()
                .map(|&w| (w / sum) * cfg.expert_weights_scale)
                .collect::<Vec<_>>()
        } else {
            raw_weights
                .iter()
                .map(|&w| w * cfg.expert_weights_scale)
                .collect::<Vec<_>>()
        };

        let latent = self.matvec(&latent_down_name, routed)?;
        if latent.len() != d {
            return Err(format!(
                "{latent_down_name}: expected {d} outputs, got {}",
                latent.len()
            ));
        }

        // The expert input is the latent vector, quantized once to Q8_K and
        // shared by all selected experts.  Each expert's up product is an
        // integer sum per 256-element block, then the relu-square activation
        // is quantized once for all down products.
        let q_latent = quant::quantize_q8k(&latent)?;
        let up_info = self.gguf.tensor_info(&up_exps_name)?;
        let down_info = self.gguf.tensor_info(&down_exps_name)?;
        if up_info.dims.len() != 3
            || up_info.dims[0] != d
            || up_info.dims[1] != f
            || up_info.dims[2] != n_expert
        {
            return Err(format!(
                "{up_exps_name}: unexpected dims {:?}",
                up_info.dims
            ));
        }
        if down_info.dims.len() != 3
            || down_info.dims[0] != f
            || down_info.dims[1] != d
            || down_info.dims[2] != n_expert
        {
            return Err(format!(
                "{down_exps_name}: unexpected dims {:?}",
                down_info.dims
            ));
        }
        let up_dtype = up_info.dtype;
        let down_dtype = down_info.dtype;
        if !is_q8k_weight(up_dtype) || !is_q8k_weight(down_dtype) {
            return Err(format!(
                "layer {il}: expert weights must be 256-block IQ/Q4_K types, got {up_dtype:?}/{down_dtype:?}"
            ));
        }
        let up_bytes = self.gguf.tensor_bytes(up_info);
        let down_bytes = self.gguf.tensor_bytes(down_info);
        let up_per_expert = up_info.byte_size() / n_expert;
        let down_per_expert = down_info.byte_size() / n_expert;
        let up_row_bytes = quant::row_bytes(up_dtype, d)?;
        let down_row_bytes = quant::row_bytes(down_dtype, f)?;
        if up_bytes.len() != up_per_expert * n_expert
            || down_bytes.len() != down_per_expert * n_expert
        {
            return Err(format!("layer {il}: expert tensor byte size mismatch"));
        }

        let capture_up = capture.as_ref().map(|_| vec![0.0f32; used * f]);
        let capture_down = capture.as_ref().map(|_| vec![0.0f32; used * d]);
        // The binding is immutable above; create mutable copies only when the
        // optional capture is requested.
        let mut capture_up = capture_up;
        let mut capture_down = capture_down;

        let mut routed_result = vec![0.0f32; d];
        for (choice, &expert) in top.iter().enumerate() {
            let up_start = expert * up_per_expert;
            let down_start = expert * down_per_expert;
            let up_slice = &up_bytes[up_start..up_start + up_per_expert];
            let down_slice = &down_bytes[down_start..down_start + down_per_expert];
            let up_parts: Vec<Result<f32, String>> = (0..f)
                .into_par_iter()
                .map(|r| {
                    let row = &up_slice[r * up_row_bytes..(r + 1) * up_row_bytes];
                    quant::dot_row_q8k(up_dtype, row, &q_latent)
                })
                .collect();
            let up = up_parts.into_iter().collect::<Result<Vec<f32>, String>>()?;
            let act = up.iter().map(|&v| relu_sqr(v)).collect::<Vec<_>>();
            let q_act = quant::quantize_q8k(&act)?;
            let down_parts: Vec<Result<f32, String>> = (0..d)
                .into_par_iter()
                .map(|r| {
                    let row = &down_slice[r * down_row_bytes..(r + 1) * down_row_bytes];
                    quant::dot_row_q8k(down_dtype, row, &q_act)
                })
                .collect();
            let down = down_parts
                .into_iter()
                .collect::<Result<Vec<f32>, String>>()?;
            let w = combine_weights[choice];
            for i in 0..d {
                routed_result[i] += down[i] * w;
            }
            if let Some(ref mut v) = capture_up {
                v[choice * f..(choice + 1) * f].copy_from_slice(&up);
            }
            if let Some(ref mut v) = capture_down {
                v[choice * d..(choice + 1) * d].copy_from_slice(&down);
            }
        }

        let routed_norm = self.load_vec(&routed_norm_name)?;
        if routed_norm.len() != d {
            return Err(format!(
                "{routed_norm_name}: expected {d} weights, got {}",
                routed_norm.len()
            ));
        }
        let routed_norm = rms_norm_into(&routed_result, &routed_norm, cfg.rms_eps)?;
        let latent_up = self.matvec(&latent_up_name, &routed_norm)?;
        if latent_up.len() != e {
            return Err(format!(
                "{latent_up_name}: expected {e} outputs, got {}",
                latent_up.len()
            ));
        }

        // The shared expert uses the post-attention input, not `routed`.
        let shared_up = self.matvec(&up_shared_name, x)?;
        let shared_act = shared_up.iter().map(|&v| relu_sqr(v)).collect::<Vec<_>>();
        let shared_down = self.matvec(&down_shared_name, &shared_act)?;
        if shared_down.len() != e {
            return Err(format!(
                "{down_shared_name}: expected {e} outputs, got {}",
                shared_down.len()
            ));
        }
        let mut out = shared_down;
        if let Some(p) = parts {
            p.shared_up = Some(shared_up);
            p.shared_act = Some(shared_act);
            p.shared_down = Some(out.clone());
        }
        for i in 0..e {
            out[i] += latent_up[i];
        }

        if let Some(cap) = capture.as_deref_mut() {
            cap.topk = Some(top.iter().map(|&i| i as u32).collect());
            cap.weights = Some(raw_weights);
            cap.up = capture_up;
            cap.down = capture_down;
        }
        Ok(out)
    }

    fn gdp_layer(
        &self,
        il: usize,
        x: &[f32],
        state: &mut NanoCpuState,
        mut parts: Option<&mut LayerParts>,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let h = cfg.ssm_group_count;
        let d = cfg.ssm_state_size;
        let dv = cfg.ssm_inner_size / h;
        let r = GDP_HOUSEHOLDER_COUNT;
        let kernel = cfg.ssm_conv_kernel;
        let channels = h * (d + r * (d + dv));
        let e = cfg.n_embd;
        if x.len() != e {
            return Err(format!("layer {il}: GDP input length {} != {e}", x.len()));
        }

        let q_lin = self.matvec(&format!("blk.{il}.attn_q.weight"), x)?;
        let k_lin = self.matvec(&format!("blk.{il}.attn_k.weight"), x)?;
        let v_lin = self.matvec(&format!("blk.{il}.attn_v.weight"), x)?;
        if q_lin.len() != h * d
            || k_lin.len() != h * r * d
            || v_lin.len() != h * r * dv
            || q_lin.len() + k_lin.len() + v_lin.len() != channels
        {
            return Err(format!(
                "layer {il}: GDP linear outputs have unexpected sizes {}/{}/{} (channels {channels})",
                q_lin.len(),
                k_lin.len(),
                v_lin.len()
            ));
        }
        if let Some(p) = parts.as_deref_mut() {
            p.gdp_q_raw = Some(q_lin.clone());
            p.gdp_k_raw = Some(k_lin.clone());
            p.gdp_v_raw = Some(v_lin.clone());
        }
        let mut qkv = Vec::with_capacity(channels);
        qkv.extend_from_slice(&q_lin);
        qkv.extend_from_slice(&k_lin);
        qkv.extend_from_slice(&v_lin);

        let conv_w = self.load_vec(&format!("blk.{il}.ssm_conv1d.weight"))?;
        if conv_w.len() != kernel * channels {
            return Err(format!(
                "layer {il}: ssm_conv1d.weight has {} values, expected {}",
                conv_w.len(),
                kernel * channels
            ));
        }
        let st = state
            .gdp[il]
            .as_mut()
            .ok_or_else(|| format!("layer {il} is not a GDP layer"))?;
        if st.conv.len() != (kernel - 1) * channels {
            return Err(format!("layer {il}: GDP conv state has wrong length"));
        }
        let mut mixed = vec![0.0f32; channels];
        for c in 0..channels {
            let mut sum = 0.0f32;
            for j in 0..kernel - 1 {
                sum += st.conv[j * channels + c] * conv_w[c * kernel + j];
            }
            sum += qkv[c] * conv_w[c * kernel + (kernel - 1)];
            mixed[c] = silu(sum);
        }
        // Advance the causal convolution history: keep the last `kernel-1`
        // channel vectors (oldest first) and append today's qkv.
        st.conv.copy_within(channels.., 0);
        let tail = st.conv.len() - channels;
        st.conv[tail..].copy_from_slice(&qkv);

        let beta_lin = self.matvec(&format!("blk.{il}.ssm_beta.weight"), x)?;
        let alpha_lin = self.matvec(&format!("blk.{il}.ssm_alpha.weight"), x)?;
        let dt_b = self.load_vec(&format!("blk.{il}.ssm_dt.bias"))?;
        let a = self.load_vec(&format!("blk.{il}.ssm_a.weight"))?;
        if beta_lin.len() != h * r || alpha_lin.len() != h || dt_b.len() != h || a.len() != h {
            return Err(format!("layer {il}: GDP gate tensors have unexpected sizes"));
        }
        if let Some(p) = parts.as_deref_mut() {
            p.gdp_beta_lin = Some(beta_lin.clone());
            p.gdp_alpha_lin = Some(alpha_lin.clone());
        }
        let beta = beta_lin.iter().map(|&v| sigmoid(v)).collect::<Vec<_>>();
        let mut g = vec![0.0f32; h];
        for head in 0..h {
            g[head] = a[head] * softplus(alpha_lin[head] + dt_b[head]);
            if cfg.ssm_decay_min < 0.0 {
                g[head] = g[head].clamp(cfg.ssm_decay_min, 0.0);
            }
        }

        // q is real only on the last Householder step.  It is normalized here
        // once per head and used on step r-1.
        let mut q_norm = vec![0.0f32; h * d];
        for head in 0..h {
            let src = &mixed[head * d..(head + 1) * d];
            let (s1, s2) = gdn_l2_scales(src, 1e-6);
            for i in 0..d {
                q_norm[head * d + i] = src[i] * s1 * s2;
            }
        }

        let k_offset = h * d;
        let v_offset = h * d * (1 + r);
        let scale = 1.0 / (d as f32).sqrt();
        let mut out = vec![0.0f32; h * dv];
        let mut captured_k_norm = if parts.is_some() {
            Some(vec![0.0f32; h * r * d])
        } else {
            None
        };
        let mut captured_v = if parts.is_some() {
            Some(vec![0.0f32; h * r * dv])
        } else {
            None
        };

        for head in 0..h {
            let base = head * d * d;
            for step in 0..r {
                if step == 0 {
                    let decay = g[head].exp();
                    for j in 0..d {
                        for i in 0..d {
                            st.state[base + j * d + i] *= decay;
                        }
                    }
                }

                // k is L2-normalized per head and step.  Mixed layout is
                // [step][head][d] for k.
                let k_start = k_offset + step * h * d + head * d;
                let k_src = &mixed[k_start..k_start + d];
                let (ks1, ks2) = gdn_l2_scales(k_src, 1e-6);
                let mut k_norm = [0.0f32; 128];
                if d > k_norm.len() {
                    return Err(format!("GDP state size {d} is not supported"));
                }
                for i in 0..d {
                    k_norm[i] = k_src[i] * ks1 * ks2;
                }
                if let Some(cap) = captured_k_norm.as_mut() {
                    let dst = step * h * d + head * d;
                    cap[dst..dst + d].copy_from_slice(&k_norm[..d]);
                }

                // The linear output is reshaped to {1, h, t*r}: feature
                // `head + h*step`, i.e. step-major with the head fastest.
                let b = beta[head + h * step];
                let v_start = v_offset + step * h * dv + head * dv;
                let v_src = &mixed[v_start..v_start + dv];
                if let Some(cap) = captured_v.as_mut() {
                    let dst = step * h * dv + head * dv;
                    cap[dst..dst + dv].copy_from_slice(v_src);
                }
                let mut delta = [0.0f32; 128];
                for j in 0..d {
                    let row = &st.state[base + j * d..base + (j + 1) * d];
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += row[i] * k_norm[i];
                    }
                    let value = if j < dv { v_src[j] } else { 0.0 };
                    delta[j] = (value - dot) * b;
                }
                for j in 0..d {
                    let dj = delta[j];
                    let row = &mut st.state[base + j * d..base + (j + 1) * d];
                    for i in 0..d {
                        row[i] += k_norm[i] * dj;
                    }
                }

                if step == r - 1 {
                    let qh = &q_norm[head * d..(head + 1) * d];
                    for j in 0..dv {
                        let row = &st.state[base + j * d..base + (j + 1) * d];
                        let mut dot = 0.0f32;
                        for i in 0..d {
                            dot += row[i] * qh[i];
                        }
                        out[head * dv + j] = dot * scale;
                    }
                }
            }
        }
        if let Some(p) = parts.as_deref_mut() {
            p.gdp_q_norm = Some(q_norm.clone());
            p.gdp_k_norm = captured_k_norm;
            p.gdp_v = captured_v;
            p.gdp_beta = Some(beta.clone());
            p.gdp_g = Some(g.clone());
            p.gdp_out = Some(out.clone());
        }

        // Output gate, per-head RMSNorm over dv, ssm_norm, and wo.
        let gate = self.matvec(&format!("blk.{il}.attn_gate.weight"), x)?;
        let ssm_norm = self.load_vec(&format!("blk.{il}.ssm_norm.weight"))?;
        if gate.len() != h * dv || ssm_norm.len() != h * dv {
            return Err(format!(
                "layer {il}: GDP output gate/norm sizes mismatch ({} / {})",
                gate.len(),
                ssm_norm.len()
            ));
        }
        let mut gated = vec![0.0f32; h * dv];
        for head in 0..h {
            let off = head * dv;
            for j in 0..dv {
                gated[off + j] = out[off + j] * silu(gate[off + j]);
            }
        }
        for head in 0..h {
            let off = head * dv;
            let slice = &mut gated[off..off + dv];
            let mut sum = 0.0f64;
            for &v in slice.iter() {
                sum += (v * v) as f64;
            }
            let mean = (sum / dv as f64) as f32;
            let inv = 1.0 / (mean + cfg.rms_eps).sqrt();
            for j in 0..dv {
                slice[j] = slice[j] * inv * ssm_norm[off + j];
            }
        }
        if let Some(p) = parts.as_deref_mut() {
            p.gdp_gated_norm = Some(gated.clone());
        }
        self.matvec(&format!("blk.{il}.attn_output.weight"), &gated)
    }

    /// Run one token through a sparse-attention layer and append it to
    /// `state.kv[il]`.  This is the CPU reference used by the dense captures;
    /// with a pre-filled synthetic cache it can also check the long-context
    /// top-k and selected-cell attention path without running the whole model.
    /// The caller is responsible for advancing `state.pos` after the call.
    pub fn sparse_attention_layer(
        &self,
        il: usize,
        x: &[f32],
        state: &mut NanoCpuState,
        mut parts: Option<&mut LayerParts>,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let n_head = cfg.n_head;
        let kd = cfg.key_length;
        let vd = cfg.value_length;
        let idx_dim = cfg.indexer_head_size;
        let pos = state.pos;
        let e = cfg.n_embd;
        if x.len() != e {
            return Err(format!(
                "layer {il}: attention input length {} != {e}",
                x.len()
            ));
        }
        let q = self.matvec(&format!("blk.{il}.attn_q.weight"), x)?;
        let mut k = self.matvec(&format!("blk.{il}.attn_k.weight"), x)?;
        let mut v = self.matvec(&format!("blk.{il}.attn_v.weight"), x)?;
        if q.len() != n_head * kd || k.len() != kd || v.len() != vd {
            return Err(format!(
                "layer {il}: attention linear sizes unexpected ({}/{}/{})",
                q.len(),
                k.len(),
                v.len()
            ));
        }
        let st = state
            .kv[il]
            .as_mut()
            .ok_or_else(|| format!("layer {il} is not a sparse-attention layer"))?;
        if st.k.len() != pos * kd || st.v.len() != pos * vd || st.idx.len() != pos * idx_dim {
            return Err(format!(
                "layer {il}: KV cache length does not match position {pos}"
            ));
        }
        // llama.cpp's default KV cache is F16: cast the new rows on store.
        for value in k.iter_mut() {
            *value = f16::from_f32(*value).to_f32();
        }
        for value in v.iter_mut() {
            *value = f16::from_f32(*value).to_f32();
        }
        if let Some(p) = parts.as_deref_mut() {
            p.sp_q = Some(q.clone());
            p.sp_k = Some(k.clone());
            p.sp_v = Some(v.clone());
        }
        st.k.extend_from_slice(&k);
        st.v.extend_from_slice(&v);

        // llama.cpp computes and stores the indexer key for every token even
        // while the indexer is inactive.  It is a LayerNorm of the raw
        // 128-wide projection, stored in the cache's F16 format.
        let idx_k_raw = self.matvec(&format!("blk.{il}.indexer.attn_k.weight"), x)?;
        let k_norm_w = self.load_vec(&format!("blk.{il}.indexer.k_norm.weight"))?;
        let k_norm_b = self.load_vec(&format!("blk.{il}.indexer.k_norm.bias"))?;
        if idx_k_raw.len() != idx_dim
            || k_norm_w.len() != idx_dim
            || k_norm_b.len() != idx_dim
        {
            return Err(format!(
                "layer {il}: indexer key sizes unexpected ({}/{}/{}, expected {idx_dim})",
                idx_k_raw.len(),
                k_norm_w.len(),
                k_norm_b.len()
            ));
        }
        let idx_k = sparse::layer_norm(
            &idx_k_raw,
            &k_norm_w,
            &k_norm_b,
            cfg.layer_norm_eps,
        )?;
        if let Some(p) = parts.as_deref_mut() {
            p.sp_idx_k_raw = Some(idx_k_raw.clone());
            p.sp_idx_k = Some(
                idx_k
                    .iter()
                    .map(|&value| f16::from_f32(value).to_f32())
                    .collect(),
            );
        }
        for value in idx_k {
            st.idx.push(f16::from_f32(value).to_f32());
        }

        let n = pos + 1;
        let scale = 1.0 / (kd as f32).sqrt();
        let capture_sparse = parts.is_some();
        let attention_indices = if n > cfg.indexer_top_k || capture_sparse {
            let q_norm_w = self.load_vec(&format!("blk.{il}.indexer.q_norm.weight"))?;
            let q_norm_b = self.load_vec(&format!("blk.{il}.indexer.q_norm.bias"))?;
            if q_norm_w.len() != e || q_norm_b.len() != e {
                return Err(format!(
                    "layer {il}: indexer q norm sizes unexpected ({}/{}, expected {e})",
                    q_norm_w.len(),
                    q_norm_b.len()
                ));
            }
            let q_norm = sparse::layer_norm(x, &q_norm_w, &q_norm_b, cfg.layer_norm_eps)?;
            let idx_q = self.matvec(
                &format!("blk.{il}.indexer.attn_q_b.weight"),
                &q_norm,
            )?;
            let idx_w_raw = self.matvec(&format!("blk.{il}.indexer.proj.weight"), x)?;
            let idx_heads = cfg.indexer_n_head;
            if idx_q.len() != idx_heads * idx_dim || idx_w_raw.len() != idx_heads {
                return Err(format!(
                    "layer {il}: indexer q/weight sizes unexpected ({}/{}, expected {} x {} / {})",
                    idx_q.len(),
                    idx_w_raw.len(),
                    idx_heads,
                    idx_dim,
                    idx_heads
                ));
            }
            let idx_scale = 1.0 / ((idx_heads * idx_dim) as f32).sqrt();
            let idx_w: Vec<f32> = idx_w_raw
                .iter()
                .map(|&value| value * idx_scale)
                .collect();
            let scores = sparse::lightning_indexer_scores(
                &idx_q,
                &st.idx,
                &idx_w,
                idx_heads,
                idx_dim,
            )?;
            if let Some(p) = parts.as_deref_mut() {
                p.sp_idx_q_norm = Some(q_norm.clone());
                p.sp_idx_q = Some(idx_q.clone());
                p.sp_idx_w_raw = Some(idx_w_raw.clone());
                p.sp_idx_w = Some(idx_w.clone());
                p.sp_idx_scores = Some(scores.clone());
            }
            if n > cfg.indexer_top_k {
                let cells = sparse::select_top_k(&scores, cfg.indexer_top_k)?.indices;
                if let Some(p) = parts.as_deref_mut() {
                    p.sp_idx_topk = Some(cells.clone());
                }
                // Attention sums in cache-cell order for a deterministic result.
                let mut sorted = cells;
                sorted.sort_unstable();
                sorted
            } else {
                let cells: Vec<u32> = (0..n as u32).collect();
                if let Some(p) = parts.as_deref_mut() {
                    p.sp_idx_topk = Some(cells.clone());
                }
                cells
            }
        } else {
            (0..n as u32).collect()
        };
        let out = sparse::sparse_attention_indices(
            &q,
            &st.k,
            &st.v,
            n_head,
            kd,
            vd,
            scale,
            &attention_indices,
        )?;
        if let Some(p) = parts.as_deref_mut() {
            p.sp_attn_out = Some(out.clone());
        }
        self.matvec(&format!("blk.{il}.attn_output.weight"), &out)
    }

    /// Run one token through the whole trunk.  `capture` is filled only for
    /// this token; the recurrent/KV state is always advanced.
    pub fn forward_token(
        &self,
        state: &mut NanoCpuState,
        token: u32,
        mut capture: Option<&mut NanoCapture>,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        let cfg = &self.cfg;
        let s = cfg.hyper_connections;
        let e = cfg.n_embd;
        if state.pos >= cfg.context_length {
            return Err(format!(
                "position {} exceeds model context {}",
                state.pos, cfg.context_length
            ));
        }
        let emb = self.embedding(token)?;
        if let Some(c) = capture.as_deref_mut() {
            if c.parts.is_some() {
                c.embedding = emb.clone();
            }
        }
        let mut streams = vec![0.0f32; s * e];
        for stream in 0..s {
            streams[stream * e..(stream + 1) * e].copy_from_slice(&emb);
        }

        for il in 0..cfg.n_layer {
            let attn_x = self.read_streams(
                &streams,
                &format!("blk.{il}.hc_attn_read.weight"),
                &format!("blk.{il}.attn_norm.weight"),
            )?;
            if let Some(p) = captured_parts(&mut capture, il) {
                p.attn_norm_out = attn_x.clone();
            }
            // For MoE layers the router and the expert latent input come from
            // the streams *before* attention and their own RMSNorm.
            let shortcut = if cfg.is_moe(il) {
                let shortcut = self.read_streams(
                    &streams,
                    &format!("blk.{il}.hc_moe_read.weight"),
                    &format!("blk.{il}.ffn_pre_exp_norm.weight"),
                )?;
                if let Some(p) = captured_parts(&mut capture, il) {
                    p.moe_shortcut = Some(shortcut.clone());
                }
                Some(shortcut)
            } else {
                None
            };

            let update = if cfg.is_gdp(il) {
                let gdp_parts = if capture.as_deref().map_or(false, |c| c.gdp) {
                    captured_parts(&mut capture, il)
                } else {
                    None
                };
                self.gdp_layer(il, &attn_x, state, gdp_parts)?
            } else {
                let sparse_parts = if capture.as_deref().map_or(false, |c| c.sparse) {
                    captured_parts(&mut capture, il)
                } else {
                    None
                };
                self.sparse_attention_layer(il, &attn_x, state, sparse_parts)?
            };
            if let Some(p) = captured_parts(&mut capture, il) {
                p.attn_update = update.clone();
            }
            self.write_streams(
                &mut streams,
                &format!("blk.{il}.hc_attn_mix.weight"),
                &format!("blk.{il}.hc_attn_write.weight"),
                &update,
            )?;
            if let Some(p) = captured_parts(&mut capture, il) {
                p.streams_after_attn = streams.clone();
            }

            if cfg.has_ffn(il) {
                let ffn_x = self.read_streams(
                    &streams,
                    &format!("blk.{il}.hc_ffn_read.weight"),
                    &format!("blk.{il}.ffn_norm.weight"),
                )?;
                if let Some(p) = captured_parts(&mut capture, il) {
                    p.ffn_norm_out = Some(ffn_x.clone());
                }
                let ffn_update = if cfg.is_moe(il) {
                    let shortcut_ref = shortcut
                        .as_deref()
                        .ok_or_else(|| format!("layer {il}: missing MoE shortcut"))?;
                    if let Some(c) = capture.as_deref_mut() {
                        let layer_capture = &mut c.layers[il];
                        let layer_parts = c.parts.as_mut().map(|parts| &mut parts[il]);
                        self.moe_layer(
                            il,
                            &ffn_x,
                            shortcut_ref,
                            Some(layer_capture),
                            layer_parts,
                        )?
                    } else {
                        self.moe_layer(il, &ffn_x, shortcut_ref, None, None)?
                    }
                } else {
                    let layer_parts = captured_parts(&mut capture, il);
                    self.dense_ffn(il, &ffn_x, layer_parts)?
                };
                if let Some(p) = captured_parts(&mut capture, il) {
                    p.ffn_update = Some(ffn_update.clone());
                }
                self.write_streams(
                    &mut streams,
                    &format!("blk.{il}.hc_ffn_mix.weight"),
                    &format!("blk.{il}.hc_ffn_write.weight"),
                    &ffn_update,
                )?;
            }

            if let Some(c) = capture.as_deref_mut() {
                c.layers[il].streams = streams.clone();
            }
        }

        let result_norm = self.read_streams(
            &streams,
            "hc_head_read.weight",
            "output_norm.weight",
        )?;
        if let Some(c) = capture.as_deref_mut() {
            c.result_norm = result_norm.clone();
        }
        let logits = if want_logits {
            Some(self.matvec("output.weight", &result_norm)?)
        } else {
            None
        };
        if let Some(c) = capture.as_deref_mut() {
            if c.gdp {
                c.gdp_states = Some(state.gdp.clone());
            }
        }
        state.pos += 1;
        Ok(logits)
    }

    /// Evaluate tokens in order through `forward_token`.  A one-token call
    /// and an N-token call differ only in how many times this loop runs.
    pub fn forward_tokens(
        &self,
        state: &mut NanoCpuState,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Vec<Option<Vec<f32>>>, String> {
        let mut out = Vec::with_capacity(tokens.len());
        for &token in tokens {
            out.push(self.forward_token(state, token, None, want_logits)?);
        }
        Ok(out)
    }
}

fn rms_norm_into(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, String> {
    if x.len() != weight.len() || x.is_empty() {
        return Err(format!(
            "RMSNorm length mismatch: {} values, {} weights",
            x.len(),
            weight.len()
        ));
    }
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v * v) as f64;
    }
    let mean = (sum / x.len() as f64) as f32;
    let inv = 1.0 / (mean + eps).sqrt();
    let mut out = vec![0.0f32; x.len()];
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
    Ok(out)
}

/// The scale pair of `build_gdn_l2_norm(x, eps)`:
/// `ggml_rms_norm(x, eps/n)` followed by a `1/sqrt(n)` scale.  The sum of
/// squares is a double `ggml_float`, like ggml's RMSNorm.
fn gdn_l2_scales(x: &[f32], eps: f32) -> (f32, f32) {
    let n = x.len();
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v * v) as f64;
    }
    let mean = (sum / n as f64) as f32;
    let s1 = 1.0 / (mean + eps / n as f32).sqrt();
    let s2 = 1.0 / (n as f32).sqrt();
    (s1, s2)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn relu_sqr(x: f32) -> f32 {
    let y = 16.0 * (x / 16.0).tanh();
    let r = if y > 0.0 { y } else { 0.0 };
    r * r
}
