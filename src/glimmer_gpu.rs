//! Glimmer 1.5 30B (`muse-glimmer`) GPU inference engine for RDNA4.
//!
//! Phase 1 goal: exact numerical correctness against `llama.cpp` across all 13
//! mixed GGML quantization types (GSQ-RCO), weightless `embd_norm`, host-RAM
//! `BF16` token embeddings, SWA Interleaved RoPE + Global NoPE, elementwise
//! `attn_gate`, `post_norm_eps = 1e-8`, and `logit_scale + softcap(20.0)`.

use crate::gguf::{GgmlType, GgufFile};
use crate::gpu::{self, DeviceBuf, GpuGraphExec, GpuStream};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Clone)]
pub struct GlimmerConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub swa_window: usize,
    pub sw_pattern: Vec<bool>,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub logit_scale: f32,
    pub logit_softcap: f32,
}

impl GlimmerConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if arch != "muse-glimmer" && arch != "muse_glimmer" {
            return Err(format!("expected muse-glimmer architecture, got '{arch}'"));
        }

        let get_usize = |k: &str| -> Result<usize, String> {
            gguf.metadata
                .get(k)
                .and_then(|v| v.as_usize())
                .ok_or_else(|| format!("missing GGUF metadata key '{k}'"))
        };
        let get_f32 = |k: &str| -> Result<f32, String> {
            gguf.metadata
                .get(k)
                .and_then(|v| v.as_f32())
                .ok_or_else(|| format!("missing GGUF metadata key '{k}'"))
        };

        let n_layer = get_usize("muse-glimmer.block_count")?;
        let n_embd = get_usize("muse-glimmer.embedding_length")?;
        let n_ff = get_usize("muse-glimmer.feed_forward_length")?;
        let n_head = get_usize("muse-glimmer.attention.head_count")?;
        let n_head_kv = get_usize("muse-glimmer.attention.head_count_kv")?;
        let head_dim = get_usize("muse-glimmer.attention.key_length")?;
        let swa_window = get_usize("muse-glimmer.attention.sliding_window")?;
        let rope_freq_base = get_f32("muse-glimmer.rope.freq_base")?;
        let rms_eps = get_f32("muse-glimmer.attention.layer_norm_rms_epsilon")?;
        let logit_scale = get_f32("muse-glimmer.logit_scale")?;
        let logit_softcap = gguf
            .metadata
            .get("muse-glimmer.final_logit_softcapping")
            .and_then(|v| v.as_f32())
            .unwrap_or(0.0);

        let sw_pattern = match gguf.metadata.get("muse-glimmer.attention.sliding_window_pattern") {
            Some(crate::gguf::MetadataValue::Array(arr)) => arr
                .iter()
                .map(|v| v.as_bool().unwrap_or(false))
                .collect::<Vec<bool>>(),
            _ => return Err("missing muse-glimmer.attention.sliding_window_pattern".into()),
        };
        if sw_pattern.len() != n_layer {
            return Err(format!(
                "sliding_window_pattern len {} != n_layer {}",
                sw_pattern.len(),
                n_layer
            ));
        }

        let out_info = gguf.tensor_info("output.weight")?;
        let n_vocab = out_info.dims[1] as usize;

        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab,
            swa_window,
            sw_pattern,
            rope_freq_base,
            rms_eps,
            post_norm_eps: 1e-8,
            logit_scale,
            logit_softcap,
        })
    }
}

pub struct GpuQuantMatrix {
    pub data: DeviceBuf<u8>,
    pub dtype: GgmlType,
    pub exec_type: u32,
    pub rows: usize,
    pub cols: usize,
    pub is_tile16: bool,
    pub is_interleaved: bool,
}

impl GpuQuantMatrix {
    pub fn is_wmma16_layout(&self) -> bool {
        self.is_tile16 || self.is_interleaved
    }
}

/// Exec types supported by the lane-contiguous IL verify layout.
fn il_supported_exec(exec_type: u32) -> bool {
    matches!(exec_type, 8 | 10 | 11 | 12 | 16 | 17 | 18 | 21 | 22 | 23 | 42 | 50)
}

fn repack_target_type(
    dt: GgmlType,
    cols: usize,
    use_tile16: bool,
    extra_budget_bytes: &mut usize,
    rows: usize,
) -> Option<(u32, usize)> {
    if cols % 256 != 0 {
        return None;
    }
    let allowed = |name: &str| -> bool {
        match std::env::var("SWIK_REPACK_TYPES") {
            Ok(v) => v.split(',').any(|s| s.trim().eq_ignore_ascii_case(name)),
            // Measured on RDNA4: only IQ3_S wins after accounting for the
            // larger repacked block, but the gain is small for +0.49 GiB, so
            // the repack is opt-in. Set SWIK_REPACK_TYPES=IQ3S (and optionally
            // SWIK_REPACK_MIB) to enable it; IQ2_S and IQ3_XXS stay available
            // through the same variable for further experiments.
            Err(_) => false,
        }
    };
    let n_blk = rows * (cols / 256);
    match dt {
        GgmlType::IQ1S | GgmlType::IQ1M => Some((50, 100)),
        GgmlType::IQ2S if use_tile16 && allowed("IQ2S") => {
            let delta = n_blk * (138 - 82);
            if *extra_budget_bytes >= delta {
                *extra_budget_bytes -= delta;
                Some((53, 138))
            } else {
                None
            }
        }
        GgmlType::IQ3S if use_tile16 && allowed("IQ3S") => {
            let delta = n_blk * (134 - 110);
            if *extra_budget_bytes >= delta {
                *extra_budget_bytes -= delta;
                Some((54, 134))
            } else {
                None
            }
        }
        GgmlType::IQ3XXS if use_tile16 && allowed("IQ3XXS") => {
            let delta = n_blk * (134 - 98);
            if *extra_budget_bytes >= delta {
                *extra_budget_bytes -= delta;
                Some((55, 134))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// BF16 values to Q8_0 blocks: one f16 scale and 32 int8 per 32 values.
fn bf16_to_q8_0(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() / 64 * 34);
    for block in raw.chunks_exact(64) {
        let mut v = [0.0f32; 32];
        for (x, b) in v.iter_mut().zip(block.chunks_exact(2)) {
            *x = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
        }
        let max = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        // Read the scale back after rounding to f16, so codes match what the kernel sees.
        let d = half::f16::from_f32(max / 127.0);
        let inv = if d.to_f32() > 0.0 { 1.0 / d.to_f32() } else { 0.0 };
        out.extend_from_slice(&d.to_le_bytes());
        out.extend(v.iter().map(|x| (x * inv).round().clamp(-127.0, 127.0) as i8 as u8));
    }
    out
}

impl GpuQuantMatrix {
    pub fn upload(gguf: &GgufFile, name: &str, stream: &GpuStream) -> Result<Self, String> {
        let mut zero = 0usize;
        Self::upload_with_layout(gguf, name, false, false, &mut zero, stream)
    }

    pub fn upload_with_layout(
        gguf: &GgufFile,
        name: &str,
        use_tile16: bool,
        allow_interleave: bool,
        extra_budget_bytes: &mut usize,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let info = gguf.tensor_info(name)?;
        let raw = gguf.tensor_bytes(info);
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        // Some draft files keep small projections unquantized (BF16), which the
        // matrix kernels do not read. Store those as Q8_0. The draft only proposes
        // tokens and the target model checks them, so answers are unaffected.
        let converted;
        let (raw, dtype) = if info.dtype == GgmlType::BF16 && cols % 32 == 0 {
            converted = bf16_to_q8_0(raw);
            (&converted[..], GgmlType::Q8_0)
        } else {
            (raw, info.dtype)
        };
        let src_data = gpu::upload_bytes_pinned(raw, Some(stream))?;
        let (mut data, exec_type) =
            if let Some((dst_type, dst_blk_bytes)) =
                repack_target_type(dtype, cols, use_tile16, extra_budget_bytes, rows)
            {
                let dst_bytes = rows * (cols / 256) * dst_blk_bytes;
                let mut dst_data = DeviceBuf::<u8>::alloc(dst_bytes)?;
                gpu::repack_quant(
                    &src_data,
                    &mut dst_data,
                    dtype.to_u32(),
                    dst_type,
                    rows,
                    cols,
                    Some(stream),
                )?;
                stream.sync()?;
                (dst_data, dst_type)
            } else {
                (src_data, dtype.to_u32())
            };

        let mut is_tile16 = false;
        let mut is_interleaved = false;
        if allow_interleave && rows % 16 == 0 && cols % 256 == 0 && il_supported_exec(exec_type) {
            let mut il_data = DeviceBuf::<u8>::alloc(data.len())?;
            gpu::repack_il(&data, &mut il_data, exec_type, rows, cols, Some(stream))
                .map_err(|e| format!("{name}: IL repack failed for type {dtype:?} ({e})"))?;
            stream.sync()?;
            data = il_data;
            is_interleaved = true;
        } else if use_tile16 && rows % 16 == 0 && cols % 256 == 0 {
            let mut t16_data = DeviceBuf::<u8>::alloc(data.len())?;
            gpu::repack_tile16(&data, &mut t16_data, exec_type, rows, cols, Some(stream))
                .map_err(|e| format!("{name}: unsupported weight type {dtype:?} ({e})"))?;
            stream.sync()?;
            data = t16_data;
            is_tile16 = true;
        }

        Ok(Self {
            data,
            dtype,
            exec_type,
            rows,
            cols,
            is_tile16,
            is_interleaved,
        })
    }

    fn matmul(
        &self,
        x: &DeviceBuf<f32>,
        y: &mut DeviceBuf<f32>,
        m: usize,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        gpu::matmul_quant_f32(
            x,
            &self.data,
            y,
            self.exec_type,
            m,
            self.rows,
            self.cols,
            stream,
        )
    }

    /// Dequantize one layer matrix into row-major per-256-block int8 + scales.
    /// IL matrices are first unpacked to Tile16 in the upper half of the
    /// existing `w_scratch_u16` buffer, so no extra persistent VRAM is needed.
    fn dequantize_prefill_i8_scratch(
        &self,
        w_scratch_u16: &mut DeviceBuf<u16>,
        w_scales: &mut DeviceBuf<f32>,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        let n_elems = self.rows * self.cols;
        if self.is_interleaved {
            if n_elems + self.data.len() > w_scratch_u16.len() * 2 {
                return Err("interleaved prefill scratch too small".into());
            }
            let tmp_ptr = unsafe { (w_scratch_u16.as_mut_ptr() as *mut u8).add(n_elems) };
            gpu::unpack_il_tile16_ptr(
                &self.data,
                tmp_ptr as *mut u16,
                self.exec_type,
                self.rows,
                self.cols,
                stream,
            )?;
            gpu::dequantize_tile16_row_i8_blk256_ptr(
                tmp_ptr,
                w_scratch_u16,
                w_scales,
                self.exec_type,
                self.rows,
                self.cols,
                stream,
            )
        } else if self.is_tile16 {
            gpu::dequantize_tile16_row_i8_blk256_scratch(
                &self.data, w_scratch_u16, w_scales, self.exec_type, self.rows, self.cols, stream,
            )
        } else {
            gpu::dequantize_row_i8_blk256_scratch(
                &self.data, w_scratch_u16, w_scales, self.exec_type, n_elems, stream,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_prefill_i8x(
        &self,
        x_i8: &DeviceBuf<i8>,
        x_scales: &DeviceBuf<f32>,
        y: &mut DeviceBuf<f32>,
        m: usize,
        w_scratch_u16: &mut DeviceBuf<u16>,
        w_scales: &mut DeviceBuf<f32>,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        self.dequantize_prefill_i8_scratch(w_scratch_u16, w_scales, stream)?;
        gpu::matmul_wmma_i8_blk256_f32_scratch(
            x_i8, x_scales, w_scratch_u16, w_scales, y, m, self.rows, self.cols, stream,
        )
    }

    fn matmul_prefill_f16x(
        &self,
        x_f16: &DeviceBuf<u16>,
        y: &mut DeviceBuf<f32>,
        m: usize,
        w_f16_scratch: &mut DeviceBuf<u16>,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        if self.is_interleaved {
            return Err("interleaved weights require the i8 prefill path".into());
        }
        let n_elems = self.rows * self.cols;
        if self.is_tile16 {
            gpu::dequantize_tile16_row_f16(&self.data, w_f16_scratch, self.exec_type, self.rows, self.cols, stream)?;
        } else {
            gpu::dequantize_row_f16(&self.data, w_f16_scratch, self.exec_type, n_elems, stream)?;
        }
        gpu::matmul_wmma_f16_f32(x_f16, w_f16_scratch, y, m, self.rows, self.cols, stream)
    }

    fn matmul_prefill(
        &self,
        x: &DeviceBuf<f32>,
        y: &mut DeviceBuf<f32>,
        m: usize,
        w_f16_scratch: &mut DeviceBuf<u16>,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        if self.is_interleaved {
            return Err("interleaved weights require the i8 prefill path".into());
        }
        let n_elems = self.rows * self.cols;
        if m >= 2 && w_f16_scratch.len() >= n_elems {
            if self.is_tile16 {
                gpu::dequantize_tile16_row_f16(&self.data, w_f16_scratch, self.exec_type, self.rows, self.cols, stream)?;
            } else {
                gpu::dequantize_row_f16(&self.data, w_f16_scratch, self.exec_type, n_elems, stream)?;
            }
            gpu::matmul_wmma(x, w_f16_scratch, y, m, self.rows, self.cols, stream)
        } else {
            self.matmul(x, y, m, stream)
        }
    }

    /// Prompt-path WMMA projection: dequantize the weight matrix to FP16 in
    /// `w_f16_scratch` and multiply an F32 activation batch.  The caller sizes
    /// the scratch for the largest matrix in the layer so allocation is shared.
    pub(crate) fn matmul_prompt_wmma(
        &self,
        x: &DeviceBuf<f32>,
        y: &mut DeviceBuf<f32>,
        m: usize,
        w_f16_scratch: &mut DeviceBuf<u16>,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        let Some(stream) = stream else {
            return Err("matmul_prompt_wmma requires a GPU stream".into());
        };
        if !crate::gpu::wmma_gfx12_supported() {
            return Err("matmul_prompt_wmma requires gfx1200/gfx1201".into());
        }
        let n_elems = self
            .rows
            .checked_mul(self.cols)
            .ok_or("matmul_prompt_wmma matrix size overflow")?;
        if m == 0
            || x.len() < m * self.cols
            || y.len() < m * self.rows
            || w_f16_scratch.len() < n_elems
        {
            return Err(format!(
                "matmul_prompt_wmma size mismatch (m={m}, n={}, k={}, scratch={})",
                self.rows,
                self.cols,
                w_f16_scratch.len()
            ));
        }
        self.matmul_prefill(x, y, m, w_f16_scratch, Some(stream))
    }

    fn matmul_q8_1(
        &self,
        x_q8_1: &DeviceBuf<u8>,
        y: &mut DeviceBuf<f32>,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        gpu::matmul_quant_q8_1_f32(
            x_q8_1,
            &self.data,
            y,
            self.exec_type,
            self.rows,
            self.cols,
            stream,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_i8_matmul(
    mat: &GpuQuantMatrix,
    x_i8: &DeviceBuf<i8>,
    x_scales: &DeviceBuf<f32>,
    x_sum16: &DeviceBuf<f32>,
    y: &mut DeviceBuf<f32>,
    splitk: Option<&mut DeviceBuf<f32>>,
    m: usize,
    n: usize,
    k: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    if mat.is_interleaved {
        gpu::matmul_quant_wmma16_i8_il(
            x_i8, x_scales, x_sum16, &mat.data, y, splitk, mat.exec_type, m, n, k, Some(stream),
        )
    } else {
        gpu::matmul_quant_wmma16_i8(
            x_i8, x_scales, x_sum16, &mat.data, y, splitk, mat.exec_type, m, n, k, Some(stream),
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_i8_matmul_m(
    mat: &GpuQuantMatrix,
    x_i8: &DeviceBuf<i8>,
    x_scales: &DeviceBuf<f32>,
    x_sum16: &DeviceBuf<f32>,
    y: &mut DeviceBuf<f32>,
    splitk: Option<&mut DeviceBuf<f32>>,
    m: usize,
    n: usize,
    k: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    if m > 16 {
        if !mat.is_interleaved {
            return Err(format!("verify32 requires interleaved layout (exec_type={})", mat.exec_type));
        }
        gpu::matmul_quant_wmma32_i8_il(
            x_i8, x_scales, x_sum16, &mat.data, y, splitk, mat.exec_type, m, n, k, Some(stream),
        )
    } else {
        verify_i8_matmul(mat, x_i8, x_scales, x_sum16, y, splitk, m, n, k, stream)
    }
}

/// FP16 verify matmul that dispatches interleaved matrices to the IL kernel.
#[allow(clippy::too_many_arguments)]
fn verify_f16_matmul(
    mat: &GpuQuantMatrix,
    x_f16: &DeviceBuf<u16>,
    y: &mut DeviceBuf<f32>,
    splitk: Option<&mut DeviceBuf<f32>>,
    m: usize,
    n: usize,
    k: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    if mat.is_interleaved {
        gpu::matmul_quant_wmma16_f16_il(
            x_f16, &mat.data, y, splitk, mat.exec_type, m, n, k, Some(stream),
        )
    } else {
        gpu::matmul_quant_wmma16_f16(
            x_f16, &mat.data, y, splitk, mat.exec_type, m, n, k, Some(stream),
        )
    }
}

fn upload_f32_vec(gguf: &GgufFile, name: &str, stream: &GpuStream) -> Result<DeviceBuf<f32>, String> {
    let info = gguf.tensor_info(name)?;
    if info.dtype != GgmlType::F32 {
        return Err(format!("expected F32 for {name}, got {:?}", info.dtype));
    }
    let raw = gguf.tensor_bytes(info);
    let vals: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    gpu::upload_slice_pinned(&vals, Some(stream))
}

pub struct GlimmerLayerGpu {
    pub is_swa: bool,
    pub attn_norm: DeviceBuf<f32>,
    pub attn_post_norm: DeviceBuf<f32>,
    pub attn_q: GpuQuantMatrix,
    pub attn_k: GpuQuantMatrix,
    pub attn_v: GpuQuantMatrix,
    pub attn_gate: GpuQuantMatrix,
    pub attn_output: GpuQuantMatrix,
    pub attn_q_norm: DeviceBuf<f32>,
    pub attn_k_norm: DeviceBuf<f32>,
    pub ffn_norm: DeviceBuf<f32>,
    pub ffn_post_norm: DeviceBuf<f32>,
    pub ffn_gate: GpuQuantMatrix,
    pub ffn_up: GpuQuantMatrix,
    pub ffn_down: GpuQuantMatrix,
}

pub struct GlimmerGpuModel<'a> {
    pub cfg: GlimmerConfig,
    /// `token_embd.weight` kept in mmap'd host RAM (BF16, 2.50 GiB saved from VRAM!).
    pub tok_embd_host: &'a [u8],
    pub tok_embd_dtype: GgmlType,
    pub output_norm: DeviceBuf<f32>,
    pub output_weight: GpuQuantMatrix,
    pub layers: Vec<GlimmerLayerGpu>,
    pub has_interleaved: bool,
}

impl<'a> GlimmerGpuModel<'a> {
    pub fn load(gguf: &'a GgufFile, stream: &GpuStream) -> Result<Self, String> {
        Self::load_with_tile16(gguf, false, stream)
    }

    pub fn load_with_tile16(
        gguf: &'a GgufFile,
        use_tile16: bool,
        stream: &GpuStream,
    ) -> Result<Self, String> {
        let cfg = GlimmerConfig::from_gguf(gguf)?;
        let emb_info = gguf.tensor_info("token_embd.weight")?;
        let tok_embd_host = gguf.tensor_bytes(emb_info);
        let tok_embd_dtype = emb_info.dtype;
        if tok_embd_dtype != GgmlType::BF16 && tok_embd_dtype != GgmlType::F16 && tok_embd_dtype != GgmlType::F32 {
            return Err(format!("unsupported token_embd dtype {:?}", tok_embd_dtype));
        }

        // Extra VRAM budget for zero-LUT IQ2_S/IQ3_S/IQ3_XXS repacking (default 512 MiB = 0.50 GiB).
        let init_budget_mib: usize = std::env::var("SWIK_REPACK_MIB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(512);
        let mut budget = if use_tile16 { init_budget_mib * 1024 * 1024 } else { 0 };
        let start_budget = budget;
        let il_enabled = use_tile16
            && std::env::var_os("SWIK_VERIFY_FP16").is_none()
            && std::env::var("SWIK_VERIFY_IL").map_or(true, |v| v != "0");

        let output_norm = upload_f32_vec(gguf, "output_norm.weight", stream)?;
        let output_weight = GpuQuantMatrix::upload_with_layout(gguf, "output.weight", use_tile16, il_enabled, &mut budget, stream)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("blk.{il}.");
            layers.push(GlimmerLayerGpu {
                is_swa: cfg.sw_pattern[il],
                attn_norm: upload_f32_vec(gguf, &format!("{p}attn_norm.weight"), stream)?,
                attn_post_norm: upload_f32_vec(gguf, &format!("{p}post_attention_norm.weight"), stream)?,
                attn_q: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}attn_q.weight"), use_tile16, il_enabled, &mut budget, stream)?,
                attn_k: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}attn_k.weight"), use_tile16, il_enabled, &mut budget, stream)?,
                attn_v: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}attn_v.weight"), use_tile16, il_enabled, &mut budget, stream)?,
                attn_gate: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}attn_gate.weight"), use_tile16, il_enabled, &mut budget, stream)?,
                attn_output: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}attn_output.weight"), use_tile16, il_enabled, &mut budget, stream)?,
                attn_q_norm: upload_f32_vec(gguf, &format!("{p}attn_q_norm.weight"), stream)?,
                attn_k_norm: upload_f32_vec(gguf, &format!("{p}attn_k_norm.weight"), stream)?,
                ffn_norm: upload_f32_vec(gguf, &format!("{p}ffn_norm.weight"), stream)?,
                ffn_post_norm: upload_f32_vec(gguf, &format!("{p}post_ffw_norm.weight"), stream)?,
                ffn_gate: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}ffn_gate.weight"), use_tile16, il_enabled, &mut budget, stream)?,
                ffn_up: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}ffn_up.weight"), use_tile16, il_enabled, &mut budget, stream)?,
                ffn_down: GpuQuantMatrix::upload_with_layout(gguf, &format!("{p}ffn_down.weight"), use_tile16, il_enabled, &mut budget, stream)?,
            });
        }
        stream.sync()?;
        let mut n_il = usize::from(output_weight.is_interleaved);
        for l in &layers {
            for m in [
                &l.attn_q, &l.attn_k, &l.attn_v, &l.attn_gate, &l.attn_output,
                &l.ffn_gate, &l.ffn_up, &l.ffn_down,
            ] {
                n_il += usize::from(m.is_interleaved);
            }
        }
        if il_enabled {
            eprintln!("[swik] verify_il: {n_il} layer mats interleaved (same weight bytes, 0 extra VRAM)");
        }
        if use_tile16 && start_budget > budget {
            let used_mib = (start_budget - budget) as f64 / (1024.0 * 1024.0);
            let mut n_iq2s = 0usize;
            let mut n_iq3s = 0usize;
            let mut n_iq3xxs = 0usize;
            let mut count = |m: &GpuQuantMatrix| match m.exec_type {
                53 => n_iq2s += 1,
                54 => n_iq3s += 1,
                55 => n_iq3xxs += 1,
                _ => {}
            };
            count(&output_weight);
            for l in &layers {
                for m in [
                    &l.attn_q, &l.attn_k, &l.attn_v, &l.attn_gate, &l.attn_output,
                    &l.ffn_gate, &l.ffn_up, &l.ffn_down,
                ] {
                    count(m);
                }
            }
            let n_rp = n_iq2s + n_iq3s + n_iq3xxs;
            eprintln!(
                "[swik] iq_repack: repacked {n_rp} IQ mats (IQ3S={n_iq3s}, IQ2S={n_iq2s}, IQ3XXS={n_iq3xxs}, +{used_mib:.1} MiB)"
            );
        }

        Ok(Self {
            cfg,
            tok_embd_host,
            tok_embd_dtype,
            output_norm,
            output_weight,
            layers,
            has_interleaved: n_il > 0,
        })
    }

    /// Compact accepted tree path KV slots `[pos_start + src_idx[k]] -> [pos_start + k]` across all layers.
    pub fn compact_kv_path(
        &self,
        pos_start: usize,
        src_idx: &[i32],
        state: &mut GlimmerGpuRun<'_>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let is_contiguous = src_idx.iter().enumerate().all(|(k, &s)| s == k as i32);
        if is_contiguous || src_idx.len() <= 1 {
            return Ok(());
        }
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        for il in 0..self.cfg.n_layer {
            let _kv = state.session.bind_kv(il);
            gpu::compact_kv_rows_f32(
                &mut state.session.k_caches[il],
                &mut state.session.v_caches[il],
                pos_start,
                src_idx,
                kv_dim,
                Some(stream),
            )?;
        }
        Ok(())
    }

    pub fn lookup_embeddings_host(&self, tokens: &[usize], out: &mut Vec<f32>) {
        let d = self.cfg.n_embd;
        out.clear();
        out.reserve(tokens.len() * d);
        match self.tok_embd_dtype {
            GgmlType::BF16 => {
                for &tid in tokens {
                    let row = &self.tok_embd_host[tid * d * 2..(tid + 1) * d * 2];
                    for c in row.chunks_exact(2) {
                        let bits = u16::from_le_bytes([c[0], c[1]]);
                        out.push(f32::from_bits((bits as u32) << 16));
                    }
                }
            }
            GgmlType::F16 => {
                for &tid in tokens {
                    let row = &self.tok_embd_host[tid * d * 2..(tid + 1) * d * 2];
                    for c in row.chunks_exact(2) {
                        let bits = u16::from_le_bytes([c[0], c[1]]);
                        out.push(half::f16::from_bits(bits).to_f32());
                    }
                }
            }
            GgmlType::F32 => {
                for &tid in tokens {
                    let row = &self.tok_embd_host[tid * d * 4..(tid + 1) * d * 4];
                    for c in row.chunks_exact(4) {
                        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    /// Single-token decode accelerated via HIP Graph capture/replay + fused post_norm+add+rms_norm.
    fn forward_decode_graph(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut GlimmerGpuRun<'_>,
        stream: &GpuStream,
    ) -> Result<usize, String> {
        let model_id = self as *const Self as usize;
        let key = (model_id, state.session.id);
        if state.work.decode_graph.is_none() || state.work.decode_graph_key != key {
            let n_embd = self.cfg.n_embd;
            let n_head = self.cfg.n_head;
            let n_kv = self.cfg.n_head_kv;
            let head_dim = self.cfg.head_dim;
            let n_ff = self.cfg.n_ff;
            let eps = self.cfg.rms_eps;
            let post_eps = self.cfg.post_norm_eps;
            let s = Some(stream);
            let n_layer = self.cfg.n_layer;

            stream.sync()?;
            stream.begin_capture()?;

            // embd_norm + layer 0 pre-attention norm + Q8_1
            gpu::rms_norm_no_weight_f32_inplace(&mut state.work.x, 1, n_embd, eps, s)?;
            gpu::rms_norm_f32(&state.work.x, &self.layers[0].attn_norm, &mut state.work.norm_buf, 1, n_embd, eps, s)?;
            gpu::quantize_q8_1_f32(&state.work.norm_buf, &mut state.work.q8_1_buf, n_embd, s)?;

            for il in 0..n_layer {
                let layer = &self.layers[il];

                gpu::glimmer_gemv_qkvg_q8_1_f32(
                    &state.work.q8_1_buf,
                    &layer.attn_q.data, layer.attn_q.exec_type, layer.attn_q.rows, &mut state.work.q,
                    &layer.attn_k.data, layer.attn_k.exec_type, layer.attn_k.rows, &mut state.work.k,
                    &layer.attn_v.data, layer.attn_v.exec_type, layer.attn_v.rows, &mut state.work.v,
                    &layer.attn_gate.data, layer.attn_gate.exec_type, layer.attn_gate.rows, &mut state.work.attn_gate,
                    n_embd,
                    s,
                )?;

                let _kv = state.session.bind_kv(il);
                let (k_cache, v_cache) = (&mut state.session.k_caches[il], &mut state.session.v_caches[il]);
                let swa = if layer.is_swa { Some(self.cfg.swa_window) } else { None };
                gpu::glimmer_qk_norm_rope_kv_dev_f32(
                    &mut state.work.q,
                    &state.work.k,
                    &state.work.v,
                    &layer.attn_q_norm,
                    &layer.attn_k_norm,
                    k_cache,
                    v_cache,
                    &state.work.decode_pos,
                    n_head,
                    n_kv,
                    head_dim,
                    layer.is_swa,
                    self.cfg.rope_freq_base,
                    eps,
                    s,
                )?;
                gpu::glimmer_attention_step_gate_q8_1_dev_f32(
                    &state.work.q,
                    k_cache,
                    v_cache,
                    &state.work.attn_gate,
                    &mut state.work.q8_1_buf,
                    &state.work.decode_pos,
                    n_head,
                    n_kv,
                    head_dim,
                    swa,
                    s,
                )?;
                layer.attn_output.matmul_q8_1(&state.work.q8_1_buf, &mut state.work.op_out, s)?;

                // Fused post_attention_norm(1e-8) + residual_add + ffn_norm(1e-5) + Q8_1
                gpu::post_norm_add_rms_norm_eps_q8_1_f32(
                    &mut state.work.x,
                    &state.work.op_out,
                    &layer.attn_post_norm,
                    &layer.ffn_norm,
                    &mut state.work.q8_1_buf,
                    n_embd,
                    post_eps,
                    eps,
                    s,
                )?;

                gpu::glimmer_gemv_ffn_swiglu_q8_1_f32(
                    &state.work.q8_1_buf,
                    &layer.ffn_gate.data, layer.ffn_gate.exec_type,
                    &layer.ffn_up.data, layer.ffn_up.exec_type,
                    &mut state.work.ffn_gate,
                    &mut state.work.q8_1_ffn_buf,
                    n_ff,
                    n_embd,
                    s,
                )?;
                layer.ffn_down.matmul_q8_1(&state.work.q8_1_ffn_buf, &mut state.work.op_out, s)?;

                // Fused post_ffw_norm(1e-8) + residual_add + next_layer attn_norm / output_norm(1e-5) + Q8_1
                let next_norm = if il + 1 < n_layer {
                    &self.layers[il + 1].attn_norm
                } else {
                    &self.output_norm
                };
                gpu::post_norm_add_rms_norm_eps_q8_1_f32(
                    &mut state.work.x,
                    &state.work.op_out,
                    &layer.ffn_post_norm,
                    next_norm,
                    &mut state.work.q8_1_buf,
                    n_embd,
                    post_eps,
                    eps,
                    s,
                )?;
            }

            self.output_weight.matmul_q8_1(&state.work.q8_1_buf, &mut state.work.logits, s)?;
            // softcap * tanh(x * scale / softcap) is strictly monotonic, so argmax(logits) is identical!
            gpu::argmax_batch_fast_f32(&state.work.logits, &mut state.work.verify_splitk, &mut state.work.next_token_idx, 1, self.cfg.n_vocab, s)?;

            let exec = stream.end_capture_instantiate()?;
            state.work.decode_graph = Some(exec);
            state.work.decode_graph_key = key;
        }

        // Upload 1 embedding row (26 KB) + pos (4 B), launch entire 52-layer graph in 1 call!
        self.lookup_embeddings_host(&[token_id], &mut state.work.host_embd_tmp);
        gpu::copy_prefix_h2d(&mut state.work.x, &state.work.host_embd_tmp, Some(stream))?;
        let pos_arr = [pos as i32];
        gpu::copy_prefix_h2d(&mut state.work.decode_pos, &pos_arr, Some(stream))?;
        state.work.decode_graph.as_ref().unwrap().launch(stream)?;

        let next = state.work.next_token_idx.to_vec(Some(stream))?[0] as usize;
        Ok(next)
    }

    /// Cold-cache per-component & per-quant-type decode profiler (all 52 layers + lm_head).
    pub fn profile_decode_step(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut GlimmerGpuRun<'_>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        use std::collections::BTreeMap;
        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let n_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let q_dim = n_head * head_dim;
        let n_ff = self.cfg.n_ff;
        let eps = self.cfg.rms_eps;
        let post_eps = self.cfg.post_norm_eps;
        let s = Some(stream);
        let n_layer = self.cfg.n_layer;

        let e0 = gpu::GpuEvent::new()?;
        let e1 = gpu::GpuEvent::new()?;
        let time_op = |f: &mut dyn FnMut() -> Result<(), String>| -> Result<f32, String> {
            e0.record(Some(stream))?;
            f()?;
            e1.record(Some(stream))?;
            stream.sync()?;
            gpu::GpuEvent::elapsed_ms(&e0, &e1)
        };

        self.lookup_embeddings_host(&[token_id], &mut state.work.host_embd_tmp);
        gpu::copy_prefix_h2d(&mut state.work.x, &state.work.host_embd_tmp, s)?;
        gpu::copy_prefix_h2d(&mut state.work.decode_pos, &[pos as i32], s)?;
        gpu::rms_norm_no_weight_f32_inplace(&mut state.work.x, 1, n_embd, eps, s)?;
        gpu::rms_norm_f32(&state.work.x, &self.layers[0].attn_norm, &mut state.work.norm_buf, 1, n_embd, eps, s)?;
        gpu::quantize_q8_1_f32(&state.work.norm_buf, &mut state.work.q8_1_buf, n_embd, s)?;

        let mut by_op: BTreeMap<&str, f64> = BTreeMap::new();
        let mut by_qt: BTreeMap<String, (f64, usize, usize)> = BTreeMap::new();

        for il in 0..n_layer {
            let layer = &self.layers[il];
            for (op_name, mat, dst) in [
                ("attn_q", &layer.attn_q, &mut state.work.q),
                ("attn_k", &layer.attn_k, &mut state.work.k),
                ("attn_v", &layer.attn_v, &mut state.work.v),
                ("attn_gate", &layer.attn_gate, &mut state.work.attn_gate),
            ] {
                let ms = time_op(&mut || mat.matmul_q8_1(&state.work.q8_1_buf, dst, s))? as f64;
                *by_op.entry(op_name).or_default() += ms;
                let e = by_qt.entry(format!("{:?}", mat.dtype)).or_default();
                e.0 += ms; e.1 += mat.data.len(); e.2 += 1;
            }
            let (k_cache, v_cache) = (&mut state.session.k_caches[il], &mut state.session.v_caches[il]);
            let swa = if layer.is_swa { Some(self.cfg.swa_window) } else { None };
            *by_op.entry("qk_norm_rope_kv").or_default() += time_op(&mut || {
                gpu::glimmer_qk_norm_rope_kv_dev_f32(
                    &mut state.work.q, &state.work.k, &state.work.v, &layer.attn_q_norm, &layer.attn_k_norm,
                    k_cache, v_cache, &state.work.decode_pos, n_head, n_kv, head_dim,
                    layer.is_swa, self.cfg.rope_freq_base, eps, s,
                )
            })? as f64;
            *by_op.entry("attention").or_default() += time_op(&mut || {
                gpu::attention_step_dev_f32(&state.work.q, k_cache, v_cache, &mut state.work.attn_out, &state.work.decode_pos, n_head, n_kv, head_dim, swa, s)
            })? as f64;
            *by_op.entry("sig_gate_q8").or_default() += time_op(&mut || {
                gpu::sigmoid_elem_gate_q8_1_f32(&state.work.attn_out, &state.work.attn_gate, &mut state.work.q8_1_buf, q_dim, s)
            })? as f64;
            {
                let ms = time_op(&mut || layer.attn_output.matmul_q8_1(&state.work.q8_1_buf, &mut state.work.op_out, s))? as f64;
                *by_op.entry("attn_output").or_default() += ms;
                let e = by_qt.entry(format!("{:?}", layer.attn_output.dtype)).or_default();
                e.0 += ms; e.1 += layer.attn_output.data.len(); e.2 += 1;
            }
            *by_op.entry("post_norm_q8").or_default() += time_op(&mut || {
                gpu::post_norm_add_rms_norm_eps_q8_1_f32(
                    &mut state.work.x, &state.work.op_out, &layer.attn_post_norm, &layer.ffn_norm,
                    &mut state.work.q8_1_buf, n_embd, post_eps, eps, s,
                )
            })? as f64;
            for (op_name, mat, dst) in [
                ("ffn_gate", &layer.ffn_gate, &mut state.work.ffn_gate),
                ("ffn_up", &layer.ffn_up, &mut state.work.ffn_up),
            ] {
                let ms = time_op(&mut || mat.matmul_q8_1(&state.work.q8_1_buf, dst, s))? as f64;
                *by_op.entry(op_name).or_default() += ms;
                let e = by_qt.entry(format!("{:?}", mat.dtype)).or_default();
                e.0 += ms; e.1 += mat.data.len(); e.2 += 1;
            }
            *by_op.entry("swiglu_q8").or_default() += time_op(&mut || {
                gpu::swiglu_q8_1_f32(&state.work.ffn_gate, &state.work.ffn_up, &mut state.work.q8_1_buf, n_ff, s)
            })? as f64;
            {
                let ms = time_op(&mut || layer.ffn_down.matmul_q8_1(&state.work.q8_1_buf, &mut state.work.op_out, s))? as f64;
                *by_op.entry("ffn_down").or_default() += ms;
                let e = by_qt.entry(format!("{:?}", layer.ffn_down.dtype)).or_default();
                e.0 += ms; e.1 += layer.ffn_down.data.len(); e.2 += 1;
            }
            let next_norm = if il + 1 < n_layer { &self.layers[il + 1].attn_norm } else { &self.output_norm };
            *by_op.entry("post_norm_q8").or_default() += time_op(&mut || {
                gpu::post_norm_add_rms_norm_eps_q8_1_f32(
                    &mut state.work.x, &state.work.op_out, &layer.ffn_post_norm, next_norm,
                    &mut state.work.q8_1_buf, n_embd, post_eps, eps, s,
                )
            })? as f64;
        }
        {
            let ms = time_op(&mut || self.output_weight.matmul_q8_1(&state.work.q8_1_buf, &mut state.work.logits, s))? as f64;
            *by_op.entry("lm_head").or_default() += ms;
            let e = by_qt.entry(format!("{:?}", self.output_weight.dtype)).or_default();
            e.0 += ms; e.1 += self.output_weight.data.len(); e.2 += 1;
        }
        *by_op.entry("softcap_argmax").or_default() += time_op(&mut || {
            gpu::logit_scale_softcap_f32(&mut state.work.logits, self.cfg.n_vocab, self.cfg.logit_scale, self.cfg.logit_softcap, s)?;
            gpu::argmax_f32(&state.work.logits, &mut state.work.next_token_idx, s)
        })? as f64;

        let tot: f64 = by_op.values().sum();
        eprintln!("\n=== Cold-Cache Decode Profile (total={tot:.2} ms -> {:.2} tok/s) ===", 1000.0 / tot);
        for (k, v) in &by_op {
            eprintln!("  {k:<18}: {v:6.2} ms ({:5.1}%)", 100.0 * v / tot);
        }
        eprintln!("--- By Quant Type (cold DRAM GB/s) ---");
        let mut qv: Vec<_> = by_qt.into_iter().collect();
        qv.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        for (qt, (ms, bytes, cnt)) in qv {
            let gb = bytes as f64 / 1e9;
            eprintln!("  {qt:<10} ({cnt:3} mats, {gb:5.3} GB): {ms:6.2} ms ({:5.1} GB/s)", gb / (ms / 1000.0));
        }
        Ok(())
    }

    /// Cold-cache per-component & per-quant-type M=16 IU8 Verify profiler (all 52 layers + lm_head).
    pub fn profile_verify16_step(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut GlimmerGpuRun<'_>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        use std::collections::BTreeMap;
        let m = 16usize;
        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let n_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let q_dim = n_head * head_dim;
        let kv_dim = n_kv * head_dim;
        let n_ff = self.cfg.n_ff;
        let eps = self.cfg.rms_eps;
        let post_eps = self.cfg.post_norm_eps;
        let s = Some(stream);
        let n_layer = self.cfg.n_layer;
        let use_iu8 = std::env::var_os("SWIK_VERIFY_FP16").is_none();
        let prof_fused = std::env::var_os("SWIK_VERIFY_PROF_FUSED").is_some();

        let e0 = gpu::GpuEvent::new()?;
        let e1 = gpu::GpuEvent::new()?;
        let time_op = |f: &mut dyn FnMut() -> Result<(), String>| -> Result<f32, String> {
            e0.record(Some(stream))?;
            f()?;
            e1.record(Some(stream))?;
            stream.sync()?;
            gpu::GpuEvent::elapsed_ms(&e0, &e1)
        };

        let toks = vec![token_id; m];
        self.lookup_embeddings_host(&toks, &mut state.work.host_embd_tmp);
        gpu::copy_prefix_h2d(&mut state.work.x, &state.work.host_embd_tmp, s)?;
        gpu::copy_prefix_h2d(&mut state.work.verify_pos, &[pos as i32], s)?;
        let depths: Vec<i32> = (0..m as i32).collect();
        gpu::copy_prefix_h2d(&mut state.work.verify_depths, &depths, s)?;
        gpu::rms_norm_no_weight_f32_inplace(&mut state.work.x, m, n_embd, eps, s)?;
        gpu::rms_norm_f32(&state.work.x, &self.layers[0].attn_norm, &mut state.work.norm_buf, m, n_embd, eps, s)?;
        if use_iu8 {
            gpu::quantize_f32_to_i8_blk256_sum16(&state.work.norm_buf, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales, &mut state.work.verify_x_sum16, m * n_embd, s)?;
        } else {
            gpu::f32_to_f16(&state.work.norm_buf, &mut state.work.verify_x_f16, m * n_embd, s)?;
        }

        let mut by_op: BTreeMap<&str, f64> = BTreeMap::new();
        let mut by_qt: BTreeMap<String, (f64, usize, usize)> = BTreeMap::new();

        for il in 0..n_layer {
            let layer = &self.layers[il];
            let qkvg_all_il = layer.attn_q.is_interleaved
                && layer.attn_k.is_interleaved
                && layer.attn_v.is_interleaved
                && layer.attn_gate.is_interleaved;
            let qkvg_blocks = 2 * ((q_dim + 127) / 128) + 2 * ((kv_dim + 127) / 128);
            if prof_fused && use_iu8 && qkvg_all_il && qkvg_blocks >= 64 {
                let ms = time_op(&mut || {
                    let ops = [
                        gpu::FusedIlOp {
                            w: layer.attn_q.data.as_ptr(),
                            y: state.work.q.as_mut_ptr(),
                            n: q_dim,
                            qt: layer.attn_q.exec_type,
                        },
                        gpu::FusedIlOp {
                            w: layer.attn_k.data.as_ptr(),
                            y: state.work.k.as_mut_ptr(),
                            n: kv_dim,
                            qt: layer.attn_k.exec_type,
                        },
                        gpu::FusedIlOp {
                            w: layer.attn_v.data.as_ptr(),
                            y: state.work.v.as_mut_ptr(),
                            n: kv_dim,
                            qt: layer.attn_v.exec_type,
                        },
                        gpu::FusedIlOp {
                            w: layer.attn_gate.data.as_ptr(),
                            y: state.work.attn_gate.as_mut_ptr(),
                            n: q_dim,
                            qt: layer.attn_gate.exec_type,
                        },
                    ];
                    gpu::matmul_quant_wmma16_i8_il_fused(
                        &state.work.verify_x_i8,
                        &state.work.verify_x_scales,
                        &state.work.verify_x_sum16,
                        &ops,
                        m,
                        n_embd,
                        s,
                    )
                })? as f64;
                *by_op.entry("qkvg_fused").or_default() += ms;
                let bytes_total = layer.attn_q.data.len()
                    + layer.attn_k.data.len()
                    + layer.attn_v.data.len()
                    + layer.attn_gate.data.len();
                for mat in [
                    &layer.attn_q,
                    &layer.attn_k,
                    &layer.attn_v,
                    &layer.attn_gate,
                ] {
                    let e = by_qt.entry(format!("{:?}", mat.dtype)).or_default();
                    e.0 += ms * mat.data.len() as f64 / bytes_total as f64;
                    e.1 += mat.data.len();
                    e.2 += 1;
                }
            } else {
                for (op_name, mat, dst, n_out) in [
                    ("attn_q", &layer.attn_q, &mut state.work.q, q_dim),
                    ("attn_k", &layer.attn_k, &mut state.work.k, kv_dim),
                    ("attn_v", &layer.attn_v, &mut state.work.v, kv_dim),
                    ("attn_gate", &layer.attn_gate, &mut state.work.attn_gate, q_dim),
                ] {
                    let ms = time_op(&mut || {
                        if use_iu8 {
                            verify_i8_matmul(mat, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, dst, Some(&mut state.work.verify_splitk), m, n_out, n_embd, stream)
                        } else {
                            gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &mat.data, dst, Some(&mut state.work.verify_splitk), mat.exec_type, m, n_out, n_embd, s)
                        }
                    })? as f64;
                    *by_op.entry(op_name).or_default() += ms;
                    let e = by_qt.entry(format!("{:?}", mat.dtype)).or_default();
                    e.0 += ms; e.1 += mat.data.len(); e.2 += 1;
                }
            }
            let (k_cache, v_cache) = (&mut state.session.k_caches[il], &mut state.session.v_caches[il]);
            let swa = if layer.is_swa { Some(self.cfg.swa_window) } else { None };
            *by_op.entry("qk_norm_rope_kv").or_default() += time_op(&mut || {
                if head_dim == 128 {
                    gpu::glimmer_verify_qk_norm_rope_kv_tree_dev_f32(
                        &mut state.work.q,
                        &state.work.k,
                        &state.work.v,
                        &layer.attn_q_norm,
                        &layer.attn_k_norm,
                        k_cache,
                        v_cache,
                        &state.work.verify_pos,
                        &state.work.verify_depths,
                        m,
                        n_head,
                        n_kv,
                        head_dim,
                        layer.is_swa,
                        self.cfg.rope_freq_base,
                        eps,
                        s,
                    )
                } else {
                    gpu::rms_norm_f32_inplace(&mut state.work.q, &layer.attn_q_norm, m * n_head, head_dim, eps, s)?;
                    gpu::rms_norm_f32_inplace(&mut state.work.k, &layer.attn_k_norm, m * n_kv, head_dim, eps, s)?;
                    if layer.is_swa {
                        gpu::rope_norm_dev_f32(&mut state.work.q, None, m, n_head, head_dim, head_dim, &state.work.verify_pos, self.cfg.rope_freq_base, s)?;
                        gpu::rope_norm_dev_f32(&mut state.work.k, None, m, n_kv, head_dim, head_dim, &state.work.verify_pos, self.cfg.rope_freq_base, s)?;
                    }
                    gpu::kv_cache_write_batch_dev_f32(&state.work.k, &state.work.v, k_cache, v_cache, &state.work.verify_pos, m, kv_dim, s)
                }
            })? as f64;
            *by_op.entry("attention").or_default() += time_op(&mut || {
                gpu::attention_batch_dev_f32(&state.work.q, k_cache, v_cache, &mut state.work.attn_out, &state.work.verify_pos, m, n_head, n_kv, head_dim, swa, s)
            })? as f64;
            *by_op.entry("sig_gate_qx").or_default() += time_op(&mut || {
                if use_iu8 {
                    gpu::sigmoid_elem_gate_to_i8_blk256(&state.work.attn_out, &state.work.attn_gate, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales, Some(&mut state.work.verify_x_sum16), m * q_dim, s)
                } else {
                    gpu::sigmoid_elem_gate_to_f16(&state.work.attn_out, &state.work.attn_gate, &mut state.work.verify_x_f16, m * q_dim, s)
                }
            })? as f64;
            {
                let ms = time_op(&mut || {
                    if use_iu8 {
                        verify_i8_matmul(&layer.attn_output, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, &mut state.work.op_out, Some(&mut state.work.verify_splitk), m, n_embd, q_dim, stream)
                    } else {
                        gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &layer.attn_output.data, &mut state.work.op_out, Some(&mut state.work.verify_splitk), layer.attn_output.exec_type, m, n_embd, q_dim, s)
                    }
                })? as f64;
                *by_op.entry("attn_output").or_default() += ms;
                let e = by_qt.entry(format!("{:?}", layer.attn_output.dtype)).or_default();
                e.0 += ms; e.1 += layer.attn_output.data.len(); e.2 += 1;
            }
            *by_op.entry("post_norm_qx").or_default() += time_op(&mut || {
                if use_iu8 {
                    gpu::post_norm_add_rms_norm_eps_to_i8_blk256(&mut state.work.x, &state.work.op_out, &layer.attn_post_norm, &layer.ffn_norm, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales, Some(&mut state.work.verify_x_sum16), m, n_embd, post_eps, eps, s)
                } else {
                    gpu::post_norm_add_rms_norm_eps_to_f16(&mut state.work.x, &state.work.op_out, &layer.attn_post_norm, Some(&layer.ffn_norm), Some(&mut state.work.verify_x_f16), m, n_embd, post_eps, eps, s)
                }
            })? as f64;
            if prof_fused
                && use_iu8
                && layer.ffn_gate.is_interleaved
                && layer.ffn_up.is_interleaved
            {
                let ms = time_op(&mut || {
                    let ops = [
                        gpu::FusedIlOp {
                            w: layer.ffn_gate.data.as_ptr(),
                            y: state.work.ffn_gate.as_mut_ptr(),
                            n: n_ff,
                            qt: layer.ffn_gate.exec_type,
                        },
                        gpu::FusedIlOp {
                            w: layer.ffn_up.data.as_ptr(),
                            y: state.work.ffn_up.as_mut_ptr(),
                            n: n_ff,
                            qt: layer.ffn_up.exec_type,
                        },
                    ];
                    gpu::matmul_quant_wmma16_i8_il_fused(
                        &state.work.verify_x_i8,
                        &state.work.verify_x_scales,
                        &state.work.verify_x_sum16,
                        &ops,
                        m,
                        n_embd,
                        s,
                    )
                })? as f64;
                *by_op.entry("ffn_gu_fused").or_default() += ms;
                let bytes_total = layer.ffn_gate.data.len() + layer.ffn_up.data.len();
                for mat in [&layer.ffn_gate, &layer.ffn_up] {
                    let e = by_qt.entry(format!("{:?}", mat.dtype)).or_default();
                    e.0 += ms * mat.data.len() as f64 / bytes_total as f64;
                    e.1 += mat.data.len();
                    e.2 += 1;
                }
            } else {
                for (op_name, mat, dst) in [
                    ("ffn_gate", &layer.ffn_gate, &mut state.work.ffn_gate),
                    ("ffn_up", &layer.ffn_up, &mut state.work.ffn_up),
                ] {
                    let ms = time_op(&mut || {
                        if use_iu8 {
                            verify_i8_matmul(
                                mat,
                                &state.work.verify_x_i8,
                                &state.work.verify_x_scales,
                                &state.work.verify_x_sum16,
                                dst,
                                None,
                                m,
                                n_ff,
                                n_embd,
                                stream,
                            )
                        } else {
                            gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &mat.data, dst, None, mat.exec_type, m, n_ff, n_embd, s)
                        }
                    })? as f64;
                    *by_op.entry(op_name).or_default() += ms;
                    let e = by_qt.entry(format!("{:?}", mat.dtype)).or_default();
                    e.0 += ms; e.1 += mat.data.len(); e.2 += 1;
                }
            }
            *by_op.entry("swiglu_qx").or_default() += time_op(&mut || {
                if use_iu8 {
                    gpu::swiglu_to_i8_blk256(&state.work.ffn_gate, &state.work.ffn_up, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales, Some(&mut state.work.verify_x_sum16), m * n_ff, s)
                } else {
                    gpu::swiglu_to_f16(&state.work.ffn_gate, &state.work.ffn_up, &mut state.work.verify_x_f16, m * n_ff, s)
                }
            })? as f64;
            {
                let ms = time_op(&mut || {
                    if use_iu8 {
                        verify_i8_matmul(&layer.ffn_down, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, &mut state.work.op_out, Some(&mut state.work.verify_splitk), m, n_embd, n_ff, stream)
                    } else {
                        gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &layer.ffn_down.data, &mut state.work.op_out, Some(&mut state.work.verify_splitk), layer.ffn_down.exec_type, m, n_embd, n_ff, s)
                    }
                })? as f64;
                *by_op.entry("ffn_down").or_default() += ms;
                let e = by_qt.entry(format!("{:?}", layer.ffn_down.dtype)).or_default();
                e.0 += ms; e.1 += layer.ffn_down.data.len(); e.2 += 1;
            }
            let next_norm = if il + 1 < n_layer { &self.layers[il + 1].attn_norm } else { &self.output_norm };
            *by_op.entry("post_norm_qx").or_default() += time_op(&mut || {
                if use_iu8 {
                    gpu::post_norm_add_rms_norm_eps_to_i8_blk256(&mut state.work.x, &state.work.op_out, &layer.ffn_post_norm, next_norm, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales, Some(&mut state.work.verify_x_sum16), m, n_embd, post_eps, eps, s)
                } else {
                    gpu::post_norm_add_rms_norm_eps_to_f16(&mut state.work.x, &state.work.op_out, &layer.ffn_post_norm, Some(next_norm), Some(&mut state.work.verify_x_f16), m, n_embd, post_eps, eps, s)
                }
            })? as f64;
        }
        {
            let ms = time_op(&mut || {
                if use_iu8 {
                    verify_i8_matmul(&self.output_weight, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, &mut state.work.verify_logits, None, m, self.cfg.n_vocab, n_embd, stream)
                } else {
                    verify_f16_matmul(&self.output_weight, &state.work.verify_x_f16, &mut state.work.verify_logits, None, m, self.cfg.n_vocab, n_embd, stream)
                }
            })? as f64;
            *by_op.entry("lm_head").or_default() += ms;
            let e = by_qt.entry(format!("{:?}", self.output_weight.dtype)).or_default();
            e.0 += ms; e.1 += self.output_weight.data.len(); e.2 += 1;
        }
        *by_op.entry("argmax").or_default() += time_op(&mut || {
            gpu::argmax_batch_fast_f32(&state.work.verify_logits, &mut state.work.verify_splitk, &mut state.work.verify_ids, m, self.cfg.n_vocab, s)
        })? as f64;

        let tot: f64 = by_op.values().sum();
        let tag = if use_iu8 { "IU8 WMMA16" } else { "FP16 WMMA16" };
        eprintln!("\n=== Cold-Cache Verify-16 Profile ({tag}, pos={pos}, total={tot:.2} ms) ===");
        for (k, v) in &by_op {
            eprintln!("  {k:<18}: {v:6.2} ms ({:5.1}%)", 100.0 * v / tot);
        }
        eprintln!("--- By Quant Type (cold DRAM GB/s) ---");
        let mut qv: Vec<_> = by_qt.into_iter().collect();
        qv.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        for (qt, (ms, bytes, cnt)) in qv {
            let gb = bytes as f64 / 1e9;
            eprintln!("  {qt:<10} ({cnt:3} mats, {gb:5.3} GB): {ms:6.2} ms ({:5.1} GB/s)", gb / (ms / 1000.0));
        }
        Ok(())
    }

    /// Run `tokens` starting at `pos_start` through all 52 layers (or `max_layers` for layer-by-layer debugging).
    /// When `compute_logits` is true, computes final norm + `output.weight` + `logit_scale` + `softcap(20)` + argmax.
    pub fn forward_batch(
        &self,
        tokens: &[usize],
        pos_start: usize,
        state: &mut GlimmerGpuRun<'_>,
        stream: &GpuStream,
        compute_logits: bool,
        max_layers: Option<usize>,
    ) -> Result<Option<usize>, String> {
        self.forward_batch_with_taps(tokens, pos_start, state, stream, compute_logits, max_layers, None)
    }

    /// Same as `forward_batch`, optionally capturing target hidden states at `tap_layers` into `taps_buf`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_with_taps(
        &self,
        tokens: &[usize],
        pos_start: usize,
        state: &mut GlimmerGpuRun<'_>,
        stream: &GpuStream,
        compute_logits: bool,
        max_layers: Option<usize>,
        mut taps_out: Option<(&mut DeviceBuf<f32>, &[usize])>,
    ) -> Result<Option<usize>, String> {
        let m = tokens.len();
        if m == 0 {
            return Ok(None);
        }
        if m > state.work.max_batch {
            return Err(format!("m={m} exceeds max_batch={}", state.work.max_batch));
        }
        if m == 1 && max_layers.is_none() {
            if self.output_weight.is_wmma16_layout() {
                let preds = self.forward_verify_batch(tokens, pos_start, state, stream, taps_out)?;
                return Ok(if compute_logits { Some(preds[0]) } else { None });
            }
            if compute_logits && taps_out.is_none() {
                return self
                    .forward_decode_graph(tokens[0], pos_start, state, stream)
                    .map(Some);
            }
        }

        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let n_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let q_dim = n_head * head_dim;
        let kv_dim = n_kv * head_dim;
        let n_ff = self.cfg.n_ff;
        let eps = self.cfg.rms_eps;
        let post_eps = self.cfg.post_norm_eps;
        let s = Some(stream);

        // 1. Host-RAM BF16 embedding lookup -> H2D -> weightless embd_norm (eps = 1e-5)
        self.lookup_embeddings_host(tokens, &mut state.work.host_embd_tmp);
        gpu::copy_prefix_h2d(&mut state.work.x, &state.work.host_embd_tmp, s)?;
        gpu::rms_norm_no_weight_f32_inplace(&mut state.work.x, m, n_embd, eps, s)?;

        // 2. 52 Attention + Dense SwiGLU layers
        let prof = std::env::var_os("SWIK_PROF_PREFILL").is_some();
        let (mut t_deq, mut t_wmma, mut t_attn, mut t_other) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let sync_ms = |t0: std::time::Instant| -> Result<f64, String> {
            stream.sync()?;
            Ok(t0.elapsed().as_secs_f64() * 1000.0)
        };
        let force_f32 = std::env::var_os("SWIK_PREFILL_F32").is_some();
        let use_f16x = !force_f32 && m >= 16 && state.work.x_f16_scratch.len() >= m * n_ff;
        let use_iu8 = use_f16x
            && std::env::var_os("SWIK_PREFILL_FP16").is_none()
            && state.work.x_i8_scratch.len() >= m * n_ff;
        let mut il_tmp: Option<DeviceBuf<u8>> = if self.has_interleaved && (m < 16 || !use_iu8) {
            let mut max_bytes = 0usize;
            for l in &self.layers {
                for mat in [
                    &l.attn_q, &l.attn_k, &l.attn_v, &l.attn_gate, &l.attn_output,
                    &l.ffn_gate, &l.ffn_up, &l.ffn_down,
                ] {
                    if mat.is_interleaved {
                        max_bytes = max_bytes.max(mat.data.len());
                    }
                }
            }
            if max_bytes > 0 {
                Some(DeviceBuf::<u8>::alloc(max_bytes)?)
            } else {
                None
            }
        } else {
            None
        };
        let mut t_qkv_mm = 0.0f64;
        let mut t_out_mm = 0.0f64;
        let mut t_ffn_gu_mm = 0.0f64;
        let mut t_ffn_dn_mm = 0.0f64;
        let t_quant_x = 0.0f64;
        let mut t_qk_rope = 0.0f64;
        let mut t_sig = 0.0f64;
        let mut t_pnorm = 0.0f64;
        let mut t_swiglu = 0.0f64;
        let n_run = max_layers.unwrap_or(self.cfg.n_layer).min(self.cfg.n_layer);
        if n_run > 0 {
            let t0 = std::time::Instant::now();
            gpu::rms_norm_f32(&state.work.x, &self.layers[0].attn_norm, &mut state.work.norm_buf, m, n_embd, eps, s)?;
            if use_f16x {
                gpu::f32_to_f16(&state.work.norm_buf, &mut state.work.x_f16_scratch, m * n_embd, s)?;
                if use_iu8 {
                    gpu::quantize_f16_to_i8_blk256(
                        &state.work.x_f16_scratch,
                        &mut state.work.x_i8_scratch,
                        &mut state.work.x_scales_scratch,
                        m * n_embd,
                        s,
                    )?;
                }
            }
            if prof { t_other += sync_ms(t0)?; }
        }
        for il in 0..n_run {
            let layer = &self.layers[il];

            let mut run_mm = |mat: &GpuQuantMatrix,
                              inp: &DeviceBuf<f32>,
                              x_f16: &mut DeviceBuf<u16>,
                              x_i8: &mut DeviceBuf<i8>,
                              x_sc: &mut DeviceBuf<f32>,
                              out: &mut DeviceBuf<f32>,
                              scratch: &mut DeviceBuf<u16>,
                              w_sc: &mut DeviceBuf<f32>,
                              reuse_x: bool,
                              il_tmp: &mut Option<DeviceBuf<u8>>| -> Result<f64, String> {
                if use_iu8
                    && mat.cols % 256 == 0
                    && scratch.len() * 2 >= mat.rows * mat.cols
                    && x_i8.len() >= m * mat.cols
                {
                    if !reuse_x {
                        gpu::quantize_f16_to_i8_blk256(x_f16, x_i8, x_sc, m * mat.cols, s)?;
                    }
                    if prof {
                        let t0 = std::time::Instant::now();
                        if mat.is_interleaved {
                            mat.dequantize_prefill_i8_scratch(scratch, w_sc, s)?;
                        } else if mat.is_tile16 {
                            gpu::dequantize_tile16_row_i8_blk256_scratch(
                                &mat.data, scratch, w_sc, mat.exec_type, mat.rows, mat.cols, s,
                            )?;
                        } else {
                            gpu::dequantize_row_i8_blk256_scratch(
                                &mat.data, scratch, w_sc, mat.exec_type, mat.rows * mat.cols, s,
                            )?;
                        }
                        t_deq += sync_ms(t0)?;
                        let t1 = std::time::Instant::now();
                        gpu::matmul_wmma_i8_blk256_f32_scratch(
                            x_i8, x_sc, scratch, w_sc, out, m, mat.rows, mat.cols, s,
                        )?;
                        let dt = sync_ms(t1)?;
                        t_wmma += dt;
                        Ok(dt)
                    } else {
                        mat.matmul_prefill_i8x(x_i8, x_sc, out, m, scratch, w_sc, s)?;
                        Ok(0.0)
                    }
                } else if mat.is_interleaved {
                    let tmp = il_tmp
                        .as_mut()
                        .ok_or_else(|| "missing IL prefill scratch".to_string())?;
                    gpu::unpack_il_tile16_ptr(
                        &mat.data,
                        tmp.as_mut_ptr() as *mut u16,
                        mat.exec_type,
                        mat.rows,
                        mat.cols,
                        s,
                    )?;
                    gpu::dequantize_tile16_row_f16_ptr(
                        tmp.as_ptr() as *const u8,
                        scratch,
                        mat.exec_type,
                        mat.rows,
                        mat.cols,
                        s,
                    )?;
                    gpu::matmul_wmma(inp, scratch, out, m, mat.rows, mat.cols, s)?;
                    Ok(0.0)
                } else if use_f16x && scratch.len() >= mat.rows * mat.cols && x_f16.len() >= m * mat.cols {
                    if !reuse_x {
                        gpu::f32_to_f16(inp, x_f16, m * mat.cols, s)?;
                    }
                    if prof {
                        let t0 = std::time::Instant::now();
                        if mat.is_tile16 {
                            gpu::dequantize_tile16_row_f16(&mat.data, scratch, mat.exec_type, mat.rows, mat.cols, s)?;
                        } else {
                            gpu::dequantize_row_f16(&mat.data, scratch, mat.exec_type, mat.rows * mat.cols, s)?;
                        }
                        t_deq += sync_ms(t0)?;
                        let t1 = std::time::Instant::now();
                        gpu::matmul_wmma_f16_f32(x_f16, scratch, out, m, mat.rows, mat.cols, s)?;
                        let dt = sync_ms(t1)?;
                        t_wmma += dt;
                        Ok(dt)
                    } else {
                        mat.matmul_prefill_f16x(x_f16, out, m, scratch, s)?;
                        Ok(0.0)
                    }
                } else if force_f32 {
                    mat.matmul(inp, out, m, s)?;
                    Ok(0.0)
                } else {
                    mat.matmul_prefill(inp, out, m, scratch, s)?;
                    Ok(0.0)
                }
            };

            // Q, K, V, Gate projections (x_f16_scratch / x_i8_scratch already ready from layer 0 or previous layer!)
            t_qkv_mm += run_mm(&layer.attn_q, &state.work.norm_buf, &mut state.work.x_f16_scratch, &mut state.work.x_i8_scratch, &mut state.work.x_scales_scratch, &mut state.work.q, &mut state.work.w_f16_scratch, &mut state.work.w_scales_scratch, use_f16x, &mut il_tmp)?;
            t_qkv_mm += run_mm(&layer.attn_k, &state.work.norm_buf, &mut state.work.x_f16_scratch, &mut state.work.x_i8_scratch, &mut state.work.x_scales_scratch, &mut state.work.k, &mut state.work.w_f16_scratch, &mut state.work.w_scales_scratch, true, &mut il_tmp)?;
            t_qkv_mm += run_mm(&layer.attn_v, &state.work.norm_buf, &mut state.work.x_f16_scratch, &mut state.work.x_i8_scratch, &mut state.work.x_scales_scratch, &mut state.work.v, &mut state.work.w_f16_scratch, &mut state.work.w_scales_scratch, true, &mut il_tmp)?;
            t_qkv_mm += run_mm(&layer.attn_gate, &state.work.norm_buf, &mut state.work.x_f16_scratch, &mut state.work.x_i8_scratch, &mut state.work.x_scales_scratch, &mut state.work.attn_gate, &mut state.work.w_f16_scratch, &mut state.work.w_scales_scratch, true, &mut il_tmp)?;

            let t0 = std::time::Instant::now();
            // QK-Norm (eps = 1e-5)
            gpu::rms_norm_f32_inplace(&mut state.work.q, &layer.attn_q_norm, m * n_head, head_dim, eps, s)?;
            gpu::rms_norm_f32_inplace(&mut state.work.k, &layer.attn_k_norm, m * n_kv, head_dim, eps, s)?;

            // Interleaved (NORM) RoPE on SWA layers ONLY; Global layers are NoPE!
            if layer.is_swa {
                gpu::rope_norm_f32(
                    &mut state.work.q,
                    None,
                    m,
                    n_head,
                    head_dim,
                    head_dim,
                    pos_start,
                    self.cfg.rope_freq_base,
                    s,
                )?;
                gpu::rope_norm_f32(
                    &mut state.work.k,
                    None,
                    m,
                    n_kv,
                    head_dim,
                    head_dim,
                    pos_start,
                    self.cfg.rope_freq_base,
                    s,
                )?;
            }
            if prof { let dt = sync_ms(t0)?; t_other += dt; t_qk_rope += dt; }

            // KV cache write + GQA 16:1 attention
            let t0 = std::time::Instant::now();
            let compact = state.session.is_compact();
            let _kv = state.session.bind_kv(il);
            let (k_cache, v_cache) = (&mut state.session.k_caches[il], &mut state.session.v_caches[il]);
            let swa = if layer.is_swa {
                Some(self.cfg.swa_window)
            } else {
                None
            };
            if m == 1 && !compact {
                gpu::kv_cache_write_f32(&state.work.k, &state.work.v, k_cache, v_cache, pos_start, kv_dim, s)?;
                gpu::attention_step_f32(
                    &state.work.q,
                    k_cache,
                    v_cache,
                    &mut state.work.attn_out,
                    pos_start,
                    n_head,
                    n_kv,
                    head_dim,
                    swa,
                    s,
                )?;
            } else {
                gpu::kv_cache_write_batch_f32(&state.work.k, &state.work.v, k_cache, v_cache, pos_start, m, kv_dim, s)?;
                gpu::attention_batch_f32(
                    &state.work.q,
                    k_cache,
                    v_cache,
                    &mut state.work.attn_out,
                    pos_start,
                    m,
                    n_head,
                    n_kv,
                    head_dim,
                    swa,
                    s,
                )?;
            }
            if prof { t_attn += sync_ms(t0)?; }

            // Elementwise sigmoid attention gate -> directly to x_i8_scratch (IU8) or x_f16_scratch (FP16)!
            let t0 = std::time::Instant::now();
            if use_iu8 {
                gpu::sigmoid_elem_gate_to_i8_blk256(
                    &state.work.attn_out,
                    &state.work.attn_gate,
                    &mut state.work.x_i8_scratch,
                    &mut state.work.x_scales_scratch,
                    None,
                    m * q_dim,
                    s,
                )?;
            } else if use_f16x {
                gpu::sigmoid_elem_gate_to_f16(&state.work.attn_out, &state.work.attn_gate, &mut state.work.x_f16_scratch, m * q_dim, s)?;
            } else {
                gpu::sigmoid_elem_gate_f32(&mut state.work.attn_out, &state.work.attn_gate, m * q_dim, s)?;
            }
            if prof { let dt = sync_ms(t0)?; t_other += dt; t_sig += dt; }

            // Output projection + fused post_attention_norm(1e-8) + residual add + ffn_norm(1e-5)
            t_out_mm += run_mm(&layer.attn_output, &state.work.attn_out, &mut state.work.x_f16_scratch, &mut state.work.x_i8_scratch, &mut state.work.x_scales_scratch, &mut state.work.op_out, &mut state.work.w_f16_scratch, &mut state.work.w_scales_scratch, use_f16x, &mut il_tmp)?;
            let t0 = std::time::Instant::now();
            if use_iu8 {
                gpu::post_norm_add_rms_norm_eps_to_i8_blk256(
                    &mut state.work.x,
                    &state.work.op_out,
                    &layer.attn_post_norm,
                    &layer.ffn_norm,
                    &mut state.work.x_i8_scratch,
                    &mut state.work.x_scales_scratch,
                    None,
                    m,
                    n_embd,
                    post_eps,
                    eps,
                    s,
                )?;
                if prof { let dt = sync_ms(t0)?; t_other += dt; t_pnorm += dt; }
            } else if use_f16x {
                gpu::post_norm_add_rms_norm_eps_to_f16(
                    &mut state.work.x,
                    &state.work.op_out,
                    &layer.attn_post_norm,
                    Some(&layer.ffn_norm),
                    Some(&mut state.work.x_f16_scratch),
                    m,
                    n_embd,
                    post_eps,
                    eps,
                    s,
                )?;
                if prof { let dt = sync_ms(t0)?; t_other += dt; t_pnorm += dt; }
            } else {
                gpu::post_norm_add_rms_norm_eps_f32(
                    &mut state.work.x,
                    &state.work.op_out,
                    &layer.attn_post_norm,
                    Some(&layer.ffn_norm),
                    Some(&mut state.work.norm_buf),
                    m,
                    n_embd,
                    post_eps,
                    eps,
                    s,
                )?;
                if prof { let dt = sync_ms(t0)?; t_other += dt; t_pnorm += dt; }
            }
            t_ffn_gu_mm += run_mm(&layer.ffn_gate, &state.work.norm_buf, &mut state.work.x_f16_scratch, &mut state.work.x_i8_scratch, &mut state.work.x_scales_scratch, &mut state.work.ffn_gate, &mut state.work.w_f16_scratch, &mut state.work.w_scales_scratch, use_f16x, &mut il_tmp)?;
            t_ffn_gu_mm += run_mm(&layer.ffn_up, &state.work.norm_buf, &mut state.work.x_f16_scratch, &mut state.work.x_i8_scratch, &mut state.work.x_scales_scratch, &mut state.work.ffn_up, &mut state.work.w_f16_scratch, &mut state.work.w_scales_scratch, true, &mut il_tmp)?;
            let t0 = std::time::Instant::now();
            if use_iu8 {
                gpu::swiglu_to_i8_blk256(
                    &state.work.ffn_gate,
                    &state.work.ffn_up,
                    &mut state.work.x_i8_scratch,
                    &mut state.work.x_scales_scratch,
                    None,
                    m * n_ff,
                    s,
                )?;
                if prof { let dt = sync_ms(t0)?; t_other += dt; t_swiglu += dt; }
            } else if use_f16x {
                gpu::swiglu_to_f16(&state.work.ffn_gate, &state.work.ffn_up, &mut state.work.x_f16_scratch, m * n_ff, s)?;
                if prof { let dt = sync_ms(t0)?; t_other += dt; t_swiglu += dt; }
            } else {
                gpu::swiglu_n_f32(&state.work.ffn_gate, &state.work.ffn_up, &mut state.work.ffn_hidden, m * n_ff, s)?;
                if prof { let dt = sync_ms(t0)?; t_other += dt; t_swiglu += dt; }
            }
            t_ffn_dn_mm += run_mm(&layer.ffn_down, &state.work.ffn_hidden, &mut state.work.x_f16_scratch, &mut state.work.x_i8_scratch, &mut state.work.x_scales_scratch, &mut state.work.op_out, &mut state.work.w_f16_scratch, &mut state.work.w_scales_scratch, use_f16x, &mut il_tmp)?;

            // Fused post_ffw_norm(1e-8) + residual add (+ next layer attn_norm(1e-5))
            let t0 = std::time::Instant::now();
            if il + 1 < n_run {
                if use_iu8 {
                    gpu::post_norm_add_rms_norm_eps_to_i8_blk256(
                        &mut state.work.x,
                        &state.work.op_out,
                        &layer.ffn_post_norm,
                        &self.layers[il + 1].attn_norm,
                        &mut state.work.x_i8_scratch,
                        &mut state.work.x_scales_scratch,
                        None,
                        m,
                        n_embd,
                        post_eps,
                        eps,
                        s,
                    )?;
                    if prof { let dt = sync_ms(t0)?; t_other += dt; t_pnorm += dt; }
                } else if use_f16x {
                    gpu::post_norm_add_rms_norm_eps_to_f16(
                        &mut state.work.x,
                        &state.work.op_out,
                        &layer.ffn_post_norm,
                        Some(&self.layers[il + 1].attn_norm),
                        Some(&mut state.work.x_f16_scratch),
                        m,
                        n_embd,
                        post_eps,
                        eps,
                        s,
                    )?;
                    if prof { let dt = sync_ms(t0)?; t_other += dt; t_pnorm += dt; }
                } else {
                    gpu::post_norm_add_rms_norm_eps_f32(
                        &mut state.work.x,
                        &state.work.op_out,
                        &layer.ffn_post_norm,
                        Some(&self.layers[il + 1].attn_norm),
                        Some(&mut state.work.norm_buf),
                        m,
                        n_embd,
                        post_eps,
                        eps,
                        s,
                    )?;
                    if prof { let dt = sync_ms(t0)?; t_other += dt; t_pnorm += dt; }
                }
            } else {
                gpu::post_norm_add_rms_norm_eps_f32(
                    &mut state.work.x,
                    &state.work.op_out,
                    &layer.ffn_post_norm,
                    None,
                    None,
                    m,
                    n_embd,
                    post_eps,
                    eps,
                    s,
                )?;
                if prof { let dt = sync_ms(t0)?; t_other += dt; t_pnorm += dt; }
            }
            if let Some((ref mut taps_buf, tap_layers)) = taps_out {
                if let Some(tap_idx) = tap_layers.iter().position(|&tl| tl == il + 1) {
                    gpu::copy_tap_f32(&state.work.x, taps_buf, m, n_embd, tap_idx, tap_layers.len(), s)?;
                }
            }
        }
        if prof {
            let tot = t_deq + t_wmma + t_attn + t_other;
            eprintln!(
                "[prefill prof m={m} pos={pos_start}] deq={t_deq:.1}ms wmma={t_wmma:.1}ms (qkvg={t_qkv_mm:.1} out={t_out_mm:.1} ffn_gu={t_ffn_gu_mm:.1} ffn_dn={t_ffn_dn_mm:.1}) attn={t_attn:.1}ms other={t_other:.1}ms (qx={t_quant_x:.1} qk_rope={t_qk_rope:.1} sig={t_sig:.1} pnorm={t_pnorm:.1} swiglu={t_swiglu:.1}) total={tot:.1}ms"
            );
        }

        if !compute_logits {
            return Ok(None);
        }

        // 3. Final RMSNorm (eps = 1e-5) + output.weight + logit_scale + softcap(20.0) + argmax
        if m == 1 {
            gpu::rms_norm_f32(&state.work.x, &self.output_norm, &mut state.work.last_norm_buf, 1, n_embd, eps, s)?;
        } else {
            gpu::copy_f32(&state.work.x, &mut state.work.last_x_buf, (m - 1) * n_embd, n_embd, s)?;
            gpu::rms_norm_f32(&state.work.last_x_buf, &self.output_norm, &mut state.work.last_norm_buf, 1, n_embd, eps, s)?;
        }
        if self.output_weight.is_wmma16_layout() {
            gpu::f32_to_f16(&state.work.last_norm_buf, &mut state.work.verify_x_f16, n_embd, s)?;
            verify_f16_matmul(
                &self.output_weight,
                &state.work.verify_x_f16,
                &mut state.work.logits,
                None,
                1,
                self.cfg.n_vocab,
                n_embd,
                stream,
            )?;
        } else {
            self.output_weight.matmul(&state.work.last_norm_buf, &mut state.work.logits, 1, s)?;
        }
        gpu::logit_scale_softcap_f32(
            &mut state.work.logits,
            self.cfg.n_vocab,
            self.cfg.logit_scale,
            self.cfg.logit_softcap,
            s,
        )?;
        gpu::argmax_f32(&state.work.logits, &mut state.work.next_token_idx, s)?;

        let next = state.work.next_token_idx.to_vec(s)?[0] as usize;
        Ok(Some(next))
    }

    /// Speculative verification forward pass for `m = 1..32` tokens (linear chain wrapper).
    pub fn forward_verify_batch(
        &self,
        tokens: &[usize],
        pos_start: usize,
        state: &mut GlimmerGpuRun<'_>,
        stream: &GpuStream,
        taps_out: Option<(&mut DeviceBuf<f32>, &[usize])>,
    ) -> Result<Vec<usize>, String> {
        let m = tokens.len();
        let depths: Vec<i32> = (0..m as i32).collect();
        let masks: Vec<i32> = (0..m)
            .map(|i| if i == 31 { -1i32 } else { ((1u32 << (i + 1)) - 1) as i32 })
            .collect();
        self.forward_verify_tree(tokens, &depths, &masks, pos_start, state, stream, taps_out)
    }

    /// Speculative tree verification forward pass for `m = 1..32` tokens with per-node
    /// `depths[m]` (for RoPE) and ancestor bitmasks `tree_masks[m]` (for tree attention).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_verify_tree(
        &self,
        tokens: &[usize],
        depths: &[i32],
        tree_masks: &[i32],
        pos_start: usize,
        state: &mut GlimmerGpuRun<'_>,
        stream: &GpuStream,
        mut taps_out: Option<(&mut DeviceBuf<f32>, &[usize])>,
    ) -> Result<Vec<usize>, String> {
        let orig_m = tokens.len();
        if orig_m == 0 || orig_m > 32 {
            return Err(format!("forward_verify_tree expects 1..=32 tokens, got {orig_m}"));
        }
        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let n_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let q_dim = n_head * head_dim;
        let kv_dim = n_kv * head_dim;
        let n_ff = self.cfg.n_ff;
        let eps = self.cfg.rms_eps;
        let post_eps = self.cfg.post_norm_eps;
        let s = Some(stream);
        let kv_cap = state.session.max_seq;

        // Fast path: HIP Graph capture/replay for M == 16 (verify16) or 17..=32 (padded to 32, verify32)!
        // Keep orig_m < 16 on the exact baseline path so the final partial round is 100% bit-exact.
        let target_gm = if orig_m > 16 { 32usize } else { 16usize };
        let use_iu8_verify = std::env::var_os("SWIK_VERIFY_FP16").is_none();
        let can_graph = orig_m >= 16
            && self.output_weight.is_wmma16_layout()
            && pos_start + target_gm <= kv_cap
            && (target_gm == 16 || (use_iu8_verify && self.output_weight.is_interleaved));

        if can_graph {
            let m = target_gm;
            let model_id = self as *const Self as usize;
            let taps_ptr = taps_out.as_ref().map_or(0usize, |(buf, _)| buf.as_ptr() as usize);
            let key = (model_id, state.session.id, taps_ptr);
            let need_capture = if m == 32 {
                state.work.verify32_graph.is_none() || state.work.verify32_graph_key != key
            } else {
                state.work.verify_graph.is_none() || state.work.verify_graph_key != key
            };
            if need_capture {
                stream.sync()?;
                stream.begin_capture()?;

                gpu::rms_norm_no_weight_f32_inplace(&mut state.work.x, m, n_embd, eps, s)?;
                gpu::rms_norm_f32(&state.work.x, &self.layers[0].attn_norm, &mut state.work.norm_buf, m, n_embd, eps, s)?;
                if use_iu8_verify {
                    gpu::quantize_f32_to_i8_blk256_sum16(&state.work.norm_buf, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales, &mut state.work.verify_x_sum16, m * n_embd, s)?;
                } else {
                    gpu::f32_to_f16(&state.work.norm_buf, &mut state.work.verify_x_f16, m * n_embd, s)?;
                }

                for il in 0..self.cfg.n_layer {
                    let layer = &self.layers[il];
                    let next_norm = if il + 1 < self.cfg.n_layer {
                        &self.layers[il + 1].attn_norm
                    } else {
                        &self.output_norm
                    };

                    if use_iu8_verify {
                        let qkvg_all_il = layer.attn_q.is_interleaved
                            && layer.attn_k.is_interleaved
                            && layer.attn_v.is_interleaved
                            && layer.attn_gate.is_interleaved;
                        let qkvg_blocks = 2 * ((q_dim + 127) / 128) + 2 * ((kv_dim + 127) / 128);
                        let qkvg_setting = std::env::var("SWIK_VERIFY_QKVG").ok();
                        let qkvg_enabled = qkvg_setting.as_deref() != Some("0")
                            && (qkvg_blocks >= 64 || qkvg_setting.as_deref() == Some("1"));
                        if qkvg_all_il && qkvg_enabled {
                            let ops = [
                                gpu::FusedIlOp {
                                    w: layer.attn_q.data.as_ptr(),
                                    y: state.work.q.as_mut_ptr(),
                                    n: q_dim,
                                    qt: layer.attn_q.exec_type,
                                },
                                gpu::FusedIlOp {
                                    w: layer.attn_k.data.as_ptr(),
                                    y: state.work.k.as_mut_ptr(),
                                    n: kv_dim,
                                    qt: layer.attn_k.exec_type,
                                },
                                gpu::FusedIlOp {
                                    w: layer.attn_v.data.as_ptr(),
                                    y: state.work.v.as_mut_ptr(),
                                    n: kv_dim,
                                    qt: layer.attn_v.exec_type,
                                },
                                gpu::FusedIlOp {
                                    w: layer.attn_gate.data.as_ptr(),
                                    y: state.work.attn_gate.as_mut_ptr(),
                                    n: q_dim,
                                    qt: layer.attn_gate.exec_type,
                                },
                            ];
                            if m > 16 {
                                gpu::matmul_quant_wmma32_i8_il_fused(
                                    &state.work.verify_x_i8,
                                    &state.work.verify_x_scales,
                                    &state.work.verify_x_sum16,
                                    &ops,
                                    m,
                                    n_embd,
                                    Some(stream),
                                )?;
                            } else {
                                gpu::matmul_quant_wmma16_i8_il_fused(
                                    &state.work.verify_x_i8,
                                    &state.work.verify_x_scales,
                                    &state.work.verify_x_sum16,
                                    &ops,
                                    m,
                                    n_embd,
                                    Some(stream),
                                )?;
                            }
                        } else {
                            verify_i8_matmul_m(&layer.attn_q, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, &mut state.work.q, Some(&mut state.work.verify_splitk), m, q_dim, n_embd, stream)?;
                            verify_i8_matmul_m(&layer.attn_k, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, &mut state.work.k, Some(&mut state.work.verify_splitk), m, kv_dim, n_embd, stream)?;
                            verify_i8_matmul_m(&layer.attn_v, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, &mut state.work.v, Some(&mut state.work.verify_splitk), m, kv_dim, n_embd, stream)?;
                            verify_i8_matmul_m(&layer.attn_gate, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, &mut state.work.attn_gate, Some(&mut state.work.verify_splitk), m, q_dim, n_embd, stream)?;
                        }
                    } else {
                        gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &layer.attn_q.data, &mut state.work.q, Some(&mut state.work.verify_splitk), layer.attn_q.exec_type, m, q_dim, n_embd, s)?;
                        gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &layer.attn_k.data, &mut state.work.k, Some(&mut state.work.verify_splitk), layer.attn_k.exec_type, m, kv_dim, n_embd, s)?;
                        gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &layer.attn_v.data, &mut state.work.v, Some(&mut state.work.verify_splitk), layer.attn_v.exec_type, m, kv_dim, n_embd, s)?;
                        gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &layer.attn_gate.data, &mut state.work.attn_gate, Some(&mut state.work.verify_splitk), layer.attn_gate.exec_type, m, q_dim, n_embd, s)?;
                    }

                    let _kv = state.session.bind_kv(il);
                    let (k_cache, v_cache) = (&mut state.session.k_caches[il], &mut state.session.v_caches[il]);
                    let swa = if layer.is_swa { Some(self.cfg.swa_window) } else { None };
                    if head_dim == 128 {
                        gpu::glimmer_verify_qk_norm_rope_kv_tree_dev_f32(
                            &mut state.work.q,
                            &state.work.k,
                            &state.work.v,
                            &layer.attn_q_norm,
                            &layer.attn_k_norm,
                            k_cache,
                            v_cache,
                            &state.work.verify_pos,
                            &state.work.verify_depths,
                            m,
                            n_head,
                            n_kv,
                            head_dim,
                            layer.is_swa,
                            self.cfg.rope_freq_base,
                            eps,
                            s,
                        )?;
                    } else {
                        gpu::rms_norm_f32_inplace(&mut state.work.q, &layer.attn_q_norm, m * n_head, head_dim, eps, s)?;
                        gpu::rms_norm_f32_inplace(&mut state.work.k, &layer.attn_k_norm, m * n_kv, head_dim, eps, s)?;
                        if layer.is_swa {
                            gpu::rope_norm_tree_dev_f32(&mut state.work.q, None, m, n_head, head_dim, head_dim, &state.work.verify_pos, &state.work.verify_depths, self.cfg.rope_freq_base, s)?;
                            gpu::rope_norm_tree_dev_f32(&mut state.work.k, None, m, n_kv, head_dim, head_dim, &state.work.verify_pos, &state.work.verify_depths, self.cfg.rope_freq_base, s)?;
                        }
                        gpu::kv_cache_write_batch_dev_f32(&state.work.k, &state.work.v, k_cache, v_cache, &state.work.verify_pos, m, kv_dim, s)?;
                    }
                    let fused_attn_gate = std::env::var("SWIK_FUSED_ATTN_GATE").map_or(true, |v| v != "0");
                    if use_iu8_verify && fused_attn_gate && head_dim == 128 && (n_head & 1) == 0 {
                        gpu::attention_tree_sig_gate_i8_dev_f32(
                            &state.work.q,
                            k_cache,
                            v_cache,
                            &state.work.attn_gate,
                            &mut state.work.verify_x_i8,
                            &mut state.work.verify_x_scales,
                            Some(&mut state.work.verify_x_sum16),
                            &state.work.verify_pos,
                            &state.work.verify_depths,
                            &state.work.verify_tree_mask,
                            m,
                            n_head,
                            n_kv,
                            head_dim,
                            swa,
                            s,
                        )?;
                    } else {
                        gpu::attention_tree_dev_f32(&state.work.q, k_cache, v_cache, &mut state.work.attn_out, &state.work.verify_pos, &state.work.verify_depths, &state.work.verify_tree_mask, m, n_head, n_kv, head_dim, swa, s)?;
                        if use_iu8_verify {
                            gpu::sigmoid_elem_gate_to_i8_blk256(&state.work.attn_out, &state.work.attn_gate, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales, Some(&mut state.work.verify_x_sum16), m * q_dim, s)?;
                        }
                    }

                    if use_iu8_verify {
                        if layer.attn_output.is_interleaved && n_embd == 6656 {
                            let nsk = if m > 16 {
                                gpu::matmul_quant_wmma32_i8_il_nosum(
                                    &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16,
                                    &layer.attn_output.data, &mut state.work.op_out, &mut state.work.verify_splitk,
                                    layer.attn_output.exec_type, m, n_embd, q_dim, s,
                                )?
                            } else {
                                gpu::matmul_quant_wmma16_i8_il_nosum(
                                    &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16,
                                    &layer.attn_output.data, &mut state.work.op_out, &mut state.work.verify_splitk,
                                    layer.attn_output.exec_type, m, n_embd, q_dim, s,
                                )?
                            };
                            let delta_src = if nsk > 1 { &state.work.verify_splitk } else { &state.work.op_out };
                            gpu::post_norm_add_rms_norm_splitk_eps_to_i8_blk256(
                                &mut state.work.x, delta_src, &layer.attn_post_norm,
                                &layer.ffn_norm, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales,
                                Some(&mut state.work.verify_x_sum16), m, n_embd, nsk, post_eps, eps, s,
                            )?;
                        } else {
                            verify_i8_matmul_m(&layer.attn_output, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, &mut state.work.op_out, Some(&mut state.work.verify_splitk), m, n_embd, q_dim, stream)?;

                            gpu::post_norm_add_rms_norm_eps_to_i8_blk256(
                                &mut state.work.x, &state.work.op_out, &layer.attn_post_norm,
                                &layer.ffn_norm, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales, Some(&mut state.work.verify_x_sum16),
                                m, n_embd, post_eps, eps, s,
                            )?;
                        }

                        if layer.ffn_gate.is_interleaved && layer.ffn_up.is_interleaved {
                            let ops = [
                                gpu::FusedIlOp {
                                    w: layer.ffn_gate.data.as_ptr(),
                                    y: state.work.ffn_gate.as_mut_ptr(),
                                    n: n_ff,
                                    qt: layer.ffn_gate.exec_type,
                                },
                                gpu::FusedIlOp {
                                    w: layer.ffn_up.data.as_ptr(),
                                    y: state.work.ffn_up.as_mut_ptr(),
                                    n: n_ff,
                                    qt: layer.ffn_up.exec_type,
                                },
                            ];
                            if m > 16 {
                                gpu::matmul_quant_wmma32_i8_il_fused(
                                    &state.work.verify_x_i8,
                                    &state.work.verify_x_scales,
                                    &state.work.verify_x_sum16,
                                    &ops,
                                    m,
                                    n_embd,
                                    Some(stream),
                                )?;
                            } else {
                                gpu::matmul_quant_wmma16_i8_il_fused(
                                    &state.work.verify_x_i8,
                                    &state.work.verify_x_scales,
                                    &state.work.verify_x_sum16,
                                    &ops,
                                    m,
                                    n_embd,
                                    Some(stream),
                                )?;
                            }
                        } else {
                            verify_i8_matmul_m(&layer.ffn_gate, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, &mut state.work.ffn_gate, None, m, n_ff, n_embd, stream)?;
                            verify_i8_matmul_m(&layer.ffn_up, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, &mut state.work.ffn_up, None, m, n_ff, n_embd, stream)?;
                        }
                        gpu::swiglu_to_i8_blk256(&state.work.ffn_gate, &state.work.ffn_up, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales, Some(&mut state.work.verify_x_sum16), m * n_ff, s)?;
                        if layer.ffn_down.is_interleaved && n_embd == 6656 {
                            let nsk = if m > 16 {
                                gpu::matmul_quant_wmma32_i8_il_nosum(
                                    &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16,
                                    &layer.ffn_down.data, &mut state.work.op_out, &mut state.work.verify_splitk,
                                    layer.ffn_down.exec_type, m, n_embd, n_ff, s,
                                )?
                            } else {
                                gpu::matmul_quant_wmma16_i8_il_nosum(
                                    &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16,
                                    &layer.ffn_down.data, &mut state.work.op_out, &mut state.work.verify_splitk,
                                    layer.ffn_down.exec_type, m, n_embd, n_ff, s,
                                )?
                            };
                            let delta_src = if nsk > 1 { &state.work.verify_splitk } else { &state.work.op_out };
                            gpu::post_norm_add_rms_norm_splitk_eps_to_i8_blk256(
                                &mut state.work.x, delta_src, &layer.ffn_post_norm,
                                next_norm, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales,
                                Some(&mut state.work.verify_x_sum16), m, n_embd, nsk, post_eps, eps, s,
                            )?;
                        } else {
                            verify_i8_matmul_m(&layer.ffn_down, &state.work.verify_x_i8, &state.work.verify_x_scales, &state.work.verify_x_sum16, &mut state.work.op_out, Some(&mut state.work.verify_splitk), m, n_embd, n_ff, stream)?;

                            gpu::post_norm_add_rms_norm_eps_to_i8_blk256(
                                &mut state.work.x, &state.work.op_out, &layer.ffn_post_norm,
                                next_norm, &mut state.work.verify_x_i8, &mut state.work.verify_x_scales, Some(&mut state.work.verify_x_sum16),
                                m, n_embd, post_eps, eps, s,
                            )?;
                        }
                    } else {
                        gpu::sigmoid_elem_gate_to_f16(&state.work.attn_out, &state.work.attn_gate, &mut state.work.verify_x_f16, m * q_dim, s)?;
                        gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &layer.attn_output.data, &mut state.work.op_out, Some(&mut state.work.verify_splitk), layer.attn_output.exec_type, m, n_embd, q_dim, s)?;

                        gpu::post_norm_add_rms_norm_eps_to_f16(
                            &mut state.work.x, &state.work.op_out, &layer.attn_post_norm,
                            Some(&layer.ffn_norm), Some(&mut state.work.verify_x_f16),
                            m, n_embd, post_eps, eps, s,
                        )?;

                        gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &layer.ffn_gate.data, &mut state.work.ffn_gate, None, layer.ffn_gate.exec_type, m, n_ff, n_embd, s)?;
                        gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &layer.ffn_up.data, &mut state.work.ffn_up, None, layer.ffn_up.exec_type, m, n_ff, n_embd, s)?;
                        gpu::swiglu_to_f16(&state.work.ffn_gate, &state.work.ffn_up, &mut state.work.verify_x_f16, m * n_ff, s)?;
                        gpu::matmul_quant_wmma16_f16(&state.work.verify_x_f16, &layer.ffn_down.data, &mut state.work.op_out, Some(&mut state.work.verify_splitk), layer.ffn_down.exec_type, m, n_embd, n_ff, s)?;

                        gpu::post_norm_add_rms_norm_eps_to_f16(
                            &mut state.work.x, &state.work.op_out, &layer.ffn_post_norm,
                            Some(next_norm), Some(&mut state.work.verify_x_f16),
                            m, n_embd, post_eps, eps, s,
                        )?;
                    }

                    if let Some((ref mut taps_buf, tap_layers)) = taps_out {
                        if let Some(tap_idx) = tap_layers.iter().position(|&tl| tl == il + 1) {
                            gpu::copy_tap_f32(&state.work.x, taps_buf, m, n_embd, tap_idx, tap_layers.len(), s)?;
                        }
                    }
                }

                if use_iu8_verify {
                    verify_i8_matmul_m(
                        &self.output_weight,
                        &state.work.verify_x_i8,
                        &state.work.verify_x_scales,
                        &state.work.verify_x_sum16,
                        &mut state.work.verify_logits,
                        None,
                        m,
                        self.cfg.n_vocab,
                        n_embd,
                        stream,
                    )?;
                } else {
                    verify_f16_matmul(
                        &self.output_weight,
                        &state.work.verify_x_f16,
                        &mut state.work.verify_logits,
                        None,
                        m,
                        self.cfg.n_vocab,
                        n_embd,
                        stream,
                    )?;
                }
                gpu::argmax_batch_fast_f32(
                    &state.work.verify_logits,
                    &mut state.work.verify_splitk,
                    &mut state.work.verify_ids,
                    m,
                    self.cfg.n_vocab,
                    s,
                )?;

                let exec = stream.end_capture_instantiate()?;
                if m == 32 {
                    state.work.verify32_graph = Some(exec);
                    state.work.verify32_graph_key = key;
                } else {
                    state.work.verify_graph = Some(exec);
                    state.work.verify_graph_key = key;
                }
            }

            let mut pad_tokens = [0usize; 32];
            let mut pad_depths = [0i32; 32];
            let mut pad_masks = [1i32; 32];
            for i in 0..m {
                if i < orig_m {
                    pad_tokens[i] = tokens[i];
                    pad_depths[i] = depths[i];
                    pad_masks[i] = tree_masks[i];
                } else {
                    pad_tokens[i] = tokens[0];
                    pad_depths[i] = 0;
                    pad_masks[i] = 1;
                }
            }
            self.lookup_embeddings_host(&pad_tokens[..m], &mut state.work.host_embd_tmp);
            gpu::copy_prefix_h2d(&mut state.work.x, &state.work.host_embd_tmp, s)?;
            let pos_i32 = [pos_start as i32];
            gpu::copy_prefix_h2d(&mut state.work.verify_pos, &pos_i32, s)?;
            gpu::copy_prefix_h2d(&mut state.work.verify_depths, &pad_depths[..m], s)?;
            gpu::copy_prefix_h2d(&mut state.work.verify_tree_mask, &pad_masks[..m], s)?;
            if m == 32 {
                state.work.verify32_graph.as_ref().unwrap().launch(stream)?;
            } else {
                state.work.verify_graph.as_ref().unwrap().launch(stream)?;
            }
            let ids = state.work.verify_ids.to_vec_prefix(orig_m, s)?;
            return Ok(ids.into_iter().map(|v| v as usize).collect());
        }

        let m = orig_m;
        if m > 16 {
            return Err(format!("non-graph verify path expects m <= 16, got {m}"));
        }

        // Upload tree metadata for non-graph m < 16 path too
        gpu::copy_prefix_h2d(&mut state.work.verify_pos, &[pos_start as i32], s)?;
        gpu::copy_prefix_h2d(&mut state.work.verify_depths, depths, s)?;
        gpu::copy_prefix_h2d(&mut state.work.verify_tree_mask, tree_masks, s)?;

        // 1. Host BF16 embedding lookup -> H2D -> embd_norm -> layer 0 attn_norm
        self.lookup_embeddings_host(tokens, &mut state.work.host_embd_tmp);
        gpu::copy_prefix_h2d(&mut state.work.x, &state.work.host_embd_tmp, s)?;
        gpu::rms_norm_no_weight_f32_inplace(&mut state.work.x, m, n_embd, eps, s)?;
        gpu::rms_norm_f32(&state.work.x, &self.layers[0].attn_norm, &mut state.work.norm_buf, m, n_embd, eps, s)?;

        let use_wmma16 = self.output_weight.is_wmma16_layout();
        let use_f32_verify = !use_wmma16 && std::env::var_os("SWIK_VERIFY_F32").is_some();
        if use_wmma16 {
            gpu::f32_to_f16(&state.work.norm_buf, &mut state.work.verify_x_f16, m * n_embd, s)?;
        }

        // 2. 52 layers (FP16 WMMA16 over Tile16 when enabled, else Q8_1 batch fallback)
        for il in 0..self.cfg.n_layer {
            let layer = &self.layers[il];
            let next_norm = if il + 1 < self.cfg.n_layer {
                &self.layers[il + 1].attn_norm
            } else {
                &self.output_norm
            };

            if use_wmma16 {
                verify_f16_matmul(&layer.attn_q, &state.work.verify_x_f16, &mut state.work.q, Some(&mut state.work.verify_splitk), m, q_dim, n_embd, stream)?;
                verify_f16_matmul(&layer.attn_k, &state.work.verify_x_f16, &mut state.work.k, Some(&mut state.work.verify_splitk), m, kv_dim, n_embd, stream)?;
                verify_f16_matmul(&layer.attn_v, &state.work.verify_x_f16, &mut state.work.v, Some(&mut state.work.verify_splitk), m, kv_dim, n_embd, stream)?;
                verify_f16_matmul(&layer.attn_gate, &state.work.verify_x_f16, &mut state.work.attn_gate, Some(&mut state.work.verify_splitk), m, q_dim, n_embd, stream)?;

                gpu::rms_norm_f32_inplace(&mut state.work.q, &layer.attn_q_norm, m * n_head, head_dim, eps, s)?;
                gpu::rms_norm_f32_inplace(&mut state.work.k, &layer.attn_k_norm, m * n_kv, head_dim, eps, s)?;
                if layer.is_swa {
                    gpu::rope_norm_tree_dev_f32(&mut state.work.q, None, m, n_head, head_dim, head_dim, &state.work.verify_pos, &state.work.verify_depths, self.cfg.rope_freq_base, s)?;
                    gpu::rope_norm_tree_dev_f32(&mut state.work.k, None, m, n_kv, head_dim, head_dim, &state.work.verify_pos, &state.work.verify_depths, self.cfg.rope_freq_base, s)?;
                }

                let _kv = state.session.bind_kv(il);
                let (k_cache, v_cache) = (&mut state.session.k_caches[il], &mut state.session.v_caches[il]);
                let swa = if layer.is_swa { Some(self.cfg.swa_window) } else { None };
                gpu::kv_cache_write_batch_f32(&state.work.k, &state.work.v, k_cache, v_cache, pos_start, m, kv_dim, s)?;
                gpu::attention_tree_dev_f32(&state.work.q, k_cache, v_cache, &mut state.work.attn_out, &state.work.verify_pos, &state.work.verify_depths, &state.work.verify_tree_mask, m, n_head, n_kv, head_dim, swa, s)?;

                gpu::sigmoid_elem_gate_to_f16(&state.work.attn_out, &state.work.attn_gate, &mut state.work.verify_x_f16, m * q_dim, s)?;
                verify_f16_matmul(&layer.attn_output, &state.work.verify_x_f16, &mut state.work.op_out, Some(&mut state.work.verify_splitk), m, n_embd, q_dim, stream)?;

                gpu::post_norm_add_rms_norm_eps_to_f16(
                    &mut state.work.x, &state.work.op_out, &layer.attn_post_norm,
                    Some(&layer.ffn_norm), Some(&mut state.work.verify_x_f16),
                    m, n_embd, post_eps, eps, s,
                )?;

                verify_f16_matmul(&layer.ffn_gate, &state.work.verify_x_f16, &mut state.work.ffn_gate, None, m, n_ff, n_embd, stream)?;
                verify_f16_matmul(&layer.ffn_up, &state.work.verify_x_f16, &mut state.work.ffn_up, None, m, n_ff, n_embd, stream)?;
                gpu::swiglu_to_f16(&state.work.ffn_gate, &state.work.ffn_up, &mut state.work.verify_x_f16, m * n_ff, s)?;
                verify_f16_matmul(&layer.ffn_down, &state.work.verify_x_f16, &mut state.work.op_out, Some(&mut state.work.verify_splitk), m, n_embd, n_ff, stream)?;

                gpu::post_norm_add_rms_norm_eps_to_f16(
                    &mut state.work.x, &state.work.op_out, &layer.ffn_post_norm,
                    Some(next_norm), Some(&mut state.work.verify_x_f16),
                    m, n_embd, post_eps, eps, s,
                )?;
            } else if use_f32_verify {
                gpu::matmul_quant_f32(&state.work.norm_buf, &layer.attn_q.data, &mut state.work.q, layer.attn_q.exec_type, m, q_dim, n_embd, s)?;
                gpu::matmul_quant_f32(&state.work.norm_buf, &layer.attn_k.data, &mut state.work.k, layer.attn_k.exec_type, m, kv_dim, n_embd, s)?;
                gpu::matmul_quant_f32(&state.work.norm_buf, &layer.attn_v.data, &mut state.work.v, layer.attn_v.exec_type, m, kv_dim, n_embd, s)?;
                gpu::matmul_quant_f32(&state.work.norm_buf, &layer.attn_gate.data, &mut state.work.attn_gate, layer.attn_gate.exec_type, m, q_dim, n_embd, s)?;

                gpu::rms_norm_f32_inplace(&mut state.work.q, &layer.attn_q_norm, m * n_head, head_dim, eps, s)?;
                gpu::rms_norm_f32_inplace(&mut state.work.k, &layer.attn_k_norm, m * n_kv, head_dim, eps, s)?;
                if layer.is_swa {
                    gpu::rope_norm_tree_dev_f32(&mut state.work.q, None, m, n_head, head_dim, head_dim, &state.work.verify_pos, &state.work.verify_depths, self.cfg.rope_freq_base, s)?;
                    gpu::rope_norm_tree_dev_f32(&mut state.work.k, None, m, n_kv, head_dim, head_dim, &state.work.verify_pos, &state.work.verify_depths, self.cfg.rope_freq_base, s)?;
                }

                let _kv = state.session.bind_kv(il);
                let (k_cache, v_cache) = (&mut state.session.k_caches[il], &mut state.session.v_caches[il]);
                let swa = if layer.is_swa { Some(self.cfg.swa_window) } else { None };
                gpu::kv_cache_write_batch_f32(&state.work.k, &state.work.v, k_cache, v_cache, pos_start, m, kv_dim, s)?;
                gpu::attention_tree_dev_f32(&state.work.q, k_cache, v_cache, &mut state.work.attn_out, &state.work.verify_pos, &state.work.verify_depths, &state.work.verify_tree_mask, m, n_head, n_kv, head_dim, swa, s)?;

                gpu::sigmoid_elem_gate_f32(&mut state.work.attn_out, &state.work.attn_gate, m * q_dim, s)?;
                gpu::matmul_quant_f32(&state.work.attn_out, &layer.attn_output.data, &mut state.work.op_out, layer.attn_output.exec_type, m, n_embd, q_dim, s)?;

                gpu::post_norm_add_rms_norm_eps_f32(
                    &mut state.work.x, &state.work.op_out, &layer.attn_post_norm,
                    Some(&layer.ffn_norm), Some(&mut state.work.norm_buf),
                    m, n_embd, post_eps, eps, s,
                )?;

                gpu::matmul_quant_f32(&state.work.norm_buf, &layer.ffn_gate.data, &mut state.work.ffn_gate, layer.ffn_gate.exec_type, m, n_ff, n_embd, s)?;
                gpu::matmul_quant_f32(&state.work.norm_buf, &layer.ffn_up.data, &mut state.work.ffn_up, layer.ffn_up.exec_type, m, n_ff, n_embd, s)?;
                gpu::swiglu_n_f32(&state.work.ffn_gate, &state.work.ffn_up, &mut state.work.ffn_hidden, m * n_ff, s)?;
                gpu::matmul_quant_f32(&state.work.ffn_hidden, &layer.ffn_down.data, &mut state.work.op_out, layer.ffn_down.exec_type, m, n_embd, n_ff, s)?;

                gpu::post_norm_add_rms_norm_eps_f32(
                    &mut state.work.x, &state.work.op_out, &layer.ffn_post_norm,
                    Some(next_norm), Some(&mut state.work.norm_buf),
                    m, n_embd, post_eps, eps, s,
                )?;
            } else {
                gpu::quantize_q8_1_f32(&state.work.norm_buf, &mut state.work.verify_q8_1_buf, m * n_embd, s)?;
                gpu::matmul_quant_q8_1_batch_f32(&state.work.verify_q8_1_buf, &layer.attn_q.data, &mut state.work.q, layer.attn_q.exec_type, m, q_dim, n_embd, s)?;
                gpu::matmul_quant_q8_1_batch_f32(&state.work.verify_q8_1_buf, &layer.attn_k.data, &mut state.work.k, layer.attn_k.exec_type, m, kv_dim, n_embd, s)?;
                gpu::matmul_quant_q8_1_batch_f32(&state.work.verify_q8_1_buf, &layer.attn_v.data, &mut state.work.v, layer.attn_v.exec_type, m, kv_dim, n_embd, s)?;
                gpu::matmul_quant_q8_1_batch_f32(&state.work.verify_q8_1_buf, &layer.attn_gate.data, &mut state.work.attn_gate, layer.attn_gate.exec_type, m, q_dim, n_embd, s)?;

                gpu::rms_norm_f32_inplace(&mut state.work.q, &layer.attn_q_norm, m * n_head, head_dim, eps, s)?;
                gpu::rms_norm_f32_inplace(&mut state.work.k, &layer.attn_k_norm, m * n_kv, head_dim, eps, s)?;
                if layer.is_swa {
                    gpu::rope_norm_tree_dev_f32(&mut state.work.q, None, m, n_head, head_dim, head_dim, &state.work.verify_pos, &state.work.verify_depths, self.cfg.rope_freq_base, s)?;
                    gpu::rope_norm_tree_dev_f32(&mut state.work.k, None, m, n_kv, head_dim, head_dim, &state.work.verify_pos, &state.work.verify_depths, self.cfg.rope_freq_base, s)?;
                }

                let _kv = state.session.bind_kv(il);
                let (k_cache, v_cache) = (&mut state.session.k_caches[il], &mut state.session.v_caches[il]);
                let swa = if layer.is_swa { Some(self.cfg.swa_window) } else { None };
                gpu::kv_cache_write_batch_f32(&state.work.k, &state.work.v, k_cache, v_cache, pos_start, m, kv_dim, s)?;
                gpu::attention_tree_dev_f32(&state.work.q, k_cache, v_cache, &mut state.work.attn_out, &state.work.verify_pos, &state.work.verify_depths, &state.work.verify_tree_mask, m, n_head, n_kv, head_dim, swa, s)?;

                gpu::sigmoid_elem_gate_f32(&mut state.work.attn_out, &state.work.attn_gate, m * q_dim, s)?;
                gpu::quantize_q8_1_f32(&state.work.attn_out, &mut state.work.verify_q8_1_buf, m * q_dim, s)?;
                gpu::matmul_quant_q8_1_batch_f32(&state.work.verify_q8_1_buf, &layer.attn_output.data, &mut state.work.op_out, layer.attn_output.exec_type, m, n_embd, q_dim, s)?;

                gpu::post_norm_add_rms_norm_eps_f32(
                    &mut state.work.x, &state.work.op_out, &layer.attn_post_norm,
                    Some(&layer.ffn_norm), Some(&mut state.work.norm_buf),
                    m, n_embd, post_eps, eps, s,
                )?;

                gpu::quantize_q8_1_f32(&state.work.norm_buf, &mut state.work.verify_q8_1_buf, m * n_embd, s)?;
                gpu::matmul_quant_q8_1_batch_f32(&state.work.verify_q8_1_buf, &layer.ffn_gate.data, &mut state.work.ffn_gate, layer.ffn_gate.exec_type, m, n_ff, n_embd, s)?;
                gpu::matmul_quant_q8_1_batch_f32(&state.work.verify_q8_1_buf, &layer.ffn_up.data, &mut state.work.ffn_up, layer.ffn_up.exec_type, m, n_ff, n_embd, s)?;
                gpu::swiglu_n_f32(&state.work.ffn_gate, &state.work.ffn_up, &mut state.work.ffn_hidden, m * n_ff, s)?;
                gpu::quantize_q8_1_f32(&state.work.ffn_hidden, &mut state.work.verify_q8_1_ffn_buf, m * n_ff, s)?;
                gpu::matmul_quant_q8_1_batch_f32(&state.work.verify_q8_1_ffn_buf, &layer.ffn_down.data, &mut state.work.op_out, layer.ffn_down.exec_type, m, n_embd, n_ff, s)?;

                gpu::post_norm_add_rms_norm_eps_f32(
                    &mut state.work.x, &state.work.op_out, &layer.ffn_post_norm,
                    Some(next_norm), Some(&mut state.work.norm_buf),
                    m, n_embd, post_eps, eps, s,
                )?;
            }

            if let Some((ref mut taps_buf, tap_layers)) = taps_out {
                if let Some(tap_idx) = tap_layers.iter().position(|&tl| tl == il + 1) {
                    gpu::copy_tap_f32(&state.work.x, taps_buf, m, n_embd, tap_idx, tap_layers.len(), s)?;
                }
            }
        }

        // 3. Final LM head for all `m` tokens -> batch argmax (softcap is monotonic)
        if use_wmma16 {
            verify_f16_matmul(
                &self.output_weight,
                &state.work.verify_x_f16,
                &mut state.work.verify_logits,
                None,
                m,
                self.cfg.n_vocab,
                n_embd,
                stream,
            )?;
        } else if use_f32_verify {
            gpu::matmul_quant_f32(
                &state.work.norm_buf,
                &self.output_weight.data,
                &mut state.work.verify_logits,
                self.output_weight.exec_type,
                m,
                self.cfg.n_vocab,
                n_embd,
                s,
            )?;
        } else {
            gpu::quantize_q8_1_f32(&state.work.norm_buf, &mut state.work.verify_q8_1_buf, m * n_embd, s)?;
            gpu::matmul_quant_q8_1_batch_f32(
                &state.work.verify_q8_1_buf,
                &self.output_weight.data,
                &mut state.work.verify_logits,
                self.output_weight.exec_type,
                m,
                self.cfg.n_vocab,
                n_embd,
                s,
            )?;
        }
        gpu::argmax_batch_f32(&state.work.verify_logits, &mut state.work.verify_ids, m, self.cfg.n_vocab, s)?;
        let ids = state.work.verify_ids.to_vec(s)?;
        Ok(ids[..m].iter().map(|&v| v as usize).collect())
    }
}

/// A borrowed view of one session and the workspace it runs in.  The GPU
/// methods take this view so a single workspace can serve several sessions.
pub struct GlimmerGpuRun<'a> {
    pub session: &'a mut GlimmerGpuSession,
    pub work: &'a mut GlimmerGpuWorkspace,
}

/// Element format of a KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    F32,
    Q8,
    Q4,
}

impl KvFormat {
    /// Code shared with `hip/kv_store.h`.
    fn code(self) -> i32 {
        match self {
            KvFormat::F32 => 0,
            KvFormat::Q8 => 1,
            KvFormat::Q4 => 2,
        }
    }

    /// Bytes for `elems` elements, without the scales.
    fn data_bytes(self, elems: usize) -> usize {
        match self {
            KvFormat::F32 => elems * 4,
            KvFormat::Q8 => elems,
            KvFormat::Q4 => elems / 2,
        }
    }

    /// Bytes for `elems` elements: data plus one FP16 scale per 32 of them.
    pub fn bytes(self, elems: usize) -> usize {
        let scales = if self == KvFormat::F32 { 0 } else { elems / 32 * 2 };
        self.data_bytes(elems) + scales
    }
}

struct LayerKv {
    fmt: KvFormat,
    /// Ring positions, 0 when every position has its own slot.
    cap: usize,
    k_scale: Option<DeviceBuf<u16>>,
    v_scale: Option<DeviceBuf<u16>>,
}

pub struct GlimmerGpuSession {
    pub k_caches: Vec<DeviceBuf<f32>>,
    pub v_caches: Vec<DeviceBuf<f32>>,
    pub pos: usize,
    /// Unique per process; HIP graphs capture the KV cache pointers, so graph
    /// keys include this id when a workspace is shared by multiple sessions.
    pub id: usize,
    /// Positions the session can hold.
    pub max_seq: usize,
    kv: Vec<LayerKv>,
}

/// Ring positions kept beyond the sliding window and one batch, so a short
/// rewind finds the older window entries still in place.
const RING_SLACK: usize = 64;

impl GlimmerGpuSession {
    /// Full-length F32 KV for every layer.
    pub fn new(cfg: &GlimmerConfig, max_seq_len: usize) -> Result<Self, String> {
        Self::build(cfg, max_seq_len, None)
    }

    /// Sliding-window layers keep only a ring over the window, and global layers
    /// store their KV in `global` format.  `max_batch` bounds one forward.
    pub fn new_compact(
        cfg: &GlimmerConfig,
        max_seq_len: usize,
        global: KvFormat,
        max_batch: usize,
    ) -> Result<Self, String> {
        if cfg.head_dim != 128 || !gpu::wmma_gfx12_supported() {
            return Err("compact KV needs head_dim 128 on gfx1200/gfx1201".into());
        }
        Self::build(cfg, max_seq_len, Some((global, Self::ring_positions(cfg, max_batch))))
    }

    /// Ring length of a compact session's sliding-window layers.
    pub fn ring_positions(cfg: &GlimmerConfig, max_batch: usize) -> usize {
        cfg.swa_window + max_batch.max(32) + RING_SLACK
    }

    fn build(
        cfg: &GlimmerConfig,
        max_seq_len: usize,
        compact: Option<(KvFormat, usize)>,
    ) -> Result<Self, String> {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let mut k_caches = Vec::with_capacity(cfg.n_layer);
        let mut v_caches = Vec::with_capacity(cfg.n_layer);
        let mut kv = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let (fmt, cap, slots) = match compact {
                Some((_, ring)) if cfg.sw_pattern[il] && ring < max_seq_len => {
                    (KvFormat::F32, ring, ring)
                }
                Some((global, _)) if !cfg.sw_pattern[il] => (global, 0, max_seq_len),
                _ => (KvFormat::F32, 0, max_seq_len),
            };
            let len = fmt.data_bytes(slots * kv_dim).div_ceil(4);
            k_caches.push(DeviceBuf::alloc(len)?);
            v_caches.push(DeviceBuf::alloc(len)?);
            let scale = || -> Result<Option<DeviceBuf<u16>>, String> {
                if fmt == KvFormat::F32 {
                    Ok(None)
                } else {
                    Ok(Some(DeviceBuf::alloc(slots * kv_dim / 32)?))
                }
            };
            kv.push(LayerKv { fmt, cap, k_scale: scale()?, v_scale: scale()? });
        }
        Ok(Self {
            k_caches,
            v_caches,
            pos: 0,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            max_seq: max_seq_len,
            kv,
        })
    }

    /// Any layer stored as a ring or quantized.
    pub fn is_compact(&self) -> bool {
        self.kv.iter().any(|l| l.cap > 0 || l.fmt != KvFormat::F32)
    }

    /// Bind layer `il`'s layout for the KV kernels launched next.
    pub fn bind_kv(&self, il: usize) -> gpu::KvLayoutGuard {
        let l = &self.kv[il];
        let ptr = |b: &Option<DeviceBuf<u16>>| {
            b.as_ref().map_or(std::ptr::null_mut(), |b| b.as_ptr() as *mut u16)
        };
        gpu::KvLayoutGuard::bind(ptr(&l.k_scale), ptr(&l.v_scale), l.fmt.code(), l.cap as i32)
    }

    /// Positions a caller may rewind below the newest written one without the
    /// ring layers losing window entries.  `None` when no layer is a ring.
    pub fn rewind_limit(&self, cfg: &GlimmerConfig) -> Option<usize> {
        let cap = self.kv.iter().filter(|l| l.cap > 0).map(|l| l.cap).min()?;
        Some(cap + 1 - cfg.swa_window)
    }

    /// Copy the ring layers to host memory.
    pub fn save_rings(&self, stream: &GpuStream) -> Result<Vec<Vec<f32>>, String> {
        let mut out = Vec::new();
        for (il, l) in self.kv.iter().enumerate() {
            if l.cap > 0 {
                out.push(self.k_caches[il].to_vec(Some(stream))?);
                out.push(self.v_caches[il].to_vec(Some(stream))?);
            }
        }
        Ok(out)
    }

    /// Restore what [`Self::save_rings`] returned for this session.
    pub fn load_rings(&mut self, saved: &[Vec<f32>], stream: &GpuStream) -> Result<(), String> {
        let mut it = saved.iter();
        for (il, l) in self.kv.iter().enumerate() {
            if l.cap > 0 {
                for buf in [&mut self.k_caches[il], &mut self.v_caches[il]] {
                    let src = it.next().ok_or("ring snapshot is short")?;
                    gpu::copy_prefix_h2d(buf, src, Some(stream))?;
                }
            }
        }
        stream.sync()
    }
}

pub struct GlimmerGpuWorkspace {
    pub max_batch: usize,
    pub host_embd_tmp: Vec<f32>,
    pub x: DeviceBuf<f32>,
    pub norm_buf: DeviceBuf<f32>,
    pub op_out: DeviceBuf<f32>,
    pub last_x_buf: DeviceBuf<f32>,
    pub last_norm_buf: DeviceBuf<f32>,
    pub q: DeviceBuf<f32>,
    pub k: DeviceBuf<f32>,
    pub v: DeviceBuf<f32>,
    pub attn_gate: DeviceBuf<f32>,
    pub attn_out: DeviceBuf<f32>,
    pub ffn_gate: DeviceBuf<f32>,
    pub ffn_up: DeviceBuf<f32>,
    pub ffn_hidden: DeviceBuf<f32>,
    pub q8_1_buf: DeviceBuf<u8>,
    pub q8_1_ffn_buf: DeviceBuf<u8>,
    pub verify_q8_1_buf: DeviceBuf<u8>,
    pub verify_q8_1_ffn_buf: DeviceBuf<u8>,
    pub verify_x_f16: DeviceBuf<u16>,
    pub verify_x_i8: DeviceBuf<i8>,
    pub verify_x_scales: DeviceBuf<f32>,
    pub verify_x_sum16: DeviceBuf<f32>,
    pub verify_splitk: DeviceBuf<f32>,
    pub verify_logits: DeviceBuf<f32>,
    pub verify_ids: DeviceBuf<i32>,
    pub w_f16_scratch: DeviceBuf<u16>,
    pub x_f16_scratch: DeviceBuf<u16>,
    pub x_i8_scratch: DeviceBuf<i8>,
    pub x_scales_scratch: DeviceBuf<f32>,
    pub w_scales_scratch: DeviceBuf<f32>,
    pub logits: DeviceBuf<f32>,
    pub next_token_idx: DeviceBuf<i32>,
    pub decode_pos: DeviceBuf<i32>,
    pub decode_graph: Option<GpuGraphExec>,
    pub decode_graph_key: (usize, usize),
    pub verify_pos: DeviceBuf<i32>,
    pub verify_depths: DeviceBuf<i32>,
    pub verify_tree_mask: DeviceBuf<i32>,
    pub verify_graph: Option<GpuGraphExec>,
    pub verify_graph_key: (usize, usize, usize),
    pub verify32_graph: Option<GpuGraphExec>,
    pub verify32_graph_key: (usize, usize, usize),
}

/// Convenience wrapper that owns one session and one workspace.  Existing
/// call sites that need exactly one of each can keep using it; a model adapter
/// owns only the workspace and creates sessions separately.
pub struct GlimmerGpuState {
    pub session: GlimmerGpuSession,
    pub work: GlimmerGpuWorkspace,
}

impl GlimmerGpuState {
    pub fn new(cfg: &GlimmerConfig, max_seq_len: usize, max_batch: usize) -> Result<Self, String> {
        Ok(Self {
            session: GlimmerGpuSession::new(cfg, max_seq_len)?,
            work: GlimmerGpuWorkspace::new(cfg, max_batch)?,
        })
    }

    pub fn run(&mut self) -> GlimmerGpuRun<'_> {
        GlimmerGpuRun { session: &mut self.session, work: &mut self.work }
    }
}

impl GlimmerGpuWorkspace {
    pub fn new(cfg: &GlimmerConfig, max_batch: usize) -> Result<Self, String> {
        let mb = max_batch.max(1);
        let mb_v = mb.max(32);
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let work = GlimmerGpuWorkspace {
            max_batch: mb,
            host_embd_tmp: Vec::with_capacity(mb_v * cfg.n_embd),
            x: DeviceBuf::alloc(mb_v * cfg.n_embd)?,
            norm_buf: DeviceBuf::alloc(mb_v * cfg.n_embd)?,
            op_out: DeviceBuf::alloc(mb_v * cfg.n_embd)?,
            last_x_buf: DeviceBuf::alloc(cfg.n_embd)?,
            last_norm_buf: DeviceBuf::alloc(cfg.n_embd)?,
            q: DeviceBuf::alloc(mb_v * q_dim)?,
            k: DeviceBuf::alloc(mb_v * kv_dim)?,
            v: DeviceBuf::alloc(mb_v * kv_dim)?,
            attn_gate: DeviceBuf::alloc(mb_v * q_dim)?,
            attn_out: DeviceBuf::alloc(mb_v * q_dim)?,
            ffn_gate: DeviceBuf::alloc(mb_v * cfg.n_ff)?,
            ffn_up: DeviceBuf::alloc(mb_v * cfg.n_ff)?,
            ffn_hidden: DeviceBuf::alloc(mb_v * cfg.n_ff)?,
            q8_1_buf: DeviceBuf::alloc((cfg.n_ff.max(cfg.n_embd).max(q_dim) / 32) * 40)?,
            q8_1_ffn_buf: DeviceBuf::alloc((cfg.n_ff / 32) * 40)?,
            verify_q8_1_buf: DeviceBuf::alloc((16 * cfg.n_embd / 32) * 40)?,
            verify_q8_1_ffn_buf: DeviceBuf::alloc((16 * cfg.n_ff / 32) * 40)?,
            verify_x_f16: DeviceBuf::alloc(32 * cfg.n_ff.max(cfg.n_embd))?,
            verify_x_i8: DeviceBuf::alloc(32 * cfg.n_ff.max(cfg.n_embd))?,
            verify_x_scales: DeviceBuf::alloc(32 * (cfg.n_ff.max(cfg.n_embd) / 256).max(1))?,
            verify_x_sum16: DeviceBuf::alloc(32 * (cfg.n_ff.max(cfg.n_embd) / 16).max(1))?,
            verify_splitk: DeviceBuf::alloc(8 * 32 * 8192)?,
            verify_logits: DeviceBuf::alloc(32 * cfg.n_vocab)?,
            verify_ids: DeviceBuf::alloc(32)?,
            w_f16_scratch: DeviceBuf::alloc(if mb >= 2 { cfg.n_ff * cfg.n_embd } else { 1 })?,
            x_f16_scratch: DeviceBuf::alloc(if mb >= 2 { mb * cfg.n_ff } else { 1 })?,
            x_i8_scratch: DeviceBuf::alloc(if mb >= 2 { mb * cfg.n_ff } else { 1 })?,
            x_scales_scratch: DeviceBuf::alloc(if mb >= 2 { mb * (cfg.n_ff / 256).max(1) } else { 1 })?,
            w_scales_scratch: DeviceBuf::alloc(if mb >= 2 { cfg.n_ff * (cfg.n_embd / 256).max(1) } else { 1 })?,
            logits: DeviceBuf::alloc(cfg.n_vocab)?,
            next_token_idx: DeviceBuf::alloc(1)?,
            decode_pos: DeviceBuf::alloc(1)?,
            decode_graph: None,
            decode_graph_key: (0, 0),
            verify_pos: DeviceBuf::alloc(1)?,
            verify_depths: DeviceBuf::alloc(32)?,
            verify_tree_mask: DeviceBuf::alloc(32)?,
            verify_graph: None,
            verify_graph_key: (0, 0, 0),
            verify32_graph: None,
            verify32_graph_key: (0, 0, 0),
        };
        Ok(work)
    }
}

#[cfg(test)]
mod q8_tests {
    use super::bf16_to_q8_0;

    #[test]
    fn bf16_block_round_trips() {
        let values: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.25).collect();
        let raw: Vec<u8> = values.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let q = bf16_to_q8_0(&raw);
        assert_eq!(q.len(), 34);
        let d = half::f16::from_le_bytes([q[0], q[1]]).to_f32();
        for (v, c) in values.iter().zip(&q[2..]) {
            assert!((v - (*c as i8) as f32 * d).abs() <= d);
        }
    }

    #[test]
    fn zero_block_stays_zero() {
        assert!(bf16_to_q8_0(&[0u8; 64]).iter().all(|&b| b == 0));
    }
}
