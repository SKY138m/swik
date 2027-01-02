//! Glimmer 1.5 30B (`muse-glimmer`) GPU inference engine for RDNA4.
//!
//! Phase 1 goal: exact numerical correctness against `llama.cpp` across all 13
//! mixed GGML quantization types (GSQ-RCO), weightless `embd_norm`, host-RAM
//! `BF16` token embeddings, SWA Interleaved RoPE + Global NoPE, elementwise
//! `attn_gate`, `post_norm_eps = 1e-8`, and `logit_scale + softcap(20.0)`.

use crate::gguf::{GgmlType, GgufFile};
use crate::gpu::{self, DeviceBuf, GpuGraphExec, GpuStream};
use std::sync::OnceLock;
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
    /// A BF16 matrix that is not a tensor of its own file entry, as interleaved Q8_0.
    pub(crate) fn from_bf16(raw: &[u8], rows: usize, cols: usize, stream: &GpuStream) -> Result<Self, String> {
        let src = gpu::upload_bytes_pinned(&bf16_to_q8_0(raw), Some(stream))?;
        let mut data = DeviceBuf::<u8>::alloc(src.len())?;
        let dtype = GgmlType::Q8_0;
        gpu::repack_il(&src, &mut data, dtype.to_u32(), rows, cols, Some(stream))?;
        stream.sync()?;
        Ok(Self { data, dtype, exec_type: dtype.to_u32(), rows, cols, is_tile16: false, is_interleaved: true })
    }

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
            match stream {
                Some(s) => gpu::matmul_prompt_f32(x, w_f16_scratch, y, m, self.rows, self.cols, s),
                None => gpu::matmul_wmma(x, w_f16_scratch, y, m, self.rows, self.cols, stream),
            }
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

    /// Laid out for the 16-token kernels instead of single-token decode.
    pub(crate) fn for_draft(&self) -> bool {
        self.is_tile16 || self.is_interleaved
    }

    pub(crate) fn part<'a>(&'a self, y: &'a mut DeviceBuf<f32>) -> gpu::GemvPart<'a> {
        gpu::GemvPart { w: &self.data, ggml_type: self.exec_type, n: self.rows, y }
    }

    /// `matmul_q8_1` with the kernel of the decode graph; same bits.
    fn decode_gemv(
        &self,
        x_q8_1: &DeviceBuf<u8>,
        y: &mut DeviceBuf<f32>,
        warmer: &mut gpu::GlimmerWarmer,
        stream: Option<&GpuStream>,
    ) -> Result<(), String> {
        gpu::glimmer_gemv_q8_1_f32(x_q8_1, &mut [self.part(y)], false, self.cols, warmer, stream)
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

/// Runs one step of [`GlimmerGpuModel::verify_steps`].
type RunStep<'a, 's> =
    dyn FnMut(&'static str, &[&'s GpuQuantMatrix], &mut dyn FnMut() -> Result<(), String>) -> Result<(), String> + 'a;

/// FP16 verify matmul that dispatches interleaved matrices to the IL kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_f16_matmul(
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
    /// The high bits of `output_weight`, for drafts.  They cost 0.35 GiB.
    output_high: OnceLock<DeviceBuf<u8>>,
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
        let mut n_il = 0usize;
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
            output_high: OnceLock::new(),
            layers,
            has_interleaved: n_il > 0,
        })
    }

    /// Get ready to find the best tokens of draft trees without reading all of the
    /// output matrix.  Only IQ4_XS has the bits for it; other types are read whole.
    pub fn prepare_short_head(&self, stream: &GpuStream) -> Result<(), String> {
        let o = &self.output_weight;
        if o.is_interleaved && o.exec_type == GgmlType::IQ4XS.to_u32() && self.output_high.get().is_none() {
            let high = gpu::glimmer_high_bits(&o.data, o.rows, o.cols, Some(stream))?;
            stream.sync()?;
            let _ = self.output_high.set(high);
        }
        Ok(())
    }

    /// The buffers of [`Self::record_short_head`], `None` without
    /// [`Self::prepare_short_head`].  Not while a graph is recorded.
    pub(crate) fn new_short_head(&self) -> Result<Option<gpu::GlimmerShortHead>, String> {
        self.output_high.get().map(|_| gpu::GlimmerShortHead::new(self.output_weight.rows)).transpose()
    }

    /// Record the best rows of the output matrix for the first `rows` vectors of
    /// `x`.  `None` without the buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_short_head<'b>(
        &self,
        x: &DeviceBuf<u8>,
        rows: usize,
        head: &'b mut Option<gpu::GlimmerShortHead>,
        io: &gpu::GlimmerStepIo,
        at: usize,
        warmer: &mut gpu::GlimmerWarmer,
        stream: &GpuStream,
    ) -> Result<Option<&'b DeviceBuf<f32>>, String> {
        let (Some(high), Some(head)) = (self.output_high.get(), head.as_mut()) else { return Ok(None) };
        let o = &self.output_weight;
        head.record(x, &o.data, high, [o.rows, o.cols], rows, io, at, warmer, Some(stream)).map(Some)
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
        match &state.session.kv_table {
            KvTable::Full(t) => gpu::compact_kv_rows_f32(t, pos_start, src_idx, kv_dim, Some(stream)),
            KvTable::Compact(t) => t.compact(pos_start, src_idx, kv_dim, Some(stream)),
        }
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

    /// Record the graph of a decode step for this session, unless it is there.
    pub fn prepare_decode(&self, state: &mut GlimmerGpuRun<'_>, stream: &GpuStream) -> Result<(), String> {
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
            state.work.decode_graph = None;
            let mut warmer = match state.work.decode_warmer.take() {
                Some(w) => w,
                None => gpu::GlimmerWarmer::new(4 * n_layer + 1, 8)?,
            };
            warmer.clear(stream)?;
            let io = match state.work.decode_io.take() {
                Some(io) => io,
                None => gpu::GlimmerStepIo::new(n_embd, 0)?,
            };
            stream.begin_capture()?;

            io.record_input(&mut state.work.decode_pos, None, &mut state.work.x, s)?;
            // embd_norm + layer 0 pre-attention norm + Q8_1
            gpu::rms_norm_no_weight_f32_inplace(&mut state.work.x, 1, n_embd, eps, s)?;
            gpu::rms_norm_f32(&state.work.x, &self.layers[0].attn_norm, &mut state.work.norm_buf, 1, n_embd, eps, s)?;
            gpu::quantize_q8_1_f32(&state.work.norm_buf, &mut state.work.q8_1_buf, n_embd, s)?;

            for il in 0..n_layer {
                let layer = &self.layers[il];

                gpu::glimmer_gemv_q8_1_f32(
                    &state.work.q8_1_buf,
                    &mut [
                        layer.attn_q.part(&mut state.work.q),
                        layer.attn_k.part(&mut state.work.k),
                        layer.attn_v.part(&mut state.work.v),
                        layer.attn_gate.part(&mut state.work.attn_gate),
                    ],
                    true,
                    n_embd,
                    &mut warmer,
                    s,
                )?;

                let _kv = state.session.layout(il).bind();
                let (k_cache, v_cache) = (&mut state.session.k_caches[il], &mut state.session.v_caches[il]);
                let swa = if layer.is_swa { Some(self.cfg.swa_window) } else { None };
                gpu::glimmer_attention_decode_q8_1_f32(
                    &state.work.q,
                    &state.work.k,
                    &state.work.v,
                    &layer.attn_q_norm,
                    &layer.attn_k_norm,
                    k_cache,
                    v_cache,
                    &state.work.attn_gate,
                    &mut state.work.q8_1_buf,
                    &state.work.decode_pos,
                    n_head,
                    n_kv,
                    head_dim,
                    swa,
                    self.cfg.rope_freq_base,
                    eps,
                    s,
                )?;
                layer.attn_output.decode_gemv(&state.work.q8_1_buf, &mut state.work.op_out, &mut warmer, s)?;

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

                gpu::glimmer_gemv_q8_1_f32(
                    &state.work.q8_1_buf,
                    &mut [layer.ffn_gate.part(&mut state.work.ffn_gate), layer.ffn_up.part(&mut state.work.ffn_up)],
                    false,
                    n_embd,
                    &mut warmer,
                    s,
                )?;
                gpu::swiglu_q8_1_f32(&state.work.ffn_gate, &state.work.ffn_up, &mut state.work.q8_1_ffn_buf, n_ff, s)?;
                layer.ffn_down.decode_gemv(&state.work.q8_1_ffn_buf, &mut state.work.op_out, &mut warmer, s)?;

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

            self.output_weight.decode_gemv(&state.work.q8_1_buf, &mut state.work.logits, &mut warmer, s)?;
            // softcap * tanh(x * scale / softcap) is strictly monotonic, so argmax(logits) is identical!
            io.record_argmax(&state.work.logits, 1, self.cfg.n_vocab, s)?;

            let exec = stream.end_capture_instantiate()?;
            state.work.decode_graph = Some(exec);
            state.work.decode_warmer = Some(warmer);
            state.work.decode_io = Some(io);
            state.work.decode_graph_key = key;
        }
        Ok(())
    }

    /// Single-token decode accelerated via HIP Graph capture/replay + fused post_norm+add+rms_norm.
    fn forward_decode_graph(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut GlimmerGpuRun<'_>,
        stream: &GpuStream,
    ) -> Result<usize, String> {
        self.prepare_decode(state, stream)?;
        self.lookup_embeddings_host(&[token_id], &mut state.work.host_embd_tmp);
        let work = &mut state.work;
        let (Some(graph), Some(warmer), Some(io)) =
            (work.decode_graph.as_ref(), work.decode_warmer.as_mut(), work.decode_io.as_mut())
        else {
            return Err("decode graph was not captured".into());
        };
        io.set_input(pos as i32, None, &work.host_embd_tmp)?;
        // The whole step is one graph launch; the warmer runs beside it.
        graph.launch(stream)?;
        warmer.launch()?;
        Ok(io.tokens(stream)?[0] as usize)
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

    /// The kernels of a pass over a tree of 16 tokens, each through `run` with its
    /// name and, for a weight product, its matrices.
    fn verify_steps<'s>(
        &'s self,
        state: &mut GlimmerGpuRun<'_>,
        warmer: &mut gpu::GlimmerWarmer,
        mut taps_out: Option<(&mut DeviceBuf<f32>, &[usize])>,
        all_logits: bool,
        stream: &GpuStream,
        run: &mut RunStep<'_, 's>,
    ) -> Result<(), String> {
        const M: usize = 16;
        let cfg = &self.cfg;
        let (n_embd, n_ff, eps, post_eps) = (cfg.n_embd, cfg.n_ff, cfg.rms_eps, cfg.post_norm_eps);
        let s = Some(stream);
        let w = &mut *state.work;
        run("input", &[], &mut || {
            gpu::rms_norm_no_weight_f32_inplace(&mut w.x, M, n_embd, eps, s)?;
            gpu::rms_norm_f32(&w.x, &self.layers[0].attn_norm, &mut w.norm_buf, M, n_embd, eps, s)?;
            gpu::glimmer_to_x16(&w.norm_buf, None, &mut w.verify_x16, n_embd, s)
        })?;
        for (il, layer) in self.layers.iter().enumerate() {
            let next_norm = self.layers.get(il + 1).map_or(&self.output_norm, |l| &l.attn_norm);
            run("qkvg", &[&layer.attn_q, &layer.attn_k, &layer.attn_v, &layer.attn_gate], &mut || {
                let mut parts = [
                    layer.attn_q.part(&mut w.q),
                    layer.attn_k.part(&mut w.k),
                    layer.attn_v.part(&mut w.v),
                    layer.attn_gate.part(&mut w.attn_gate),
                ];
                gpu::glimmer_gemm_x16(&w.verify_x16, &mut parts, n_embd, warmer, s)
            })?;
            run("attention", &[], &mut || {
                let _kv = state.session.layout(il).bind();
                gpu::glimmer_tree_attention(
                    [&w.q, &w.k, &w.v],
                    Some(&w.attn_gate),
                    &layer.attn_q_norm,
                    &layer.attn_k_norm,
                    &mut state.session.k_caches[il],
                    &mut state.session.v_caches[il],
                    &mut w.verify_x16,
                    &w.verify_pos,
                    Some([&w.verify_depths, &w.verify_tree_mask]),
                    cfg.n_head,
                    cfg.n_head_kv,
                    layer.is_swa.then_some(cfg.swa_window),
                    cfg.rope_freq_base,
                    eps,
                    s,
                )
            })?;
            run("attn_output", &[&layer.attn_output], &mut || {
                let k = cfg.n_head * cfg.head_dim;
                gpu::glimmer_gemm_x16(&w.verify_x16, &mut [layer.attn_output.part(&mut w.op_out)], k, warmer, s)
            })?;
            run("post_norm", &[], &mut || {
                gpu::glimmer_post_norm_x16(
                    &mut w.x, &w.op_out, &layer.attn_post_norm, &layer.ffn_norm, &mut w.verify_x16, n_embd, post_eps, eps, s,
                )
            })?;
            run("ffn_gate_up", &[&layer.ffn_gate, &layer.ffn_up], &mut || {
                let mut parts = [layer.ffn_gate.part(&mut w.ffn_gate), layer.ffn_up.part(&mut w.ffn_up)];
                gpu::glimmer_gemm_x16(&w.verify_x16, &mut parts, n_embd, warmer, s)
            })?;
            run("swiglu", &[], &mut || {
                gpu::glimmer_mul_to_x16(&w.ffn_gate, &w.ffn_up, &mut w.verify_x16, n_ff, false, s)
            })?;
            run("ffn_down", &[&layer.ffn_down], &mut || {
                gpu::glimmer_gemm_x16(&w.verify_x16, &mut [layer.ffn_down.part(&mut w.op_out)], n_ff, warmer, s)
            })?;
            run("post_norm", &[], &mut || {
                gpu::glimmer_post_norm_x16(
                    &mut w.x, &w.op_out, &layer.ffn_post_norm, next_norm, &mut w.verify_x16, n_embd, post_eps, eps, s,
                )
            })?;
            if let Some((taps_buf, tap_layers)) = &mut taps_out {
                if let Some(tap) = tap_layers.iter().position(|&tl| tl == il + 1) {
                    run("tap", &[], &mut || gpu::copy_tap_f32(&w.x, taps_buf, M, n_embd, tap, tap_layers.len(), s))?;
                }
            }
        }
        if !all_logits {
            return Ok(());
        }
        run("lm_head", &[&self.output_weight], &mut || {
            gpu::glimmer_gemm_x16(&w.verify_x16, &mut [self.output_weight.part(&mut w.verify_logits)], n_embd, warmer, s)
        })
    }

    /// Time every kernel of a pass over a 16-token tree by itself, with cold caches.
    pub fn profile_verify16_step(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut GlimmerGpuRun<'_>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        use std::collections::BTreeMap;
        let s = Some(stream);
        let (e0, e1) = (gpu::GpuEvent::new()?, gpu::GpuEvent::new()?);
        self.lookup_embeddings_host(&[token_id; 16], &mut state.work.host_embd_tmp);
        gpu::copy_prefix_h2d(&mut state.work.x, &state.work.host_embd_tmp, s)?;
        gpu::copy_prefix_h2d(&mut state.work.verify_pos, &[pos as i32], s)?;
        let depths: Vec<i32> = (0..16).collect();
        let masks: Vec<i32> = (0..16).map(|i| (1 << (i + 1)) - 1).collect();
        gpu::copy_prefix_h2d(&mut state.work.verify_depths, &depths, s)?;
        gpu::copy_prefix_h2d(&mut state.work.verify_tree_mask, &masks, s)?;
        let mut warmer = gpu::GlimmerWarmer::new(4 * self.cfg.n_layer + 1, 4)?;
        let mut by_step: BTreeMap<&str, (f64, usize, usize)> = BTreeMap::new();
        let mut by_type: BTreeMap<String, (f64, usize, usize)> = BTreeMap::new();
        self.verify_steps(state, &mut warmer, None, true, stream, &mut |name, mats, step| {
            stream.sync()?;
            e0.record(s)?;
            step()?;
            e1.record(s)?;
            stream.sync()?;
            let ms = gpu::GpuEvent::elapsed_ms(&e0, &e1)? as f64;
            let bytes = mats.iter().map(|m| m.data.len()).sum::<usize>();
            let mut types: Vec<_> = mats.iter().map(|m| format!("{:?}", m.dtype)).collect();
            types.dedup();
            let add = |e: &mut (f64, usize, usize)| *e = (e.0 + ms, e.1 + bytes, e.2 + 1);
            add(by_step.entry(name).or_default());
            if bytes > 0 {
                add(by_type.entry(types.join("+")).or_default());
            }
            Ok(())
        })?;
        let total: f64 = by_step.values().map(|v| v.0).sum();
        eprintln!("\n=== 16-token verify by kernel (pos={pos}, total={total:.2} ms) ===");
        for (name, (ms, bytes, count)) in by_step.into_iter().chain(by_type.iter().map(|(k, v)| (k.as_str(), *v))) {
            let gb = bytes as f64 / 1e9;
            eprintln!("  {name:<20} x{count:3}: {ms:6.2} ms, {gb:6.3} GB, {:5.1} GB/s", gb / ms * 1e3);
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
            if self.output_weight.for_draft() {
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
            let _kv = state.session.layout(il).bind();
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
        if self.output_weight.for_draft() {
            gpu::f32_to_f16(&state.work.last_norm_buf, &mut state.work.verify_x_f16, n_embd, s)?;
            verify_f16_matmul(
                &self.output_weight, &state.work.verify_x_f16, &mut state.work.logits, None, 1, self.cfg.n_vocab, n_embd, stream,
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

    /// Speculative verification forward pass for `m = 1..16` tokens (linear chain wrapper).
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
        let masks: Vec<i32> = (0..m).map(|i| (1i32 << (i + 1)) - 1).collect();
        self.forward_verify_tree(tokens, &depths, &masks, pos_start, state, stream, taps_out)
    }

    /// Record the graph of a pass over a tree of 16 tokens for this session and
    /// these taps, unless it is there.
    pub fn prepare_verify(
        &self,
        state: &mut GlimmerGpuRun<'_>,
        taps_out: Option<(&mut DeviceBuf<f32>, &[usize])>,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let model_id = self as *const Self as usize;
        let taps_ptr = taps_out.as_ref().map_or(0usize, |(buf, _)| buf.as_ptr() as usize);
        let key = (model_id, state.session.id, taps_ptr);
        let slot = usize::from(taps_out.is_some());
        if !self.output_weight.is_interleaved || state.work.verify_graphs[slot].as_ref().is_some_and(|g| g.key == key) {
            return Ok(());
        }
        stream.sync()?;
        let (mut warmer, io) = match state.work.verify_graphs[slot].take() {
            Some(g) => (g.warmer, g.io),
            None => (
                gpu::GlimmerWarmer::new(4 * self.cfg.n_layer + 1, 4)?,
                gpu::GlimmerStepIo::new(16 * self.cfg.n_embd, gpu::GlimmerShortHead::WORDS)?,
            ),
        };
        warmer.clear(stream)?;
        // Only checks of drafts come with taps, and they need no more than the best token.
        let mut short_head = if taps_out.is_some() { self.new_short_head()? } else { None };
        stream.begin_capture()?;
        let w = &mut *state.work;
        io.record_input(
            &mut w.verify_pos,
            Some([&mut w.verify_depths, &mut w.verify_tree_mask]),
            &mut w.x,
            Some(stream),
        )?;
        let short = short_head.is_some();
        self.verify_steps(state, &mut warmer, taps_out, !short, stream, &mut |_, _, step| step())?;
        let w = &mut *state.work;
        if short {
            let y = self.record_short_head(&w.verify_x16, 16, &mut short_head, &io, 0, &mut warmer, stream)?;
            io.record_argmax(y.ok_or("no high bits")?, 16, gpu::GlimmerShortHead::row_len(), Some(stream))?;
        } else {
            io.record_argmax(&w.verify_logits, 16, self.cfg.n_vocab, Some(stream))?;
        }
        let exec = stream.end_capture_instantiate()?;
        w.verify_graphs[slot] = Some(VerifyGraph { exec, warmer, io, _short_head: short_head, short, key });
        Ok(())
    }

    /// Speculative tree verification forward pass for `m = 1..16` tokens with per-node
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
        let m = tokens.len();
        if m == 0 || m > 16 {
            return Err(format!("forward_verify_batch expects 1..=16 tokens, got {m}"));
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

        // One recorded graph of 16 tokens.  The tokens after the last see only
        // themselves, and their rows in the KV cache are free.
        if self.output_weight.is_interleaved {
            if state.session.max_seq < pos_start + 16 {
                return Err(format!("no room for 16 tokens at position {pos_start}"));
            }
            let slot = usize::from(taps_out.is_some());
            self.prepare_verify(state, taps_out, stream)?;
            let (mut t, mut d, mut masks) = ([0usize; 16], [0i32; 16], std::array::from_fn::<i32, 16, _>(|i| 1 << i));
            t[..m].copy_from_slice(tokens);
            d[..m].copy_from_slice(depths);
            masks[..m].copy_from_slice(tree_masks);
            self.lookup_embeddings_host(&t, &mut state.work.host_embd_tmp);
            let w = &mut *state.work;
            let g = w.verify_graphs[slot].as_mut().ok_or("verify graph was not captured")?;
            g.io.set_input(pos_start as i32, Some([&d, &masks]), &w.host_embd_tmp)?;
            g.exec.launch(stream)?;
            g.warmer.launch()?;
            let best = g.io.tokens(stream)?;
            let list = g.io.results(stream)?;
            let token = |v: i32| if g.short { gpu::GlimmerStepIo::short_token(list, v as usize) } else { v as usize };
            return Ok(best[..m].iter().map(|&v| token(v)).collect());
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

        let use_wmma16 = self.output_weight.for_draft();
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

                let _kv = state.session.layout(il).bind();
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

                let _kv = state.session.layout(il).bind();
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

                let _kv = state.session.layout(il).bind();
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
                &self.output_weight, &state.work.verify_x_f16, &mut state.work.verify_logits, None, m, self.cfg.n_vocab, n_embd, stream,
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

/// A recorded pass over a tree of 16 tokens.
struct VerifyGraph {
    exec: GpuGraphExec,
    warmer: gpu::GlimmerWarmer,
    io: gpu::GlimmerStepIo,
    _short_head: Option<gpu::GlimmerShortHead>,
    /// The tokens are places in the short list.
    short: bool,
    key: (usize, usize, usize),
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

impl LayerKv {
    fn is_compact(&self) -> bool {
        self.cap > 0 || self.fmt != KvFormat::F32
    }

    fn layout(&self) -> gpu::KvLayout {
        let ptr = |b: &Option<DeviceBuf<u16>>| b.as_ref().map_or(std::ptr::null_mut(), |b| b.as_ptr() as *mut u16);
        gpu::KvLayout { k_scale: ptr(&self.k_scale), v_scale: ptr(&self.v_scale), fmt: self.fmt.code(), cap: self.cap as i32 }
    }
}

/// Where the rows of all caches are, for the kernels that move them.
enum KvTable {
    Full(gpu::KvCacheTable),
    Compact(gpu::KvRowsTable),
}

pub struct GlimmerGpuSession {
    pub k_caches: Vec<DeviceBuf<f32>>,
    pub v_caches: Vec<DeviceBuf<f32>>,
    kv_table: KvTable,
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
        let kv_table = if kv.iter().any(LayerKv::is_compact) {
            let rows: Vec<_> = k_caches.iter().zip(&v_caches).zip(&kv).map(|((k, v), l)| (k, v, l.layout())).collect();
            KvTable::Compact(gpu::KvRowsTable::new(&rows, kv_dim)?)
        } else {
            KvTable::Full(gpu::KvCacheTable::new(&k_caches, &v_caches)?)
        };
        Ok(Self {
            kv_table,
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
        matches!(self.kv_table, KvTable::Compact(_))
    }

    /// Layer `il`'s layout, to bind for its KV kernels.
    pub fn layout(&self, il: usize) -> gpu::KvLayout {
        self.kv[il].layout()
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
    decode_warmer: Option<gpu::GlimmerWarmer>,
    verify_x16: DeviceBuf<u8>,
    decode_io: Option<gpu::GlimmerStepIo>,
    pub decode_graph_key: (usize, usize),
    pub verify_pos: DeviceBuf<i32>,
    pub verify_depths: DeviceBuf<i32>,
    pub verify_tree_mask: DeviceBuf<i32>,
    /// Without taps, which leaves all logits, and with taps, for checks of drafts.
    verify_graphs: [Option<VerifyGraph>; 2],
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
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let work = GlimmerGpuWorkspace {
            max_batch: mb,
            host_embd_tmp: Vec::with_capacity(mb * cfg.n_embd),
            x: DeviceBuf::alloc(mb * cfg.n_embd)?,
            norm_buf: DeviceBuf::alloc(mb * cfg.n_embd)?,
            op_out: DeviceBuf::alloc(mb * cfg.n_embd)?,
            last_x_buf: DeviceBuf::alloc(cfg.n_embd)?,
            last_norm_buf: DeviceBuf::alloc(cfg.n_embd)?,
            q: DeviceBuf::alloc(mb * q_dim)?,
            k: DeviceBuf::alloc(mb * kv_dim)?,
            v: DeviceBuf::alloc(mb * kv_dim)?,
            attn_gate: DeviceBuf::alloc(mb * q_dim)?,
            attn_out: DeviceBuf::alloc(mb * q_dim)?,
            ffn_gate: DeviceBuf::alloc(mb * cfg.n_ff)?,
            ffn_up: DeviceBuf::alloc(mb * cfg.n_ff)?,
            ffn_hidden: DeviceBuf::alloc(mb * cfg.n_ff)?,
            q8_1_buf: DeviceBuf::alloc((cfg.n_ff.max(cfg.n_embd).max(q_dim) / 32) * 40)?,
            q8_1_ffn_buf: DeviceBuf::alloc((cfg.n_ff / 32) * 40)?,
            verify_q8_1_buf: DeviceBuf::alloc((16 * cfg.n_embd / 32) * 40)?,
            verify_q8_1_ffn_buf: DeviceBuf::alloc((16 * cfg.n_ff / 32) * 40)?,
            verify_x_f16: DeviceBuf::alloc(16 * cfg.n_ff.max(cfg.n_embd))?,
            verify_x_i8: DeviceBuf::alloc(16 * cfg.n_ff.max(cfg.n_embd))?,
            verify_x_scales: DeviceBuf::alloc(16 * (cfg.n_ff.max(cfg.n_embd) / 256).max(1))?,
            verify_x_sum16: DeviceBuf::alloc(16 * (cfg.n_ff.max(cfg.n_embd) / 16).max(1))?,
            verify_splitk: DeviceBuf::alloc(8 * 16 * 8192)?,
            verify_logits: DeviceBuf::alloc(16 * cfg.n_vocab)?,
            verify_ids: DeviceBuf::alloc(16)?,
            w_f16_scratch: DeviceBuf::alloc(if mb >= 2 { cfg.n_ff * cfg.n_embd } else { 1 })?,
            x_f16_scratch: DeviceBuf::alloc(if mb >= 2 { mb * cfg.n_ff } else { 1 })?,
            x_i8_scratch: DeviceBuf::alloc(if mb >= 2 { mb * cfg.n_ff } else { 1 })?,
            x_scales_scratch: DeviceBuf::alloc(if mb >= 2 { mb * (cfg.n_ff / 256).max(1) } else { 1 })?,
            w_scales_scratch: DeviceBuf::alloc(if mb >= 2 { cfg.n_ff * (cfg.n_embd / 256).max(1) } else { 1 })?,
            logits: DeviceBuf::alloc(cfg.n_vocab)?,
            next_token_idx: DeviceBuf::alloc(1)?,
            decode_pos: DeviceBuf::alloc(1)?,
            decode_graph: None,
            decode_warmer: None,
            verify_x16: DeviceBuf::alloc(cfg.n_ff.max(cfg.n_embd) / 256 * gpu::X16_BYTES)?,
            decode_io: None,
            decode_graph_key: (0, 0),
            verify_pos: DeviceBuf::alloc(1)?,
            verify_depths: DeviceBuf::alloc(16)?,
            verify_tree_mask: DeviceBuf::alloc(16)?,
            verify_graphs: [None, None],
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
