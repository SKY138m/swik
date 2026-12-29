//! NemoChonk (Nano) GPU components.
//!
//! This module owns the VRAM-resident weights and operations for the three
//! hyper-connection streams, RMSNorm, the four dense FFN layers, the shared
//! experts of the MoE layers, and the output layer.  GDP, sparse attention and
//! routed experts are handled by the full model; their update vectors can be passed to
//! the stream-write operation as soon as they exist.
//!
//! Streams use the layout `[tokens][streams][dim]`.  Quantized matmuls use the
//! batch-consistent Q8_1 path, so evaluating a row alone and evaluating it as
//! part of a larger batch gives the same bits.  The fused relu-square + Q8_1
//! path is the recommended fast path for FFNs (`fused_activation = true`); the
//! fused read + RMSNorm path is also available and bitwise identical to the
//! two-kernel path, but measured slower on RDNA4, so callers normally pass
//! `fused = false` for stream reads.

#[cfg(feature = "hip")]
use crate::gguf::{GgmlType, GgufFile};
#[cfg(feature = "hip")]
use crate::glimmer_gpu::GpuQuantMatrix;
#[cfg(feature = "hip")]
use crate::gpu::{self, DeviceBuf, GpuStream};
#[cfg(feature = "hip")]
use crate::nano::config::NanoConfig;
#[cfg(feature = "hip")]
use crate::nano::cpu::NanoCpuModel;
#[cfg(feature = "hip")]
use crate::nano::quant;

/// Dense FFN weights for layers 0, 1, 38 and 39.
pub struct NanoGpuDense {
    pub up: GpuQuantMatrix,
    pub down: GpuQuantMatrix,
}

/// Shared-expert weights and pre-attention shortcut norms for a MoE layer.
pub struct NanoGpuMoe {
    pub hc_moe_read: DeviceBuf<f32>,
    pub ffn_pre_exp_norm: DeviceBuf<f32>,
    pub up_shared: GpuQuantMatrix,
    pub down_shared: GpuQuantMatrix,
}

pub struct NanoGpuLayer {
    pub hc_attn_read: DeviceBuf<f32>,
    pub hc_attn_mix: DeviceBuf<f32>,
    pub hc_attn_write: DeviceBuf<f32>,
    pub attn_norm: DeviceBuf<f32>,
    pub ffn_norm: Option<DeviceBuf<f32>>,
    pub hc_ffn_read: Option<DeviceBuf<f32>>,
    pub hc_ffn_mix: Option<DeviceBuf<f32>>,
    pub hc_ffn_write: Option<DeviceBuf<f32>>,
    pub dense: Option<NanoGpuDense>,
    pub moe: Option<NanoGpuMoe>,
}

pub struct NanoGpuModel {
    pub cfg: NanoConfig,
    pub layers: Vec<NanoGpuLayer>,
    pub hc_head_read: DeviceBuf<f32>,
    pub output_norm: DeviceBuf<f32>,
    pub output: GpuQuantMatrix,
}

fn load_vec(gguf: &GgufFile, name: &str, stream: &GpuStream) -> Result<DeviceBuf<f32>, String> {
    let (_, values) = crate::tensor::load_tensor_f32(gguf, name)?;
    gpu::upload_slice_pinned(&values, Some(stream))
}

fn load_matrix(gguf: &GgufFile, name: &str, stream: &GpuStream) -> Result<GpuQuantMatrix, String> {
    GpuQuantMatrix::upload(gguf, name, stream)
}

fn check_len(name: &str, got: usize, want: usize) -> Result<(), String> {
    if got != want {
        return Err(format!("{name}: expected {want} values, got {got}"));
    }
    Ok(())
}

fn check_matrix(
    name: &str,
    matrix: &GpuQuantMatrix,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    if matrix.rows != rows || matrix.cols != cols {
        return Err(format!(
            "{name}: expected shape [{rows} x {cols}], got [{} x {}]",
            matrix.rows, matrix.cols
        ));
    }
    Ok(())
}

impl NanoGpuModel {
    /// Upload the weights needed by the GPU components.  The token embedding table stays
    /// in the mmap'd GGUF and is read row by row on the host.
    pub fn from_cpu(cpu: &NanoCpuModel, stream: &GpuStream) -> Result<Self, String> {
        let cfg = cpu.cfg.clone();
        let gguf = &cpu.gguf;
        let n_embd = cfg.n_embd;
        let n_stream = cfg.hyper_connections;
        if n_stream == 0 {
            return Err("NanoChonk hyper_connections must be positive".into());
        }

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let hc_attn_read = load_vec(gguf, &format!("blk.{il}.hc_attn_read.weight"), stream)?;
            let hc_attn_mix = load_vec(gguf, &format!("blk.{il}.hc_attn_mix.weight"), stream)?;
            let hc_attn_write = load_vec(gguf, &format!("blk.{il}.hc_attn_write.weight"), stream)?;
            let attn_norm = load_vec(gguf, &format!("blk.{il}.attn_norm.weight"), stream)?;
            check_len(&format!("blk.{il}.hc_attn_read"), hc_attn_read.len(), n_stream)?;
            check_len(&format!("blk.{il}.hc_attn_write"), hc_attn_write.len(), n_stream)?;
            check_len(&format!("blk.{il}.hc_attn_mix"), hc_attn_mix.len(), n_stream * n_stream)?;
            check_len(&format!("blk.{il}.attn_norm"), attn_norm.len(), n_embd)?;

            let mut ffn_norm = None;
            let mut hc_ffn_read = None;
            let mut hc_ffn_mix = None;
            let mut hc_ffn_write = None;
            let mut dense = None;
            let mut moe = None;

            if cfg.has_ffn(il) {
                let norm = load_vec(gguf, &format!("blk.{il}.ffn_norm.weight"), stream)?;
                check_len(&format!("blk.{il}.ffn_norm"), norm.len(), n_embd)?;
                let read = load_vec(gguf, &format!("blk.{il}.hc_ffn_read.weight"), stream)?;
                let mix = load_vec(gguf, &format!("blk.{il}.hc_ffn_mix.weight"), stream)?;
                let write = load_vec(gguf, &format!("blk.{il}.hc_ffn_write.weight"), stream)?;
                check_len(&format!("blk.{il}.hc_ffn_read"), read.len(), n_stream)?;
                check_len(&format!("blk.{il}.hc_ffn_write"), write.len(), n_stream)?;
                check_len(&format!("blk.{il}.hc_ffn_mix"), mix.len(), n_stream * n_stream)?;
                ffn_norm = Some(norm);
                hc_ffn_read = Some(read);
                hc_ffn_mix = Some(mix);
                hc_ffn_write = Some(write);

                if cfg.is_dense_ffn(il) {
                    let n_ff = cfg.n_ff[il];
                    let up = load_matrix(gguf, &format!("blk.{il}.ffn_up.weight"), stream)?;
                    let down = load_matrix(gguf, &format!("blk.{il}.ffn_down.weight"), stream)?;
                    check_matrix(&format!("blk.{il}.ffn_up"), &up, n_ff, n_embd)?;
                    check_matrix(&format!("blk.{il}.ffn_down"), &down, n_embd, n_ff)?;
                    dense = Some(NanoGpuDense { up, down });
                }
                if cfg.is_moe(il) {
                    let n_ff = cfg.n_ff_exp[il];
                    let hc_moe_read =
                        load_vec(gguf, &format!("blk.{il}.hc_moe_read.weight"), stream)?;
                    let ffn_pre_exp_norm =
                        load_vec(gguf, &format!("blk.{il}.ffn_pre_exp_norm.weight"), stream)?;
                    check_len(&format!("blk.{il}.hc_moe_read"), hc_moe_read.len(), n_stream)?;
                    check_len(
                        &format!("blk.{il}.ffn_pre_exp_norm"),
                        ffn_pre_exp_norm.len(),
                        n_embd,
                    )?;
                    let up_shared =
                        load_matrix(gguf, &format!("blk.{il}.ffn_up_shexp.weight"), stream)?;
                    let down_shared =
                        load_matrix(gguf, &format!("blk.{il}.ffn_down_shexp.weight"), stream)?;
                    check_matrix(&format!("blk.{il}.ffn_up_shexp"), &up_shared, n_ff, n_embd)?;
                    check_matrix(
                        &format!("blk.{il}.ffn_down_shexp"),
                        &down_shared,
                        n_embd,
                        n_ff,
                    )?;
                    moe = Some(NanoGpuMoe {
                        hc_moe_read,
                        ffn_pre_exp_norm,
                        up_shared,
                        down_shared,
                    });
                }
            }

            layers.push(NanoGpuLayer {
                hc_attn_read,
                hc_attn_mix,
                hc_attn_write,
                attn_norm,
                ffn_norm,
                hc_ffn_read,
                hc_ffn_mix,
                hc_ffn_write,
                dense,
                moe,
            });
        }

        let hc_head_read = load_vec(gguf, "hc_head_read.weight", stream)?;
        let output_norm = load_vec(gguf, "output_norm.weight", stream)?;
        check_len("hc_head_read", hc_head_read.len(), n_stream)?;
        check_len("output_norm", output_norm.len(), n_embd)?;
        let output = load_matrix(gguf, "output.weight", stream)?;
        check_matrix("output", &output, cfg.n_vocab, n_embd)?;

        Ok(Self {
            cfg,
            layers,
            hc_head_read,
            output_norm,
            output,
        })
    }

    fn read_streams_with(
        &self,
        streams: &DeviceBuf<f32>,
        read_w: &DeviceBuf<f32>,
        norm: &DeviceBuf<f32>,
        m: usize,
        fused: bool,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let n_stream = self.cfg.hyper_connections;
        let n_embd = self.cfg.n_embd;
        if m == 0 || streams.len() < m * n_stream * n_embd {
            return Err("read_streams: stream buffer too small".into());
        }
        let mut out = DeviceBuf::<f32>::alloc(m * n_embd)?;
        if fused {
            gpu::nano_read_streams_rmsnorm_f32(
                streams,
                read_w,
                norm,
                &mut out,
                m,
                n_stream,
                n_embd,
                self.cfg.rms_eps,
                Some(stream),
            )?;
        } else {
            gpu::nano_read_streams_f32(
                streams,
                read_w,
                &mut out,
                m,
                n_stream,
                n_embd,
                Some(stream),
            )?;
            gpu::rms_norm_f32_inplace(
                &mut out,
                norm,
                m,
                n_embd,
                self.cfg.rms_eps,
                Some(stream),
            )?;
        }
        Ok(out)
    }

    pub fn read_attn(
        &self,
        layer: usize,
        streams: &DeviceBuf<f32>,
        m: usize,
        fused: bool,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let l = self.layers.get(layer).ok_or("layer out of range")?;
        self.read_streams_with(
            streams,
            &l.hc_attn_read,
            &l.attn_norm,
            m,
            fused,
            stream,
        )
    }

    pub fn read_ffn(
        &self,
        layer: usize,
        streams: &DeviceBuf<f32>,
        m: usize,
        fused: bool,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let l = self.layers.get(layer).ok_or("layer out of range")?;
        let read = l
            .hc_ffn_read
            .as_ref()
            .ok_or_else(|| format!("layer {layer} has no FFN read"))?;
        let norm = l
            .ffn_norm
            .as_ref()
            .ok_or_else(|| format!("layer {layer} has no FFN norm"))?;
        self.read_streams_with(streams, read, norm, m, fused, stream)
    }

    pub fn read_moe_shortcut(
        &self,
        layer: usize,
        streams: &DeviceBuf<f32>,
        m: usize,
        fused: bool,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let l = self.layers.get(layer).ok_or("layer out of range")?;
        let moe = l
            .moe
            .as_ref()
            .ok_or_else(|| format!("layer {layer} is not a MoE layer"))?;
        self.read_streams_with(
            streams,
            &moe.hc_moe_read,
            &moe.ffn_pre_exp_norm,
            m,
            fused,
            stream,
        )
    }

    pub fn read_head(
        &self,
        streams: &DeviceBuf<f32>,
        m: usize,
        fused: bool,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        self.read_streams_with(
            streams,
            &self.hc_head_read,
            &self.output_norm,
            m,
            fused,
            stream,
        )
    }

    fn write_streams_with(
        &self,
        layer: usize,
        streams: &DeviceBuf<f32>,
        update: &DeviceBuf<f32>,
        m: usize,
        ffn: bool,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let l = self.layers.get(layer).ok_or("layer out of range")?;
        let n_stream = self.cfg.hyper_connections;
        let n_embd = self.cfg.n_embd;
        if m == 0
            || streams.len() < m * n_stream * n_embd
            || update.len() < m * n_embd
        {
            return Err("write_streams: buffer too small".into());
        }
        let (mix, write_w) = if ffn {
            (
                l.hc_ffn_mix
                    .as_ref()
                    .ok_or_else(|| format!("layer {layer} has no FFN mix"))?,
                l.hc_ffn_write
                    .as_ref()
                    .ok_or_else(|| format!("layer {layer} has no FFN write"))?,
            )
        } else {
            (&l.hc_attn_mix, &l.hc_attn_write)
        };
        let mut out = DeviceBuf::<f32>::alloc(m * n_stream * n_embd)?;
        gpu::nano_write_streams_f32(
            streams,
            mix,
            write_w,
            update,
            &mut out,
            m,
            n_stream,
            n_embd,
            Some(stream),
        )?;
        Ok(out)
    }

    pub fn write_attn(
        &self,
        layer: usize,
        streams: &DeviceBuf<f32>,
        update: &DeviceBuf<f32>,
        m: usize,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        self.write_streams_with(layer, streams, update, m, false, stream)
    }

    pub fn write_ffn(
        &self,
        layer: usize,
        streams: &DeviceBuf<f32>,
        update: &DeviceBuf<f32>,
        m: usize,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        self.write_streams_with(layer, streams, update, m, true, stream)
    }

    fn write_streams_inplace_with(
        &self,
        layer: usize,
        streams: &mut DeviceBuf<f32>,
        update: &DeviceBuf<f32>,
        m: usize,
        ffn: bool,
        stream: &GpuStream,
    ) -> Result<(), String> {
        let l = self.layers.get(layer).ok_or("layer out of range")?;
        let n_stream = self.cfg.hyper_connections;
        let n_embd = self.cfg.n_embd;
        if m == 0
            || streams.len() < m * n_stream * n_embd
            || update.len() < m * n_embd
        {
            return Err("write_streams_inplace: buffer too small".into());
        }
        let (mix, write_w) = if ffn {
            (
                l.hc_ffn_mix
                    .as_ref()
                    .ok_or_else(|| format!("layer {layer} has no FFN mix"))?,
                l.hc_ffn_write
                    .as_ref()
                    .ok_or_else(|| format!("layer {layer} has no FFN write"))?,
            )
        } else {
            (&l.hc_attn_mix, &l.hc_attn_write)
        };
        gpu::nano_write_streams_inplace_f32(
            streams,
            mix,
            write_w,
            update,
            m,
            n_stream,
            n_embd,
            Some(stream),
        )
    }

    pub fn write_attn_inplace(
        &self,
        layer: usize,
        streams: &mut DeviceBuf<f32>,
        update: &DeviceBuf<f32>,
        m: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        self.write_streams_inplace_with(layer, streams, update, m, false, stream)
    }

    pub fn write_ffn_inplace(
        &self,
        layer: usize,
        streams: &mut DeviceBuf<f32>,
        update: &DeviceBuf<f32>,
        m: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        self.write_streams_inplace_with(layer, streams, update, m, true, stream)
    }

    fn quant_matmul_consistent(
        &self,
        x: &DeviceBuf<f32>,
        w: &GpuQuantMatrix,
        y: &mut DeviceBuf<f32>,
        m: usize,
        n: usize,
        k: usize,
        stream: &GpuStream,
    ) -> Result<(), String> {
        quant_matmul_q8_1_consistent(x, w, y, m, n, k, stream)
    }

    fn relu_and_quant(
        &self,
        up: &DeviceBuf<f32>,
        n: usize,
        fused: bool,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<u8>, String> {
        let mut q8 = DeviceBuf::<u8>::alloc((n / 32) * 40)?;
        if fused {
            gpu::nano_relu_sqr_q8_1_f32(up, &mut q8, n, Some(stream))?;
        } else {
            let mut act = DeviceBuf::<f32>::alloc(n)?;
            gpu::nano_relu_sqr_f32(up, &mut act, n, Some(stream))?;
            gpu::quantize_q8_1_f32(&act, &mut q8, n, Some(stream))?;
        }
        Ok(q8)
    }

    fn ffn_with_up_down(
        &self,
        x_norm: &DeviceBuf<f32>,
        up: &GpuQuantMatrix,
        down: &GpuQuantMatrix,
        m: usize,
        n_ff: usize,
        fused_activation: bool,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let n_embd = self.cfg.n_embd;
        let mut up_out = DeviceBuf::<f32>::alloc(m * n_ff)?;
        self.quant_matmul_consistent(x_norm, up, &mut up_out, m, n_ff, n_embd, stream)?;
        let q8_act = self.relu_and_quant(&up_out, m * n_ff, fused_activation, stream)?;
        let mut out = DeviceBuf::<f32>::alloc(m * n_embd)?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &q8_act,
            &down.data,
            &mut out,
            down.exec_type,
            m,
            n_embd,
            n_ff,
            Some(stream),
        )?;
        Ok(out)
    }

    pub fn dense_ffn(
        &self,
        layer: usize,
        x_norm: &DeviceBuf<f32>,
        m: usize,
        fused_activation: bool,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let l = self.layers.get(layer).ok_or("layer out of range")?;
        let dense = l
            .dense
            .as_ref()
            .ok_or_else(|| format!("layer {layer} is not a dense FFN layer"))?;
        let n_ff = self.cfg.n_ff[layer];
        self.ffn_with_up_down(
            x_norm,
            &dense.up,
            &dense.down,
            m,
            n_ff,
            fused_activation,
            stream,
        )
    }

    fn ffn_with_up_down_prompt(
        &self,
        x_norm: &DeviceBuf<f32>,
        up: &GpuQuantMatrix,
        down: &GpuQuantMatrix,
        m: usize,
        n_ff: usize,
        w_scratch: &mut DeviceBuf<u16>,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let n_embd = self.cfg.n_embd;
        let mut up_out = DeviceBuf::<f32>::alloc(m * n_ff)?;
        up.matmul_prompt_wmma(x_norm, &mut up_out, m, w_scratch, Some(stream))?;
        let mut act = DeviceBuf::<f32>::alloc(m * n_ff)?;
        gpu::nano_relu_sqr_f32(&up_out, &mut act, m * n_ff, Some(stream))?;
        let mut out = DeviceBuf::<f32>::alloc(m * n_embd)?;
        down.matmul_prompt_wmma(&act, &mut out, m, w_scratch, Some(stream))?;
        Ok(out)
    }

    pub fn dense_ffn_prompt(
        &self,
        layer: usize,
        x_norm: &DeviceBuf<f32>,
        m: usize,
        w_scratch: &mut DeviceBuf<u16>,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let l = self.layers.get(layer).ok_or("layer out of range")?;
        let dense = l
            .dense
            .as_ref()
            .ok_or_else(|| format!("layer {layer} is not a dense FFN layer"))?;
        let n_ff = self.cfg.n_ff[layer];
        self.ffn_with_up_down_prompt(
            x_norm,
            &dense.up,
            &dense.down,
            m,
            n_ff,
            w_scratch,
            stream,
        )
    }

    pub fn shared_expert(
        &self,
        layer: usize,
        x_norm: &DeviceBuf<f32>,
        m: usize,
        fused_activation: bool,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let l = self.layers.get(layer).ok_or("layer out of range")?;
        let moe = l
            .moe
            .as_ref()
            .ok_or_else(|| format!("layer {layer} has no shared expert"))?;
        let n_ff = self.cfg.n_ff_exp[layer];
        self.ffn_with_up_down(
            x_norm,
            &moe.up_shared,
            &moe.down_shared,
            m,
            n_ff,
            fused_activation,
            stream,
        )
    }

    pub fn shared_expert_prompt(
        &self,
        layer: usize,
        x_norm: &DeviceBuf<f32>,
        m: usize,
        w_scratch: &mut DeviceBuf<u16>,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let l = self.layers.get(layer).ok_or("layer out of range")?;
        let moe = l
            .moe
            .as_ref()
            .ok_or_else(|| format!("layer {layer} has no shared expert"))?;
        let n_ff = self.cfg.n_ff_exp[layer];
        self.ffn_with_up_down_prompt(
            x_norm,
            &moe.up_shared,
            &moe.down_shared,
            m,
            n_ff,
            w_scratch,
            stream,
        )
    }

    pub fn output_logits(
        &self,
        result_norm: &DeviceBuf<f32>,
        m: usize,
        stream: &GpuStream,
    ) -> Result<DeviceBuf<f32>, String> {
        let n_embd = self.cfg.n_embd;
        let n_vocab = self.cfg.n_vocab;
        let mut logits = DeviceBuf::<f32>::alloc(m * n_vocab)?;
        self.quant_matmul_consistent(
            result_norm,
            &self.output,
            &mut logits,
            m,
            n_vocab,
            n_embd,
            stream,
        )?;
        Ok(logits)
    }
}

/// Batch-consistent Q8_1 quantized matmul: `y[m,n] = x[m,k] * w[n,k]^T`.
///
/// The activation is quantized to Q8_1 and multiplied by the uploaded weight
/// matrix with the batch-consistent kernel.  A row evaluated alone and the
/// same row evaluated inside a larger batch produce the same bits.
pub fn quant_matmul_q8_1_consistent(
    x: &DeviceBuf<f32>,
    w: &GpuQuantMatrix,
    y: &mut DeviceBuf<f32>,
    m: usize,
    n: usize,
    k: usize,
    stream: &GpuStream,
) -> Result<(), String> {
    if m == 0 || k % 32 != 0 || x.len() < m * k || y.len() < m * n {
        return Err("quant_matmul: buffer size mismatch".into());
    }
    let mut x_q8 = DeviceBuf::<u8>::alloc(m * (k / 32) * 40)?;
    gpu::quantize_q8_1_f32(x, &mut x_q8, m * k, Some(stream))?;
    gpu::matmul_quant_q8_1_batch_consistent_f32(
        &x_q8,
        &w.data,
        y,
        w.exec_type,
        m,
        n,
        k,
        Some(stream),
    )
}

/// Read one token embedding row from the mmap'd table.  The table is never
/// uploaded to VRAM; only the requested row is decoded.
pub fn nano_embedding_row(
    gguf: &GgufFile,
    n_embd: usize,
    token: u32,
) -> Result<Vec<f32>, String> {
    let info = gguf.tensor_info("token_embd.weight")?;
    if info.dims.len() != 2 || info.dims[0] != n_embd {
        return Err(format!("unexpected token_embd.weight dims {:?}", info.dims));
    }
    if token as usize >= info.dims[1] {
        return Err(format!(
            "token id {token} is outside the embedding table ({})",
            info.dims[1]
        ));
    }
    let dtype: GgmlType = info.dtype;
    let row_bytes = quant::row_bytes(dtype, n_embd)?;
    let bytes = gguf.tensor_bytes(info);
    let start = token as usize * row_bytes;
    if start + row_bytes > bytes.len() {
        return Err(format!("token {token} row is outside the embedding tensor"));
    }
    let mut out = vec![0.0f32; n_embd];
    quant::dequantize_row(dtype, &bytes[start..start + row_bytes], &mut out)
        .map_err(|e| format!("token_embd.weight: {e}"))?;
    Ok(out)
}
