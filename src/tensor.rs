//! Lightweight zero-copy weight views backed by the mmap'd GGUF file.
//!
//! Keeping weights in their native on-disk format (F32 / F16 / BF16 / Q8_0) avoids
//! duplicating gigabytes of RAM and makes it obvious what each future GPU kernel
//! will read from VRAM.

use half::{bf16, f16};

use crate::gguf::{GgmlType, GgufFile};

/// A zero-copy 2D weight matrix `[out_features, in_features]` in row-major order.
///
/// Note on GGML dimension order:
///   In GGUF, a linear weight has `dims = [in_features, out_features]` because GGML
///   lists the contiguous (innermost) dimension first (`ne[0] = in_features`, `ne[1] = out_features`).
///   Each row `r in 0..out_features` has `in_features` contiguous elements.
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub struct MatrixView<'a> {
    pub name: &'a str,
    pub rows: usize, // out_features (ne[1])
    pub cols: usize, // in_features  (ne[0])
    pub dtype: GgmlType,
    pub data: &'a [u8],
}

impl<'a> MatrixView<'a> {
    pub fn from_gguf(gguf: &'a GgufFile, name: &'a str) -> Result<Self, String> {
        let info = gguf.tensor_info(name)?;
        if info.dims.len() != 2 {
            return Err(format!(
                "expected 2D tensor for {name}, got dims {:?}",
                info.dims
            ));
        }
        let cols = info.dims[0];
        let rows = info.dims[1];
        let data = gguf.tensor_bytes(info);
        Ok(Self {
            name,
            rows,
            cols,
            dtype: info.dtype,
            data,
        })
    }

    /// Bytes per row in the underlying buffer.
    #[inline]
    pub fn row_bytes(&self) -> usize {
        let bs = self.dtype.block_size();
        (self.cols / bs) * self.dtype.type_size_bytes()
    }

    /// Read row `r` and decode it into `out` (length `self.cols`) as `f32`.
    pub fn decode_row(&self, r: usize, out: &mut [f32]) {
        debug_assert!(r < self.rows);
        debug_assert_eq!(out.len(), self.cols);
        let rb = self.row_bytes();
        let row = &self.data[r * rb..(r + 1) * rb];
        decode_slice(row, self.dtype, out);
    }

    /// Compute the exact f32 dot product between row `r` and `x` (length `self.cols`).
    #[inline]
    pub fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        debug_assert!(r < self.rows);
        debug_assert_eq!(x.len(), self.cols);
        let rb = self.row_bytes();
        let row = &self.data[r * rb..(r + 1) * rb];
        dot_typed_f32(row, self.dtype, x)
    }
}

/// Decode a small 1D/2D tensor (norms, conv weights, rope_freqs) into an owned `Vec<f32>`.
pub fn load_tensor_f32(gguf: &GgufFile, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
    let info = gguf.tensor_info(name)?;
    let n = info.num_elements();
    let bytes = gguf.tensor_bytes(info);
    let mut out = vec![0.0f32; n];
    decode_slice(bytes, info.dtype, &mut out);
    Ok((info.dims.clone(), out))
}

/// Decode a contiguous slice of GGML-typed elements into `f32`.
pub fn decode_slice(bytes: &[u8], dtype: GgmlType, out: &mut [f32]) {
    match dtype {
        GgmlType::F32 => {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlType::F16 => {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *dst = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *dst = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        GgmlType::Q8_0 => {
            // Each block of 32 elements = 2-byte f16 scale + 32 signed i8 quants.
            for (dst_block, block) in out.chunks_exact_mut(32).zip(bytes.chunks_exact(34)) {
                let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
                for i in 0..32 {
                    dst_block[i] = scale * (block[2 + i] as i8 as f32);
                }
            }
        }
        other => panic!("CPU dequantize_row does not support GgmlType {:?}", other),
    }
}

/// Dot product of a GGML-typed row against an `f32` vector, accumulating in `f32`.
#[inline]
pub fn dot_typed_f32(row_bytes: &[u8], dtype: GgmlType, x: &[f32]) -> f32 {
    match dtype {
        GgmlType::F32 => {
            let mut sum = 0.0f32;
            for (chunk, &xv) in row_bytes.chunks_exact(4).zip(x.iter()) {
                let w = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                sum += w * xv;
            }
            sum
        }
        GgmlType::F16 => {
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            let mut sum2 = 0.0f32;
            let mut sum3 = 0.0f32;
            let n = x.len();
            let mut i = 0;
            while i + 4 <= n {
                let b = i * 2;
                let w0 = f16::from_le_bytes([row_bytes[b], row_bytes[b + 1]]).to_f32();
                let w1 = f16::from_le_bytes([row_bytes[b + 2], row_bytes[b + 3]]).to_f32();
                let w2 = f16::from_le_bytes([row_bytes[b + 4], row_bytes[b + 5]]).to_f32();
                let w3 = f16::from_le_bytes([row_bytes[b + 6], row_bytes[b + 7]]).to_f32();
                sum0 += w0 * x[i];
                sum1 += w1 * x[i + 1];
                sum2 += w2 * x[i + 2];
                sum3 += w3 * x[i + 3];
                i += 4;
            }
            let mut sum = (sum0 + sum1) + (sum2 + sum3);
            while i < n {
                let b = i * 2;
                let w = f16::from_le_bytes([row_bytes[b], row_bytes[b + 1]]).to_f32();
                sum += w * x[i];
                i += 1;
            }
            sum
        }
        GgmlType::BF16 => {
            let mut sum = 0.0f32;
            for (chunk, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
                let w = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                sum += w * xv;
            }
            sum
        }
        GgmlType::Q8_0 => {
            let mut sum = 0.0f32;
            for (block, x_block) in row_bytes.chunks_exact(34).zip(x.chunks_exact(32)) {
                let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
                let mut block_sum = 0.0f32;
                for i in 0..32 {
                    block_sum += (block[2 + i] as i8 as f32) * x_block[i];
                }
                sum += scale * block_sum;
            }
            sum
        }
        other => panic!("CPU dequantize_row does not support GgmlType {:?}", other),
    }
}
