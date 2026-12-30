//! Slow, readable CPU reference quantization for NanoChonk (NemoChonk) weights.
//!
//! This module favours clarity over speed: no SIMD, no `unsafe`, and no
//! precomputed transformation of the packed GGML blocks.  It is intended as
//! the scalar correctness reference for the quantized matmuls.
//!
//! Supported GGML types:
//!
//! | GGML type | block elems | block bytes |
//! |-----------|-------------|-------------|
//! | F32, F16, BF16 | 1 | 4, 2, 2 |
//! | Q8_0 | 32 | 34 |
//! | Q4_K | 256 | 144 |
//! | IQ1_S | 256 | 50 |
//! | IQ1_M | 256 | 56 |
//! | IQ2_XXS | 256 | 66 |
//! | IQ2_XS | 256 | 74 |
//! | IQ2_S | 256 | 82 |
//! | IQ3_XXS | 256 | 98 |
//! | IQ3_S | 256 | 110 |
//! | IQ4_XS | 256 | 136 |
//!
//! Free-standing rows (`F32`, `F16`, `BF16`) have a block size of one element.
//! Block sizes and byte sizes are taken from [`GgmlType`] itself, so `row_bytes`
//! always agrees with the GGUF tensor sizing in `src/gguf.rs`.
//!
//! # Q8_0 and Q8_K activation formats
//!
//! A Q8_0 block holds 32 signed 8-bit values and an f16 block scale.
//! [`quantize_q8_0`] follows llama.cpp's `quantize_row_q8_0_ref`:
//! `amax = max |x[j]|`, `d = amax / 127`, `id = 1 / d` (or 0 for a zero
//! block), `qs[j] = roundf(x[j] * id)` (round half away from zero), and the
//! stored `d` is rounded to f16 exactly as llama.cpp stores it in `ggml_half`.
//! [`dot_row_q8_0`] is the Q8_0 x Q8_0 dot: each 32-element product sum is
//! integer, then multiplied by `f16(weight d) * f16(activation d)`, and the
//! 32-element groups are accumulated in f32 in order.
//!
//! A Q8_K block holds 256 signed 8-bit values and one f32 block scale.
//! [`quantize_q8k`] follows llama.cpp's `quantize_row_q8_K_ref`:
//!
//! 1. Pick the element with the largest absolute value; ties keep the first
//!    element (the scan uses a strict `>` comparison).  The *signed* value
//!    `max` is kept, not just its magnitude.
//! 2. If every element is zero, emit `d = 0` and an all-zero `qs`.
//! 3. Otherwise `iscale = -127 / max`, `q[j] = nearest_int(iscale * x[j])`
//!    clamped to 127 (and, harmlessly, to -127), and `d = 1 / iscale`.
//!
//! `nearest_int` is round-to-nearest with ties to even, matching llama.cpp's
//! `nearest_int` (the `1.5 * 2^23` magic-add trick) over the range it accepts;
//! Rust's `f32::round_ties_even` has the same result for the small values seen
//! here.  The Q8_K block's `bsums` field from llama.cpp is not part of this
//! module's public block: `dot_row_q8k` computes any partial sums it needs
//! directly from `qs`.
//!
//! # Dot-product accumulation order
//!
//! [`dot_row_f32`] dequantizes the whole weight row to f32 and then adds
//! `w[j] * x[j]` in increasing column order with a single f32 accumulator.
//!
//! [`dot_row_q8k`] has two paths, both deterministic:
//!
//! * `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`: the
//!   products inside each 256-element block are formed as **integers**,
//!   grouped by the format's 32-weight scale group, and reduced to one integer
//!   sum per block.  That block sum is multiplied by the block's weight scale,
//!   the Q8_K input scale `xq.d`, and the format's constant factor (`1/8` for
//!   IQ2_*, `1/4` for IQ3_XXS, none for IQ3_S, IQ1_S and IQ1_M).  Blocks are
//!   accumulated in f32 in increasing block order, and the constant factor is
//!   applied once at the end, like llama.cpp's scalar
//!   `ggml_vec_dot_*_q8_K_generic`.  For IQ1_S and IQ1_M the ternary grid is
//!   split into its grid term and its `delta` term (both integer sums, with
//!   the `delta` sum completed by `0.125 * sum(q8)` per 32-weight group).
//! * `IQ4_XS`: each 32-weight group forms an integer sum and adds its scaled
//!   contribution directly to the row's single f32 accumulator in group order
//!   (there is no separate per-block f32 sum), matching llama.cpp's generic
//!   kernel.
//! * `Q4_K`: products are integer with the 6-bit group scales, accumulated in
//!   eight integer lanes; the group minima are applied as an integer min term
//!   over the Q8_K 16-value partial sums.  This follows llama.cpp's
//!   eight-lane generic kernel, including adding the lane sums in lane order
//!   after the block loop.
//! * The remaining types (`F32`, `F16`, `BF16`, `Q8_0`): the weight row is
//!   dequantized to f32, each Q8_K input value is formed as `xq.d * qs[j]`,
//!   and the products are added in increasing column order with a single f32
//!   accumulator.  (Q8_0 weights normally use [`dot_row_q8_0`] instead.)
//!
//! I-quant lookup tables live in `quant_tables.rs`; their numeric contents come
//! from this repository's `hip/quant_tables.h`, which takes them from llama.cpp
//! `ggml/src/ggml-common.h` (MIT License, see `THIRD_PARTY.md`).  The scalar
//! dequantization formulas mirror `dequant_block_emit` in
//! `hip/quant_matmul.hip` and llama.cpp's `dequantize_row_*` functions.

use crate::gguf::GgmlType;

#[path = "quant_tables.rs"]
mod quant_tables;

pub(crate) use quant_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
};
use quant_tables::KVALUES_IQ4NL;

/// Number of elements in one K-quant (and Q8_K) super-block.
pub const QK_K: usize = 256;

/// Number of elements in one Q8_0 block.
const QK8_0: usize = 32;

/// One 256-element Q8_K activation block.
///
/// `d` is the block scale and `qs[j]` are the signed 8-bit values; the
/// dequantized value is `d * qs[j] as f32`.  llama.cpp also stores sixteen
/// `bsums` partial sums in this block type; they are omitted here because the
/// dot products in this module can derive them from `qs` when needed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q8KBlock {
    pub d: f32,
    pub qs: [i8; QK_K],
}

/// One 32-element Q8_0 activation block.
///
/// `d` is the activation scale already rounded to f16 and widened back to
/// f32, because llama.cpp stores the block scale as `ggml_half`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q8_0Block {
    pub d: f32,
    pub qs: [i8; 32],
}

/// The GGML types this module knows how to decode.
fn is_supported(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::IQ1S
            | GgmlType::IQ1M
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ3XXS
            | GgmlType::IQ3S
            | GgmlType::IQ4XS
            | GgmlType::MXFP4
    )
}

fn check_supported(dtype: GgmlType) -> Result<(), String> {
    if is_supported(dtype) {
        Ok(())
    } else {
        Err(format!("unsupported quantization type {dtype:?}"))
    }
}

/// Byte length of one row of `cols` elements stored as `dtype`.
///
/// The row length must be a multiple of the dtype's GGML block size.  The
/// block element and byte sizes are read from [`GgmlType::block_size`] and
/// [`GgmlType::type_size_bytes`].
pub fn row_bytes(dtype: GgmlType, cols: usize) -> Result<usize, String> {
    check_supported(dtype)?;
    let block = dtype.block_size();
    if cols % block != 0 {
        return Err(format!(
            "row length {cols} is not a multiple of the {dtype:?} block size {block}"
        ));
    }
    let blocks = cols / block;
    blocks
        .checked_mul(dtype.type_size_bytes())
        .ok_or_else(|| format!("row byte size overflow for {cols} {dtype:?} elements"))
}

/// Dequantize one packed row of `out.len()` elements into `out`.
///
/// `bytes` must be exactly one row long (`row_bytes(dtype, out.len())`).
pub fn dequantize_row(dtype: GgmlType, bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    let cols = out.len();
    let expected = row_bytes(dtype, cols)?;
    if bytes.len() != expected {
        return Err(format!(
            "row of {cols} {dtype:?} elements needs {expected} bytes, got {}",
            bytes.len()
        ));
    }

    let block = dtype.block_size();
    let block_bytes = dtype.type_size_bytes();
    let blocks = cols / block;
    let mut tmp = [0.0f32; QK_K];
    for i in 0..blocks {
        let packed = &bytes[i * block_bytes..(i + 1) * block_bytes];
        let slot = &mut tmp[..block];
        dequantize_block(dtype, packed, slot)?;
        out[i * block..(i + 1) * block].copy_from_slice(slot);
    }
    Ok(())
}

/// Quantize `x` to Q8_K blocks, 256 elements per block.
///
/// `x.len()` must be a multiple of [`QK_K`].  See the module documentation for
/// the exact quantizer rules.
pub fn quantize_q8k(x: &[f32]) -> Result<Vec<Q8KBlock>, String> {
    if x.len() % QK_K != 0 {
        return Err(format!(
            "input length {} is not a multiple of QK_K = {QK_K}",
            x.len()
        ));
    }
    let mut blocks = Vec::with_capacity(x.len() / QK_K);
    for chunk in x.chunks_exact(QK_K) {
        blocks.push(quantize_q8k_block(chunk));
    }
    Ok(blocks)
}

fn quantize_q8k_block(x: &[f32]) -> Q8KBlock {
    // Signed maximum selection: scan with strict `>`, keeping the first
    // element on an absolute-value tie, exactly like llama.cpp.
    let mut max = 0.0f32;
    let mut amax = 0.0f32;
    for &v in x {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    if amax == 0.0 {
        return Q8KBlock {
            d: 0.0,
            qs: [0; QK_K],
        };
    }

    let iscale = -127.0f32 / max;
    let mut qs = [0i8; QK_K];
    for (q, &v) in qs.iter_mut().zip(x) {
        let rounded = nearest_int(iscale * v);
        *q = rounded.clamp(-127, 127) as i8;
    }
    Q8KBlock {
        d: 1.0f32 / iscale,
        qs,
    }
}

/// Round to the nearest integer, ties to even.
///
/// This matches llama.cpp's `nearest_int` for the arguments used here (the
/// scaled inputs are bounded by roughly 127 in magnitude).  llama.cpp evaluates
/// the same rounding by adding `1.5 * 2^23` and masking the mantissa; Rust's
/// `round_ties_even` implements the same rule directly.
fn nearest_int(v: f32) -> i32 {
    v.round_ties_even() as i32
}

/// Quantize `x` to Q8_0 blocks, 32 elements per block.
///
/// `x.len()` must be a multiple of 32.  This follows llama.cpp's
/// `quantize_row_q8_0_ref`: the block scale is `amax / 127` (zero for an
/// all-zero block), the reciprocal used for the codes comes from that
/// unrounded scale, `qs[j] = roundf(x[j] * id)` rounds halves away from zero,
/// and the stored `d` is rounded to f16.  See the module documentation.
pub fn quantize_q8_0(x: &[f32]) -> Result<Vec<Q8_0Block>, String> {
    if x.len() % QK8_0 != 0 {
        return Err(format!(
            "input length {} is not a multiple of QK8_0 = {QK8_0}",
            x.len()
        ));
    }
    let mut blocks = Vec::with_capacity(x.len() / QK8_0);
    for chunk in x.chunks_exact(QK8_0) {
        blocks.push(quantize_q8_0_block(chunk));
    }
    Ok(blocks)
}

fn quantize_q8_0_block(x: &[f32]) -> Q8_0Block {
    let mut amax = 0.0f32;
    for &v in x {
        amax = amax.max(v.abs());
    }
    let d = amax / 127.0f32;
    let id = if d != 0.0 { 1.0f32 / d } else { 0.0 };
    let mut qs = [0i8; QK8_0];
    for (q, &v) in qs.iter_mut().zip(x) {
        *q = (v * id).round() as i8;
    }
    Q8_0Block {
        d: f16_to_f32(f32_to_f16(d)),
        qs,
    }
}

/// Dot product of a Q8_0 weight row with a Q8_0 activation row.
///
/// Only `dtype == GgmlType::Q8_0` is accepted.  Each 32-element block forms an
/// integer product sum and scales it by `f16(weight d) * activation d`; the
/// block contributions are accumulated in f32 in increasing block order,
/// matching llama.cpp's `ggml_vec_dot_q8_0_q8_0_generic`.
pub fn dot_row_q8_0(dtype: GgmlType, row_bytes: &[u8], xq: &[Q8_0Block]) -> Result<f32, String> {
    if dtype != GgmlType::Q8_0 {
        return Err(format!(
            "dot_row_q8_0 requires Q8_0 weights, got {dtype:?}"
        ));
    }
    let cols = xq
        .len()
        .checked_mul(QK8_0)
        .ok_or_else(|| "column count overflow".to_string())?;
    let expected = self::row_bytes(dtype, cols)?;
    if row_bytes.len() != expected {
        return Err(format!(
            "row of {cols} {dtype:?} elements needs {expected} bytes, got {}",
            row_bytes.len()
        ));
    }

    let block_bytes = dtype.type_size_bytes();
    let mut sumf = 0.0f32;
    for (ib, xb) in xq.iter().enumerate() {
        let b = &row_bytes[ib * block_bytes..(ib + 1) * block_bytes];
        let dw = f16_to_f32(rd_u16(b, 0));
        let mut sumi = 0i32;
        for j in 0..QK8_0 {
            sumi += (b[2 + j] as i8) as i32 * xb.qs[j] as i32;
        }
        sumf += sumi as f32 * (dw * xb.d);
    }
    Ok(sumf)
}

/// Dot product of one packed weight row with an f32 vector.
///
/// The row is dequantized to f32 first, then products are accumulated in
/// increasing column order.
pub fn dot_row_f32(dtype: GgmlType, row_bytes: &[u8], x: &[f32]) -> Result<f32, String> {
    let cols = x.len();
    let expected = self::row_bytes(dtype, cols)?;
    if row_bytes.len() != expected {
        return Err(format!(
            "row of {cols} {dtype:?} elements needs {expected} bytes, got {}",
            row_bytes.len()
        ));
    }

    let mut w = vec![0.0f32; cols];
    dequantize_row(dtype, row_bytes, &mut w)?;
    let mut acc = 0.0f32;
    for (wi, xi) in w.iter().zip(x.iter()) {
        acc += *wi * *xi;
    }
    Ok(acc)
}

/// Dot product of one packed weight row with a Q8_K activation row.
///
/// The activation row length is `xq.len() * QK_K`; the packed row must be
/// `row_bytes(dtype, cols)` bytes.  Q4_K and all I-quant types use per-block
/// integer sums; the remaining types dequantize to f32 first.  See the module
/// documentation for the exact accumulation order.
pub fn dot_row_q8k(dtype: GgmlType, row_bytes: &[u8], xq: &[Q8KBlock]) -> Result<f32, String> {
    let cols = xq
        .len()
        .checked_mul(QK_K)
        .ok_or_else(|| "column count overflow".to_string())?;
    let expected = self::row_bytes(dtype, cols)?;
    if row_bytes.len() != expected {
        return Err(format!(
            "row of {cols} {dtype:?} elements needs {expected} bytes, got {}",
            row_bytes.len()
        ));
    }

    if dtype == GgmlType::Q4K {
        return Ok(dot_row_q4k_q8k(row_bytes, xq));
    }
    if let Some(sum) = dot_row_q8k_integer(dtype, row_bytes, xq) {
        return Ok(sum);
    }
    dot_row_q8k_f32(dtype, row_bytes, xq)
}

/// Integer-block dot for the I-quant types.
///
/// Returns `None` for types that use the f32 fallback.  Each `dot_block_*`
/// function returns the block's contribution before the format's constant
/// factor, mirroring llama.cpp's `ggml_vec_dot_*_q8_K_generic`.
fn dot_row_q8k_integer(dtype: GgmlType, row_bytes: &[u8], xq: &[Q8KBlock]) -> Option<f32> {
    let block_bytes = dtype.type_size_bytes();
    let mut acc = 0.0f32;
    match dtype {
        GgmlType::IQ2XXS => {
            for (ib, xb) in xq.iter().enumerate() {
                let b = &row_bytes[ib * block_bytes..(ib + 1) * block_bytes];
                acc += dot_block_iq2xxs(b, &xb.qs, xb.d);
            }
            Some(acc * 0.125)
        }
        GgmlType::IQ2XS => {
            for (ib, xb) in xq.iter().enumerate() {
                let b = &row_bytes[ib * block_bytes..(ib + 1) * block_bytes];
                acc += dot_block_iq2xs(b, &xb.qs, xb.d);
            }
            Some(acc * 0.125)
        }
        GgmlType::IQ2S => {
            for (ib, xb) in xq.iter().enumerate() {
                let b = &row_bytes[ib * block_bytes..(ib + 1) * block_bytes];
                acc += dot_block_iq2s(b, &xb.qs, xb.d);
            }
            Some(acc * 0.125)
        }
        GgmlType::IQ3XXS => {
            for (ib, xb) in xq.iter().enumerate() {
                let b = &row_bytes[ib * block_bytes..(ib + 1) * block_bytes];
                acc += dot_block_iq3xxs(b, &xb.qs, xb.d);
            }
            Some(acc * 0.25)
        }
        GgmlType::IQ3S => {
            for (ib, xb) in xq.iter().enumerate() {
                let b = &row_bytes[ib * block_bytes..(ib + 1) * block_bytes];
                acc += dot_block_iq3s(b, &xb.qs, xb.d);
            }
            Some(acc)
        }
        GgmlType::IQ1M => {
            for (ib, xb) in xq.iter().enumerate() {
                let b = &row_bytes[ib * block_bytes..(ib + 1) * block_bytes];
                acc += dot_block_iq1m(b, &xb.qs, xb.d);
            }
            Some(acc)
        }
        GgmlType::IQ1S => {
            for (ib, xb) in xq.iter().enumerate() {
                let b = &row_bytes[ib * block_bytes..(ib + 1) * block_bytes];
                acc += dot_block_iq1s(b, &xb.qs, xb.d);
            }
            Some(acc)
        }
        GgmlType::IQ4XS => {
            for (ib, xb) in xq.iter().enumerate() {
                let b = &row_bytes[ib * block_bytes..(ib + 1) * block_bytes];
                // IQ4_XS accumulates each 32-weight group directly into the
                // row's single f32 accumulator, like llama.cpp's generic
                // kernel (it does not form a separate per-block f32 sum).
                dot_block_iq4xs(b, &xb.qs, xb.d, &mut acc);
            }
            Some(acc)
        }
        _ => None,
    }
}

/// f32 fallback for `dot_row_q8k`: dequantize the weights and multiply by the
/// dequantized Q8_K input, accumulating in increasing column order.
fn dot_row_q8k_f32(dtype: GgmlType, row_bytes: &[u8], xq: &[Q8KBlock]) -> Result<f32, String> {
    let cols = xq.len() * QK_K;
    let mut w = vec![0.0f32; cols];
    dequantize_row(dtype, row_bytes, &mut w)?;

    let mut acc = 0.0f32;
    for (ib, xb) in xq.iter().enumerate() {
        let base = ib * QK_K;
        for j in 0..QK_K {
            // Form the dequantized input value first, then the f32 product.
            let xv = xb.d * xb.qs[j] as f32;
            acc += w[base + j] * xv;
        }
    }
    Ok(acc)
}

// ---------------------------------------------------------------------------
// Primitive readers and conversions
// ---------------------------------------------------------------------------

fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert an IEEE 754 binary16 bit pattern to f32.
///
/// Subnormals, infinities and NaNs are handled explicitly.  The project has
/// no dependency that exposes an f16 conversion, so both directions are done
/// by hand.
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = (bits >> 10) & 0x1f;
    let mant = (bits & 0x3ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half: shift the mantissa up until the implicit bit appears.
        let mut m = mant;
        let mut e: i32 = -14;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
    } else if exp == 0x1f {
        // Infinity or NaN: preserve a non-zero mantissa as a NaN payload.
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp as u32 + 112) << 23) | (mant << 13))
    }
}

/// Convert f32 to an IEEE 754 binary16 bit pattern, rounding to nearest with
/// ties to even.
///
/// This matches `GGML_FP32_TO_FP16` for the finite non-negative scales used by
/// Q8_0; overflow becomes infinity and tiny values become signed zero.
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00; // infinity
        }
        // Keep a non-zero payload so the result is a NaN.
        let payload = (mant >> 13) as u16;
        return sign | 0x7c00 | payload.max(1);
    }

    // f16 unbiased exponent, biased by 15.
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign; // rounds to signed zero
        }
        // Subnormal f16: shift the implicit-one 24-bit mantissa right.
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let mut h = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (h & 1) != 0) {
            h += 1; // may carry into the smallest normal exponent
        }
        return sign | (h as u16);
    }

    let mut h = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1;
    }
    if h >= 0x7c00 {
        return sign | 0x7c00;
    }
    sign | (h as u16)
}

fn signed(v: u32, signs: u8, bit: usize) -> i32 {
    let magnitude = v as i32;
    if signs & (1u8 << bit) != 0 {
        -magnitude
    } else {
        magnitude
    }
}

// ---------------------------------------------------------------------------
// Block dequantization
// ---------------------------------------------------------------------------

fn dequantize_block(dtype: GgmlType, b: &[u8], out: &mut [f32]) -> Result<(), String> {
    match dtype {
        GgmlType::F32 => out[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        GgmlType::F16 => out[0] = f16_to_f32(rd_u16(b, 0)),
        GgmlType::BF16 => out[0] = bf16_to_f32(rd_u16(b, 0)),
        GgmlType::Q8_0 => dequantize_q8_0(b, out),
        GgmlType::Q4K => dequantize_q4k(b, out),
        GgmlType::IQ1S => dequantize_iq1s(b, out),
        GgmlType::IQ1M => dequantize_iq1m(b, out),
        GgmlType::IQ2XXS => dequantize_iq2xxs(b, out),
        GgmlType::IQ2XS => dequantize_iq2xs(b, out),
        GgmlType::IQ2S => dequantize_iq2s(b, out),
        GgmlType::IQ3XXS => dequantize_iq3xxs(b, out),
        GgmlType::IQ3S => dequantize_iq3s(b, out),
        GgmlType::IQ4XS => dequantize_iq4xs(b, out),
        GgmlType::MXFP4 => dequantize_mxfp4(b, out),
        _ => return Err(format!("unsupported quantization type {dtype:?}")),
    }
    Ok(())
}

/// MXFP4: `[u8 e8m0 scale][16 bytes of 4-bit E2M1 values]`.
///
/// The low nibble holds elements `j` and the high nibble holds `j + 16`;
/// the table is doubled E2M1 and the E8M0 conversion is the half scale used
/// by llama.cpp, so `value = table[nibble] * scale`.
fn dequantize_mxfp4(b: &[u8], out: &mut [f32]) {
    const TABLE: [f32; 16] = [
        0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0,
        -12.0,
    ];
    let e = b[0];
    let bits: u32 = if e < 2 {
        0x0020_0000u32 << e
    } else {
        ((e - 1) as u32) << 23
    };
    let d = f32::from_bits(bits);
    for j in 0..16 {
        out[j] = TABLE[(b[1 + j] & 0x0f) as usize] * d;
        out[16 + j] = TABLE[(b[1 + j] >> 4) as usize] * d;
    }
}

/// Q8_0: `[f16 d][i8 qs; 32]`, value = `d * qs[j]`.
fn dequantize_q8_0(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    for j in 0..32 {
        out[j] = (b[2 + j] as i8) as f32 * d;
    }
}

/// Q4_K packed 6-bit (d, m) scale/min pair for one 32-weight group.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Q4_K: `[f16 d][f16 m][6-bit scales; 12][nibbles; 128]`.
///
/// Each 64-element chunk uses two scale/min pairs: the low nibbles are the
/// first 32 values and the high nibbles the next 32 values.
fn dequantize_q4k(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    let mn = f16_to_f32(rd_u16(b, 2));
    let sc = &b[4..16];
    let q = &b[16..144];

    for chunk in 0..4 {
        let (s0, m0) = scale_min_k4(2 * chunk, sc);
        let (s1, m1) = scale_min_k4(2 * chunk + 1, sc);
        let d0 = d * s0 as f32;
        let m0f = mn * m0 as f32;
        let d1 = d * s1 as f32;
        let m1f = mn * m1 as f32;
        let base = chunk * 64;
        let qbase = chunk * 32;
        for l in 0..32 {
            out[base + l] = d0 * (q[qbase + l] & 15) as f32 - m0f;
            out[base + 32 + l] = d1 * (q[qbase + l] >> 4) as f32 - m1f;
        }
    }
}

/// IQ1_S: `[f16 d][qs; 32][u16 qh; 8]`.
///
/// Each 32-weight group has a scale and a delta sign packed into its `u16 qh`;
/// four 8-value ternary grid groups are indexed by one byte of `qs` plus three
/// bits of `qh`.
fn dequantize_iq1s(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    for ib in 0..8 {
        let qh = rd_u16(b, 34 + 2 * ib);
        let dl = d * ((2 * ((qh >> 12) & 7) + 1) as f32);
        let delta = if qh & 0x8000 != 0 { -0.125f32 } else { 0.125f32 };
        for l in 0..4 {
            let gidx = (b[2 + 4 * ib + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
            let g = IQ1S_GRID[gidx];
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as u8 as i8;
                out[ib * 32 + l * 8 + j] = dl * (gv as f32 + delta);
            }
        }
    }
}

/// IQ1_M: `[qs; 32][qh; 16][u16 scales; 4]`.
///
/// The four scale words hold one 16-bit f16 block scale in their high nibbles
/// and eight 3-bit group scales.  There is no separate `d` field.
fn dequantize_iq1m(b: &[u8], out: &mut [f32]) {
    let sc = [
        rd_u16(b, 48),
        rd_u16(b, 50),
        rd_u16(b, 52),
        rd_u16(b, 54),
    ];
    let s16 = (sc[0] >> 12)
        | ((sc[1] >> 8) & 0x00f0)
        | ((sc[2] >> 4) & 0x0f00)
        | (sc[3] & 0xf000);
    let d = f16_to_f32(s16);

    for ib in 0..8 {
        let scv = sc[ib >> 1];
        let sh = 6 * (ib & 1);
        let dl1 = d * ((2 * ((scv >> sh) & 7) + 1) as f32);
        let dl2 = d * ((2 * ((scv >> (sh + 3)) & 7) + 1) as f32);
        let qh0 = b[32 + 2 * ib];
        let qh1 = b[32 + 2 * ib + 1];
        let qs = &b[4 * ib..4 * ib + 4];
        let idx = [
            qs[0] as u16 | ((qh0 & 0x07) as u16) << 8,
            qs[1] as u16 | (((qh0 >> 4) & 0x07) as u16) << 8,
            qs[2] as u16 | ((qh1 & 0x07) as u16) << 8,
            qs[3] as u16 | (((qh1 >> 4) & 0x07) as u16) << 8,
        ];
        let delta = [
            if qh0 & 0x08 != 0 { -0.125f32 } else { 0.125f32 },
            if qh0 & 0x80 != 0 { -0.125f32 } else { 0.125f32 },
            if qh1 & 0x08 != 0 { -0.125f32 } else { 0.125f32 },
            if qh1 & 0x80 != 0 { -0.125f32 } else { 0.125f32 },
        ];
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let g = IQ1S_GRID[idx[l] as usize];
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as u8 as i8;
                out[ib * 32 + l * 8 + j] = dl * (gv as f32 + delta[l]);
            }
        }
    }
}

/// IQ2_XXS: `[f16 d][qs; 64]`, two little-endian `u32` per 32-weight group.
///
/// The first word holds four 8-bit grid indices, the second holds four 7-bit
/// sign selectors and a 4-bit scale index in its top nibble.
fn dequantize_iq2xxs(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    for ib32 in 0..8 {
        let off = 2 + 8 * ib32;
        let aux0 = rd_u32(b, off);
        let aux1 = rd_u32(b, off + 4);
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let g = IQ2XXS_GRID[((aux0 >> (8 * l)) & 0xff) as usize];
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as u8;
                let sgn = if signs & (1 << j) != 0 { -1.0f32 } else { 1.0f32 };
                out[ib32 * 32 + l * 8 + j] = db * gv as f32 * sgn;
            }
        }
    }
}

/// IQ2_XS: `[f16 d][u16 qs; 32][scales; 8]`.
///
/// Each `u16` packs a 9-bit grid index and a 7-bit sign selector; each scale
/// byte holds two 4-bit scales (one for the first two groups of 8 values and
/// one for the last two).
fn dequantize_iq2xs(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    for ib32 in 0..8 {
        let sc = b[66 + ib32];
        let db0 = d * (0.5 + (sc & 15) as f32) * 0.25;
        let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
        for l in 0..4 {
            let q = rd_u16(b, 2 + 2 * (4 * ib32 + l));
            let g = IQ2XS_GRID[(q & 511) as usize];
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            let db = if l < 2 { db0 } else { db1 };
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as u8;
                let sgn = if signs & (1 << j) != 0 { -1.0f32 } else { 1.0f32 };
                out[ib32 * 32 + l * 8 + j] = db * gv as f32 * sgn;
            }
        }
    }
}

/// IQ2_S: `[f16 d][qs; 64][qh; 8][scales; 8]`.
///
/// The first 32 bytes of `qs` are 2-bit indices, the next 32 bytes are sign
/// bytes, and `qh` supplies two extra index bits per group.
fn dequantize_iq2s(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    for ib32 in 0..8 {
        let sc = b[74 + ib32];
        let db0 = d * (0.5 + (sc & 15) as f32) * 0.25;
        let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
        let qh = b[66 + ib32];
        for l in 0..4 {
            let gidx = (b[2 + 4 * ib32 + l] as u32) | ((qh as u32) << (8 - 2 * l)) & 0x300;
            let g = IQ2S_GRID[gidx as usize];
            let signs = b[34 + 4 * ib32 + l];
            let dl = if l < 2 { db0 } else { db1 };
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as u8;
                let sgn = if signs & (1 << j) != 0 { -1.0f32 } else { 1.0f32 };
                out[ib32 * 32 + l * 8 + j] = dl * gv as f32 * sgn;
            }
        }
    }
}

/// IQ3_XXS: `[f16 d][qs; 64][u32 scales/signs; 8]`.
///
/// Each 32-weight group stores eight 4-value grid indices in `qs`, and one
/// `u32` with four 7-bit sign selectors plus a 4-bit scale index.
fn dequantize_iq3xxs(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    for ib32 in 0..8 {
        let aux = rd_u32(b, 66 + 4 * ib32);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[b[2 + 8 * ib32 + 2 * l] as usize];
            let g2 = IQ3XXS_GRID[b[2 + 8 * ib32 + 2 * l + 1] as usize];
            for j in 0..4 {
                let v1 = ((g1 >> (8 * j)) & 0xff) as u8;
                let s1 = if signs & (1 << j) != 0 { -1.0f32 } else { 1.0f32 };
                out[ib32 * 32 + l * 8 + j] = db * v1 as f32 * s1;

                let v2 = ((g2 >> (8 * j)) & 0xff) as u8;
                let s2 = if signs & (1 << (j + 4)) != 0 { -1.0f32 } else { 1.0f32 };
                out[ib32 * 32 + l * 8 + j + 4] = db * v2 as f32 * s2;
            }
        }
    }
}

/// IQ3_S: `[f16 d][qs; 64][qh; 8][signs; 32][scales; 4]`.
///
/// Two consecutive 32-weight groups share one scale byte and use two `qh`
/// bytes; the eight 4-value grid indices per group come from `qs` plus one
/// high index bit from `qh`.
fn dequantize_iq3s(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    for pair in 0..4 {
        let sc = b[106 + pair];
        let db1 = d * ((1 + 2 * (sc & 15)) as f32);
        let db2 = d * ((1 + 2 * (sc >> 4)) as f32);
        for half in 0..2 {
            let db = if half == 0 { db1 } else { db2 };
            let qh = b[66 + 2 * pair + half];
            let qs_off = 2 + 16 * pair + 8 * half;
            let signs_off = 74 + 8 * pair + 4 * half;
            let out_off = 64 * pair + 32 * half;
            for l in 0..4 {
                let signs = b[signs_off + l];
                let g1_idx =
                    (b[qs_off + 2 * l] as u32) | (((qh as u32) << (8 - 2 * l)) & 256);
                let g2_idx =
                    (b[qs_off + 2 * l + 1] as u32) | (((qh as u32) << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[g1_idx as usize];
                let g2 = IQ3S_GRID[g2_idx as usize];
                for j in 0..4 {
                    let v1 = ((g1 >> (8 * j)) & 0xff) as u8;
                    let s1 = if signs & (1 << j) != 0 { -1.0f32 } else { 1.0f32 };
                    out[out_off + l * 8 + j] = db * v1 as f32 * s1;

                    let v2 = ((g2 >> (8 * j)) & 0xff) as u8;
                    let s2 = if signs & (1 << (j + 4)) != 0 { -1.0f32 } else { 1.0f32 };
                    out[out_off + l * 8 + j + 4] = db * v2 as f32 * s2;
                }
            }
        }
    }
}

/// IQ4_XS: `[f16 d][u16 scales_h; 1][scales_l; 4][nibbles; 128]`.
///
/// Each 32-weight group has a 6-bit signed scale (`ls - 32`) assembled from
/// the two high bits in `scales_h` and four low bits in `scales_l`.  The
/// nibbles index the signed [`KVALUES_IQ4NL`] table.
fn dequantize_iq4xs(b: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    let sh = rd_u16(b, 2);
    let sl = &b[4..8];
    let qs = &b[8..136];
    for ib in 0..8 {
        let ls = (((sl[ib >> 1] >> (4 * (ib & 1))) & 15) as i32)
            | ((((sh >> (2 * ib)) & 3) as i32) << 4);
        let dl = d * ((ls - 32) as f32);
        for j in 0..16 {
            out[ib * 32 + j] = dl * KVALUES_IQ4NL[(qs[ib * 16 + j] & 15) as usize] as f32;
            out[ib * 32 + j + 16] = dl * KVALUES_IQ4NL[(qs[ib * 16 + j] >> 4) as usize] as f32;
        }
    }
}

// ---------------------------------------------------------------------------
// Integer-block dots for IQ expert types
// ---------------------------------------------------------------------------

/// IQ2_XXS block contribution: `sum over groups (grid . q8) * group_scale`,
/// then `d_w * d_x`.  The constant 1/8 factor is applied in the caller.
fn dot_block_iq2xxs(b: &[u8], q8: &[i8; QK_K], dx: f32) -> f32 {
    let dw = f16_to_f32(rd_u16(b, 0));
    let d = dw * dx;
    let mut bsum = 0i32;
    for ib32 in 0..8 {
        let off = 2 + 8 * ib32;
        let aux0 = rd_u32(b, off);
        let aux1 = rd_u32(b, off + 4);
        let ls = (2 * (aux1 >> 28) + 1) as i32;
        let mut sumi = 0i32;
        for l in 0..4 {
            let g = IQ2XXS_GRID[((aux0 >> (8 * l)) & 0xff) as usize];
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            let base = ib32 * 32 + l * 8;
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as u32;
                sumi += signed(gv, signs, j) * q8[base + j] as i32;
            }
        }
        bsum += sumi * ls;
    }
    d * bsum as f32
}

/// IQ2_XS block contribution; constant 1/8 applied in the caller.
fn dot_block_iq2xs(b: &[u8], q8: &[i8; QK_K], dx: f32) -> f32 {
    let dw = f16_to_f32(rd_u16(b, 0));
    let d = dw * dx;
    let mut bsum = 0i32;
    for ib32 in 0..8 {
        let sc = b[66 + ib32];
        let ls1 = (2 * (sc & 15) + 1) as i32;
        let ls2 = (2 * (sc >> 4) + 1) as i32;
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        for l in 0..4 {
            let q = rd_u16(b, 2 + 2 * (4 * ib32 + l));
            let g = IQ2XS_GRID[(q & 511) as usize];
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            let base = ib32 * 32 + l * 8;
            let mut sumi = 0i32;
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as u32;
                sumi += signed(gv, signs, j) * q8[base + j] as i32;
            }
            if l < 2 {
                sumi1 += sumi;
            } else {
                sumi2 += sumi;
            }
        }
        bsum += ls1 * sumi1 + ls2 * sumi2;
    }
    d * bsum as f32
}

/// IQ2_S block contribution; constant 1/8 applied in the caller.
fn dot_block_iq2s(b: &[u8], q8: &[i8; QK_K], dx: f32) -> f32 {
    let dw = f16_to_f32(rd_u16(b, 0));
    let d = dw * dx;
    let mut bsum = 0i32;
    for ib32 in 0..8 {
        let sc = b[74 + ib32];
        let ls1 = (1 + 2 * (sc & 15)) as i32;
        let ls2 = (1 + 2 * (sc >> 4)) as i32;
        let qh = b[66 + ib32];
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        for l in 0..4 {
            let gidx = (b[2 + 4 * ib32 + l] as u32) | ((qh as u32) << (8 - 2 * l)) & 0x300;
            let g = IQ2S_GRID[gidx as usize];
            let signs = b[34 + 4 * ib32 + l];
            let base = ib32 * 32 + l * 8;
            let mut sumi = 0i32;
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as u32;
                sumi += signed(gv, signs, j) * q8[base + j] as i32;
            }
            if l < 2 {
                sumi1 += sumi;
            } else {
                sumi2 += sumi;
            }
        }
        bsum += ls1 * sumi1 + ls2 * sumi2;
    }
    d * bsum as f32
}

/// IQ3_XXS block contribution; constant 1/4 applied in the caller.
fn dot_block_iq3xxs(b: &[u8], q8: &[i8; QK_K], dx: f32) -> f32 {
    let dw = f16_to_f32(rd_u16(b, 0));
    let d = dw * dx;
    let mut bsum = 0i32;
    for ib32 in 0..8 {
        let aux = rd_u32(b, 66 + 4 * ib32);
        let ls = (2 * (aux >> 28) + 1) as i32;
        let mut sumi = 0i32;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[b[2 + 8 * ib32 + 2 * l] as usize];
            let g2 = IQ3XXS_GRID[b[2 + 8 * ib32 + 2 * l + 1] as usize];
            let base = ib32 * 32 + l * 8;
            for j in 0..4 {
                let v1 = ((g1 >> (8 * j)) & 0xff) as u32;
                let v2 = ((g2 >> (8 * j)) & 0xff) as u32;
                sumi += signed(v1, signs, j) * q8[base + j] as i32;
                sumi += signed(v2, signs, j + 4) * q8[base + j + 4] as i32;
            }
        }
        bsum += sumi * ls;
    }
    d * bsum as f32
}

/// IQ3_S block contribution; no extra constant factor.
fn dot_block_iq3s(b: &[u8], q8: &[i8; QK_K], dx: f32) -> f32 {
    let dw = f16_to_f32(rd_u16(b, 0));
    let d = dw * dx;
    let mut bsum = 0i32;
    for pair in 0..4 {
        let sc = b[106 + pair];
        let ls1 = (2 * (sc & 15) + 1) as i32;
        let ls2 = (2 * (sc >> 4) + 1) as i32;
        for half in 0..2 {
            let ls = if half == 0 { ls1 } else { ls2 };
            let qh = b[66 + 2 * pair + half];
            let qs_off = 2 + 16 * pair + 8 * half;
            let signs_off = 74 + 8 * pair + 4 * half;
            let q8_off = 64 * pair + 32 * half;
            let mut sumi = 0i32;
            for l in 0..4 {
                let signs = b[signs_off + l];
                let g1_idx =
                    (b[qs_off + 2 * l] as u32) | (((qh as u32) << (8 - 2 * l)) & 256);
                let g2_idx =
                    (b[qs_off + 2 * l + 1] as u32) | (((qh as u32) << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[g1_idx as usize];
                let g2 = IQ3S_GRID[g2_idx as usize];
                let base = q8_off + l * 8;
                for j in 0..4 {
                    let v1 = ((g1 >> (8 * j)) & 0xff) as u32;
                    let v2 = ((g2 >> (8 * j)) & 0xff) as u32;
                    sumi += signed(v1, signs, j) * q8[base + j] as i32;
                    sumi += signed(v2, signs, j + 4) * q8[base + j + 4] as i32;
                }
            }
            bsum += sumi * ls;
        }
    }
    d * bsum as f32
}

/// IQ1_M block contribution; the f16 block scale is packed in the scale words.
///
/// The ternary grid values are integers in {-1, 0, 1}; the `delta` term is
/// folded in as `0.125 * sum(q8)` over each 32-weight group, matching
/// llama.cpp's `ggml_vec_dot_iq1_m_q8_K_generic`.
fn dot_block_iq1m(b: &[u8], q8: &[i8; QK_K], dx: f32) -> f32 {
    let sc = [
        rd_u16(b, 48),
        rd_u16(b, 50),
        rd_u16(b, 52),
        rd_u16(b, 54),
    ];
    let s16 = (sc[0] >> 12)
        | ((sc[1] >> 8) & 0x00f0)
        | ((sc[2] >> 4) & 0x0f00)
        | (sc[3] & 0xf000);
    let d = f16_to_f32(s16) * dx;

    let mut sumi1 = 0i32;
    let mut sumi2 = 0i32;
    for ib in 0..8 {
        let qh0 = b[32 + 2 * ib];
        let qh1 = b[32 + 2 * ib + 1];
        let delta = [
            if qh0 & 0x08 != 0 { -1i32 } else { 1i32 },
            if qh0 & 0x80 != 0 { -1i32 } else { 1i32 },
            if qh1 & 0x08 != 0 { -1i32 } else { 1i32 },
            if qh1 & 0x80 != 0 { -1i32 } else { 1i32 },
        ];
        let qh_bytes = [qh0, qh1];
        let mut sum1 = [0i32; 2];
        let mut sum2 = [0i32; 2];
        for l in 0..4 {
            let gidx = (b[4 * ib + l] as u16)
                | (((qh_bytes[l / 2] as u16) << (8 - 4 * (l % 2))) & 0x700);
            let g = IQ1S_GRID[gidx as usize];
            let base = ib * 32 + l * 8;
            let mut lsum1 = 0i32;
            let mut lsum2 = 0i32;
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as u8 as i8;
                let qv = q8[base + j] as i32;
                lsum1 += qv * gv as i32;
                lsum2 += qv;
            }
            sum1[l / 2] += lsum1;
            sum2[l / 2] += lsum2 * delta[l];
        }
        let scv = sc[ib / 2];
        let sh = 6 * (ib % 2);
        let ls1 = (2 * ((scv >> sh) & 7) + 1) as i32;
        let ls2 = (2 * ((scv >> (sh + 3)) & 7) + 1) as i32;
        sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
        sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
    }
    d * (sumi1 as f32 + 0.125f32 * sumi2 as f32)
}

/// IQ1_S block contribution; no extra constant factor.
fn dot_block_iq1s(b: &[u8], q8: &[i8; QK_K], dx: f32) -> f32 {
    let dw = f16_to_f32(rd_u16(b, 0));
    let mut sumi = 0i32;
    let mut sumi_delta = 0i32;
    for ib in 0..8 {
        let qh = rd_u16(b, 34 + 2 * ib);
        let ls = (2 * ((qh >> 12) & 7) + 1) as i32;
        let delta = if qh & 0x8000 != 0 { -1i32 } else { 1i32 };
        let mut lsum = 0i32;
        let mut bsum = 0i32;
        for l in 0..4 {
            let gidx = (b[2 + 4 * ib + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
            let g = IQ1S_GRID[gidx];
            let base = ib * 32 + l * 8;
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as u8 as i8;
                let qv = q8[base + j] as i32;
                lsum += qv * gv as i32;
                bsum += qv;
            }
        }
        sumi += ls * lsum;
        sumi_delta += ls * delta * bsum;
    }
    dw * dx * (sumi as f32 + 0.125f32 * sumi_delta as f32)
}

/// IQ4_XS block contribution; no extra constant factor.
///
/// Each 32-weight group forms an integer sum of `q8 * kvalues_iq4nl[nibble]`,
/// then scales it by `f16(d_w) * dx * (group_scale - 32)` and adds it straight
/// into the row accumulator, in the same order as llama.cpp's
/// `ggml_vec_dot_iq4_xs_q8_K_generic`.
fn dot_block_iq4xs(b: &[u8], q8: &[i8; QK_K], dx: f32, acc: &mut f32) {
    let d4d8 = f16_to_f32(rd_u16(b, 0)) * dx;
    let sh = rd_u16(b, 2);
    let sl = &b[4..8];
    let qs = &b[8..136];
    for ib in 0..8 {
        let ls = (((sl[ib >> 1] >> (4 * (ib & 1))) & 15) as i32)
            | ((((sh >> (2 * ib)) & 3) as i32) << 4);
        let dg = d4d8 * ((ls - 32) as f32);
        let mut sumi = 0i32;
        let q8_base = ib * 32;
        let qs_base = ib * 16;
        for j in 0..16 {
            sumi += q8[q8_base + j] as i32
                * KVALUES_IQ4NL[(qs[qs_base + j] & 15) as usize] as i32;
            sumi += q8[q8_base + j + 16] as i32
                * KVALUES_IQ4NL[(qs[qs_base + j] >> 4) as usize] as i32;
        }
        *acc += dg * sumi as f32;
    }
}

/// Q4_K x Q8_K dot, following llama.cpp's
/// `ggml_vec_dot_q4_K_q8_K_generic`.
///
/// The 4-bit weights are multiplied by the Q8_K codes as integers together
/// with the 6-bit group scales and accumulated in eight integer lanes (one
/// per position modulo 8).  The group minima are applied as an integer min
/// term over the Q8_K 16-value partial sums.  The eight f32 lane sums and the
/// f32 min term are combined in the same order as the generic kernel.
fn dot_row_q4k_q8k(row_bytes: &[u8], xq: &[Q8KBlock]) -> f32 {
    const Q4K_BLOCK_BYTES: usize = 144;
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    for (ib, xb) in xq.iter().enumerate() {
        let b = &row_bytes[ib * Q4K_BLOCK_BYTES..(ib + 1) * Q4K_BLOCK_BYTES];
        let dw = f16_to_f32(rd_u16(b, 0));
        let dminw = f16_to_f32(rd_u16(b, 2));
        let d = dw * xb.d;
        let dmin = dminw * xb.d;
        let sc = &b[4..16];
        let q = &b[16..144];

        let mut aux32 = [0i32; 8];
        for g in 0..8 {
            let (s, _) = scale_min_k4(g, sc);
            // Groups follow the dequantization order: the low nibbles of each
            // 32-byte chunk first, then its high nibbles.
            let chunk = g / 2;
            let qbase = chunk * 32;
            let q8base = g * 32;
            let high = g % 2 == 1;
            for l in 0..32 {
                let q4 = if high {
                    q[qbase + l] >> 4
                } else {
                    q[qbase + l] & 15
                };
                aux32[l % 8] += s as i32 * q4 as i32 * xb.qs[q8base + l] as i32;
            }
        }

        // llama.cpp's quantize_row_q8_K_ref stores bsums[j] as the sum of the
        // 16 q8 codes in [16*j, 16*j+16).  Derive them from qs directly.
        let mut sumi_min = 0i32;
        for j in 0..16 {
            let mut bsum = 0i32;
            for ii in 0..16 {
                bsum += xb.qs[16 * j + ii] as i32;
            }
            let (_, m) = scale_min_k4(j / 2, sc);
            sumi_min += bsum * m as i32;
        }

        for l in 0..8 {
            sums[l] += d * aux32[l] as f32;
        }
        sumf -= dmin * sumi_min as f32;
    }
    for s in sums {
        sumf += s;
    }
    sumf
}

/// `x` as bf16 (the upper half of each f32), or None if any value would change.
pub fn pack_bf16_exact(x: &[f32]) -> Option<Vec<u16>> {
    x.iter()
        .map(|v| {
            let bits = v.to_bits();
            (bits & 0xFFFF == 0).then_some((bits >> 16) as u16)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_packing_is_exact_or_refused() {
        let exact = [0.0f32, -1.0, 0.007_812_5, f32::from_bits(0x3F81_0000)];
        let packed = pack_bf16_exact(&exact).unwrap();
        for (v, p) in exact.iter().zip(packed) {
            assert_eq!(v.to_bits(), (p as u32) << 16);
        }
        assert!(pack_bf16_exact(&[1.0, 0.1]).is_none());
    }
    use std::fs;
    use std::path::PathBuf;

    fn all_supported() -> [GgmlType; 13] {
        [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::IQ1S,
            GgmlType::IQ1M,
            GgmlType::IQ2XXS,
            GgmlType::IQ2XS,
            GgmlType::IQ2S,
            GgmlType::IQ3XXS,
            GgmlType::IQ3S,
            GgmlType::IQ4XS,
        ]
    }

    fn dump_type(name: &str) -> Option<GgmlType> {
        Some(match name {
            "Q8_0" => GgmlType::Q8_0,
            "Q4K" => GgmlType::Q4K,
            "IQ1S" => GgmlType::IQ1S,
            "IQ1M" => GgmlType::IQ1M,
            "IQ2XXS" => GgmlType::IQ2XXS,
            "IQ2XS" => GgmlType::IQ2XS,
            "IQ2S" => GgmlType::IQ2S,
            "IQ3XXS" => GgmlType::IQ3XXS,
            "IQ3S" => GgmlType::IQ3S,
            "IQ4XS" => GgmlType::IQ4XS,
            _ => return None,
        })
    }

    #[test]
    fn row_bytes_match_gguf_geometry() {
        let cases = [
            (GgmlType::F32, 100usize, 400usize),
            (GgmlType::F16, 100, 200),
            (GgmlType::BF16, 100, 200),
            (GgmlType::Q8_0, 6656, 7072),
            (GgmlType::Q4K, 6656, 3744),
            (GgmlType::IQ1S, 6656, 1300),
            (GgmlType::IQ1M, 6656, 1456),
            (GgmlType::IQ2XXS, 6656, 1716),
            (GgmlType::IQ2XS, 6656, 1924),
            (GgmlType::IQ2S, 4096, 1312),
            (GgmlType::IQ3XXS, 6656, 2548),
            (GgmlType::IQ3S, 4096, 1760),
            (GgmlType::IQ4XS, 6656, 3536),
        ];
        for (dtype, cols, expected) in cases {
            assert_eq!(row_bytes(dtype, cols).unwrap(), expected, "{dtype:?}");
        }
        // Row sizes must stay in sync with the GGUF helpers.
        for dtype in all_supported() {
            assert_eq!(row_bytes(dtype, 256).unwrap(), 256 / dtype.block_size() * dtype.type_size_bytes());
        }
    }

    #[test]
    fn row_bytes_rejects_bad_lengths_and_types() {
        assert!(row_bytes(GgmlType::Q8_0, 31).is_err());
        assert!(row_bytes(GgmlType::Q4K, 255).is_err());
        assert!(row_bytes(GgmlType::Q2K, 256).is_err());
        assert!(row_bytes(GgmlType::Other(99), 0).is_err());
        // Zero-length rows are valid for every supported type.
        for dtype in all_supported() {
            assert_eq!(row_bytes(dtype, 0).unwrap(), 0);
        }
    }

    #[test]
    fn dequantize_validates_lengths_and_dtype() {
        let mut out = vec![0.0f32; 256];
        assert!(dequantize_row(GgmlType::Q4K, &[0u8; 143], &mut out).is_err());
        assert!(dequantize_row(GgmlType::Q2K, &[0u8; 84], &mut out).is_err());
        assert!(dequantize_row(GgmlType::Q8_0, &[0u8; 34], &mut out).is_err());
        assert!(dequantize_row(GgmlType::IQ1M, &[0u8; 56], &mut out[..255]).is_err());
    }

    #[test]
    fn f16_and_bf16_conversion() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0xfc00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());

        // f32 -> f16 direction, including subnormal and tie-to-even cases.
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-1.0), 0xbc00);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
        assert_eq!(f32_to_f16(1e9), 0x7c00);
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(1.5 * 2.0f32.powi(-25)), 0x0001);
        assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3c02);
        assert!(f32_to_f16(f32::NAN) >> 10 & 0x1f == 0x1f);
        assert_eq!(f16_to_f32(f32_to_f16(0.5)), 0.5);

        let mut row = [0u8; 256 * 2];
        for (i, slot) in row.chunks_exact_mut(2).enumerate() {
            let bits = if i % 2 == 0 { 0x3c00u16 } else { 0xbc00u16 };
            slot.copy_from_slice(&bits.to_le_bytes());
        }
        let mut out = vec![0.0f32; 256];
        dequantize_row(GgmlType::F16, &row, &mut out).unwrap();
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, if i % 2 == 0 { 1.0 } else { -1.0 });
        }

        let mut row = [0u8; 256 * 2];
        for slot in row.chunks_exact_mut(2) {
            slot.copy_from_slice(&0x3f80u16.to_le_bytes()); // 1.0 in bf16
        }
        dequantize_row(GgmlType::BF16, &row, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 1.0));
    }

    #[test]
    fn f32_and_f16_dots() {
        let w = [0.5f32, -1.25, 3.0, 0.25];
        let x = [2.0f32, 4.0, -1.0, 8.0];
        let mut row = Vec::new();
        for v in w {
            row.extend_from_slice(&v.to_le_bytes());
        }
        let got = dot_row_f32(GgmlType::F32, &row, &x).unwrap();
        // 0.5*2 + (-1.25)*4 + 3*(-1) + 0.25*8 = 1 - 5 - 3 + 2 = -5
        assert_eq!(got, -5.0);
        // Wrong column count / wrong row length are rejected.
        assert!(dot_row_f32(GgmlType::F32, &row, &x[..3]).is_err());
        assert!(dot_row_f32(GgmlType::F32, &row[..15], &x).is_err());
    }

    #[test]
    fn q8_0_quantization_matches_reference_rules() {
        let zero = quantize_q8_0(&[0.0f32; 32]).unwrap();
        assert_eq!(zero.len(), 1);
        assert_eq!(zero[0].d, 0.0);
        assert!(zero[0].qs.iter().all(|&q| q == 0));

        // amax = 127 => d = 1 exactly, id = 1, so these are exact half cases
        // for roundf (round half away from zero).
        let mut x = [0.0f32; 32];
        x[0] = 127.0;
        x[1] = 0.5;
        x[2] = -0.5;
        x[3] = 1.5;
        x[4] = 2.5;
        x[5] = -2.5;
        let q = quantize_q8_0(&x).unwrap();
        assert_eq!(q[0].d, 1.0);
        assert_eq!(q[0].qs[0], 127);
        assert_eq!(q[0].qs[1], 1);
        assert_eq!(q[0].qs[2], -1);
        assert_eq!(q[0].qs[3], 2);
        assert_eq!(q[0].qs[4], 3);
        assert_eq!(q[0].qs[5], -3);

        // The stored d is the f16-rounded block scale, not the unrounded f32.
        let mut x = [0.0f32; 32];
        x[0] = 1.0;
        let q = quantize_q8_0(&x).unwrap();
        let unrounded = 1.0f32 / 127.0;
        assert_eq!(q[0].d, f16_to_f32(f32_to_f16(unrounded)));
        assert_ne!(q[0].d, unrounded);
        assert_eq!(q[0].qs[0], 127);

        assert!(quantize_q8_0(&x[..31]).is_err());
        assert!(quantize_q8_0(&[0.0f32; 64]).unwrap().len() == 2);
        assert!(quantize_q8_0(&[]).unwrap().is_empty());
    }

    #[test]
    fn q8_0_dot_matches_integer_then_scale_rule() {
        // Weight block: d = 1.0 (f16), all qs = 1, so every weight is 1.0.
        let mut row = vec![0u8; 34];
        row[0] = 0x00;
        row[1] = 0x3c;
        for byte in row.iter_mut().skip(2) {
            *byte = 1;
        }

        let mut act = Q8_0Block { d: 0.5, qs: [0; 32] };
        let mut sumi = 0i32;
        for (j, q) in act.qs.iter_mut().enumerate() {
            *q = j as i8 - 16;
            sumi += *q as i32;
        }
        let expect = sumi as f32 * (1.0f32 * 0.5f32);
        assert_eq!(
            dot_row_q8_0(GgmlType::Q8_0, &row, &[act]).unwrap(),
            expect
        );

        let mut two = row.clone();
        two.extend_from_slice(&row);
        assert_eq!(
            dot_row_q8_0(GgmlType::Q8_0, &two, &[act, act]).unwrap(),
            expect + expect
        );

        assert!(dot_row_q8_0(GgmlType::Q4K, &row, &[act]).is_err());
        assert!(dot_row_q8_0(GgmlType::Q8_0, &row, &[act, act]).is_err());
        assert!(dot_row_q8_0(GgmlType::Q8_0, &row[..33], &[act]).is_err());
    }

    #[test]
    fn q8k_zero_and_signed_max() {
        let zero = quantize_q8k(&[0.0f32; QK_K]).unwrap();
        assert_eq!(zero.len(), 1);
        assert_eq!(zero[0].d, 0.0);
        assert!(zero[0].qs.iter().all(|&q| q == 0));

        // Signed maximum selection: -3.0 is the largest-magnitude value, so
        // max = -3.0 and iscale = +127/3.  The first quant is -127, and the
        // second value gets a positive code even though it is 2.9.
        let mut x = [0.0f32; QK_K];
        x[0] = -3.0;
        x[1] = 2.9;
        let q = quantize_q8k(&x).unwrap();
        assert_eq!(q[0].qs[0], -127);
        assert_eq!(q[0].qs[1], 123);
        assert!(q[0].d > 0.0);
        assert!((q[0].d - 3.0 / 127.0).abs() < 1e-7);
    }

    #[test]
    fn q8k_rounds_ties_to_even() {
        // max = 1.0 => iscale = -127.  These inputs produce exact half-way
        // values for iscale*x, exercising round-to-nearest-even.
        let mut x = [0.0f32; QK_K];
        x[0] = 1.0;
        x[1] = 2.5 / 127.0; // -2.5 -> -2 (even)
        x[2] = -1.5 / 127.0; // +1.5 -> +2 (even)
        x[3] = 0.5 / 127.0; //  -0.5 -> 0 (even)
        x[4] = -0.5 / 127.0; // +0.5 -> 0 (even)
        x[5] = 1.5 / 127.0; //  -1.5 -> -2 (even)
        x[6] = -2.5 / 127.0; // +2.5 -> +2 (even)
        let q = quantize_q8k(&x).unwrap();
        assert_eq!(q[0].qs[0], -127);
        assert_eq!(q[0].qs[1], -2);
        assert_eq!(q[0].qs[2], 2);
        assert_eq!(q[0].qs[3], 0);
        assert_eq!(q[0].qs[4], 0);
        assert_eq!(q[0].qs[5], -2);
        assert_eq!(q[0].qs[6], 2);
        assert_eq!(nearest_int(2.5), 2);
        assert_eq!(nearest_int(3.5), 4);
        assert_eq!(nearest_int(-2.5), -2);
        assert_eq!(nearest_int(-3.5), -4);
    }

    #[test]
    fn q8k_quantization_formula_and_lengths() {
        let mut x = [0.0f32; QK_K];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).sin() * 2.0;
        }
        let q = quantize_q8k(&x).unwrap();
        assert_eq!(q.len(), 1);
        let max = x
            .iter()
            .copied()
            .max_by(|a, b| a.abs().partial_cmp(&b.abs()).unwrap())
            .unwrap();
        let iscale = -127.0f32 / max;
        assert!((q[0].d - 1.0 / iscale).abs() < 1e-7);
        for (qi, xi) in q[0].qs.iter().zip(x.iter()) {
            let expect = nearest_int(iscale * xi).clamp(-127, 127);
            assert_eq!(*qi as i32, expect);
        }
        assert!(quantize_q8k(&x[..255]).is_err());
        assert!(quantize_q8k(&[0.25f32; 512]).is_ok());
        assert!(quantize_q8k(&[]).unwrap().is_empty());
    }

    /// Build a 256-element block whose dequantized weights are all equal.
    ///
    /// All-zero packed bytes give every I-quant grid index a constant grid
    /// value; we just choose the packed block scale so that the weights are
    /// constant (1.0 for Q4_K and the simple I-quants, -0.875 for IQ1_S and
    /// IQ1_M, and the zero-grid value for the remaining I-quants).
    fn uniform_block(dtype: GgmlType) -> Vec<u8> {
        let mut b = vec![0u8; dtype.type_size_bytes()];
        match dtype {
            GgmlType::IQ1M => {
                // sc = [0, 0, 0xc000, 0x3000] packs s16 = 0x3c00 = 1.0 (f16).
                b[52] = 0x00;
                b[53] = 0xc0;
                b[54] = 0x00;
                b[55] = 0x30;
            }
            GgmlType::Q4K => {
                b[0] = 0x00;
                b[1] = 0x3c; // d = 1.0, dmin = 0
                // sc[0..4] and sc[8..12] are the low parts of scales 0..8;
                // sc[4..8] and the high nibbles of sc[8..12] are the minima.
                b[4..8].fill(1);
                b[12..16].fill(1);
                // Every 4-bit weight is 1.
                b[16..144].fill(0x11);
            }
            _ => {
                b[0] = 0x00;
                b[1] = 0x3c; // 1.0 in f16
            }
        }
        b
    }

    #[test]
    fn integer_dots_agree_with_f32_dots_for_uniform_blocks() {
        let integer_types = [
            GgmlType::Q4K,
            GgmlType::IQ1S,
            GgmlType::IQ1M,
            GgmlType::IQ2XXS,
            GgmlType::IQ2XS,
            GgmlType::IQ2S,
            GgmlType::IQ3XXS,
            GgmlType::IQ3S,
            GgmlType::IQ4XS,
        ];
        let x: Vec<f32> = (0..QK_K)
            .map(|i| ((i as f32) * 0.071 - 7.0).sin() * 3.0 + 0.25)
            .collect();
        let xq = quantize_q8k(&x).unwrap();

        for dtype in integer_types {
            let b = uniform_block(dtype);
            let mut w = vec![0.0f32; QK_K];
            dequantize_row(dtype, &b, &mut w).unwrap();
            // The block should be uniform, which makes the check easy to reason
            // about; the exact constant depends on the grid's zero entry.
            let w0 = w[0];
            assert!(
                w.iter().all(|&v| (v - w0).abs() < 1e-6),
                "{dtype:?} uniform block weights differ: {w:?}"
            );

            let got = dot_row_q8k(dtype, &b, &xq).unwrap();
            let mut expect = 0.0f32;
            for j in 0..QK_K {
                expect += w[j] * (xq[0].d * xq[0].qs[j] as f32);
            }
            let err = (got - expect).abs();
            let tol = 1e-4 * expect.abs().max(1.0);
            assert!(
                err <= tol,
                "{dtype:?}: integer dot {got} vs f32 dot {expect} (err {err}, tol {tol})"
            );
        }
    }

    #[test]
    fn q8k_dot_f32_path_matches_dot_row_f32() {
        // For F32 weights the Q8_K path dequantizes x; compare against the
        // f32 dot of the same dequantized x.
        let w: Vec<f32> = (0..QK_K).map(|i| ((i as f32) * 0.013).cos()).collect();
        let x: Vec<f32> = (0..QK_K).map(|i| ((i as f32) * 0.029).sin()).collect();
        let mut row = Vec::with_capacity(QK_K * 4);
        for v in &w {
            row.extend_from_slice(&v.to_le_bytes());
        }
        let xq = quantize_q8k(&x).unwrap();
        let deq_x: Vec<f32> = xq[0].qs.iter().map(|&q| xq[0].d * q as f32).collect();
        let expect = dot_row_f32(GgmlType::F32, &row, &deq_x).unwrap();
        let got = dot_row_q8k(GgmlType::F32, &row, &xq).unwrap();
        assert_eq!(got, expect);
    }

    // ------------------------------------------------------------------
    // Checks against the dumps in the system temp directory.  They are optional:
    // if the dumps are not present the tests simply return.
    // ------------------------------------------------------------------

    fn dump_dir() -> Option<PathBuf> {
        let dir = std::env::temp_dir().join("quant13_check");
        if dir.join("manifest.txt").is_file() {
            Some(dir)
        } else {
            None
        }
    }

    #[test]
    fn dequantize_matches_dumps_if_present() {
        let Some(dir) = dump_dir() else {
            eprintln!("skipping dump comparison: temp quant13_check absent");
            return;
        };
        let manifest = fs::read_to_string(dir.join("manifest.txt")).unwrap();
        let mut compared = 0usize;
        for line in manifest.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 5 {
                continue;
            }
            let Some(dtype) = dump_type(fields[0]) else {
                continue;
            };
            // Manifest format: `<Type> <type_u32> <n_rows*k> <k> <tensor>`.
            let type_code: u32 = fields[1].parse().unwrap();
            assert_eq!(type_code, dtype.to_u32(), "{}", fields[0]);
            let n_elems: usize = fields[2].parse().unwrap();
            let k: usize = fields[3].parse().unwrap();
            let n_rows = n_elems / k;
            assert_eq!(n_rows * k, n_elems);

            let raw = fs::read(dir.join(format!("{}.raw", fields[0]))).unwrap();
            let gpu_bytes = fs::read(dir.join(format!("{}.gpu.f32", fields[0]))).unwrap();
            let gpu: Vec<f32> = gpu_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(gpu.len(), n_elems);

            let rb = row_bytes(dtype, k).unwrap();
            assert_eq!(raw.len(), n_rows * rb);
            let mut max_abs = 0.0f32;
            let mut max_rel = 0.0f32;
            let mut out = vec![0.0f32; k];
            for r in 0..n_rows {
                dequantize_row(dtype, &raw[r * rb..(r + 1) * rb], &mut out).unwrap();
                for j in 0..k {
                    let got = out[j];
                    let want = gpu[r * k + j];
                    let diff = (got - want).abs();
                    max_abs = max_abs.max(diff);
                    if want != 0.0 {
                        max_rel = max_rel.max(diff / want.abs());
                    }
                }
            }
            eprintln!(
                "[quant] {} ({}: {} rows x {}): max_abs={:e} max_rel={:e}",
                fields[0], fields[4], n_rows, k, max_abs, max_rel
            );
            assert!(
                max_abs <= 1e-5,
                "{}: dequant max abs error {max_abs:e}",
                fields[0]
            );
            compared += 1;
        }
        assert_eq!(compared, 10, "expected 10 dump types, compared {compared}");
    }

    #[test]
    fn q8k_dots_match_dequant_if_present() {
        let Some(dir) = dump_dir() else {
            eprintln!("skipping dump dot comparison: temp quant13_check absent");
            return;
        };
        let manifest = fs::read_to_string(dir.join("manifest.txt")).unwrap();
        let integer_types = [
            ("Q4K", GgmlType::Q4K),
            ("IQ1S", GgmlType::IQ1S),
            ("IQ1M", GgmlType::IQ1M),
            ("IQ2XXS", GgmlType::IQ2XXS),
            ("IQ2XS", GgmlType::IQ2XS),
            ("IQ2S", GgmlType::IQ2S),
            ("IQ3XXS", GgmlType::IQ3XXS),
            ("IQ3S", GgmlType::IQ3S),
            ("IQ4XS", GgmlType::IQ4XS),
        ];
        for line in manifest.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 5 {
                continue;
            }
            let Some(&(_, dtype)) = integer_types.iter().find(|(name, _)| *name == fields[0]) else {
                continue;
            };
            let n_elems: usize = fields[2].parse().unwrap();
            let k: usize = fields[3].parse().unwrap();
            let n_rows = n_elems / k;
            let raw = fs::read(dir.join(format!("{}.raw", fields[0]))).unwrap();
            let rb = row_bytes(dtype, k).unwrap();

            // Deterministic, non-trivial activations for the first few rows.
            let x: Vec<f32> = (0..k)
                .map(|i| ((i as f32) * 0.017).sin() * 2.0 + ((i % 7) as f32) * 0.1 - 0.3)
                .collect();
            let xq = quantize_q8k(&x).unwrap();

            let rows = n_rows.min(8);
            let mut max_abs = 0.0f32;
            let mut max_rel = 0.0f32;
            for r in 0..rows {
                let row = &raw[r * rb..(r + 1) * rb];
                let got = dot_row_q8k(dtype, row, &xq).unwrap();

                let mut w = vec![0.0f32; k];
                dequantize_row(dtype, row, &mut w).unwrap();
                let mut expect = 0.0f32;
                for (ib, xb) in xq.iter().enumerate() {
                    for j in 0..QK_K {
                        expect += w[ib * QK_K + j] * (xb.d * xb.qs[j] as f32);
                    }
                }
                let diff = (got - expect).abs();
                max_abs = max_abs.max(diff);
                if expect != 0.0 {
                    max_rel = max_rel.max(diff / expect.abs());
                }
            }
            eprintln!(
                "[quant] {} q8k dot ({} rows): max_abs={:e} max_rel={:e}",
                fields[0], rows, max_abs, max_rel
            );
            assert!(
                max_rel <= 1e-4 || max_abs <= 1e-3,
                "{}: integer vs f32 dot max_abs {max_abs:e} max_rel {max_rel:e}",
                fields[0]
            );
        }
    }
}
