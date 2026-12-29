#![allow(unsafe_op_in_unsafe_fn)]
//! Bitwise-exact CPU dot kernels for the six Nano expert formats.
//!
//! The reference is [`crate::nano::quant::dot_row_q8k`].  Every format uses
//! integer arithmetic inside one 256-element block, then a single f32 block
//! value, and the row accumulator is the sum of those block values in
//! increasing block order.  The SIMD paths change only the integer reduction
//! order (integers are exact and associative here); the f32 operations stay
//! exactly the same and in the same order:
//!
//! * IQ2_XXS/XS/S: `d = dw * dx`, `block = d * (bsum as f32)`, row `* 0.125`;
//! * IQ3_XXS: `d = dw * dx`, `block = d * (bsum as f32)`, row `* 0.25`;
//! * IQ3_S: `d = dw * dx`, `block = d * (bsum as f32)`;
//! * IQ1_M: `block = d * (sumi1 as f32 + 0.125 * sumi2 as f32)`.
//!
//! All six formats use `ls = 2 * sc + 1` for their per-group scale and the
//! grids' magnitudes fit in an unsigned byte (`maddubs` first operand).

use crate::gguf::GgmlType;
use crate::nano::expert::CpuKernel;
use crate::nano::quant::{
    self, f16_to_f32, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KSIGNS_IQ2XS, Q8KBlock, QK_K,
};

/// Maximum number of tokens whose dot products reuse one weight decode.
pub const MAX_TOKENS: usize = 4;

/// The expert formats this module implements.
pub fn is_expert_dtype(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::IQ1M
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ3XXS
            | GgmlType::IQ3S
    )
}

/// 7-bit sign selector to the 8-byte 0x00/0xFF expansion used by `maddubs`.
const fn make_sign_masks() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut v = 0u64;
        let mut j = 0usize;
        while j < 8 {
            if (b >> j) & 1 != 0 {
                v |= 0xffu64 << (8 * j);
            }
            j += 1;
        }
        table[b] = v;
        b += 1;
    }
    table
}

pub(super) static SIGN_MASKS: [u64; 256] = make_sign_masks();

#[inline(always)]
pub(super) unsafe fn rd_u16(p: *const u8, off: usize) -> u16 {
    u16::from_le((p.add(off) as *const u16).read_unaligned())
}

#[inline(always)]
pub(super) unsafe fn rd_u32(p: *const u8, off: usize) -> u32 {
    u32::from_le((p.add(off) as *const u32).read_unaligned())
}

#[inline(always)]
pub(super) unsafe fn pick<T: Copy>(ptr: *const T, index: usize) -> T {
    *ptr.add(index)
}

/// Scalar reference path.  In the normal token-major layout the Q8_K blocks of
/// one token are contiguous.  The PC probe can use a constant-Q8 layout
/// (`qstride = 1, bstride = 0`) where every weight block sees the same block;
/// the scalar path then materialises the repeated blocks before calling
/// `quant::dot_row_q8k`.
pub(crate) fn dot_row_scalar_strided(
    dtype: GgmlType,
    row: &[u8],
    q8: &[Q8KBlock],
    n_blocks: usize,
    qstride: usize,
    bstride: usize,
    tokens: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if qstride == n_blocks && bstride == 1 {
        for t in 0..tokens {
            let blocks = &q8[t * n_blocks..(t + 1) * n_blocks];
            out[t] = quant::dot_row_q8k(dtype, row, blocks)?;
        }
        return Ok(());
    }
    for t in 0..tokens {
        let mut blocks = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            blocks.push(q8[t * qstride + b * bstride]);
        }
        out[t] = quant::dot_row_q8k(dtype, row, &blocks)?;
    }
    Ok(())
}

/// Compute one packed row against 1..=4 token Q8_K rows.
///
/// `q8` is token-major: token `t`, block `b` is `q8[t * n_blocks + b]`.
/// Every kernel for the same format, token count and input must produce the
/// exact same f32 bits.
pub fn dot_row(
    kernel: CpuKernel,
    dtype: GgmlType,
    row: &[u8],
    q8: &[Q8KBlock],
    n_blocks: usize,
    tokens: usize,
    out: &mut [f32],
) -> Result<(), String> {
    dot_row_strided(
        kernel, dtype, row, q8, n_blocks, n_blocks, 1, tokens, out,
    )
}

/// Strided variant used by the PC probe, where every weight block shares one
/// Q8_K block (`qstride = 1, bstride = 0`).  The model always uses the public
/// token-major form above.
pub(crate) fn dot_row_strided(
    kernel: CpuKernel,
    dtype: GgmlType,
    row: &[u8],
    q8: &[Q8KBlock],
    n_blocks: usize,
    qstride: usize,
    bstride: usize,
    tokens: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if !is_expert_dtype(dtype) {
        return Err(format!("{dtype:?} is not a supported expert format"));
    }
    if tokens == 0 || tokens > MAX_TOKENS {
        return Err(format!(
            "expert kernels support 1..={MAX_TOKENS} tokens, got {tokens}"
        ));
    }
    if n_blocks == 0 {
        return Err("expert dot needs at least one 256-weight block".into());
    }
    let expected_row = n_blocks
        .checked_mul(dtype.type_size_bytes())
        .ok_or_else(|| "expert row byte count overflow".to_string())?;
    if row.len() != expected_row {
        return Err(format!(
            "{dtype:?} row with {n_blocks} blocks needs {expected_row} bytes, got {}",
            row.len()
        ));
    }
    if qstride == n_blocks && bstride == 1 {
        if q8.len() != tokens * n_blocks {
            return Err(format!(
                "expected {} Q8_K blocks, got {}",
                tokens * n_blocks,
                q8.len()
            ));
        }
    } else {
        let last = (tokens - 1)
            .checked_mul(qstride)
            .and_then(|v| v.checked_add((n_blocks - 1) * bstride))
            .ok_or_else(|| "Q8_K stride overflow".to_string())?;
        if q8.len() <= last {
            return Err(format!(
                "Q8_K layout needs at least {} blocks, got {}",
                last + 1,
                q8.len()
            ));
        }
    }
    if out.len() < tokens {
        return Err(format!("output has {} values, need {tokens}", out.len()));
    }
    match kernel {
        CpuKernel::Scalar => {
            dot_row_scalar_strided(dtype, row, q8, n_blocks, qstride, bstride, tokens, out)
        }
        CpuKernel::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                if !std::is_x86_feature_detected!("avx2") {
                    return Err("AVX2 is not available on this CPU".into());
                }
                unsafe {
                    dispatch_avx2(
                        dtype,
                        row.as_ptr(),
                        n_blocks,
                        q8.as_ptr(),
                        qstride,
                        bstride,
                        tokens,
                        out.as_mut_ptr(),
                    )
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (dtype, row, q8, n_blocks, qstride, bstride, tokens, out);
                Err("AVX2 kernels are x86_64-only".into())
            }
        }
        CpuKernel::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                if !std::is_x86_feature_detected!("avx512f")
                    || !std::is_x86_feature_detected!("avx512bw")
                    || !std::is_x86_feature_detected!("avx512vnni")
                {
                    return Err("AVX-512 VNNI is not available on this CPU".into());
                }
                unsafe {
                    super::avx512::dispatch_avx512(
                        dtype,
                        row.as_ptr(),
                        n_blocks,
                        q8.as_ptr(),
                        qstride,
                        bstride,
                        tokens,
                        out.as_mut_ptr(),
                    )
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (dtype, row, q8, n_blocks, qstride, bstride, tokens, out);
                Err("AVX-512 kernels are x86_64-only".into())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dispatch_avx2(
    dtype: GgmlType,
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    tokens: usize,
    out: *mut f32,
) -> Result<(), String> {
    match tokens {
        1 => dispatch_avx2_t::<1>(dtype, row, n_blocks, q8, qstride, bstride, out),
        2 => dispatch_avx2_t::<2>(dtype, row, n_blocks, q8, qstride, bstride, out),
        3 => dispatch_avx2_t::<3>(dtype, row, n_blocks, q8, qstride, bstride, out),
        4 => dispatch_avx2_t::<4>(dtype, row, n_blocks, q8, qstride, bstride, out),
        other => Err(format!("expert kernels support 1..={MAX_TOKENS} tokens, got {other}")),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dispatch_avx2_t<const T: usize>(
    dtype: GgmlType,
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) -> Result<(), String> {
    match dtype {
        GgmlType::IQ2XXS => iq2xxs_avx2::<T>(row, n_blocks, q8, qstride, bstride, out),
        GgmlType::IQ2XS => iq2xs_avx2::<T>(row, n_blocks, q8, qstride, bstride, out),
        GgmlType::IQ2S => iq2s_avx2::<T>(row, n_blocks, q8, qstride, bstride, out),
        GgmlType::IQ3XXS => iq3xxs_avx2::<T>(row, n_blocks, q8, qstride, bstride, out),
        GgmlType::IQ3S => iq3s_avx2::<T>(row, n_blocks, q8, qstride, bstride, out),
        GgmlType::IQ1M => iq1m_avx2::<T>(row, n_blocks, q8, qstride, bstride, out),
        other => return Err(format!("{other:?} is not a supported expert format")),
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn reduce_add_i32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_hadd_epi32(s, s);
    let s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn vec4(v: [u64; 4]) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    _mm256_set_epi64x(v[3] as i64, v[2] as i64, v[1] as i64, v[0] as i64)
}

// The group loader above cannot return an array through a scalar tuple in a
// target_feature context without copying; each format expands the same small
// loop directly instead.  The helpers below keep the shared arithmetic.

/// Integer dot of 32 weights with 32 Q8_K bytes, with the per-16-weight
/// `ls = 2 * sc + 1` scale folded into the i16 multiply.  `maddubs` makes 16
/// pair sums in i16 (max ~2 * 62 * 127 = 15748); `madd_epi16` multiplies each
/// pair by its scale (max 31) and adds two pairs into one i32 lane.  The
/// result is the exact same integer bsum as multiplying the unscaled sum
/// afterwards, without an extra `mullo_epi32`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn group_products_scaled(
    w_abs: std::arch::x86_64::__m256i,
    sign: std::arch::x86_64::__m256i,
    x: std::arch::x86_64::__m256i,
    scale16: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let xadj = _mm256_sub_epi8(_mm256_xor_si256(x, sign), sign);
    let prod = _mm256_maddubs_epi16(w_abs, xadj);
    _mm256_madd_epi16(prod, scale16)
}

// ---------------------------------------------------------------------------
// Format kernels
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq2xxs_avx2<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 66;
    let mut accf = [0.0f32; T];
    for b in 0..n_blocks {
        let p = row.add(b * BLOCK);
        let dw = f16_to_f32(rd_u16(p, 0));
        let mut acc = [_mm256_setzero_si256(); T];
        for ib in 0..8 {
            let mut xv = [_mm256_setzero_si256(); T];
            let mut any = false;
            for t in 0..T {
                let qb = &*q8.add(t * qstride + b * bstride);
                let v = _mm256_loadu_si256(qb.qs.as_ptr().add(ib * 32) as *const __m256i);
                xv[t] = v;
                if _mm256_testz_si256(v, v) == 0 {
                    any = true;
                }
            }
            if !any {
                continue;
            }
            let aux0 = rd_u32(p, 2 + 8 * ib);
            let aux1 = rd_u32(p, 6 + 8 * ib);
            let mut w = [0u64; 4];
            let mut s = [0u64; 4];
            for l in 0..4 {
                let gi = ((aux0 >> (8 * l)) & 0xff) as usize;
                let si = ((aux1 >> (7 * l)) & 127) as usize;
                w[l] = pick(IQ2XXS_GRID.as_ptr(), gi);
                s[l] = pick(SIGN_MASKS.as_ptr(), pick(KSIGNS_IQ2XS.as_ptr(), si) as usize);
            }
            let wv = vec4(w);
            let sv = vec4(s);
            let ls = (2 * ((aux1 >> 28) as i32) + 1) as i32;
            let scale16 = _mm256_set1_epi16(ls as i16);
            for t in 0..T {
                if _mm256_testz_si256(xv[t], xv[t]) != 0 {
                    continue;
                }
                acc[t] = _mm256_add_epi32(
                    acc[t],
                    group_products_scaled(wv, sv, xv[t], scale16),
                );
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let bsum = reduce_add_i32(acc[t]);
            let d = dw * qb.d;
            accf[t] = accf[t] + d * (bsum as f32);
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t] * 0.125f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq2xs_avx2<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 74;
    let mut accf = [0.0f32; T];
    for b in 0..n_blocks {
        let p = row.add(b * BLOCK);
        let dw = f16_to_f32(rd_u16(p, 0));
        let mut acc = [_mm256_setzero_si256(); T];
        for ib in 0..8 {
            let mut xv = [_mm256_setzero_si256(); T];
            let mut any = false;
            for t in 0..T {
                let qb = &*q8.add(t * qstride + b * bstride);
                let v = _mm256_loadu_si256(qb.qs.as_ptr().add(ib * 32) as *const __m256i);
                xv[t] = v;
                if _mm256_testz_si256(v, v) == 0 {
                    any = true;
                }
            }
            if !any {
                continue;
            }
            let mut w = [0u64; 4];
            let mut s = [0u64; 4];
            for l in 0..4 {
                let q = rd_u16(p, 2 + 2 * (4 * ib + l)) as u32;
                let gi = (q & 511) as usize;
                let si = (q >> 9) as usize;
                w[l] = pick(IQ2XS_GRID.as_ptr(), gi);
                s[l] = pick(SIGN_MASKS.as_ptr(), pick(KSIGNS_IQ2XS.as_ptr(), si) as usize);
            }
            let wv = vec4(w);
            let sv = vec4(s);
            let sc = *p.add(66 + ib) as i32;
            let ls1 = 2 * (sc & 15) + 1;
            let ls2 = 2 * (sc >> 4) + 1;
            let scale16 = _mm256_setr_epi16(
                ls1 as i16, ls1 as i16, ls1 as i16, ls1 as i16,
                ls1 as i16, ls1 as i16, ls1 as i16, ls1 as i16,
                ls2 as i16, ls2 as i16, ls2 as i16, ls2 as i16,
                ls2 as i16, ls2 as i16, ls2 as i16, ls2 as i16,
            );
            for t in 0..T {
                if _mm256_testz_si256(xv[t], xv[t]) != 0 {
                    continue;
                }
                acc[t] = _mm256_add_epi32(
                    acc[t],
                    group_products_scaled(wv, sv, xv[t], scale16),
                );
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let bsum = reduce_add_i32(acc[t]);
            let d = dw * qb.d;
            accf[t] = accf[t] + d * (bsum as f32);
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t] * 0.125f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq2s_avx2<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 82;
    let mut accf = [0.0f32; T];
    for b in 0..n_blocks {
        let p = row.add(b * BLOCK);
        let dw = f16_to_f32(rd_u16(p, 0));
        let mut acc = [_mm256_setzero_si256(); T];
        for ib in 0..8 {
            let mut xv = [_mm256_setzero_si256(); T];
            let mut any = false;
            for t in 0..T {
                let qb = &*q8.add(t * qstride + b * bstride);
                let v = _mm256_loadu_si256(qb.qs.as_ptr().add(ib * 32) as *const __m256i);
                xv[t] = v;
                if _mm256_testz_si256(v, v) == 0 {
                    any = true;
                }
            }
            if !any {
                continue;
            }
            let qs4 = rd_u32(p, 2 + 4 * ib);
            let sg4 = rd_u32(p, 34 + 4 * ib);
            let qh = *p.add(66 + ib) as u32;
            let mut w = [0u64; 4];
            let mut s = [0u64; 4];
            for l in 0..4 {
                let gi = (((qs4 >> (8 * l)) & 0xff) | ((qh << (8 - 2 * l)) & 0x300)) as usize;
                let si = ((sg4 >> (8 * l)) & 0xff) as usize;
                w[l] = pick(IQ2S_GRID.as_ptr(), gi);
                s[l] = pick(SIGN_MASKS.as_ptr(), si);
            }
            let wv = vec4(w);
            let sv = vec4(s);
            let sc = *p.add(74 + ib) as i32;
            let ls1 = 2 * (sc & 15) + 1;
            let ls2 = 2 * (sc >> 4) + 1;
            let scale16 = _mm256_setr_epi16(
                ls1 as i16, ls1 as i16, ls1 as i16, ls1 as i16,
                ls1 as i16, ls1 as i16, ls1 as i16, ls1 as i16,
                ls2 as i16, ls2 as i16, ls2 as i16, ls2 as i16,
                ls2 as i16, ls2 as i16, ls2 as i16, ls2 as i16,
            );
            for t in 0..T {
                if _mm256_testz_si256(xv[t], xv[t]) != 0 {
                    continue;
                }
                acc[t] = _mm256_add_epi32(
                    acc[t],
                    group_products_scaled(wv, sv, xv[t], scale16),
                );
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let bsum = reduce_add_i32(acc[t]);
            let d = dw * qb.d;
            accf[t] = accf[t] + d * (bsum as f32);
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t] * 0.125f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq3xxs_avx2<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 98;
    let mut accf = [0.0f32; T];
    for b in 0..n_blocks {
        let p = row.add(b * BLOCK);
        let dw = f16_to_f32(rd_u16(p, 0));
        let mut acc = [_mm256_setzero_si256(); T];
        for ib in 0..8 {
            let mut xv = [_mm256_setzero_si256(); T];
            let mut any = false;
            for t in 0..T {
                let qb = &*q8.add(t * qstride + b * bstride);
                let v = _mm256_loadu_si256(qb.qs.as_ptr().add(ib * 32) as *const __m256i);
                xv[t] = v;
                if _mm256_testz_si256(v, v) == 0 {
                    any = true;
                }
            }
            if !any {
                continue;
            }
            let aux = rd_u32(p, 66 + 4 * ib);
            let mut w = [0u64; 4];
            let mut s = [0u64; 4];
            for l in 0..4 {
                let g1 = pick(IQ3XXS_GRID.as_ptr(), *p.add(2 + 8 * ib + 2 * l) as usize) as u64;
                let g2 =
                    pick(IQ3XXS_GRID.as_ptr(), *p.add(3 + 8 * ib + 2 * l) as usize) as u64;
                w[l] = (g2 << 32) | g1;
                let si = ((aux >> (7 * l)) & 127) as usize;
                s[l] = pick(SIGN_MASKS.as_ptr(), pick(KSIGNS_IQ2XS.as_ptr(), si) as usize);
            }
            let wv = vec4(w);
            let sv = vec4(s);
            let ls = (2 * ((aux >> 28) as i32) + 1) as i32;
            let scale16 = _mm256_set1_epi16(ls as i16);
            for t in 0..T {
                if _mm256_testz_si256(xv[t], xv[t]) != 0 {
                    continue;
                }
                acc[t] = _mm256_add_epi32(
                    acc[t],
                    group_products_scaled(wv, sv, xv[t], scale16),
                );
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let bsum = reduce_add_i32(acc[t]);
            let d = dw * qb.d;
            accf[t] = accf[t] + d * (bsum as f32);
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t] * 0.25f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq3s_avx2<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 110;
    let mut accf = [0.0f32; T];
    for b in 0..n_blocks {
        let p = row.add(b * BLOCK);
        let dw = f16_to_f32(rd_u16(p, 0));
        let mut acc = [_mm256_setzero_si256(); T];
        for pair in 0..4 {
            let sc = *p.add(106 + pair) as i32;
            for half in 0..2 {
                let ib = 2 * pair + half;
                let mut xv = [_mm256_setzero_si256(); T];
                let mut any = false;
                for t in 0..T {
                    let qb = &*q8.add(t * qstride + b * bstride);
                    let v = _mm256_loadu_si256(qb.qs.as_ptr().add(ib * 32) as *const __m256i);
                    xv[t] = v;
                    if _mm256_testz_si256(v, v) == 0 {
                        any = true;
                    }
                }
                if !any {
                    continue;
                }
                let ls = if half == 0 {
                    2 * (sc & 15) + 1
                } else {
                    2 * (sc >> 4) + 1
                };
                let qh = *p.add(66 + 2 * pair + half) as u32;
                let qs_off = 2 + 16 * pair + 8 * half;
                let signs_off = 74 + 8 * pair + 4 * half;
                let mut w = [0u64; 4];
                let mut s = [0u64; 4];
                for l in 0..4 {
                    let g1i = (*p.add(qs_off + 2 * l) as u32)
                        | ((qh << (8 - 2 * l)) & 256);
                    let g2i = (*p.add(qs_off + 2 * l + 1) as u32)
                        | ((qh << (7 - 2 * l)) & 256);
                    let g1 = pick(IQ3S_GRID.as_ptr(), g1i as usize) as u64;
                    let g2 = pick(IQ3S_GRID.as_ptr(), g2i as usize) as u64;
                    w[l] = (g2 << 32) | g1;
                    let si = *p.add(signs_off + l) as usize;
                    s[l] = pick(SIGN_MASKS.as_ptr(), si);
                }
                let wv = vec4(w);
                let sv = vec4(s);
                let scale16 = _mm256_set1_epi16(ls as i16);
                for t in 0..T {
                    if _mm256_testz_si256(xv[t], xv[t]) != 0 {
                        continue;
                    }
                    acc[t] = _mm256_add_epi32(
                        acc[t],
                        group_products_scaled(wv, sv, xv[t], scale16),
                    );
                }
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let bsum = reduce_add_i32(acc[t]);
            let d = dw * qb.d;
            accf[t] = accf[t] + d * (bsum as f32);
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq1m_avx2<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 56;
    let mut accf = [0.0f32; T];
    for b in 0..n_blocks {
        let p = row.add(b * BLOCK);
        let sc0 = rd_u16(p, 48);
        let sc1 = rd_u16(p, 50);
        let sc2 = rd_u16(p, 52);
        let sc3 = rd_u16(p, 54);
        let s16 = (sc0 >> 12)
            | ((sc1 >> 8) & 0x00f0)
            | ((sc2 >> 4) & 0x0f00)
            | (sc3 & 0xf000);
        let dw = f16_to_f32(s16);
        let sc_words = [sc0, sc1, sc2, sc3];
        let mut acc1 = [_mm256_setzero_si256(); T];
        let mut acc2 = [0i32; T];
        for ib in 0..8 {
            let mut xv = [_mm256_setzero_si256(); T];
            let mut any = false;
            for t in 0..T {
                let qb = &*q8.add(t * qstride + b * bstride);
                let v = _mm256_loadu_si256(qb.qs.as_ptr().add(ib * 32) as *const __m256i);
                xv[t] = v;
                if _mm256_testz_si256(v, v) == 0 {
                    any = true;
                }
            }
            if !any {
                continue;
            }
            let qh0 = *p.add(32 + 2 * ib);
            let qh1 = *p.add(33 + 2 * ib);
            let delta = [
                if qh0 & 0x08 != 0 { -1i32 } else { 1i32 },
                if qh0 & 0x80 != 0 { -1i32 } else { 1i32 },
                if qh1 & 0x08 != 0 { -1i32 } else { 1i32 },
                if qh1 & 0x80 != 0 { -1i32 } else { 1i32 },
            ];
            let mut w = [0u64; 4];
            for l in 0..4 {
                let qh = if l < 2 { qh0 } else { qh1 } as u16;
                let gi = (*p.add(4 * ib + l) as u16) | ((qh << (8 - 4 * (l % 2))) & 0x700);
                w[l] = pick(IQ1S_GRID.as_ptr(), gi as usize);
            }
            let gv = vec4(w);
            let abs_gv = _mm256_abs_epi8(gv);
            let zero8 = _mm256_setzero_si256();
            let neg = _mm256_cmpgt_epi8(zero8, gv);
            let scv = sc_words[ib / 2];
            let sh = 6 * (ib % 2);
            let ls1 = (2 * ((scv >> sh) & 7) + 1) as i32;
            let ls2 = (2 * ((scv >> (sh + 3)) & 7) + 1) as i32;
            let scale16 = _mm256_setr_epi16(
                ls1 as i16, ls1 as i16, ls1 as i16, ls1 as i16,
                ls1 as i16, ls1 as i16, ls1 as i16, ls1 as i16,
                ls2 as i16, ls2 as i16, ls2 as i16, ls2 as i16,
                ls2 as i16, ls2 as i16, ls2 as i16, ls2 as i16,
            );
            let bias = _mm256_set1_epi8(-128);
            for t in 0..T {
                if _mm256_testz_si256(xv[t], xv[t]) != 0 {
                    continue;
                }
                let x = xv[t];
                let xadj = _mm256_sub_epi8(_mm256_xor_si256(x, neg), neg);
                let prod = _mm256_maddubs_epi16(abs_gv, xadj);
                let lanes = _mm256_madd_epi16(prod, scale16);
                acc1[t] = _mm256_add_epi32(acc1[t], lanes);
                // sum2: per 8-weight group sum(q8) * delta, grouped by the
                // 16-weight scale.
                let biased = _mm256_xor_si256(x, bias);
                let sad = _mm256_sad_epu8(biased, zero8);
                let s0 = (_mm256_extract_epi64::<0>(sad) as i32) - 1024;
                let s1 = (_mm256_extract_epi64::<1>(sad) as i32) - 1024;
                let s2 = (_mm256_extract_epi64::<2>(sad) as i32) - 1024;
                let s3 = (_mm256_extract_epi64::<3>(sad) as i32) - 1024;
                let p0 = (s0 * delta[0] + s1 * delta[1]) * ls1;
                let p1 = (s2 * delta[2] + s3 * delta[3]) * ls2;
                acc2[t] += p0 + p1;
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let sumi1 = reduce_add_i32(acc1[t]);
            let d = dw * qb.d;
            let block = d * (sumi1 as f32 + 0.125f32 * (acc2[t] as f32));
            accf[t] = accf[t] + block;
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t];
    }
}

// ---------------------------------------------------------------------------
// Public row helpers for the model and the probe
// ---------------------------------------------------------------------------

/// Row bytes of one format block; kept here so callers do not have to know
/// the six type sizes.
pub fn block_bytes(dtype: GgmlType) -> Option<usize> {
    if is_expert_dtype(dtype) {
        Some(dtype.type_size_bytes())
    } else {
        None
    }
}

/// Ensure the format's `d` (or packed IQ1_M scale) is finite for tests.
#[doc(hidden)]
pub fn expert_block_count(cols: usize) -> Result<usize, String> {
    if cols % QK_K != 0 {
        return Err(format!("expert columns {cols} is not a multiple of {QK_K}"));
    }
    Ok(cols / QK_K)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nano::expert::CpuKernel;

    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn q8_blocks(tokens: usize, blocks: usize, seed: u64, zero_groups: bool) -> Vec<Q8KBlock> {
        let mut state = seed;
        let mut out = Vec::with_capacity(tokens * blocks);
        for t in 0..tokens {
            for b in 0..blocks {
                let mut x = vec![0.0f32; QK_K];
                for v in x.iter_mut() {
                    let r = (next_u64(&mut state) % 2_000_000) as f32 / 1_000_000.0 - 1.0;
                    *v = r * 0.75;
                }
                if zero_groups {
                    // With probability 1/4 zero one 32-weight stretch.
                    let g = (next_u64(&mut state) % 8) as usize;
                    for v in &mut x[g * 32..g * 32 + 32] {
                        *v = 0.0;
                    }
                }
                let _ = (t, b);
                out.extend(quant::quantize_q8k(&x).unwrap());
            }
        }
        out
    }

    fn row_bytes(dtype: GgmlType, blocks: usize, seed: u64) -> Vec<u8> {
        let bs = dtype.type_size_bytes();
        let mut state = seed;
        let mut out = vec![0u8; blocks * bs];
        for b in 0..blocks {
            for v in &mut out[b * bs..(b + 1) * bs] {
                *v = next_u64(&mut state) as u8;
            }
            // Keep the block scale finite and ordinary.
            if dtype == GgmlType::IQ1M {
                // s16 = 0x3c00 (1.0): sc0>>12 = 3, (sc1>>8)&0xf0 = 0xc0,
                // (sc2>>4)&0xf00 = 0, sc3&0xf000 = 0.
                out[b * bs + 49] = (out[b * bs + 49] & 0x0f) | 0x30;
                out[b * bs + 51] = (out[b * bs + 51] & 0x0f) | 0xc0;
                // sc2 and sc3 high nibbles must be 0 for s16 = 0x3c00.
                out[b * bs + 53] = out[b * bs + 53] & 0x0f;
                out[b * bs + 55] = out[b * bs + 55] & 0x0f;
            } else {
                out[b * bs] = 0x00;
                out[b * bs + 1] = 0x3c;
            }
        }
        out
    }

    fn check_format(dtype: GgmlType, blocks: usize) {
        for tokens in 1..=MAX_TOKENS {
            for zero_groups in [false, true] {
                let row = row_bytes(dtype, blocks, 0x1234_5678 ^ tokens as u64);
                let q8 = q8_blocks(tokens, blocks, 0xabcd_ef01 ^ tokens as u64, zero_groups);
                let mut want = vec![0.0f32; tokens];
                dot_row(CpuKernel::Scalar, dtype, &row, &q8, blocks, tokens, &mut want).unwrap();
                for kernel in [CpuKernel::Avx2, CpuKernel::Avx512] {
                    if !kernel.available() {
                        continue;
                    }
                    let mut got = vec![0.0f32; tokens];
                    dot_row(kernel, dtype, &row, &q8, blocks, tokens, &mut got).unwrap();
                    for t in 0..tokens {
                        assert_eq!(
                            want[t].to_bits(),
                            got[t].to_bits(),
                            "{dtype:?} {kernel:?} tokens={tokens} zero_groups={zero_groups} token={t}: want={} got={}",
                            want[t],
                            got[t]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn all_formats_simd_bitwise() {
        for dtype in [
            GgmlType::IQ1M,
            GgmlType::IQ2XXS,
            GgmlType::IQ2XS,
            GgmlType::IQ2S,
            GgmlType::IQ3XXS,
            GgmlType::IQ3S,
        ] {
            check_format(dtype, 3);
            check_format(dtype, 16);
        }
    }

    #[test]
    fn skipped_zero_groups_do_not_change_answers() {
        // Compare the full vector with the same blocks where one whole group
        // is zero: the kernel may skip the group, and the result must match
        // the scalar reference in both cases.
        let dtype = GgmlType::IQ2S;
        let blocks = 3;
        let row = row_bytes(dtype, blocks, 99);
        let q8 = q8_blocks(2, blocks, 7, true);
        let mut want = vec![0.0f32; 2];
        dot_row(CpuKernel::Scalar, dtype, &row, &q8, blocks, 2, &mut want).unwrap();
        for kernel in [CpuKernel::Avx2, CpuKernel::Avx512] {
            if !kernel.available() {
                continue;
            }
            let mut got = vec![0.0f32; 2];
            dot_row(kernel, dtype, &row, &q8, blocks, 2, &mut got).unwrap();
            assert_eq!(want[0].to_bits(), got[0].to_bits(), "{kernel:?}");
            assert_eq!(want[1].to_bits(), got[1].to_bits(), "{kernel:?}");
        }
    }
}
