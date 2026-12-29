#![allow(unsafe_op_in_unsafe_fn)]
//! AVX-512 VNNI expert kernels.
//!
//! The arithmetic rules are the same as the AVX2 kernels: integer sums inside
//! one 256-weight block, one f32 value per block, increasing block order and
//! the format's final constant factor.  VNNI's `vpdpbusd` computes
//! `sum(unsigned_byte * signed_byte)` over four bytes into each i32 lane; the
//! weight magnitude is the unsigned operand and the sign-adjusted Q8_K value
//! is the signed operand, exactly like `maddubs` + `madd` in the AVX2 path.
//!
//! Two 32-weight groups (64 bytes) are handled by one 512-bit operation.  The
//! per-lane i32 scale vector carries each group's (or 16-weight half's)
//! `ls = 2 * sc + 1`; a group whose 32 Q8_K bytes are zero for every token is
//! not decoded.

use std::arch::x86_64::*;

use crate::gguf::GgmlType;
use crate::nano::expert::kernels::{
    pick, rd_u16, rd_u32, reduce_add_i32, SIGN_MASKS,
};
use crate::nano::quant::{
    f16_to_f32, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KSIGNS_IQ2XS, Q8KBlock,
};

#[inline(always)]
unsafe fn reduce_add_i32_512(v: __m512i) -> i32 {
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64::<1>(v);
    reduce_add_i32(_mm256_add_epi32(lo, hi))
}

/// True when at least one of the two 32-byte halves is non-zero.
#[inline(always)]
unsafe fn halves(v: __m512i) -> (bool, bool) {
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64::<1>(v);
    (
        _mm256_testz_si256(lo, lo) == 0,
        _mm256_testz_si256(hi, hi) == 0,
    )
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
pub unsafe fn dispatch_avx512(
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
        1 => dispatch_avx512_t::<1>(dtype, row, n_blocks, q8, qstride, bstride, out),
        2 => dispatch_avx512_t::<2>(dtype, row, n_blocks, q8, qstride, bstride, out),
        3 => dispatch_avx512_t::<3>(dtype, row, n_blocks, q8, qstride, bstride, out),
        4 => dispatch_avx512_t::<4>(dtype, row, n_blocks, q8, qstride, bstride, out),
        other => Err(format!(
            "expert kernels support 1..={} tokens, got {other}",
            crate::nano::expert::kernels::MAX_TOKENS
        )),
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn dispatch_avx512_t<const T: usize>(
    dtype: GgmlType,
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) -> Result<(), String> {
    match dtype {
        GgmlType::IQ2XXS => iq2xxs_avx512::<T>(row, n_blocks, q8, qstride, bstride, out),
        GgmlType::IQ2XS => iq2xs_avx512::<T>(row, n_blocks, q8, qstride, bstride, out),
        GgmlType::IQ2S => iq2s_avx512::<T>(row, n_blocks, q8, qstride, bstride, out),
        GgmlType::IQ3XXS => iq3xxs_avx512::<T>(row, n_blocks, q8, qstride, bstride, out),
        GgmlType::IQ3S => iq3s_avx512::<T>(row, n_blocks, q8, qstride, bstride, out),
        GgmlType::IQ1M => iq1m_avx512::<T>(row, n_blocks, q8, qstride, bstride, out),
        other => return Err(format!("{other:?} is not a supported expert format")),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Format kernels
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn iq2xxs_avx512<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    const BLOCK: usize = 66;
    let zero512 = _mm512_setzero_si512();
    let mut accf = [0.0f32; T];
    for b in 0..n_blocks {
        let p = row.add(b * BLOCK);
        let dw = f16_to_f32(rd_u16(p, 0));
        let mut acc = [_mm512_setzero_si512(); T];
        for pair in 0..4 {
            let mut xv = [_mm512_setzero_si512(); T];
            let mut active = [false; T];
            let mut active_a = false;
            let mut active_b = false;
            for t in 0..T {
                let qb = &*q8.add(t * qstride + b * bstride);
                let v = _mm512_loadu_si512(qb.qs.as_ptr().add(pair * 64) as *const __m512i);
                xv[t] = v;
                let (a, bb) = halves(v);
                active[t] = a || bb;
                active_a |= a;
                active_b |= bb;
            }
            if !active_a && !active_b {
                continue;
            }
            let mut w = [0u64; 8];
            let mut s = [0u64; 8];
            let mut scale_arr = [0i32; 16];
            for side in 0..2 {
                let is_active = if side == 0 { active_a } else { active_b };
                if !is_active {
                    continue;
                }
                let ib = pair * 2 + side;
                let aux0 = rd_u32(p, 2 + 8 * ib);
                let aux1 = rd_u32(p, 6 + 8 * ib);
                for l in 0..4 {
                    let gi = ((aux0 >> (8 * l)) & 0xff) as usize;
                    let si = ((aux1 >> (7 * l)) & 127) as usize;
                    w[side * 4 + l] = pick(IQ2XXS_GRID.as_ptr(), gi);
                    s[side * 4 + l] = pick(
                        SIGN_MASKS.as_ptr(),
                        pick(KSIGNS_IQ2XS.as_ptr(), si) as usize,
                    );
                }
                let ls = (2 * ((aux1 >> 28) as i32) + 1) as i32;
                for lane in 0..8 {
                    scale_arr[side * 8 + lane] = ls;
                }
            }
            let wv = _mm512_loadu_si512(w.as_ptr() as *const __m512i);
            let sv = _mm512_loadu_si512(s.as_ptr() as *const __m512i);
            let scale = _mm512_loadu_si512(scale_arr.as_ptr() as *const __m512i);
            for t in 0..T {
                if !active[t] {
                    continue;
                }
                let xadj = _mm512_sub_epi8(_mm512_xor_si512(xv[t], sv), sv);
                let dots = _mm512_dpbusd_epi32(zero512, wv, xadj);
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(dots, scale));
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let bsum = reduce_add_i32_512(acc[t]);
            let d = dw * qb.d;
            accf[t] = accf[t] + d * (bsum as f32);
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t] * 0.125f32;
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn iq2xs_avx512<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    const BLOCK: usize = 74;
    let zero512 = _mm512_setzero_si512();
    let mut accf = [0.0f32; T];
    for b in 0..n_blocks {
        let p = row.add(b * BLOCK);
        let dw = f16_to_f32(rd_u16(p, 0));
        let mut acc = [_mm512_setzero_si512(); T];
        for pair in 0..4 {
            let mut xv = [_mm512_setzero_si512(); T];
            let mut active = [false; T];
            let mut active_a = false;
            let mut active_b = false;
            for t in 0..T {
                let qb = &*q8.add(t * qstride + b * bstride);
                let v = _mm512_loadu_si512(qb.qs.as_ptr().add(pair * 64) as *const __m512i);
                xv[t] = v;
                let (a, bb) = halves(v);
                active[t] = a || bb;
                active_a |= a;
                active_b |= bb;
            }
            if !active_a && !active_b {
                continue;
            }
            let mut w = [0u64; 8];
            let mut s = [0u64; 8];
            let mut scale_arr = [0i32; 16];
            for side in 0..2 {
                let is_active = if side == 0 { active_a } else { active_b };
                if !is_active {
                    continue;
                }
                let ib = pair * 2 + side;
                for l in 0..4 {
                    let q = rd_u16(p, 2 + 2 * (4 * ib + l)) as u32;
                    w[side * 4 + l] = pick(IQ2XS_GRID.as_ptr(), (q & 511) as usize);
                    s[side * 4 + l] = pick(
                        SIGN_MASKS.as_ptr(),
                        pick(KSIGNS_IQ2XS.as_ptr(), (q >> 9) as usize) as usize,
                    );
                }
                let sc = *p.add(66 + ib) as i32;
                let ls1 = 2 * (sc & 15) + 1;
                let ls2 = 2 * (sc >> 4) + 1;
                for lane in 0..4 {
                    scale_arr[side * 8 + lane] = ls1;
                    scale_arr[side * 8 + 4 + lane] = ls2;
                }
            }
            let wv = _mm512_loadu_si512(w.as_ptr() as *const __m512i);
            let sv = _mm512_loadu_si512(s.as_ptr() as *const __m512i);
            let scale = _mm512_loadu_si512(scale_arr.as_ptr() as *const __m512i);
            for t in 0..T {
                if !active[t] {
                    continue;
                }
                let xadj = _mm512_sub_epi8(_mm512_xor_si512(xv[t], sv), sv);
                let dots = _mm512_dpbusd_epi32(zero512, wv, xadj);
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(dots, scale));
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let bsum = reduce_add_i32_512(acc[t]);
            let d = dw * qb.d;
            accf[t] = accf[t] + d * (bsum as f32);
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t] * 0.125f32;
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn iq2s_avx512<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    const BLOCK: usize = 82;
    let zero512 = _mm512_setzero_si512();
    let mut accf = [0.0f32; T];
    for b in 0..n_blocks {
        let p = row.add(b * BLOCK);
        let dw = f16_to_f32(rd_u16(p, 0));
        let mut acc = [_mm512_setzero_si512(); T];
        for pair in 0..4 {
            let mut xv = [_mm512_setzero_si512(); T];
            let mut active = [false; T];
            let mut active_a = false;
            let mut active_b = false;
            for t in 0..T {
                let qb = &*q8.add(t * qstride + b * bstride);
                let v = _mm512_loadu_si512(qb.qs.as_ptr().add(pair * 64) as *const __m512i);
                xv[t] = v;
                let (a, bb) = halves(v);
                active[t] = a || bb;
                active_a |= a;
                active_b |= bb;
            }
            if !active_a && !active_b {
                continue;
            }
            let mut w = [0u64; 8];
            let mut s = [0u64; 8];
            let mut scale_arr = [0i32; 16];
            for side in 0..2 {
                let is_active = if side == 0 { active_a } else { active_b };
                if !is_active {
                    continue;
                }
                let ib = pair * 2 + side;
                let qs4 = rd_u32(p, 2 + 4 * ib);
                let sg4 = rd_u32(p, 34 + 4 * ib);
                let qh = *p.add(66 + ib) as u32;
                for l in 0..4 {
                    let gi =
                        (((qs4 >> (8 * l)) & 0xff) | ((qh << (8 - 2 * l)) & 0x300)) as usize;
                    let si = ((sg4 >> (8 * l)) & 0xff) as usize;
                    w[side * 4 + l] = pick(IQ2S_GRID.as_ptr(), gi);
                    s[side * 4 + l] = pick(SIGN_MASKS.as_ptr(), si);
                }
                let sc = *p.add(74 + ib) as i32;
                let ls1 = 2 * (sc & 15) + 1;
                let ls2 = 2 * (sc >> 4) + 1;
                for lane in 0..4 {
                    scale_arr[side * 8 + lane] = ls1;
                    scale_arr[side * 8 + 4 + lane] = ls2;
                }
            }
            let wv = _mm512_loadu_si512(w.as_ptr() as *const __m512i);
            let sv = _mm512_loadu_si512(s.as_ptr() as *const __m512i);
            let scale = _mm512_loadu_si512(scale_arr.as_ptr() as *const __m512i);
            for t in 0..T {
                if !active[t] {
                    continue;
                }
                let xadj = _mm512_sub_epi8(_mm512_xor_si512(xv[t], sv), sv);
                let dots = _mm512_dpbusd_epi32(zero512, wv, xadj);
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(dots, scale));
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let bsum = reduce_add_i32_512(acc[t]);
            let d = dw * qb.d;
            accf[t] = accf[t] + d * (bsum as f32);
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t] * 0.125f32;
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn iq3xxs_avx512<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    const BLOCK: usize = 98;
    let zero512 = _mm512_setzero_si512();
    let mut accf = [0.0f32; T];
    for b in 0..n_blocks {
        let p = row.add(b * BLOCK);
        let dw = f16_to_f32(rd_u16(p, 0));
        let mut acc = [_mm512_setzero_si512(); T];
        for pair in 0..4 {
            let mut xv = [_mm512_setzero_si512(); T];
            let mut active = [false; T];
            let mut active_a = false;
            let mut active_b = false;
            for t in 0..T {
                let qb = &*q8.add(t * qstride + b * bstride);
                let v = _mm512_loadu_si512(qb.qs.as_ptr().add(pair * 64) as *const __m512i);
                xv[t] = v;
                let (a, bb) = halves(v);
                active[t] = a || bb;
                active_a |= a;
                active_b |= bb;
            }
            if !active_a && !active_b {
                continue;
            }
            let mut w = [0u64; 8];
            let mut s = [0u64; 8];
            let mut scale_arr = [0i32; 16];
            for side in 0..2 {
                let is_active = if side == 0 { active_a } else { active_b };
                if !is_active {
                    continue;
                }
                let ib = pair * 2 + side;
                let aux = rd_u32(p, 66 + 4 * ib);
                for l in 0..4 {
                    let g1 =
                        pick(IQ3XXS_GRID.as_ptr(), *p.add(2 + 8 * ib + 2 * l) as usize) as u64;
                    let g2 = pick(IQ3XXS_GRID.as_ptr(), *p.add(3 + 8 * ib + 2 * l) as usize)
                        as u64;
                    w[side * 4 + l] = (g2 << 32) | g1;
                    let si = ((aux >> (7 * l)) & 127) as usize;
                    s[side * 4 + l] = pick(
                        SIGN_MASKS.as_ptr(),
                        pick(KSIGNS_IQ2XS.as_ptr(), si) as usize,
                    );
                }
                let ls = (2 * ((aux >> 28) as i32) + 1) as i32;
                for lane in 0..8 {
                    scale_arr[side * 8 + lane] = ls;
                }
            }
            let wv = _mm512_loadu_si512(w.as_ptr() as *const __m512i);
            let sv = _mm512_loadu_si512(s.as_ptr() as *const __m512i);
            let scale = _mm512_loadu_si512(scale_arr.as_ptr() as *const __m512i);
            for t in 0..T {
                if !active[t] {
                    continue;
                }
                let xadj = _mm512_sub_epi8(_mm512_xor_si512(xv[t], sv), sv);
                let dots = _mm512_dpbusd_epi32(zero512, wv, xadj);
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(dots, scale));
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let bsum = reduce_add_i32_512(acc[t]);
            let d = dw * qb.d;
            accf[t] = accf[t] + d * (bsum as f32);
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t] * 0.25f32;
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn iq3s_avx512<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    const BLOCK: usize = 110;
    let zero512 = _mm512_setzero_si512();
    let mut accf = [0.0f32; T];
    for b in 0..n_blocks {
        let p = row.add(b * BLOCK);
        let dw = f16_to_f32(rd_u16(p, 0));
        let mut acc = [_mm512_setzero_si512(); T];
        for pair in 0..4 {
            let mut xv = [_mm512_setzero_si512(); T];
            let mut active = [false; T];
            let mut active_a = false;
            let mut active_b = false;
            for t in 0..T {
                let qb = &*q8.add(t * qstride + b * bstride);
                let v = _mm512_loadu_si512(qb.qs.as_ptr().add(pair * 64) as *const __m512i);
                xv[t] = v;
                let (a, bb) = halves(v);
                active[t] = a || bb;
                active_a |= a;
                active_b |= bb;
            }
            if !active_a && !active_b {
                continue;
            }
            let sc = *p.add(106 + pair) as i32;
            let ls_pair = [2 * (sc & 15) + 1, 2 * (sc >> 4) + 1];
            let mut w = [0u64; 8];
            let mut s = [0u64; 8];
            let mut scale_arr = [0i32; 16];
            for side in 0..2 {
                let is_active = if side == 0 { active_a } else { active_b };
                if !is_active {
                    continue;
                }
                let qh = *p.add(66 + 2 * pair + side) as u32;
                let qs_off = 2 + 16 * pair + 8 * side;
                let signs_off = 74 + 8 * pair + 4 * side;
                for l in 0..4 {
                    let g1i = (*p.add(qs_off + 2 * l) as u32) | ((qh << (8 - 2 * l)) & 256);
                    let g2i = (*p.add(qs_off + 2 * l + 1) as u32) | ((qh << (7 - 2 * l)) & 256);
                    let g1 = pick(IQ3S_GRID.as_ptr(), g1i as usize) as u64;
                    let g2 = pick(IQ3S_GRID.as_ptr(), g2i as usize) as u64;
                    w[side * 4 + l] = (g2 << 32) | g1;
                    s[side * 4 + l] = pick(SIGN_MASKS.as_ptr(), *p.add(signs_off + l) as usize);
                }
                for lane in 0..8 {
                    scale_arr[side * 8 + lane] = ls_pair[side];
                }
            }
            let wv = _mm512_loadu_si512(w.as_ptr() as *const __m512i);
            let sv = _mm512_loadu_si512(s.as_ptr() as *const __m512i);
            let scale = _mm512_loadu_si512(scale_arr.as_ptr() as *const __m512i);
            for t in 0..T {
                if !active[t] {
                    continue;
                }
                let xadj = _mm512_sub_epi8(_mm512_xor_si512(xv[t], sv), sv);
                let dots = _mm512_dpbusd_epi32(zero512, wv, xadj);
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(dots, scale));
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let bsum = reduce_add_i32_512(acc[t]);
            let d = dw * qb.d;
            accf[t] = accf[t] + d * (bsum as f32);
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t];
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn iq1m_avx512<const T: usize>(
    row: *const u8,
    n_blocks: usize,
    q8: *const Q8KBlock,
    qstride: usize,
    bstride: usize,
    out: *mut f32,
) {
    const BLOCK: usize = 56;
    let zero512 = _mm512_setzero_si512();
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
        let mut acc1 = [_mm512_setzero_si512(); T];
        let mut acc2 = [0i32; T];
        for pair in 0..4 {
            let mut xv = [_mm512_setzero_si512(); T];
            let mut active = [false; T];
            let mut active_a = false;
            let mut active_b = false;
            for t in 0..T {
                let qb = &*q8.add(t * qstride + b * bstride);
                let v = _mm512_loadu_si512(qb.qs.as_ptr().add(pair * 64) as *const __m512i);
                xv[t] = v;
                let (a, bb) = halves(v);
                active[t] = a || bb;
                active_a |= a;
                active_b |= bb;
            }
            if !active_a && !active_b {
                continue;
            }
            let mut w = [0u64; 8];
            let mut scale_arr = [0i32; 16];
            let mut deltas = [[0i32; 4]; 2];
            let mut ls = [[0i32; 2]; 2];
            for side in 0..2 {
                let is_active = if side == 0 { active_a } else { active_b };
                if !is_active {
                    continue;
                }
                let ib = pair * 2 + side;
                let qh0 = *p.add(32 + 2 * ib);
                let qh1 = *p.add(33 + 2 * ib);
                deltas[side] = [
                    if qh0 & 0x08 != 0 { -1 } else { 1 },
                    if qh0 & 0x80 != 0 { -1 } else { 1 },
                    if qh1 & 0x08 != 0 { -1 } else { 1 },
                    if qh1 & 0x80 != 0 { -1 } else { 1 },
                ];
                for l in 0..4 {
                    let qh = if l < 2 { qh0 } else { qh1 } as u16;
                    let gi = (*p.add(4 * ib + l) as u16) | ((qh << (8 - 4 * (l % 2))) & 0x700);
                    w[side * 4 + l] = pick(IQ1S_GRID.as_ptr(), gi as usize);
                }
                let scv = sc_words[ib / 2];
                let sh = 6 * (ib % 2);
                let l1 = (2 * ((scv >> sh) & 7) + 1) as i32;
                let l2 = (2 * ((scv >> (sh + 3)) & 7) + 1) as i32;
                ls[side] = [l1, l2];
                for lane in 0..4 {
                    scale_arr[side * 8 + lane] = l1;
                    scale_arr[side * 8 + 4 + lane] = l2;
                }
            }
            let gv = _mm512_loadu_si512(w.as_ptr() as *const __m512i);
            let abs_gv = _mm512_abs_epi8(gv);
            let neg_mask = _mm512_movepi8_mask(gv);
            let scale = _mm512_loadu_si512(scale_arr.as_ptr() as *const __m512i);
            let bias = _mm512_set1_epi8(-128);
            for t in 0..T {
                if !active[t] {
                    continue;
                }
                let x = xv[t];
                let xadj = _mm512_mask_sub_epi8(x, neg_mask, zero512, x);
                let dots = _mm512_dpbusd_epi32(zero512, abs_gv, xadj);
                acc1[t] = _mm512_add_epi32(acc1[t], _mm512_mullo_epi32(dots, scale));
                let biased = _mm512_xor_si512(x, bias);
                let sad = _mm512_sad_epu8(biased, zero512);
                let mut sums = [0u64; 8];
                _mm512_storeu_si512(sums.as_mut_ptr() as *mut __m512i, sad);
                let mut s2 = 0i32;
                for side in 0..2 {
                    let base = side * 4;
                    let s0 = (sums[base] as i32) - 1024;
                    let s1 = (sums[base + 1] as i32) - 1024;
                    let s2v = (sums[base + 2] as i32) - 1024;
                    let s3 = (sums[base + 3] as i32) - 1024;
                    let d = deltas[side];
                    let l = ls[side];
                    s2 += (s0 * d[0] + s1 * d[1]) * l[0]
                        + (s2v * d[2] + s3 * d[3]) * l[1];
                }
                acc2[t] += s2;
            }
        }
        for t in 0..T {
            let qb = &*q8.add(t * qstride + b * bstride);
            let sumi1 = reduce_add_i32_512(acc1[t]);
            let d = dw * qb.d;
            let block = d * (sumi1 as f32 + 0.125f32 * (acc2[t] as f32));
            accf[t] = accf[t] + block;
        }
    }
    for t in 0..T {
        *out.add(t) = accf[t];
    }
}
