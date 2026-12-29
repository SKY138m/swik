//! Unpacked down-matrix copies.
//!
//! An IQ2_S block packs eight weights into one grid number, so a zero input
//! column cannot be skipped without decoding the other seven.  When RAM is
//! plentiful, an expert may keep a lossless second copy of its down matrix
//! (4096 -> 768 in Nano) laid out by input column:
//!
//! * one 4-bit code per weight, with two rows packed per byte.  IQ2 formats
//!   use a signed-value code (the grids have 3 non-zero magnitudes); IQ3
//!   formats use a magnitude code plus a per-column sign bitset because their
//!   grids have 17 possible signed values (0 and 8 magnitudes with two signs),
//!   which does not fit four bits; IQ1_M packs its (gv, delta) pair into a
//!   code.  The IQ3 copy is therefore 5 bits per weight, not 4.
//! * one `ls = 2 * sc + 1` byte per row and 16-column group, in column-group
//!   order (the same 4-bit scale the original format has, expanded to 1..31);
//! * one f16 block scale per row and 256-column block (IQ1_M stores its packed
//!   `s16` scale bits).
//!
//! The layout charges the IQ2_S copy 4096*384 code bytes + 256*768 scale bytes
//! + 16*768*2 block bytes = 1,794,048 bytes (about 1.8 MB), matching the design
//! budget.  IQ3 copies are larger because their value set needs the sign
//! bitset.
//!
//! The dot kernel visits blocks in increasing order, accumulates exact integer
//! sums per row inside a block, applies the block's `d = dw * dx` and the
//! format's final constant factor in the same order as `quant::dot_row_q8k`.
//! Columns whose Q8_K value is zero are not read at all.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::gguf::GgmlType;
use crate::nano::expert::kernels::SIGN_MASKS;
use crate::nano::expert::CpuKernel;
use crate::nano::quant::{
    f16_to_f32, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KSIGNS_IQ2XS, Q8KBlock,
};

const ALIGN: usize = 64;

const IQ2_LUT: [i8; 16] = [0, 8, -8, 25, -25, 43, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const IQ3XXS_LUT: [i8; 16] = [0, 4, 12, 20, 28, 36, 44, 52, 62, 0, 0, 0, 0, 0, 0, 0];
const IQ3S_LUT: [i8; 16] = [0, 1, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0];
// code = 2 * (gv + 1) + (delta < 0 ? 0 : 1)
const IQ1M_GV_LUT: [i8; 16] = [-1, -1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const IQ1M_DELTA_LUT: [i8; 16] = [-1, 1, -1, 1, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) / a * a
}

fn needs_signs(dtype: GgmlType) -> bool {
    matches!(dtype, GgmlType::IQ3XXS | GgmlType::IQ3S)
}

fn factor(dtype: GgmlType) -> f32 {
    match dtype {
        GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S => 0.125,
        GgmlType::IQ3XXS => 0.25,
        _ => 1.0,
    }
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct DownCopyLayout {
    pub dtype: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub n_blocks: usize,
    pub n_groups16: usize,
    /// Code bytes for one column (ceil(rows / 2)).
    pub code_bytes: usize,
    /// Sign bitset bytes for one column (0 for formats whose code has a sign).
    pub sign_bytes: usize,
    pub col_stride: usize,
    pub scales_off: usize,
    pub block_scales_off: usize,
    pub total: usize,
}

impl DownCopyLayout {
    pub fn new(dtype: GgmlType, rows: usize, cols: usize) -> Result<Self, String> {
        if !matches!(
            dtype,
            GgmlType::IQ1M
                | GgmlType::IQ2XXS
                | GgmlType::IQ2XS
                | GgmlType::IQ2S
                | GgmlType::IQ3XXS
                | GgmlType::IQ3S
        ) {
            return Err(format!("{dtype:?} has no unpacked down copy"));
        }
        if rows == 0 {
            return Err("unpacked down copy needs at least one row".into());
        }
        if cols == 0 || cols % 256 != 0 {
            return Err(format!(
                "unpacked down copy needs columns divisible by 256, got {cols}"
            ));
        }
        let n_blocks = cols / 256;
        let n_groups16 = cols / 16;
        let code_bytes = (rows + 1) / 2;
        let sign_bytes = if needs_signs(dtype) { (rows + 7) / 8 } else { 0 };
        let col_stride = code_bytes + sign_bytes;
        let scales_off = align_up(cols * col_stride, ALIGN);
        let block_scales_off = align_up(scales_off + n_groups16 * rows, ALIGN);
        let total = block_scales_off + n_blocks * rows * 2;
        Ok(Self {
            dtype,
            rows,
            cols,
            n_blocks,
            n_groups16,
            code_bytes,
            sign_bytes,
            col_stride,
            scales_off,
            block_scales_off,
            total,
        })
    }
}

/// Size in bytes of the unpacked down copy for this geometry and format.
pub fn unpacked_down_bytes(dtype: GgmlType, rows: usize, cols: usize) -> Result<usize, String> {
    Ok(DownCopyLayout::new(dtype, rows, cols)?.total)
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

#[inline]
fn set_nibble(out: &mut [u8], layout: &DownCopyLayout, col: usize, row: usize, code: u8) {
    let off = col * layout.col_stride + row / 2;
    if row & 1 == 0 {
        out[off] |= code & 0x0f;
    } else {
        out[off] |= (code & 0x0f) << 4;
    }
}

#[inline]
fn set_sign(out: &mut [u8], layout: &DownCopyLayout, col: usize, row: usize, neg: bool) {
    if neg {
        let off = col * layout.col_stride + layout.code_bytes + row / 8;
        out[off] |= 1 << (row % 8);
    }
}

#[inline]
fn set_scale(out: &mut [u8], layout: &DownCopyLayout, group16: usize, row: usize, ls: i32) {
    out[layout.scales_off + group16 * layout.rows + row] = ls as u8;
}

fn iq2_code(mag: u8, neg: bool) -> Result<u8, String> {
    let base = match mag {
        0 => return Ok(0),
        8 => 1,
        25 => 3,
        43 => 5,
        other => return Err(format!("unexpected IQ2 grid magnitude {other}")),
    };
    Ok(base + u8::from(neg))
}

fn iq3_code(dtype: GgmlType, mag: u8) -> Result<u8, String> {
    let table: &[u8; 9] = if dtype == GgmlType::IQ3XXS {
        &[0, 4, 12, 20, 28, 36, 44, 52, 62]
    } else {
        &[0, 1, 3, 5, 7, 9, 11, 13, 15]
    };
    table
        .iter()
        .position(|&v| v == mag)
        .map(|i| i as u8)
        .ok_or_else(|| format!("unexpected {dtype:?} grid magnitude {mag}"))
}

fn iq1m_code(gv: i8, delta: i32) -> Result<u8, String> {
    let g = match gv {
        -1 => 0u8,
        0 => 1,
        1 => 2,
        other => return Err(format!("unexpected IQ1_M grid value {other}")),
    };
    Ok(g * 2 + if delta < 0 { 0 } else { 1 })
}

fn iq1m_s16(p: &[u8]) -> u16 {
    let sc0 = u16::from_le_bytes([p[48], p[49]]);
    let sc1 = u16::from_le_bytes([p[50], p[51]]);
    let sc2 = u16::from_le_bytes([p[52], p[53]]);
    let sc3 = u16::from_le_bytes([p[54], p[55]]);
    (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000)
}

/// Decode one row/block of the original down matrix into codes and scales.
fn decode_block(
    dtype: GgmlType,
    layout: &DownCopyLayout,
    out: &mut [u8],
    row: usize,
    b: usize,
    p: &[u8],
) -> Result<(), String> {
    let cbase = b * 256;
    match dtype {
        GgmlType::IQ2XXS => {
            for ib in 0..8 {
                let aux0 = u32::from_le_bytes([p[2 + 8 * ib], p[3 + 8 * ib], p[4 + 8 * ib], p[5 + 8 * ib]]);
                let aux1 = u32::from_le_bytes([p[6 + 8 * ib], p[7 + 8 * ib], p[8 + 8 * ib], p[9 + 8 * ib]]);
                let ls = 1 + 2 * ((aux1 >> 28) as i32);
                set_scale(out, layout, b * 16 + ib * 2, row, ls);
                set_scale(out, layout, b * 16 + ib * 2 + 1, row, ls);
                for l in 0..4 {
                    let g = IQ2XXS_GRID[((aux0 >> (8 * l)) & 0xff) as usize];
                    let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        let mag = ((g >> (8 * j)) & 0xff) as u8;
                        let code = iq2_code(mag, (signs >> j) & 1 != 0)?;
                        let col = cbase + ib * 32 + l * 8 + j;
                        set_nibble(out, layout, col, row, code);
                    }
                }
            }
        }
        GgmlType::IQ2XS => {
            for ib in 0..8 {
                let sc = p[66 + ib] as i32;
                let ls1 = 1 + 2 * (sc & 15);
                let ls2 = 1 + 2 * (sc >> 4);
                set_scale(out, layout, b * 16 + ib * 2, row, ls1);
                set_scale(out, layout, b * 16 + ib * 2 + 1, row, ls2);
                for l in 0..4 {
                    let qo = 2 + 2 * (4 * ib + l);
                    let q = u16::from_le_bytes([p[qo], p[qo + 1]]) as u32;
                    let g = IQ2XS_GRID[(q & 511) as usize];
                    let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                    for j in 0..8 {
                        let mag = ((g >> (8 * j)) & 0xff) as u8;
                        let code = iq2_code(mag, (signs >> j) & 1 != 0)?;
                        let col = cbase + ib * 32 + l * 8 + j;
                        set_nibble(out, layout, col, row, code);
                    }
                }
            }
        }
        GgmlType::IQ2S => {
            for ib in 0..8 {
                let sc = p[74 + ib] as i32;
                let ls1 = 1 + 2 * (sc & 15);
                let ls2 = 1 + 2 * (sc >> 4);
                set_scale(out, layout, b * 16 + ib * 2, row, ls1);
                set_scale(out, layout, b * 16 + ib * 2 + 1, row, ls2);
                let qh = p[66 + ib] as u32;
                for l in 0..4 {
                    let gidx = (p[2 + 4 * ib + l] as u32) | ((qh << (8 - 2 * l)) & 0x300);
                    let g = IQ2S_GRID[gidx as usize];
                    let signs = p[34 + 4 * ib + l];
                    for j in 0..8 {
                        let mag = ((g >> (8 * j)) & 0xff) as u8;
                        let code = iq2_code(mag, (signs >> j) & 1 != 0)?;
                        let col = cbase + ib * 32 + l * 8 + j;
                        set_nibble(out, layout, col, row, code);
                    }
                }
            }
        }
        GgmlType::IQ3XXS => {
            for ib in 0..8 {
                let aux = u32::from_le_bytes([
                    p[66 + 4 * ib],
                    p[67 + 4 * ib],
                    p[68 + 4 * ib],
                    p[69 + 4 * ib],
                ]);
                let ls = 1 + 2 * ((aux >> 28) as i32);
                set_scale(out, layout, b * 16 + ib * 2, row, ls);
                set_scale(out, layout, b * 16 + ib * 2 + 1, row, ls);
                for l in 0..4 {
                    let g1 = IQ3XXS_GRID[p[2 + 8 * ib + 2 * l] as usize];
                    let g2 = IQ3XXS_GRID[p[3 + 8 * ib + 2 * l] as usize];
                    let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    for j in 0..4 {
                        let v1 = ((g1 >> (8 * j)) & 0xff) as u8;
                        let code = iq3_code(dtype, v1)?;
                        let col = cbase + ib * 32 + l * 8 + j;
                        set_nibble(out, layout, col, row, code);
                        set_sign(out, layout, col, row, (signs >> j) & 1 != 0);
                        let v2 = ((g2 >> (8 * j)) & 0xff) as u8;
                        let code2 = iq3_code(dtype, v2)?;
                        let col2 = col + 4;
                        set_nibble(out, layout, col2, row, code2);
                        set_sign(out, layout, col2, row, (signs >> (j + 4)) & 1 != 0);
                    }
                }
            }
        }
        GgmlType::IQ3S => {
            for pair in 0..4 {
                let sc = p[106 + pair] as i32;
                for half in 0..2 {
                    let ib = 2 * pair + half;
                    let ls = if half == 0 {
                        1 + 2 * (sc & 15)
                    } else {
                        1 + 2 * (sc >> 4)
                    };
                    set_scale(out, layout, b * 16 + ib * 2, row, ls);
                    set_scale(out, layout, b * 16 + ib * 2 + 1, row, ls);
                    let qh = p[66 + 2 * pair + half] as u32;
                    let qs_off = 2 + 16 * pair + 8 * half;
                    let signs_off = 74 + 8 * pair + 4 * half;
                    for l in 0..4 {
                        let g1_idx = (p[qs_off + 2 * l] as u32) | ((qh << (8 - 2 * l)) & 256);
                        let g2_idx =
                            (p[qs_off + 2 * l + 1] as u32) | ((qh << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[g1_idx as usize];
                        let g2 = IQ3S_GRID[g2_idx as usize];
                        let signs = p[signs_off + l];
                        for j in 0..4 {
                            let v1 = ((g1 >> (8 * j)) & 0xff) as u8;
                            let code = iq3_code(dtype, v1)?;
                            let col = cbase + ib * 32 + l * 8 + j;
                            set_nibble(out, layout, col, row, code);
                            set_sign(out, layout, col, row, (signs >> j) & 1 != 0);
                            let v2 = ((g2 >> (8 * j)) & 0xff) as u8;
                            let code2 = iq3_code(dtype, v2)?;
                            let col2 = col + 4;
                            set_nibble(out, layout, col2, row, code2);
                            set_sign(out, layout, col2, row, (signs >> (j + 4)) & 1 != 0);
                        }
                    }
                }
            }
        }
        GgmlType::IQ1M => {
            for ib in 0..8 {
                let scv = u16::from_le_bytes([p[48 + 2 * (ib / 2)], p[49 + 2 * (ib / 2)]]);
                let sh = 6 * (ib % 2);
                let ls1 = 1 + 2 * ((scv >> sh) & 7) as i32;
                let ls2 = 1 + 2 * ((scv >> (sh + 3)) & 7) as i32;
                set_scale(out, layout, b * 16 + ib * 2, row, ls1);
                set_scale(out, layout, b * 16 + ib * 2 + 1, row, ls2);
                let qh0 = p[32 + 2 * ib];
                let qh1 = p[33 + 2 * ib];
                let delta = [
                    if qh0 & 0x08 != 0 { -1 } else { 1 },
                    if qh0 & 0x80 != 0 { -1 } else { 1 },
                    if qh1 & 0x08 != 0 { -1 } else { 1 },
                    if qh1 & 0x80 != 0 { -1 } else { 1 },
                ];
                for l in 0..4 {
                    let qh = if l < 2 { qh0 } else { qh1 } as u16;
                    let gi = (p[4 * ib + l] as u16) | ((qh << (8 - 4 * (l % 2))) & 0x700);
                    let g = IQ1S_GRID[gi as usize];
                    for j in 0..8 {
                        let gv = ((g >> (8 * j)) & 0xff) as u8 as i8;
                        let code = iq1m_code(gv, delta[l])?;
                        let col = cbase + ib * 32 + l * 8 + j;
                        set_nibble(out, layout, col, row, code);
                    }
                }
            }
        }
        other => return Err(format!("{other:?} has no unpacked down copy")),
    }
    Ok(())
}

/// Build the column-major unpacked down copy from the original packed matrix.
///
/// `original` is `rows` rows of `cols` weights in `dtype`; `out` must be at
/// least [`unpacked_down_bytes`] long.
pub fn build_unpacked_down(
    dtype: GgmlType,
    rows: usize,
    cols: usize,
    original: &[u8],
    out: &mut [u8],
) -> Result<(), String> {
    let layout = DownCopyLayout::new(dtype, rows, cols)?;
    let block_bytes = dtype.type_size_bytes();
    let row_bytes = layout.n_blocks * block_bytes;
    if original.len() != rows * row_bytes {
        return Err(format!(
            "{dtype:?} matrix {rows}x{cols} needs {} bytes, got {}",
            rows * row_bytes,
            original.len()
        ));
    }
    if out.len() < layout.total {
        return Err(format!(
            "unpacked copy needs {} bytes, buffer has {}",
            layout.total,
            out.len()
        ));
    }
    out[..layout.total].fill(0);
    for row in 0..rows {
        for b in 0..layout.n_blocks {
            let p = &original[row * row_bytes + b * block_bytes
                ..row * row_bytes + (b + 1) * block_bytes];
            let dw_bits = if dtype == GgmlType::IQ1M {
                iq1m_s16(p)
            } else {
                u16::from_le_bytes([p[0], p[1]])
            };
            let off = layout.block_scales_off + (b * rows + row) * 2;
            out[off..off + 2].copy_from_slice(&dw_bits.to_le_bytes());
            decode_block(dtype, &layout, out, row, b, p)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Dot product from the unpacked copy
// ---------------------------------------------------------------------------

#[inline]
fn code_value(dtype: GgmlType, code: u8) -> i32 {
    match dtype {
        GgmlType::IQ1M => 0, // handled separately
        GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S => IQ2_LUT[code as usize] as i32,
        GgmlType::IQ3XXS => IQ3XXS_LUT[code as usize] as i32,
        GgmlType::IQ3S => IQ3S_LUT[code as usize] as i32,
        _ => 0,
    }
}

#[inline]
fn nibble(copy: &[u8], layout: &DownCopyLayout, col: usize, row: usize) -> u8 {
    let b = copy[col * layout.col_stride + row / 2];
    if row & 1 == 0 { b & 0x0f } else { b >> 4 }
}

#[inline]
fn sign_bit(copy: &[u8], layout: &DownCopyLayout, col: usize, row: usize) -> bool {
    let b = copy[col * layout.col_stride + layout.code_bytes + row / 8];
    (b >> (row % 8)) & 1 != 0
}

/// Scalar copy dot for rows `r0..r1` of one 256-weight block.  Adds each row's
/// block value into `out[row]` (the token's row output).
fn block_scalar(
    dtype: GgmlType,
    layout: &DownCopyLayout,
    copy: &[u8],
    qs: &[i8; 256],
    b: usize,
    r0: usize,
    r1: usize,
    dx: f32,
    out: &mut [f32],
) {
    let rows = layout.rows;
    let n = r1 - r0;
    let mut sums = vec![0i32; n];
    let mut sums2 = if dtype == GgmlType::IQ1M {
        vec![0i32; n]
    } else {
        Vec::new()
    };
    for g in 0..16 {
        let g16 = b * 16 + g;
        let col_base = g16 * 16;
        let local_base = g * 16;
        if qs[local_base..local_base + 16].iter().all(|&q| q == 0) {
            continue;
        }
        let srow = layout.scales_off + g16 * rows;
        for jj in 0..16 {
            let q = qs[local_base + jj] as i32;
            if q == 0 {
                continue;
            }
            let col = col_base + jj;
            for ri in 0..n {
                let row = r0 + ri;
                let code = nibble(copy, layout, col, row);
                let ls = copy[srow + row] as i32;
                match dtype {
                    GgmlType::IQ1M => {
                        let gv = IQ1M_GV_LUT[code as usize] as i32;
                        let delta = IQ1M_DELTA_LUT[code as usize] as i32;
                        sums[ri] += gv * q * ls;
                        sums2[ri] += delta * q * ls;
                    }
                    GgmlType::IQ3XXS | GgmlType::IQ3S => {
                        let mag = code_value(dtype, code);
                        let w = if sign_bit(copy, layout, col, row) {
                            -mag
                        } else {
                            mag
                        };
                        sums[ri] += w * q * ls;
                    }
                    _ => {
                        let w = code_value(dtype, code);
                        sums[ri] += w * q * ls;
                    }
                }
            }
        }
    }
    for ri in 0..n {
        let row = r0 + ri;
        let off = layout.block_scales_off + (b * rows + row) * 2;
        let dw = f16_to_f32(u16::from_le_bytes([copy[off], copy[off + 1]]));
        let d = dw * dx;
        let block = if dtype == GgmlType::IQ1M {
            d * (sums[ri] as f32 + 0.125f32 * (sums2[ri] as f32))
        } else {
            d * (sums[ri] as f32)
        };
        out[row] = out[row] + block;
    }
}

fn dot_rows_copy_scalar(
    dtype: GgmlType,
    layout: &DownCopyLayout,
    copy: &[u8],
    q8: &[Q8KBlock],
    tokens: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let rows = layout.rows;
    let n_blocks = layout.n_blocks;
    let f = factor(dtype);
    for t in 0..tokens {
        let base = t * rows;
        out[base..base + rows].fill(0.0);
        for b in 0..n_blocks {
            let qb = &q8[t * n_blocks + b];
            // Borrow the token's output slice separately from `q8`.
            let (_, token_out) = out.split_at_mut(base);
            let token_out = &mut token_out[..rows];
            block_scalar(dtype, layout, copy, &qb.qs, b, 0, rows, qb.d, token_out);
        }
        if f != 1.0 {
            for r in 0..rows {
                out[base + r] *= f;
            }
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn accumulate_i8(
    val: std::arch::x86_64::__m256i,
    q: i32,
    ls: &[std::arch::x86_64::__m256i; 4],
    acc: &mut [std::arch::x86_64::__m256i; 4],
) {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(val);
    let hi = _mm256_extracti128_si256::<1>(val);
    let w0 = _mm256_cvtepi8_epi16(lo);
    let w1 = _mm256_cvtepi8_epi16(hi);
    let q16 = _mm256_set1_epi16(q as i16);
    let p0 = _mm256_mullo_epi16(w0, q16);
    let p1 = _mm256_mullo_epi16(w1, q16);
    let a0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(p0));
    let a1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(p0));
    let a2 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(p1));
    let a3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(p1));
    acc[0] = _mm256_add_epi32(acc[0], _mm256_mullo_epi32(a0, ls[0]));
    acc[1] = _mm256_add_epi32(acc[1], _mm256_mullo_epi32(a1, ls[1]));
    acc[2] = _mm256_add_epi32(acc[2], _mm256_mullo_epi32(a2, ls[2]));
    acc[3] = _mm256_add_epi32(acc[3], _mm256_mullo_epi32(a3, ls[3]));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_rows_copy_avx2(
    dtype: GgmlType,
    layout: &DownCopyLayout,
    copy: &[u8],
    q8: &[Q8KBlock],
    tokens: usize,
    out: &mut [f32],
) -> Result<(), String> {
    use std::arch::x86_64::*;
    let rows = layout.rows;
    let n_blocks = layout.n_blocks;
    let full_chunks = rows / 32;
    let f = factor(dtype);
    let mask = _mm_set1_epi8(0x0f);
    let iq2_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(IQ2_LUT.as_ptr() as *const __m128i));
    let iq3xxs_lut =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(IQ3XXS_LUT.as_ptr() as *const __m128i));
    let iq3s_lut =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(IQ3S_LUT.as_ptr() as *const __m128i));
    let gv_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(
        IQ1M_GV_LUT.as_ptr() as *const __m128i,
    ));
    let delta_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(
        IQ1M_DELTA_LUT.as_ptr() as *const __m128i,
    ));
    let zero = _mm256_setzero_si256();
    let is_iq1m = dtype == GgmlType::IQ1M;
    let is_iq3 = matches!(dtype, GgmlType::IQ3XXS | GgmlType::IQ3S);

    for t in 0..tokens {
        let base = t * rows;
        out[base..base + rows].fill(0.0);
        for b in 0..n_blocks {
            let qb = &q8[t * n_blocks + b];
            let qs = &qb.qs;
            let dx = qb.d;
            for chunk in 0..full_chunks {
                let row0 = chunk * 32;
                let mut acc = [zero; 4];
                let mut acc2 = [zero; 4];
                for g in 0..16 {
                    let g16 = b * 16 + g;
                    let col_base = g16 * 16;
                    let local_base = g * 16;
                    if qs[local_base..local_base + 16].iter().all(|&q| q == 0) {
                        continue;
                    }
                    let sp = copy
                        .as_ptr()
                        .add(layout.scales_off + g16 * rows + row0);
                    let lsb = _mm256_loadu_si256(sp as *const __m256i);
                    let lo128 = _mm256_castsi256_si128(lsb);
                    let hi128 = _mm256_extracti128_si256::<1>(lsb);
                    let ls = [
                        _mm256_cvtepu8_epi32(lo128),
                        _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo128)),
                        _mm256_cvtepu8_epi32(hi128),
                        _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi128)),
                    ];
                    for jj in 0..16 {
                        let q = qs[local_base + jj] as i32;
                        if q == 0 {
                            continue;
                        }
                        let col = col_base + jj;
                        let cp = copy
                            .as_ptr()
                            .add(col * layout.col_stride + chunk * 16);
                        let v = _mm_loadu_si128(cp as *const __m128i);
                        let lo = _mm_and_si128(v, mask);
                        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
                        let codes = _mm256_set_m128i(
                            _mm_unpackhi_epi8(lo, hi),
                            _mm_unpacklo_epi8(lo, hi),
                        );
                        match dtype {
                            GgmlType::IQ1M => {
                                let gv = _mm256_shuffle_epi8(gv_lut, codes);
                                let delta = _mm256_shuffle_epi8(delta_lut, codes);
                                accumulate_i8(gv, q, &ls, &mut acc);
                                accumulate_i8(delta, q, &ls, &mut acc2);
                            }
                            GgmlType::IQ3XXS | GgmlType::IQ3S => {
                                let lut = if dtype == GgmlType::IQ3XXS {
                                    iq3xxs_lut
                                } else {
                                    iq3s_lut
                                };
                                let mag = _mm256_shuffle_epi8(lut, codes);
                                let spbits = copy.as_ptr().add(
                                    col * layout.col_stride + layout.code_bytes + chunk * 4,
                                );
                                let mut sv = [0u64; 4];
                                for i in 0..4 {
                                    sv[i] = *SIGN_MASKS
                                        .get_unchecked(*spbits.add(i) as usize);
                                }
                                let sign = _mm256_loadu_si256(sv.as_ptr() as *const __m256i);
                                let val =
                                    _mm256_sub_epi8(_mm256_xor_si256(mag, sign), sign);
                                accumulate_i8(val, q, &ls, &mut acc);
                            }
                            _ => {
                                let val = _mm256_shuffle_epi8(iq2_lut, codes);
                                accumulate_i8(val, q, &ls, &mut acc);
                            }
                        }
                    }
                }
                let mut sums = [0i32; 32];
                let mut sums2 = [0i32; 32];
                _mm256_storeu_si256(sums.as_mut_ptr() as *mut __m256i, acc[0]);
                _mm256_storeu_si256(sums.as_mut_ptr().add(8) as *mut __m256i, acc[1]);
                _mm256_storeu_si256(sums.as_mut_ptr().add(16) as *mut __m256i, acc[2]);
                _mm256_storeu_si256(sums.as_mut_ptr().add(24) as *mut __m256i, acc[3]);
                if is_iq1m {
                    _mm256_storeu_si256(sums2.as_mut_ptr() as *mut __m256i, acc2[0]);
                    _mm256_storeu_si256(sums2.as_mut_ptr().add(8) as *mut __m256i, acc2[1]);
                    _mm256_storeu_si256(sums2.as_mut_ptr().add(16) as *mut __m256i, acc2[2]);
                    _mm256_storeu_si256(sums2.as_mut_ptr().add(24) as *mut __m256i, acc2[3]);
                }
                for r in 0..32 {
                    let row = row0 + r;
                    let off = layout.block_scales_off + (b * rows + row) * 2;
                    let dw = f16_to_f32(u16::from_le_bytes([copy[off], copy[off + 1]]));
                    let d = dw * dx;
                    let block = if is_iq1m {
                        d * (sums[r] as f32 + 0.125f32 * (sums2[r] as f32))
                    } else {
                        d * (sums[r] as f32)
                    };
                    out[base + row] = out[base + row] + block;
                }
            }
            let tail0 = full_chunks * 32;
            if tail0 < rows {
                let (_, token_out) = out.split_at_mut(base);
                let token_out = &mut token_out[..rows];
                block_scalar(dtype, layout, copy, qs, b, tail0, rows, dx, token_out);
            }
        }
        if f != 1.0 {
            for r in 0..rows {
                out[base + r] *= f;
            }
        }
    }
    let _ = is_iq3;
    Ok(())
}

/// Compute all rows of the down matrix from its unpacked copy.
///
/// `q8` is token-major with `cols / 256` blocks per token; `out` receives
/// `tokens * rows` f32 values in the same layout.  The AVX-512 choice uses the
/// AVX2 copy kernel (the copy path is about skipping zero columns, not VNNI).
pub fn dot_rows_unpacked(
    kernel: CpuKernel,
    dtype: GgmlType,
    rows: usize,
    cols: usize,
    copy: &[u8],
    q8: &[Q8KBlock],
    tokens: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let layout = DownCopyLayout::new(dtype, rows, cols)?;
    if copy.len() < layout.total {
        return Err(format!(
            "unpacked copy is {} bytes, layout needs {}",
            copy.len(),
            layout.total
        ));
    }
    if tokens == 0 || tokens > 4 {
        return Err(format!("copy kernel supports 1..=4 tokens, got {tokens}"));
    }
    if q8.len() != tokens * layout.n_blocks {
        return Err(format!(
            "expected {} Q8_K blocks, got {}",
            tokens * layout.n_blocks,
            q8.len()
        ));
    }
    if out.len() < tokens * rows {
        return Err(format!(
            "output has {} values, need {}",
            out.len(),
            tokens * rows
        ));
    }
    match kernel {
        CpuKernel::Scalar => dot_rows_copy_scalar(dtype, &layout, copy, q8, tokens, out),
        CpuKernel::Avx2 | CpuKernel::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                if !std::is_x86_feature_detected!("avx2") {
                    return Err("AVX2 is not available on this CPU".into());
                }
                unsafe {
                    dot_rows_copy_avx2(dtype, &layout, copy, q8, tokens, out)?;
                }
                Ok(())
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                Err("the AVX2 copy kernel is x86_64-only".into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nano::expert::CpuKernel;
    use crate::nano::quant;

    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn make_matrix(dtype: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let bs = dtype.type_size_bytes();
        let n_blocks = cols / 256;
        let mut state = seed;
        let mut out = vec![0u8; rows * n_blocks * bs];
        for r in 0..rows {
            for b in 0..n_blocks {
                let base = (r * n_blocks + b) * bs;
                for v in &mut out[base..base + bs] {
                    *v = next_u64(&mut state) as u8;
                }
                if dtype == GgmlType::IQ1M {
                    // s16 = 0x3c00 (1.0).
                    out[base + 49] = (out[base + 49] & 0x0f) | 0x30;
                    out[base + 51] = (out[base + 51] & 0x0f) | 0xc0;
                    out[base + 53] &= 0x0f;
                    out[base + 55] &= 0x0f;
                } else {
                    out[base] = 0x00;
                    out[base + 1] = 0x3c;
                }
            }
        }
        out
    }

    fn make_q8(tokens: usize, blocks: usize, seed: u64, zero_cols: bool) -> Vec<Q8KBlock> {
        let mut state = seed;
        let mut out = Vec::new();
        for _ in 0..tokens {
            for _ in 0..blocks {
                let mut x = vec![0.0f32; 256];
                for v in x.iter_mut() {
                    let r = (next_u64(&mut state) % 2_000_000) as f32 / 1_000_000.0 - 1.0;
                    *v = r * 0.75;
                }
                if zero_cols {
                    // Make roughly 3/4 of the columns zero while keeping a
                    // non-zero block max so d is ordinary.
                    for (i, v) in x.iter_mut().enumerate() {
                        if i % 4 != 0 {
                            *v = 0.0;
                        }
                    }
                }
                out.extend(quant::quantize_q8k(&x).unwrap());
            }
        }
        out
    }

    fn reference(
        dtype: GgmlType,
        rows: usize,
        cols: usize,
        matrix: &[u8],
        q8: &[Q8KBlock],
        tokens: usize,
    ) -> Vec<f32> {
        let n_blocks = cols / 256;
        let row_bytes = n_blocks * dtype.type_size_bytes();
        let mut out = vec![0.0f32; tokens * rows];
        for t in 0..tokens {
            for r in 0..rows {
                let row = &matrix[r * row_bytes..(r + 1) * row_bytes];
                out[t * rows + r] =
                    quant::dot_row_q8k(dtype, row, &q8[t * n_blocks..(t + 1) * n_blocks])
                        .unwrap();
            }
        }
        out
    }

    fn check_copy(dtype: GgmlType, rows: usize, cols: usize, tokens: usize, zero_cols: bool) {
        let matrix = make_matrix(dtype, rows, cols, 0x1234_5678 ^ rows as u64);
        let q8 = make_q8(tokens, cols / 256, 0x99aa_bbcc ^ tokens as u64, zero_cols);
        let want = reference(dtype, rows, cols, &matrix, &q8, tokens);
        let n = unpacked_down_bytes(dtype, rows, cols).unwrap();
        let mut copy = vec![0u8; n];
        build_unpacked_down(dtype, rows, cols, &matrix, &mut copy).unwrap();
        for kernel in [CpuKernel::Scalar, CpuKernel::Avx2, CpuKernel::Avx512] {
            if !kernel.available() {
                continue;
            }
            let mut got = vec![0.0f32; tokens * rows];
            dot_rows_unpacked(kernel, dtype, rows, cols, &copy, &q8, tokens, &mut got).unwrap();
            for i in 0..want.len() {
                assert_eq!(
                    want[i].to_bits(),
                    got[i].to_bits(),
                    "{dtype:?} {kernel:?} tokens={tokens} zero_cols={zero_cols} index={i}: want={} got={}",
                    want[i],
                    got[i]
                );
            }
        }
    }

    #[test]
    fn copy_sizes_match_budget() {
        assert_eq!(
            unpacked_down_bytes(GgmlType::IQ2S, 768, 4096).unwrap(),
            1_794_048
        );
        assert_eq!(
            unpacked_down_bytes(GgmlType::IQ3XXS, 768, 4096).unwrap(),
            2_187_264
        );
        assert_eq!(
            unpacked_down_bytes(GgmlType::IQ1M, 768, 4096).unwrap(),
            1_794_048
        );
    }

    #[test]
    fn all_formats_copy_bitwise() {
        for dtype in [
            GgmlType::IQ1M,
            GgmlType::IQ2XXS,
            GgmlType::IQ2XS,
            GgmlType::IQ2S,
            GgmlType::IQ3XXS,
            GgmlType::IQ3S,
        ] {
            for tokens in 1..=4 {
                check_copy(dtype, 64, 512, tokens, false);
                check_copy(dtype, 64, 512, tokens, true);
            }
        }
    }

    #[test]
    fn nano_geometry_copy_bitwise() {
        for dtype in [GgmlType::IQ1M, GgmlType::IQ2S, GgmlType::IQ3XXS, GgmlType::IQ3S] {
            check_copy(dtype, 768, 4096, 1, true);
        }
    }
}
