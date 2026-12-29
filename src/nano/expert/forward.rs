//! Full CPU expert computation: up projection, activation, Q8_K quantization
//! and down projection.
//!
//! The Q8_K quantization and `dot_row_q8k` rules match the CPU reference.
//! The activation `relu_sqr` matches the GPU device `tanhf` lowering bit for
//! bit (see [`super::activation`]), so the CPU expert path produces the same
//! answers as the GPU expert kernels.  Rows of the up and down matrices are
//! computed by the CPU expert kernels; multi-token calls reuse one weight decode
//! across 1..=4 tokens per row.  When an unpacked down copy is available, the
//! down projection uses the zero-column-skipping copy kernel.

use crate::gguf::GgmlType;
use crate::nano::expert::activation::relu_sqr;
use crate::nano::expert::copy::dot_rows_unpacked;
use crate::nano::expert::kernels::{dot_row, MAX_TOKENS};
use crate::nano::expert::CpuKernel;
use crate::nano::quant;

/// Compute up -> activation -> down for one expert and 1..=4 tokens.
///
/// * `latent` is `tokens * d` f32, token-major (the `ffn_latent_down` result).
/// * `up` is `f` rows of `d` weights in `up_dtype`.
/// * `down` is `d` rows of `f` weights in `down_dtype`; it may be empty when
///   `down_copy` is supplied.
/// * `down_copy` is an unpacked down copy built by
///   [`super::copy::build_unpacked_down`].
/// * `up_out`, if given, receives the pre-activation up values (`tokens * f`).
/// * `down_out` receives the down values (`tokens * d`).
///
/// The same inputs must produce bitwise-identical output for every available
/// kernel and for the slow CPU reference.
pub fn expert_forward(
    kernel: CpuKernel,
    up_dtype: GgmlType,
    down_dtype: GgmlType,
    d: usize,
    f: usize,
    up: &[u8],
    down: &[u8],
    down_copy: Option<&[u8]>,
    latent: &[f32],
    tokens: usize,
    up_out: Option<&mut [f32]>,
    down_out: &mut [f32],
) -> Result<(), String> {
    if tokens == 0 || tokens > MAX_TOKENS {
        return Err(format!(
            "expert forward supports 1..={MAX_TOKENS} tokens, got {tokens}"
        ));
    }
    if d == 0 || d % 256 != 0 {
        return Err(format!("expert latent size {d} is not a multiple of 256"));
    }
    if f == 0 || f % 256 != 0 {
        return Err(format!("expert width {f} is not a multiple of 256"));
    }
    if latent.len() != tokens * d {
        return Err(format!(
            "latent has {} values, expected {}",
            latent.len(),
            tokens * d
        ));
    }
    if let Some(uo) = up_out.as_ref() {
        if uo.len() < tokens * f {
            return Err(format!(
                "up output has {} values, expected {}",
                uo.len(),
                tokens * f
            ));
        }
    }
    if down_out.len() < tokens * d {
        return Err(format!(
            "down output has {} values, expected {}",
            down_out.len(),
            tokens * d
        ));
    }
    let up_blocks = d / 256;
    let down_blocks = f / 256;
    let up_row_bytes = up_blocks * up_dtype.type_size_bytes();
    let down_row_bytes = down_blocks * down_dtype.type_size_bytes();
    if up.len() != f * up_row_bytes {
        return Err(format!(
            "up matrix: expected {} bytes, got {}",
            f * up_row_bytes,
            up.len()
        ));
    }
    if down_copy.is_none() && down.len() != d * down_row_bytes {
        return Err(format!(
            "down matrix: expected {} bytes, got {}",
            d * down_row_bytes,
            down.len()
        ));
    }

    let q8_latent = quant::quantize_q8k(latent)?;

    let mut values = vec![0.0f32; tokens * f];
    for r in 0..f {
        let row = &up[r * up_row_bytes..(r + 1) * up_row_bytes];
        let mut tmp = [0.0f32; MAX_TOKENS];
        dot_row(
            kernel,
            up_dtype,
            row,
            &q8_latent,
            up_blocks,
            tokens,
            &mut tmp,
        )?;
        for t in 0..tokens {
            values[t * f + r] = tmp[t];
        }
    }
    if let Some(uo) = up_out {
        uo[..tokens * f].copy_from_slice(&values);
    }
    for v in values.iter_mut() {
        *v = relu_sqr(*v);
    }
    let q8_act = quant::quantize_q8k(&values)?;

    if let Some(copy) = down_copy {
        dot_rows_unpacked(kernel, down_dtype, d, f, copy, &q8_act, tokens, down_out)?;
    } else {
        for r in 0..d {
            let row = &down[r * down_row_bytes..(r + 1) * down_row_bytes];
            let mut tmp = [0.0f32; MAX_TOKENS];
            dot_row(
                kernel,
                down_dtype,
                row,
                &q8_act,
                down_blocks,
                tokens,
                &mut tmp,
            )?;
            for t in 0..tokens {
                down_out[t * d + r] = tmp[t];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nano::expert::copy::build_unpacked_down;
    use crate::nano::quant::{self, Q8KBlock};

    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn matrix(dtype: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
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

    fn latent(tokens: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..tokens * d)
            .map(|_| {
                let r = (next_u64(&mut state) % 2_000_000) as f32 / 1_000_000.0 - 1.0;
                r * 1.5
            })
            .collect()
    }

    fn reference(
        up_dtype: GgmlType,
        down_dtype: GgmlType,
        d: usize,
        f: usize,
        up: &[u8],
        down: &[u8],
        latent: &[f32],
        tokens: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let up_blocks = d / 256;
        let down_blocks = f / 256;
        let up_row = up_blocks * up_dtype.type_size_bytes();
        let down_row = down_blocks * down_dtype.type_size_bytes();
        let mut up_out = vec![0.0f32; tokens * f];
        let mut down_out = vec![0.0f32; tokens * d];
        for t in 0..tokens {
            let q8_latent: Vec<Q8KBlock> =
                quant::quantize_q8k(&latent[t * d..(t + 1) * d]).unwrap();
            let mut act = vec![0.0f32; f];
            for r in 0..f {
                let row = &up[r * up_row..(r + 1) * up_row];
                let v = quant::dot_row_q8k(up_dtype, row, &q8_latent).unwrap();
                up_out[t * f + r] = v;
                act[r] = relu_sqr(v);
            }
            let q8_act = quant::quantize_q8k(&act).unwrap();
            for r in 0..d {
                let row = &down[r * down_row..(r + 1) * down_row];
                down_out[t * d + r] = quant::dot_row_q8k(down_dtype, row, &q8_act).unwrap();
            }
        }
        (up_out, down_out)
    }

    #[test]
    fn forward_all_formats_and_copy() {
        let d = 256;
        let f = 512;
        for (case, (up_dtype, down_dtype)) in [
            (GgmlType::IQ2XXS, GgmlType::IQ1M),
            (GgmlType::IQ2XS, GgmlType::IQ2S),
            (GgmlType::IQ2S, GgmlType::IQ3XXS),
            (GgmlType::IQ3XXS, GgmlType::IQ3S),
            (GgmlType::IQ3S, GgmlType::IQ2S),
            (GgmlType::IQ1M, GgmlType::IQ2XXS),
        ]
        .into_iter()
        .enumerate()
        {
            let up = matrix(up_dtype, f, d, 0x1111 + case as u64);
            let down = matrix(down_dtype, d, f, 0x2222 + case as u64);
            let mut copy = vec![
                0u8;
                crate::nano::expert::copy::unpacked_down_bytes(down_dtype, d, f).unwrap()
            ];
            build_unpacked_down(down_dtype, d, f, &down, &mut copy).unwrap();
            for tokens in 1..=4 {
                let lat = latent(tokens, d, 0x3333 ^ tokens as u64);
                let (want_up, want_down) =
                    reference(up_dtype, down_dtype, d, f, &up, &down, &lat, tokens);
                for kernel in [CpuKernel::Scalar, CpuKernel::Avx2, CpuKernel::Avx512] {
                    if !kernel.available() {
                        continue;
                    }
                    for use_copy in [false, true] {
                        let mut up_out = vec![0.0f32; tokens * f];
                        let mut down_out = vec![0.0f32; tokens * d];
                        expert_forward(
                            kernel,
                            up_dtype,
                            down_dtype,
                            d,
                            f,
                            &up,
                            if use_copy { &[] } else { &down },
                            if use_copy { Some(&copy) } else { None },
                            &lat,
                            tokens,
                            Some(&mut up_out),
                            &mut down_out,
                        )
                        .unwrap();
                        assert_eq!(
                            want_up.len(),
                            up_out.len(),
                            "{up_dtype:?}/{down_dtype:?} {kernel:?} tokens={tokens}"
                        );
                        for i in 0..want_up.len() {
                            assert_eq!(
                                want_up[i].to_bits(),
                                up_out[i].to_bits(),
                                "up {up_dtype:?}/{down_dtype:?} {kernel:?} tokens={tokens} copy={use_copy} i={i}"
                            );
                        }
                        for i in 0..want_down.len() {
                            assert_eq!(
                                want_down[i].to_bits(),
                                down_out[i].to_bits(),
                                "down {up_dtype:?}/{down_dtype:?} {kernel:?} tokens={tokens} copy={use_copy} i={i}"
                            );
                        }
                    }
                }
            }
        }
    }

}
