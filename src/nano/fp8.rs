//! The FP8 cache format on the CPU: E4M3 values in groups of
//! [`FP8_KV_GROUP`](super::config::FP8_KV_GROUP) that share a power-of-two
//! scale.  The kernels in `hip/nano_sparse.hip` do the same on the GPU; this
//! copy decodes rows for checks and says what the kernels must produce.

/// Largest finite E4M3 value.
const E4M3_MAX: f32 = 448.0;

/// One group as E4M3 codes and its scale byte, the f32 exponent field of
/// `256 * scale`.
///
/// The scale is the smallest power of two that keeps every value within 448.
/// A group with a NaN or an infinity gets the byte 255 and decodes to no finite
/// number.
pub fn encode_group(values: &[f32]) -> (Vec<u8>, u8) {
    // Compared as integers, a NaN is above every number.
    let amax = values.iter().map(|v| v.abs().to_bits()).max().unwrap_or(0);
    // 448 is 1.75 * 2^8: the exponent goes up by one for a mantissa above 1.75.
    let exponent = match ((amax as u64 + 0x1f_ffff) >> 23).min(255) as u32 {
        // Below 2^-119 the group is stored as zeros, with any scale.
        0..8 => 127,
        e => e,
    };
    let inverse = f32::from_bits((262 - exponent) << 23);
    let codes = values.iter().map(|&v| encode(v, inverse)).collect();
    (codes, exponent as u8)
}

fn encode(v: f32, inverse_scale: f32) -> u8 {
    let y = (v.abs() * inverse_scale).min(E4M3_MAX);
    let code = if y < 1.0 / 64.0 {
        // Subnormal numbers are multiples of 2^-9; 8 of them are the first
        // normal one.
        (y * 512.0).round_ties_even() as u8
    } else {
        let e = (y.to_bits() >> 23) as i32 - 127;
        let eighths = (y * f32::powi(2.0, 3 - e)).round_ties_even() as i32;
        ((e + 6) * 8 + eighths) as u8
    };
    code | if v.is_sign_negative() { 0x80 } else { 0 }
}

/// The value of one code in a group with this scale byte.
pub fn decode(code: u8, exponent: u8) -> f32 {
    let mantissa = (code & 7) as f32;
    let magnitude = match (code >> 3 & 15) as i32 {
        0 => mantissa * f32::powi(2.0, -9),
        e => (8.0 + mantissa) * f32::powi(2.0, e - 10),
    };
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    // Divided by 256 first, so that the product cannot overflow on the way.
    sign * (magnitude / 256.0) * f32::from_bits((exponent as u32) << 23)
}

/// `values` after a round trip through the cache.
pub fn round_trip(values: &[f32]) -> Vec<f32> {
    values
        .chunks(super::config::FP8_KV_GROUP)
        .flat_map(|group| {
            let (codes, exponent) = encode_group(group);
            codes.into_iter().map(move |c| decode(c, exponent))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scale(exponent: u8) -> f32 {
        f32::from_bits((exponent as u32) << 23) / 256.0
    }

    #[test]
    fn known_codes() {
        // The largest value picks the scale 1, so the codes are plain E4M3.
        let (codes, e) = encode_group(&[448.0, 1.0, -1.0, 0.0, -0.0, 1.125, 240.0]);
        assert_eq!(scale(e), 1.0);
        assert_eq!(codes, [0x7e, 0x38, 0xb8, 0x00, 0x80, 0x39, 0x77]);
        // Smallest subnormal and smallest normal number.
        let (codes, _) = encode_group(&[448.0, 1.0 / 512.0, 1.0 / 64.0]);
        assert_eq!(codes, [0x7e, 0x01, 0x08]);
        // Halfway cases go to the even code.
        let (codes, _) = encode_group(&[448.0, 1.0625, 1.1875, 0.5 / 512.0, 1.5 / 512.0]);
        assert_eq!(codes, [0x7e, 0x38, 0x3a, 0x00, 0x02]);
    }

    #[test]
    fn scale_is_the_smallest_power_of_two_that_fits() {
        let mut v = 3.0e-30f32;
        while v < 1.0e30 {
            let (_, e) = encode_group(&[v]);
            let s = scale(e);
            assert_eq!(s.to_bits() & 0x7f_ffff, 0);
            assert!(v <= 448.0 * s && v > 224.0 * s, "{v} with scale {s}");
            v *= 1.7;
        }
        for v in [448.0f32, 448.0 * 0.0078125, 57344.0] {
            assert_eq!(scale(encode_group(&[v]).1), v / 448.0);
            let above = f32::from_bits(v.to_bits() + 1);
            assert_eq!(scale(encode_group(&[above]).1), 2.0 * v / 448.0);
        }
    }

    #[test]
    fn every_value_goes_to_the_nearest_code() {
        let mut x = 0x1234_5678u32;
        let values: Vec<f32> = (0..128)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as f32 / u32::MAX as f32 - 0.5) * f32::powi(2.0, -(i % 16))
            })
            .collect();
        let (codes, e) = encode_group(&values);
        for (&v, &c) in values.iter().zip(&codes) {
            let error = (decode(c, e) - v).abs();
            // 0x7f and 0xff are not numbers in E4M3.
            for other in (0..=255u8).filter(|c| c & 0x7f != 0x7f) {
                assert!(error <= (decode(other, e) - v).abs(), "{v}: {c:#x} or {other:#x}");
            }
        }
        // Codes survive another round trip.
        let rounded = round_trip(&values);
        assert_eq!(round_trip(&rounded), rounded);
    }

    #[test]
    fn zeros_tiny_and_broken_groups() {
        assert_eq!(round_trip(&[0.0, 0.0]), [0.0, 0.0]);
        assert_eq!(round_trip(&[1.0e-40, -1.0e-37]), [0.0, 0.0]);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(round_trip(&[1.0, bad, 0.0]).iter().all(|v| !v.is_finite()));
        }
    }
}
