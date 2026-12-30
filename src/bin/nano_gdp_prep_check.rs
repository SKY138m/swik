//! Direct bitwise check of the prompt-only parallel GDP preparation kernel.
//!
//! The serial chunk kernel and the per-(token, head) parallel kernel use the
//! same conv order and double-precision norm sums, so their q/k norms, v,
//! beta, gate and conv tail must be bitwise equal for the same inputs.  The
//! alias case (`conv_in = None`, so conv_out supplies the incoming tail) is
//! included because that is what the model uses.

use swik::gpu::{self, DeviceBuf, GpuStream};

fn next_u32(state: &mut u64) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 32) as u32
}

fn values(n: usize, seed: u64, offset: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| (next_u32(&mut state) % 1_000_000) as f32 / 500_000.0 - 1.0 + offset)
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

struct Inputs {
    q_raw: DeviceBuf<f32>,
    k_raw: DeviceBuf<f32>,
    v_raw: DeviceBuf<f32>,
    beta_lin: DeviceBuf<f32>,
    alpha_lin: DeviceBuf<f32>,
    conv_w: DeviceBuf<f32>,
    a: DeviceBuf<f32>,
    dt_b: DeviceBuf<f32>,
    conv_init: Vec<f32>,
}

fn run_prep(
    inp: &Inputs,
    t: usize,
    h: usize,
    parallel: bool,
    stream: &GpuStream,
) -> Result<Vec<Vec<u32>>, String> {
    let d = 128usize;
    let dv = 64usize;
    let r = 3usize;
    let conv_n = 3 * h * (d + r * (d + dv));
    let mut q_norm = DeviceBuf::<f32>::alloc(t * h * d)?;
    let mut k_norm = DeviceBuf::<f32>::alloc(t * r * h * d)?;
    let mut v_out = DeviceBuf::<f32>::alloc(t * r * h * dv)?;
    let mut beta_out = DeviceBuf::<f32>::alloc(t * r * h)?;
    let mut g_out = DeviceBuf::<f32>::alloc(t * h)?;
    let mut conv_out = DeviceBuf::from_slice(&inp.conv_init[..conv_n], Some(stream))?;
    gpu::nano_gdp_prep_f32(
        &inp.q_raw,
        &inp.k_raw,
        &inp.v_raw,
        &inp.beta_lin,
        &inp.alpha_lin,
        &inp.conv_w,
        None,
        &inp.a,
        &inp.dt_b,
        &mut q_norm,
        &mut k_norm,
        &mut v_out,
        &mut beta_out,
        &mut g_out,
        &mut conv_out,
        t,
        h,
        1e-6,
        0.0,
        parallel,
        Some(stream),
    )?;
    let conv = conv_out.to_vec(Some(stream))?;
    Ok(vec![
        bits(&q_norm.to_vec(Some(stream))?),
        bits(&k_norm.to_vec(Some(stream))?),
        bits(&v_out.to_vec(Some(stream))?),
        bits(&beta_out.to_vec(Some(stream))?),
        bits(&g_out.to_vec(Some(stream))?),
        bits(&conv),
    ])
}

fn main() -> Result<(), String> {
    let stream = GpuStream::new()?;
    let h = 24usize;
    let d = 128usize;
    let dv = 64usize;
    let r = 3usize;
    let channels = h * (d + r * (d + dv));
    let max_t = 65usize;
    let inp = Inputs {
        q_raw: DeviceBuf::from_slice(&values(max_t * h * d, 0x5101, 0.0), Some(&stream))?,
        k_raw: DeviceBuf::from_slice(
            &values(max_t * r * h * d, 0x5102, 0.0),
            Some(&stream),
        )?,
        v_raw: DeviceBuf::from_slice(
            &values(max_t * r * h * dv, 0x5103, 0.0),
            Some(&stream),
        )?,
        beta_lin: DeviceBuf::from_slice(&values(max_t * r * h, 0x5104, 0.0), Some(&stream))?,
        alpha_lin: DeviceBuf::from_slice(&values(max_t * h, 0x5105, 0.0), Some(&stream))?,
        conv_w: DeviceBuf::from_slice(&values(channels * 4, 0x5106, 0.0), Some(&stream))?,
        a: DeviceBuf::from_slice(
            &values(h, 0x5107, -0.6)
                .into_iter()
                .map(|v| v.min(-0.02))
                .collect::<Vec<_>>(),
            Some(&stream),
        )?,
        dt_b: DeviceBuf::from_slice(&values(h, 0x5108, 0.0), Some(&stream))?,
        conv_init: values(3 * channels, 0x5109, 0.0),
    };
    for t in [32usize, 33, 64, 65] {
        let serial = run_prep(&inp, t, h, false, &stream)?;
        let parallel = run_prep(&inp, t, h, true, &stream)?;
        if serial != parallel {
            let mut worst = 0usize;
            let mut max_bits = 0u32;
            for (i, (a, b)) in serial.iter().zip(&parallel).enumerate() {
                if a != b {
                    let diff = a
                        .iter()
                        .zip(b)
                        .filter(|(x, y)| x != y)
                        .count();
                    if diff > worst {
                        worst = diff;
                    }
                    let m = a
                        .iter()
                        .zip(b)
                        .map(|(x, y)| x.abs_diff(*y))
                        .max()
                        .unwrap_or(0);
                    max_bits = max_bits.max(m);
                    println!("output {i}: {diff} elements differ, max_bits={m}");
                }
            }
            return Err(format!(
                "GDP prep parallel != serial at T={t}: {worst} elements differ, max_bits={max_bits}"
            ));
        }
        println!("gdp prep parallel == serial bitwise T={t} h={h} (6 outputs)");
    }
    Ok(())
}
