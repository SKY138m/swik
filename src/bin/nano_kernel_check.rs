//! Runs every fused Nano kernel next to the kernels it replaced, on random data
//! of the real sizes, and compares the outputs.  Needs a GPU but no model.
//!
//! Usage: nano_kernel_check [timing runs per kernel] [fused|kv]
//!
//! Everything must match bit for bit except `quant_gemv` and the router, which
//! add the same products in a different order.

use std::time::Instant;
use swik::gpu::{self, DeviceBuf, GpuStream, HostPinnedBuf, nano_reference as old};
use swik::nano::{KvFormat, fp8};
use swik::nano_sparse::SparseKvLayerCache;

type R<T> = Result<T, String>;

const EMBD: usize = 3072;
const STREAMS: usize = 3;
const Q8K: usize = gpu::NANO_MOE_Q8K_BLOCK_BYTES;

struct Rng(u64);

impl Rng {
    fn u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    fn f32s(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|_| lo + (hi - lo) * (self.u32() as f64 / u32::MAX as f64) as f32)
            .collect()
    }
    /// Random weight blocks whose f16 scales (at `scales`) are ordinary numbers.
    fn blocks(&mut self, n: usize, bytes: usize, scales: &[usize]) -> Vec<u8> {
        let mut v: Vec<u8> = (0..n * bytes).map(|_| self.u32() as u8).collect();
        for block in v.chunks_exact_mut(bytes) {
            for &at in scales {
                let f16 = 0x1400 + (self.u32() % 0x1000) as u16;
                block[at..at + 2].copy_from_slice(&f16.to_le_bytes());
            }
            if bytes == 56 {
                // iq1_m spreads its scale over the top bits of four words.
                block[55] = block[55] & 0x0f | 0x10;
            }
            if bytes == 100 {
                // rp2_iq1 has the 2-bit codes 0, 1 and 2 only.
                for v in &mut block[..64] {
                    *v &= !((*v >> 1 & 0x55) & *v);
                }
            }
        }
        v
    }
}

struct Check {
    stream: GpuStream,
    runs: usize,
    failed: usize,
}

impl Check {
    fn dev<T: gpu::GpuScalar>(&self, v: &[T]) -> R<DeviceBuf<T>> {
        DeviceBuf::from_slice(v, Some(&self.stream))
    }

    fn time(&self, mut f: impl FnMut() -> R<()>) -> R<f64> {
        f()?;
        self.stream.sync()?;
        let t = Instant::now();
        for _ in 0..self.runs {
            f()?;
        }
        self.stream.sync()?;
        Ok(t.elapsed().as_secs_f64() * 1e6 / self.runs.max(1) as f64)
    }

    fn bits(&mut self, name: &str, a: &[u8], b: &[u8]) {
        let diff = a.iter().zip(b).filter(|(x, y)| x != y).count();
        let ok = diff == 0 && a.len() == b.len();
        self.failed += !ok as usize;
        println!("{:4} {name}: {diff} of {} bytes differ", mark(ok), a.len());
    }

    fn close(&mut self, name: &str, a: &[f32], b: &[f32], tolerance: f32) {
        let top = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let diff = a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        let ok = b.iter().all(|v| v.is_finite()) && diff <= top * tolerance;
        self.failed += !ok as usize;
        println!("{:4} {name}: max |diff| / max |y| = {:.2e}", mark(ok), diff / top);
    }

    fn times(&self, old_us: f64, new_us: f64) {
        println!("     {old_us:.1} us -> {new_us:.1} us");
    }
}

fn mark(ok: bool) -> &'static str {
    if ok { "ok" } else { "FAIL" }
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn q8_1(c: &Check, x: &DeviceBuf<f32>, n: usize) -> R<DeviceBuf<u8>> {
    let mut q8 = DeviceBuf::alloc(gpu::q8_1_bytes(n))?;
    gpu::quantize_q8_1_f32(x, &mut q8, n, Some(&c.stream))?;
    Ok(q8)
}

fn check_gemv(c: &mut Check, rng: &mut Rng) -> R<()> {
    let (n, k, tokens) = (4096usize, EMBD, 4usize);
    let x = c.dev(&rng.f32s(tokens * k, -2.0, 2.0))?;
    let x_q8 = q8_1(c, &x, tokens * k)?;
    for (name, ty, size, elems, scales) in [
        ("q8_0", 8u32, 34usize, 32usize, vec![0usize]),
        ("q2_k", 10, 84, 256, vec![80, 82]),
        ("q3_k", 11, 110, 256, vec![108]),
        ("q4_k", 12, 144, 256, vec![0, 2]),
        ("iq2_xxs", 16, 66, 256, vec![0]),
        ("iq2_xs", 17, 74, 256, vec![0]),
        ("iq3_xxs", 18, 98, 256, vec![0]),
        ("iq3_s", 21, 110, 256, vec![0]),
        ("iq2_s", 22, 82, 256, vec![0]),
        ("iq1_s", 19, 50, 256, vec![0]),
        ("iq1_m", 29, 56, 256, vec![]),
        ("iq4_xs", 23, 136, 256, vec![0]),
        ("q2_0", 42, 18, 64, vec![0]),
        ("rp2_iq1", 50, 100, 256, (64..96).step_by(2).collect()),
    ] {
        let w = c.dev(&rng.blocks(n * k / elems, size, &scales))?;
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for m in [1, tokens] {
            let (mut a, mut b) = (DeviceBuf::alloc(m * n)?, DeviceBuf::alloc(m * n)?);
            let s = &c.stream;
            let t_old = c.time(|| old::quant_gemv(&x_q8, &w, &mut a, ty, m, n, k, s))?;
            let t_new = c.time(|| {
                gpu::matmul_quant_q8_1_batch_consistent_f32(
                    &x_q8, &w, &mut b, ty, m, n, k, Some(s),
                )
            })?;
            let (a, b) = (a.to_vec(Some(s))?, b.to_vec(Some(s))?);
            c.close(&format!("gemv {name} m={m}"), &a, &b, 1e-5);
            c.times(t_old, t_new);
            rows.push(b);
        }
        // Decode and verify must agree on every bit.
        let label = format!("gemv {name} decode == verify");
        c.bits(&label, &bytes(&rows[0]), &bytes(&rows[1][..n]));
    }

    // Several products in one launch: the bits of the single launches.
    let sizes = [(12u32, 144usize, 3072usize), (18, 98, 512), (12, 144, 64)];
    let w = sizes
        .iter()
        .map(|&(_, size, n)| c.dev(&rng.blocks(n * k / 256, size, &[0])))
        .collect::<R<Vec<_>>>()?;
    for m in [1usize, 2, 4] {
        for count in 1..=sizes.len() {
            let s = Some(&c.stream);
            let mut one = Vec::new();
            for (&(ty, _, n), w) in sizes.iter().zip(&w).take(count) {
                let mut y = DeviceBuf::<f32>::alloc(m * n)?;
                gpu::matmul_quant_q8_1_batch_consistent_f32(&x_q8, w, &mut y, ty, m, n, k, s)?;
                one.extend(y.to_vec(s)?);
            }
            let mut ys = sizes[..count]
                .iter()
                .map(|&(_, _, n)| DeviceBuf::<f32>::alloc(m * n))
                .collect::<R<Vec<_>>>()?;
            let mut jobs: Vec<_> = sizes
                .iter()
                .zip(&w)
                .zip(&mut ys)
                .map(|((&(exec_type, _, n), w), y)| gpu::QuantGemv {
                    x_q8: &x_q8, w, exec_type, n, k, y,
                })
                .collect();
            gpu::quant_gemv_multi_f32(&mut jobs, m, s)?;
            let mut all = Vec::new();
            for y in &ys {
                all.extend(y.to_vec(s)?);
            }
            c.bits(&format!("gemv {count} jobs m={m}"), &bytes(&one), &bytes(&all));
        }
    }
    Ok(())
}

fn check_experts(c: &mut Check, rng: &mut Rng) -> R<()> {
    let (used, n_expert) = (10usize, 16usize);
    let ids_host: Vec<u32> = (0..used as u32).map(|i| (i * 7 + 3) % 16).collect();
    for (name, ty, size) in [
        ("iq2_xxs", 16u32, 66usize),
        ("iq2_xs", 17, 74),
        ("iq3_xxs", 18, 98),
        ("iq3_s", 21, 110),
        ("iq2_s", 22, 82),
        ("iq1_m", 29, 56),
    ] {
        // Up: every expert reads the same input.  Down: one input per expert.
        for (side, rows, n_blocks, stride) in [("up", 4096usize, 3usize, 0usize), ("down", 768, 16, 16)] {
            let expert = rows * n_blocks * size;
            let w = c.dev(&rng.blocks(n_expert * rows * n_blocks, size, &[0]))?;
            let table: Vec<u64> = (0..n_expert)
                .map(|e| w.device_ptr() as u64 + (e * expert) as u64)
                .collect();
            let table = c.dev(&table)?;
            let blocks = used * n_blocks;
            let x = c.dev(&rng.f32s(blocks * 256, -1.0, 2.0))?;
            let mut q8 = DeviceBuf::<u8>::alloc(blocks * Q8K)?;
            old::q8k(&x, &mut q8, blocks, false, &c.stream)?;
            let ids = c.dev(&ids_host)?;
            let mut a = DeviceBuf::<f32>::alloc(used * rows)?;
            let mut b = DeviceBuf::<f32>::alloc(used * rows)?;
            let s = &c.stream;
            let t_old = c.time(|| {
                old::expert_dot(
                    &q8, &table, &ids, &mut a, used, rows, n_blocks, ty, size, stride, s,
                )
            })?;
            let t_new = c.time(|| {
                gpu::nano_moe_expert_dot_f32(
                    &q8, &table, &ids, &mut b, used, rows, n_blocks, ty, size, 0, stride,
                    n_expert, Some(s),
                )
            })?;
            let (av, bv) = (a.to_vec(Some(s))?, b.to_vec(Some(s))?);
            c.bits(&format!("expert {side} {name}"), &bytes(&av), &bytes(&bv));
            c.times(t_old, t_new);

            // Three experts used by 3, 1 and 4 of up to 10 rows.
            let g_ids = c.dev(&[5u32, 0, 12])?;
            let g_off = c.dev(&[0u32, 3, 4])?;
            let g_cnt = c.dev(&[3u32, 1, 4])?;
            let rows_in = c.dev(&[0u32, 2, 3, 1, 0, 1, 2, 9])?;
            let slots = c.dev(&[7u32, 0, 1, 2, 6, 5, 3, 4])?;
            let (mut a, mut b) = (DeviceBuf::alloc(8 * rows)?, DeviceBuf::alloc(8 * rows)?);
            let s = &c.stream;
            let groups = [&g_ids, &g_off, &g_cnt];
            let t_old = c.time(|| {
                old::expert_dot_grouped(
                    &q8, &table, groups, [&rows_in, &slots], &mut a, rows, n_blocks, ty, size, s,
                )
            })?;
            let t_new = c.time(|| {
                gpu::nano_moe_expert_dot_grouped_f32(
                    &q8, &table, &g_ids, &g_off, &g_cnt, &rows_in, &slots, &mut b, 3, 8, rows,
                    n_blocks, ty, size, 0, n_expert, Some(s),
                )
            })?;
            let (av, bv) = (a.to_vec(Some(s))?, b.to_vec(Some(s))?);
            c.bits(&format!("expert {side} {name} grouped"), &bytes(&av), &bytes(&bv));
            c.times(t_old, t_new);
        }
    }
    Ok(())
}

fn check_step(c: &mut Check, rng: &mut Rng) -> R<()> {
    let eps = 1e-6f32;
    let mix = c.dev(&rng.f32s(STREAMS * STREAMS, -1.0, 1.0))?;
    let write_w = c.dev(&rng.f32s(STREAMS, -1.0, 1.0))?;
    let read_w = [
        c.dev(&rng.f32s(STREAMS, -1.0, 1.0))?,
        c.dev(&rng.f32s(STREAMS, -1.0, 1.0))?,
    ];
    let norm = [
        c.dev(&rng.f32s(EMBD, 0.5, 1.5))?,
        c.dev(&rng.f32s(EMBD, 0.5, 1.5))?,
    ];
    for (m, two_updates) in [(1usize, false), (4, false), (1, true), (4, true)] {
        let n = m * EMBD;
        let host = rng.f32s(n * STREAMS, -3.0, 3.0);
        let half = [rng.f32s(n, -1.0, 1.0), rng.f32s(n, -1.0, 1.0)];
        let sum: Vec<f32> = half[0].iter().zip(&half[1]).map(|(a, b)| a + b).collect();
        let update = c.dev(if two_updates { &sum } else { &half[0] })?;
        let half = [c.dev(&half[0])?, c.dev(&half[1])?];
        let (mut sa, mut sb) = (c.dev(&host)?, c.dev(&host)?);
        let mut raw = DeviceBuf::<f32>::alloc(n)?;
        let mut fa = [DeviceBuf::<f32>::alloc(n)?, DeviceBuf::<f32>::alloc(n)?];
        let mut qa = [
            DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(n))?,
            DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(n))?,
        ];
        let [mut f0, mut f1] = [DeviceBuf::<f32>::alloc(n)?, DeviceBuf::<f32>::alloc(n)?];
        let [mut q0, mut q1] = [
            DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(n))?,
            DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(n))?,
        ];
        // Both sides run the same number of in-place updates.
        let s = Some(&c.stream);
        let t_old = c.time(|| {
            gpu::nano_write_streams_inplace_f32(
                &mut sa, &mix, &write_w, &update, m, STREAMS, EMBD, s,
            )?;
            for i in 0..2 {
                gpu::nano_read_streams_f32(&sa, &read_w[i], &mut raw, m, STREAMS, EMBD, s)?;
                gpu::rms_norm_f32(&raw, &norm[i], &mut fa[i], m, EMBD, eps, s)?;
                gpu::quantize_q8_1_f32(&fa[i], &mut qa[i], n, s)?;
            }
            Ok(())
        })?;
        let t_new = c.time(|| {
            let write = gpu::StepWrite {
                mix: &mix,
                write_w: &write_w,
                update_a: &half[0],
                update_b: two_updates.then_some(&half[1]),
            };
            let mut reads = [
                gpu::StepRead {
                    read_w: &read_w[0],
                    norm: &norm[0],
                    q8: &mut q0,
                    f32_out: Some(&mut f0),
                },
                gpu::StepRead {
                    read_w: &read_w[1],
                    norm: &norm[1],
                    q8: &mut q1,
                    f32_out: Some(&mut f1),
                },
            ];
            gpu::nano_step_f32(&mut sb, Some(write), &mut reads, m, STREAMS, EMBD, eps, s)
        })?;
        let old_out = [
            bytes(&sa.to_vec(s)?),
            bytes(&fa[0].to_vec(s)?),
            bytes(&fa[1].to_vec(s)?),
            qa[0].to_vec(s)?,
            qa[1].to_vec(s)?,
        ];
        let new_out = [
            bytes(&sb.to_vec(s)?),
            bytes(&f0.to_vec(s)?),
            bytes(&f1.to_vec(s)?),
            q0.to_vec(s)?,
            q1.to_vec(s)?,
        ];
        let label = format!("streams write + 2 reads m={m} two updates={two_updates}");
        c.bits(&label, &old_out.concat(), &new_out.concat());
        c.times(t_old, t_new);
    }
    Ok(())
}

fn check_gdp(c: &mut Check, rng: &mut Rng) -> R<()> {
    let (h, l2_eps, decay_min, rms_eps) = (24usize, 1e-6f32, 1e-3f32, 1e-6f32);
    let scale = 1.0 / 128f32.sqrt();
    let channels = h * 704;
    let conv_w = c.dev(&rng.f32s(channels * 4, -1.0, 1.0))?;
    let a = c.dev(&rng.f32s(h, -1.5, -0.02))?;
    let dt_b = c.dev(&rng.f32s(h, -1.0, 1.0))?;
    let ssm_norm = c.dev(&rng.f32s(h * 64, 0.5, 1.5))?;
    let conv0 = c.dev(&rng.f32s(3 * channels, -1.0, 1.0))?;
    let state0 = c.dev(&rng.f32s(h * 64 * 128, -0.1, 0.1))?;
    for t in [1usize, 2, 4, 8] {
        let inputs = [t * h * 128, t * 3 * h * 128, t * 3 * h * 64, t * h * 64, t * 3 * h, t * h]
            .into_iter()
            .map(|n| c.dev(&rng.f32s(n, -1.0, 1.0)))
            .collect::<R<Vec<_>>>()?;
        let [q, k, v, gate, beta, alpha] = &inputs[..] else {
            unreachable!()
        };
        let n = t * h * 64;
        let mut q_norm = DeviceBuf::<f32>::alloc(t * h * 128)?;
        let mut k_norm = DeviceBuf::<f32>::alloc(t * 3 * h * 128)?;
        let mut v_out = DeviceBuf::<f32>::alloc(t * 3 * h * 64)?;
        let mut beta_out = DeviceBuf::<f32>::alloc(t * 3 * h)?;
        let mut g_out = DeviceBuf::<f32>::alloc(t * h)?;
        let (mut out, mut gated) = (DeviceBuf::<f32>::alloc(n)?, DeviceBuf::<f32>::alloc(n)?);
        let mut conv = [DeviceBuf::<f32>::alloc(3 * channels)?, DeviceBuf::alloc(3 * channels)?];
        let mut state = [DeviceBuf::<f32>::alloc(h * 8192)?, DeviceBuf::alloc(h * 8192)?];
        let mut q8 = [
            DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(n))?,
            DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(n))?,
        ];
        let s = Some(&c.stream);
        let t_old = c.time(|| {
            gpu::nano_gdp_prep_f32(
                q, k, v, beta, alpha, &conv_w, Some(&conv0), &a, &dt_b, &mut q_norm, &mut k_norm,
                &mut v_out, &mut beta_out, &mut g_out, &mut conv[0], t, h, l2_eps, decay_min,
                false, s,
            )?;
            gpu::nano_gdp_apply_f32(
                &q_norm, &k_norm, &v_out, &beta_out, &g_out, Some(&state0), &mut state[0],
                &mut out, t, h, scale, s,
            )?;
            gpu::nano_gdp_post_f32(&out, gate, &ssm_norm, &mut gated, t, h, rms_eps, s)?;
            gpu::quantize_q8_1_f32(&gated, &mut q8[0], n, s)
        })?;
        let core = gpu::GdpCoreInputs {
            q_raw: q,
            k_raw: k,
            v_raw: v,
            beta_lin: beta,
            alpha_lin: alpha,
            conv_w: &conv_w,
            a: &a,
            dt_b: &dt_b,
        };
        let t_new = c.time(|| {
            let output = gpu::GdpCoreOutput {
                gate,
                ssm_norm: &ssm_norm,
                q8: &mut q8[1],
            };
            gpu::nano_gdp_core_f32(
                &core, Some(&conv0), &mut conv[1], Some(&state0), &mut state[1], Some(output), t,
                h, l2_eps, decay_min, scale, rms_eps, s,
            )
        })?;
        let mut outs = Vec::new();
        for i in 0..2 {
            let parts = [
                bytes(&conv[i].to_vec(s)?),
                bytes(&state[i].to_vec(s)?),
                q8[i].to_vec(s)?,
            ];
            outs.push(parts.concat());
        }
        c.bits(&format!("gdp core t={t}"), &outs[0], &outs[1]);
        c.times(t_old, t_new);

        // State only, as the prompt path uses it.
        let mut conv_only = DeviceBuf::<f32>::alloc(3 * channels)?;
        let mut state_only = DeviceBuf::<f32>::alloc(h * 8192)?;
        let s = Some(&c.stream);
        gpu::nano_gdp_core_f32(
            &core, Some(&conv0), &mut conv_only, Some(&state0), &mut state_only, None, t, h,
            l2_eps, decay_min, scale, rms_eps, s,
        )?;
        let only = [bytes(&conv_only.to_vec(s)?), bytes(&state_only.to_vec(s)?)].concat();
        c.bits(&format!("gdp core t={t} without output"), &outs[0][..only.len()], &only);
    }
    Ok(())
}

fn check_router(c: &mut Check, rng: &mut Rng) -> R<()> {
    let (n_expert, used, tokens) = (512usize, 10usize, 8usize);
    let x_host = rng.f32s(tokens * EMBD, -2.0, 2.0);
    let x = c.dev(&x_host)?;
    let bias = c.dev(&rng.f32s(n_expert, -0.1, 0.1))?;
    let full = rng.f32s(n_expert * EMBD, -0.02, 0.02);
    let bf16 = full
        .iter()
        .map(|v| f32::from_bits(v.to_bits() & 0xffff_0000))
        .collect();
    for (name, weights) in [("f32", full), ("bf16", bf16)] {
        let gate = c.dev(&weights)?;
        let packed = gpu::RouterGate::upload(&weights, n_expert, EMBD, Some(&c.stream))?;
        if packed.is_bf16() != (name == "bf16") {
            return Err(format!("router gate {name}: wrong storage"));
        }
        let mut one: Vec<f32> = Vec::new();
        for m in [1, 2, 4, tokens] {
            let s = Some(&c.stream);
            let (mut ids, mut probs) = (Vec::new(), Vec::new());
            let mut t_old = 0.0;
            for t in 0..m {
                let row = c.dev(&x_host[t * EMBD..(t + 1) * EMBD])?;
                let mut p = DeviceBuf::<f32>::alloc(used)?;
                let mut i = DeviceBuf::<u32>::alloc(used)?;
                t_old += c.time(|| {
                    gpu::nano_moe_router_f32(
                        &row, &gate, &bias, &mut p, &mut i, None, None, EMBD, n_expert, used,
                        false, s,
                    )
                })?;
                ids.extend(i.to_vec(s)?);
                probs.extend(p.to_vec(s)?);
            }
            let mut scratch = gpu::RouterScratch::new(m, n_expert, s)?;
            let mut p = DeviceBuf::<f32>::alloc(m * used)?;
            let mut i = DeviceBuf::<u32>::alloc(m * used)?;
            let t_new = c.time(|| {
                gpu::nano_router_f32(
                    &x, &packed, &bias, &mut scratch, &mut p, &mut i, None, m, used, false, s,
                )
            })?;
            let same_ids = i.to_vec(s)? == ids;
            let p = p.to_vec(s)?;
            c.close(&format!("router {name} m={m} probabilities"), &probs, &p, 1e-5);
            c.failed += !same_ids as usize;
            println!("{:4} router {name} m={m} experts", mark(same_ids));
            c.times(t_old, t_new);

            // Decode and verify must agree on every bit.
            one.clear();
            for t in 0..m {
                let s = Some(&c.stream);
                let row = c.dev(&x_host[t * EMBD..(t + 1) * EMBD])?;
                let mut scratch = gpu::RouterScratch::new(1, n_expert, s)?;
                let mut p = DeviceBuf::<f32>::alloc(used)?;
                let mut i = DeviceBuf::<u32>::alloc(used)?;
                gpu::nano_router_f32(
                    &row, &packed, &bias, &mut scratch, &mut p, &mut i, None, 1, used, false, s,
                )?;
                one.extend(p.to_vec(s)?);
            }
            c.bits(&format!("router {name} m={m} decode == verify"), &bytes(&one), &bytes(&p));
        }
    }

    // Scores that are NaN must still give different experts that exist.
    let n_expert = 500usize;
    let weights = rng.f32s(n_expert * EMBD, -0.02, 0.02);
    let packed = gpu::RouterGate::upload(&weights, n_expert, EMBD, Some(&c.stream))?;
    for (name, nan_bias, bad_x) in [("one NaN", 1usize, false), ("few numbers", 495, false), ("all NaN", 0, true)] {
        let s = Some(&c.stream);
        let mut b = rng.f32s(n_expert, -0.1, 0.1);
        b[..nan_bias].fill(f32::NAN);
        let mut row = x_host[..EMBD].to_vec();
        if bad_x {
            row[7] = f32::NAN;
        }
        let (row, b) = (c.dev(&row)?, c.dev(&b)?);
        let mut scratch = gpu::RouterScratch::new(1, n_expert, s)?;
        let mut p = DeviceBuf::<f32>::alloc(used)?;
        let mut i = DeviceBuf::<u32>::alloc(used)?;
        gpu::nano_router_f32(
            &row, &packed, &b, &mut scratch, &mut p, &mut i, None, 1, used, false, s,
        )?;
        let ids = i.to_vec(s)?;
        let numbers = if bad_x { 0 } else { used.min(n_expert - nan_bias) };
        let ok = ids.iter().all(|&v| (v as usize) < n_expert)
            && (1..used).all(|k| !ids[..k].contains(&ids[k]))
            && ids[..numbers].iter().all(|&v| v as usize >= nan_bias);
        c.failed += !ok as usize;
        println!("{:4} router with {name}: {ids:?}", mark(ok));
    }
    Ok(())
}

fn check_ffn(c: &mut Check, rng: &mut Rng) -> R<()> {
    let (tokens, used, d, eps) = (4usize, 10usize, 768usize, 1e-6f32);
    let n = tokens * 4096;
    let x = c.dev(&rng.f32s(n, -2.0, 3.0))?;
    for (name, relu) in [("q8_k", false), ("relu^2 q8_k", true)] {
        let (mut a, mut b) = (DeviceBuf::<u8>::alloc(n / 256 * Q8K)?, DeviceBuf::<u8>::alloc(n / 256 * Q8K)?);
        let s = &c.stream;
        let t_old = c.time(|| old::q8k(&x, &mut a, n / 256, relu, s))?;
        let t_new = c.time(|| {
            if relu {
                gpu::nano_moe_relu_sqr_q8k_f32(&x, &mut b, n / 256, Some(s))
            } else {
                gpu::nano_moe_quantize_q8k_f32(&x, &mut b, n / 256, Some(s))
            }
        })?;
        let (a, b) = (a.to_vec(Some(s))?, b.to_vec(Some(s))?);
        c.bits(name, &a, &b);
        c.times(t_old, t_new);
    }

    let latent = c.dev(&rng.f32s(tokens * d, -1.0, 1.0))?;
    let blocks = tokens * d / 256;
    let mut a = (DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(n))?, DeviceBuf::<u8>::alloc(blocks * Q8K)?);
    let mut b = (DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(n))?, DeviceBuf::<u8>::alloc(blocks * Q8K)?);
    let s = &c.stream;
    let t_old = c.time(|| {
        gpu::nano_relu_sqr_q8_1_f32(&x, &mut a.0, n, Some(s))?;
        old::q8k(&latent, &mut a.1, blocks, false, s)
    })?;
    let t_new = c.time(|| {
        gpu::nano_act_and_q8k_f32(&x, &mut b.0, n, &latent, &mut b.1, blocks, Some(s))
    })?;
    let a = [a.0.to_vec(Some(s))?, a.1.to_vec(Some(s))?].concat();
    let b = [b.0.to_vec(Some(s))?, b.1.to_vec(Some(s))?].concat();
    c.bits("relu^2 q8_1 + latent q8_k", &a, &b);
    c.times(t_old, t_new);

    let down = c.dev(&rng.f32s(tokens * used * d, -1.0, 1.0))?;
    let weights = c.dev(&rng.f32s(tokens * used, 0.0, 1.0))?;
    let norm = c.dev(&rng.f32s(d, 0.5, 1.5))?;
    let (mut sum, mut normed) = (DeviceBuf::<f32>::alloc(tokens * d)?, DeviceBuf::<f32>::alloc(tokens * d)?);
    let mut a = DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(tokens * d))?;
    let mut b = DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(tokens * d))?;
    let s = Some(&c.stream);
    let t_old = c.time(|| {
        gpu::nano_moe_combine_batch_f32(&down, &weights, &mut sum, tokens, used, d, s)?;
        gpu::rms_norm_f32(&sum, &norm, &mut normed, tokens, d, eps, s)?;
        gpu::quantize_q8_1_f32(&normed, &mut a, tokens * d, s)
    })?;
    let t_new = c.time(|| {
        gpu::nano_combine_norm_q8(&down, None, &weights, &norm, &mut b, tokens, used, d, eps, s)
    })?;
    let (a, b) = (a.to_vec(s)?, b.to_vec(s)?);
    c.bits("combine + norm + q8_1", &a, &b);
    c.times(t_old, t_new);

    // First token again, with some experts in host memory behind a flag.
    let one = gpu::q8_1_bytes(d);
    let rows = down.to_vec(Some(&c.stream))?;
    let gpu_mask = 0b10_1100_1011u64;
    let mut packed = Vec::new();
    let mut host = HostPinnedBuf::alloc(used * d * 4, true)?;
    let mut words = HostPinnedBuf::alloc(128, true)?;
    for e in 0..used {
        let row = bytes(&rows[e * d..(e + 1) * d]);
        if gpu_mask >> e & 1 == 1 {
            packed.extend(&rows[e * d..(e + 1) * d]);
        } else {
            host.as_mut_slice()[e * d * 4..(e + 1) * d * 4].copy_from_slice(&row);
        }
    }
    let packed = c.dev(&packed)?;
    for (name, flag) in [("ready", 7i32), ("missing", 6)] {
        words.as_mut_slice().fill(0);
        words.as_mut_slice()[..4].copy_from_slice(&flag.to_le_bytes());
        let mut q8 = c.dev(&vec![0x55u8; one])?;
        let choices = gpu::CpuChoices {
            down: host.device_ptr()? as *const f32,
            gpu_mask,
            flag: words.device_ptr()? as *const i32,
            expected_flag: 7,
            max_spins: 1000,
            status: (words.device_ptr()? as usize + 64) as *mut i32,
        };
        let s = Some(&c.stream);
        gpu::nano_combine_norm_q8(&packed, Some(choices), &weights, &norm, &mut q8, 1, used, d, eps, s)?;
        let q8 = q8.to_vec(s)?;
        let status = i32::from_le_bytes(words.as_mut_slice()[64..68].try_into().unwrap());
        if flag == 7 {
            c.bits("combine with host experts", &a[..one], &q8);
        }
        let ok = if flag == 7 { status == 0 } else { status == -1 && q8.iter().all(|&v| v == 0x55) };
        c.failed += !ok as usize;
        println!("{:4} combine with host flag {name}: status {status}", mark(ok));
    }
    Ok(())
}

/// Kernels that do the work of two or three of the ones above in one launch.
fn check_fused(c: &mut Check, rng: &mut Rng) -> R<()> {
    let (n, k, tokens) = (4096usize, EMBD, 6usize);
    let x = c.dev(&rng.f32s(tokens * k, -2.0, 2.0))?;
    let x_q8 = q8_1(c, &x, tokens * k)?;
    for (name, ty, size, elems, scales) in [
        ("q8_0", 8u32, 34usize, 32usize, vec![0usize]),
        ("q2_k", 10, 84, 256, vec![80, 82]),
        ("q3_k", 11, 110, 256, vec![108]),
        ("q4_k", 12, 144, 256, vec![0, 2]),
        ("iq2_xxs", 16, 66, 256, vec![0]),
        ("iq1_m", 29, 56, 256, vec![]),
        ("iq4_xs", 23, 136, 256, vec![0]),
    ] {
        let w = c.dev(&rng.blocks(n * k / elems, size, &scales))?;
        for m in [1, 4, tokens] {
            let mut y = DeviceBuf::<f32>::alloc(m * n)?;
            let mut a = DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(m * n))?;
            let mut b = DeviceBuf::<u8>::alloc(gpu::q8_1_bytes(m * n))?;
            let s = &c.stream;
            let t_old = c.time(|| {
                gpu::matmul_quant_q8_1_batch_consistent_f32(
                    &x_q8, &w, &mut y, ty, m, n, k, Some(s),
                )?;
                gpu::nano_relu_sqr_q8_1_f32(&y, &mut a, m * n, Some(s))
            })?;
            let t_new =
                c.time(|| gpu::quant_gemv_act_q8_1(&x_q8, &w, ty, &mut b, m, n, k, s))?;
            let (a, b) = (a.to_vec(Some(s))?, b.to_vec(Some(s))?);
            c.bits(&format!("gemv + relu^2 + q8_1 {name} m={m}"), &a, &b);
            c.times(t_old, t_new);
        }
    }

    // Four experts used by 3, 1, 6 and 2 of eight activation rows.
    let (counts, items, used, n_expert) = ([3u32, 1, 6, 2], 12usize, 8usize, 4usize);
    let rows_in = [0u32, 2, 3, 1, 0, 1, 2, 4, 5, 7, 6, 3];
    let slots = [7u32, 0, 1, 2, 6, 5, 3, 4, 11, 8, 10, 9];
    for (name, ty, size) in [
        ("iq2_xxs", 16u32, 66usize),
        ("iq2_xs", 17, 74),
        ("iq3_xxs", 18, 98),
        ("iq3_s", 21, 110),
        ("iq2_s", 22, 82),
        ("iq1_m", 29, 56),
    ] {
        for (side, rows, n_blocks) in [("up", 4096usize, 3usize), ("down", 768, 16)] {
            let expert = rows * n_blocks * size;
            let w = c.dev(&rng.blocks(n_expert * rows * n_blocks, size, &[0]))?;
            let base: Vec<u64> =
                (0..n_expert).map(|e| w.device_ptr() as u64 + (e * expert) as u64).collect();
            // Expert 1 has no weights in the second round: its rows are zero.
            for missing in [false, true] {
                let mut listed = base.clone();
                if missing {
                    listed[1] = 0;
                }
                let table = c.dev(&listed)?;
                let x = c.dev(&rng.f32s(used * n_blocks * 256, -1.0, 2.0))?;
                let mut q8 = DeviceBuf::<u8>::alloc(used * n_blocks * Q8K)?;
                old::q8k(&x, &mut q8, used * n_blocks, false, &c.stream)?;
                let ids = c.dev(&[0u32, 1, 2, 3])?;
                let off = c.dev(&[0u32, 3, 4, 10])?;
                let cnt = c.dev(&counts)?;
                let (r, sl) = (c.dev(&rows_in)?, c.dev(&slots)?);
                let mut y = DeviceBuf::<f32>::alloc(items * rows)?;
                let (m, s) = (rows / 256, &c.stream);
                let grouped = |y: &mut DeviceBuf<f32>| {
                    gpu::nano_moe_expert_dot_grouped_f32(
                        &q8, &table, &ids, &off, &cnt, &r, &sl, y, n_expert, items, rows,
                        n_blocks, ty, size, 0, n_expert, Some(s),
                    )
                };
                if missing {
                    grouped(&mut y)?;
                    let y = y.to_vec(Some(s))?;
                    let slot = slots[3] as usize;
                    let zero = vec![0.0f32; rows];
                    let label = format!("expert {side} {name} without weights");
                    c.bits(&label, &bytes(&zero), &bytes(&y[slot * rows..][..rows]));
                    continue;
                }
                let matrix =
                    gpu::ExpertMatrix { ggml_type: ty, block_bytes: size, offset: 0, rows, cols: n_blocks * 256 };
                let list = gpu::ExpertItems { base: &base, counts: &counts, rows: &rows_in, slots: &slots };
                if side == "up" {
                    let mut a = DeviceBuf::<u8>::alloc(items * m * Q8K)?;
                    let mut b = DeviceBuf::<u8>::alloc(items * m * Q8K)?;
                    let t_old = c.time(|| {
                        grouped(&mut y)?;
                        gpu::nano_moe_relu_sqr_q8k_f32(&y, &mut a, items * m, Some(s))
                    })?;
                    let t_new =
                        c.time(|| gpu::expert_up_act(&q8, &mut b, matrix, list, false, s))?;
                    let (a, b) = (a.to_vec(Some(s))?, b.to_vec(Some(s))?);
                    c.bits(&format!("expert up + relu^2 + q8_k {name}"), &a, &b);
                    c.times(t_old, t_new);
                } else {
                    let mut b = DeviceBuf::<f32>::alloc(items * rows)?;
                    let t_old = c.time(|| grouped(&mut y))?;
                    let t_new =
                        c.time(|| gpu::expert_down(&q8, &mut b, matrix, list, false, s))?;
                    let (a, b) = (y.to_vec(Some(s))?, b.to_vec(Some(s))?);
                    c.bits(&format!("expert down {name} by address"), &bytes(&a), &bytes(&b));
                    c.times(t_old, t_new);
                }
            }
        }
    }
    Ok(())
}

/// The FP8 cache of sparse attention: the stored bytes against the CPU codec,
/// and every reader against an FP16 cache that holds the rounded values.
fn check_kv(c: &mut Check, rng: &mut Rng) -> R<()> {
    const N: usize = 4096 + 900;
    const TOP: usize = 2048;
    // Groups of 128 with scales far apart, and some all-zero ones.
    let mut rows = |width: usize| -> Vec<f32> {
        let mut v = rng.f32s(N * width, -1.0, 1.0);
        for group in v.chunks_mut(128) {
            let scale = match rng.u32() % 16 {
                0 => 0.0,
                e => f32::powi(2.0, e as i32 - 9),
            };
            group.iter_mut().for_each(|x| *x *= scale);
        }
        v
    };
    let (k, v, idx) = (rows(256), rows(256), rows(128));
    let fill = |c: &Check, format, k: &[f32], v: &[f32], idx: &[f32]| {
        let mut cache = SparseKvLayerCache::new(256, 256, 128, N, format, &c.stream)?;
        // Two batches; the second one crosses into the next chunk.
        for part in [0..4090, 4090..N] {
            let cut = |x: &[f32], width: usize| {
                c.dev(&x[part.start * width..part.end * width])
            };
            cache.append_device(&cut(k, 256)?, &cut(v, 256)?, &cut(idx, 128)?, &c.stream)?;
        }
        Ok::<_, String>(cache)
    };
    let mut new = fill(c, KvFormat::Fp8, &k, &v, &idx)?;
    let encoded = |row: &[f32]| {
        let groups: Vec<_> = row.chunks(128).map(fp8::encode_group).collect();
        let mut bytes: Vec<u8> = groups.iter().flat_map(|g| g.0.clone()).collect();
        bytes.extend(groups.iter().map(|g| g.1));
        bytes
    };
    let row_of = |token: usize| {
        let mut want = encoded(&k[token * 256..][..256]);
        want.extend(encoded(&v[token * 256..][..256]));
        want.extend(encoded(&idx[token * 128..][..128]));
        want
    };
    let stored = |c: &Check, cache: &SparseKvLayerCache, token: usize| -> R<Vec<u8>> {
        let mut got = cache.read_k_raw(token, &c.stream)?;
        got.extend(cache.read_v_raw(token, &c.stream)?);
        got.extend(cache.read_idx_raw(token, &c.stream)?);
        Ok(got)
    };
    let (mut want, mut got) = (Vec::new(), Vec::new());
    for token in (0..N).step_by(29).chain([4089, 4090, 4095, 4096, N - 1]) {
        want.extend(row_of(token));
        got.extend(stored(c, &new, token)?);
    }
    c.bits("fp8 kv store", &want, &got);

    // A NaN or an infinity must not turn into a number.
    let mut bad = vec![1.0f32; 2 * 256];
    (bad[3], bad[256 + 200]) = (f32::NAN, f32::INFINITY);
    let mut cache = SparseKvLayerCache::new(256, 256, 128, 2, KvFormat::Fp8, &c.stream)?;
    let ones = c.dev(&vec![1.0f32; 2 * 128])?;
    cache.append_device(&c.dev(&bad)?, &c.dev(&bad)?, &ones, &c.stream)?;
    let read = [cache.read_k(0, &c.stream)?, cache.read_k(1, &c.stream)?].concat();
    let finite: Vec<u8> = read.iter().map(|x| x.is_finite() as u8).collect();
    let expected: Vec<u8> = (0..512).map(|i| (128..384).contains(&i) as u8).collect();
    c.bits("fp8 kv store of nan and inf", &expected, &finite);

    // The store that also normalizes the indexer key.
    let (w, b) = (c.dev(&rng.f32s(128, 0.5, 1.5))?, c.dev(&rng.f32s(128, -0.1, 0.1))?);
    let t = 40;
    let (k_dev, v_dev) = (c.dev(&k[..t * 256])?, c.dev(&v[..t * 256])?);
    let raw = c.dev(&rng.f32s(t * 128, -3.0, 3.0))?;
    let mut normed = DeviceBuf::<f32>::alloc(t * 128)?;
    let mut one = SparseKvLayerCache::new(256, 256, 128, t, KvFormat::Fp8, &c.stream)?;
    one.append_device_raw(&k_dev, &v_dev, &raw, &w, &b, 1e-6, Some(&mut normed), &c.stream)?;
    let mut two = SparseKvLayerCache::new(256, 256, 128, t, KvFormat::Fp8, &c.stream)?;
    two.append_device(&k_dev, &v_dev, &normed, &c.stream)?;
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for token in 0..t {
        a.extend(stored(c, &two, token)?);
        b.extend(stored(c, &one, token)?);
    }
    c.bits("fp8 kv norm + store", &a, &b);

    // Readers.  `times` prints FP16 -> FP8.
    let round = |x: &[f32]| fp8::round_trip(x);
    let half = fill(c, KvFormat::F16, &round(&k), &round(&v), &round(&idx))?;
    let caches = [&half, &new];
    for t in [1usize, 4, 16] {
        let q = c.dev(&rng.f32s(t * 4 * 128, -1.0, 1.0))?;
        let w = c.dev(&rng.f32s(t * 4, -1.0, 1.0))?;
        for wmma in [false, true] {
            let mut out = Vec::new();
            for cache in caches {
                let mut y = DeviceBuf::<f32>::alloc(t * N)?;
                let run = if wmma {
                    gpu::nano_sparse_indexer_scores_prompt_wmma_f32
                } else {
                    gpu::nano_sparse_indexer_scores_f32
                };
                let time = c.time(|| {
                    run(
                        &q, &w, cache.idx_table(), &mut y, t, N, N, cache.chunk_size(),
                        cache.format(), 0.044, Some(&c.stream),
                    )
                })?;
                out.push((bytes(&y.to_vec(Some(&c.stream))?), time));
            }
            let kind = if wmma { "prompt indexer" } else { "indexer" };
            c.bits(&format!("fp8 {kind} scores t={t}"), &out[0].0, &out[1].0);
            c.times(out[0].1, out[1].1);
        }
    }
    let every = |step: usize, n: usize| (0..n).map(move |i| (i * step) as u32);
    let lists: [Vec<u32>; 4] = [
        every(1, 1).collect(),
        every(49, 100).collect(),
        every(2, TOP).collect(),
        // Neighbors around the chunk border.
        (4000..4300).collect(),
    ];
    for t in [1usize, 4] {
        let q = c.dev(&rng.f32s(t * 16 * 256, -1.0, 1.0))?;
        for first in 0..if t == 1 { lists.len() } else { 1 } {
            let lists = &lists[first..first + t];
            let mut ids = vec![0u32; t * TOP];
            for (to, list) in ids.chunks_mut(TOP).zip(lists) {
                to[..list.len()].copy_from_slice(list);
            }
            let counts: Vec<i32> = lists.iter().map(|l| l.len() as i32).collect();
            let (ids, n_sel) = (c.dev(&ids)?, c.dev(&counts)?);
            let mut out = Vec::new();
            for cache in caches {
                let (ks, vs, cs) = (cache.k_table(), cache.v_table(), cache.chunk_size());
                let mut y = DeviceBuf::<f32>::alloc(t * 16 * 256)?;
                let mut p = DeviceBuf::<f32>::alloc(t * 16 * 256)?;
                let s = Some(&c.stream);
                let core = c.time(|| {
                    gpu::nano_sparse_attention_f32(
                        &q, &ids, Some(&n_sel), 0, ks, vs, &mut y, t, 16, TOP, cs,
                        cache.format(), 0.0625, s,
                    )
                })?;
                let prompt = c.time(|| {
                    gpu::nano_sparse_prompt_attention_f32(
                        &q, &ids, &n_sel, ks, vs, &mut p, t, 16, TOP, cs, cache.format(),
                        0.09, s,
                    )
                })?;
                out.push((bytes(&y.to_vec(s)?), core, bytes(&p.to_vec(s)?), prompt));
            }
            let cells = if t == 1 { counts[0].to_string() } else { "1..2048".into() };
            c.bits(&format!("fp8 attention t={t} cells={cells}"), &out[0].0, &out[1].0);
            c.times(out[0].1, out[1].1);
            c.bits(&format!("fp8 prompt attention t={t} cells={cells}"), &out[0].2, &out[1].2);
            c.times(out[0].3, out[1].3);
        }
    }
    // Short contexts pass no list.
    let q = c.dev(&rng.f32s(16 * 256, -1.0, 1.0))?;
    let mut out = Vec::new();
    for cache in caches {
        let mut y = DeviceBuf::<f32>::alloc(16 * 256)?;
        gpu::nano_sparse_attention_f32(
            &q, None, None, 1500, cache.k_table(), cache.v_table(), &mut y, 1, 16, TOP,
            cache.chunk_size(), cache.format(), 0.0625, Some(&c.stream),
        )?;
        out.push(bytes(&y.to_vec(Some(&c.stream))?));
    }
    c.bits("fp8 attention without a list", &out[0], &out[1]);

    // Dropping the middle of the cache moves rows and their scales.
    let (sink, keep) = (10, 4200);
    new.keep_sink_and_last(sink, keep, &c.stream)?;
    let (mut want, mut got) = (Vec::new(), Vec::new());
    for token in (0..keep).step_by(61).chain([sink - 1, sink, 4095, 4096, keep - 1]) {
        want.extend(row_of(if token < sink { token } else { token + N - keep }));
        got.extend(stored(c, &new, token)?);
    }
    c.bits("fp8 kv after dropping the middle", &want, &got);
    Ok(())
}

fn main() -> R<()> {
    let runs = match std::env::args().nth(1) {
        Some(v) => v.parse().map_err(|e| format!("timing runs: {e}"))?,
        None => 200,
    };
    let mut c = Check {
        stream: GpuStream::new()?,
        runs,
        failed: 0,
    };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let only = std::env::args().nth(2);
    if let Some(name @ ("fused" | "kv")) = only.as_deref() {
        match name {
            "fused" => check_fused(&mut c, &mut rng)?,
            _ => check_kv(&mut c, &mut rng)?,
        }
        return if c.failed > 0 { Err(format!("{} comparisons failed", c.failed)) } else { Ok(()) };
    }
    check_gemv(&mut c, &mut rng)?;
    check_experts(&mut c, &mut rng)?;
    check_fused(&mut c, &mut rng)?;
    check_step(&mut c, &mut rng)?;
    check_gdp(&mut c, &mut rng)?;
    check_router(&mut c, &mut rng)?;
    check_ffn(&mut c, &mut rng)?;
    check_kv(&mut c, &mut rng)?;
    if c.failed > 0 {
        return Err(format!("{} comparisons failed", c.failed));
    }
    println!("NANO KERNEL CHECK PASSED");
    Ok(())
}
