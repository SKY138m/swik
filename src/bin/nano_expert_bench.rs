//! GPU time of the routed-expert up and down kernels for batches of tokens.
//!
//! Every MoE layer gets a pool of real experts from the model in VRAM.  For a
//! batch of `T` tokens, each token picks `n_expert_used` distinct experts of
//! the pool at random; picks of one expert are grouped as in decode.  The up
//! kernel (up, activation, Q8_K) and the down kernel are timed separately over
//! all layers with GPU events, so the times include the gaps between launches
//! but no host waits.  Latent inputs are random; the times do not depend on the
//! values.
//!
//! `--check` compares every output of one batch per layer with the CPU
//! reference bit for bit: up against `dot_row_q8k`, `relu_sqr` and
//! `quantize_q8k`, down against `dot_row_q8k` on the GPU's own Q8_K bytes.
//!
//! Usage: `nano_expert_bench --model PATH [--tokens 1,2,4,8] [--reps N]
//! [--pool N] [--used N] [--check]`.  `--used` overrides the picks per token.

use std::path::Path;

use rayon::prelude::*;

use swik::gguf::GgmlType;
use swik::gpu::{self, DeviceBuf, ExpertItems, ExpertMatrix, GpuEvent, GpuStream, NANO_MOE_Q8K_BLOCK_BYTES};
use swik::nano::cpu::NanoCpuModel;
use swik::nano::expert::activation::relu_sqr;
use swik::nano::quant::{self, Q8KBlock, QK_K};

const Q8K: usize = NANO_MOE_Q8K_BLOCK_BYTES;

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn q8k_bytes(x: &[f32]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(x.len() / QK_K * Q8K);
    for b in quant::quantize_q8k(x)? {
        out.extend_from_slice(&b.d.to_le_bytes());
        out.extend(b.qs.iter().map(|&q| q as u8));
    }
    Ok(out)
}

fn q8k_blocks(bytes: &[u8]) -> Vec<Q8KBlock> {
    bytes
        .chunks_exact(Q8K)
        .map(|c| {
            let mut qs = [0i8; QK_K];
            for (q, &b) in qs.iter_mut().zip(&c[4..]) {
                *q = b as i8;
            }
            Q8KBlock { d: f32::from_le_bytes([c[0], c[1], c[2], c[3]]), qs }
        })
        .collect()
}

struct Layer {
    index: usize,
    up_type: GgmlType,
    down_type: GgmlType,
    f: usize,
    /// Pool experts, one slot each: up at 0, down at `down_off`.
    slots: DeviceBuf<u8>,
    slot_len: usize,
    down_off: usize,
    ids: Vec<usize>,
}

/// Picks of one batch, grouped by expert.
struct Batch {
    base: Vec<u64>,
    counts: Vec<u32>,
    /// Item i: the token (up input row) and the pool index of its expert.
    token: Vec<u32>,
    pool: Vec<usize>,
    item: Vec<u32>,
}

fn make_batch(layer: &Layer, tokens: usize, used: usize, state: &mut u64) -> Batch {
    let pool = layer.ids.len();
    let mut picks: Vec<(usize, u32)> = Vec::new();
    for t in 0..tokens {
        let mut chosen: Vec<usize> = Vec::new();
        while chosen.len() < used {
            let e = (next_u64(state) % pool as u64) as usize;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        picks.extend(chosen.into_iter().map(|e| (e, t as u32)));
    }
    picks.sort_by_key(|&(e, t)| (e, t));
    let mut b = Batch { base: Vec::new(), counts: Vec::new(), token: Vec::new(), pool: Vec::new(), item: Vec::new() };
    for (i, &(e, t)) in picks.iter().enumerate() {
        if i == 0 || picks[i - 1].0 != e {
            b.base.push(layer.slots.device_ptr() as u64 + (e * layer.slot_len) as u64);
            b.counts.push(0);
        }
        *b.counts.last_mut().unwrap() += 1;
        b.token.push(t);
        b.pool.push(e);
        b.item.push(i as u32);
    }
    b
}

fn parse_list(s: &str) -> Result<Vec<usize>, String> {
    s.split(',').map(|v| v.trim().parse::<usize>().map_err(|e| format!("{v}: {e}"))).collect()
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let model = opt("--model").ok_or("--model PATH is required")?;
    let tokens_list = parse_list(&opt("--tokens").unwrap_or_else(|| "1,2,4,8".into()))?;
    let reps: usize = opt("--reps").map_or(Ok(50), |v| v.parse()).map_err(|e| format!("--reps: {e}"))?;
    let pool: usize = opt("--pool").map_or(Ok(32), |v| v.parse()).map_err(|e| format!("--pool: {e}"))?;
    let check = args.iter().any(|a| a == "--check");

    let cpu = NanoCpuModel::open(Path::new(&model))?;
    let cfg = &cpu.cfg;
    let gguf = &cpu.gguf;
    let d = cfg.moe_latent_size;
    let used: usize = opt("--used").map_or(Ok(cfg.n_expert_used), |v| v.parse()).map_err(|e| format!("--used: {e}"))?;
    let stream = GpuStream::new()?;
    let mut state = 0x5eed_u64;

    let mut layers = Vec::new();
    for il in (0..cfg.n_layer).filter(|&il| cfg.is_moe(il)) {
        let up = gguf.tensor_info(&format!("blk.{il}.ffn_up_exps.weight"))?;
        let down = gguf.tensor_info(&format!("blk.{il}.ffn_down_exps.weight"))?;
        let f = cfg.n_ff_exp[il];
        let (up_per, down_per) = (up.byte_size() / cfg.n_expert, down.byte_size() / cfg.n_expert);
        let down_off = up_per.div_ceil(256) * 256;
        let slot_len = (down_off + down_per).div_ceil(256) * 256;
        let (up_bytes, down_bytes) = (gguf.tensor_bytes(up), gguf.tensor_bytes(down));
        let mut ids: Vec<usize> = Vec::new();
        while ids.len() < pool.min(cfg.n_expert) {
            let e = (next_u64(&mut state) % cfg.n_expert as u64) as usize;
            if !ids.contains(&e) {
                ids.push(e);
            }
        }
        let mut host = vec![0u8; slot_len * ids.len()];
        for (k, &e) in ids.iter().enumerate() {
            let s = &mut host[k * slot_len..(k + 1) * slot_len];
            s[..up_per].copy_from_slice(&up_bytes[e * up_per..(e + 1) * up_per]);
            s[down_off..down_off + down_per].copy_from_slice(&down_bytes[e * down_per..(e + 1) * down_per]);
        }
        layers.push(Layer {
            index: il,
            up_type: up.dtype,
            down_type: down.dtype,
            f,
            slots: DeviceBuf::from_slice(&host, Some(&stream))?,
            slot_len,
            down_off,
            ids,
        });
    }
    let f_max = layers.iter().map(|l| l.f).max().unwrap_or(0);
    println!(
        "[expert-bench] {} MoE layers, d={d} f_max={f_max} used={used} pool={pool} reps={reps}, up types {:?}, down types {:?}",
        layers.len(),
        layers.iter().map(|l| format!("{:?}", l.up_type)).collect::<std::collections::BTreeSet<_>>(),
        layers.iter().map(|l| format!("{:?}", l.down_type)).collect::<std::collections::BTreeSet<_>>(),
    );

    for &tokens in &tokens_list {
        // Latent inputs, Q8_K, one row per token.
        let latent: Vec<f32> = (0..tokens * d)
            .map(|_| ((next_u64(&mut state) % 2_000_000) as f32 / 1e6 - 1.0) * 1.75)
            .collect();
        let mut q_up = Vec::new();
        for t in 0..tokens {
            q_up.extend(q8k_bytes(&latent[t * d..(t + 1) * d])?);
        }
        let q_up_dev = DeviceBuf::from_slice(&q_up, Some(&stream))?;
        let items = tokens * used;
        // One batch per (rep, layer), made before timing.
        let batches: Vec<Vec<Batch>> = (0..reps)
            .map(|_| layers.iter().map(|l| make_batch(l, tokens, used, &mut state)).collect())
            .collect();
        let mut acts: Vec<DeviceBuf<u8>> = layers
            .iter()
            .map(|l| DeviceBuf::alloc(items * l.f / QK_K * Q8K))
            .collect::<Result<_, _>>()?;
        let mut outs: Vec<DeviceBuf<f32>> =
            layers.iter().map(|_| DeviceBuf::alloc(items * d)).collect::<Result<_, _>>()?;
        let up_w = |l: &Layer| ExpertMatrix {
            ggml_type: l.up_type.to_u32(),
            block_bytes: l.up_type.type_size_bytes(),
            offset: 0,
            rows: l.f,
            cols: d,
        };
        let down_w = |l: &Layer| ExpertMatrix {
            ggml_type: l.down_type.to_u32(),
            block_bytes: l.down_type.type_size_bytes(),
            offset: l.down_off,
            rows: d,
            cols: l.f,
        };
        let run_up = |acts: &mut Vec<DeviceBuf<u8>>, rep: usize| -> Result<(), String> {
            for (k, l) in layers.iter().enumerate() {
                let b = &batches[rep][k];
                let e = ExpertItems { base: &b.base, counts: &b.counts, rows: &b.token, slots: &b.item };
                gpu::expert_up_act(&q_up_dev, &mut acts[k], up_w(l), e, false, &stream)?;
            }
            Ok(())
        };
        let run_down = |acts: &Vec<DeviceBuf<u8>>, outs: &mut Vec<DeviceBuf<f32>>, rep: usize| -> Result<(), String> {
            for (k, l) in layers.iter().enumerate() {
                let b = &batches[rep][k];
                let e = ExpertItems { base: &b.base, counts: &b.counts, rows: &b.item, slots: &b.item };
                gpu::expert_down(&acts[k], &mut outs[k], down_w(l), e, false, &stream)?;
            }
            Ok(())
        };
        // Warm-up.
        run_up(&mut acts, 0)?;
        run_down(&acts, &mut outs, 0)?;
        stream.sync()?;

        let (e0, e1, e2) = (GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?);
        e0.record(Some(&stream))?;
        for rep in 0..reps {
            run_up(&mut acts, rep)?;
        }
        e1.record(Some(&stream))?;
        for rep in 0..reps {
            run_down(&acts, &mut outs, rep)?;
        }
        e2.record(Some(&stream))?;
        stream.sync()?;
        let up_ms = GpuEvent::elapsed_ms(&e0, &e1)? as f64 / reps as f64;
        let down_ms = GpuEvent::elapsed_ms(&e1, &e2)? as f64 / reps as f64;
        let groups: f64 = batches.iter().flatten().map(|b| b.base.len() as f64).sum::<f64>()
            / (reps * layers.len()) as f64;
        // Bytes of the distinct experts read per layer (up and down matrices).
        let up_bytes: f64 = batches
            .iter()
            .flat_map(|r| r.iter().zip(&layers))
            .map(|(b, l)| b.base.len() as f64 * l.down_off as f64)
            .sum::<f64>()
            / reps as f64;
        let down_bytes: f64 = batches
            .iter()
            .flat_map(|r| r.iter().zip(&layers))
            .map(|(b, l)| b.base.len() as f64 * (l.slot_len - l.down_off) as f64)
            .sum::<f64>()
            / reps as f64;
        println!(
            "[expert-bench] tokens={tokens} groups/layer={groups:.1} up={up_ms:.3}ms down={down_ms:.3}ms per {} layers (up {:.1} us/layer {:.0} GB/s, down {:.1} us/layer {:.0} GB/s)",
            layers.len(),
            up_ms * 1e3 / layers.len() as f64,
            up_bytes / (up_ms * 1e-3) / 1e9,
            down_ms * 1e3 / layers.len() as f64,
            down_bytes / (down_ms * 1e-3) / 1e9,
        );

        if check {
            // Outputs of the last rep, every layer.
            run_up(&mut acts, reps - 1)?;
            run_down(&acts, &mut outs, reps - 1)?;
            stream.sync()?;
            let (mut bad_up, mut bad_down, mut n_up, mut n_down) = (0usize, 0usize, 0usize, 0usize);
            for (k, l) in layers.iter().enumerate() {
                let b = &batches[reps - 1][k];
                let act = acts[k].to_vec(Some(&stream))?;
                let out = outs[k].to_vec(Some(&stream))?;
                let up_info = gguf.tensor_info(&format!("blk.{}.ffn_up_exps.weight", l.index))?;
                let down_info = gguf.tensor_info(&format!("blk.{}.ffn_down_exps.weight", l.index))?;
                let (up_all, down_all) = (gguf.tensor_bytes(up_info), gguf.tensor_bytes(down_info));
                let up_row = quant::row_bytes(l.up_type, d)?;
                let down_row = quant::row_bytes(l.down_type, l.f)?;
                let act_len = l.f / QK_K * Q8K;
                let (up_type, down_type, lf, ids) = (l.up_type, l.down_type, l.f, &l.ids);
                let results: Vec<(usize, usize)> = (0..b.item.len())
                    .into_par_iter()
                    .map(|i| -> Result<(usize, usize), String> {
                        let e = ids[b.pool[i]];
                        let t = b.token[i] as usize;
                        let xq = q8k_blocks(&q_up[t * (d / QK_K) * Q8K..(t + 1) * (d / QK_K) * Q8K]);
                        let up_base = e * lf * up_row;
                        let h: Vec<f32> = (0..lf)
                            .map(|r| {
                                quant::dot_row_q8k(up_type, &up_all[up_base + r * up_row..up_base + (r + 1) * up_row], &xq)
                                    .map(relu_sqr)
                            })
                            .collect::<Result<_, _>>()?;
                        let want_act = q8k_bytes(&h)?;
                        let got_act = &act[i * act_len..(i + 1) * act_len];
                        let bad_a = usize::from(want_act != got_act);
                        // Down on the GPU's own activations.
                        let hq = q8k_blocks(got_act);
                        let down_base = e * d * down_row;
                        let mut bad_d = 0;
                        for r in 0..d {
                            let want = quant::dot_row_q8k(
                                down_type,
                                &down_all[down_base + r * down_row..down_base + (r + 1) * down_row],
                                &hq,
                            )?;
                            if want.to_bits() != out[i * d + r].to_bits() {
                                bad_d += 1;
                            }
                        }
                        Ok((bad_a, bad_d))
                    })
                    .collect::<Result<_, _>>()?;
                for (a, dd) in results {
                    bad_up += a;
                    bad_down += dd;
                }
                n_up += b.item.len();
                n_down += b.item.len() * d;
            }
            println!(
                "[expert-bench] check tokens={tokens}: up items {n_up} mismatched {bad_up}, down outputs {n_down} mismatched {bad_down} -> {}",
                if bad_up == 0 && bad_down == 0 { "PASS" } else { "FAIL" }
            );
            if bad_up != 0 || bad_down != 0 {
                return Err("bitwise check failed".into());
            }
        }
    }
    Ok(())
}
