//! Runs the Nano engine on a small random model and dumps every logit and
//! hidden value, so that two revisions can be compared bit for bit.
//! `compare.sh` copies this file into both trees.

use swik::{
    gpu::{DeviceBuf, GpuStream},
    nano::{KvFormat, cpu::NanoCpuModel, expert::CpuKernel},
    nano_full::NanoFullModel,
    nano_sparse::SparseKvCache,
    warehouse::WarehouseConfig,
};

unsafe extern "C" {
    fn emu_counts(out: *mut i64);
}

/// `HIP_EMU_KV`, f16 unless set: revisions without FP8 know nothing else.
fn kv_format() -> Result<KvFormat, String> {
    KvFormat::parse(&std::env::var("HIP_EMU_KV").unwrap_or("f16".into()))
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// One sparse layer past 2,048 cached tokens, on a cache of random rows:
/// single tokens, a verify batch, and a prompt chunk that crosses 2,048.
/// Returns what must not change; the prompt rows are compared with the
/// one-token path instead, because old revisions select wrong cells for them.
fn sparse(m: &NanoFullModel, stream: &GpuStream) -> Result<Vec<f32>, String> {
    let (e, il) = (m.cfg.n_embd, 0);
    let mut out = Vec::new();
    let filled = |tokens: usize| -> Result<SparseKvCache, String> {
        let mut kv = SparseKvCache::new(&m.cfg, 8192, kv_format()?, stream)?;
        let cache = kv.layer_mut(il).ok_or("layer 0 is not sparse")?;
        let rows = |width: usize, seed: u64| {
            DeviceBuf::from_slice(&noise(tokens * width, seed), Some(stream))
        };
        cache.append_device(&rows(256, 11)?, &rows(256, 12)?, &rows(128, 13)?, stream)?;
        Ok(kv)
    };
    let x = noise(40 * e, 14);
    for (start, batch) in [(2035usize, 1usize), (2047, 1), (2044, 8), (5000, 1), (5000, 4)] {
        let mut kv = filled(start)?;
        let x = DeviceBuf::from_slice(&x[..batch * e], Some(stream))?;
        let y = m.sparse.forward(il, &x, batch, kv.layer_mut(il).unwrap(), stream)?;
        out.extend(y.to_vec(Some(stream))?);
    }
    let mut kv = filled(2035)?;
    let x_all = DeviceBuf::from_slice(&x, Some(stream))?;
    let y = m.sparse.forward_prompt(il, &x_all, 40, kv.layer_mut(il).unwrap(), stream)?;
    let y = y.to_vec(Some(stream))?;
    let mut kv = filled(2035)?;
    for row in 0..40 {
        let x = DeviceBuf::from_slice(&x[row * e..(row + 1) * e], Some(stream))?;
        let one = m.sparse.forward(il, &x, 1, kv.layer_mut(il).unwrap(), stream)?;
        let one = one.to_vec(Some(stream))?;
        let y = &y[row * e..(row + 1) * e];
        let (diff, norm) = one.iter().zip(y).fold((0.0f64, 0.0f64), |(d, n), (a, b)| {
            (d + ((a - b) as f64).powi(2), n + (*a as f64).powi(2))
        });
        if row % 3 == 0 {
            let cells = 2036 + row;
            println!("prompt row of {cells} cells: {:.3} off one token", (diff / norm).sqrt());
        }
    }
    Ok(out)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, out_path, mode] = &args[..] else {
        return Err("usage: hip_emu_drive MODEL OUT decode|ram|reach|prompt|graph|overlap|sparse|verify".into());
    };
    let stream = GpuStream::new()?;
    let mut cpu = NanoCpuModel::open(std::path::Path::new(model))?;
    cpu.cfg.kv_format = kv_format()?;
    let mut warehouse = WarehouseConfig::vram_only();
    if mode == "overlap" {
        warehouse.ram_limit_bytes = 2 << 30;
        warehouse.cpu_copies = true;
    }
    // "ram" has 12 slots per layer for 32 experts, so most picks are misses.
    // "reach" adds all other experts in pinned RAM, where the GPU finds them.
    let few = mode == "ram" || mode == "reach";
    let slots = if few { 48 } else { 80 };
    if few {
        warehouse.ram_limit_bytes = 2 << 30;
        warehouse.pinned_ram = mode == "reach";
    }
    let mut m = NanoFullModel::from_cpu(cpu, slots, 4200, warehouse, &stream)?;
    match mode.as_str() {
        "overlap" => {
            // validate_cpu_activation would fail here: libm tanhf is not the GPU one.
            m.moe.configure_cpu_experts(CpuKernel::Avx2, 1, 40, true, false)?;
        }
        "graph" => m.enable_expert_graphs(&stream)?,
        "reach" => {
            m.moe.prompt_boundary(&stream)?;
        }
        _ => {}
    }
    let mut out: Vec<f32> = Vec::new();
    let mut last = [0i64; 7];
    // Launches, how many of them waited for the ones before, copies, how many
    // of those are launches as well (small ones), and event and stream waits.
    let mut show = |name: &str, x: &[f32]| {
        let top = (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap();
        let mut now = [0i64; 7];
        unsafe { emu_counts(now.as_mut_ptr()) };
        let d: Vec<i64> = now.iter().zip(last).map(|(a, b)| a - b).collect();
        println!(
            "{name}: top {top} {:.6}, {} launches ({} in order), {} copies ({} small), {} events, {} stream waits, {} host waits",
            x[top], d[0], d[1], d[2], d[3], d[4], d[5], d[6]
        );
        last = now;
    };

    if mode == "verify" {
        // Every verify row must have the bits of the same token decoded alone.
        for tokens in [&[9u32, 8, 7][..], &[1, 2], &[100, 101, 102, 103, 104, 105]] {
            let mut plan = m.forward_verify(tokens, &stream)?;
            let (logits, hidden) = (plan.logits.clone(), plan.hidden.clone());
            m.commit_verify(&mut plan, 0, &stream)?;
            let mut same = true;
            for (i, &token) in tokens.iter().enumerate() {
                let s = m.forward_token_hidden(token, true, true, false, &stream)?;
                let (l, h) = (s.logits.ok_or("no logits")?, s.hidden.ok_or("no hidden state")?);
                same &= l[..] == logits[i * l.len()..(i + 1) * l.len()];
                same &= h[..] == hidden[i * h.len()..(i + 1) * h.len()];
                out.extend(l);
            }
            let result = if same { "same bits" } else { "DIFFERENT" };
            println!("verify of {} and decode: {result}", tokens.len());
        }
    } else if mode == "sparse" {
        out = sparse(&m, &stream)?;
    } else if mode != "prompt" {
        let mut decode = |m: &mut NanoFullModel, token: u32| -> Result<(), String> {
            let s = m.forward_token_hidden(token, true, true, false, &stream)?;
            let logits = s.logits.ok_or("no logits")?;
            show("decode", &logits);
            out.extend(logits);
            out.extend(s.hidden.ok_or("no hidden state")?);
            Ok(())
        };
        decode(&mut m, 5)?;
        decode(&mut m, 77)?;
        decode(&mut m, 300)?;
        // Verify batches that keep a part, all and half of their tokens.
        let batches: [(&[u32], usize); 3] =
            [(&[9, 8, 7, 6], 2), (&[1, 2], 2), (&[100, 101, 102, 103, 104, 105], 3)];
        let batches = if mode == "decode" || few { &batches[..] } else { &[] };
        for &(tokens, keep) in batches {
            let mut plan = m.forward_verify(tokens, &stream)?;
            show("verify", &plan.logits);
            out.extend(&plan.logits);
            out.extend(&plan.hidden);
            m.commit_verify(&mut plan, keep, &stream)?;
            let s = m.forward_token(33, true, true, false, &stream)?;
            let logits = s.logits.ok_or("no logits")?;
            show("commit + decode", &logits);
            out.extend(logits);
        }
    } else {
        m.forward_token(3, true, true, false, &stream)?;
        let tokens: Vec<u32> = (0..34).map(|i| (i * 13 + 5) % 512).collect();
        let s = m.forward_prompt_chunk(&tokens, true, true, false, &stream)?;
        let logits = s.logits.ok_or("no logits")?;
        show("prompt of 34", &logits);
        out.extend(logits);
        let s = m.forward_token(33, true, true, false, &stream)?;
        let logits = s.logits.ok_or("no logits")?;
        show("decode", &logits);
        out.extend(logits);
    }
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out_path, bytes).map_err(|e| e.to_string())
}
