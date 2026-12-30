//! Runs the Nano engine on a small random model and dumps every logit and
//! hidden value, so that two revisions can be compared bit for bit.
//! `compare.sh` copies this file into both trees.

use swik::{
    gpu::GpuStream,
    nano::{cpu::NanoCpuModel, expert::CpuKernel},
    nano_full::NanoFullModel,
    warehouse::WarehouseConfig,
};

unsafe extern "C" {
    fn emu_launches() -> i64;
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, out_path, mode] = &args[..] else {
        return Err("usage: hip_emu_drive MODEL OUT decode|prompt|graph|overlap".into());
    };
    let stream = GpuStream::new()?;
    let cpu = NanoCpuModel::open(std::path::Path::new(model))?;
    let mut warehouse = WarehouseConfig::vram_only();
    if mode == "overlap" {
        warehouse.ram_limit_bytes = 2 << 30;
        warehouse.cpu_copies = true;
    }
    let mut m = NanoFullModel::from_cpu(cpu, 80, 4200, warehouse, &stream)?;
    match mode.as_str() {
        "overlap" => {
            // validate_cpu_activation would fail here: libm tanhf is not the GPU one.
            m.moe.configure_cpu_experts(CpuKernel::Avx2, 1, 40, true, false)?;
        }
        "graph" => m.enable_expert_graphs(&stream)?,
        _ => {}
    }
    let mut out: Vec<f32> = Vec::new();
    let mut last = 0i64;
    let mut show = |name: &str, x: &[f32]| {
        let top = (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap();
        let total = unsafe { emu_launches() };
        println!("{name}: top {top} {:.6}, {} launches", x[top], total - last);
        last = total;
    };

    if mode != "prompt" {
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
        let batches = if mode == "decode" { &batches[..] } else { &[] };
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
