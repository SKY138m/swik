//! Correctness checks for the interleaved ("IL") verify weight layout.
//!
//! For every supported quantization type:
//!   1. repack a real tensor slice into Tile16 and into IL,
//!   2. unpack IL back to Tile16 and require byte-exact equality,
//!   3. compare the IU8 and FP16 verify matmuls over Tile16 vs IL,
//!   4. compare the draft verify kernel (`glimmer_gemm_x16`) with FP16.
//!
//! RP2_IQ1 is an exec-time repack of IQ1_S/IQ1_M, so it is converted first and
//! then checked the same way.

use std::collections::HashMap;

use swik::gguf::{GgmlType, GgufFile};
use swik::gpu::{self, DeviceBuf, GpuStream};

fn check_il(
    tag: &str,
    name: &str,
    d_raw: &DeviceBuf<u8>,
    n_rows: usize,
    cols: usize,
    m: usize,
    exec_type: u32,
    stream: &GpuStream,
) -> Result<(), Box<dyn std::error::Error>> {
    let src_bytes = d_raw.len();
    let mut d_t16 = DeviceBuf::<u8>::alloc(src_bytes)?;
    gpu::repack_tile16(d_raw, &mut d_t16, exec_type, n_rows, cols, Some(stream))?;
    let mut d_il = DeviceBuf::<u8>::alloc(src_bytes)?;
    gpu::repack_il(d_raw, &mut d_il, exec_type, n_rows, cols, Some(stream))?;

    // IL -> Tile16 must reproduce the direct Tile16 repack byte for byte.
    let mut d_back = DeviceBuf::<u16>::alloc(src_bytes / 2)?;
    gpu::unpack_il_tile16(&d_il, &mut d_back, exec_type, n_rows, cols, Some(stream))?;
    let h_t16 = d_t16.to_vec(Some(stream))?;
    let h_back = d_back.to_vec(Some(stream))?;
    let mut bad_bytes = 0usize;
    let mut first_bad = None;
    for i in 0..h_t16.len() {
        let w = h_back[i / 2];
        let b = if i % 2 == 0 { (w & 0xFF) as u8 } else { (w >> 8) as u8 };
        if h_t16[i] != b {
            bad_bytes += 1;
            if first_bad.is_none() {
                first_bad = Some(i);
            }
        }
    }

    // Random activations -> per-256-block int8.
    let mut x_host = vec![0.0f32; m * cols];
    for (i, v) in x_host.iter_mut().enumerate() {
        let r = ((i as u64).wrapping_mul(2654435761) & 0xFFFF) as f32 / 32768.0;
        *v = r * 2.0 - 1.0;
    }
    let d_x = DeviceBuf::from_slice(&x_host, Some(stream))?;
    let mut d_xi8 = DeviceBuf::<i8>::alloc(m * cols)?;
    let mut d_xsc = DeviceBuf::<f32>::alloc(m * cols / 256)?;
    let mut d_xsum = DeviceBuf::<f32>::alloc(m * cols / 16)?;
    gpu::quantize_f32_to_i8_blk256_sum16(
        &d_x, &mut d_xi8, &mut d_xsc, &mut d_xsum, m * cols, Some(stream),
    )?;

    let mut y_t16 = DeviceBuf::<f32>::alloc(m * n_rows)?;
    let mut y_il = DeviceBuf::<f32>::alloc(m * n_rows)?;
    let mut sk1 = DeviceBuf::<f32>::alloc(8 * 16 * 8192)?;
    let mut sk2 = DeviceBuf::<f32>::alloc(8 * 16 * 8192)?;
    gpu::matmul_quant_wmma16_i8(
        &d_xi8, &d_xsc, &d_xsum, &d_t16, &mut y_t16, Some(&mut sk1),
        exec_type, m, n_rows, cols, Some(stream),
    )?;
    gpu::matmul_quant_wmma16_i8_il(
        &d_xi8, &d_xsc, &d_xsum, &d_il, &mut y_il, Some(&mut sk2),
        exec_type, m, n_rows, cols, Some(stream),
    )?;
    let h_y16 = y_t16.to_vec(Some(stream))?;
    let h_yil = y_il.to_vec(Some(stream))?;
    let mut max_abs = 0.0f32;
    let mut rel_num = 0.0f64;
    let mut rel_den = 0.0f64;
    for (a, b) in h_y16.iter().zip(h_yil.iter()) {
        max_abs = max_abs.max((a - b).abs());
        rel_num += ((a - b) as f64).powi(2);
        rel_den += (*a as f64).powi(2);
    }
    let rel = (rel_num / rel_den.max(1e-30)).sqrt();
    println!(
        "  {tag:8} {name:<28} rows={n_rows} cols={cols} | unpack_bad_bytes={bad_bytes} first_bad={first_bad:?} | matmul max_abs={max_abs:.3e} rel_l2={rel:.3e}"
    );
    assert_eq!(bad_bytes, 0, "{tag}: IL round-trip mismatch");
    assert!(rel < 1e-5, "{tag}: IL matmul differs: rel_l2={rel}");

    // FP16 verify path: Tile16 f16 WMMA vs IL f16 WMMA.
    let mut d_xf16 = DeviceBuf::<u16>::alloc(m * cols)?;
    gpu::f32_to_f16(&d_x, &mut d_xf16, m * cols, Some(stream))?;
    let mut yf_t16 = DeviceBuf::<f32>::alloc(m * n_rows)?;
    let mut yf_il = DeviceBuf::<f32>::alloc(m * n_rows)?;
    gpu::matmul_quant_wmma16_f16(
        &d_xf16, &d_t16, &mut yf_t16, Some(&mut sk1), exec_type,
        m, n_rows, cols, Some(stream),
    )?;
    gpu::matmul_quant_wmma16_f16_il(
        &d_xf16, &d_il, &mut yf_il, Some(&mut sk2), exec_type,
        m, n_rows, cols, Some(stream),
    )?;
    let h_yf16 = yf_t16.to_vec(Some(stream))?;
    let h_yfil = yf_il.to_vec(Some(stream))?;
    let f16_max_abs = h_yf16
        .iter()
        .zip(h_yfil.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("           f16_tile16_vs_f16_il max_abs={f16_max_abs:.3e}");
    assert!(f16_max_abs < 1e-4, "{tag}: IL f16 matmul differs: max_abs={f16_max_abs}");

    // The kernel that drafts are verified with, on int8 activations, against FP16.
    if m == 16 {
        let mut d_x16 = DeviceBuf::<u8>::alloc(cols / 256 * gpu::X16_BYTES)?;
        gpu::glimmer_to_x16(&d_x, None, &mut d_x16, cols, Some(stream))?;
        let mut y_gemm = DeviceBuf::<f32>::alloc(m * n_rows)?;
        let mut parts = [gpu::GemvPart { w: &d_il, y: &mut y_gemm, ggml_type: exec_type, n: n_rows }];
        gpu::glimmer_gemm_x16(&d_x16, &mut parts, cols, &mut gpu::GlimmerWarmer::new(16, 4)?, Some(stream))?;
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (a, b) in h_yf16.iter().zip(y_gemm.to_vec(Some(stream))?) {
            num += ((a - b) as f64).powi(2);
            den += (*a as f64).powi(2);
        }
        let rel = (num / den.max(1e-30)).sqrt();
        println!("           f16_tile16_vs_gemm_x16 rel_l2={rel:.3e}");
        assert!(rel < 0.02, "{tag}: gemm over X16 differs: rel_l2={rel}");
    }
    Ok(())
}

/// The best tokens by the high bits of the output matrix, against its full product.
fn check_short_head(gguf: &GgufFile, stream: &GpuStream) -> Result<(), Box<dyn std::error::Error>> {
    let info = gguf.tensor_info("output.weight")?;
    if info.dtype != GgmlType::IQ4XS {
        return Ok(());
    }
    let (cols, n) = (info.dims[0] as usize, info.dims[1] as usize);
    let raw = DeviceBuf::from_slice(gguf.tensor_bytes(info), Some(stream))?;
    let mut w = DeviceBuf::<u8>::alloc(raw.len())?;
    gpu::repack_il(&raw, &mut w, info.dtype.to_u32(), n, cols, Some(stream))?;
    let high = gpu::glimmer_high_bits(&w, n, cols, Some(stream))?;
    // Vectors near rows of the matrix itself, so that a few tokens stand out.
    let picks: Vec<usize> = (0..16).map(|t| (t * 12_345 + 777) % n).collect();
    let row_bytes = cols / 256 * 136;
    let mut x = vec![0.0f32; 16 * cols];
    for (t, x) in x.chunks_exact_mut(cols).enumerate() {
        let at = picks[t] * row_bytes;
        swik::nano::quant::dequantize_row(info.dtype, &gguf.tensor_bytes(info)[at..at + row_bytes], x)?;
        let most = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (i, v) in x.iter_mut().enumerate() {
            *v += most * (((i * 7 + t * 13) as u64).wrapping_mul(2654435761) & 0xFFFF) as f32 / 65536.0;
        }
    }
    let mut x16 = DeviceBuf::<u8>::alloc(cols / 256 * gpu::X16_BYTES)?;
    gpu::glimmer_to_x16(&DeviceBuf::from_slice(&x, Some(stream))?, None, &mut x16, cols, Some(stream))?;
    let mut warmer = gpu::GlimmerWarmer::new(16, 4)?;
    let mut y = DeviceBuf::<f32>::alloc(16 * n)?;
    let mut parts = [gpu::GemvPart { w: &w, y: &mut y, ggml_type: info.dtype.to_u32(), n }];
    gpu::glimmer_gemm_x16(&x16, &mut parts, cols, &mut warmer, Some(stream))?;
    let full = y.to_vec(Some(stream))?;
    let mut io = gpu::GlimmerStepIo::new(16, gpu::GlimmerShortHead::WORDS)?;
    let mut head = gpu::GlimmerShortHead::new(n)?;
    let short = head.record(&x16, &w, &high, [n, cols], 16, &io, 0, &mut warmer, Some(stream))?.to_vec(Some(stream))?;
    let list = io.results(stream)?;
    let len = gpu::GlimmerShortHead::row_len();
    let tiles = short[..len].iter().filter(|v| **v > f32::MIN).count() / 16;
    let mut missed = 0;
    for t in 0..16 {
        let (full, short) = (&full[t * n..(t + 1) * n], &short[t * len..t * len + tiles * 16]);
        for (i, v) in short.iter().enumerate() {
            assert_eq!(v.to_bits(), full[gpu::GlimmerStepIo::short_token(list, i)].to_bits(), "short head: other logits");
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.select_nth_unstable_by(16, |a, b| full[*b].total_cmp(&full[*a]));
        missed += order[..16].iter().filter(|&&i| !list[..tiles].contains(&(i as u32 / 16))).count();
    }
    println!("  short head: {tiles} of {} tiles, {missed} of 256 best tokens missed", n / 16);
    assert!((16..=1024).contains(&tiles) && missed <= 8, "short head misses tokens");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args.get(1).ok_or("usage: test_il <glimmer.gguf> [--bench]")?;
    let bench = args.iter().any(|a| a == "--bench");
    let gguf = GgufFile::open(model_path)?;
    let _dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;

    let want = [
        GgmlType::Q8_0,
        GgmlType::Q2_0,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::IQ2XXS,
        GgmlType::IQ2XS,
        GgmlType::IQ2S,
        GgmlType::IQ3XXS,
        GgmlType::IQ3S,
        GgmlType::IQ4XS,
    ];

    let mut sample: HashMap<GgmlType, String> = HashMap::new();
    for (name, info) in &gguf.tensors {
        if want.contains(&info.dtype) && info.dims[0] % 256 == 0 && info.dims[1] >= 16 {
            // Prefer a large K so split-K stays exercised.
            let pick = match sample.get(&info.dtype) {
                None => true,
                Some(prev) => {
                    let prev_info = gguf.tensor_info(prev)?;
                    info.dims[0] > prev_info.dims[0]
                }
            };
            if pick {
                sample.insert(info.dtype, name.clone());
            }
        }
    }

    let n_rows = 16usize;
    let m = 16usize;
    for &qt in &want {
        let tag = format!("{qt:?}");
        let name = sample
            .get(&qt)
            .ok_or_else(|| format!("no suitable tensor for {tag}"))?;
        let info = gguf.tensor_info(name)?;
        let cols = info.dims[0] as usize;
        let blk_elems = qt.block_size();
        let blk_bytes = qt.type_size_bytes();
        let row_bytes = (cols / blk_elems) * blk_bytes;
        let raw_all = gguf.tensor_bytes(info);
        let slice = &raw_all[..n_rows * row_bytes];
        let d_raw = DeviceBuf::from_slice(slice, Some(&stream))?;
        check_il(&tag, name, &d_raw, n_rows, cols, m, qt.to_u32(), &stream)?;
    }

    check_short_head(&gguf, &stream)?;

    // RP2_IQ1: convert a 16-row IQ1_S slice and check exec type 50 the same way.
    let mut iq1s: Option<(usize, String)> = None;
    for (name, info) in &gguf.tensors {
        if info.dtype == GgmlType::IQ1S && info.dims[0] % 256 == 0 && info.dims[1] >= 16 {
            let cols = info.dims[0] as usize;
            if iq1s.as_ref().map_or(true, |(c, _)| cols > *c) {
                iq1s = Some((cols, name.clone()));
            }
        }
    }
    if let Some((cols, name)) = iq1s {
        let info = gguf.tensor_info(&name)?;
        let raw_all = gguf.tensor_bytes(info);
        let src_row_bytes =
            (cols / GgmlType::IQ1S.block_size()) * GgmlType::IQ1S.type_size_bytes();
        let d_src = DeviceBuf::from_slice(&raw_all[..n_rows * src_row_bytes], Some(&stream))?;
        let dst_row_bytes = (cols / 256) * 100;
        let mut d_rp = DeviceBuf::<u8>::alloc(n_rows * dst_row_bytes)?;
        gpu::repack_quant(
            &d_src, &mut d_rp, GgmlType::IQ1S.to_u32(), 50, n_rows, cols, Some(&stream),
        )?;
        stream.sync()?;
        check_il("RP2_IQ1", &name, &d_rp, n_rows, cols, m, 50, &stream)?;
    } else {
        println!("  RP2_IQ1  (no IQ1_S tensor in model; skipped)");
    }

    if bench {
        println!("\n[bench] full largest tensor per type, m=16, IU8 WMMA Tile16 vs IL");
        println!("  {:8} {:<28} {:>6}x{:>5} {:>8} {:>10} {:>10} {:>8}", "type", "tensor", "n", "k", "MiB", "tile16 ms", "il ms", "speedup");
        for &qt in &want {
            let tag = format!("{qt:?}");
            let mut best: Option<(usize, String)> = None;
            for (name, info) in &gguf.tensors {
                if info.dtype == qt && info.dims[0] % 256 == 0 && info.dims[1] % 16 == 0 {
                    let bytes = gguf.tensor_bytes(info).len();
                    if best.as_ref().map_or(true, |(b, _)| bytes > *b) {
                        best = Some((bytes, name.clone()));
                    }
                }
            }
            let (_, name) = best.ok_or_else(|| format!("no bench tensor for {tag}"))?;
            let info = gguf.tensor_info(&name)?;
            let cols = info.dims[0] as usize;
            let rows = info.dims[1] as usize;
            let raw = gguf.tensor_bytes(info);
            let d_raw = DeviceBuf::from_slice(raw, Some(&stream))?;
            let mut d_t16 = DeviceBuf::<u8>::alloc(raw.len())?;
            gpu::repack_tile16(&d_raw, &mut d_t16, qt.to_u32(), rows, cols, Some(&stream))?;
            let mut d_il = DeviceBuf::<u8>::alloc(raw.len())?;
            gpu::repack_il(&d_raw, &mut d_il, qt.to_u32(), rows, cols, Some(&stream))?;

            let m = 16usize;
            let x_host: Vec<f32> = (0..m * cols)
                .map(|i| (((i as u64).wrapping_mul(2654435761) & 0xFFFF) as f32 / 32768.0) - 1.0)
                .collect();
            let d_x = DeviceBuf::from_slice(&x_host, Some(&stream))?;
            let mut d_xi8 = DeviceBuf::<i8>::alloc(m * cols)?;
            let mut d_xsc = DeviceBuf::<f32>::alloc(m * cols / 256)?;
            let mut d_xsum = DeviceBuf::<f32>::alloc(m * cols / 16)?;
            gpu::quantize_f32_to_i8_blk256_sum16(
                &d_x, &mut d_xi8, &mut d_xsc, &mut d_xsum, m * cols, Some(&stream),
            )?;
            let mut y_t16 = DeviceBuf::<f32>::alloc(m * rows)?;
            let mut y_il = DeviceBuf::<f32>::alloc(m * rows)?;
            let mut sk = DeviceBuf::<f32>::alloc(8 * 16 * 8192)?;
            let mut sk2 = DeviceBuf::<f32>::alloc(8 * 16 * 8192)?;

            let run = |il: bool, y: &mut DeviceBuf<f32>, sk: &mut DeviceBuf<f32>| -> Result<f64, String> {
                let t0 = std::time::Instant::now();
                for _ in 0..5 {
                    if il {
                        gpu::matmul_quant_wmma16_i8_il(
                            &d_xi8, &d_xsc, &d_xsum, &d_il, y, Some(sk), qt.to_u32(),
                            m, rows, cols, Some(&stream),
                        )?;
                    } else {
                        gpu::matmul_quant_wmma16_i8(
                            &d_xi8, &d_xsc, &d_xsum, &d_t16, y, Some(sk), qt.to_u32(),
                            m, rows, cols, Some(&stream),
                        )?;
                    }
                }
                stream.sync()?;
                Ok(t0.elapsed().as_secs_f64() * 1000.0 / 5.0)
            };
            let _ = run(false, &mut y_t16, &mut sk)?;
            let _ = run(true, &mut y_il, &mut sk2)?;
            stream.sync()?;
            let h1 = y_t16.to_vec(Some(&stream))?;
            let h2 = y_il.to_vec(Some(&stream))?;
            let maxd = h1.iter().zip(h2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let ms_t16 = run(false, &mut y_t16, &mut sk)?;
            let ms_il = run(true, &mut y_il, &mut sk2)?;
            let mib = raw.len() as f64 / (1024.0 * 1024.0);
            let gbs = |ms: f64| raw.len() as f64 / 1e9 / (ms / 1000.0);
            println!(
                "  {:8} {:<28} {:>6}x{:>5} {:>8.1} {:>10.3} {:>10.3} {:>7.2}x  (t16 {:.1} GB/s, il {:.1} GB/s, maxdiff={:.2e})",
                tag, name, rows, cols, mib, ms_t16, ms_il, ms_t16 / ms_il, gbs(ms_t16), gbs(ms_il), maxd
            );
        }
    }
    println!("[test_il] all supported types passed");
    Ok(())
}
