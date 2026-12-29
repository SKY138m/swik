//! Step 1 verification: test all 13 GGML quantization types in Glimmer 1.5 GGUF
//! by dequantizing real rows on GPU (`my_hip_dequantize_row_f32`) and verifying
//! `my_hip_matmul_quant_f32` against CPU F32 dot of the dequantized rows,
//! while dumping raw+dequantized rows for 1:1 comparison with `llama.cpp` (`libggml-base.so`).

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

use swik::gguf::{GgmlType, GgufFile};
use swik::gpu::{self, DeviceBuf, GpuStream};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model_path = PathBuf::from(
        args.get(1)
            .cloned()
            .ok_or("usage: test_quant13 <glimmer.gguf> [dump_dir]")?,
    );
    let dump_dir = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("quant13_check"));
    std::fs::create_dir_all(&dump_dir)?;

    let gguf = GgufFile::open(&model_path)?;
    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    println!("[test_quant13] GPU: {} ({})", dev.name, dev.arch);

    let want_types = [
        GgmlType::Q8_0,
        GgmlType::Q2_0,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::IQ1S,
        GgmlType::IQ1M,
        GgmlType::IQ2XXS,
        GgmlType::IQ2XS,
        GgmlType::IQ2S,
        GgmlType::IQ3XXS,
        GgmlType::IQ3S,
        GgmlType::IQ4XS,
    ];

    // Find one real tensor in the GGUF for each of the 13 quantization types
    let mut sample_tensors: HashMap<GgmlType, String> = HashMap::new();
    for info in gguf.tensors.values() {
        if want_types.contains(&info.dtype) && !sample_tensors.contains_key(&info.dtype) {
            sample_tensors.insert(info.dtype, info.name.clone());
        }
    }

    let mut manifest = String::new();
    for &qt in &want_types {
        let tname = sample_tensors
            .get(&qt)
            .ok_or_else(|| format!("missing tensor of type {:?}", qt))?;
        let info = gguf.tensor_info(tname)?;
        let raw_all = gguf.tensor_bytes(info);
        let k = info.dims[0] as usize; // row length
        let n_rows = 32usize.min(info.dims[1] as usize);
        let blk_elems = qt.block_size();
        let blk_bytes = qt.type_size_bytes();
        let row_bytes = (k / blk_elems) * blk_bytes;
        let slice = &raw_all[..n_rows * row_bytes];

        let d_raw = DeviceBuf::from_slice(slice, Some(&stream))?;
        let mut d_deq = DeviceBuf::<f32>::alloc(n_rows * k)?;
        gpu::dequantize_row_f32(&d_raw, &mut d_deq, qt.to_u32(), n_rows * k, Some(&stream))?;
        let h_deq = d_deq.to_vec(Some(&stream))?;

        // Also test matmul_quant_f32 (M=2, N=n_rows, K=k) against exact F32 dot of h_deq
        let m = 2usize;
        let x_host: Vec<f32> = (0..16 * k)
            .map(|i| (((i * 2654435761) & 0xFFFF) as f32 / 32768.0) - 1.0)
            .collect();
        let d_x = DeviceBuf::from_slice(&x_host, Some(&stream))?;
        let mut d_y = DeviceBuf::<f32>::alloc(m * n_rows)?;
        gpu::matmul_quant_f32(&d_x, &d_raw, &mut d_y, qt.to_u32(), m, n_rows, k, Some(&stream))?;
        let h_y = d_y.to_vec(Some(&stream))?;

        let mut max_mm_err = 0.0f64;
        let mut ref_norm_sq = 0.0f64;
        let mut diff_norm_sq = 0.0f64;
        for mi in 0..m {
            for ni in 0..n_rows {
                let mut dot = 0.0f64;
                for j in 0..k {
                    dot += x_host[mi * k + j] as f64 * h_deq[ni * k + j] as f64;
                }
                let got = h_y[mi * n_rows + ni] as f64;
                let err = (got - dot).abs();
                if err > max_mm_err {
                    max_mm_err = err;
                }
                ref_norm_sq += dot * dot;
                diff_norm_sq += err * err;
            }
        }
        let rel_l2 = (diff_norm_sq / ref_norm_sq.max(1e-30)).sqrt();

        // Test Tile16 repack + matmul_quant_wmma16_f16 (M=16, with Split-K) against exact F32 dot
        let mut d_t16 = DeviceBuf::<u8>::alloc(slice.len())?;
        gpu::repack_tile16(&d_raw, &mut d_t16, qt.to_u32(), n_rows, k, Some(&stream))?;
        let mut d_x16 = DeviceBuf::<u16>::alloc(16 * k)?;
        gpu::f32_to_f16(&d_x, &mut d_x16, 16 * k, Some(&stream))?;
        let mut d_y16 = DeviceBuf::<f32>::alloc(16 * n_rows)?;
        let mut d_sk = DeviceBuf::<f32>::alloc(8 * 16 * n_rows)?;
        gpu::matmul_quant_wmma16_f16(
            &d_x16, &d_t16, &mut d_y16, Some(&mut d_sk),
            qt.to_u32(), 16, n_rows, k, Some(&stream),
        )?;
        let h_y16 = d_y16.to_vec(Some(&stream))?;
        let mut w16_ref_sq = 0.0f64;
        let mut w16_diff_sq = 0.0f64;
        for mi in 0..16 {
            for ni in 0..n_rows {
                let mut dot = 0.0f64;
                for j in 0..k {
                    dot += x_host[mi * k + j] as f64 * h_deq[ni * k + j] as f64;
                }
                let err = (h_y16[mi * n_rows + ni] as f64 - dot).abs();
                w16_ref_sq += dot * dot;
                w16_diff_sq += err * err;
            }
        }
        let w16_rel_l2 = (w16_diff_sq / w16_ref_sq.max(1e-30)).sqrt();

        // Also test dequantize_tile16_row_f16
        let mut d_deq16 = DeviceBuf::<u16>::alloc(n_rows * k)?;
        gpu::dequantize_tile16_row_f16(&d_t16, &mut d_deq16, qt.to_u32(), n_rows, k, Some(&stream))?;
        let h_deq16 = d_deq16.to_vec(Some(&stream))?;
        let mut d16_ref_sq = 0.0f64;
        let mut d16_diff_sq = 0.0f64;
        for i in 0..n_rows * k {
            let r = h_deq[i] as f64;
            let g = half::f16::from_bits(h_deq16[i]).to_f32() as f64;
            d16_ref_sq += r * r;
            d16_diff_sq += (g - r) * (g - r);
        }
        let deq16_rel_l2 = (d16_diff_sq / d16_ref_sq.max(1e-30)).sqrt();

        // Also test matmul_quant_q8_1_f32 (M=1, row 0 of x_host) against exact F32 dot
        let mut d_q8_1 = DeviceBuf::<u8>::alloc((k / 32) * 40)?;
        let mut d_y_q8 = DeviceBuf::<f32>::alloc(n_rows)?;
        gpu::quantize_q8_1_f32(&d_x, &mut d_q8_1, k, Some(&stream))?;
        gpu::matmul_quant_q8_1_f32(&d_q8_1, &d_raw, &mut d_y_q8, qt.to_u32(), n_rows, k, Some(&stream))?;
        let h_y_q8 = d_y_q8.to_vec(Some(&stream))?;
        let mut q8_ref_sq = 0.0f64;
        let mut q8_diff_sq = 0.0f64;
        for ni in 0..n_rows {
            let mut dot = 0.0f64;
            for j in 0..k {
                dot += x_host[j] as f64 * h_deq[ni * k + j] as f64;
            }
            let err = (h_y_q8[ni] as f64 - dot).abs();
            q8_ref_sq += dot * dot;
            q8_diff_sq += err * err;
        }
        let q8_rel_l2 = (q8_diff_sq / q8_ref_sq.max(1e-30)).sqrt();

        // Save raw bytes + GPU dequantized f32 for llama.cpp libggml-base.so comparison
        let tag = format!("{:?}", qt);
        File::create(dump_dir.join(format!("{tag}.raw")))?.write_all(slice)?;
        let mut f_deq = File::create(dump_dir.join(format!("{tag}.gpu.f32")))?;
        for &v in &h_deq {
            f_deq.write_all(&v.to_le_bytes())?;
        }
        manifest.push_str(&format!("{tag} {} {} {} {tname}\n", qt.to_u32(), n_rows * k, k));
        println!(
            "  {tag:8} (type={:2}) | tensor={:<26} | f32={:.2e} | q8_1={:.2e} | wmma16={:.2e} | deq16={:.2e}",
            qt.to_u32(),
            tname,
            rel_l2,
            q8_rel_l2,
            w16_rel_l2,
            deq16_rel_l2,
        );
        assert!(rel_l2 < 2e-6, "matmul_quant_f32 failed for {tag}: rel_l2={rel_l2}");
        assert!(w16_rel_l2 < 5e-4, "matmul_quant_wmma16_f16 failed for {tag}: rel_l2={w16_rel_l2}");
        assert!(deq16_rel_l2 < 5e-4, "dequantize_tile16_row_f16 failed for {tag}: rel_l2={deq16_rel_l2}");
    }
    File::create(dump_dir.join("manifest.txt"))?.write_all(manifest.as_bytes())?;
    println!("[test_quant13] All 13 quant types passed GPU matmul self-check and dumped to {}", dump_dir.display());

    // Benchmark full-tensor GEMV bandwidth (F32 vs Q8_1) for each of the 13 types!
    println!("\n[bench] Full-tensor M=1 GEMV bandwidth (F32 vs Q8_1) on this GPU:");
    // Pick the LARGEST tensor of each type in the GGUF so we measure real heavy layers
    let mut largest_tensors: HashMap<GgmlType, (usize, String)> = HashMap::new();
    for info in gguf.tensors.values() {
        if want_types.contains(&info.dtype) {
            let bytes = gguf.tensor_bytes(info).len();
            let entry = largest_tensors.entry(info.dtype).or_insert((0, String::new()));
            if bytes > entry.0 {
                *entry = (bytes, info.name.clone());
            }
        }
    }
    for &qt in &want_types {
        let (bytes, tname) = &largest_tensors[&qt];
        let info = gguf.tensor_info(tname)?;
        let k = info.dims[0] as usize;
        let n = info.dims[1] as usize;
        let d_w = DeviceBuf::from_slice(gguf.tensor_bytes(info), Some(&stream))?;
        let d_x = DeviceBuf::from_slice(&vec![0.01f32; k], Some(&stream))?;
        let mut d_q8 = DeviceBuf::<u8>::alloc((k / 32) * 40)?;
        let mut d_y = DeviceBuf::<f32>::alloc(n)?;
        gpu::quantize_q8_1_f32(&d_x, &mut d_q8, k, Some(&stream))?;
        // Warmup
        gpu::matmul_quant_f32(&d_x, &d_w, &mut d_y, qt.to_u32(), 1, n, k, Some(&stream))?;
        gpu::matmul_quant_q8_1_f32(&d_q8, &d_w, &mut d_y, qt.to_u32(), n, k, Some(&stream))?;
        stream.sync()?;

        let iters = 10;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            gpu::matmul_quant_f32(&d_x, &d_w, &mut d_y, qt.to_u32(), 1, n, k, Some(&stream))?;
        }
        stream.sync()?;
        let _f32_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            gpu::matmul_quant_q8_1_f32(&d_q8, &d_w, &mut d_y, qt.to_u32(), n, k, Some(&stream))?;
        }
        stream.sync()?;
        let q8_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let mut d_t16 = DeviceBuf::<u8>::alloc(d_w.len())?;
        gpu::repack_tile16(&d_w, &mut d_t16, qt.to_u32(), n, k, Some(&stream))?;
        let d_x16 = DeviceBuf::from_slice(&vec![0x2E66u16; 16 * k], Some(&stream))?;
        let mut d_y16 = DeviceBuf::<f32>::alloc(16 * n)?;
        let mut d_sk = DeviceBuf::<f32>::alloc(8 * 16 * n.min(8192))?;
        gpu::matmul_quant_wmma16_f16(&d_x16, &d_t16, &mut d_y16, Some(&mut d_sk), qt.to_u32(), 16, n, k, Some(&stream))?;
        stream.sync()?;
        let t2 = std::time::Instant::now();
        for _ in 0..iters {
            gpu::matmul_quant_wmma16_f16(&d_x16, &d_t16, &mut d_y16, Some(&mut d_sk), qt.to_u32(), 16, n, k, Some(&stream))?;
        }
        stream.sync()?;
        let w16_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let gb = *bytes as f64 / 1e9;
        println!(
            "  {:8} | {:<26} | {:6}x{:5} ({:5.1} MB) | Q8_1(M1): {:5.3}ms ({:5.1} GB/s) | WMMA16(M16): {:5.3}ms ({:5.1} GB/s)",
            format!("{:?}", qt),
            tname,
            n,
            k,
            *bytes as f64 / 1e6,
            q8_ms,
            gb / (q8_ms / 1000.0),
            w16_ms,
            gb / (w16_ms / 1000.0),
        );
    }
    Ok(())
}
