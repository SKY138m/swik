//! GPU component check for NemoChonk.
//!
//! Usage:
//!   nano_gpu_check <Nano.gguf> <cpu-logits.swiklog> <pos>:<capture-dir> ...
//!
//! Each capture directory was produced by `nano_cpu --capture-parts` at the
//! given token position.  One capture is enough for single-token checks; four
//! captures are used for the 1-token vs 4-token bitwise check.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use swik::glimmer_gpu::GpuQuantMatrix;
use swik::gpu::{self, DeviceBuf, GpuEvent, GpuStream};
use swik::nano::cpu::NanoCpuModel;
use swik::nano_gpu::{NanoGpuModel, nano_embedding_row};

const TOL_STREAM: f64 = 1e-4;
const TOL_DENSE: f64 = 5e-3;
const TOL_SHARED: f64 = 5e-2;
const TOL_LOGIT: f64 = 5e-2;

struct Capture {
    pos: usize,
    files: HashMap<String, PathBuf>,
}

impl Capture {
    fn open(pos: usize, dir: &Path) -> Result<Self, String> {
        let manifest = fs::read_to_string(dir.join("manifest.tsv"))
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut files = HashMap::new();
        for line in manifest.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.len() != 4 {
                return Err(format!("{}: bad manifest row: {line}", dir.display()));
            }
            files.insert(fields[0].to_string(), dir.join(fields[3]));
        }
        Ok(Self { pos, files })
    }

    fn bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let path = self
            .files
            .get(name)
            .ok_or_else(|| format!("capture at position {} lacks {name}", self.pos))?;
        fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let bytes = self.bytes(name)?;
        if bytes.len() % 4 != 0 {
            return Err(format!("capture {name}: byte size is not a multiple of four"));
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }
}

struct SwikLog {
    token_ids: Vec<i32>,
    n_vocab: usize,
    logits: Vec<f32>,
}

impl SwikLog {
    fn open(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() < 20 || &bytes[..8] != b"SWIKLOG1" {
            return Err(format!("{}: bad SWIKLOG1 header", path.display()));
        }
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let version = u32_at(8);
        if version != 1 {
            return Err(format!("{}: unsupported SWIKLOG1 version {version}", path.display()));
        }
        let n_tokens = u32_at(12) as usize;
        let n_vocab = u32_at(16) as usize;
        let ids_off = 20;
        let logits_off = ids_off + 4 * n_tokens;
        let expected = logits_off + 4 * n_tokens * n_vocab;
        if bytes.len() != expected {
            return Err(format!(
                "{}: size {} != expected {expected}",
                path.display(),
                bytes.len()
            ));
        }
        let token_ids: Vec<i32> = (0..n_tokens)
            .map(|i| {
                let o = ids_off + 4 * i;
                i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
            })
            .collect();
        let logits: Vec<f32> = bytes[logits_off..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok(Self {
            token_ids,
            n_vocab,
            logits,
        })
    }

    fn row(&self, pos: usize) -> &[f32] {
        &self.logits[pos * self.n_vocab..(pos + 1) * self.n_vocab]
    }
}

struct Stat {
    label: &'static str,
    tol: f64,
    max_rel: f64,
    max_abs: f64,
    count: usize,
    fail: usize,
    worst: String,
}

impl Stat {
    fn new(label: &'static str, tol: f64) -> Self {
        Self {
            label,
            tol,
            max_rel: 0.0,
            max_abs: 0.0,
            count: 0,
            fail: 0,
            worst: String::new(),
        }
    }

    fn add(&mut self, where_: String, gpu: &[f32], cpu: &[f32]) -> Result<(), String> {
        if gpu.len() != cpu.len() {
            return Err(format!(
                "{} {where_}: length {} != {}",
                self.label,
                gpu.len(),
                cpu.len()
            ));
        }
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let mut max_abs = 0.0f64;
        for (&g, &c) in gpu.iter().zip(cpu.iter()) {
            if !g.is_finite() || !c.is_finite() {
                return Err(format!("{} {where_}: non-finite value", self.label));
            }
            let d = (g as f64 - c as f64).abs();
            max_abs = max_abs.max(d);
            num += d * d;
            den += (c as f64) * (c as f64);
        }
        let rel = if den > 0.0 { (num / den).sqrt() } else { 0.0 };
        self.count += 1;
        if rel > self.tol {
            self.fail += 1;
        }
        if rel > self.max_rel {
            self.max_rel = rel;
            self.max_abs = max_abs;
            self.worst = where_;
        } else if rel == self.max_rel && max_abs > self.max_abs {
            self.max_abs = max_abs;
            self.worst = where_;
        }
        Ok(())
    }

    fn print(&self) {
        println!(
            "  {:<14} | n={:<4} | max_rel_l2={:.3e} | max_abs={:.3e} | tol={:.1e} | {} | worst: {}",
            self.label,
            self.count,
            self.max_rel,
            self.max_abs,
            self.tol,
            if self.fail == 0 { "ok" } else { "FAIL" },
            self.worst
        );
    }
}

struct Exact {
    label: &'static str,
    count: usize,
    fail: usize,
    worst: String,
}

impl Exact {
    fn new(label: &'static str) -> Self {
        Self {
            label,
            count: 0,
            fail: 0,
            worst: String::new(),
        }
    }

    fn add(&mut self, where_: String, a: &[f32], b: &[f32]) -> Result<(), String> {
        if a.len() != b.len() {
            return Err(format!(
                "{} {where_}: length {} != {}",
                self.label,
                a.len(),
                b.len()
            ));
        }
        self.count += 1;
        if a.iter().zip(b.iter()).any(|(&x, &y)| x.to_bits() != y.to_bits()) {
            self.fail += 1;
            if self.worst.is_empty() {
                self.worst = where_;
            }
        }
        Ok(())
    }

    fn print(&self) {
        println!(
            "  {:<25} | n={:<4} | {} | first mismatch: {}",
            self.label,
            self.count,
            if self.fail == 0 { "ok" } else { "FAIL" },
            if self.worst.is_empty() { "-" } else { &self.worst }
        );
    }
}

enum StreamSource {
    Embedding,
    LOut(usize),
    AfterAttn(usize),
}

fn push_transposed(out: &mut Vec<f32>, flat: &[f32], n_stream: usize, dim: usize) {
    for stream in 0..n_stream {
        for i in 0..dim {
            out.push(flat[i * n_stream + stream]);
        }
    }
}

fn stack_streams(
    caps: &[Capture],
    n_stream: usize,
    dim: usize,
    source: &StreamSource,
) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(caps.len() * n_stream * dim);
    for cap in caps {
        match source {
            StreamSource::Embedding => {
                let emb = cap.f32("embedding")?;
                if emb.len() != dim {
                    return Err(format!(
                        "embedding at position {} has {} values, expected {dim}",
                        cap.pos,
                        emb.len()
                    ));
                }
                for _ in 0..n_stream {
                    out.extend_from_slice(&emb);
                }
            }
            StreamSource::LOut(il) => {
                let flat = cap.f32(&format!("l_out-{il}"))?;
                if flat.len() != n_stream * dim {
                    return Err(format!("l_out-{il} at position {} has wrong length", cap.pos));
                }
                push_transposed(&mut out, &flat, n_stream, dim);
            }
            StreamSource::AfterAttn(il) => {
                let flat = cap.f32(&format!("streams_after_attn-{il}"))?;
                if flat.len() != n_stream * dim {
                    return Err(format!(
                        "streams_after_attn-{il} at position {} has wrong length",
                        cap.pos
                    ));
                }
                push_transposed(&mut out, &flat, n_stream, dim);
            }
        }
    }
    Ok(out)
}

fn stack_layer(caps: &[Capture], prefix: &str, il: usize) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for cap in caps {
        let values = cap.f32(&format!("{prefix}-{il}"))?;
        out.extend_from_slice(&values);
    }
    Ok(out)
}

fn stack_plain(caps: &[Capture], name: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for cap in caps {
        out.extend_from_slice(&cap.f32(name)?);
    }
    Ok(out)
}

fn transpose_one(flat: &[f32], n_stream: usize, dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(flat.len());
    push_transposed(&mut out, flat, n_stream, dim);
    out
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

fn time_op<F>(stream: &GpuStream, reps: usize, mut f: F) -> Result<f64, String>
where
    F: FnMut() -> Result<(), String>,
{
    for _ in 0..2 {
        f()?;
    }
    stream.sync()?;
    let e0 = GpuEvent::new()?;
    let e1 = GpuEvent::new()?;
    e0.record(Some(stream))?;
    for _ in 0..reps {
        f()?;
    }
    e1.record(Some(stream))?;
    stream.sync()?;
    Ok(GpuEvent::elapsed_ms(&e0, &e1)? as f64 / reps as f64)
}

fn time_read_gpu(
    streams: &DeviceBuf<f32>,
    read_w: &DeviceBuf<f32>,
    norm: &DeviceBuf<f32>,
    m: usize,
    n_stream: usize,
    dim: usize,
    eps: f32,
    reps: usize,
    stream: &GpuStream,
) -> Result<(f64, f64, f64, f64), String> {
    let mut out = DeviceBuf::<f32>::alloc(m * dim)?;
    let read_ms = time_op(stream, reps, || {
        gpu::nano_read_streams_f32(streams, read_w, &mut out, m, n_stream, dim, Some(stream))
    })?;
    let norm_ms = time_op(stream, reps, || {
        gpu::rms_norm_f32_inplace(&mut out, norm, m, dim, eps, Some(stream))
    })?;
    let separate_ms = time_op(stream, reps, || {
        gpu::nano_read_streams_f32(streams, read_w, &mut out, m, n_stream, dim, Some(stream))?;
        gpu::rms_norm_f32_inplace(&mut out, norm, m, dim, eps, Some(stream))
    })?;
    let fused_ms = time_op(stream, reps, || {
        gpu::nano_read_streams_rmsnorm_f32(
            streams,
            read_w,
            norm,
            &mut out,
            m,
            n_stream,
            dim,
            eps,
            Some(stream),
        )
    })?;
    Ok((read_ms, norm_ms, separate_ms, fused_ms))
}

fn time_write_gpu(
    streams: &DeviceBuf<f32>,
    mix: &DeviceBuf<f32>,
    write_w: &DeviceBuf<f32>,
    update: &DeviceBuf<f32>,
    m: usize,
    n_stream: usize,
    dim: usize,
    reps: usize,
    stream: &GpuStream,
) -> Result<f64, String> {
    let mut out = DeviceBuf::<f32>::alloc(m * n_stream * dim)?;
    time_op(stream, reps, || {
        gpu::nano_write_streams_f32(
            streams,
            mix,
            write_w,
            update,
            &mut out,
            m,
            n_stream,
            dim,
            Some(stream),
        )
    })
}

fn time_act_gpu(
    x: &DeviceBuf<f32>,
    n_elems: usize,
    reps: usize,
    stream: &GpuStream,
) -> Result<(f64, f64, f64), String> {
    let mut act = DeviceBuf::<f32>::alloc(n_elems)?;
    let mut q8 = DeviceBuf::<u8>::alloc((n_elems / 32) * 40)?;
    let relu_ms = time_op(stream, reps, || {
        gpu::nano_relu_sqr_f32(x, &mut act, n_elems, Some(stream))
    })?;
    let separate_ms = time_op(stream, reps, || {
        gpu::nano_relu_sqr_f32(x, &mut act, n_elems, Some(stream))?;
        gpu::quantize_q8_1_f32(&act, &mut q8, n_elems, Some(stream))
    })?;
    let fused_ms = time_op(stream, reps, || {
        gpu::nano_relu_sqr_q8_1_f32(x, &mut q8, n_elems, Some(stream))
    })?;
    Ok((relu_ms, separate_ms, fused_ms))
}

fn time_matmul_gpu(
    x_q8: &DeviceBuf<u8>,
    w: &GpuQuantMatrix,
    m: usize,
    n: usize,
    k: usize,
    reps: usize,
    stream: &GpuStream,
) -> Result<f64, String> {
    let mut y = DeviceBuf::<f32>::alloc(m * n)?;
    time_op(stream, reps, || {
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            x_q8,
            &w.data,
            &mut y,
            w.exec_type,
            m,
            n,
            k,
            Some(stream),
        )
    })
}

fn time_ffn_gpu(
    x: &DeviceBuf<f32>,
    up: &GpuQuantMatrix,
    down: &GpuQuantMatrix,
    m: usize,
    n_ff: usize,
    k: usize,
    reps: usize,
    stream: &GpuStream,
) -> Result<(f64, f64), String> {
    let mut q8_in = DeviceBuf::<u8>::alloc(m * (k / 32) * 40)?;
    let mut up_out = DeviceBuf::<f32>::alloc(m * n_ff)?;
    let mut act = DeviceBuf::<f32>::alloc(m * n_ff)?;
    let mut q8_act = DeviceBuf::<u8>::alloc(m * (n_ff / 32) * 40)?;
    let mut out = DeviceBuf::<f32>::alloc(m * k)?;
    let separate_ms = time_op(stream, reps, || {
        gpu::quantize_q8_1_f32(x, &mut q8_in, m * k, Some(stream))?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &q8_in,
            &up.data,
            &mut up_out,
            up.exec_type,
            m,
            n_ff,
            k,
            Some(stream),
        )?;
        gpu::nano_relu_sqr_f32(&up_out, &mut act, m * n_ff, Some(stream))?;
        gpu::quantize_q8_1_f32(&act, &mut q8_act, m * n_ff, Some(stream))?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &q8_act,
            &down.data,
            &mut out,
            down.exec_type,
            m,
            k,
            n_ff,
            Some(stream),
        )
    })?;
    let fused_ms = time_op(stream, reps, || {
        gpu::quantize_q8_1_f32(x, &mut q8_in, m * k, Some(stream))?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &q8_in,
            &up.data,
            &mut up_out,
            up.exec_type,
            m,
            n_ff,
            k,
            Some(stream),
        )?;
        gpu::nano_relu_sqr_q8_1_f32(&up_out, &mut q8_act, m * n_ff, Some(stream))?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &q8_act,
            &down.data,
            &mut out,
            down.exec_type,
            m,
            k,
            n_ff,
            Some(stream),
        )
    })?;
    Ok((separate_ms, fused_ms))
}

fn time_output_gpu(
    norm: &DeviceBuf<f32>,
    output: &GpuQuantMatrix,
    m: usize,
    n_vocab: usize,
    k: usize,
    reps: usize,
    stream: &GpuStream,
) -> Result<f64, String> {
    let mut q8 = DeviceBuf::<u8>::alloc(m * (k / 32) * 40)?;
    let mut logits = DeviceBuf::<f32>::alloc(m * n_vocab)?;
    time_op(stream, reps, || {
        gpu::quantize_q8_1_f32(norm, &mut q8, m * k, Some(stream))?;
        gpu::matmul_quant_q8_1_batch_consistent_f32(
            &q8,
            &output.data,
            &mut logits,
            output.exec_type,
            m,
            n_vocab,
            k,
            Some(stream),
        )
    })
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model_path = PathBuf::from(args.next().ok_or("missing model path")?);
    let logits_path = PathBuf::from(args.next().ok_or("missing CPU logits path")?);
    let mut caps = Vec::new();
    for arg in args {
        let (pos, dir) = arg
            .split_once(':')
            .ok_or_else(|| format!("capture argument must be <pos>:<dir>, got {arg}"))?;
        let pos: usize = pos.parse().map_err(|_| format!("bad position in {arg}"))?;
        let dir = PathBuf::from(dir);
        caps.push(Capture::open(pos, &dir)?);
    }
    if caps.is_empty() {
        return Err("need at least one <pos>:<capture-dir>".into());
    }
    caps.sort_by_key(|c| c.pos);

    let dev = swik::gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    let cpu = NanoCpuModel::open(&model_path)?;
    let n_layer = cpu.cfg.n_layer;
    let n_embd = cpu.cfg.n_embd;
    let n_stream = cpu.cfg.hyper_connections;
    let log = SwikLog::open(&logits_path)?;
    println!(
        "[nano_gpu_check] {} ({}) | layers={} embd={} stream={} | captures={}",
        dev.name,
        dev.arch,
        n_layer,
        n_embd,
        n_stream,
        caps.len()
    );

    let model = NanoGpuModel::from_cpu(&cpu, &stream)?;
    println!("[nano_gpu_check] model uploaded");

    let mut embedding = Exact::new("embedding row exact");
    for cap in &caps {
        let token = *log
            .token_ids
            .get(cap.pos)
            .ok_or_else(|| format!("logits has no token at position {}", cap.pos))?;
        let got = nano_embedding_row(&cpu.gguf, n_embd, token as u32)?;
        let want = cap.f32("embedding")?;
        embedding.add(format!("pos {} token {token}", cap.pos), &got, &want)?;
    }

    let mut s_read_seq = Stat::new("read_seq", TOL_STREAM);
    let mut s_read_fused = Stat::new("read_fused", TOL_STREAM);
    let mut s_write_attn = Stat::new("write_attn", TOL_STREAM);
    let mut s_write_ffn = Stat::new("write_ffn", TOL_STREAM);
    let mut s_shortcut = Stat::new("shortcut", TOL_STREAM);
    let mut s_head = Stat::new("head_read", TOL_STREAM);
    let mut s_dense = Stat::new("dense_ffn", TOL_DENSE);
    let mut s_shared = Stat::new("shared_expert", TOL_SHARED);
    let mut s_logits = Stat::new("output_logits", TOL_LOGIT);

    let mut e_read_fuse = Exact::new("read seq==fused");
    let mut e_dense_fuse = Exact::new("dense FFN seq==fused");
    let mut e_shared_fuse = Exact::new("shared FFN seq==fused");
    let mut e_batch = Exact::new("batch1==batch4");
    let mut e_logits_batch = Exact::new("logits batch1==batch4");

    let m = caps.len();
    let compare_variants = |label: &str,
                                single_seq: &[Vec<f32>],
                                single_fused: &[Vec<f32>],
                                batch_seq: &[f32],
                                batch_fused: &[f32],
                                cpu: &[Vec<f32>],
                                stat_seq: &mut Stat,
                                stat_fused: &mut Stat,
                                fuse_exact: &mut Exact,
                                batch_exact: &mut Exact|
     -> Result<(), String> {
        for (r, _) in caps.iter().enumerate() {
            let seq = &single_seq[r];
            let fused = &single_fused[r];
            fuse_exact.add(format!("{label} fused pos {}", caps[r].pos), fused, seq)?;
            if let Some(c) = cpu.get(r) {
                stat_seq.add(format!("{label} seq pos {}", caps[r].pos), seq, c)?;
                stat_fused.add(format!("{label} fused pos {}", caps[r].pos), fused, c)?;
            }
        }
        for r in 0..m {
            let cols = single_seq[r].len();
            batch_exact.add(
                format!("{label} seq pos {}", caps[r].pos),
                &batch_seq[r * cols..(r + 1) * cols],
                &single_seq[r],
            )?;
            batch_exact.add(
                format!("{label} fused pos {}", caps[r].pos),
                &batch_fused[r * cols..(r + 1) * cols],
                &single_fused[r],
            )?;
        }
        Ok(())
    };

    for il in 0..n_layer {
        let input_source = if il == 0 {
            StreamSource::Embedding
        } else {
            StreamSource::LOut(il - 1)
        };
        let single_inputs: Vec<Vec<f32>> = caps
            .iter()
            .map(|c| stack_streams(std::slice::from_ref(c), n_stream, n_embd, &input_source))
            .collect::<Result<Vec<_>, _>>()?;
        let batch_input = stack_streams(&caps, n_stream, n_embd, &input_source)?;
        let input_d = DeviceBuf::from_slice(&batch_input, Some(&stream))?;
        let mut single_seq = Vec::new();
        let mut single_fused = Vec::new();
        let mut single_d = Vec::new();
        for values in &single_inputs {
            let d = DeviceBuf::from_slice(values, Some(&stream))?;
            let seq = model
                .read_attn(il, &d, 1, false, &stream)?
                .to_vec(Some(&stream))?;
            let fused = model
                .read_attn(il, &d, 1, true, &stream)?
                .to_vec(Some(&stream))?;
            single_seq.push(seq);
            single_fused.push(fused);
            single_d.push(d);
        }
        let batch_seq = model
            .read_attn(il, &input_d, m, false, &stream)?
            .to_vec(Some(&stream))?;
        let batch_fused = model
            .read_attn(il, &input_d, m, true, &stream)?
            .to_vec(Some(&stream))?;
        let cpu_read: Vec<Vec<f32>> = caps
            .iter()
            .map(|c| c.f32(&format!("attn_norm_out-{il}")))
            .collect::<Result<Vec<_>, _>>()?;
        compare_variants(
            "read_attn",
            &single_seq,
            &single_fused,
            &batch_seq,
            &batch_fused,
            &cpu_read,
            &mut s_read_seq,
            &mut s_read_fused,
            &mut e_read_fuse,
            &mut e_batch,
        )?;

        // write the attention update
        let update_batch = stack_layer(&caps, "attn_update", il)?;
        let update_d = DeviceBuf::from_slice(&update_batch, Some(&stream))?;
        let batch_write = model
            .write_attn(il, &input_d, &update_d, m, &stream)?
            .to_vec(Some(&stream))?;
        let mut single_write = Vec::new();
        for (r, cap) in caps.iter().enumerate() {
            let u = cap.f32(&format!("attn_update-{il}"))?;
            let ud = DeviceBuf::from_slice(&u, Some(&stream))?;
            let w = model
                .write_attn(il, &single_d[r], &ud, 1, &stream)?
                .to_vec(Some(&stream))?;
            single_write.push(w);
        }
        for (r, cap) in caps.iter().enumerate() {
            let cpu_flat = cap.f32(&format!("streams_after_attn-{il}"))?;
            let cpu_internal = transpose_one(&cpu_flat, n_stream, n_embd);
            s_write_attn.add(
                format!("layer {il} pos {}", cap.pos),
                &single_write[r],
                &cpu_internal,
            )?;
        }
        for r in 0..m {
            let cols = n_stream * n_embd;
            e_batch.add(
                format!("write_attn layer {il} pos {}", caps[r].pos),
                &batch_write[r * cols..(r + 1) * cols],
                &single_write[r],
            )?;
        }

        if cpu.cfg.is_moe(il) {
            let mut single_shortcut = Vec::new();
            for (r, _) in caps.iter().enumerate() {
                let v = model
                    .read_moe_shortcut(il, &single_d[r], 1, false, &stream)?
                    .to_vec(Some(&stream))?;
                single_shortcut.push(v);
            }
            let batch_shortcut = model
                .read_moe_shortcut(il, &input_d, m, false, &stream)?
                .to_vec(Some(&stream))?;
            for (r, cap) in caps.iter().enumerate() {
                let cpu_v = cap.f32(&format!("moe_shortcut-{il}"))?;
                s_shortcut.add(
                    format!("layer {il} pos {}", cap.pos),
                    &single_shortcut[r],
                    &cpu_v,
                )?;
            }
            for r in 0..m {
                e_batch.add(
                    format!("shortcut layer {il} pos {}", caps[r].pos),
                    &batch_shortcut[r * n_embd..(r + 1) * n_embd],
                    &single_shortcut[r],
                )?;
            }
        }

        if cpu.cfg.has_ffn(il) {
            let after_source = StreamSource::AfterAttn(il);
            let single_after: Vec<Vec<f32>> = caps
                .iter()
                .map(|c| stack_streams(std::slice::from_ref(c), n_stream, n_embd, &after_source))
                .collect::<Result<Vec<_>, _>>()?;
            let batch_after = stack_streams(&caps, n_stream, n_embd, &after_source)?;
            let after_d = DeviceBuf::from_slice(&batch_after, Some(&stream))?;
            let mut single_after_d = Vec::new();
            let mut single_ffn_seq = Vec::new();
            let mut single_ffn_fused = Vec::new();
            for values in &single_after {
                let d = DeviceBuf::from_slice(values, Some(&stream))?;
                let seq = model
                    .read_ffn(il, &d, 1, false, &stream)?
                    .to_vec(Some(&stream))?;
                let fused = model
                    .read_ffn(il, &d, 1, true, &stream)?
                    .to_vec(Some(&stream))?;
                single_ffn_seq.push(seq);
                single_ffn_fused.push(fused);
                single_after_d.push(d);
            }
            let batch_ffn_seq = model
                .read_ffn(il, &after_d, m, false, &stream)?
                .to_vec(Some(&stream))?;
            let batch_ffn_fused = model
                .read_ffn(il, &after_d, m, true, &stream)?
                .to_vec(Some(&stream))?;
            let cpu_ffn: Vec<Vec<f32>> = caps
                .iter()
                .map(|c| c.f32(&format!("ffn_norm_out-{il}")))
                .collect::<Result<Vec<_>, _>>()?;
            compare_variants(
                "read_ffn",
                &single_ffn_seq,
                &single_ffn_fused,
                &batch_ffn_seq,
                &batch_ffn_fused,
                &cpu_ffn,
                &mut s_read_seq,
                &mut s_read_fused,
                &mut e_read_fuse,
                &mut e_batch,
            )?;

            let ffn_update_batch = stack_layer(&caps, "ffn_update", il)?;
            let ffn_update_d = DeviceBuf::from_slice(&ffn_update_batch, Some(&stream))?;
            let batch_ffn_write = model
                .write_ffn(il, &after_d, &ffn_update_d, m, &stream)?
                .to_vec(Some(&stream))?;
            let mut single_ffn_write = Vec::new();
            for (r, cap) in caps.iter().enumerate() {
                let u = cap.f32(&format!("ffn_update-{il}"))?;
                let ud = DeviceBuf::from_slice(&u, Some(&stream))?;
                let w = model
                    .write_ffn(il, &single_after_d[r], &ud, 1, &stream)?
                    .to_vec(Some(&stream))?;
                single_ffn_write.push(w);
            }
            for (r, cap) in caps.iter().enumerate() {
                let cpu_flat = cap.f32(&format!("l_out-{il}"))?;
                let cpu_internal = transpose_one(&cpu_flat, n_stream, n_embd);
                s_write_ffn.add(
                    format!("layer {il} pos {}", cap.pos),
                    &single_ffn_write[r],
                    &cpu_internal,
                )?;
            }
            for r in 0..m {
                let cols = n_stream * n_embd;
                e_batch.add(
                    format!("write_ffn layer {il} pos {}", caps[r].pos),
                    &batch_ffn_write[r * cols..(r + 1) * cols],
                    &single_ffn_write[r],
                )?;
            }

            if cpu.cfg.is_dense_ffn(il) {
                let single_x: Vec<Vec<f32>> = caps
                    .iter()
                    .map(|c| c.f32(&format!("ffn_norm_out-{il}")))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut single_dense_seq = Vec::new();
                let mut single_dense_fused = Vec::new();
                for values in &single_x {
                    let d = DeviceBuf::from_slice(values, Some(&stream))?;
                    single_dense_seq.push(
                        model
                            .dense_ffn(il, &d, 1, false, &stream)?
                            .to_vec(Some(&stream))?,
                    );
                    single_dense_fused.push(
                        model
                            .dense_ffn(il, &d, 1, true, &stream)?
                            .to_vec(Some(&stream))?,
                    );
                }
                let batch_x = stack_layer(&caps, "ffn_norm_out", il)?;
                let batch_x_d = DeviceBuf::from_slice(&batch_x, Some(&stream))?;
                let batch_dense_seq = model
                    .dense_ffn(il, &batch_x_d, m, false, &stream)?
                    .to_vec(Some(&stream))?;
                let batch_dense_fused = model
                    .dense_ffn(il, &batch_x_d, m, true, &stream)?
                    .to_vec(Some(&stream))?;
                for (r, cap) in caps.iter().enumerate() {
                    let cpu_v = cap.f32(&format!("dense_down-{il}"))?;
                    e_dense_fuse.add(
                        format!("layer {il} pos {}", cap.pos),
                        &single_dense_fused[r],
                        &single_dense_seq[r],
                    )?;
                    s_dense.add(
                        format!("layer {il} pos {}", cap.pos),
                        &single_dense_fused[r],
                        &cpu_v,
                    )?;
                }
                for r in 0..m {
                    e_batch.add(
                        format!("dense layer {il} pos {}", caps[r].pos),
                        &batch_dense_fused[r * n_embd..(r + 1) * n_embd],
                        &single_dense_fused[r],
                    )?;
                    e_batch.add(
                        format!("dense seq layer {il} pos {}", caps[r].pos),
                        &batch_dense_seq[r * n_embd..(r + 1) * n_embd],
                        &single_dense_seq[r],
                    )?;
                }
            }

            if cpu.cfg.is_moe(il) {
                let single_x: Vec<Vec<f32>> = caps
                    .iter()
                    .map(|c| c.f32(&format!("ffn_norm_out-{il}")))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut single_shared_seq = Vec::new();
                let mut single_shared_fused = Vec::new();
                for values in &single_x {
                    let d = DeviceBuf::from_slice(values, Some(&stream))?;
                    single_shared_seq.push(
                        model
                            .shared_expert(il, &d, 1, false, &stream)?
                            .to_vec(Some(&stream))?,
                    );
                    single_shared_fused.push(
                        model
                            .shared_expert(il, &d, 1, true, &stream)?
                            .to_vec(Some(&stream))?,
                    );
                }
                let batch_x = stack_layer(&caps, "ffn_norm_out", il)?;
                let batch_x_d = DeviceBuf::from_slice(&batch_x, Some(&stream))?;
                let batch_shared_seq = model
                    .shared_expert(il, &batch_x_d, m, false, &stream)?
                    .to_vec(Some(&stream))?;
                let batch_shared_fused = model
                    .shared_expert(il, &batch_x_d, m, true, &stream)?
                    .to_vec(Some(&stream))?;
                for (r, cap) in caps.iter().enumerate() {
                    let cpu_v = cap.f32(&format!("shared_down-{il}"))?;
                    e_shared_fuse.add(
                        format!("layer {il} pos {}", cap.pos),
                        &single_shared_fused[r],
                        &single_shared_seq[r],
                    )?;
                    s_shared.add(
                        format!("layer {il} pos {}", cap.pos),
                        &single_shared_fused[r],
                        &cpu_v,
                    )?;
                }
                for r in 0..m {
                    e_batch.add(
                        format!("shared layer {il} pos {}", caps[r].pos),
                        &batch_shared_fused[r * n_embd..(r + 1) * n_embd],
                        &single_shared_fused[r],
                    )?;
                    e_batch.add(
                        format!("shared seq layer {il} pos {}", caps[r].pos),
                        &batch_shared_seq[r * n_embd..(r + 1) * n_embd],
                        &single_shared_seq[r],
                    )?;
                }
            }
        }
    }

    // Final head read from the last layer's streams.
    let head_source = StreamSource::LOut(n_layer - 1);
    let single_head_input: Vec<Vec<f32>> = caps
        .iter()
        .map(|c| stack_streams(std::slice::from_ref(c), n_stream, n_embd, &head_source))
        .collect::<Result<Vec<_>, _>>()?;
    let batch_head_input = stack_streams(&caps, n_stream, n_embd, &head_source)?;
    let batch_head_d = DeviceBuf::from_slice(&batch_head_input, Some(&stream))?;
    let mut single_head_seq = Vec::new();
    let mut single_head_fused = Vec::new();
    let mut single_head_d = Vec::new();
    for values in &single_head_input {
        let d = DeviceBuf::from_slice(values, Some(&stream))?;
        single_head_seq.push(
            model
                .read_head(&d, 1, false, &stream)?
                .to_vec(Some(&stream))?,
        );
        single_head_fused.push(
            model
                .read_head(&d, 1, true, &stream)?
                .to_vec(Some(&stream))?,
        );
        single_head_d.push(d);
    }
    let batch_head_seq = model
        .read_head(&batch_head_d, m, false, &stream)?
        .to_vec(Some(&stream))?;
    let batch_head_fused = model
        .read_head(&batch_head_d, m, true, &stream)?
        .to_vec(Some(&stream))?;
    let cpu_head: Vec<Vec<f32>> = caps
        .iter()
        .map(|c| c.f32("result_norm"))
        .collect::<Result<Vec<_>, _>>()?;
    compare_variants(
        "head_read",
        &single_head_seq,
        &single_head_fused,
        &batch_head_seq,
        &batch_head_fused,
        &cpu_head,
        &mut s_read_seq,
        &mut s_read_fused,
        &mut e_read_fuse,
        &mut e_batch,
    )?;
    // The head check is reported under head_read as well as under the shared
    // read accumulators above.
    for (r, cap) in caps.iter().enumerate() {
        s_head.add(
            format!("head pos {}", cap.pos),
            &single_head_fused[r],
            &cpu_head[r],
        )?;
    }

    // Output layer: logits for each single position and for the 4-row batch.
    let mut single_logits = Vec::new();
    for (r, cap) in caps.iter().enumerate() {
        let norm = DeviceBuf::from_slice(&cpu_head[r], Some(&stream))?;
        let logits = model
            .output_logits(&norm, 1, &stream)?
            .to_vec(Some(&stream))?;
        let cpu_row = log.row(cap.pos);
        if logits.len() != cpu_row.len() {
            return Err(format!(
                "logits at position {} has length {}, expected {}",
                cap.pos,
                logits.len(),
                cpu_row.len()
            ));
        }
        s_logits.add(format!("pos {}", cap.pos), &logits, cpu_row)?;
        single_logits.push(logits);
    }
    let batch_norm = stack_plain(&caps, "result_norm")?;
    let batch_norm_d = DeviceBuf::from_slice(&batch_norm, Some(&stream))?;
    let batch_logits = model
        .output_logits(&batch_norm_d, m, &stream)?
        .to_vec(Some(&stream))?;
    let n_vocab = cpu.cfg.n_vocab;
    for r in 0..m {
        e_logits_batch.add(
            format!("output pos {}", caps[r].pos),
            &batch_logits[r * n_vocab..(r + 1) * n_vocab],
            &single_logits[r],
        )?;
        s_logits.add(
            format!("batch pos {}", caps[r].pos),
            &batch_logits[r * n_vocab..(r + 1) * n_vocab],
            log.row(caps[r].pos),
        )?;
    }
    let mut top1_match = 0usize;
    for (r, cap) in caps.iter().enumerate() {
        let got = argmax(&single_logits[r]);
        let cpu_t1 = argmax(log.row(cap.pos));
        if got == cpu_t1 {
            top1_match += 1;
        }
    }

    println!("\n[CPU vs GPU]");
    embedding.print();
    for s in [
        &s_read_seq,
        &s_read_fused,
        &s_write_attn,
        &s_write_ffn,
        &s_shortcut,
        &s_head,
        &s_dense,
        &s_shared,
        &s_logits,
    ] {
        s.print();
    }
    println!("\n[bitwise checks]");
    e_read_fuse.print();
    e_dense_fuse.print();
    e_shared_fuse.print();
    e_batch.print();
    e_logits_batch.print();
    println!("\n[output top-1] {top1_match}/{} single positions match CPU", caps.len());

    if caps.len() == 4 {
        let reps = 20usize;
        let cap1 = caps.last().unwrap();
        let m4 = caps.len();
        // Bring the GPU clock out of its idle state before timing the tiny
        // kernels.  The output layer is the heaviest operation here.
        let warm_norm = DeviceBuf::from_slice(&cap1.f32("result_norm")?, Some(&stream))?;
        for _ in 0..300 {
            let _ = model.output_logits(&warm_norm, 1, &stream)?;
        }
        stream.sync()?;
        let layer0 = &model.layers[0];
        let input1 = DeviceBuf::from_slice(
            &stack_streams(std::slice::from_ref(cap1), n_stream, n_embd, &StreamSource::Embedding)?,
            Some(&stream),
        )?;
        let input4 = DeviceBuf::from_slice(
            &stack_streams(&caps, n_stream, n_embd, &StreamSource::Embedding)?,
            Some(&stream),
        )?;
        let (read1, norm1, read_seq1, read_fuse1) = time_read_gpu(
            &input1,
            &layer0.hc_attn_read,
            &layer0.attn_norm,
            1,
            n_stream,
            n_embd,
            cpu.cfg.rms_eps,
            reps,
            &stream,
        )?;
        let (read4, norm4, read_seq4, read_fuse4) = time_read_gpu(
            &input4,
            &layer0.hc_attn_read,
            &layer0.attn_norm,
            m4,
            n_stream,
            n_embd,
            cpu.cfg.rms_eps,
            reps,
            &stream,
        )?;

        let upd1 = DeviceBuf::from_slice(&cap1.f32("attn_update-0")?, Some(&stream))?;
        let upd4 = DeviceBuf::from_slice(&stack_layer(&caps, "attn_update", 0)?, Some(&stream))?;
        let write1 = time_write_gpu(
            &input1,
            &layer0.hc_attn_mix,
            &layer0.hc_attn_write,
            &upd1,
            1,
            n_stream,
            n_embd,
            reps,
            &stream,
        )?;
        let write4 = time_write_gpu(
            &input4,
            &layer0.hc_attn_mix,
            &layer0.hc_attn_write,
            &upd4,
            m4,
            n_stream,
            n_embd,
            reps,
            &stream,
        )?;

        let n_ff0 = cpu.cfg.n_ff[0];
        let dense = layer0.dense.as_ref().ok_or("layer 0 has no dense FFN")?;
        let act1 = DeviceBuf::from_slice(&cap1.f32("dense_up-0")?, Some(&stream))?;
        let act4 =
            DeviceBuf::from_slice(&stack_layer(&caps, "dense_up", 0)?, Some(&stream))?;
        let (relu1, act_seq1, act_fuse1) =
            time_act_gpu(&act1, n_ff0, reps, &stream)?;
        let (relu4, act_seq4, act_fuse4) =
            time_act_gpu(&act4, n_ff0 * m4, reps, &stream)?;

        let ffn1 = DeviceBuf::from_slice(&cap1.f32("ffn_norm_out-0")?, Some(&stream))?;
        let ffn4 = DeviceBuf::from_slice(
            &stack_layer(&caps, "ffn_norm_out", 0)?,
            Some(&stream),
        )?;
        let mut q1 = DeviceBuf::<u8>::alloc((n_embd / 32) * 40)?;
        let mut q4 = DeviceBuf::<u8>::alloc(m4 * (n_embd / 32) * 40)?;
        let quant1 = time_op(&stream, reps, || {
            gpu::quantize_q8_1_f32(&ffn1, &mut q1, n_embd, Some(&stream))
        })?;
        let quant4 = time_op(&stream, reps, || {
            gpu::quantize_q8_1_f32(&ffn4, &mut q4, m4 * n_embd, Some(&stream))
        })?;
        let up1 = time_matmul_gpu(&q1, &dense.up, 1, n_ff0, n_embd, 10, &stream)?;
        let up4 = time_matmul_gpu(&q4, &dense.up, m4, n_ff0, n_embd, 10, &stream)?;
        let (dense_seq1, dense_fuse1) =
            time_ffn_gpu(&ffn1, &dense.up, &dense.down, 1, n_ff0, n_embd, 10, &stream)?;
        let (dense_seq4, dense_fuse4) =
            time_ffn_gpu(&ffn4, &dense.up, &dense.down, m4, n_ff0, n_embd, 10, &stream)?;

        let layer3 = &model.layers[3];
        let moe3 = layer3.moe.as_ref().ok_or("layer 3 has no shared expert")?;
        let n_ff3 = cpu.cfg.n_ff_exp[3];
        let shared_in1 =
            DeviceBuf::from_slice(&cap1.f32("ffn_norm_out-3")?, Some(&stream))?;
        let shared_in4 = DeviceBuf::from_slice(
            &stack_layer(&caps, "ffn_norm_out", 3)?,
            Some(&stream),
        )?;
        let (shared_seq1, shared_fuse1) = time_ffn_gpu(
            &shared_in1,
            &moe3.up_shared,
            &moe3.down_shared,
            1,
            n_ff3,
            n_embd,
            10,
            &stream,
        )?;
        let (shared_seq4, shared_fuse4) = time_ffn_gpu(
            &shared_in4,
            &moe3.up_shared,
            &moe3.down_shared,
            m4,
            n_ff3,
            n_embd,
            10,
            &stream,
        )?;

        let result_norm1 = DeviceBuf::from_slice(&cap1.f32("result_norm")?, Some(&stream))?;
        let result_norm4 =
            DeviceBuf::from_slice(&stack_plain(&caps, "result_norm")?, Some(&stream))?;
        let out1 = time_output_gpu(
            &result_norm1,
            &model.output,
            1,
            cpu.cfg.n_vocab,
            n_embd,
            3,
            &stream,
        )?;
        let out4 = time_output_gpu(
            &result_norm4,
            &model.output,
            m4,
            cpu.cfg.n_vocab,
            n_embd,
            3,
            &stream,
        )?;

        println!("\n[timing, average ms per call after 2 warmups on {}]", dev.name);
        println!("  {:<32} {:>10} {:>10}", "operation", "m=1", format!("m={m4}"));
        let row = |name: &str, a: f64, b: f64| {
            println!("  {name:<32} {a:>10.4} {b:>10.4}");
        };
        row("read_streams", read1, read4);
        row("rms_norm", norm1, norm4);
        row("read+rmsnorm separate", read_seq1, read_seq4);
        row("read+rmsnorm fused", read_fuse1, read_fuse4);
        row("write_streams", write1, write4);
        row("relu_sqr", relu1, relu4);
        row("relu_sqr+q8_1 separate", act_seq1, act_seq4);
        row("relu_sqr+q8_1 fused", act_fuse1, act_fuse4);
        row("quantize_q8_1 (k=3072)", quant1, quant4);
        row("dense up matmul (Q8_0)", up1, up4);
        row("dense FFN separate", dense_seq1, dense_seq4);
        row("dense FFN fused", dense_fuse1, dense_fuse4);
        row("shared FFN separate", shared_seq1, shared_seq4);
        row("shared FFN fused", shared_fuse1, shared_fuse4);
        row("output layer (q8+matmul)", out1, out4);
    } else {
        println!("\n[timing skipped: need exactly four captures for m=4]");
    }

    let mut failures = embedding.fail
        + s_read_seq.fail
        + s_read_fused.fail
        + s_write_attn.fail
        + s_write_ffn.fail
        + s_shortcut.fail
        + s_head.fail
        + s_dense.fail
        + s_shared.fail
        + s_logits.fail
        + e_read_fuse.fail
        + e_dense_fuse.fail
        + e_shared_fuse.fail
        + e_batch.fail
        + e_logits_batch.fail;
    if top1_match != caps.len() {
        failures += caps.len() - top1_match;
    }
    if failures != 0 {
        return Err(format!("{failures} GPU component checks failed"));
    }
    println!("\nGPU CHECK PASSED");
    Ok(())
}
