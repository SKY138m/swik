//! Per-op HIP event profiler for LFM3 1.7B prefill and decode.
//!
//! Measures exact GPU time per operator category across a full 24-layer step
//! so optimization always targets the biggest bottleneck first.

use std::path::PathBuf;

use swik::gguf::GgufFile;
use swik::gpu::{self, GpuEvent, GpuStream};
use swik::gpu_model::{GpuLayerOp, GpuLayerState, GpuLfm3Model, GpuLfm3State};
use swik::model::Lfm3Model;

#[derive(Default)]
struct ProfileBuckets {
    embed: f64,
    rms_norm: f64,
    matmul_shortconv: f64,
    shortconv_op: f64,
    matmul_attn: f64,
    rope: f64,
    kv_write: f64,
    attention: f64,
    head_gate: f64,
    matmul_ffn: f64,
    swiglu: f64,
    residual_add: f64,
    lm_head: f64,
    argmax: f64,
}

fn time_op<F: FnOnce() -> Result<(), String>>(
    stream: &GpuStream,
    e0: &GpuEvent,
    e1: &GpuEvent,
    bucket: &mut f64,
    f: F,
) -> Result<(), String> {
    e0.record(Some(stream))?;
    f()?;
    e1.record(Some(stream))?;
    stream.sync()?;
    *bucket += GpuEvent::elapsed_ms(e0, e1)? as f64;
    Ok(())
}

fn profile_step(
    model: &GpuLfm3Model,
    state: &mut GpuLfm3State,
    stream: &GpuStream,
    tokens: &[usize],
    pos_start: usize,
) -> Result<ProfileBuckets, String> {
    let m = tokens.len();
    let n_embd = model.cfg.n_embd;
    let n_head = model.cfg.n_head;
    let head_dim = model.cfg.head_dim;
    let n_ff = model.cfg.n_ff;
    let eps = model.cfg.rms_eps;
    let s = Some(stream);
    let e0 = GpuEvent::new()?;
    let e1 = GpuEvent::new()?;
    let mut b = ProfileBuckets::default();

    let linear = |x: &gpu::DeviceBuf<f32>,
                  w: &gpu::DeviceBuf<u16>,
                  y: &mut gpu::DeviceBuf<f32>,
                  n: usize,
                  k: usize| {
        if m >= 8 {
            gpu::matmul_wmma(x, w, y, m, n, k, s)
        } else {
            gpu::matmul_w16a32(x, w, y, m, n, k, s)
        }
    };

    if m == 1 {
        time_op(stream, &e0, &e1, &mut b.embed, || {
            gpu::embed_lookup_f16(&model.tok_embd, &mut state.x, tokens[0], n_embd, s)
        })?;
    } else {
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        gpu::copy_prefix_h2d(&mut state.token_ids_buf, &ids, s)?;
        time_op(stream, &e0, &e1, &mut b.embed, || {
            gpu::embed_lookup_batch_f16(&model.tok_embd, &state.token_ids_buf, &mut state.x, m, n_embd, s)
        })?;
    }

    for (il, layer) in model.layers.iter().enumerate() {
        time_op(stream, &e0, &e1, &mut b.rms_norm, || {
            gpu::rms_norm_f32(&state.x, &layer.attn_norm, &mut state.norm_buf, m, n_embd, eps, s)
        })?;

        match &layer.op {
            GpuLayerOp::ShortConv {
                in_proj,
                conv_weight,
                out_proj,
            } => {
                time_op(stream, &e0, &e1, &mut b.matmul_shortconv, || {
                    linear(&state.norm_buf, in_proj, &mut state.conv_bcx, 3 * n_embd, n_embd)
                })?;
                let conv_state = match &mut state.layer_states[il] {
                    GpuLayerState::ShortConv { buf } => buf,
                    _ => unreachable!(),
                };
                time_op(stream, &e0, &e1, &mut b.shortconv_op, || {
                    if m == 1 {
                        gpu::shortconv_step_f32(
                            &state.conv_bcx,
                            conv_weight,
                            conv_state,
                            &mut state.conv_gated,
                            n_embd,
                            model.cfg.shortconv_l_cache,
                            s,
                        )
                    } else {
                        gpu::shortconv_batch_f32(
                            &state.conv_bcx,
                            conv_weight,
                            conv_state,
                            &mut state.conv_gated,
                            m,
                            n_embd,
                            model.cfg.shortconv_l_cache,
                            s,
                        )
                    }
                })?;
                time_op(stream, &e0, &e1, &mut b.matmul_shortconv, || {
                    linear(&state.conv_gated, out_proj, &mut state.op_out, n_embd, n_embd)
                })?;
            }
            GpuLayerOp::Attention {
                n_kv_heads,
                is_swa,
                qkvg_proj,
                o_proj,
                q_norm,
                k_norm,
            } => {
                let q_dim = n_head * head_dim;
                let kv_dim = n_kv_heads * head_dim;
                let qkvg_dim = q_dim + 2 * kv_dim + n_head;
                time_op(stream, &e0, &e1, &mut b.matmul_attn, || {
                    linear(&state.norm_buf, qkvg_proj, &mut state.conv_bcx, qkvg_dim, n_embd)
                })?;
                let (freq_base, freq_factors) = if *is_swa {
                    (model.cfg.rope_freq_base_swa, None)
                } else {
                    (model.cfg.rope_freq_base, model.rope_freqs.as_ref())
                };
                let (k_cache, v_cache) = match &mut state.layer_states[il] {
                    GpuLayerState::KvCache { k, v } => (k, v),
                    _ => unreachable!(),
                };
                time_op(stream, &e0, &e1, &mut b.rope, || {
                    gpu::qkvg_post_f32(
                        &state.conv_bcx,
                        q_norm,
                        k_norm,
                        freq_factors,
                        &mut state.q,
                        k_cache,
                        v_cache,
                        &mut state.attn_gate_logits,
                        m,
                        pos_start,
                        n_head,
                        *n_kv_heads,
                        head_dim,
                        model.cfg.n_rot,
                        freq_base,
                        eps,
                        s,
                    )
                })?;
                let swa = if *is_swa { Some(model.cfg.swa_window) } else { None };
                time_op(stream, &e0, &e1, &mut b.attention, || {
                    if m == 1 {
                        gpu::attention_step_f32(&state.q, k_cache, v_cache, &mut state.attn_out, pos_start, n_head, *n_kv_heads, head_dim, swa, s)
                    } else {
                        gpu::attention_batch_f32(&state.q, k_cache, v_cache, &mut state.attn_out, pos_start, m, n_head, *n_kv_heads, head_dim, swa, s)
                    }
                })?;
                time_op(stream, &e0, &e1, &mut b.head_gate, || {
                    if m == 1 {
                        gpu::sigmoid_head_gate_f32(&mut state.attn_out, &state.attn_gate_logits, n_head, head_dim, s)
                    } else {
                        gpu::sigmoid_head_gate_batch_f32(&mut state.attn_out, &state.attn_gate_logits, m, n_head, head_dim, s)
                    }
                })?;
                time_op(stream, &e0, &e1, &mut b.matmul_attn, || {
                    linear(&state.attn_out, o_proj, &mut state.op_out, n_embd, q_dim)
                })?;
            }
        }

        if let Some(ref post_norm) = layer.attn_post_norm {
            time_op(stream, &e0, &e1, &mut b.rms_norm, || {
                gpu::rms_norm_f32_inplace(&mut state.op_out, post_norm, m, n_embd, eps, s)
            })?;
        }
        time_op(stream, &e0, &e1, &mut b.residual_add, || {
            gpu::add_inplace_n_f32(&mut state.x, &state.op_out, m * n_embd, s)
        })?;
        time_op(stream, &e0, &e1, &mut b.rms_norm, || {
            gpu::rms_norm_f32(&state.x, &layer.ffn_norm, &mut state.norm_buf, m, n_embd, eps, s)
        })?;
        time_op(stream, &e0, &e1, &mut b.matmul_ffn, || {
            linear(&state.norm_buf, &layer.ffn_gate, &mut state.ffn_gate, n_ff, n_embd)?;
            linear(&state.norm_buf, &layer.ffn_up, &mut state.ffn_up, n_ff, n_embd)
        })?;
        time_op(stream, &e0, &e1, &mut b.swiglu, || {
            gpu::swiglu_n_f32(&state.ffn_gate, &state.ffn_up, &mut state.ffn_hidden, m * n_ff, s)
        })?;
        time_op(stream, &e0, &e1, &mut b.matmul_ffn, || {
            linear(&state.ffn_hidden, &layer.ffn_down, &mut state.op_out, n_embd, n_ff)
        })?;
        if let Some(ref post_ffn) = layer.ffn_post_norm {
            time_op(stream, &e0, &e1, &mut b.rms_norm, || {
                gpu::rms_norm_f32_inplace(&mut state.op_out, post_ffn, m, n_embd, eps, s)
            })?;
        }
        time_op(stream, &e0, &e1, &mut b.residual_add, || {
            gpu::add_inplace_n_f32(&mut state.x, &state.op_out, m * n_embd, s)
        })?;
    }

    time_op(stream, &e0, &e1, &mut b.rms_norm, || {
        if m == 1 {
            gpu::rms_norm_f32(&state.x, &model.output_norm, &mut state.last_norm_buf, 1, n_embd, eps, s)
        } else {
            gpu::copy_f32(&state.x, &mut state.last_x_buf, (m - 1) * n_embd, n_embd, s)?;
            gpu::rms_norm_f32(&state.last_x_buf, &model.output_norm, &mut state.last_norm_buf, 1, n_embd, eps, s)
        }
    })?;
    let lm_head = model.lm_head.as_ref().unwrap_or(&model.tok_embd);
    time_op(stream, &e0, &e1, &mut b.lm_head, || {
        gpu::matmul_w16a32(&state.last_norm_buf, lm_head, &mut state.logits, 1, model.cfg.n_vocab, n_embd, s)
    })?;
    time_op(stream, &e0, &e1, &mut b.argmax, || {
        gpu::argmax_f32(&state.logits, &mut state.next_token_idx, s)
    })?;

    Ok(b)
}

fn print_buckets(title: &str, b: &ProfileBuckets) {
    let total = b.embed + b.rms_norm + b.matmul_shortconv + b.shortconv_op + b.matmul_attn
        + b.rope + b.kv_write + b.attention + b.head_gate + b.matmul_ffn + b.swiglu
        + b.residual_add + b.lm_head + b.argmax;
    let items = [
        ("matmul_ffn (24x3)", b.matmul_ffn),
        ("matmul_shortconv (13x2)", b.matmul_shortconv),
        ("matmul_attn (11x5)", b.matmul_attn),
        ("lm_head (128k x 2048)", b.lm_head),
        ("attention (11 layers)", b.attention),
        ("rms_norm (119 calls)", b.rms_norm),
        ("shortconv_op (13 layers)", b.shortconv_op),
        ("swiglu (24 layers)", b.swiglu),
        ("residual_add (48 calls)", b.residual_add),
        ("rope (22 calls)", b.rope),
        ("head_gate (11 layers)", b.head_gate),
        ("kv_write (11 layers)", b.kv_write),
        ("embed + argmax", b.embed + b.argmax),
    ];
    println!("\n=== {title} (total GPU kernel time = {total:.3} ms) ===");
    for (name, ms) in items {
        println!("  {name:<26} | {ms:7.3} ms | {:5.1}%", 100.0 * ms / total);
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let model_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .or_else(|| std::env::var("SWIK_MODEL").ok().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("LFM3-1.7B-F16.gguf"));

    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    println!("[GPU] {} ({}, wave={})", dev.name, dev.arch, dev.warp_size);

    let gguf = GgufFile::open(&model_path)?;
    let cpu = Lfm3Model::load(&gguf)?;
    let gpu_model = GpuLfm3Model::from_cpu(&cpu, &stream)?;
    let mut state = GpuLfm3State::new(&gpu_model.cfg, 1024, 384, &stream)?;

    // Warmup
    let dummy_378: Vec<usize> = (0..378).map(|i| 100 + (i % 1000)).collect();
    let _ = gpu_model.forward_batch(&dummy_378, 0, &mut state, &stream, true)?;
    let _ = gpu_model.forward_token(440, 378, &mut state, &stream, true)?;

    // Profile 1: Prefill M=378
    let b_pre = profile_step(&gpu_model, &mut state, &stream, &dummy_378, 0)?;
    print_buckets("Prefill M=378 (WMMA 64x128x32)", &b_pre);

    // Profile 2: Decode M=1 at pos=378
    let b_dec = profile_step(&gpu_model, &mut state, &stream, &[440], 378)?;
    print_buckets("Decode M=1 at pos=378 (current wave32 GEMV)", &b_dec);

    Ok(())
}
