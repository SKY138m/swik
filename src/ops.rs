//! Pure f32 CPU reference math kernels for LFM3.
//!
//! Each function here corresponds to a single logical GPU kernel that will later
//! be implemented in HIP C++ for RDNA4 and verified against this CPU reference:
//!   - `rms_norm`          -> rms_norm.hip
//!   - `matvec`            -> gemv.hip
//!   - `rope_neox`         -> rope_neox.hip
//!   - `shortconv_step`    -> shortconv1d.hip
//!   - `attention_step`    -> flash_decode / gqa_attn.hip
//!   - `sigmoid_head_gate` -> attn_head_gate.hip
//!   - `swiglu`            -> swiglu.hip
//!   - `add_inplace`       -> residual_add.hip

use rayon::prelude::*;

use crate::tensor::MatrixView;

/// RMSNorm: `out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());

    let sum_sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let mean_sq = (sum_sq / (x.len() as f64)) as f32;
    let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();

    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Matrix-vector product `out = W * x` where `W` has shape `[rows, cols]`.
///
/// Parallelized over output rows via `rayon`. Because every row's dot product is
/// computed in a fixed sequential order, results are 100% bitwise deterministic
/// regardless of thread count.
pub fn matvec(w: &MatrixView<'_>, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.cols, x.len());
    debug_assert_eq!(w.rows, out.len());

    // Only pay rayon dispatch overhead on matrices large enough to benefit.
    if w.rows >= 64 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            *dst = w.dot_row(r, x);
        });
    } else {
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = w.dot_row(r, x);
        }
    }
}

/// NeoX-style Rotary Position Embedding (in-place on `[n_heads, head_dim]`).
///
/// Matches `ggml_compute_forward_rope` (`GGML_ROPE_TYPE_NEOX`) exactly:
///   - Pairs `(i, i + n_dims / 2)` for `i in 0..n_dims/2`.
///   - `theta_scale = freq_base.powf(-2.0 / n_dims)`.
///   - `theta_i = pos * theta_scale^i` (iteratively multiplied, matching ggml).
///   - Optional `freq_factors` divides `theta_i` by `freq_factors[i]`
///     (LFM3 uses `1e30` in the upper half of full-attention `rope_freqs.weight`
///      to implement proportional/partial RoPE).
///   - Dimensions `n_dims..head_dim` are left unchanged.
pub fn rope_neox(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    n_dims: usize,
    pos: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) {
    debug_assert_eq!(x.len(), n_heads * head_dim);
    debug_assert!(n_dims <= head_dim && n_dims % 2 == 0);

    let half = n_dims / 2;
    let theta_scale = freq_base.powf(-2.0f32 / (n_dims as f32));

    // Precompute cos/sin once for all heads at this position.
    let mut cos_table = [0.0f32; 256];
    let mut sin_table = [0.0f32; 256];
    debug_assert!(half <= cos_table.len());

    let mut theta = pos as f32;
    for i in 0..half {
        let ff = freq_factors.map_or(1.0f32, |f| f[i]);
        let angle = theta / ff;
        cos_table[i] = angle.cos();
        sin_table[i] = angle.sin();
        theta *= theta_scale;
    }

    for h in 0..n_heads {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let x0 = head[i];
            let x1 = head[i + half];
            let c = cos_table[i];
            let s = sin_table[i];
            head[i] = x0 * c - x1 * s;
            head[i + half] = x0 * s + x1 * c;
        }
    }
}

/// Single-token causal ShortConv1D step (LFM2/LFM3 gated depthwise convolution).
///
/// Matches `llm_build_lfm_base::build_lfm_shortconv`:
///   - `bcx` has length `3 * n_embd`, split into `B`, `C`, `X` (each `n_embd`).
///   - `bx[ch] = B[ch] * X[ch]`.
///   - `state` stores the last `d_conv = l_cache - 1` values of `bx` per channel,
///     laid out as `state[ch * d_conv + k]` for `k in 0..d_conv` (oldest first).
///   - `conv_weight` has shape `[l_cache, n_embd]` in GGML order, i.e.,
///     `conv_weight[ch * l_cache + k]` for `k in 0..l_cache`.
///   - `conv_out[ch] = sum_{k=0..d_conv} state[ch][k] * w[ch][k] + bx[ch] * w[ch][d_conv]`.
///   - Shifts `state[ch]` left by 1 and appends `bx[ch]`.
///   - Returns `y[ch] = C[ch] * conv_out[ch]` in `out` (and optionally `conv_out`).
pub fn shortconv_step(
    bcx: &[f32],
    conv_weight: &[f32],
    l_cache: usize,
    state: &mut [f32],
    conv_out: &mut [f32],
    gated_out: &mut [f32],
) {
    let n_embd = gated_out.len();
    let d_conv = l_cache - 1;
    debug_assert_eq!(bcx.len(), 3 * n_embd);
    debug_assert_eq!(conv_weight.len(), n_embd * l_cache);
    debug_assert_eq!(state.len(), n_embd * d_conv);
    debug_assert_eq!(conv_out.len(), n_embd);

    let b = &bcx[0..n_embd];
    let c = &bcx[n_embd..2 * n_embd];
    let x = &bcx[2 * n_embd..3 * n_embd];

    for ch in 0..n_embd {
        let bx = b[ch] * x[ch];
        let w = &conv_weight[ch * l_cache..(ch + 1) * l_cache];
        let st = &mut state[ch * d_conv..(ch + 1) * d_conv];

        // Depthwise causal dot product over [st[0], ..., st[d_conv-1], bx].
        let mut acc = 0.0f32;
        for k in 0..d_conv {
            acc += st[k] * w[k];
        }
        acc += bx * w[d_conv];

        // Shift state left by 1 and push current `bx`.
        for k in 0..d_conv - 1 {
            st[k] = st[k + 1];
        }
        st[d_conv - 1] = bx;

        conv_out[ch] = acc;
        gated_out[ch] = c[ch] * acc;
    }
}

/// Single-token Grouped-Query Attention (GQA) with optional Sliding Window (SWA).
///
/// - `q`: `[n_heads, head_dim]`
/// - `k_cache`, `v_cache`: `[cache_len, n_kv_heads, head_dim]`
/// - `pos`: current token position (already written into `k_cache[pos]` / `v_cache[pos]`)
/// - `swa_window`: `Some(n_swa)` for sliding window layers (attends to
///   `k_pos in pos.saturating_sub(n_swa - 1)..=pos`), or `None` for full causal attention.
/// - `out`: `[n_heads, head_dim]`
pub fn attention_step(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: Option<usize>,
    out: &mut [f32],
) {
    debug_assert_eq!(q.len(), n_heads * head_dim);
    debug_assert_eq!(out.len(), n_heads * head_dim);
    debug_assert_eq!(n_heads % n_kv_heads, 0);

    let gqa_ratio = n_heads / n_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let kv_stride = n_kv_heads * head_dim;

    // LLAMA_SWA_TYPE_STANDARD: mask when (pos - k_pos) >= n_swa
    let start_pos = match swa_window {
        Some(w) if w > 0 => pos.saturating_sub(w - 1),
        _ => 0,
    };
    let n_attend = pos - start_pos + 1;

    let mut scores = vec![0.0f32; n_attend];

    for h in 0..n_heads {
        let kv_h = h / gqa_ratio;
        let q_h = &q[h * head_dim..(h + 1) * head_dim];

        // 1. QK^T * scale + track max for numerically stable softmax.
        let mut max_score = f32::NEG_INFINITY;
        for (idx, k_pos) in (start_pos..=pos).enumerate() {
            let k_base = k_pos * kv_stride + kv_h * head_dim;
            let k_vec = &k_cache[k_base..k_base + head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_h[d] * k_vec[d];
            }
            let s = dot * scale;
            scores[idx] = s;
            if s > max_score {
                max_score = s;
            }
        }

        // 2. Softmax over `scores[0..n_attend]`.
        let mut sum_exp = 0.0f32;
        for s in scores.iter_mut() {
            let e = (*s - max_score).exp();
            *s = e;
            sum_exp += e;
        }
        let inv_sum = 1.0f32 / sum_exp;
        for s in scores.iter_mut() {
            *s *= inv_sum;
        }

        // 3. Weighted sum of V.
        let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
        out_h.fill(0.0f32);
        for (idx, k_pos) in (start_pos..=pos).enumerate() {
            let prob = scores[idx];
            let v_base = k_pos * kv_stride + kv_h * head_dim;
            let v_vec = &v_cache[v_base..v_base + head_dim];
            for d in 0..head_dim {
                out_h[d] += prob * v_vec[d];
            }
        }
    }
}

/// Apply LFM3 per-head sigmoid attention gate:
/// `gate[h] = sigmoid(gate_logits[h])`, `attn_out[h, :] *= gate[h]`.
pub fn sigmoid_head_gate(
    attn_out: &mut [f32],
    gate_logits: &[f32],
    n_heads: usize,
    head_dim: usize,
    gate_probs_out: &mut [f32],
) {
    debug_assert_eq!(attn_out.len(), n_heads * head_dim);
    debug_assert_eq!(gate_logits.len(), n_heads);
    debug_assert_eq!(gate_probs_out.len(), n_heads);

    for h in 0..n_heads {
        let g = 1.0f32 / (1.0f32 + (-gate_logits[h]).exp());
        gate_probs_out[h] = g;
        let head = &mut attn_out[h * head_dim..(h + 1) * head_dim];
        for v in head.iter_mut() {
            *v *= g;
        }
    }
}

/// SwiGLU elementwise activation: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());

    for i in 0..gate.len() {
        let g = gate[i];
        let silu = g / (1.0f32 + (-g).exp());
        out[i] = silu * up[i];
    }
}

/// Residual addition: `dst[i] += src[i]`.
pub fn add_inplace(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] += src[i];
    }
}

/// Argmax (greedy decoding). Returns `(token_id, logit)`.
pub fn argmax(logits: &[f32]) -> (usize, f32) {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    (best_idx, best_val)
}
