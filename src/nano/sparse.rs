//! Hardware-independent reference for the NemoChonk sparse-attention layers.
//!
//! This module contains the parts that are shared by the CPU reference and,
//! later, the GPU comparison tests: layer norm, the four-head lightning
//! indexer score, deterministic top-k selection, and causal attention over a
//! selected set of cache cells.
//!
//! The model has no positional encoding in these layers.  For a query at
//! position `p`, only cache cells `0..=p` are candidates.  Indexer scores are
//! compared with the total order "higher score first, lower token index
//! first"; that tie rule is used by both the full sort and the sampled
//! prefilter, so the selected set is reproducible.
//!
//! For contexts longer than `PREFILTER_MIN_CONTEXT` the reference follows the
//! prefilter idea: sample every `PREFILTER_STRIDE`-th score, take the
//! `k`-th largest sample as a lower bound, and select from the scores at or
//! above that bound.  If too few or too many candidates remain, it falls back
//! to a full selection.  Both paths produce the same top-k result.

use std::cmp::Ordering;

/// Contexts longer than this use the sampled lower-bound prefilter.
pub const PREFILTER_MIN_CONTEXT: usize = 130_000;
/// Default sample spacing for the prefilter.
pub const PREFILTER_STRIDE: usize = 16;
/// Candidate-count budget for the prefilter.  If a lower bound leaves more
/// candidates than this (for example because many scores tie), the reference
/// falls back to full selection.
pub const PREFILTER_MAX_CANDIDATES: usize = 65_536;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopKResult {
    /// Selected token indices in score order (higher score first, lower index
    /// first on ties).
    pub indices: Vec<u32>,
    pub used_prefilter: bool,
    pub candidates: usize,
    pub sampled: usize,
    pub stride: usize,
}

fn score_order(scores: &[f32], a: u32, b: u32) -> Ordering {
    let sa = scores[a as usize];
    let sb = scores[b as usize];
    sb.total_cmp(&sa).then_with(|| a.cmp(&b))
}

/// Full sort by the deterministic sparse-attention order.
pub fn select_top_k_full(scores: &[f32], k: usize) -> Result<Vec<u32>, String> {
    if k == 0 {
        return Ok(Vec::new());
    }
    if k > scores.len() {
        return Err(format!(
            "cannot select top-{k} from {} scores",
            scores.len()
        ));
    }
    let mut indices: Vec<u32> = (0..scores.len() as u32).collect();
    indices.sort_unstable_by(|&a, &b| score_order(scores, a, b));
    indices.truncate(k);
    Ok(indices)
}

/// Sampled lower-bound prefilter.  It never changes the selected result
/// compared with `select_top_k_full` when `stride > 0`.
pub fn select_top_k_prefiltered(
    scores: &[f32],
    k: usize,
    stride: usize,
    max_candidates: usize,
) -> Result<TopKResult, String> {
    if k == 0 {
        return Ok(TopKResult {
            indices: Vec::new(),
            used_prefilter: false,
            candidates: 0,
            sampled: 0,
            stride,
        });
    }
    if k > scores.len() {
        return Err(format!(
            "cannot select top-{k} from {} scores",
            scores.len()
        ));
    }
    if stride == 0 {
        return Err("prefilter stride must be positive".into());
    }
    let n = scores.len();
    let sampled = n.div_ceil(stride);
    if sampled < k {
        return Ok(TopKResult {
            indices: select_top_k_full(scores, k)?,
            used_prefilter: false,
            candidates: n,
            sampled,
            stride,
        });
    }

    let mut sample_indices: Vec<u32> = (0..n)
        .step_by(stride)
        .map(|i| i as u32)
        .collect();
    sample_indices.sort_unstable_by(|&a, &b| score_order(scores, a, b));
    let lower_bound = scores[sample_indices[k - 1] as usize];

    let mut candidates: Vec<u32> = (0..n)
        .filter(|&i| scores[i] >= lower_bound)
        .map(|i| i as u32)
        .collect();
    let candidate_count = candidates.len();
    if candidate_count < k || candidate_count > max_candidates || candidate_count >= n {
        return Ok(TopKResult {
            indices: select_top_k_full(scores, k)?,
            used_prefilter: false,
            candidates: candidate_count,
            sampled,
            stride,
        });
    }
    candidates.sort_unstable_by(|&a, &b| score_order(scores, a, b));
    candidates.truncate(k);
    Ok(TopKResult {
        indices: candidates,
        used_prefilter: true,
        candidates: candidate_count,
        sampled,
        stride,
    })
}

/// Select top-k using the prefilter above the long-context threshold.
pub fn select_top_k(scores: &[f32], k: usize) -> Result<TopKResult, String> {
    if scores.len() > PREFILTER_MIN_CONTEXT {
        select_top_k_prefiltered(
            scores,
            k,
            PREFILTER_STRIDE,
            PREFILTER_MAX_CANDIDATES,
        )
    } else {
        Ok(TopKResult {
            indices: select_top_k_full(scores, k)?,
            used_prefilter: false,
            candidates: scores.len(),
            sampled: 0,
            stride: 0,
        })
    }
}

/// LayerNorm followed by an elementwise weight and bias, matching the
/// `LLM_NORM` path used by the indexer.  The mean and variance sums use f64
/// and are cast back to f32, like ggml's norm reductions.
pub fn layer_norm(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<Vec<f32>, String> {
    if x.is_empty() {
        return Err("layer norm input is empty".into());
    }
    if weight.len() != x.len() || bias.len() != x.len() {
        return Err(format!(
            "layer norm sizes mismatch: x={} weight={} bias={}",
            x.len(),
            weight.len(),
            bias.len()
        ));
    }
    if !(eps >= 0.0) {
        return Err(format!("layer norm epsilon must be nonnegative, got {eps}"));
    }
    let n = x.len();
    let sum: f64 = x.iter().map(|&v| v as f64).sum();
    let mean = (sum / n as f64) as f32;
    let mut variance_sum = 0.0f64;
    for &v in x {
        let d = v - mean;
        variance_sum += (d * d) as f64;
    }
    let variance = (variance_sum / n as f64) as f32;
    let scale = 1.0f32 / (variance + eps).sqrt();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(((x[i] - mean) * scale) * weight[i] + bias[i]);
    }
    Ok(out)
}

/// Four-head lightning indexer score for one query against `keys`.
///
/// `q` is `[n_head][dim]`, `keys` is `[n_tokens][dim]`, and `weights` is
/// `[n_head]` already scaled by `1 / sqrt(n_head * dim)`.  The formula is
/// `sum_h max(q_h . k_t, 0) * w_h`.
pub fn lightning_indexer_scores(
    q: &[f32],
    keys: &[f32],
    weights: &[f32],
    n_head: usize,
    dim: usize,
) -> Result<Vec<f32>, String> {
    if n_head == 0 || dim == 0 {
        return Err("indexer head count and dimension must be positive".into());
    }
    if q.len() != n_head * dim {
        return Err(format!(
            "indexer q has {} values, expected {n_head} x {dim}",
            q.len()
        ));
    }
    if weights.len() != n_head {
        return Err(format!(
            "indexer weights have {} values, expected {n_head}",
            weights.len()
        ));
    }
    if keys.len() % dim != 0 {
        return Err(format!(
            "indexer key cache has {} values, not a multiple of {dim}",
            keys.len()
        ));
    }
    let n = keys.len() / dim;
    let mut scores = vec![0.0f32; n];
    for t in 0..n {
        let kt = &keys[t * dim..(t + 1) * dim];
        let mut score = 0.0f32;
        for h in 0..n_head {
            let qh = &q[h * dim..(h + 1) * dim];
            let mut dot = 0.0f32;
            for i in 0..dim {
                dot += qh[i] * kt[i];
            }
            score += dot.max(0.0) * weights[h];
        }
        scores[t] = score;
    }
    Ok(scores)
}

/// Causal attention over the listed cache cells.
///
/// `q` is `[n_head][kd]`, `k_cache` is `[n_tokens][kd]`, `v_cache` is
/// `[n_tokens][vd]`, and `indices` are cache cells in summation order.  The
/// selected cells are expected in ascending cell order for a deterministic
/// sum; the caller sorts the top-k result before calling this function.
pub fn sparse_attention_indices(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_head: usize,
    kd: usize,
    vd: usize,
    scale: f32,
    indices: &[u32],
) -> Result<Vec<f32>, String> {
    if indices.is_empty() {
        return Err("sparse attention has no selected cells".into());
    }
    if q.len() != n_head * kd {
        return Err(format!(
            "attention q has {} values, expected {n_head} x {kd}",
            q.len()
        ));
    }
    if k_cache.len() % kd != 0 {
        return Err(format!(
            "attention key cache has {} values, not a multiple of {kd}",
            k_cache.len()
        ));
    }
    let n = k_cache.len() / kd;
    if v_cache.len() != n * vd {
        return Err(format!(
            "attention value cache has {} values, expected {n} x {vd}",
            v_cache.len()
        ));
    }
    let mut out = vec![0.0f32; n_head * vd];
    for head in 0..n_head {
        let qh = &q[head * kd..(head + 1) * kd];
        let mut scores = Vec::with_capacity(indices.len());
        for &cell in indices {
            if cell as usize >= n {
                return Err(format!(
                    "attention selected cell {cell} is outside cache length {n}"
                ));
            }
            let kt = &k_cache[cell as usize * kd..(cell as usize + 1) * kd];
            let mut dot = 0.0f32;
            for i in 0..kd {
                dot += qh[i] * kt[i];
            }
            scores.push(dot * scale);
        }
        let mut max = f32::NEG_INFINITY;
        for &s in &scores {
            if s > max {
                max = s;
            }
        }
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max).exp();
            sum += *s;
        }
        let inv = 1.0 / sum;
        for j in 0..vd {
            let mut acc = 0.0f32;
            for (score, &cell) in scores.iter().zip(indices) {
                acc += (score * inv) * v_cache[cell as usize * vd + j];
            }
            out[head * vd + j] = acc;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u32(state: &mut u64) -> u32 {
        // Deterministic xorshift; tests do not depend on an external RNG.
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        (x >> 32) as u32
    }

    fn make_scores(n: usize, seed: u64, quantize: bool) -> Vec<f32> {
        let mut state = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let u = (next_u32(&mut state) % 1_000_000) as f32 / 500_000.0 - 1.0;
            out.push(if quantize {
                (u * 32.0).round() / 32.0
            } else {
                u
            });
        }
        out
    }

    fn assert_same(actual: &[u32], expected: &[u32]) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "selected count differs: {} vs {}",
            actual.len(),
            expected.len()
        );
        assert_eq!(actual, expected);
    }

    #[test]
    fn top_k_matches_full_sort_at_required_contexts() {
        for &(n, quantize) in &[
            (2_000usize, false),
            (2_049, false),
            (30_000, false),
            (260_000, false),
            (2_049, true),
            (30_000, true),
            (260_000, true),
        ] {
            let scores = make_scores(n, 0x1234_5678 + n as u64, quantize);
            let k = n.min(2048);
            let full = select_top_k_full(&scores, k).unwrap();
            let selected = select_top_k(&scores, k).unwrap();
            assert_same(&selected.indices, &full);
            if n > PREFILTER_MIN_CONTEXT && !quantize {
                assert!(selected.used_prefilter, "prefilter was not used for {n}");
                assert!(selected.candidates < n);
            }
        }
    }

    #[test]
    fn prefilter_paths_and_fallbacks_are_exact() {
        let scores = make_scores(260_000, 0xfeed_face, false);
        let full = select_top_k_full(&scores, 2048).unwrap();

        // Default stride reduces the candidate set.
        let default = select_top_k_prefiltered(
            &scores,
            2048,
            PREFILTER_STRIDE,
            PREFILTER_MAX_CANDIDATES,
        )
        .unwrap();
        assert!(default.used_prefilter);
        assert_same(&default.indices, &full);

        // One sample per 128 scores leaves fewer than 2048 samples at 260K.
        let sparse = select_top_k_prefiltered(
            &scores,
            2048,
            128,
            PREFILTER_MAX_CANDIDATES,
        )
        .unwrap();
        assert!(!sparse.used_prefilter);
        assert_same(&sparse.indices, &full);

        // A tiny candidate budget forces the fallback.
        let tiny = select_top_k_prefiltered(
            &scores,
            2048,
            PREFILTER_STRIDE,
            4096,
        )
        .unwrap();
        assert!(!tiny.used_prefilter);
        assert_same(&tiny.indices, &full);

        // All-equal scores: restrictive tie rule picks the first 2048 cells,
        // and the prefilter falls back because every cell is a candidate.
        let ties = vec![0.25f32; 260_000];
        let full_ties = select_top_k_full(&ties, 2048).unwrap();
        let tie_result =
            select_top_k_prefiltered(&ties, 2048, PREFILTER_STRIDE, PREFILTER_MAX_CANDIDATES)
                .unwrap();
        assert!(!tie_result.used_prefilter);
        assert_same(&tie_result.indices, &full_ties);
        assert_eq!(full_ties, (0..2048u32).collect::<Vec<_>>());
    }

    #[test]
    fn top_k_is_exact_for_small_and_boundary_lengths() {
        for n in [1usize, 2, 2048, 2049, 4096] {
            let scores = make_scores(n, 0xabc0 + n as u64, false);
            let k = n.min(2048);
            let full = select_top_k_full(&scores, k).unwrap();
            let selected = select_top_k(&scores, k).unwrap();
            assert_same(&selected.indices, &full);
        }
    }

    #[test]
    fn layer_norm_centers_and_scales() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let b = [0.0f32; 4];
        let out = layer_norm(&x, &w, &b, 0.0).unwrap();
        let mean = 2.5f32;
        let variance = 1.25f32;
        let scale = 1.0 / variance.sqrt();
        for i in 0..4 {
            assert!((out[i] - (x[i] - mean) * scale).abs() < 1e-6);
        }
    }

    #[test]
    fn lightning_indexer_scores_follow_the_heads() {
        let q = [1.0f32, 0.0, 0.0, 1.0];
        let keys = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let weights = [2.0f32, 3.0];
        let scores =
            lightning_indexer_scores(&q, &keys, &weights, 2, 2).unwrap();
        assert_eq!(scores, vec![2.0, 3.0, 5.0]);
    }

    #[test]
    fn selected_attention_matches_dense_attention_when_all_cells_are_used() {
        let q = [0.25f32, -0.5, 0.75, 0.1];
        let k = [1.0f32, 2.0, -1.0, 0.5, 0.25, -0.75, 0.75, 0.25];
        let v = [0.5f32, -1.0, 2.0, 0.25, -0.5, 0.75, 1.5, -0.25];
        let indices: Vec<u32> = (0..4).collect();
        let out =
            sparse_attention_indices(&q, &k, &v, 2, 2, 2, 0.5, &indices).unwrap();
        // Manually compute head 0.
        let mut scores = [0.0f32; 4];
        for t in 0..4 {
            scores[t] =
                (q[0] * k[t * 2] + q[1] * k[t * 2 + 1]) * 0.5;
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for j in 0..2 {
            let expected: f32 = (0..4)
                .map(|t| (exps[t] / sum) * v[t * 2 + j])
                .sum();
            assert!((out[j] - expected).abs() < 1e-6);
        }
    }
}
