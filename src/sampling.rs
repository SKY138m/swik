//! Token sampling: greedy, temperature, top-k, min-p, and top-p.
//!
//! Mistral 5 Nano's recommended defaults (from GGUF `general.sampling.*` and
//! the model card) are `temperature = 1.0`, `top_p = 1.0`, `top_k = 0`, and
//! `min_p = 0.005`.
//!
//! When `temperature <= 0.0`, [`TokenSampler`] requests [`Select::Greedy`] so
//! GPU backends can keep using the fused argmax fast path without copying
//! logits back to the host.

use crate::engine::{Out, Sampler, Select};

/// Mistral 5 Nano recommended default temperature.
pub const NANO_DEFAULT_TEMPERATURE: f32 = 1.0;
/// Mistral 5 Nano recommended default top-p.
pub const NANO_DEFAULT_TOP_P: f32 = 1.0;
/// Mistral 5 Nano recommended default top-k (`0` disables top-k filtering).
pub const NANO_DEFAULT_TOP_K: usize = 0;
/// Mistral 5 Nano recommended default min-p.
pub const NANO_DEFAULT_MIN_P: f32 = 0.005;

/// Sampling parameters for one generation request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature. `<= 0.0` selects deterministic greedy decoding.
    pub temperature: f32,
    /// Nucleus sampling cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Keep only the `top_k` highest-logit tokens (`0` disables top-k).
    pub top_k: usize,
    /// Relative probability floor in `[0.0, 1.0]`: discard tokens with
    /// `p < min_p * p_max`.
    pub min_p: f32,
    /// Optional RNG seed for reproducible stochastic sampling.
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::nano_default()
    }
}

impl SamplingParams {
    /// Mistral 5 Nano recommended sampling defaults (`temperature = 1.0`,
    /// `top_p = 1.0`, `top_k = 0`, `min_p = 0.005`).
    pub const fn nano_default() -> Self {
        Self {
            temperature: NANO_DEFAULT_TEMPERATURE,
            top_p: NANO_DEFAULT_TOP_P,
            top_k: NANO_DEFAULT_TOP_K,
            min_p: NANO_DEFAULT_MIN_P,
            seed: None,
        }
    }

    /// Deterministic greedy decoding (`temperature = 0.0`).
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: None,
        }
    }

    /// Whether these parameters reduce to deterministic argmax.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }

    /// Validate parameter ranges before running a request.
    pub fn validate(&self) -> Result<(), String> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(format!(
                "temperature must be finite and >= 0.0, got {}",
                self.temperature
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(format!(
                "top_p must be finite and in (0.0, 1.0], got {}",
                self.top_p
            ));
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err(format!(
                "min_p must be finite and in [0.0, 1.0], got {}",
                self.min_p
            ));
        }
        Ok(())
    }
}

/// Small, dependency-free SplitMix64 PRNG for token sampling.
#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn from_clock() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};

        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        Self::new(nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Stateful token sampler supporting greedy, temperature, top-k, min-p and top-p.
#[derive(Clone, Debug)]
pub struct TokenSampler {
    params: SamplingParams,
    rng: SplitMix64,
}

impl TokenSampler {
    pub fn new(params: SamplingParams) -> Result<Self, String> {
        params.validate()?;
        let rng = match params.seed {
            Some(seed) => SplitMix64::new(seed),
            None => SplitMix64::from_clock(),
        };
        Ok(Self { params, rng })
    }

    pub fn params(&self) -> SamplingParams {
        self.params
    }

    /// A sampler for draft proposals with an independent random stream.  The
    /// verification must not reuse the uniforms that drew the draft tokens:
    /// acceptance probability `p/q` would then be correlated with the proposal
    /// and the target distribution would be biased.  The new seed mixes the
    /// answer stream's current state with `salt`, so each round's draft stream
    /// is distinct and does not reuse a small offset of the answer stream.
    pub fn fork_draft(&self, salt: u64) -> Self {
        let mut mix =
            SplitMix64::new(self.rng.state ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let seed = mix.next_u64();
        Self {
            params: self.params,
            rng: SplitMix64::new(seed),
        }
    }

    /// How far below the best logit a token may be and still be drawn; `None`
    /// when the choice depends on the whole vocabulary.
    pub fn window(&self) -> Option<f32> {
        let SamplingParams { temperature, top_p, min_p, .. } = self.params;
        // Top-p needs the probability mass of every token.
        (!self.params.is_greedy() && min_p > 0.0 && top_p >= 1.0)
            .then(|| (-(min_p as f64).ln() * temperature as f64) as f32)
    }

    /// Sample one token ID directly from a vocabulary logit slice.
    pub fn sample_logits(&mut self, logits: &[f32]) -> Result<u32, String> {
        if logits.is_empty() {
            return Err("cannot sample from empty logits".into());
        }
        if self.params.is_greedy() {
            return Ok(argmax_logits(logits));
        }

        self.sample_candidates(self.logit_candidates(logits))
    }

    fn logit_candidates(&self, logits: &[f32]) -> Vec<(u32, f32)> {
        let mut max_logit = f32::NEG_INFINITY;
        for &v in logits {
            if v.is_finite() && v > max_logit {
                max_logit = v;
            }
        }
        // The vocabulary has 262,144 entries and min-p keeps only a few of
        // them, so drop the rest before the sort below.
        let floor = self.window().map_or(f32::NEG_INFINITY, |w| {
            // Slightly below the threshold; the min-p step applies it exactly.
            max_logit - w - 1e-3 * (1.0 + max_logit.abs())
        });
        logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite() && **v >= floor)
            .map(|(i, &v)| (i as u32, v))
            .collect()
    }

    /// The post-temperature/min-p/top-p distribution over `candidates`, in
    /// token-id order.  `None` when there are no candidates.
    pub fn distribution_candidates(&self, candidates: Vec<(u32, f32)>) -> Option<SampledDist> {
        Self::build_distribution(&self.params, candidates)
    }

    /// The distribution that [`Self::sample_logits`] would draw from.
    pub fn distribution_logits(&self, logits: &[f32]) -> Result<SampledDist, String> {
        if logits.is_empty() {
            return Err("cannot sample from empty logits".into());
        }
        if self.params.is_greedy() {
            return Ok(SampledDist::delta(argmax_logits(logits)));
        }
        Ok(self
            .distribution_candidates(self.logit_candidates(logits))
            .unwrap_or_else(|| SampledDist::delta(0)))
    }

    /// Draw a token from an already filtered distribution.
    pub fn sample_distribution(&mut self, distribution: &SampledDist) -> u32 {
        distribution.sample(&mut self.rng)
    }

    /// Standard speculative acceptance: accept a drafted token with probability
    /// `min(1, p(token) / q(token))`.
    pub fn accept_draft(
        &mut self,
        target: &SampledDist,
        draft: &SampledDist,
        token: u32,
    ) -> bool {
        let p = target.prob(token);
        let q = draft.prob(token);
        if p <= 0.0 {
            return false;
        }
        if p >= q {
            return true;
        }
        self.rng.next_f64() < p / q
    }

    /// Distribution `max(p - q, 0)` renormalized, for the token after a
    /// rejected draft.
    pub fn residual_distribution(
        &self,
        target: &SampledDist,
        draft: &SampledDist,
    ) -> SampledDist {
        let mut entries = Vec::new();
        let mut total = 0.0f64;
        for &(id, p) in &target.entries {
            let weight = p - draft.prob(id);
            if weight > 0.0 {
                entries.push((id, weight));
                total += weight;
            }
        }
        if total <= 0.0 {
            return target.clone();
        }
        for (_, p) in &mut entries {
            *p /= total;
        }
        SampledDist { entries }
    }

    /// Draw the replacement token after a draft was rejected.
    pub fn sample_residual(&mut self, target: &SampledDist, draft: &SampledDist) -> u32 {
        self.sample_distribution(&self.residual_distribution(target, draft))
    }

    /// Sample from tokens and their logits, which must include every token
    /// inside [`Self::window`].
    pub fn sample_candidates(&mut self, candidates: Vec<(u32, f32)>) -> Result<u32, String> {
        if candidates.is_empty() {
            return Ok(0);
        }
        let distribution = Self::build_distribution(&self.params, candidates)
            .unwrap_or_else(|| SampledDist::delta(0));
        Ok(distribution.sample(&mut self.rng))
    }

    fn build_distribution(
        params: &SamplingParams,
        mut candidates: Vec<(u32, f32)>,
    ) -> Option<SampledDist> {
        if candidates.is_empty() {
            return None;
        }
        // 1. Optional top-k before softmax (using partial selection for speed).
        let top_k = params.top_k;
        if top_k > 0 && top_k < candidates.len() {
            candidates.select_nth_unstable_by(top_k - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            candidates.truncate(top_k);
        }

        // 2. Sort descending by logit (tie-break by lowest token id) so min-p
        //    and top-p operate deterministically in descending probability order.
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // 3. Temperature-scaled unnormalized weights in f64 for stability.
        let inv_temp = 1.0f64 / (params.temperature as f64);
        let top_logit = candidates[0].1 as f64;
        let mut probs: Vec<(u32, f64)> = Vec::with_capacity(candidates.len());
        let mut sum_exp = 0.0f64;
        for &(id, logit) in &candidates {
            let w = (((logit as f64) - top_logit) * inv_temp).exp();
            if w > 0.0 && w.is_finite() {
                sum_exp += w;
                probs.push((id, w));
            }
        }
        if probs.is_empty() || sum_exp <= 0.0 {
            return Some(SampledDist::delta(candidates[0].0));
        }
        for (_, p) in &mut probs {
            *p /= sum_exp;
        }

        // 4. min-p filter: keep tokens with p >= min_p * p_max (always keep >= 1).
        if params.min_p > 0.0 {
            let threshold = (params.min_p as f64) * probs[0].1;
            let mut keep = 1usize;
            while keep < probs.len() && probs[keep].1 >= threshold {
                keep += 1;
            }
            probs.truncate(keep);
        }

        // 5. top-p (nucleus) filter: keep shortest prefix whose cumulative
        //    probability reaches top_p (always keep >= 1).
        if params.top_p < 1.0 {
            let mut cum = 0.0f64;
            let mut keep = 0usize;
            for &(_, p) in &probs {
                cum += p;
                keep += 1;
                if cum >= params.top_p as f64 {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }

        // 6. Renormalize and draw one token.
        let total: f64 = probs.iter().map(|&(_, p)| p).sum();
        if total <= 0.0 {
            return Some(SampledDist::delta(probs[0].0));
        }
        // In token order rather than by probability, so that two similar
        // distributions with the same random number mostly pick the same token
        // even when they rank the candidates differently.
        probs.sort_unstable_by_key(|&(id, _)| id);
        Some(SampledDist {
            entries: probs
                .into_iter()
                .map(|(id, p)| (id, p / total))
                .collect(),
        })
    }
}

/// A normalized token distribution in token-id order.
#[derive(Clone, Debug)]
pub struct SampledDist {
    entries: Vec<(u32, f64)>,
}

impl SampledDist {
    /// A distribution that always picks `token`.
    pub fn delta(token: u32) -> Self {
        Self {
            entries: vec![(token, 1.0)],
        }
    }

    pub fn prob(&self, token: u32) -> f64 {
        match self.entries.binary_search_by_key(&token, |&(id, _)| id) {
            Ok(i) => self.entries[i].1,
            Err(_) => 0.0,
        }
    }

    fn sample(&self, rng: &mut SplitMix64) -> u32 {
        let total: f64 = self.entries.iter().map(|&(_, p)| p).sum();
        if total <= 0.0 {
            return self.entries.first().map_or(0, |&(id, _)| id);
        }
        let target = rng.next_f64() * total;
        let mut acc = 0.0f64;
        for &(id, p) in &self.entries {
            acc += p;
            if target < acc {
                return id;
            }
        }
        self.entries.last().map_or(0, |&(id, _)| id)
    }
}

impl Sampler for TokenSampler {
    fn select(&self) -> Select {
        if self.params.is_greedy() {
            Select::Greedy
        } else {
            Select::Logits
        }
    }

    fn pick(&mut self, out: Out) -> Result<u32, String> {
        match out {
            Out::Ids(ids) => ids
                .first()
                .copied()
                .ok_or_else(|| "model returned no ids".to_string()),
            Out::Logits(logits) => self.sample_logits(&logits),
        }
    }
}

/// Deterministic argmax matching `nano_run`'s `argmax_slice` (strict `>` so
/// ties choose the lowest token id, and finite values beat NaN).
pub fn argmax_logits(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_distributions_pick_the_same_token() {
        // The two rank tokens 1 and 2 differently; their overlap is 98%.
        let target = [0.0f32, 2.02, 2.00, 0.5];
        let draft = [0.0f32, 2.00, 2.02, 0.5];
        let params = SamplingParams {
            seed: Some(7),
            ..SamplingParams::nano_default()
        };
        let mut a = TokenSampler::new(params).unwrap();
        let mut b = a.clone();
        let same = (0..2000)
            .filter(|_| a.sample_logits(&target).unwrap() == b.sample_logits(&draft).unwrap())
            .count();
        assert!(same > 1900, "{same}");
    }

    #[test]
    fn nano_defaults_match_model_card() {
        let p = SamplingParams::nano_default();
        assert_eq!(p.temperature, 1.0);
        assert_eq!(p.top_p, 1.0);
        assert_eq!(p.top_k, 0);
        assert!((p.min_p - 0.005).abs() < 1e-7);
        assert!(!p.is_greedy());
        assert!(p.validate().is_ok());
    }

    #[test]
    fn greedy_uses_fast_select_and_breaks_ties_to_lowest_id() {
        let mut s = TokenSampler::new(SamplingParams::greedy()).unwrap();
        assert_eq!(s.select(), Select::Greedy);
        assert_eq!(s.pick(Out::Ids(vec![42])).unwrap(), 42);
        assert_eq!(s.sample_logits(&[1.0, 3.0, 3.0, 2.0]).unwrap(), 1);
        assert_eq!(s.sample_logits(&[f32::NAN, -10.0, -5.0]).unwrap(), 2);
    }

    #[test]
    fn validation_rejects_out_of_range_values() {
        let mut p = SamplingParams::nano_default();
        p.temperature = -0.1;
        assert!(p.validate().is_err());

        let mut p = SamplingParams::nano_default();
        p.top_p = 0.0;
        assert!(p.validate().is_err());
        p.top_p = 1.1;
        assert!(p.validate().is_err());

        let mut p = SamplingParams::nano_default();
        p.min_p = -0.01;
        assert!(p.validate().is_err());
        p.min_p = 1.5;
        assert!(p.validate().is_err());
    }

    #[test]
    fn candidates_draw_like_the_whole_vocabulary() {
        let logits: Vec<f32> = (0..500).map(|i| (i * 37 % 101) as f32 * 0.1).collect();
        for (temperature, top_k) in [(1.0, 0), (0.6, 0), (1.0, 5)] {
            let params = SamplingParams { temperature, top_k, seed: Some(3), ..SamplingParams::nano_default() };
            let mut a = TokenSampler::new(params).unwrap();
            let mut b = a.clone();
            let floor = 10.0 - a.window().unwrap() - 0.01;
            let mut few: Vec<(u32, f32)> = (0..).zip(logits.iter().copied()).filter(|c| c.1 >= floor).collect();
            few.reverse();
            for _ in 0..50 {
                assert_eq!(a.sample_logits(&logits), b.sample_candidates(few.clone()));
            }
        }
        let top_p = SamplingParams { top_p: 0.9, ..SamplingParams::nano_default() };
        assert_eq!(TokenSampler::new(top_p).unwrap().window(), None);
        assert_eq!(TokenSampler::new(SamplingParams::greedy()).unwrap().window(), None);
    }

    #[test]
    fn top_k_restricts_support() {
        let logits = [0.0, 1.0, 5.0, 4.9, 2.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 2,
            min_p: 0.0,
            seed: Some(7),
        };
        let mut sampler = TokenSampler::new(params).unwrap();
        assert_eq!(sampler.select(), Select::Logits);
        let mut seen = [0usize; 5];
        for _ in 0..500 {
            let id = sampler.sample_logits(&logits).unwrap() as usize;
            seen[id] += 1;
        }
        assert_eq!(seen[0], 0);
        assert_eq!(seen[1], 0);
        assert_eq!(seen[4], 0);
        assert!(seen[2] > 150);
        assert!(seen[3] > 150);
    }

    #[test]
    fn min_p_filters_low_relative_probability_tokens() {
        // exp(0) = 1.0, exp(-1) = 0.368, exp(-10) = 4.5e-5 (< 0.005 * 1.0)
        let logits = [10.0, 9.0, 0.0, 0.0, 0.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.005,
            seed: Some(1234),
        };
        let mut sampler = TokenSampler::new(params).unwrap();
        let mut seen = [0usize; 5];
        for _ in 0..1000 {
            seen[sampler.sample_logits(&logits).unwrap() as usize] += 1;
        }
        assert!(seen[0] > 500);
        assert!(seen[1] > 150);
        assert_eq!(seen[2], 0);
        assert_eq!(seen[3], 0);
        assert_eq!(seen[4], 0);
    }

    #[test]
    fn top_p_nucleus_truncates_tail() {
        // Probabilities approximately [0.73, 0.27, ~0, ~0]
        let logits = [2.0, 1.0, -5.0, -5.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.5,
            top_k: 0,
            min_p: 0.0,
            seed: Some(99),
        };
        let mut sampler = TokenSampler::new(params).unwrap();
        for _ in 0..200 {
            // Token 0 alone exceeds 0.5 cumulative mass, so nucleus has only token 0.
            assert_eq!(sampler.sample_logits(&logits).unwrap(), 0);
        }
    }

    #[test]
    fn temperature_sharpens_and_flattens_distribution() {
        let logits = [1.0, 0.0];
        let mut cold = TokenSampler::new(SamplingParams {
            temperature: 0.1,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: Some(1),
        })
        .unwrap();
        let mut hot = TokenSampler::new(SamplingParams {
            temperature: 5.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: Some(1),
        })
        .unwrap();
        let mut cold_zero = 0;
        let mut hot_zero = 0;
        for _ in 0..1000 {
            if cold.sample_logits(&logits).unwrap() == 0 {
                cold_zero += 1;
            }
            if hot.sample_logits(&logits).unwrap() == 0 {
                hot_zero += 1;
            }
        }
        assert!(cold_zero > 980, "cold sampler should pick top token: {cold_zero}");
        assert!(
            (480..=620).contains(&hot_zero),
            "hot sampler should be close to uniform: {hot_zero}"
        );
    }

    #[test]
    fn min_p_prefilter_keeps_the_same_draws() {
        // A tiny top_p cut forces the full-vocabulary path without changing
        // which tokens min-p keeps.
        let mut rng = SplitMix64::new(5);
        let params = SamplingParams {
            min_p: 0.02,
            top_p: 1.0,
            seed: Some(3),
            ..SamplingParams::nano_default()
        };
        let mut fast = TokenSampler::new(params).unwrap();
        let mut full = TokenSampler::new(SamplingParams {
            top_p: 1.0 - f32::EPSILON / 2.0,
            ..params
        })
        .unwrap();
        for _ in 0..200 {
            let logits: Vec<f32> = (0..512).map(|_| rng.next_f64() as f32 * 12.0).collect();
            assert_eq!(
                fast.sample_logits(&logits).unwrap(),
                full.sample_logits(&logits).unwrap()
            );
        }
    }

    #[test]
    fn seeded_sampling_is_deterministic() {
        let logits = [1.2, 0.8, 1.5, 0.4, 1.1];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 4,
            min_p: 0.005,
            seed: Some(424242),
        };
        let mut a = TokenSampler::new(params).unwrap();
        let mut b = TokenSampler::new(params).unwrap();
        let seq_a: Vec<u32> = (0..32).map(|_| a.sample_logits(&logits).unwrap()).collect();
        let seq_b: Vec<u32> = (0..32).map(|_| b.sample_logits(&logits).unwrap()).collect();
        assert_eq!(seq_a, seq_b);
    }

    #[test]
    fn distributions_draw_like_direct_sampling() {
        let logits = [1.2, 0.8, 1.5, 0.4, 1.1];
        let params = SamplingParams {
            temperature: 0.9,
            top_p: 0.95,
            top_k: 4,
            min_p: 0.005,
            seed: Some(17),
        };
        let mut direct = TokenSampler::new(params).unwrap();
        let mut filtered = direct.clone();
        let candidates: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        let distribution = filtered.distribution_candidates(candidates.clone()).unwrap();
        let logits_distribution = filtered.distribution_logits(&logits).unwrap();
        for _ in 0..32 {
            assert_eq!(
                direct.sample_candidates(candidates.clone()).unwrap(),
                filtered.sample_distribution(&distribution)
            );
            assert_eq!(
                direct.sample_logits(&logits).unwrap(),
                filtered.sample_distribution(&logits_distribution)
            );
        }
    }

    #[test]
    fn rejection_sampling_preserves_the_target_distribution() {
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: Some(99),
        };
        let target_logits = [1.0f32, 0.0, 0.0, 0.0];
        let draft_logits = [0.0f32, 1.0, 0.0, 0.0];
        let mut sampler = TokenSampler::new(params).unwrap();
        let target = sampler.distribution_logits(&target_logits).unwrap();
        let draft = sampler.distribution_logits(&draft_logits).unwrap();
        let mut counts = [0usize; 4];
        let mut rejected = 0usize;
        const TRIALS: usize = 200_000;
        for _ in 0..TRIALS {
            let proposed = sampler.sample_distribution(&draft);
            let accepted = sampler.accept_draft(&target, &draft, proposed);
            if !accepted {
                rejected += 1;
            }
            let token = if accepted {
                proposed
            } else {
                sampler.sample_residual(&target, &draft)
            };
            counts[token as usize] += 1;
        }
        assert!(rejected > 0);
        for (id, &count) in counts.iter().enumerate() {
            let expected = target.prob(id as u32) * TRIALS as f64;
            let error = (count as f64 - expected).abs();
            assert!(
                error < 0.02 * TRIALS as f64,
                "token {id}: {count} vs {expected:.1}"
            );
        }
    }

    #[test]
    fn greedy_distribution_is_a_delta() {
        let sampler = TokenSampler::new(SamplingParams::greedy()).unwrap();
        let dist = sampler.distribution_logits(&[0.0, 2.0, 4.0, 3.0]).unwrap();
        assert_eq!(dist.prob(2), 1.0);
        assert_eq!(dist.prob(3), 0.0);
    }

    #[test]
    fn draft_forks_leave_the_answer_stream_alone() {
        let params = SamplingParams {
            seed: Some(31),
            ..SamplingParams::nano_default()
        };
        let base = TokenSampler::new(params).unwrap();
        let mut answer = base.clone();
        let mut other_answer = base.clone();
        let mut draft_a = base.fork_draft(9);
        let mut draft_b = base.fork_draft(9);
        let logits = [0.2, 1.1, 0.8, 1.4, -0.3];
        for _ in 0..16 {
            assert_eq!(
                draft_a.sample_logits(&logits).unwrap(),
                draft_b.sample_logits(&logits).unwrap()
            );
            assert_eq!(
                answer.sample_logits(&logits).unwrap(),
                other_answer.sample_logits(&logits).unwrap()
            );
        }
    }
}
