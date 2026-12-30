//! Switches of the optional Nano drafting ideas, shared by the command lines
//! of `nano_run` and `swik serve`.  Every idea is off by default so that each
//! one can be measured alone.

/// Usage lines shared by both programs.
pub const SPEC_USAGE: &str = "\
       --mtp-fast                  All ideas below that keep the output (later flags override)\n\
       --mtp-long-copy <N>         Copy up to N tokens (4..31) per round while text repeats\n\
       --mtp-batch-kv              Fill the draft KV for all kept tokens in one GPU pass\n\
       --mtp-copy-resume           Continue a copied passage after a small edit in it\n\
       --mtp-extend <N>            Lengthen an MTP draft with earlier text once N tokens match (3..16)\n\
       --mtp-wide <N>              Draft up to N MTP tokens (4..7) while measured gain exceeds cost\n\
       --mtp-prefetch              Read predicted experts from the SSD while drafting\n\
       --mtp-promote <N>           Keep missed experts of the first N verified tokens in VRAM (2..8)\n\
       --mtp-skip-miss <F>         Skip experts outside VRAM whose weight share is below F\n\
                                   (0.01..0.09; may change the output)\n\
       --mtp-accept-margin <X>     Keep a draft token whose logit is within X of the chosen one\n\
                                   (0.05..3; may change the output)";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpecOptions {
    /// Longest suffix draft; 0 keeps the MTP draft width.
    pub long_copy: usize,
    /// Fill the draft KV in batches instead of token by token.
    pub batch_kv: bool,
    /// Look for the rest of a copied passage near the place where it diverged.
    pub copy_resume: bool,
    /// Tokens, MTP drafts included, that must match earlier text before the
    /// draft continues with that text; 0 is off.
    pub extend: usize,
    /// Longest MTP draft chosen by [`WidthPolicy`]; 0 keeps the fixed rule.
    pub wide: usize,
    /// Read the experts that drafted tokens used before from the SSD early.
    pub prefetch: bool,
    /// Weight share below which a missed expert is skipped; 0 is off.
    pub skip_miss: f32,
    /// Verified tokens whose missed experts may stay in VRAM; 0 means only
    /// the first, which is always kept.
    pub promote: usize,
    /// Largest logit distance at which a draft replaces the target's choice;
    /// 0 keeps only exact matches.
    pub accept_margin: f32,
}

fn number(flag: &str, raw: &str, min: usize, max: usize) -> Result<usize, String> {
    raw.parse::<usize>()
        .ok()
        .filter(|n| (min..=max).contains(n))
        .ok_or_else(|| format!("invalid {flag}: {raw} (use {min}..{max})"))
}

fn decimal(flag: &str, raw: &str, min: f32, max: f32) -> Result<f32, String> {
    raw.parse::<f32>()
        .ok()
        .filter(|n| (min..=max).contains(n))
        .ok_or_else(|| format!("invalid {flag}: {raw} (use {min}..{max})"))
}

impl SpecOptions {
    /// Take `flag` if it belongs to this module.  `value` returns the argument
    /// after the flag and is called only by flags that have one.
    pub fn take(
        &mut self,
        flag: &str,
        value: &mut dyn FnMut() -> Result<String, String>,
    ) -> Result<bool, String> {
        match flag {
            "--mtp-fast" => {
                *self = Self {
                    long_copy: 31,
                    batch_kv: true,
                    copy_resume: true,
                    extend: 5,
                    wide: 7,
                    prefetch: true,
                    promote: 4,
                    // Lossy ideas stay as they were set.
                    skip_miss: self.skip_miss,
                    accept_margin: self.accept_margin,
                }
            }
            "--mtp-long-copy" => self.long_copy = number(flag, &value()?, 4, 31)?,
            "--mtp-batch-kv" => self.batch_kv = true,
            "--mtp-copy-resume" => self.copy_resume = true,
            "--mtp-extend" => self.extend = number(flag, &value()?, 3, 16)?,
            "--mtp-wide" => self.wide = number(flag, &value()?, 4, 7)?,
            "--mtp-prefetch" => self.prefetch = true,
            "--mtp-skip-miss" => self.skip_miss = decimal(flag, &value()?, 0.01, 0.09)?,
            "--mtp-accept-margin" => self.accept_margin = decimal(flag, &value()?, 0.05, 3.0)?,
            "--mtp-promote" => self.promote = number(flag, &value()?, 2, 8)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Collect the options from a whole command line, ignoring other flags.
    pub fn from_args(args: &[String]) -> Result<Self, String> {
        let mut out = Self::default();
        for (i, flag) in args.iter().enumerate() {
            out.take(flag, &mut || {
                args.get(i + 1)
                    .cloned()
                    .ok_or_else(|| format!("{flag} needs a value"))
            })?;
        }
        Ok(out)
    }
}

/// Whether `draft` stands in for the target's `chosen` token.
pub fn accepts(logits: &[f32], chosen: u32, draft: u32, margin: f32) -> bool {
    match (logits.get(draft as usize), logits.get(chosen as usize)) {
        (Some(d), Some(c)) => *d >= *c - margin,
        _ => false,
    }
}

/// History tokens that followed the latest place where the last `key_len`
/// tokens of `hist` + `drafts` stand.  At least two tokens are returned.
pub fn copy_after_drafts(
    hist: &[usize],
    drafts: &[u32],
    key_len: usize,
    max: usize,
) -> Option<Vec<u32>> {
    const MIN: usize = 2;
    if max < MIN || hist.len() + drafts.len() < key_len || hist.len() < key_len + MIN {
        return None;
    }
    let from_hist = key_len.saturating_sub(drafts.len());
    let mut key = hist[hist.len() - from_hist..].to_vec();
    key.extend(
        drafts[drafts.len() - (key_len - from_hist)..]
            .iter()
            .map(|&t| t as usize),
    );
    let next = (key_len..=hist.len() - MIN)
        .rev()
        .find(|&next| hist[next - key_len..next] == key[..])?;
    hist[next..(next + max).min(hist.len())]
        .iter()
        .map(|&t| u32::try_from(t).ok())
        .collect()
}

/// Draft length of long copies: doubles while whole drafts are accepted and
/// falls back to just past the accepted part otherwise.
#[derive(Clone, Debug)]
pub struct CopyLength {
    len: usize,
    max: usize,
}

impl CopyLength {
    const START: usize = 7;
    const MIN: usize = 3;

    pub fn new(max: usize) -> Self {
        Self {
            len: Self::START.min(max),
            max,
        }
    }

    pub fn get(&self) -> usize {
        self.len
    }

    pub fn update(&mut self, drafted: usize, accepted: usize) {
        self.len = if accepted < drafted {
            (accepted + 1).max(Self::MIN)
        } else if drafted >= self.len {
            2 * self.len + 1
        } else {
            self.len
        }
        .min(self.max);
    }
}

/// Chooses the MTP draft length of a round from what earlier rounds measured:
/// how often a draft token of a given confidence was accepted, what one more
/// draft step costs, and what one more verified token costs.
#[derive(Clone, Debug)]
pub struct WidthPolicy {
    /// (accepted, seen) per margin range, starting from a cautious guess.
    accept: [(f64, f64); Self::EDGES.len() + 1],
    /// Seconds per draft step.
    draft_s: f64,
    /// Decayed sums of 1, x, y, xx, xy for verify seconds y of x tokens.
    fit: [f64; 5],
    rounds: usize,
}

impl Default for WidthPolicy {
    fn default() -> Self {
        const GUESS: [f64; WidthPolicy::EDGES.len() + 1] =
            [0.30, 0.42, 0.52, 0.60, 0.70, 0.80, 0.88, 0.94, 0.98];
        const WEIGHT: f64 = 8.0;
        Self {
            accept: GUESS.map(|p| (p * WEIGHT, WEIGHT)),
            draft_s: 0.0,
            fit: [0.0; 5],
            rounds: 0,
        }
    }
}

impl WidthPolicy {
    /// Upper bounds of the top-1/top-2 margin ranges.
    const EDGES: [f32; 8] = [0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.5, 9.0];
    const DECAY: f64 = 0.98;
    /// Rounds measured before the cost estimate is used.
    const WARMUP: usize = 16;

    fn range(margin: f32) -> usize {
        Self::EDGES.partition_point(|&edge| margin >= edge)
    }

    fn chance(&self, margin: f32) -> f64 {
        let (accepted, seen) = self.accept[Self::range(margin)];
        accepted / seen
    }

    /// Record a round that drafted `margins.len()` MTP tokens.
    pub fn record(&mut self, margins: &[f32], accepted: usize, draft_s: f64, verify_s: f64) {
        if margins.is_empty() {
            return;
        }
        // Tokens after the first rejection were never judged.
        for (i, &m) in margins.iter().enumerate().take(accepted + 1) {
            let cell = &mut self.accept[Self::range(m)];
            cell.0 = cell.0 * Self::DECAY + f64::from(u8::from(i < accepted));
            cell.1 = cell.1 * Self::DECAY + 1.0;
        }
        let step = draft_s / margins.len() as f64;
        self.draft_s = if self.rounds == 0 {
            step
        } else {
            0.9 * self.draft_s + 0.1 * step
        };
        let (x, y) = (1.0 + margins.len() as f64, verify_s);
        for (sum, add) in self.fit.iter_mut().zip([1.0, x, y, x * x, x * y]) {
            *sum = *sum * Self::DECAY + add;
        }
        self.rounds += 1;
    }

    /// Fitted verify cost: (fixed seconds, seconds per token).
    fn verify_cost(&self) -> (f64, f64) {
        let [n, x, y, xx, xy] = self.fit;
        let mean = y / n;
        let spread = xx - x * x / n;
        // Without enough spread assume a third of the mean is per-token cost.
        let slope = if spread > 0.5 {
            (xy - x * y / n) / spread
        } else {
            mean / 3.0 / (x / n)
        };
        let slope = slope.clamp(0.02 * mean, mean / (x / n));
        (mean - slope * x / n, slope)
    }

    /// Whether to draft another token after those with `margins`.
    pub fn go_on(&self, margins: &[f32]) -> bool {
        let Some(&last) = margins.last() else {
            return true;
        };
        if self.rounds < Self::WARMUP {
            // Look a little past the fixed rule to measure longer rounds.
            return last >= if margins.len() == 1 { 1.5 } else { 2.0 };
        }
        let mut reach = 1.0;
        let mut tokens = 1.0;
        for &m in margins {
            reach *= self.chance(m);
            tokens += reach;
        }
        let (fixed, per_token) = self.verify_cost();
        let k = margins.len() as f64;
        let time = fixed + per_token * (1.0 + k) + self.draft_s * k;
        // The next token is taken to be about as certain as the last one.
        let gain = reach * self.chance(last);
        gain * time > tokens * (per_token + self.draft_s)
    }
}

/// Finds the rest of a copied passage after an edit.  The place where the copy
/// diverged is known, so a short match near it is enough.
#[derive(Clone, Debug, Default)]
pub struct CopyResume {
    /// Source index of the first token that was not copied, and the history
    /// length at that moment.
    diverged: Option<(usize, usize)>,
}

impl CopyResume {
    /// Matching tokens needed near the old position.
    const KEY: usize = 3;
    /// Source tokens searched after the divergence, and a few before it.
    const AHEAD: usize = 96;
    const BEHIND: usize = 8;
    /// Generated tokens after which the old position is forgotten.
    const PATIENCE: usize = 96;

    /// A draft copied from `source` was accepted for its first `accepted`
    /// tokens; `history` is the token count after they were added.
    pub fn note(&mut self, source: std::ops::Range<usize>, accepted: usize, history: usize) {
        self.diverged = Some((source.start + accepted, history));
    }

    /// Source range to copy next, nearest to the old position.
    pub fn find(
        &self,
        hist: &[usize],
        max_draft: usize,
        min_draft: usize,
    ) -> Option<std::ops::Range<usize>> {
        let (at, since) = self.diverged?;
        let n = hist.len();
        if n < Self::KEY || n - since.min(n) > Self::PATIENCE {
            return None;
        }
        let key = &hist[n - Self::KEY..];
        let last = (at + Self::AHEAD).min(n.checked_sub(2 + min_draft.max(1))?);
        (at.saturating_sub(Self::BEHIND).max(Self::KEY - 1)..=last)
            .filter(|&p| &hist[p + 1 - Self::KEY..=p] == key)
            .min_by_key(|&p| (p + 1).abs_diff(at))
            .map(|p| p + 1..(p + 1 + max_draft).min(n - 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<SpecOptions, String> {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        SpecOptions::from_args(&args)
    }

    #[test]
    fn long_copy_is_parsed_and_checked() {
        assert_eq!(parse(&["--other", "1"]).unwrap(), SpecOptions::default());
        assert_eq!(parse(&["--mtp-long-copy", "31"]).unwrap().long_copy, 31);
        assert!(parse(&["--mtp-long-copy", "32"]).is_err());
        assert!(parse(&["--mtp-long-copy"]).is_err());
    }

    #[test]
    fn preset_keeps_lossy_ideas_off_and_can_be_adjusted() {
        let o = parse(&["--mtp-fast", "--mtp-wide", "4"]).unwrap();
        assert_eq!((o.wide, o.long_copy, o.batch_kv), (4, 31, true));
        assert_eq!((o.skip_miss, o.accept_margin), (0.0, 0.0));
        let o = parse(&["--mtp-skip-miss", "0.03", "--mtp-fast"]).unwrap();
        assert_eq!(o.skip_miss, 0.03);
    }

    #[test]
    fn switches_combine() {
        let o = parse(&["--mtp-batch-kv", "--mtp-long-copy", "15"]).unwrap();
        assert!(o.batch_kv && o.long_copy == 15);
        assert_eq!(parse(&["--mtp-promote", "4"]).unwrap().promote, 4);
        assert_eq!(parse(&["--mtp-skip-miss", "0.05"]).unwrap().skip_miss, 0.05);
        assert!(parse(&["--mtp-skip-miss", "0.5"]).is_err());
        assert!(parse(&["--mtp-skip-miss", "NaN"]).is_err());
    }

    #[test]
    fn copy_resumes_after_an_edit() {
        // Source 100..160 was copied up to 110, where 110 became 7, 8.
        let mut hist: Vec<usize> = (100..160).chain(100..110).collect();
        let mut r = CopyResume::default();
        assert_eq!(r.find(&hist, 7, 3), None);
        r.note(8..15, 2, hist.len());
        hist.extend([7, 8]);
        assert_eq!(r.find(&hist, 7, 3), None);
        hist.extend([111, 112, 113]);
        assert_eq!(r.find(&hist, 7, 3), Some(14..21));
        // Long after the divergence the old position no longer counts.
        hist.extend(std::iter::repeat_n(9, 100));
        hist.extend([111, 112, 113]);
        assert_eq!(r.find(&hist, 7, 3), None);
    }

    #[test]
    fn drafts_continue_with_earlier_text() {
        let hist = [1, 2, 3, 4, 5, 6, 7, 9, 9, 1, 2];
        assert_eq!(copy_after_drafts(&hist, &[3, 4], 4, 3), Some(vec![5, 6, 7]));
        assert_eq!(copy_after_drafts(&hist, &[3, 4, 5, 6], 3, 9), Some(vec![7, 9, 9, 1, 2]));
        assert_eq!(copy_after_drafts(&hist, &[3, 5], 4, 3), None);
        assert_eq!(copy_after_drafts(&hist, &[3, 4], 4, 1), None);
        assert_eq!(copy_after_drafts(&[1, 2], &[3], 4, 3), None);
    }

    /// Policy trained with rounds that cost `fixed` + `per` ms per token.
    fn trained(fixed: f64, per: f64) -> WidthPolicy {
        let mut p = WidthPolicy::default();
        for i in 0..200 {
            let k = 1 + i % 4;
            let verify = (fixed + per * (1 + k) as f64) / 1e3;
            // Margin 5 is accepted 9 times in 10, margin 0.2 one time in 5.
            let ok = if i % 10 == 0 { 0 } else { k };
            p.record(&vec![5.0; k], ok, 0.002 * k as f64, verify);
            p.record(&[0.2], usize::from(i % 5 == 0), 0.002, (fixed + 2.0 * per) / 1e3);
        }
        p
    }

    #[test]
    fn width_follows_confidence_and_cost() {
        let cheap = trained(40.0, 3.0);
        let (fixed, per) = cheap.verify_cost();
        assert!((fixed - 0.040).abs() < 0.001 && (per - 0.003).abs() < 0.0005);
        assert!(cheap.go_on(&[]));
        assert!(cheap.go_on(&[5.0; 5]));
        assert!(!cheap.go_on(&[0.2]));
        assert!(!cheap.go_on(&[5.0, 5.0, 0.2]));
        // Tokens that cost as much as a whole round are not worth a guess.
        let dear = trained(1.0, 30.0);
        assert!(!dear.go_on(&[5.0, 5.0]));
    }

    #[test]
    fn near_ties_are_accepted_within_the_margin() {
        let logits = [1.0, 9.0, 8.8, f32::NAN];
        assert!(accepts(&logits, 1, 2, 0.3));
        assert!(!accepts(&logits, 1, 2, 0.1));
        assert!(!accepts(&logits, 1, 3, 3.0));
        assert!(!accepts(&logits, 1, 4, 3.0));
    }

    #[test]
    fn copy_length_follows_acceptance() {
        let mut c = CopyLength::new(31);
        assert_eq!(c.get(), 7);
        c.update(7, 7);
        c.update(15, 15);
        assert_eq!(c.get(), 31);
        c.update(31, 31);
        assert_eq!(c.get(), 31);
        // A short draft that ran out of text says nothing about longer ones.
        c.update(5, 5);
        assert_eq!(c.get(), 31);
        c.update(31, 9);
        assert_eq!(c.get(), 10);
        c.update(10, 0);
        assert_eq!(c.get(), 3);
    }
}
