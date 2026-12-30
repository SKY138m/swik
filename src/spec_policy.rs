//! Drafting decisions of the Nano speculative loop that need no GPU: how long
//! a draft gets and which earlier text it copies.

use std::ops::Range;

/// Where a copy comes from: the token history, or one of the prepared files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopySource {
    pub file: Option<usize>,
    pub range: Range<usize>,
}

/// Number of equal tokens before the ends of `a` and `b`, up to `max`.
pub fn common_tail(a: &[usize], b: &[usize], max: usize) -> usize {
    a.iter()
        .rev()
        .zip(b.iter().rev())
        .take(max)
        .take_while(|(x, y)| x == y)
        .count()
}

/// The place in `files` after the longest text that also ends `hist`, if that
/// text has more than `known` tokens and at least `key_len`.
pub fn find_in_files(
    hist: &[usize],
    files: &[Vec<usize>],
    known: usize,
    key_len: usize,
    min_draft: usize,
    max_draft: usize,
) -> Option<CopySource> {
    const LONGEST: usize = 64;
    let (&end, _) = hist.split_last()?;
    let mut best = (known.max(key_len.max(1) - 1), None);
    for (i, file) in files.iter().enumerate() {
        for next in 1..(file.len() + 1).saturating_sub(min_draft) {
            if file[next - 1] != end {
                continue;
            }
            let len = common_tail(&file[..next], hist, LONGEST);
            if len > best.0 {
                best = (len, Some((i, next)));
            }
        }
    }
    let (i, next) = best.1?;
    Some(CopySource {
        file: Some(i),
        range: next..(next + max_draft).min(files[i].len()),
    })
}

/// Earlier text that followed the latest place where the last `key_len`
/// tokens of `hist` + `drafts` stand, in the history or else in a file.  At
/// least two tokens are returned.
pub fn copy_after_drafts(
    hist: &[usize],
    files: &[Vec<usize>],
    drafts: &[u32],
    key_len: usize,
    max: usize,
) -> Option<Vec<u32>> {
    const MIN: usize = 2;
    if max < MIN || hist.len() + drafts.len() < key_len {
        return None;
    }
    let from_hist = key_len.saturating_sub(drafts.len());
    let mut key = hist[hist.len() - from_hist..].to_vec();
    key.extend(
        drafts[drafts.len() - (key_len - from_hist)..]
            .iter()
            .map(|&t| t as usize),
    );
    std::iter::once(hist)
        .chain(files.iter().map(Vec::as_slice))
        .find_map(|text| {
            let next = (key_len..=text.len().checked_sub(MIN)?)
                .rev()
                .find(|&next| text[next - key_len..next] == key[..])?;
            Some(&text[next..(next + max).min(text.len())])
        })?
        .iter()
        .map(|&t| u32::try_from(t).ok())
        .collect()
}

/// Rows of the output head that a draft step scores.  Token ids follow how
/// common a token is, so the first half holds nearly all tokens of code; text
/// that uses the other half gets the whole head.  A draft missing from the
/// scored part only costs acceptance.
pub fn draft_head_rows(hist: &[usize], n_vocab: usize) -> usize {
    const SHORT: usize = 131_072;
    const RECENT: usize = 256;
    let recent = &hist[hist.len().saturating_sub(RECENT)..];
    let rare = recent.iter().filter(|&&t| t >= SHORT).count();
    if recent.is_empty() || 50 * rare > recent.len() {
        n_vocab
    } else {
        SHORT.min(n_vocab)
    }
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
/// draft step costs, and what one more verified token and one more missing
/// expert cost.  Misses are those expected from the last use of a token.
#[derive(Clone, Debug)]
pub struct WidthPolicy {
    /// (accepted, seen) per margin range, starting from a cautious guess: for
    /// the first draft, made from a target hidden state, and for later ones,
    /// made from the draft's own.
    accept: [[(f64, f64); Self::EDGES.len() + 1]; 2],
    /// Seconds per draft step.
    draft_s: f64,
    /// Decayed sums of 1, x, y, xx, xy, m, mm, xm, my for verify seconds y of
    /// x tokens with m expected misses.
    fit: [f64; 9],
    rounds: usize,
}

impl Default for WidthPolicy {
    fn default() -> Self {
        const GUESS: [f64; WidthPolicy::EDGES.len() + 1] =
            [0.30, 0.42, 0.52, 0.60, 0.70, 0.80, 0.88, 0.94, 0.98];
        const WEIGHT: f64 = 8.0;
        Self {
            accept: [GUESS.map(|p| (p * WEIGHT, WEIGHT)); 2],
            draft_s: 0.0,
            fit: [0.0; 9],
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

    /// Chance that draft number `step` is accepted after all before it.
    fn chance(&self, step: usize, margin: f32) -> f64 {
        let (accepted, seen) = self.accept[step.min(1)][Self::range(margin)];
        accepted / seen
    }

    /// Record a round that verified the drafts with `margins`.  `step_s` is the
    /// time of one draft step.
    pub fn record(&mut self, margins: &[f32], accepted: usize, step_s: f64, verify_s: f64, misses: f64) {
        if margins.is_empty() {
            return;
        }
        // Tokens after the first rejection were never judged.
        for (i, &m) in margins.iter().enumerate().take(accepted + 1) {
            let cell = &mut self.accept[i.min(1)][Self::range(m)];
            cell.0 = cell.0 * Self::DECAY + f64::from(u8::from(i < accepted));
            cell.1 = cell.1 * Self::DECAY + 1.0;
        }
        self.draft_s = if self.rounds == 0 {
            step_s
        } else {
            0.9 * self.draft_s + 0.1 * step_s
        };
        let (x, y, m) = (1.0 + margins.len() as f64, verify_s, misses);
        let add = [1.0, x, y, x * x, x * y, m, m * m, x * m, m * y];
        for (sum, add) in self.fit.iter_mut().zip(add) {
            *sum = *sum * Self::DECAY + add;
        }
        self.rounds += 1;
    }

    /// Fitted verify cost in seconds: fixed, per token, per expected miss.
    fn verify_cost(&self) -> (f64, f64, f64) {
        const MISS_MAX_S: f64 = 1e-3;
        let [n, x, y, xx, xy, m, mm, xm, my] = self.fit;
        let mean = y / n;
        let (cxx, cxy) = (xx - x * x / n, xy - x * y / n);
        let (cmm, cxm, cmy) = (mm - m * m / n, xm - x * m / n, my - m * y / n);
        let det = cxx * cmm - cxm * cxm;
        // Misses mostly grow with the tokens; without enough of their own
        // variation they stay a part of the cost per token.
        let miss = if cxx > 0.5 && det > 0.05 * cxx * cmm {
            ((cmy * cxx - cxy * cxm) / det).clamp(0.0, MISS_MAX_S)
        } else {
            0.0
        };
        // Without enough spread assume a third of the mean is per-token cost.
        let slope = if cxx > 0.5 {
            (cxy - miss * cxm) / cxx
        } else {
            mean / 3.0 / (x / n)
        };
        let rest = (mean - miss * m / n).max(0.1 * mean);
        let slope = slope.clamp(0.02 * rest, rest / (x / n));
        (rest - slope * x / n, slope, miss)
    }

    /// Expected misses per token in earlier rounds.
    pub fn mean_misses(&self) -> f64 {
        self.fit[5] / self.fit[1].max(1.0)
    }

    /// Expected tokens of a round that verifies the drafts with `margins`, and
    /// the chance that all of them are accepted.
    fn expect(&self, margins: &[f32]) -> (f64, f64) {
        margins.iter().enumerate().fold((1.0, 1.0), |(tokens, reach), (i, &m)| {
            let reach = reach * self.chance(i, m);
            (tokens + reach, reach)
        })
    }

    /// Whether to draft another token after those with `margins`.  `misses`
    /// are the expected misses of the current token and of every draft.
    pub fn go_on(&self, margins: &[f32], misses: &[f64]) -> bool {
        let Some(&last) = margins.last() else {
            return true;
        };
        if self.rounds < Self::WARMUP {
            // Look a little past the fixed rule to measure longer rounds.
            return last >= if margins.len() == 1 { 1.5 } else { 2.0 };
        }
        let (tokens, reach) = self.expect(margins);
        let (fixed, per_token, per_miss) = self.verify_cost();
        let k = margins.len() as f64;
        let time = fixed + per_token * (1.0 + k) + per_miss * misses.iter().sum::<f64>() + self.draft_s * k;
        // The next token is taken to be about as certain as the last one and
        // to miss as many experts as the average token.
        let next_s = per_token + per_miss * self.mean_misses() + self.draft_s;
        reach * self.chance(margins.len(), last) * time > tokens * next_s
    }

    /// How many of the drafts with `margins` are worth verifying, at least one.
    pub fn keep(&self, margins: &[f32], misses: &[f64]) -> usize {
        let mut k = margins.len();
        if self.rounds < Self::WARMUP {
            return k;
        }
        let (fixed, per_token, per_miss) = self.verify_cost();
        let drafting = self.draft_s * k as f64;
        while k > 1 {
            let (tokens, reach) = self.expect(&margins[..k]);
            let time = fixed + drafting + per_token * k as f64 + per_miss * misses[..k].iter().sum::<f64>();
            let own = per_token + per_miss * misses.get(k).copied().unwrap_or(0.0);
            if reach * time >= (tokens - reach) * own {
                break;
            }
            k -= 1;
        }
        k
    }
}

/// Finds the rest of a copied passage after an edit.  The place where the copy
/// diverged is known, so a short match near it is enough.
#[derive(Clone, Debug, Default)]
pub struct CopyResume {
    /// File, index of the first token that was not copied, and the history
    /// length at that moment.
    diverged: Option<(Option<usize>, usize, usize)>,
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
    pub fn note(&mut self, source: CopySource, accepted: usize, history: usize) {
        self.diverged = Some((source.file, source.range.start + accepted, history));
    }

    /// Text to copy next, nearest to the old position.
    pub fn find(
        &self,
        hist: &[usize],
        files: &[Vec<usize>],
        max_draft: usize,
        min_draft: usize,
    ) -> Option<CopySource> {
        let (file, at, since) = self.diverged?;
        let n = hist.len();
        if n < Self::KEY || n - since.min(n) > Self::PATIENCE {
            return None;
        }
        let key = &hist[n - Self::KEY..];
        // The last history token is the key itself and is not a source.
        let text = match file {
            Some(i) => files.get(i)?.as_slice(),
            None => &hist[..n - 1],
        };
        let last = (at + Self::AHEAD).min(text.len().checked_sub(1 + min_draft.max(1))?);
        (at.saturating_sub(Self::BEHIND).max(Self::KEY - 1)..=last)
            .filter(|&p| &text[p + 1 - Self::KEY..=p] == key)
            .min_by_key(|&p| (p + 1).abs_diff(at))
            .map(|p| CopySource {
                file,
                range: p + 1..(p + 1 + max_draft).min(text.len()),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(file: Option<usize>, range: Range<usize>) -> CopySource {
        CopySource { file, range }
    }

    #[test]
    fn copy_resumes_after_an_edit() {
        // Source 100..160 was copied up to 110, where 110 became 7, 8.
        let source: Vec<usize> = (100..160).collect();
        for file in [None, Some(0)] {
            let files = [if file.is_some() { source.clone() } else { vec![] }];
            let mut hist = if file.is_some() { vec![1] } else { source.clone() };
            hist.extend(100..110);
            let mut r = CopyResume::default();
            assert_eq!(r.find(&hist, &files, 7, 3), None);
            r.note(at(file, 8..15), 2, hist.len());
            hist.extend([7, 8]);
            assert_eq!(r.find(&hist, &files, 7, 3), None);
            hist.extend([111, 112, 113]);
            assert_eq!(r.find(&hist, &files, 7, 3), Some(at(file, 14..21)));
            // Long after the divergence the old position no longer counts.
            hist.extend(std::iter::repeat_n(9, 100));
            hist.extend([111, 112, 113]);
            assert_eq!(r.find(&hist, &files, 7, 3), None);
        }
    }

    #[test]
    fn files_need_a_longer_match_than_the_chat() {
        let files = [vec![9, 1, 2, 3, 4, 5], vec![1, 2, 3, 6, 7, 8]];
        let hist = [9, 1, 2, 3];
        let find = |known, key, min| find_in_files(&hist, &files, known, key, min, 9);
        assert_eq!(find(0, 3, 2), Some(at(Some(0), 4..6)));
        assert_eq!(find(4, 3, 2), None);
        assert_eq!(find(0, 5, 2), None);
        // The first file ends too early for three tokens.
        assert_eq!(find(0, 3, 3), Some(at(Some(1), 3..6)));
        assert_eq!(find_in_files(&[], &files, 0, 3, 2, 9), None);
        assert_eq!(common_tail(&[1, 2, 3], &[5, 2, 3], 8), 2);
    }

    #[test]
    fn drafts_continue_with_earlier_text() {
        let hist = [1, 2, 3, 4, 5, 6, 7, 9, 9, 1, 2];
        let files = [vec![1], vec![2, 3, 8, 30, 31]];
        let copy = |drafts: &[u32], key, max| copy_after_drafts(&hist, &files, drafts, key, max);
        assert_eq!(copy(&[3, 4], 4, 3), Some(vec![5, 6, 7]));
        assert_eq!(copy(&[3, 4, 5, 6], 3, 9), Some(vec![7, 9, 9, 1, 2]));
        assert_eq!(copy(&[3, 5], 4, 3), None);
        assert_eq!(copy(&[3, 4], 4, 1), None);
        assert_eq!(copy(&[3, 8], 3, 7), Some(vec![30, 31]));
        assert_eq!(copy_after_drafts(&[1, 2], &[], &[3], 4, 3), None);
    }

    #[test]
    fn rare_tokens_bring_back_the_whole_head() {
        let mut hist = vec![200_000; 10];
        assert_eq!(draft_head_rows(&hist, 262_144), 262_144);
        hist.extend([5; 256]);
        assert_eq!(draft_head_rows(&hist, 262_144), 131_072);
        assert_eq!(draft_head_rows(&hist, 1000), 1000);
        hist.extend([140_000; 6]);
        assert_eq!(draft_head_rows(&hist, 262_144), 262_144);
        assert_eq!(draft_head_rows(&[], 262_144), 262_144);
    }

    /// Policy trained with rounds that cost `fixed` + `per` ms per token and
    /// `miss` ms per missing expert.
    fn trained(fixed: f64, per: f64, miss: f64) -> WidthPolicy {
        let mut p = WidthPolicy::default();
        for i in 0..200 {
            let k = 1 + i % 4;
            let m = (i * 7 % 11) as f64;
            let verify = |k: usize| (fixed + per * (1 + k) as f64 + miss * m) / 1e3;
            // Margin 5 is accepted 9 times in 10, margin 0.2 one time in 5.
            let ok = if i % 10 == 0 { 0 } else { k };
            p.record(&vec![5.0; k], ok, 0.002, verify(k), m);
            p.record(&[0.2], usize::from(i % 5 == 0), 0.002, verify(1), m);
        }
        p
    }

    #[test]
    fn width_follows_confidence_and_cost() {
        let cheap = trained(40.0, 3.0, 0.0);
        let (fixed, per, miss) = cheap.verify_cost();
        assert!((fixed - 0.040).abs() < 0.001 && (per - 0.003).abs() < 0.0005 && miss < 1e-5);
        assert!(cheap.go_on(&[], &[]));
        assert!(cheap.go_on(&[5.0; 5], &[0.0; 6]));
        assert!(!cheap.go_on(&[0.2], &[0.0; 2]));
        assert!(!cheap.go_on(&[5.0, 5.0, 0.2], &[0.0; 4]));
        assert_eq!(cheap.keep(&[5.0; 3], &[0.0; 4]), 3);
        // Tokens that cost as much as a whole round are not worth a guess.
        let dear = trained(1.0, 30.0, 0.0);
        assert!(!dear.go_on(&[5.0, 5.0], &[0.0; 3]));
    }

    #[test]
    fn first_and_later_drafts_are_judged_apart() {
        let mut p = WidthPolicy::default();
        for _ in 0..200 {
            p.record(&[2.5, 2.5], 1, 0.002, 0.02, 0.0);
        }
        assert!(p.chance(0, 2.5) > 0.95 && p.chance(1, 2.5) < 0.05);
        assert_eq!(p.chance(1, 2.5), p.chance(4, 2.5));
        assert_eq!(p.keep(&[2.5, 2.5], &[0.0; 3]), 1);
    }

    #[test]
    fn drafts_with_many_missing_experts_are_dropped() {
        let p = trained(15.0, 1.0, 0.15);
        let (fixed, per, miss) = p.verify_cost();
        assert!((fixed - 0.015).abs() < 0.001 && (per - 0.001).abs() < 0.0003);
        assert!((miss - 0.00015).abs() < 0.00002);
        // An uncertain last token is kept while its experts are there.
        assert_eq!(p.keep(&[5.0, 0.2], &[0.0; 3]), 2);
        assert_eq!(p.keep(&[5.0, 0.2], &[0.0, 0.0, 60.0]), 1);
        assert_eq!(p.keep(&[5.0, 5.0], &[0.0, 0.0, 40.0]), 2);
        assert_eq!(p.keep(&[0.2], &[0.0, 200.0]), 1);
        assert_eq!(WidthPolicy::default().keep(&[0.2, 0.2], &[0.0; 3]), 2);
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
