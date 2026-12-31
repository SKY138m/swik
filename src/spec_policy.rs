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

/// One copied continuation and the occurrence it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopyDraft {
    pub tokens: Vec<u32>,
    pub source: CopySource,
}

/// Which matching occurrences of a key have produced accepted copies.  The
/// extension picks the occurrence with the best accepted-token rate, using
/// the number of uses and the accepted count as tie-breaks.
#[derive(Clone, Debug, Default)]
pub struct CopyAcceptance {
    entries: Vec<CopyRecord>,
}

#[derive(Clone, Debug)]
struct CopyRecord {
    file: Option<usize>,
    next: usize,
    drafted: u64,
    accepted: u64,
    used: u64,
}

impl CopyAcceptance {
    const MAX_ENTRIES: usize = 1024;

    /// Note that `drafted` tokens were copied from `source`; `accepted` of
    /// them were confirmed by the target.
    pub fn record(&mut self, source: &CopySource, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let accepted = accepted.min(drafted) as u64;
        let drafted = drafted as u64;
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|e| e.file == source.file && e.next == source.range.start)
        {
            entry.drafted += drafted;
            entry.accepted += accepted;
            entry.used += 1;
            return;
        }
        if self.entries.len() >= Self::MAX_ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push(CopyRecord {
            file: source.file,
            next: source.range.start,
            drafted,
            accepted,
            used: 1,
        });
    }

    /// Prior accept rate, accepted count, and use count of an occurrence.
    fn score(&self, file: Option<usize>, next: usize) -> (f64, u64, u64) {
        match self
            .entries
            .iter()
            .find(|e| e.file == file && e.next == next)
        {
            Some(e) => (
                (e.accepted as f64 + 1.0) / (e.drafted as f64 + 2.0),
                e.accepted,
                e.used,
            ),
            None => (0.5, 0, 0),
        }
    }
}

/// Earlier text that followed the best matching occurrence of the last
/// `key_len` tokens of `hist` + `drafts`.  The caller supplies the accepted
/// copy length as `max`; among occurrences, the one with the best previous
/// acceptance rate wins, then more accepted tokens, then more uses, then the
/// history over files, then the latest position.  At least two tokens are
/// returned.
pub fn copy_after_drafts(
    hist: &[usize],
    files: &[Vec<usize>],
    drafts: &[u32],
    key_len: usize,
    max: usize,
) -> Option<Vec<u32>> {
    choose_copy_after_drafts(hist, files, drafts, key_len, max, None).map(|d| d.tokens)
}

/// Like [`copy_after_drafts`], using the measured acceptance of each
/// occurrence and returning its source.
pub fn copy_after_drafts_scored(
    hist: &[usize],
    files: &[Vec<usize>],
    drafts: &[u32],
    key_len: usize,
    max: usize,
    acceptance: &CopyAcceptance,
) -> Option<CopyDraft> {
    choose_copy_after_drafts(hist, files, drafts, key_len, max, Some(acceptance))
}

fn choose_copy_after_drafts(
    hist: &[usize],
    files: &[Vec<usize>],
    drafts: &[u32],
    key_len: usize,
    max: usize,
    acceptance: Option<&CopyAcceptance>,
) -> Option<CopyDraft> {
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
    let mut best: Option<(f64, u64, u64, usize, usize, CopyDraft)> = None;
    let texts = std::iter::once((None, hist))
        .chain(files.iter().enumerate().map(|(i, f)| (Some(i), f.as_slice())));
    for (file, text) in texts {
        let Some(last) = text.len().checked_sub(MIN) else {
            continue;
        };
        if last < key_len {
            continue;
        }
        // The history, then lower-numbered files, win an exact score tie.
        let source_rank =
            file.map_or(usize::MAX, |i| usize::MAX.saturating_sub(1 + i));
        for next in (key_len..=last).rev() {
            if text[next - key_len..next] != key[..] {
                continue;
            }
            let end = (next + max).min(text.len());
            let tokens: Option<Vec<u32>> = text[next..end]
                .iter()
                .map(|&t| u32::try_from(t).ok())
                .collect();
            let Some(tokens) = tokens else {
                continue;
            };
            let (rate, accepted, used) = acceptance
                .map(|a| a.score(file, next))
                .unwrap_or((0.5, 0, 0));
            let source = CopySource {
                file,
                range: next..end,
            };
            let candidate = CopyDraft { tokens, source };
            let better = match &best {
                Some((b_rate, b_accepted, b_used, b_rank, b_next, _)) => {
                    (rate, accepted, used, source_rank, next)
                        > (*b_rate, *b_accepted, *b_used, *b_rank, *b_next)
                }
                None => true,
            };
            if better {
                best = Some((rate, accepted, used, source_rank, next, candidate));
            }
        }
    }
    best.map(|(_, _, _, _, _, draft)| draft)
}

/// Rows of the output head that a draft step scores.  Token ids follow how
/// common a token is, so the first rows hold nearly all tokens of code and
/// prose.  Start with the smallest tier and escalate while more than 2% of the
/// recent tokens lie outside the next tier.  A small amount of rare text keeps
/// the cheap head; an empty history uses the whole head.  A draft missing from
/// the scored part only costs acceptance.
pub fn draft_head_rows(hist: &[usize], n_vocab: usize) -> usize {
    const TIERS: [usize; 3] = [32_768, 65_536, 131_072];
    const RECENT: usize = 256;
    let recent = &hist[hist.len().saturating_sub(RECENT)..];
    if recent.is_empty() {
        return n_vocab;
    }
    let outside = |tier| recent.iter().filter(|&&t| t >= tier).count();
    if 50 * outside(TIERS[2]) > recent.len() {
        return n_vocab;
    }
    if 50 * outside(TIERS[1]) > recent.len() {
        return TIERS[2].min(n_vocab);
    }
    if 50 * outside(TIERS[0]) > recent.len() {
        return TIERS[1].min(n_vocab);
    }
    TIERS[0].min(n_vocab)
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
    /// (accepted, seen) per draft position and margin range, separated for
    /// greedy and sampled verification.  A later draft is chained from the
    /// draft's own hidden state, so its acceptance differs from position 0.
    accept: [[[(f64, f64); Self::EDGES.len() + 1]; Self::POSITIONS]; 2],
    /// pooled (accepted, seen) of positions 1 and later, used as the prior for
    /// a position until it has enough observations of its own.
    pooled: [[(f64, f64); Self::EDGES.len() + 1]; 2],
    /// Seconds per draft step.
    draft_s: f64,
    /// Fixed drafting cost of one DFlash block round (zero for MTP).
    block_s: f64,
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
        let guessed = GUESS.map(|p| (p * WEIGHT, WEIGHT));
        let mut accept =
            [[[(0.0, 0.0); Self::EDGES.len() + 1]; Self::POSITIONS]; 2];
        for mode in &mut accept {
            mode[0] = guessed;
        }
        Self {
            accept,
            pooled: [guessed; 2],
            draft_s: 0.0,
            block_s: 0.0,
            fit: [0.0; 9],
            rounds: 0,
        }
    }
}

impl WidthPolicy {
    /// Upper bounds of the top-1/top-2 margin ranges.
    const EDGES: [f32; 8] = [0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.5, 9.0];
    /// Draft positions with their own acceptance tables.
    const POSITIONS: usize = 7;
    const DECAY: f64 = 0.98;
    /// Rounds measured before the cost estimate is used.
    const WARMUP: usize = 16;

    fn range(margin: f32) -> usize {
        Self::EDGES.partition_point(|&edge| margin >= edge)
    }

    /// Chance that draft number `step` is accepted after all before it.
    fn chance(&self, step: usize, margin: f32, sampled: bool) -> f64 {
        let mode = usize::from(sampled);
        let range = Self::range(margin);
        if step == 0 {
            let (accepted, seen) = self.accept[mode][0][range];
            return accepted / seen;
        }
        // Shrink a position's estimate toward the old pooled later-position
        // table until that position has its own observations.
        const POOL_WEIGHT: f64 = 8.0;
        let (accepted, seen) =
            self.accept[mode][step.min(Self::POSITIONS - 1)][range];
        let (pool_accepted, pool_seen) = self.pooled[mode][range];
        (accepted + POOL_WEIGHT * pool_accepted / pool_seen) / (seen + POOL_WEIGHT)
    }

    /// Record a round that verified the drafts with `margins`.  `step_s` is the
    /// time of one draft step.
    pub fn record(
        &mut self,
        margins: &[f32],
        accepted: usize,
        step_s: f64,
        verify_s: f64,
        misses: f64,
        sampled: bool,
    ) {
        if margins.is_empty() {
            return;
        }
        // Tokens after the first rejection were never judged.
        for (i, &m) in margins.iter().enumerate().take(accepted + 1) {
            let mode = usize::from(sampled);
            let range = Self::range(m);
            let accepted_now = f64::from(u8::from(i < accepted));
            let cell = &mut self.accept[mode][i.min(Self::POSITIONS - 1)][range];
            cell.0 = cell.0 * Self::DECAY + accepted_now;
            cell.1 = cell.1 * Self::DECAY + 1.0;
            if i >= 1 {
                let pooled = &mut self.pooled[mode][range];
                pooled.0 = pooled.0 * Self::DECAY + accepted_now;
                pooled.1 = pooled.1 * Self::DECAY + 1.0;
            }
        }
        self.draft_s = if self.rounds == 0 {
            step_s
        } else {
            0.9 * self.draft_s + 0.1 * step_s
        };
        self.block_s = 0.0;
        let (x, y, m) = (1.0 + margins.len() as f64, verify_s, misses);
        let add = [1.0, x, y, x * x, x * y, m, m * m, x * m, m * y];
        for (sum, add) in self.fit.iter_mut().zip(add) {
            *sum = *sum * Self::DECAY + add;
        }
        self.rounds += 1;
    }

    /// Record a DFlash round.  A DFlash block computes all 15 rows in one
    /// fixed pass, so an extra verified token has no extra drafting cost:
    /// the block time is a per-round constant, not a per-token cost.  The
    /// length decision therefore uses only verify and miss costs.
    pub fn record_dflash(
        &mut self,
        margins: &[f32],
        accepted: usize,
        block_s: f64,
        verify_s: f64,
        misses: f64,
    ) {
        let prev_block = self.block_s;
        self.record(margins, accepted, 0.0, verify_s, misses, false);
        self.draft_s = 0.0;
        self.block_s = if prev_block == 0.0 {
            block_s
        } else {
            0.9 * prev_block + 0.1 * block_s
        };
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
    fn expect(&self, margins: &[f32], sampled: bool) -> (f64, f64) {
        margins.iter().enumerate().fold((1.0, 1.0), |(tokens, reach), (i, &m)| {
            let reach = reach * self.chance(i, m, sampled);
            (tokens + reach, reach)
        })
    }

    /// Whether to draft another token after those with `margins`.  `misses`
    /// are the expected misses of the current token and of every draft.
    pub fn go_on(&self, margins: &[f32], misses: &[f64], sampled: bool) -> bool {
        let Some(&last) = margins.last() else {
            return true;
        };
        if self.rounds < Self::WARMUP {
            // Look a little past the fixed rule to measure longer rounds.
            return last >= if margins.len() == 1 { 1.5 } else { 2.0 };
        }
        let (tokens, reach) = self.expect(margins, sampled);
        let (fixed, per_token, per_miss) = self.verify_cost();
        let k = margins.len() as f64;
        let time = fixed
            + self.block_s
            + per_token * (1.0 + k)
            + per_miss * misses.iter().sum::<f64>()
            + self.draft_s * k;
        // The next token is taken to be about as certain as the last one and
        // to miss as many experts as the average token.
        let next_s = per_token + per_miss * self.mean_misses() + self.draft_s;
        reach * self.chance(margins.len(), last, sampled) * time > tokens * next_s
    }

    /// How many of the drafts with `margins` are worth verifying, at least one.
    pub fn keep(&self, margins: &[f32], misses: &[f64], sampled: bool) -> usize {
        let mut k = margins.len();
        if self.rounds < Self::WARMUP {
            return k;
        }
        let (fixed, per_token, per_miss) = self.verify_cost();
        let drafting = self.draft_s * k as f64;
        while k > 1 {
            let (tokens, reach) = self.expect(&margins[..k], sampled);
            let time = fixed
                + self.block_s
                + drafting
                + per_token * k as f64
                + per_miss * misses[..k].iter().sum::<f64>();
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
    fn head_rows_escalate_with_rare_tokens() {
        let mut hist = vec![5usize; 256];
        assert_eq!(draft_head_rows(&hist, 262_144), 32_768);
        hist[..6].fill(40_000);
        assert_eq!(draft_head_rows(&hist, 262_144), 65_536);
        hist[..6].fill(70_000);
        assert_eq!(draft_head_rows(&hist, 262_144), 131_072);
        hist[..6].fill(140_000);
        assert_eq!(draft_head_rows(&hist, 262_144), 262_144);
        // Less than 2% of the recent tokens outside a tier keep the cheaper
        // head, and a small vocabulary clamps the chosen tier.
        let mut few = vec![5usize; 256];
        few[0] = 140_000;
        assert_eq!(draft_head_rows(&few, 262_144), 32_768);
        assert_eq!(draft_head_rows(&[5; 256], 1000), 1000);
        assert_eq!(draft_head_rows(&[], 262_144), 262_144);
    }

    #[test]
    fn copies_choose_the_best_accepting_occurrence() {
        let hist = [1usize, 2, 3, 4, 5, 10, 11, 1, 2, 3, 4, 5, 20, 21];
        let drafts = [3u32, 4, 5];
        let latest = CopySource {
            file: None,
            range: 12..14,
        };
        let earlier = CopySource {
            file: None,
            range: 5..7,
        };
        let mut acceptance = CopyAcceptance::default();
        let first = copy_after_drafts_scored(&hist, &[], &drafts, 3, 2, &acceptance).unwrap();
        assert_eq!(first.tokens, [20, 21]);
        assert_eq!(first.source, latest);
        acceptance.record(&earlier, 2, 2);
        acceptance.record(&latest, 2, 1);
        let chosen = copy_after_drafts_scored(&hist, &[], &drafts, 3, 2, &acceptance).unwrap();
        assert_eq!(chosen.tokens, [10, 11]);
        assert_eq!(chosen.source, earlier);
        // The pure helper keeps the latest-occurrence default.
        assert_eq!(copy_after_drafts(&hist, &[], &drafts, 3, 2), Some(vec![20, 21]));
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
            p.record(&vec![5.0; k], ok, 0.002, verify(k), m, false);
            p.record(&[0.2], usize::from(i % 5 == 0), 0.002, verify(1), m, false);
        }
        p
    }

    #[test]
    fn width_follows_confidence_and_cost() {
        let cheap = trained(40.0, 3.0, 0.0);
        let (fixed, per, miss) = cheap.verify_cost();
        assert!((fixed - 0.040).abs() < 0.001 && (per - 0.003).abs() < 0.0005 && miss < 1e-5);
        assert!(cheap.go_on(&[], &[], false));
        assert!(cheap.go_on(&[5.0; 5], &[0.0; 6], false));
        assert!(!cheap.go_on(&[0.2], &[0.0; 2], false));
        assert!(!cheap.go_on(&[5.0, 5.0, 0.2], &[0.0; 4], false));
        assert_eq!(cheap.keep(&[5.0; 3], &[0.0; 4], false), 3);
        // Tokens that cost as much as a whole round are not worth a guess.
        let dear = trained(1.0, 30.0, 0.0);
        assert!(!dear.go_on(&[5.0, 5.0], &[0.0; 3], false));
    }

    #[test]
    fn draft_positions_and_sampling_modes_are_judged_apart() {
        let mut p = WidthPolicy::default();
        for _ in 0..200 {
            p.record(&[2.5, 2.5], 1, 0.002, 0.02, 0.0, false);
        }
        assert!(p.chance(0, 2.5, false) > 0.95 && p.chance(1, 2.5, false) < 0.05);
        // Positions 2..6 have no observations yet and shrink toward the
        // pooled later-position estimate.
        assert!(p.chance(2, 2.5, false) < 0.2);
        assert_eq!(p.chance(2, 2.5, false), p.chance(6, 2.5, false));
        assert!(p.chance(1, 2.5, true) > 0.6);
        assert_eq!(p.keep(&[2.5, 2.5], &[0.0; 3], false), 1);
        // Position 2 learns from its own accepted rounds while position 3,
        // which was rejected in those rounds, stays low.
        for _ in 0..200 {
            p.record(&[2.5; 4], 3, 0.002, 0.02, 0.0, false);
        }
        assert!(p.chance(2, 2.5, false) > 0.8);
        assert!(p.chance(3, 2.5, false) < 0.2);
    }

    #[test]
    fn drafts_with_many_missing_experts_are_dropped() {
        let p = trained(15.0, 1.0, 0.15);
        let (fixed, per, miss) = p.verify_cost();
        assert!((fixed - 0.015).abs() < 0.001 && (per - 0.001).abs() < 0.0003);
        assert!((miss - 0.00015).abs() < 0.00002);
        // An uncertain last token is kept while its experts are there.
        assert_eq!(p.keep(&[5.0, 0.2], &[0.0; 3], false), 2);
        assert_eq!(p.keep(&[5.0, 0.2], &[0.0, 0.0, 60.0], false), 1);
        assert_eq!(p.keep(&[5.0, 5.0], &[0.0, 0.0, 40.0], false), 2);
        assert_eq!(p.keep(&[0.2], &[0.0, 200.0], false), 1);
        assert_eq!(WidthPolicy::default().keep(&[0.2, 0.2], &[0.0; 3], false), 2);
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
