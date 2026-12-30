//! Switches of the optional Nano drafting ideas, shared by the command lines
//! of `nano_run` and `swik serve`.  Every idea is off by default so that each
//! one can be measured alone.

/// Usage lines shared by both programs.
pub const SPEC_USAGE: &str = "\
       --mtp-long-copy <N>         Copy up to N tokens (4..31) per round while text repeats\n\
       --mtp-batch-kv              Fill the draft KV for all kept tokens in one GPU pass\n\
       --mtp-copy-resume           Continue a copied passage after a small edit in it\n\
       --mtp-extend <N>            Lengthen an MTP draft with earlier text once N tokens match (3..16)";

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
}

fn number(flag: &str, raw: &str, min: usize, max: usize) -> Result<usize, String> {
    raw.parse::<usize>()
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
            "--mtp-long-copy" => self.long_copy = number(flag, &value()?, 4, 31)?,
            "--mtp-batch-kv" => self.batch_kv = true,
            "--mtp-copy-resume" => self.copy_resume = true,
            "--mtp-extend" => self.extend = number(flag, &value()?, 3, 16)?,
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
    fn switches_combine() {
        let o = parse(&["--mtp-batch-kv", "--mtp-long-copy", "15"]).unwrap();
        assert!(o.batch_kv && o.long_copy == 15);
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
