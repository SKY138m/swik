//! Switches of the optional Nano drafting ideas, shared by the command lines
//! of `nano_run` and `swik serve`.  Every idea is off by default so that each
//! one can be measured alone.

/// Usage lines shared by both programs.
pub const SPEC_USAGE: &str = "\
       --mtp-long-copy <N>         Copy up to N tokens (4..31) per round while text repeats\n\
       --mtp-batch-kv              Fill the draft KV for all kept tokens in one GPU pass";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpecOptions {
    /// Longest suffix draft; 0 keeps the MTP draft width.
    pub long_copy: usize,
    /// Fill the draft KV in batches instead of token by token.
    pub batch_kv: bool,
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
