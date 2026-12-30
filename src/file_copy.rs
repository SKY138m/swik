//! Copy sources that an answer can repeat although the chat does not hold them
//! token for token: files that an agent read with line numbers, and text that
//! the answer writes into the JSON arguments of a tool call.

use std::collections::{HashMap, HashSet};

use crate::tokenizer::Tokenizer;

/// Longest text prepared per prompt; the latest passages win.
const MAX_BYTES: usize = 512 << 10;
/// Numbered lines in a row that make a file listing, and lines that make a
/// passage worth a JSON form.
const MIN_LINES: usize = 3;

/// Prepares the copy sources of prompts.  Passages of the last prompt are
/// remembered because every turn of an agent repeats the earlier ones.
#[derive(Default)]
pub struct FileCopies {
    known: HashMap<String, Vec<usize>>,
}

impl FileCopies {
    /// Token sequences prepared from `prompt`, the latest passage first.
    pub fn prepare(&mut self, prompt: &[usize], tokenizer: &Tokenizer) -> Vec<Vec<usize>> {
        let special: HashSet<usize> = tokenizer.special_tokens.iter().map(|(_, id)| *id).collect();
        let mut texts = Vec::new();
        let mut left = MAX_BYTES;
        for part in prompt.rsplit(|id| special.contains(id)) {
            let bytes: Vec<u8> = part
                .iter()
                .flat_map(|&id| tokenizer.decode_token_bytes(id))
                .collect();
            for text in sources(&String::from_utf8_lossy(&bytes)) {
                if text.len() > left {
                    continue;
                }
                left -= text.len();
                texts.push(text);
            }
        }
        let mut known = HashMap::with_capacity(texts.len());
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            if known.contains_key(&text) {
                continue;
            }
            let ids = match self.known.remove(&text) {
                Some(ids) => ids,
                None => tokenizer.encode_text(&text),
            };
            out.push(ids.clone());
            known.insert(text, ids);
        }
        self.known = known;
        out
    }
}

/// The forms in which an answer may repeat `text`, except `text` itself.
fn sources(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let files = numbered_files(text);
    for file in &files {
        out.push(file.clone());
        out.push(json_form(file));
    }
    if files.is_empty() && text.lines().count() >= MIN_LINES {
        out.push(json_form(text));
    }
    out
}

/// Content of a JSON string that holds `text`.
fn json_form(text: &str) -> String {
    let quoted = serde_json::Value::from(text).to_string();
    quoted[1..quoted.len() - 1].to_string()
}

/// Split `12: code`, `12| code`, `12<tab>code` or `12→code`.
fn numbered_line(line: &str) -> Option<(u64, char, &str)> {
    let line = line.trim_start_matches(' ');
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    let number = line[..digits].parse().ok()?;
    let mark = line[digits..].chars().next()?;
    matches!(mark, ':' | '|' | '\t' | '→')
        .then(|| (number, mark, &line[digits + mark.len_utf8()..]))
}

/// Files listed in `text` with consecutive line numbers, without the numbers.
fn numbered_files(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut run: Vec<&str> = Vec::new();
    let mut last: Option<(u64, char)> = None;
    let mut finish = |run: &mut Vec<&str>, mark: Option<(u64, char)>| {
        if run.len() >= MIN_LINES {
            // `12: code` has one space after the mark on every line with text.
            let spaced = matches!(mark, Some((_, ':' | '|')))
                && run.iter().all(|l| l.is_empty() || l.starts_with(' '));
            let lines: Vec<&str> = run
                .iter()
                .map(|l| if spaced { l.strip_prefix(' ').unwrap_or(l) } else { l })
                .collect();
            out.push(lines.join("\n") + "\n");
        }
        run.clear();
    };
    for line in text.lines() {
        let found = numbered_line(line);
        let follows = matches!((found, last), (Some((n, m, _)), Some((p, q))) if n == p + 1 && m == q);
        if !follows {
            finish(&mut run, last);
        }
        last = found.map(|(n, m, rest)| {
            run.push(rest);
            (n, m)
        });
    }
    finish(&mut run, last);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_numbers_are_removed() {
        let text = "Read:\n   9\tfn a() {\n  10\t    b();\n  11\t}\nend\n1: x\n2:\n3:   y\n7: z\n";
        assert_eq!(numbered_files(text), ["fn a() {\n    b();\n}\n", "x\n\n  y\n"]);
        assert_eq!(numbered_files("00001| a\n00002| b\n00003| c"), ["a\nb\nc\n"]);
        assert_eq!(numbered_files("1→a\n2→ b\n3→c"), ["a\n b\nc\n"]);
        assert!(numbered_files("1: a\n2| b\n3: c\n10:30\n10:31\n").is_empty());
    }

    #[test]
    fn passages_get_a_json_form() {
        assert_eq!(sources("a \"b\"\n\tc\nd"), ["a \\\"b\\\"\\n\\tc\\nd"]);
        assert!(sources("one line").is_empty());
        assert_eq!(sources("1: a\n2: b\n3: c"), ["a\nb\nc\n", "a\\nb\\nc\\n"]);
    }

    #[test]
    fn prompts_are_prepared_between_special_tokens() {
        let mut vocab: Vec<String> = ["1", ":", "a", "Ċ", "2", "3", "b", "<s>", "\\", "n"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        vocab.push("c".into());
        let t = Tokenizer::from_parts(vocab, vec![], &[7], None, None, None, false, "tekken");
        let prompt = [7, 0, 1, 2, 3, 4, 1, 6, 3, 5, 1, 10, 7, 2];
        let mut f = FileCopies::default();
        let out = f.prepare(&prompt, &t);
        assert_eq!(out, [vec![2, 3, 6, 3, 10, 3], vec![2, 8, 9, 6, 8, 9, 10, 8, 9]]);
        assert_eq!(f.known.len(), 2);
        assert_eq!(f.prepare(&prompt, &t), out);
        assert!(f.prepare(&[2, 3], &t).is_empty() && f.known.is_empty());
    }
}
