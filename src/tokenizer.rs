//! GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
//!
//! Uses `tokenizer.ggml.model = "gpt2"`: Llama-3 style pre-tokenization with the
//! GPT-2 byte-to-unicode mapping.

use std::collections::HashMap;

use crate::gguf::GgufFile;

pub struct Tokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, usize>,
    pub merges: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, usize)>,
    pub bos_id: Option<usize>,
    pub eos_id: Option<usize>,
    pub eot_id: Option<usize>,
    pub add_bos: bool,
    pub pre_type: String,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab = gguf.get_string_array("tokenizer.ggml.tokens")?;
        let merges_raw = gguf.get_string_array("tokenizer.ggml.merges")?;
        let token_types: Vec<u32> = gguf
            .get_u32_array("tokenizer.ggml.token_type")
            .unwrap_or_else(|_| vec![1; vocab.len()]);

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_tokens = Vec::new();
        for (id, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), id);
            // GGML token types: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED
            let tt = token_types.get(id).copied().unwrap_or(1);
            if (tt == 3 || tt == 4) && !tok.is_empty() {
                special_tokens.push((tok.clone(), id));
            }
        }
        // Longest special token first so greedy prefix match is unambiguous.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, line) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let bos_id = gguf.get_usize("tokenizer.ggml.bos_token_id").ok();
        let eos_id = gguf.get_usize("tokenizer.ggml.eos_token_id").ok();
        let eot_id = gguf.get_usize("tokenizer.ggml.eot_token_id").ok();
        let add_bos = gguf.get_bool_or("tokenizer.ggml.add_bos_token", false);
        let pre_type = gguf
            .metadata
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string();

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            special_tokens,
            bos_id,
            eos_id,
            eot_id,
            add_bos,
            pre_type,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Construct a tokenizer directly from in-memory tables (used by CPU-only
    /// fake-model tests and server unit tests without loading a GGUF file).
    pub fn from_parts(
        vocab: Vec<String>,
        merges_raw: Vec<String>,
        special_ids: &[usize],
        bos_id: Option<usize>,
        eos_id: Option<usize>,
        eot_id: Option<usize>,
        add_bos: bool,
        pre_type: &str,
    ) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut is_special = vec![false; vocab.len()];
        for &id in special_ids {
            if id < is_special.len() {
                is_special[id] = true;
            }
        }
        let mut special_tokens = Vec::new();
        for (id, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), id);
            if is_special[id] && !tok.is_empty() {
                special_tokens.push((tok.clone(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, line) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        Self {
            vocab,
            token_to_id,
            merges,
            special_tokens,
            bos_id,
            eos_id,
            eot_id,
            add_bos,
            pre_type: pre_type.to_string(),
            byte_to_char,
            char_to_byte,
        }
    }

    pub fn is_stop_token(&self, id: usize) -> bool {
        self.eos_id == Some(id) || self.eot_id == Some(id)
    }

    /// Format a user prompt with Glimmer 1.5's chat template (matching GGUF `tokenizer.chat_template`).
    pub fn format_glimmer_chat(user_prompt: &str, system_prompt: Option<&str>, reasoning: u32) -> String {
        let esc = |s: &str| s.replace("<|", "< |");
        let mut out = String::with_capacity(user_prompt.len() + 640);
        out.push_str("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n");
        if let Some(sys) = system_prompt {
            if !sys.is_empty() {
                out.push_str(&esc(sys));
                out.push_str("\n\n");
            }
        }
        out.push_str(&format!("Reasoning strength: {reasoning}.\n\n"));
        out.push_str(
            "\
Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>",
        );
        out.push_str(&esc(user_prompt));
        out.push_str("<|eot|><|start|>assistant");
        out
    }

    /// Encode UTF-8 text into token IDs. Text that spells a special token
    /// becomes that token, so use [`Self::encode_text`] for untrusted text.
    pub fn encode(&self, text: &str, add_bos_override: Option<bool>) -> Vec<usize> {
        let mut out = Vec::new();
        let should_add_bos = add_bos_override.unwrap_or(self.add_bos);
        if should_add_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }

        // Split around special/control tokens first.
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, usize)> = None; // (pos, len, id)
            for (stok, sid) in &self.special_tokens {
                if let Some(pos) = rest.find(stok.as_str()) {
                    let replace = match earliest {
                        None => true,
                        Some((epos, elen, _)) => pos < epos || (pos == epos && stok.len() > elen),
                    };
                    if replace {
                        earliest = Some((pos, stok.len(), *sid));
                        if pos == 0 {
                            break;
                        }
                    }
                }
            }

            match earliest {
                Some((pos, len, sid)) => {
                    if pos > 0 {
                        self.encode_ordinary(&rest[..pos], &mut out);
                    }
                    out.push(sid);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_ordinary(rest, &mut out);
                    break;
                }
            }
        }

        out
    }

    /// Encode text without special tokens: a spelled-out `</s>` stays text.
    pub fn encode_text(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        self.encode_ordinary(text, &mut out);
        out
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<usize>) {
        let attach_contraction = matches!(self.pre_type.as_str(), "inkling2" | "llama4" | "o200k");
        for piece in pretokenize_bpe(text, attach_contraction) {
            let encoded: String = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize])
                .collect();

            // `lfm2` sets `ignore_merges = true`: if the whole piece exists in vocab, use it directly.
            if self.pre_type == "lfm2" {
                if let Some(&id) = self.token_to_id.get(&encoded) {
                    out.push(id);
                    continue;
                }
            }

            let mut symbols: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
            bpe_merge(&mut symbols, &self.merges);

            for sym in symbols {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                } else {
                    // Fallback byte-by-byte if an unknown sequence occurs.
                    for ch in sym.chars() {
                        let s = ch.to_string();
                        if let Some(&id) = self.token_to_id.get(&s) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// Decode a single token ID into raw bytes (exact GPT-2 inverse byte mapping).
    pub fn decode_token_bytes(&self, id: usize) -> Vec<u8> {
        let Some(tok) = self.vocab.get(id) else {
            return Vec::new();
        };
        // Control/special tokens are rendered literally.
        for (stok, sid) in &self.special_tokens {
            if *sid == id {
                return stok.as_bytes().to_vec();
            }
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        bytes
    }

    /// Decode a sequence of token IDs into a UTF-8 string.
    #[allow(dead_code)]
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Classic BPE merge loop: repeatedly merge the adjacent pair with the lowest rank.
fn bpe_merge(symbols: &mut Vec<String>, merges: &HashMap<(String, String), usize>) {
    while symbols.len() >= 2 {
        let mut best_rank = usize::MAX;
        let mut best_idx = None;
        for i in 0..symbols.len() - 1 {
            if let Some(&rank) = merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                if rank < best_rank {
                    best_rank = rank;
                    best_idx = Some(i);
                }
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
        symbols[idx] = merged;
        symbols.remove(idx + 1);
    }
}

/// Llama-3 / LFM2 (`attach_contraction = false`) and Llama-4 / Glimmer `inkling2`
/// (`attach_contraction = true`, attaches `(?i:'s|'t|'re|'ve|'m|'ll|'d)` to the preceding word).
fn pretokenize_bpe(text: &str, attach_contraction: bool) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let n = text.len();
    let mut i = 0;

    while i < n {
        let rem = &text[i..];

        // 1. Standalone English contractions (Llama-3 / LFM2 only)
        if !attach_contraction {
            if let Some(len) = match_contraction(rem) {
                pieces.push(&text[i..i + len]);
                i += len;
                continue;
            }
        }

        let mut chars = rem.char_indices();
        let (_, c0) = chars.next().unwrap();

        // 2. Optional non-(\r,\n,letter,number) followed by 1+ letters (+ optional contraction for inkling2)
        if c0.is_alphabetic() {
            let mut end = c0.len_utf8();
            for (idx, c) in rem[end..].char_indices() {
                if !c.is_alphabetic() {
                    end += idx;
                    break;
                }
                if end + idx + c.len_utf8() == rem.len() {
                    end = rem.len();
                }
            }
            if rem[end..].chars().next().is_some_and(|c| c.is_alphabetic()) {
                end = rem.len();
            }
            if attach_contraction {
                if let Some(clen) = match_contraction(&rem[end..]) {
                    end += clen;
                }
            }
            pieces.push(&text[i..i + end]);
            i += end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !c0.is_numeric() {
            if let Some((_, c1)) = chars.clone().next() {
                if c1.is_alphabetic() {
                    let mut end = c0.len_utf8() + c1.len_utf8();
                    for (idx, c) in rem[end..].char_indices() {
                        if !c.is_alphabetic() {
                            end += idx;
                            break;
                        }
                        if end + idx + c.len_utf8() == rem.len() {
                            end = rem.len();
                        }
                    }
                    if rem[end..].chars().next().is_some_and(|c| c.is_alphabetic()) {
                        end = rem.len();
                    }
                    if attach_contraction {
                        if let Some(clen) = match_contraction(&rem[end..]) {
                            end += clen;
                        }
                    }
                    pieces.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
            }
        }

        // 3. Numbers: 1 to 3 digits
        if c0.is_numeric() {
            let mut end = c0.len_utf8();
            let mut count = 1;
            for (idx, c) in rem[end..].char_indices() {
                if count >= 3 || !c.is_numeric() {
                    end += idx;
                    break;
                }
                count += 1;
                if end + idx + c.len_utf8() == rem.len() {
                    end = rem.len();
                }
            }
            pieces.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 4. Optional single space + 1+ punctuation/symbols + trailing [\r\n]*
        let punct_start = if c0 == ' ' {
            rem[1..].chars().next().is_some_and(|c| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric())
        } else {
            !c0.is_whitespace() && !c0.is_alphabetic() && !c0.is_numeric()
        };
        if punct_start {
            let mut end = if c0 == ' ' { 1 } else { 0 };
            for (idx, c) in rem[end..].char_indices() {
                if c.is_whitespace() || c.is_alphabetic() || c.is_numeric() {
                    end += idx;
                    break;
                }
                if end + idx + c.len_utf8() == rem.len() {
                    end = rem.len();
                }
            }
            while end < rem.len() && (bytes[i + end] == b'\r' || bytes[i + end] == b'\n') {
                end += 1;
            }
            pieces.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 5. Whitespace runs: `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`
        if c0.is_whitespace() {
            let mut end = 0;
            let mut last_nl_end = None;
            for (idx, c) in rem.char_indices() {
                if !c.is_whitespace() {
                    break;
                }
                end = idx + c.len_utf8();
                if c == '\r' || c == '\n' {
                    last_nl_end = Some(end);
                }
            }
            if let Some(nl_end) = last_nl_end {
                pieces.push(&text[i..i + nl_end]);
                i += nl_end;
            } else if end < rem.len() && end > c0.len_utf8() {
                // `\s+(?!\S)`: leave the last whitespace char for the next token
                let mut prev_end = 0;
                for (idx, _) in rem[..end].char_indices() {
                    prev_end = idx;
                }
                let take = if prev_end > 0 { prev_end } else { end };
                pieces.push(&text[i..i + take]);
                i += take;
            } else {
                pieces.push(&text[i..i + end]);
                i += end;
            }
            continue;
        }

        // Fallback: single char
        let len = c0.len_utf8();
        pieces.push(&text[i..i + len]);
        i += len;
    }

    pieces
}

fn match_contraction(s: &str) -> Option<usize> {
    if !s.starts_with('\'') {
        return None;
    }
    let b = s.as_bytes();
    if b.len() >= 3 {
        let two = [b[1].to_ascii_lowercase(), b[2].to_ascii_lowercase()];
        if matches!(&two, b"re" | b"ve" | b"ll") {
            return Some(3);
        }
    }
    if b.len() >= 2 {
        let one = b[1].to_ascii_lowercase();
        if matches!(one, b's' | b't' | b'm' | b'd') {
            return Some(2);
        }
    }
    None
}

/// Standard OpenAI GPT-2 byte-to-Unicode bijection.
fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0..256usize {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        byte_to_char[b] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}
