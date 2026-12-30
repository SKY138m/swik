//! Streaming and batch output parser for Mistral 5 Nano (NemoChonk).
//!
//! Splits raw generated token bytes into:
//! - `Reasoning`: text inside `[THINK]...[/THINK]`
//! - `Content`: user-visible answer text
//! - `ToolCallStart` / `ToolCallArgs`: structured tool calls from
//!   - Format 1 (GGUF template primary): `[TOOL_CALLS]<name>[ARGS]<json>`
//!     (with optional `[CALL_ID]<id>` before `[ARGS]`)
//!   - Format 2 (compact): `[TOOL_CALLS]<name>{...}`
//!   - Format 3 (JSON array): `[TOOL_CALLS][{"name": ..., "arguments": ...}]`
//!
//! Control tags are recognized by token id ([`ControlTokenIds`]), never by
//! their spelling: a model that writes `</s>` or `[ARGS]` inside a string emits
//! ordinary text tokens, and those stay text.
//!
//! Also handles incremental UTF-8 assembly across split BPE tokens, custom
//! `stop` sequences without leaking stop strings, and structured diagnostics
//! for malformed or truncated tool calls.

use serde_json::Value;

use crate::tokenizer::Tokenizer;

/// Control tokens that structure Nano's output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlTag {
    ThinkOpen,
    ThinkClose,
    ToolCalls,
    Args,
    CallId,
    Eos,
    Bos,
}

impl ControlTag {
    const ALL: [Self; 7] = [
        Self::ThinkOpen,
        Self::ThinkClose,
        Self::ToolCalls,
        Self::Args,
        Self::CallId,
        Self::Eos,
        Self::Bos,
    ];

    /// Vocabulary entry of the token, which is also how it decodes.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ThinkOpen => "[THINK]",
            Self::ThinkClose => "[/THINK]",
            Self::ToolCalls => "[TOOL_CALLS]",
            Self::Args => "[ARGS]",
            Self::CallId => "[CALL_ID]",
            Self::Eos => "</s>",
            Self::Bos => "<s>",
        }
    }
}

/// Token ids of the [`ControlTag`]s in one model's vocabulary.
#[derive(Clone, Debug, Default)]
pub struct ControlTokenIds(Vec<(usize, ControlTag)>);

impl ControlTokenIds {
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        Self(
            ControlTag::ALL
                .into_iter()
                .filter_map(|tag| Some((*tokenizer.token_to_id.get(tag.as_str())?, tag)))
                .collect(),
        )
    }

    pub fn tag(&self, token_id: usize) -> Option<ControlTag> {
        self.0
            .iter()
            .find(|(id, _)| *id == token_id)
            .map(|(_, tag)| *tag)
    }
}

/// Incremental UTF-8 byte assembler so multi-byte characters split across
/// tokens (e.g. Korean or emoji) never emit replacement characters mid-stream.
#[derive(Default, Debug)]
struct Utf8Assembler {
    pending: Vec<u8>,
}

impl Utf8Assembler {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let s = std::str::from_utf8(&self.pending[..valid_up_to])
                            .expect("valid_up_to is valid UTF-8");
                        out.push_str(s);
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(bad_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..bad_len);
                    } else {
                        // Incomplete trailing multi-byte sequence; wait for next token.
                        break;
                    }
                }
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Incremental delta emitted by [`NanoOutputParser`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedDelta {
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgs {
        index: usize,
        delta: String,
    },
}

/// Tool call collected during a generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Why a tool call payload failed validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MalformedReason {
    EmptyToolName,
    MissingArgs,
    InvalidJson(String),
    TruncatedToolCall,
    InvalidArrayPayload(String),
}

/// Diagnostic record for a malformed tool call (never causes a crash).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MalformedToolCall {
    /// Position among the announced calls (the next free one if this call had
    /// no usable name and was never announced).
    pub index: usize,
    pub raw: String,
    pub reason: MalformedReason,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Normal,
    Thinking,
    ToolHeader,
    ToolCallId,
    ToolArgs,
    ToolJsonArray,
}

/// Streaming parser for Mistral 5 Nano generated token bytes.
pub struct NanoOutputParser {
    control: ControlTokenIds,
    utf8: Utf8Assembler,
    state: State,
    stop_sequences: Vec<String>,
    stop_matched: Option<String>,
    id_prefix: String,
    pending_name: String,
    pending_call_id: Option<String>,
    json_array_buf: String,
    announced_calls: Vec<ParsedToolCall>,
    completed_calls: Vec<ParsedToolCall>,
    malformed_calls: Vec<MalformedToolCall>,
    /// Accumulates content bytes for stop-sequence matching across chunks.
    content_holdback: String,
    max_stop_len: usize,
}

impl NanoOutputParser {
    pub fn new(
        control: ControlTokenIds,
        id_prefix: impl Into<String>,
        stop_sequences: Vec<String>,
    ) -> Self {
        let stop_sequences: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_stop_len = stop_sequences.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            control,
            utf8: Utf8Assembler::default(),
            state: State::Normal,
            stop_sequences,
            stop_matched: None,
            id_prefix: id_prefix.into(),
            pending_name: String::new(),
            pending_call_id: None,
            json_array_buf: String::new(),
            announced_calls: Vec::new(),
            completed_calls: Vec::new(),
            malformed_calls: Vec::new(),
            content_holdback: String::new(),
            max_stop_len,
        }
    }

    /// Feed one generated token and its decoded bytes.
    pub fn push_token(&mut self, token_id: usize, bytes: &[u8]) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        if self.stop_matched.is_some() {
            return out;
        }
        if let Some(tag) = self.control.tag(token_id) {
            let tail = self.utf8.finish();
            self.push_text(&tail, &mut out);
            if self.stop_matched.is_none() {
                self.push_control(tag, &mut out);
            }
        } else {
            let text = self.utf8.push(bytes);
            self.push_text(&text, &mut out);
        }
        out
    }

    /// Flush all buffered bytes and finalize any in-flight tool call.
    ///
    /// `cut_off` says that the token limit ended the output rather than the
    /// model, so a tool call still being written is incomplete.
    pub fn finish(&mut self, cut_off: bool) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        if self.stop_matched.is_none() {
            let tail = self.utf8.finish();
            self.push_text(&tail, &mut out);
            self.flush_content_holdback(&mut out);
        }
        self.finalize_pending_tool(cut_off, &mut out);
        out
    }

    pub fn stop_matched(&self) -> Option<&str> {
        self.stop_matched.as_deref()
    }

    /// Calls that parsed cleanly.
    pub fn tool_calls(&self) -> &[ParsedToolCall] {
        &self.completed_calls
    }

    /// Every call announced with [`ParsedDelta::ToolCallStart`], in index
    /// order, including malformed ones with their arguments as generated.
    pub fn announced_tool_calls(&self) -> &[ParsedToolCall] {
        &self.announced_calls
    }

    pub fn malformed_tool_calls(&self) -> &[MalformedToolCall] {
        &self.malformed_calls
    }

    fn push_control(&mut self, tag: ControlTag, out: &mut Vec<ParsedDelta>) {
        use ControlTag as T;
        match (self.state, tag) {
            (_, T::Bos) => {}
            (State::Normal, T::ThinkOpen) => {
                self.flush_content_holdback(out);
                self.state = State::Thinking;
            }
            (State::Thinking, T::ThinkClose) => self.state = State::Normal,
            (State::Normal, T::ToolCalls) => {
                self.flush_content_holdback(out);
                self.begin_tool_header();
            }
            (State::Normal | State::Thinking, T::Eos) => {}
            (State::ToolHeader, T::CallId) => {
                self.pending_call_id = Some(String::new());
                self.state = State::ToolCallId;
            }
            (State::ToolHeader | State::ToolCallId, T::Args) => self.start_active_tool_call(out),
            (
                State::ToolHeader | State::ToolCallId | State::ToolArgs | State::ToolJsonArray,
                T::ToolCalls | T::Eos,
            ) => {
                self.finalize_pending_tool(false, out);
                if tag == T::ToolCalls {
                    self.begin_tool_header();
                }
            }
            // A tag with no meaning in this state is kept as written.
            _ => self.push_text(tag.as_str(), out),
        }
    }

    fn push_text(&mut self, text: &str, out: &mut Vec<ParsedDelta>) {
        if text.is_empty() {
            return;
        }
        match self.state {
            State::Normal => self.emit_content(text, out),
            State::Thinking => out.push(ParsedDelta::Reasoning(text.to_string())),
            State::ToolHeader => {
                self.pending_name.push_str(text);
                if self.pending_name.trim_start().starts_with('[') {
                    // Format 3: a JSON array takes the place of the name.
                    self.json_array_buf = std::mem::take(&mut self.pending_name);
                    self.state = State::ToolJsonArray;
                } else if let Some(pos) = self.pending_name.find('{') {
                    // Format 2: the arguments follow the name directly.
                    let args = self.pending_name.split_off(pos);
                    self.start_active_tool_call(out);
                    self.push_text(&args, out);
                }
            }
            State::ToolCallId => {
                if let Some(ref mut id) = self.pending_call_id {
                    id.push_str(text);
                }
            }
            State::ToolArgs => {
                if let Some(call) = self.announced_calls.last_mut() {
                    call.arguments.push_str(text);
                    out.push(ParsedDelta::ToolCallArgs {
                        index: self.announced_calls.len() - 1,
                        delta: text.to_string(),
                    });
                }
            }
            State::ToolJsonArray => self.json_array_buf.push_str(text),
        }
    }

    fn emit_content(&mut self, chunk: &str, out: &mut Vec<ParsedDelta>) {
        if chunk.is_empty() {
            return;
        }
        if self.stop_sequences.is_empty() {
            out.push(ParsedDelta::Content(chunk.to_string()));
            return;
        }

        self.content_holdback.push_str(chunk);

        // Find the earliest occurrence of any stop sequence in `content_holdback`.
        let mut best: Option<(usize, &str)> = None;
        for stop in &self.stop_sequences {
            if let Some(pos) = self.content_holdback.find(stop.as_str()) {
                let replace = match best {
                    None => true,
                    Some((bpos, bstop)) => pos < bpos || (pos == bpos && stop.len() > bstop.len()),
                };
                if replace {
                    best = Some((pos, stop.as_str()));
                }
            }
        }
        if let Some((pos, stop)) = best {
            let prefix = self.content_holdback[..pos].to_string();
            self.stop_matched = Some(stop.to_string());
            self.content_holdback.clear();
            if !prefix.is_empty() {
                out.push(ParsedDelta::Content(prefix));
            }
            return;
        }

        // Hold back only enough trailing bytes that could start a stop sequence,
        // respecting UTF-8 char boundaries.
        let keep_target = self.max_stop_len.saturating_sub(1);
        if self.content_holdback.len() > keep_target {
            let mut cut = self.content_holdback.len() - keep_target;
            while cut > 0 && !self.content_holdback.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > 0 {
                let safe = self.content_holdback[..cut].to_string();
                self.content_holdback.drain(..cut);
                out.push(ParsedDelta::Content(safe));
            }
        }
    }

    fn flush_content_holdback(&mut self, out: &mut Vec<ParsedDelta>) {
        if !self.content_holdback.is_empty() {
            let rest = std::mem::take(&mut self.content_holdback);
            out.push(ParsedDelta::Content(rest));
        }
    }

    fn begin_tool_header(&mut self) {
        self.pending_name.clear();
        self.pending_call_id = None;
        self.state = State::ToolHeader;
    }

    /// Announce the pending call and collect its arguments, or fall back to
    /// plain content when it has no name.
    fn start_active_tool_call(&mut self, out: &mut Vec<ParsedDelta>) {
        let name = std::mem::take(&mut self.pending_name).trim().to_string();
        let id = self.pending_call_id.take();
        if name.is_empty() {
            let index = self.announced_calls.len();
            self.record_malformed(index, String::new(), MalformedReason::EmptyToolName);
            self.state = State::Normal;
        } else {
            self.announce_call(id.as_deref(), name, out);
            self.state = State::ToolArgs;
        }
    }

    /// Emit [`ParsedDelta::ToolCallStart`] for a new call without arguments.
    fn announce_call(&mut self, id: Option<&str>, name: String, out: &mut Vec<ParsedDelta>) {
        let index = self.announced_calls.len();
        let id = match id.map(str::trim) {
            Some(id) if !id.is_empty() => id.to_string(),
            _ => format!("call_{}_{}", self.id_prefix, index),
        };
        out.push(ParsedDelta::ToolCallStart {
            index,
            id: id.clone(),
            name: name.clone(),
        });
        self.announced_calls.push(ParsedToolCall {
            id,
            name,
            arguments: String::new(),
        });
    }

    fn record_malformed(&mut self, index: usize, raw: String, reason: MalformedReason) {
        self.malformed_calls.push(MalformedToolCall { index, raw, reason });
    }

    fn finalize_active_call(&mut self, cut_off: bool) {
        let index = self.announced_calls.len() - 1;
        let call = &mut self.announced_calls[index];
        let trimmed = call.arguments.trim();
        if cut_off && trimmed.is_empty() {
            // Not a call without arguments: they were still to come.
            let raw = format!("{}[ARGS]", call.name);
            return self.record_malformed(index, raw, MalformedReason::TruncatedToolCall);
        }
        let normalized = if trimmed.is_empty() { "{}" } else { trimmed };
        match serde_json::from_str::<Value>(normalized) {
            Ok(_) => {
                call.arguments = normalized.to_string();
                self.completed_calls.push(call.clone());
            }
            Err(err) => {
                let reason = if looks_truncated_json(normalized) {
                    MalformedReason::TruncatedToolCall
                } else {
                    MalformedReason::InvalidJson(err.to_string())
                };
                let raw = format!("{}[ARGS]{}", call.name, call.arguments);
                self.record_malformed(index, raw, reason);
            }
        }
    }

    /// A call that ended before its arguments began. It is still announced if
    /// its name is complete, so the client can tell the model what was missing.
    fn finalize_header(&mut self, cut_off: bool, out: &mut Vec<ParsedDelta>) {
        let name = std::mem::take(&mut self.pending_name).trim().to_string();
        let id = self.pending_call_id.take();
        let index = self.announced_calls.len();
        if name.is_empty() {
            self.record_malformed(index, name, MalformedReason::EmptyToolName);
            return;
        }
        if !cut_off {
            self.announce_call(id.as_deref(), name.clone(), out);
        }
        self.record_malformed(index, name, MalformedReason::MissingArgs);
    }

    fn finalize_json_array(&mut self, out: &mut Vec<ParsedDelta>) {
        let raw = std::mem::take(&mut self.json_array_buf);
        let index = self.announced_calls.len();
        let trimmed = raw.trim();
        let items = match serde_json::from_str(trimmed) {
            Ok(Value::Array(items)) => items,
            Ok(_) => {
                let reason = MalformedReason::InvalidArrayPayload(
                    "expected JSON array after [TOOL_CALLS]".into(),
                );
                return self.record_malformed(index, raw, reason);
            }
            Err(err) => {
                let reason = if looks_truncated_json(trimmed) {
                    MalformedReason::TruncatedToolCall
                } else {
                    MalformedReason::InvalidArrayPayload(err.to_string())
                };
                return self.record_malformed(index, raw, reason);
            }
        };
        for item in items {
            let text = |key: &str| item.get(key).and_then(Value::as_str).unwrap_or("").trim();
            let index = self.announced_calls.len();
            let name = text("name").to_string();
            if name.is_empty() {
                self.record_malformed(index, item.to_string(), MalformedReason::EmptyToolName);
                continue;
            }
            let args = match item.get("arguments") {
                Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_string(),
                Some(Value::String(_)) | Some(Value::Null) | None => "{}".to_string(),
                Some(other) => other.to_string(),
            };
            self.announce_call(Some(text("id")), name, out);
            out.push(ParsedDelta::ToolCallArgs {
                index,
                delta: args.clone(),
            });
            self.announced_calls[index].arguments = args;
            self.finalize_active_call(false);
        }
    }

    fn finalize_pending_tool(&mut self, cut_off: bool, out: &mut Vec<ParsedDelta>) {
        match std::mem::replace(&mut self.state, State::Normal) {
            State::ToolArgs => self.finalize_active_call(cut_off),
            State::ToolHeader | State::ToolCallId => self.finalize_header(cut_off, out),
            State::ToolJsonArray => self.finalize_json_array(out),
            State::Thinking => self.state = State::Thinking,
            State::Normal => {}
        }
    }
}

fn looks_truncated_json(s: &str) -> bool {
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    for ch in s.chars() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else {
            match ch {
                '"' => in_str = true,
                '{' | '[' => depth += 1,
                '}' | ']' => depth -= 1,
                _ => {}
            }
        }
    }
    in_str || depth > 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::fake::build_nano_test_tokenizer;

    /// Feed `raw` through a real tokenizer (tags become control tokens) with
    /// ordinary text split into `chunk`-byte tokens.
    fn collect(raw: &str, chunk: usize, stops: Vec<String>) -> (String, String, NanoOutputParser) {
        const TEXT_ID: usize = usize::MAX;
        let tok = build_nano_test_tokenizer();
        let control = ControlTokenIds::from_tokenizer(&tok);
        let mut p = NanoOutputParser::new(control.clone(), "req1", stops);
        let mut deltas = Vec::new();
        let mut text = Vec::new();
        for id in tok.encode(raw, Some(false)) {
            let bytes = tok.decode_token_bytes(id);
            if control.tag(id).is_some() {
                deltas.extend(p.push_token(TEXT_ID, &std::mem::take(&mut text)));
                deltas.extend(p.push_token(id, &bytes));
                continue;
            }
            text.extend(bytes);
            if text.len() >= chunk {
                deltas.extend(p.push_token(TEXT_ID, &std::mem::take(&mut text)));
            }
        }
        deltas.extend(p.push_token(TEXT_ID, &text));
        deltas.extend(p.finish(false));

        let mut content = String::new();
        let mut reasoning = String::new();
        let mut streamed: Vec<(String, String)> = Vec::new();
        for d in deltas {
            match d {
                ParsedDelta::Content(s) => content.push_str(&s),
                ParsedDelta::Reasoning(s) => reasoning.push_str(&s),
                ParsedDelta::ToolCallStart { index, name, .. } => {
                    assert_eq!(index, streamed.len());
                    streamed.push((name, String::new()));
                }
                ParsedDelta::ToolCallArgs { index, delta } => streamed[index].1 += &delta,
            }
        }
        // The deltas and the final list must describe the same calls.
        let listed: Vec<_> = p
            .announced_tool_calls()
            .iter()
            .map(|c| (c.name.clone(), c.arguments.clone()))
            .collect();
        assert_eq!(streamed, listed);
        (content, reasoning, p)
    }

    #[test]
    fn splits_thinking_and_answer_across_arbitrary_byte_boundaries() {
        let full = "[THINK]먼저 생각해 보자. [TOOL_CALLS]는 생각 안에서는 무시.[/THINK]정답은 42입니다.</s>";
        // Feed 1 byte at a time to stress UTF-8 assembly.
        let (content, reasoning, parser) = collect(full, 1, vec![]);
        assert_eq!(
            reasoning,
            "먼저 생각해 보자. [TOOL_CALLS]는 생각 안에서는 무시."
        );
        assert_eq!(content, "정답은 42입니다.");
        assert!(parser.tool_calls().is_empty());
        assert!(parser.malformed_tool_calls().is_empty());
    }

    #[test]
    fn parses_primary_nano_tool_calls_and_parallel_calls() {
        let raw = concat!(
            "[THINK]Read both files.[/THINK]",
            r#"[TOOL_CALLS]read_file[ARGS]{"path": "src/lib.rs"}"#,
            r#"[TOOL_CALLS]run_tests[CALL_ID]cid_99[ARGS]{"filter": "sampling"}</s>"#
        );
        let (content, reasoning, parser) = collect(raw, 3, vec![]);
        assert_eq!(reasoning, "Read both files.");
        assert_eq!(content, "");
        assert!(parser.malformed_tool_calls().is_empty());
        assert_eq!(parser.tool_calls().len(), 2);
        assert_eq!(parser.tool_calls()[0].id, "call_req1_0");
        assert_eq!(parser.tool_calls()[0].name, "read_file");
        assert_eq!(parser.tool_calls()[0].arguments, r#"{"path": "src/lib.rs"}"#);
        assert_eq!(parser.tool_calls()[1].id, "cid_99");
        assert_eq!(parser.tool_calls()[1].name, "run_tests");
        assert_eq!(parser.tool_calls()[1].arguments, r#"{"filter": "sampling"}"#);
    }

    #[test]
    fn parses_compact_brace_and_json_array_tool_call_variants() {
        let raw_b = r#"[TOOL_CALLS]get_weather{"city": "Seoul"}</s>"#;
        let (_, _, p_b) = collect(raw_b, 64, vec![]);
        assert_eq!(p_b.tool_calls().len(), 1);
        assert_eq!(p_b.tool_calls()[0].name, "get_weather");
        assert_eq!(p_b.tool_calls()[0].arguments, r#"{"city": "Seoul"}"#);

        let raw_a = r#"[TOOL_CALLS][{"name": "read_file", "arguments": {"path": "a.rs"}, "id": "x1"}]</s>"#;
        let (_, _, p_a) = collect(raw_a, 5, vec![]);
        assert_eq!(p_a.tool_calls().len(), 1);
        assert_eq!(p_a.tool_calls()[0].id, "x1");
        assert_eq!(p_a.tool_calls()[0].name, "read_file");
        assert_eq!(p_a.tool_calls()[0].arguments, r#"{"path":"a.rs"}"#);
    }

    #[test]
    fn stop_sequence_halts_without_leaking_stop_text() {
        let raw = "Hello world\nSTOP_HERE trailing garbage";
        let (content, _, parser) = collect(raw, 2, vec!["\nSTOP_HERE".into()]);
        assert_eq!(content, "Hello world");
        assert_eq!(parser.stop_matched(), Some("\nSTOP_HERE"));
    }

    #[test]
    fn malformed_and_truncated_tool_calls_are_reported_cleanly() {
        let truncated = r#"[TOOL_CALLS]edit_file[ARGS]{"path": "a.rs", "content": "unterminated"#;
        let (_, _, p1) = collect(truncated, 64, vec![]);
        assert!(p1.tool_calls().is_empty());
        assert_eq!(p1.malformed_tool_calls().len(), 1);
        assert_eq!(
            p1.malformed_tool_calls()[0].reason,
            MalformedReason::TruncatedToolCall
        );

        let missing_args = "[TOOL_CALLS]edit_file</s>";
        let (_, _, p2) = collect(missing_args, 64, vec![]);
        assert!(p2.tool_calls().is_empty());
        assert_eq!(p2.malformed_tool_calls().len(), 1);
        assert_eq!(
            p2.malformed_tool_calls()[0].reason,
            MalformedReason::MissingArgs
        );

        // One bad entry of a JSON array keeps its place among the good ones.
        let array = concat!(
            r#"[TOOL_CALLS][{"name": "a", "arguments": {"n": 1}}, "#,
            r#"{"name": "b", "arguments": "{oops"}, {"name": "c"}]</s>"#
        );
        let (_, _, p3) = collect(array, 4, vec![]);
        assert_eq!(p3.tool_calls().len(), 2);
        assert_eq!(p3.malformed_tool_calls().len(), 1);
        assert_eq!(p3.malformed_tool_calls()[0].index, 1);
        let announced = p3.announced_tool_calls();
        assert_eq!(announced.len(), 3);
        assert_eq!(announced[1].arguments, "{oops");
    }

    #[test]
    fn hundred_varied_tool_calls_parse_with_zero_failures() {
        let mut ok_count = 0usize;
        let mut bad_count = 0usize;
        for i in 0..100usize {
            let payload = match i % 4 {
                0 => format!(
                    r#"[THINK]step {i}[/THINK][TOOL_CALLS]read_file[ARGS]{{"path": "src/file_{i}.rs", "start": {i}}}</s>"#
                ),
                1 => format!(
                    r#"[TOOL_CALLS]edit_file[ARGS]{{"path": "src/f{i}.rs", "old": "a[0]", "new": "한글_{i}"}}</s>"#
                ),
                2 => format!(
                    r#"[TOOL_CALLS]run_cmd[CALL_ID]id_{i}[ARGS]{{"cmd": "cargo test -- {i}"}}</s>"#
                ),
                _ => format!(
                    r#"[TOOL_CALLS]a_tool[ARGS]{{"n": {i}}}[TOOL_CALLS]b_tool[ARGS]{{"flag": true}}</s>"#
                ),
            };
            let (_, _, p) = collect(&payload, 7, vec![]);
            ok_count += p.tool_calls().len();
            bad_count += p.malformed_tool_calls().len();
        }
        assert_eq!(bad_count, 0);
        // 75 single calls + 25 double calls = 125 parsed tool calls across 100 turns.
        assert_eq!(ok_count, 125);
    }
}
