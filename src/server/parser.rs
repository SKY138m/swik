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
//! Also handles incremental UTF-8 assembly across split BPE tokens, custom
//! `stop` sequences without leaking stop strings, and structured diagnostics
//! for malformed or truncated tool calls.

use serde_json::Value;

const TAG_THINK_OPEN: &str = "[THINK]";
const TAG_THINK_CLOSE: &str = "[/THINK]";
const TAG_TOOL_CALLS: &str = "[TOOL_CALLS]";
const TAG_ARGS: &str = "[ARGS]";
const TAG_CALL_ID: &str = "[CALL_ID]";
const TAG_EOS: &str = "</s>";
const TAG_BOS: &str = "<s>";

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

/// Finalized tool call collected during a generation.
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

struct ActiveToolCall {
    index: usize,
    id: String,
    name: String,
    args: String,
}

/// Streaming parser for Mistral 5 Nano generated token bytes.
pub struct NanoOutputParser {
    utf8: Utf8Assembler,
    state: State,
    buf: String,
    stop_sequences: Vec<String>,
    stop_matched: Option<String>,
    id_prefix: String,
    next_call_index: usize,
    pending_name: String,
    pending_call_id: Option<String>,
    active_call: Option<ActiveToolCall>,
    json_array_buf: String,
    completed_calls: Vec<ParsedToolCall>,
    malformed_calls: Vec<MalformedToolCall>,
    /// Accumulates content bytes for stop-sequence matching across chunks.
    content_holdback: String,
    max_stop_len: usize,
}

impl NanoOutputParser {
    pub fn new(id_prefix: impl Into<String>, stop_sequences: Vec<String>) -> Self {
        let stop_sequences: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_stop_len = stop_sequences.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            utf8: Utf8Assembler::default(),
            state: State::Normal,
            buf: String::new(),
            stop_sequences,
            stop_matched: None,
            id_prefix: id_prefix.into(),
            next_call_index: 0,
            pending_name: String::new(),
            pending_call_id: None,
            active_call: None,
            json_array_buf: String::new(),
            completed_calls: Vec::new(),
            malformed_calls: Vec::new(),
            content_holdback: String::new(),
            max_stop_len,
        }
    }

    /// Feed raw decoded bytes of one generated token.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<ParsedDelta> {
        if self.stop_matched.is_some() {
            return Vec::new();
        }
        let text = self.utf8.push(bytes);
        if text.is_empty() {
            return Vec::new();
        }
        self.push_str(&text)
    }

    /// Feed a UTF-8 string fragment directly.
    pub fn push_str(&mut self, text: &str) -> Vec<ParsedDelta> {
        if self.stop_matched.is_some() || text.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(text);
        let mut out = Vec::new();
        self.drain(false, &mut out);
        out
    }

    /// Flush all buffered bytes and finalize any in-flight tool call.
    pub fn finish(&mut self) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        if self.stop_matched.is_none() {
            let tail = self.utf8.finish();
            if !tail.is_empty() {
                self.buf.push_str(&tail);
            }
            self.drain(true, &mut out);
            self.flush_content_holdback(&mut out);
        }
        self.finalize_pending_tool(&mut out);
        out
    }

    pub fn stop_matched(&self) -> Option<&str> {
        self.stop_matched.as_deref()
    }

    pub fn tool_calls(&self) -> &[ParsedToolCall] {
        &self.completed_calls
    }

    pub fn malformed_tool_calls(&self) -> &[MalformedToolCall] {
        &self.malformed_calls
    }

    fn drain(&mut self, eof: bool, out: &mut Vec<ParsedDelta>) {
        loop {
            if self.stop_matched.is_some() {
                self.buf.clear();
                break;
            }
            match self.state {
                State::Normal => {
                    let tags = [TAG_THINK_OPEN, TAG_TOOL_CALLS, TAG_EOS, TAG_BOS];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, &tags) {
                        if pos > 0 {
                            let chunk = self.buf[..pos].to_string();
                            self.emit_content(&chunk, out);
                            if self.stop_matched.is_some() {
                                self.buf.clear();
                                break;
                            }
                        }
                        self.buf.drain(..pos + tag.len());
                        if tag == TAG_THINK_OPEN {
                            self.flush_content_holdback(out);
                            self.state = State::Thinking;
                        } else if tag == TAG_TOOL_CALLS {
                            self.flush_content_holdback(out);
                            self.begin_tool_header();
                        }
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        longest_tag_suffix(&self.buf, &tags)
                    };
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        self.emit_content(&chunk, out);
                    }
                    break;
                }
                State::Thinking => {
                    let tags = [TAG_THINK_CLOSE, TAG_EOS, TAG_BOS];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, &tags) {
                        if pos > 0 {
                            let chunk = self.buf[..pos].to_string();
                            out.push(ParsedDelta::Reasoning(chunk));
                        }
                        self.buf.drain(..pos + tag.len());
                        if tag == TAG_THINK_CLOSE {
                            self.state = State::Normal;
                        }
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        longest_tag_suffix(&self.buf, &tags)
                    };
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        out.push(ParsedDelta::Reasoning(chunk));
                    }
                    break;
                }
                State::ToolHeader => {
                    // Check if the payload starts with `[` (Format 3 JSON array)
                    // before any tool name characters appear.
                    if self.pending_name.trim().is_empty() {
                        let trimmed = self.buf.trim_start();
                        if trimmed.starts_with('[')
                            && !trimmed.starts_with(TAG_ARGS)
                            && !trimmed.starts_with(TAG_CALL_ID)
                            && !trimmed.starts_with(TAG_TOOL_CALLS)
                            && (eof
                                || !is_prefix_of_any(
                                    trimmed,
                                    &[TAG_ARGS, TAG_CALL_ID, TAG_TOOL_CALLS],
                                ))
                        {
                            let leading_ws = self.buf.len() - trimmed.len();
                            self.buf.drain(..leading_ws);
                            self.json_array_buf.clear();
                            self.state = State::ToolJsonArray;
                            continue;
                        }
                    }

                    let tags = [TAG_ARGS, TAG_CALL_ID, TAG_TOOL_CALLS, TAG_EOS, TAG_BOS];
                    let tag_hit = find_earliest_tag(&self.buf, &tags);
                    let brace_hit = self.buf.find('{');

                    // Format 2 (`[TOOL_CALLS]fn_name{...}`): `{` arrives before any tag.
                    if let Some(bpos) = brace_hit {
                        let before_tag = tag_hit.map(|(tpos, _)| bpos < tpos).unwrap_or(true);
                        if before_tag {
                            self.pending_name.push_str(&self.buf[..bpos]);
                            self.buf.drain(..bpos);
                            if self.start_active_tool_call(out) {
                                self.state = State::ToolArgs;
                            } else {
                                self.state = State::Normal;
                            }
                            continue;
                        }
                    }

                    if let Some((pos, tag)) = tag_hit {
                        self.pending_name.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + tag.len());
                        if tag == TAG_ARGS {
                            if self.start_active_tool_call(out) {
                                self.state = State::ToolArgs;
                            } else {
                                self.state = State::Normal;
                            }
                        } else if tag == TAG_CALL_ID {
                            self.pending_call_id = Some(String::new());
                            self.state = State::ToolCallId;
                        } else if tag == TAG_TOOL_CALLS {
                            self.record_malformed_header();
                            self.begin_tool_header();
                        } else if tag == TAG_EOS {
                            self.record_malformed_header();
                            self.state = State::Normal;
                        }
                        continue;
                    }

                    let keep = if eof {
                        0
                    } else {
                        longest_tag_suffix(&self.buf, &tags)
                    };
                    let take = self.buf.len() - keep;
                    if take > 0 {
                        // Do not drain a lone leading `[` yet if it could still
                        // be a JSON array or tag prefix.
                        if self.pending_name.trim().is_empty()
                            && self.buf[..take].trim().starts_with('[')
                            && !eof
                        {
                            break;
                        }
                        self.pending_name.push_str(&self.buf[..take]);
                        self.buf.drain(..take);
                    }
                    break;
                }
                State::ToolCallId => {
                    let tags = [TAG_ARGS, TAG_TOOL_CALLS, TAG_EOS, TAG_BOS];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, &tags) {
                        if let Some(ref mut cid) = self.pending_call_id {
                            cid.push_str(&self.buf[..pos]);
                        }
                        self.buf.drain(..pos + tag.len());
                        if tag == TAG_ARGS {
                            if self.start_active_tool_call(out) {
                                self.state = State::ToolArgs;
                            } else {
                                self.state = State::Normal;
                            }
                        } else if tag == TAG_TOOL_CALLS {
                            self.record_malformed_header();
                            self.begin_tool_header();
                        } else if tag == TAG_EOS {
                            self.record_malformed_header();
                            self.state = State::Normal;
                        }
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        longest_tag_suffix(&self.buf, &tags)
                    };
                    let take = self.buf.len() - keep;
                    if take > 0 {
                        if let Some(ref mut cid) = self.pending_call_id {
                            cid.push_str(&self.buf[..take]);
                        }
                        self.buf.drain(..take);
                    }
                    break;
                }
                State::ToolArgs => {
                    let tags = [TAG_TOOL_CALLS, TAG_EOS, TAG_BOS];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, &tags) {
                        if pos > 0 {
                            let chunk = self.buf[..pos].to_string();
                            self.push_active_args(&chunk, out);
                        }
                        self.buf.drain(..pos + tag.len());
                        if tag == TAG_TOOL_CALLS {
                            self.finalize_active_call();
                            self.begin_tool_header();
                        } else if tag == TAG_EOS {
                            self.finalize_active_call();
                            self.state = State::Normal;
                        }
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        longest_tag_suffix(&self.buf, &tags)
                    };
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        self.push_active_args(&chunk, out);
                    }
                    break;
                }
                State::ToolJsonArray => {
                    let tags = [TAG_TOOL_CALLS, TAG_EOS, TAG_BOS];
                    if let Some((pos, tag)) = find_earliest_tag(&self.buf, &tags) {
                        self.json_array_buf.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + tag.len());
                        self.finalize_json_array(out);
                        if tag == TAG_TOOL_CALLS {
                            self.begin_tool_header();
                        } else if tag == TAG_EOS {
                            self.state = State::Normal;
                        }
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        longest_tag_suffix(&self.buf, &tags)
                    };
                    let take = self.buf.len() - keep;
                    if take > 0 {
                        self.json_array_buf.push_str(&self.buf[..take]);
                        self.buf.drain(..take);
                    }
                    break;
                }
            }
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

    fn start_active_tool_call(&mut self, out: &mut Vec<ParsedDelta>) -> bool {
        let name = self.pending_name.trim().to_string();
        self.pending_name.clear();
        let explicit_id = self
            .pending_call_id
            .take()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        if name.is_empty() {
            self.malformed_calls.push(MalformedToolCall {
                index: self.next_call_index,
                raw: String::new(),
                reason: MalformedReason::EmptyToolName,
            });
            return false;
        }

        let index = self.next_call_index;
        self.next_call_index += 1;
        let id = explicit_id.unwrap_or_else(|| format!("call_{}_{}", self.id_prefix, index));
        out.push(ParsedDelta::ToolCallStart {
            index,
            id: id.clone(),
            name: name.clone(),
        });
        self.active_call = Some(ActiveToolCall {
            index,
            id,
            name,
            args: String::new(),
        });
        true
    }

    fn push_active_args(&mut self, chunk: &str, out: &mut Vec<ParsedDelta>) {
        if chunk.is_empty() {
            return;
        }
        if let Some(ref mut active) = self.active_call {
            active.args.push_str(chunk);
            out.push(ParsedDelta::ToolCallArgs {
                index: active.index,
                delta: chunk.to_string(),
            });
        }
    }

    fn finalize_active_call(&mut self) {
        let Some(active) = self.active_call.take() else {
            return;
        };
        let trimmed = active.args.trim();
        let normalized = if trimmed.is_empty() { "{}" } else { trimmed };
        match serde_json::from_str::<Value>(normalized) {
            Ok(_) => {
                self.completed_calls.push(ParsedToolCall {
                    id: active.id,
                    name: active.name,
                    arguments: normalized.to_string(),
                });
            }
            Err(err) => {
                let reason = if looks_truncated_json(normalized) {
                    MalformedReason::TruncatedToolCall
                } else {
                    MalformedReason::InvalidJson(err.to_string())
                };
                self.malformed_calls.push(MalformedToolCall {
                    index: active.index,
                    raw: format!("{}[ARGS]{}", active.name, active.args),
                    reason,
                });
            }
        }
    }

    fn record_malformed_header(&mut self) {
        let raw = self.pending_name.trim().to_string();
        self.pending_name.clear();
        self.pending_call_id = None;
        let reason = if raw.is_empty() {
            MalformedReason::EmptyToolName
        } else {
            MalformedReason::MissingArgs
        };
        self.malformed_calls.push(MalformedToolCall {
            index: self.next_call_index,
            raw,
            reason,
        });
    }

    fn finalize_json_array(&mut self, out: &mut Vec<ParsedDelta>) {
        let raw = std::mem::take(&mut self.json_array_buf);
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            self.malformed_calls.push(MalformedToolCall {
                index: self.next_call_index,
                raw,
                reason: MalformedReason::TruncatedToolCall,
            });
            return;
        }
        let parsed: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let reason = if looks_truncated_json(trimmed) {
                    MalformedReason::TruncatedToolCall
                } else {
                    MalformedReason::InvalidArrayPayload(err.to_string())
                };
                self.malformed_calls.push(MalformedToolCall {
                    index: self.next_call_index,
                    raw,
                    reason,
                });
                return;
            }
        };
        let Some(items) = parsed.as_array() else {
            self.malformed_calls.push(MalformedToolCall {
                index: self.next_call_index,
                raw,
                reason: MalformedReason::InvalidArrayPayload(
                    "expected JSON array after [TOOL_CALLS]".into(),
                ),
            });
            return;
        };
        for item in items {
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            if name.is_empty() {
                self.malformed_calls.push(MalformedToolCall {
                    index: self.next_call_index,
                    raw: item.to_string(),
                    reason: MalformedReason::EmptyToolName,
                });
                continue;
            }
            let args = match item.get("arguments") {
                Some(Value::String(s)) => {
                    let s = s.trim();
                    if s.is_empty() {
                        "{}".to_string()
                    } else if serde_json::from_str::<Value>(s).is_ok() {
                        s.to_string()
                    } else {
                        self.malformed_calls.push(MalformedToolCall {
                            index: self.next_call_index,
                            raw: item.to_string(),
                            reason: MalformedReason::InvalidJson(
                                "arguments string is not valid JSON".into(),
                            ),
                        });
                        continue;
                    }
                }
                Some(Value::Null) | None => "{}".to_string(),
                Some(other) => other.to_string(),
            };
            let index = self.next_call_index;
            self.next_call_index += 1;
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("call_{}_{}", self.id_prefix, index));
            out.push(ParsedDelta::ToolCallStart {
                index,
                id: id.clone(),
                name: name.clone(),
            });
            out.push(ParsedDelta::ToolCallArgs {
                index,
                delta: args.clone(),
            });
            self.completed_calls.push(ParsedToolCall {
                id,
                name,
                arguments: args,
            });
        }
    }

    fn finalize_pending_tool(&mut self, out: &mut Vec<ParsedDelta>) {
        match self.state {
            State::ToolArgs => {
                self.finalize_active_call();
                self.state = State::Normal;
            }
            State::ToolHeader | State::ToolCallId => {
                self.record_malformed_header();
                self.state = State::Normal;
            }
            State::ToolJsonArray => {
                self.finalize_json_array(out);
                self.state = State::Normal;
            }
            State::Normal | State::Thinking => {}
        }
    }
}

fn find_earliest_tag<'a>(haystack: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &tag in tags {
        if let Some(pos) = haystack.find(tag) {
            let replace = match best {
                None => true,
                Some((bpos, btag)) => pos < bpos || (pos == bpos && tag.len() > btag.len()),
            };
            if replace {
                best = Some((pos, tag));
            }
        }
    }
    best
}

/// Return the length (in bytes) of the longest suffix of `s` that is a proper
/// prefix of any tag in `tags`.
fn longest_tag_suffix(s: &str, tags: &[&str]) -> usize {
    let max_tag = tags.iter().map(|t| t.len()).max().unwrap_or(0);
    let max_check = s.len().min(max_tag.saturating_sub(1));
    for len in (1..=max_check).rev() {
        let start = s.len() - len;
        if !s.is_char_boundary(start) {
            continue;
        }
        let suffix = &s[start..];
        if tags.iter().any(|t| t.starts_with(suffix)) {
            return len;
        }
    }
    0
}

fn is_prefix_of_any(s: &str, tags: &[&str]) -> bool {
    !s.is_empty() && tags.iter().any(|t| t.starts_with(s))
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

    fn collect(chunks: &[&[u8]], stops: Vec<String>) -> (String, String, NanoOutputParser) {
        let mut p = NanoOutputParser::new("req1", stops);
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut deltas = Vec::new();
        for c in chunks {
            deltas.extend(p.push_bytes(c));
        }
        deltas.extend(p.finish());
        for d in deltas {
            match d {
                ParsedDelta::Content(s) => content.push_str(&s),
                ParsedDelta::Reasoning(s) => reasoning.push_str(&s),
                ParsedDelta::ToolCallStart { .. } | ParsedDelta::ToolCallArgs { .. } => {}
            }
        }
        (content, reasoning, p)
    }

    #[test]
    fn splits_thinking_and_answer_across_arbitrary_byte_boundaries() {
        let full = "[THINK]먼저 생각해 보자. [TOOL_CALLS]는 생각 안에서는 무시.[/THINK]정답은 42입니다.</s>";
        // Feed 1 byte at a time to stress both UTF-8 assembly and tag prefix matching.
        let bytes = full.as_bytes();
        let chunks: Vec<&[u8]> = bytes.chunks(1).collect();
        let (content, reasoning, parser) = collect(&chunks, vec![]);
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
        let chunks: Vec<&[u8]> = raw.as_bytes().chunks(3).collect();
        let (content, reasoning, parser) = collect(&chunks, vec![]);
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
        let (_, _, p_b) = collect(&[raw_b.as_bytes()], vec![]);
        assert_eq!(p_b.tool_calls().len(), 1);
        assert_eq!(p_b.tool_calls()[0].name, "get_weather");
        assert_eq!(p_b.tool_calls()[0].arguments, r#"{"city": "Seoul"}"#);

        let raw_a = r#"[TOOL_CALLS][{"name": "read_file", "arguments": {"path": "a.rs"}, "id": "x1"}]</s>"#;
        let chunks_a: Vec<&[u8]> = raw_a.as_bytes().chunks(5).collect();
        let (_, _, p_a) = collect(&chunks_a, vec![]);
        assert_eq!(p_a.tool_calls().len(), 1);
        assert_eq!(p_a.tool_calls()[0].id, "x1");
        assert_eq!(p_a.tool_calls()[0].name, "read_file");
        assert_eq!(p_a.tool_calls()[0].arguments, r#"{"path":"a.rs"}"#);
    }

    #[test]
    fn stop_sequence_halts_without_leaking_stop_text() {
        let raw = "Hello world\nSTOP_HERE trailing garbage";
        let chunks: Vec<&[u8]> = raw.as_bytes().chunks(2).collect();
        let (content, _, parser) = collect(&chunks, vec!["\nSTOP_HERE".into()]);
        assert_eq!(content, "Hello world");
        assert_eq!(parser.stop_matched(), Some("\nSTOP_HERE"));
    }

    #[test]
    fn malformed_and_truncated_tool_calls_are_reported_cleanly() {
        let truncated = r#"[TOOL_CALLS]edit_file[ARGS]{"path": "a.rs", "content": "unterminated"#;
        let (_, _, p1) = collect(&[truncated.as_bytes()], vec![]);
        assert!(p1.tool_calls().is_empty());
        assert_eq!(p1.malformed_tool_calls().len(), 1);
        assert_eq!(
            p1.malformed_tool_calls()[0].reason,
            MalformedReason::TruncatedToolCall
        );

        let missing_args = "[TOOL_CALLS]edit_file</s>";
        let (_, _, p2) = collect(&[missing_args.as_bytes()], vec![]);
        assert!(p2.tool_calls().is_empty());
        assert_eq!(p2.malformed_tool_calls().len(), 1);
        assert_eq!(
            p2.malformed_tool_calls()[0].reason,
            MalformedReason::MissingArgs
        );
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
            let chunks: Vec<&[u8]> = payload.as_bytes().chunks(7).collect();
            let (_, _, p) = collect(&chunks, vec![]);
            ok_count += p.tool_calls().len();
            bad_count += p.malformed_tool_calls().len();
        }
        assert_eq!(bad_count, 0);
        // 75 single calls + 25 double calls = 125 parsed tool calls across 100 turns.
        assert_eq!(ok_count, 125);
    }
}
