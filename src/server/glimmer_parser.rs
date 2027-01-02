//! Streaming parser for Glimmer 1.5 output.
//!
//! The model writes messages: a header naming a recipient, `<|message|>`, the
//! body, then `<|eom|>` or `<|eot|>`.  `to=self` is reasoning, `to=user` and
//! `to=commentary` are the answer, and any other recipient is a tool call whose
//! body is an `<atem:function_calls>` block.  Control tokens arrive as one
//! token each, so they are matched against the whole byte chunk.

use serde_json::{Map, Value};

use crate::server::parser::{MalformedReason, MalformedToolCall, ParsedDelta, ParsedToolCall};
use crate::server::template::ToolDefinition;

#[derive(Clone, Copy, PartialEq)]
enum Body {
    Reasoning,
    Content,
    Tool,
}

pub struct GlimmerOutputParser {
    id_prefix: String,
    tools: Vec<ToolDefinition>,
    header: Vec<u8>,
    body: Option<Body>,
    /// Bytes of an incomplete UTF-8 character.
    utf8: Vec<u8>,
    tool_body: String,
    stop_sequences: Vec<String>,
    stop_matched: Option<String>,
    /// Answer text held back because it may start a stop sequence.
    held: String,
    content_messages: usize,
    in_new_content: bool,
    calls: Vec<ParsedToolCall>,
    malformed: Vec<MalformedToolCall>,
}

impl GlimmerOutputParser {
    pub fn new(id_prefix: impl Into<String>, stop: Vec<String>, tools: Vec<ToolDefinition>) -> Self {
        Self {
            id_prefix: id_prefix.into(),
            tools,
            header: Vec::new(),
            body: None,
            utf8: Vec::new(),
            tool_body: String::new(),
            stop_sequences: stop.into_iter().filter(|s| !s.is_empty()).collect(),
            stop_matched: None,
            held: String::new(),
            content_messages: 0,
            in_new_content: false,
            calls: Vec::new(),
            malformed: Vec::new(),
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        if self.stop_matched.is_some() {
            return out;
        }
        match bytes {
            b"<|start|>" | b"<|eom|>" | b"<|eot|>" => self.end_message(&mut out),
            b"<|message|>" => {
                let header = String::from_utf8_lossy(&self.header);
                let to = header
                    .split_whitespace()
                    .find_map(|w| w.strip_prefix("to="))
                    .unwrap_or("user");
                self.body = Some(match to {
                    "self" => Body::Reasoning,
                    "user" | "commentary" => Body::Content,
                    _ => Body::Tool,
                });
                self.in_new_content = self.body == Some(Body::Content);
                self.header.clear();
            }
            _ => match self.body {
                None => self.header.extend_from_slice(bytes),
                Some(body) => {
                    let text = self.decode(bytes);
                    self.emit(body, text, &mut out);
                }
            },
        }
        out
    }

    pub fn finish(&mut self) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        if self.stop_matched.is_some() {
            return out;
        }
        if self.body.is_none() {
            // Text that never became a message: show it rather than lose it.
            let rest = String::from_utf8_lossy(&std::mem::take(&mut self.header)).into_owned();
            let t = rest.trim();
            if !t.is_empty() && !t.starts_with("to=") && !t.starts_with("assistant") {
                out.push(ParsedDelta::Content(rest));
            }
        }
        self.end_message(&mut out);
        self.flush_held(&mut out);
        out
    }

    pub fn stop_matched(&self) -> Option<&str> {
        self.stop_matched.as_deref()
    }

    pub fn tool_calls(&self) -> &[ParsedToolCall] {
        &self.calls
    }

    pub fn malformed_tool_calls(&self) -> &[MalformedToolCall] {
        &self.malformed
    }

    fn decode(&mut self, bytes: &[u8]) -> String {
        self.utf8.extend_from_slice(bytes);
        let keep = match std::str::from_utf8(&self.utf8) {
            Err(e) if e.error_len().is_none() => self.utf8.len() - e.valid_up_to(),
            _ => 0,
        };
        let rest = self.utf8.split_off(self.utf8.len() - keep);
        let done = std::mem::replace(&mut self.utf8, rest);
        String::from_utf8_lossy(&done).into_owned()
    }

    fn emit(&mut self, body: Body, text: String, out: &mut Vec<ParsedDelta>) {
        if text.is_empty() {
            return;
        }
        match body {
            Body::Reasoning => out.push(ParsedDelta::Reasoning(text)),
            Body::Tool => self.tool_body.push_str(&text),
            Body::Content => {
                if self.in_new_content {
                    self.in_new_content = false;
                    if self.content_messages > 0 {
                        self.held.push_str("\n\n");
                    }
                    self.content_messages += 1;
                }
                self.held.push_str(&text);
                let hit = self
                    .stop_sequences
                    .iter()
                    .filter_map(|s| self.held.find(s.as_str()).map(|p| (p, s)))
                    .min_by_key(|(p, _)| *p);
                if let Some((pos, stop)) = hit {
                    self.stop_matched = Some(stop.clone());
                    self.held.truncate(pos);
                    self.flush_held(out);
                    return;
                }
                let keep = self
                    .stop_sequences
                    .iter()
                    .flat_map(|s| {
                        s.char_indices()
                            .skip(1)
                            .map(|(i, _)| i)
                            .filter(|&i| self.held.ends_with(&s[..i]))
                    })
                    .max()
                    .unwrap_or(0);
                let rest = self.held.split_off(self.held.len() - keep);
                let ready = std::mem::replace(&mut self.held, rest);
                if !ready.is_empty() {
                    out.push(ParsedDelta::Content(ready));
                }
            }
        }
    }

    fn flush_held(&mut self, out: &mut Vec<ParsedDelta>) {
        if !self.held.is_empty() {
            out.push(ParsedDelta::Content(std::mem::take(&mut self.held)));
        }
    }

    fn end_message(&mut self, out: &mut Vec<ParsedDelta>) {
        if let Some(body) = self.body {
            if !self.utf8.is_empty() {
                let tail = String::from_utf8_lossy(&std::mem::take(&mut self.utf8)).into_owned();
                self.emit(body, tail, out);
            }
            if body == Body::Content {
                self.flush_held(out);
            }
            if body == Body::Tool {
                let raw = std::mem::take(&mut self.tool_body);
                self.finish_tool_message(&raw, out);
            }
        }
        self.body = None;
        self.header.clear();
    }

    fn finish_tool_message(&mut self, raw: &str, out: &mut Vec<ParsedDelta>) {
        let mut rest = raw;
        let mut found = false;
        while let Some(start) = rest.find("<atem:invoke name=\"") {
            rest = &rest[start + "<atem:invoke name=\"".len()..];
            let Some((name, after)) = rest.split_once("\">") else { break };
            let Some((inner, after)) = after.split_once("</atem:invoke>") else { break };
            rest = after;
            found = true;
            let name = unescape_attr(name);
            if name.is_empty() {
                self.reject(raw, MalformedReason::EmptyToolName);
                continue;
            }
            let arguments = Value::Object(self.parse_parameters(&name, inner)).to_string();
            let index = self.calls.len();
            let id = format!("call_{}_{}", self.id_prefix, index);
            out.push(ParsedDelta::ToolCallStart { index, id: id.clone(), name: name.clone() });
            out.push(ParsedDelta::ToolCallArgs { index, delta: arguments.clone() });
            self.calls.push(ParsedToolCall { id, name, arguments });
        }
        if !found {
            self.reject(raw, MalformedReason::TruncatedToolCall);
        }
    }

    fn reject(&mut self, raw: &str, reason: MalformedReason) {
        self.malformed.push(MalformedToolCall {
            index: self.calls.len(),
            raw: raw.to_string(),
            reason,
        });
    }

    /// Values are written unquoted, so the tool's schema decides their type.
    fn parse_parameters(&self, tool: &str, mut inner: &str) -> Map<String, Value> {
        let schema = self
            .tools
            .iter()
            .find(|t| t.function.name == tool)
            .and_then(|t| t.function.parameters.get("properties"));
        let mut map = Map::new();
        while let Some(start) = inner.find("<atem:parameter name=\"") {
            inner = &inner[start + "<atem:parameter name=\"".len()..];
            let Some((key, after)) = inner.split_once("\">") else { break };
            let Some((raw, after)) = after.split_once("</atem:parameter>") else { break };
            inner = after;
            let key = unescape_attr(key);
            let ty = schema.and_then(|s| s.get(&key)).and_then(|p| p.get("type"));
            let is_string = match ty {
                Some(Value::String(t)) => t == "string",
                Some(Value::Array(ts)) => ts.iter().any(|t| t == "string") && raw != "null",
                _ => false,
            };
            let value = if is_string {
                Value::String(raw.to_string())
            } else {
                serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
            };
            map.insert(key, value);
        }
        map
    }
}

fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::template::ToolFunctionSpec;
    use serde_json::json;

    fn run(p: &mut GlimmerOutputParser, tokens: &[&[u8]]) -> (String, String) {
        let mut deltas = Vec::new();
        for t in tokens {
            deltas.extend(p.push_bytes(t));
        }
        deltas.extend(p.finish());
        let (mut answer, mut thinking) = (String::new(), String::new());
        for d in deltas {
            match d {
                ParsedDelta::Content(s) => answer.push_str(&s),
                ParsedDelta::Reasoning(s) => thinking.push_str(&s),
                _ => {}
            }
        }
        (answer, thinking)
    }

    fn parser(stop: &[&str]) -> GlimmerOutputParser {
        let tools = vec![ToolDefinition {
            function: ToolFunctionSpec {
                name: "read".into(),
                description: String::new(),
                parameters: json!({"properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}),
            },
        }];
        GlimmerOutputParser::new("7", stop.iter().map(|s| s.to_string()).collect(), tools)
    }

    #[test]
    fn splits_reasoning_answer_and_split_utf8() {
        let ko = "가".as_bytes();
        let mut p = parser(&[]);
        let (answer, thinking) = run(
            &mut p,
            &[b" to=self", b"<|message|>", b"hmm", b"<|eom|>", b"<|start|>", b"assistant",
              b" to=user", b"<|message|>", &ko[..1], &ko[1..]],
        );
        assert_eq!((answer.as_str(), thinking.as_str()), ("가", "hmm"));
    }

    #[test]
    fn tool_call_values_follow_the_schema() {
        let mut p = parser(&[]);
        let body = "<atem:function_calls>\n<atem:invoke name=\"read\">\n<atem:parameter name=\"path\">12</atem:parameter>\n<atem:parameter name=\"limit\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let (answer, _) = run(&mut p, &[b" to=read", b"<|message|>", body.as_bytes()]);
        assert!(answer.is_empty());
        assert_eq!(p.tool_calls()[0].name, "read");
        assert_eq!(p.tool_calls()[0].arguments, r#"{"path":"12","limit":3}"#);
        assert_eq!(p.tool_calls()[0].id, "call_7_0");
    }

    #[test]
    fn cut_off_tool_call_is_reported_not_emitted() {
        let mut p = parser(&[]);
        run(&mut p, &[b" to=read", b"<|message|>", b"<atem:function_calls>\n<atem:invoke name=\"read\">"]);
        assert!(p.tool_calls().is_empty());
        assert_eq!(p.malformed_tool_calls().len(), 1);
    }

    #[test]
    fn stop_sequence_is_not_leaked() {
        let mut p = parser(&["END"]);
        let (answer, _) = run(&mut p, &[b" to=user", b"<|message|>", b"ok E", b"N", b"D more"]);
        assert_eq!(answer, "ok ");
        assert_eq!(p.stop_matched(), Some("END"));
    }
}
