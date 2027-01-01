//! Protocol-independent chat types and Mistral 5 Nano (NemoChonk) chat
//! template rendering.
//!
//! Matches the `tokenizer.chat_template` embedded in the Mistral 5 Nano GGUF
//! (`NemoChonk-Nano-95B-A7B-Preview`):
//! - `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`
//! - `[AVAILABLE_TOOLS][{"type": "function", "function": ...}][/AVAILABLE_TOOLS]`
//! - `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]`
//! - `[INST]...[/INST]` (consecutive user turns merged with `\n\n`)
//! - `[THINK]...[/THINK]` for assistant reasoning
//! - `[TOOL_CALLS]<name>[ARGS]<arguments>` + `</s>` for assistant turns
//! - `[TOOL_RESULTS]...[/TOOL_RESULTS]` ordered by preceding assistant `tool_calls` IDs

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Normalized conversation role (protocol-independent).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn parse_openai(role: &str) -> Result<Self, String> {
        match role {
            "system" | "developer" => Ok(Self::System),
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            other => Err(format!("unsupported message role: {other:?}")),
        }
    }
}

/// Reasoning effort level.  Nano's `[MODEL_SETTINGS]` knows `low`, `high` and
/// `max`; Glimmer knows `low`, `medium`, `high` and `xhigh`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    Medium,
    #[default]
    High,
    XHigh,
    Max,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium | Self::High => "high",
            Self::XHigh | Self::Max => "max",
        }
    }

    /// Parse a reasoning effort string.  Each template maps the levels it
    /// does not have onto its nearest one.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            "max" => Ok(Self::Max),
            other => Err(format!(
                "invalid reasoning_effort {other:?}: expected low, medium, high, xhigh, or max"
            )),
        }
    }
}

/// Structured content part within a message.
#[derive(Clone, Debug, PartialEq)]
pub enum ContentPart {
    Text(String),
    Image,
    Thinking { text: String, closed: bool },
}

/// Function tool specification passed to the model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolFunctionSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "empty_json_object")]
    pub parameters: Value,
}

fn empty_json_object() -> Value {
    Value::Object(serde_json::Map::new())
}

/// Tool definition in a chat request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub function: ToolFunctionSpec,
}

/// Tool call function name and arguments.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    /// Arguments as either a raw JSON string (OpenAI format) or structured JSON.
    pub arguments: Value,
}

/// One tool call emitted by an assistant turn.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub function: ToolCallFunction,
}

/// Tool selection policy for a request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

/// Optional structured output constraint forwarded to `[MODEL_SETTINGS]`.
#[derive(Clone, Debug, PartialEq)]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema(Value),
}

/// Protocol-independent chat message.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: Vec<ContentPart>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    /// Assistant prefix continuation: when true on the final assistant message,
    /// omit the trailing `</s>` so generation continues from the prefix.
    pub prefix: bool,
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self::simple(Role::System, text)
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self::simple(Role::User, text)
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self::simple(Role::Assistant, text)
    }

    pub fn tool_result(tool_call_id: impl Into<String>, text: impl Into<String>) -> Self {
        let mut msg = Self::simple(Role::Tool, text);
        msg.tool_call_id = Some(tool_call_id.into());
        msg
    }

    fn simple(role: Role, text: impl Into<String>) -> Self {
        let s = text.into();
        let content = if s.is_empty() {
            Vec::new()
        } else {
            vec![ContentPart::Text(s)]
        };
        Self {
            role,
            content,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            prefix: false,
        }
    }
}

/// Rendering options for [`render_nano_chat`].
#[derive(Clone, Debug, Default)]
pub struct RenderOptions {
    pub reasoning_effort: ReasoningEffort,
    pub tools: Vec<ToolDefinition>,
    pub tool_choice: ToolChoice,
    pub response_format: Option<ResponseFormat>,
    /// Include literal `<s>` at the start of the rendered string. Keep `false`
    /// when encoding with a tokenizer whose `add_bos` is enabled (matching
    /// `nano_run`), or `true` when encoding with `add_bos = Some(false)`.
    pub include_bos: bool,
}

/// Render a conversation using Mistral 5 Nano's GGUF chat template.
pub fn render_nano_chat(messages: &[ChatMessage], opts: &RenderOptions) -> Result<String, String> {
    if messages.is_empty() {
        return Err("messages must not be empty".into());
    }

    let effective_tools = select_tools(&opts.tools, &opts.tool_choice)?;

    let mut out = String::with_capacity(256);
    if opts.include_bos {
        out.push_str("<s>");
    }

    let mut first_user = true;
    let mut pending_calls: Vec<ToolCall> = Vec::new();
    let mut pending_results: Vec<&ChatMessage> = Vec::new();
    let mut has_text = false;

    for (idx, msg) in messages.iter().enumerate() {
        let first = idx == 0 || messages[idx - 1].role != msg.role;
        let last = idx + 1 == messages.len() || messages[idx + 1].role != msg.role;
        if first || msg.role == Role::System {
            has_text = false;
        }

        match msg.role {
            Role::System => {
                out.push_str("[SYSTEM_PROMPT]");
                write_content(msg, &mut has_text, &mut out)?;
                out.push_str("[/SYSTEM_PROMPT]");
            }
            Role::User => {
                if first_user {
                    first_user = false;
                    write_tools_and_settings(&effective_tools, opts, &mut out);
                }
                if first {
                    out.push_str("[INST]");
                }
                write_content(msg, &mut has_text, &mut out)?;
                if last {
                    out.push_str("[/INST]");
                }
            }
            Role::Assistant => {
                if let Some(ref rc) = msg.reasoning_content {
                    if !rc.is_empty() {
                        out.push_str("[THINK]");
                        out.push_str(rc);
                        out.push_str("[/THINK]");
                        has_text = false;
                    }
                }
                write_content(msg, &mut has_text, &mut out)?;
                if first {
                    pending_calls.clear();
                }
                pending_calls.extend(msg.tool_calls.iter().cloned());
                if last {
                    for call in &pending_calls {
                        out.push_str("[TOOL_CALLS]");
                        out.push_str(&call.function.name);
                        out.push_str("[ARGS]");
                        match &call.function.arguments {
                            Value::String(s) => {
                                if s.is_empty() {
                                    out.push_str("{}");
                                } else {
                                    out.push_str(s);
                                }
                            }
                            Value::Null => out.push_str("{}"),
                            other => format_jinja_json(other, &mut out),
                        }
                    }
                    if !msg.prefix {
                        out.push_str("</s>");
                    }
                }
            }
            Role::Tool => {
                pending_results.push(msg);
                if last {
                    let call_ids: Vec<&str> = pending_calls
                        .iter()
                        .map(|c| c.id.as_str())
                        .filter(|id| !id.is_empty())
                        .collect();
                    for id in &call_ids {
                        for res in &pending_results {
                            if res.tool_call_id.as_deref() == Some(*id) {
                                out.push_str("[TOOL_RESULTS]");
                                let mut res_text = false;
                                write_content(res, &mut res_text, &mut out)?;
                                out.push_str("[/TOOL_RESULTS]");
                            }
                        }
                    }
                    for res in &pending_results {
                        let matched = res
                            .tool_call_id
                            .as_deref()
                            .is_some_and(|tid| call_ids.contains(&tid));
                        if !matched {
                            out.push_str("[TOOL_RESULTS]");
                            let mut res_text = false;
                            write_content(res, &mut res_text, &mut out)?;
                            out.push_str("[/TOOL_RESULTS]");
                        }
                    }
                    pending_results.clear();
                    pending_calls.clear();
                }
            }
        }
    }

    // If a conversation had no user message (e.g. system-only), still emit
    // tools and model settings so the model receives its configuration.
    if first_user {
        write_tools_and_settings(&effective_tools, opts, &mut out);
    }

    Ok(out)
}

fn select_tools<'a>(
    tools: &'a [ToolDefinition],
    choice: &ToolChoice,
) -> Result<Vec<&'a ToolDefinition>, String> {
    match choice {
        ToolChoice::None => Ok(Vec::new()),
        ToolChoice::Auto | ToolChoice::Required => Ok(tools.iter().collect()),
        ToolChoice::Named(name) => {
            let found: Vec<&ToolDefinition> = tools
                .iter()
                .filter(|t| t.function.name == *name)
                .collect();
            if found.is_empty() {
                return Err(format!(
                    "tool_choice requested unknown function {name:?}"
                ));
            }
            Ok(found)
        }
    }
}

fn write_tools_and_settings(
    tools: &[&ToolDefinition],
    opts: &RenderOptions,
    out: &mut String,
) {
    if !tools.is_empty() {
        out.push_str("[AVAILABLE_TOOLS][");
        for (i, tool) in tools.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let fn_spec = &tool.function;
            let params = if fn_spec.parameters.is_null() {
                Value::Object(serde_json::Map::new())
            } else {
                fn_spec.parameters.clone()
            };
            // Match exact GGUF template key order:
            // {"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}
            out.push_str("{\"type\": \"function\", \"function\": {\"name\": ");
            push_json_string(&fn_spec.name, out);
            out.push_str(", \"description\": ");
            push_json_string(&fn_spec.description, out);
            out.push_str(", \"parameters\": ");
            format_jinja_json(&params, out);
            out.push_str("}}");
        }
        out.push_str("][/AVAILABLE_TOOLS]");
    }

    out.push_str("[MODEL_SETTINGS]{");
    if let Some(ResponseFormat::JsonSchema(schema)) = &opts.response_format {
        out.push_str("\"json_schema\": ");
        format_jinja_json(schema, out);
        out.push_str(", ");
    }
    out.push_str("\"reasoning_effort\": ");
    push_json_string(opts.reasoning_effort.as_str(), out);
    out.push_str("}[/MODEL_SETTINGS]");
}

fn write_content(msg: &ChatMessage, has_text: &mut bool, out: &mut String) -> Result<(), String> {
    let mut sep = if *has_text { "\n\n" } else { "" };
    for part in &msg.content {
        match part {
            ContentPart::Text(text) => {
                if !text.is_empty() {
                    out.push_str(sep);
                    out.push_str(text);
                    sep = "";
                    *has_text = true;
                }
            }
            ContentPart::Image => {
                if matches!(msg.role, Role::User | Role::Tool) {
                    out.push_str("[IMG]");
                    sep = "";
                    *has_text = false;
                } else {
                    return Err(format!("unsupported image content for role {:?}", msg.role));
                }
            }
            ContentPart::Thinking { text, closed } => {
                if msg.role == Role::Assistant {
                    out.push_str("[THINK]");
                    out.push_str(text);
                    sep = "";
                    *has_text = false;
                    if *closed {
                        out.push_str("[/THINK]");
                    }
                } else {
                    return Err(format!(
                        "unsupported thinking content for role {:?}",
                        msg.role
                    ));
                }
            }
        }
    }
    Ok(())
}

fn push_json_string(s: &str, out: &mut String) {
    let escaped = serde_json::to_string(s).expect("string JSON serialization cannot fail");
    out.push_str(&escaped);
}

/// Format a `serde_json::Value` with Python/Jinja2 `| tojson` spacing
/// (`", "` between items and `": "` after object keys).
pub fn format_jinja_json(val: &Value, out: &mut String) {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => push_json_string(s, out),
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                format_jinja_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                push_json_string(k, out);
                out.push_str(": ");
                format_jinja_json(v, out);
            }
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn single_turn_matches_nano_run_prompt_byte_for_byte() {
        let msgs = vec![ChatMessage::user("What is 2+2?")];
        let opts = RenderOptions {
            reasoning_effort: ReasoningEffort::Low,
            ..Default::default()
        };
        let rendered = render_nano_chat(&msgs, &opts).unwrap();
        assert_eq!(
            rendered,
            r#"[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]What is 2+2?[/INST]"#
        );
    }

    #[test]
    fn system_tools_and_default_high_effort_match_gguf_template() {
        let msgs = vec![
            ChatMessage::system("You are a coding assistant."),
            ChatMessage::user("Read src/lib.rs"),
        ];
        let opts = RenderOptions {
            reasoning_effort: ReasoningEffort::High,
            tools: vec![ToolDefinition {
                function: ToolFunctionSpec {
                    name: "read_file".into(),
                    description: "Read a file".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"]
                    }),
                },
            }],
            include_bos: true,
            ..Default::default()
        };
        let rendered = render_nano_chat(&msgs, &opts).unwrap();
        assert!(rendered.starts_with("<s>[SYSTEM_PROMPT]You are a coding assistant.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"read_file\", \"description\": \"Read a file\", \"parameters\": {"));
        assert!(rendered.contains("][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Read src/lib.rs[/INST]"));
    }

    #[test]
    fn multi_turn_tool_calls_and_reordered_tool_results() {
        let mut assistant_calls = ChatMessage::assistant("");
        assistant_calls.reasoning_content = Some("Need both files.".into());
        assistant_calls.tool_calls = vec![
            ToolCall {
                id: "call_1".into(),
                function: ToolCallFunction {
                    name: "read_file".into(),
                    arguments: Value::String(r#"{"path": "a.rs"}"#.into()),
                },
            },
            ToolCall {
                id: "call_2".into(),
                function: ToolCallFunction {
                    name: "read_file".into(),
                    arguments: json!({"path": "b.rs"}),
                },
            },
        ];

        // Return tool results out of order; template must reorder them to match
        // the preceding assistant tool_calls order (call_1 then call_2).
        let msgs = vec![
            ChatMessage::user("Compare a.rs and b.rs"),
            assistant_calls,
            ChatMessage::tool_result("call_2", "contents of b"),
            ChatMessage::tool_result("call_1", "contents of a"),
        ];
        let opts = RenderOptions {
            reasoning_effort: ReasoningEffort::Low,
            ..Default::default()
        };
        let rendered = render_nano_chat(&msgs, &opts).unwrap();
        assert_eq!(
            rendered,
            concat!(
                r#"[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]"#,
                "[INST]Compare a.rs and b.rs[/INST]",
                "[THINK]Need both files.[/THINK]",
                r#"[TOOL_CALLS]read_file[ARGS]{"path": "a.rs"}"#,
                r#"[TOOL_CALLS]read_file[ARGS]{"path": "b.rs"}"#,
                "</s>",
                "[TOOL_RESULTS]contents of a[/TOOL_RESULTS]",
                "[TOOL_RESULTS]contents of b[/TOOL_RESULTS]"
            )
        );
    }

    #[test]
    fn consecutive_user_messages_merge_into_one_inst() {
        let msgs = vec![ChatMessage::user("First part."), ChatMessage::user("Second part.")];
        let opts = RenderOptions {
            reasoning_effort: ReasoningEffort::Low,
            ..Default::default()
        };
        let rendered = render_nano_chat(&msgs, &opts).unwrap();
        assert_eq!(
            rendered,
            r#"[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]First part.

Second part.[/INST]"#
        );
    }

    #[test]
    fn tool_choice_none_omits_tools_and_named_filters_tools() {
        let tools = vec![
            ToolDefinition {
                function: ToolFunctionSpec {
                    name: "a".into(),
                    description: "".into(),
                    parameters: json!({}),
                },
            },
            ToolDefinition {
                function: ToolFunctionSpec {
                    name: "b".into(),
                    description: "".into(),
                    parameters: json!({}),
                },
            },
        ];
        let msgs = vec![ChatMessage::user("hi")];

        let none_rendered = render_nano_chat(
            &msgs,
            &RenderOptions {
                tools: tools.clone(),
                tool_choice: ToolChoice::None,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!none_rendered.contains("[AVAILABLE_TOOLS]"));

        let named_rendered = render_nano_chat(
            &msgs,
            &RenderOptions {
                tools: tools.clone(),
                tool_choice: ToolChoice::Named("b".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(named_rendered.contains("\"name\": \"b\""));
        assert!(!named_rendered.contains("\"name\": \"a\""));

        let bad_named = render_nano_chat(
            &msgs,
            &RenderOptions {
                tools,
                tool_choice: ToolChoice::Named("missing".into()),
                ..Default::default()
            },
        );
        assert!(bad_named.is_err());
    }

    #[test]
    fn json_schema_and_assistant_prefix_supported() {
        let mut pref = ChatMessage::assistant("{\"answer\": ");
        pref.prefix = true;
        let msgs = vec![ChatMessage::user("Give JSON"), pref];
        let opts = RenderOptions {
            reasoning_effort: ReasoningEffort::Max,
            response_format: Some(ResponseFormat::JsonSchema(json!({"type": "object"}))),
            ..Default::default()
        };
        let rendered = render_nano_chat(&msgs, &opts).unwrap();
        assert!(rendered.contains(
            r#"[MODEL_SETTINGS]{"json_schema": {"type": "object"}, "reasoning_effort": "max"}[/MODEL_SETTINGS]"#
        ));
        assert!(rendered.ends_with("{\"answer\": "));
        assert!(!rendered.ends_with("</s>"));
    }

    #[test]
    fn developer_role_maps_to_system() {
        assert_eq!(Role::parse_openai("developer").unwrap(), Role::System);
        assert_eq!(Role::parse_openai("system").unwrap(), Role::System);
        assert!(Role::parse_openai("invalid").is_err());
    }
}
