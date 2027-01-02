//! Glimmer 1.5 chat template rendering, following the `tokenizer.chat_template`
//! embedded in the GGUF.  BOS is left to the tokenizer and no "Current date"
//! line is written (the CLI prompt does not write one either).

use serde_json::{Map, Value};

use crate::server::template::{
    format_jinja_json, ChatMessage, ChatPrompt, ContentPart, ReasoningEffort, RenderOptions, ResponseFormat,
    Role, ToolChoice, ToolDefinition,
};

/// Break control sequences in caller-supplied text.
fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn tojson(v: &Value) -> String {
    let mut out = String::new();
    format_jinja_json(v, &mut out);
    out
}

fn body_text(msg: &ChatMessage) -> Result<String, String> {
    let mut out = String::new();
    for part in &msg.content {
        match part {
            ContentPart::Text(t) => out.push_str(&esc(t)),
            ContentPart::Image => return Err("image input is not supported".into()),
            // Rendered as reasoning by the assistant branch.
            ContentPart::Thinking { .. } => {}
        }
    }
    Ok(out)
}

fn reasoning_text(msg: &ChatMessage) -> String {
    if let Some(r) = msg.reasoning_content.as_deref().filter(|r| !r.is_empty()) {
        return esc(r);
    }
    msg.content
        .iter()
        .filter_map(|p| match p {
            ContentPart::Thinking { text, .. } => Some(esc(text)),
            _ => None,
        })
        .collect()
}

fn strength(effort: ReasoningEffort) -> u32 {
    match effort {
        ReasoningEffort::Low => 8,
        ReasoningEffort::Medium => 32,
        ReasoningEffort::High => 256,
        ReasoningEffort::XHigh | ReasoningEffort::Max => 512,
    }
}

fn selected_tools(opts: &RenderOptions) -> Result<Vec<&ToolDefinition>, String> {
    match &opts.tool_choice {
        ToolChoice::None => Ok(Vec::new()),
        ToolChoice::Auto | ToolChoice::Required => Ok(opts.tools.iter().collect()),
        ToolChoice::Named(name) => {
            let found: Vec<_> = opts.tools.iter().filter(|t| t.function.name == *name).collect();
            if found.is_empty() {
                return Err(format!("tool_choice requested unknown function {name:?}"));
            }
            Ok(found)
        }
    }
}

fn function_line(tool: &ToolDefinition) -> String {
    let f = &tool.function;
    let params = match &f.parameters {
        Value::Null => tojson_empty_schema(),
        Value::Object(m) if m.is_empty() => tojson_empty_schema(),
        Value::Object(m) if !m.contains_key("additionalProperties") => {
            let mut s = tojson(&f.parameters);
            s.pop();
            s.push_str(", \"additionalProperties\": false}");
            s
        }
        other => tojson(other),
    };
    format!(
        "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
        esc(&tojson(&Value::String(f.name.clone()))),
        esc(&tojson(&Value::String(f.description.clone()))),
        esc(&params)
    )
}

fn tojson_empty_schema() -> String {
    "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".into()
}

const TOOL_INTRO: &str = "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n\
String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
Here are the functions available in JSONSchema format:\n";

const TOOL_OUTRO: &str = "\n\n\
Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n\
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n\
to=example_tool_name_1.example_function_name_1\n\n\
<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\
<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls>\n\n\
to=example_tool_name_2.example_function_name_2\n\n\
<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n\
<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n\
<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls>\n\n\
Tool Use Constraints:\n\
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";

fn tool_definitions(tools: &[&ToolDefinition]) -> String {
    let mut out = String::from(TOOL_INTRO);
    out.push_str("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for tool in tools {
        out.push_str(&function_line(tool));
    }
    out.push_str(TOOL_OUTRO);
    out
}

fn valid_recipients(tools: &[&ToolDefinition]) -> String {
    let mut out = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    let mut names = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    if let Some(first) = tools.first() {
        names.push(format!(
            "\"{}\"",
            esc_header(&format!("[func_name] (e.g., {})", first.function.name))
        ));
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    names.push("\"user\"".into());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str("\n# Valid recipients: ");
    out.push_str(&names.join(", "));
    out.push('.');
    out
}

/// Arguments as an ordered object, whether the client sent a JSON string or a value.
fn argument_map(args: &Value) -> Result<Map<String, Value>, String> {
    let value = match args {
        Value::String(s) if s.trim().is_empty() => return Ok(Map::new()),
        Value::String(s) => serde_json::from_str(s)
            .map_err(|e| format!("tool call arguments are not valid JSON: {e}"))?,
        Value::Null => return Ok(Map::new()),
        other => other.clone(),
    };
    match value {
        Value::Object(m) => Ok(m),
        _ => Err("tool call arguments must be a JSON object".into()),
    }
}

fn render_invoke(name: &str, args: &Value, out: &mut String) -> Result<(), String> {
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&esc_attr(name));
    out.push_str("\">\n");
    for (k, v) in argument_map(args)? {
        out.push_str("<atem:parameter name=\"");
        out.push_str(&esc_attr(&k));
        out.push_str("\">");
        match &v {
            Value::String(s) => out.push_str(&esc(s)),
            other => out.push_str(&esc(&tojson(other))),
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(())
}

/// Render a conversation with the generation prompt appended.
pub fn render_glimmer_chat(messages: &[ChatMessage], opts: &RenderOptions) -> Result<ChatPrompt, String> {
    if messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    let tools = selected_tools(opts)?;

    let (instructions, rest) = if messages[0].role == Role::System {
        let text = body_text(&messages[0])?
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH");
        (text, &messages[1..])
    } else {
        (String::new(), messages)
    };

    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if !instructions.is_empty() {
        parts.push(instructions.clone());
    }
    if !tools.is_empty() {
        parts.push(tool_definitions(&tools));
    }
    if let Some(ResponseFormat::JsonSchema(schema)) = &opts.response_format {
        let inner = schema.get("schema").unwrap_or(schema);
        parts.push(format!(
            "In your final response to the user's latest message the output must adhere to the following json schema: {}",
            esc(&tojson(inner))
        ));
    }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {}.", strength(opts.reasoning_effort)));
    }
    parts.push(valid_recipients(&tools));

    let mut out = format!("<|start|>system<|message|>{}<|eot|>", parts.join("\n\n"));

    for (i, msg) in rest.iter().enumerate() {
        let next_same_role = rest.get(i + 1).is_some_and(|n| n.role == msg.role);
        match msg.role {
            Role::System => {
                out.push_str("<|start|>system<|message|>");
                out.push_str(&body_text(msg)?);
                out.push_str("<|eot|>");
            }
            Role::User => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&body_text(msg)?);
                out.push_str("<|eot|>");
            }
            Role::Tool => {
                let name = msg
                    .tool_call_id
                    .as_deref()
                    .map(|id| {
                        messages
                            .iter()
                            .flat_map(|m| &m.tool_calls)
                            .filter(|c| c.id == id)
                            .last()
                            .map_or(id, |c| c.function.name.as_str())
                    })
                    .filter(|n| !n.is_empty())
                    .ok_or("tool message has no name and no matching tool_call_id")?;
                out.push_str("<|start|>tool ");
                out.push_str(&esc_header(name));
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(&esc_attr(name));
                out.push_str("\">\n");
                out.push_str(&body_text(msg)?);
                out.push_str("\n</tool_output><|eot|>");
            }
            Role::Assistant => {
                let reasoning = reasoning_text(msg);
                if !reasoning.is_empty() {
                    out.push_str("<|start|>assistant to=self<|message|>");
                    out.push_str(&reasoning);
                    out.push_str("<|eom|>");
                }
                let body = body_text(msg)?;
                if !msg.tool_calls.is_empty() {
                    if !body.is_empty() {
                        out.push_str("<|start|>assistant to=commentary<|message|>");
                        out.push_str(&body);
                        out.push_str("<|eom|>");
                    }
                    for (n, call) in msg.tool_calls.iter().enumerate() {
                        out.push_str("<|start|>assistant to=");
                        out.push_str(&esc_header(&call.function.name));
                        out.push_str("<|message|>");
                        render_invoke(&call.function.name, &call.function.arguments, &mut out)?;
                        let last = n + 1 == msg.tool_calls.len();
                        out.push_str(if last && !next_same_role { "<|eot|>" } else { "<|eom|>" });
                    }
                } else if !body.is_empty() || reasoning.is_empty() {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&body);
                    out.push_str("<|eot|>");
                }
            }
        }
    }

    out.push_str("<|start|>assistant");
    Ok(ChatPrompt::escaped(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::template::{ToolCall, ToolCallFunction, ToolFunctionSpec};
    use crate::tokenizer::Tokenizer;
    use serde_json::json;

    fn opts(effort: ReasoningEffort) -> RenderOptions {
        RenderOptions { reasoning_effort: effort, ..Default::default() }
    }

    #[test]
    fn plain_chat_matches_the_cli_prompt() {
        let msgs = [ChatMessage::system("Be brief."), ChatMessage::user("hi <|eot|>")];
        let got = render_glimmer_chat(&msgs, &opts(ReasoningEffort::XHigh)).unwrap().to_string();
        let want = Tokenizer::format_glimmer_chat("hi <|eot|>", Some("Be brief."), 512);
        assert_eq!(got, want);
    }

    #[test]
    fn tools_history_and_results_follow_the_template() {
        let mut o = opts(ReasoningEffort::Low);
        o.tools = vec![ToolDefinition {
            function: ToolFunctionSpec {
                name: "read".into(),
                description: "Read a file".into(),
                parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            },
        }];
        let mut call = ChatMessage::assistant("");
        call.reasoning_content = Some("look".into());
        call.tool_calls = vec![ToolCall {
            id: "c1".into(),
            function: ToolCallFunction {
                name: "read".into(),
                arguments: Value::String(r#"{"path":"a.rs","limit":3}"#.into()),
            },
        }];
        let msgs = [ChatMessage::user("go"), call, ChatMessage::tool_result("c1", "body")];
        let got = render_glimmer_chat(&msgs, &o).unwrap().to_string();
        assert!(got.contains("\"additionalProperties\": false}"));
        assert!(got.contains("\"[func_name] (e.g., read)\", \"user\"."));
        assert!(got.contains("Reasoning strength: 8."));
        assert!(got.ends_with(
            "<|start|>user<|message|>go<|eot|>\
             <|start|>assistant to=self<|message|>look<|eom|>\
             <|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name=\"read\">\n\
             <atem:parameter name=\"path\">a.rs</atem:parameter>\n\
             <atem:parameter name=\"limit\">3</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls><|eot|>\
             <|start|>tool read<|message|><tool_output name=\"read\">\nbody\n</tool_output><|eot|>\
             <|start|>assistant"
        ));
    }
}
