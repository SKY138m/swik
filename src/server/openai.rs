//! Thin OpenAI-compatible wire adapter for `/v1/models` and
//! `/v1/chat/completions` (both JSON and Server-Sent Events streaming).
//!
//! All inference scheduling, templating, sampling, and output parsing live in
//! the protocol-independent modules (`engine`, `template`, `parser`,
//! `sampling`), keeping this file purely concerned with OpenAI JSON shapes.

use serde_json::{json, Value};

use crate::sampling::SamplingParams;
use crate::server::engine::{ChatRequest, FinishReason, GenerationSummary, ModelInfo};
use crate::server::parser::ParsedDelta;
use crate::server::template::{
    ChatMessage, ContentPart, ReasoningEffort, ResponseFormat, Role, ToolCall, ToolCallFunction,
    ToolChoice, ToolDefinition, ToolFunctionSpec,
};

/// OpenAI wire options that do not affect the core inference request.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpenAiWireOptions {
    pub stream: bool,
    pub include_usage: bool,
}

/// Parse an OpenAI `/v1/chat/completions` JSON request body into a
/// protocol-independent [`ChatRequest`] and [`OpenAiWireOptions`].
pub fn parse_chat_completions_request(
    body: &Value,
    info: &ModelInfo,
) -> Result<(ChatRequest, OpenAiWireOptions), String> {
    let obj = body
        .as_object()
        .ok_or_else(|| "request body must be a JSON object".to_string())?;

    let raw_messages = obj
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "missing or invalid `messages` array".to_string())?;
    if raw_messages.is_empty() {
        return Err("`messages` must contain at least one message".into());
    }

    let mut messages = Vec::with_capacity(raw_messages.len());
    for (idx, item) in raw_messages.iter().enumerate() {
        messages.push(parse_openai_message(item).map_err(|e| format!("messages[{idx}]: {e}"))?);
    }

    let tools = parse_openai_tools(obj.get("tools"))?;
    let tool_choice = parse_openai_tool_choice(obj.get("tool_choice"))?;
    let response_format = parse_response_format(obj.get("response_format"))?;

    let reasoning_effort = match obj.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(ReasoningEffort::parse(s)?),
        Some(_) => return Err("`reasoning_effort` must be a string (low, medium, high, xhigh, or max)".into()),
    };

    let max_tokens = match obj.get("max_completion_tokens").or_else(|| obj.get("max_tokens")) {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| "`max_tokens` must be a non-negative integer".to_string())?;
            if n == 0 {
                return Err("`max_tokens` must be >= 1".into());
            }
            Some(n as usize)
        }
    };

    let mut sampling: SamplingParams = info.default_sampling;
    if let Some(v) = get_opt_field(obj, "temperature") {
        sampling.temperature = parse_f32_field("temperature", v)?;
    }
    if let Some(v) = get_opt_field(obj, "top_p") {
        sampling.top_p = parse_f32_field("top_p", v)?;
    }
    if let Some(v) = get_opt_field(obj, "min_p") {
        sampling.min_p = parse_f32_field("min_p", v)?;
    }
    if let Some(v) = get_opt_field(obj, "top_k") {
        let k = v
            .as_u64()
            .ok_or_else(|| "`top_k` must be a non-negative integer".to_string())?;
        sampling.top_k = k as usize;
    }
    if let Some(v) = get_opt_field(obj, "seed") {
        let s = v
            .as_i64()
            .ok_or_else(|| "`seed` must be an integer".to_string())?;
        sampling.seed = Some(s as u64);
    }
    sampling.validate()?;

    let stop = parse_stop_sequences(obj.get("stop"))?;

    let stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("`stream` must be a boolean".into()),
    };
    let include_usage = obj
        .get("stream_options")
        .and_then(|v| v.as_object())
        .and_then(|so| so.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    Ok((
        ChatRequest {
            messages,
            tools,
            tool_choice,
            response_format,
            reasoning_effort,
            max_tokens,
            sampling,
            stop,
        },
        OpenAiWireOptions {
            stream,
            include_usage,
        },
    ))
}

fn get_opt_field<'a>(obj: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a Value> {
    obj.get(key)
        .filter(|v| !v.is_null())
        .or_else(|| {
            obj.get("extra_body")
                .and_then(|eb| eb.as_object())
                .and_then(|eb| eb.get(key))
                .filter(|v| !v.is_null())
        })
}

fn parse_f32_field(name: &str, v: &Value) -> Result<f32, String> {
    let f = v
        .as_f64()
        .ok_or_else(|| format!("`{name}` must be a number"))?;
    if !f.is_finite() {
        return Err(format!("`{name}` must be finite"));
    }
    Ok(f as f32)
}

fn parse_openai_message(val: &Value) -> Result<ChatMessage, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "message must be a JSON object".to_string())?;
    let role_str = obj
        .get("role")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing `role` string".to_string())?;
    let role = Role::parse_openai(role_str)?;

    let mut content = Vec::new();
    match obj.get("content") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => {
            if !s.is_empty() {
                content.push(ContentPart::Text(s.clone()));
            }
        }
        Some(Value::Array(parts)) => {
            for part in parts {
                let pobj = part
                    .as_object()
                    .ok_or_else(|| "content part must be an object".to_string())?;
                let ptype = pobj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "content part missing `type`".to_string())?;
                match ptype {
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = pobj.get("text").and_then(|v| v.as_str()) {
                            if !t.is_empty() {
                                content.push(ContentPart::Text(t.to_string()));
                            }
                        }
                    }
                    "image" | "image_url" => {
                        content.push(ContentPart::Image);
                    }
                    "thinking" => {
                        let t = pobj
                            .get("thinking")
                            .or_else(|| pobj.get("text"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let closed = pobj
                            .get("closed")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(true);
                        content.push(ContentPart::Thinking { text: t, closed });
                    }
                    other => {
                        return Err(format!("unsupported content part type {other:?}"));
                    }
                }
            }
        }
        Some(other) => {
            // Some clients serialize tool content as a JSON object; stringify it cleanly.
            if role == Role::Tool {
                content.push(ContentPart::Text(other.to_string()));
            } else {
                return Err("`content` must be a string, array, or null".into());
            }
        }
    }

    let reasoning_content = obj
        .get("reasoning_content")
        .or_else(|| obj.get("reasoning"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());

    let mut tool_calls = Vec::new();
    if let Some(Value::Array(arr)) = obj.get("tool_calls") {
        for (i, tc) in arr.iter().enumerate() {
            let tc_obj = tc
                .as_object()
                .ok_or_else(|| format!("tool_calls[{i}] must be an object"))?;
            let id = tc_obj
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let fn_obj = tc_obj
                .get("function")
                .and_then(|v| v.as_object())
                .ok_or_else(|| format!("tool_calls[{i}] missing `function` object"))?;
            let name = fn_obj
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("tool_calls[{i}].function missing `name`"))?
                .to_string();
            let arguments = fn_obj
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
            tool_calls.push(ToolCall {
                id,
                function: ToolCallFunction { name, arguments },
            });
        }
    }

    let tool_call_id = obj
        .get("tool_call_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let prefix = obj.get("prefix").and_then(|v| v.as_bool()).unwrap_or(false);

    Ok(ChatMessage {
        role,
        content,
        reasoning_content,
        tool_calls,
        tool_call_id,
        prefix,
    })
}

fn parse_openai_tools(val: Option<&Value>) -> Result<Vec<ToolDefinition>, String> {
    let Some(val) = val else {
        return Ok(Vec::new());
    };
    if val.is_null() {
        return Ok(Vec::new());
    }
    let arr = val
        .as_array()
        .ok_or_else(|| "`tools` must be an array".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("tools[{i}] must be an object"))?;
        let fn_obj = obj
            .get("function")
            .and_then(|v| v.as_object())
            .ok_or_else(|| format!("tools[{i}] missing `function` object"))?;
        let name = fn_obj
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("tools[{i}].function missing non-empty `name`"))?
            .to_string();
        let description = fn_obj
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let parameters = fn_obj
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
        out.push(ToolDefinition {
            function: ToolFunctionSpec {
                name,
                description,
                parameters,
            },
        });
    }
    Ok(out)
}

fn parse_openai_tool_choice(val: Option<&Value>) -> Result<ToolChoice, String> {
    match val {
        None | Some(Value::Null) => Ok(ToolChoice::Auto),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            other => Err(format!("unsupported `tool_choice` value {other:?}")),
        },
        Some(Value::Object(obj)) => {
            let name = obj
                .get("function")
                .and_then(|f| f.as_object())
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "`tool_choice` object must contain `function.name`".to_string()
                })?;
            Ok(ToolChoice::Named(name.to_string()))
        }
        Some(_) => Err("invalid `tool_choice`".into()),
    }
}

fn parse_response_format(val: Option<&Value>) -> Result<Option<ResponseFormat>, String> {
    let Some(val) = val else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let obj = val
        .as_object()
        .ok_or_else(|| "`response_format` must be an object".to_string())?;
    let rtype = obj
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("text");
    match rtype {
        "text" => Ok(Some(ResponseFormat::Text)),
        "json_object" => Ok(Some(ResponseFormat::JsonObject)),
        "json_schema" => {
            let schema = obj
                .get("json_schema")
                .and_then(|v| v.as_object())
                .and_then(|js| js.get("schema"))
                .cloned()
                .ok_or_else(|| {
                    "`response_format.json_schema.schema` is required".to_string()
                })?;
            Ok(Some(ResponseFormat::JsonSchema(schema)))
        }
        other => Err(format!("unsupported `response_format.type` {other:?}")),
    }
}

fn parse_stop_sequences(val: Option<&Value>) -> Result<Vec<String>, String> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(if s.is_empty() {
            Vec::new()
        } else {
            vec![s.clone()]
        }),
        Some(Value::Array(arr)) => {
            if arr.len() > 4 {
                return Err(format!(
                    "`stop` accepts at most 4 sequences, got {}",
                    arr.len()
                ));
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| "`stop` array entries must be strings".to_string())?;
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        Some(_) => Err("`stop` must be a string or an array of strings".into()),
    }
}

/// Build `GET /v1/models` JSON response.
pub fn build_models_response(info: &ModelInfo) -> Value {
    json!({
        "object": "list",
        "data": [
            {
                "id": info.id,
                "object": "model",
                "created": info.created,
                "owned_by": "swik",
                "max_model_len": info.context_length
            }
        ]
    })
}

/// Build `GET /health` JSON response. `failure` says why the engine stopped.
pub fn build_health_response(info: &ModelInfo, queued: usize, failure: Option<&str>) -> Value {
    json!({
        "status": if failure.is_some() { "error" } else { "ok" },
        "error": failure,
        "model": info.id,
        "context_length": info.context_length,
        "queued": queued
    })
}

/// Build standard OpenAI error JSON envelope.
pub fn build_error_response(message: &str, err_type: &str) -> Value {
    json!({
        "error": {
            "message": message,
            "type": err_type,
            "param": Value::Null,
            "code": Value::Null
        }
    })
}

/// Build non-streaming `POST /v1/chat/completions` JSON response.
pub fn build_completion_response(
    request_id: &str,
    created: u64,
    model_id: &str,
    summary: &GenerationSummary,
) -> Value {
    let content_val = if summary.content.is_empty() && !summary.tool_calls.is_empty() {
        Value::Null
    } else {
        Value::String(summary.content.clone())
    };

    let mut message = serde_json::Map::new();
    message.insert("role".into(), Value::String("assistant".into()));
    message.insert("content".into(), content_val);
    if !summary.reasoning_content.is_empty() {
        message.insert(
            "reasoning_content".into(),
            Value::String(summary.reasoning_content.clone()),
        );
    }
    if !summary.tool_calls.is_empty() {
        let calls: Vec<Value> = summary
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments
                    }
                })
            })
            .collect();
        message.insert("tool_calls".into(), Value::Array(calls));
    }

    json!({
        "id": request_id,
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": Value::Object(message),
                "finish_reason": summary.finish_reason.as_openai_str()
            }
        ],
        "usage": {
            "prompt_tokens": summary.usage.prompt_tokens,
            "completion_tokens": summary.usage.completion_tokens,
            "total_tokens": summary.usage.total_tokens
        },
        "timings": {
            "prompt_n": summary.timings.prompt_n,
            "prompt_ms": summary.timings.prompt_ms,
            "prompt_per_second": summary.timings.prompt_per_second,
            "predicted_n": summary.timings.predicted_n,
            "predicted_ms": summary.timings.predicted_ms,
            "predicted_per_second": summary.timings.predicted_per_second
        }
    })
}

/// Format an SSE `data: ...\n\n` frame for a JSON payload.
pub fn format_sse_data(payload: &Value) -> String {
    format!("data: {}\n\n", payload)
}

pub const SSE_DONE: &str = "data: [DONE]\n\n";

/// Initial SSE chunk announcing `"role": "assistant"`.
pub fn build_sse_role_chunk(request_id: &str, created: u64, model_id: &str) -> Value {
    json!({
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant"
                },
                "finish_reason": Value::Null
            }
        ]
    })
}

/// Incremental SSE chunk for a [`ParsedDelta`].
pub fn build_sse_delta_chunk(
    request_id: &str,
    created: u64,
    model_id: &str,
    delta: &ParsedDelta,
) -> Value {
    let delta_obj = match delta {
        ParsedDelta::Content(s) => json!({ "content": s }),
        ParsedDelta::Reasoning(s) => json!({ "reasoning_content": s }),
        ParsedDelta::ToolCallStart { index, id, name } => json!({
            "tool_calls": [
                {
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": ""
                    }
                }
            ]
        }),
        ParsedDelta::ToolCallArgs { index, delta } => json!({
            "tool_calls": [
                {
                    "index": index,
                    "function": {
                        "arguments": delta
                    }
                }
            ]
        }),
    };

    json!({
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "delta": delta_obj,
                "finish_reason": Value::Null
            }
        ]
    })
}

/// Final choice SSE chunk carrying `finish_reason`.
pub fn build_sse_finish_chunk(
    request_id: &str,
    created: u64,
    model_id: &str,
    finish_reason: FinishReason,
) -> Value {
    json!({
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason.as_openai_str()
            }
        ]
    })
}

/// Optional trailing SSE chunk with `usage` and `timings` (sent when
/// `stream_options.include_usage` is true).
pub fn build_sse_usage_chunk(
    request_id: &str,
    created: u64,
    model_id: &str,
    summary: &GenerationSummary,
) -> Value {
    json!({
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [],
        "usage": {
            "prompt_tokens": summary.usage.prompt_tokens,
            "completion_tokens": summary.usage.completion_tokens,
            "total_tokens": summary.usage.total_tokens
        },
        "timings": {
            "prompt_n": summary.timings.prompt_n,
            "prompt_ms": summary.timings.prompt_ms,
            "prompt_per_second": summary.timings.prompt_per_second,
            "predicted_n": summary.timings.predicted_n,
            "predicted_ms": summary.timings.predicted_ms,
            "predicted_per_second": summary.timings.predicted_per_second
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::engine::Dialect;

    fn test_info() -> ModelInfo {
        ModelInfo {
            id: "NemoChonk-Nano-95B".into(),
            context_length: 32768,
            created: 1700000000,
            default_sampling: SamplingParams::nano_default(),
            default_reasoning_effort: ReasoningEffort::High,
            dialect: Dialect::Nano,
        }
    }

    #[test]
    fn defaults_use_nano_recommended_sampling() {
        let body = json!({
            "model": "NemoChonk-Nano-95B",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let (req, wire) = parse_chat_completions_request(&body, &test_info()).unwrap();
        assert!(!wire.stream);
        assert_eq!(req.sampling.temperature, 1.0);
        assert_eq!(req.sampling.top_p, 1.0);
        assert_eq!(req.sampling.top_k, 0);
        assert!((req.sampling.min_p - 0.005).abs() < 1e-7);
    }

    #[test]
    fn parses_sampling_overrides_and_extra_body() {
        let body = json!({
            "model": "NemoChonk-Nano-95B",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.02,
            "seed": 123,
            "max_completion_tokens": 64,
            "stream": true,
            "stream_options": {"include_usage": true},
            "stop": ["END", "\n\n"]
        });
        let (req, wire) = parse_chat_completions_request(&body, &test_info()).unwrap();
        assert!(wire.stream);
        assert!(wire.include_usage);
        assert_eq!(req.max_tokens, Some(64));
        assert_eq!(req.sampling.temperature, 0.7);
        assert_eq!(req.sampling.top_p, 0.9);
        assert_eq!(req.sampling.top_k, 40);
        assert!((req.sampling.min_p - 0.02).abs() < 1e-7);
        assert_eq!(req.sampling.seed, Some(123));
        assert_eq!(req.stop, vec!["END", "\n\n"]);
    }

    #[test]
    fn rejects_invalid_messages_and_sampling() {
        let empty = json!({"messages": []});
        assert!(parse_chat_completions_request(&empty, &test_info()).is_err());

        let bad_temp = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": -1.0
        });
        assert!(parse_chat_completions_request(&bad_temp, &test_info()).is_err());
    }
}
