//! End-to-end GPU-free integration tests for the OpenAI-compatible HTTP/SSE
//! server using `FakeChatBackend` over real localhost TCP sockets.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};

use swik::sampling::SamplingParams;
use swik::server::engine::{
    BackendRequest, BackendStats, BackendStepControl, ChatBackend, Dialect, ModelInfo,
    ServerEngine,
};
use swik::server::fake::{
    build_nano_test_tokenizer, FakeBehavior, FakeChatBackend, FakeTrace,
};
use swik::server::http::{HttpServer, HttpServerHandle};
use swik::server::parser::ControlTokenIds;
use swik::server::template::{ChatPrompt, ReasoningEffort};
use swik::tokenizer::Tokenizer;

fn start_server(backend: impl ChatBackend + Send + 'static) -> (ServerEngine, HttpServerHandle, SocketAddr) {
    let engine = ServerEngine::spawn(Box::new(backend));
    let http = HttpServer::bind("127.0.0.1:0", engine.handle()).expect("bind ephemeral port");
    let addr = http.local_addr();
    let handle = http.spawn();
    (engine, handle, addr)
}

fn http_request(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String, String) {
    http_request_from(None, addr, method, path, body)
}

/// Like `http_request`, sent as a browser page from `origin` would send it.
fn http_request_from(
    origin: Option<&str>,
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let payload = body.unwrap_or("");
    let origin = origin.map_or(String::new(), |o| format!("Origin: {o}\r\n"));
    let raw = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{origin}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n{origin}Connection: close\r\n\r\n")
    };
    stream.write_all(raw.as_bytes()).unwrap();
    stream.flush().unwrap();

    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let (headers, body) = resp.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = headers
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, headers.to_string(), body.to_string())
}

fn parse_sse_events(body: &str) -> (Vec<Value>, bool) {
    let mut chunks = Vec::new();
    let mut saw_done = false;
    for line in body.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data.trim() == "[DONE]" {
                saw_done = true;
            } else {
                chunks.push(serde_json::from_str(data).expect("valid SSE JSON chunk"));
            }
        }
    }
    (chunks, saw_done)
}

#[test]
fn models_health_cors_and_404_endpoints() {
    let backend = FakeChatBackend::demo("NemoChonk-Nano-95B", 32768);
    let (_engine, _http, addr) = start_server(backend);

    let (status, _, body) = http_request(addr, "GET", "/v1/models", None);
    assert_eq!(status, 200);
    let json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["object"], "list");
    assert_eq!(json["data"][0]["id"], "NemoChonk-Nano-95B");
    assert_eq!(json["data"][0]["max_model_len"], 32768);

    let (status, _, body) = http_request(addr, "GET", "/health", None);
    assert_eq!(status, 200);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model"], "NemoChonk-Nano-95B");

    let chat = "/v1/chat/completions";
    let chat_body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;

    let (status, headers, _) = http_request(addr, "OPTIONS", chat, None);
    assert_eq!(status, 204);
    assert!(!headers.contains("Access-Control-Allow-Origin"));

    let local = Some("http://localhost:3000");
    for (method, body, expected) in [("OPTIONS", None, 204), ("POST", Some(chat_body), 200)] {
        let (status, headers, _) = http_request_from(local, addr, method, chat, body);
        assert_eq!(status, expected, "{method}");
        assert!(headers.contains("Access-Control-Allow-Origin: http://localhost:3000\r\n"));
    }

    let other = Some("https://example.com");
    for (method, body) in [("OPTIONS", None), ("POST", Some(chat_body))] {
        let (status, headers, _) = http_request_from(other, addr, method, chat, body);
        assert_eq!(status, 403, "{method}");
        assert!(!headers.contains("Access-Control-Allow-Origin"));
    }

    let (status, _, body) = http_request(addr, "GET", "/v1/unknown", None);
    assert_eq!(status, 404);
    let err: Value = serde_json::from_str(&body).unwrap();
    assert!(err["error"]["message"].as_str().unwrap().contains("unknown"));
}

#[test]
fn non_streaming_and_streaming_split_thinking_and_answer_in_korean() {
    let reply = "[THINK]단계별로 계산해 보자: 17 * 23 = 391.[/THINK]답은 391입니다.";
    let backend = FakeChatBackend::new(
        "NemoChonk-Nano-95B",
        8192,
        FakeBehavior::Fixed(reply.into()),
    );
    let (_engine, _http, addr) = start_server(backend);

    // Non-streaming
    let req_body = json!({
        "model": "NemoChonk-Nano-95B",
        "messages": [{"role": "user", "content": "17 * 23?"}]
    })
    .to_string();
    let (status, _, body) = http_request(addr, "POST", "/v1/chat/completions", Some(&req_body));
    assert_eq!(status, 200);
    let resp: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(resp["object"], "chat.completion");
    assert_eq!(resp["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        resp["choices"][0]["message"]["reasoning_content"],
        "단계별로 계산해 보자: 17 * 23 = 391."
    );
    assert_eq!(resp["choices"][0]["message"]["content"], "답은 391입니다.");
    assert!(resp["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(resp["usage"]["completion_tokens"].as_u64().unwrap() > 0);
    assert!(resp["timings"]["predicted_per_second"].as_f64().unwrap() >= 0.0);

    // Streaming SSE with usage
    let stream_body = json!({
        "model": "NemoChonk-Nano-95B",
        "messages": [{"role": "user", "content": "17 * 23?"}],
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();
    let (status, headers, body) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&stream_body));
    assert_eq!(status, 200);
    assert!(headers.contains("text/event-stream"));
    let (chunks, saw_done) = parse_sse_events(&body);
    assert!(saw_done);
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");

    let mut streamed_reasoning = String::new();
    let mut streamed_content = String::new();
    let mut finish_reason = None;
    let mut saw_usage = false;
    for chunk in &chunks {
        if let Some(c) = chunk["choices"].as_array().and_then(|a| a.first()) {
            if let Some(r) = c["delta"]["reasoning_content"].as_str() {
                streamed_reasoning.push_str(r);
            }
            if let Some(s) = c["delta"]["content"].as_str() {
                streamed_content.push_str(s);
            }
            if let Some(fr) = c["finish_reason"].as_str() {
                finish_reason = Some(fr.to_string());
            }
        }
        if chunk.get("usage").is_some() {
            saw_usage = true;
        }
    }
    assert_eq!(streamed_reasoning, "단계별로 계산해 보자: 17 * 23 = 391.");
    assert_eq!(streamed_content, "답은 391입니다.");
    assert_eq!(finish_reason.as_deref(), Some("stop"));
    assert!(saw_usage);
}

#[test]
fn multi_turn_coding_agent_read_edit_test_workflow() {
    // Simulates a real coding agent loop:
    // Turn 1: agent asks to fix bug -> model emits read_file tool call (streamed)
    // Turn 2: agent returns file content -> model emits edit_file tool call
    // Turn 3: agent returns edit ok -> model emits run_test tool call
    // Turn 4: agent returns test pass -> model emits final answer
    let script = VecDeque::from(vec![
        r#"[THINK]First read src/math.rs.[/THINK][TOOL_CALLS]read_file[ARGS]{"path": "src/math.rs"}"#.into(),
        r#"[THINK]Found bug: returns a - b instead of a + b.[/THINK][TOOL_CALLS]edit_file[ARGS]{"path": "src/math.rs", "old": "a - b", "new": "a + b"}"#.into(),
        r#"[THINK]Run tests to verify.[/THINK][TOOL_CALLS]run_test[ARGS]{"cmd": "cargo test"}"#.into(),
        r#"[THINK]All tests pass.[/THINK]Fixed `add` in `src/math.rs` and verified with `cargo test`."#.into(),
    ]);
    let trace = Arc::new(FakeTrace::default());
    let backend = FakeChatBackend::new("NemoChonk-Nano-95B", 16384, FakeBehavior::Scripted(script))
        .with_trace(Arc::clone(&trace));
    let (_engine, _http, addr) = start_server(backend);

    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}}
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_test",
                "description": "Run tests",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
            }
        }
    ]);

    let mut messages = vec![
        json!({"role": "system", "content": "You are a coding agent."}),
        json!({"role": "user", "content": "Fix add() in src/math.rs and run tests."}),
    ];

    // Turn 1 (streaming tool call)
    let body1 = json!({
        "model": "NemoChonk-Nano-95B",
        "messages": messages,
        "tools": tools,
        "stream": true
    })
    .to_string();
    let (status, _, sse1) = http_request(addr, "POST", "/v1/chat/completions", Some(&body1));
    assert_eq!(status, 200);
    let (chunks1, done1) = parse_sse_events(&sse1);
    assert!(done1);
    let mut tc1_id = String::new();
    let mut tc1_name = String::new();
    let mut tc1_args = String::new();
    let mut finish1 = String::new();
    for ch in &chunks1 {
        if let Some(choice) = ch["choices"].as_array().and_then(|a| a.first()) {
            if let Some(arr) = choice["delta"]["tool_calls"].as_array() {
                for tc in arr {
                    if let Some(id) = tc["id"].as_str() {
                        tc1_id = id.to_string();
                    }
                    if let Some(name) = tc["function"]["name"].as_str() {
                        tc1_name = name.to_string();
                    }
                    if let Some(args) = tc["function"]["arguments"].as_str() {
                        tc1_args.push_str(args);
                    }
                }
            }
            if let Some(fr) = choice["finish_reason"].as_str() {
                finish1 = fr.to_string();
            }
        }
    }
    assert_eq!(finish1, "tool_calls");
    assert_eq!(tc1_name, "read_file");
    let parsed_args1: Value = serde_json::from_str(&tc1_args).unwrap();
    assert_eq!(parsed_args1["path"], "src/math.rs");

    messages.push(json!({
        "role": "assistant",
        "content": null,
        "reasoning_content": "First read src/math.rs.",
        "tool_calls": [{
            "id": tc1_id,
            "type": "function",
            "function": {"name": tc1_name, "arguments": tc1_args}
        }]
    }));
    messages.push(json!({
        "role": "tool",
        "tool_call_id": tc1_id,
        "content": "pub fn add(a: i32, b: i32) -> i32 { a - b }"
    }));

    // Turn 2 (non-streaming edit_file)
    let body2 = json!({"model": "NemoChonk-Nano-95B", "messages": messages, "tools": tools}).to_string();
    let (status, _, raw2) = http_request(addr, "POST", "/v1/chat/completions", Some(&body2));
    assert_eq!(status, 200);
    let r2: Value = serde_json::from_str(&raw2).unwrap();
    assert_eq!(r2["choices"][0]["finish_reason"], "tool_calls");
    assert!(r2["choices"][0]["message"]["content"].is_null());
    let tc2 = &r2["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc2["function"]["name"], "edit_file");
    let tc2_id = tc2["id"].as_str().unwrap().to_string();
    messages.push(r2["choices"][0]["message"].clone());
    messages.push(json!({"role": "tool", "tool_call_id": tc2_id, "content": "updated src/math.rs"}));

    // Turn 3 (run_test)
    let body3 = json!({"model": "NemoChonk-Nano-95B", "messages": messages, "tools": tools}).to_string();
    let (status, _, raw3) = http_request(addr, "POST", "/v1/chat/completions", Some(&body3));
    assert_eq!(status, 200);
    let r3: Value = serde_json::from_str(&raw3).unwrap();
    assert_eq!(r3["choices"][0]["finish_reason"], "tool_calls");
    let tc3 = &r3["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc3["function"]["name"], "run_test");
    let tc3_id = tc3["id"].as_str().unwrap().to_string();
    messages.push(r3["choices"][0]["message"].clone());
    messages.push(json!({"role": "tool", "tool_call_id": tc3_id, "content": "test result: ok. 1 passed"}));

    // Turn 4 (final answer)
    let body4 = json!({"model": "NemoChonk-Nano-95B", "messages": messages, "tools": tools}).to_string();
    let (status, _, raw4) = http_request(addr, "POST", "/v1/chat/completions", Some(&body4));
    assert_eq!(status, 200);
    let r4: Value = serde_json::from_str(&raw4).unwrap();
    assert_eq!(r4["choices"][0]["finish_reason"], "stop");
    assert!(r4["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("Fixed `add`"));

    // Confirm all 4 prompts were formatted with Nano's tags in multi-turn order.
    let prompts = trace.requests_started.lock().unwrap();
    assert_eq!(prompts.len(), 4);
    assert!(prompts[3].contains("[AVAILABLE_TOOLS]"));
    assert!(prompts[3].contains("[TOOL_CALLS]read_file[ARGS]"));
    assert!(prompts[3].contains("[TOOL_RESULTS]updated src/math.rs[/TOOL_RESULTS]"));
    assert!(prompts[3].contains("[TOOL_RESULTS]test result: ok. 1 passed[/TOOL_RESULTS]"));
}

#[test]
fn sampling_params_and_greedy_terminal_parity() {
    let trace = Arc::new(FakeTrace::default());
    let logits = vec![
        ("X".into(), 1.0),
        ("Y".into(), 5.0),
        ("Z".into(), 4.5),
    ];
    let backend = FakeChatBackend::new(
        "NemoChonk-Nano-95B",
        4096,
        FakeBehavior::LogitDriven {
            step_logits: logits.clone(),
            steps: 10,
        },
    )
    .with_trace(Arc::clone(&trace));
    let (_engine, _http, addr) = start_server(backend);

    // 1. Default Nano sampling (temp=1.0, top_p=1.0, top_k=0, min_p=0.005)
    let def_req = json!({
        "model": "NemoChonk-Nano-95B",
        "messages": [{"role": "user", "content": "sample default"}]
    })
    .to_string();
    let (status, _, _) = http_request(addr, "POST", "/v1/chat/completions", Some(&def_req));
    assert_eq!(status, 200);

    // 2. Explicit sampling overrides
    let custom_req = json!({
        "model": "NemoChonk-Nano-95B",
        "messages": [{"role": "user", "content": "sample custom"}],
        "temperature": 0.8,
        "top_p": 0.9,
        "top_k": 2,
        "min_p": 0.01,
        "seed": 77
    })
    .to_string();
    let (status, _, _) = http_request(addr, "POST", "/v1/chat/completions", Some(&custom_req));
    assert_eq!(status, 200);

    // 3. Greedy request over HTTP compared to direct backend run
    let greedy_req = json!({
        "model": "NemoChonk-Nano-95B",
        "messages": [{"role": "user", "content": "greedy check"}],
        "reasoning_effort": "low",
        "temperature": 0.0
    })
    .to_string();
    let (status, _, greedy_raw) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&greedy_req));
    assert_eq!(status, 200);
    let greedy_json: Value = serde_json::from_str(&greedy_raw).unwrap();
    let server_answer = greedy_json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    let mut direct = FakeChatBackend::new(
        "NemoChonk-Nano-95B",
        4096,
        FakeBehavior::LogitDriven {
            step_logits: logits,
            steps: 10,
        },
    );
    let rendered =
        r#"[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]greedy check[/INST]"#;
    let prompt_tokens = direct.tokenizer().encode(rendered, Some(true));
    let server_prompt_tokens = trace.last_prompt_tokens.lock().unwrap().clone();
    assert_eq!(
        server_prompt_tokens, prompt_tokens,
        "server prompt tokens must match terminal nano_run tokens identically"
    );

    let mut direct_bytes = Vec::new();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    direct
        .generate(
            &BackendRequest {
                prompt_tokens,
                max_tokens: 10,
                sampling: SamplingParams::greedy(),
                ignore_eos: false,
                system_prompt_tokens: None,
            },
            &cancel,
            &mut |_tid, b| {
                direct_bytes.extend_from_slice(b);
                Ok(BackendStepControl::Continue)
            },
        )
        .unwrap();
    assert_eq!(server_answer, String::from_utf8(direct_bytes).unwrap());

    let seen = trace.sampling_seen.lock().unwrap();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0], SamplingParams::nano_default());
    assert_eq!(seen[1].temperature, 0.8);
    assert_eq!(seen[1].top_p, 0.9);
    assert_eq!(seen[1].top_k, 2);
    assert!((seen[1].min_p - 0.01).abs() < 1e-6);
    assert_eq!(seen[1].seed, Some(77));
    assert!(seen[2].is_greedy());
}

#[test]
fn client_disconnect_stops_active_streaming_generation_immediately() {
    let trace = Arc::new(FakeTrace::default());
    let long_reply = "W".repeat(500);
    let backend = FakeChatBackend::new("NemoChonk-Nano-95B", 4096, FakeBehavior::Fixed(long_reply))
        .with_token_delay(Duration::from_millis(8))
        .with_trace(Arc::clone(&trace));
    let (_engine, _http, addr) = start_server(backend);

    let mut stream = TcpStream::connect(addr).unwrap();
    let body = json!({
        "model": "NemoChonk-Nano-95B",
        "messages": [{"role": "user", "content": "write 500 tokens"}],
        "max_tokens": 500,
        "stream": true
    })
    .to_string();
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(raw.as_bytes()).unwrap();
    stream.flush().unwrap();

    // Read headers + first 3 SSE data lines, then drop the TCP connection abruptly.
    let mut reader = BufReader::new(stream);
    let mut data_lines = 0usize;
    let mut line = String::new();
    while data_lines < 3 {
        line.clear();
        let n = reader.read_line(&mut line).unwrap();
        assert!(n > 0);
        if line.starts_with("data: ") {
            data_lines += 1;
        }
    }
    drop(reader);

    // Give the engine a moment to observe cancellation and finish its current step.
    thread::sleep(Duration::from_millis(120));
    let generated = trace.total_tokens_generated.load(Ordering::Relaxed);
    assert!(
        generated < 40,
        "expected generation to halt quickly after client disconnect, generated {generated} of 500"
    );
    assert_eq!(trace.active_now.load(Ordering::SeqCst), 0);
}

#[test]
fn concurrent_http_requests_are_queued_and_serialized() {
    let trace = Arc::new(FakeTrace::default());
    let backend = FakeChatBackend::new(
        "NemoChonk-Nano-95B",
        4096,
        FakeBehavior::Dynamic(Box::new(|prompt, _| {
            if let Some(pos) = prompt.find("tag=") {
                format!("ack:{}", &prompt[pos..pos + 5])
            } else {
                "ack".into()
            }
        })),
    )
    .with_token_delay(Duration::from_millis(3))
    .with_trace(Arc::clone(&trace));
    let (_engine, _http, addr) = start_server(backend);

    let mut handles = Vec::new();
    for i in 0..4usize {
        handles.push(thread::spawn(move || {
            let body = json!({
                "model": "NemoChonk-Nano-95B",
                "messages": [{"role": "user", "content": format!("tag={i}")}]
            })
            .to_string();
            let (status, _, resp) =
                http_request(addr, "POST", "/v1/chat/completions", Some(&body));
            assert_eq!(status, 200);
            let v: Value = serde_json::from_str(&resp).unwrap();
            (i, v["choices"][0]["message"]["content"].as_str().unwrap().to_string())
        }));
    }

    for h in handles {
        let (i, answer) = h.join().unwrap();
        assert_eq!(answer, format!("ack:tag={i}"));
    }
    assert_eq!(trace.max_concurrent.load(Ordering::SeqCst), 1);
    assert_eq!(trace.requests_started.lock().unwrap().len(), 4);
}

#[test]
fn chunked_transfer_encoding_and_hundred_tool_calls_over_http() {
    let mut counter = 0usize;
    let backend = FakeChatBackend::new(
        "NemoChonk-Nano-95B",
        4096,
        FakeBehavior::Dynamic(Box::new(move |_prompt, _| {
            let i = counter;
            counter += 1;
            format!(
                r#"[THINK]call {i}[/THINK][TOOL_CALLS]read_file[ARGS]{{"path": "src/f_{i}.rs", "line": {i}}}"#
            )
        })),
    );
    let (_engine, _http, addr) = start_server(backend);

    // Chunked transfer encoding test
    let json_body = json!({
        "model": "NemoChonk-Nano-95B",
        "messages": [{"role": "user", "content": "chunked test"}]
    })
    .to_string();
    let mid = json_body.len() / 2;
    let p1 = &json_body[..mid];
    let p2 = &json_body[mid..];
    let chunked_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
        p1.len(),
        p1,
        p2.len(),
        p2
    );
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(chunked_req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    assert!(resp.starts_with("HTTP/1.1 200 OK"));

    // 100 tool calls over HTTP with 0 malformed calls
    let mut valid_calls = 0usize;
    for _ in 0..100 {
        let req_body = json!({
            "model": "NemoChonk-Nano-95B",
            "messages": [{"role": "user", "content": "call tool"}]
        })
        .to_string();
        let (status, _, body) = http_request(addr, "POST", "/v1/chat/completions", Some(&req_body));
        assert_eq!(status, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        let tc = &v["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["function"]["name"], "read_file");
        let args: Value =
            serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
        assert!(args["path"].as_str().unwrap().starts_with("src/f_"));
        valid_calls += 1;
    }
    assert_eq!(valid_calls, 100);
}

/// One step of a [`TokenBackend`] reply.
enum Step {
    /// A real control token, looked up by its vocabulary entry (`[ARGS]`, ...).
    Control(&'static str),
    /// Ordinary text, one token per byte. Text that spells a control tag stays
    /// text here, which `FakeChatBackend` cannot express.
    Text(&'static str),
    /// Tell the test that this step was reached.
    Signal(mpsc::Sender<()>),
    /// Block until the test drops the paired sender.
    Wait(mpsc::Receiver<()>),
    Panic,
}
use Step::{Control, Panic, Signal, Text, Wait};

/// Backend that replays one scripted token sequence per request, then EOS.
struct TokenBackend {
    tokenizer: Tokenizer,
    replies: VecDeque<Vec<Step>>,
}

impl TokenBackend {
    fn new(replies: impl IntoIterator<Item = Vec<Step>>) -> Self {
        Self {
            tokenizer: build_nano_test_tokenizer(),
            replies: replies.into_iter().collect(),
        }
    }
}

impl ChatBackend for TokenBackend {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: "token-backend".into(),
            context_length: 8192,
            created: 0,
            default_sampling: SamplingParams::greedy(),
            default_reasoning_effort: ReasoningEffort::Low,
            dialect: Dialect::Nano,
        }
    }

    fn tokenize(&self, prompt: &ChatPrompt, add_bos: bool) -> Result<Vec<usize>, String> {
        Ok(prompt.encode(&self.tokenizer, add_bos))
    }

    fn control_token_ids(&self) -> ControlTokenIds {
        ControlTokenIds::from_tokenizer(&self.tokenizer)
    }

    fn generate(
        &mut self,
        req: &BackendRequest,
        _cancel: &AtomicBool,
        on_token: &mut dyn FnMut(usize, &[u8]) -> Result<BackendStepControl, String>,
    ) -> Result<BackendStats, String> {
        let mut stats = BackendStats {
            prompt_tokens: req.prompt_tokens.len(),
            ..Default::default()
        };
        for step in self.replies.pop_front().ok_or("script exhausted")? {
            let ids: Vec<usize> = match step {
                Control(tag) => vec![self.tokenizer.token_to_id[tag]],
                Text(s) => s
                    .chars()
                    .flat_map(|c| self.tokenizer.encode(&c.to_string(), Some(false)))
                    .collect(),
                Signal(tx) => {
                    let _ = tx.send(());
                    continue;
                }
                Wait(gate) => {
                    let _ = gate.recv();
                    continue;
                }
                Panic => panic!("scripted backend panic"),
            };
            for id in ids {
                if stats.completion_tokens >= req.max_tokens {
                    return Ok(stats);
                }
                stats.completion_tokens += 1;
                let bytes = self.tokenizer.decode_token_bytes(id);
                if on_token(id, &bytes)? == BackendStepControl::Stop {
                    stats.stopped_on_callback = true;
                    return Ok(stats);
                }
            }
        }
        stats.stopped_on_eos = true;
        Ok(stats)
    }
}

/// What a client sees for one request, in the same shape for both wire modes.
#[derive(Debug, Default, PartialEq)]
struct Reply {
    status: u16,
    content: String,
    reasoning: String,
    /// `(name, arguments)` in call order.
    calls: Vec<(String, String)>,
    finish_reason: Option<String>,
    error_type: Option<String>,
}

fn chat(addr: SocketAddr, stream: bool, max_tokens: usize) -> Reply {
    let body = json!({
        "messages": [{"role": "user", "content": "go"}],
        "max_tokens": max_tokens,
        "stream": stream
    })
    .to_string();
    let (status, headers, raw) = http_request(addr, "POST", "/v1/chat/completions", Some(&body));
    let mut reply = Reply {
        status,
        ..Default::default()
    };
    let is_sse = headers.contains("text/event-stream");
    let chunks = if is_sse {
        parse_sse_events(&raw).0
    } else {
        vec![serde_json::from_str(&raw).unwrap()]
    };
    for chunk in &chunks {
        if let Some(t) = chunk["error"]["type"].as_str() {
            reply.error_type = Some(t.into());
        }
        let choice = &chunk["choices"][0];
        let msg = &choice[if is_sse { "delta" } else { "message" }];
        reply.content += msg["content"].as_str().unwrap_or("");
        reply.reasoning += msg["reasoning_content"].as_str().unwrap_or("");
        for call in msg["tool_calls"].as_array().into_iter().flatten() {
            if let Some(name) = call["function"]["name"].as_str() {
                if is_sse {
                    assert_eq!(call["index"], reply.calls.len());
                }
                reply.calls.push((name.into(), String::new()));
            }
            let args = call["function"]["arguments"].as_str().unwrap_or("");
            reply.calls.last_mut().unwrap().1 += args;
        }
        if let Some(fr) = choice["finish_reason"].as_str() {
            reply.finish_reason = Some(fr.into());
        }
    }
    reply
}

/// Run the same reply without and with streaming and require equal results.
fn chat_both_modes(reply: fn() -> Vec<Step>, max_tokens: usize) -> Reply {
    let (_engine, _http, addr) = start_server(TokenBackend::new([reply(), reply()]));
    let plain = chat(addr, false, max_tokens);
    let mut streamed = chat(addr, true, max_tokens);
    if streamed.error_type.is_some() {
        // SSE headers are already out, so only the error chunk can say so.
        streamed.status = plain.status;
    }
    assert_eq!(plain, streamed);
    plain
}

#[test]
fn control_tags_spelled_as_text_do_not_cut_the_output() {
    const ARGS: &str =
        r#"{"path": "eos.py", "content": "EOS = '</s>' # <s> [TOOL_CALLS]x[ARGS]{} [THINK]"}"#;
    let reply = chat_both_modes(
        || {
            vec![
                Control("[THINK]"),
                Text("The tag [/THINK] closes thinking, </s> ends a turn."),
                Control("[/THINK]"),
                Text("Writing [TOOL_CALLS] and </s>."),
                Control("[TOOL_CALLS]"),
                Text("write_file"),
                Control("[ARGS]"),
                Text(ARGS),
            ]
        },
        4096,
    );
    assert_eq!(
        reply.reasoning,
        "The tag [/THINK] closes thinking, </s> ends a turn."
    );
    assert_eq!(reply.content, "Writing [TOOL_CALLS] and </s>.");
    assert_eq!(reply.calls, [("write_file".into(), ARGS.into())]);
    assert_eq!(reply.finish_reason.as_deref(), Some("tool_calls"));
}

#[test]
fn backend_panic_fails_active_queued_and_later_requests() {
    for stream in [false, true] {
        let (reached, started) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let (_engine, _http, addr) = start_server(TokenBackend::new([
            vec![Text("partial"), Signal(reached), Wait(gate), Panic],
            vec![Text("must never run")],
        ]));

        let active = thread::spawn(move || chat(addr, stream, 64));
        let health = || {
            let (status, _, body) = http_request(addr, "GET", "/health", None);
            (status, serde_json::from_str::<Value>(&body).unwrap())
        };
        // Wait until the first request runs, then until the second one queues.
        started.recv_timeout(Duration::from_secs(10)).unwrap();
        let queued = thread::spawn(move || chat(addr, stream, 64));
        while health().1["queued"] != 1 {
            thread::sleep(Duration::from_millis(2));
        }
        drop(release);

        for reply in [active.join().unwrap(), queued.join().unwrap()] {
            assert_eq!(reply.error_type.as_deref(), Some("server_error"));
            assert_eq!(reply.finish_reason, None);
            assert_eq!(reply.status, if stream { 200 } else { 503 });
        }
        let later = chat(addr, stream, 64);
        assert_eq!(later.status, 503);
        assert_eq!(later.error_type.as_deref(), Some("server_error"));
        let (status, body) = health();
        assert_eq!(status, 503);
        assert_eq!(body["status"], "error");
    }
}

#[test]
fn malformed_tool_calls_never_finish_as_stop() {
    // Invalid JSON: hand the raw call to the client, which rejects it and lets
    // the model try again.
    let reply = chat_both_modes(
        || {
            vec![
                Control("[TOOL_CALLS]"),
                Text("edit_file"),
                Control("[ARGS]"),
                Text(r#"{"path": "a.rs",}"#),
            ]
        },
        4096,
    );
    assert_eq!(reply.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(
        reply.calls,
        [("edit_file".into(), r#"{"path": "a.rs",}"#.into())]
    );

    // No `[ARGS]` at all, between two good calls.
    let reply = chat_both_modes(
        || {
            vec![
                Control("[TOOL_CALLS]"),
                Text("first"),
                Control("[ARGS]"),
                Text("{\"n\": 1}"),
                Control("[TOOL_CALLS]"),
                Text("edit_file"),
                Control("[TOOL_CALLS]"),
                Text("last"),
                Control("[ARGS]"),
                Text("{\"n\": 3}"),
            ]
        },
        4096,
    );
    assert_eq!(reply.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(
        reply.calls,
        [
            ("first".into(), "{\"n\": 1}".into()),
            ("edit_file".into(), String::new()),
            ("last".into(), "{\"n\": 3}".into()),
        ]
    );

    // Without a tool name there is no call to hand over, so it is an error.
    let reply = chat_both_modes(
        || vec![Control("[TOOL_CALLS]"), Text(r#"[{"name": "edit_file", "#)],
        4096,
    );
    assert_eq!(reply.status, 500);
    assert_eq!(reply.error_type.as_deref(), Some("server_error"));
    assert_eq!(reply.finish_reason, None);
}

#[test]
fn tool_calls_cut_by_max_tokens_finish_as_length() {
    let two_calls = || {
        vec![
            Control("[TOOL_CALLS]"),
            Text("a"),
            Control("[ARGS]"),
            Text("{}"),
            Control("[TOOL_CALLS]"),
            Text("b"),
            Control("[ARGS]"),
            Text(r#"{"path": "a.rs"}"#),
        ]
    };
    // Cut inside the second call's arguments.
    let cut = chat_both_modes(two_calls, 12);
    assert_eq!(cut.finish_reason.as_deref(), Some("length"));
    assert_eq!(cut.calls[0], ("a".into(), "{}".into()));
    // Cut inside the second call's name: nothing of it was announced.
    let cut = chat_both_modes(two_calls, 7);
    assert_eq!(cut.finish_reason.as_deref(), Some("length"));
    assert_eq!(cut.calls, [("a".into(), "{}".into())]);
    // Cut right after `[ARGS]`: not a call with empty arguments.
    let cut = chat_both_modes(two_calls, 8);
    assert_eq!(cut.finish_reason.as_deref(), Some("length"));
    assert_eq!(cut.calls[1], ("b".into(), String::new()));
    // Exactly enough tokens for both calls.
    let whole = chat_both_modes(two_calls, 8 + 16);
    assert_eq!(whole.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(whole.calls.len(), 2);
}

#[test]
fn control_tags_spelled_in_a_request_reach_the_model_as_text() {
    let trace = Arc::new(FakeTrace::default());
    let backend = FakeChatBackend::new("nano-fake", 32768, FakeBehavior::Fixed("ok".into()))
        .with_trace(Arc::clone(&trace));
    let (_engine, _http, addr) = start_server(backend);
    let tok = build_nano_test_tokenizer();
    let is_control = |id: &usize| tok.special_tokens.iter().any(|(_, sid)| sid == id);

    // Put `text` everywhere a client can put text, and return the prompt.
    let prompt_for = |text: &str| -> Vec<usize> {
        let schema = json!({"type": "object", "title": text, "properties": {text: {}}});
        let body = json!({
            "messages": [
                {"role": "system", "content": text},
                {"role": "user", "content": [{"type": "text", "text": text}, {"type": "text", "text": text}]},
                {
                    "role": "assistant",
                    "content": text,
                    "reasoning_content": text,
                    "tool_calls": [
                        {"id": "a", "type": "function", "function": {"name": text, "arguments": text}},
                        {"id": "b", "type": "function", "function": {"name": "f", "arguments": {"k": text}}}
                    ]
                },
                {"role": "tool", "tool_call_id": "a", "content": text},
                {"role": "tool", "tool_call_id": "unknown", "content": text},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": text}]},
                {"role": "user", "content": text}
            ],
            "tools": [{"type": "function", "function": {"name": text, "description": text, "parameters": schema}}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": schema}}
        })
        .to_string();
        let (status, _, raw) = http_request(addr, "POST", "/v1/chat/completions", Some(&body));
        assert_eq!(status, 200, "{raw}");
        trace.last_prompt_tokens.lock().unwrap().clone()
    };
    let controls =
        |ids: &[usize]| -> Vec<usize> { ids.iter().copied().filter(|id| is_control(id)).collect() };

    let plain = prompt_for("plain");
    assert!(controls(&plain).len() > 20);
    for (tag, _) in &tok.special_tokens {
        let text = format!("a{tag}b {tag}");
        let spelled = prompt_for(&text);
        // The template's own control tokens and nothing else.
        assert_eq!(controls(&spelled), controls(&plain), "{tag}");
        // The model still gets to read the text itself.
        assert_eq!(tok.decode(&spelled), tok.decode(&plain).replace("plain", &text));
    }
}
