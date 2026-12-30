//! Minimal, dependency-free HTTP/1.1 + SSE server for OpenAI-compatible
//! endpoints (`/v1/chat/completions`, `/v1/models`, `/health`).
//!
//! Each accepted TCP connection is handled in its own thread so overlapping
//! clients can submit requests concurrently into the engine's FIFO queue,
//! while client disconnects are detected promptly via non-blocking socket
//! peeks and write errors so the engine aborts wasted work immediately.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::server::engine::{EngineError, EngineHandle, ErrorKind, GenerationEvent, ModelInfo};
use crate::server::openai::{
    build_completion_response, build_error_response, build_health_response, build_models_response,
    build_sse_delta_chunk, build_sse_finish_chunk, build_sse_role_chunk, build_sse_usage_chunk,
    format_sse_data, parse_chat_completions_request, OpenAiWireOptions, SSE_DONE,
};

/// Maximum accepted HTTP request body size (32 MiB — ample for 256K contexts).
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Poll interval for checking client disconnects while waiting on the engine.
const DISCONNECT_POLL: Duration = Duration::from_millis(20);
/// SSE keepalive comment interval while waiting in queue or during long prefill.
const SSE_PING_INTERVAL: Duration = Duration::from_millis(500);

/// Running background HTTP server handle (useful for tests and embedding).
pub struct HttpServerHandle {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl HttpServerHandle {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.accept_thread.take() {
            let _ = join.join();
        }
    }
}

impl Drop for HttpServerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.accept_thread.take() {
            let _ = join.join();
        }
    }
}

/// Bound HTTP server ready to run either in the foreground or in a thread.
pub struct HttpServer {
    listener: TcpListener,
    addr: SocketAddr,
    engine: EngineHandle,
}

impl HttpServer {
    pub fn bind(bind_addr: &str, engine: EngineHandle) -> Result<Self, String> {
        let listener = TcpListener::bind(bind_addr)
            .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("failed to read bound address: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to configure listener: {e}"))?;
        Ok(Self {
            listener,
            addr,
            engine,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Spawn the accept loop in a background thread.
    pub fn spawn(self) -> HttpServerHandle {
        let addr = self.addr;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let accept_thread = thread::Builder::new()
            .name("swik-http-accept".into())
            .spawn(move || self.run_loop(&stop_bg))
            .expect("failed to spawn swik-http-accept thread");
        HttpServerHandle {
            addr,
            stop,
            accept_thread: Some(accept_thread),
        }
    }

    /// Run the accept loop in the current thread until `stop` becomes true.
    pub fn run_until(self, stop: &AtomicBool) {
        self.run_loop(stop);
    }

    fn run_loop(self, stop: &AtomicBool) {
        while !stop.load(Ordering::Relaxed) {
            match self.listener.accept() {
                Ok((stream, _peer)) => {
                    let engine = self.engine.clone();
                    let _ = thread::Builder::new()
                        .name("swik-http-conn".into())
                        .spawn(move || handle_connection(stream, engine));
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => {
                    thread::sleep(Duration::from_millis(20));
                }
            }
        }
    }
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

enum ReadRequestError {
    Closed,
    BadRequest(String),
    PayloadTooLarge(String),
}

fn handle_connection(stream: TcpStream, engine: EngineHandle) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));

    let mut write_stream = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };

    let req = match read_http_request(&stream, &mut write_stream) {
        Ok(r) => r,
        Err(ReadRequestError::Closed) => return,
        Err(ReadRequestError::BadRequest(msg)) => {
            let _ = write_json_response(
                &mut write_stream,
                400,
                "Bad Request",
                &build_error_response(&msg, "invalid_request_error"),
            );
            return;
        }
        Err(ReadRequestError::PayloadTooLarge(msg)) => {
            let _ = write_json_response(
                &mut write_stream,
                413,
                "Payload Too Large",
                &build_error_response(&msg, "invalid_request_error"),
            );
            return;
        }
    };

    // Clear read timeout before streaming/waiting so idle peers don't trip it.
    let _ = stream.set_read_timeout(None);

    let path = req.path.split('?').next().unwrap_or(&req.path);
    match (req.method.as_str(), path) {
        ("OPTIONS", _) => {
            let _ = write_cors_preflight(&mut write_stream);
        }
        ("GET", "/health") => {
            let info = engine.model_info();
            let failure = engine.failure();
            let body = build_health_response(&info, engine.queue_depth(), failure.as_deref());
            let (status, reason) = if failure.is_some() {
                (503, "Service Unavailable")
            } else {
                (200, "OK")
            };
            let _ = write_json_response(&mut write_stream, status, reason, &body);
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let info = engine.model_info();
            let body = build_models_response(&info);
            let _ = write_json_response(&mut write_stream, 200, "OK", &body);
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat_completions(&stream, &mut write_stream, &req.body, &engine);
        }
        _ => {
            let body = build_error_response(
                &format!("unknown endpoint {} {}", req.method, path),
                "invalid_request_error",
            );
            let _ = write_json_response(&mut write_stream, 404, "Not Found", &body);
        }
    }
}

fn read_http_request(
    read_stream: &TcpStream,
    write_stream: &mut TcpStream,
) -> Result<HttpRequest, ReadRequestError> {
    let mut reader = BufReader::new(read_stream);
    let mut request_line = String::new();
    let n = reader
        .read_line(&mut request_line)
        .map_err(|_| ReadRequestError::Closed)?;
    if n == 0 {
        return Err(ReadRequestError::Closed);
    }
    let trimmed = request_line.trim_end_matches(&['\r', '\n'][..]);
    let mut parts = trimmed.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("malformed HTTP request line".into()))?
        .to_string();
    let path = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("missing HTTP request path".into()))?
        .to_string();

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut header_count = 0usize;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| ReadRequestError::BadRequest(format!("failed reading headers: {e}")))?;
        if n == 0 {
            return Err(ReadRequestError::Closed);
        }
        let line = line.trim_end_matches(&['\r', '\n'][..]);
        if line.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > 128 {
            return Err(ReadRequestError::BadRequest("too many HTTP headers".into()));
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    if headers
        .get("expect")
        .is_some_and(|v| v.eq_ignore_ascii_case("100-continue"))
    {
        let _ = write_stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = write_stream.flush();
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

    let body = if is_chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(len_str) = headers.get("content-length") {
        let len: usize = len_str
            .parse()
            .map_err(|_| ReadRequestError::BadRequest("invalid Content-Length".into()))?;
        if len > MAX_BODY_BYTES {
            return Err(ReadRequestError::PayloadTooLarge(format!(
                "request body {len} bytes exceeds limit {MAX_BODY_BYTES}"
            )));
        }
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| ReadRequestError::BadRequest(format!("truncated request body: {e}")))?;
        buf
    } else {
        Vec::new()
    };

    Ok(HttpRequest { method, path, body })
}

fn read_chunked_body(reader: &mut BufReader<&TcpStream>) -> Result<Vec<u8>, ReadRequestError> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader
            .read_line(&mut size_line)
            .map_err(|e| ReadRequestError::BadRequest(format!("chunked read failed: {e}")))?;
        if n == 0 {
            return Err(ReadRequestError::BadRequest(
                "unexpected EOF in chunked body".into(),
            ));
        }
        let hex = size_line
            .trim()
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|_| ReadRequestError::BadRequest("invalid chunk size".into()))?;
        if chunk_len == 0 {
            // Drain trailing CRLF / optional trailers.
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        if out.len().saturating_add(chunk_len) > MAX_BODY_BYTES {
            return Err(ReadRequestError::PayloadTooLarge(format!(
                "chunked body exceeds limit {MAX_BODY_BYTES}"
            )));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|e| ReadRequestError::BadRequest(format!("truncated chunk: {e}")))?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|e| ReadRequestError::BadRequest(format!("missing chunk CRLF: {e}")))?;
    }
    Ok(out)
}

fn handle_chat_completions(
    peer_stream: &TcpStream,
    write_stream: &mut TcpStream,
    body_bytes: &[u8],
    engine: &EngineHandle,
) {
    let body_json: Value = match serde_json::from_slice(body_bytes) {
        Ok(v) => v,
        Err(e) => {
            let _ = write_json_response(
                write_stream,
                400,
                "Bad Request",
                &build_error_response(&format!("invalid JSON body: {e}"), "invalid_request_error"),
            );
            return;
        }
    };

    let info = engine.model_info();
    let (chat_req, wire_opts) = match parse_chat_completions_request(&body_json, &info) {
        Ok(pair) => pair,
        Err(msg) => {
            let _ = write_json_response(
                write_stream,
                400,
                "Bad Request",
                &build_error_response(&msg, "invalid_request_error"),
            );
            return;
        }
    };

    let submitted = match engine.submit(chat_req) {
        Ok(job) => job,
        Err(err) => {
            let _ = write_engine_error(write_stream, &err);
            return;
        }
    };

    let created = ModelInfo::now_unix();
    if wire_opts.stream {
        handle_streaming_response(
            peer_stream,
            write_stream,
            &info.id,
            created,
            wire_opts,
            submitted,
        );
    } else {
        handle_non_streaming_response(peer_stream, write_stream, &info.id, created, submitted);
    }
}

fn handle_non_streaming_response(
    peer_stream: &TcpStream,
    write_stream: &mut TcpStream,
    model_id: &str,
    created: u64,
    job: crate::server::engine::SubmittedJob,
) {
    loop {
        match job.rx.recv_timeout(DISCONNECT_POLL) {
            Ok(GenerationEvent::Delta(_)) => {
                if is_peer_disconnected(peer_stream) {
                    job.cancel.store(true, Ordering::Relaxed);
                    return;
                }
            }
            Ok(GenerationEvent::Done(summary)) => {
                if job.cancel.load(Ordering::Relaxed) {
                    return;
                }
                let resp = build_completion_response(&job.request_id, created, model_id, &summary);
                let _ = write_json_response(write_stream, 200, "OK", &resp);
                return;
            }
            Ok(GenerationEvent::Error(err)) => {
                let _ = write_engine_error(write_stream, &err);
                return;
            }
            Err(RecvTimeoutError::Timeout) => {
                if is_peer_disconnected(peer_stream) {
                    job.cancel.store(true, Ordering::Relaxed);
                    return;
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                job.cancel.store(true, Ordering::Relaxed);
                let _ = write_engine_error(write_stream, &worker_gone());
                return;
            }
        }
    }
}

fn handle_streaming_response(
    peer_stream: &TcpStream,
    write_stream: &mut TcpStream,
    model_id: &str,
    created: u64,
    wire_opts: OpenAiWireOptions,
    job: crate::server::engine::SubmittedJob,
) {
    if write_sse_headers(write_stream).is_err() {
        job.cancel.store(true, Ordering::Relaxed);
        return;
    }

    let mut role_sent = false;
    let mut last_write = Instant::now();

    loop {
        match job.rx.recv_timeout(DISCONNECT_POLL) {
            Ok(GenerationEvent::Delta(delta)) => {
                if !role_sent {
                    let role = build_sse_role_chunk(&job.request_id, created, model_id);
                    if write_sse_bytes(write_stream, format_sse_data(&role).as_bytes()).is_err() {
                        job.cancel.store(true, Ordering::Relaxed);
                        return;
                    }
                    role_sent = true;
                }
                let chunk = build_sse_delta_chunk(&job.request_id, created, model_id, &delta);
                if write_sse_bytes(write_stream, format_sse_data(&chunk).as_bytes()).is_err() {
                    job.cancel.store(true, Ordering::Relaxed);
                    return;
                }
                last_write = Instant::now();
            }
            Ok(GenerationEvent::Done(summary)) => {
                if job.cancel.load(Ordering::Relaxed) {
                    return;
                }
                if !role_sent {
                    let role = build_sse_role_chunk(&job.request_id, created, model_id);
                    if write_sse_bytes(write_stream, format_sse_data(&role).as_bytes()).is_err() {
                        return;
                    }
                }
                let fin = build_sse_finish_chunk(
                    &job.request_id,
                    created,
                    model_id,
                    summary.finish_reason,
                );
                if write_sse_bytes(write_stream, format_sse_data(&fin).as_bytes()).is_err() {
                    return;
                }
                if wire_opts.include_usage {
                    let usage = build_sse_usage_chunk(&job.request_id, created, model_id, &summary);
                    if write_sse_bytes(write_stream, format_sse_data(&usage).as_bytes()).is_err() {
                        return;
                    }
                }
                let _ = write_sse_bytes(write_stream, SSE_DONE.as_bytes());
                return;
            }
            Ok(GenerationEvent::Error(err)) => {
                let _ = write_sse_error(write_stream, &err);
                return;
            }
            Err(RecvTimeoutError::Timeout) => {
                if is_peer_disconnected(peer_stream) {
                    job.cancel.store(true, Ordering::Relaxed);
                    return;
                }
                if last_write.elapsed() >= SSE_PING_INTERVAL {
                    if write_sse_bytes(write_stream, b": ping\n\n").is_err() {
                        job.cancel.store(true, Ordering::Relaxed);
                        return;
                    }
                    last_write = Instant::now();
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                job.cancel.store(true, Ordering::Relaxed);
                let _ = write_sse_error(write_stream, &worker_gone());
                return;
            }
        }
    }
}

fn worker_gone() -> EngineError {
    EngineError::unavailable("inference worker disconnected")
}

fn error_type(err: &EngineError) -> &'static str {
    match err.kind {
        ErrorKind::InvalidRequest => "invalid_request_error",
        ErrorKind::Internal | ErrorKind::Unavailable => "server_error",
    }
}

fn write_engine_error(stream: &mut TcpStream, err: &EngineError) -> io::Result<()> {
    let (status, reason) = match err.kind {
        ErrorKind::InvalidRequest => (400, "Bad Request"),
        ErrorKind::Internal => (500, "Internal Server Error"),
        ErrorKind::Unavailable => (503, "Service Unavailable"),
    };
    let body = build_error_response(&err.message, error_type(err));
    write_json_response(stream, status, reason, &body)
}

/// End a stream whose 200 headers are already out with an error chunk.
fn write_sse_error(stream: &mut TcpStream, err: &EngineError) -> io::Result<()> {
    let body = build_error_response(&err.message, error_type(err));
    write_sse_bytes(stream, format_sse_data(&body).as_bytes())?;
    write_sse_bytes(stream, SSE_DONE.as_bytes())
}

/// Non-blocking check for whether the remote HTTP peer has closed its socket.
fn is_peer_disconnected(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return true;
    }
    let mut byte = [0u8; 1];
    let disconnected = match stream.peek(&mut byte) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::Interrupted => {
            false
        }
        Err(_) => true,
    };
    let _ = stream.set_nonblocking(false);
    disconnected
}

fn write_cors_preflight(stream: &mut TcpStream) -> io::Result<()> {
    stream.write_all(
        b"HTTP/1.1 204 No Content\r\n\
          Access-Control-Allow-Origin: *\r\n\
          Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
          Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
          Content-Length: 0\r\n\
          Connection: close\r\n\r\n",
    )?;
    stream.flush()
}

fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &Value,
) -> io::Result<()> {
    let payload = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()
}

fn write_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    stream.write_all(
        b"HTTP/1.1 200 OK\r\n\
          Content-Type: text/event-stream; charset=utf-8\r\n\
          Cache-Control: no-cache\r\n\
          Connection: close\r\n\
          X-Accel-Buffering: no\r\n\
          Access-Control-Allow-Origin: *\r\n\r\n",
    )?;
    stream.flush()
}

fn write_sse_bytes(stream: &mut TcpStream, data: &[u8]) -> io::Result<()> {
    stream.write_all(data)?;
    stream.flush()
}
