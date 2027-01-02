//! Protocol-independent chat inference engine with FIFO request queuing and
//! immediate cooperative cancellation.
//!
//! HTTP/SSE wire adapters (OpenAI `/v1/chat/completions`, or a future
//! Anthropic `/v1/messages` adapter) submit [`ChatRequest`] values to an
//! [`EngineHandle`] and consume [`GenerationEvent`] streams without knowing
//! anything about the underlying GPU or CPU backend.

use std::collections::VecDeque;
use std::fmt;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::sampling::SamplingParams;
use crate::server::glimmer_parser::GlimmerOutputParser;
use crate::server::glimmer_template::render_glimmer_chat;
use crate::server::parser::{
    ControlTokenIds, MalformedToolCall, NanoOutputParser, ParsedDelta, ParsedToolCall,
};
use crate::server::template::{
    render_nano_chat, ChatMessage, ChatPrompt, ReasoningEffort, RenderOptions, ResponseFormat,
    Role, ToolChoice, ToolDefinition,
};

/// Which chat template and output format the loaded model uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dialect {
    #[default]
    Nano,
    Glimmer,
}

impl Dialect {
    fn render(self, messages: &[ChatMessage], opts: &RenderOptions) -> Result<ChatPrompt, String> {
        match self {
            Self::Nano => render_nano_chat(messages, opts),
            Self::Glimmer => render_glimmer_chat(messages, opts),
        }
    }
}

enum OutputParser {
    Nano(NanoOutputParser),
    Glimmer(GlimmerOutputParser),
}

macro_rules! each_parser {
    ($self:expr, $p:ident => $e:expr) => {
        match $self {
            OutputParser::Nano($p) => $e,
            OutputParser::Glimmer($p) => $e,
        }
    };
}

impl OutputParser {
    fn push_token(&mut self, id: usize, bytes: &[u8]) -> Vec<ParsedDelta> {
        match self {
            Self::Nano(p) => p.push_token(id, bytes),
            Self::Glimmer(p) => p.push_bytes(bytes),
        }
    }
    fn finish(&mut self, hit_limit: bool) -> Vec<ParsedDelta> {
        match self {
            Self::Nano(p) => p.finish(hit_limit),
            Self::Glimmer(p) => p.finish(),
        }
    }
    fn stopped(&self) -> bool {
        each_parser!(self, p => p.stop_matched().is_some())
    }
    fn announced_tool_calls(&self) -> &[ParsedToolCall] {
        match self {
            Self::Nano(p) => p.announced_tool_calls(),
            Self::Glimmer(p) => p.tool_calls(),
        }
    }
    fn malformed_tool_calls(&self) -> &[MalformedToolCall] {
        each_parser!(self, p => p.malformed_tool_calls())
    }
}

/// Static metadata describing the loaded model served by a [`ChatBackend`].
#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub id: String,
    pub context_length: usize,
    pub created: u64,
    pub default_sampling: SamplingParams,
    pub default_reasoning_effort: ReasoningEffort,
    pub dialect: Dialect,
}

impl ModelInfo {
    pub fn now_unix() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }
}

/// Flow control returned by the engine callback after each generated token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendStepControl {
    Continue,
    Stop,
}

/// Low-level token request passed to [`ChatBackend::generate`].
#[derive(Clone, Debug)]
pub struct BackendRequest {
    pub prompt_tokens: Vec<usize>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub ignore_eos: bool,
    /// Number of leading prompt tokens that end the stable system section
    /// (the system message and the tools/settings that follow it).  A prompt
    /// cache may keep a checkpoint there so another conversation can reuse it.
    pub system_prompt_tokens: Option<usize>,
}

/// Execution metrics returned by [`ChatBackend::generate`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BackendStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prompt_secs: f64,
    pub decode_secs: f64,
    pub stopped_on_eos: bool,
    pub stopped_on_cancel: bool,
    pub stopped_on_callback: bool,
    /// Prompt tokens taken from the KV cache instead of being read again.
    pub cached_tokens: usize,
    pub drafted: usize,
    pub accepted: usize,
}

/// Abstraction over a real GPU model (`NanoFullModel`) or a CPU-only fake model.
///
/// Backends live exclusively on the dedicated inference worker thread and do
/// not need to implement `Send` when constructed through
/// [`ServerEngine::spawn_with`].
pub trait ChatBackend {
    fn model_info(&self) -> ModelInfo;

    fn tokenize(&self, prompt: &ChatPrompt, add_bos: bool) -> Result<Vec<usize>, String>;

    /// Ids of the tokens that structure the output. Everything else the model
    /// emits is text, whatever it spells.
    fn control_token_ids(&self) -> ControlTokenIds;

    /// Prefill `req.prompt_tokens` and decode up to `req.max_tokens` tokens,
    /// calling `on_token(token_id, decoded_bytes)` for every non-EOS emitted
    /// token.
    ///
    /// Implementations must check `cancel.load(Ordering::Relaxed)` before
    /// starting prefill, between prefill chunks/tokens, and before every
    /// decode step so client disconnects halt computation immediately.
    fn generate(
        &mut self,
        req: &BackendRequest,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(usize, &[u8]) -> Result<BackendStepControl, String>,
    ) -> Result<BackendStats, String>;
}

/// Protocol-independent chat generation request.
#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ToolDefinition>,
    pub tool_choice: ToolChoice,
    pub response_format: Option<ResponseFormat>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub max_tokens: Option<usize>,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
}

/// Reason why generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    Cancelled,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop | Self::Cancelled => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
        }
    }
}

/// Token counts for a completed request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// Throughput timings for comparing server vs terminal tok/s.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    pub prompt_n: usize,
    pub prompt_ms: f64,
    pub prompt_per_second: f64,
    pub predicted_n: usize,
    pub predicted_ms: f64,
    pub predicted_per_second: f64,
}

/// Whose fault a failed request is, so protocol adapters can pick a status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// The request itself cannot be served; retrying it unchanged is useless.
    InvalidRequest,
    /// Generation failed, but the engine keeps serving other requests.
    Internal,
    /// The engine no longer accepts requests.
    Unavailable,
}

/// Failure reported by [`EngineHandle::submit`] or [`GenerationEvent::Error`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineError {
    pub kind: ErrorKind,
    pub message: String,
}

impl EngineError {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::InvalidRequest,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Internal,
            message: message.into(),
        }
    }

    pub(crate) fn unavailable(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Unavailable,
            message: message.into(),
        }
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EngineError {}

/// Complete final result emitted with [`GenerationEvent::Done`].
#[derive(Clone, Debug)]
pub struct GenerationSummary {
    pub content: String,
    pub reasoning_content: String,
    /// The same calls as streamed, in index order. A malformed one keeps its
    /// arguments as generated and is also listed in `malformed_tool_calls`.
    pub tool_calls: Vec<ParsedToolCall>,
    pub malformed_tool_calls: Vec<MalformedToolCall>,
    pub finish_reason: FinishReason,
    pub usage: Usage,
    pub timings: Timings,
}

/// Event streamed from the engine worker to a protocol handler.
#[derive(Clone, Debug)]
pub enum GenerationEvent {
    Delta(ParsedDelta),
    Done(GenerationSummary),
    Error(EngineError),
}

/// Handle returned immediately upon queuing a request.
pub struct SubmittedJob {
    pub request_id: String,
    pub cancel: Arc<AtomicBool>,
    pub rx: mpsc::Receiver<GenerationEvent>,
}

struct QueuedJob {
    request_id: String,
    req: ChatRequest,
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<GenerationEvent>,
}

#[derive(Default)]
struct QueueState {
    queue: VecDeque<QueuedJob>,
    active: bool,
    shutdown: bool,
    /// Why the backend can no longer be used; set once, never cleared.
    failed: Option<String>,
}

struct EngineShared {
    info: ModelInfo,
    next_id: AtomicU64,
    state: Mutex<QueueState>,
    cv: Condvar,
}

/// Cloneable handle used by HTTP/protocol threads to enqueue chat requests.
#[derive(Clone)]
pub struct EngineHandle {
    shared: Arc<EngineShared>,
}

impl EngineHandle {
    pub fn model_info(&self) -> ModelInfo {
        self.shared.info.clone()
    }

    /// Number of requests currently waiting in the FIFO queue (excluding any
    /// request actively running on the backend).
    pub fn queue_depth(&self) -> usize {
        self.shared
            .state
            .lock()
            .map(|s| s.queue.len())
            .unwrap_or(0)
    }

    /// Why the engine stopped serving, or `None` while it is healthy.
    pub fn failure(&self) -> Option<String> {
        self.shared.state.lock().ok()?.failed.clone()
    }

    /// Validate and enqueue a request for FIFO single-flight execution.
    pub fn submit(&self, req: ChatRequest) -> Result<SubmittedJob, EngineError> {
        if req.messages.is_empty() {
            return Err(EngineError::invalid("messages must not be empty"));
        }
        req.sampling.validate().map_err(EngineError::invalid)?;
        if req.stop.len() > 4 {
            return Err(EngineError::invalid(format!(
                "at most 4 stop sequences are supported, got {}",
                req.stop.len()
            )));
        }
        // Validate template rendering up front so bad tool_choice/content
        // returns an immediate 400 error instead of failing asynchronously.
        let render_opts = RenderOptions {
            reasoning_effort: req
                .reasoning_effort
                .unwrap_or(self.shared.info.default_reasoning_effort),
            tools: req.tools.clone(),
            tool_choice: req.tool_choice.clone(),
            response_format: req.response_format.clone(),
            include_bos: false,
        };
        let _ = self.shared.info.dialect.render(&req.messages, &render_opts).map_err(EngineError::invalid)?;

        let seq = self.shared.next_id.fetch_add(1, Ordering::Relaxed);
        let request_id = format!("chatcmpl-swik-{seq}");
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();

        {
            let mut guard = self
                .shared
                .state
                .lock()
                .map_err(|_| EngineError::unavailable("engine queue lock poisoned"))?;
            if guard.shutdown {
                return Err(EngineError::unavailable("server is shutting down"));
            }
            if let Some(reason) = &guard.failed {
                return Err(EngineError::unavailable(reason.clone()));
            }
            guard.queue.push_back(QueuedJob {
                request_id: request_id.clone(),
                req,
                cancel: Arc::clone(&cancel),
                tx,
            });
            self.shared.cv.notify_one();
        }

        Ok(SubmittedJob {
            request_id,
            cancel,
            rx,
        })
    }

    /// Signal the worker thread to exit.
    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.shared.state.lock() {
            guard.shutdown = true;
            while let Some(job) = guard.queue.pop_front() {
                job.cancel.store(true, Ordering::Relaxed);
                let _ = job.tx.send(GenerationEvent::Error(EngineError::unavailable(
                    "server shutting down",
                )));
            }
            self.shared.cv.notify_all();
        }
    }
}

/// Owns the dedicated inference worker thread.
pub struct ServerEngine {
    handle: EngineHandle,
    worker: Option<JoinHandle<()>>,
}

impl ServerEngine {
    /// Start the single-flight FIFO inference worker owning `backend`.
    pub fn spawn(backend: Box<dyn ChatBackend + Send>) -> Self {
        Self::spawn_with(move || Ok(backend as Box<dyn ChatBackend>))
            .expect("infallible backend init")
    }

    /// Start the worker thread and construct the backend on that same thread.
    /// This keeps `!Send` GPU handles (`NanoFullModel`, `GpuStream`) bound to
    /// the thread that created them without any `unsafe impl Send`.
    pub fn spawn_with<F>(init: F) -> Result<Self, String>
    where
        F: FnOnce() -> Result<Box<dyn ChatBackend>, String> + Send + 'static,
    {
        let (init_tx, init_rx) = mpsc::channel::<Result<Arc<EngineShared>, String>>();
        let worker = thread::Builder::new()
            .name("swik-engine".into())
            .spawn(move || {
                let mut backend = match init() {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                let info = backend.model_info();
                let shared = Arc::new(EngineShared {
                    info,
                    next_id: AtomicU64::new(1),
                    state: Mutex::new(QueueState::default()),
                    cv: Condvar::new(),
                });
                if init_tx.send(Ok(Arc::clone(&shared))).is_err() {
                    return;
                }
                worker_loop(backend.as_mut(), &shared);
            })
            .map_err(|e| format!("failed to spawn swik-engine thread: {e}"))?;

        match init_rx.recv() {
            Ok(Ok(shared)) => Ok(Self {
                handle: EngineHandle { shared },
                worker: Some(worker),
            }),
            Ok(Err(e)) => {
                let _ = worker.join();
                Err(e)
            }
            Err(_) => {
                let _ = worker.join();
                Err("swik-engine thread exited before initialization completed".into())
            }
        }
    }

    pub fn handle(&self) -> EngineHandle {
        self.handle.clone()
    }

    pub fn shutdown(mut self) {
        self.handle.shutdown();
        if let Some(join) = self.worker.take() {
            let _ = join.join();
        }
    }
}

impl Drop for ServerEngine {
    fn drop(&mut self) {
        self.handle.shutdown();
        if let Some(join) = self.worker.take() {
            let _ = join.join();
        }
    }
}

/// Serve queued jobs until shutdown or until the backend panics.
///
/// A panic can leave the backend's KV cache, expert slots, or in-flight GPU
/// copies half updated, and `generate` only resets part of that. A later answer
/// could then be silently wrong, so the engine stops serving instead: the
/// running, queued, and later requests all fail at once, and returning drops
/// the backend, which frees its GPU memory.
fn worker_loop(backend: &mut dyn ChatBackend, shared: &EngineShared) {
    loop {
        let job = {
            let mut guard = match shared.state.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            while guard.queue.is_empty() && !guard.shutdown {
                guard = match shared.cv.wait(guard) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            if guard.shutdown && guard.queue.is_empty() {
                return;
            }
            let job = guard.queue.pop_front();
            if job.is_some() {
                guard.active = true;
            }
            job
        };

        if let Some(job) = job {
            let ran = panic::catch_unwind(AssertUnwindSafe(|| {
                run_one_job(backend, &shared.info, &job);
            }));
            let Ok(mut guard) = shared.state.lock() else {
                return;
            };
            guard.active = false;
            if let Err(payload) = ran {
                let reason = format!(
                    "inference engine stopped after a panic: {}; restart the server",
                    panic_message(payload.as_ref())
                );
                eprintln!("[swik serve] {reason}");
                let error = GenerationEvent::Error(EngineError::unavailable(reason.clone()));
                guard.failed = Some(reason);
                let _ = job.tx.send(error.clone());
                for queued in guard.queue.drain(..) {
                    let _ = queued.tx.send(error.clone());
                }
                return;
            }
        }
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s
    } else {
        "unknown cause"
    }
}

/// Token count of the stable system prefix of the rendered prompt, if the
/// conversation starts with one or more system messages.
///
/// Rendering only those first messages also emits the tools and model
/// settings that the template places before the first user message, so the
/// result is an exact prefix of the full prompt.  The token prefix is checked
/// before it is offered to the backend.
fn leading_system_anchor(
    backend: &mut dyn ChatBackend,
    messages: &[ChatMessage],
    opts: &RenderOptions,
    prompt_tokens: &[usize],
) -> Option<usize> {
    let system_messages = messages
        .iter()
        .take_while(|message| message.role == Role::System)
        .count();
    if system_messages == 0 {
        return None;
    }
    let rendered = render_nano_chat(&messages[..system_messages], opts).ok()?;
    let tokens = backend.tokenize(&rendered, true).ok()?;
    if tokens.is_empty() || tokens.len() > prompt_tokens.len() {
        return None;
    }
    (prompt_tokens[..tokens.len()] == tokens[..]).then_some(tokens.len())
}

fn run_one_job(backend: &mut dyn ChatBackend, info: &ModelInfo, job: &QueuedJob) {
    if job.cancel.load(Ordering::Relaxed) {
        let _ = job.tx.send(GenerationEvent::Done(GenerationSummary {
            content: String::new(),
            reasoning_content: String::new(),
            tool_calls: Vec::new(),
            malformed_tool_calls: Vec::new(),
            finish_reason: FinishReason::Cancelled,
            usage: Usage::default(),
            timings: Timings::default(),
        }));
        return;
    }

    let render_opts = RenderOptions {
        reasoning_effort: job
            .req
            .reasoning_effort
            .unwrap_or(info.default_reasoning_effort),
        tools: job.req.tools.clone(),
        tool_choice: job.req.tool_choice.clone(),
        response_format: job.req.response_format.clone(),
        include_bos: false,
    };
    let rendered = match info.dialect.render(&job.req.messages, &render_opts) {
        Ok(s) => s,
        Err(e) => {
            let _ = job.tx.send(GenerationEvent::Error(EngineError::invalid(e)));
            return;
        }
    };
    let prompt_tokens = match backend.tokenize(&rendered, true) {
        Ok(t) => t,
        Err(e) => {
            let _ = job.tx.send(GenerationEvent::Error(EngineError::internal(e)));
            return;
        }
    };
    if prompt_tokens.is_empty() {
        let _ = job.tx.send(GenerationEvent::Error(EngineError::invalid(
            "prompt produced 0 tokens",
        )));
        return;
    }
    if prompt_tokens.len() >= info.context_length {
        let _ = job.tx.send(GenerationEvent::Error(EngineError::invalid(format!(
            "prompt has {} tokens, which reaches or exceeds context length {}",
            prompt_tokens.len(),
            info.context_length
        ))));
        return;
    }

    let room = info.context_length - prompt_tokens.len();
    let max_tokens = job.req.max_tokens.unwrap_or(room).min(room);

    let system_prompt_tokens =
        leading_system_anchor(backend, &job.req.messages, &render_opts, &prompt_tokens);
    let backend_req = BackendRequest {
        prompt_tokens,
        max_tokens,
        sampling: job.req.sampling,
        ignore_eos: false,
        system_prompt_tokens,
    };

    let call_prefix = job
        .request_id
        .rsplit('-')
        .next()
        .unwrap_or("0")
        .to_string();
    let mut parser = match info.dialect {
        Dialect::Nano => OutputParser::Nano(NanoOutputParser::new(
            backend.control_token_ids(),
            call_prefix,
            job.req.stop.clone(),
        )),
        Dialect::Glimmer => OutputParser::Glimmer(GlimmerOutputParser::new(
            call_prefix,
            job.req.stop.clone(),
            job.req.tools.clone(),
        )),
    };
    let mut full_content = String::new();
    let mut full_reasoning = String::new();
    let mut receiver_closed = false;

    let cancel_ref = job.cancel.as_ref();
    let tx_ref = &job.tx;
    let gen_result = backend.generate(&backend_req, cancel_ref, &mut |tid, bytes| {
        if cancel_ref.load(Ordering::Relaxed) {
            return Ok(BackendStepControl::Stop);
        }
        let deltas = parser.push_token(tid, bytes);
        for delta in deltas {
            match &delta {
                ParsedDelta::Content(s) => full_content.push_str(s),
                ParsedDelta::Reasoning(s) => full_reasoning.push_str(s),
                ParsedDelta::ToolCallStart { .. } | ParsedDelta::ToolCallArgs { .. } => {}
            }
            if tx_ref.send(GenerationEvent::Delta(delta)).is_err() {
                receiver_closed = true;
                cancel_ref.store(true, Ordering::Relaxed);
                return Ok(BackendStepControl::Stop);
            }
        }
        if parser.stopped() {
            return Ok(BackendStepControl::Stop);
        }
        Ok(BackendStepControl::Continue)
    });

    let stats = match gen_result {
        Ok(s) => s,
        Err(e) => {
            let _ = job.tx.send(GenerationEvent::Error(EngineError::internal(e)));
            return;
        }
    };

    let cancelled = stats.stopped_on_cancel || receiver_closed || job.cancel.load(Ordering::Relaxed);
    let hit_limit = !stats.stopped_on_eos
        && !parser.stopped()
        && max_tokens > 0
        && stats.completion_tokens >= max_tokens;
    if !cancelled {
        for delta in parser.finish(hit_limit) {
            match &delta {
                ParsedDelta::Content(s) => full_content.push_str(s),
                ParsedDelta::Reasoning(s) => full_reasoning.push_str(s),
                ParsedDelta::ToolCallStart { .. } | ParsedDelta::ToolCallArgs { .. } => {}
            }
            if job.tx.send(GenerationEvent::Delta(delta)).is_err() {
                receiver_closed = true;
                break;
            }
        }
    }

    // A malformed call never counts as a normal end of the answer. If the token
    // limit cut it, that is `Length`. If it has a name, it goes out as generated
    // with `ToolCalls`: clients validate arguments anyway, and answering with
    // the error lets the model retry. Without a name there is nothing to answer.
    let malformed = parser.malformed_tool_calls();
    let announced = parser.announced_tool_calls();
    let finish_reason = if cancelled || receiver_closed {
        FinishReason::Cancelled
    } else if hit_limit && (announced.is_empty() || !malformed.is_empty()) {
        FinishReason::Length
    } else if !announced.is_empty() {
        FinishReason::ToolCalls
    } else if let Some(bad) = malformed.first() {
        let _ = job.tx.send(GenerationEvent::Error(EngineError::internal(format!(
            "model produced a malformed tool call without a usable name ({:?})",
            bad.reason
        ))));
        return;
    } else {
        FinishReason::Stop
    };

    let usage = Usage {
        prompt_tokens: stats.prompt_tokens,
        completion_tokens: stats.completion_tokens,
        total_tokens: stats.prompt_tokens + stats.completion_tokens,
    };
    let timings = Timings {
        prompt_n: stats.prompt_tokens,
        prompt_ms: stats.prompt_secs * 1e3,
        prompt_per_second: if stats.prompt_secs > 0.0 {
            (stats.prompt_tokens - stats.cached_tokens) as f64 / stats.prompt_secs
        } else {
            0.0
        },
        predicted_n: stats.completion_tokens,
        predicted_ms: stats.decode_secs * 1e3,
        predicted_per_second: if stats.decode_secs > 0.0 {
            stats.completion_tokens as f64 / stats.decode_secs
        } else {
            0.0
        },
    };

    let draft = if stats.drafted > 0 {
        format!(" | draft {}/{} accepted", stats.accepted, stats.drafted)
    } else {
        String::new()
    };
    eprintln!(
        "[swik serve] {} | prompt {} tok ({} cached, {} new) {:.2}s {:.1} tok/s | gen {} tok {:.2}s {:.2} tok/s{} | {}",
        job.request_id,
        stats.prompt_tokens,
        stats.cached_tokens,
        stats.prompt_tokens - stats.cached_tokens,
        stats.prompt_secs,
        timings.prompt_per_second,
        stats.completion_tokens,
        stats.decode_secs,
        timings.predicted_per_second,
        draft,
        if cancelled || receiver_closed { "cancelled" } else { finish_reason.as_openai_str() }
    );

    let _ = job.tx.send(GenerationEvent::Done(GenerationSummary {
        content: full_content,
        reasoning_content: full_reasoning,
        tool_calls: announced.to_vec(),
        malformed_tool_calls: malformed.to_vec(),
        finish_reason,
        usage,
        timings,
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::fake::FakeChatBackend;
    use crate::server::template::{ChatMessage, RenderOptions, ToolChoice};

    #[test]
    fn system_anchor_is_a_prefix_of_the_rendered_prompt() {
        let mut backend = FakeChatBackend::demo("anchor-test", 8192);
        let opts = RenderOptions {
            reasoning_effort: ReasoningEffort::High,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            response_format: None,
            include_bos: false,
        };
        let messages = vec![
            ChatMessage::system("You are a careful coding assistant."),
            ChatMessage::user("Explain the cache."),
        ];
        let full = render_nano_chat(&messages, &opts).unwrap();
        let tokens = backend.tokenize(&full, true).unwrap();
        let anchor = leading_system_anchor(&mut backend, &messages, &opts, &tokens)
            .expect("leading system message yields an anchor");
        let prefix = render_nano_chat(&messages[..1], &opts).unwrap();
        let prefix_tokens = backend.tokenize(&prefix, true).unwrap();
        assert_eq!(anchor, prefix_tokens.len());
        assert_eq!(&tokens[..anchor], &prefix_tokens[..]);
        assert!(anchor < tokens.len());

        let user_only = vec![ChatMessage::user("No system message.")];
        let rendered = render_nano_chat(&user_only, &opts).unwrap();
        let tokens = backend.tokenize(&rendered, true).unwrap();
        assert_eq!(
            leading_system_anchor(&mut backend, &user_only, &opts, &tokens),
            None
        );
    }
}
