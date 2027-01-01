//! Protocol-independent chat inference engine with FIFO request queuing and
//! immediate cooperative cancellation.
//!
//! HTTP/SSE wire adapters (OpenAI `/v1/chat/completions`, or a future
//! Anthropic `/v1/messages` adapter) submit [`ChatRequest`] values to an
//! [`EngineHandle`] and consume [`GenerationEvent`] streams without knowing
//! anything about the underlying GPU or CPU backend.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::sampling::SamplingParams;
use crate::server::glimmer_parser::GlimmerOutputParser;
use crate::server::glimmer_template::render_glimmer_chat;
use crate::server::parser::{MalformedToolCall, NanoOutputParser, ParsedDelta, ParsedToolCall};
use crate::server::template::{
    render_nano_chat, ChatMessage, ReasoningEffort, RenderOptions, ResponseFormat, ToolChoice,
    ToolDefinition,
};

/// Which chat template and output format the loaded model uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dialect {
    #[default]
    Nano,
    Glimmer,
}

impl Dialect {
    fn render(self, messages: &[ChatMessage], opts: &RenderOptions) -> Result<String, String> {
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
    fn push_bytes(&mut self, bytes: &[u8]) -> Vec<ParsedDelta> {
        each_parser!(self, p => p.push_bytes(bytes))
    }
    fn finish(&mut self) -> Vec<ParsedDelta> {
        each_parser!(self, p => p.finish())
    }
    fn stopped(&self) -> bool {
        each_parser!(self, p => p.stop_matched().is_some())
    }
    fn tool_calls(&self) -> &[ParsedToolCall] {
        each_parser!(self, p => p.tool_calls())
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

    fn tokenize(&self, prompt: &str, add_bos: bool) -> Result<Vec<usize>, String>;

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

/// Complete final result emitted with [`GenerationEvent::Done`].
#[derive(Clone, Debug)]
pub struct GenerationSummary {
    pub content: String,
    pub reasoning_content: String,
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
    Error(String),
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

    /// Validate and enqueue a request for FIFO single-flight execution.
    pub fn submit(&self, req: ChatRequest) -> Result<SubmittedJob, String> {
        if req.messages.is_empty() {
            return Err("messages must not be empty".into());
        }
        req.sampling.validate()?;
        if req.stop.len() > 4 {
            return Err(format!(
                "at most 4 stop sequences are supported, got {}",
                req.stop.len()
            ));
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
        let _ = self.shared.info.dialect.render(&req.messages, &render_opts)?;

        let seq = self.shared.next_id.fetch_add(1, Ordering::Relaxed);
        let request_id = format!("chatcmpl-swik-{seq}");
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();

        {
            let mut guard = self
                .shared
                .state
                .lock()
                .map_err(|_| "engine queue lock poisoned".to_string())?;
            if guard.shutdown {
                return Err("server is shutting down".into());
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
                let _ = job
                    .tx
                    .send(GenerationEvent::Error("server shutting down".into()));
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
            run_one_job(backend, &shared.info, job);
            if let Ok(mut guard) = shared.state.lock() {
                guard.active = false;
            }
        }
    }
}

fn run_one_job(backend: &mut dyn ChatBackend, info: &ModelInfo, job: QueuedJob) {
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
            let _ = job.tx.send(GenerationEvent::Error(e));
            return;
        }
    };
    let prompt_tokens = match backend.tokenize(&rendered, true) {
        Ok(t) => t,
        Err(e) => {
            let _ = job.tx.send(GenerationEvent::Error(e));
            return;
        }
    };
    if prompt_tokens.is_empty() {
        let _ = job
            .tx
            .send(GenerationEvent::Error("prompt produced 0 tokens".into()));
        return;
    }
    if prompt_tokens.len() >= info.context_length {
        let _ = job.tx.send(GenerationEvent::Error(format!(
            "prompt has {} tokens, which reaches or exceeds context length {}",
            prompt_tokens.len(),
            info.context_length
        )));
        return;
    }

    let room = info.context_length - prompt_tokens.len();
    let max_tokens = job.req.max_tokens.unwrap_or(room).min(room);

    let backend_req = BackendRequest {
        prompt_tokens,
        max_tokens,
        sampling: job.req.sampling,
        ignore_eos: false,
    };

    let call_prefix = job
        .request_id
        .rsplit('-')
        .next()
        .unwrap_or("0")
        .to_string();
    let mut parser = match info.dialect {
        Dialect::Nano => OutputParser::Nano(NanoOutputParser::new(call_prefix, job.req.stop.clone())),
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
    let gen_result = backend.generate(&backend_req, cancel_ref, &mut |_tid, bytes| {
        if cancel_ref.load(Ordering::Relaxed) {
            return Ok(BackendStepControl::Stop);
        }
        let deltas = parser.push_bytes(bytes);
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
            let _ = job.tx.send(GenerationEvent::Error(e));
            return;
        }
    };

    let cancelled = stats.stopped_on_cancel || receiver_closed || job.cancel.load(Ordering::Relaxed);
    if !cancelled {
        for delta in parser.finish() {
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

    let finish_reason = if cancelled || receiver_closed {
        FinishReason::Cancelled
    } else if !parser.tool_calls().is_empty() {
        FinishReason::ToolCalls
    } else if stats.stopped_on_eos || parser.stopped() {
        FinishReason::Stop
    } else if stats.completion_tokens >= max_tokens && max_tokens > 0 {
        FinishReason::Length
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
        tool_calls: parser.tool_calls().to_vec(),
        malformed_tool_calls: parser.malformed_tool_calls().to_vec(),
        finish_reason,
        usage,
        timings,
    }));
}
