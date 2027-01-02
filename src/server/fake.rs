//! CPU-only fake chat backend for testing the server stack without a GPU.
//!
//! Uses a real `Tokenizer` populated with Mistral 5 Nano's special control
//! tokens (`<s>`, `</s>`, `[INST]`, `[/INST]`, `[THINK]`, `[/THINK]`,
//! `[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`, `[TOOL_RESULTS]`, `[/TOOL_RESULTS]`,
//! `[AVAILABLE_TOOLS]`, `[/AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`,
//! `[/MODEL_SETTINGS]`, `[SYSTEM_PROMPT]`, `[/SYSTEM_PROMPT]`) and 256 byte
//! tokens so any UTF-8 text (including Korean and JSON) round-trips losslessly.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::sampling::{SamplingParams, TokenSampler};
use crate::server::engine::{
    BackendRequest, BackendStats, BackendStepControl, ChatBackend, Dialect, ModelInfo,
};
use crate::server::parser::ControlTokenIds;
use crate::server::template::{ChatPrompt, ReasoningEffort};
use crate::tokenizer::Tokenizer;

/// Build a byte-level `Tokenizer` containing all Mistral 5 Nano special tokens
/// at their real GGUF token IDs (`0..=37`) followed by the 256 GPT-2 byte
/// symbols (`38..=293`).
pub fn build_nano_test_tokenizer() -> Tokenizer {
    let mut vocab: Vec<String> = (0..38).map(|i| format!("<SPECIAL_{i}>")).collect();
    vocab[0] = "<unk>".into();
    vocab[1] = "<s>".into();
    vocab[2] = "</s>".into();
    vocab[3] = "[INST]".into();
    vocab[4] = "[/INST]".into();
    vocab[5] = "[AVAILABLE_TOOLS]".into();
    vocab[6] = "[/AVAILABLE_TOOLS]".into();
    vocab[7] = "[TOOL_RESULTS]".into();
    vocab[8] = "[/TOOL_RESULTS]".into();
    vocab[9] = "[TOOL_CALLS]".into();
    vocab[10] = "[IMG]".into();
    vocab[11] = "<pad>".into();
    vocab[17] = "[SYSTEM_PROMPT]".into();
    vocab[18] = "[/SYSTEM_PROMPT]".into();
    vocab[32] = "[ARGS]".into();
    vocab[33] = "[CALL_ID]".into();
    vocab[34] = "[THINK]".into();
    vocab[35] = "[/THINK]".into();
    vocab[36] = "[MODEL_SETTINGS]".into();
    vocab[37] = "[/MODEL_SETTINGS]".into();

    // Append GPT-2 byte-to-unicode single-byte tokens so any UTF-8 byte sequence
    // encodes and decodes losslessly through `Tokenizer`.
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }
    let mut extra = 0u32;
    for b in 0..256usize {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        vocab.push(ch.to_string());
    }

    let special_ids: Vec<usize> = (0..38).collect();
    Tokenizer::from_parts(
        vocab,
        Vec::new(),
        &special_ids,
        Some(1),
        Some(2),
        None,
        true,
        "tekken-num3",
    )
}

/// Shared execution telemetry recorded by [`FakeChatBackend`] so tests can
/// inspect FIFO ordering, concurrency invariants, cancellation timing, and
/// exact prompts received by the model.
#[derive(Default, Debug)]
pub struct FakeTrace {
    pub active_now: AtomicUsize,
    pub max_concurrent: AtomicUsize,
    pub total_tokens_generated: AtomicUsize,
    pub requests_started: Mutex<Vec<String>>,
    pub sampling_seen: Mutex<Vec<SamplingParams>>,
    pub last_prompt_tokens: Mutex<Vec<usize>>,
}

/// How [`FakeChatBackend`] chooses output tokens for a request.
pub enum FakeBehavior {
    /// Emit a fixed text string (encoded with the Nano test tokenizer + EOS).
    Fixed(String),
    /// Pop one reply per request from a FIFO script (falls back to last item or
    /// default text once exhausted).
    Scripted(VecDeque<String>),
    /// Custom responder given `(decoded_prompt, request)` returning raw model
    /// output text (may include `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`).
    Dynamic(Box<dyn FnMut(&str, &BackendRequest) -> String + Send>),
    /// Synthetic logit generator: at each decode step, produces a small logit
    /// distribution over candidate tokens and runs [`TokenSampler`], so tests
    /// exercise temperature, top-k, min-p, top-p, and greedy argmax end-to-end.
    LogitDriven {
        /// Candidate `(token_text, logit)` rows repeated per step.
        step_logits: Vec<(String, f32)>,
        steps: usize,
    },
}

/// GPU-free [`ChatBackend`] implementation for tests and `--fake` smoke runs.
pub struct FakeChatBackend {
    info: ModelInfo,
    tokenizer: Tokenizer,
    behavior: FakeBehavior,
    token_delay: Duration,
    trace: Arc<FakeTrace>,
}

impl FakeChatBackend {
    pub fn new(model_id: impl Into<String>, context_length: usize, behavior: FakeBehavior) -> Self {
        Self {
            info: ModelInfo {
                id: model_id.into(),
                context_length,
                created: ModelInfo::now_unix(),
                default_sampling: SamplingParams::nano_default(),
                default_reasoning_effort: ReasoningEffort::High,
                dialect: Dialect::Nano,
            },
            tokenizer: build_nano_test_tokenizer(),
            behavior,
            token_delay: Duration::ZERO,
            trace: Arc::new(FakeTrace::default()),
        }
    }

    pub fn with_token_delay(mut self, delay: Duration) -> Self {
        self.token_delay = delay;
        self
    }

    pub fn with_trace(mut self, trace: Arc<FakeTrace>) -> Self {
        self.trace = trace;
        self
    }

    pub fn with_reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.info.default_reasoning_effort = effort;
        self
    }

    pub fn trace(&self) -> Arc<FakeTrace> {
        Arc::clone(&self.trace)
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Default interactive responder for `swik serve --fake`: emits thinking +
    /// answer, or a tool call when tools are offered and no tool results have
    /// been returned yet.
    pub fn demo(model_id: impl Into<String>, context_length: usize) -> Self {
        Self::new(
            model_id,
            context_length,
            FakeBehavior::Dynamic(Box::new(|prompt, _req| {
                if prompt.contains("[AVAILABLE_TOOLS]") && !prompt.contains("[TOOL_RESULTS]") {
                    "[THINK]A tool is available; let's inspect the input.[/THINK][TOOL_CALLS]read_file[ARGS]{\"path\": \"README.md\"}".into()
                } else if prompt.contains("[TOOL_RESULTS]") {
                    "[THINK]Tool output received.[/THINK]Done using the tool result.".into()
                } else {
                    "[THINK]Analyzing the prompt with fake backend.[/THINK]Hello from swik fake Nano backend!".into()
                }
            })),
        )
    }
}

impl ChatBackend for FakeChatBackend {
    fn model_info(&self) -> ModelInfo {
        self.info.clone()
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
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(usize, &[u8]) -> Result<BackendStepControl, String>,
    ) -> Result<BackendStats, String> {
        // Track concurrency so tests can verify single-flight execution.
        let now = self.trace.active_now.fetch_add(1, Ordering::SeqCst) + 1;
        let _ = self
            .trace
            .max_concurrent
            .fetch_max(now, Ordering::SeqCst);
        struct ActiveGuard(Arc<FakeTrace>);
        impl Drop for ActiveGuard {
            fn drop(&mut self) {
                self.0.active_now.fetch_sub(1, Ordering::SeqCst);
            }
        }
        let _guard = ActiveGuard(Arc::clone(&self.trace));

        if cancel.load(Ordering::Relaxed) {
            return Ok(BackendStats {
                prompt_tokens: req.prompt_tokens.len(),
                stopped_on_cancel: true,
                ..Default::default()
            });
        }

        let t_pre = Instant::now();
        let decoded_prompt = self.tokenizer.decode(&req.prompt_tokens);
        if let Ok(mut list) = self.trace.requests_started.lock() {
            list.push(decoded_prompt.clone());
        }
        if let Ok(mut list) = self.trace.sampling_seen.lock() {
            list.push(req.sampling);
        }
        if let Ok(mut last) = self.trace.last_prompt_tokens.lock() {
            *last = req.prompt_tokens.clone();
        }
        let prompt_secs = t_pre.elapsed().as_secs_f64();

        let t_dec = Instant::now();
        let mut completion_tokens = 0usize;
        let mut stopped_on_eos = false;
        let mut stopped_on_cancel = false;
        let mut stopped_on_callback = false;

        match &mut self.behavior {
            FakeBehavior::LogitDriven { step_logits, steps } => {
                let mut sampler = TokenSampler::new(req.sampling)?;
                let mut vocab_logits = vec![f32::NEG_INFINITY; self.tokenizer.vocab.len()];
                for (tok_str, logit) in step_logits.iter() {
                    let ids = self.tokenizer.encode(tok_str, Some(false));
                    if let Some(&id) = ids.first() {
                        vocab_logits[id] = *logit;
                    }
                }
                let n_steps = (*steps).min(req.max_tokens);
                for _ in 0..n_steps {
                    if cancel.load(Ordering::Relaxed) {
                        stopped_on_cancel = true;
                        break;
                    }
                    if !self.token_delay.is_zero() {
                        thread::sleep(self.token_delay);
                        if cancel.load(Ordering::Relaxed) {
                            stopped_on_cancel = true;
                            break;
                        }
                    }
                    let id = sampler.sample_logits(&vocab_logits)? as usize;
                    if !req.ignore_eos && self.tokenizer.is_stop_token(id) {
                        stopped_on_eos = true;
                        break;
                    }
                    completion_tokens += 1;
                    self.trace
                        .total_tokens_generated
                        .fetch_add(1, Ordering::Relaxed);
                    let bytes = self.tokenizer.decode_token_bytes(id);
                    if on_token(id, &bytes)? == BackendStepControl::Stop {
                        stopped_on_callback = true;
                        break;
                    }
                }
                if !stopped_on_cancel && !stopped_on_callback && completion_tokens < req.max_tokens
                {
                    stopped_on_eos = true;
                }
            }
            other => {
                let reply = match other {
                    FakeBehavior::Fixed(s) => s.clone(),
                    FakeBehavior::Scripted(q) => q.pop_front().unwrap_or_default(),
                    FakeBehavior::Dynamic(f) => f(&decoded_prompt, req),
                    FakeBehavior::LogitDriven { .. } => unreachable!(),
                };
                let mut tokens = self.tokenizer.encode(&reply, Some(false));
                if let Some(eos) = self.tokenizer.eos_id {
                    if tokens.last().copied() != Some(eos) {
                        tokens.push(eos);
                    }
                }
                for tid in tokens {
                    if completion_tokens >= req.max_tokens {
                        break;
                    }
                    if cancel.load(Ordering::Relaxed) {
                        stopped_on_cancel = true;
                        break;
                    }
                    if !self.token_delay.is_zero() {
                        thread::sleep(self.token_delay);
                        if cancel.load(Ordering::Relaxed) {
                            stopped_on_cancel = true;
                            break;
                        }
                    }
                    if !req.ignore_eos && self.tokenizer.is_stop_token(tid) {
                        stopped_on_eos = true;
                        break;
                    }
                    completion_tokens += 1;
                    self.trace
                        .total_tokens_generated
                        .fetch_add(1, Ordering::Relaxed);
                    let bytes = self.tokenizer.decode_token_bytes(tid);
                    if on_token(tid, &bytes)? == BackendStepControl::Stop {
                        stopped_on_callback = true;
                        break;
                    }
                }
            }
        }

        Ok(BackendStats {
            prompt_tokens: req.prompt_tokens.len(),
            completion_tokens,
            prompt_secs,
            decode_secs: t_dec.elapsed().as_secs_f64(),
            stopped_on_eos,
            stopped_on_cancel,
            stopped_on_callback,
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::engine::{
        ChatRequest, FinishReason, GenerationEvent, GenerationSummary, ServerEngine,
    };
    use crate::server::template::{ChatMessage, ToolChoice};

    fn collect_job(rx: std::sync::mpsc::Receiver<GenerationEvent>) -> GenerationSummary {
        let mut done = None;
        for ev in rx {
            match ev {
                GenerationEvent::Delta(_) => {}
                GenerationEvent::Done(s) => {
                    done = Some(s);
                    break;
                }
                GenerationEvent::Error(e) => panic!("unexpected engine error: {e}"),
            }
        }
        done.expect("missing Done event")
    }

    fn simple_req(text: &str) -> ChatRequest {
        ChatRequest {
            messages: vec![ChatMessage::user(text)],
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            response_format: None,
            reasoning_effort: Some(ReasoningEffort::Low),
            max_tokens: Some(128),
            sampling: SamplingParams::greedy(),
            stop: Vec::new(),
        }
    }

    #[test]
    fn overlapping_requests_run_strictly_one_at_a_time_in_fifo_order() {
        let trace = Arc::new(FakeTrace::default());
        let backend = FakeChatBackend::new(
            "nano-fake",
            4096,
            FakeBehavior::Dynamic(Box::new(|prompt, _| format!("reply:{prompt}"))),
        )
        .with_token_delay(Duration::from_millis(2))
        .with_trace(Arc::clone(&trace));
        let engine = ServerEngine::spawn(Box::new(backend));
        let handle = engine.handle();

        let j1 = handle.submit(simple_req("first")).unwrap();
        let j2 = handle.submit(simple_req("second")).unwrap();
        let j3 = handle.submit(simple_req("third")).unwrap();

        let s1 = collect_job(j1.rx);
        let s2 = collect_job(j2.rx);
        let s3 = collect_job(j3.rx);

        assert!(s1.content.contains("first"));
        assert!(s2.content.contains("second"));
        assert!(s3.content.contains("third"));
        assert_eq!(trace.max_concurrent.load(Ordering::SeqCst), 1);

        let started = trace.requests_started.lock().unwrap();
        assert_eq!(started.len(), 3);
        assert!(started[0].contains("[INST]first[/INST]"));
        assert!(started[1].contains("[INST]second[/INST]"));
        assert!(started[2].contains("[INST]third[/INST]"));
    }

    #[test]
    fn cancelling_active_and_queued_requests_stops_compute_immediately() {
        let trace = Arc::new(FakeTrace::default());
        let long_reply = "A".repeat(400);
        let backend = FakeChatBackend::new("nano-fake", 4096, FakeBehavior::Fixed(long_reply))
            .with_token_delay(Duration::from_millis(5))
            .with_trace(Arc::clone(&trace));
        let engine = ServerEngine::spawn(Box::new(backend));
        let handle = engine.handle();

        let mut req1 = simple_req("job-1");
        req1.max_tokens = Some(400);
        let j1 = handle.submit(req1).unwrap();
        let j2 = handle.submit(simple_req("job-2-cancelled-in-queue")).unwrap();
        let j3 = handle.submit(simple_req("job-3-runs")).unwrap();

        // Cancel j2 while it is still queued, and cancel j1 after a few tokens.
        j2.cancel.store(true, Ordering::Relaxed);
        thread::sleep(Duration::from_millis(25));
        j1.cancel.store(true, Ordering::Relaxed);

        let s1 = collect_job(j1.rx);
        let s2 = collect_job(j2.rx);
        let s3 = collect_job(j3.rx);

        assert_eq!(s1.finish_reason, FinishReason::Cancelled);
        assert!(
            s1.usage.completion_tokens < 40,
            "active job should stop quickly, got {} tokens",
            s1.usage.completion_tokens
        );
        assert_eq!(s2.finish_reason, FinishReason::Cancelled);
        assert_eq!(s2.usage.completion_tokens, 0);
        assert_eq!(s3.finish_reason, FinishReason::Length);

        // j2 must never have reached the backend at all.
        let started = trace.requests_started.lock().unwrap();
        assert_eq!(started.len(), 2);
        assert!(started[0].contains("job-1"));
        assert!(started[1].contains("job-3-runs"));
    }

    #[test]
    fn greedy_output_through_engine_matches_direct_backend_call() {
        let logits = vec![
            ("A".into(), 2.0),
            ("B".into(), 5.0),
            ("C".into(), 4.9),
        ];

        // 1. Direct terminal-style run
        let mut direct = FakeChatBackend::new(
            "nano-fake",
            4096,
            FakeBehavior::LogitDriven {
                step_logits: logits.clone(),
                steps: 12,
            },
        );
        let prompt = r#"[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]hello[/INST]"#;
        let prompt_tokens = direct.tokenizer().encode(prompt, Some(true));
        let mut direct_bytes = Vec::new();
        let cancel = AtomicBool::new(false);
        direct
            .generate(
                &BackendRequest {
                    prompt_tokens,
                    max_tokens: 12,
                    sampling: SamplingParams::greedy(),
                    ignore_eos: false,
                    system_prompt_tokens: None,
                },
                &cancel,
                &mut |_tid, bytes| {
                    direct_bytes.extend_from_slice(bytes);
                    Ok(BackendStepControl::Continue)
                },
            )
            .unwrap();
        let direct_text = String::from_utf8(direct_bytes).unwrap();

        // 2. Through ServerEngine
        let engine = ServerEngine::spawn(Box::new(FakeChatBackend::new(
            "nano-fake",
            4096,
            FakeBehavior::LogitDriven {
                step_logits: logits,
                steps: 12,
            },
        )));
        let job = engine
            .handle()
            .submit(ChatRequest {
                messages: vec![ChatMessage::user("hello")],
                tools: Vec::new(),
                tool_choice: ToolChoice::Auto,
                response_format: None,
                reasoning_effort: Some(ReasoningEffort::Low),
                max_tokens: Some(12),
                sampling: SamplingParams::greedy(),
                stop: Vec::new(),
            })
            .unwrap();
        let summary = collect_job(job.rx);
        assert_eq!(summary.content, direct_text);
        assert_eq!(summary.content, "BBBBBBBBBBBB");
    }
}
