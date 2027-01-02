//! Protocol-independent chat server core and OpenAI-compatible HTTP adapter.
//!
//! The inference loop, FIFO request queue, cancellation, sampling, chat
//! templating, and `[THINK]`/`[TOOL_CALLS]` output parsing are kept separate
//! from the OpenAI wire format so other API frontends (such as Anthropic
//! Messages) can be added as thin adapters.

pub mod cli;
pub mod engine;
pub mod fake;
#[cfg(feature = "hip")]
pub mod glimmer_backend;
pub mod glimmer_parser;
pub mod glimmer_template;
pub mod http;
#[cfg(feature = "hip")]
pub mod nano_backend;
#[cfg(feature = "hip")]
pub mod nano_prompt_cache;
pub mod openai;
pub mod parser;
pub mod template;
