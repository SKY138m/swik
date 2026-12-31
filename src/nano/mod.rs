//! Mistral 5 Nano (NemoChonk) model reading and placement budget.
//!
//! This module reads the file and computes where weights could live; it does
//! not execute the model.  The layout and budget modules are GPU-independent
//! so they can be tested on CPU-only machines and reused by the full model.

pub mod budget;
pub mod cli;
pub mod config;
pub mod cpu;
pub mod expert;
pub mod fp8;
pub mod layout;
pub mod quant;
pub mod report;
pub mod sparse;

pub use budget::{BudgetModel, BudgetPlan, BudgetRequest};
pub use config::{KvFormat, NanoConfig};
pub use layout::{ExpertLocation, NanoLayout};
