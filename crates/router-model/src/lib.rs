//! Fits, evaluates and exports the ai-router scoring weights.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod command;
pub mod data;
pub mod eval;
pub mod fit;
