//! ai-router: an OpenAI-compatible router for Ollama, OpenAI, Anthropic, Gemini,
//! Mistral, OpenRouter, and other compatible providers. See the README.

#![deny(clippy::unwrap_used, clippy::expect_used)]

mod analytics;
pub mod artifacts;
pub mod backends;
pub mod cache;
pub mod classify;
pub mod code_rules;
pub mod completion;
pub mod config;
mod crypto;
pub mod decisions;
pub mod effort;
pub mod health;
pub mod ir;
pub mod lang;
pub mod log;
pub mod model_stats;
pub mod ollama_catalog;
pub mod openai;
pub mod pricing;
pub mod profiles;
pub mod prompts;
pub mod render;
pub mod router;
pub mod server;
pub mod spend;
mod sync;
