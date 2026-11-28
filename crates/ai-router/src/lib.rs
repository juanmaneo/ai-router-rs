//! ai-router: an OpenAI-compatible router for Ollama, OpenAI, Anthropic, Gemini,
//! Mistral, OpenRouter, and other compatible providers. See the README.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

#[cfg(test)]
extern crate self as ai_router;

pub mod artifacts;
pub mod backends;
pub mod cache;
pub mod classify;
pub mod completion;
pub mod config;
pub mod decisions;
pub mod health;
pub mod ir;
pub mod lang;
pub mod log;
pub mod ollama_catalog;
pub mod openai;
pub mod profiles;
pub mod prompts;
pub mod render;
pub mod router;
pub mod server;
mod sync;
