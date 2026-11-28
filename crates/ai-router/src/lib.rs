//! ai-router: an OpenAI/OpenRouter-compatible router in front of local Ollama,
//! remote Ollama, Anthropic and Gemini with provider fallback. See the README.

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
