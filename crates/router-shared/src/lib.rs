//! Types and the routing scorer shared by the `ai-router` server and the
//! `router-model` tool. Both call the same scorer, so what is fitted and
//! evaluated is exactly what serves requests.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod scorer;

use serde::{Deserialize, Serialize};

/// The tiers a request can be routed to. Gemini is deliberately not a tier: it
/// is only a fallback for the cloud tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    Local,
    Remote,
    Cloud,
}

impl Tier {
    pub const ALL: [Tier; 3] = [Tier::Local, Tier::Remote, Tier::Cloud];

    pub fn as_str(self) -> &'static str {
        match self {
            Tier::Local => "local",
            Tier::Remote => "remote",
            Tier::Cloud => "cloud",
        }
    }

    pub fn parse(s: &str) -> Option<Tier> {
        match s.trim().to_ascii_lowercase().as_str() {
            "local" => Some(Tier::Local),
            "remote" => Some(Tier::Remote),
            "cloud" => Some(Tier::Cloud),
            _ => None,
        }
    }
}

impl std::fmt::Display for Tier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One line of the decision log. The log is also the data `router-model fit`
/// learns the scorer's weights from.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DecisionRecord {
    /// Unix seconds.
    pub ts: u64,
    /// Model id the client asked for (`auto`, `profile/rust`, ...).
    pub requested_model: String,
    /// Backend that finally answered, e.g. `ollama@127.0.0.1:11434`.
    pub backend: Option<String>,
    pub model: Option<String>,
    /// Tier that answered.
    pub tier: Option<Tier>,
    pub profile: Option<String>,
    /// Same text as the `x-ai-router-reason` header.
    pub reason: String,
    pub estimated_tokens: usize,
    pub has_tools: bool,
    /// Minimum tier chosen by the scorer; `None` for explicit model ids,
    /// `auto:cloud` and pipelines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_tier: Option<Tier>,
    /// Size of the last user message. `prompt` below is cut at 4000 characters,
    /// so the fit reads the sizes from here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<scorer::Measures>,
    /// Last user message, in clear (see Privacy in the README).
    pub prompt: String,
    pub ok: bool,
}
