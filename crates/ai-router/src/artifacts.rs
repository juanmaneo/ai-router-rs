#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Provider artifacts: what a provider needs back from its own earlier turns and the
//! client never returns. Anthropic wants its thinking blocks, signatures included, back
//! unchanged inside a tool loop; Gemini wants its thought signatures. The router keeps
//! them here, keyed by the conversation that led to the turn and the turn itself, and
//! attaches them again only when the next request goes to the same provider. Any other
//! backend gets the plain, provider-neutral turn, so switching models stays seamless.
//!
//! Memory only: after a restart old turns go without their blocks, which providers
//! accept (Anthropic then thinks afresh, Gemini gets the validator-skip signature).

use crate::cache::{Key, Lru};
use crate::ir::{Conversation, Message, NativeTurn, Role};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Default)]
struct CacheTokens {
    read: AtomicU64,
    written: AtomicU64,
}

/// Memory cache for provider-specific data needed to continue earlier turns.
pub struct Artifacts {
    lru: Lru<Arc<NativeTurn>>,
    anthropic: CacheTokens,
    gemini: CacheTokens,
}

/// What a finished provider turn leaves behind.
pub struct Finished<'a> {
    /// Fingerprint of the conversation that was sent.
    pub before: Key,
    /// Router ids of the tool calls of the turn, in order.
    pub call_ids: &'a [String],
    /// Assistant text used to identify a turn without tool calls.
    pub text: &'a str,
    /// The provider's blocks, when the turn has any that must go back.
    pub blocks: Option<Vec<Value>>,
    /// Input tokens the provider read from its prompt cache.
    pub cache_read: u64,
    /// Input tokens written to the provider's prompt cache.
    pub cache_written: u64,
}

impl Artifacts {
    /// Creates an artifact cache with room for at least `entries` turns.
    #[must_use]
    pub fn new(entries: usize) -> Artifacts {
        Artifacts {
            lru: Lru::new(entries),
            anthropic: CacheTokens::default(),
            gemini: CacheTokens::default(),
        }
    }

    /// Fingerprint of the conversation prefix preceding a turn.
    #[must_use]
    pub fn prefix_key(before: &[Message]) -> Key {
        Key::of(&json!(before))
    }

    /// A turn is its tool-call ids (router-issued, unique) or, without calls, its text.
    fn key<'a>(
        provider: &str,
        before: Key,
        call_ids: impl Iterator<Item = &'a str>,
        text: &str,
    ) -> Key {
        let ids: Vec<&str> = call_ids.collect();
        let turn = if ids.is_empty() {
            json!(text.trim())
        } else {
            json!(ids)
        };
        // Each cast selects one 64-bit half of the fingerprint; truncation is the
        // defined extraction of the low half, and shifting selects the high half.
        #[allow(clippy::cast_possible_truncation)]
        let prefix = [(before.0 >> 64) as u64, before.0 as u64];
        Key::of(&json!(["artifact", provider, prefix, turn]))
    }

    fn tokens(&self, provider: &str) -> &CacheTokens {
        if provider == crate::backends::anthropic::PROVIDER {
            &self.anthropic
        } else {
            &self.gemini
        }
    }

    /// Records cache usage and retains provider blocks when the turn supplies them.
    pub fn record(&self, provider: &'static str, f: Finished<'_>) {
        let t = self.tokens(provider);
        t.read.fetch_add(f.cache_read, Relaxed);
        t.written.fetch_add(f.cache_written, Relaxed);
        if let Some(blocks) = f.blocks {
            let key = Artifacts::key(
                provider,
                f.before,
                f.call_ids.iter().map(String::as_str),
                f.text,
            );
            self.lru
                .insert(key, Arc::new(NativeTurn { provider, blocks }));
        }
    }

    /// `conv` with the provider's own blocks on its assistant turns. Only a contiguous
    /// run of turns from the end gets them: the APIs accept older turns without their
    /// blocks, but not a turn without them between two turns with them.
    pub fn attach<'a>(
        &self,
        provider: &str,
        conv: &'a Conversation,
    ) -> std::borrow::Cow<'a, Conversation> {
        let mut out = std::borrow::Cow::Borrowed(conv);
        for i in (0..out.messages.len()).rev() {
            let m = &out.messages[i];
            if m.role != Role::Assistant {
                continue;
            }
            let ids = m.tool_calls.iter().map(|c| c.id.as_str());
            let key = Artifacts::key(
                provider,
                Artifacts::prefix_key(&out.messages[..i]),
                ids,
                &m.text,
            );
            match self.lru.get(key) {
                Some(turn) => out.to_mut().messages[i].artifact = Some(turn),
                None => break,
            }
        }
        out
    }

    /// For `/v1/router/status`.
    pub fn stats(&self) -> Value {
        let t = |c: &CacheTokens| json!({"read": c.read.load(Relaxed), "written": c.written.load(Relaxed)});
        json!({
            "turns_kept": self.lru.len(),
            "prompt_cache_tokens": {"anthropic": t(&self.anthropic), "gemini": t(&self.gemini)},
        })
    }
}

#[cfg(test)]
#[path = "../tests/unit_artifacts.rs"]
mod tests;
