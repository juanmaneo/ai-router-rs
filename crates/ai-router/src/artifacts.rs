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

pub struct Artifacts {
    lru: Lru<Arc<NativeTurn>>,
    anthropic: CacheTokens,
    gemini: CacheTokens,
}

/// What a finished provider turn leaves behind.
pub struct Finished<'a> {
    /// The conversation that was sent.
    pub before: &'a [Message],
    /// Router ids of the tool calls of the turn, in order.
    pub call_ids: &'a [String],
    pub text: &'a str,
    /// The provider's blocks, when the turn has any that must go back.
    pub blocks: Option<Vec<Value>>,
    /// Input tokens the provider read from, and wrote to, its prompt cache.
    pub cache_read: u64,
    pub cache_written: u64,
}

impl Artifacts {
    pub fn new(entries: usize) -> Artifacts {
        Artifacts {
            lru: Lru::new(entries),
            anthropic: CacheTokens::default(),
            gemini: CacheTokens::default(),
        }
    }

    /// A turn is its tool-call ids (router-issued, unique) or, without calls, its text.
    fn key<'a>(
        provider: &str,
        before: &[Message],
        call_ids: impl Iterator<Item = &'a str>,
        text: &str,
    ) -> Key {
        let ids: Vec<&str> = call_ids.collect();
        let turn = if ids.is_empty() {
            json!(text.trim())
        } else {
            json!(ids)
        };
        Key::of(&json!(["artifact", provider, before, turn]))
    }

    fn tokens(&self, provider: &str) -> &CacheTokens {
        if provider == crate::backends::anthropic::PROVIDER {
            &self.anthropic
        } else {
            &self.gemini
        }
    }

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
    pub fn attach(&self, provider: &str, conv: &Conversation) -> Conversation {
        let mut out = conv.clone();
        for i in (0..out.messages.len()).rev() {
            let m = &out.messages[i];
            if m.role != Role::Assistant {
                continue;
            }
            let ids = m.tool_calls.iter().map(|c| c.id.as_str());
            let key = Artifacts::key(provider, &out.messages[..i], ids, &m.text);
            match self.lru.get(key) {
                Some(turn) => out.messages[i].artifact = Some(turn),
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
mod tests {
    use super::*;
    use crate::ir::ToolCall;

    fn assistant(text: &str, ids: &[&str]) -> Message {
        let mut m = Message::text(Role::Assistant, text);
        m.tool_calls = ids
            .iter()
            .map(|id| ToolCall {
                id: (*id).into(),
                name: "ls".into(),
                arguments: "{}".into(),
            })
            .collect();
        m
    }

    fn keep(a: &Artifacts, provider: &'static str, before: &[Message], turn: &Message, tag: &str) {
        let ids: Vec<String> = turn.tool_calls.iter().map(|c| c.id.clone()).collect();
        a.record(
            provider,
            Finished {
                before,
                call_ids: &ids,
                text: &turn.text,
                blocks: Some(vec![json!(tag)]),
                cache_read: 0,
                cache_written: 0,
            },
        );
    }

    fn tags(c: &Conversation) -> Vec<Option<String>> {
        c.messages
            .iter()
            .map(|m| {
                m.artifact
                    .as_ref()
                    .map(|a| a.blocks[0].as_str().unwrap().to_owned())
            })
            .collect()
    }

    #[test]
    fn turns_get_their_blocks_back_for_their_own_provider_only() {
        let a = Artifacts::new(64);
        let mut msgs = vec![Message::text(Role::User, "list")];
        let call = assistant("", &["rt_1"]);
        keep(&a, "anthropic", &msgs, &call, "one");
        msgs.push(call);
        let mut result = Message::text(Role::Tool, "a.rs");
        result.tool_call_id = Some("rt_1".into());
        msgs.push(result);
        // the text answer: matched on its text, whitespace aside
        keep(
            &a,
            "anthropic",
            &msgs,
            &assistant("Found a.rs. ", &[]),
            "two",
        );
        msgs.push(assistant("Found a.rs.", &[]));
        msgs.push(Message::text(Role::User, "thanks"));
        let conv = Conversation {
            messages: msgs,
            tools: vec![],
        };

        let back = a.attach("anthropic", &conv);
        assert_eq!(
            tags(&back),
            [None, Some("one".into()), None, Some("two".into()), None]
        );
        assert_eq!(
            tags(&a.attach("gemini", &conv)),
            [None, None, None, None, None]
        );
    }

    #[test]
    fn a_turn_without_its_blocks_cuts_off_all_older_ones() {
        let a = Artifacts::new(64);
        let first = assistant("one", &[]);
        let second = assistant("two", &[]);
        let mut msgs = vec![Message::text(Role::User, "a")];
        keep(&a, "gemini", &msgs, &first, "first");
        msgs.push(first);
        msgs.push(Message::text(Role::User, "b"));
        // the second turn was answered by another provider: nothing kept for gemini
        msgs.push(second);
        msgs.push(Message::text(Role::User, "c"));
        let conv = Conversation {
            messages: msgs,
            tools: vec![],
        };
        assert!(tags(&a.attach("gemini", &conv)).iter().all(Option::is_none));
    }

    #[test]
    fn a_different_history_is_a_different_turn() {
        let a = Artifacts::new(64);
        let turn = assistant("ok", &[]);
        keep(
            &a,
            "anthropic",
            &[Message::text(Role::User, "a")],
            &turn,
            "x",
        );
        let conv = Conversation {
            messages: vec![Message::text(Role::User, "b"), turn],
            tools: vec![],
        };
        assert_eq!(tags(&a.attach("anthropic", &conv)), [None, None]);
    }

    #[test]
    fn prompt_cache_tokens_are_counted_per_provider_and_turns_without_blocks_are_not_kept() {
        let a = Artifacts::new(64);
        let finished = |read, written| Finished {
            before: &[],
            call_ids: &[],
            text: "t",
            blocks: None,
            cache_read: read,
            cache_written: written,
        };
        a.record("anthropic", finished(100, 20));
        a.record("anthropic", finished(5, 0));
        a.record("gemini", finished(7, 0));
        let s = a.stats();
        assert_eq!(s["turns_kept"], 0);
        assert_eq!(
            s["prompt_cache_tokens"],
            json!({"anthropic": {"read": 105, "written": 20}, "gemini": {"read": 7, "written": 0}})
        );
    }
}
