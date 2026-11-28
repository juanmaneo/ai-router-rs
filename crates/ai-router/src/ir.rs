//! Canonical, provider-neutral conversation representation.
//!
//! Everything the router sends to a backend is rendered from this; everything
//! a client sends is sanitized into it. Reasoning text, signatures and provider
//! fields from the client are never accepted. The one provider-specific thing a
//! message can carry is a [`NativeTurn`] the router itself kept from the provider
//! that wrote it, attached only when the next request goes to that same provider.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Router-issued id (`rt_...`), valid on every provider.
    pub id: String,
    pub name: String,
    /// JSON text of the arguments. Kept as text so that a model's slightly
    /// invalid JSON is replayed verbatim instead of being "repaired".
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Image {
    /// A data: URL or an http(s) URL, as received.
    pub url: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    /// Text content. Several text parts from the wire are joined with `\n`.
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<Image>,
    /// Assistant only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Tool only: id of the call this message answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Assistant only: the provider's own blocks for this turn (thinking with its
    /// signature), attached just before rendering for that same provider. Never
    /// serialized, so it reaches neither the client nor any cache key.
    #[serde(skip)]
    pub artifact: Option<Arc<NativeTurn>>,
}

/// An assistant turn exactly as one provider produced it: Anthropic content blocks or
/// Gemini parts, with tool-call ids already replaced by the router's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeTurn {
    pub provider: &'static str,
    pub blocks: Vec<Value>,
}

impl Message {
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Message {
            role,
            text: text.into(),
            images: vec![],
            tool_calls: vec![],
            tool_call_id: None,
            artifact: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty() && self.images.is_empty() && self.tool_calls.is_empty()
    }
}

/// A tool definition as the client sent it (OpenAI `function` shape). Kept as
/// raw JSON schema; only the name is needed by the router.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Conversation {
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDef>,
}

impl Conversation {
    /// Text of the last user message, which is what the scorer sees.
    pub fn last_user_text(&self) -> &str {
        self.messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map(|m| m.text.as_str())
            .unwrap_or("")
    }

    /// Whether any message carries an image, which only vision-capable targets can take.
    pub fn has_images(&self) -> bool {
        self.messages.iter().any(|m| !m.images.is_empty())
    }

    /// True while the client is in a tool loop: the newest message answers a
    /// tool call rather than starting a new user turn.
    pub fn in_tool_loop(&self) -> bool {
        matches!(self.messages.last(), Some(m) if m.role == Role::Tool)
    }

    /// Detects a repeated assistant tool-call batch in the current user turn.
    /// Call IDs are ignored and valid JSON arguments are compared canonically.
    pub fn has_repeated_tool_call_loop(&self) -> bool {
        if !self.in_tool_loop() {
            return false;
        }
        let Some(start) = self
            .messages
            .iter()
            .rposition(|message| message.role == Role::User)
        else {
            return false;
        };
        let mut previous: Option<Vec<(String, String)>> = None;
        let mut consecutive = 0;
        for message in &self.messages[start + 1..] {
            if message.role != Role::Assistant {
                continue;
            }
            if message.tool_calls.is_empty() {
                previous = None;
                consecutive = 0;
                continue;
            }
            let signature: Vec<_> = message
                .tool_calls
                .iter()
                .map(|call| {
                    let arguments = serde_json::from_str::<Value>(&call.arguments).map_or_else(
                        |_| call.arguments.trim().to_owned(),
                        |value| value.to_string(),
                    );
                    (call.name.clone(), arguments)
                })
                .collect();
            if previous.as_ref() == Some(&signature) {
                consecutive += 1;
            } else {
                previous = Some(signature);
                consecutive = 1;
            }
            if consecutive >= 2 {
                return true;
            }
        }
        false
    }

    /// Rough token estimate (chars / 4, plus a per-message overhead), enough
    /// for the "does it fit in `num_ctx`" hard rule. Tool schemas count too.
    pub fn estimated_tokens(&self) -> usize {
        let mut chars = 0usize;
        for m in &self.messages {
            chars += m.text.len() + 16;
            for c in &m.tool_calls {
                chars += c.name.len() + c.arguments.len() + 16;
            }
            // an image costs roughly a thousand tokens on most providers
            chars += m.images.len() * 4000;
        }
        for t in &self.tools {
            chars += t.name.len()
                + t.description.as_deref().map_or(0, str::len)
                + t.parameters.as_ref().map_or(0, |p| p.to_string().len());
        }
        chars / 4
    }

    /// Fingerprint of the conversation up to and including the first user
    /// message: stable for the whole thread, used as the sticky-session key.
    pub fn thread_key(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for m in &self.messages {
            m.role.hash(&mut h);
            m.text.hash(&mut h);
            if m.role == Role::User {
                break;
            }
        }
        h.finish()
    }

    /// Replaces trailing tool-loop structure (assistant tool calls + their
    /// results) with plain text, so a model that did not emit those calls can
    /// continue the turn. Earlier, completed exchanges
    /// are left alone: every provider accepts well-formed history.
    pub fn textualize_pending_tool_loop(&mut self) {
        let Some(start) = self.messages.iter().rposition(|m| m.role == Role::User) else {
            return;
        };
        if !self.messages[start + 1..]
            .iter()
            .any(|m| m.role == Role::Tool)
        {
            return;
        }
        let tail: Vec<Message> = self.messages.drain(start + 1..).collect();
        let mut out = String::new();
        let mut pending_calls: Vec<ToolCall> = Vec::new();
        for m in tail {
            match m.role {
                Role::Assistant => {
                    if !m.text.trim().is_empty() {
                        out.push_str(m.text.trim());
                        out.push('\n');
                    }
                    pending_calls.extend(m.tool_calls);
                }
                Role::Tool => {
                    let name = m
                        .tool_call_id
                        .as_deref()
                        .and_then(|id| pending_calls.iter().find(|c| c.id == *id))
                        .map(|c| c.name.clone())
                        .unwrap_or_else(|| "tool".into());
                    let args = m
                        .tool_call_id
                        .as_deref()
                        .and_then(|id| pending_calls.iter().find(|c| c.id == *id))
                        .map(|c| c.arguments.clone())
                        .unwrap_or_default();
                    out.push_str(&format!(
                        "[Tool `{name}` was called with arguments {args}; it returned:]\n{}\n",
                        m.text.trim()
                    ));
                }
                _ => {}
            }
        }
        let note = format!(
            "The previous assistant turn is being continued by a different model. \
             Here is what happened so far in this turn:\n\n{out}\n\
             Continue the task from here. If you need more information, ask for it or call a tool."
        );
        self.messages.push(Message::text(Role::User, note));
    }
}

/// Mints a router tool-call id. Prefixed so foreign ids are easy to tell apart.
pub fn new_tool_call_id() -> String {
    format!("rt_{}", uuid::Uuid::new_v4().simple())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(id: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: "read_file".into(),
            arguments: r#"{"path":"a"}"#.into(),
        }
    }

    #[test]
    fn last_user_text_and_tool_loop() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::System, "sys"));
        c.messages.push(Message::text(Role::User, "hello"));
        assert_eq!(c.last_user_text(), "hello");
        assert!(!c.in_tool_loop());
        let mut a = Message::text(Role::Assistant, "");
        a.tool_calls.push(call("rt_1"));
        c.messages.push(a);
        let mut t = Message::text(Role::Tool, "contents");
        t.tool_call_id = Some("rt_1".into());
        c.messages.push(t);
        assert!(c.in_tool_loop());
        assert_eq!(c.last_user_text(), "hello");
    }

    #[test]
    fn repeated_tool_call_loop_ignores_ids_and_json_spacing() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "inspect this"));
        let mut first = Message::text(Role::Assistant, "");
        first.tool_calls.push(call("rt_1"));
        c.messages.push(first);
        c.messages.push(Message::text(Role::Tool, "result one"));
        let mut second = Message::text(Role::Assistant, "");
        let mut repeated = call("rt_2");
        repeated.arguments = r#"{ "path" : "a" }"#.into();
        second.tool_calls.push(repeated);
        c.messages.push(second);
        c.messages.push(Message::text(Role::Tool, "result two"));
        assert!(c.has_repeated_tool_call_loop());

        c.messages.push(Message::text(Role::User, "new request"));
        c.messages.push(Message::text(Role::Tool, "not a loop"));
        assert!(!c.has_repeated_tool_call_loop());
    }

    #[test]
    fn repeated_tool_call_loop_requires_identical_consecutive_batches_and_tool_result() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "inspect this"));
        let mut first = Message::text(Role::Assistant, "");
        first.tool_calls.push(call("rt_1"));
        c.messages.push(first);
        c.messages.push(Message::text(Role::Tool, "result one"));
        let mut second = Message::text(Role::Assistant, "");
        let mut different = call("rt_2");
        different.arguments = r#"{"path":"b"}"#.into();
        second.tool_calls.push(different);
        c.messages.push(second);
        c.messages.push(Message::text(Role::Tool, "result two"));
        assert!(!c.has_repeated_tool_call_loop());
        c.messages.push(Message::text(Role::Assistant, "done"));
        assert!(!c.has_repeated_tool_call_loop());
    }

    #[test]
    fn thread_key_is_stable_across_turns() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::System, "sys"));
        c.messages.push(Message::text(Role::User, "first"));
        let k1 = c.thread_key();
        c.messages.push(Message::text(Role::Assistant, "answer"));
        c.messages.push(Message::text(Role::User, "second"));
        assert_eq!(k1, c.thread_key());
        let mut other = Conversation::default();
        other.messages.push(Message::text(Role::User, "other"));
        assert_ne!(k1, other.thread_key());
    }

    #[test]
    fn textualize_rewrites_only_the_pending_turn() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "old question"));
        let mut a0 = Message::text(Role::Assistant, "");
        a0.tool_calls.push(call("rt_0"));
        c.messages.push(a0);
        let mut t0 = Message::text(Role::Tool, "old result");
        t0.tool_call_id = Some("rt_0".into());
        c.messages.push(t0);
        c.messages
            .push(Message::text(Role::Assistant, "old answer"));

        c.messages.push(Message::text(Role::User, "new question"));
        let mut a1 = Message::text(Role::Assistant, "let me look");
        a1.tool_calls.push(call("rt_1"));
        c.messages.push(a1);
        let mut t1 = Message::text(Role::Tool, "file body");
        t1.tool_call_id = Some("rt_1".into());
        c.messages.push(t1);

        c.textualize_pending_tool_loop();
        assert_eq!(c.messages.len(), 6);
        // old exchange untouched
        assert_eq!(c.messages[1].tool_calls.len(), 1);
        assert_eq!(c.messages[2].role, Role::Tool);
        // pending exchange is now one user message with everything in it
        let last = c.messages.last().unwrap();
        assert_eq!(last.role, Role::User);
        assert!(last.text.contains("let me look"));
        assert!(last.text.contains("read_file"));
        assert!(last.text.contains(r#"{"path":"a"}"#));
        assert!(last.text.contains("file body"));
        assert!(!c.in_tool_loop());
    }

    #[test]
    fn textualize_is_a_noop_outside_a_tool_loop() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "q"));
        c.messages.push(Message::text(Role::Assistant, "a"));
        let before = c.clone();
        c.textualize_pending_tool_loop();
        assert_eq!(c, before);
    }

    #[test]
    fn token_estimate_counts_tools_and_images() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "x".repeat(400)));
        let base = c.estimated_tokens();
        assert!((100..120).contains(&base), "{base}");
        c.tools.push(ToolDef {
            name: "t".into(),
            description: None,
            parameters: Some(serde_json::json!({"a": "b".repeat(400)})),
        });
        assert!(c.estimated_tokens() > base + 90);
        c.messages[0].images.push(Image {
            url: "data:...".into(),
        });
        assert!(c.estimated_tokens() > base + 1000);
    }

    fn tool_result(text: &str, call_id: &str) -> Message {
        Message {
            role: Role::Tool,
            text: text.into(),
            images: vec![],
            tool_calls: vec![],
            tool_call_id: Some(call_id.into()),
            artifact: None,
        }
    }

    #[test]
    fn textualizing_needs_a_user_turn_to_anchor_on() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::Assistant, "hi"));
        c.messages.push(tool_result("r", "gone"));
        c.textualize_pending_tool_loop();
        assert_eq!(c.messages.len(), 2, "nothing to rewrite");
    }

    #[test]
    fn a_result_without_its_call_is_named_tool_and_stray_turns_are_dropped() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "q"));
        c.messages.push(tool_result("r", "gone"));
        c.messages.push(Message::text(Role::System, "aside"));
        c.textualize_pending_tool_loop();
        assert_eq!(c.messages.len(), 2);
        let note = c.messages[1].text.clone();
        assert!(note.contains("[Tool `tool`"), "{note}");
    }
}
