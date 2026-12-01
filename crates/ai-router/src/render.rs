#![deny(clippy::unwrap_used, clippy::expect_used)]
//! IR -> wire rendering per backend dialect. Pure
//! functions, tested with the same fixture history for every dialect.

use crate::config::Dialect;
use crate::ir::{Conversation, Message, Role};
use crate::openai;
use serde_json::{Map, Value};
use std::borrow::Cow;

/// Shape rules applied before the generic OpenAI rendering.
///
/// - `Anthropic`: no leading whitespace-only turns, strict user/assistant
///   alternation (consecutive same-role turns are merged), tool results are
///   grouped right after their call, trailing assistant whitespace trimmed,
///   and the final message is never an assistant message (the compat layer
///   treats that as prefill, which not every model accepts).
/// - `Gemini`: a tool result must directly follow its call; anything else is
///   turned into user text. Several system messages are merged into one.
/// - `Generic`: as is.
#[must_use]
pub fn conversation_for<'a>(dialect: Dialect, conv: &'a Conversation) -> Cow<'a, Conversation> {
    match dialect {
        Dialect::Generic | Dialect::Openai => Cow::Borrowed(conv),
        Dialect::Anthropic => Cow::Owned(anthropic(conv)),
        Dialect::Gemini => Cow::Owned(gemini(conv)),
    }
}

/// Full OpenAI-compatible request body for a dialect.
#[must_use]
pub fn openai_body(
    dialect: Dialect,
    model: &str,
    conv: &Conversation,
    params: &openai::Params,
    stream: bool,
) -> Value {
    openai_body_with_effort(dialect, model, conv, params, stream, None)
}

/// Full OpenAI-compatible request body with optional model reasoning effort.
#[must_use]
pub fn openai_body_with_effort(
    dialect: Dialect,
    model: &str,
    conv: &Conversation,
    params: &openai::Params,
    stream: bool,
    effort: Option<&str>,
) -> Value {
    let shaped = conversation_for(dialect, conv);
    let mut body = Map::new();
    body.insert("model".into(), model.into());
    let mut messages = openai::render_messages(&shaped);
    if dialect == Dialect::Gemini {
        sign_tool_calls_for_gemini(&mut messages);
    }
    body.insert("messages".into(), Value::Array(messages));
    body.insert("stream".into(), stream.into());
    if stream {
        body.insert(
            "stream_options".into(),
            serde_json::json!({"include_usage": true}),
        );
    }
    if let Some(m) = params.max_tokens {
        let key = if dialect == Dialect::Openai {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        body.insert(key.into(), m.into());
    } else if dialect == Dialect::Anthropic {
        // Anthropic's compat layer requires max_tokens.
        body.insert("max_tokens".into(), 8192.into());
    }
    if let Some(t) = params.temperature {
        body.insert("temperature".into(), t.into());
    }
    if let Some(t) = params.top_p {
        body.insert("top_p".into(), t.into());
    }
    if !params.stop.is_empty() {
        body.insert("stop".into(), serde_json::json!(params.stop));
    }
    if !shaped.tools.is_empty() {
        body.insert("tools".into(), Value::Array(openai::render_tools(&shaped)));
        if let Some(tc) = &params.tool_choice {
            body.insert("tool_choice".into(), tc.clone());
        }
        if matches!(dialect, Dialect::Generic | Dialect::Openai)
            && let Some(p) = params.parallel_tool_calls
        {
            body.insert("parallel_tool_calls".into(), p.into());
        }
    }
    if dialect == Dialect::Openai {
        if let Some(reasoning_level) = effort {
            body.insert("reasoning_effort".into(), reasoning_level.into());
        } else if !shaped.tools.is_empty() {
            // Tool calls need an explicit no-reasoning setting only when no stage effort was configured.
            body.insert("reasoning_effort".into(), "none".into());
        }
    }
    Value::Object(body)
}

/// Gemini 3 answers HTTP 400 to a history whose assistant tool calls carry no
/// thought signature. The router never replays provider signatures (reasoning
/// and signatures are never accepted back as history), so the calls look
/// foreign to Gemini even when it made them. Google
/// documents this value for history it did not generate: it skips the check.
/// Verified live: without it 400, with it 200. Only the first call of a message
/// gets it, as in Gemini's own responses.
pub(crate) const GEMINI_UNSIGNED_CALL: &str = "skip_thought_signature_validator";

fn sign_tool_calls_for_gemini(messages: &mut [Value]) {
    for m in messages {
        let first = m
            .get_mut("tool_calls")
            .and_then(Value::as_array_mut)
            .and_then(|calls| calls.first_mut())
            .and_then(Value::as_object_mut);
        if let Some(call) = first {
            call.insert(
                "extra_content".into(),
                serde_json::json!({"google": {"thought_signature": GEMINI_UNSIGNED_CALL}}),
            );
        }
    }
}

fn merge_systems(conv: &Conversation) -> (String, Vec<Message>) {
    let mut system = String::new();
    let mut rest = Vec::new();
    for m in &conv.messages {
        if m.role == Role::System {
            if !system.is_empty() {
                system.push_str("\n\n");
            }
            system.push_str(&m.text);
        } else {
            rest.push(m.clone());
        }
    }
    (system, rest)
}

fn anthropic(conv: &Conversation) -> Conversation {
    let (system, rest) = merge_systems(conv);
    let mut out: Vec<Message> = Vec::new();
    for mut m in rest {
        if m.role == Role::Assistant {
            m.text = m.text.trim_end().to_owned();
            if m.is_empty() {
                continue;
            }
        }
        // Anthropic wants tool results as user-side content: a Tool message
        // may only follow an assistant message with calls or another Tool.
        if m.role == Role::Tool {
            let ok = matches!(out.last(), Some(p) if p.role == Role::Tool || (p.role == Role::Assistant && !p.tool_calls.is_empty()));
            if !ok {
                m.role = Role::User;
                m.text = format!("[Result of an earlier tool call]\n{}", m.text);
                m.tool_call_id = None;
            }
        }
        match out.last_mut() {
            // merge consecutive user turns (tool results do not count as user here)
            Some(p) if p.role == m.role && m.role == Role::User => {
                if !m.text.is_empty() {
                    if !p.text.is_empty() {
                        p.text.push_str("\n\n");
                    }
                    p.text.push_str(&m.text);
                }
                p.images.extend(m.images);
            }
            Some(p) if p.role == m.role && m.role == Role::Assistant => {
                // a merged turn is no longer the one the provider wrote
                p.artifact = None;
                if !m.text.is_empty() {
                    if !p.text.is_empty() {
                        p.text.push('\n');
                    }
                    p.text.push_str(&m.text);
                }
                p.tool_calls.extend(m.tool_calls);
            }
            _ => out.push(m),
        }
    }
    if out.first().is_some_and(|m| m.role == Role::Assistant) {
        out.insert(0, Message::text(Role::User, "(continue)"));
    }
    if out.last().is_some_and(|m| m.role == Role::Assistant) {
        out.push(Message::text(Role::User, "(continue)"));
    }
    let mut messages = Vec::with_capacity(out.len() + 1);
    if !system.is_empty() {
        messages.push(Message::text(Role::System, system));
    }
    messages.extend(out);
    Conversation {
        messages,
        tools: conv.tools.clone(),
    }
}

fn gemini(conv: &Conversation) -> Conversation {
    let (system, rest) = merge_systems(conv);
    let mut out: Vec<Message> = Vec::new();
    for mut m in rest {
        if m.role == Role::Assistant && m.is_empty() {
            continue;
        }
        if m.role == Role::Tool {
            let answered = m.tool_call_id.as_deref().is_some_and(|id| {
                out.iter()
                    .rev()
                    .take(8)
                    .any(|p| p.tool_calls.iter().any(|c| c.id == id))
            });
            if !answered {
                m.role = Role::User;
                m.text = format!("[Result of an earlier tool call]\n{}", m.text);
                m.tool_call_id = None;
            }
        }
        out.push(m);
    }
    let mut messages = Vec::with_capacity(out.len() + 1);
    if !system.is_empty() {
        messages.push(Message::text(Role::System, system));
    }
    messages.extend(out);
    Conversation {
        messages,
        tools: conv.tools.clone(),
    }
}
