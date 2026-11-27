//! IR -> wire rendering per backend dialect. Pure
//! functions, tested with the same fixture history for every dialect.

use crate::config::Dialect;
use crate::ir::{Conversation, Message, Role};
use crate::openai;
use serde_json::{Map, Value};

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
pub fn conversation_for(dialect: Dialect, conv: &Conversation) -> Conversation {
    match dialect {
        Dialect::Generic | Dialect::Openai => conv.clone(),
        Dialect::Anthropic => anthropic(conv),
        Dialect::Gemini => gemini(conv),
    }
}

/// Full OpenAI-compatible request body for a dialect.
pub fn openai_body(
    dialect: Dialect,
    model: &str,
    conv: &Conversation,
    params: &openai::Params,
    stream: bool,
) -> Value {
    let conv = conversation_for(dialect, conv);
    let mut body = Map::new();
    body.insert("model".into(), model.into());
    let mut messages = openai::render_messages(&conv);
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
    if !conv.tools.is_empty() {
        body.insert("tools".into(), Value::Array(openai::render_tools(&conv)));
        if dialect == Dialect::Openai {
            // /v1/chat/completions refuses function tools on reasoning models unless effort is "none".
            body.insert("reasoning_effort".into(), "none".into());
        }
        if let Some(tc) = &params.tool_choice {
            body.insert("tool_choice".into(), tc.clone());
        }
        if matches!(dialect, Dialect::Generic | Dialect::Openai)
            && let Some(p) = params.parallel_tool_calls
        {
            body.insert("parallel_tool_calls".into(), p.into());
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ToolCall;
    use serde_json::json;

    /// Same messy history as `openai::tests::messy_history`, after ingest.
    fn fixture() -> Conversation {
        let (c, _) = openai::ingest(&openai::tests::messy_history(), None);
        c
    }

    fn roles(c: &Conversation) -> Vec<Role> {
        c.messages.iter().map(|m| m.role).collect()
    }

    #[test]
    fn generic_is_identity() {
        let c = fixture();
        assert_eq!(conversation_for(Dialect::Generic, &c), c);
    }

    #[test]
    fn anthropic_alternates_and_keeps_tool_pairs() {
        let c = conversation_for(Dialect::Anthropic, &fixture());
        let r = roles(&c);
        assert_eq!(r[0], Role::System);
        // user, assistant(call), tool, [orphan merged into user], assistant, user
        assert_eq!(
            &r[1..],
            &[
                Role::User,
                Role::Assistant,
                Role::Tool,
                Role::User,
                Role::Assistant,
                Role::User
            ]
        );
        // the tool result still points at the call
        let call_id = &c.messages[2].tool_calls[0].id;
        assert_eq!(
            c.messages[3].tool_call_id.as_deref(),
            Some(call_id.as_str())
        );
        // the orphan result became user text between the tool pair and the final answer
        assert!(c.messages[4].text.contains("stale result"));
        assert_eq!(c.messages[6].text, "thanks");
        assert_ne!(c.messages.last().unwrap().role, Role::Assistant);
    }

    #[test]
    fn anthropic_never_ends_on_assistant_and_trims_trailing_whitespace() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "q"));
        c.messages.push(Message::text(Role::Assistant, "a  \n"));
        let out = conversation_for(Dialect::Anthropic, &c);
        assert_eq!(out.messages[1].text, "a");
        assert_eq!(out.messages.last().unwrap().role, Role::User);
    }

    #[test]
    fn anthropic_merges_consecutive_user_turns() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "one"));
        c.messages.push(Message::text(Role::User, "two"));
        let out = conversation_for(Dialect::Anthropic, &c);
        assert_eq!(out.messages.len(), 1);
        assert_eq!(out.messages[0].text, "one\n\ntwo");
    }

    #[test]
    fn gemini_only_keeps_answered_tool_results() {
        let c = conversation_for(Dialect::Gemini, &fixture());
        let tools: Vec<_> = c.messages.iter().filter(|m| m.role == Role::Tool).collect();
        assert_eq!(tools.len(), 1);
        assert!(
            c.messages
                .iter()
                .any(|m| m.role == Role::User && m.text.contains("stale result"))
        );
    }

    #[test]
    fn multiple_systems_merge_for_strict_dialects() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::System, "a"));
        c.messages.push(Message::text(Role::System, "b"));
        c.messages.push(Message::text(Role::User, "q"));
        for d in [Dialect::Anthropic, Dialect::Gemini] {
            let out = conversation_for(d, &c);
            assert_eq!(out.messages.len(), 2, "{d:?}");
            assert_eq!(out.messages[0].text, "a\n\nb");
        }
    }

    #[test]
    fn body_has_required_fields_per_dialect() {
        let mut c = fixture();
        c.tools.push(crate::ir::ToolDef {
            name: "read_file".into(),
            description: None,
            parameters: Some(json!({"type":"object"})),
        });
        let p = openai::Params {
            parallel_tool_calls: Some(false),
            ..Default::default()
        };
        let a = openai_body(Dialect::Anthropic, "claude-haiku-5-5", &c, &p, true);
        assert_eq!(a["max_tokens"], 8192);
        assert_eq!(a["stream_options"]["include_usage"], true);
        assert!(a.get("parallel_tool_calls").is_none());
        assert_eq!(a["tools"][0]["function"]["name"], "read_file");
        let g = openai_body(Dialect::Generic, "m", &c, &p, false);
        assert!(g.get("max_tokens").is_none());
        assert_eq!(g["parallel_tool_calls"], false);
        assert!(g.get("stream_options").is_none());
        // nothing model-bound in any body
        for b in [&a, &g] {
            let s = b.to_string();
            assert!(!s.contains("reasoning") && !s.contains("signature"), "{s}");
        }
    }

    #[test]
    fn only_gemini_gets_signatures_and_only_on_the_first_call_of_a_message() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "q"));
        let mut a = Message::text(Role::Assistant, "");
        for (id, name) in [("rt_1", "f"), ("rt_2", "g")] {
            a.tool_calls.push(ToolCall {
                id: id.into(),
                name: name.into(),
                arguments: "{}".into(),
            });
        }
        c.messages.push(a);
        for id in ["rt_1", "rt_2"] {
            let mut t = Message::text(Role::Tool, "r");
            t.tool_call_id = Some(id.into());
            c.messages.push(t);
        }
        let p = openai::Params::default();

        let g = openai_body(Dialect::Gemini, "gemini-x", &c, &p, false);
        let calls = &g["messages"][1]["tool_calls"];
        assert_eq!(
            calls[0]["extra_content"]["google"]["thought_signature"],
            "skip_thought_signature_validator"
        );
        assert!(calls[1].get("extra_content").is_none());
        assert!(g["messages"][0].get("tool_calls").is_none());

        for d in [Dialect::Anthropic, Dialect::Generic] {
            let b = openai_body(d, "m", &c, &p, false).to_string();
            assert!(
                !b.contains("extra_content") && !b.contains("signature"),
                "{d:?}"
            );
        }
    }

    #[test]
    fn unanswered_call_followed_by_user_is_fine_for_anthropic() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "q"));
        let mut a = Message::text(Role::Assistant, "");
        a.tool_calls.push(ToolCall {
            id: "rt_1".into(),
            name: "f".into(),
            arguments: "{}".into(),
        });
        c.messages.push(a);
        c.messages.push(Message::text(Role::User, "never mind"));
        let out = conversation_for(Dialect::Anthropic, &c);
        assert_eq!(roles(&out), [Role::User, Role::Assistant, Role::User]);
    }

    fn tool_msg(text: &str, call_id: &str) -> Message {
        Message {
            role: Role::Tool,
            text: text.into(),
            images: vec![],
            tool_calls: vec![],
            tool_call_id: Some(call_id.into()),
            artifact: None,
        }
    }

    fn call(id: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: "ls".into(),
            arguments: "{}".into(),
        }
    }

    #[test]
    fn explicit_sampling_params_and_tool_choice_reach_the_body() {
        let mut c = fixture();
        c.tools.push(crate::ir::ToolDef {
            name: "ls".into(),
            description: None,
            parameters: None,
        });
        let p = openai::Params {
            max_tokens: Some(321),
            temperature: Some(0.5),
            top_p: Some(0.9),
            stop: vec!["END".into()],
            tool_choice: Some(json!("required")),
            parallel_tool_calls: Some(true),
        };
        let g = openai_body(Dialect::Generic, "m", &c, &p, false);
        assert_eq!(g["max_tokens"], 321);
        assert_eq!(g["temperature"], json!(0.5f32));
        assert_eq!(g["top_p"], json!(0.9f32));
        assert_eq!(g["stop"], json!(["END"]));
        assert_eq!(g["tool_choice"], "required");
        assert_eq!(g["parallel_tool_calls"], true);
        // Anthropic keeps the caller's max_tokens, and gets no parallel-calls flag
        let a = openai_body(Dialect::Anthropic, "m", &c, &p, false);
        assert_eq!(a["max_tokens"], 321);
        assert_eq!(a["tool_choice"], "required");
        assert!(a.get("parallel_tool_calls").is_none());
    }

    #[test]
    fn anthropic_merges_neighbouring_turns_and_drops_blank_ones() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, ""));
        c.messages.push(Message::text(Role::User, "q"));
        c.messages.push(Message::text(Role::Assistant, "   "));
        let mut no_text = Message::text(Role::Assistant, "");
        no_text.tool_calls.push(call("rt_0"));
        c.messages.push(no_text);
        for (text, id) in [("x", "rt_1"), ("y", "rt_2")] {
            let mut m = Message::text(Role::Assistant, text);
            m.tool_calls.push(call(id));
            c.messages.push(m);
        }
        let mut silent = Message::text(Role::Assistant, "");
        silent.tool_calls.push(call("rt_3"));
        c.messages.push(silent);

        let out = conversation_for(Dialect::Anthropic, &c);
        assert_eq!(roles(&out), [Role::User, Role::Assistant, Role::User]);
        assert_eq!(out.messages[0].text, "q");
        assert_eq!(out.messages[1].text, "x\ny");
        assert_eq!(out.messages[1].tool_calls.len(), 4);
        assert_eq!(out.messages[2].text, "(continue)");
    }

    #[test]
    fn anthropic_turns_an_orphaned_result_into_user_text() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "q"));
        c.messages.push(tool_msg("stale", "gone"));
        let out = conversation_for(Dialect::Anthropic, &c);
        assert_eq!(out.messages.len(), 1);
        assert_eq!(
            out.messages[0].text,
            "q\n\n[Result of an earlier tool call]\nstale"
        );
        assert!(out.messages[0].tool_call_id.is_none());
    }

    #[test]
    fn gemini_drops_blank_assistant_turns_and_demotes_unanswered_results() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, "q"));
        c.messages.push(Message::text(Role::Assistant, ""));
        c.messages.push(tool_msg("stale", "gone"));
        let out = conversation_for(Dialect::Gemini, &c);
        assert_eq!(roles(&out), [Role::User, Role::User]);
        assert!(out.messages[1].text.contains("stale"));
        assert!(out.messages[1].tool_call_id.is_none());
    }

    #[test]
    fn generic_bodies_forward_the_parallel_flag_only_when_it_is_set() {
        let mut c = fixture();
        c.tools.push(crate::ir::ToolDef {
            name: "ls".into(),
            description: None,
            parameters: None,
        });
        let unset = openai_body(Dialect::Generic, "m", &c, &openai::Params::default(), false);
        assert!(unset.get("parallel_tool_calls").is_none());
    }

    #[test]
    fn anthropic_merges_empty_user_turns_and_opens_with_a_user_turn() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::Assistant, "first"));
        c.messages.push(Message::text(Role::User, "q"));
        c.messages.push(Message::text(Role::User, ""));
        let out = conversation_for(Dialect::Anthropic, &c);
        assert_eq!(roles(&out), [Role::User, Role::Assistant, Role::User]);
        assert_eq!(out.messages[2].text, "q");
    }

    #[test]
    fn openai_dialect_sends_max_completion_tokens_and_no_max_tokens() {
        let c = fixture();
        let p = openai::Params {
            max_tokens: Some(64),
            parallel_tool_calls: Some(true),
            ..Default::default()
        };
        let o = openai_body(Dialect::Openai, "gpt-6-luna", &c, &p, true);
        assert_eq!(o["max_completion_tokens"], 64);
        assert!(o.get("max_tokens").is_none());
        let g = openai_body(Dialect::Generic, "m", &c, &p, true);
        assert_eq!(g["max_tokens"], 64);
        assert!(g.get("max_completion_tokens").is_none());
    }

    #[test]
    fn openai_dialect_with_tools_disables_reasoning_effort() {
        let mut c = fixture();
        c.tools.push(crate::ir::ToolDef {
            name: "ls".into(),
            description: None,
            parameters: None,
        });
        let p = openai::Params::default();
        let o = openai_body(Dialect::Openai, "gpt-6-luna", &c, &p, true);
        assert!(o.get("tools").is_some());
        assert_eq!(o["reasoning_effort"], "none");
        let g = openai_body(Dialect::Generic, "m", &c, &p, true);
        assert!(g.get("reasoning_effort").is_none());
    }
}
