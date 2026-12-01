#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::render`, exercising the public API.

use ai_router::config::Dialect;
use ai_router::ir::{Conversation, Message, Role, ToolCall};
use ai_router::openai;
use ai_router::render::*;

use serde_json::json;

fn fixture() -> Conversation {
    let mut conversation = Conversation::default();
    conversation
        .messages
        .push(Message::text(Role::System, "system"));
    conversation
        .messages
        .push(Message::text(Role::User, "question"));

    let mut assistant = Message::text(Role::Assistant, "checking");
    assistant.tool_calls.push(call("rt_fixture"));
    conversation.messages.push(assistant);
    conversation
        .messages
        .push(tool_msg("tool result", "rt_fixture"));
    conversation
        .messages
        .push(Message::text(Role::User, "stale result"));
    conversation
        .messages
        .push(Message::text(Role::Assistant, "answer"));
    conversation
        .messages
        .push(Message::text(Role::User, "thanks"));
    conversation
}

fn roles(c: &Conversation) -> Vec<Role> {
    c.messages.iter().map(|m| m.role).collect()
}

#[test]
fn generic_is_identity() {
    let c = fixture();
    assert!(std::ptr::eq(
        conversation_for(Dialect::Generic, &c).as_ref(),
        &c
    ));
}

#[test]
fn anthropic_alternates_and_keeps_tool_pairs() {
    let input = fixture();
    let c = conversation_for(Dialect::Anthropic, &input);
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
    assert_ne!(
        c.messages.last().expect("test setup failed").role,
        Role::Assistant
    );
}

#[test]
fn anthropic_never_ends_on_assistant_and_trims_trailing_whitespace() {
    let mut c = Conversation::default();
    c.messages.push(Message::text(Role::User, "q"));
    c.messages.push(Message::text(Role::Assistant, "a  \n"));
    let out = conversation_for(Dialect::Anthropic, &c);
    assert_eq!(out.messages[1].text, "a");
    assert_eq!(
        out.messages.last().expect("test setup failed").role,
        Role::User
    );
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
    let input = fixture();
    let c = conversation_for(Dialect::Gemini, &input);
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
    c.tools.push(ai_router::ir::ToolDef {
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
    c.tools.push(ai_router::ir::ToolDef {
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
    c.tools.push(ai_router::ir::ToolDef {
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
fn openai_dialect_forwards_reasoning_effort_without_tools() {
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, "question")],
        tools: vec![],
    };
    let body = openai_body_with_effort(
        Dialect::Openai,
        "gpt-6-luna",
        &conversation,
        &openai::Params::default(),
        true,
        Some("high"),
    );

    assert_eq!(
        body["reasoning_effort"], "high",
        "auto effort should reach OpenAI when tools are not attached"
    );
}

#[test]
fn openai_dialect_with_tools_preserves_configured_max_effort() {
    let mut c = fixture();
    c.tools.push(ai_router::ir::ToolDef {
        name: "ls".into(),
        description: None,
        parameters: None,
    });
    let p = openai::Params::default();
    let body = openai_body_with_effort(Dialect::Openai, "gpt-6-luna", &c, &p, true, Some("max"));
    assert!(body.get("tools").is_some());
    assert_eq!(
        body["reasoning_effort"], "max",
        "configured max effort should not be discarded when tools are attached"
    );
}

#[test]
fn openai_dialect_with_tools_defaults_to_no_reasoning_effort_when_unset() {
    let mut c = fixture();
    c.tools.push(ai_router::ir::ToolDef {
        name: "ls".into(),
        description: None,
        parameters: None,
    });
    let params = openai::Params::default();
    let body = openai_body_with_effort(Dialect::Openai, "gpt-6-luna", &c, &params, true, None);
    assert!(body.get("tools").is_some());
    assert_eq!(
        body["reasoning_effort"], "none",
        "tool requests without configured effort should retain the safe default"
    );
}
