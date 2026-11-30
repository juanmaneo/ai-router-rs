#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::artifacts`, exercising the public API.

use ai_router::artifacts::*;

use ai_router::ir::{Conversation, Message, Role, ToolCall};
use serde_json::json;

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
            before: Artifacts::prefix_key(before),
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
                .map(|a| a.blocks[0].as_str().expect("test setup failed").to_owned())
        })
        .collect()
}

#[test]
fn fingerprint_halves_are_preserved_when_artifact_turns_are_recorded() {
    let a = ai_router::artifacts::Artifacts::new(8);
    let prefix = ai_router::ir::Message::text(ai_router::ir::Role::User, "prefix");
    let turn = ai_router::ir::Message::text(ai_router::ir::Role::Assistant, "answer");
    let before = ai_router::artifacts::Artifacts::prefix_key(std::slice::from_ref(&prefix));
    a.record(
        "anthropic",
        ai_router::artifacts::Finished {
            before,
            call_ids: &[],
            text: &turn.text,
            blocks: Some(vec![json!("kept")]),
            cache_read: 0,
            cache_written: 0,
        },
    );
    let conversation = ai_router::ir::Conversation {
        messages: vec![prefix, turn],
        tools: vec![],
    };
    assert_eq!(
        tags(&a.attach("anthropic", &conversation)),
        [None, Some("kept".into())]
    );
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
        before: Artifacts::prefix_key(&[]),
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
