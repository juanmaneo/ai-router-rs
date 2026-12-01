#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::ir`, exercising the public API.

use ai_router::ir::*;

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
fn trailing_repeats_reset_at_a_new_user_turn() {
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
    assert_eq!(c.trailing_tool_repeats(), 2);

    c.messages.push(Message::text(Role::User, "new request"));
    c.messages.push(Message::text(Role::Tool, "not a loop"));
    assert_eq!(c.trailing_tool_repeats(), 0);
}

#[test]
fn trailing_repeats_skip_non_assistant_messages_and_stop_at_plain_replies() {
    let mut c = Conversation::default();
    c.messages.push(Message::text(Role::User, "inspect this"));
    let mut first = Message::text(Role::Assistant, "");
    first.tool_calls.push(call("rt_1"));
    c.messages.push(first);
    c.messages.push(Message::text(Role::Tool, "result one"));
    c.messages.push(Message::text(Role::System, "note"));
    c.messages.push(Message::text(Role::Assistant, "thinking"));
    let mut second = Message::text(Role::Assistant, "");
    second.tool_calls.push(call("rt_2"));
    c.messages.push(second);
    c.messages.push(Message::text(Role::Tool, "result two"));
    assert_eq!(c.trailing_tool_repeats(), 1);
}

#[test]
fn trailing_repeats_compare_malformed_arguments_verbatim() {
    let mut c = Conversation::default();
    c.messages.push(Message::text(Role::User, "inspect this"));
    for id in ["rt_1", "rt_2"] {
        let mut batch = Message::text(Role::Assistant, "");
        let mut malformed = call(id);
        malformed.arguments = "  not json  ".into();
        batch.tool_calls.push(malformed);
        c.messages.push(batch);
        c.messages.push(Message::text(Role::Tool, "result"));
    }
    assert_eq!(c.trailing_tool_repeats(), 2);
}

#[test]
fn trailing_repeats_require_identical_consecutive_batches() {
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
    assert_eq!(c.trailing_tool_repeats(), 1);
    c.messages.push(Message::text(Role::Assistant, "done"));
    assert_eq!(c.trailing_tool_repeats(), 0);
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
    let last = c.messages.last().expect("test setup failed");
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

fn push_batch(c: &mut Conversation, id: &str, arguments: &str) {
    let mut batch = Message::text(Role::Assistant, "");
    batch.tool_calls.push(ToolCall {
        id: id.into(),
        name: "read_file".into(),
        arguments: arguments.into(),
    });
    c.messages.push(batch);
    c.messages.push(Message::text(Role::Tool, "result"));
}

fn turn(calls: &[(&str, &str)]) -> Conversation {
    let mut c = Conversation::default();
    c.messages.push(Message::text(Role::User, "go"));
    for (id, arguments) in calls {
        push_batch(&mut c, id, arguments);
    }
    c
}

#[test]
fn trailing_repeats_is_zero_outside_a_tool_loop() {
    let mut c = turn(&[]);
    assert_eq!(c.trailing_tool_repeats(), 0);
    c.messages.push(Message::text(Role::User, "new request"));
    assert_eq!(c.trailing_tool_repeats(), 0);
}

#[test]
fn trailing_repeats_is_zero_without_a_user_turn() {
    let mut c = Conversation::default();
    c.messages.push(Message::text(Role::Tool, "orphan result"));
    assert_eq!(c.trailing_tool_repeats(), 0);
}

#[test]
fn trailing_repeats_counts_identical_batches_at_the_end() {
    assert_eq!(turn(&[("rt_1", "{}")]).trailing_tool_repeats(), 1);
    assert_eq!(
        turn(&[("rt_1", "{}"), ("rt_2", "{}")]).trailing_tool_repeats(),
        2
    );
    let three = turn(&[("rt_1", "{}"), ("rt_2", "{}"), ("rt_3", "{}")]);
    assert_eq!(three.trailing_tool_repeats(), 3);
}

#[test]
fn trailing_repeats_restarts_at_the_first_different_batch() {
    let mut c = turn(&[("rt_1", r#"{"path":"a"}"#), ("rt_2", r#"{"path":"a"}"#)]);
    push_batch(&mut c, "rt_3", r#"{"path":"b"}"#);
    assert_eq!(c.trailing_tool_repeats(), 1);
}

#[test]
fn trailing_repeats_ignores_ids_and_json_spacing() {
    let c = turn(&[("rt_1", r#"{"path": "a"}"#), ("rt_2", r#"{"path":"a"}"#)]);
    assert_eq!(c.trailing_tool_repeats(), 2);
}

#[test]
fn trailing_repeats_stops_at_a_text_only_assistant_reply() {
    let mut c = turn(&[("rt_1", "{}")]);
    c.messages
        .push(Message::text(Role::Assistant, "still working"));
    push_batch(&mut c, "rt_2", "{}");
    assert_eq!(c.trailing_tool_repeats(), 1);
}

#[test]
fn empty_tool_arguments_replay_as_an_empty_object() {
    assert_eq!(tool_arguments_object("  "), serde_json::json!({}));
}

#[test]
fn object_tool_arguments_replay_unchanged() {
    assert_eq!(
        tool_arguments_object(r#"{"path": "a"}"#),
        serde_json::json!({"path": "a"})
    );
}

#[test]
fn non_object_tool_arguments_replay_as_an_empty_object() {
    assert_eq!(tool_arguments_object("[1, 2]"), serde_json::json!({}));
}

#[test]
fn malformed_tool_arguments_replay_as_an_empty_object() {
    assert_eq!(tool_arguments_object("{\"path\": "), serde_json::json!({}));
}
