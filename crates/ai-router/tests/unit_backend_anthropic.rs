#![allow(clippy::expect_used)]
use super::*;

use ai_router::backends::{BackendError, NativeOpts};
use ai_router::config::PromptCache;
use ai_router::ir::{Conversation, Image, Message, NativeTurn, Role, ToolCall, ToolDef};
use ai_router::openai::{Event, FinishReason, Params};
use serde_json::{Value, json};
use std::sync::Arc;

#[test]
fn appends_content_blocks_to_matching_anthropic_turns() {
    let mut messages =
        vec![json!({"role": "user", "content": [{"type": "text", "text": "first"}]})];
    append_content_blocks(
        &mut messages,
        "user",
        vec![json!({"type": "text", "text": "second"})],
    );
    assert_eq!(messages[0]["content"].as_array().map(Vec::len), Some(2));

    append_content_blocks(
        &mut messages,
        "assistant",
        vec![json!({"type": "text", "text": "third"})],
    );
    assert_eq!(messages.len(), 2);
}

fn call(id: &str, args: &str) -> ToolCall {
    ToolCall {
        id: id.into(),
        name: "ls".into(),
        arguments: args.into(),
    }
}

fn conv(messages: Vec<Message>) -> Conversation {
    Conversation {
        messages,
        tools: vec![],
    }
}

fn opts() -> NativeOpts {
    NativeOpts {
        effort: Some("medium".into()),
        ..NativeOpts::default()
    }
}

#[test]
fn a_tool_exchange_renders_as_anthropic_blocks() {
    let mut user = Message::text(Role::User, "read a.rs");
    user.images.push(Image {
        url: "data:image/png;base64,AAAA".into(),
    });
    user.images.push(Image {
        url: "https://x.test/a.png".into(),
    });
    let mut asked = Message::text(Role::Assistant, "Reading.");
    asked.tool_calls = vec![
        call("rt_1", "{\"path\":\"a.rs\"}"),
        call("rt_2", "not json"),
    ];
    let mut r1 = Message::text(Role::Tool, "fn main() {}");
    r1.tool_call_id = Some("rt_1".into());
    let mut r2 = Message::text(Role::Tool, "[1]");
    r2.tool_call_id = Some("rt_2".into());
    let mut c = conv(vec![
        Message::text(Role::System, "Be brief."),
        user,
        asked,
        r1,
        r2,
        Message::text(Role::User, "and?"),
    ]);
    c.tools = vec![
        ToolDef {
            name: "ls".into(),
            description: Some("list".into()),
            parameters: Some(json!({"type": "object", "properties": {}})),
        },
        ToolDef {
            name: "pwd".into(),
            description: None,
            parameters: None,
        },
    ];
    let params = Params {
        temperature: Some(0.3),
        top_p: Some(0.9),
        stop: vec!["END".into()],
        tool_choice: Some(json!("required")),
        ..Params::default()
    };
    let b = request_body("claude-haiku-5-5", &c, &params, &opts());

    assert_eq!(b["model"], "claude-haiku-5-5");
    assert_eq!(b["max_tokens"], 16_384);
    assert_eq!(b["stream"], true);
    assert_eq!(b["system"], json!([{"type": "text", "text": "Be brief."}]));
    assert_eq!(
        b["thinking"],
        json!({"type": "adaptive", "display": "summarized"})
    );
    assert_eq!(b["output_config"], json!({"effort": "medium"}));
    assert_eq!(b["cache_control"], json!({"type": "ephemeral"}));
    assert_eq!(b["stop_sequences"], json!(["END"]));
    assert!(b.get("temperature").is_none() && b.get("top_p").is_none());
    assert_eq!(b["tool_choice"], json!({"type": "any"}));
    assert_eq!(
        b["tools"],
        json!([
            {"name": "ls", "description": "list", "input_schema": {"type": "object", "properties": {}}},
            {"name": "pwd", "input_schema": {"type": "object"}}
        ])
    );
    let m = b["messages"].as_array().expect("test setup failed");
    assert_eq!(m.len(), 3, "{m:?}");
    assert_eq!(
        m[0]["content"],
        json!([
            {"type": "text", "text": "read a.rs"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
            {"type": "image", "source": {"type": "url", "url": "https://x.test/a.png"}}
        ])
    );
    assert_eq!(
        m[1],
        json!({"role": "assistant", "content": [
            {"type": "text", "text": "Reading."},
            {"type": "tool_use", "id": "rt_1", "name": "ls", "input": {"path": "a.rs"}},
            {"type": "tool_use", "id": "rt_2", "name": "ls", "input": {}}
        ]})
    );
    assert_eq!(
        m[2],
        json!({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "rt_1", "content": "fn main() {}"},
            {"type": "tool_result", "tool_use_id": "rt_2", "content": "[1]"},
            {"type": "text", "text": "and?"}
        ]})
    );
}

#[test]
fn tool_results_and_following_user_text_share_one_request_turn() {
    let mut asked = Message::text(Role::Assistant, "");
    asked.tool_calls = vec![call("rt_1", "{}")];
    let mut result = Message::text(Role::Tool, "done");
    result.tool_call_id = Some("rt_1".into());
    let c = conv(vec![
        Message::text(Role::User, "run it"),
        asked,
        result,
        Message::text(Role::User, "what next?"),
    ]);

    let body = request_body("m", &c, &Params::default(), &NativeOpts::default());
    assert_eq!(
        body["messages"][2]["content"],
        json!([
            {"type": "tool_result", "tool_use_id": "rt_1", "content": "done"},
            {"type": "text", "text": "what next?"}
        ])
    );
}

#[test]
fn a_turn_with_its_own_blocks_is_sent_back_unchanged() {
    let blocks = vec![
        json!({"type": "thinking", "thinking": "hmm", "signature": "sig"}),
        json!({"type": "tool_use", "id": "rt_1", "name": "ls", "input": {}}),
    ];
    let mut mine = Message::text(Role::Assistant, "");
    mine.tool_calls = vec![call("rt_1", "{}")];
    mine.artifact = Some(Arc::new(NativeTurn {
        provider: PROVIDER,
        blocks: blocks.clone(),
    }));
    let mut theirs = Message::text(Role::Assistant, "from gemini");
    theirs.artifact = Some(Arc::new(NativeTurn {
        provider: "gemini",
        blocks: vec![json!({"text": "x", "thoughtSignature": "g"})],
    }));
    let mut result = Message::text(Role::Tool, "a.rs");
    result.tool_call_id = Some("rt_1".into());
    let c = conv(vec![
        Message::text(Role::User, "list"),
        mine,
        result,
        Message::text(Role::User, "ok"),
        theirs,
        Message::text(Role::User, "  "),
    ]);
    let b = request_body("m", &c, &Params::default(), &NativeOpts::default());
    let m = b["messages"].as_array().expect("test setup failed");
    assert_eq!(m[1]["content"], json!(blocks));
    assert_eq!(
        m[3]["content"],
        json!([{"type": "text", "text": "from gemini"}]),
        "another provider's blocks never go to Anthropic"
    );
    assert_eq!(
        m[4]["content"],
        json!([{"type": "text", "text": "(empty)"}]),
        "whitespace-only user content is refused by the API"
    );
}

#[test]
fn limits_caching_and_effort_follow_the_request_then_the_tier() {
    let c = conv(vec![Message::text(Role::User, "hi")]);
    let with = |params: &Params, opts: &NativeOpts| request_body("m", &c, params, opts);
    let none = NativeOpts {
        prompt_cache: PromptCache::Off,
        max_tokens: Some(2000),
        ..NativeOpts::default()
    };
    let b = with(&Params::default(), &none);
    assert_eq!(b["max_tokens"], 2000);
    assert!(b.get("cache_control").is_none() && b.get("output_config").is_none());
    assert!(b.get("system").is_none() && b.get("tools").is_none());
    let hour = NativeOpts {
        prompt_cache: PromptCache::OneHour,
        ..NativeOpts::default()
    };
    let asked = Params {
        max_tokens: Some(64),
        ..Params::default()
    };
    let asked_body = with(&asked, &hour);
    assert_eq!(asked_body["max_tokens"], 64);
    assert_eq!(
        asked_body["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
    assert!(asked_body.get("stop_sequences").is_none());
}

#[test]
fn tool_choice_maps_to_anthropic_terms() {
    let mut c = conv(vec![Message::text(Role::User, "hi")]);
    c.tools = vec![ToolDef {
        name: "ls".into(),
        description: None,
        parameters: None,
    }];
    let body_for = |choice| {
        request_body(
            "m",
            &c,
            &Params {
                tool_choice: Some(choice),
                ..Params::default()
            },
            &NativeOpts::default(),
        )
    };
    assert_eq!(
        body_for(json!("none"))["tool_choice"],
        json!({"type": "none"})
    );
    assert_eq!(
        body_for(json!("required"))["tool_choice"],
        json!({"type": "any"})
    );
    assert_eq!(
        body_for(json!({"type": "function", "function": {"name": "ls"}}))["tool_choice"],
        json!({"type": "tool", "name": "ls"})
    );
    assert!(body_for(json!("auto")).get("tool_choice").is_none());
    assert!(
        body_for(json!({"type": "function"}))
            .get("tool_choice")
            .is_none()
    );
}

fn run(lines: &[Value]) -> (Vec<Event>, State) {
    let mut st = State::default();
    let mut out = Vec::new();
    for l in lines {
        out.extend(parse_line(&format!("data: {l}"), &mut st).expect("test setup failed"));
    }
    (out, st)
}

#[test]
fn a_streamed_turn_with_thinking_text_and_a_tool_call() {
    let (events, mut st) = run(&[
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 10, "cache_read_input_tokens": 500, "cache_creation_input_tokens": 40, "output_tokens": 1}}}),
        json!({"type": "ping"}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Let me "}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "look."}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Listing."}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "citations_delta"}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_X", "name": "ls", "input": {}}}),
        json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"path\":"}}),
        json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "\".\"}"}}),
        json!({"type": "content_block_stop", "index": 2}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 42}}),
        json!({"type": "message_stop"}),
    ]);
    let id = events
        .iter()
        .find_map(|event| match event {
            Event::ToolCall(call) => Some(call.id.clone()),
            _ => None,
        })
        .expect("the streamed tool call has an id");
    assert!(id.starts_with("rt_"));
    assert_eq!(
        events,
        [
            Event::Reasoning("Let me ".into()),
            Event::Reasoning("look.".into()),
            Event::Text("Listing.".into()),
            Event::ToolCall(ToolCall {
                id: id.clone(),
                name: "ls".into(),
                arguments: "{\"path\":\".\"}".into()
            }),
            Event::Usage {
                prompt_tokens: 550,
                completion_tokens: 42
            },
            Event::Done(FinishReason::ToolCalls),
        ]
    );
    assert_eq!(events.last(), Some(&Event::Done(FinishReason::ToolCalls)));
    let f = st.finished(Artifacts::prefix_key(&[]));
    assert_eq!(
        (f.text, f.cache_read, f.cache_written),
        ("Listing.", 500, 40)
    );
    assert_eq!(
        f.blocks.expect("test setup failed"),
        [
            json!({"type": "thinking", "thinking": "Let me look.", "signature": "SIG"}),
            json!({"type": "text", "text": "Listing."}),
            json!({"type": "tool_use", "id": id, "name": "ls", "input": {"path": "."}}),
        ],
        "the router's id replaces Anthropic's, so the turn matches the client's history"
    );
}

#[test]
fn a_turn_without_thinking_keeps_nothing_and_odd_tool_input_is_tolerated() {
    let (events, mut st) = run(&[
        json!({"type": "content_block_start", "content_block": {"type": "tool_use", "id": "t", "name": "ls"}}),
        json!({"type": "content_block_stop"}),
        json!({"type": "content_block_start", "content_block": {"type": "tool_use", "id": "u", "name": "ls"}}),
        json!({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{oops"}}),
        json!({"type": "content_block_stop"}),
        json!({"type": "message_stop"}),
    ]);
    let args: Vec<String> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolCall(c) => Some(c.arguments.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(args, ["{}", "{oops"]);
    assert!(args.iter().any(|arg| arg == "{}"));
    assert_eq!(events.last(), Some(&Event::Done(FinishReason::Stop)));
    assert!(st.finished(Artifacts::prefix_key(&[])).blocks.is_none());
}

#[test]
fn a_call_without_text_or_kept_blocks_is_only_its_tool_use_and_usage_alone_keeps_the_stop() {
    let mut asked = Message::text(Role::Assistant, "");
    asked.tool_calls = vec![call("rt_1", "{}")];
    let mut result = Message::text(Role::Tool, "a.rs");
    result.tool_call_id = Some("rt_1".into());
    let c = conv(vec![Message::text(Role::User, "list"), asked, result]);
    let b = request_body("m", &c, &Params::default(), &NativeOpts::default());
    assert_eq!(
        b["messages"][1]["content"],
        json!([{"type": "tool_use", "id": "rt_1", "name": "ls", "input": {}}])
    );

    let (events, _) = run(&[
        json!({"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}),
        json!({"type": "message_delta", "delta": {}, "usage": {"output_tokens": 3}}),
        json!({"type": "message_stop"}),
    ]);
    assert_eq!(
        events,
        [
            Event::Usage {
                prompt_tokens: 0,
                completion_tokens: 3
            },
            Event::Done(FinishReason::Length)
        ]
    );
}

#[test]
fn stop_reasons_map_to_the_router_vocabulary() {
    for (reason, finish) in [
        ("end_turn", FinishReason::Stop),
        ("stop_sequence", FinishReason::Stop),
        ("max_tokens", FinishReason::Length),
        ("model_context_window_exceeded", FinishReason::Length),
        ("refusal", FinishReason::ContentFilter),
    ] {
        let (events, _) = run(&[
            json!({"type": "message_delta", "delta": {"stop_reason": reason}}),
            json!({"type": "message_stop"}),
        ]);
        assert_eq!(events.last(), Some(&Event::Done(finish)), "{reason}");
    }
}

#[test]
fn other_lines_bad_data_and_stream_errors() {
    let mut st = State::default();
    assert_eq!(
        parse_line("event: ping", &mut st).expect("test setup failed"),
        []
    );
    assert_eq!(
        parse_line("data: {nope", &mut st)
            .expect_err("test setup failed")
            .kind(),
        "stream"
    );
    let delta =
        json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "x"}});
    assert_eq!(
        parse_line(&format!("data: {delta}"), &mut st)
            .expect_err("test setup failed")
            .to_string(),
        "stream error: a delta before any block"
    );
    let error = |kind: &str| {
        let e = json!({"type": "error", "error": {"type": kind, "message": "m"}});
        parse_line(&format!("data: {e}"), &mut State::default()).expect_err("test setup failed")
    };
    assert!(error("overloaded_error").is_unavailable());
    assert_eq!(
        error("api_error"),
        BackendError::Server {
            status: 500,
            message: "m".into()
        }
    );
    assert!(error("rate_limit_error").is_quota());
    assert_eq!(
        error("invalid_request_error"),
        BackendError::Rejected {
            status: 400,
            message: "m".into()
        }
    );
}
