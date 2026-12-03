//! The native Anthropic backend: request bodies, the streamed response, and the turns it keeps.
use ai_router::backends::anthropic::*;

use crate::support as common;

use ai_router::artifacts::Artifacts;
use ai_router::backends::{BackendError, NativeOpts};
use ai_router::config::PromptCache;
use ai_router::ir::{Conversation, Image, Message, NativeTurn, Role, ToolCall, ToolDef};
use ai_router::openai::{Event, FinishReason, Params};
use common::{NativeMock, dead_url, is_quota, is_unavailable, spawn_native, sse};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::sync::Arc;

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

/// Current behaviour: adaptive thinking is requested even for a tiny output budget,
/// so a short estimator call can spend its tokens thinking and end with no text.
#[test]
fn a_tiny_output_budget_still_asks_for_adaptive_thinking() {
    let c = conv(vec![Message::text(Role::User, "how long?")]);
    let params = Params {
        max_tokens: Some(16),
        ..Params::default()
    };
    let b = request_body("claude-haiku-5-5", &c, &params, &NativeOpts::default());
    assert_eq!(b["max_tokens"], 16);
    assert_eq!(
        b["thinking"],
        json!({"type": "adaptive", "display": "summarized"})
    );
    assert!(b.get("output_config").is_none());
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

fn backend(mock: &NativeMock, opts: NativeOpts, artifacts: &Arc<Artifacts>) -> Anthropic {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("a plain client builds");
    Anthropic::new(
        client,
        &format!("{}/v1/", mock.url),
        "secret".into(),
        opts,
        Arc::clone(artifacts),
    )
}

async fn stream_turn(
    events: &[Value],
    conv: &Conversation,
    artifacts: &Arc<Artifacts>,
) -> Vec<Result<Event, BackendError>> {
    let mock = spawn_native().await;
    mock.reply(200, sse(events));
    backend(&mock, NativeOpts::default(), artifacts)
        .chat("claude-haiku-5-5", conv, &Params::default())
        .await
        .expect("a 200 answer opens a stream")
        .collect()
        .await
}

fn ok_events(items: Vec<Result<Event, BackendError>>) -> Vec<Event> {
    items
        .into_iter()
        .map(|item| item.expect("every streamed line parses"))
        .collect()
}

#[tokio::test]
async fn a_streamed_turn_with_thinking_text_and_a_tool_call() {
    let artifacts = Arc::new(Artifacts::new(16));
    let asked = conv(vec![Message::text(Role::User, "list")]);
    let events = ok_events(
        stream_turn(
            &[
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
            ],
            &asked,
            &artifacts,
        )
        .await,
    );
    let id = events
        .iter()
        .find_map(|event| match event {
            Event::ToolCall(call) => Some(call.id.clone()),
            _ => None,
        })
        .expect("the streamed tool call has an id");
    assert!(id.starts_with("rt_"), "the router issues its own id: {id}");
    let streamed_call = ToolCall {
        id: id.clone(),
        name: "ls".into(),
        arguments: "{\"path\":\".\"}".into(),
    };
    assert_eq!(
        events,
        [
            Event::Reasoning("Let me ".into()),
            Event::Reasoning("look.".into()),
            Event::Text("Listing.".into()),
            Event::ToolCall(streamed_call.clone()),
            Event::Usage {
                prompt_tokens: 550,
                completion_tokens: 42
            },
            Event::Done(FinishReason::ToolCalls),
        ]
    );
    let stats = artifacts.stats();
    assert_eq!(stats["turns_kept"], 1, "a turn that thought is kept");
    assert_eq!(
        stats["prompt_cache_tokens"]["anthropic"],
        json!({"read": 500, "written": 40}),
        "the prompt-cache usage of the turn is counted"
    );

    let mut turn = Message::text(Role::Assistant, "Listing.");
    turn.tool_calls = vec![streamed_call];
    let mut history = asked.messages.clone();
    history.push(turn);
    let next = conv(history);
    let attached = artifacts.attach(PROVIDER, &next);
    let kept = attached.messages[1]
        .artifact
        .as_ref()
        .expect("the turn gets its blocks back");
    assert_eq!(
        kept.blocks,
        [
            json!({"type": "thinking", "thinking": "Let me look.", "signature": "SIG"}),
            json!({"type": "text", "text": "Listing."}),
            json!({"type": "tool_use", "id": id, "name": "ls", "input": {"path": "."}}),
        ],
        "the router's id replaces Anthropic's, so the turn matches the client's history"
    );
}

#[tokio::test]
async fn a_turn_without_thinking_keeps_nothing_and_odd_tool_input_is_tolerated() {
    let artifacts = Arc::new(Artifacts::new(16));
    let events = ok_events(
        stream_turn(
            &[
                json!({"type": "content_block_start", "content_block": {"type": "tool_use", "id": "t", "name": "ls"}}),
                json!({"type": "content_block_stop"}),
                json!({"type": "content_block_start", "content_block": {"type": "tool_use", "id": "u", "name": "ls"}}),
                json!({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{oops"}}),
                json!({"type": "content_block_stop"}),
                json!({"type": "message_stop"}),
            ],
            &conv(vec![Message::text(Role::User, "list")]),
            &artifacts,
        )
        .await,
    );
    let args: Vec<String> = events
        .iter()
        .filter_map(|e| match e {
            Event::ToolCall(c) => Some(c.arguments.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(args, ["{}", "{oops"], "arguments are passed on as streamed");
    assert_eq!(events.last(), Some(&Event::Done(FinishReason::Stop)));
    assert_eq!(
        artifacts.stats()["turns_kept"],
        0,
        "a turn without thinking blocks is not kept"
    );
}

#[tokio::test]
async fn the_request_goes_to_the_messages_endpoint_with_the_key_and_version() {
    let mock = spawn_native().await;
    mock.reply(200, sse(&[json!({"type": "message_stop"})]));
    let artifacts = Arc::new(Artifacts::new(1));
    let items: Vec<_> = backend(&mock, opts(), &artifacts)
        .chat(
            "claude-haiku-5-5",
            &conv(vec![Message::text(Role::User, "hi")]),
            &Params::default(),
        )
        .await
        .expect("a 200 answer opens a stream")
        .collect()
        .await;
    assert_eq!(
        ok_events(items).last(),
        Some(&Event::Done(FinishReason::Stop))
    );
    let calls = mock.calls("/v1/messages");
    assert_eq!(calls.len(), 1, "one request to /v1/messages");
    assert_eq!(calls[0].headers["x-api-key"], "secret");
    assert_eq!(calls[0].headers["anthropic-version"], "2023-06-01");
    assert_eq!(calls[0].body["model"], "claude-haiku-5-5");
    assert_eq!(calls[0].body["output_config"], json!({"effort": "medium"}));
}

#[tokio::test]
async fn an_http_error_is_classified_with_its_retry_hint_body() {
    let mock = spawn_native().await;
    mock.reply(
        429,
        json!({"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}})
            .to_string(),
    );
    let Err(error) = backend(&mock, NativeOpts::default(), &Arc::new(Artifacts::new(1)))
        .chat(
            "m",
            &conv(vec![Message::text(Role::User, "hi")]),
            &Params::default(),
        )
        .await
    else {
        panic!("an HTTP 429 should fail the request");
    };
    assert!(matches!(
        &error,
        BackendError::Quota {
            retry_after: None,
            ..
        }
    ));
    assert_eq!(error.to_string(), "out of quota: slow down");
}

#[tokio::test]
async fn a_refused_connection_is_unreachable() {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("a plain client builds");
    let url = dead_url().await;
    let backend = Anthropic::new(
        client,
        &url,
        "secret".into(),
        NativeOpts::default(),
        Arc::new(Artifacts::new(1)),
    );
    let Err(error) = backend
        .chat(
            "m",
            &conv(vec![Message::text(Role::User, "hi")]),
            &Params::default(),
        )
        .await
    else {
        panic!("a refused connection should fail the request");
    };
    assert_eq!(error.kind(), "unreachable", "{error:?}");
}

#[tokio::test]
async fn a_stream_that_ends_before_message_stop_is_an_error() {
    let artifacts = Arc::new(Artifacts::new(1));
    let items = stream_turn(
        &[
            json!({"type": "content_block_start", "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "par"}}),
        ],
        &conv(vec![Message::text(Role::User, "hi")]),
        &artifacts,
    )
    .await;
    assert_eq!(
        items
            .iter()
            .map(|item| item.as_ref().map_err(ToString::to_string))
            .collect::<Vec<_>>(),
        [
            Ok(&Event::Text("par".into())),
            Err("stream error: the stream ended before message_stop".into())
        ]
    );
    assert_eq!(
        artifacts.stats()["prompt_cache_tokens"]["anthropic"],
        json!({"read": 0, "written": 0}),
        "an unfinished turn records nothing"
    );
}

#[tokio::test]
async fn a_bad_line_ends_the_stream_with_its_error() {
    let mock = spawn_native().await;
    mock.reply(200, "data: {nope\n\n");
    let items: Vec<_> = backend(&mock, NativeOpts::default(), &Arc::new(Artifacts::new(1)))
        .chat(
            "m",
            &conv(vec![Message::text(Role::User, "hi")]),
            &Params::default(),
        )
        .await
        .expect("a 200 answer opens a stream")
        .collect()
        .await;
    assert_eq!(
        items.len(),
        1,
        "the stream stops at the bad line: {items:?}"
    );
    assert_eq!(items[0].as_ref().map_err(BackendError::kind), Err("stream"));
}

#[tokio::test]
async fn lines_after_message_stop_are_not_read() {
    let mock = spawn_native().await;
    let mut body = sse(&[json!({"type": "message_stop"})]);
    body.push_str("data: {nope\n\n");
    mock.reply(200, body);
    let items: Vec<_> = backend(&mock, NativeOpts::default(), &Arc::new(Artifacts::new(1)))
        .chat(
            "m",
            &conv(vec![Message::text(Role::User, "hi")]),
            &Params::default(),
        )
        .await
        .expect("a 200 answer opens a stream")
        .collect()
        .await;
    assert_eq!(
        ok_events(items),
        [
            Event::Usage {
                prompt_tokens: 0,
                completion_tokens: 0
            },
            Event::Done(FinishReason::Stop)
        ],
        "message_stop ends the turn"
    );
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
    assert!(is_unavailable(&error("overloaded_error")));
    assert_eq!(error("api_error").to_string(), "server error (HTTP 500): m");
    assert!(is_quota(&error("rate_limit_error")));
    assert_eq!(
        error("invalid_request_error").to_string(),
        "request rejected (HTTP 400): m"
    );
}
