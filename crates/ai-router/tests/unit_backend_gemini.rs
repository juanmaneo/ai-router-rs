#![allow(clippy::expect_used)]
//! The native Gemini backend: request bodies, the streamed response, and the turns it keeps.
use ai_router::backends::gemini::*;

#[path = "unit_support.rs"]
mod common;

use ai_router::artifacts::Artifacts;
use ai_router::backends::{BackendError, NativeOpts};
use ai_router::ir::{Conversation, Image, Message, NativeTurn, Role, ToolCall, ToolDef};
use ai_router::openai::{Event, FinishReason, Params};
use common::{NativeMock, dead_url, spawn_native, sse};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::sync::Arc;

fn call(id: &str, name: &str, args: &str) -> ToolCall {
    ToolCall {
        id: id.into(),
        name: name.into(),
        arguments: args.into(),
    }
}

fn conv(messages: Vec<Message>) -> Conversation {
    Conversation {
        messages,
        tools: vec![],
    }
}

#[test]
fn auto_effort_xhigh_maps_to_geminis_supported_high_level() {
    let conversation = conv(vec![Message::text(Role::User, "question")]);
    let opts = NativeOpts {
        effort: Some("xhigh".into()),
        thinking_level: Some("low".into()),
        ..NativeOpts::default()
    };

    let body = request_body(&conversation, &Params::default(), &opts);

    assert_eq!(
        body["generationConfig"]["thinkingConfig"]["thinkingLevel"], "high",
        "auto effort should override provider thinking level and clamp xhigh to high"
    );
}

#[test]
fn a_tool_exchange_renders_as_gemini_contents() {
    let mut user = Message::text(Role::User, "read a.rs");
    user.images.push(Image {
        url: "data:image/png;base64,AAAA".into(),
    });
    user.images.push(Image {
        url: "https://x.test/a.png".into(),
    });
    let mut asked = Message::text(Role::Assistant, "Reading.");
    asked.tool_calls = vec![
        call("rt_1", "read", "{\"path\":\"a.rs\"}"),
        call("rt_2", "ls", "[]"),
    ];
    let mut r1 = Message::text(Role::Tool, "{\"lines\": 1}");
    r1.tool_call_id = Some("rt_1".into());
    let mut r2 = Message::text(Role::Tool, "a.rs");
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
            name: "read".into(),
            description: Some("read a file".into()),
            parameters: Some(json!({"type": "object", "additionalProperties": false})),
        },
        ToolDef {
            name: "ls".into(),
            description: None,
            parameters: None,
        },
    ];
    let params = Params {
        max_tokens: Some(1000),
        temperature: Some(0.2),
        top_p: Some(0.9),
        stop: vec!["END".into()],
        tool_choice: Some(json!({"type": "function", "function": {"name": "ls"}})),
        ..Params::default()
    };
    let opts = NativeOpts {
        thinking_level: Some("low".into()),
        ..NativeOpts::default()
    };
    let b = request_body(&c, &params, &opts);

    assert_eq!(
        b["systemInstruction"],
        json!({"parts": [{"text": "Be brief."}]})
    );
    assert_eq!(
        b["generationConfig"],
        json!({
            "maxOutputTokens": 1000, "temperature": 0.2f32, "topP": 0.9f32, "stopSequences": ["END"],
            "thinkingConfig": {"includeThoughts": true, "thinkingLevel": "low"}
        })
    );
    assert_eq!(
        b["tools"],
        json!([{"functionDeclarations": [
            {"name": "read", "description": "read a file", "parametersJsonSchema": {"type": "object", "additionalProperties": false}},
            {"name": "ls", "parametersJsonSchema": {"type": "object"}}
        ]}])
    );
    assert_eq!(
        b["toolConfig"],
        json!({"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["ls"]}})
    );
    let contents = b["contents"].as_array().expect("test setup failed");
    assert_eq!(contents.len(), 3, "{contents:?}");
    assert_eq!(
        contents[0],
        json!({"role": "user", "parts": [
            {"text": "read a.rs"},
            {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
            {"text": "[image: https://x.test/a.png]"}
        ]})
    );
    assert_eq!(
        contents[1],
        json!({"role": "model", "parts": [
            {"text": "Reading."},
            {"functionCall": {"name": "read", "args": {"path": "a.rs"}}, "thoughtSignature": "skip_thought_signature_validator"},
            {"functionCall": {"name": "ls", "args": {}}}
        ]})
    );
    assert_eq!(
        contents[2],
        json!({"role": "user", "parts": [
            {"functionResponse": {"name": "read", "response": {"lines": 1}}},
            {"functionResponse": {"name": "ls", "response": {"result": "a.rs"}}},
            {"text": "and?"}
        ]})
    );
}

#[test]
fn tool_results_and_following_user_text_share_one_request_turn() {
    let mut asked = Message::text(Role::Assistant, "");
    asked.tool_calls = vec![call("rt_1", "lookup", "{}")];
    let mut result = Message::text(Role::Tool, "{\"ok\":true}");
    result.tool_call_id = Some("rt_1".into());
    let c = conv(vec![
        Message::text(Role::User, "look it up"),
        asked,
        result,
        Message::text(Role::User, "thanks"),
    ]);

    let body = request_body(&c, &Params::default(), &NativeOpts::default());
    assert_eq!(
        body["contents"][2]["parts"],
        json!([
            {"functionResponse": {"name": "lookup", "response": {"ok": true}}},
            {"text": "thanks"}
        ])
    );
}

#[test]
fn a_turn_with_its_own_parts_is_sent_back_unchanged() {
    let parts =
        vec![json!({"functionCall": {"name": "ls", "args": {}}, "thoughtSignature": "REAL"})];
    let mut mine = Message::text(Role::Assistant, "");
    mine.tool_calls = vec![call("rt_1", "ls", "{}")];
    mine.artifact = Some(Arc::new(NativeTurn {
        provider: PROVIDER,
        blocks: parts.clone(),
    }));
    let mut theirs = Message::text(Role::Assistant, "from claude");
    theirs.artifact = Some(Arc::new(NativeTurn {
        provider: "anthropic",
        blocks: vec![json!({"type": "thinking"})],
    }));
    let mut result = Message::text(Role::Tool, "a.rs");
    result.tool_call_id = Some("rt_1".into());
    let c = conv(vec![
        Message::text(Role::User, "list"),
        mine,
        result,
        Message::text(Role::User, " "),
        theirs,
        Message::text(Role::User, "ok"),
    ]);
    let b = request_body(&c, &Params::default(), &NativeOpts::default());
    let contents = b["contents"].as_array().expect("test setup failed");
    assert_eq!(contents[1]["parts"], json!(parts));
    assert_eq!(
        contents[2]["parts"][1],
        json!({"text": "(empty)"}),
        "Gemini refuses empty text parts"
    );
    assert_eq!(contents[3]["parts"], json!([{"text": "from claude"}]));
    assert_eq!(
        b["generationConfig"],
        json!({"thinkingConfig": {"includeThoughts": true}})
    );
    assert!(b.get("systemInstruction").is_none() && b.get("tools").is_none());
}

#[test]
fn tool_choice_maps_to_gemini_terms_and_the_tier_sets_the_default_limit() {
    let mut c = conv(vec![Message::text(Role::User, "hi")]);
    c.tools = vec![ToolDef {
        name: "ls".into(),
        description: None,
        parameters: None,
    }];
    let body_for = |choice| {
        request_body(
            &c,
            &Params {
                tool_choice: Some(choice),
                ..Params::default()
            },
            &NativeOpts::default(),
        )
    };
    assert_eq!(
        body_for(json!("none"))["toolConfig"],
        json!({"functionCallingConfig": {"mode": "NONE"}})
    );
    assert_eq!(
        body_for(json!("required"))["toolConfig"],
        json!({"functionCallingConfig": {"mode": "ANY"}})
    );
    assert_eq!(
        body_for(json!({"type": "function", "function": {"name": "ls"}}))["toolConfig"],
        json!({"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["ls"]}})
    );
    assert!(body_for(json!("auto")).get("toolConfig").is_none());
    assert!(
        body_for(json!({"type": "function"}))
            .get("toolConfig")
            .is_none()
    );

    let tier = NativeOpts {
        max_tokens: Some(512),
        ..NativeOpts::default()
    };
    let b = request_body(&c, &Params::default(), &tier);
    assert_eq!(b["generationConfig"]["maxOutputTokens"], 512);
}

const MODEL: &str = "gemini-3-flash";

fn backend(mock: &NativeMock, artifacts: &Arc<Artifacts>) -> Gemini {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("a plain client builds");
    Gemini::new(
        client,
        &format!("{}/v1beta/", mock.url),
        "secret".into(),
        NativeOpts::default(),
        Arc::clone(artifacts),
    )
}

/// Streams one scripted response body to `conv` and collects every item of the stream.
async fn stream_body(
    body: String,
    conv: &Conversation,
    artifacts: &Arc<Artifacts>,
) -> Vec<Result<Event, BackendError>> {
    let mock = spawn_native().await;
    mock.reply(200, body);
    backend(&mock, artifacts)
        .chat(MODEL, conv, &Params::default())
        .await
        .expect("a 200 answer opens a stream")
        .collect()
        .await
}

async fn stream_turn(
    chunks: &[Value],
    conv: &Conversation,
    artifacts: &Arc<Artifacts>,
) -> Vec<Result<Event, BackendError>> {
    stream_body(sse(chunks), conv, artifacts).await
}

fn ok_events(items: Vec<Result<Event, BackendError>>) -> Vec<Event> {
    items
        .into_iter()
        .map(|item| item.expect("every streamed line parses"))
        .collect()
}

fn chunk(parts: &Value) -> Value {
    json!({"candidates": [{"content": {"role": "model", "parts": parts}}]})
}

#[tokio::test]
async fn a_streamed_turn_with_thoughts_text_and_a_signed_call() {
    let artifacts = Arc::new(Artifacts::new(16));
    let asked = conv(vec![Message::text(Role::User, "list")]);
    let events = ok_events(
        stream_turn(
            &[
                chunk(&json!([{"text": "Thinking ", "thought": true}])),
                chunk(&json!([{"text": "hard.", "thought": true}])),
                chunk(&json!([{"text": "Let me "}, {"text": "list."}])),
                chunk(&json!([{"text": "", "thoughtSignature": "S1"}])),
                chunk(&json!([
                    {"functionCall": {"name": "ls", "args": {"path": "."}}, "thoughtSignature": "S2"},
                    {"functionCall": {"name": "pwd"}}
                ])),
                json!({"candidates": [{"finishReason": "STOP"}], "usageMetadata": {
                    "promptTokenCount": 900, "candidatesTokenCount": 20, "thoughtsTokenCount": 30,
                    "cachedContentTokenCount": 800
                }}),
            ],
            &asked,
            &artifacts,
        )
        .await,
    );
    let ids: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCall(call) => Some(call.id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(ids.len(), 2);
    let calls = [
        call(&ids[0], "ls", "{\"path\":\".\"}"),
        call(&ids[1], "pwd", "{}"),
    ];
    assert_eq!(
        events,
        [
            Event::Reasoning("Thinking ".into()),
            Event::Reasoning("hard.".into()),
            Event::Text("Let me ".into()),
            Event::Text("list.".into()),
            Event::ToolCall(calls[0].clone()),
            Event::ToolCall(calls[1].clone()),
            Event::Usage {
                prompt_tokens: 900,
                completion_tokens: 50
            },
            Event::Done(FinishReason::ToolCalls),
        ]
    );
    let stats = artifacts.stats();
    assert_eq!(stats["turns_kept"], 1, "a signed turn is kept");
    assert_eq!(
        stats["prompt_cache_tokens"]["gemini"],
        json!({"read": 800, "written": 0}),
        "the implicit-cache reads of the turn are counted"
    );

    let mut turn = Message::text(Role::Assistant, "Let me list.");
    turn.tool_calls = calls.to_vec();
    let mut history = asked.messages.clone();
    history.push(turn);
    let next = conv(history);
    let attached = artifacts.attach(PROVIDER, &next);
    let kept = attached.messages[1]
        .artifact
        .as_ref()
        .expect("the turn gets its parts back");
    assert_eq!(
        kept.blocks,
        [
            json!({"text": "Thinking hard.", "thought": true}),
            json!({"text": "Let me list."}),
            json!({"text": "", "thoughtSignature": "S1"}),
            json!({"functionCall": {"name": "ls", "args": {"path": "."}}, "thoughtSignature": "S2"}),
            json!({"functionCall": {"name": "pwd"}}),
        ]
    );
}

#[tokio::test]
async fn an_unsigned_turn_keeps_nothing() {
    let artifacts = Arc::new(Artifacts::new(16));
    let events = ok_events(
        stream_turn(
            &[
                chunk(&json!([{"text": "hi"}])),
                json!({"candidates": [{"finishReason": "STOP"}]}),
            ],
            &conv(vec![Message::text(Role::User, "hello")]),
            &artifacts,
        )
        .await,
    );
    assert_eq!(
        events,
        [
            Event::Text("hi".into()),
            Event::Usage {
                prompt_tokens: 0,
                completion_tokens: 0
            },
            Event::Done(FinishReason::Stop),
        ]
    );
    assert_eq!(
        artifacts.stats()["turns_kept"],
        0,
        "without a signature the plain rendering is the same, so nothing is kept"
    );
}

#[tokio::test]
async fn finish_reasons_map_to_the_router_vocabulary() {
    for (reason, expected) in [
        ("STOP", FinishReason::Stop),
        ("MAX_TOKENS", FinishReason::Length),
        ("SAFETY", FinishReason::ContentFilter),
        ("RECITATION", FinishReason::ContentFilter),
        ("BLOCKLIST", FinishReason::ContentFilter),
        ("PROHIBITED_CONTENT", FinishReason::ContentFilter),
        ("SPII", FinishReason::ContentFilter),
        ("OTHER", FinishReason::Stop),
    ] {
        let events = ok_events(
            stream_turn(
                &[json!({"candidates": [{"finishReason": reason}]})],
                &conv(vec![Message::text(Role::User, "hi")]),
                &Arc::new(Artifacts::new(1)),
            )
            .await,
        );
        assert_eq!(
            events,
            [
                Event::Usage {
                    prompt_tokens: 0,
                    completion_tokens: 0
                },
                Event::Done(expected)
            ],
            "finish metadata is emitted by chat at the end: {reason}"
        );
    }
}

#[tokio::test]
async fn the_request_goes_to_the_streaming_endpoint_with_the_key() {
    let mock = spawn_native().await;
    mock.reply(
        200,
        sse(&[json!({"candidates": [{"finishReason": "STOP"}]})]),
    );
    let items: Vec<_> = backend(&mock, &Arc::new(Artifacts::new(1)))
        .chat(
            MODEL,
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
    let calls = mock.calls("/v1beta/models/");
    assert_eq!(calls.len(), 1, "one request to the model");
    assert_eq!(
        calls[0].uri,
        format!("/v1beta/models/{MODEL}:streamGenerateContent?alt=sse")
    );
    assert_eq!(calls[0].headers["x-goog-api-key"], "secret");
    assert_eq!(
        calls[0].body["contents"],
        json!([{"role": "user", "parts": [{"text": "hi"}]}])
    );
}

#[tokio::test]
async fn an_http_error_is_classified() {
    let mock = spawn_native().await;
    mock.reply(
        429,
        json!({"error": {"code": 429, "message": "Resource has been exhausted", "status": "RESOURCE_EXHAUSTED"}})
            .to_string(),
    );
    let Err(error) = backend(&mock, &Arc::new(Artifacts::new(1)))
        .chat(
            MODEL,
            &conv(vec![Message::text(Role::User, "hi")]),
            &Params::default(),
        )
        .await
    else {
        panic!("an HTTP 429 should fail the request");
    };
    assert!(error.is_quota(), "{error:?}");
}

#[tokio::test]
async fn a_stream_without_a_finish_reason_is_an_error() {
    let artifacts = Arc::new(Artifacts::new(1));
    let items = stream_turn(
        &[chunk(&json!([{"text": "par"}]))],
        &conv(vec![Message::text(Role::User, "hi")]),
        &artifacts,
    )
    .await;
    assert_eq!(
        items,
        [
            Ok(Event::Text("par".into())),
            Err(BackendError::Stream(
                "the stream ended without a finish reason".into()
            ))
        ]
    );
}

#[tokio::test]
async fn a_bad_line_ends_the_stream_with_its_error() {
    let items = stream_body(
        "data: {nope\n\n".into(),
        &conv(vec![Message::text(Role::User, "hi")]),
        &Arc::new(Artifacts::new(1)),
    )
    .await;
    assert_eq!(
        items.len(),
        1,
        "the stream stops at the bad line: {items:?}"
    );
    assert_eq!(items[0].as_ref().map_err(BackendError::kind), Err("stream"));
}

#[test]
fn other_lines_bad_data_and_errors_in_the_stream() {
    let mut st = State::default();
    assert_eq!(
        parse_line(": keep-alive", &mut st).expect("test setup failed"),
        []
    );
    assert_eq!(
        parse_line("data: [x", &mut st)
            .expect_err("test setup failed")
            .kind(),
        "stream"
    );
    let error = |e: Value| {
        parse_line(
            &format!("data: {}", json!({"error": e})),
            &mut State::default(),
        )
        .expect_err("test setup failed")
    };
    assert!(error(json!({"code": 429, "message": "Resource has been exhausted", "status": "RESOURCE_EXHAUSTED"})).is_quota());
    assert_eq!(
        error(json!({"code": 503, "message": "overloaded"})),
        BackendError::Server {
            status: 503,
            message: "overloaded".into()
        }
    );
    // no usable code: a server error
    assert_eq!(error(json!({"code": 7, "message": "m"})).kind(), "server");
    assert_eq!(
        error(json!({"code": 70000, "message": "m"})).kind(),
        "server"
    );
    assert_eq!(error(json!({"message": "m"})).kind(), "server");
}

#[tokio::test]
async fn a_refused_gemini_connection_is_reported_as_unreachable() {
    let url = dead_url().await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let backend = Gemini::new(
        client,
        &url,
        "secret".into(),
        NativeOpts::default(),
        Arc::new(Artifacts::new(1)),
    );
    let c = conv(vec![Message::text(Role::User, "hi")]);
    let Err(error) = backend.chat("m", &c, &Params::default()).await else {
        panic!("a refused connection should fail the request");
    };
    assert_eq!(error.kind(), "unreachable");
    let BackendError::Unreachable(message) = &error else {
        panic!("a refused connection should be unreachable: {error:?}");
    };
    assert!(
        message.starts_with(&format!("{url} m: ")),
        "the failure should name the endpoint and model: {message}"
    );
}
