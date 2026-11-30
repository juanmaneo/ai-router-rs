#![allow(clippy::expect_used)]
use super::*;

use ai_router::backends::{BackendError, NativeOpts};
use ai_router::ir::{Conversation, Image, Message, NativeTurn, Role, ToolCall, ToolDef};
use ai_router::openai::{Event, Params};
use serde_json::{Value, json};
use std::sync::Arc;

#[test]
fn appends_parts_to_matching_gemini_turns() {
    let mut contents = vec![json!({"role": "user", "parts": [{"text": "first"}]})];
    append_turn_parts(&mut contents, "user", vec![json!({"text": "second"})]);
    assert_eq!(contents[0]["parts"].as_array().map(Vec::len), Some(2));

    append_turn_parts(&mut contents, "model", vec![json!({"text": "third"})]);
    assert_eq!(contents.len(), 2);
}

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

fn run(lines: &[Value]) -> (Vec<Event>, State) {
    let mut st = State::default();
    let mut out = Vec::new();
    for l in lines {
        out.extend(parse_line(&format!("data: {l}"), &mut st).expect("test setup failed"));
    }
    (out, st)
}

fn chunk(parts: &Value) -> Value {
    json!({"candidates": [{"content": {"role": "model", "parts": parts}}]})
}

#[test]
fn a_streamed_turn_with_thoughts_text_and_a_signed_call() {
    let (events, mut st) = run(&[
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
    ]);
    let ids: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCall(call) => Some(call.id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(ids.len(), 2);
    assert_eq!(
        events,
        [
            Event::Reasoning("Thinking ".into()),
            Event::Reasoning("hard.".into()),
            Event::Text("Let me ".into()),
            Event::Text("list.".into()),
            Event::ToolCall(ToolCall {
                id: ids[0].clone(),
                name: "ls".into(),
                arguments: "{\"path\":\".\"}".into()
            }),
            Event::ToolCall(ToolCall {
                id: ids[1].clone(),
                name: "pwd".into(),
                arguments: "{}".into()
            }),
        ]
    );

    let f = st.finished(Artifacts::prefix_key(&[]));
    assert_eq!(
        (f.text, f.cache_read, f.cache_written),
        ("Let me list.", 800, 0)
    );
    assert_eq!(
        f.blocks.expect("test setup failed"),
        [
            json!({"text": "Thinking hard.", "thought": true}),
            json!({"text": "Let me list."}),
            json!({"text": "", "thoughtSignature": "S1"}),
            json!({"functionCall": {"name": "ls", "args": {"path": "."}}, "thoughtSignature": "S2"}),
            json!({"functionCall": {"name": "pwd"}}),
        ]
    );
}

#[test]
fn an_unsigned_turn_keeps_nothing_and_finish_reasons_map() {
    let (_, mut st) = run(&[chunk(&json!([{"text": "hi"}]))]);
    assert!(st.finished(Artifacts::prefix_key(&[])).blocks.is_none());
    for reason in [
        "STOP",
        "MAX_TOKENS",
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "OTHER",
    ] {
        let (events, _) = run(&[json!({"candidates": [{"finishReason": reason}]})]);
        assert!(
            events.is_empty(),
            "finish metadata is emitted by chat: {reason}"
        );
    }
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
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let backend = Gemini::new(
        client,
        "http://127.0.0.1:1",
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
        message.starts_with("http://127.0.0.1:1 m: "),
        "the failure should name the endpoint and model: {message}"
    );
}
