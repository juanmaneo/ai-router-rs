//! The Ollama backend: request bodies, the streamed response and the model catalogue.
use ai_router::backends::ollama::*;

use ai_router::backends::BackendError;
use ai_router::config::Config;

use crate::support as common;
use ai_router::ir::{Conversation, Role, ToolCall};
use ai_router::openai::{Event, FinishReason, Params};
use futures_util::StreamExt;
use serde_json::json;
use std::time::Duration;

use ai_router::ir::{Image, Message, ToolDef};

#[test]
fn model_name_and_keep_alive_normalization() {
    assert_eq!(normalize_model("lfm3"), "lfm3:latest");
    assert_eq!(normalize_model("qwen3.6:35b-a3b"), "qwen3.6:35b-a3b");
    assert_eq!(
        normalize_model("JetBrains/Mellum-4b-sft-all"),
        "JetBrains/Mellum-4b-sft-all:latest"
    );
    assert_eq!(keep_alive_value("-1"), json!(-1));
    assert_eq!(keep_alive_value("30m"), json!("30m"));
}

fn conv() -> Conversation {
    let mut c = Conversation::default();
    c.messages.push(Message::text(Role::System, "sys"));
    let mut u = Message::text(Role::User, "look");
    u.images.push(Image {
        url: "data:image/png;base64,QUJD".into(),
    });
    u.images.push(Image {
        url: "https://example.com/x.png".into(),
    });
    c.messages.push(u);
    let mut a = Message::text(Role::Assistant, "");
    a.tool_calls.push(ToolCall {
        id: "rt_1".into(),
        name: "read_file".into(),
        arguments: r#"{"path":"a"}"#.into(),
    });
    c.messages.push(a);
    let mut t = Message::text(Role::Tool, "body");
    t.tool_call_id = Some("rt_1".into());
    c.messages.push(t);
    c.tools.push(ToolDef {
        name: "read_file".into(),
        description: None,
        parameters: None,
    });
    c
}

#[test]
fn think_is_sent_only_when_set() {
    let params = Params::default();
    let on = ChatOptions {
        model: "m",
        num_ctx: None,
        keep_alive: None,
        think: Some(json!(true)),
        params: &params,
        with_tools: false,
    };
    assert_eq!(chat_body(&conv(), &on)["think"], true);
    let off = ChatOptions {
        think: Some(json!(false)),
        ..on.clone()
    };
    assert_eq!(chat_body(&conv(), &off)["think"], false);
    let named = ChatOptions {
        think: Some(json!("high")),
        ..off.clone()
    };
    assert_eq!(chat_body(&conv(), &named)["think"], "high");
    let unset = ChatOptions { think: None, ..on };
    assert!(chat_body(&conv(), &unset).get("think").is_none());

    let defaults = chat_body(
        &Conversation::default(),
        &ChatOptions {
            model: "m",
            num_ctx: None,
            keep_alive: None,
            think: None,
            params: &Params::default(),
            with_tools: false,
        },
    );
    assert_eq!(defaults["keep_alive"], -1);
    assert_eq!(defaults["options"]["temperature"], 1.0);
}

#[test]
fn think_selection_matches_model_support_and_requested_effort() {
    let details = ModelDetails {
        capabilities: vec!["thinking".into()],
        context_length: Some(262_144),
        thinking: Some(ThinkingDetails {
            values: vec![json!(true), json!(false)],
            default: Some(json!(true)),
        }),
    };
    assert_eq!(think_value(&details, None, None), json!(false));
    assert_eq!(think_value(&details, Some(true), None), json!(true));
    assert_eq!(think_value(&details, Some(false), None), json!(false));
    assert_eq!(
        think_value(&details, Some(false), Some("high")),
        json!(false)
    );
    assert_eq!(think_value(&details, None, Some("none")), json!(true));
    assert_eq!(think_value(&details, None, Some("high")), json!(true));

    let non_thinking = ModelDetails {
        capabilities: vec!["completion".into()],
        ..details.clone()
    };
    assert_eq!(think_value(&non_thinking, None, None), json!(false));

    let only_none = ModelDetails {
        thinking: Some(ThinkingDetails {
            values: vec![json!("none")],
            default: Some(json!("none")),
        }),
        ..details.clone()
    };
    assert_eq!(think_value(&only_none, None, None), json!(false));

    let none_and_high = ModelDetails {
        thinking: Some(ThinkingDetails {
            values: vec![json!("none"), json!("high")],
            default: Some(json!("high")),
        }),
        ..details.clone()
    };
    assert_eq!(
        think_value(&none_and_high, None, Some("none")),
        json!("none")
    );

    let effort_details = ModelDetails {
        thinking: Some(ThinkingDetails {
            values: vec![json!("low"), json!("high")],
            default: Some(json!("low")),
        }),
        ..details
    };
    assert_eq!(
        think_value(&effort_details, None, Some("high")),
        json!("high")
    );
    assert_eq!(
        think_value(&effort_details, None, Some("medium")),
        json!("low")
    );
}

#[test]
fn chat_body_shape() {
    let params = Params {
        max_tokens: Some(100),
        temperature: Some(0.2),
        stop: vec!["x".into()],
        ..Default::default()
    };
    let opts = ChatOptions {
        model: "m",
        num_ctx: Some(32768),
        keep_alive: Some("30m"),
        think: None,
        params: &params,
        with_tools: true,
    };
    let b = chat_body(&conv(), &opts);
    assert_eq!(b["stream"], true);
    assert_eq!(b["options"]["num_ctx"], 32768);
    assert_eq!(b["options"]["num_predict"], 100);
    assert_eq!(b["keep_alive"], "30m");
    assert_eq!(b["messages"][1]["images"], json!(["QUJD"]));
    assert_eq!(
        b["messages"][2]["tool_calls"][0]["function"]["arguments"],
        json!({"path": "a"})
    );
    assert_eq!(b["messages"][3]["tool_name"], "read_file");
    assert_eq!(b["tools"][0]["function"]["name"], "read_file");
    assert!(!b.to_string().contains("thinking"));

    let no_tools = chat_body(
        &conv(),
        &ChatOptions {
            with_tools: false,
            ..opts
        },
    );
    assert!(no_tools.get("tools").is_none());
}

/// Streams `lines` as one NDJSON answer through [`Ollama::chat`] and collects the events.
async fn parse_all(lines: &[&str]) -> Vec<Event> {
    chat_items(&lines.join("\n"))
        .await
        .into_iter()
        .map(|item| item.expect("every streamed line parses"))
        .collect()
}

async fn chat_items(body: &str) -> Vec<Result<Event, BackendError>> {
    let params = Params::default();
    let opts = ChatOptions {
        model: "m",
        num_ctx: None,
        keep_alive: None,
        think: None,
        params: &params,
        with_tools: false,
    };
    host(&response("200 OK", body))
        .chat(&Conversation::default(), &opts)
        .await
        .expect("a 200 answer opens a stream")
        .collect()
        .await
}

#[tokio::test]
async fn parses_thinking_text_and_done() {
    let evs = parse_all(&[
        r#"{"message":{"role":"assistant","content":"","thinking":"hmm"},"done":false}"#,
        r#"{"message":{"role":"assistant","content":"Hi"},"done":false}"#,
        r#"{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":5,"eval_count":2}"#,
    ])
    .await;
    assert_eq!(
        evs,
        vec![
            Event::Reasoning("hmm".into()),
            Event::Text("Hi".into()),
            Event::Usage {
                prompt_tokens: 5,
                completion_tokens: 2
            },
            Event::Done(FinishReason::Stop),
        ]
    );
}

#[tokio::test]
async fn parses_tool_calls_with_router_ids() {
    let evs = parse_all(&[
        r#"{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"read_file","arguments":{"path":"a"}}}]},"done":false}"#,
        r#"{"done":true,"done_reason":"stop"}"#,
    ])
    .await;
    let calls: Vec<&ToolCall> = evs
        .iter()
        .filter_map(|e| match e {
            Event::ToolCall(c) => Some(c),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].id.starts_with("rt_"));
    assert_eq!(calls[0].arguments, r#"{"path":"a"}"#);
    assert_eq!(evs.last(), Some(&Event::Done(FinishReason::ToolCalls)));
}

#[tokio::test]
async fn inline_think_tags_are_split_and_truncation_is_reported() {
    let evs = parse_all(&[
        r#"{"message":{"content":"<think>a"},"done":false}"#,
        r#"{"message":{"content":"b</think>c"},"done":false}"#,
    ])
    .await;
    assert_eq!(
        evs,
        vec![
            Event::Reasoning("a".into()),
            Event::Reasoning("b".into()),
            Event::Text("c".into()),
            Event::Done(FinishReason::Length)
        ]
    );
}

#[test]
fn error_line_is_an_error() {
    let mut st = StreamState::default();
    let e = parse_line(r#"{"error":"model requires more system memory"}"#, &mut st)
        .expect_err("test setup failed");
    assert!(e.to_string().contains("system memory"));
}

/// Serves one request with `raw` as the whole HTTP response, then hangs up.
fn one_shot(raw: &str) -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let base = format!(
        "http://{}",
        listener.local_addr().expect("test setup failed")
    );
    let owned_raw = raw.to_owned();
    // The client observes any I/O failure here as a failed request, which the
    // calling test asserts on; the thread's own result is not needed.
    std::thread::spawn(move || -> std::io::Result<()> {
        use std::io::{Read, Write};
        let (mut socket, _) = listener.accept()?;
        let mut request = [0u8; 8192];
        let _request_len = socket.read(&mut request)?;
        socket.write_all(owned_raw.as_bytes())
    });
    base
}

fn response(status: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

/// Declares 100 bytes and sends 5.
const CUT_SHORT: &str = "HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\nshort";

fn host(raw: &str) -> Ollama {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    Ollama::new(client, &one_shot(raw))
}

#[tokio::test]
async fn model_catalog_reads_identity_and_rejects_missing_models_array() {
    let listed = host(&response(
        "200 OK",
        r#"{"models":[{"name":"small:latest","digest":"abc","size":123},{"name":"bare"}]}"#,
    ));
    let catalog = listed
        .model_catalog()
        .await
        .expect("a models array is a catalogue");
    assert_eq!(catalog.len(), 2);
    assert_eq!(catalog[0].name, "small:latest");
    assert_eq!(catalog[0].digest, "abc");
    assert_eq!(catalog[0].size, 123);
    assert_eq!(
        (catalog[1].digest.as_str(), catalog[1].size),
        ("", 0),
        "missing identity fields default to empty"
    );
    let error = host(&response("200 OK", "{}"))
        .model_catalog()
        .await
        .expect_err("a response without a models array is not a catalogue");
    assert_eq!(
        error.to_string(),
        "stream error: Ollama /api/tags response has no models array"
    );
}

#[tokio::test]
async fn an_empty_chat_answer_is_a_failure() {
    let items = chat_items("").await;
    assert_eq!(
        items
            .iter()
            .map(|item| item.as_ref().map_err(ToString::to_string))
            .collect::<Vec<_>>(),
        [Err("stream error: empty response".into())],
        "nothing at all is a failure to fall back from"
    );
}

#[tokio::test]
async fn a_bad_chat_line_ends_the_stream_with_its_error() {
    let items = chat_items("{nope").await;
    assert_eq!(items.len(), 1, "{items:?}");
    assert_eq!(items[0].as_ref().map_err(BackendError::kind), Err("stream"));
}

#[tokio::test]
async fn model_catalog_rejects_nameless_entries_and_keeps_valid_names() {
    let listed = host(&response(
        "200 OK",
        r#"{"models":[{"name":"named"},{"model":"fallback"}]}"#,
    ));
    let catalog = listed
        .model_catalog()
        .await
        .expect("named and fallback model entries should be accepted");
    let names: Vec<_> = catalog.iter().map(|model| model.name.as_str()).collect();
    assert_eq!(names, ["named", "fallback"]);

    let malformed = host(&response(
        "200 OK",
        r#"{"models":[{"name":"named"},{},{"name":7}]}"#,
    ));
    let error = malformed
        .model_catalog()
        .await
        .expect_err("a nameless model entry should not be silently discarded");
    assert_eq!(
        error.to_string(),
        "stream error: Ollama /api/tags model at index 1 has no name"
    );
}

#[tokio::test]
async fn listing_models_reports_errors_by_kind() {
    let failed = host(&response(
        "500 Internal Server Error",
        r#"{"error":"boom"}"#,
    ));
    assert_eq!(failed.tags().await.expect_err("status").kind(), "server");
    let not_json = host(&response("200 OK", "not json"));
    let json_error = not_json.tags().await.expect_err("invalid JSON");
    assert_eq!(json_error.kind(), "stream");
    assert!(
        matches!(
            json_error,
            BackendError::Stream(ai_router::backends::BackendCause::Json { .. })
        ),
        "JSON errors should retain their typed serde cause"
    );
    let source = std::error::Error::source(&json_error).expect("the JSON cause should be exposed");
    let json_source = std::error::Error::source(source);
    assert!(
        json_source
            .and_then(|cause| cause.downcast_ref::<serde_json::Error>())
            .is_some(),
        "the source chain should retain serde_json::Error"
    );
    let cut = host(CUT_SHORT);
    assert!(cut.loaded().await.is_err(), "a cut-off body is an error");

    let cut_error = host(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 100\r\nConnection: close\r\n\r\nshort",
    );
    let error = cut_error
        .tags()
        .await
        .expect_err("an error status must be classified even if its body is truncated");
    assert_eq!(error.kind(), "server");
    assert!(
        error.to_string().contains("could not read the error body"),
        "the response-body read failure should be retained in the server error"
    );
}

#[tokio::test]
async fn model_details_include_context_and_thinking_metadata_from_show() {
    let model = host(&response(
        "200 OK",
        r#"{"capabilities":["completion","tools","thinking"],"model_info":{"general.architecture":"lfm","lfm.context_length":262144},"thinking":{"values":[true,false],"default":true}}"#,
    ));
    let details = model
        .model_details("lfm3:latest")
        .await
        .expect("show details");
    assert_eq!(details.capabilities, ["completion", "tools", "thinking"]);
    assert_eq!(details.context_length, Some(262_144));
    let thinking = details.thinking.expect("thinking metadata");
    assert_eq!(thinking.values, [json!(true), json!(false)]);
    assert_eq!(thinking.default, Some(json!(true)));

    let override_model = host(&response(
        "200 OK",
        r#"{"parameters":"temperature 0.7\nnum_ctx 8192","model_info":{"general.architecture":"lfm","lfm.context_length":262144}}"#,
    ));
    assert_eq!(
        override_model
            .model_details("lfm3:latest")
            .await
            .expect("show details")
            .context_length,
        Some(8192),
        "Modelfile num_ctx takes precedence over architecture context"
    );
}

#[tokio::test]
async fn model_details_ignore_unusable_context_and_non_scalar_thinking_values() {
    let malformed_num_ctx = host(&response(
        "200 OK",
        r#"{"parameters":"bareword\nnum_ctx notanumber","model_info":{"general.architecture":"lfm","lfm.context_length":4096}}"#,
    ));
    assert_eq!(
        malformed_num_ctx
            .model_details("lfm3:latest")
            .await
            .expect("show details")
            .context_length,
        Some(4096),
        "an unusable num_ctx falls back to the architecture context"
    );

    for body in [
        r#"{"capabilities":["completion"]}"#,
        r#"{"model_info":{"lfm.context_length":4096}}"#,
        r#"{"model_info":{"general.architecture":"lfm"}}"#,
        r#"{"model_info":{"general.architecture":"lfm","lfm.context_length":"big"}}"#,
    ] {
        let model = host(&response("200 OK", body));
        assert_eq!(
            model
                .model_details("lfm3:latest")
                .await
                .expect("show details")
                .context_length,
            None,
            "no usable context length in {body}"
        );
    }

    let mixed = host(&response(
        "200 OK",
        r#"{"capabilities":["thinking"],"thinking":{"values":[true,1,"high",{"x":1}],"default":5}}"#,
    ));
    let thinking = mixed
        .model_details("lfm3:latest")
        .await
        .expect("show details")
        .thinking
        .expect("thinking metadata");
    assert_eq!(thinking.values, [json!(true), json!("high")]);
    assert_eq!(thinking.default, None);

    let numeric = ModelDetails {
        capabilities: vec!["thinking".into()],
        context_length: None,
        thinking: Some(ThinkingDetails {
            values: vec![json!(1), json!(true)],
            default: None,
        }),
    };
    assert_eq!(think_value(&numeric, None, Some("high")), json!(true));
}

#[tokio::test]
async fn the_capability_probe_reports_errors_and_tolerates_missing_fields() {
    let failed = host(&response(
        "404 Not Found",
        r#"{"error":"model x not found"}"#,
    ));
    let missing = failed.capabilities("x").await.expect_err("status");
    assert_eq!(missing.kind(), "model_missing");
    let not_json = host(&response("200 OK", "{"));
    assert_eq!(
        not_json.capabilities("x").await.expect_err("json").kind(),
        "stream"
    );
    let cut = host(CUT_SHORT);
    assert!(cut.capabilities("x").await.is_err());
    let bare = host(&response("200 OK", "{}"));
    assert!(
        bare.capabilities("x")
            .await
            .expect("test setup failed")
            .is_empty()
    );
}

#[tokio::test]
async fn a_chat_that_never_reaches_the_host_or_is_refused_is_an_error() {
    let hung_up = host("");
    let conv = Conversation::default();
    let params = Params::default();
    let opts = ChatOptions {
        model: "m",
        num_ctx: None,
        keep_alive: None,
        think: None,
        params: &params,
        with_tools: false,
    };
    assert_eq!(
        hung_up
            .chat(&conv, &opts)
            .await
            .err()
            .expect("no answer")
            .kind(),
        "unreachable"
    );
    let refused = host(&response("500 Internal Server Error", "{}"));
    assert_eq!(
        refused
            .chat(&conv, &opts)
            .await
            .err()
            .expect("status")
            .kind(),
        "server"
    );
}

#[tokio::test]
async fn fill_in_the_middle_reports_each_failure_and_knows_length() {
    let timeout = Duration::from_secs(5);
    let run = |raw: String| async move {
        host(&raw)
            .generate_fim("m", "a", "b", json!({}), Some("5m"), timeout)
            .await
    };
    let failed = run(response("500 Internal Server Error", "{}")).await;
    assert_eq!(failed.expect_err("status").kind(), "server");
    let model_error = run(response("200 OK", r#"{"error":"model crashed"}"#)).await;
    assert_eq!(model_error.expect_err("error field").kind(), "stream");
    let not_json = run(response("200 OK", "{")).await;
    assert_eq!(not_json.expect_err("json").kind(), "stream");
    let cut = run(CUT_SHORT.to_owned()).await;
    assert!(cut.is_err());
    let cut_off = run(response(
        "200 OK",
        r#"{"response":"fn a() {","done_reason":"length"}"#,
    ))
    .await;
    let (text, finish) = cut_off.expect("test setup failed");
    assert_eq!((text.as_str(), finish), ("fn a() {", FinishReason::Length));
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let refused = Ollama::new(client, "http://127.0.0.1:1");
    let gone = refused
        .generate_fim("m", "a", "b", json!({}), None, timeout)
        .await;
    assert_eq!(gone.expect_err("refused").kind(), "unreachable");
}

#[tokio::test]
async fn a_cut_off_warm_up_body_is_a_stream_error() {
    let failure = host(CUT_SHORT).warm("m", "-1", None, None).await;
    assert_eq!(
        failure
            .expect_err("a cut-off body must not look warm")
            .kind(),
        "stream"
    );
}

#[tokio::test]
async fn a_failed_warm_up_is_an_error() {
    let failure = host(&response("500 Internal Server Error", "{}"))
        .warm("m", "-1", None, None)
        .await;
    assert_eq!(failure.expect_err("status 500").kind(), "server");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let refused = Ollama::new(client, "http://127.0.0.1:1")
        .warm("m", "-1", None, None)
        .await;
    assert_eq!(refused.expect_err("refused").kind(), "unreachable");
}

#[test]
fn warm_body_sends_runner_options_only_when_configured() {
    let bare = warm_body("m", "-1", None, None);
    assert_eq!(bare["model"], "m");
    assert_eq!(bare["prompt"], "");
    assert_eq!(bare["stream"], false);
    assert_eq!(bare["keep_alive"], json!(-1));
    assert!(bare.get("options").is_none());

    let gpu_only = warm_body("m", "5m", Some(3), None);
    assert_eq!(gpu_only["keep_alive"], json!("5m"));
    assert_eq!(gpu_only["options"]["num_gpu"], 3);
    assert!(gpu_only["options"].get("num_ctx").is_none());

    let ctx_only = warm_body("m", "-1", None, Some(8192));
    assert_eq!(ctx_only["options"]["num_ctx"], 8192);
    assert!(ctx_only["options"].get("num_gpu").is_none());

    let both = warm_body("m", "-1", Some(3), Some(8192));
    assert_eq!(both["options"]["num_gpu"], 3);
    assert_eq!(both["options"]["num_ctx"], 8192);
}

#[test]
fn warm_num_ctx_resolves_like_a_chat_request() {
    let cfg = Config::from_toml_str(&format!(
        r#"
[[tiers]]
name = "local"
backend = "ollama"
hosts = ["http://a:11434"]
models = ["m"]

[[tiers]]
name = "remote"
backend = "ollama"
hosts = ["http://b:11434"]
models = ["m"]
num_ctx = 8192

[[provider.definition]]
name = "gateway"
backend = "openai_compat"
base_url = "http://gateway"
api_key = "k"
models = [{{ id = "m" }}]

[[provider.definition]]
name = "ollama"
backend = "ollama"
hosts = ["http://c:11434", "http://d:11434"]
models = [{{ id = "m" }}]
num_ctx = 131072
{}
"#,
        common::DISABLED_LEVEL_PROFILES,
    ))
    .expect("test config should be valid");
    let tiers = &cfg.tiers;
    let definitions = &cfg.provider.definition;
    assert_eq!(
        warm_num_ctx(tiers, definitions, "http://b:11434", Some(32768)),
        Some(8192),
        "the serving tier's num_ctx wins"
    );
    assert_eq!(
        warm_num_ctx(tiers, definitions, "http://c:11434", Some(32768)),
        Some(131072),
        "the Ollama provider definition listing the host is the fallback"
    );
    assert_eq!(
        warm_num_ctx(tiers, definitions, "http://d:11434", Some(32768)),
        Some(131072)
    );
    assert_eq!(
        warm_num_ctx(tiers, definitions, "http://a:11434", None),
        Some(4096),
        "a tier without num_ctx or metadata uses Zed's default"
    );
    assert_eq!(
        warm_num_ctx(tiers, definitions, "http://a:11434", Some(32768)),
        Some(32768),
        "model context metadata is the final fallback, matching chat requests"
    );
    assert_eq!(
        warm_num_ctx(tiers, definitions, "http://e:11434", None),
        Some(4096),
        "an unconfigured host still gets the same default as chat"
    );

    let any_host = Config::from_toml_str(&format!(
        r#"
[[tiers]]
name = "local"
backend = "ollama"
models = ["m"]
num_ctx = 4096

[[provider.definition]]
name = "ollama"
backend = "ollama"
hosts = ["http://p:11434"]
models = [{{ id = "m" }}]
{}
"#,
        common::DISABLED_LEVEL_PROFILES
    ))
    .expect("test config should be valid");
    assert_eq!(
        warm_num_ctx(
            &any_host.tiers,
            &any_host.provider.definition,
            "http://any:11434",
            None
        ),
        Some(4096),
        "a tier without hosts serves every host"
    );
}

#[test]
fn a_done_line_with_timing_fields_still_produces_usage_and_done() {
    let mut st = StreamState::default();
    let events = parse_line(
        r#"{"message":{"role":"assistant","content":"hi"},"done":true,"done_reason":"stop","prompt_eval_count":11,"eval_count":4,"load_duration":123456789,"prompt_eval_duration":234567890,"eval_duration":345678901,"total_duration":456789012}"#,
        &mut st,
    )
    .expect("a done line with timings parses");
    assert!(events.iter().any(|event| matches!(
        event,
        Event::Usage {
            prompt_tokens: 11,
            completion_tokens: 4
        }
    )));
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Done(FinishReason::Stop)))
    );
}

#[test]
fn top_p_is_forwarded_as_an_option() {
    let params = Params {
        top_p: Some(0.5),
        ..Default::default()
    };
    let opts = ChatOptions {
        model: "m",
        num_ctx: None,
        keep_alive: None,
        think: None,
        params: &params,
        with_tools: false,
    };
    let body = chat_body(&Conversation::default(), &opts);
    assert_eq!(body["options"]["top_p"], 0.5);
}

#[tokio::test]
async fn the_capability_probe_of_a_refused_host_is_unreachable() {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let refused = Ollama::new(client, "http://127.0.0.1:1");
    assert_eq!(
        refused.capabilities("x").await.expect_err("refused").kind(),
        "unreachable"
    );
}

#[tokio::test]
async fn model_names_may_come_from_the_model_field() {
    let listed = host(&response(
        "200 OK",
        r#"{"models":[{"model":"m1"},{"name":"m2"}]}"#,
    ));
    assert_eq!(
        listed.tags().await.expect("test setup failed"),
        ["m1", "m2"]
    );
}

#[test]
fn history_with_unparseable_arguments_and_unknown_results_still_renders() {
    let mut conv = Conversation::default();
    conv.messages
        .push(ai_router::ir::Message::text(Role::User, "q"));
    let mut call_turn = ai_router::ir::Message::text(Role::Assistant, "");
    call_turn.tool_calls.push(ToolCall {
        id: "c1".into(),
        name: "ls".into(),
        arguments: "not json".into(),
    });
    conv.messages.push(call_turn);
    conv.messages.push(ai_router::ir::Message {
        role: Role::Tool,
        text: "r".into(),
        images: vec![],
        tool_calls: vec![],
        tool_call_id: Some("zzz".into()),
        artifact: None,
    });
    let params = Params::default();
    let opts = ChatOptions {
        model: "m",
        num_ctx: None,
        keep_alive: None,
        think: None,
        params: &params,
        with_tools: false,
    };
    let body = chat_body(&conv, &opts);
    let messages = body["messages"].as_array().expect("test setup failed");
    let call = messages
        .iter()
        .find_map(|m| m.get("tool_calls"))
        .expect("the call is replayed");
    assert_eq!(call[0]["function"]["arguments"], json!({}));
    let result = messages.last().expect("test setup failed");
    assert!(result.get("tool_name").is_none(), "{result}");
}

#[test]
fn stream_parser_skips_malformed_calls_and_accepts_flat_calls() {
    let mut state = StreamState::default();
    let events = parse_line(
        r#"{"message":{"tool_calls":["not an object",{"function":"invalid"},{"name":"flat_call","arguments":"{}"}]},"done":false}"#,
        &mut state,
    )
    .expect("malformed tool calls are ignored and a flat call is accepted");
    let calls: Vec<&ToolCall> = events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCall(call) => Some(call),
            _ => None,
        })
        .collect();

    assert_eq!(calls.len(), 1, "only the valid flat call should be emitted");
    assert_eq!(calls[0].name, "flat_call");
    assert_eq!(calls[0].arguments, "{}");
    let done = parse_line(r#"{"done":true,"done_reason":"stop"}"#, &mut state)
        .expect("a done line parses");
    assert_eq!(
        done.last(),
        Some(&Event::Done(FinishReason::ToolCalls)),
        "a turn that called a tool finishes with tool calls"
    );
}

#[test]
fn stream_lines_are_read_leniently_and_errors_are_kept() {
    let mut st = StreamState::default();
    assert!(
        parse_line("   ", &mut st)
            .expect("test setup failed")
            .is_empty()
    );
    let object_error =
        parse_line(r#"{"error":{"message":"boom"}}"#, &mut st).expect_err("test setup failed");
    assert_eq!(object_error.kind(), "stream");
    assert!(object_error.to_string().contains("boom"), "{object_error}");
    let text_error =
        parse_line(r#"{"error":"model crashed"}"#, &mut st).expect_err("test setup failed");
    assert!(
        text_error.to_string().contains("model crashed"),
        "{text_error}"
    );

    let nameless = parse_line(
            r#"{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"arguments":{}}}]},"done":false}"#,
            &mut st,
        )
        .expect("test setup failed");
    assert!(nameless.is_empty(), "{nameless:?}");

    let mut call_state = StreamState::default();
    let calls = parse_line(
            r#"{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{\"a\":1}"}},{"function":{"name":"g"}}]},"done":true,"done_reason":"stop"}"#,
            &mut call_state,
        )
        .expect("test setup failed");
    let args: Vec<String> = calls
        .iter()
        .filter_map(|e| match e {
            Event::ToolCall(c) => Some(c.arguments.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(args, [r#"{"a":1}"#, "{}"]);

    let mut plain = StreamState::default();
    let cut = parse_line(r#"{"done":true,"done_reason":"length"}"#, &mut plain)
        .expect("test setup failed");
    assert_eq!(cut.last(), Some(&Event::Done(FinishReason::Length)));
}
