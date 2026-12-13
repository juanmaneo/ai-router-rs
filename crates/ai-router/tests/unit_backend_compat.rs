//! The OpenAI-compatible backend: request bodies, streamed responses and their errors.
use ai_router::backends::compat::*;

use ai_router::config::{
    Dialect, OpenRouterMaxPrice, OpenRouterMinThroughput, OpenRouterPreferences, OpenRouterSort,
};
use ai_router::ir::ToolCall;
use ai_router::openai::{Event, FinishReason};
use serde_json::json;

fn tool_calls(evs: &[Event]) -> Vec<ToolCall> {
    evs.iter()
        .filter_map(|e| match e {
            Event::ToolCall(c) => Some(c.clone()),
            _ => None,
        })
        .collect()
}

fn run(lines: &[&str]) -> Vec<Event> {
    let mut st = SseState::default();
    let mut out = Vec::new();
    for l in lines {
        out.extend(parse_sse_line(l, &mut st).expect("test setup failed"));
    }
    out.extend(st.finish());
    out
}

#[test]
fn text_reasoning_usage_and_done() {
    let evs = run(&[
        r#"data: {"choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"hm"}}]}"#,
        r#"data: {"choices":[{"index":0,"delta":{"content":"Hel"}}]}"#,
        "",
        r#"data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}"#,
        r#"data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#,
        "data: [DONE]",
    ]);
    assert_eq!(
        evs,
        vec![
            Event::Reasoning("hm".into()),
            Event::Text("Hel".into()),
            Event::Text("lo".into()),
            Event::Usage {
                prompt_tokens: 3,
                completion_tokens: 2
            },
            Event::Done(FinishReason::Stop),
        ]
    );
}

#[test]
fn streamed_tool_call_arguments_are_assembled_and_reidentified() {
    let evs = run(&[
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"toolu_1","type":"function","function":{"name":"read_file","arguments":""}}]}}]}"#,
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":"}}]}}]}"#,
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a\"}"}}]}}]}"#,
        r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
    ]);
    let calls = tool_calls(&evs);
    assert_eq!(calls.len(), 1);
    let id = calls[0].id.clone();
    assert!(id.starts_with("rt_"), "{id}");
    assert_eq!(calls[0].name, "read_file");
    assert_eq!(calls[0].arguments, r#"{"path":"a"}"#);
    assert_eq!(evs.last(), Some(&Event::Done(FinishReason::ToolCalls)));
}

#[test]
fn parallel_calls_by_index() {
    let evs = run(&[
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":"{}"}},{"index":1,"id":"b","function":{"name":"g","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
    ]);
    let names: Vec<_> = evs
        .iter()
        .filter_map(|e| {
            if let Event::ToolCall(c) = e {
                Some(c.name.as_str())
            } else {
                None
            }
        })
        .collect();
    assert_eq!(names, ["f", "g"]);
}

#[test]
fn missing_finish_is_a_cutoff() {
    let evs = run(&[r#"data: {"choices":[{"delta":{"content":"x"}}]}"#]);
    assert_eq!(evs.last(), Some(&Event::Done(FinishReason::Length)));
}

#[test]
fn in_stream_quota_error_stays_a_quota_error() {
    let mut st = SseState::default();
    let e = parse_sse_line(
        r#"data: {"error":{"code":429,"message":"quota exceeded","status":"RESOURCE_EXHAUSTED"}}"#,
        &mut st,
    )
    .expect_err("test setup failed");
    assert!(crate::support::is_quota(&e), "{e:?}");
    let other_error = parse_sse_line(r#"data: {"error":{"message":"boom"}}"#, &mut st)
        .expect_err("test setup failed");
    assert_eq!(other_error.kind(), "stream");
}

#[test]
fn mistral_style_content_parts() {
    let evs = run(&[
        r#"data: {"choices":[{"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"t"}]},{"type":"text","text":"x"}]},"finish_reason":"stop"}]}"#,
    ]);
    assert_eq!(
        evs,
        vec![
            Event::Reasoning("t".into()),
            Event::Text("x".into()),
            Event::Done(FinishReason::Stop)
        ]
    );
}

#[tokio::test]
async fn openrouter_requests_include_attribution_headers() -> Result<(), Box<dyn std::error::Error>>
{
    use futures_util::TryStreamExt;
    use std::io::{Read, Write};
    use std::time::Duration;

    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let address = listener.local_addr()?;
    let server = std::thread::spawn(move || -> std::io::Result<(String, String)> {
        let (mut socket, _) = listener.accept()?;
        socket.set_read_timeout(Some(Duration::from_secs(5)))?;
        let mut request = Vec::new();
        let mut byte = [0u8; 1];
        while !request.ends_with(b"\r\n\r\n") {
            socket.read_exact(&mut byte)?;
            request.push(byte[0]);
        }
        let headers = String::from_utf8_lossy(&request).to_ascii_lowercase();
        let content_length = headers
            .lines()
            .find_map(|line| line.strip_prefix("content-length: "))
            .and_then(|length| length.trim().parse::<usize>().ok())
            .ok_or_else(|| std::io::Error::other("request omitted Content-Length"))?;
        let mut body = vec![0u8; content_length];
        socket.read_exact(&mut body)?;
        socket.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Length: 56\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
        )?;
        Ok((headers, String::from_utf8_lossy(&body).into_owned()))
    });

    let client = reqwest::Client::builder()
        .no_proxy()
        .resolve("openrouter.ai", address)
        .build()?;
    let backend = Compat::new(
        client,
        &format!("http://openrouter.ai:{}/v1", address.port()),
        Some("test-key".into()),
        Dialect::Generic,
    )
    .with_openrouter_preferences(
        false,
        Some(OpenRouterPreferences {
            sort: Some(OpenRouterSort::Throughput),
            max_price: Some(OpenRouterMaxPrice {
                prompt: Some(1.0),
                completion: Some(2.0),
                request: None,
                image: None,
            }),
            ignore: vec!["configured-ignore".into()],
            quantizations: vec!["fp16".into()],
            preferred_min_throughput: Some(OpenRouterMinThroughput { p90: Some(50.0) }),
        }),
    );
    let stream = backend
        .chat(json!({
            "model": "test",
            "stream": true,
            "provider": {"ignore": ["unreliable"]}
        }))
        .await?;
    let events = stream.try_collect::<Vec<_>>().await?;
    assert_eq!(events, [Event::Done(FinishReason::Stop)]);

    let (headers, body) = server.join().map_err(|panic| {
        std::io::Error::other(format!("OpenRouter test server panicked: {panic:?}"))
    })??;
    assert!(headers.contains("http-referer: https://github.com/juanmaneo/ai-router-rs\r\n"));
    assert!(headers.contains("x-openrouter-title: ai-router-rs\r\n"));
    let request: serde_json::Value = serde_json::from_str(&body)?;
    assert_eq!(request["provider"]["sort"], "throughput");
    assert_eq!(
        request["provider"]["max_price"],
        json!({"prompt": 1.0, "completion": 2.0})
    );
    assert_eq!(request["provider"]["ignore"][0], "unreliable");
    assert_eq!(request["provider"]["quantizations"], json!(["fp16"]));
    assert_eq!(
        request["provider"]["preferred_min_throughput"],
        json!({"p90": 50.0})
    );
    Ok(())
}

#[tokio::test]
async fn a_missing_key_is_a_configuration_error_before_any_request() {
    let c = Compat::new(
        reqwest::Client::new(),
        "https://example.test/v1",
        None,
        Dialect::Generic,
    );
    let e = c.chat(json!({})).await.err().expect("no key is an error");
    assert_eq!(e.kind(), "not_configured");
    assert!(e.to_string().contains("https://example.test/v1"), "{e}");
}

#[test]
fn tool_call_fragments_find_their_call_by_id_or_by_position() {
    let evs = run(&[
        r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"a","function":{"name":"f","arguments":"{"}}]}}]}"#,
        r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"b","function":{"name":"g","arguments":"{}"}}]}}]}"#,
        r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"a","function":{"arguments":"}"}}]}}]}"#,
        r#"data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":""}}]}}]}"#,
        r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
    ]);
    let calls = tool_calls(&evs);
    let shape: Vec<(&str, &str)> = calls
        .iter()
        .map(|c| (c.name.as_str(), c.arguments.as_str()))
        .collect();
    assert_eq!(shape, [("f", "{}"), ("g", "{}")]);
}

#[test]
fn a_fragment_with_neither_index_nor_id_starts_a_call_and_empty_arguments_become_an_object() {
    let evs = run(&[
        r#"data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"h"}}]}}]}"#,
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":5,"function":{"arguments":"x"}}]}}]}"#,
        r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
    ]);
    let calls = tool_calls(&evs);
    assert_eq!(calls.len(), 1, "the call without a name is dropped");
    assert_eq!(calls[0].name, "h");
    assert_eq!(calls[0].arguments, "{}");
}

#[test]
fn errors_inside_the_stream_keep_their_meaning_and_bad_json_is_a_stream_error() {
    let kind = |line: &str| {
        parse_sse_line(line, &mut SseState::default())
            .expect_err("test setup failed")
            .kind()
    };
    assert_eq!(kind("data: {not json"), "stream");
    assert_eq!(kind(r#"data: {"error":{"message":"boom"}}"#), "stream");
    assert_eq!(
        kind(r#"data: {"error":{"code":200,"message":"odd"}}"#),
        "stream"
    );
    assert_eq!(
        kind(r#"data: {"error":{"code":429,"message":"slow down"}}"#),
        "quota"
    );

    let oversized_status = parse_sse_line(
        r#"data: {"error":{"code":65936,"message":"invalid status"}}"#,
        &mut SseState::default(),
    )
    .expect_err("an out-of-range status should use the documented server fallback");
    assert!(
        oversized_status
            .to_string()
            .contains("server error (HTTP 500)"),
        "out-of-range status codes should fall back to HTTP 500"
    );
}

#[test]
fn content_parts_without_text_add_nothing() {
    let evs = run(&[
        r#"data: {"choices":[{"delta":{"content":[{"type":"text"},{"type":"image","url":"x"},{"type":"thinking","thinking":[{"type":"text"},{"type":"text","text":""}]}]}}]}"#,
        r#"data: {"choices":[{"delta":{"content":""}}]}"#,
        r#"data: {"choices":[]}"#,
        r#"data: {"choices":[{"delta":{"content":null}}]}"#,
    ]);
    assert_eq!(evs, vec![Event::Done(FinishReason::Length)]);
}

#[test]
fn finish_reasons_map_to_the_router_vocabulary() {
    for (wire, want) in [
        ("length", FinishReason::Length),
        ("content_filter", FinishReason::ContentFilter),
        ("function_call", FinishReason::ToolCalls),
        ("something_new", FinishReason::Stop),
    ] {
        let line = format!(r#"data: {{"choices":[{{"delta":{{}},"finish_reason":"{wire}"}}]}}"#);
        assert_eq!(run(&[&line]), vec![Event::Done(want)], "{wire}");
    }
}

#[test]
fn partial_chunks_without_their_usual_fields_are_passed_over() {
    let evs = run(&[
        r#"data: {"choices":[{"index":0,"finish_reason":"stop"}]}"#,
        r#"data: {"choices":[{"index":0,"delta":{"reasoning":""}}]}"#,
        r#"data: {"choices":[{"index":0,"delta":{"reasoning":"weighing it"}}]}"#,
        r#"data: {"choices":[],"usage":{"prompt_tokens":1}}"#,
    ]);
    assert_eq!(
        evs,
        vec![
            Event::Reasoning("weighing it".into()),
            Event::Done(FinishReason::Stop),
        ]
    );
}
