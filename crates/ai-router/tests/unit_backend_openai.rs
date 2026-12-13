//! The OpenAI backend: request bodies and streamed responses.
use ai_router::backends::BackendError;
use ai_router::backends::openai::*;

use futures_util::StreamExt;
use serde_json::json;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

fn read_request(reader: &mut BufReader<TcpStream>) -> String {
    let mut request = String::new();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).expect("test setup failed");
        if line.is_empty() {
            // the client hung up before finishing the request
            break;
        }
        if line.to_ascii_lowercase().starts_with("content-length:") {
            content_length = line
                .split_once(':')
                .and_then(|(_, value)| value.trim().parse().ok())
                .unwrap_or(0);
        }
        request.push_str(&line);
        if line == "\r\n" {
            break;
        }
    }
    let mut body = vec![0; content_length];
    reader.read_exact(&mut body).expect("test setup failed");
    request.push_str(&String::from_utf8_lossy(&body));
    request
}

#[test]
fn a_client_hanging_up_mid_request_ends_the_read() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let address = listener.local_addr().expect("test setup failed");
    let server = thread::spawn(move || {
        let (socket, _) = listener.accept().expect("test setup failed");
        let mut reader = BufReader::new(socket);
        read_request(&mut reader)
    });
    let mut client = TcpStream::connect(address).expect("test setup failed");
    client
        .write_all(b"POST /v1/chat/completions HTTP/1.1\r\n")
        .expect("test setup failed");
    client
        .shutdown(std::net::Shutdown::Write)
        .expect("test setup failed");
    let request = server.join().expect("test setup failed");
    assert!(request.starts_with("POST /v1/chat/completions"));
}

#[tokio::test]
async fn reports_http_errors_and_retry_after() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let address = listener.local_addr().expect("test setup failed");
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().expect("test setup failed");
        let mut reader = BufReader::new(socket.try_clone().expect("test setup failed"));
        let request = read_request(&mut reader);
        let body = r#"{"error":{"message":"slow down"}}"#;
        write!(
                socket,
                "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 3\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .expect("test setup failed");
        request
    });

    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &format!("http://{address}/v1"), "secret".into());
    let Err(error) = openai.chat(json!({"model": "gpt-test"})).await else {
        panic!("the request should fail");
    };
    let request = server.join().expect("test setup failed");
    assert!(request.starts_with("POST /v1/chat/completions "));
    assert!(
        matches!(&error, BackendError::Quota { retry_after: Some(delay), .. } if *delay == std::time::Duration::from_secs(3))
    );
    assert_eq!(error.to_string(), "out of quota: slow down");
}

#[tokio::test]
async fn reports_a_failed_connection_as_unreachable() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let address = listener.local_addr().expect("test setup failed");
    drop(listener);
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &format!("http://{address}/v1"), "secret".into());

    let Err(error) = openai.chat(json!({"model": "gpt-test"})).await else {
        panic!("the request should fail");
    };
    assert_eq!(error.kind(), "unreachable");
    assert!(error.to_string().contains("gpt-test"));
}

#[tokio::test]
async fn uses_the_first_party_endpoint_and_streams_chat_events() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let address = listener.local_addr().expect("test setup failed");
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().expect("test setup failed");
        let mut reader = BufReader::new(socket.try_clone().expect("test setup failed"));
        let request = read_request(&mut reader);
        let data = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                data.len(),
                data
            )
            .expect("test setup failed");
        request
    });

    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &format!("http://{address}/v1"), "secret".into());
    let body = json!({"model": "gpt-test", "stream": true});
    let mut events = openai.chat(body).await.expect("test setup failed");
    let mut received = Vec::new();
    while let Some(event) = events.next().await {
        received.push(event.expect("test setup failed"));
    }

    let request = server
        .join()
        .expect("test setup failed")
        .to_ascii_lowercase();
    assert!(request.starts_with("post /v1/chat/completions "));
    assert!(request.contains("authorization: bearer secret"));
    assert!(
        received
            .iter()
            .any(|event| matches!(event, ai_router::openai::Event::Text(text) if text == "ok"))
    );
    assert!(
        received
            .iter()
            .any(|event| matches!(event, ai_router::openai::Event::Done(_)))
    );
}

/// Serves one HTTP response and returns the base URL and the request the server received.
fn serve_once(status: &'static str, body: String) -> (String, thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let address = listener.local_addr().expect("test setup failed");
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().expect("test setup failed");
        let mut reader = BufReader::new(socket.try_clone().expect("test setup failed"));
        let request = read_request(&mut reader);
        write!(
            socket,
            "HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .expect("test setup failed");
        request
    });
    (format!("http://{address}/v1"), server)
}

fn server_sent_events(events: &[serde_json::Value]) -> String {
    events
        .iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap_or_default()
            )
        })
        .collect()
}

fn request_json(request: &str) -> serde_json::Value {
    let (_, body) = request.split_once("\r\n\r\n").expect("test setup failed");
    serde_json::from_str(body).expect("test setup failed")
}

async fn stream_results(
    openai: &Openai,
    body: serde_json::Value,
) -> Vec<Result<ai_router::openai::Event, BackendError>> {
    let mut events = openai.chat(body).await.expect("test setup failed");
    let mut received = Vec::new();
    while let Some(event) = events.next().await {
        received.push(event);
    }
    received
}

#[tokio::test]
async fn tool_calls_with_an_effort_are_sent_to_the_responses_api() {
    let (base, server) = serve_once(
        "200 OK",
        server_sent_events(&[
            json!({"type": "response.output_item.done", "item": {
                "type": "function_call", "call_id": "call_1", "name": "ls",
                "arguments": "{\"path\":\".\"}"
            }}),
            json!({"type": "response.completed", "response": {
                "usage": {"input_tokens": 9, "output_tokens": 3}
            }}),
        ]),
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &base, "secret".into());
    let body = json!({
        "model": "gpt-test", "stream": true, "reasoning_effort": "low",
        "messages": [{"role": "user", "content": "list"}],
        "tools": [{"type": "function", "function": {"name": "ls", "parameters": {"type": "object"}}}],
    });
    let events: Vec<_> = stream_results(&openai, body)
        .await
        .into_iter()
        .map(|event| event.expect("test setup failed"))
        .collect();
    let request = server.join().expect("test setup failed");

    assert!(request.starts_with("POST /v1/responses "));
    assert_eq!(
        request_json(&request)["reasoning"],
        json!({"effort": "low"})
    );
    let ai_router::openai::Event::ToolCall(call) = &events[0] else {
        panic!("the function call should be the first event: {events:?}");
    };
    assert_eq!(call.name, "ls");
    assert_eq!(call.arguments, "{\"path\":\".\"}");
    assert_eq!(
        events[1..],
        [
            ai_router::openai::Event::Usage {
                prompt_tokens: 9,
                completion_tokens: 3
            },
            ai_router::openai::Event::Done(ai_router::openai::FinishReason::ToolCalls),
        ]
    );
}

#[tokio::test]
async fn responses_streams_text_and_finishes_when_the_response_completes() {
    let (base, _server) = serve_once(
        "200 OK",
        server_sent_events(&[
            json!({"type": "response.output_text.delta", "delta": "he"}),
            json!({"type": "response.output_text.delta", "delta": "llo"}),
            json!({"type": "response.completed", "response": {"usage": {"input_tokens": 2, "output_tokens": 1}}}),
        ]),
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &base, "secret".into());
    let events: Vec<_> = stream_results(
        &openai,
        json!({"model": "gpt-test", "reasoning_effort": "low", "tools": [{"type": "function", "function": {"name": "ls"}}]}),
    )
    .await
    .into_iter()
    .map(|event| event.expect("test setup failed"))
    .collect();

    assert_eq!(
        events,
        [
            ai_router::openai::Event::Text("he".into()),
            ai_router::openai::Event::Text("llo".into()),
            ai_router::openai::Event::Usage {
                prompt_tokens: 2,
                completion_tokens: 1
            },
            ai_router::openai::Event::Done(ai_router::openai::FinishReason::Stop),
        ]
    );
}

#[tokio::test]
async fn responses_refusal_events_finish_with_content_filter() {
    let (base, _server) = serve_once(
        "200 OK",
        server_sent_events(&[
            json!({"type": "response.refusal.delta", "delta": "I cannot help with that."}),
            json!({"type": "response.refusal.done", "refusal": "I cannot help with that."}),
            json!({"type": "response.completed", "response": {"usage": {"input_tokens": 2, "output_tokens": 5}}}),
        ]),
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &base, "secret".into());
    let events: Vec<_> = stream_results(
        &openai,
        json!({"model": "gpt-test", "reasoning_effort": "low", "tools": [{"type": "function", "function": {"name": "ls"}}]}),
    )
    .await
    .into_iter()
    .map(|event| event.expect("test setup failed"))
    .collect();

    assert_eq!(
        events,
        [
            ai_router::openai::Event::Text("I cannot help with that.".into()),
            ai_router::openai::Event::Usage {
                prompt_tokens: 2,
                completion_tokens: 5,
            },
            ai_router::openai::Event::Done(ai_router::openai::FinishReason::ContentFilter),
        ],
        "provider-marked refusal should finish as a content filter",
    );
}

#[tokio::test]
async fn responses_refusal_delta_alone_marks_a_refusal() {
    let (base, server) = serve_once(
        "200 OK",
        server_sent_events(&[
            json!({"type": "response.refusal.delta", "delta": "No"}),
            json!({"type": "response.completed", "response": {}}),
        ]),
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("client should build");
    let openai = Openai::new(client, &base, "secret".into());
    let events: Vec<_> = stream_results(
        &openai,
        json!({"model": "gpt-test", "reasoning_effort": "low", "tools": [{"type": "function", "function": {"name": "ls"}}]}),
    ).await.into_iter().map(|event| event.expect("stream should succeed")).collect();
    server.join().expect("server should finish");
    assert_eq!(
        events,
        [
            ai_router::openai::Event::Text("No".into()),
            ai_router::openai::Event::Done(ai_router::openai::FinishReason::ContentFilter)
        ],
        "refusal delta should mark the finish and preserve text"
    );
}

#[tokio::test]
async fn responses_refusal_done_marks_a_refusal_without_repeating_text() {
    let (base, server) = serve_once(
        "200 OK",
        server_sent_events(&[
            json!({"type": "response.refusal.done", "refusal": "No"}),
            json!({"type": "response.completed", "response": {}}),
        ]),
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("client should build");
    let openai = Openai::new(client, &base, "secret".into());
    let events: Vec<_> = stream_results(
        &openai,
        json!({"model": "gpt-test", "reasoning_effort": "low", "tools": [{"type": "function", "function": {"name": "ls"}}]}),
    ).await.into_iter().map(|event| event.expect("stream should succeed")).collect();
    server.join().expect("server should finish");
    assert_eq!(
        events,
        [ai_router::openai::Event::Done(
            ai_router::openai::FinishReason::ContentFilter
        )],
        "refusal done should mark the finish without duplicating text"
    );
}

#[tokio::test]
async fn a_responses_stream_that_ends_before_completing_is_a_stream_error() {
    let (base, _server) = serve_once(
        "200 OK",
        server_sent_events(&[json!({"type": "response.output_text.delta", "delta": "he"})]),
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &base, "secret".into());
    let received = stream_results(
        &openai,
        json!({"model": "gpt-test", "reasoning_effort": "low", "tools": [{"type": "function", "function": {"name": "ls"}}]}),
    )
    .await;

    let Some(Err(error)) = received.last() else {
        panic!("the cut-off stream should end with an error: {received:?}");
    };
    assert_eq!(error.kind(), "stream");
}

#[tokio::test]
async fn a_quota_failure_inside_a_responses_stream_keeps_its_quota_category() {
    let (base, _server) = serve_once(
        "200 OK",
        server_sent_events(&[
            json!({"type": "response.failed", "response": {"status": "failed", "error": {
                "code": "rate_limit_exceeded", "message": "Rate limit reached for requests"
            }}}),
        ]),
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &base, "secret".into());
    let received = stream_results(
        &openai,
        json!({"model": "gpt-test", "reasoning_effort": "low", "tools": [{"type": "function", "function": {"name": "ls"}}]}),
    )
    .await;

    assert!(matches!(
        received.last(),
        Some(Err(BackendError::Quota { .. }))
    ));
}

/// The Responses translation forwards sampling values as given and adds none: a
/// caller that sets temperature 0.0 gets it sent, which reasoning models reject.
#[test]
fn responses_body_forwards_temperature_only_when_the_request_has_one() {
    let base = json!({"model": "gpt-test", "messages": [{"role": "user", "content": "hi"}]});
    assert!(responses_body(&base).get("temperature").is_none());
    let mut zero = base;
    zero["temperature"] = json!(0.0);
    assert_eq!(responses_body(&zero)["temperature"], json!(0.0));
}

#[test]
fn responses_body_carries_the_conversation_and_tools_into_the_responses_shape() {
    let chat = json!({
        "model": "gpt-test",
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
            ]},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call-1", "content": "a.txt"},
            {"role": "assistant", "content": "one file"}
        ],
        "tools": [{"type": "function", "function": {"name": "ls", "description": "list", "parameters": {"type": "object"}}}],
        "tool_choice": {"type": "function", "function": {"name": "ls"}},
        "parallel_tool_calls": false,
        "service_tier": "flex",
        "max_completion_tokens": 512,
        "stop": ["\\n"],
        "reasoning_effort": "medium"
    });

    assert_eq!(
        responses_body(&chat),
        json!({
            "model": "gpt-test",
            "stream": true,
            "store": false,
            "reasoning": {"effort": "medium"},
            "input": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AA", "detail": "auto"}
                ]},
                {"type": "function_call", "call_id": "call-1", "name": "ls", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call-1", "output": "a.txt"},
                {"role": "assistant", "content": "one file"}
            ],
            "tools": [{"type": "function", "name": "ls", "description": "list", "parameters": {"type": "object"}, "strict": false}],
            "tool_choice": {"type": "function", "name": "ls"},
            "parallel_tool_calls": false,
            "service_tier": "flex",
            "max_output_tokens": 512
        })
    );
}

#[tokio::test]
async fn responses_post_errors_preserve_the_quota_category() {
    let (base, server) = serve_once(
        "429 Too Many Requests",
        r#"{"error":{"message":"rate limit reached"}}"#.into(),
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &base, "secret".into());

    let Err(error) = openai
        .chat(json!({
            "model": "gpt-test",
            "reasoning_effort": "low",
            "tools": [{"type": "function", "function": {"name": "f"}}]
        }))
        .await
    else {
        panic!("the Responses request should fail");
    };
    let request = server.join().expect("test setup failed");

    assert!(request.starts_with("POST /v1/responses "));
    assert_eq!(error.kind(), "quota");
    assert!(error.to_string().contains("rate limit reached"));
}

#[test]
fn responses_body_preserves_fallback_content_and_joins_only_plain_text_parts() {
    let body = responses_body(&json!({
        "model": "gpt-test",
        "messages": [
            {"role": "user", "content": "unchanged"},
            {"role": "user", "content": [
                {"type": "text", "text": "keep"},
                {"type": "audio", "data": "drop"},
                {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}}
            ]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "first"},
                {"type": "image_url", "image_url": {"url": "ignored"}},
                {"type": "text", "text": 7},
                {"type": "text", "text": "second"}
            ]},
            {"role": "tool", "tool_call_id": "call-1", "content": [
                {"type": "text", "text": "output"},
                {"type": "refusal", "refusal": "ignored"},
                {"type": "text", "text": "continued"}
            ]}
        ]
    }));

    assert_eq!(
        body["input"],
        json!([
            {"role": "user", "content": "unchanged"},
            {"role": "user", "content": [
                {"type": "input_text", "text": "keep"},
                {"type": "input_image", "image_url": "https://example.test/image.png", "detail": "auto"}
            ]},
            {"role": "assistant", "content": "first\nsecond"},
            {"type": "function_call_output", "call_id": "call-1", "output": "output\ncontinued"}
        ])
    );
}

#[test]
fn responses_tool_choice_without_a_function_name_is_preserved() {
    let choice = json!({"type": "auto", "provider_extension": {"mode": "safe"}});
    let body = responses_body(&json!({
        "model": "gpt-test",
        "tool_choice": choice
    }));

    assert_eq!(
        body["tool_choice"],
        json!({"type": "auto", "provider_extension": {"mode": "safe"}})
    );
}

#[tokio::test]
async fn responses_empty_done_and_unknown_events_are_ignored() {
    let body = concat!(
        "data:\n\n",
        "data: [DONE]\n\n",
        r#"data: {"type":"response.future_event","payload":{}}"#,
        "\n\n",
        r#"data: {"type":"response.completed","response":{}}"#,
        "\n\n"
    );
    let (base, server) = serve_once("200 OK", body.into());
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &base, "secret".into());
    let events = stream_results(
        &openai,
        json!({
            "model": "gpt-test",
            "reasoning_effort": "low",
            "tools": [{"type": "function", "function": {"name": "f"}}]
        }),
    )
    .await;
    server.join().expect("test setup failed");

    let collected_events = events
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("empty and unknown events should not fail the stream");
    assert_eq!(
        collected_events,
        [ai_router::openai::Event::Done(
            ai_router::openai::FinishReason::Stop
        )]
    );
}

#[tokio::test]
async fn malformed_responses_sse_json_is_a_stream_error() {
    let (base, server) = serve_once("200 OK", "data: {not valid JSON}\n\n".into());
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &base, "secret".into());
    let events = stream_results(
        &openai,
        json!({
            "model": "gpt-test",
            "reasoning_effort": "low",
            "tools": [{"type": "function", "function": {"name": "f"}}]
        }),
    )
    .await;
    server.join().expect("test setup failed");

    assert!(matches!(events.as_slice(), [Err(error)] if error.kind() == "stream"));
    assert!(
        events[0]
            .as_ref()
            .expect_err("bad JSON must fail the stream")
            .to_string()
            .contains("bad SSE data")
    );
}

#[tokio::test]
async fn incomplete_responses_map_finish_reasons_and_emit_only_complete_usage() {
    use ai_router::openai::{Event, FinishReason};

    for (reason, finish, usage, expected_usage) in [
        (
            "max_output_tokens",
            FinishReason::Length,
            Some(json!({"input_tokens": 4, "output_tokens": 8})),
            Some((4, 8)),
        ),
        (
            "content_filter",
            FinishReason::ContentFilter,
            Some(json!({"input_tokens": 4})),
            None,
        ),
        ("new_provider_reason", FinishReason::Stop, None, None),
    ] {
        let mut response = json!({"incomplete_details": {"reason": reason}});
        if let Some(response_usage) = usage {
            response["usage"] = response_usage;
        }
        let (base, server) = serve_once(
            "200 OK",
            server_sent_events(&[json!({"type": "response.incomplete", "response": response})]),
        );
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("test setup failed");
        let openai = Openai::new(client, &base, "secret".into());
        let events = stream_results(
            &openai,
            json!({
                "model": "gpt-test",
                "reasoning_effort": "low",
                "tools": [{"type": "function", "function": {"name": "f"}}]
            }),
        )
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("incomplete responses are valid streams");
        server.join().expect("test setup failed");

        let mut expected = Vec::new();
        if let Some((prompt_tokens, completion_tokens)) = expected_usage {
            expected.push(Event::Usage {
                prompt_tokens,
                completion_tokens,
            });
        }
        expected.push(Event::Done(finish));
        assert_eq!(events, expected, "incomplete reason: {reason}");
    }
}

#[tokio::test]
async fn responses_failed_and_error_events_wrap_non_quota_failures_as_stream_errors() {
    for event in [
        json!({"type": "response.failed", "response": {"error": {
            "code": "invalid_request", "message": "failed response"
        }}}),
        json!({"type": "error", "code": "server_error", "message": "event error"}),
    ] {
        let (base, server) = serve_once("200 OK", server_sent_events(std::slice::from_ref(&event)));
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("test setup failed");
        let openai = Openai::new(client, &base, "secret".into());
        let received = stream_results(
            &openai,
            json!({
                "model": "gpt-test",
                "reasoning_effort": "low",
                "tools": [{"type": "function", "function": {"name": "f"}}]
            }),
        )
        .await;
        server.join().expect("test setup failed");

        let Some(Err(error)) = received.last() else {
            panic!("provider failure should end the stream with an error: {received:?}");
        };
        assert_eq!(error.kind(), "stream", "event: {event}");
        let expected_message = if event["type"] == "response.failed" {
            "failed response"
        } else {
            "event error"
        };
        assert!(error.to_string().contains(expected_message), "{error}");
    }
}

#[tokio::test]
async fn completed_responses_ignore_other_items_and_default_function_arguments() {
    use ai_router::openai::{Event, FinishReason};

    let (base, server) = serve_once(
        "200 OK",
        server_sent_events(&[
            json!({"type": "response.output_item.done", "item": {"type": "message", "name": "text"}}),
            json!({"type": "response.output_item.done", "item": {"type": "function_call", "arguments": "{}"}}),
            json!({"type": "response.output_item.done", "item": {"type": "function_call", "name": "without_arguments"}}),
            json!({"type": "response.output_item.done", "item": {"type": "function_call", "name": "blank_arguments", "arguments": "  "}}),
            json!({"type": "response.completed", "response": {}}),
        ]),
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let openai = Openai::new(client, &base, "secret".into());
    let events = stream_results(
        &openai,
        json!({
            "model": "gpt-test",
            "reasoning_effort": "low",
            "tools": [{"type": "function", "function": {"name": "f"}}]
        }),
    )
    .await
    .into_iter()
    .collect::<Result<Vec<_>, _>>()
    .expect("Responses stream should complete");
    server.join().expect("test setup failed");

    let calls: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCall(call) => Some((call.name.as_str(), call.arguments.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        calls,
        [("without_arguments", "{}"), ("blank_arguments", "{}")]
    );
    assert_eq!(events.last(), Some(&Event::Done(FinishReason::ToolCalls)));
}

#[test]
fn refusal_errors_map_to_the_public_content_filter_category() {
    let error = BackendError::Refusal("the model refused the prompt".into());

    assert_eq!(error.kind(), "content_filter");
}
