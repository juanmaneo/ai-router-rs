#![allow(clippy::expect_used)]
//! Backend failures keep their HTTP category and cause when an error body cannot be read.

use crate::support as common;

use ai_router::artifacts::Artifacts;
use ai_router::backends::anthropic::Anthropic;
use ai_router::backends::compat::Compat;
use ai_router::backends::gemini::Gemini;
use ai_router::backends::ollama::{ChatOptions, Ollama};
use ai_router::backends::openai::Openai;
use ai_router::backends::{BackendCause, BackendError, NativeOpts};
use ai_router::config::Dialect;
use ai_router::ir::{Conversation, Message, Role};
use ai_router::openai::Params;
use common::{is_quota, is_unavailable, reqwest_source};
use serde_json::json;
use std::error::Error;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn truncated_error_server() -> (String, thread::JoinHandle<()>) {
    one_shot_server(
        b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 100\r\nConnection: close\r\n\r\nshort",
    )
}

/// Answers the first request with `response`, then closes the connection. An empty
/// `response` closes it without any answer.
fn one_shot_server(response: &[u8]) -> (String, thread::JoinHandle<()>) {
    let response_bytes = response.to_vec();
    let listener = TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let address = listener.local_addr().expect("test setup failed");
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().expect("test setup failed");
        let mut request = [0; 4096];
        let read = socket.read(&mut request).expect("test setup failed");
        assert!(
            read > 0,
            "the client should send its request before the server answers"
        );
        socket
            .write_all(&response_bytes)
            .expect("test setup failed");
    });
    (format!("http://{address}"), server)
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed")
}

fn conversation() -> Conversation {
    Conversation {
        messages: vec![Message::text(Role::User, "hello")],
        tools: vec![],
    }
}

fn assert_body_read_error(error: &BackendError, server: thread::JoinHandle<()>) {
    server.join().expect("test setup failed");
    let BackendError::Server { status, message } = error else {
        panic!("a 500 response should stay a server error when its body cannot be read: {error:?}");
    };
    assert_eq!(*status, 500, "{error:?}");
    assert!(
        reqwest_source(error).is_decode(),
        "the original body-read error should survive"
    );
    assert!(error.retry_once() && error.trips_breaker() && is_unavailable(error));
    assert!(
        message
            .to_string()
            .contains("could not read the error body"),
        "the body read failure should be kept in the message: {message}"
    );
}

#[tokio::test]
async fn unreadable_client_error_bodies_preserve_status_category_and_retry_hints() {
    for (status, kind, retry_delay) in [
        (402, "quota", None),
        (429, "quota", Some(7)),
        (401, "auth", None),
        (403, "auth", None),
        (400, "rejected", None),
        (404, "rejected", None),
        (422, "rejected", None),
    ] {
        let retry_header =
            retry_delay.map_or_else(String::new, |seconds| format!("Retry-After: {seconds}\r\n"));
        let response = format!(
            "HTTP/1.1 {status} Error\r\nContent-Length: 100\r\n{retry_header}Connection: close\r\n\r\nshort"
        );
        let (base_url, server) = one_shot_server(response.as_bytes());
        let backend = Openai::new(client(), &base_url, "secret".into());
        let result = backend.chat(json!({"model": "gpt-test"})).await;
        server
            .join()
            .expect("the truncated response server should finish");
        let Err(error) = result else {
            panic!("an HTTP {status} response must fail even when its body is truncated");
        };
        assert_eq!(
            error.kind(),
            kind,
            "HTTP {status} must determine the category"
        );
        match &error {
            BackendError::Quota { retry_after, .. } => assert_eq!(
                *retry_after,
                retry_delay.map(Duration::from_secs),
                "body-read errors must not discard Retry-After"
            ),
            BackendError::Auth { status: actual, .. }
            | BackendError::Rejected { status: actual, .. } => {
                assert_eq!(*actual, status, "the original HTTP status should survive");
            }
            other => panic!("a truncated client error must retain its category: {other:?}"),
        }
        assert!(
            !error.retry_once(),
            "client errors should not be retried immediately"
        );
        assert!(
            !error.trips_breaker(),
            "body-read failures must not reclassify client errors"
        );
        assert_eq!(is_unavailable(&error), kind == "auth");
        assert_eq!(is_quota(&error), kind == "quota");
        let cause = error
            .source()
            .expect("the error should retain the unreadable body cause")
            .downcast_ref::<BackendCause>()
            .expect("the response error should have a typed backend cause");
        let BackendCause::ErrorBody { context, source } = cause else {
            panic!("the original body-read error should survive: {cause:?}");
        };
        assert_eq!(context, &format!("{base_url} gpt-test"));
        assert!(
            source.is_decode(),
            "a truncated body should retain its decode error"
        );
        assert!(std::ptr::eq(source.as_ref(), reqwest_source(&error)));
        assert!(
            error.to_string().contains("could not read the error body"),
            "the display message should explain the body-read failure: {error}"
        );
    }
}

#[tokio::test]
async fn openai_preserves_error_response_body_read_failures() {
    let (base_url, server) = truncated_error_server();
    let backend = Openai::new(client(), &base_url, "secret".into());
    let Err(error) = backend.chat(json!({"model": "gpt-test"})).await else {
        panic!("a truncated error response should fail");
    };
    assert_body_read_error(&error, server);
}

#[tokio::test]
async fn compat_preserves_error_response_body_read_failures() {
    let (base_url, server) = truncated_error_server();
    let backend = Compat::new(client(), &base_url, Some("secret".into()), Dialect::Generic);
    let Err(error) = backend.chat(json!({"model": "gpt-test"})).await else {
        panic!("a truncated error response should fail");
    };
    assert_body_read_error(&error, server);
}

#[tokio::test]
async fn ollama_preserves_error_response_body_read_failures() {
    let (base_url, server) = truncated_error_server();
    let backend = Ollama::new(client(), &base_url);
    let params = Params::default();
    let options = ChatOptions {
        model: "qwen-test",
        num_ctx: None,
        keep_alive: None,
        think: None,
        params: &params,
        with_tools: false,
    };
    let Err(error) = backend.chat(&conversation(), &options).await else {
        panic!("a truncated error response should fail");
    };
    assert_body_read_error(&error, server);
}

#[tokio::test]
async fn anthropic_preserves_error_response_body_read_failures() {
    let (base_url, server) = truncated_error_server();
    let backend = Anthropic::new(
        client(),
        &base_url,
        "secret".into(),
        NativeOpts::default(),
        Arc::new(Artifacts::new(1)),
    );
    let Err(error) = backend
        .chat("claude-test", &conversation(), &Params::default())
        .await
    else {
        panic!("a truncated error response should fail");
    };
    assert_body_read_error(&error, server);
}

#[tokio::test]
async fn anthropic_reports_a_server_that_closes_without_answering() {
    let (base_url, server) = one_shot_server(b"");
    let backend = Anthropic::new(
        client(),
        &base_url,
        "secret".into(),
        NativeOpts::default(),
        Arc::new(Artifacts::new(1)),
    );
    let Err(error) = backend
        .chat("claude-test", &conversation(), &Params::default())
        .await
    else {
        panic!("a server that closes without answering should fail the request");
    };
    server.join().expect("test setup failed");
    let BackendError::Unreachable(message) = &error else {
        panic!("a request that gets no response should be reported as unreachable: {error:?}");
    };
    assert!(
        message.to_string().starts_with(&base_url),
        "the failure should name the endpoint it could not reach: {message}"
    );
}

#[tokio::test]
async fn gemini_preserves_error_response_body_read_failures() {
    let (base_url, server) = truncated_error_server();
    let backend = Gemini::new(
        client(),
        &base_url,
        "secret".into(),
        NativeOpts::default(),
        Arc::new(Artifacts::new(1)),
    );
    let Err(error) = backend
        .chat("gemini-test", &conversation(), &Params::default())
        .await
    else {
        panic!("a truncated error response should fail");
    };
    assert_body_read_error(&error, server);
}
