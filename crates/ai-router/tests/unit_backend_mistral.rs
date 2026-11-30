#![allow(clippy::expect_used)]
//! The Mistral backend: fill-in-the-middle requests and their streamed answers.
use ai_router::backends::BackendError;
use ai_router::backends::mistral::*;

use ai_router::openai::Event;
use serde_json::json;

use futures_util::StreamExt;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::thread;

fn serve(response: String) -> (String, thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let address = listener.local_addr().expect("test setup failed");
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().expect("test setup failed");
        let mut reader = BufReader::new(socket.try_clone().expect("test setup failed"));
        let mut request = String::new();
        let mut content_length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).expect("test setup failed");
            if line.is_empty() {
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
        socket
            .write_all(response.as_bytes())
            .expect("test setup failed");
        request
    });
    (format!("http://{address}/v1/"), server)
}

fn response(status: &str, headers: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed")
}

#[tokio::test]
async fn sends_authenticated_streaming_chat_to_mistral() {
    let body = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let raw = response("200 OK", "Content-Type: text/event-stream\r\n", body);
    let (base_url, server) = serve(raw);
    let mistral = Mistral::new(client(), &base_url, "secret".into());
    let mut stream = mistral
        .chat(json!({"model": "mistral-test", "stream": true}))
        .await
        .expect("test setup failed");
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("test setup failed"));
    }

    let request = server
        .join()
        .expect("test setup failed")
        .to_ascii_lowercase();
    assert!(request.starts_with("post /v1/chat/completions "));
    assert!(request.contains("authorization: bearer secret"));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Text(t) if t == "hello"))
    );
    assert!(events.contains(&Event::Done(ai_router::openai::FinishReason::Stop)));
}

#[tokio::test]
async fn maps_http_errors_and_retry_after() {
    let (base_url, server) = serve(response(
        "429 Too Many Requests",
        "Retry-After: 4\r\n",
        r#"{"error":{"message":"slow down"}}"#,
    ));
    let mistral = Mistral::new(client(), &base_url, "secret".into());
    let Err(error) = mistral.chat(json!({"model": "mistral-test"})).await else {
        panic!("the request should fail");
    };
    server.join().expect("test setup failed");
    assert_eq!(error.kind(), "quota");
    assert!(error.to_string().contains("slow down"));
}

#[tokio::test]
async fn rejects_an_empty_successful_stream() {
    let (base_url, server) = serve(response("200 OK", "", ""));
    let mistral = Mistral::new(client(), &base_url, "secret".into());
    let mut stream = mistral
        .chat(json!({"model": "mistral-test"}))
        .await
        .expect("test setup failed");
    assert_eq!(
        stream
            .next()
            .await
            .expect("test setup failed")
            .expect_err("test setup failed"),
        BackendError::Stream("empty response".into())
    );
    server.join().expect("test setup failed");
}

#[tokio::test]
async fn reports_a_failed_connection_as_unreachable() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let address = listener.local_addr().expect("test setup failed");
    drop(listener);
    let mistral = Mistral::new(client(), &format!("http://{address}/v1"), "secret".into());

    let Err(error) = mistral.chat(json!({"model": "mistral-test"})).await else {
        panic!("the request should fail");
    };
    assert_eq!(error.kind(), "unreachable");
    assert!(error.to_string().contains("mistral-test"));
}
