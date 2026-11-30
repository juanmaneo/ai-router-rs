#![allow(clippy::expect_used)]
//! The OpenAI backend: request bodies and streamed responses.
use ai_router::backends::BackendError;
use ai_router::backends::openai::*;

use futures_util::StreamExt;
use serde_json::json;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

/// Reads one HTTP request (headers and body) as the mock server sees it.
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
    assert_eq!(
        error,
        BackendError::Quota {
            message: "slow down".into(),
            retry_after: Some(std::time::Duration::from_secs(3)),
        }
    );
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
