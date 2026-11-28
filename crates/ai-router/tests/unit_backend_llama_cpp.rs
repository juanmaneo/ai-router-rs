use super::*;
use ai_router::backends::BackendError;

use ai_router::openai::FinishReason;
use serde_json::Map;
use std::time::Duration;

const CUT_SHORT: &str = "HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\nshort";

/// A server that answers one request with `raw`, then closes.
fn one_shot(raw: &str) -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let raw = raw.to_owned();
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        let (mut socket, _) = listener.accept().unwrap();
        let mut request = [0u8; 8192];
        let _ = socket.read(&mut request);
        let _ = socket.write_all(raw.as_bytes());
    });
    base
}

fn response(status: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

async fn complete(raw: &str) -> Result<(String, FinishReason), BackendError> {
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    LlamaCpp::new(client, &one_shot(raw))
        .complete("p", Map::new(), Duration::from_secs(5))
        .await
}

#[test]
fn the_suffix_comes_first() {
    assert_eq!(
        fim_prompt("head ", "tail"),
        "<fim_suffix>tail<fim_prefix>head <fim_middle>"
    );
}

#[tokio::test]
async fn the_text_and_the_reason_it_stopped_come_back() {
    let stopped = response("200 OK", r#"{"content":"a + b","stop_type":"eos"}"#);
    assert_eq!(
        complete(&stopped).await.unwrap(),
        ("a + b".to_owned(), FinishReason::Stop)
    );
    let limit = response("200 OK", r#"{"content":"a +","stop_type":"limit"}"#);
    assert_eq!(
        complete(&limit).await.unwrap(),
        ("a +".to_owned(), FinishReason::Length)
    );
    let bare = response("200 OK", "{}");
    assert_eq!(
        complete(&bare).await.unwrap(),
        (String::new(), FinishReason::Stop)
    );
}

#[tokio::test]
async fn failures_are_classified_like_the_other_backends() {
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let refused = LlamaCpp::new(client, "http://127.0.0.1:1")
        .complete("p", Map::new(), Duration::from_secs(5))
        .await;
    assert_eq!(refused.unwrap_err().kind(), "unreachable");
    let loading = complete(&response(
        "503 Service Unavailable",
        r#"{"error":"Loading model"}"#,
    ))
    .await;
    assert_eq!(loading.unwrap_err().kind(), "server");
    let rejected = complete(&response("400 Bad Request", r#"{"error":"bad"}"#)).await;
    assert_eq!(rejected.unwrap_err().kind(), "rejected");
    let not_json = complete(&response("200 OK", "<html>")).await;
    assert_eq!(not_json.unwrap_err().kind(), "stream");
    assert!(complete(CUT_SHORT).await.is_err());
}
