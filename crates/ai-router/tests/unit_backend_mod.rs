#![allow(clippy::expect_used)]
//! Shared backend helpers: error classification, retry hints and line splitting.
use ai_router::backends::*;

use bytes::Bytes;
use futures_util::StreamExt;
use std::time::Duration;

#[test]
fn quota_and_availability_classification() {
    let anthropic_rl = r#"{"type":"error","error":{"type":"rate_limit_error","message":"Number of request tokens has exceeded your per-minute rate limit"}}"#;
    let e = classify_http_error(429, anthropic_rl, Some(Duration::from_secs(7)));
    assert!(e.is_quota());
    assert_eq!(
        e,
        BackendError::Quota {
            message: "Number of request tokens has exceeded your per-minute rate limit".into(),
            retry_after: Some(Duration::from_secs(7))
        }
    );

    let gemini = r#"[{"error":{"code":429,"message":"Resource has been exhausted","status":"RESOURCE_EXHAUSTED"}}]"#;
    assert!(classify_http_error(429, gemini, None).is_quota());

    let billing =
        r#"{"error":{"type":"invalid_request_error","message":"Your credit balance is too low"}}"#;
    assert!(classify_http_error(400, billing, None).is_quota());

    assert!(
        classify_http_error(
            529,
            r#"{"error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            None
        )
        .is_unavailable()
    );
    assert!(classify_http_error(401, "{}", None).is_unavailable());
    assert_eq!(
        classify_http_error(404, r#"{"error":"model 'x' not found"}"#, None),
        BackendError::ModelMissing("model 'x' not found".into())
    );
    let rej = classify_http_error(400, r#"{"error":{"message":"bad tool schema"}}"#, None);
    assert!(!rej.is_quota() && !rej.is_unavailable());
    assert!(!rej.is_unsupported_parameter());
    let unsupported = classify_http_error(
        400,
        r#"{"error":{"message":"Unsupported parameter: max_tokens"}}"#,
        None,
    );
    assert!(unsupported.is_unsupported_parameter());
}

#[test]
fn retry_and_breaker_rules() {
    assert!(
        BackendError::Server {
            status: 503,
            message: String::new()
        }
        .retry_once()
    );
    assert!(!BackendError::Unreachable("offline".into()).retry_once());
    assert!(BackendError::Unreachable("x".into()).trips_breaker());
    assert!(
        !BackendError::Quota {
            message: String::new(),
            retry_after: None
        }
        .trips_breaker()
    );
}

#[test]
fn truncate_respects_char_boundaries() {
    assert_eq!(truncate("héllo", 2), "h...");
    assert_eq!(truncate("abc", 5), "abc");
}

#[tokio::test]
async fn lines_split_across_chunks() {
    let chunks: Vec<Result<Bytes, reqwest::Error>> = vec![
        Ok(Bytes::from_static(b"data: a\r\nda")),
        Ok(Bytes::from_static(b"ta: b\n\ndata: \xc3")),
        Ok(Bytes::from_static(b"\xa9\nlast")),
    ];
    let out: Vec<String> = lines(futures_util::stream::iter(chunks))
        .map(|l| l.expect("test setup failed"))
        .collect()
        .await;
    assert_eq!(out, ["data: a", "data: b", "", "data: é", "last"]);
}

#[test]
fn every_error_has_a_stable_kind() {
    let cases = [
        (BackendError::NotConfigured(String::new()), "not_configured"),
        (BackendError::Unreachable(String::new()), "unreachable"),
        (BackendError::Timeout(String::new()), "timeout"),
        (
            BackendError::Quota {
                message: String::new(),
                retry_after: None,
            },
            "quota",
        ),
        (
            BackendError::Auth {
                status: 401,
                message: String::new(),
            },
            "auth",
        ),
        (
            BackendError::Server {
                status: 500,
                message: String::new(),
            },
            "server",
        ),
        (BackendError::ModelMissing(String::new()), "model_missing"),
        (
            BackendError::Rejected {
                status: 400,
                message: String::new(),
            },
            "rejected",
        ),
        (BackendError::Stream(String::new()), "stream"),
    ];
    for (error, kind) in cases {
        assert_eq!(error.kind(), kind);
    }
}

#[test]
fn a_plain_text_error_body_is_the_message() {
    assert_eq!(
        classify_http_error(500, "  upstream exploded  ", None),
        BackendError::Server {
            status: 500,
            message: "upstream exploded".into()
        }
    );
}

#[test]
fn retry_after_is_a_number_of_seconds_and_nothing_else() {
    use reqwest::header::{HeaderMap, HeaderValue, RETRY_AFTER};
    let with = |value: &[u8]| {
        let mut headers = HeaderMap::new();
        headers.insert(
            RETRY_AFTER,
            HeaderValue::from_bytes(value).expect("test setup failed"),
        );
        retry_after(&headers)
    };
    assert_eq!(with(b" 7 "), Some(Duration::from_secs(7)));
    assert_eq!(with(b"Wed, 21 Oct 2026 07:28:00 GMT"), None);
    assert_eq!(with(&[0x80]), None, "not visible ASCII");
    assert_eq!(retry_after(&HeaderMap::new()), None);
}

#[tokio::test]
async fn a_silent_server_is_a_timeout() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let url = format!(
        "http://{}/",
        listener.local_addr().expect("test setup failed")
    );
    // accepts the connection, then says nothing
    std::thread::spawn(move || {
        let _held = listener.accept().expect("test setup failed");
        std::thread::sleep(Duration::from_secs(3));
    });
    let client = reqwest::Client::builder()
        .no_proxy()
        .read_timeout(Duration::from_millis(100))
        .build()
        .expect("test setup failed");
    let error = client
        .get(&url)
        .send()
        .await
        .expect_err("silence times out");
    assert_eq!(from_reqwest(&error, "probe").kind(), "timeout");
}

#[tokio::test]
async fn a_refused_connection_is_unreachable() {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("test setup failed")
        .local_addr()
        .expect("test setup failed")
        .port();
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let error = client
        .get(format!("http://127.0.0.1:{port}/"))
        .send()
        .await
        .expect_err("nothing listens there");
    assert_eq!(from_reqwest(&error, "probe").kind(), "unreachable");
}

#[tokio::test]
async fn a_body_cut_short_is_a_stream_error() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let url = format!(
        "http://{}/",
        listener.local_addr().expect("test setup failed")
    );
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        let (mut socket, _) = listener.accept().expect("test setup failed");
        let mut request = [0u8; 1024];
        let _request_len = socket.read(&mut request).expect("test setup failed");
        // promises 1000 bytes, sends 7, then closes
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\npartial")
            .expect("test setup failed");
    });
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let response = client.get(&url).send().await.expect("test setup failed");
    let mut stream = Box::pin(lines(response.bytes_stream()));
    let first = stream.next().await.expect("test setup failed");
    let error = first.expect_err("a cut-off body is an error");
    assert_eq!(error.kind(), "stream");
    assert!(error.to_string().contains("reading response"), "{error}");
}
