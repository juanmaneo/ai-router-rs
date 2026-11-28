//! Backend adapters. Every backend turns a request into a stream of
//! provider-neutral [`Event`]s; nothing provider-specific leaves this module.

pub mod anthropic;
pub mod compat;
pub mod gemini;
pub mod llama_cpp;
pub mod mistral;
pub mod ollama;
pub mod openai;
mod think;

pub use think::ThinkSplitter;

use crate::config::PromptCache;
use crate::openai::Event;
use bytes::Bytes;
use futures_util::stream::BoxStream;
use futures_util::{Stream, StreamExt};
use std::time::Duration;

pub type EventStream = BoxStream<'static, Result<Event, BackendError>>;

/// Settings for the native Anthropic and Gemini backends, from provider or tier config.
#[derive(Debug, Clone, Default)]
pub struct NativeOpts {
    pub effort: Option<String>,
    pub thinking_level: Option<String>,
    pub prompt_cache: PromptCache,
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum BackendError {
    #[error("not configured: {0}")]
    NotConfigured(String),
    #[error("unreachable: {0}")]
    Unreachable(String),
    #[error("timed out: {0}")]
    Timeout(String),
    #[error("out of quota: {message}")]
    Quota {
        message: String,
        retry_after: Option<Duration>,
    },
    #[error("authentication failed (HTTP {status}): {message}")]
    Auth { status: u16, message: String },
    #[error("server error (HTTP {status}): {message}")]
    Server { status: u16, message: String },
    #[error("model `{0}` not found")]
    ModelMissing(String),
    #[error("request rejected (HTTP {status}): {message}")]
    Rejected { status: u16, message: String },
    #[error("stream error: {0}")]
    Stream(String),
}

impl BackendError {
    pub fn is_quota(&self) -> bool {
        matches!(self, BackendError::Quota { .. })
    }

    /// A different provider may accept a parameter this provider rejected.
    pub fn is_unsupported_parameter(&self) -> bool {
        matches!(
            self,
            BackendError::Rejected { message, .. }
                if message.to_ascii_lowercase().contains("unsupported parameter")
        )
    }

    /// "Unavailable": the provider cannot serve us right now for reasons that
    /// are not the request's fault.
    pub fn is_unavailable(&self) -> bool {
        matches!(
            self,
            BackendError::NotConfigured(_)
                | BackendError::Unreachable(_)
                | BackendError::Timeout(_)
                | BackendError::Server { .. }
                | BackendError::Auth { .. }
        )
    }

    /// Worth one immediate retry on the same backend (not when offline).
    pub fn retry_once(&self) -> bool {
        matches!(self, BackendError::Server { .. } | BackendError::Timeout(_))
    }

    /// Counts towards opening the circuit breaker.
    pub fn trips_breaker(&self) -> bool {
        matches!(
            self,
            BackendError::Unreachable(_) | BackendError::Timeout(_) | BackendError::Server { .. }
        )
    }

    pub fn kind(&self) -> &'static str {
        match self {
            BackendError::NotConfigured(_) => "not_configured",
            BackendError::Unreachable(_) => "unreachable",
            BackendError::Timeout(_) => "timeout",
            BackendError::Quota { .. } => "quota",
            BackendError::Auth { .. } => "auth",
            BackendError::Server { .. } => "server",
            BackendError::ModelMissing(_) => "model_missing",
            BackendError::Rejected { .. } => "rejected",
            BackendError::Stream(_) => "stream",
        }
    }
}

pub fn from_reqwest(e: reqwest::Error, what: &str) -> BackendError {
    if e.is_timeout() {
        BackendError::Timeout(format!("{what}: {e}"))
    } else if e.is_connect() || e.is_request() {
        BackendError::Unreachable(format!("{what}: {e}"))
    } else {
        BackendError::Stream(format!("{what}: {e}"))
    }
}

const QUOTA_MARKERS: &[&str] = &[
    "quota",
    "rate_limit",
    "resource_exhausted",
    "insufficient",
    "billing",
    "credit",
    "usage_limit",
    "usage limit",
    "exceeded your",
];

/// Maps an HTTP error response to a [`BackendError`]. Quota detection is
/// generous on purpose: a false positive only routes one request to Gemini.
pub fn classify_http_error(status: u16, body: &str, retry_after: Option<Duration>) -> BackendError {
    let message = error_message(body);
    let lower = body.to_ascii_lowercase();
    let quota_hint = QUOTA_MARKERS.iter().any(|m| lower.contains(m));
    match status {
        402 | 429 => BackendError::Quota {
            message,
            retry_after,
        },
        400..=499 if quota_hint => BackendError::Quota {
            message,
            retry_after,
        },
        401 | 403 => BackendError::Auth { status, message },
        404 if lower.contains("model") => BackendError::ModelMissing(message),
        500..=599 => BackendError::Server { status, message },
        _ => BackendError::Rejected { status, message },
    }
}

/// Best-effort extraction of a human-readable message from the error bodies
/// of OpenAI, Anthropic, Gemini (sometimes a JSON array) and Ollama.
fn error_message(body: &str) -> String {
    let v: serde_json::Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => return truncate(body.trim(), 500),
    };
    let v = if let Some(first) = v.as_array().and_then(|a| a.first()) {
        first.clone()
    } else {
        v
    };
    let msg = v
        .pointer("/error/message")
        .or_else(|| v.get("message"))
        .or_else(|| v.get("error").filter(|e| e.is_string()))
        .and_then(|m| m.as_str());
    truncate(msg.unwrap_or(body).trim(), 500)
}

pub fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_owned();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &s[..end])
}

pub fn retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
}

/// Splits a byte stream into lines (`\n`, with an optional `\r`), across chunk
/// boundaries, without assuming chunks end on a UTF-8 boundary.
pub fn lines<S>(body: S) -> impl Stream<Item = Result<String, BackendError>>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    async_stream::try_stream! {
        let mut buf: Vec<u8> = Vec::new();
        futures_util::pin_mut!(body);
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(|e| from_reqwest(e, "reading response"))?;
            buf.extend_from_slice(&chunk);
            while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                let mut line: Vec<u8> = buf.drain(..=pos).collect();
                line.pop();
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                yield String::from_utf8_lossy(&line).into_owned();
            }
        }
        if !buf.is_empty() {
            yield String::from_utf8_lossy(&buf).into_owned();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

        let billing = r#"{"error":{"type":"invalid_request_error","message":"Your credit balance is too low"}}"#;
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
            .map(|l| l.unwrap())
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
            headers.insert(RETRY_AFTER, HeaderValue::from_bytes(value).unwrap());
            retry_after(&headers)
        };
        assert_eq!(with(b" 7 "), Some(Duration::from_secs(7)));
        assert_eq!(with(b"Wed, 21 Oct 2026 07:28:00 GMT"), None);
        assert_eq!(with(&[0x80]), None, "not visible ASCII");
        assert_eq!(retry_after(&HeaderMap::new()), None);
    }

    #[tokio::test]
    async fn a_silent_server_is_a_timeout() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        // accepts the connection, then says nothing
        std::thread::spawn(move || {
            let _held = listener.accept().unwrap();
            std::thread::sleep(Duration::from_secs(3));
        });
        let client = reqwest::Client::builder()
            .no_proxy()
            .read_timeout(Duration::from_millis(100))
            .build()
            .unwrap();
        let error = client
            .get(&url)
            .send()
            .await
            .expect_err("silence times out");
        assert_eq!(from_reqwest(error, "probe").kind(), "timeout");
    }

    #[tokio::test]
    async fn a_refused_connection_is_unreachable() {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let error = client
            .get(format!("http://127.0.0.1:{port}/"))
            .send()
            .await
            .expect_err("nothing listens there");
        assert_eq!(from_reqwest(error, "probe").kind(), "unreachable");
    }

    #[tokio::test]
    async fn a_body_cut_short_is_a_stream_error() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = [0u8; 1024];
            let _ = socket.read(&mut request);
            // promises 1000 bytes, sends 7, then closes
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\npartial")
                .unwrap();
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let response = client.get(&url).send().await.unwrap();
        let mut stream = Box::pin(lines(response.bytes_stream()));
        let first = stream.next().await.unwrap();
        let error = first.expect_err("a cut-off body is an error");
        assert_eq!(error.kind(), "stream");
        assert!(error.to_string().contains("reading response"), "{error}");
    }
}
