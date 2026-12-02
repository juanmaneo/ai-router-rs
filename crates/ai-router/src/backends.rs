#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Backend adapters. Every backend turns a request into a stream of
//! provider-neutral [`Event`]s; nothing provider-specific leaves this module.

#[path = "backend_anthropic.rs"]
pub mod anthropic;
#[path = "backend_compat.rs"]
pub mod compat;
#[path = "backend_gemini.rs"]
pub mod gemini;
#[path = "backend_llama_cpp.rs"]
pub mod llama_cpp;
#[path = "backend_mistral.rs"]
pub mod mistral;
#[path = "backend_ollama.rs"]
pub mod ollama;
#[path = "backend_openai.rs"]
pub mod openai;
#[path = "backend_think.rs"]
mod think;

pub use think::ThinkSplitter;

use crate::config::PromptCache;
use crate::openai::Event;
use bytes::Bytes;
use futures_util::stream::BoxStream;
use futures_util::{Stream, StreamExt};
use std::sync::Arc;
use std::time::Duration;

/// A backend event stream that preserves typed backend errors.
pub type EventStream = BoxStream<'static, Result<Event, BackendError>>;

/// Settings for the native Anthropic and Gemini backends, from provider or tier config.
#[derive(Debug, Clone, Default)]
pub struct NativeOpts {
    /// Provider-specific reasoning effort setting, when configured.
    pub effort: Option<String>,
    /// Gemini-specific thinking depth, when configured.
    pub thinking_level: Option<String>,
    /// Prompt-cache policy for native providers.
    pub prompt_cache: PromptCache,
    /// Output-token limit for native providers, when configured.
    pub max_tokens: Option<u32>,
}

/// A backend failure's explanation, retaining transport and probe causes until display.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum BackendCause {
    /// A provider message or a locally detected protocol failure.
    Message(String),
    /// A transport or response-read failure, shared by cached probe results.
    Transport {
        /// Endpoint or operation that failed.
        context: String,
        /// Original HTTP client error.
        source: Arc<reqwest::Error>,
    },
    /// A failed probe, reclassified as unreachable without losing its original category.
    Probe(Box<BackendError>),
    /// Invalid JSON with the parsing context and original serde error.
    Json {
        /// Operation or payload that could not be parsed.
        context: String,
        /// Original JSON deserialization error.
        source: Arc<serde_json::Error>,
    },
    /// An unreadable HTTP error body; the response status still determines the category.
    ErrorBody {
        /// Endpoint or operation that failed.
        context: String,
        /// Original body-read error.
        source: Arc<reqwest::Error>,
    },
}

impl std::fmt::Display for BackendCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Message(message) => f.write_str(message),
            Self::Transport { context, source } => write!(f, "{context}: {source}"),
            Self::Probe(error) => write!(f, "{error}"),
            Self::Json { context, source } => write!(f, "{context}: {source}"),
            Self::ErrorBody { context, source } => f.write_str(&truncate(
                &format!("{context}: could not read the error body: {source}"),
                500,
            )),
        }
    }
}

impl std::error::Error for BackendCause {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Message(_) => None,
            // Expose reqwest itself, not Arc's Error impl, which skips to its source.
            Self::Transport { source, .. } | Self::ErrorBody { source, .. } => {
                Some(source.as_ref())
            }
            Self::Probe(error) => Some(error.as_ref()),
            Self::Json { source, .. } => Some(source.as_ref()),
        }
    }
}

impl From<String> for BackendCause {
    fn from(message: String) -> Self {
        Self::Message(message)
    }
}

impl From<&str> for BackendCause {
    fn from(message: &str) -> Self {
        Self::Message(message.to_owned())
    }
}

/// Categorizes failures produced while selecting or calling a backend.
#[derive(Debug, Clone, thiserror::Error)]
pub enum BackendError {
    /// The backend cannot be used until required configuration is supplied.
    #[error("not configured: {0}")]
    NotConfigured(String),
    /// The request could not reach the backend.
    #[error("unreachable: {0}")]
    Unreachable(#[source] BackendCause),
    /// The backend request exceeded its time limit.
    #[error("timed out: {0}")]
    Timeout(#[source] BackendCause),
    /// The provider rejected the request because quota is unavailable.
    #[error("out of quota: {message}")]
    Quota {
        /// Provider explanation or the cause of an unreadable error body.
        #[source]
        message: BackendCause,
        /// Provider-supplied delay before retrying, if available.
        retry_after: Option<Duration>,
    },
    /// The provider rejected authentication credentials.
    #[error("authentication failed (HTTP {status}): {message}")]
    Auth {
        /// HTTP response status.
        status: u16,
        /// Provider explanation or the cause of an unreadable error body.
        #[source]
        message: BackendCause,
    },
    /// The provider failed while serving an otherwise valid request.
    #[error("server error (HTTP {status}): {message}")]
    Server {
        /// HTTP response status.
        status: u16,
        /// Provider explanation or the cause of an unreadable error body.
        #[source]
        message: BackendCause,
    },
    /// The requested model is unavailable from this provider.
    #[error("model `{0}` not found")]
    ModelMissing(String),
    /// The provider rejected the request for a client-side reason.
    #[error("request rejected (HTTP {status}): {message}")]
    Rejected {
        /// HTTP response status.
        status: u16,
        /// Provider explanation or the cause of an unreadable error body.
        #[source]
        message: BackendCause,
    },
    /// The response stream or payload could not be processed.
    #[error("stream error: {0}")]
    Stream(#[source] BackendCause),
}

impl BackendError {
    /// Reclassifies a failed host probe while preserving its original cause.
    #[must_use]
    pub fn into_unreachable(self) -> Self {
        BackendError::Unreachable(BackendCause::Probe(Box::new(self)))
    }

    /// Returns whether this error represents exhausted provider quota.
    #[must_use]
    pub fn is_quota(&self) -> bool {
        matches!(self, BackendError::Quota { .. })
    }

    /// A different provider may accept a parameter this provider rejected.
    #[must_use]
    pub fn is_unsupported_parameter(&self) -> bool {
        matches!(
            self,
            BackendError::Rejected { message: BackendCause::Message(message), .. }
                if message.to_ascii_lowercase().contains("unsupported parameter")
        )
    }

    /// "Unavailable": the provider cannot serve us right now for reasons that
    /// are not the request's fault.
    #[must_use]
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
    #[must_use]
    pub fn retry_once(&self) -> bool {
        matches!(self, BackendError::Server { .. } | BackendError::Timeout(_))
    }

    /// Counts towards opening the circuit breaker.
    #[must_use]
    pub fn trips_breaker(&self) -> bool {
        matches!(
            self,
            BackendError::Unreachable(_) | BackendError::Timeout(_) | BackendError::Server { .. }
        )
    }

    /// Returns the stable machine-readable category for this error.
    #[must_use]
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

/// Classifies a reqwest failure while retaining the original error as a source.
#[must_use]
pub fn from_reqwest(e: reqwest::Error, what: &str) -> BackendError {
    let timeout = e.is_timeout();
    let unreachable = e.is_connect() || e.is_request();
    let cause = BackendCause::Transport {
        context: what.to_owned(),
        source: Arc::new(e),
    };
    if timeout {
        BackendError::Timeout(cause)
    } else if unreachable {
        BackendError::Unreachable(cause)
    } else {
        BackendError::Stream(cause)
    }
}

/// Classifies a JSON parsing failure while retaining serde's error as a source.
#[must_use]
pub fn from_json(error: serde_json::Error, context: &str) -> BackendError {
    BackendError::Stream(BackendCause::Json {
        context: context.to_owned(),
        source: Arc::new(error),
    })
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
/// generous on purpose: a false positive only routes this request to another eligible provider.
#[must_use]
pub fn classify_http_error(status: u16, body: &str, retry_after: Option<Duration>) -> BackendError {
    let message = BackendCause::Message(error_message(body));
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
        404 if lower.contains("model") => BackendError::ModelMissing(error_message(body)),
        500..=599 => BackendError::Server { status, message },
        _ => BackendError::Rejected { status, message },
    }
}

/// Classifies an HTTP error response, retaining an unreadable body's cause without
/// replacing the response's status category with a transport category.
pub async fn read_http_error(
    response: reqwest::Response,
    what: &str,
    retry_after: Option<Duration>,
) -> BackendError {
    let status = response.status().as_u16();
    match response.text().await {
        Ok(body) => classify_http_error(status, &body, retry_after),
        Err(error) => {
            let message = BackendCause::ErrorBody {
                context: what.to_owned(),
                source: Arc::new(error),
            };
            match status {
                402 | 429 => BackendError::Quota {
                    message,
                    retry_after,
                },
                401 | 403 => BackendError::Auth { status, message },
                500..=599 => BackendError::Server { status, message },
                _ => BackendError::Rejected { status, message },
            }
        }
    }
}

/// Best-effort extraction of a human-readable message from the error bodies
/// of OpenAI, Anthropic, Gemini (sometimes a JSON array) and Ollama.
fn error_message(body: &str) -> String {
    let parsed: serde_json::Value = match serde_json::from_str(body) {
        Ok(value) => value,
        // Many error bodies are plain text or HTML: the body itself is the message.
        Err(_) => return truncate(body.trim(), 500),
    };
    let v = match parsed {
        serde_json::Value::Array(mut values) if !values.is_empty() => values.remove(0),
        other => other,
    };
    let msg = v
        .pointer("/error/message")
        .or_else(|| v.get("message"))
        .or_else(|| v.get("error").filter(|e| e.is_string()))
        .and_then(|m| m.as_str());
    truncate(msg.unwrap_or(body).trim(), 500)
}

/// Truncates text at a UTF-8 boundary and marks shortened output.
#[must_use]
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

/// Parses a numeric `Retry-After` header as a delay in seconds.
pub fn retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    // The header is advisory: a non-ASCII or HTTP-date value is treated as absent.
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
///
/// # Errors
/// Each yielded error reports a failure while reading the response stream.
pub fn lines<S>(body: S) -> impl Stream<Item = Result<String, BackendError>>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    async_stream::try_stream! {
        let mut buf: Vec<u8> = Vec::new();
        futures_util::pin_mut!(body);
        while let Some(next) = body.next().await {
            let chunk = next.map_err(|e| from_reqwest(e, "reading response"))?;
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
