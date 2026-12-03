#![deny(clippy::unwrap_used, clippy::expect_used)]
//! OpenAI's first-party Chat Completions API adapter. Kept separate from
//! [`super::compat`] so provider auth, endpoint, and future OpenAI-specific
//! behavior do not leak into third-party compatibility hosts.

use super::{BackendError, EventStream, from_reqwest, lines, read_http_error, retry_after};
use crate::backends::compat::{self, SseState};
use futures_util::StreamExt;
use serde_json::Value;

/// Stable identifier for the OpenAI backend.
pub const PROVIDER: &str = "openai";

fn rejects_tool_effort(message: &str) -> bool {
    message.contains("reasoning_effort") && message.contains("not supported")
}

/// Client for OpenAI's first-party Chat Completions endpoint.
pub struct Openai {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
}

impl Openai {
    /// Creates an OpenAI client for the endpoint and API key.
    #[must_use]
    pub fn new(client: reqwest::Client, base_url: &str, api_key: String) -> Self {
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
        }
    }

    /// Streams a Chat Completions request to OpenAI's first-party API.
    ///
    /// # Errors
    /// Returns an error if the request fails or the response is rejected.
    pub async fn chat(&self, body: Value) -> Result<EventStream, BackendError> {
        self.chat_ref(&body).await
    }

    /// OpenAI rejects function tools combined with a reasoning effort on Chat Completions for
    /// some models. The same request with `reasoning_effort: "none"` is the answer it asks for,
    /// so it is retried here, in place, instead of letting the cycle skip the model.
    pub(crate) async fn chat_ref(&self, body: &Value) -> Result<EventStream, BackendError> {
        match self.open(body).await {
            Err(BackendError::Rejected {
                status: 400,
                message,
            }) if body["reasoning_effort"]
                .as_str()
                .is_some_and(|effort| effort != "none")
                && rejects_tool_effort(&message.to_string()) =>
            {
                let mut retry = body.clone();
                retry["reasoning_effort"] = "none".into();
                self.open(&retry).await
            }
            other => other,
        }
    }

    async fn open(&self, body: &Value) -> Result<EventStream, BackendError> {
        let model = body["model"].as_str().unwrap_or("?");
        let what = format!("{} {model}", self.base_url);
        let response = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|error| from_reqwest(error, &what))?;
        let status = response.status().as_u16();
        if status >= 400 {
            let retry_after = retry_after(response.headers());
            return Err(read_http_error(response, &what, retry_after).await);
        }

        let mut stream = Box::pin(lines(response.bytes_stream()));
        Ok(Box::pin(async_stream::try_stream! {
            let mut state = SseState::default();
            let mut produced = false;
            while let Some(line) = stream.next().await {
                for event in compat::parse_sse_line(&line?, &mut state)? {
                    produced = true;
                    yield event;
                }
            }
            if !produced && !state.finished {
                Err(BackendError::Stream("empty response".into()))?;
            }
            for event in state.finish() {
                yield event;
            }
        }))
    }
}
