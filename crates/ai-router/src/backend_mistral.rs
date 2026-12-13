#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Mistral's native chat-completions endpoint. The wire format is compatible
//! with Chat Completions, but this adapter owns Mistral authentication and
//! transport rather than routing through the generic OpenAI-compatible backend.

use super::{BackendError, EventStream, from_reqwest, lines, read_http_error, retry_after};
use crate::backends::compat::{self, SseState};
use futures_util::StreamExt;
use serde_json::Value;

/// Stable identifier for the Mistral backend.
pub const PROVIDER: &str = "mistral";

/// Client for Mistral's native chat-completions endpoint.
pub struct Mistral {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
}

impl Mistral {
    /// Creates a Mistral client for the endpoint and API key.
    #[must_use]
    pub fn new(client: reqwest::Client, base_url: &str, api_key: String) -> Self {
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
        }
    }

    /// Sends a streaming request to Mistral's `/chat/completions` endpoint.
    ///
    /// # Errors
    /// Returns an error if the request fails or the response is rejected.
    pub async fn chat(&self, body: Value) -> Result<EventStream, BackendError> {
        self.chat_ref(&body).await
    }

    pub(crate) async fn chat_ref(&self, body: &Value) -> Result<EventStream, BackendError> {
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

    pub(crate) async fn batch_ref(&self, body: &Value) -> Result<EventStream, BackendError> {
        let model = body["model"].as_str().unwrap_or("?");
        let what = format!("{} {model} batch", self.base_url);
        let custom_id = format!("ai-router-{}", uuid::Uuid::new_v4());
        let mut request_body = body.clone();
        request_body["stream"] = false.into();
        let created = super::batch::json(
            self.client
                .post(format!("{}/batch/jobs", self.base_url))
                .bearer_auth(&self.api_key)
                .json(&serde_json::json!({
                    "model": model,
                    "endpoint": "/v1/chat/completions",
                    "requests": [{"custom_id": custom_id, "body": request_body}]
                })),
            &what,
        )
        .await?;
        let batch_id = created["id"]
            .as_str()
            .ok_or_else(|| BackendError::Stream("Mistral batch response omitted id".into()))?
            .to_owned();
        let client = self.client.clone();
        let base_url = self.base_url.clone();
        let key = self.api_key.clone();
        let result_id = custom_id;
        Ok(Box::pin(async_stream::try_stream! {
            let started = tokio::time::Instant::now();
            yield crate::openai::Event::Progress("Waiting for Mistral batch completion".into());
            loop {
                super::batch::check_deadline(started, "Mistral")?;
                let status = super::batch::json(
                    client.get(format!("{base_url}/batch/jobs/{batch_id}")).bearer_auth(&key),
                    &what,
                ).await?;
                match status["status"].as_str().unwrap_or("").to_ascii_uppercase().as_str() {
                    "SUCCESS" => {
                        let output_id = status["output_file"].as_str().ok_or_else(|| {
                            BackendError::Stream("Mistral completed batch omitted output_file".into())
                        })?;
                        let content = super::batch::text(
                            client.get(format!("{base_url}/files/{output_id}/content")).bearer_auth(&key),
                            &what,
                        ).await?;
                        let rows = super::batch::jsonl(&content)?;
                        let row = super::batch::row_for(&rows, &result_id)?;
                        if let Some(error) = super::batch::result_events_error(row) { Err(error)?; }
                        let response = &row["response"]["body"];
                        for event in compat::parse_completion_response(response)? { yield event; }
                        break;
                    }
                    "FAILED" | "TIMEOUT_EXCEEDED" | "CANCELLED" => {
                        Err(super::batch::failed_result(&status["errors"]))?;
                    }
                    _ => tokio::time::sleep(super::batch::POLL_INTERVAL).await,
                }
            }
        }))
    }
}
