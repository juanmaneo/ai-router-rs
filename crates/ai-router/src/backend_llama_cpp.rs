#![deny(clippy::unwrap_used, clippy::expect_used)]
//! llama.cpp's `llama-server`, for autocomplete. Its `/completion` endpoint takes a raw
//! prompt, so the fill-in-the-middle markers are written here in the layout Mellum was
//! trained with: suffix first, then the prefix, then the middle marker. That is also the
//! layout of Ollama's template for the model.

use super::{BackendError, classify_http_error, from_reqwest};
use crate::openai::FinishReason;
use serde_json::{Map, Value, json};
use std::time::Duration;

/// Client for llama-server's completion endpoint.
#[derive(Clone)]
pub struct LlamaCpp {
    client: reqwest::Client,
    base: String,
}

/// Mellum's fill-in-the-middle prompt: the suffix, then the prefix, then the marker.
#[must_use]
pub fn fim_prompt(prefix: &str, suffix: &str) -> String {
    format!("<fim_suffix>{suffix}<fim_prefix>{prefix}<fim_middle>")
}

impl LlamaCpp {
    /// Creates a llama-server client, trimming trailing slashes from its base URL.
    #[must_use]
    pub fn new(client: reqwest::Client, base: &str) -> Self {
        LlamaCpp {
            client,
            base: base.trim_end_matches('/').to_owned(),
        }
    }

    /// Non-streaming `POST /completion`. `options` use llama-server's names (`n_predict`,
    /// `temperature`, `top_p`, `stop`). Returns the text and why generation stopped.
    ///
    /// # Errors
    /// Returns an error if the request fails or the response cannot be parsed.
    pub async fn complete(
        &self,
        prompt: &str,
        options: Map<String, Value>,
        timeout: Duration,
    ) -> Result<(String, FinishReason), BackendError> {
        let mut body = Value::Object(options);
        body["prompt"] = json!(prompt);
        body["stream"] = json!(false);
        let what = format!("llama.cpp {}", self.base);
        let r = self
            .client
            .post(format!("{}/completion", self.base))
            .timeout(timeout)
            .json(&body)
            .send()
            .await
            .map_err(|e| from_reqwest(&e, &what))?;
        let status = r.status().as_u16();
        let text = r.text().await.map_err(|e| from_reqwest(&e, &what))?;
        if status >= 400 {
            return Err(classify_http_error(status, &text, None));
        }
        let v: Value =
            serde_json::from_str(&text).map_err(|e| BackendError::Stream(e.to_string()))?;
        let finish = match v.get("stop_type").and_then(Value::as_str) {
            Some("limit") => FinishReason::Length,
            _ => FinishReason::Stop,
        };
        Ok((
            v.get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            finish,
        ))
    }
}

#[cfg(test)]
#[path = "../tests/unit_backend_llama_cpp.rs"]
mod tests;
