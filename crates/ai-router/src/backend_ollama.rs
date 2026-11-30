#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Ollama native API: `/api/chat` (NDJSON stream), `/api/generate` (FIM),
//! `/api/tags`, `/api/ps`, `/api/show`. The native API is used instead of
//! Ollama's OpenAI shim because it accepts `num_ctx` and `keep_alive`.

use super::{
    BackendError, EventStream, ThinkSplitter, classify_http_error, from_reqwest, lines,
    read_error_body,
};
use crate::ir::{Conversation, Role, ToolCall, new_tool_call_id};
use crate::ollama_catalog::OllamaModelInfo;
use crate::openai::{Event, FinishReason, Params, render_tools};
use crate::{debug, warn};
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use std::time::Duration;

const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// Client for Ollama's native HTTP API.
#[derive(Clone)]
pub struct Ollama {
    client: reqwest::Client,
    base: String,
}

/// Request controls for an Ollama chat completion.
#[derive(Debug, Clone)]
pub struct ChatOptions<'a> {
    /// Model identifier to request.
    pub model: &'a str,
    /// Context-window size override, when configured.
    pub num_ctx: Option<u32>,
    /// Model residency duration after the request, when configured.
    pub keep_alive: Option<&'a str>,
    /// Ollama's `think`; sent only when set (the caller checks the capability).
    pub think: Option<bool>,
    /// Sampling and output controls for the request.
    pub params: &'a Params,
    /// Send the conversation's tool definitions (false for internal stages).
    pub with_tools: bool,
}

/// Ollama's own tag form: `name` -> `name:latest`.
#[must_use]
pub fn normalize_model(name: &str) -> String {
    let last = name.rsplit('/').next().unwrap_or(name);
    if last.contains(':') {
        name.to_owned()
    } else {
        format!("{name}:latest")
    }
}

/// `keep_alive` as Ollama wants it: a bare integer must be a JSON number
/// (`"-1"` as a string is rejected by Go's duration parser).
#[must_use]
pub fn keep_alive_value(s: &str) -> Value {
    match s.trim().parse::<i64>() {
        Ok(n) => json!(n),
        // Not an integer: a Go duration such as `5m`, which Ollama takes as a string.
        Err(_) => json!(s.trim()),
    }
}

impl Ollama {
    /// Creates an Ollama client, removing trailing slashes from its base URL.
    #[must_use]
    pub fn new(client: reqwest::Client, base: &str) -> Self {
        Ollama {
            client,
            base: base.trim_end_matches('/').to_owned(),
        }
    }

    async fn get_json(&self, path: &str) -> Result<Value, BackendError> {
        let what = format!("ollama {}{path}", self.base);
        let r = self
            .client
            .get(format!("{}{path}", self.base))
            .timeout(PROBE_TIMEOUT)
            .send()
            .await
            .map_err(|e| from_reqwest(&e, &what))?;
        let status = r.status().as_u16();
        if status >= 400 {
            let body = read_error_body(r, &what).await;
            return Err(classify_http_error(status, &body, None));
        }
        let body = r.text().await.map_err(|e| from_reqwest(&e, &what))?;
        serde_json::from_str(&body).map_err(|e| BackendError::Stream(format!("{what}: {e}")))
    }

    /// Models present on the host (health check).
    ///
    /// # Errors
    /// Returns an error if the API request or response cannot be processed.
    pub async fn tags(&self) -> Result<Vec<String>, BackendError> {
        Ok(model_names(&self.get_json("/api/tags").await?))
    }

    /// Installed model identity and size for persistent ranking.
    ///
    /// # Errors
    /// Returns an error if the API response is invalid or a model entry has no name.
    pub async fn model_catalog(&self) -> Result<Vec<OllamaModelInfo>, BackendError> {
        model_catalog(&self.get_json("/api/tags").await?)
    }

    /// Models currently loaded in memory (warm).
    ///
    /// # Errors
    /// Returns an error if the API request or response cannot be processed.
    pub async fn loaded(&self) -> Result<Vec<String>, BackendError> {
        Ok(model_names(&self.get_json("/api/ps").await?))
    }

    /// Capabilities as reported by the model (`completion`, `tools`,
    /// `thinking`, `insert`, `vision`, ...).
    ///
    /// # Errors
    /// Returns an error if the API request fails or the response is invalid.
    pub async fn capabilities(&self, model: &str) -> Result<Vec<String>, BackendError> {
        let what = format!("ollama {}/api/show", self.base);
        let r = self
            .client
            .post(format!("{}/api/show", self.base))
            .timeout(PROBE_TIMEOUT)
            .json(&json!({"model": model}))
            .send()
            .await
            .map_err(|e| from_reqwest(&e, &what))?;
        let status = r.status().as_u16();
        let body = r.text().await.map_err(|e| from_reqwest(&e, &what))?;
        if status >= 400 {
            return Err(classify_http_error(status, &body, None));
        }
        let v: Value =
            serde_json::from_str(&body).map_err(|e| BackendError::Stream(e.to_string()))?;
        Ok(v.get("capabilities")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|c| c.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default())
    }

    /// Sends a streaming chat request.
    ///
    /// # Errors
    /// Returns an error if the request is rejected or the stream cannot be read.
    pub async fn chat(
        &self,
        conv: &Conversation,
        opts: &ChatOptions<'_>,
    ) -> Result<EventStream, BackendError> {
        let body = chat_body(conv, opts);
        let what = format!("ollama {} {}", self.base, opts.model);
        let r = self
            .client
            .post(format!("{}/api/chat", self.base))
            .json(&body)
            .send()
            .await
            .map_err(|e| from_reqwest(&e, &what))?;
        let status = r.status().as_u16();
        if status >= 400 {
            let error_body = read_error_body(r, &what).await;
            return Err(classify_http_error(status, &error_body, None));
        }
        let mut state = StreamState::default();
        let mut ls = Box::pin(lines(r.bytes_stream()));
        Ok(Box::pin(async_stream::try_stream! {
            let mut produced = false;
            while let Some(line) = ls.next().await {
                for ev in parse_line(&line?, &mut state)? {
                    produced = true;
                    yield ev;
                }
            }
            // Nothing at all came back: a failure to fall back from, not an empty answer.
            if !produced {
                Err(BackendError::Stream("empty response".into()))?;
            }
            for ev in state.finish() {
                yield ev;
            }
        }))
    }

    /// Fill-in-the-middle generation (non-streaming). The model's template
    /// arranges `prompt` and `suffix` (e.g. Mellum: suffix first).
    ///
    /// # Errors
    /// Returns an error if generation fails or the response cannot be processed.
    pub async fn generate_fim(
        &self,
        model: &str,
        prefix: &str,
        suffix: &str,
        options: Value,
        keep_alive: Option<&str>,
        timeout: Duration,
    ) -> Result<(String, FinishReason), BackendError> {
        let mut body = json!({
            "model": model, "prompt": prefix, "suffix": suffix, "stream": false, "options": options,
        });
        if let Some(k) = keep_alive {
            body["keep_alive"] = keep_alive_value(k);
        }
        let what = format!("ollama {} {model}", self.base);
        let r = self
            .client
            .post(format!("{}/api/generate", self.base))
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
        if let Some(e) = v.get("error").and_then(Value::as_str) {
            return Err(BackendError::Stream(e.to_owned()));
        }
        let finish = match v.get("done_reason").and_then(Value::as_str) {
            Some("length") => FinishReason::Length,
            _ => FinishReason::Stop,
        };
        Ok((
            v.get("response")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            finish,
        ))
    }

    /// Loads a model without generating. Errors are only logged.
    pub async fn warm(&self, model: &str, keep_alive: &str, num_gpu: Option<u32>) {
        let mut body = json!({
            "model": model,
            "prompt": "",
            "stream": false,
            "keep_alive": keep_alive_value(keep_alive),
        });
        if let Some(gpu_layers) = num_gpu {
            body["options"] = json!({"num_gpu": gpu_layers});
        }
        match self
            .client
            .post(format!("{}/api/generate", self.base))
            .json(&body)
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => match r.bytes().await {
                Ok(_) => debug!("re-warmed {model} on {}", self.base),
                // Preloading is best-effort; the real request reports a body-read failure.
                Err(e) => warn!(
                    "re-warm of {model} on {} failed while reading response: {e}",
                    self.base
                ),
            },
            Ok(r) => warn!("re-warm of {model} failed: HTTP {}", r.status()),
            Err(e) => warn!("re-warm of {model} failed: {e}"),
        }
    }
}

fn model_catalog(v: &Value) -> Result<Vec<OllamaModelInfo>, BackendError> {
    let models = v.get("models").and_then(Value::as_array).ok_or_else(|| {
        BackendError::Stream("Ollama /api/tags response has no models array".into())
    })?;
    models
        .iter()
        .enumerate()
        .map(|(index, model)| {
            let name = model
                .get("name")
                .or_else(|| model.get("model"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    BackendError::Stream(format!(
                        "Ollama /api/tags model at index {index} has no name"
                    ))
                })?
                .to_owned();
            Ok(OllamaModelInfo {
                name,
                digest: model
                    .get("digest")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                size: model
                    .get("size")
                    .and_then(Value::as_u64)
                    .unwrap_or_default(),
            })
        })
        .collect()
}

fn model_names(v: &Value) -> Vec<String> {
    v.get("models")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|m| {
                    m.get("name")
                        .or_else(|| m.get("model"))
                        .and_then(Value::as_str)
                })
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// IR -> `/api/chat` body. Pure; unit-tested.
#[must_use]
pub fn chat_body(conv: &Conversation, opts: &ChatOptions<'_>) -> Value {
    let mut names = std::collections::HashMap::<&str, &str>::new();
    let mut messages = Vec::with_capacity(conv.messages.len());
    for m in &conv.messages {
        let role = match m.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        let mut o = Map::new();
        o.insert("role".into(), role.into());
        o.insert("content".into(), m.text.clone().into());
        let images: Vec<Value> = m
            .images
            .iter()
            .filter_map(|i| {
                i.url
                    .split_once(";base64,")
                    .map(|(_, b64)| Value::from(b64))
            })
            .collect();
        if !images.is_empty() {
            o.insert("images".into(), Value::Array(images));
        }
        if !m.tool_calls.is_empty() {
            let calls: Vec<Value> = m
                .tool_calls
                .iter()
                .map(|c| {
                    names.insert(c.id.as_str(), c.name.as_str());
                    let args: Value =
                        serde_json::from_str(&c.arguments).unwrap_or_else(|_| json!({}));
                    json!({"id": c.id, "function": {"name": c.name, "arguments": args}})
                })
                .collect();
            o.insert("tool_calls".into(), Value::Array(calls));
        }
        if let Some(id) = &m.tool_call_id {
            o.insert("tool_call_id".into(), id.clone().into());
            if let Some(n) = names.get(id.as_str()) {
                o.insert("tool_name".into(), (*n).into());
            }
        }
        messages.push(Value::Object(o));
    }

    let mut options = Map::new();
    if let Some(n) = opts.num_ctx {
        options.insert("num_ctx".into(), n.into());
    }
    if let Some(t) = opts.params.temperature {
        options.insert("temperature".into(), t.into());
    }
    if let Some(t) = opts.params.top_p {
        options.insert("top_p".into(), t.into());
    }
    if let Some(m) = opts.params.max_tokens {
        options.insert("num_predict".into(), m.into());
    }
    if !opts.params.stop.is_empty() {
        options.insert("stop".into(), json!(opts.params.stop));
    }

    let mut body = json!({"model": opts.model, "messages": messages, "stream": true});
    if !options.is_empty() {
        body["options"] = Value::Object(options);
    }
    if let Some(k) = &opts.keep_alive {
        body["keep_alive"] = keep_alive_value(k);
    }
    if let Some(t) = opts.think {
        body["think"] = json!(t);
    }
    if opts.with_tools && !conv.tools.is_empty() {
        body["tools"] = Value::Array(render_tools(conv));
    }
    body
}

/// Tracks stream metadata that is needed to finish an Ollama response.
#[derive(Default)]
pub struct StreamState {
    think: ThinkSplitter,
    saw_tool_call: bool,
    done: bool,
}

impl StreamState {
    fn finish(&mut self) -> Vec<Event> {
        let mut out = self.think.finish();
        if !self.done {
            // stream ended without `done: true`: report it like a cut-off
            out.push(Event::Done(FinishReason::Length));
        }
        out
    }
}

/// One NDJSON line -> events. Pure; unit-tested.
///
/// # Errors
/// Returns an error for malformed JSON or an Ollama stream error.
pub fn parse_line(line: &str, st: &mut StreamState) -> Result<Vec<Event>, BackendError> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(vec![]);
    }
    let mut v: Value = serde_json::from_str(trimmed)
        .map_err(|e| BackendError::Stream(format!("bad NDJSON line: {e}")))?;
    if let Some(e) = v.get("error") {
        return Err(BackendError::Stream(
            e.as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| e.to_string()),
        ));
    }
    let mut out = Vec::new();
    if let Some(msg) = v.get_mut("message") {
        if let Some(t) = msg
            .get("thinking")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
        {
            out.push(Event::Reasoning(t.to_owned()));
        }
        if let Some(t) = msg
            .get("content")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
        {
            out.extend(st.think.push(t));
        }
        if let Some(calls) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for slot in calls {
                let Value::Object(mut call) = std::mem::take(slot) else {
                    continue;
                };
                let mut function = match call.remove("function") {
                    Some(Value::Object(function)) => function,
                    Some(_) => continue,
                    None => call,
                };
                let Some(Value::String(name)) = function.remove("name") else {
                    continue;
                };
                let arguments = match function.remove("arguments") {
                    Some(Value::String(arguments)) => arguments,
                    Some(value) if !value.is_null() => value.to_string(),
                    _ => "{}".into(),
                };
                st.saw_tool_call = true;
                out.push(Event::ToolCall(ToolCall {
                    id: new_tool_call_id(),
                    name,
                    arguments,
                }));
            }
        }
    }
    if v.get("done").and_then(Value::as_bool) == Some(true) {
        st.done = true;
        out.extend(st.think.finish());
        let prompt = v
            .get("prompt_eval_count")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let completion = v.get("eval_count").and_then(Value::as_u64).unwrap_or(0);
        out.push(Event::Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
        });
        let reason = if st.saw_tool_call {
            FinishReason::ToolCalls
        } else if v.get("done_reason").and_then(Value::as_str) == Some("length") {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        out.push(Event::Done(reason));
    }
    Ok(out)
}

#[cfg(test)]
#[path = "../tests/unit_backend_ollama.rs"]
mod tests;
