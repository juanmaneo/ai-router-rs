#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Ollama native API: `/api/chat` (NDJSON stream), `/api/generate` (FIM),
//! `/api/tags`, `/api/ps`, `/api/show`. The native API is used instead of
//! Ollama's OpenAI shim because it accepts `num_ctx` and `keep_alive`.

use super::{
    BackendError, EventStream, ThinkSplitter, classify_http_error, from_json, from_reqwest, lines,
    read_http_error,
};
use crate::config::{BackendKind, ProviderDefinition, TierConfig};
use crate::debug;
use crate::ir::{Conversation, Role, ToolCall, new_tool_call_id, tool_arguments_object};
use crate::ollama_catalog::OllamaModelInfo;
use crate::openai::{Event, FinishReason, Params, render_tools};

use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use std::time::Duration;

const PROBE_TIMEOUT: Duration = Duration::from_secs(3);
/// Zed's fallback when Ollama does not report a model context length.
pub const DEFAULT_CONTEXT_LENGTH: u32 = 4096;

/// Model capabilities and request defaults reported by Ollama's `/api/show`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelDetails {
    /// Capabilities such as `tools`, `vision`, and `thinking`.
    pub capabilities: Vec<String>,
    /// Model context length, preferring a Modelfile `num_ctx` override.
    pub context_length: Option<u32>,
    /// Values and default accepted by the model's `think` control.
    pub thinking: Option<ThinkingDetails>,
}

/// Thinking values advertised by an Ollama model.
#[derive(Debug, Clone, PartialEq)]
pub struct ThinkingDetails {
    /// Boolean controls or named effort levels supported by the model.
    pub values: Vec<Value>,
    /// Model's configured default, if reported.
    pub default: Option<Value>,
}

/// Selects Ollama's `think` value using the same rules as Zed.
#[must_use]
pub fn think_value(
    details: &ModelDetails,
    configured: Option<bool>,
    effort: Option<&str>,
) -> Value {
    let advertises_thinking = details.capabilities.iter().any(|cap| cap == "thinking");
    let supports_thinking = advertises_thinking
        && details.thinking.as_ref().is_none_or(|thinking| {
            thinking.values.iter().any(|value| match value {
                Value::Bool(enabled) => *enabled,
                Value::String(level) => level != "none",
                _ => false,
            })
        });
    // Zed's LanguageModelRequest defaults `thinking_allowed` to false. In the
    // router, an explicit effort or `think: true` setting is the equivalent opt-in.
    if configured == Some(false) || !supports_thinking || configured.is_none() && effort.is_none() {
        return Value::Bool(false);
    }
    if let Some(requested_effort) = effort
        && details.thinking.as_ref().is_some_and(|thinking| {
            thinking
                .values
                .iter()
                .any(|value| value == requested_effort)
        })
    {
        return Value::String(requested_effort.to_owned());
    }
    if let Some(default @ Value::String(_)) = details
        .thinking
        .as_ref()
        .and_then(|thinking| thinking.default.as_ref())
    {
        return default.clone();
    }
    // Zed defaults thinking to enabled when the user allows it, even when the
    // model advertises a boolean default of false.
    Value::Bool(true)
}

fn parse_context_length(value: &Value) -> Option<u32> {
    value.as_u64().and_then(|n| u32::try_from(n).ok())
}

fn parse_num_ctx(parameters: &str) -> Option<u32> {
    parameters.lines().find_map(|line| {
        let (name, value) = line.split_once(char::is_whitespace)?;
        (name == "num_ctx")
            .then(|| value.trim().parse::<u32>().ok())
            .flatten()
    })
}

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
    /// Ollama's `think`; may be a boolean or a supported named effort.
    pub think: Option<Value>,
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

/// The `/api/generate` warm-up body: an empty prompt carrying the same runner
/// options a chat request would use, so the first real request does not reload
/// the model with a different context window. Pure; unit-tested.
#[must_use]
pub fn warm_body(
    model: &str,
    keep_alive: &str,
    num_gpu: Option<u32>,
    num_ctx: Option<u32>,
) -> Value {
    let mut body = json!({
        "model": model,
        "prompt": "",
        "stream": false,
        "keep_alive": keep_alive_value(keep_alive),
    });
    let mut options = Map::new();
    if let Some(gpu_layers) = num_gpu {
        options.insert("num_gpu".into(), gpu_layers.into());
    }
    if let Some(context) = num_ctx {
        options.insert("num_ctx".into(), context.into());
    }
    if !options.is_empty() {
        body["options"] = Value::Object(options);
    }
    body
}

/// The context window a warm-up request for `host` should use, resolved like a
/// chat request: serving tier, host's Ollama provider, model metadata, then Zed's
/// default. Matching chat options prevents startup warm-ups from using Ollama's
/// global default and forcing a runner reload on the first chat request.
#[must_use]
pub fn warm_num_ctx(
    tiers: &[TierConfig],
    definitions: &[ProviderDefinition],
    host: &str,
    model_context: Option<u32>,
) -> Option<u32> {
    tiers
        .iter()
        .filter(|tier| tier.backend == BackendKind::Ollama)
        .find(|tier| tier.hosts.is_empty() || tier.hosts.iter().any(|h| h == host))
        .and_then(|tier| tier.num_ctx)
        .or_else(|| {
            definitions
                .iter()
                .find(|definition| {
                    definition.backend == BackendKind::Ollama
                        && definition.hosts.iter().any(|configured| configured == host)
                })
                .and_then(|definition| definition.num_ctx)
        })
        .or(model_context)
        .or(Some(DEFAULT_CONTEXT_LENGTH))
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
            .map_err(|e| from_reqwest(e, &what))?;
        let status = r.status().as_u16();
        if status >= 400 {
            return Err(read_http_error(r, &what, None).await);
        }
        let body = r.text().await.map_err(|e| from_reqwest(e, &what))?;
        serde_json::from_str(&body).map_err(|error| from_json(error, &what))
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

    /// Capabilities and request defaults as reported by `/api/show`.
    ///
    /// # Errors
    /// Returns an error if the API request fails or the response is invalid.
    pub async fn model_details(&self, model: &str) -> Result<ModelDetails, BackendError> {
        let what = format!("ollama {}/api/show", self.base);
        let r = self
            .client
            .post(format!("{}/api/show", self.base))
            .timeout(PROBE_TIMEOUT)
            .json(&json!({"model": model}))
            .send()
            .await
            .map_err(|e| from_reqwest(e, &what))?;
        let status = r.status().as_u16();
        let body = r.text().await.map_err(|e| from_reqwest(e, &what))?;
        if status >= 400 {
            return Err(classify_http_error(status, &body, None));
        }
        let v: Value = serde_json::from_str(&body)
            .map_err(|error| from_json(error, "Ollama model details JSON"))?;
        let capabilities = v
            .get("capabilities")
            .and_then(Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .filter_map(|value| value.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let model_info = v.get("model_info");
        let architecture = model_info
            .and_then(|info| info.get("general.architecture"))
            .and_then(Value::as_str);
        let reported_context = model_info
            .zip(architecture)
            .and_then(|(info, arch)| info.get(format!("{arch}.context_length").as_str()))
            .and_then(parse_context_length);
        let context_length = v
            .get("parameters")
            .and_then(Value::as_str)
            .and_then(parse_num_ctx)
            .or(reported_context);
        let thinking = v
            .get("thinking")
            .and_then(Value::as_object)
            .map(|thinking| ThinkingDetails {
                values: thinking
                    .get("values")
                    .and_then(Value::as_array)
                    .map(|values| {
                        values
                            .iter()
                            .filter(|value| value.is_boolean() || value.is_string())
                            .cloned()
                            .collect()
                    })
                    .unwrap_or_default(),
                default: thinking
                    .get("default")
                    .filter(|value| value.is_boolean() || value.is_string())
                    .cloned(),
            });
        Ok(ModelDetails {
            capabilities,
            context_length,
            thinking,
        })
    }

    /// Capabilities as reported by the model (`completion`, `tools`,
    /// `thinking`, `insert`, `vision`, ...).
    ///
    /// # Errors
    /// Returns an error if the API request fails or the response is invalid.
    pub async fn capabilities(&self, model: &str) -> Result<Vec<String>, BackendError> {
        Ok(self.model_details(model).await?.capabilities)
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
            .map_err(|e| from_reqwest(e, &what))?;
        let status = r.status().as_u16();
        if status >= 400 {
            return Err(read_http_error(r, &what, None).await);
        }
        let mut state = StreamState {
            model: opts.model.to_owned(),
            ..StreamState::default()
        };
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
            .map_err(|e| from_reqwest(e, &what))?;
        let status = r.status().as_u16();
        let text = r.text().await.map_err(|e| from_reqwest(e, &what))?;
        if status >= 400 {
            return Err(classify_http_error(status, &text, None));
        }
        let v: Value = serde_json::from_str(&text)
            .map_err(|error| from_json(error, "Ollama generate response JSON"))?;
        if let Some(e) = v.get("error").and_then(Value::as_str) {
            return Err(BackendError::Stream(e.into()));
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

    /// Loads a model without generating. Returns once the host has read the request to
    /// completion, so the load has finished. `num_ctx` should match the chat requests'
    /// context window, so the model is not reloaded with a different runner configuration.
    ///
    /// # Errors
    /// Returns an error if the request fails, the host answers with an error status, or the
    /// response body cannot be read.
    pub async fn warm(
        &self,
        model: &str,
        keep_alive: &str,
        num_gpu: Option<u32>,
        num_ctx: Option<u32>,
    ) -> Result<(), BackendError> {
        let body = warm_body(model, keep_alive, num_gpu, num_ctx);
        let what = format!("ollama {} {model}", self.base);
        let r = self
            .client
            .post(format!("{}/api/generate", self.base))
            .json(&body)
            .send()
            .await
            .map_err(|e| from_reqwest(e, &what))?;
        let status = r.status().as_u16();
        let text = r.text().await.map_err(|e| from_reqwest(e, &what))?;
        if status >= 400 {
            return Err(classify_http_error(status, &text, None));
        }
        debug!("re-warmed {model} on {}", self.base);
        Ok(())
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
                    BackendError::Stream(
                        format!("Ollama /api/tags model at index {index} has no name").into(),
                    )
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
                    let args = tool_arguments_object(&c.arguments);
                    json!({"id": c.id, "function": {"name": c.name, "arguments": args}})
                })
                .collect();
            o.insert("tool_calls".into(), Value::Array(calls));
        }
        if let Some(id) = &m.tool_call_id
            && let Some(n) = names.get(id.as_str())
        {
            o.insert("tool_name".into(), (*n).into());
        }
        messages.push(Value::Object(o));
    }

    let mut options = Map::new();
    if let Some(n) = opts.num_ctx {
        options.insert("num_ctx".into(), n.into());
    }
    options.insert(
        "temperature".into(),
        opts.params.temperature.unwrap_or(1.0).into(),
    );
    if let Some(t) = opts.params.top_p {
        options.insert("top_p".into(), t.into());
    }
    if let Some(m) = opts.params.max_tokens {
        options.insert("num_predict".into(), m.into());
    }
    if !opts.params.stop.is_empty() {
        options.insert("stop".into(), json!(opts.params.stop));
    }

    let mut body = json!({
        "model": opts.model,
        "messages": messages,
        "stream": true,
        "keep_alive": -1
    });
    body["options"] = Value::Object(options);
    if let Some(k) = &opts.keep_alive {
        body["keep_alive"] = keep_alive_value(k);
    }
    if let Some(t) = &opts.think {
        body["think"] = t.clone();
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
    model: String,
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
    let mut v: Value =
        serde_json::from_str(trimmed).map_err(|error| from_json(error, "bad NDJSON line"))?;
    if let Some(e) = v.get("error") {
        return Err(BackendError::Stream(
            e.as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| e.to_string())
                .into(),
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
        let duration = |key: &str| v.get(key).and_then(Value::as_u64);
        if let (Some(load), Some(prompt_eval), Some(eval), Some(total)) = (
            duration("load_duration"),
            duration("prompt_eval_duration"),
            duration("eval_duration"),
            duration("total_duration"),
        ) {
            debug!(
                "ollama {} done: load {load}ns prompt_eval {prompt_eval}ns eval {eval}ns total {total}ns",
                st.model
            );
        }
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
