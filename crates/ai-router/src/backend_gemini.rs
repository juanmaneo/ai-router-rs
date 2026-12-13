#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Gemini's own API (`POST {base_url}/models/{model}:streamGenerateContent?alt=sse`),
//! for what its OpenAI-compatible endpoint cannot do:
//!
//! - Thoughts: `thinkingConfig.includeThoughts`, so thought summaries stream to the
//!   client as reasoning, with depth from provider or tier `thinking_level`.
//! - Thought signatures: each turn's parts, signatures included, are kept in
//!   [`Artifacts`] and sent back unchanged with that turn. A tool call Gemini did not
//!   sign (another model's, or one from before a restart) gets Google's documented
//!   validator-skip value instead.
//!
//! Prompt caching needs nothing here: Gemini caches implicitly and reports the tokens
//! it read from its cache as `cachedContentTokenCount`.

use super::{
    BackendError, EventStream, NativeOpts, classify_http_error, from_json, from_reqwest, lines,
    read_http_error, retry_after,
};
use crate::artifacts::{Artifacts, Finished};
use crate::config::Dialect;
use crate::ir::{Conversation, Message, Role, ToolCall, new_tool_call_id, tool_arguments_object};
use crate::openai::{Event, FinishReason, Params};
use crate::render::{self, GEMINI_UNSIGNED_CALL};
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::sync::Arc;

/// Stable identifier used to associate artifacts with Gemini.
pub const PROVIDER: &str = "gemini";

/// Client for Gemini's native generate-content API.
pub struct Gemini {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    opts: NativeOpts,
    artifacts: Arc<Artifacts>,
}

impl Gemini {
    /// Creates a Gemini client with provider options and artifact storage.
    pub fn new(
        client: reqwest::Client,
        base_url: &str,
        api_key: String,
        opts: NativeOpts,
        artifacts: Arc<Artifacts>,
    ) -> Gemini {
        Gemini {
            client,
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
            opts,
            artifacts,
        }
    }

    /// `conv` should carry this provider's artifacts ([`Artifacts::attach`]).
    ///
    /// # Errors
    /// Returns an error if the request is rejected or the response stream fails.
    pub async fn chat(
        &self,
        model: &str,
        conv: &Conversation,
        params: &Params,
    ) -> Result<EventStream, BackendError> {
        let body = request_body(conv, params, &self.opts);
        let what = format!("{} {model}", self.base_url);
        let r = self
            .client
            .post(format!(
                "{}/models/{model}:streamGenerateContent?alt=sse",
                self.base_url
            ))
            .header("x-goog-api-key", &self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| from_reqwest(e, &what))?;
        let status = r.status().as_u16();
        if status >= 400 {
            let ra = retry_after(r.headers());
            return Err(read_http_error(r, &what, ra).await);
        }
        let mut ls = Box::pin(lines(r.bytes_stream()));
        let (artifacts, before) = (
            Arc::clone(&self.artifacts),
            Artifacts::prefix_key(&conv.messages),
        );
        Ok(Box::pin(async_stream::try_stream! {
            let mut st = State::default();
            while let Some(line) = ls.next().await {
                for ev in parse_line(&line?, &mut st)? {
                    yield ev;
                }
            }
            if st.finish.is_none() {
                Err(BackendError::Stream("the stream ended without a finish reason".into()))?;
            }
            let stated = st.finish.unwrap_or(FinishReason::Stop);
            artifacts.record(PROVIDER, st.finished(before));
            yield Event::Usage {
                prompt_tokens: st.prompt_tokens,
                completion_tokens: st.output_tokens,
            };
            let reason = if st.call_ids.is_empty() { stated } else { FinishReason::ToolCalls };
            yield Event::Done(reason);
        }))
    }

    pub(crate) async fn batch(
        &self,
        model: &str,
        conv: &Conversation,
        params: &Params,
    ) -> Result<EventStream, BackendError> {
        let body = request_body(conv, params, &self.opts);
        let what = format!("{} {model} batch", self.base_url);
        let custom_id = format!("ai-router-{}", uuid::Uuid::new_v4());
        let created = super::batch::json(
            self.client
                .post(format!(
                    "{}/models/{model}:batchGenerateContent",
                    self.base_url
                ))
                .header("x-goog-api-key", &self.api_key)
                .json(&json!({"batch": {
                    "displayName": custom_id,
                    "inputConfig": {"requests": {"requests": [{
                        "request": body,
                        "metadata": {"key": custom_id}
                    }]}}
                }})),
            &what,
        )
        .await?;
        let resource = created["name"]
            .as_str()
            .ok_or_else(|| BackendError::Stream("Gemini batch response omitted name".into()))?;
        let resource_path = if resource.starts_with("batches/") {
            resource.to_owned()
        } else {
            format!("batches/{resource}")
        };
        let client = self.client.clone();
        let base_url = self.base_url.clone();
        let key = self.api_key.clone();
        let result_id = custom_id;
        let artifacts = Arc::clone(&self.artifacts);
        let before = Artifacts::prefix_key(&conv.messages);
        Ok(Box::pin(async_stream::try_stream! {
            let started = tokio::time::Instant::now();
            yield Event::Progress("Waiting for Gemini batch completion".into());
            loop {
                super::batch::check_deadline(started, "Gemini")?;
                let status = super::batch::json(
                    client.get(format!("{base_url}/{resource_path}")).header("x-goog-api-key", &key),
                    &what,
                ).await?;
                if status["done"] == true {
                    let state_name = status["metadata"]["state"].as_str().unwrap_or("");
                    if matches!(state_name, "BATCH_STATE_FAILED" | "BATCH_STATE_CANCELLED" | "BATCH_STATE_EXPIRED") {
                        Err(super::batch::failed_result(&status["error"]))?;
                    }
                    let rows = status.pointer("/response/output/inlinedResponses/inlinedResponses")
                        .and_then(Value::as_array).ok_or_else(|| {
                            BackendError::Stream("Gemini completed inline batch omitted responses".into())
                        })?;
                    let row = rows.iter().find(|item| {
                        item["metadata"]["key"].as_str() == Some(&result_id)
                    }).ok_or_else(|| BackendError::Stream(format!("Gemini batch result `{result_id}` was missing").into()))?;
                    if !row["error"].is_null() {
                        Err(super::batch::failed_result(&row["error"]))?;
                    }
                    let response = &row["response"];
                    let mut state = State::default();
                    let events = parse_line(&format!("data: {response}"), &mut state)?;
                    let reason = state.finish.ok_or_else(|| {
                        BackendError::Stream("Gemini batch response omitted finish reason".into())
                    })?;
                    artifacts.record(PROVIDER, state.finished(before));
                    for event in events { yield event; }
                    yield Event::Usage {
                        prompt_tokens: state.prompt_tokens,
                        completion_tokens: state.output_tokens,
                    };
                    let finish = if state.call_ids.is_empty() { reason } else { FinishReason::ToolCalls };
                    yield Event::Done(finish);
                    break;
                }
                tokio::time::sleep(super::batch::POLL_INTERVAL).await;
            }
        }))
    }
}

/// The full request body. Pure.
pub fn request_body(conv: &Conversation, params: &Params, opts: &NativeOpts) -> Value {
    let shaped = render::conversation_for(Dialect::Gemini, conv);
    let mut names: HashMap<&str, &str> = HashMap::new();
    let mut system = None;
    let mut contents: Vec<Value> = Vec::new();
    for m in &shaped.messages {
        let (role, parts) = match m.role {
            Role::System => {
                system = Some(json!({"parts": [{"text": m.text}]}));
                continue;
            }
            Role::User => ("user", user_parts(m)),
            Role::Tool => {
                let name = m
                    .tool_call_id
                    .as_deref()
                    .and_then(|id| names.get(id).copied())
                    .unwrap_or_default();
                let response = tool_response(&m.text);
                (
                    "user",
                    vec![json!({"functionResponse": {"name": name, "response": response}})],
                )
            }
            Role::Assistant => {
                for c in &m.tool_calls {
                    names.insert(&c.id, &c.name);
                }
                ("model", model_parts(m))
            }
        };
        // all responses to one turn's calls, and the user text after them, form one turn
        append_turn_parts(&mut contents, role, parts);
    }
    let mut body = Map::new();
    body.insert("contents".into(), Value::Array(contents));
    if let Some(s) = system {
        body.insert("systemInstruction".into(), s);
    }
    let mut generation = Map::new();
    if let Some(m) = params.max_tokens.or(opts.max_tokens.map(u64::from)) {
        generation.insert("maxOutputTokens".into(), m.into());
    }
    if let Some(t) = params.temperature {
        generation.insert("temperature".into(), t.into());
    }
    if let Some(t) = params.top_p {
        generation.insert("topP".into(), t.into());
    }
    if !params.stop.is_empty() {
        generation.insert("stopSequences".into(), json!(params.stop));
    }
    let mut thinking = json!({"includeThoughts": true});
    let selected_level = opts.effort.as_deref().or(opts.thinking_level.as_deref());
    if let Some(level) = selected_level {
        let supported_level = if level == "xhigh" { "high" } else { level };
        thinking["thinkingLevel"] = json!(supported_level);
    }
    generation.insert("thinkingConfig".into(), thinking);
    body.insert("generationConfig".into(), Value::Object(generation));
    if !shaped.tools.is_empty() {
        let default_schema = json!({"type": "object"});
        let declarations: Vec<Value> = shaped
            .tools
            .iter()
            .map(|t| {
                let mut d = json!({
                    "name": t.name,
                    "parametersJsonSchema": t.parameters.as_ref().unwrap_or(&default_schema),
                });
                if let Some(desc) = &t.description {
                    d["description"] = json!(desc);
                }
                d
            })
            .collect();
        body.insert(
            "tools".into(),
            json!([{"functionDeclarations": declarations}]),
        );
        if let Some(c) = params.tool_choice.as_ref().and_then(tool_config) {
            body.insert("toolConfig".into(), c);
        }
    }
    Value::Object(body)
}

/// OpenAI's `tool_choice` in Gemini's terms. `auto` is the default, so it is not sent.
fn tool_config(v: &Value) -> Option<Value> {
    let mode = |m: &str| json!({"functionCallingConfig": {"mode": m}});
    match v.as_str() {
        Some("none") => Some(mode("NONE")),
        Some("required") => Some(mode("ANY")),
        Some(_) => None,
        None => v.pointer("/function/name").map(
            |n| json!({"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [n]}}),
        ),
    }
}

/// A tool result must be an object: JSON objects go as they are, anything else is wrapped.
fn tool_response(text: &str) -> Value {
    match serde_json::from_str::<Value>(text) {
        Ok(v @ Value::Object(_)) => v,
        _ => json!({"result": text}),
    }
}

fn user_parts(m: &Message) -> Vec<Value> {
    let mut parts = Vec::new();
    if !m.text.trim().is_empty() {
        parts.push(json!({"text": m.text}));
    }
    for i in &m.images {
        // only inline data can be sent; a link becomes text
        parts.push(
            match i
                .url
                .strip_prefix("data:")
                .and_then(|u| u.split_once(";base64,"))
            {
                Some((mime, data)) => json!({"inlineData": {"mimeType": mime, "data": data}}),
                None => json!({"text": format!("[image: {}]", i.url)}),
            },
        );
    }
    if parts.is_empty() {
        parts.push(json!({"text": "(empty)"}));
    }
    parts
}

fn append_turn_parts(contents: &mut Vec<Value>, role: &str, parts: Vec<Value>) {
    match contents
        .last_mut()
        .filter(|last| last["role"] == role)
        .and_then(|last| last["parts"].as_array_mut())
    {
        Some(existing) => existing.extend(parts),
        None => contents.push(json!({"role": role, "parts": parts})),
    }
}

fn model_parts(m: &Message) -> Vec<Value> {
    if let Some(turn) = m.artifact.as_ref().filter(|t| t.provider == PROVIDER) {
        return turn.blocks.clone();
    }
    let mut parts = Vec::new();
    if !m.text.is_empty() {
        parts.push(json!({"text": m.text}));
    }
    for (i, c) in m.tool_calls.iter().enumerate() {
        let args = tool_arguments_object(&c.arguments);
        let mut part = json!({"functionCall": {"name": c.name, "args": args}});
        // Gemini 3 rejects unsigned calls in the history; as in its own answers, only
        // the first call of a turn carries the signature
        if i == 0 {
            part["thoughtSignature"] = json!(GEMINI_UNSIGNED_CALL);
        }
        parts.push(part);
    }
    parts
}

/// Accumulates parts and usage across Gemini response chunks.
#[derive(Default)]
pub struct State {
    /// The turn's parts as they will be sent back; consecutive plain text merged.
    parts: Vec<Value>,
    call_ids: Vec<String>,
    text: String,
    prompt_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    finish: Option<FinishReason>,
}

impl State {
    /// Text without a signature can be merged with the text before it.
    fn plain(p: &Value) -> bool {
        p.get("text").is_some() && p.get("thoughtSignature").is_none()
    }

    fn push_part(&mut self, p: Value) {
        match self.parts.last_mut() {
            Some(last)
                if State::plain(last)
                    && State::plain(&p)
                    && last.get("thought") == p.get("thought") =>
            {
                append_text(last, p["text"].as_str().unwrap_or(""));
            }
            _ => self.parts.push(p),
        }
    }

    /// The finished turn. Its parts are kept only when they carry a signature: without
    /// one the plain rendering is the same.
    fn finished(&mut self, before: crate::cache::Key) -> Finished<'_> {
        let signed = self
            .parts
            .iter()
            .any(|p| p.get("thoughtSignature").is_some());
        let blocks = if signed {
            Some(std::mem::take(&mut self.parts))
        } else {
            None
        };
        Finished {
            before,
            call_ids: &self.call_ids,
            text: &self.text,
            blocks,
            cache_read: self.cached_tokens,
            cache_written: 0,
        }
    }
}

fn append_text(part: &mut Value, more: &str) {
    let mut s = part["text"].as_str().unwrap_or("").to_owned();
    s.push_str(more);
    part["text"] = json!(s);
}

/// One SSE line -> events. `Usage` and `Done` come at the end of the stream.
///
/// # Errors
/// Returns an error when the line contains invalid JSON or a provider error.
pub fn parse_line(line: &str, st: &mut State) -> Result<Vec<Event>, BackendError> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(vec![]);
    };
    let mut v: Value =
        serde_json::from_str(data.trim()).map_err(|error| from_json(error, "bad SSE data"))?;
    if let Some(e) = v.get("error") {
        // An out-of-range provider code cannot identify an HTTP response class.
        let status = e
            .get("code")
            .and_then(Value::as_u64)
            .and_then(|c| u16::try_from(c).ok())
            .filter(|c| (400..=599).contains(c))
            .unwrap_or(500);
        return Err(classify_http_error(status, &v.to_string(), None));
    }
    let finish = v["candidates"][0]["finishReason"]
        .as_str()
        .map(str::to_owned);
    let usage = v.get("usageMetadata").map(|usage| {
        let number = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
        (
            number("promptTokenCount"),
            number("candidatesTokenCount") + number("thoughtsTokenCount"),
            number("cachedContentTokenCount"),
        )
    });
    let parts = v
        .pointer_mut("/candidates/0/content/parts")
        .and_then(Value::as_array_mut)
        .map(std::mem::take)
        .unwrap_or_default();
    let mut out = Vec::new();
    for p in parts {
        if let Some(call) = p.get("functionCall") {
            let id = new_tool_call_id();
            let arguments = call
                .get("args")
                .filter(|args| args.is_object())
                .map(Value::to_string)
                .unwrap_or_else(|| "{}".to_owned());
            out.push(Event::ToolCall(ToolCall {
                id: id.clone(),
                name: call["name"].as_str().unwrap_or("").to_owned(),
                arguments,
            }));
            st.call_ids.push(id);
            st.parts.push(p);
            continue;
        }
        let text = p["text"].as_str().unwrap_or("");
        if !text.is_empty() {
            if p["thought"] == true {
                out.push(Event::Reasoning(text.to_owned()));
            } else {
                st.text.push_str(text);
                out.push(Event::Text(text.to_owned()));
            }
        }
        st.push_part(p);
    }
    if let Some(reason) = finish {
        st.finish = Some(match reason.as_str() {
            "MAX_TOKENS" => FinishReason::Length,
            "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" => {
                FinishReason::ContentFilter
            }
            _ => FinishReason::Stop,
        });
    }
    if let Some((prompt, completion, cached)) = usage {
        st.prompt_tokens = prompt;
        st.output_tokens = completion;
        st.cached_tokens = cached;
    }
    Ok(out)
}
