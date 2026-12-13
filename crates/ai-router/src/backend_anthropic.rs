#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Anthropic's own Messages API (`POST {base_url}/messages`, streamed), for what its
//! OpenAI-compatible endpoint cannot do:
//!
//! - Thinking: `thinking: {type: "adaptive", display: "summarized"}`, so summaries
//!   stream to the client as reasoning, with depth from provider or tier `effort`.
//! - Thinking blocks back in tool loops: each turn's blocks, signatures included, are
//!   kept in [`Artifacts`] and sent back unchanged with that turn.
//! - Prompt caching: one top-level `cache_control`, which Anthropic moves to the last
//!   cacheable block, so a growing thread reads its earlier prefix from the cache.
//!
//! `temperature` and `top_p` are not sent: Claude 5 models reject any non-default value.

use super::{
    BackendError, EventStream, NativeOpts, classify_http_error, from_json, from_reqwest, lines,
    read_http_error, retry_after,
};
use crate::artifacts::{Artifacts, Finished};
use crate::config::{Dialect, PromptCache};
use crate::ir::{
    Conversation, Image, Message, Role, ToolCall, new_tool_call_id, tool_arguments_object,
};
use crate::openai::{Event, FinishReason, Params};
use crate::render;
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use std::sync::Arc;

/// Stable identifier used to associate artifacts with Anthropic.
pub const PROVIDER: &str = "anthropic";
const VERSION: &str = "2023-06-01";
/// Output limit when neither the request nor provider/tier config sets one. Thinking counts toward it.
const DEFAULT_MAX_TOKENS: u64 = 16_384;

/// Client for Anthropic's native Messages API.
pub struct Anthropic {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    opts: NativeOpts,
    artifacts: Arc<Artifacts>,
}

impl Anthropic {
    /// Creates an Anthropic client with provider options and artifact storage.
    pub fn new(
        client: reqwest::Client,
        base_url: &str,
        api_key: String,
        opts: NativeOpts,
        artifacts: Arc<Artifacts>,
    ) -> Anthropic {
        Anthropic {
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
        let body = request_body(model, conv, params, &self.opts);
        let what = format!("{} {model}", self.base_url);
        let r = self
            .client
            .post(format!("{}/messages", self.base_url))
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", VERSION)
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
                let events = parse_line(&line?, &mut st)?;
                if st.stopped {
                    // before `Done` goes out: a client may hang up right after it
                    artifacts.record(PROVIDER, st.finished(before));
                }
                for ev in events {
                    yield ev;
                }
                if st.stopped {
                    break;
                }
            }
            if !st.stopped {
                Err(BackendError::Stream("the stream ended before message_stop".into()))?;
            }
        }))
    }

    pub(crate) async fn batch(
        &self,
        model: &str,
        conv: &Conversation,
        params: &Params,
    ) -> Result<EventStream, BackendError> {
        let mut body = request_body(model, conv, params, &self.opts);
        body["stream"] = false.into();
        let what = format!("{} {model} batch", self.base_url);
        let custom_id = format!("ai-router-{}", uuid::Uuid::new_v4());
        let created = super::batch::json(
            self.client
                .post(format!("{}/messages/batches", self.base_url))
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", VERSION)
                .json(&json!({"requests": [{"custom_id": custom_id, "params": body}]})),
            &what,
        )
        .await?;
        let batch_id = created["id"]
            .as_str()
            .ok_or_else(|| BackendError::Stream("Anthropic batch response omitted id".into()))?
            .to_owned();
        let client = self.client.clone();
        let base_url = self.base_url.clone();
        let key = self.api_key.clone();
        let result_id = custom_id;
        let artifacts = Arc::clone(&self.artifacts);
        let before = Artifacts::prefix_key(&conv.messages);
        Ok(Box::pin(async_stream::try_stream! {
            let started = tokio::time::Instant::now();
            yield Event::Progress("Waiting for Anthropic batch completion".into());
            loop {
                super::batch::check_deadline(started, "Anthropic")?;
                let status = super::batch::json(
                    client.get(format!("{base_url}/messages/batches/{batch_id}"))
                        .header("x-api-key", &key).header("anthropic-version", VERSION),
                    &what,
                ).await?;
                match status["processing_status"].as_str().unwrap_or("") {
                    "ended" => {
                        let results_url = status["results_url"].as_str().ok_or_else(|| {
                            BackendError::Stream("Anthropic completed batch omitted results_url".into())
                        })?;
                        let content = super::batch::text(
                            client.get(results_url).header("x-api-key", &key)
                                .header("anthropic-version", VERSION),
                            &what,
                        ).await?;
                        let rows = super::batch::jsonl(&content)?;
                        let row = super::batch::row_for(&rows, &result_id)?;
                        if row["result"]["type"] != "succeeded" {
                            Err(super::batch::failed_result(&row["result"]["error"]))?;
                        }
                        let message = &row["result"]["message"];
                        let mut state = State::default();
                        let events = parse_batch_message(message, &mut state)?;
                        if !state.stopped {
                            Err(BackendError::Stream("Anthropic batch result omitted message_stop".into()))?;
                        }
                        artifacts.record(PROVIDER, state.finished(before));
                        for event in events { yield event; }
                        break;
                    }
                    "canceling" | "canceled" | "errored" | "expired" => {
                        Err(super::batch::failed_result(&status["error"]))?;
                    }
                    _ => tokio::time::sleep(super::batch::POLL_INTERVAL).await,
                }
            }
        }))
    }
}

/// The full request body. Pure.
pub fn request_body(model: &str, conv: &Conversation, params: &Params, opts: &NativeOpts) -> Value {
    let shaped = render::conversation_for(Dialect::Anthropic, conv);
    let mut system = None;
    let mut messages: Vec<Value> = Vec::new();
    for m in &shaped.messages {
        let (role, blocks) = match m.role {
            Role::System => {
                system = Some(json!([{"type": "text", "text": m.text}]));
                continue;
            }
            Role::User => ("user", user_blocks(m)),
            Role::Tool => (
                "user",
                vec![
                    json!({"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.text}),
                ],
            ),
            Role::Assistant => ("assistant", assistant_blocks(m)),
        };
        // tool results and the user text after them form one user turn
        append_content_blocks(&mut messages, role, blocks);
    }
    let mut body = Map::new();
    body.insert("model".into(), model.into());
    let max_tokens = params
        .max_tokens
        .or(opts.max_tokens.map(u64::from))
        .unwrap_or(DEFAULT_MAX_TOKENS);
    body.insert("max_tokens".into(), max_tokens.into());
    body.insert("stream".into(), true.into());
    if let Some(s) = system {
        body.insert("system".into(), s);
    }
    body.insert("messages".into(), Value::Array(messages));
    body.insert(
        "thinking".into(),
        json!({"type": "adaptive", "display": "summarized"}),
    );
    if let Some(e) = &opts.effort {
        body.insert("output_config".into(), json!({"effort": e}));
    }
    match opts.prompt_cache {
        PromptCache::FiveMinutes => {
            body.insert("cache_control".into(), json!({"type": "ephemeral"}));
        }
        PromptCache::OneHour => {
            body.insert(
                "cache_control".into(),
                json!({"type": "ephemeral", "ttl": "1h"}),
            );
        }
        PromptCache::Off => {}
    }
    if !params.stop.is_empty() {
        body.insert("stop_sequences".into(), json!(params.stop));
    }
    if !shaped.tools.is_empty() {
        let default_schema = json!({"type": "object"});
        let tools: Vec<Value> = shaped
            .tools
            .iter()
            .map(|t| {
                let mut tool = json!({
                    "name": t.name,
                    "input_schema": t.parameters.as_ref().unwrap_or(&default_schema),
                });
                if let Some(d) = &t.description {
                    tool["description"] = json!(d);
                }
                tool
            })
            .collect();
        body.insert("tools".into(), Value::Array(tools));
        if let Some(c) = params.tool_choice.as_ref().and_then(tool_choice) {
            body.insert("tool_choice".into(), c);
        }
    }
    Value::Object(body)
}

/// OpenAI's `tool_choice` in Anthropic's terms. `auto` is the default, so it is not sent.
fn tool_choice(v: &Value) -> Option<Value> {
    match v.as_str() {
        Some("none") => Some(json!({"type": "none"})),
        Some("required") => Some(json!({"type": "any"})),
        Some(_) => None,
        None => v
            .pointer("/function/name")
            .map(|n| json!({"type": "tool", "name": n})),
    }
}

fn append_content_blocks(messages: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    match messages
        .last_mut()
        .filter(|last| last["role"] == role)
        .and_then(|last| last["content"].as_array_mut())
    {
        Some(content) => content.extend(blocks),
        None => messages.push(json!({"role": role, "content": blocks})),
    }
}

fn image_block(i: &Image) -> Value {
    match i
        .url
        .strip_prefix("data:")
        .and_then(|u| u.split_once(";base64,"))
    {
        Some((media_type, data)) => {
            json!({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
        }
        None => json!({"type": "image", "source": {"type": "url", "url": i.url}}),
    }
}

fn user_blocks(m: &Message) -> Vec<Value> {
    let mut blocks = Vec::new();
    if !m.text.trim().is_empty() {
        blocks.push(json!({"type": "text", "text": m.text}));
    }
    blocks.extend(m.images.iter().map(image_block));
    if blocks.is_empty() {
        // Anthropic rejects empty and whitespace-only content
        blocks.push(json!({"type": "text", "text": "(empty)"}));
    }
    blocks
}

fn assistant_blocks(m: &Message) -> Vec<Value> {
    if let Some(turn) = m.artifact.as_ref().filter(|t| t.provider == PROVIDER) {
        return turn.blocks.clone();
    }
    let mut blocks = Vec::new();
    if !m.text.is_empty() {
        blocks.push(json!({"type": "text", "text": m.text}));
    }
    for c in &m.tool_calls {
        let input = tool_arguments_object(&c.arguments);
        blocks.push(json!({"type": "tool_use", "id": c.id, "name": c.name, "input": input}));
    }
    blocks
}

fn parse_batch_message(message: &Value, state: &mut State) -> Result<Vec<Event>, BackendError> {
    let mut frames = Vec::new();
    let mut start = json!({"type": "message_start", "message": message});
    start["message"]["content"] = json!([]);
    frames.push(start);
    for (index, original) in message["content"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let mut block = original.clone();
        match block["type"].as_str() {
            Some("text") => block["text"] = json!(""),
            Some("thinking") => {
                block["thinking"] = json!("");
                block["signature"] = json!("");
            }
            Some("tool_use") => block["input"] = json!({}),
            _ => {}
        }
        frames.push(json!({"type": "content_block_start", "index": index, "content_block": block}));
        match original["type"].as_str() {
            Some("text") => frames.push(json!({"type": "content_block_delta", "index": index,
                "delta": {"type": "text_delta", "text": original["text"]}})),
            Some("thinking") => {
                frames.push(json!({"type": "content_block_delta", "index": index,
                    "delta": {"type": "thinking_delta", "thinking": original["thinking"]}}));
                frames.push(json!({"type": "content_block_delta", "index": index,
                    "delta": {"type": "signature_delta", "signature": original["signature"]}}));
            }
            Some("tool_use") => frames.push(json!({"type": "content_block_delta", "index": index,
                "delta": {"type": "input_json_delta", "partial_json": original["input"].to_string()}})),
            _ => {}
        }
        frames.push(json!({"type": "content_block_stop", "index": index}));
    }
    frames.push(
        json!({"type": "message_delta", "delta": {"stop_reason": message["stop_reason"]},
        "usage": {"output_tokens": message["usage"]["output_tokens"]}}),
    );
    frames.push(json!({"type": "message_stop"}));
    parse_batch_frames(frames, state)
}

fn parse_batch_frames(frames: Vec<Value>, state: &mut State) -> Result<Vec<Event>, BackendError> {
    let mut events = Vec::new();
    for frame in frames {
        events.extend(parse_value(frame, state)?);
    }
    Ok(events)
}

/// What the stream has said so far.
#[derive(Default)]
pub struct State {
    /// Content blocks as they will be sent back, tool ids already the router's.
    blocks: Vec<Value>,
    /// The streamed JSON of the tool call being built.
    partial_json: String,
    call_ids: Vec<String>,
    text: String,
    input_tokens: u64,
    cache_read: u64,
    cache_written: u64,
    output_tokens: u64,
    stop: Option<FinishReason>,
    /// `message_stop` arrived.
    pub stopped: bool,
}

impl State {
    /// The finished turn. Its blocks are kept only when it thought: without thinking
    /// blocks the plain rendering is the same.
    fn finished(&mut self, before: crate::cache::Key) -> Finished<'_> {
        let thought = self
            .blocks
            .iter()
            .any(|b| matches!(b["type"].as_str(), Some("thinking" | "redacted_thinking")));
        Finished {
            before,
            call_ids: &self.call_ids,
            text: &self.text,
            blocks: thought.then(|| std::mem::take(&mut self.blocks)),
            cache_read: self.cache_read,
            cache_written: self.cache_written,
        }
    }
}

fn number(v: &Value, key: &str) -> u64 {
    v.get(key).and_then(Value::as_u64).unwrap_or(0)
}

fn append(block: &mut Value, key: &str, more: &str) {
    let mut s = block[key].as_str().unwrap_or("").to_owned();
    s.push_str(more);
    block[key] = json!(s);
}

/// One SSE line -> events. Only `data:` lines matter: each carries its event type.
///
/// # Errors
/// Returns an error when the line contains invalid JSON or a provider error.
pub fn parse_line(line: &str, st: &mut State) -> Result<Vec<Event>, BackendError> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(vec![]);
    };
    let v: Value =
        serde_json::from_str(data.trim()).map_err(|error| from_json(error, "bad SSE data"))?;
    parse_value(v, st)
}

fn parse_value(mut v: Value, st: &mut State) -> Result<Vec<Event>, BackendError> {
    let mut out = Vec::new();
    match v["type"].as_str().unwrap_or("") {
        "message_start" => {
            let u = &v["message"]["usage"];
            st.input_tokens = number(u, "input_tokens");
            st.cache_read = number(u, "cache_read_input_tokens");
            st.cache_written = number(u, "cache_creation_input_tokens");
            st.output_tokens = number(u, "output_tokens");
        }
        "content_block_start" => {
            let mut block = v
                .as_object_mut()
                .and_then(|object| object.remove("content_block"))
                .unwrap_or_default();
            if block["type"] == "tool_use" {
                let id = new_tool_call_id();
                block["id"] = json!(id);
                st.call_ids.push(id);
                st.partial_json.clear();
            }
            st.blocks.push(block);
        }
        "content_block_delta" => {
            let Some(block) = st.blocks.last_mut() else {
                return Err(BackendError::Stream("a delta before any block".into()));
            };
            let d = &v["delta"];
            let s = |key: &str| d[key].as_str().unwrap_or("");
            match s("type") {
                "text_delta" => {
                    append(block, "text", s("text"));
                    st.text.push_str(s("text"));
                    out.push(Event::Text(s("text").to_owned()));
                }
                "thinking_delta" if !s("thinking").is_empty() => {
                    append(block, "thinking", s("thinking"));
                    out.push(Event::Reasoning(s("thinking").to_owned()));
                }
                "signature_delta" => append(block, "signature", s("signature")),
                "input_json_delta" => st.partial_json.push_str(s("partial_json")),
                _ => {}
            }
        }
        "content_block_stop" => {
            if let Some(block) = st.blocks.last_mut().filter(|b| b["type"] == "tool_use") {
                let args = match st.partial_json.trim() {
                    "" => "{}".to_owned(),
                    a => a.to_owned(),
                };
                block["input"] = tool_arguments_object(&args);
                out.push(Event::ToolCall(ToolCall {
                    id: block["id"].as_str().unwrap_or("").to_owned(),
                    name: block["name"].as_str().unwrap_or("").to_owned(),
                    arguments: args,
                }));
            }
        }
        "message_delta" => {
            if let Some(r) = v["delta"]["stop_reason"].as_str() {
                st.stop = Some(match r {
                    "max_tokens" | "model_context_window_exceeded" => FinishReason::Length,
                    "tool_use" => FinishReason::ToolCalls,
                    "refusal" => FinishReason::ContentFilter,
                    _ => FinishReason::Stop,
                });
            }
            if let Some(o) = v["usage"]["output_tokens"].as_u64() {
                st.output_tokens = o;
            }
        }
        "message_stop" => {
            st.stopped = true;
            out.push(Event::Usage {
                prompt_tokens: st.input_tokens + st.cache_read + st.cache_written,
                completion_tokens: st.output_tokens,
            });
            out.push(Event::Done(st.stop.unwrap_or(FinishReason::Stop)));
        }
        "error" => {
            let e = &v["error"];
            let status = match e["type"].as_str() {
                Some("overloaded_error") => 529,
                Some("rate_limit_error") => 429,
                Some("api_error") => 500,
                _ => 400,
            };
            return Err(classify_http_error(
                status,
                &json!({ "error": e }).to_string(),
                None,
            ));
        }
        _ => {}
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod batch_tests {
    use super::{State, parse_batch_frames, parse_batch_message};
    use crate::openai::Event;
    use serde_json::json;

    #[test]
    fn batch_frame_parser_propagates_invalid_event_order() {
        let mut state = State::default();
        let error = parse_batch_frames(
            vec![json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "unexpected"}
            })],
            &mut state,
        )
        .expect_err("delta before a block is invalid");
        assert!(error.to_string().contains("delta before any block"));
    }

    #[test]
    fn batch_message_replays_text_thinking_tools_and_other_blocks() {
        let message = json!({
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "text", "text": "answer"},
                {"type": "thinking", "thinking": "reasoning", "signature": "sig"},
                {"type": "tool_use", "id": "call-1", "name": "lookup", "input": {"query": "x"}},
                {"type": "redacted_thinking", "data": "opaque"}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 5, "output_tokens": 3}
        });
        let mut state = State::default();
        let events = parse_batch_message(&message, &mut state).expect("batch message parses");

        assert!(state.stopped);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Event::Text(text) if text == "answer"))
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Event::Reasoning(text) if text == "reasoning"))
        );
        assert!(events.iter().any(|event| matches!(event, Event::ToolCall(call) if call.name == "lookup" && call.arguments == r#"{"query":"x"}"#)));
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Event::Done(crate::openai::FinishReason::ToolCalls)))
        );
    }
}
