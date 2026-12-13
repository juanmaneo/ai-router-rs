#![deny(clippy::unwrap_used, clippy::expect_used)]
//! OpenAI's first-party adapter. Chat Completions serves ordinary requests. Requests that
//! combine function tools with a reasoning effort go to the Responses API, which accepts that
//! combination where Chat Completions rejects it for some models. Kept separate from
//! [`super::compat`] so provider auth, endpoint, and OpenAI-specific behavior do not leak into
//! third-party compatibility hosts.

use super::{
    BackendError, EventStream, classify_http_error, from_json, from_reqwest, lines,
    read_http_error, retry_after,
};
use crate::backends::compat::{self, SseState};
use crate::ir::{ToolCall, new_tool_call_id};
use crate::openai::{Event, FinishReason};
use futures_util::StreamExt;
use serde_json::{Map, Value, json};

/// Stable identifier for the OpenAI backend.
pub const PROVIDER: &str = "openai";

/// Client for OpenAI's first-party endpoints.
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

    pub(crate) async fn chat_ref(&self, body: &Value) -> Result<EventStream, BackendError> {
        if needs_responses(body) {
            return self.responses(&responses_body(body)).await;
        }
        let response = self.post("/chat/completions", body).await?;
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
        let (endpoint, mut request_body) = if needs_responses(body) {
            ("/v1/responses", responses_body(body))
        } else {
            ("/v1/chat/completions", body.clone())
        };
        request_body["stream"] = false.into();
        remove_service_tier(&mut request_body);
        let custom_id = format!("ai-router-{}", uuid::Uuid::new_v4());
        let line = serde_json::json!({
            "custom_id": custom_id,
            "method": "POST",
            "url": endpoint,
            "body": request_body
        })
        .to_string();
        let upload = self
            .client
            .post(format!("{}/files", self.base_url))
            .bearer_auth(&self.api_key)
            .multipart(
                reqwest::multipart::Form::new()
                    .text("purpose", "batch")
                    .part(
                        "file",
                        reqwest::multipart::Part::bytes(format!("{line}\n").into_bytes())
                            .file_name("batch.jsonl"),
                    ),
            );
        let file = super::batch::json(upload, &what).await?;
        let file_id = file["id"]
            .as_str()
            .ok_or_else(|| BackendError::Stream("OpenAI file upload response omitted id".into()))?;
        let created = super::batch::json(
            self.client
                .post(format!("{}/batches", self.base_url))
                .bearer_auth(&self.api_key)
                .json(&serde_json::json!({
                    "input_file_id": file_id,
                    "endpoint": endpoint,
                    "completion_window": "24h"
                })),
            &what,
        )
        .await?;
        let batch_id = created["id"]
            .as_str()
            .ok_or_else(|| BackendError::Stream("OpenAI batch response omitted id".into()))?
            .to_owned();
        let client = self.client.clone();
        let base_url = self.base_url.clone();
        let key = self.api_key.clone();
        let result_id = custom_id;
        let responses = endpoint == "/v1/responses";
        Ok(Box::pin(async_stream::try_stream! {
            let started = tokio::time::Instant::now();
            yield Event::Progress("Waiting for OpenAI batch completion".into());
            loop {
                super::batch::check_deadline(started, "OpenAI")?;
                let status = super::batch::json(
                    client.get(format!("{base_url}/batches/{batch_id}")).bearer_auth(&key),
                    &what,
                ).await?;
                match status["status"].as_str().unwrap_or("") {
                    "completed" => {
                        let output_id = status["output_file_id"].as_str().ok_or_else(|| {
                            BackendError::Stream("OpenAI completed batch omitted output_file_id".into())
                        })?;
                        let content = super::batch::text(
                            client.get(format!("{base_url}/files/{output_id}/content")).bearer_auth(&key),
                            &what,
                        ).await?;
                        let rows = super::batch::jsonl(&content)?;
                        let row = super::batch::row_for(&rows, &result_id)?;
                        if let Some(error) = super::batch::result_events_error(row) {
                            Err(error)?;
                        }
                        if !row["response"]["status_code"].as_u64().is_some_and(|code| (200..300).contains(&code)) {
                            Err(super::batch::failed_result(&row["response"]["body"]["error"]))?;
                        }
                        let output = &row["response"]["body"];
                        let events = if responses {
                            parse_completed_response(output)?
                        } else {
                            compat::parse_completion_response(output)?
                        };
                        for event in events { yield event; }
                        break;
                    }
                    "failed" | "expired" | "cancelled" => {
                        if let Some(error_id) = status["error_file_id"].as_str() {
                            let content = super::batch::text(
                                client.get(format!("{base_url}/files/{error_id}/content")).bearer_auth(&key),
                                &what,
                            ).await?;
                            let rows = super::batch::jsonl(&content)?;
                            if let Some(row) = rows.first() {
                                Err(super::batch::failed_result(&row["response"]["body"]))?;
                            }
                        }
                        Err(super::batch::failed_result(&status["errors"]))?;
                    }
                    _ => tokio::time::sleep(super::batch::POLL_INTERVAL).await,
                }
            }
        }))
    }

    async fn responses(&self, body: &Value) -> Result<EventStream, BackendError> {
        let response = self.post("/responses", body).await?;
        let mut stream = Box::pin(lines(response.bytes_stream()));
        Ok(Box::pin(async_stream::try_stream! {
            let mut state = ResponsesState::default();
            while let Some(line) = stream.next().await {
                for event in parse_responses_line(&line?, &mut state)? {
                    yield event;
                }
            }
            let finish = state.finish.ok_or_else(|| {
                BackendError::Stream("response ended before it completed".into())
            })?;
            yield Event::Done(finish);
        }))
    }

    async fn post(&self, path: &str, body: &Value) -> Result<reqwest::Response, BackendError> {
        let model = body["model"].as_str().unwrap_or("?");
        let what = format!("{} {model}", self.base_url);
        let response = self
            .client
            .post(format!("{}{path}", self.base_url))
            .bearer_auth(&self.api_key)
            .json(body)
            .send()
            .await
            .map_err(|error| from_reqwest(error, &what))?;
        let status = response.status().as_u16();
        if status >= 400 {
            let retry_after = retry_after(response.headers());
            return Err(read_http_error(response, &what, retry_after).await);
        }
        Ok(response)
    }
}

/// Chat Completions rejects function tools combined with a reasoning effort for some models,
/// such as `gpt-6.1-terra`. Those requests go to the Responses API. Requests without tools, or
/// with effort `none`, stay on Chat Completions.
fn remove_service_tier(body: &mut Value) {
    if let Some(object) = body.as_object_mut() {
        object.remove("service_tier");
    }
}

fn needs_responses(body: &Value) -> bool {
    body["tools"]
        .as_array()
        .is_some_and(|tools| !tools.is_empty())
        && body["reasoning_effort"]
            .as_str()
            .is_some_and(|effort| effort != "none")
}

/// Translates a Chat Completions request body into a streaming Responses request.
///
/// The router never sends provider reasoning items back, and `store` is off, so the
/// Responses request carries only what the Chat Completions history carried.
#[must_use]
pub fn responses_body(chat: &Value) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), chat["model"].clone());
    body.insert(
        "input".into(),
        Value::Array(responses_input(
            chat["messages"].as_array().into_iter().flatten(),
        )),
    );
    body.insert("stream".into(), true.into());
    body.insert("store".into(), false.into());
    if let Some(effort) = chat["reasoning_effort"].as_str() {
        body.insert("reasoning".into(), json!({"effort": effort}));
    }
    if let Some(tools) = chat["tools"].as_array() {
        body.insert(
            "tools".into(),
            Value::Array(tools.iter().map(responses_tool).collect()),
        );
    }
    if let Some(choice) = chat.get("tool_choice") {
        body.insert("tool_choice".into(), responses_tool_choice(choice));
    }
    for key in [
        "parallel_tool_calls",
        "service_tier",
        "temperature",
        "top_p",
    ] {
        if let Some(value) = chat.get(key) {
            body.insert(key.into(), value.clone());
        }
    }
    if let Some(limit) = chat
        .get("max_completion_tokens")
        .or_else(|| chat.get("max_tokens"))
    {
        body.insert("max_output_tokens".into(), limit.clone());
    }
    Value::Object(body)
}

fn responses_input<'a>(messages: impl Iterator<Item = &'a Value>) -> Vec<Value> {
    let mut input = Vec::new();
    for message in messages {
        match message["role"].as_str() {
            Some("tool") => input.push(json!({
                "type": "function_call_output",
                "call_id": message["tool_call_id"],
                "output": plain_text(&message["content"]),
            })),
            Some("assistant") => {
                let text = plain_text(&message["content"]);
                if !text.is_empty() {
                    input.push(json!({"role": "assistant", "content": text}));
                }
                for call in message["tool_calls"].as_array().into_iter().flatten() {
                    input.push(json!({
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": call["function"]["name"],
                        "arguments": call["function"]["arguments"],
                    }));
                }
            }
            _ => input.push(json!({
                "role": message["role"],
                "content": input_content(&message["content"]),
            })),
        }
    }
    input
}

/// Message content for user, system, and developer roles: a string, or text and image parts.
fn input_content(content: &Value) -> Value {
    let Value::Array(parts) = content else {
        return content.clone();
    };
    Value::Array(
        parts
            .iter()
            .filter_map(|part| match part["type"].as_str() {
                Some("text") => Some(json!({"type": "input_text", "text": part["text"]})),
                Some("image_url") => Some(json!({
                    "type": "input_image",
                    "image_url": part["image_url"]["url"],
                    "detail": "auto",
                })),
                _ => None,
            })
            .collect(),
    )
}

/// The text of a message whose content is a string or a list of parts.
fn plain_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|part| part["type"].as_str() == Some("text"))
            .filter_map(|part| part["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Responses tools are flat: the function fields sit beside `type`, not under `function`.
fn responses_tool(tool: &Value) -> Value {
    let function = &tool["function"];
    let mut out = Map::new();
    out.insert("type".into(), "function".into());
    out.insert("name".into(), function["name"].clone());
    if let Some(description) = function.get("description") {
        out.insert("description".into(), description.clone());
    }
    out.insert(
        "parameters".into(),
        function
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
    );
    // Strict mode rejects most real schemas, so it is opt-in exactly as it is on Chat Completions.
    out.insert(
        "strict".into(),
        function["strict"].as_bool().unwrap_or(false).into(),
    );
    Value::Object(out)
}

fn responses_tool_choice(choice: &Value) -> Value {
    match choice["function"]["name"].as_str() {
        Some(name) => json!({"type": "function", "name": name}),
        None => choice.clone(),
    }
}

/// Accumulates state across Responses stream events.
#[derive(Default)]
struct ResponsesState {
    calls: usize,
    refused: bool,
    finish: Option<FinishReason>,
}

impl ResponsesState {
    fn settle(&mut self, reason: FinishReason) {
        self.finish = Some(if self.calls > 0 {
            FinishReason::ToolCalls
        } else if self.refused {
            FinishReason::ContentFilter
        } else {
            reason
        });
    }
}

/// One Responses stream line -> events. The final `Done` is emitted by the stream once the
/// response has completed, so a stream that ends early is reported as an error.
fn parse_responses_line(
    line: &str,
    state: &mut ResponsesState,
) -> Result<Vec<Event>, BackendError> {
    let Some(raw_data) = line.strip_prefix("data:") else {
        return Ok(vec![]);
    };
    let data = raw_data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(vec![]);
    }
    let event: Value =
        serde_json::from_str(data).map_err(|error| from_json(error, "bad SSE data"))?;
    match event["type"].as_str() {
        Some("response.output_text.delta") => Ok(text_delta(&event["delta"])),
        Some("response.refusal.delta") => {
            state.refused = true;
            Ok(text_delta(&event["delta"]))
        }
        // The text already streamed as deltas; `done` only repeats it, so it just marks the refusal.
        Some("response.refusal.done") => {
            state.refused = true;
            Ok(vec![])
        }
        Some("response.output_item.done") => Ok(completed_item(&event["item"], state)),
        Some("response.completed") => {
            state.settle(FinishReason::Stop);
            Ok(usage(&event["response"]))
        }
        Some("response.incomplete") => {
            let reason = match event["response"]["incomplete_details"]["reason"].as_str() {
                Some("max_output_tokens") => FinishReason::Length,
                Some("content_filter") => FinishReason::ContentFilter,
                _ => FinishReason::Stop,
            };
            state.settle(reason);
            Ok(usage(&event["response"]))
        }
        Some("response.failed") => Err(stream_failure(&event["response"]["error"])),
        Some("error") => Err(stream_failure(&event)),
        _ => Ok(vec![]),
    }
}

fn parse_completed_response(response: &Value) -> Result<Vec<Event>, BackendError> {
    if let Some(error) = response.get("error").filter(|error| !error.is_null()) {
        return Err(super::batch::failed_result(error));
    }
    let mut state = ResponsesState::default();
    let mut events = Vec::new();
    for item in response["output"].as_array().into_iter().flatten() {
        match item["type"].as_str() {
            Some("message") => {
                for content in item["content"].as_array().into_iter().flatten() {
                    match content["type"].as_str() {
                        Some("output_text") => {
                            events.extend(text_delta(&content["text"]));
                        }
                        Some("refusal") => {
                            state.refused = true;
                            events.extend(text_delta(&content["refusal"]));
                        }
                        _ => {}
                    }
                }
            }
            Some("function_call") => events.extend(completed_item(item, &mut state)),
            _ => {}
        }
    }
    let reason = match response["status"].as_str() {
        Some("completed") => FinishReason::Stop,
        Some("incomplete") => match response["incomplete_details"]["reason"].as_str() {
            Some("max_output_tokens") => FinishReason::Length,
            Some("content_filter") => FinishReason::ContentFilter,
            _ => FinishReason::Stop,
        },
        Some(other) => {
            return Err(BackendError::Stream(
                format!("unexpected Responses batch status `{other}`").into(),
            ));
        }
        None => {
            return Err(BackendError::Stream(
                "Responses batch result omitted status".into(),
            ));
        }
    };
    state.settle(reason);
    events.extend(usage(response));
    events.push(Event::Done(state.finish.unwrap_or(FinishReason::Stop)));
    Ok(events)
}

fn text_delta(delta: &Value) -> Vec<Event> {
    delta
        .as_str()
        .filter(|text| !text.is_empty())
        .map(|text| vec![Event::Text(text.to_owned())])
        .unwrap_or_default()
}

/// A finished function call becomes a complete tool call with a fresh router id, as on Chat
/// Completions. Other finished items (messages, reasoning) carry nothing the router uses.
fn completed_item(item: &Value, state: &mut ResponsesState) -> Vec<Event> {
    let name = item["name"].as_str().unwrap_or_default();
    if item["type"].as_str() != Some("function_call") || name.is_empty() {
        return vec![];
    }
    state.calls += 1;
    let raw = item["arguments"].as_str().unwrap_or_default();
    let arguments = if raw.trim().is_empty() { "{}" } else { raw };
    vec![Event::ToolCall(ToolCall {
        id: new_tool_call_id(),
        name: name.to_owned(),
        arguments: arguments.to_owned(),
    })]
}

fn usage(response: &Value) -> Vec<Event> {
    match (
        response["usage"]["input_tokens"].as_u64(),
        response["usage"]["output_tokens"].as_u64(),
    ) {
        (Some(prompt_tokens), Some(completion_tokens)) => vec![Event::Usage {
            prompt_tokens,
            completion_tokens,
        }],
        _ => vec![],
    }
}

/// A provider error sent inside the stream. Quota errors keep their own category so the
/// cycle moves on to the next provider; anything else is a stream failure.
fn stream_failure(error: &Value) -> BackendError {
    let body = json!({ "error": error }).to_string();
    match classify_http_error(400, &body, None) {
        quota @ BackendError::Quota { .. } => quota,
        other => BackendError::Stream(other.to_string().into()),
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod batch_response_tests {
    use super::{parse_completed_response, remove_service_tier};
    use crate::openai::{Event, FinishReason};
    use serde_json::json;

    #[test]
    fn removing_service_tier_safely_ignores_non_object_body() {
        let mut body = json!("not an object");
        remove_service_tier(&mut body);
        assert_eq!(body, json!("not an object"));
    }

    #[test]
    fn parses_responses_batch_text_refusal_tool_calls_and_usage() {
        let events = parse_completed_response(&json!({
            "status": "completed",
            "output": [
                {"type": "message", "content": [
                    {"type": "output_text", "text": "answer"},
                    {"type": "refusal", "refusal": "no"},
                    {"type": "other"}
                ]},
                {"type": "function_call", "name": "lookup", "arguments": ""},
                {"type": "reasoning"}
            ],
            "usage": {"input_tokens": 3, "output_tokens": 2}
        }))
        .expect("completed Responses payload parses");
        assert!(events.contains(&Event::Text("answer".into())));
        assert!(events.contains(&Event::Text("no".into())));
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Event::ToolCall(call)
            if call.name == "lookup" && call.arguments == "{}"))
        );
        assert!(events.contains(&Event::Usage {
            prompt_tokens: 3,
            completion_tokens: 2
        }));
        assert_eq!(events.last(), Some(&Event::Done(FinishReason::ToolCalls)));
    }

    #[test]
    fn classifies_responses_batch_failures_and_incomplete_reasons() {
        assert!(parse_completed_response(&json!({"error": {"message": "rejected"}})).is_err());
        assert!(parse_completed_response(&json!({"status": "completed"})).is_ok());
        assert!(parse_completed_response(&json!({"status": "queued"})).is_err());
        assert!(parse_completed_response(&json!({"output": []})).is_err());

        for (reason, expected) in [
            ("max_output_tokens", FinishReason::Length),
            ("content_filter", FinishReason::ContentFilter),
            ("other", FinishReason::Stop),
        ] {
            let events = parse_completed_response(&json!({
                "status": "incomplete",
                "incomplete_details": {"reason": reason},
                "output": []
            }))
            .expect("incomplete Responses payload parses");
            assert_eq!(events.last(), Some(&Event::Done(expected)));
        }
    }
}
