#![deny(clippy::unwrap_used, clippy::expect_used)]
//! OpenAI-compatible Chat Completions backend (Anthropic and Gemini via their
//! compatibility endpoints, llama-server, vLLM, OpenRouter, ...).

use super::{
    BackendError, EventStream, ThinkSplitter, classify_http_error, from_json, from_reqwest, lines,
    read_http_error, retry_after,
};
use crate::config::{Dialect, OpenRouterPreferences, OpenRouterSort};
use crate::ir::{ToolCall, new_tool_call_id};
use crate::openai::{Event, FinishReason};
use futures_util::StreamExt;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::{Map, Value};

fn openrouter_attribution_headers() -> HeaderMap {
    HeaderMap::from_iter([
        (
            HeaderName::from_static("http-referer"),
            HeaderValue::from_static("https://github.com/juanmaneo/ai-router-rs"),
        ),
        (
            HeaderName::from_static("x-openrouter-title"),
            HeaderValue::from_static("ai-router-rs"),
        ),
    ])
}

/// Applies configured OpenRouter constraints and defaults upstream sorting to price.
fn openrouter_price_sorted_body(
    body: &Value,
    preferences: Option<&OpenRouterPreferences>,
) -> Value {
    let mut sorted = body.clone();
    let Some(request) = sorted.as_object_mut() else {
        return sorted;
    };
    let mut provider = request
        .remove("provider")
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    let sort = preferences
        .and_then(|prefs| prefs.sort)
        .map_or("price", OpenRouterSort::as_str);
    provider
        .entry("sort")
        .or_insert_with(|| Value::String(sort.into()));
    if let Some(max_price) = preferences.and_then(|prefs| prefs.max_price.as_ref()) {
        let mut limits = Map::new();
        if let Some(prompt) = max_price.prompt {
            limits.insert("prompt".into(), prompt.into());
        }
        if let Some(completion) = max_price.completion {
            limits.insert("completion".into(), completion.into());
        }
        if let Some(request_price) = max_price.request {
            limits.insert("request".into(), request_price.into());
        }
        if let Some(image) = max_price.image {
            limits.insert("image".into(), image.into());
        }
        provider
            .entry("max_price")
            .or_insert_with(|| Value::Object(limits));
    }
    if let Some(prefs) = preferences {
        if !prefs.ignore.is_empty() {
            provider
                .entry("ignore")
                .or_insert_with(|| serde_json::json!(prefs.ignore));
        }
        if !prefs.quantizations.is_empty() {
            provider
                .entry("quantizations")
                .or_insert_with(|| serde_json::json!(prefs.quantizations));
        }
    }
    if let Some(p90) = preferences
        .and_then(|prefs| prefs.preferred_min_throughput.as_ref())
        .and_then(|throughput| throughput.p90)
    {
        provider
            .entry("preferred_min_throughput")
            .or_insert_with(|| serde_json::json!({"p90": p90}));
    }
    request.insert("provider".into(), Value::Object(provider));
    sorted
}

/// Adapter for OpenAI-compatible chat-completions endpoints.
#[derive(Clone)]
pub struct Compat {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    dialect: Dialect,
    openrouter: bool,
    openrouter_preferences: Option<OpenRouterPreferences>,
}

impl Compat {
    /// Creates an adapter for the endpoint, credentials, and wire dialect.
    #[must_use]
    pub fn new(
        client: reqwest::Client,
        base_url: &str,
        api_key: Option<String>,
        dialect: Dialect,
    ) -> Self {
        // Optional detection only: an unparsable URL is simply not OpenRouter; the
        // request itself reports the bad URL when it is sent.
        let openrouter = reqwest::Url::parse(base_url)
            .ok()
            .is_some_and(|url| url.host_str() == Some("openrouter.ai"));
        Compat {
            client,
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
            dialect,
            openrouter,
            openrouter_preferences: None,
        }
    }

    /// Sets optional upstream constraints when this endpoint is OpenRouter.
    #[must_use]
    pub fn with_openrouter_preferences(
        mut self,
        is_openrouter: bool,
        preferences: Option<OpenRouterPreferences>,
    ) -> Self {
        self.openrouter |= is_openrouter;
        self.openrouter_preferences = preferences;
        self
    }

    /// Sends a streaming request (the body must have `stream: true`).
    ///
    /// # Errors
    /// Returns an error if the request cannot be sent or the response is rejected.
    pub async fn chat(&self, body: Value) -> Result<EventStream, BackendError> {
        self.chat_ref(&body).await
    }

    pub(crate) async fn chat_ref(&self, body: &Value) -> Result<EventStream, BackendError> {
        let Some(key) = self.api_key.as_deref() else {
            return Err(BackendError::NotConfigured(format!(
                "no API key for {}",
                self.base_url
            )));
        };
        let what = format!(
            "{} {}",
            self.base_url,
            body["model"].as_str().unwrap_or("?")
        );
        let price_sorted_body = self
            .openrouter
            .then(|| openrouter_price_sorted_body(body, self.openrouter_preferences.as_ref()));
        let request_body = price_sorted_body.as_ref().unwrap_or(body);
        let mut req = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(key)
            .json(request_body);
        if self.openrouter {
            req = req.headers(openrouter_attribution_headers());
        }
        if self.dialect == Dialect::Anthropic {
            req = req
                .header("x-api-key", key)
                .header("anthropic-version", "2023-06-01");
        }
        let r = req.send().await.map_err(|e| from_reqwest(e, &what))?;
        let status = r.status().as_u16();
        if status >= 400 {
            let ra = retry_after(r.headers());
            return Err(read_http_error(r, &what, ra).await);
        }
        let mut st = SseState::default();
        let mut ls = Box::pin(lines(r.bytes_stream()));
        Ok(Box::pin(async_stream::try_stream! {
            let mut produced = false;
            while let Some(line) = ls.next().await {
                for ev in parse_sse_line(&line?, &mut st)? {
                    produced = true;
                    yield ev;
                }
            }
            // Nothing at all came back: a failure to fall back from, not an empty answer.
            // A finish reason without text is an empty answer, and is passed on.
            if !produced && !st.finished {
                Err(BackendError::Stream("empty response".into()))?;
            }
            for ev in st.finish() {
                yield ev;
            }
        }))
    }

    pub(crate) async fn batch_ref(&self, body: &Value) -> Result<EventStream, BackendError> {
        if !self.openrouter {
            return Err(BackendError::NotConfigured(
                "batch mode is supported for OpenRouter, not generic OpenAI-compatible endpoints"
                    .into(),
            ));
        }
        let Some(key) = self.api_key.as_deref() else {
            return Err(BackendError::NotConfigured(format!(
                "no API key for {}",
                self.base_url
            )));
        };
        let model = body["model"].as_str().unwrap_or("?");
        let what = format!("{} {model} batch", self.base_url);
        let mut request_body =
            openrouter_price_sorted_body(body, self.openrouter_preferences.as_ref());
        request_body["stream"] = false.into();
        let custom_id = format!("ai-router-{}", uuid::Uuid::new_v4());
        let submit = serde_json::json!({
            "endpoint": "/v1/chat/completions",
            "model": model,
            "completion_window": "24h",
            "requests": [{"custom_id": custom_id, "body": request_body}]
        });
        let mut request = self
            .client
            .post(format!("{}/batches", self.base_url))
            .bearer_auth(key)
            .headers(openrouter_attribution_headers())
            .json(&submit);
        if self.dialect == Dialect::Anthropic {
            request = request
                .header("x-api-key", key)
                .header("anthropic-version", "2023-06-01");
        }
        let created = super::batch::json(request, &what).await?;
        let batch_id = created["id"]
            .as_str()
            .ok_or_else(|| BackendError::Stream("OpenRouter batch response omitted id".into()))?
            .to_owned();
        let client = self.client.clone();
        let base_url = self.base_url.clone();
        let batch_api_key = key.to_owned();
        let result_id = custom_id;
        Ok(Box::pin(async_stream::try_stream! {
            let started = tokio::time::Instant::now();
            yield Event::Progress("Waiting for OpenRouter batch completion".into());
            loop {
                super::batch::check_deadline(started, "OpenRouter")?;
                let status = super::batch::json(
                    client
                        .get(format!("{base_url}/batches/{batch_id}"))
                        .bearer_auth(&batch_api_key)
                        .headers(openrouter_attribution_headers()),
                    &what,
                )
                .await?;
                match status["status"].as_str().unwrap_or("") {
                    "completed" => {
                        let rows = status["results"].as_array().ok_or_else(|| {
                            BackendError::Stream("OpenRouter completed batch omitted results".into())
                        })?;
                        let row = super::batch::row_for(rows, &result_id)?;
                        if let Some(error) = super::batch::result_events_error(row) {
                            Err(error)?;
                        }
                        let response = &row["response"]["body"];
                        for event in parse_completion_response(response)? {
                            yield event;
                        }
                        break;
                    }
                    "failed" | "expired" | "cancelled" => {
                        Err(super::batch::failed_result(&status["error"]))?;
                    }
                    _ => tokio::time::sleep(super::batch::POLL_INTERVAL).await,
                }
            }
        }))
    }
}

#[derive(Default)]
struct PendingCall {
    index: Option<u64>,
    id: String,
    name: String,
    arguments: String,
}

/// Accumulates state across server-sent event lines.
#[derive(Default)]
pub struct SseState {
    calls: Vec<PendingCall>,
    think: ThinkSplitter,
    /// Whether a finish reason has been received from the provider.
    pub finished: bool,
    finish: Option<FinishReason>,
}

impl SseState {
    fn call_for(&mut self, index: Option<u64>, id: Option<&str>) -> &mut PendingCall {
        let given_id = id.filter(|s| !s.is_empty());
        let found = match (index, given_id) {
            (Some(i), _) => self.calls.iter().position(|c| c.index == Some(i)),
            (None, Some(wanted)) => self.calls.iter().position(|c| c.id == wanted),
            (None, None) => self.calls.len().checked_sub(1),
        };
        let pos = found.unwrap_or_else(|| {
            self.calls.push(PendingCall {
                index,
                ..Default::default()
            });
            self.calls.len() - 1
        });
        let c = &mut self.calls[pos];
        if let (true, Some(new_id)) = (c.id.is_empty(), given_id) {
            c.id = new_id.to_owned();
        }
        c
    }

    /// Emits accumulated tool calls (with fresh router ids) and the finish.
    fn flush(&mut self, reason: Option<FinishReason>) -> Vec<Event> {
        let mut out = self.think.finish();
        let had_calls = !self.calls.is_empty();
        for c in self.calls.drain(..) {
            if c.name.is_empty() {
                continue;
            }
            let arguments = if c.arguments.trim().is_empty() {
                "{}".to_owned()
            } else {
                c.arguments
            };
            out.push(Event::ToolCall(ToolCall {
                id: new_tool_call_id(),
                name: c.name,
                arguments,
            }));
        }
        let final_reason = if had_calls {
            FinishReason::ToolCalls
        } else {
            reason.unwrap_or(FinishReason::Stop)
        };
        self.finish = Some(final_reason);
        out
    }

    /// Flushes pending events and emits a final completion event.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        if !self.finished {
            // no finish_reason seen: flush what we have and call it a cut-off
            out.extend(self.flush(Some(FinishReason::Length)));
        }
        out.push(Event::Done(self.finish.unwrap_or(FinishReason::Stop)));
        out
    }
}

/// Converts one completed Chat Completions response into the normalized events emitted by SSE.
///
/// # Errors
/// Returns an error when the provider failed or omitted the selected response choice.
pub(crate) fn parse_completion_response(response: &Value) -> Result<Vec<Event>, BackendError> {
    if let Some(error) = response.get("error").filter(|error| !error.is_null()) {
        return Err(super::batch::failed_result(error));
    }
    let choice = response["choices"]
        .as_array()
        .and_then(|choices| choices.first())
        .ok_or_else(|| BackendError::Stream("completed response omitted choices".into()))?;
    let event = serde_json::json!({
        "choices": [{
            "delta": choice["message"],
            "finish_reason": choice["finish_reason"]
        }],
        "usage": response["usage"]
    });
    let mut state = SseState::default();
    let mut events = parse_completion_value(&event, &mut state);
    events.extend(state.finish());
    Ok(events)
}

/// One SSE line -> events. Pure; unit-tested. `Done` is emitted by `finish`
/// so that a trailing usage-only chunk is not lost.
///
/// # Errors
/// Returns an error when the line contains invalid JSON or a provider error.
pub fn parse_sse_line(line: &str, st: &mut SseState) -> Result<Vec<Event>, BackendError> {
    let Some(raw_data) = line.strip_prefix("data:") else {
        return Ok(vec![]);
    };
    let data = raw_data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(vec![]);
    }
    let v: Value = serde_json::from_str(data).map_err(|error| from_json(error, "bad SSE data"))?;
    parse_value(&v, st)
}

fn parse_value(v: &Value, st: &mut SseState) -> Result<Vec<Event>, BackendError> {
    if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
        let body = serde_json::json!({ "error": err }).to_string();
        let code_status = err.get("code").and_then(Value::as_u64).map_or(500, |code| {
            // An out-of-range provider code cannot identify an HTTP response class.
            u16::try_from(code).unwrap_or(500)
        });
        let status = if (400..=599).contains(&code_status) {
            code_status
        } else {
            500
        };
        return Err(match classify_http_error(status, &body, None) {
            e @ BackendError::Quota { .. } => e,
            e => BackendError::Stream(e.to_string().into()),
        });
    }
    Ok(parse_completion_value(v, st))
}

fn parse_completion_value(v: &Value, st: &mut SseState) -> Vec<Event> {
    let mut out = Vec::new();
    if let Some(choice) = v
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    {
        if let Some(delta) = choice.get("delta") {
            let reasoning = delta
                .get("reasoning")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .or_else(|| delta.get("reasoning_content").and_then(Value::as_str));
            if let Some(r) = reasoning.filter(|s| !s.is_empty()) {
                out.push(Event::Reasoning(r.to_owned()));
            }
            match delta.get("content") {
                Some(Value::String(t)) if !t.is_empty() => out.extend(st.think.push(t)),
                Some(Value::Array(parts)) => {
                    for p in parts {
                        match p.get("type").and_then(Value::as_str) {
                            Some("text") => {
                                if let Some(t) = p.get("text").and_then(Value::as_str) {
                                    out.extend(st.think.push(t));
                                }
                            }
                            Some("thinking") => {
                                for t in p
                                    .get("thinking")
                                    .and_then(Value::as_array)
                                    .into_iter()
                                    .flatten()
                                {
                                    if let Some(s) = t
                                        .get("text")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.is_empty())
                                    {
                                        out.push(Event::Reasoning(s.to_owned()));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
            for tc in delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                // A negative index is meaningless; treat it like an absent one so the
                // call is matched by id or position instead.
                let index = tc
                    .get("index")
                    .and_then(Value::as_i64)
                    .and_then(|i| u64::try_from(i).ok());
                let id = tc.get("id").and_then(Value::as_str);
                let f = tc.get("function");
                let name = f
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let args = f
                    .and_then(|function| function.get("arguments"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let c = st.call_for(index, id);
                if !name.is_empty() {
                    c.name = name;
                }
                c.arguments.push_str(&args);
            }
        }
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            let r = match reason {
                "length" => FinishReason::Length,
                "content_filter" => FinishReason::ContentFilter,
                "tool_calls" | "function_call" => FinishReason::ToolCalls,
                _ => FinishReason::Stop,
            };
            st.finished = true;
            out.extend(st.flush(Some(r)));
        }
    }
    if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
        let prompt = u.get("prompt_tokens").and_then(Value::as_u64);
        let completion = u.get("completion_tokens").and_then(Value::as_u64);
        if let (Some(prompt_tokens), Some(completion_tokens)) = (prompt, completion) {
            out.push(Event::Usage {
                prompt_tokens,
                completion_tokens,
            });
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::{openrouter_price_sorted_body, parse_completion_response};
    use crate::config::{
        OpenRouterMaxPrice, OpenRouterMinThroughput, OpenRouterPreferences, OpenRouterSort,
    };
    use serde_json::{Value, json};

    #[test]
    fn adds_price_sort_without_provider_preferences() {
        assert_eq!(
            openrouter_price_sorted_body(&json!({"model": "test"}), None),
            json!({"model": "test", "provider": {"sort": "price"}})
        );
    }

    #[test]
    fn preserves_an_explicit_provider_sort() {
        let body = json!({"provider": {"sort": "throughput", "ignore": ["unreliable"]}});
        let sorted = openrouter_price_sorted_body(&body, None);
        assert_eq!(sorted["provider"]["sort"], "throughput");
        assert_eq!(sorted["provider"]["ignore"][0], "unreliable");
    }

    #[test]
    fn replaces_malformed_provider_preferences_with_price_sort() {
        assert_eq!(
            openrouter_price_sorted_body(&json!({"provider": "invalid"}), None),
            json!({"provider": {"sort": "price"}})
        );
    }

    #[test]
    fn leaves_non_object_request_bodies_unchanged() {
        let body = Value::Null;
        assert_eq!(openrouter_price_sorted_body(&body, None), body);
    }

    #[test]
    fn adds_configured_openrouter_cost_and_quality_constraints() {
        let preferences = OpenRouterPreferences {
            sort: Some(OpenRouterSort::Throughput),
            max_price: Some(OpenRouterMaxPrice {
                prompt: Some(0.25),
                completion: Some(1.5),
                request: Some(0.01),
                image: Some(0.05),
            }),
            ignore: vec!["slow-provider".into()],
            quantizations: vec!["fp16".into(), "bf16".into()],
            preferred_min_throughput: Some(OpenRouterMinThroughput { p90: Some(50.0) }),
        };
        let actual = openrouter_price_sorted_body(&json!({"model": "m"}), Some(&preferences));
        assert_eq!(
            actual["provider"],
            json!({
                "sort": "throughput",
                "max_price": {"prompt": 0.25, "completion": 1.5, "request": 0.01, "image": 0.05},
                "ignore": ["slow-provider"],
                "quantizations": ["fp16", "bf16"],
                "preferred_min_throughput": {"p90": 50.0}
            })
        );
    }

    #[test]
    fn supports_openrouter_price_throughput_and_latency_sort_modes() {
        for (sort, expected) in [
            (OpenRouterSort::Price, "price"),
            (OpenRouterSort::Throughput, "throughput"),
            (OpenRouterSort::Latency, "latency"),
        ] {
            let preferences = OpenRouterPreferences {
                sort: Some(sort),
                ..OpenRouterPreferences::default()
            };
            assert_eq!(
                openrouter_price_sorted_body(&json!({}), Some(&preferences))["provider"]["sort"],
                expected
            );
        }
    }

    #[test]
    fn configured_preferences_fill_only_unspecified_request_fields() {
        let preferences = OpenRouterPreferences {
            sort: Some(OpenRouterSort::Price),
            max_price: Some(OpenRouterMaxPrice {
                prompt: Some(0.25),
                completion: None,
                request: None,
                image: None,
            }),
            ignore: vec!["configured-ignore".into()],
            quantizations: vec!["fp16".into()],
            preferred_min_throughput: None,
        };
        let actual = openrouter_price_sorted_body(
            &json!({"provider": {
                "sort": "throughput",
                "max_price": {"prompt": 9.0},
                "ignore": ["request-ignore"],
                "quantizations": ["bf16"]
            }}),
            Some(&preferences),
        );
        assert_eq!(actual["provider"]["sort"], "throughput");
        assert_eq!(actual["provider"]["max_price"]["prompt"], 9.0);
        assert_eq!(actual["provider"]["ignore"][0], "request-ignore");
        assert_eq!(actual["provider"]["quantizations"][0], "bf16");
        assert!(actual["provider"].get("preferred_min_throughput").is_none());
    }

    #[test]
    fn empty_and_partial_preferences_are_safe() {
        let empty = OpenRouterPreferences::default();
        assert_eq!(
            openrouter_price_sorted_body(&json!({"model": "m"}), Some(&empty)),
            json!({"model": "m", "provider": {"sort": "price"}})
        );
        let partial = OpenRouterPreferences {
            max_price: Some(OpenRouterMaxPrice {
                prompt: None,
                completion: Some(1.0),
                request: None,
                image: None,
            }),
            ..OpenRouterPreferences::default()
        };
        assert_eq!(
            openrouter_price_sorted_body(&json!({}), Some(&partial))["provider"]["max_price"],
            json!({"completion": 1.0})
        );
    }

    #[test]
    fn completed_responses_report_provider_errors_and_missing_choices() {
        assert!(parse_completion_response(&json!({"error": {"message": "rejected"}})).is_err());
        assert!(parse_completion_response(&json!({"choices": []})).is_err());
    }

    #[tokio::test]
    async fn batch_ref_requires_openrouter_and_an_api_key() {
        use crate::config::Dialect;

        let generic = super::Compat::new(
            reqwest::Client::new(),
            "http://127.0.0.1/v1",
            Some("key".into()),
            Dialect::Generic,
        );
        assert!(generic.batch_ref(&json!({})).await.is_err());

        let keyless = super::Compat::new(
            reqwest::Client::new(),
            "http://127.0.0.1/v1",
            None,
            Dialect::Generic,
        )
        .with_openrouter_preferences(true, None);
        assert!(keyless.batch_ref(&json!({})).await.is_err());
    }
}
