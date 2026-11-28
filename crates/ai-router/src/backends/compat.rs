//! OpenAI-compatible Chat Completions backend (Anthropic and Gemini via their
//! compatibility endpoints, llama-server, vLLM, OpenRouter, ...).

use super::{
    BackendError, EventStream, ThinkSplitter, classify_http_error, from_reqwest, lines, retry_after,
};
use crate::config::Dialect;
use crate::ir::{ToolCall, new_tool_call_id};
use crate::openai::{Event, FinishReason};
use futures_util::StreamExt;
use serde_json::Value;

#[derive(Clone)]
pub struct Compat {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    dialect: Dialect,
}

impl Compat {
    pub fn new(
        client: reqwest::Client,
        base_url: &str,
        api_key: Option<String>,
        dialect: Dialect,
    ) -> Self {
        Compat {
            client,
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
            dialect,
        }
    }

    /// Sends a streaming request (the body must have `stream: true`).
    pub async fn chat(&self, body: Value) -> Result<EventStream, BackendError> {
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
        let mut req = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(key)
            .json(&body);
        if self.dialect == Dialect::Anthropic {
            req = req
                .header("x-api-key", key)
                .header("anthropic-version", "2023-06-01");
        }
        let r = req.send().await.map_err(|e| from_reqwest(e, &what))?;
        let status = r.status().as_u16();
        if status >= 400 {
            let ra = retry_after(r.headers());
            let text = r.text().await.unwrap_or_default();
            return Err(classify_http_error(status, &text, ra));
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
}

#[derive(Default)]
struct PendingCall {
    index: Option<u64>,
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
pub struct SseState {
    calls: Vec<PendingCall>,
    think: ThinkSplitter,
    pub finished: bool,
    finish: Option<FinishReason>,
}

impl SseState {
    fn call_for(&mut self, index: Option<u64>, id: Option<&str>) -> &mut PendingCall {
        let id = id.filter(|s| !s.is_empty());
        let pos = match (index, id) {
            (Some(i), _) => self.calls.iter().position(|c| c.index == Some(i)),
            (None, Some(id)) => self.calls.iter().position(|c| c.id == id),
            (None, None) => self.calls.len().checked_sub(1),
        };
        let pos = pos.unwrap_or_else(|| {
            self.calls.push(PendingCall {
                index,
                ..Default::default()
            });
            self.calls.len() - 1
        });
        let c = &mut self.calls[pos];
        if let (true, Some(id)) = (c.id.is_empty(), id) {
            c.id = id.to_owned();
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
        let reason = if had_calls {
            FinishReason::ToolCalls
        } else {
            reason.unwrap_or(FinishReason::Stop)
        };
        self.finish = Some(reason);
        out
    }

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

/// One SSE line -> events. Pure; unit-tested. `Done` is emitted by `finish`
/// so that a trailing usage-only chunk is not lost.
pub fn parse_sse_line(line: &str, st: &mut SseState) -> Result<Vec<Event>, BackendError> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(vec![]);
    };
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(vec![]);
    }
    let v: Value = serde_json::from_str(data)
        .map_err(|e| BackendError::Stream(format!("bad SSE data: {e}")))?;
    if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
        let body = serde_json::json!({ "error": err }).to_string();
        let status = err.get("code").and_then(Value::as_u64).unwrap_or(500) as u16;
        let status = if (400..=599).contains(&status) {
            status
        } else {
            500
        };
        return Err(match classify_http_error(status, &body, None) {
            e @ BackendError::Quota { .. } => e,
            e => BackendError::Stream(e.to_string()),
        });
    }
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
                let index = tc
                    .get("index")
                    .and_then(Value::as_i64)
                    .and_then(|i| u64::try_from(i).ok());
                let id = tc.get("id").and_then(Value::as_str);
                let f = tc.get("function");
                let name = f
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let args = f
                    .and_then(|f| f.get("arguments"))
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
        let p = u.get("prompt_tokens").and_then(Value::as_u64);
        let c = u.get("completion_tokens").and_then(Value::as_u64);
        if let (Some(p), Some(c)) = (p, c) {
            out.push(Event::Usage {
                prompt_tokens: p,
                completion_tokens: c,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool_calls(evs: &[Event]) -> Vec<ToolCall> {
        evs.iter()
            .filter_map(|e| match e {
                Event::ToolCall(c) => Some(c.clone()),
                _ => None,
            })
            .collect()
    }

    fn run(lines: &[&str]) -> Vec<Event> {
        let mut st = SseState::default();
        let mut out = Vec::new();
        for l in lines {
            out.extend(parse_sse_line(l, &mut st).unwrap());
        }
        out.extend(st.finish());
        out
    }

    #[test]
    fn text_reasoning_usage_and_done() {
        let evs = run(&[
            r#"data: {"choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"hm"}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"content":"Hel"}}]}"#,
            "",
            r#"data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}"#,
            r#"data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#,
            "data: [DONE]",
        ]);
        assert_eq!(
            evs,
            vec![
                Event::Reasoning("hm".into()),
                Event::Text("Hel".into()),
                Event::Text("lo".into()),
                Event::Usage {
                    prompt_tokens: 3,
                    completion_tokens: 2
                },
                Event::Done(FinishReason::Stop),
            ]
        );
    }

    #[test]
    fn streamed_tool_call_arguments_are_assembled_and_reidentified() {
        let evs = run(&[
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"toolu_1","type":"function","function":{"name":"read_file","arguments":""}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a\"}"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ]);
        let calls = tool_calls(&evs);
        assert_eq!(calls.len(), 1);
        let id = calls[0].id.clone();
        assert!(id.starts_with("rt_"), "{id}");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments, r#"{"path":"a"}"#);
        assert_eq!(evs.last(), Some(&Event::Done(FinishReason::ToolCalls)));
    }

    #[test]
    fn parallel_calls_by_index() {
        let evs = run(&[
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":"{}"}},{"index":1,"id":"b","function":{"name":"g","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
        ]);
        let names: Vec<_> = evs
            .iter()
            .filter_map(|e| {
                if let Event::ToolCall(c) = e {
                    Some(c.name.as_str())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(names, ["f", "g"]);
    }

    #[test]
    fn missing_finish_is_a_cutoff() {
        let evs = run(&[r#"data: {"choices":[{"delta":{"content":"x"}}]}"#]);
        assert_eq!(evs.last(), Some(&Event::Done(FinishReason::Length)));
    }

    #[test]
    fn in_stream_quota_error_stays_a_quota_error() {
        let mut st = SseState::default();
        let e = parse_sse_line(r#"data: {"error":{"code":429,"message":"quota exceeded","status":"RESOURCE_EXHAUSTED"}}"#, &mut st).unwrap_err();
        assert!(e.is_quota(), "{e:?}");
        let e = parse_sse_line(r#"data: {"error":{"message":"boom"}}"#, &mut st).unwrap_err();
        assert_eq!(e.kind(), "stream");
    }

    #[test]
    fn mistral_style_content_parts() {
        let evs = run(&[
            r#"data: {"choices":[{"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"t"}]},{"type":"text","text":"x"}]},"finish_reason":"stop"}]}"#,
        ]);
        assert_eq!(
            evs,
            vec![
                Event::Reasoning("t".into()),
                Event::Text("x".into()),
                Event::Done(FinishReason::Stop)
            ]
        );
    }

    #[tokio::test]
    async fn a_missing_key_is_a_configuration_error_before_any_request() {
        let c = Compat::new(
            reqwest::Client::new(),
            "https://example.test/v1",
            None,
            Dialect::Generic,
        );
        let e = c.chat(json!({})).await.err().expect("no key is an error");
        assert_eq!(e.kind(), "not_configured");
        assert!(e.to_string().contains("https://example.test/v1"), "{e}");
    }

    #[test]
    fn tool_call_fragments_find_their_call_by_id_or_by_position() {
        let evs = run(&[
            r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"a","function":{"name":"f","arguments":"{"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"b","function":{"name":"g","arguments":"{}"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"a","function":{"arguments":"}"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":""}}]}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ]);
        let calls = tool_calls(&evs);
        let shape: Vec<(&str, &str)> = calls
            .iter()
            .map(|c| (c.name.as_str(), c.arguments.as_str()))
            .collect();
        assert_eq!(shape, [("f", "{}"), ("g", "{}")]);
    }

    #[test]
    fn a_fragment_with_neither_index_nor_id_starts_a_call_and_empty_arguments_become_an_object() {
        let evs = run(&[
            r#"data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"h"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":5,"function":{"arguments":"x"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ]);
        let calls = tool_calls(&evs);
        assert_eq!(calls.len(), 1, "the call without a name is dropped");
        assert_eq!(calls[0].name, "h");
        assert_eq!(calls[0].arguments, "{}");
    }

    #[test]
    fn errors_inside_the_stream_keep_their_meaning_and_bad_json_is_a_stream_error() {
        let kind = |line: &str| {
            parse_sse_line(line, &mut SseState::default())
                .unwrap_err()
                .kind()
        };
        assert_eq!(kind("data: {not json"), "stream");
        assert_eq!(kind(r#"data: {"error":{"message":"boom"}}"#), "stream");
        assert_eq!(
            kind(r#"data: {"error":{"code":200,"message":"odd"}}"#),
            "stream"
        );
        assert_eq!(
            kind(r#"data: {"error":{"code":429,"message":"slow down"}}"#),
            "quota"
        );
    }

    #[test]
    fn content_parts_without_text_add_nothing() {
        let evs = run(&[
            r#"data: {"choices":[{"delta":{"content":[{"type":"text"},{"type":"image","url":"x"},{"type":"thinking","thinking":[{"type":"text"},{"type":"text","text":""}]}]}}]}"#,
            r#"data: {"choices":[{"delta":{"content":""}}]}"#,
            r#"data: {"choices":[]}"#,
            r#"data: {"choices":[{"delta":{"content":null}}]}"#,
        ]);
        assert_eq!(evs, vec![Event::Done(FinishReason::Length)]);
    }

    #[test]
    fn finish_reasons_map_to_the_router_vocabulary() {
        for (wire, want) in [
            ("length", FinishReason::Length),
            ("content_filter", FinishReason::ContentFilter),
            ("function_call", FinishReason::ToolCalls),
            ("something_new", FinishReason::Stop),
        ] {
            let line =
                format!(r#"data: {{"choices":[{{"delta":{{}},"finish_reason":"{wire}"}}]}}"#);
            assert_eq!(run(&[&line]), vec![Event::Done(want)], "{wire}");
        }
    }

    #[test]
    fn partial_chunks_without_their_usual_fields_are_passed_over() {
        let evs = run(&[
            r#"data: {"choices":[{"index":0,"finish_reason":"stop"}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"reasoning":""}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"reasoning":"weighing it"}}]}"#,
            r#"data: {"choices":[],"usage":{"prompt_tokens":1}}"#,
        ]);
        assert_eq!(
            evs,
            vec![
                Event::Reasoning("weighing it".into()),
                Event::Done(FinishReason::Stop),
            ]
        );
    }
}
