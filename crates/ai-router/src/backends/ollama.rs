//! Ollama native API: `/api/chat` (NDJSON stream), `/api/generate` (FIM),
//! `/api/tags`, `/api/ps`, `/api/show`. The native API is used instead of
//! Ollama's OpenAI shim because it accepts `num_ctx` and `keep_alive`.

use super::{BackendError, EventStream, ThinkSplitter, classify_http_error, from_reqwest, lines};
use crate::ir::{Conversation, Role, ToolCall, new_tool_call_id};
use crate::ollama_catalog::OllamaModelInfo;
use crate::openai::{Event, FinishReason, Params, render_tools};
use crate::{debug, warn};
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use std::time::Duration;

const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Clone)]
pub struct Ollama {
    client: reqwest::Client,
    base: String,
}

#[derive(Debug, Clone, Default)]
pub struct ChatOptions {
    pub model: String,
    pub num_ctx: Option<u32>,
    pub keep_alive: Option<String>,
    /// Ollama's `think`; sent only when set (the caller checks the capability).
    pub think: Option<bool>,
    pub params: Params,
    /// Send the conversation's tool definitions (false for internal stages).
    pub with_tools: bool,
}

/// Ollama's own tag form: `name` -> `name:latest`.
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
pub fn keep_alive_value(s: &str) -> Value {
    match s.trim().parse::<i64>() {
        Ok(n) => json!(n),
        Err(_) => json!(s.trim()),
    }
}

impl Ollama {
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
        let body = r.text().await.map_err(|e| from_reqwest(e, &what))?;
        if status >= 400 {
            return Err(classify_http_error(status, &body, None));
        }
        serde_json::from_str(&body).map_err(|e| BackendError::Stream(format!("{what}: {e}")))
    }

    /// Models present on the host (health check).
    pub async fn tags(&self) -> Result<Vec<String>, BackendError> {
        Ok(model_names(&self.get_json("/api/tags").await?))
    }

    /// Installed model identity and size for persistent ranking.
    pub async fn model_catalog(&self) -> Result<Vec<OllamaModelInfo>, BackendError> {
        model_catalog(&self.get_json("/api/tags").await?)
    }

    /// Models currently loaded in memory (warm).
    pub async fn loaded(&self) -> Result<Vec<String>, BackendError> {
        Ok(model_names(&self.get_json("/api/ps").await?))
    }

    /// Capabilities as reported by the model (`completion`, `tools`,
    /// `thinking`, `insert`, `vision`, ...).
    pub async fn capabilities(&self, model: &str) -> Result<Vec<String>, BackendError> {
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

    pub async fn chat(
        &self,
        conv: &Conversation,
        opts: &ChatOptions,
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
            let body = r.text().await.unwrap_or_default();
            return Err(classify_http_error(status, &body, None));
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
        if let Some(num_gpu) = num_gpu {
            body["options"] = json!({"num_gpu": num_gpu});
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
    Ok(models
        .iter()
        .filter_map(|model| {
            let name = model
                .get("name")
                .or_else(|| model.get("model"))?
                .as_str()?
                .to_owned();
            Some(OllamaModelInfo {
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
        .collect())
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
pub fn chat_body(conv: &Conversation, opts: &ChatOptions) -> Value {
    let mut names = std::collections::HashMap::new();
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
                    names.insert(c.id.clone(), c.name.clone());
                    let args: Value =
                        serde_json::from_str(&c.arguments).unwrap_or_else(|_| json!({}));
                    json!({"id": c.id, "function": {"name": c.name, "arguments": args}})
                })
                .collect();
            o.insert("tool_calls".into(), Value::Array(calls));
        }
        if let Some(id) = &m.tool_call_id {
            o.insert("tool_call_id".into(), id.clone().into());
            if let Some(n) = names.get(id) {
                o.insert("tool_name".into(), n.clone().into());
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
pub fn parse_line(line: &str, st: &mut StreamState) -> Result<Vec<Event>, BackendError> {
    let line = line.trim();
    if line.is_empty() {
        return Ok(vec![]);
    }
    let v: Value = serde_json::from_str(line)
        .map_err(|e| BackendError::Stream(format!("bad NDJSON line: {e}")))?;
    if let Some(e) = v.get("error") {
        return Err(BackendError::Stream(
            e.as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| e.to_string()),
        ));
    }
    let mut out = Vec::new();
    if let Some(msg) = v.get("message") {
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
        if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
            for c in calls {
                let f = c.get("function").unwrap_or(c);
                let Some(name) = f.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let arguments = match f.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(a) if !a.is_null() => a.to_string(),
                    _ => "{}".into(),
                };
                st.saw_tool_call = true;
                out.push(Event::ToolCall(ToolCall {
                    id: new_tool_call_id(),
                    name: name.to_owned(),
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
mod tests {
    use super::*;
    use crate::ir::{Image, Message, ToolDef};

    #[test]
    fn model_name_and_keep_alive_normalization() {
        assert_eq!(normalize_model("lfm3"), "lfm3:latest");
        assert_eq!(normalize_model("qwen3.6:35b-a3b"), "qwen3.6:35b-a3b");
        assert_eq!(
            normalize_model("JetBrains/Mellum-4b-sft-all"),
            "JetBrains/Mellum-4b-sft-all:latest"
        );
        assert_eq!(keep_alive_value("-1"), json!(-1));
        assert_eq!(keep_alive_value("30m"), json!("30m"));
    }

    fn conv() -> Conversation {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::System, "sys"));
        let mut u = Message::text(Role::User, "look");
        u.images.push(Image {
            url: "data:image/png;base64,QUJD".into(),
        });
        u.images.push(Image {
            url: "https://example.com/x.png".into(),
        });
        c.messages.push(u);
        let mut a = Message::text(Role::Assistant, "");
        a.tool_calls.push(ToolCall {
            id: "rt_1".into(),
            name: "read_file".into(),
            arguments: r#"{"path":"a"}"#.into(),
        });
        c.messages.push(a);
        let mut t = Message::text(Role::Tool, "body");
        t.tool_call_id = Some("rt_1".into());
        c.messages.push(t);
        c.tools.push(ToolDef {
            name: "read_file".into(),
            description: None,
            parameters: None,
        });
        c
    }

    #[test]
    fn think_is_sent_only_when_set() {
        let on = ChatOptions {
            model: "m".into(),
            think: Some(true),
            ..Default::default()
        };
        assert_eq!(chat_body(&conv(), &on)["think"], true);
        let off = ChatOptions {
            think: Some(false),
            ..on.clone()
        };
        assert_eq!(chat_body(&conv(), &off)["think"], false);
        let unset = ChatOptions { think: None, ..on };
        assert!(chat_body(&conv(), &unset).get("think").is_none());
    }

    #[test]
    fn chat_body_shape() {
        let opts = ChatOptions {
            model: "m".into(),
            num_ctx: Some(32768),
            keep_alive: Some("30m".into()),
            think: None,
            params: Params {
                max_tokens: Some(100),
                temperature: Some(0.2),
                stop: vec!["x".into()],
                ..Default::default()
            },
            with_tools: true,
        };
        let b = chat_body(&conv(), &opts);
        assert_eq!(b["stream"], true);
        assert_eq!(b["options"]["num_ctx"], 32768);
        assert_eq!(b["options"]["num_predict"], 100);
        assert_eq!(b["keep_alive"], "30m");
        assert_eq!(b["messages"][1]["images"], json!(["QUJD"]));
        assert_eq!(
            b["messages"][2]["tool_calls"][0]["function"]["arguments"],
            json!({"path": "a"})
        );
        assert_eq!(b["messages"][3]["tool_name"], "read_file");
        assert_eq!(b["tools"][0]["function"]["name"], "read_file");
        assert!(!b.to_string().contains("thinking"));

        let no_tools = chat_body(
            &conv(),
            &ChatOptions {
                with_tools: false,
                ..opts
            },
        );
        assert!(no_tools.get("tools").is_none());
    }

    fn parse_all(lines: &[&str]) -> Vec<Event> {
        let mut st = StreamState::default();
        let mut out = Vec::new();
        for l in lines {
            out.extend(parse_line(l, &mut st).unwrap());
        }
        out.extend(st.finish());
        out
    }

    #[test]
    fn parses_thinking_text_and_done() {
        let evs = parse_all(&[
            r#"{"message":{"role":"assistant","content":"","thinking":"hmm"},"done":false}"#,
            r#"{"message":{"role":"assistant","content":"Hi"},"done":false}"#,
            r#"{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":5,"eval_count":2}"#,
        ]);
        assert_eq!(
            evs,
            vec![
                Event::Reasoning("hmm".into()),
                Event::Text("Hi".into()),
                Event::Usage {
                    prompt_tokens: 5,
                    completion_tokens: 2
                },
                Event::Done(FinishReason::Stop),
            ]
        );
    }

    #[test]
    fn parses_tool_calls_with_router_ids() {
        let evs = parse_all(&[
            r#"{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"read_file","arguments":{"path":"a"}}}]},"done":false}"#,
            r#"{"done":true,"done_reason":"stop"}"#,
        ]);
        let calls: Vec<&ToolCall> = evs
            .iter()
            .filter_map(|e| match e {
                Event::ToolCall(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].id.starts_with("rt_"));
        assert_eq!(calls[0].arguments, r#"{"path":"a"}"#);
        assert_eq!(evs.last(), Some(&Event::Done(FinishReason::ToolCalls)));
    }

    #[test]
    fn inline_think_tags_are_split_and_truncation_is_reported() {
        let evs = parse_all(&[
            r#"{"message":{"content":"<think>a"},"done":false}"#,
            r#"{"message":{"content":"b</think>c"},"done":false}"#,
        ]);
        assert_eq!(
            evs,
            vec![
                Event::Reasoning("a".into()),
                Event::Reasoning("b".into()),
                Event::Text("c".into()),
                Event::Done(FinishReason::Length)
            ]
        );
    }

    #[test]
    fn error_line_is_an_error() {
        let mut st = StreamState::default();
        let e =
            parse_line(r#"{"error":"model requires more system memory"}"#, &mut st).unwrap_err();
        assert!(e.to_string().contains("system memory"));
    }

    /// Serves one request with `raw` as the whole HTTP response, then hangs up.
    fn one_shot(raw: &str) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let raw = raw.to_owned();
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = [0u8; 8192];
            let _ = socket.read(&mut request);
            let _ = socket.write_all(raw.as_bytes());
        });
        base
    }

    fn response(status: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    /// Declares 100 bytes and sends 5.
    const CUT_SHORT: &str =
        "HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\nshort";

    fn host(raw: &str) -> Ollama {
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        Ollama::new(client, &one_shot(raw))
    }

    #[test]
    fn model_catalog_reads_identity_and_rejects_missing_models_array() {
        let catalog = model_catalog(&json!({
            "models": [{"name": "small:latest", "digest": "abc", "size": 123}]
        }))
        .unwrap();
        assert_eq!(catalog.len(), 1);
        assert_eq!(catalog[0].name, "small:latest");
        assert_eq!(catalog[0].digest, "abc");
        assert_eq!(catalog[0].size, 123);
        assert!(model_catalog(&json!({})).is_err());
    }

    #[tokio::test]
    async fn listing_models_reports_errors_by_kind() {
        let failed = host(&response(
            "500 Internal Server Error",
            r#"{"error":"boom"}"#,
        ));
        assert_eq!(failed.tags().await.expect_err("status").kind(), "server");
        let not_json = host(&response("200 OK", "not json"));
        assert_eq!(not_json.tags().await.expect_err("json").kind(), "stream");
        let cut = host(CUT_SHORT);
        assert!(cut.loaded().await.is_err(), "a cut-off body is an error");
    }

    #[tokio::test]
    async fn the_capability_probe_reports_errors_and_tolerates_missing_fields() {
        let failed = host(&response(
            "404 Not Found",
            r#"{"error":"model x not found"}"#,
        ));
        let missing = failed.capabilities("x").await.expect_err("status");
        assert_eq!(missing.kind(), "model_missing");
        let not_json = host(&response("200 OK", "{"));
        assert_eq!(
            not_json.capabilities("x").await.expect_err("json").kind(),
            "stream"
        );
        let cut = host(CUT_SHORT);
        assert!(cut.capabilities("x").await.is_err());
        let bare = host(&response("200 OK", "{}"));
        assert!(bare.capabilities("x").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_chat_that_never_reaches_the_host_or_is_refused_is_an_error() {
        let hung_up = host("");
        let conv = Conversation::default();
        let opts = ChatOptions {
            model: "m".into(),
            num_ctx: None,
            keep_alive: None,
            think: None,
            params: Params::default(),
            with_tools: false,
        };
        assert_eq!(
            hung_up
                .chat(&conv, &opts)
                .await
                .err()
                .expect("no answer")
                .kind(),
            "unreachable"
        );
        let refused = host(&response("500 Internal Server Error", "{}"));
        assert_eq!(
            refused
                .chat(&conv, &opts)
                .await
                .err()
                .expect("status")
                .kind(),
            "server"
        );
    }

    #[tokio::test]
    async fn fill_in_the_middle_reports_each_failure_and_knows_length() {
        let timeout = Duration::from_secs(5);
        let run = |raw: String| async move {
            host(&raw)
                .generate_fim("m", "a", "b", json!({}), Some("5m"), timeout)
                .await
        };
        let failed = run(response("500 Internal Server Error", "{}")).await;
        assert_eq!(failed.expect_err("status").kind(), "server");
        let model_error = run(response("200 OK", r#"{"error":"model crashed"}"#)).await;
        assert_eq!(model_error.expect_err("error field").kind(), "stream");
        let not_json = run(response("200 OK", "{")).await;
        assert_eq!(not_json.expect_err("json").kind(), "stream");
        let cut = run(CUT_SHORT.to_owned()).await;
        assert!(cut.is_err());
        let cut_off = run(response(
            "200 OK",
            r#"{"response":"fn a() {","done_reason":"length"}"#,
        ))
        .await;
        let (text, finish) = cut_off.unwrap();
        assert_eq!((text.as_str(), finish), ("fn a() {", FinishReason::Length));
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let refused = Ollama::new(client, "http://127.0.0.1:1");
        let gone = refused
            .generate_fim("m", "a", "b", json!({}), None, timeout)
            .await;
        assert_eq!(gone.expect_err("refused").kind(), "unreachable");
    }

    #[tokio::test]
    async fn a_failed_warm_up_is_logged_and_never_raised() {
        host(&response("500 Internal Server Error", "{}"))
            .warm("m", "-1", None)
            .await;
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        Ollama::new(client, "http://127.0.0.1:1")
            .warm("m", "-1", None)
            .await;
    }

    #[test]
    fn top_p_is_forwarded_as_an_option() {
        let opts = ChatOptions {
            model: "m".into(),
            num_ctx: None,
            keep_alive: None,
            think: None,
            params: Params {
                top_p: Some(0.5),
                ..Default::default()
            },
            with_tools: false,
        };
        let body = chat_body(&Conversation::default(), &opts);
        assert_eq!(body["options"]["top_p"], 0.5);
    }

    #[tokio::test]
    async fn the_capability_probe_of_a_refused_host_is_unreachable() {
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let refused = Ollama::new(client, "http://127.0.0.1:1");
        assert_eq!(
            refused.capabilities("x").await.expect_err("refused").kind(),
            "unreachable"
        );
    }

    #[tokio::test]
    async fn model_names_may_come_from_the_model_field() {
        let listed = host(&response(
            "200 OK",
            r#"{"models":[{"model":"m1"},{"name":"m2"}]}"#,
        ));
        assert_eq!(listed.tags().await.unwrap(), ["m1", "m2"]);
    }

    #[test]
    fn history_with_unparseable_arguments_and_unknown_results_still_renders() {
        let mut conv = Conversation::default();
        conv.messages
            .push(crate::ir::Message::text(Role::User, "q"));
        let mut call_turn = crate::ir::Message::text(Role::Assistant, "");
        call_turn.tool_calls.push(ToolCall {
            id: "c1".into(),
            name: "ls".into(),
            arguments: "not json".into(),
        });
        conv.messages.push(call_turn);
        conv.messages.push(crate::ir::Message {
            role: Role::Tool,
            text: "r".into(),
            images: vec![],
            tool_calls: vec![],
            tool_call_id: Some("zzz".into()),
            artifact: None,
        });
        let opts = ChatOptions {
            model: "m".into(),
            num_ctx: None,
            keep_alive: None,
            think: None,
            params: Params::default(),
            with_tools: false,
        };
        let body = chat_body(&conv, &opts);
        let messages = body["messages"].as_array().unwrap();
        let call = messages
            .iter()
            .find_map(|m| m.get("tool_calls"))
            .expect("the call is replayed");
        assert_eq!(call[0]["function"]["arguments"], json!({}));
        let result = messages.last().unwrap();
        assert!(result.get("tool_name").is_none(), "{result}");
    }

    #[test]
    fn stream_lines_are_read_leniently_and_errors_are_kept() {
        let mut st = StreamState::default();
        assert!(parse_line("   ", &mut st).unwrap().is_empty());
        let object_error = parse_line(r#"{"error":{"message":"boom"}}"#, &mut st).unwrap_err();
        assert_eq!(object_error.kind(), "stream");
        assert!(object_error.to_string().contains("boom"), "{object_error}");
        let text_error = parse_line(r#"{"error":"model crashed"}"#, &mut st).unwrap_err();
        assert!(
            text_error.to_string().contains("model crashed"),
            "{text_error}"
        );

        let nameless = parse_line(
            r#"{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"arguments":{}}}]},"done":false}"#,
            &mut st,
        )
        .unwrap();
        assert!(nameless.is_empty(), "{nameless:?}");

        let mut st = StreamState::default();
        let calls = parse_line(
            r#"{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{\"a\":1}"}},{"function":{"name":"g"}}]},"done":true,"done_reason":"stop"}"#,
            &mut st,
        )
        .unwrap();
        let args: Vec<String> = calls
            .iter()
            .filter_map(|e| match e {
                Event::ToolCall(c) => Some(c.arguments.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(args, [r#"{"a":1}"#, "{}"]);

        let mut plain = StreamState::default();
        let cut = parse_line(r#"{"done":true,"done_reason":"length"}"#, &mut plain).unwrap();
        assert_eq!(cut.last(), Some(&Event::Done(FinishReason::Length)));
    }
}
