//! Test harness: mock Ollama and mock OpenAI-compatible servers on loopback,
//! plus the real router served on an ephemeral port.

#[path = "unit_process.rs"]
pub mod process;

use ai_router::config::Config;
use ai_router::router::App;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use std::collections::HashMap;

use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub enum Reply {
    /// "reply from <model>"
    Echo,
    Text(String),
    PerModel(HashMap<String, String>),
    ToolCall {
        name: String,
        args: Value,
    },
}

#[derive(Clone)]
pub struct Behavior {
    pub status: Option<u16>,
    /// Status and body for requests naming one model, instead of `status`.
    pub model_errors: HashMap<String, (u16, String)>,
    /// Status of `/api/show` (the capability probe) when set.
    pub show_status: Option<u16>,
    /// Per-model errors returned on successive requests, then no error.
    pub model_error_sequences: HashMap<String, Vec<(u16, String)>>,
    /// Per-model outcomes; `None` explicitly allows that request to succeed.
    pub model_outcome_sequences: HashMap<String, Vec<Option<(u16, String)>>>,
    /// Holds every chat response back for this long (to exercise the first-event timeout).
    pub delay: Option<std::time::Duration>,
    /// Holds back only the compat responses that name this model.
    pub model_delays: HashMap<String, std::time::Duration>,
    /// Sends this body verbatim with status 200 instead of a reply.
    pub raw: Option<String>,
    /// Sends a verbatim response for successive requests naming each model.
    pub model_raw: HashMap<String, String>,
    /// Emits a valid answer event followed by an Ollama stream error event.
    pub stream_error_after_answer: Option<String>,
    /// Per-model stream outcomes on successive requests: `Some(message)` answers then fails
    /// mid-stream, `None` replies normally.
    pub model_stream_sequences: HashMap<String, Vec<Option<String>>>,

    pub error_body: String,
    /// Response label for the code-mode intent classifier.
    pub classifier_reply: Option<String>,
    pub reply: Reply,
    pub thinking: Option<String>,
    pub generate: String,
    /// `stop_type` that llama-server's `/completion` reports (`eos`, `limit`, ...).
    pub llama_stop: String,
}

impl Default for Behavior {
    fn default() -> Self {
        Behavior {
            status: None,
            model_errors: HashMap::new(),
            show_status: None,
            model_error_sequences: HashMap::new(),
            model_outcome_sequences: HashMap::new(),
            delay: None,
            model_delays: HashMap::new(),
            raw: None,
            model_raw: HashMap::new(),
            stream_error_after_answer: None,
            model_stream_sequences: HashMap::new(),

            error_body: "{}".into(),
            classifier_reply: Some("CODING".into()),
            reply: Reply::Echo,
            thinking: None,
            generate: "completion!".into(),
            llama_stop: "eos".into(),
        }
    }
}

pub struct MockState {
    pub behavior: Mutex<Behavior>,
    pub seen: Mutex<Vec<(String, Value)>>,
    pub model_calls: Mutex<HashMap<String, usize>>,
    pub models: Vec<String>,
    pub tool_models: Vec<String>,
    pub thinking_models: Vec<String>,
    pub vision_models: Vec<String>,
}

#[derive(Clone)]
pub struct Mock {
    pub state: Arc<MockState>,
    pub url: String,
}

impl Mock {
    pub fn set(&self, f: impl FnOnce(&mut Behavior)) {
        f(&mut self.state.behavior.lock().expect("test setup failed"));
    }

    /// Bodies received on `path`, oldest first.
    pub fn seen(&self, path: &str) -> Vec<Value> {
        self.state
            .seen
            .lock()
            .expect("test setup failed")
            .iter()
            .filter(|(p, _)| p == path)
            .map(|(_, b)| b.clone())
            .collect()
    }

    pub fn count(&self, path: &str) -> usize {
        self.seen(path).len()
    }
}

fn model_error(s: &MockState, behavior: &Behavior, model: &str) -> Option<(u16, String)> {
    if let Some(sequence) = behavior.model_outcome_sequences.get(model) {
        let mut calls = s.model_calls.lock().expect("test setup failed");
        let index = calls.entry(model.to_owned()).or_insert(0);
        let outcome = sequence.get(*index).cloned().flatten();
        *index += 1;
        return outcome;
    }
    if let Some(sequence) = behavior.model_error_sequences.get(model) {
        let mut calls = s.model_calls.lock().expect("test setup failed");
        let index = calls.entry(model.to_owned()).or_insert(0);
        let error = sequence.get(*index).cloned();
        *index += 1;
        return error;
    }
    behavior.model_errors.get(model).cloned()
}

fn model_stream_error(s: &MockState, behavior: &Behavior, model: &str) -> Option<String> {
    let sequence = behavior.model_stream_sequences.get(model)?;
    let mut calls = s.model_calls.lock().expect("test setup failed");
    let index = calls.entry(format!("stream:{model}")).or_insert(0);
    let outcome = sequence.get(*index).cloned().flatten();
    *index += 1;
    outcome
}

fn reply_text(b: &Behavior, model: &str) -> String {
    match &b.reply {
        Reply::Echo => format!("reply from {model}"),
        Reply::Text(t) => t.clone(),
        Reply::PerModel(m) => m
            .get(model)
            .cloned()
            .unwrap_or_else(|| format!("reply from {model}")),
        Reply::ToolCall { .. } => String::new(),
    }
}

async fn tags(State(s): State<Arc<MockState>>) -> Json<Value> {
    Json(json!({"models": s.models.iter().map(|m| json!({"name": m})).collect::<Vec<_>>()}))
}

async fn ps() -> Json<Value> {
    Json(json!({"models": []}))
}

async fn show(State(s): State<Arc<MockState>>, Json(body): Json<Value>) -> Response {
    if let Some(code) = s.behavior.lock().expect("test setup failed").show_status {
        return (StatusCode::from_u16(code).expect("test setup failed"), "{}").into_response();
    }
    let m = body["model"].as_str().unwrap_or("").to_owned();
    let mut caps = vec!["completion"];
    if s.tool_models.contains(&m) {
        caps.push("tools");
    }
    if s.thinking_models.contains(&m) {
        caps.push("thinking");
    }
    if s.vision_models.contains(&m) {
        caps.push("vision");
    }
    Json(json!({"capabilities": caps})).into_response()
}

pub fn provider_models<'a>(
    config: &'a Config,
    name: &str,
) -> &'a [ai_router::config::ModelDefinition] {
    config.provider(name).map_or(&[], |d| d.models.as_slice())
}

pub fn is_quota(error: &ai_router::backends::BackendError) -> bool {
    matches!(error, ai_router::backends::BackendError::Quota { .. })
}

/// The provider cannot serve right now for reasons that are not the request's fault.
pub fn is_unavailable(error: &ai_router::backends::BackendError) -> bool {
    use ai_router::backends::BackendError;
    matches!(
        error,
        BackendError::NotConfigured(_)
            | BackendError::Unreachable(_)
            | BackendError::Timeout(_)
            | BackendError::Server { .. }
            | BackendError::Auth { .. }
    )
}

pub fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "ls", "description": "list", "parameters": {"type": "object"}}}])
}

/// History with every kind of artifact the sanitizer must cope with: reasoning, encrypted
/// blobs, images, tool calls with and without a matching result.
pub fn messy_history() -> Value {
    json!([
        {"role": "system", "content": "You are Zed."},
        {"role": "user", "content": [{"type": "text", "text": "read a.rs"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
        {"role": "assistant", "content": null, "reasoning_content": "let me think",
         "reasoning_details": [{"type": "reasoning.encrypted", "data": "xxx"}],
         "tool_calls": [{"id": "toolu_01ABC", "type": "function",
                         "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}", "thought_signature": "sig"}}]},
        {"role": "tool", "tool_call_id": "toolu_01ABC", "content": "fn main() {}"},
        {"role": "assistant", "content": "", "reasoning": "only thinking here"},
        {"role": "tool", "tool_call_id": "call_unknown", "content": "stale result"},
        {"role": "assistant", "content": "It is a main function."},
        {"role": "user", "content": "thanks"}
    ])
}

async fn ollama_chat(State(s): State<Arc<MockState>>, Json(body): Json<Value>) -> Response {
    s.seen
        .lock()
        .expect("test setup failed")
        .push(("/api/chat".into(), body.clone()));
    let b = s.behavior.lock().expect("test setup failed").clone();
    if let Some(d) = b.delay {
        tokio::time::sleep(d).await;
    }
    if let Some(code) = b.status {
        return (
            StatusCode::from_u16(code).expect("test setup failed"),
            b.error_body,
        )
            .into_response();
    }
    if let Some((code, text)) = body["model"]
        .as_str()
        .and_then(|model| model_error(&s, &b, model))
    {
        return (StatusCode::from_u16(code).expect("test setup failed"), text).into_response();
    }
    if let Some(raw) = &b.raw {
        return (
            [(header::CONTENT_TYPE, "application/x-ndjson")],
            raw.clone(),
        )
            .into_response();
    }
    let stream_error = body["model"]
        .as_str()
        .and_then(|model| model_stream_error(&s, &b, model))
        .or_else(|| b.stream_error_after_answer.clone());
    if let Some(message) = stream_error {
        let stream_body = Body::from_stream(async_stream::stream! {
            let answer = json!({
                "message": {"role": "assistant", "content": "partial"},
                "done": false
            });
            yield Ok::<_, std::io::Error>(format!("{answer}\n").into_bytes());
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            let failure = json!({"error": message}).to_string();
            yield Ok::<_, std::io::Error>(format!("{failure}\n").into_bytes());
        });
        return (
            [(header::CONTENT_TYPE, "application/x-ndjson")],
            stream_body,
        )
            .into_response();
    }
    let model = body["model"].as_str().unwrap_or("").to_owned();
    let mut out = String::new();
    if let Some(t) = &b.thinking {
        out.push_str(&format!(
            "{}\n",
            json!({"message": {"role": "assistant", "content": "", "thinking": t}, "done": false})
        ));
    }
    if let Reply::ToolCall { name, args } = &b.reply
        && !body["messages"]
            .to_string()
            .contains("ai-router code-mode classifier")
    {
        out.push_str(&format!(
            "{}\n",
            json!({"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}, "done": false})
        ));
    } else {
        let text = if body["messages"]
            .to_string()
            .contains("ai-router code-mode classifier")
        {
            b.classifier_reply.as_deref().unwrap_or("CODING").to_owned()
        } else {
            reply_text(&b, &model)
        };
        let half = text.len() / 2;
        let mid = (0..=half)
            .rev()
            .find(|i| text.is_char_boundary(*i))
            .unwrap_or(0);
        for part in [&text[..mid], &text[mid..]] {
            out.push_str(&format!(
                "{}\n",
                json!({"message": {"role": "assistant", "content": part}, "done": false})
            ));
        }
    }
    out.push_str(&format!("{}\n", json!({"message": {"role": "assistant", "content": ""}, "done": true, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 3})));
    ([(header::CONTENT_TYPE, "application/x-ndjson")], out).into_response()
}

async fn ollama_generate(State(s): State<Arc<MockState>>, Json(body): Json<Value>) -> Response {
    s.seen
        .lock()
        .expect("test setup failed")
        .push(("/api/generate".into(), body));
    let b = s.behavior.lock().expect("test setup failed").clone();
    if let Some(code) = b.status {
        return (
            StatusCode::from_u16(code).expect("test setup failed"),
            b.error_body,
        )
            .into_response();
    }
    Json(json!({"response": b.generate, "done": true, "done_reason": "stop"})).into_response()
}

/// Every listed model reports the `thinking` capability; see `spawn_ollama_with`.
pub async fn spawn_ollama(models: &[&str], tool_models: &[&str]) -> Mock {
    spawn_ollama_with(models, tool_models, models).await
}

/// `thinking_models` are the models that report `thinking` in `/api/show`.
pub async fn spawn_ollama_with(
    models: &[&str],
    tool_models: &[&str],
    thinking_models: &[&str],
) -> Mock {
    spawn_ollama_with_vision(models, tool_models, thinking_models, models).await
}

pub async fn spawn_ollama_with_vision(
    models: &[&str],
    tool_models: &[&str],
    thinking_models: &[&str],
    vision_models: &[&str],
) -> Mock {
    let state = Arc::new(MockState {
        behavior: Mutex::new(Behavior::default()),
        seen: Mutex::new(vec![]),
        model_calls: Mutex::new(HashMap::new()),
        models: models.iter().map(|s| s.to_string()).collect(),
        tool_models: tool_models.iter().map(|s| s.to_string()).collect(),
        thinking_models: thinking_models.iter().map(|s| s.to_string()).collect(),
        vision_models: vision_models.iter().map(|s| s.to_string()).collect(),
    });
    let app = Router::new()
        .route("/api/tags", get(tags))
        .route("/api/ps", get(ps))
        .route("/api/show", post(show))
        .route("/api/chat", post(ollama_chat))
        .route("/api/generate", post(ollama_generate))
        .with_state(state.clone());
    Mock {
        state,
        url: serve(app).await,
    }
}

/// Records a request on `path`, applies the scripted delays and HTTP errors, and returns the
/// behavior to answer with. An `Err` is the response to send instead of an answer.
async fn scripted_outcome(
    s: &MockState,
    path: &str,
    body: &Value,
) -> Result<Behavior, Box<Response>> {
    s.seen
        .lock()
        .expect("test setup failed")
        .push((path.into(), body.clone()));
    let b = s.behavior.lock().expect("test setup failed").clone();
    if let Some(d) = b.delay {
        tokio::time::sleep(d).await;
    }
    if let Some(d) = body["model"].as_str().and_then(|m| b.model_delays.get(m)) {
        tokio::time::sleep(*d).await;
    }
    if let Some(code) = b.status {
        return Err(Box::new(
            (
                StatusCode::from_u16(code).expect("test setup failed"),
                [(header::CONTENT_TYPE, "application/json")],
                b.error_body,
            )
                .into_response(),
        ));
    }
    if let Some((code, text)) = body["model"]
        .as_str()
        .and_then(|model| model_error(s, &b, model))
    {
        return Err(Box::new(
            (
                StatusCode::from_u16(code).expect("test setup failed"),
                [(header::CONTENT_TYPE, "application/json")],
                text,
            )
                .into_response(),
        ));
    }
    if let Some(raw) = body["model"]
        .as_str()
        .and_then(|model| b.model_raw.get(model))
    {
        return Err(Box::new(
            ([(header::CONTENT_TYPE, "text/event-stream")], raw.clone()).into_response(),
        ));
    }
    if let Some(raw) = &b.raw {
        return Err(Box::new(
            ([(header::CONTENT_TYPE, "text/event-stream")], raw.clone()).into_response(),
        ));
    }
    Ok(b)
}

async fn compat_chat(State(s): State<Arc<MockState>>, Json(body): Json<Value>) -> Response {
    let b = match scripted_outcome(&s, "/v1/chat/completions", &body).await {
        Ok(b) => b,
        Err(response) => return *response,
    };
    let model = body["model"].as_str().unwrap_or("").to_owned();
    let mut out = String::new();
    let mut push = |v: Value| out.push_str(&format!("data: {v}\n\n"));
    if let Some(t) = &b.thinking {
        push(json!({"choices": [{"index": 0, "delta": {"reasoning_content": t}}]}));
    }
    let finish = if body["messages"]
        .to_string()
        .contains("ai-router code-mode classifier")
    {
        let answer = b.classifier_reply.as_deref().unwrap_or("CODING");
        push(json!({"choices": [{"index": 0, "delta": {"content": answer}}]}));
        "stop"
    } else if let Reply::ToolCall { name, args } = &b.reply {
        push(
            json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "toolu_FOREIGN", "type": "function", "function": {"name": name, "arguments": args.to_string()}}]}}]}),
        );
        "tool_calls"
    } else {
        push(json!({"choices": [{"index": 0, "delta": {"content": reply_text(&b, &model)}}]}));
        "stop"
    };
    push(json!({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}));
    push(
        json!({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}}),
    );
    out.push_str("data: [DONE]\n\n");
    ([(header::CONTENT_TYPE, "text/event-stream")], out).into_response()
}

/// OpenAI's Responses API, streamed: a text answer or one function call, then `response.completed`.
async fn responses_call(State(s): State<Arc<MockState>>, Json(body): Json<Value>) -> Response {
    let b = match scripted_outcome(&s, "/v1/responses", &body).await {
        Ok(b) => b,
        Err(response) => return *response,
    };
    let mut events = Vec::new();
    if let Reply::ToolCall { name, args } = &b.reply {
        events.push(json!({"type": "response.output_item.done", "item": {
            "type": "function_call", "call_id": "call_FOREIGN", "name": name,
            "arguments": args.to_string(), "status": "completed"
        }}));
    } else {
        let model = body["model"].as_str().unwrap_or("");
        events.push(json!({"type": "response.output_text.delta", "delta": reply_text(&b, model)}));
    }
    events.push(json!({"type": "response.completed", "response": {
        "status": "completed", "usage": {"input_tokens": 11, "output_tokens": 4, "total_tokens": 15}
    }}));
    ([(header::CONTENT_TYPE, "text/event-stream")], sse(&events)).into_response()
}

pub async fn spawn_compat() -> Mock {
    let state = Arc::new(MockState {
        behavior: Mutex::new(Behavior::default()),
        seen: Mutex::new(vec![]),
        model_calls: Mutex::new(HashMap::new()),
        models: vec![],
        tool_models: vec![],
        thinking_models: vec![],
        vision_models: vec![],
    });
    let app = Router::new()
        .route("/v1/chat/completions", post(compat_chat))
        .route("/v1/responses", post(responses_call))
        .with_state(state.clone());
    Mock {
        state,
        url: format!("{}/v1", serve(app).await),
    }
}

/// Mock llama.cpp `llama-server`: `/completion` answers with `generate` as the text and
/// `llama_stop` as the stop reason, or with `status` and `error_body` when `status` is set.
async fn llama_completion(State(s): State<Arc<MockState>>, Json(body): Json<Value>) -> Response {
    s.seen
        .lock()
        .expect("test setup failed")
        .push(("/completion".into(), body));
    let b = s.behavior.lock().expect("test setup failed").clone();
    if let Some(code) = b.status {
        return (
            StatusCode::from_u16(code).expect("test setup failed"),
            b.error_body,
        )
            .into_response();
    }
    Json(json!({"content": b.generate, "stop": true, "stop_type": b.llama_stop})).into_response()
}

pub async fn spawn_llama_cpp() -> Mock {
    let state = Arc::new(MockState {
        behavior: Mutex::new(Behavior::default()),
        seen: Mutex::new(vec![]),
        model_calls: Mutex::new(HashMap::new()),
        models: vec![],
        tool_models: vec![],
        thinking_models: vec![],
        vision_models: vec![],
    });
    let app = Router::new()
        .route("/completion", post(llama_completion))
        .with_state(state.clone());
    Mock {
        state,
        url: serve(app).await,
    }
}

/// One request the native mock received.
#[derive(Clone, Debug)]
pub struct NativeCall {
    /// Path and query.
    pub uri: String,
    /// `x-api-key`, `anthropic-version` and `x-goog-api-key`, when sent.
    pub headers: HashMap<String, String>,
    pub body: Value,
}

/// One scripted answer. A `route` limits it to request paths starting with that prefix.
#[derive(Clone, Debug)]
struct Scripted {
    route: Option<&'static str>,
    status: u16,
    body: String,
}

/// Anthropic's `/v1/messages` and Gemini's `/v1beta/models/...` on one server. Each request
/// takes the first scripted answer its path accepts; an unmatched request gets HTTP 500.
#[derive(Clone, Default)]
pub struct NativeMock {
    pub url: String,
    pub seen: Arc<Mutex<Vec<NativeCall>>>,
    replies: Arc<Mutex<std::collections::VecDeque<Scripted>>>,
}

impl NativeMock {
    pub fn reply(&self, status: u16, body: impl Into<String>) {
        self.script(None, status, body.into());
    }

    /// Scripts an answer only for requests whose path starts with `route`, so an extra call to
    /// the same backend (the effort estimator) cannot consume a reply meant for a served model.
    pub fn reply_to(&self, route: &'static str, status: u16, body: impl Into<String>) {
        self.script(Some(route), status, body.into());
    }

    fn script(&self, route: Option<&'static str>, status: u16, body: String) {
        self.replies
            .lock()
            .expect("test setup failed")
            .push_back(Scripted {
                route,
                status,
                body,
            });
    }

    pub fn calls(&self, prefix: &str) -> Vec<NativeCall> {
        self.seen
            .lock()
            .expect("test setup failed")
            .iter()
            .filter(|c| c.uri.starts_with(prefix))
            .cloned()
            .collect()
    }
}

async fn native_call(
    State(m): State<NativeMock>,
    uri: axum::http::Uri,
    headers: axum::http::HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let kept = ["x-api-key", "anthropic-version", "x-goog-api-key"]
        .iter()
        .filter_map(|k| {
            headers.get(*k).map(|v| {
                (
                    k.to_string(),
                    v.to_str().expect("test setup failed").to_owned(),
                )
            })
        })
        .collect();
    let path = uri.path().to_owned();
    m.seen.lock().expect("test setup failed").push(NativeCall {
        uri: uri.to_string(),
        headers: kept,
        body,
    });
    let scripted = {
        let mut replies = m.replies.lock().expect("test setup failed");
        replies
            .iter()
            .position(|r| r.route.is_none_or(|route| path.starts_with(route)))
            .and_then(|index| replies.remove(index))
    };
    let (status, reply_body) = scripted.map_or_else(
        || (500, "{\"error\":{\"message\":\"nothing scripted\"}}".into()),
        |r| (r.status, r.body),
    );
    (
        StatusCode::from_u16(status).expect("test setup failed"),
        [(header::CONTENT_TYPE, "text/event-stream")],
        reply_body,
    )
        .into_response()
}

pub async fn spawn_native() -> NativeMock {
    let mut mock = NativeMock::default();
    let app = Router::new()
        .route("/v1/messages", post(native_call))
        .route("/v1beta/models/{*rest}", post(native_call))
        .with_state(mock.clone());
    mock.url = serve(app).await;
    mock
}

/// Server-sent events, one `data:` line per value (with Anthropic's `event:` line).
pub fn sse(events: &[Value]) -> String {
    events
        .iter()
        .map(|e| match e["type"].as_str() {
            Some(t) => format!("event: {t}\ndata: {e}\n\n"),
            None => format!("data: {e}\n\n"),
        })
        .collect()
}

async fn serve(app: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback must be available");
    let addr = listener.local_addr().expect("test setup failed");
    tokio::spawn(async move {
        if let Err(error) = axum::serve(listener, app).await {
            eprintln!("mock server stopped: {error}");
        }
    });
    format!("http://{addr}")
}

/// A non-listening loopback address for connection-refused tests.
pub async fn dead_url() -> String {
    "http://127.0.0.1:0".to_owned()
}

pub struct Harness {
    pub base: String,
    pub app: Arc<App>,
    pub client: reqwest::Client,
}

pub const QWEN: &str = "qwen3.6:35b-a3b";

/// Level profiles with disabled primaries and an enabled mock Anthropic alternate.
pub const DISABLED_LEVEL_PROFILES: &str = r#"
[[provider.definition]]
name = "unused"
enabled = false
backend = "openai"
models = [{ id = "gpt-6-luna", alias = "luna" }]

[[profiles]]
name = "standard"

  [[profiles.stages]]
  name = "standard-disabled"
  provider = "unused"
  alternate_providers = ["anthropic"]
  model = "gpt-6-luna"

[[profiles]]
name = "medium"

  [[profiles.stages]]
  name = "medium-disabled"
  provider = "unused"
  alternate_providers = ["anthropic"]
  model = "gpt-6-luna"

[[profiles]]
name = "extra"

  [[profiles.stages]]
  name = "extra-disabled"
  provider = "unused"
  alternate_providers = ["anthropic"]
  model = "gpt-6-luna"

[[profiles]]
name = "max"

  [[profiles.stages]]
  name = "max-disabled"
  provider = "unused"
  alternate_providers = ["anthropic"]
  model = "gpt-6-luna"
"#;

/// Empty price URLs, so a served test config never fetches the real vendor pages.
pub const NO_PRICING: &str = r#"[pricing]
openai_url = ""
anthropic_url = ""
gemini_url = ""
openrouter_url = ""
"#;

/// A four-backend config with alternate-only level pools; appends `extra` verbatim.
pub fn config(local: &str, remote: &str, cloud: &str, gemini: &str, extra: &str) -> String {
    config_with_levels(local, remote, cloud, gemini, DISABLED_LEVEL_PROFILES, extra)
}

/// Like `config`, with `levels` supplying the `standard`, `medium`, `extra` and `max` profiles.
pub fn config_with_levels(
    local: &str,
    remote: &str,
    cloud: &str,
    gemini: &str,
    levels: &str,
    extra: &str,
) -> String {
    format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 1
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false

{NO_PRICING}

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["{local}"]
models = ["{QWEN}"]
num_ctx = 32768

[[tiers]]
name = "remote"
backend = "ollama"
hosts = ["{remote}"]
models = ["{QWEN}"]
num_ctx = 32768

[[tiers]]
name = "cloud"
backend = "openai_compat"
dialect = "anthropic"
base_url = "{cloud}"
api_key = "anthropic-key"
models = ["claude-haiku-5-5", "gpt-6-luna"]
image_models = ["claude-haiku-5-5"]

[cloud.quota_fallback]
backend = "openai_compat"
dialect = "gemini"
base_url = "{gemini}"
api_key = "gemini-key"
models = ["gemini-flash-latest"]
image_models = ["gemini-flash-latest"]

{levels}
{extra}
"#
    )
}

/// `App::new` for tests that do not pick their own catalog. The default catalog and its
/// spend ledger live in the user's data directory, so an unset path gets a unique temp file.
pub fn new_app(mut cfg: Config) -> Result<App, ai_router::router::AppError> {
    if cfg.router.ollama_catalog_path.trim().is_empty() {
        cfg.router.ollama_catalog_path = std::env::temp_dir()
            .join(format!(
                "ai-router-test-{}-ollama-models.json",
                uuid::Uuid::new_v4()
            ))
            .to_string_lossy()
            .into_owned();
    }
    App::new(cfg)
}

pub async fn start(toml: &str) -> Harness {
    let mut cfg = match Config::from_toml_str(toml) {
        Ok(config) => config,
        Err(error) => panic!("test config invalid: {error}\n{toml}"),
    };
    // Each app gets its own Ollama catalog file: the default path is shared with
    // the user's live service, and parallel tests would read each other's hosts.
    let catalog_id = uuid::Uuid::new_v4();
    cfg.router.ollama_catalog_path = std::env::temp_dir()
        .join(format!("ai-router-test-{catalog_id}-ollama-models.json"))
        .to_string_lossy()
        .into_owned();
    let (app, client) = tokio::task::spawn_blocking(move || {
        let app = Arc::new(App::new(cfg).expect("could not construct test app"));
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("could not construct test client");
        (app, client)
    })
    .await
    .expect("test app initialization task should complete");
    let router = ai_router::server::build_router(app.clone());
    let base = serve(router).await;
    Harness { base, app, client }
}

pub struct Resp {
    pub status: u16,
    pub headers: reqwest::header::HeaderMap,
    pub body: String,
}

impl Resp {
    pub fn header(&self, name: &str) -> String {
        self.headers
            .get(name)
            .map(|v| {
                v.to_str()
                    .expect("response header should contain valid text")
            })
            .unwrap_or("")
            .to_owned()
    }

    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("not JSON ({e}): {}", self.body))
    }

    /// SSE `data:` payloads (without `[DONE]`) parsed as JSON.
    pub fn sse(&self) -> Vec<Value> {
        self.body
            .lines()
            .filter_map(|l| l.strip_prefix("data:"))
            .map(str::trim)
            .filter(|d| *d != "[DONE]" && !d.is_empty())
            .map(|d| serde_json::from_str(d).unwrap_or_else(|e| panic!("bad SSE JSON ({e}): {d}")))
            .collect()
    }

    pub fn sse_text(&self, field: &str) -> String {
        self.sse()
            .iter()
            .filter_map(|c| c["choices"][0]["delta"][field].as_str())
            .collect()
    }

    /// The streamed answer text without its closing summary.
    pub fn streamed_answer(&self) -> String {
        without_summary(&self.sse_text("content")).to_owned()
    }

    /// The non-streaming answer text without its closing summary.
    pub fn answer(&self) -> String {
        let content = self.json()["choices"][0]["message"]["content"]
            .as_str()
            .expect("message content is a string")
            .to_owned();
        without_summary(&content).to_owned()
    }
}

/// Strips the `Time:` / cost summary that closes every chat answer.
pub fn without_summary(text: &str) -> &str {
    text.rsplit_once("\n\nTime: ")
        .map_or(text, |(answer, _)| answer)
}

/// The HTTP client error at the root of a backend failure's `source()` chain.
pub fn reqwest_source(error: &(impl std::error::Error + 'static)) -> &reqwest::Error {
    std::iter::successors(Some(error as &dyn std::error::Error), |e| e.source())
        .find_map(|e| e.downcast_ref::<reqwest::Error>())
        .expect("the backend error should keep its reqwest cause")
}

impl Harness {
    pub async fn post(&self, path: &str, body: Value) -> Resp {
        self.post_with(path, body, &[]).await
    }

    pub async fn post_with(&self, path: &str, body: Value, headers: &[(&str, &str)]) -> Resp {
        let mut req = self.client.post(format!("{}{path}", self.base)).json(&body);
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        into_resp(req.send().await.expect("test setup failed")).await
    }

    pub async fn get(&self, path: &str) -> Resp {
        into_resp(
            self.client
                .get(format!("{}{path}", self.base))
                .send()
                .await
                .expect("test setup failed"),
        )
        .await
    }

    pub async fn chat(&self, model: &str, messages: Value, stream: bool) -> Resp {
        self.post(
            "/v1/chat/completions",
            json!({"model": model, "messages": messages, "stream": stream}),
        )
        .await
    }
}

async fn into_resp(r: reqwest::Response) -> Resp {
    let status = r.status().as_u16();
    let headers = r.headers().clone();
    Resp {
        status,
        headers,
        body: r.text().await.expect("test setup failed"),
    }
}
