//! HTTP surface: OpenAI/OpenRouter-compatible endpoints.

use crate::backends::{BackendError, EventStream};
use crate::classify;
use crate::completion::{self, CompletionRequest};
use crate::config::{BackendKind, Config};

use crate::openai::{self, ChatRequest, ChunkWriter, Event};
use crate::profiles;
use crate::router::{App, CallOpts, RouteFailure, Step, Target};
use crate::sync::lock;
use crate::{debug, info, warn};
use anyhow::Context;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use router_shared::scorer::Measures;
use router_shared::{DecisionRecord, Tier};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn build_router(app: Arc<App>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/router/status", get(status))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(app.clone(), auth))
        .with_state(app)
}

/// Serves the router on `[server].listen` until `shutdown` resolves. Open connections are
/// allowed to finish first. `cfg` is expected to have passed [`Config::validate`].
pub async fn run(
    cfg: Config,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    let addr: SocketAddr = cfg
        .server
        .listen
        .parse()
        .with_context(|| format!("server.listen `{}`", cfg.server.listen))?;
    if !addr.ip().is_loopback() && cfg.server.auth_token.is_none() {
        warn!(
            "listening on {addr} without [server].auth_token: anyone on the network can use your keys and models"
        );
    }
    let app = Arc::new(App::new(cfg)?);
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("cannot bind {addr}"))?;
    tokio::spawn(app.clone().run_ollama_background());
    info!("ai-router listening on http://{addr}  (OpenAI base URL: http://{addr}/v1)");
    // axum documents that this future never fails; the error type is only kept for its API.
    axum::serve(listener, build_router(app))
        .with_graceful_shutdown(shutdown)
        .await
        .map_err(anyhow::Error::from)
}

// ------------------------------------------------------------------ errors

pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
    attempts: Vec<String>,
}

impl ApiError {
    fn new(status: u16, kind: &'static str, message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            kind,
            message: message.into(),
            attempts: vec![],
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        ApiError::new(400, "invalid_request_error", message)
    }

    fn from_failure(f: RouteFailure) -> Self {
        let (status, kind) = match &f.last_error {
            Some(BackendError::Quota { .. }) => {
                (StatusCode::TOO_MANY_REQUESTS, "rate_limit_exceeded")
            }
            Some(BackendError::Rejected { .. }) => {
                (StatusCode::BAD_REQUEST, "invalid_request_error")
            }
            Some(BackendError::Timeout(_)) => (StatusCode::GATEWAY_TIMEOUT, "upstream_timeout"),
            Some(_) => (StatusCode::BAD_GATEWAY, "upstream_error"),
            None => (StatusCode::SERVICE_UNAVAILABLE, "no_backend_available"),
        };
        ApiError {
            status,
            kind,
            message: f.message(),
            attempts: f.attempts,
        }
    }

    fn from_backend(e: &BackendError) -> Self {
        ApiError::new(502, "upstream_error", e.to_string())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut err =
            json!({"message": self.message, "type": self.kind, "code": self.status.as_u16()});
        if !self.attempts.is_empty() {
            err["attempts"] = json!(self.attempts);
        }
        (self.status, Json(json!({ "error": err }))).into_response()
    }
}

// -------------------------------------------------------------------- auth

fn ct_eq(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

async fn auth(State(app): State<Arc<App>>, req: Request, next: Next) -> Response {
    if req.uri().path() != "/health"
        && let Some(token) = &app.cfg.server.auth_token
    {
        let given = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .map(str::trim);
        if !given.is_some_and(|g| ct_eq(g, token)) {
            return ApiError::new(
                401,
                "authentication_error",
                "missing or invalid bearer token",
            )
            .into_response();
        }
    }
    next.run(req).await
}

// ---------------------------------------------------------------- headers

fn header_value(s: &str) -> HeaderValue {
    let clean: String = s
        .chars()
        .map(|c| if (' '..='~').contains(&c) { c } else { '?' })
        .take(400)
        .collect();
    // The filter above leaves printable ASCII only; if a future change violates that,
    // omit the value rather than panicking while constructing a response.
    HeaderValue::from_str(&clean).unwrap_or_else(|_| HeaderValue::from_static(""))
}

fn add_route_headers(
    h: &mut HeaderMap,
    backend: &str,
    tier: &str,
    reason: &str,
    profile: Option<&str>,
) {
    h.insert(
        HeaderName::from_static("x-ai-router-backend"),
        header_value(backend),
    );
    h.insert(
        HeaderName::from_static("x-ai-router-tier"),
        header_value(tier),
    );
    h.insert(
        HeaderName::from_static("x-ai-router-reason"),
        header_value(reason),
    );
    if let Some(p) = profile {
        h.insert(
            HeaderName::from_static("x-ai-router-profile"),
            header_value(p),
        );
    }
}

// ------------------------------------------------------------------ simple

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    let created = crate::health::now_unix();
    let mut ids: Vec<String> = vec![
        "auto".into(),
        "cycle".into(),
        "auto:local".into(),
        "auto:cloud".into(),
    ];
    ids.extend(
        app.cfg
            .profiles
            .iter()
            .map(|p| format!("profile/{}", p.name)),
    );
    for provider in app
        .cfg
        .provider
        .definition
        .iter()
        .filter(|provider| provider.enabled)
    {
        ids.extend(
            provider
                .aliases
                .iter()
                .filter(|(_, model)| app.cfg.model_allowed(&provider.name, model))
                .map(|(alias, _)| format!("{}.{}", provider.name, alias)),
        );
        ids.extend(
            provider
                .models
                .iter()
                .filter(|model| app.cfg.model_allowed(&provider.name, model))
                .map(|model| format!("{}.{}", provider.name, model)),
        );
    }
    if app.cfg.completion.is_some() {
        ids.push("autocomplete".into());
    }
    for t in &app.cfg.tiers {
        let prefix = match t.name {
            Tier::Local => "local",
            Tier::Remote => "remote",
            Tier::Cloud => "anthropic",
        };
        ids.extend(t.models.iter().map(|m| format!("{prefix}/{m}")));
    }
    if let Some(q) = app
        .cfg
        .cloud
        .as_ref()
        .and_then(|c| c.quota_fallback.as_ref())
    {
        ids.extend(q.models.iter().map(|m| format!("gemini/{m}")));
    }
    let data: Vec<Value> = ids
        .into_iter()
        .map(|id| json!({"id": id, "object": "model", "created": created, "owned_by": "ai-router"}))
        .collect();
    Json(json!({"object": "list", "data": data}))
}

async fn status(State(app): State<Arc<App>>) -> Json<Value> {
    let mut hosts = Vec::new();
    for t in &app.cfg.tiers {
        if t.backend != BackendKind::Ollama {
            continue;
        }
        for h in &t.hosts {
            let (app, h, tier, models) = (app.clone(), h.clone(), t.name, t.models.clone());
            hosts.push(async move {
                let tags = app.ollama_tags(&h).await;
                let loaded = app.ollama(&h).loaded().await.unwrap_or_default();
                let models: Vec<Value> = models
                    .iter()
                    .map(|m| {
                        let n = crate::backends::ollama::normalize_model(m);
                        json!({
                            "model": m,
                            "pulled": tags.as_ref().map(|t| t.contains(&n)).ok(),
                            "warm": loaded.contains(&n),
                        })
                    })
                    .collect();
                json!({
                    "tier": tier.as_str(), "host": h,
                    "reachable": tags.is_ok(), "error": tags.err(), "models": models,
                })
            });
        }
    }
    let hosts = futures_util::future::join_all(hosts).await;
    let key_ok = |lit: &Option<String>, env: &Option<String>| {
        crate::config::resolve_secret(lit.as_deref(), env.as_deref()).is_some()
    };
    let cloud = app.cfg.tier(Tier::Cloud).map(
        |t| json!({"models": t.models, "api_key_configured": key_ok(&t.api_key, &t.api_key_env)}),
    );
    let gemini = app
        .cfg
        .cloud
        .as_ref()
        .and_then(|c| c.quota_fallback.as_ref())
        .map(|q| json!({"models": q.models, "api_key_configured": key_ok(&q.api_key, &q.api_key_env)}));
    let quota = app.health.quota_exhausted_for().map(
        |(left, why)| json!({"exhausted": true, "retry_in_seconds": left.as_secs(), "reason": why}),
    );
    Json(json!({
        "ollama": hosts,
        "anthropic": cloud,
        "gemini_fallback": gemini,
        "anthropic_quota": quota,
        "anthropic_tokens_this_month": app.health.anthropic_tokens(crate::health::month_index(crate::health::now_unix())),
        "breakers": app.health.breakers(),
        "cache": app.cache.as_deref().map(crate::cache::ResponseCache::stats),
        "provider_artifacts": app.artifacts.stats(),
        "profiles": app.cfg.profiles.iter().map(|p| json!({
            "name": p.name, "languages": p.languages,
            "stages": p.stages.iter().map(|s| json!({
                "name": s.name,
                "tier": s.tier.map(Tier::as_str),
                "provider": s.provider.map(crate::config::ProfileProvider::as_str),
                "model": s.model
            })).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "decision_log": app.log.path().map(|p| p.display().to_string()),
        "recent_decisions": app.log.recent(),
    }))
}

// -------------------------------------------------------------- finalizer

/// Records the outcome of a request when its stream ends or is dropped (a
/// client disconnect must still update the sticky map and the log).
struct Finalizer {
    app: Arc<App>,
    thread_key: u64,
    requested: String,
    prompt: String,
    estimated_tokens: usize,
    has_tools: bool,
    profile: Option<String>,
    reason: String,
    min_tier: Option<Tier>,
    target: Arc<Mutex<Option<Target>>>,
    usage: (u64, u64),
    saw_done: bool,
    failed: bool,
}

impl Drop for Finalizer {
    fn drop(&mut self) {
        let target = lock(&self.target).clone();
        if let Some(t) = &target {
            self.app.sticky.set(self.thread_key, t.clone());
            self.app.account_usage(t, self.usage.0, self.usage.1);
        }
        let stats = Measures::of(&self.prompt);
        let prompt: String = self.prompt.chars().take(4000).collect();
        self.app.log.record(DecisionRecord {
            ts: crate::health::now_unix(),
            requested_model: self.requested.clone(),
            backend: target.as_ref().map(Target::backend_label),
            model: target.as_ref().map(|t| t.model().to_owned()),
            tier: target.as_ref().map(Target::tier),
            profile: self.profile.clone(),
            reason: self.reason.clone(),
            estimated_tokens: self.estimated_tokens,
            has_tools: self.has_tools,
            min_tier: self.min_tier,
            stats: Some(stats),
            prompt,
            ok: self.saw_done && !self.failed,
        });
    }
}

fn tap(mut s: EventStream, mut fin: Finalizer) -> EventStream {
    Box::pin(async_stream::stream! {
        while let Some(ev) = s.next().await {
            match &ev {
                Ok(Event::Usage { prompt_tokens, completion_tokens }) => fin.usage = (*prompt_tokens, *completion_tokens),
                Ok(Event::Done(_)) => fin.saw_done = true,
                Err(e) => {
                    warn!("stream failed: {e}");
                    fin.failed = true;
                }
                _ => {}
            }
            yield ev;
        }
        // On a normal end this records the outcome; if the client disconnects the
        // stream is dropped instead and `Drop` does the same.
        drop(fin);
    })
}

fn is_auto_or_profile(model: &str) -> bool {
    matches!(model, "auto" | "auto:local" | "auto:cloud" | "cycle") || model.starts_with("profile/")
}

fn insert_router_instruction(conv: &mut crate::ir::Conversation, instruction: &'static str) {
    if conv
        .messages
        .iter()
        .any(|message| message.role == crate::ir::Role::System && message.text == instruction)
    {
        return;
    }
    let position = conv
        .messages
        .iter()
        .position(|message| message.role != crate::ir::Role::System)
        .unwrap_or(conv.messages.len());
    conv.messages.insert(
        position,
        crate::ir::Message::text(crate::ir::Role::System, instruction),
    );
}

fn apply_request_style(conv: &mut crate::ir::Conversation, model: &str) {
    if matches!(model, "auto" | "cycle" | "auto:local" | "auto:cloud") {
        insert_router_instruction(conv, profiles::AUTO_STYLE_PROMPT);
    }
    if matches!(classify::task(conv), crate::config::Task::Codegen) {
        insert_router_instruction(conv, profiles::CODEGEN_WORKFLOW_PROMPT);
        if crate::lang::detect(conv.last_user_text()) == Some("rust") {
            insert_router_instruction(conv, profiles::RUST_ERROR_HANDLING_PROMPT);
        }
    }
}

// ------------------------------------------------------------------- chat

async fn chat(State(app): State<Arc<App>>, body: Bytes) -> Result<Response, ApiError> {
    let req: ChatRequest = serde_json::from_slice(&body)
        .map_err(|e| ApiError::bad_request(format!("invalid request body: {e}")))?;
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("`messages` must not be empty"));
    }
    let (mut conv, dropped) = openai::ingest(&req.messages, req.tools.as_deref());
    if !dropped.is_empty() {
        debug!("sanitized the history: dropped {dropped:?}");
    }
    if conv.messages.is_empty() {
        return Err(ApiError::bad_request("no usable messages after sanitizing"));
    }
    let params = req.params();
    let requested = req.model.clone();
    let thread_key = conv.thread_key();
    apply_request_style(&mut conv, &requested);

    // A coverage goal moves up its ladder, so it is never held to the sticky backend.
    let repeated_tool_loop = conv.has_repeated_tool_call_loop()
        && is_auto_or_profile(&requested)
        && !classify::coverage_goal(&requested, &conv);
    let pinned = if conv.in_tool_loop()
        && is_auto_or_profile(&requested)
        && !classify::coverage_goal(&requested, &conv)
    {
        app.sticky.get(thread_key)
    } else {
        None
    };

    // 1. profile (never inside a tool loop that is already pinned to a model)
    let mut profile_note = None;
    let mut selection = None;
    if pinned.is_none() && !repeated_tool_loop {
        match profiles::select(&app.cfg, &requested, &conv) {
            Err(msg) => return Err(ApiError::new(404, "model_not_found", msg)),
            Ok(Some(sel)) => {
                if profiles::tools_ok(&app, sel.profile, &conv).await {
                    selection = Some(sel);
                } else {
                    profile_note = Some(format!(
                        "profile {} skipped: its last stage cannot use tools",
                        sel.profile.name
                    ));
                }
            }
            Ok(None) => {}
        }
    }

    let finalizer_prompt = conv.last_user_text().to_owned();
    let finalizer_estimated_tokens = conv.estimated_tokens();
    let finalizer_has_tools = !conv.tools.is_empty();
    let target_cell = Arc::new(Mutex::new(None));
    let finalizer_app = app.clone();
    let finalizer_thread_key = thread_key;
    let finalizer_requested = requested.clone();
    let finalizer_prompt = finalizer_prompt.clone();
    let mk_fin = move |profile: Option<String>,
                       reason: String,
                       min_tier: Option<Tier>,
                       target: Arc<Mutex<Option<Target>>>| Finalizer {
        app: finalizer_app.clone(),
        thread_key: finalizer_thread_key,
        requested: finalizer_requested.clone(),
        prompt: finalizer_prompt.clone(),
        estimated_tokens: finalizer_estimated_tokens,
        has_tools: finalizer_has_tools,
        profile,
        reason,
        min_tier,
        target,
        usage: (0, 0),
        saw_done: false,
        failed: false,
    };

    let (stream, backend, tier, reason, profile_name, model_name): (
        EventStream,
        String,
        String,
        String,
        Option<String>,
        String,
    ) = if let Some(sel) = selection {
        let name = sel.profile.name.clone();
        let piped = profiles::run(
            app.clone(),
            sel.profile.clone(),
            sel.language,
            conv.clone(),
            params,
        );
        let reason = sel.reason.clone();
        let stream = tap(
            piped.stream,
            mk_fin(Some(name.clone()), reason.clone(), None, piped.final_target),
        );
        (
            stream,
            format!("pipeline:{name}"),
            "profile".into(),
            reason,
            Some(name.clone()),
            format!("profile/{name}"),
        )
    } else {
        let fallback_model = if repeated_tool_loop && requested.starts_with("profile/") {
            "auto"
        } else {
            &requested
        };
        let cycle_mode = fallback_model == "cycle";
        let decision = app
            .chain_for(fallback_model, &conv)
            .map_err(|m| ApiError::new(404, "model_not_found", m))?;
        let min_tier = decision.min_tier;
        let (mut steps, mut reason) = (decision.steps, decision.reason);
        if repeated_tool_loop {
            if let Some(active) = pinned.as_ref() {
                steps = app.advance_chain_after_target(steps, active).await;
            }
            if steps.is_empty() {
                return Err(ApiError::new(
                    503,
                    "no_backend_available",
                    "repeated tool-call loop detected; no later configured model is available",
                ));
            }
            conv.textualize_pending_tool_loop();
            reason =
                format!("loop-of-death detected; advancing to the next configured model; {reason}");
        } else if let Some(t) = pinned {
            reason = format!(
                "tool loop: sticky to {} {}; {reason}",
                t.backend_label(),
                t.model()
            );
            steps.insert(0, Step::Pinned(t));
        }
        if let Some(n) = profile_note {
            reason = format!("{n}; {reason}");
        }
        let opts = CallOpts {
            params,
            num_ctx: None,
            keep_alive: None,
            effort: None,
            with_tools: true,
        };
        if req.stream {
            // Return the SSE response before waiting for the backend's first event. In
            // particular, a cold Ollama model may need time to load into memory; without
            // an early response Zed sees an idle HTTP request and reports a disconnect.
            let stream_app = app.clone();
            let stream_conv = conv.clone();
            let stream_opts = opts.clone();
            let stream_reason = reason.clone();
            let stream_min_tier = min_tier;
            let stream_cycle_mode = cycle_mode;
            let mut response = Sse::new(async_stream::stream! {
                // Flush headers immediately. KeepAlive then sends comments while the
                // router waits for model startup / the first backend token.
                yield Ok::<_, Infallible>(SseEvent::default().comment("ai-router is selecting a model"));
                let started = match if stream_cycle_mode {
                    stream_app.walk_cycle(steps, &stream_conv, &stream_opts).await
                } else {
                    stream_app.walk(steps, &stream_conv, &stream_opts).await
                } {
                    Ok(started) => started,
                    Err(error) => {
                        let mut writer = ChunkWriter::new("ai-router", stream_app.cfg.server.reasoning_field);
                        let text = Event::Text(format!("\n\n[ai-router error: {}]", error.message()));
                        for event in [text, Event::Done(openai::FinishReason::Stop)] {
                            if let Some(value) = writer.chunk(&event) {
                                yield Ok(SseEvent::default().data(value.to_string()));
                            }
                        }
                        yield Ok(SseEvent::default().data("[DONE]"));
                        return;
                    }
                };
                let target = started.target.clone();
                *target_cell
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(target.clone());
                let mut writer = ChunkWriter::new(target.model(), stream_app.cfg.server.reasoning_field);
                let events: EventStream = Box::pin(
                    futures_util::stream::once(async move { Ok(started.first) }).chain(started.rest),
                );
                let stream = tap(
                    events,
                    mk_fin(None, stream_reason, stream_min_tier, target_cell),
                );
                let mut stream = stream;
                while let Some(event) = stream.next().await {
                    match event {
                        Ok(event) => {
                            if let Some(value) = writer.chunk(&event) {
                                yield Ok(SseEvent::default().data(value.to_string()));
                            }
                        }
                        Err(error) => {
                            let text = Event::Text(format!("\n\n[ai-router error: {error}]"));
                            for event in [text, Event::Done(openai::FinishReason::Stop)] {
                                if let Some(value) = writer.chunk(&event) {
                                    yield Ok(SseEvent::default().data(value.to_string()));
                                }
                            }
                            break;
                        }
                    }
                }
                yield Ok(SseEvent::default().data("[DONE]"));
            })
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
            .into_response();
            add_route_headers(response.headers_mut(), "routing", "pending", &reason, None);
            return Ok(response);
        }

        let started = if cycle_mode {
            app.walk_cycle(steps, &conv, &opts).await
        } else {
            app.walk(steps, &conv, &opts).await
        }
        .map_err(ApiError::from_failure)?;
        if !started.skipped.is_empty() {
            reason = format!("{reason}; skipped: {}", started.skipped.join(" | "));
        }
        if started.cached {
            reason = format!("{reason}; cache hit");
        }
        *target_cell
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(started.target.clone());
        let (backend, tier, model) = (
            started.target.backend_label(),
            started.target.tier_label().to_owned(),
            started.target.model().to_owned(),
        );
        let events: EventStream = Box::pin(
            futures_util::stream::once(async move { Ok(started.first) }).chain(started.rest),
        );
        (
            tap(events, mk_fin(None, reason.clone(), min_tier, target_cell)),
            backend,
            tier,
            reason,
            None,
            model,
        )
    };

    let mut writer = ChunkWriter::new(&model_name, app.cfg.server.reasoning_field);
    let mut response = if req.stream {
        let sse = async_stream::stream! {
            let mut s = stream;
            while let Some(ev) = s.next().await {
                match ev {
                    Ok(e) => {
                        if let Some(v) = writer.chunk(&e) {
                            yield Ok::<_, Infallible>(SseEvent::default().data(v.to_string()));
                        }
                    }
                    Err(_) => {
                        // Close the stream like a normal answer so clients do not report a dropped connection.
                        let text = Event::Text(
                            "\n\n[ai-router error: backend stream failed; please retry]".into(),
                        );
                        for ev in [text, Event::Done(openai::FinishReason::Stop)] {
                            if let Some(v) = writer.chunk(&ev) {
                                yield Ok::<_, Infallible>(SseEvent::default().data(v.to_string()));
                            }
                        }
                        break;
                    }
                }
            }
            yield Ok(SseEvent::default().data("[DONE]"));
        };
        Sse::new(sse)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
            .into_response()
    } else {
        let mut events = Vec::new();
        let mut s = stream;
        while let Some(ev) = s.next().await {
            match ev {
                Ok(e) => events.push(e),
                Err(e) => return Err(ApiError::from_backend(&e)),
            }
        }
        Json(writer.complete(&events)).into_response()
    };
    add_route_headers(
        response.headers_mut(),
        &backend,
        &tier,
        &reason,
        profile_name.as_deref(),
    );
    Ok(response)
}

// ------------------------------------------------------------ completions

async fn completions(State(app): State<Arc<App>>, body: Bytes) -> Result<Response, ApiError> {
    let req: CompletionRequest = serde_json::from_slice(&body)
        .map_err(|e| ApiError::bad_request(format!("invalid request body: {e}")))?;
    let done = completion::complete(&app, &req)
        .await
        .map_err(|(status, msg)| ApiError::new(status, "completion_error", msg))?;
    debug!(
        "completion: backend={} prefix={} suffix={}",
        done.backend,
        done.fim.prefix.len(),
        done.fim.suffix.len()
    );
    let model = if req.model.is_empty() {
        "autocomplete"
    } else {
        req.model.as_str()
    };
    let payload = completion::response_json(model, &done);
    let mut response = if req.stream {
        let chunk = payload.clone();
        let sse = futures_util::stream::iter([
            Ok::<_, Infallible>(SseEvent::default().data(chunk.to_string())),
            Ok(SseEvent::default().data("[DONE]")),
        ]);
        Sse::new(sse).into_response()
    } else {
        Json(payload).into_response()
    };
    let reason = if done.cached {
        "autocomplete (FIM), cache hit"
    } else {
        "autocomplete (FIM)"
    };
    add_route_headers(
        response.headers_mut(),
        &done.backend,
        &done.tier,
        reason,
        None,
    );
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cycle_chat_skips_remaining_models_after_provider_unavailable() {
        let mut config =
            match Config::from_toml_str(include_str!("../../../config.cycle.example.toml")) {
                Ok(config) => config,
                Err(error) => panic!("cycle example must parse: {error}"),
            };
        if let Some(ollama) = config
            .provider
            .definition
            .iter_mut()
            .find(|provider| provider.name == "ollama")
        {
            ollama.enabled = false;
        }
        let Some(openrouter) = config
            .provider
            .definition
            .iter_mut()
            .find(|provider| provider.name == "openrouter")
        else {
            panic!("cycle example must define OpenRouter");
        };
        openrouter.base_url = Some("http://127.0.0.1:1/v1".into());
        openrouter.api_key = Some("test-key".into());

        let Some(openai) = config
            .provider
            .definition
            .iter_mut()
            .find(|provider| provider.name == "openai")
        else {
            panic!("cycle example must define OpenAI");
        };
        openai.enabled = true;
        openai.models = vec!["gpt-6-luna".into()];
        openai.api_key_env = Some("AI_ROUTER_CYCLE_TEST_MISSING_KEY".into());
        config.global.cycling_models_order =
            ["openrouter.luna", "openrouter.haiku", "openai.gpt-6-luna"]
                .into_iter()
                .map(str::to_owned)
                .collect();

        let app = match App::new(config) {
            Ok(app) => Arc::new(app),
            Err(error) => panic!("cycle test app must build: {error}"),
        };
        let body = match serde_json::to_vec(&json!({
            "model": "cycle",
            "messages": [{"role": "user", "content": "hello"}],
        })) {
            Ok(body) => body,
            Err(error) => panic!("cycle request must serialize: {error}"),
        };
        let error = match chat(State(app), Bytes::from(body)).await {
            Ok(_) => panic!("all configured cycle test backends must fail"),
            Err(error) => error,
        };

        assert_eq!(error.attempts.len(), 3, "{:#?}", error.attempts);
        assert!(error.attempts[0].contains("luna"), "{:#?}", error.attempts);
        assert!(
            error.attempts[1].contains("skipped after it was unavailable"),
            "{:#?}",
            error.attempts
        );
        assert!(
            error.attempts[2].contains("no API key"),
            "{:#?}",
            error.attempts
        );
    }

    #[tokio::test]
    async fn model_listing_includes_enabled_provider_aliases() {
        let config = crate::config::Config::from_toml_str(include_str!(
            "../../../config.cycle.example.toml"
        ))
        .expect("cycle example parses");
        let Json(response) = models(State(Arc::new(App::new(config).expect("app builds")))).await;
        let ids: Vec<&str> = response["data"]
            .as_array()
            .expect("model list is an array")
            .iter()
            .filter_map(|model| model["id"].as_str())
            .collect();

        assert!(ids.contains(&"openrouter.le-chonk"));
        assert!(ids.contains(&"openrouter.hydrogen"));
        assert!(!ids.iter().any(|id| id.starts_with("openai.")));
    }

    #[test]
    fn auto_style_is_auto_only_and_codegen_workflow_is_task_based() {
        let mut auto = crate::ir::Conversation::default();
        auto.messages.push(crate::ir::Message::text(
            crate::ir::Role::System,
            "existing system instruction",
        ));
        auto.messages
            .push(crate::ir::Message::text(crate::ir::Role::User, "hello"));
        apply_request_style(&mut auto, "auto");
        assert_eq!(auto.messages.len(), 3);
        assert_eq!(auto.messages[1].text, profiles::AUTO_STYLE_PROMPT);
        assert_eq!(auto.messages[2].role, crate::ir::Role::User);

        let mut coding = crate::ir::Conversation::default();
        coding.messages.push(crate::ir::Message::text(
            crate::ir::Role::User,
            "Implement a parser",
        ));
        apply_request_style(&mut coding, "openai.luna");
        assert_eq!(coding.messages.len(), 2);
        assert_eq!(coding.messages[0].text, profiles::CODEGEN_WORKFLOW_PROMPT);

        let mut rust_coding = crate::ir::Conversation::default();
        rust_coding.messages.push(crate::ir::Message::text(
            crate::ir::Role::User,
            "Implement a Rust parser",
        ));
        apply_request_style(&mut rust_coding, "openai.luna");
        assert_eq!(rust_coding.messages.len(), 3);
        assert_eq!(
            rust_coding.messages[0].text,
            profiles::CODEGEN_WORKFLOW_PROMPT
        );
        assert_eq!(
            rust_coding.messages[1].text,
            profiles::RUST_ERROR_HANDLING_PROMPT
        );

        let mut chat = crate::ir::Conversation::default();
        chat.messages.push(crate::ir::Message::text(
            crate::ir::Role::User,
            "What is a monad?",
        ));
        apply_request_style(&mut chat, "openai.luna");
        assert_eq!(chat.messages.len(), 1);

        let mut docs = crate::ir::Conversation::default();
        docs.messages.push(crate::ir::Message::text(
            crate::ir::Role::User,
            "Write documentation for this crate",
        ));
        apply_request_style(&mut docs, "profile/docs");
        assert_eq!(docs.messages.len(), 1);
    }

    #[test]
    fn constant_time_compare() {
        assert!(ct_eq("abc", "abc"));
        assert!(!ct_eq("abc", "abd"));
        assert!(!ct_eq("abc", "abcd"));
        assert!(ct_eq("", ""));
    }

    #[test]
    fn header_values_are_sanitized() {
        let v = header_value("héllo\nworld");
        assert_eq!(v.to_str().unwrap(), "h?llo?world");
        assert!(header_value(&"x".repeat(1000)).len() <= 400);
    }

    #[test]
    fn auto_and_profile_ids() {
        assert!(
            is_auto_or_profile("auto")
                && is_auto_or_profile("auto:local")
                && is_auto_or_profile("auto:cloud")
                && is_auto_or_profile("cycle")
                && is_auto_or_profile("profile/code")
        );
        assert!(!is_auto_or_profile("local/x"));
    }
}
