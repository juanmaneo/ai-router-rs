#![deny(clippy::unwrap_used, clippy::expect_used)]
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

/// Builds the HTTP router for the application API.
pub fn build_router(app: Arc<App>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/router/status", get(status))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(Arc::clone(&app), auth))
        .with_state(app)
}

/// Serves the router on `[server].listen` until `shutdown` resolves. Open connections are
/// allowed to finish first. `cfg` is expected to have passed [`Config::validate`].
///
/// # Errors
///
/// Returns an error if the configured address cannot be parsed, application initialization fails,
/// the listener cannot bind, or serving fails.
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
    tokio::spawn(Arc::clone(&app).run_ollama_background());
    info!("ai-router listening on http://{addr}  (OpenAI base URL: http://{addr}/v1)");
    // axum documents that this future never fails; the error type is only kept for its API.
    axum::serve(listener, build_router(app))
        .with_graceful_shutdown(shutdown)
        .await
        .map_err(anyhow::Error::from)
}

// ------------------------------------------------------------------ errors

/// An HTTP error response with a status, error kind, message, and routing attempts.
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
    header_value_or_empty(&clean, HeaderValue::from_str)
}

fn header_value_or_empty<E>(
    clean: &str,
    parse: impl FnOnce(&str) -> Result<HeaderValue, E>,
) -> HeaderValue {
    parse(clean).unwrap_or_else(|_| HeaderValue::from_static(""))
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
    let app_ref = app.as_ref();
    for t in &app.cfg.tiers {
        if t.backend != BackendKind::Ollama {
            continue;
        }
        for h in &t.hosts {
            let host = h.as_str();
            let tier = t.name;
            let models = t.models.as_slice();
            hosts.push(async move {
                let tags = app_ref.ollama_tags(host).await;
                let loaded = app_ref.ollama(host).loaded().await.unwrap_or_default();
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
                    "tier": tier.as_str(), "host": host,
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
        let target = lock(&self.target).take();
        let (backend, model, tier) = target
            .as_ref()
            .map(|t| (t.backend_label(), t.model().to_owned(), t.tier()))
            .map_or((None, None, None), |(b, m, t)| (Some(b), Some(m), Some(t)));
        if let Some(t) = target.as_ref() {
            self.app.account_usage(t, self.usage.0, self.usage.1);
        }
        if let Some(t) = target {
            self.app.sticky.set(self.thread_key, t);
        }
        let stats = Measures::of(&self.prompt);
        let mut prompt = std::mem::take(&mut self.prompt);
        if let Some((cut, _)) = prompt.char_indices().nth(4000) {
            prompt.truncate(cut);
        }
        self.app.log.record(DecisionRecord {
            ts: crate::health::now_unix(),
            requested_model: std::mem::take(&mut self.requested),
            backend,
            model,
            tier,
            profile: self.profile.take(),
            reason: std::mem::take(&mut self.reason),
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

struct FinalizerContext {
    app: Arc<App>,
    thread_key: u64,
    requested: String,
    prompt: String,
    estimated_tokens: usize,
    has_tools: bool,
}

impl FinalizerContext {
    fn make(
        &self,
        profile: Option<String>,
        reason: String,
        min_tier: Option<Tier>,
        target: Arc<Mutex<Option<Target>>>,
    ) -> Finalizer {
        Finalizer {
            app: Arc::clone(&self.app),
            thread_key: self.thread_key,
            requested: self.requested.clone(),
            prompt: self.prompt.clone(),
            estimated_tokens: self.estimated_tokens,
            has_tools: self.has_tools,
            profile,
            reason,
            min_tier,
            target,
            usage: (0, 0),
            saw_done: false,
            failed: false,
        }
    }
}

struct CollectedAttempt {
    events: Vec<Event>,
    error: Option<BackendError>,
    target: Option<Target>,
}

async fn collect_events(mut stream: EventStream) -> (Vec<Event>, Option<BackendError>) {
    let mut events = Vec::new();
    let mut error = None;
    while let Some(item) = stream.next().await {
        match item {
            Ok(event) => events.push(event),
            Err(failure) => {
                if error.is_none() {
                    error = Some(failure);
                }
            }
        }
    }
    (events, error)
}

fn finish_attempt(events: &[Event], error: Option<&BackendError>, mut fin: Finalizer) {
    for event in events {
        match event {
            Event::Usage {
                prompt_tokens,
                completion_tokens,
            } => fin.usage = (*prompt_tokens, *completion_tokens),
            Event::Done(_) => fin.saw_done = true,
            _ => {}
        }
    }
    if let Some(error) = error {
        warn!("stream failed: {error}");
        fin.failed = true;
    }
    drop(fin);
}

fn keep_progress(events: Vec<Event>) -> Vec<Event> {
    events
        .into_iter()
        .filter(|event| matches!(event, Event::Progress(_)))
        .collect()
}

fn progress_message(text: impl Into<String>) -> Event {
    Event::Progress(format!("  {}\n", text.into()))
}

async fn run_profile_attempt(
    app: Arc<App>,
    profile: &crate::config::ProfileConfig,
    language: Option<&'static str>,
    conv: crate::ir::Conversation,
    params: crate::openai::Params,
    reason: String,
    finalizers: &FinalizerContext,
) -> CollectedAttempt {
    let piped = profiles::run(Arc::clone(&app), profile.clone(), language, conv, params);
    let target_cell = Arc::clone(&piped.final_target);
    let (events, error) = collect_events(piped.stream).await;
    let target = lock(&target_cell).clone();
    finish_attempt(
        &events,
        error.as_ref(),
        finalizers.make(Some(profile.name.clone()), reason, None, target_cell),
    );
    CollectedAttempt {
        events,
        error,
        target,
    }
}

struct RouteOutcome {
    events: Vec<Event>,
    backend: String,
    attribution_backend: String,
    tier: String,
    reason: String,
    profile_name: Option<String>,
    model_name: String,
}

struct ModeAttempt {
    collected: CollectedAttempt,
    backend: String,
    attribution_backend: String,
    tier: String,
    reason: String,
    model_name: String,
}

async fn run_mode_attempt(
    app: Arc<App>,
    mode: &str,
    conv: &crate::ir::Conversation,
    opts: &CallOpts,
    finalizers: &FinalizerContext,
) -> Result<ModeAttempt, ApiError> {
    let decision = app
        .chain_for(mode, conv)
        .map_err(|message| ApiError::new(404, "model_not_found", message))?;
    let min_tier = decision.min_tier;
    let mut reason = decision.reason;
    let started = if mode == "cycle" {
        app.walk_cycle(decision.steps, conv, opts).await
    } else {
        app.walk_auto(decision.steps, conv, opts).await
    }
    .map_err(ApiError::from_failure)?;
    if !started.skipped.is_empty() {
        reason = format!("{reason}; skipped: {}", started.skipped.join(" | "));
    }
    if started.cached {
        reason = format!("{reason}; cache hit");
    }
    let target = started.target;
    let (backend, attribution_backend, tier, model_name) = (
        target.backend_label(),
        app.display_backend_label(&target),
        target.tier_label().to_owned(),
        target.model().to_owned(),
    );
    let target_cell = Arc::new(Mutex::new(Some(target.clone())));
    let events: EventStream =
        Box::pin(futures_util::stream::once(async move { Ok(started.first) }).chain(started.rest));
    let (events, error) = collect_events(events).await;
    finish_attempt(
        &events,
        error.as_ref(),
        finalizers.make(None, reason.clone(), min_tier, target_cell),
    );
    Ok(ModeAttempt {
        collected: CollectedAttempt {
            events,
            error,
            target: Some(target),
        },
        backend,
        attribution_backend,
        tier,
        reason,
        model_name,
    })
}

fn profile_outcome(
    profile: &crate::config::ProfileConfig,
    mut events: Vec<Event>,
    attempt: CollectedAttempt,
    reason: String,
) -> RouteOutcome {
    events.extend(attempt.events);
    RouteOutcome {
        events,
        backend: format!("pipeline:{}", profile.name),
        attribution_backend: String::new(),
        tier: "profile".into(),
        reason,
        profile_name: Some(profile.name.clone()),
        model_name: format!("profile/{}", profile.name),
    }
}

fn mode_outcome(mut events: Vec<Event>, attempt: ModeAttempt, reason: String) -> RouteOutcome {
    events.extend(attempt.collected.events);
    RouteOutcome {
        events,
        backend: attempt.backend,
        attribution_backend: attempt.attribution_backend,
        tier: attempt.tier,
        reason: format!("{reason}; {}", attempt.reason),
        profile_name: None,
        model_name: attempt.model_name,
    }
}

fn attempt_error(attempt: &CollectedAttempt) -> String {
    attempt
        .error
        .as_ref()
        .map(ToString::to_string)
        .unwrap_or_else(|| "profile failed without a backend error".into())
}

async fn run_profile_fallback(
    app: Arc<App>,
    profile: crate::config::ProfileConfig,
    language: Option<&'static str>,
    profile_reason: String,
    conv: crate::ir::Conversation,
    params: crate::openai::Params,
    finalizers: &FinalizerContext,
) -> Result<RouteOutcome, ApiError> {
    let initial = run_profile_attempt(
        Arc::clone(&app),
        &profile,
        language,
        conv.clone(),
        params.clone(),
        profile_reason.clone(),
        finalizers,
    )
    .await;
    if initial.error.is_none() {
        return Ok(profile_outcome(&profile, vec![], initial, profile_reason));
    }

    let first_failure = attempt_error(&initial);
    let mut history = keep_progress(initial.events);
    history.push(progress_message(format!(
        "profile {} failed ({first_failure}); switching to auto",
        profile.name
    )));
    let mut auto_conv = conv.clone();
    apply_request_style(&mut auto_conv, "auto");
    let opts = CallOpts {
        params: params.clone(),
        num_ctx: None,
        keep_alive: None,
        effort: None,
        with_tools: true,
    };

    let auto = run_mode_attempt(Arc::clone(&app), "auto", &auto_conv, &opts, finalizers).await;
    let auto_failure = match auto {
        Ok(auto) => {
            if auto
                .collected
                .target
                .as_ref()
                .is_some_and(|target| profiles::matches_target(&app, &profile, target))
            {
                let retry = run_profile_attempt(
                    Arc::clone(&app),
                    &profile,
                    language,
                    conv.clone(),
                    params.clone(),
                    format!(
                        "{}; retried after auto selected a profile-stage model",
                        profile_reason
                    ),
                    finalizers,
                )
                .await;
                if retry.error.is_none() {
                    return Ok(profile_outcome(
                        &profile,
                        history,
                        retry,
                        format!(
                            "{}; recovered after auto selected a profile-stage model",
                            profile_reason
                        ),
                    ));
                }
                let retry_failure = attempt_error(&retry);
                history.extend(keep_progress(retry.events));
                history.push(progress_message(format!(
                    "profile retry failed ({retry_failure}); retaining the auto response"
                )));
            }
            if auto.collected.error.is_none() {
                return Ok(mode_outcome(
                    history,
                    auto,
                    format!("profile {} failed; fallback to auto", profile.name),
                ));
            }
            let failure = auto
                .collected
                .error
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_else(|| "auto response failed".into());
            history.extend(keep_progress(auto.collected.events));
            history.push(progress_message(format!(
                "auto failed ({failure}); switching to cycle"
            )));
            failure
        }
        Err(error) => {
            let failure = error.message.clone();
            history.push(progress_message(format!(
                "auto could not start ({failure}); switching to cycle"
            )));
            failure
        }
    };

    let cycle = run_mode_attempt(Arc::clone(&app), "cycle", &auto_conv, &opts, finalizers).await;
    match cycle {
        Ok(cycle) => {
            let cycle_model = cycle
                .collected
                .target
                .as_ref()
                .map(|target| format!("{} {}", target.backend_label(), target.model()))
                .unwrap_or_else(|| "unknown model".into());
            match run_mode_attempt(Arc::clone(&app), "auto", &auto_conv, &opts, finalizers).await {
                Ok(auto_retry) if auto_retry.collected.error.is_none() => {
                    if auto_retry
                        .collected
                        .target
                        .as_ref()
                        .is_some_and(|target| profiles::matches_target(&app, &profile, target))
                    {
                        let retry = run_profile_attempt(
                            Arc::clone(&app),
                            &profile,
                            language,
                            conv.clone(),
                            params.clone(),
                            format!(
                                "{}; retried after auto restarted following cycle success",
                                profile_reason
                            ),
                            finalizers,
                        )
                        .await;
                        if retry.error.is_none() {
                            return Ok(profile_outcome(
                                &profile,
                                history,
                                retry,
                                format!(
                                    "{}; recovered after auto restarted following cycle success",
                                    profile_reason
                                ),
                            ));
                        }
                        let retry_failure = attempt_error(&retry);
                        history.extend(keep_progress(retry.events));
                        history.push(progress_message(format!(
                            "profile retry failed ({retry_failure}); retaining the restarted auto response"
                        )));
                    }
                    return Ok(mode_outcome(
                        history,
                        auto_retry,
                        format!(
                            "profile and auto failed; cycle found {cycle_model}; restarted auto"
                        ),
                    ));
                }
                Ok(auto_retry) => {
                    let retry_failure = auto_retry
                        .collected
                        .error
                        .as_ref()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "auto retry failed".into());
                    history.extend(keep_progress(auto_retry.collected.events));
                    history.push(progress_message(format!(
                        "auto restart failed ({retry_failure}); retaining cycle response from {cycle_model}"
                    )));
                }
                Err(error) => history.push(progress_message(format!(
                    "auto restart failed ({}); retaining cycle response from {cycle_model}",
                    error.message
                ))),
            }

            if cycle
                .collected
                .target
                .as_ref()
                .is_some_and(|target| profiles::matches_target(&app, &profile, target))
            {
                let retry = run_profile_attempt(
                    Arc::clone(&app),
                    &profile,
                    language,
                    conv,
                    params,
                    format!(
                        "{}; retried after cycle selected a profile-stage model",
                        profile_reason
                    ),
                    finalizers,
                )
                .await;
                if retry.error.is_none() {
                    return Ok(profile_outcome(
                        &profile,
                        history,
                        retry,
                        format!(
                            "{}; recovered after cycle selected a profile-stage model",
                            profile_reason
                        ),
                    ));
                }
                let retry_failure = attempt_error(&retry);
                history.extend(keep_progress(retry.events));
                history.push(progress_message(format!(
                    "profile retry failed ({retry_failure}); retaining the cycle response"
                )));
            }
            if cycle.collected.error.is_none() {
                return Ok(mode_outcome(
                    history,
                    cycle,
                    format!("profile and auto failed; fallback to cycle ({auto_failure})"),
                ));
            }
            let cycle_failure = cycle
                .collected
                .error
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_else(|| "cycle response failed".into());
            history.extend(keep_progress(cycle.collected.events));
            let mut error = ApiError::from_backend(
                cycle
                    .collected
                    .error
                    .as_ref()
                    .unwrap_or(&BackendError::Stream(cycle_failure.clone())),
            );
            error.message = format!(
                "profile failed ({first_failure}); auto failed ({auto_failure}); cycle failed ({cycle_failure})"
            );
            let progress = progress_text(&history);
            if !progress.is_empty() {
                error.message = format!("{progress}\n{error}", error = error.message);
            }
            Err(error)
        }
        Err(mut error) => {
            let cycle_failure = error.message.clone();
            error.message = format!(
                "profile failed ({first_failure}); auto failed ({auto_failure}); cycle could not start ({cycle_failure})"
            );
            let progress = progress_text(&history);
            if !progress.is_empty() {
                error.message = format!("{progress}\n{}", error.message);
            }
            Err(error)
        }
    }
}

fn progress_text(events: &[Event]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Progress(text) => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

fn profile_fallback_sse(
    app: Arc<App>,
    profile: crate::config::ProfileConfig,
    language: Option<&'static str>,
    reason: String,
    conv: crate::ir::Conversation,
    params: crate::openai::Params,
    finalizers: FinalizerContext,
) -> Response {
    let profile_name = profile.name.clone();
    let stream_profile_name = profile_name.clone();
    let route_reason = format!("{reason}; profile failure falls back to auto, then cycle");
    let reasoning_field = app.cfg.server.reasoning_field;
    let sse = async_stream::stream! {
        yield Ok::<_, Infallible>(SseEvent::default().comment("ai-router is selecting a model"));
        match run_profile_fallback(app.clone(), profile, language, reason, conv, params, &finalizers).await {
            Ok(outcome) => {
                let mut writer = ChunkWriter::new(&outcome.model_name, reasoning_field);
                if outcome.profile_name.is_none() {
                    writer.set_provider(&outcome.attribution_backend);
                }
                for event in &outcome.events {
                    if let Some(value) = writer.chunk(event) {
                        yield Ok(SseEvent::default().data(value.to_string()));
                    }
                }
            }
            Err(error) => {
                let mut writer =
                    ChunkWriter::new(&format!("profile/{stream_profile_name}"), reasoning_field);
                for event in [
                    Event::Text(format!("\n\n[ai-router error: {}]", error.message)),
                    Event::Done(openai::FinishReason::Stop),
                ] {
                    if let Some(value) = writer.chunk(&event) {
                        yield Ok(SseEvent::default().data(value.to_string()));
                    }
                }
            }
        }
        yield Ok(SseEvent::default().data("[DONE]"));
    };
    let mut response = Sse::new(sse)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
        .into_response();
    add_route_headers(
        response.headers_mut(),
        &format!("pipeline:{profile_name}"),
        "profile",
        &route_reason,
        Some(&profile_name),
    );
    response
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
        for rules in crate::code_rules::for_text(conv.last_user_text()) {
            insert_router_instruction(conv, rules);
        }
    }
}

// ------------------------------------------------------------------- chat

async fn chat(State(app): State<Arc<App>>, body: Bytes) -> Result<Response, ApiError> {
    let mut req: ChatRequest = serde_json::from_slice(&body)
        .map_err(|e| ApiError::bad_request(format!("invalid request body: {e}")))?;
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("`messages` must not be empty"));
    }
    let params = req.take_params();
    let (mut conv, dropped) = openai::ingest(req.messages, req.tools);
    if !dropped.is_empty() {
        debug!("sanitized the history: dropped {dropped:?}");
    }
    if conv.messages.is_empty() {
        return Err(ApiError::bad_request("no usable messages after sanitizing"));
    }
    let requested = req.model;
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

    let finalizers = FinalizerContext {
        app: Arc::clone(&app),
        thread_key,
        requested: requested.clone(),
        prompt: conv.last_user_text().to_owned(),
        estimated_tokens: conv.estimated_tokens(),
        has_tools: !conv.tools.is_empty(),
    };
    let target_cell = Arc::new(Mutex::new(None));

    if let Some(selection) = selection {
        let profile = selection.profile.clone();
        let language = selection.language;
        let reason = selection.reason;
        if req.stream {
            return Ok(profile_fallback_sse(
                Arc::clone(&app),
                profile,
                language,
                reason,
                conv,
                params,
                finalizers,
            ));
        }
        let outcome = run_profile_fallback(
            Arc::clone(&app),
            profile,
            language,
            reason,
            conv,
            params,
            &finalizers,
        )
        .await?;
        let mut writer = ChunkWriter::new(&outcome.model_name, app.cfg.server.reasoning_field);
        if outcome.profile_name.is_none() {
            writer.set_provider(&outcome.attribution_backend);
        }
        let mut response = Json(writer.complete(&outcome.events)).into_response();
        add_route_headers(
            response.headers_mut(),
            &outcome.backend,
            &outcome.tier,
            &outcome.reason,
            outcome.profile_name.as_deref(),
        );
        return Ok(response);
    }

    let fallback_model = if requested.starts_with("profile/") {
        "auto"
    } else {
        &requested
    };
    let cycle_mode = fallback_model == "cycle";
    let retry_on_output_limit = matches!(fallback_model, "auto" | "auto:local" | "auto:cloud");
    let decision = app
        .chain_for(fallback_model, &conv)
        .map_err(|message| ApiError::new(404, "model_not_found", message))?;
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
    } else if let Some(target) = pinned {
        reason = format!(
            "tool loop: sticky to {} {}; {reason}",
            target.backend_label(),
            target.model()
        );
        steps.insert(0, Step::Pinned(target));
    }
    if let Some(note) = profile_note {
        reason = format!("{note}; {reason}");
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
        let stream_app = app;
        let stream_conv = conv;
        let stream_opts = opts;
        let stream_reason = reason.clone();
        let stream_min_tier = min_tier;
        let stream_cycle_mode = cycle_mode;
        let stream_retry_on_output_limit = retry_on_output_limit;
        let stream_auto_mode = fallback_model.to_owned();
        let stream_target_cell = Arc::clone(&target_cell);
        let stream_finalizers = finalizers;
        let mut response = Sse::new(async_stream::stream! {
            yield Ok::<_, Infallible>(SseEvent::default().comment("ai-router is selecting a model"));
            let started = match if stream_cycle_mode {
                stream_app.walk_cycle(steps, &stream_conv, &stream_opts).await
            } else if stream_retry_on_output_limit {
                stream_app
                    .walk_auto_with_cycle(&stream_auto_mode, steps, &stream_conv, &stream_opts)
                    .await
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
            let mut writer = ChunkWriter::new(started.target.model(), stream_app.cfg.server.reasoning_field);
            let attribution_backend = stream_app.display_backend_label(&started.target);
            writer.set_provider(&attribution_backend);
            *stream_target_cell
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(started.target);
            let events: EventStream = Box::pin(
                futures_util::stream::once(async move { Ok(started.first) }).chain(started.rest),
            );
            let stream = tap(
                events,
                stream_finalizers.make(None, stream_reason, stream_min_tier, stream_target_cell),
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
    } else if retry_on_output_limit {
        app.walk_auto_with_cycle(fallback_model, steps, &conv, &opts)
            .await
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
    let (backend, attribution_backend, tier, model_name) = (
        started.target.backend_label(),
        app.display_backend_label(&started.target),
        started.target.tier_label().to_owned(),
        started.target.model().to_owned(),
    );
    *target_cell
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(started.target);
    let events: EventStream =
        Box::pin(futures_util::stream::once(async move { Ok(started.first) }).chain(started.rest));
    let stream = tap(
        events,
        finalizers.make(None, reason.clone(), min_tier, target_cell),
    );

    let mut writer = ChunkWriter::new(&model_name, app.cfg.server.reasoning_field);
    writer.set_provider(&attribution_backend);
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
    add_route_headers(response.headers_mut(), &backend, &tier, &reason, None);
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
        let chunk = payload.to_string();
        let sse = futures_util::stream::iter([
            Ok::<_, Infallible>(SseEvent::default().data(chunk)),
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
#[path = "../tests/unit_server.rs"]
mod tests;
