#![deny(clippy::unwrap_used, clippy::expect_used)]
//! HTTP surface: OpenAI/OpenRouter-compatible endpoints.

use crate::backends::{BackendError, EventStream};
use crate::classify;
use crate::completion::{self, CompletionRequest};
use crate::config::{BackendKind, Config};
use crate::effort::EffortLevel;
use crate::openai::{self, ChatRequest, ChunkWriter, Event};
use crate::pricing::{self, Bill};
use crate::profiles;
use crate::router::{App, AppError, CallOpts, Decision, RouteFailure, Target};
use crate::sync::lock;
use crate::{debug, info, warn};

use ai_router_shared::scorer::Measures;
use ai_router_shared::{DecisionRecord, Tier};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};
use tokio_util::task::TaskTracker;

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

/// Failures that stop the HTTP server from starting or serving.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ServerError {
    /// The application state could not be initialized.
    #[error(transparent)]
    App(#[from] AppError),
    /// The blocking application initialization task failed.
    #[error("application initialization task failed")]
    Initialize(#[source] tokio::task::JoinError),
    /// The listener could not bind its address.
    #[error("cannot bind {addr}")]
    Bind {
        /// The address that could not be bound.
        addr: SocketAddr,
        /// The operating-system error.
        #[source]
        source: std::io::Error,
    },
    /// Serving connections failed.
    #[error("serving HTTP")]
    Serve(#[source] std::io::Error),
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
) -> Result<(), ServerError> {
    let (addr, initialized) = tokio::task::spawn_blocking(move || {
        let addr = cfg.listen_addr().map_err(AppError::from)?;
        cfg.validate().map_err(AppError::from)?;
        App::new(cfg).map(|app| (addr, app))
    })
    .await
    .map_err(ServerError::Initialize)
    .and_then(|initialized| initialized.map_err(ServerError::App))?;
    let app = Arc::new(initialized);
    // Port 0 asks the OS for a free port, so the bound address is what gets logged.
    let (listener, bound) = match tokio::net::TcpListener::bind(addr)
        .await
        .and_then(|listener| listener.local_addr().map(|bound| (listener, bound)))
    {
        Ok(bound) => bound,
        Err(source) => return Err(ServerError::Bind { addr, source }),
    };
    info!("ai-router listening on http://{bound}  (OpenAI base URL: http://{bound}/v1)");
    let serving = async {
        // axum documents that this future never fails; the error type is only kept for its API.
        axum::serve(listener, build_router(Arc::clone(&app)))
            .with_graceful_shutdown(shutdown)
            .await
            .map_err(ServerError::Serve)
    };
    tokio::pin!(serving);
    let refreshing = futures_util::future::join3(
        Arc::clone(&app).run_ollama_background(),
        Arc::clone(&app).run_pricing_background(),
        crate::analytics::run_background(&app),
    );
    // Every future is owned and polled here; stopping the server cancels refresh.
    // A disabled or one-shot refresh may finish first without stopping HTTP service.
    let result = tokio::select! {
        result = &mut serving => result,
        _ = refreshing => serving.await,
    };
    // Detached requests outlive their connections, so shutdown waits for them to finish.
    app.requests.close();
    app.requests.wait().await;
    result
}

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
            // Callers pass literal HTTP codes; an out-of-range literal would be a
            // programming slip, reported as a plain 500 rather than a panic.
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
            Some(BackendError::Refusal(_)) => (StatusCode::BAD_REQUEST, "content_filter"),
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
        match e {
            BackendError::Refusal(_) => ApiError::new(400, "content_filter", e.to_string()),
            _ => ApiError::new(502, "upstream_error", e.to_string()),
        }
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

fn ct_eq(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

async fn auth(State(app): State<Arc<App>>, req: Request, next: Next) -> Response {
    if req.uri().path() != "/health"
        && let Some(token) = &app.auth_token
    {
        let given = req
            .headers()
            .get(header::AUTHORIZATION)
            // A non-visible-ASCII header cannot hold a valid token, so it counts as missing.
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

fn header_value(s: &str) -> HeaderValue {
    let clean: String = s
        .chars()
        .map(|c| if (' '..='~').contains(&c) { c } else { '?' })
        .take(400)
        .collect();
    // The filter above leaves printable ASCII only, which `from_str` always accepts, so the
    // error cannot happen; the empty value only keeps response building panic-free.
    HeaderValue::from_str(&clean).unwrap_or(HeaderValue::from_static(""))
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
    // Code workflows are chosen by Auto itself; they stay callable as `profile/<name>` but are not offered in the list.
    ids.extend(
        app.cfg
            .profiles
            .iter()
            .filter(|p| p.workflow != Some(crate::config::ProfileWorkflow::Code))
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
                .model_aliases()
                .filter(|(_, model)| app.cfg.model_allowed(&provider.name, model))
                .map(|(alias, _)| format!("{}.{}", provider.name, alias)),
        );
        ids.extend(
            provider
                .model_ids()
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
    let mut probes = Vec::new();
    let app_ref = app.as_ref();
    for t in &app.cfg.tiers {
        if t.backend != BackendKind::Ollama {
            continue;
        }
        for h in &t.hosts {
            let host = h.as_str();
            let tier = t.name;
            let models = t.models.as_slice();
            probes.push(async move {
                let tags = app_ref.ollama_tags(host).await;
                let loaded = app_ref.ollama(host).loaded().await;
                let errors: Vec<String> = [
                    tags.as_ref()
                        .err()
                        .map(|error| format!("/api/tags: {error}")),
                    loaded
                        .as_ref()
                        .err()
                        .map(|error| format!("/api/ps: {error}")),
                ]
                .into_iter()
                .flatten()
                .collect();
                let model_status: Vec<Value> = models
                    .iter()
                    .map(|m| {
                        let n = crate::backends::ollama::normalize_model(m);
                        // Failed probes leave their state unknown (`null`), not false.
                        // Both probe errors are retained once per host below.
                        json!({
                            "model": m,
                            "pulled": tags.as_ref().map(|names| names.contains(&n)).ok(),
                            "warm": loaded.as_ref().map(|names| names.contains(&n)).ok(),
                        })
                    })
                    .collect();
                json!({
                    "tier": tier.as_str(), "host": host,
                    "reachable": tags.is_ok(),
                    "error": (!errors.is_empty()).then(|| errors.join("; ")),
                    "models": model_status,
                })
            });
        }
    }
    let hosts = futures_util::future::join_all(probes).await;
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
    let quota_errors = app.health.quota_error_views(
        crate::health::utc_day(crate::health::now_unix()),
        app.cfg.global.quota_error_threshold,
    );
    Json(json!({
        "ollama": hosts,
        "anthropic": cloud,
        "gemini_fallback": gemini,
        "anthropic_quota": quota,
        "quota_error_threshold": app.cfg.global.quota_error_threshold,
        "daily_quota_errors": quota_errors,
        "anthropic_tokens_this_month": app.health.anthropic_tokens(crate::health::month_index(crate::health::now_unix())),
        "breakers": app.health.breakers(),
        "cache": app.cache.as_deref().map(crate::cache::ResponseCache::stats),
        "provider_artifacts": app.artifacts.stats(),
        "profiles": app.cfg.profiles.iter().map(|p| json!({
            "name": p.name, "languages": p.languages,
            "stages": p.stages.iter().map(|s| json!({
                "name": s.name,
                "tier": s.tier.map(Tier::as_str),
                "provider": s.provider.as_deref(),
                "model": s.model
            })).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "decision_log": app.log.path().map(|p| p.display().to_string()),
        "recent_decisions": app.log.recent(),
    }))
}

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
    bill: Bill,
    usage: (u64, u64),
    saw_done: bool,
    failed: bool,
}

impl Drop for Finalizer {
    fn drop(&mut self) {
        let pipeline = self.profile.is_some();
        let target = lock(&self.target).take();
        let (backend, model, tier) = target
            .as_ref()
            .map(|t| (t.backend_label(), t.model().to_owned(), t.tier()))
            .map_or((None, None, None), |(b, m, t)| (Some(b), Some(m), Some(t)));
        if let Some(t) = target.as_ref() {
            self.app.account_usage(t, self.usage.0, self.usage.1);
        }
        // Only a completed plain-model answer carries a cost signal for one
        // candidate; pipeline bills span several stages and failed calls none.
        if self.saw_done
            && !self.failed
            && !pipeline
            && let Some(t) = target.as_ref()
        {
            self.app.record_routing_stats(t, &self.bill);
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
    bill: Bill,
    begun: Instant,
}

impl FinalizerContext {
    /// The closing footer. A ledger failure is shown in place of the monthly lines, so the
    /// answer still arrives with its time and request cost.
    fn summary(&self, citation: Option<&str>) -> Event {
        let elapsed = self.begun.elapsed();
        let cost = self.bill.total();
        Event::Text(match self.monthly_totals() {
            Ok(totals) => pricing::summary_text_with_models(
                elapsed,
                &cost,
                &totals.providers,
                &totals.models,
                &self.model_labels(),
                citation,
            ),
            Err(error) => format!(
                "\n\n[ai-router error: monthly spend ledger: {error}]{}",
                pricing::summary_text_with_citation(elapsed, &cost, &[], citation)
            ),
        })
    }

    /// Every configured `(provider, model ID, display label)` for the single-provider footer.
    fn model_labels(&self) -> Vec<(String, String, String)> {
        self.app
            .cfg
            .provider
            .definition
            .iter()
            .filter(|definition| definition.enabled)
            .flat_map(|definition| {
                definition.models.iter().map(move |model| {
                    (
                        definition.name.clone(),
                        model.id.clone(),
                        model.alias.clone().unwrap_or_else(|| model.id.clone()),
                    )
                })
            })
            .collect()
    }

    /// Records this request's bill, then reads monthly totals for enabled providers/models.
    /// Each request builds exactly one summary, so the bill is recorded exactly once.
    fn monthly_totals(&self) -> Result<crate::spend::SpendTotals, crate::spend::LedgerError> {
        for (provider, model, cost) in self.bill.model_totals() {
            self.app
                .spend
                .record_model(&provider, &model, &cost, crate::health::now_unix())?;
        }
        let enabled = self
            .app
            .cfg
            .provider
            .definition
            .iter()
            .filter(|definition| definition.enabled)
            .map(|definition| definition.name.clone())
            .collect::<Vec<_>>();
        let now = crate::health::now_unix();
        self.app.spend.totals_with_models(now, &enabled)
    }

    /// Puts the summary before the final `Done`, so it closes the visible answer.
    fn add_summary(&self, events: &mut Vec<Event>, citation: Option<&str>) {
        let at = events
            .iter()
            .rposition(|event| matches!(event, Event::Done(_)))
            .unwrap_or(events.len());
        events.insert(at, self.summary(citation));
    }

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
            bill: self.bill.clone(),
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
                error.get_or_insert(failure);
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
    if let Some(failure) = error {
        warn!("stream failed: {failure}");
        fin.failed = true;
    }
    drop(fin);
}

fn keep_progress(events: Vec<Event>) -> Vec<String> {
    events
        .into_iter()
        .filter_map(|event| match event {
            Event::Progress(text) => Some(text),
            _ => None,
        })
        .collect()
}

fn progress_message(text: impl Into<String>) -> String {
    format!("  {}\n", text.into())
}

fn progress_events(events: Vec<String>) -> Vec<Event> {
    events.into_iter().map(Event::Progress).collect()
}

async fn run_profile_attempt(
    app: Arc<App>,
    profile: &crate::config::ProfileConfig,
    intent: profiles::ProfileIntent,
    conv: crate::ir::Conversation,
    params: crate::openai::Params,
    reason: String,
    finalizers: &FinalizerContext,
) -> CollectedAttempt {
    let piped = profiles::run_with_locality(
        Arc::clone(&app),
        profile.clone(),
        intent,
        conv,
        params,
        finalizers.bill.clone(),
    );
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
    base_opts: &CallOpts,
    finalizers: &FinalizerContext,
    base: EffortLevel,
    auto_decision: Option<Decision>,
) -> Result<ModeAttempt, ApiError> {
    let (min_tier, mut reason, walked) = if mode == "cycle" {
        let (decision, slot) = app.cycle_chain(conv, base).map_err(model_not_found)?;
        let walked = app.walk_cycle(slot, decision.steps, conv, base_opts).await;
        (decision.min_tier, decision.reason, walked)
    } else {
        let decision = match auto_decision {
            Some(decision) => decision,
            None => app.chain_for(mode, conv, base).map_err(model_not_found)?,
        };
        let walked = app.walk_auto(None, decision.steps, conv, base_opts).await;
        (decision.min_tier, decision.reason, walked)
    };
    let started = walked.map_err(ApiError::from_failure)?;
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
    let (collected_events, error) = collect_events(events).await;
    finish_attempt(
        &collected_events,
        error.as_ref(),
        finalizers.make(None, reason.clone(), min_tier, target_cell),
    );
    Ok(ModeAttempt {
        collected: CollectedAttempt {
            events: collected_events,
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

fn mode_outcome(mut events: Vec<Event>, attempt: ModeAttempt, reason: &str) -> RouteOutcome {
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

async fn run_profile_fallback(
    app: Arc<App>,
    profile: crate::config::ProfileConfig,
    intent: profiles::ProfileIntent,
    profile_reason: String,
    conv: crate::ir::Conversation,
    params: crate::openai::Params,
    finalizers: &FinalizerContext,
) -> Result<RouteOutcome, ApiError> {
    let initial = run_profile_attempt(
        Arc::clone(&app),
        &profile,
        intent,
        conv.clone(),
        params.clone(),
        profile_reason.clone(),
        finalizers,
    )
    .await;
    let Some(initial_error) = initial.error.as_ref() else {
        return Ok(profile_outcome(&profile, vec![], initial, profile_reason));
    };
    if matches!(initial_error, BackendError::Refusal(_)) {
        return Err(ApiError::from_backend(initial_error));
    }
    let first_failure = initial_error.to_string();
    let mut history = keep_progress(initial.events);
    let fallback_mode = if intent.local_only {
        "auto:local"
    } else {
        "auto"
    };
    history.push(progress_message(format!(
        "profile {} failed ({first_failure}); switching to {fallback_mode}",
        profile.name
    )));
    let mut auto_conv = conv.clone();
    apply_request_style(&mut auto_conv, "auto", intent.task);
    let selection = if intent.local_only || intent.task == Some(crate::config::Task::Chat) {
        profiles::AutoRouteSelection {
            base: EffortLevel::Standard,
            decision: None,
        }
    } else {
        profiles::auto_route_selection(&app, fallback_mode, &auto_conv, &finalizers.bill, false)
            .await
    };
    let base = selection.base;
    let auto_decision = selection.decision;
    let opts = CallOpts {
        params: params.clone(),
        num_ctx: None,
        keep_alive: None,
        effort: None,
        with_tools: true,
        bill: finalizers.bill.clone(),
    };

    let auto_result = run_mode_attempt(
        Arc::clone(&app),
        fallback_mode,
        &auto_conv,
        &opts,
        finalizers,
        base,
        auto_decision.clone(),
    )
    .await;
    let auto_failure = match auto_result {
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
                    intent,
                    conv.clone(),
                    params.clone(),
                    format!(
                        "{}; retried after auto selected a profile-stage model",
                        profile_reason
                    ),
                    finalizers,
                )
                .await;
                if let Some(retry_error) = retry.error.as_ref() {
                    let retry_failure = retry_error.to_string();
                    history.extend(keep_progress(retry.events));
                    history.push(progress_message(format!(
                        "profile retry failed ({retry_failure}); retaining the auto response"
                    )));
                } else {
                    return Ok(profile_outcome(
                        &profile,
                        progress_events(history),
                        retry,
                        format!(
                            "{}; recovered after auto selected a profile-stage model",
                            profile_reason
                        ),
                    ));
                }
            }
            return Ok(mode_outcome(
                progress_events(history),
                auto,
                &format!(
                    "profile {} failed; fallback to {fallback_mode}",
                    profile.name
                ),
            ));
        }

        Err(mut error) if intent.local_only => {
            let local_failure = error.message.clone();
            let progress = progress_text(&history);
            error.message = format!(
                "{progress}\nprofile failed ({first_failure}); auto:local could not start ({local_failure})"
            );
            return Err(error);
        }
        Err(error) => {
            let failure = error.message;
            history.push(progress_message(format!(
                "auto could not start ({failure}); switching to cycle"
            )));
            failure
        }
    };

    let cycle_result = run_mode_attempt(
        Arc::clone(&app),
        "cycle",
        &auto_conv,
        &opts,
        finalizers,
        base,
        None,
    )
    .await;
    match cycle_result {
        Ok(cycle) => {
            let cycle_model = format!("{} {}", cycle.backend, cycle.model_name);
            match run_mode_attempt(
                Arc::clone(&app),
                fallback_mode,
                &auto_conv,
                &opts,
                finalizers,
                base,
                auto_decision.clone(),
            )
            .await
            {
                Ok(auto_retry) => {
                    if auto_retry
                        .collected
                        .target
                        .as_ref()
                        .is_some_and(|target| profiles::matches_target(&app, &profile, target))
                    {
                        let retry = run_profile_attempt(
                            Arc::clone(&app),
                            &profile,
                            intent,
                            conv.clone(),
                            params.clone(),
                            format!(
                                "{}; retried after auto restarted following cycle success",
                                profile_reason
                            ),
                            finalizers,
                        )
                        .await;
                        if let Some(retry_error) = retry.error.as_ref() {
                            let retry_failure = retry_error.to_string();
                            history.extend(keep_progress(retry.events));
                            history.push(progress_message(format!(
                                "profile retry failed ({retry_failure}); retaining the restarted auto response"
                            )));
                        } else {
                            return Ok(profile_outcome(
                                &profile,
                                progress_events(history),
                                retry,
                                format!(
                                    "{}; recovered after auto restarted following cycle success",
                                    profile_reason
                                ),
                            ));
                        }
                    }
                    return Ok(mode_outcome(
                        progress_events(history),
                        auto_retry,
                        &format!(
                            "profile and auto failed; cycle found {cycle_model}; restarted auto"
                        ),
                    ));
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
                    intent,
                    conv,
                    params,
                    format!(
                        "{}; retried after cycle selected a profile-stage model",
                        profile_reason
                    ),
                    finalizers,
                )
                .await;
                if let Some(retry_error) = retry.error.as_ref() {
                    let retry_failure = retry_error.to_string();
                    history.extend(keep_progress(retry.events));
                    history.push(progress_message(format!(
                        "profile retry failed ({retry_failure}); retaining the cycle response"
                    )));
                } else {
                    return Ok(profile_outcome(
                        &profile,
                        progress_events(history),
                        retry,
                        format!(
                            "{}; recovered after cycle selected a profile-stage model",
                            profile_reason
                        ),
                    ));
                }
            }
            Ok(mode_outcome(
                progress_events(history),
                cycle,
                &format!("profile and auto failed; fallback to cycle ({auto_failure})"),
            ))
        }
        Err(mut error) => {
            let cycle_failure = error.message.clone();
            error.message = format!(
                "profile failed ({first_failure}); auto failed ({auto_failure}); cycle could not start ({cycle_failure})"
            );
            let progress = progress_text(&history);
            error.message = format!("{progress}\n{}", error.message);
            Err(error)
        }
    }
}

fn progress_text(events: &[String]) -> String {
    events.concat()
}

// Unbounded on purpose: a slow or stalled client must never pause the request task, so the
// fallback chain always runs to completion. Frames are bounded by the model's own output.
fn detached_sse<F, Fut>(tasks: &TaskTracker, work: F) -> Response
where
    F: FnOnce(mpsc::UnboundedSender<SseEvent>) -> Fut,
    Fut: Future<Output = ()> + Send + 'static,
{
    let (frames, mut received) = mpsc::unbounded_channel();
    tasks.spawn(work(frames));
    let body = async_stream::stream! {
        while let Some(frame) = received.recv().await {
            yield Ok::<_, Infallible>(frame);
        }
    };
    Sse::new(body)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
        .into_response()
}

fn send_frame(frames: &mpsc::UnboundedSender<SseEvent>, frame: SseEvent) {
    if frames.send(frame).is_err() {
        debug!("client disconnected; finishing the request without streaming");
    }
}

// The writer hides some events (reasoning or progress) when `reasoning_field` is "none".
fn send_chunk(writer: &mut ChunkWriter, frames: &mpsc::UnboundedSender<SseEvent>, event: &Event) {
    if let Some(value) = writer.chunk(event) {
        send_frame(frames, SseEvent::default().data(value.to_string()));
    }
}

// Runs the request on its own task, so the work survives the client dropping the connection.
async fn detached(
    tasks: &TaskTracker,
    work: impl Future<Output = Result<Response, ApiError>> + Send + 'static,
) -> Result<Response, ApiError> {
    let (done, response) = oneshot::channel();
    tasks.spawn(async move {
        if let Err(Err(error)) = done.send(work.await) {
            debug!(
                "client disconnected before the response was ready: {}",
                error.message
            );
        }
    });
    response.await.unwrap_or(Err(ApiError::new(
        500,
        "internal_error",
        "request task ended without a response",
    )))
}

fn profile_fallback_sse(
    app: Arc<App>,
    profile: crate::config::ProfileConfig,
    intent: profiles::ProfileIntent,
    reason: String,
    conv: crate::ir::Conversation,
    params: crate::openai::Params,
    finalizers: FinalizerContext,
) -> Response {
    let profile_name = profile.name.clone();
    let stream_profile_name = profile_name.clone();
    let route_reason = format!("{reason}; profile failure falls back to auto, then cycle");
    let reasoning_field = app.cfg.server.reasoning_field;
    let requests = app.requests.clone();
    let mut response = detached_sse(&requests, move |frames| async move {
        send_frame(
            &frames,
            SseEvent::default().comment("ai-router is selecting a model"),
        );
        match run_profile_fallback(
            Arc::clone(&app),
            profile,
            intent,
            reason,
            conv,
            params,
            &finalizers,
        )
        .await
        {
            Ok(mut outcome) => {
                let citation = footer_citation(&app, &outcome.model_name);
                let mut writer =
                    chunk_writer(&outcome.model_name, reasoning_field, citation.as_deref());
                if outcome.profile_name.is_none() {
                    writer.set_provider(&outcome.attribution_backend);
                }
                finalizers.add_summary(&mut outcome.events, citation.as_deref());
                for event in &outcome.events {
                    send_chunk(&mut writer, &frames, event);
                }
            }
            Err(error) => {
                let model = format!("profile/{stream_profile_name}");
                let citation = footer_citation(&app, &model);
                let mut writer = chunk_writer(&model, reasoning_field, citation.as_deref());
                for event in [
                    Event::Text(format!("\n\n[ai-router error: {}]", error.message)),
                    finalizers.summary(citation.as_deref()),
                    Event::Done(openai::FinishReason::Stop),
                ] {
                    send_chunk(&mut writer, &frames, &event);
                }
            }
        }
        send_frame(&frames, SseEvent::default().data("[DONE]"));
    });
    add_route_headers(
        response.headers_mut(),
        &format!("pipeline:{profile_name}"),
        "profile",
        &route_reason,
        Some(&profile_name),
    );
    response
}

fn footer_citation(app: &App, model: &str) -> Option<String> {
    app.cfg
        .global
        .citation_before_time
        .then(|| crate::prompts::random_citation_for(model))
}

fn chunk_writer(
    model: &str,
    reasoning_field: crate::config::ReasoningField,
    citation_text: Option<&str>,
) -> ChunkWriter {
    let mut writer = ChunkWriter::new(model, reasoning_field);
    if let Some(selected_citation) = citation_text {
        writer.set_citation(selected_citation.to_owned());
    }
    writer
}

fn model_not_found(error: impl std::fmt::Display) -> ApiError {
    ApiError::new(404, "model_not_found", error.to_string())
}

/// How the chat handler walks its chain.
enum Walk {
    Cycle(crate::router::CycleSlot),
    /// `auto:local` is excluded: its cycle fallback would reach cloud models.
    AutoWithCycle(EffortLevel),
    Sticky,
}

impl Walk {
    async fn run(
        self,
        app: &App,
        mode: &str,
        sticky: Option<&Target>,
        steps: Vec<crate::router::Step>,
        conv: &crate::ir::Conversation,
        opts: &CallOpts,
    ) -> Result<crate::router::Started, RouteFailure> {
        match self {
            Self::Cycle(slot) => app.walk_cycle(slot, steps, conv, opts).await,
            Self::AutoWithCycle(base) => {
                app.walk_auto_with_cycle(mode, sticky, steps, conv, opts, base)
                    .await
            }
            Self::Sticky => app.walk_sticky(sticky, steps, conv, opts).await,
        }
    }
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

fn apply_request_style(
    conv: &mut crate::ir::Conversation,
    model: &str,
    code_task: Option<crate::config::Task>,
) {
    if matches!(model, "auto" | "cycle" | "auto:local" | "auto:cloud") {
        insert_router_instruction(conv, profiles::AUTO_STYLE_PROMPT);
    }
    let code_request = crate::code_rules::detect_with_intent(
        conv,
        code_task.map(|task| task == crate::config::Task::Codegen),
    );
    if let Some(code) = code_request {
        insert_router_instruction(conv, profiles::CODEGEN_WORKFLOW_PROMPT);
        if code.language == Some("rust") {
            insert_router_instruction(conv, profiles::RUST_ERROR_HANDLING_PROMPT);
        }
        for rules in code.rules() {
            insert_router_instruction(conv, rules);
        }
    }
}

async fn chat(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let begun = Instant::now();
    let mut req: ChatRequest = serde_json::from_slice(&body)
        .map_err(|e| ApiError::bad_request(format!("invalid request body: {e}")))?;
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("`messages` must not be empty"));
    }
    let request_effort = req
        .extra
        .remove("reasoning_effort")
        .and_then(|value| value.as_str().map(str::to_owned));
    let mut params = req.take_params();
    params.prefer_batch = headers
        .get("x-ai-router-batch")
        .is_some_and(|value| value == "true");
    if params.prefer_batch && req.stream {
        return Err(ApiError::bad_request(
            "`X-AI-Router-Batch` requires `stream: false`",
        ));
    }
    let (mut conv, dropped) = openai::ingest(req.messages, req.tools);
    if !dropped.is_empty() {
        debug!("sanitized the history: dropped {dropped:?}");
    }
    if conv.messages.is_empty() {
        return Err(ApiError::bad_request("no usable messages after sanitizing"));
    }
    let requested = req.model;
    let thread_key = conv.thread_key();
    let bill = Bill::default();
    let classified_task = if profiles::needs_code_intent(&app.cfg, &requested)
        && !classify::coverage_goal(&requested, &conv)
    {
        Some(
            profiles::classify_code_intent_for_mode(&app, &conv, &bill, requested == "auto:local")
                .await
                .map_err(|error| ApiError::from_backend(&error))?,
        )
    } else {
        None
    };
    apply_request_style(&mut conv, &requested, classified_task);

    // A coverage goal moves up its ladder, so it is never held to the sticky backend.
    // Auto effort escalates while the newest tool-call batch keeps repeating.
    let auto_routed = is_auto_or_profile(&requested) && !classify::coverage_goal(&requested, &conv);
    let stuck = auto_routed && EffortLevel::is_stuck(conv.trailing_tool_repeats());
    let pinned = if auto_routed && conv.in_tool_loop() {
        app.sticky.get(thread_key)
    } else {
        None
    };

    // 1. Profiles normally respect the sticky tool-loop model; code workflows resume their own stage.
    let mut profile_note = None;
    let mut selection = None;
    match profiles::select_with_task(&app.cfg, &requested, &conv, classified_task) {
        Err(error) => {
            return Err(model_not_found(error));
        }
        Ok(Some(sel)) => {
            // Code workflows own their tool-loop continuation and stage-local effort
            // escalation. A sticky backend or the general repeated-tool guard must
            // not bypass their workflow state on the next client request.
            let code_workflow = sel.profile.workflow == Some(crate::config::ProfileWorkflow::Code);
            if code_workflow || (pinned.is_none() && !stuck) {
                if profiles::tools_ok_for_mode(&app, sel.profile, &conv, requested == "auto:local")
                    .await
                {
                    selection = Some(sel);
                } else {
                    profile_note = Some(format!(
                        "profile {} skipped: its last stage cannot use tools",
                        sel.profile.name
                    ));
                }
            }
        }
        Ok(None) => {}
    }

    let finalizers = FinalizerContext {
        app: Arc::clone(&app),
        thread_key,
        requested: requested.clone(),
        prompt: conv.last_user_text().to_owned(),
        estimated_tokens: conv.estimated_tokens(),
        has_tools: !conv.tools.is_empty(),
        bill: bill.clone(),
        begun,
    };
    let target_cell = Arc::new(Mutex::new(None));

    if let Some(chosen) = selection {
        let profile = chosen.profile.clone();
        let intent = profiles::ProfileIntent {
            language: chosen.language,
            task: chosen.code_task,
            local_only: requested == "auto:local",
        };
        let reason = chosen.reason;
        if req.stream {
            return Ok(profile_fallback_sse(
                Arc::clone(&app),
                profile,
                intent,
                reason,
                conv,
                params,
                finalizers,
            ));
        }
        let requests = app.requests.clone();
        return detached(&requests, async move {
            let mut outcome = run_profile_fallback(
                Arc::clone(&app),
                profile,
                intent,
                reason,
                conv,
                params,
                &finalizers,
            )
            .await?;
            let citation = footer_citation(&app, &outcome.model_name);
            finalizers.add_summary(&mut outcome.events, citation.as_deref());
            let mut writer = chunk_writer(
                &outcome.model_name,
                app.cfg.server.reasoning_field,
                citation.as_deref(),
            );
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
            Ok(response)
        })
        .await;
    }

    let fallback_model = if requested.starts_with("profile/") {
        "auto"
    } else {
        &requested
    };
    let (base, auto_decision) = if matches!(fallback_model, "auto" | "auto:cloud")
        && !classify::coverage_goal(fallback_model, &conv)
    {
        let auto_selection =
            profiles::auto_route_selection(&app, fallback_model, &conv, &finalizers.bill, true)
                .await;
        (auto_selection.base, auto_selection.decision)
    } else if fallback_model == "cycle" && !classify::coverage_goal(fallback_model, &conv) {
        (
            profiles::estimated_effort(&app, &conv, &finalizers.bill).await,
            None,
        )
    } else {
        (EffortLevel::Standard, None)
    };
    let (decision, walk) = match fallback_model {
        "cycle" => app
            .cycle_chain(&conv, base)
            .map(|(decision, slot)| (decision, Walk::Cycle(slot))),
        "auto" | "auto:cloud" => match auto_decision {
            Some(decision) => Ok((decision, Walk::AutoWithCycle(base))),
            None => app
                .chain_for(fallback_model, &conv, base)
                .map(|decision| (decision, Walk::AutoWithCycle(base))),
        },
        other => app
            .chain_for(other, &conv, base)
            .map(|decision| (decision, Walk::Sticky)),
    }
    .map_err(model_not_found)?;
    let min_tier = decision.min_tier;
    let base_opts = CallOpts {
        params,
        num_ctx: None,
        keep_alive: None,
        effort: request_effort,
        with_tools: true,
        bill: finalizers.bill.clone(),
    };
    let opts = base_opts;
    let (mut steps, mut reason) = (decision.steps, decision.reason);
    let stuck_batches = conv.trailing_tool_repeats();
    let mut sticky: Option<Target> = None;
    if matches!(walk, Walk::Cycle(_)) {
        // Each cycle request takes its scheduled turn, even during tool exchanges.
        // Textualizing the pending exchange keeps it portable to the next model.
        conv.textualize_pending_tool_loop();
    } else if let Some(target) = pinned.as_ref().filter(|target| {
        !stuck
            && steps
                .iter()
                .any(|step| app.step_matches_target(step, target))
    }) {
        reason = format!(
            "tool loop: sticky to {} {}; {reason}",
            target.backend_label(),
            target.model()
        );
        sticky = Some(target.clone());
    } else if stuck || pinned.is_some() {
        // The chain moves to another model, so the pending exchange is textualized to stay portable.
        conv.textualize_pending_tool_loop();
        if stuck {
            reason = format!("stuck after {stuck_batches} identical tool-call batches; {reason}");
        }
        // No level model runs on the LAN, so LAN-only `auto:local` advances past the stuck model.
        if let Some(active) = pinned
            .as_ref()
            .filter(|_| stuck && decision.effort.is_none())
        {
            steps = app.advance_chain_after_target(steps, active).await;
            if steps.is_empty() {
                return Err(ApiError::new(
                    503,
                    "no_backend_available",
                    "repeated tool-call loop detected; no later configured model is available",
                ));
            }
        }
    }
    if let Some(note) = profile_note {
        reason = format!("{note}; {reason}");
    }
    let mode = fallback_model.to_owned();
    if req.stream {
        // Return the SSE response before waiting for the backend's first event. In
        // particular, a cold Ollama model may need time to load into memory; without
        // an early response Zed sees an idle HTTP request and reports a disconnect.
        let pending_reason = reason.clone();
        let requests = app.requests.clone();
        let mut response = detached_sse(&requests, move |frames| async move {
            send_frame(
                &frames,
                SseEvent::default().comment("ai-router is selecting a model"),
            );
            let started = match walk
                .run(&app, &mode, sticky.as_ref(), steps, &conv, &opts)
                .await
            {
                Ok(started) => started,
                Err(error) => {
                    let citation = footer_citation(&app, "ai-router");
                    let mut writer = chunk_writer(
                        "ai-router",
                        app.cfg.server.reasoning_field,
                        citation.as_deref(),
                    );
                    let text = Event::Text(format!("\n\n[ai-router error: {}]", error.message()));
                    for event in [
                        text,
                        finalizers.summary(citation.as_deref()),
                        Event::Done(openai::FinishReason::Stop),
                    ] {
                        send_chunk(&mut writer, &frames, &event);
                    }
                    send_frame(&frames, SseEvent::default().data("[DONE]"));
                    return;
                }
            };
            let model_name = started.target.model().to_owned();
            let citation = footer_citation(&app, &model_name);
            let mut writer = chunk_writer(
                &model_name,
                app.cfg.server.reasoning_field,
                citation.as_deref(),
            );
            let attribution_backend = app.display_backend_label(&started.target);
            writer.set_provider(&attribution_backend);
            *target_cell
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(started.target);
            let events: EventStream = Box::pin(
                futures_util::stream::once(async move { Ok(started.first) }).chain(started.rest),
            );
            let mut tapped = tap(events, finalizers.make(None, reason, min_tier, target_cell));
            // `Done` is held back so the summary, settled once the stream ends, precedes it.
            let mut finish = openai::FinishReason::Stop;
            let mut closing = Vec::new();
            while let Some(item) = tapped.next().await {
                match item {
                    Ok(Event::Done(stop)) => finish = stop,
                    Ok(event) => send_chunk(&mut writer, &frames, &event),
                    Err(error) => {
                        closing.push(Event::Text(format!("\n\n[ai-router error: {error}]")));
                        finish = openai::FinishReason::Stop;
                        break;
                    }
                }
            }
            drop(tapped);
            closing.push(finalizers.summary(citation.as_deref()));
            closing.push(Event::Done(finish));
            for event in &closing {
                send_chunk(&mut writer, &frames, event);
            }
            send_frame(&frames, SseEvent::default().data("[DONE]"));
        });
        add_route_headers(
            response.headers_mut(),
            "routing",
            "pending",
            &pending_reason,
            None,
        );
        return Ok(response);
    }

    let requests = app.requests.clone();
    detached(&requests, async move {
        let started = walk
            .run(&app, &mode, sticky.as_ref(), steps, &conv, &opts)
            .await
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
        let events: EventStream = Box::pin(
            futures_util::stream::once(async move { Ok(started.first) }).chain(started.rest),
        );
        let stream = tap(
            events,
            finalizers.make(None, reason.clone(), min_tier, target_cell),
        );

        let citation = footer_citation(&app, &model_name);
        let mut writer = chunk_writer(
            &model_name,
            app.cfg.server.reasoning_field,
            citation.as_deref(),
        );
        writer.set_provider(&attribution_backend);
        let mut collected = Vec::new();
        let mut s = stream;
        while let Some(ev) = s.next().await {
            match ev {
                Ok(e) => collected.push(e),
                Err(e) => return Err(ApiError::from_backend(&e)),
            }
        }
        drop(s);
        finalizers.add_summary(&mut collected, citation.as_deref());
        let mut response = Json(writer.complete(&collected)).into_response();
        add_route_headers(response.headers_mut(), &backend, &tier, &reason, None);
        Ok(response)
    })
    .await
}

async fn completions(State(app): State<Arc<App>>, body: Bytes) -> Result<Response, ApiError> {
    let req: CompletionRequest = serde_json::from_slice(&body)
        .map_err(|e| ApiError::bad_request(format!("invalid request body: {e}")))?;
    let done = completion::complete(&app, &req)
        .await
        .map_err(|error| ApiError::new(error.status(), "completion_error", error.to_string()))?;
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
