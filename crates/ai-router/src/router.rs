//! The routing core: which backends to try, in which order, under which
//! rules (see the README). The walk only commits to a backend once it produced
//! its first event, so every failure before that is a silent fallback.

use crate::artifacts::Artifacts;
use crate::backends::anthropic::{self, Anthropic};
use crate::backends::compat::Compat;
use crate::backends::gemini::{self, Gemini};
use crate::backends::mistral::{self, Mistral};
use crate::backends::ollama::{self, ChatOptions, Ollama};
use crate::backends::openai::Openai;
use crate::backends::{BackendError, EventStream, NativeOpts};
use crate::cache::{Key, ResponseCache};
use crate::classify;
use crate::config::{
    BackendKind, Config, Dialect, LadderProvider, ProfileProvider, PromptCache, TierConfig,
};
use crate::decisions::DecisionLog;
use crate::health::{Health, month_index, now_unix};
use crate::ir::{Conversation, ToolCall, ToolDef, new_tool_call_id};
use crate::openai::{Event, Params};
use crate::render;
use crate::sync::lock;
use crate::{debug, info};
use futures_util::StreamExt;
use router_shared::Tier;
use router_shared::scorer::Scorer;
use serde_json::Value;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A concrete backend + model the router can call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    Ollama {
        tier: Tier,
        host: String,
        model: String,
    },
    /// An OpenAI-compatible endpoint: a tier's or a configured cloud fallback.
    Compat {
        tier: Tier,
        quota_fallback: bool,
        provider: String,
        model: String,
    },
}

impl Target {
    pub fn breaker_key(&self) -> String {
        match self {
            Target::Ollama { host, .. } => format!("ollama@{}", strip_scheme(host)),
            Target::Compat { provider, .. } => provider.clone(),
        }
    }

    pub fn backend_label(&self) -> String {
        self.breaker_key()
    }

    pub fn tier_label(&self) -> &'static str {
        match self {
            Target::Compat {
                quota_fallback: true,
                ..
            } => "cloud-fallback",
            Target::Ollama { tier, .. } | Target::Compat { tier, .. } => tier.as_str(),
        }
    }

    pub fn tier(&self) -> Tier {
        match self {
            Target::Ollama { tier, .. } | Target::Compat { tier, .. } => *tier,
        }
    }

    pub fn model(&self) -> &str {
        match self {
            Target::Ollama { model, .. } | Target::Compat { model, .. } => model,
        }
    }

    fn is_primary_cloud(&self) -> bool {
        matches!(
            self,
            Target::Compat {
                tier: Tier::Cloud,
                quota_fallback: false,
                provider,
                ..
            } if provider == anthropic::PROVIDER
        )
    }

    fn is_cloud_fallback_source(&self) -> bool {
        matches!(
            self,
            Target::Compat {
                tier: Tier::Cloud,
                quota_fallback: false,
                ..
            }
        )
    }
}

const MISTRAL_BASE_URL: &str = "https://api.mistral.ai/v1";

pub(crate) fn strip_scheme(url: &str) -> &str {
    url.split_once("://")
        .map_or(url, |(_, r)| r)
        .trim_end_matches('/')
}

/// The chain for one request and why it was chosen.
#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub steps: Vec<Step>,
    pub reason: String,
    /// Minimum tier from the scorer; `None` for explicit model ids and
    /// `auto:cloud`.
    pub min_tier: Option<Tier>,
}

/// One entry of a routing chain, resolved lazily during the walk.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// The backend that served the previous turn of this thread.
    Pinned(Target),
    /// A tier; `models` overrides the tier's configured model list.
    Tier {
        tier: Tier,
        models: Option<Vec<String>>,
    },
    /// OpenAI fallback; used after a primary cloud quota, availability, or unsupported-parameter failure.
    QuotaOpenaiFallback { model: String },
    /// One model of `[cloud.openrouter]`, tried before the cloud tier. Any failure moves to the next step.
    OpenRouter { model: String },
    /// Configured fallback provider; used after a cloud quota, availability, or unsupported-parameter
    /// failure, unless the chain has no cloud step (explicit `gemini/...`).
    QuotaFallback { model: String },
    /// A profile-only provider endpoint, independent of the configured cloud tier.
    ProfileProvider {
        provider: ProfileProvider,
        model: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Restrict {
    None,
    LanOnly,
    CloudFirst,
}

/// Builds the chain for `auto` from the scorer's minimum tier: walk upward to
/// cloud, use the quota fallback when eligible, then degrade through lower tiers.
pub fn auto_chain(cfg: &Config, min: Tier, restrict: Restrict) -> Vec<Step> {
    let configured = |t: Tier| {
        cfg.tier(t)
            .is_some_and(|tc| cfg.provider_enabled(tc.backend))
    };
    let tier = |t: Tier| {
        let tc = cfg.tier(t);
        let models = tc.map(|tc| tc.models.clone()).unwrap_or_default();
        let backend = tc.map(|tc| tc.backend).unwrap_or(BackendKind::Ollama);
        let allowed: Vec<String> = models
            .into_iter()
            .filter(|m| cfg.model_allowed_for(backend, m))
            .collect();
        Step::Tier {
            tier: t,
            models: if allowed.is_empty() {
                None
            } else {
                Some(allowed)
            },
        }
    };
    // Without a remote tier, "a LAN machine is enough" means this one, not the cloud.
    let min = if min == Tier::Remote && !configured(Tier::Remote) {
        Tier::Local
    } else {
        min
    };
    let mut steps = Vec::new();
    match restrict {
        Restrict::LanOnly => {
            let min = min.min(Tier::Remote);
            let mut candidates = Vec::new();
            for t in [Tier::Local, Tier::Remote]
                .into_iter()
                .filter(|t| *t >= min)
            {
                if configured(t) {
                    candidates.push(tier(t));
                }
            }
            if min == Tier::Remote && configured(Tier::Local) {
                candidates.push(tier(Tier::Local));
            }
            sort_by_provider_priority(cfg, &mut candidates);
            steps.extend(candidates);
        }
        Restrict::CloudFirst | Restrict::None => {
            let min = if restrict == Restrict::CloudFirst {
                Tier::Cloud
            } else {
                min
            };
            let mut preferred = Vec::new();
            let mut quota_fallbacks = Vec::new();
            let mut degraded = Vec::new();
            for t in Tier::ALL.into_iter().filter(|t| *t >= min) {
                if t == Tier::Cloud
                    && cfg.openrouter_enabled()
                    && let Some(models) = cfg
                        .cloud
                        .as_ref()
                        .and_then(|c| c.openrouter.as_ref())
                        .map(|f| &f.models)
                {
                    preferred.extend(
                        models
                            .iter()
                            .filter(|m| cfg.model_allowed("openrouter", m))
                            .cloned()
                            .map(|model| Step::OpenRouter { model }),
                    );
                }
                if configured(t) {
                    preferred.push(tier(t));
                }
                if t == Tier::Cloud {
                    if cfg.provider_enabled(BackendKind::OpenaiCompat)
                        && let Some(models) = cfg
                            .cloud
                            .as_ref()
                            .and_then(|c| c.openai_fallback.as_ref())
                            .map(|f| &f.models)
                    {
                        quota_fallbacks.extend(
                            models
                                .iter()
                                .filter(|m| cfg.model_allowed("openai_compat", m))
                                .cloned()
                                .map(|model| Step::QuotaOpenaiFallback { model }),
                        );
                    }
                    if let Some(qf) = cfg.cloud.as_ref().and_then(|c| c.quota_fallback.as_ref())
                        && cfg.provider_enabled(qf.backend)
                    {
                        quota_fallbacks.extend(
                            qf.models
                                .iter()
                                .filter(|m| cfg.model_allowed(qf.backend.as_str(), m))
                                .cloned()
                                .map(|model| Step::QuotaFallback { model }),
                        );
                    }
                }
            }
            for t in Tier::ALL.into_iter().rev().filter(|t| *t < min) {
                if configured(t) {
                    degraded.push(tier(t));
                }
            }
            sort_by_provider_priority(cfg, &mut preferred);
            sort_by_provider_priority(cfg, &mut quota_fallbacks);
            sort_by_provider_priority(cfg, &mut degraded);
            steps.extend(preferred);
            steps.extend(quota_fallbacks);
            steps.extend(degraded);
        }
    }
    steps
}

fn sort_by_provider_priority(cfg: &Config, steps: &mut [Step]) {
    steps.sort_by_key(|step| step_provider_priority(cfg, step));
}

fn step_provider_priority(cfg: &Config, step: &Step) -> u32 {
    let compat_priority = |base_url: &str| cfg.compat_host_priority(base_url);
    match step {
        Step::Tier { tier, .. } => cfg.tier(*tier).map_or(100, |tier| {
            if tier.backend == BackendKind::OpenaiCompat {
                tier.base_url
                    .as_deref()
                    .map_or(cfg.provider_priority(tier.backend), compat_priority)
            } else {
                cfg.provider_priority(tier.backend)
            }
        }),
        Step::OpenRouter { .. } => cfg.providers.openrouter_priority,
        Step::QuotaOpenaiFallback { .. } => cfg
            .cloud
            .as_ref()
            .and_then(|cloud| cloud.openai_fallback.as_ref())
            .map_or(cfg.providers.openai_compat_priority, |fallback| {
                compat_priority(&fallback.base_url)
            }),
        Step::QuotaFallback { .. } => cfg
            .cloud
            .as_ref()
            .and_then(|cloud| cloud.quota_fallback.as_ref())
            .map_or(100, |fallback| {
                if fallback.backend == BackendKind::OpenaiCompat {
                    compat_priority(&fallback.base_url)
                } else {
                    cfg.provider_priority(fallback.backend)
                }
            }),
        Step::ProfileProvider { provider, .. } => cfg.profile_provider_priority(*provider),
        Step::Pinned(_) => 100,
    }
}

/// Per-call options that may override the tier's defaults (pipeline stages).
#[derive(Debug, Clone, Default)]
pub struct CallOpts {
    pub params: Params,
    pub num_ctx: Option<u32>,
    pub keep_alive: Option<String>,
    pub effort: Option<String>,
    pub with_tools: bool,
}

pub struct Started {
    pub target: Target,
    pub first: Event,
    pub rest: EventStream,
    /// What was tried before this target, for the reason header.
    pub skipped: Vec<String>,
    /// Replayed from the response cache: `target` did not run.
    pub cached: bool,
}

impl Started {
    /// The backend label, marked when the answer came from the cache.
    pub fn who(&self) -> String {
        let label = self.target.backend_label();
        if self.cached {
            format!("{label} (cache hit)")
        } else {
            label
        }
    }
}

#[derive(Debug)]
pub struct RouteFailure {
    pub attempts: Vec<String>,
    /// The last real backend error, if any (decides the HTTP status).
    pub last_error: Option<BackendError>,
}

impl RouteFailure {
    pub fn message(&self) -> String {
        if self.attempts.is_empty() {
            "no backend is configured for this request".into()
        } else {
            format!(
                "no backend could serve the request: {}",
                self.attempts.join("; ")
            )
        }
    }
}

enum Try {
    Started(Started),
    /// Not attempted. `unavailable` marks quota/availability reasons, which
    /// open the way to the cloud fallback chain.
    Skip {
        why: String,
        unavailable: bool,
    },
    Failed(BackendError),
}

pub struct Sticky {
    ttl: Duration,
    map: Mutex<HashMap<u64, (Instant, Target)>>,
}

impl Sticky {
    pub fn new(ttl: Duration) -> Self {
        Sticky {
            ttl,
            map: Mutex::new(HashMap::new()),
        }
    }

    pub fn get(&self, key: u64) -> Option<Target> {
        let m = lock(&self.map);
        m.get(&key)
            .filter(|(at, _)| at.elapsed() < self.ttl)
            .map(|(_, t)| t.clone())
    }

    pub fn set(&self, key: u64, t: Target) {
        let mut m = lock(&self.map);
        if m.len() > 10_000 {
            let ttl = self.ttl;
            m.retain(|_, (at, _)| at.elapsed() < ttl);
        }
        m.insert(key, (Instant::now(), t));
    }
}

pub struct App {
    pub cfg: Config,
    pub lan: reqwest::Client,
    pub cloud: reqwest::Client,
    pub health: Health,
    pub sticky: Sticky,
    pub log: DecisionLog,
    /// Picks the minimum tier of `auto` requests.
    pub scorer: Scorer,
    /// Prompt/response cache in front of every model call (`[cache]` in the config).
    pub cache: Option<Arc<ResponseCache>>,
    pub artifacts: Arc<Artifacts>,
    cycle_cursor: std::sync::atomic::AtomicUsize,
}

/// How to reach a cloud target.
struct Endpoint {
    kind: BackendKind,
    base_url: String,
    key_lit: Option<String>,
    key_env: Option<String>,
    dialect: Dialect,
    num_ctx: Option<u32>,
    native: NativeOpts,
}

/// A cloud call ready to be sent (and sent again for the one retry).
enum Cloud {
    Compat(Compat, Value),
    Openai(Openai, Value),
    Anthropic(Anthropic, Conversation),
    Gemini(Gemini, Conversation),
    Mistral(Mistral, Value),
}

impl Cloud {
    async fn open(&self, model: &str, params: &Params) -> Result<EventStream, BackendError> {
        match self {
            Cloud::Compat(c, body) => c.chat(body.clone()).await,
            Cloud::Openai(o, body) => o.chat(body.clone()).await,
            Cloud::Anthropic(a, conv) => a.chat(model, conv, params).await,
            Cloud::Gemini(g, conv) => g.chat(model, conv, params).await,
            Cloud::Mistral(m, body) => m.chat(body.clone()).await,
        }
    }
}

impl App {
    pub fn new(cfg: Config) -> anyhow::Result<App> {
        let r = &cfg.router;
        let connect = Duration::from_secs(r.connect_timeout_seconds);
        let read = Duration::from_secs(r.first_event_timeout_seconds.max(30));
        // LAN hosts must never go through an HTTP proxy from the environment.
        // Building a client only fails if the TLS backend cannot start, which no config can fix.
        let lan = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(connect)
            .read_timeout(read)
            .build()
            .expect("the HTTP client builds with static settings");
        let cloud = reqwest::Client::builder()
            .connect_timeout(connect)
            .read_timeout(read)
            .build()
            .expect("the HTTP client builds with static settings");
        let log_path = (!r.log_decisions.trim().is_empty())
            .then(|| crate::config::expand_home(&r.log_decisions));
        Ok(App {
            health: Health::new(
                Duration::from_secs(r.breaker_cooldown_seconds),
                Duration::from_secs(r.health_ttl_seconds),
                Duration::from_secs(r.network_probe_ttl_seconds),
            ),
            sticky: Sticky::new(Duration::from_secs(r.sticky_ttl_seconds)),
            log: DecisionLog::new(log_path),
            scorer: cfg.load_scorer()?,
            cache: cfg.cache.clone().map(|c| Arc::new(ResponseCache::open(c))),
            artifacts: Arc::new(Artifacts::new(4096)),
            cycle_cursor: std::sync::atomic::AtomicUsize::new(0),
            lan,
            cloud,
            cfg,
        })
    }

    pub fn ollama(&self, host: &str) -> Ollama {
        Ollama::new(self.lan.clone(), host)
    }

    pub fn llama_cpp(&self, url: &str) -> crate::backends::llama_cpp::LlamaCpp {
        crate::backends::llama_cpp::LlamaCpp::new(self.lan.clone(), url)
    }

    /// Ollama `/api/tags` through the health cache.
    pub async fn ollama_tags(&self, host: &str) -> Result<Vec<String>, String> {
        if let Some(r) = self.health.cached_tags(host) {
            return r;
        }
        let r = self.ollama(host).tags().await.map_err(|e| e.to_string());
        self.health.store_tags(host, r.clone());
        r
    }

    /// Whether `model` on `host` can take tools: config override first, then
    /// the capabilities Ollama reports (cached; unknown = assume no).
    pub async fn ollama_supports_tools(
        &self,
        tier: Option<&TierConfig>,
        host: &str,
        model: &str,
    ) -> bool {
        if let Some(forced) = tier.and_then(|t| t.supports_tools) {
            return forced;
        }
        self.ollama_has_capability(host, model, "tools").await
    }

    /// Whether Ollama reports `cap` (`tools`, `thinking`, ...) for `model` on
    /// `host`. Cached per model; unknown (the probe failed) = no.
    pub async fn ollama_has_capability(&self, host: &str, model: &str, cap: &str) -> bool {
        if let Some(caps) = self.health.cached_caps(host, model) {
            return caps.iter().any(|c| c == cap);
        }
        match self.ollama(host).capabilities(model).await {
            Ok(caps) => {
                let ok = caps.iter().any(|c| c == cap);
                self.health.store_caps(host, model, caps);
                ok
            }
            Err(e) => {
                debug!("capability probe of {model} on {host} failed: {e}");
                false
            }
        }
    }

    /// Cached TCP probe so an offline machine fails fast instead of hanging.
    /// Skipped (assumed up) when an HTTP(S) proxy is configured, since a direct
    /// TCP connect says nothing about reachability through the proxy.
    async fn net_up(&self, host: &str) -> bool {
        if let Some(up) = self.health.cached_net(host) {
            return up;
        }
        // The environment does not change while the router runs, so no cached answer
        // can be stale with respect to it.
        let proxied = ["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"]
            .iter()
            .any(|v| std::env::var_os(v).is_some());
        if proxied {
            return true;
        }
        let probe = tokio::net::TcpStream::connect((host, 443));
        let up = tokio::time::timeout(Duration::from_secs(2), probe)
            .await
            .is_ok_and(|connected| connected.is_ok());
        self.health.store_net(host, up);
        up
    }

    fn first_event_timeout(&self) -> Duration {
        Duration::from_secs(self.cfg.router.first_event_timeout_seconds)
    }

    /// Walks the chain and returns the first backend that starts answering.
    pub async fn walk(
        &self,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Result<Started, RouteFailure> {
        let mut attempts: Vec<String> = Vec::new();
        let mut last_error = None;
        let has_cloud_step = steps.iter().any(|s| {
            matches!(
                s,
                Step::Tier {
                    tier: Tier::Cloud,
                    ..
                } | Step::ProfileProvider { .. }
            )
        });
        let mut fallback_allowed = !has_cloud_step;
        // A breaker already open before this request still suppresses that host.
        // If it opens while trying this request's ordered models, finish the Ollama
        // fallback walk before letting cloud take over.
        let initially_open_ollama: HashSet<String> = self
            .cfg
            .tiers
            .iter()
            .filter(|tc| tc.backend == BackendKind::Ollama)
            .flat_map(|tc| tc.hosts.iter())
            .filter_map(|host| {
                let key = format!("ollama@{}", strip_scheme(host));
                self.health.open_for(&key).map(|_| key)
            })
            .collect();
        let pinned = matches!(steps.first(), Some(Step::Pinned(_)));
        let textualized = (pinned && conv.in_tool_loop()).then(|| {
            let mut c = conv.clone();
            c.textualize_pending_tool_loop();
            c
        });

        for (i, step) in steps.into_iter().enumerate() {
            // A forced switch inside a tool loop: the new model gets the pending
            // exchange as text.
            let use_conv = match (&textualized, i) {
                (Some(t), i) if i > 0 => t,
                _ => conv,
            };
            let is_openrouter_step = matches!(step, Step::OpenRouter { .. });
            let tries: Vec<(Option<Target>, Try)> = match step {
                Step::Pinned(t) => {
                    vec![(Some(t.clone()), self.try_target(&t, use_conv, opts).await)]
                }
                Step::Tier { tier, models } => {
                    self.try_tier(
                        tier,
                        models.as_deref(),
                        use_conv,
                        opts,
                        &initially_open_ollama,
                    )
                    .await
                }
                Step::QuotaOpenaiFallback { model } => {
                    if !fallback_allowed {
                        attempts.push(
                            "OpenAI fallback: not used (cloud tier failure was not fallback-eligible)"
                                .into(),
                        );
                        continue;
                    }
                    let (target, endpoint) = self.openai_fallback_target(model.clone());
                    let host = reqwest::Url::parse(&endpoint.base_url)
                        .ok()
                        .and_then(|url| url.host_str().map(str::to_owned));
                    let allowed = self.cfg.provider_enabled(BackendKind::OpenaiCompat)
                        && host.as_deref().is_none_or(|host| {
                            self.cfg.compat_host_enabled(host)
                                && self.cfg.compat_model_allowed(host, &model)
                        });
                    let result = if allowed {
                        self.try_target_with_endpoint(&target, use_conv, opts, &endpoint)
                            .await
                    } else {
                        Try::Skip {
                            why: format!("provider/model `{model}` is disabled or not allowed"),
                            unavailable: true,
                        }
                    };
                    vec![(Some(target), result)]
                }
                Step::OpenRouter { model } => {
                    let (target, endpoint) = self.openrouter_target(model.clone());
                    let allowed = self.cfg.openrouter_enabled()
                        && self.cfg.model_allowed("openrouter", &model);
                    let result = if allowed {
                        self.try_target_with_endpoint(&target, use_conv, opts, &endpoint)
                            .await
                    } else {
                        Try::Skip {
                            why: format!("OpenRouter model `{model}` is disabled or not allowed"),
                            unavailable: true,
                        }
                    };
                    vec![(Some(target), result)]
                }
                Step::QuotaFallback { model } => {
                    if !fallback_allowed {
                        attempts.push(
                            "quota fallback: not used (cloud tier failure was not fallback-eligible)"
                                .into(),
                        );
                        continue;
                    }
                    let allowed = self
                        .cfg
                        .cloud
                        .as_ref()
                        .and_then(|cloud| cloud.quota_fallback.as_ref())
                        .is_some_and(|fallback| {
                            let host = reqwest::Url::parse(&fallback.base_url)
                                .ok()
                                .and_then(|url| url.host_str().map(str::to_owned));
                            self.cfg.provider_enabled(fallback.backend)
                                && self.cfg.model_allowed_for(fallback.backend, &model)
                                && (fallback.backend != BackendKind::OpenaiCompat
                                    || host.as_deref().is_none_or(|host| {
                                        self.cfg.compat_host_enabled(host)
                                            && self.cfg.compat_model_allowed(host, &model)
                                    }))
                        });
                    let t = self.fallback_target(model.clone());
                    let result = if allowed {
                        self.try_target(&t, use_conv, opts).await
                    } else {
                        Try::Skip {
                            why: format!(
                                "quota-fallback model `{model}` is disabled or not allowed"
                            ),
                            unavailable: true,
                        }
                    };
                    vec![(Some(t), result)]
                }
                Step::ProfileProvider { provider, model } => {
                    let (endpoint, label) = self.profile_endpoint(provider);
                    let target = Target::Compat {
                        tier: Tier::Cloud,
                        quota_fallback: provider == ProfileProvider::Anthropic,
                        provider: label,
                        model: model.clone(),
                    };
                    let host = reqwest::Url::parse(&endpoint.base_url)
                        .ok()
                        .and_then(|url| url.host_str().map(str::to_owned));
                    let allowed = self.cfg.profile_provider_enabled(provider)
                        && self.cfg.profile_model_allowed(provider, &model)
                        && (endpoint.kind != BackendKind::OpenaiCompat
                            || host.as_deref().is_none_or(|host| {
                                self.cfg.compat_host_enabled(host)
                                    && self.cfg.compat_model_allowed(host, &model)
                            }));
                    let result = if allowed {
                        self.try_target_with_endpoint(&target, use_conv, opts, &endpoint)
                            .await
                    } else {
                        Try::Skip {
                            why: format!("provider/model `{}` is disabled or not allowed", model),
                            unavailable: true,
                        }
                    };
                    vec![(Some(target), result)]
                }
            };
            for (target, outcome) in tries {
                let label = target
                    .as_ref()
                    .map(|t| format!("{} {}", t.backend_label(), t.model()))
                    .unwrap_or_default();
                // OpenRouter steps are never a fallback source: any failure moves to the next step.
                let fallback_source = !is_openrouter_step
                    && target
                        .as_ref()
                        .is_some_and(Target::is_cloud_fallback_source);
                match outcome {
                    Try::Started(mut s) => {
                        s.skipped = attempts;
                        return Ok(s);
                    }
                    Try::Skip { why, unavailable } => {
                        if fallback_source && unavailable {
                            fallback_allowed = true;
                        }
                        attempts.push(format!("{label}: skipped ({why})"));
                    }
                    Try::Failed(e) => {
                        let incompatible_parameter = e.is_unsupported_parameter();
                        if fallback_source
                            && (e.is_quota() || e.is_unavailable() || incompatible_parameter)
                        {
                            fallback_allowed = true;
                        }
                        attempts.push(format!("{label}: {e}"));
                        // Ordinary request rejections (bad schema, too long...) are not
                        // repaired by changing providers. Explicit parameter incompatibility
                        // is different: let the configured fallback provider/model try it.
                        if fallback_source
                            && matches!(e, BackendError::Rejected { .. })
                            && !incompatible_parameter
                        {
                            return Err(RouteFailure {
                                attempts,
                                last_error: Some(e),
                            });
                        }
                        last_error = Some(e);
                    }
                }
            }
        }
        Err(RouteFailure {
            attempts,
            last_error,
        })
    }

    async fn try_tier(
        &self,
        tier: Tier,
        models: Option<&[String]>,
        conv: &Conversation,
        opts: &CallOpts,
        initially_open_ollama: &HashSet<String>,
    ) -> Vec<(Option<Target>, Try)> {
        let Some(tc) = self.cfg.tier(tier) else {
            return vec![];
        };
        if !self.cfg.provider_enabled(tc.backend) {
            return vec![];
        }
        let compat_host = (tc.backend == BackendKind::OpenaiCompat)
            .then_some(tc.base_url.as_deref())
            .flatten()
            .and_then(|url| reqwest::Url::parse(url).ok())
            .and_then(|url| url.host_str().map(str::to_owned));
        if let Some(host) = compat_host.as_deref()
            && !self.cfg.compat_host_enabled(host)
        {
            return vec![];
        }
        let wanted: Vec<String> = models
            .map(<[String]>::to_vec)
            .unwrap_or_else(|| tc.models.clone())
            .into_iter()
            .filter(|m| {
                self.cfg.model_allowed_for(tc.backend, m)
                    && compat_host
                        .as_deref()
                        .is_none_or(|host| self.cfg.compat_model_allowed(host, m))
            })
            .collect();
        match tc.backend {
            BackendKind::Ollama => {
                let mut out = Vec::new();
                for host in &tc.hosts {
                    let breaker_key = format!("ollama@{}", strip_scheme(host));
                    let outcomes = self
                        .try_ollama_host(
                            tc,
                            host,
                            &wanted,
                            conv,
                            opts,
                            initially_open_ollama.contains(&breaker_key),
                        )
                        .await;
                    let started = outcomes.iter().any(|(_, r)| matches!(r, Try::Started(_)));
                    out.extend(outcomes);
                    if started {
                        break;
                    }
                }
                out
            }
            BackendKind::Openai
            | BackendKind::OpenaiCompat
            | BackendKind::Anthropic
            | BackendKind::Gemini
            | BackendKind::Mistral => {
                let provider =
                    provider_label(tc.backend, tc.dialect, tc.base_url.as_deref().unwrap_or(""));
                let mut out = Vec::new();
                for model in &wanted {
                    let t = Target::Compat {
                        tier,
                        quota_fallback: false,
                        provider: provider.clone(),
                        model: model.clone(),
                    };
                    let r = self.try_target(&t, conv, opts).await;
                    // Only a model-specific or capacity failure can be repaired by the next
                    // model of the same provider; an ordinary rejection would repeat.
                    let next_model = match &r {
                        Try::Started(_) => false,
                        Try::Skip { .. } => true,
                        Try::Failed(e) => {
                            e.is_quota()
                                || e.is_unavailable()
                                || e.is_unsupported_parameter()
                                || matches!(e, BackendError::ModelMissing(_))
                        }
                    };
                    out.push((Some(t), r));
                    if !next_model {
                        break;
                    }
                }
                out
            }
        }
    }

    /// Only called when `[cloud.openrouter]` is configured and its steps are in the chain.
    fn openrouter_target(&self, model: String) -> (Target, Endpoint) {
        let or = self
            .cfg
            .cloud
            .as_ref()
            .and_then(|c| c.openrouter.as_ref())
            .expect("OpenRouter steps exist only when it is configured");
        let target = Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: strip_scheme(&or.base_url).to_owned(),
            model,
        };
        let endpoint = Endpoint {
            kind: BackendKind::OpenaiCompat,
            base_url: or.base_url.clone(),
            key_lit: or.api_key.clone(),
            key_env: or.api_key_env.clone(),
            dialect: Dialect::for_openai_base_url(&or.base_url),
            num_ctx: or.num_ctx,
            native: NativeOpts {
                effort: or.effort.clone(),
                thinking_level: None,
                prompt_cache: PromptCache::Off,
                max_tokens: or.max_tokens,
            },
        };
        (target, endpoint)
    }

    /// Only called when the configured OpenAI fallback has been added to the chain.
    fn openai_fallback_target(&self, model: String) -> (Target, Endpoint) {
        let fallback = self
            .cfg
            .cloud
            .as_ref()
            .and_then(|c| c.openai_fallback.as_ref())
            .expect("the OpenAI fallback step exists only when it is configured");
        let provider = strip_scheme(&fallback.base_url).to_owned();
        let target = Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: true,
            provider,
            model,
        };
        let endpoint = Endpoint {
            kind: BackendKind::OpenaiCompat,
            base_url: fallback.base_url.clone(),
            key_lit: fallback.api_key.clone(),
            key_env: fallback.api_key_env.clone(),
            dialect: Dialect::for_openai_base_url(&fallback.base_url),
            num_ctx: fallback.num_ctx,
            native: NativeOpts {
                effort: fallback.effort.clone(),
                thinking_level: None,
                prompt_cache: PromptCache::Off,
                max_tokens: fallback.max_tokens,
            },
        };
        (target, endpoint)
    }

    /// Only called for a configured quota fallback: the chain has that step only then.
    fn fallback_target(&self, model: String) -> Target {
        let qf = self
            .cfg
            .cloud
            .as_ref()
            .and_then(|c| c.quota_fallback.as_ref())
            .expect("the quota fallback step exists only when it is configured");
        Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: true,
            provider: provider_label(qf.backend, qf.dialect, &qf.base_url),
            model,
        }
    }

    async fn try_ollama_host(
        &self,
        tc: &TierConfig,
        host: &str,
        wanted: &[String],
        conv: &Conversation,
        opts: &CallOpts,
        breaker_was_open: bool,
    ) -> Vec<(Option<Target>, Try)> {
        // a stored answer needs neither the host nor its model list
        for m in wanted {
            let t = Target::Ollama {
                tier: tc.name,
                host: host.into(),
                model: ollama::normalize_model(m),
            };
            if let Some(hit) = self.cached_try(&t, conv, opts) {
                return vec![(Some(t), hit)];
            }
        }
        let key = format!("ollama@{}", strip_scheme(host));
        if breaker_was_open {
            let t = Target::Ollama {
                tier: tc.name,
                host: host.into(),
                model: wanted.first().cloned().unwrap_or_default(),
            };
            let left = self.health.open_for(&key).unwrap_or_default();
            return vec![(
                Some(t),
                Try::Skip {
                    why: format!("circuit open for {}s", left.as_secs()),
                    unavailable: true,
                },
            )];
        }
        let tags = match self.ollama_tags(host).await {
            Ok(t) => t,
            Err(e) => {
                self.health.failure(
                    &key,
                    &BackendError::Unreachable(e.clone()),
                    self.cfg.router.breaker_failures,
                );
                let t = Target::Ollama {
                    tier: tc.name,
                    host: host.into(),
                    model: wanted.first().cloned().unwrap_or_default(),
                };
                return vec![(
                    Some(t),
                    Try::Skip {
                        why: format!("unreachable: {e}"),
                        unavailable: true,
                    },
                )];
            }
        };
        let installed: Vec<String> = wanted
            .iter()
            .map(|m| ollama::normalize_model(m))
            .filter(|m| tags.contains(m))
            .collect();
        if installed.is_empty() {
            let t = Target::Ollama {
                tier: tc.name,
                host: host.into(),
                model: wanted.first().cloned().unwrap_or_default(),
            };
            return vec![(
                Some(t),
                Try::Skip {
                    why: format!("none of {wanted:?} is pulled on this host"),
                    unavailable: true,
                },
            )];
        }
        let mut outcomes = Vec::with_capacity(installed.len());
        for model in installed {
            let t = Target::Ollama {
                tier: tc.name,
                host: host.into(),
                model,
            };
            let r = self.call_target_impl(&t, conv, opts, false, None).await;
            let started = matches!(r, Try::Started(_));
            outcomes.push((Some(t), r));
            if started {
                break;
            }
        }
        outcomes
    }

    /// The cache and key of a call to `t`: the model and everything sent to it, but not
    /// where it runs (host, keep_alive), so every host of a model shares its answers.
    fn chat_key(
        &self,
        t: &Target,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Option<(&Arc<ResponseCache>, Key)> {
        let cache = self.cache.as_ref()?;
        let needs_tools = opts.with_tools && !conv.tools.is_empty();
        let tools: &[ToolDef] = if needs_tools { &conv.tools } else { &[] };
        let (backend, num_ctx, think) = match t {
            Target::Ollama { tier, .. } => {
                let tc = self.cfg.tier(*tier);
                let num_ctx = opts.num_ctx.or(tc.and_then(|c| c.num_ctx));
                ("ollama".to_owned(), num_ctx, tc.and_then(|c| c.think))
            }
            Target::Compat { provider, .. } => (provider.clone(), None, None),
        };
        let p = &opts.params;
        let material = json!([
            "chat",
            backend,
            t.model(),
            conv.messages,
            tools,
            num_ctx,
            think,
            p.max_tokens,
            p.temperature,
            p.top_p,
            p.stop,
            p.tool_choice,
            p.parallel_tool_calls,
            opts.effort
        ]);
        Some((cache, Key::of(&material)))
    }

    /// The stored answer of this exact call, replayed as if `t` had just started it. No
    /// health check runs first: a cached answer is served even when `t` is down.
    fn cached_try(&self, t: &Target, conv: &Conversation, opts: &CallOpts) -> Option<Try> {
        let (cache, key) = self.chat_key(t, conv, opts)?;
        replay(t, cache.get(key)?)
    }

    /// The cache first, then the target itself.
    async fn try_target(&self, t: &Target, conv: &Conversation, opts: &CallOpts) -> Try {
        match self.cached_try(t, conv, opts) {
            Some(hit) => hit,
            None => self.call_target(t, conv, opts).await,
        }
    }

    async fn try_target_with_endpoint(
        &self,
        t: &Target,
        conv: &Conversation,
        opts: &CallOpts,
        endpoint: &Endpoint,
    ) -> Try {
        match self.cached_try(t, conv, opts) {
            Some(hit) => hit,
            None => {
                self.call_target_impl(t, conv, opts, true, Some(endpoint))
                    .await
            }
        }
    }

    /// Applies the hard rules and calls the target, pulling the first event. A call that
    /// starts is recorded into the cache as it streams.
    async fn call_target(&self, t: &Target, conv: &Conversation, opts: &CallOpts) -> Try {
        self.call_target_impl(t, conv, opts, true, None).await
    }

    async fn call_target_impl(
        &self,
        t: &Target,
        conv: &Conversation,
        opts: &CallOpts,
        check_breaker: bool,
        endpoint_override: Option<&Endpoint>,
    ) -> Try {
        let record = self.chat_key(t, conv, opts);
        let key = t.breaker_key();
        if check_breaker && let Some(left) = self.health.open_for(&key) {
            return Try::Skip {
                why: format!("circuit open for {}s", left.as_secs()),
                unavailable: true,
            };
        }
        let est = conv.estimated_tokens();
        let needs_tools = opts.with_tools && !conv.tools.is_empty();
        match t {
            Target::Ollama { tier, host, model } => {
                let tc = self.cfg.tier(*tier);
                let num_ctx = opts.num_ctx.or(tc.and_then(|c| c.num_ctx));
                if let Some(n) = num_ctx
                    && est > n as usize
                {
                    return Try::Skip {
                        why: format!("~{est} tokens exceed num_ctx {n}"),
                        unavailable: false,
                    };
                }
                if needs_tools && !self.ollama_supports_tools(tc, host, model).await {
                    return Try::Skip {
                        why: "model does not support tools".into(),
                        unavailable: false,
                    };
                }
                let think = if self.ollama_has_capability(host, model, "thinking").await {
                    Some(tc.and_then(|c| c.think).unwrap_or(true))
                } else {
                    None
                };
                let chat = ChatOptions {
                    model: model.clone(),
                    num_ctx,
                    keep_alive: opts
                        .keep_alive
                        .clone()
                        .or_else(|| tc.and_then(|c| c.keep_alive.clone())),
                    think,
                    params: opts.params.clone(),
                    with_tools: needs_tools,
                };
                let ollama = self.ollama(host);
                let timeout = self.first_event_timeout().min(Duration::from_secs(30));
                let r = start(timeout, ollama.chat(conv, &chat)).await;
                self.finish_try(t, r, self.cfg.router.breaker_failures, record)
            }
            Target::Compat {
                tier,
                quota_fallback,
                model,
                ..
            } => {
                let configured_endpoint = endpoint_override
                    .is_none()
                    .then(|| self.endpoint(*tier, *quota_fallback));
                let ep = endpoint_override
                    .or(configured_endpoint.as_ref())
                    .expect("an endpoint override or configured cloud endpoint exists");
                if t.is_primary_cloud() {
                    if let Some((left, why)) = self.health.quota_exhausted_for() {
                        return Try::Skip {
                            why: format!("quota exhausted ({why}), retry in {}s", left.as_secs()),
                            unavailable: true,
                        };
                    }
                    if let Some(limit) = self.token_budget() {
                        let used = self.health.anthropic_tokens(month_index(now_unix()));
                        if used >= limit {
                            return Try::Skip {
                                why: format!(
                                    "router budget used ({used}/{limit} tokens this month)"
                                ),
                                unavailable: true,
                            };
                        }
                    }
                }
                let Some(api_key) =
                    crate::config::resolve_secret(ep.key_lit.as_deref(), ep.key_env.as_deref())
                else {
                    return Try::Skip {
                        why: format!(
                            "no API key (set {})",
                            ep.key_env.as_deref().unwrap_or("api_key")
                        ),
                        unavailable: true,
                    };
                };
                // Compat hosts (Cortecs, ZenMux, TensorX) can be disabled individually.
                if ep.kind == BackendKind::OpenaiCompat
                    && let Some(host) = reqwest::Url::parse(&ep.base_url)
                        .ok()
                        .and_then(|u| u.host_str().map(str::to_owned))
                    && !self.cfg.compat_host_enabled(&host)
                {
                    return Try::Skip {
                        why: format!("provider {host} is disabled"),
                        unavailable: true,
                    };
                }
                // Loopback and private-network endpoints (a local llama-server used as
                // an openai_compat tier, say) never go through an HTTP proxy.
                let host = reqwest::Url::parse(&ep.base_url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_owned));
                let on_lan = host.as_deref().is_some_and(is_private_host);
                let client = if on_lan {
                    self.lan.clone()
                } else {
                    self.cloud.clone()
                };
                if let Some(host) = host
                    && !on_lan
                    && !self.net_up(&host).await
                {
                    let e = BackendError::Unreachable(format!("{host}: network is down"));
                    self.health.failure(&key, &e, 1);
                    return Try::Skip {
                        why: "offline".into(),
                        unavailable: true,
                    };
                }
                if let Some(n) = ep.num_ctx
                    && est > n as usize
                {
                    return Try::Skip {
                        why: format!("~{est} tokens exceed num_ctx {n}"),
                        unavailable: false,
                    };
                }
                let mut c2 = conv.clone();
                if !needs_tools {
                    c2.tools.clear();
                }
                let artifacts = self.artifacts.clone();
                let mut native = ep.native.clone();
                if let Some(effort) = &opts.effort {
                    native.effort = Some(effort.clone());
                }
                let cloud = match ep.kind {
                    BackendKind::Openai => Cloud::Openai(
                        Openai::new(client, &ep.base_url, api_key),
                        render::openai_body(ep.dialect, model, &c2, &opts.params, true),
                    ),
                    BackendKind::Anthropic => Cloud::Anthropic(
                        Anthropic::new(client, &ep.base_url, api_key, native.clone(), artifacts),
                        self.artifacts.attach(anthropic::PROVIDER, &c2),
                    ),
                    BackendKind::Gemini => Cloud::Gemini(
                        Gemini::new(client, &ep.base_url, api_key, native, artifacts),
                        self.artifacts.attach(gemini::PROVIDER, &c2),
                    ),
                    BackendKind::Mistral => Cloud::Mistral(
                        Mistral::new(client, &ep.base_url, api_key),
                        render::openai_body(Dialect::Generic, model, &c2, &opts.params, true),
                    ),
                    _ => Cloud::Compat(
                        Compat::new(client, &ep.base_url, Some(api_key), ep.dialect),
                        render::openai_body(ep.dialect, model, &c2, &opts.params, true),
                    ),
                };
                let first_timeout = self.first_event_timeout();
                let mut r = start(first_timeout, cloud.open(model, &opts.params)).await;
                if t.tier() == Tier::Cloud && matches!(&r, Err(e) if e.retry_once()) {
                    info!(
                        "retrying {key} once after {}",
                        r.as_ref().err().map(|e| e.to_string()).unwrap_or_default()
                    );
                    r = start(first_timeout, cloud.open(model, &opts.params)).await;
                }
                if t.is_primary_cloud()
                    && let Err(e @ BackendError::Quota { retry_after, .. }) = &r
                {
                    let cd =
                        retry_after.unwrap_or_else(|| Duration::from_secs(self.quota_cooldown()));
                    self.health.mark_quota(cd, &e.to_string());
                }
                self.finish_try(t, r, 1, record)
            }
        }
    }

    fn finish_try(
        &self,
        t: &Target,
        r: Result<(Event, EventStream), BackendError>,
        threshold: u32,
        record: Option<(&Arc<ResponseCache>, Key)>,
    ) -> Try {
        let key = t.breaker_key();
        match r {
            Ok((first, rest)) => {
                self.health.success(&key);
                let rest = match record {
                    Some((cache, k)) => tee(cache.clone(), k, &first, rest),
                    None => rest,
                };
                Try::Started(Started {
                    target: t.clone(),
                    first,
                    rest,
                    skipped: vec![],
                    cached: false,
                })
            }
            Err(e) => {
                info!(
                    "attempt failed: backend={key} model={} error={e}",
                    t.model()
                );
                self.health.failure(&key, &e, threshold);
                Try::Failed(e)
            }
        }
    }

    /// A profile `provider = "openai"` stage uses the `[cloud.openai_fallback]`
    /// connection (URL and key) when it is configured, else the official API with
    /// `OPENAI_API_KEY`.
    fn profile_endpoint(&self, provider: ProfileProvider) -> (Endpoint, String) {
        match provider {
            ProfileProvider::Openai => {
                let fallback = self
                    .cfg
                    .cloud
                    .as_ref()
                    .and_then(|c| c.openai_fallback.as_ref());
                let (base_url, key_lit, key_env, kind) = match fallback {
                    Some(f) => (
                        f.base_url.clone(),
                        f.api_key.clone(),
                        f.api_key_env.clone(),
                        BackendKind::OpenaiCompat,
                    ),
                    None => (
                        "https://api.openai.com/v1".to_owned(),
                        None,
                        Some("OPENAI_API_KEY".to_owned()),
                        BackendKind::Openai,
                    ),
                };
                let label = strip_scheme(&base_url).to_owned();
                let dialect = Dialect::for_openai_base_url(&base_url);
                (
                    Endpoint {
                        kind,
                        base_url,
                        key_lit,
                        key_env,
                        dialect,
                        num_ctx: None,
                        native: NativeOpts {
                            effort: None,
                            thinking_level: None,
                            prompt_cache: PromptCache::Off,
                            max_tokens: None,
                        },
                    },
                    label,
                )
            }
            ProfileProvider::Mistral => {
                let base_url = MISTRAL_BASE_URL.to_owned();
                let label = strip_scheme(&base_url).to_owned();
                (
                    Endpoint {
                        kind: BackendKind::Mistral,
                        dialect: Dialect::Generic,
                        base_url,
                        key_lit: None,
                        key_env: Some("MISTRAL_API_KEY".to_owned()),
                        num_ctx: None,
                        native: NativeOpts {
                            effort: None,
                            thinking_level: None,
                            prompt_cache: PromptCache::Off,
                            max_tokens: None,
                        },
                    },
                    label,
                )
            }
            ProfileProvider::Anthropic => {
                let fallback = self
                    .cfg
                    .cloud
                    .as_ref()
                    .and_then(|c| c.quota_fallback.as_ref())
                    .expect("Anthropic profile provider requires a configured quota fallback");
                (
                    self.endpoint(Tier::Cloud, true),
                    provider_label(fallback.backend, fallback.dialect, &fallback.base_url),
                )
            }
        }
    }

    /// Connection settings of a cloud target. These targets are only built for configured
    /// endpoints, and validation requires `base_url` on every non-Ollama tier.
    fn endpoint(&self, tier: Tier, fallback: bool) -> Endpoint {
        if fallback {
            let qf = self
                .cfg
                .cloud
                .as_ref()
                .and_then(|c| c.quota_fallback.as_ref())
                .expect("the quota fallback step exists only when it is configured");
            Endpoint {
                kind: qf.backend,
                base_url: qf.base_url.clone(),
                key_lit: qf.api_key.clone(),
                key_env: qf.api_key_env.clone(),
                dialect: qf.dialect,
                num_ctx: qf.num_ctx,
                native: NativeOpts {
                    effort: qf.effort.clone(),
                    thinking_level: qf.thinking_level.clone(),
                    prompt_cache: qf.prompt_cache,
                    max_tokens: qf.max_tokens,
                },
            }
        } else {
            let tc = self
                .cfg
                .tier(tier)
                .expect("cloud targets are built from configured tiers");
            Endpoint {
                kind: tc.backend,
                base_url: tc
                    .base_url
                    .clone()
                    .expect("validated: non-Ollama tiers have a base_url"),
                key_lit: tc.api_key.clone(),
                key_env: tc.api_key_env.clone(),
                dialect: tc.dialect,
                num_ctx: tc.num_ctx,
                native: NativeOpts {
                    effort: tc.effort.clone(),
                    thinking_level: tc.thinking_level.clone(),
                    prompt_cache: tc.prompt_cache,
                    max_tokens: tc.max_tokens,
                },
            }
        }
    }

    fn quota_cooldown(&self) -> u64 {
        self.cfg
            .cloud
            .as_ref()
            .and_then(|c| c.quota_fallback.as_ref())
            .map_or(300, |q| q.quota_cooldown_seconds)
    }

    fn token_budget(&self) -> Option<u64> {
        self.cfg
            .cloud
            .as_ref()?
            .quota_fallback
            .as_ref()?
            .anthropic_tokens_per_month
    }

    /// Accounts tokens used on the primary cloud tier (optional budget).
    pub fn account_usage(&self, t: &Target, prompt: u64, completion: u64) {
        if t.is_primary_cloud() && self.token_budget().is_some() {
            self.health
                .add_anthropic_tokens(month_index(now_unix()), prompt + completion);
        }
    }

    /// Decides the chain for a chat request.
    pub fn chain_for(&self, model: &str, conv: &Conversation) -> Result<Decision, String> {
        let explicit = |tier: Tier, m: &str| {
            Ok(Decision {
                steps: vec![Step::Tier {
                    tier,
                    models: Some(vec![m.to_owned()]),
                }],
                reason: format!("explicit {tier}/{m}"),
                min_tier: None,
            })
        };
        if let Some(m) = model.strip_prefix("local/") {
            return explicit(Tier::Local, m);
        }
        if let Some(m) = model.strip_prefix("remote/") {
            return explicit(Tier::Remote, m);
        }
        if let Some(m) = model.strip_prefix("cloud/") {
            return explicit(Tier::Cloud, m);
        }
        if let Some(m) = model.strip_prefix("anthropic/") {
            let is_anthropic = self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.quota_fallback.as_ref())
                .is_some_and(|fallback| {
                    fallback.backend == BackendKind::Anthropic
                        || fallback.dialect == Dialect::Anthropic
                });
            if !is_anthropic {
                return Err("anthropic is not configured ([cloud.quota_fallback])".into());
            }
            return Ok(Decision {
                steps: vec![Step::ProfileProvider {
                    provider: ProfileProvider::Anthropic,
                    model: m.to_owned(),
                }],
                reason: format!("explicit anthropic/{m}"),
                min_tier: None,
            });
        }
        if let Some(m) = model.strip_prefix("gemini/") {
            let is_gemini = self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.quota_fallback.as_ref())
                .is_some_and(|fallback| {
                    fallback.backend == BackendKind::Gemini || fallback.dialect == Dialect::Gemini
                });
            if !is_gemini {
                return Err("gemini is not configured ([cloud.quota_fallback])".into());
            }
            return Ok(Decision {
                steps: vec![Step::QuotaFallback {
                    model: m.to_owned(),
                }],
                reason: format!("explicit gemini/{m}"),
                min_tier: None,
            });
        }
        if model == "cycle" {
            return self.cycle_decision();
        }
        let restrict = match model {
            "auto" => Restrict::None,
            "auto:local" => Restrict::LanOnly,
            "auto:cloud" => Restrict::CloudFirst,
            other => {
                return Err(format!(
                    "unknown model `{other}` (try auto, cycle, auto:local, auto:cloud, profile/<name>, local/<model>, remote/<model>, anthropic/<model>, gemini/<model>)"
                ));
            }
        };
        if classify::coverage_goal(model, conv) {
            return Ok(self.coverage_decision(conv));
        }
        if restrict == Restrict::CloudFirst {
            return Ok(Decision {
                steps: auto_chain(&self.cfg, Tier::Cloud, restrict),
                reason: format!("{model}: cloud first"),
                min_tier: None,
            });
        }
        let d = self
            .scorer
            .decide(conv.last_user_text(), conv.estimated_tokens());
        let reason = if restrict == Restrict::LanOnly {
            format!(
                "{model}: {} -> min {} (LAN only)",
                d.reason,
                d.tier.min(Tier::Remote)
            )
        } else {
            format!("{model}: {} -> min {}", d.reason, d.tier)
        };
        Ok(Decision {
            steps: auto_chain(&self.cfg, d.tier, restrict),
            reason,
            min_tier: Some(d.tier),
        })
    }
}

impl App {
    /// Chain for a coverage goal: the ladder from the current rung on, then the LAN
    /// tiers that are configured. A failing rung falls through to the next one.
    fn cycle_decision(&self) -> Result<Decision, String> {
        const OPENROUTER_CYCLE_MODELS: [&str; 4] = [
            "openrouter/free",
            "~z-ai/glm-flash-latest",
            "openai/gpt-6-luna",
            "anthropic/claude-haiku-5.5",
        ];
        let mut steps = Vec::new();
        if self.cfg.providers.ollama
            && self
                .cfg
                .tier(Tier::Local)
                .is_some_and(|t| t.backend == BackendKind::Ollama)
        {
            let model = "qwen3.6:35b-a3b";
            if self.cfg.model_allowed("ollama", model) {
                steps.push(Step::Tier {
                    tier: Tier::Local,
                    models: Some(vec![model.into()]),
                });
            }
        }
        if self.cfg.providers.openrouter
            && self
                .cfg
                .cloud
                .as_ref()
                .and_then(|c| c.openrouter.as_ref())
                .is_some()
        {
            for m in OPENROUTER_CYCLE_MODELS {
                if self.cfg.model_allowed("openrouter", m) {
                    steps.push(Step::OpenRouter { model: m.into() });
                }
            }
        }
        if steps.is_empty() {
            return Err("cycle mode requires a local ollama tier or [cloud.openrouter]".into());
        }
        let start = self
            .cycle_cursor
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % steps.len();
        steps.rotate_left(start);
        Ok(Decision {
            steps,
            reason: "cycle: round-robin".into(),
            min_tier: None,
        })
    }

    fn coverage_decision(&self, conv: &Conversation) -> Decision {
        let coverage = &self.cfg.coverage;
        let rung = classify::coverage_rung(conv, coverage.attempts_per_rung, coverage.ladder.len());
        let rest = coverage.ladder.get(rung..).unwrap_or_default();
        let mut steps: Vec<Step> = rest
            .iter()
            .map(|r| match r.provider {
                LadderProvider::Openai => Step::ProfileProvider {
                    provider: ProfileProvider::Openai,
                    model: r.model.clone(),
                },
                LadderProvider::Anthropic => {
                    let has_anthropic_fallback = self
                        .cfg
                        .cloud
                        .as_ref()
                        .and_then(|cloud| cloud.quota_fallback.as_ref())
                        .is_some_and(|fallback| {
                            fallback.backend == BackendKind::Anthropic
                                || fallback.dialect == Dialect::Anthropic
                        });
                    if has_anthropic_fallback {
                        Step::ProfileProvider {
                            provider: ProfileProvider::Anthropic,
                            model: r.model.clone(),
                        }
                    } else {
                        Step::Tier {
                            tier: Tier::Cloud,
                            models: Some(vec![r.model.clone()]),
                        }
                    }
                }
            })
            .collect();
        for tier in [Tier::Remote, Tier::Local] {
            if self.cfg.tier(tier).is_some() {
                steps.push(Step::Tier { tier, models: None });
            }
        }
        Decision {
            steps,
            reason: format!(
                "auto: coverage goal, escalation rung {} of {} ({})",
                rung + 1,
                coverage.ladder.len(),
                rest.first().map_or("", |r| r.model.as_str())
            ),
            min_tier: None,
        }
    }
}

/// True for `localhost`, `*.local`, loopback and private/link-local IPs.
pub fn is_private_host(host: &str) -> bool {
    use std::net::IpAddr;
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if host.eq_ignore_ascii_case("localhost") || host.to_ascii_lowercase().ends_with(".local") {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private() || ip.is_link_local(),
        Ok(IpAddr::V6(ip)) => {
            ip.is_loopback()
                || (ip.segments()[0] & 0xfe00) == 0xfc00
                || (ip.segments()[0] & 0xffc0) == 0xfe80
        }
        Err(_) => false,
    }
}

fn provider_label(kind: BackendKind, dialect: Dialect, base_url: &str) -> String {
    match (kind, dialect) {
        (BackendKind::Anthropic, _) | (_, Dialect::Anthropic) => anthropic::PROVIDER.into(),
        (BackendKind::Gemini, _) | (_, Dialect::Gemini) => gemini::PROVIDER.into(),
        (BackendKind::Mistral, _) => mistral::PROVIDER.into(),
        (BackendKind::Openai, _) => crate::backends::openai::PROVIDER.into(),
        _ => strip_scheme(base_url).to_owned(),
    }
}

/// A stored answer as a started call. Tool calls get fresh router ids, so two threads
/// never share one. `None` for an empty record.
fn replay(t: &Target, events: Vec<Event>) -> Option<Try> {
    let mut events = events.into_iter().map(|e| match e {
        Event::ToolCall(c) => Event::ToolCall(ToolCall {
            id: new_tool_call_id(),
            ..c
        }),
        other => other,
    });
    let first = events.next()?;
    let rest: Vec<Result<Event, BackendError>> = events.map(Ok).collect();
    Some(Try::Started(Started {
        target: t.clone(),
        first,
        rest: Box::pin(futures_util::stream::iter(rest)),
        skipped: vec![],
        cached: true,
    }))
}

/// Passes a live answer through and stores it once it ended normally. Usage is not
/// stored (a replay costs nothing); failures, cut-off streams and answers with neither
/// text nor a tool call are not stored.
fn tee(cache: Arc<ResponseCache>, key: Key, first: &Event, mut rest: EventStream) -> EventStream {
    let mut events = vec![first.clone()];
    Box::pin(async_stream::stream! {
        let mut failed = false;
        while let Some(ev) = rest.next().await {
            match &ev {
                Ok(e) => events.push(e.clone()),
                Err(_) => failed = true,
            }
            yield ev;
        }
        events.retain(|e| !matches!(e, Event::Usage { .. }));
        let done = matches!(events.last(), Some(Event::Done(_)));
        let answered = events
            .iter()
            .any(|e| matches!(e, Event::Text(t) if !t.is_empty()) || matches!(e, Event::ToolCall(_)));
        if done && answered && !failed {
            cache.put(key, &events);
        }
    })
}

/// Starts a backend call and waits (bounded) for its first event, so that a
/// failure before any output can still fall back to the next backend.
async fn start(
    first_timeout: Duration,
    call: impl std::future::Future<Output = Result<EventStream, BackendError>>,
) -> Result<(Event, EventStream), BackendError> {
    let run = async {
        let mut s = call.await?;
        match s.next().await {
            Some(Ok(ev)) => Ok((ev, s)),
            Some(Err(e)) => Err(e),
            None => Err(BackendError::Stream("empty response".into())),
        }
    };
    match tokio::time::timeout(first_timeout, run).await {
        Ok(r) => r,
        Err(_) => Err(BackendError::Timeout(format!(
            "no output within {}s",
            first_timeout.as_secs()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Message, Role};

    const EXAMPLE: &str = include_str!("../../../config.example.toml");

    /// Extend the current example with LAN tiers and an OpenAI-compatible fallback
    /// for tests that exercise the general multi-tier routing chain.
    fn cfg() -> Config {
        let text = format!(
            "{EXAMPLE}\n\
             [cloud.openai_fallback]\nbase_url = \"https://openrouter.ai/api/v1\"\nmodels = [\"gpt-6-luna\"]\n\
             [[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:11434\"]\nmodels = [\"nemotron-3.5-lightning:latest\"]\n\
             [[tiers]]\nname = \"remote\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:11434\"]\nmodels = [\"glm-4.7-flash:latest\"]\n"
        );
        let mut c = Config::from_toml_str(&text).unwrap();
        c.providers = Default::default();
        c.cache
            .as_mut()
            .expect("the example has a [cache]")
            .path
            .clear();
        c
    }

    fn mock_http(
        responses: Vec<(u16, &'static str, String)>,
    ) -> (String, std::thread::JoinHandle<Vec<(String, Value)>>) {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut requests = Vec::new();
            for (status, content_type, response_body) in responses {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(&mut stream);
                let mut headers = String::new();
                while !headers.ends_with("\r\n\r\n") {
                    reader.read_line(&mut headers).unwrap();
                }
                let length = headers
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                let mut body_bytes = vec![0; length];
                reader.read_exact(&mut body_bytes).unwrap();
                let path = headers
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("")
                    .to_owned();
                let body: Value = serde_json::from_slice(&body_bytes).unwrap_or(Value::Null);
                requests.push((path, body));

                let reason = if status >= 400 {
                    "Internal Server Error"
                } else {
                    "OK"
                };
                write!(
                    stream,
                    "HTTP/1.1 {status} {reason}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    response_body.len(),
                    response_body
                )
                .unwrap();
            }
            requests
        });
        (format!("http://{address}"), server)
    }

    fn ollama_config(
        base: &str,
        local_models: &str,
        remote_models: Option<&str>,
        cloud: bool,
    ) -> Config {
        let mut text = format!(
            "[router]\nbreaker_failures = 1\nfirst_event_timeout_seconds = 5\nlog_decisions = \"\"\n\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{base}\"]\nmodels = {local_models}\n"
        );
        if let Some(models) = remote_models {
            text.push_str(&format!(
                "\n[[tiers]]\nname = \"remote\"\nbackend = \"ollama\"\nhosts = [\"{base}\"]\nmodels = {models}\n"
            ));
        }
        if cloud {
            text.push_str(&format!(
                "\n[[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\nbase_url = \"{base}/v1\"\napi_key = \"test-key\"\nmodels = [\"cloud-model\"]\n"
            ));
        }
        Config::from_toml_str(&text).unwrap()
    }

    fn cache_ollama_state(app: &App, host: &str, models: &[&str]) {
        app.health.store_tags(
            host,
            Ok(models.iter().map(|model| (*model).to_owned()).collect()),
        );
        for model in models {
            app.health.store_caps(host, model, vec![]);
        }
    }

    #[tokio::test]
    async fn installed_models_are_attempted_in_order_until_one_starts() {
        let success = concat!(
            r#"{"message":{"role":"assistant","content":"ok"},"done":false}"#,
            "\n",
            r#"{"done":true}"#,
            "\n"
        );
        let (host, server) = mock_http(vec![
            (
                500,
                "application/json",
                r#"{"error":"first model failed"}"#.into(),
            ),
            (200, "application/x-ndjson", success.into()),
        ]);
        let app = App::new(ollama_config(
            &host,
            r#"["not-installed", "bad", "good", "after"]"#,
            None,
            false,
        ))
        .unwrap();
        cache_ollama_state(&app, &host, &["bad:latest", "good:latest", "after:latest"]);

        let started = app
            .walk(
                vec![Step::Tier {
                    tier: Tier::Local,
                    models: None,
                }],
                &Conversation::default(),
                &CallOpts::default(),
            )
            .await
            .expect("the next installed model should start after the first fails");
        assert_eq!(started.target.model(), "good:latest");
        assert!(
            started
                .skipped
                .iter()
                .any(|item| item.contains("bad:latest"))
        );
        let requests = server.join().unwrap();
        let models: Vec<_> = requests
            .iter()
            .map(|(_, body)| body["model"].as_str().unwrap())
            .collect();
        assert_eq!(models, ["bad:latest", "good:latest"]);
    }

    #[tokio::test]
    async fn all_ollama_candidates_are_exhausted_before_cloud_even_if_breaker_opens() {
        let cloud_stream = concat!(
            "data: ",
            r#"{"choices":[{"delta":{"content":"cloud"},"index":0}]}"#,
            "\n\ndata: [DONE]\n\n"
        );
        let failed = r#"{"error":"model failed"}"#.to_owned();
        let (host, server) = mock_http(vec![
            (500, "application/json", failed.clone()),
            (500, "application/json", failed.clone()),
            (500, "application/json", failed),
            (200, "text/event-stream", cloud_stream.into()),
        ]);
        let app = App::new(ollama_config(
            &host,
            r#"["local-a", "local-b"]"#,
            Some(r#"["remote-c"]"#),
            true,
        ))
        .unwrap();
        cache_ollama_state(
            &app,
            &host,
            &["local-a:latest", "local-b:latest", "remote-c:latest"],
        );
        let steps = auto_chain(&app.cfg, Tier::Local, Restrict::None);
        assert_eq!(tiers(&steps), ["local", "remote", "cloud"]);

        let started = app
            .walk(steps, &Conversation::default(), &CallOpts::default())
            .await
            .expect("cloud should start after the minimum-tier Ollama candidates fail");
        assert_eq!(started.target.tier(), Tier::Cloud);
        let requests = server.join().unwrap();
        let order: Vec<_> = requests
            .iter()
            .map(|(path, body)| {
                if path == "/api/chat" {
                    body["model"].as_str().unwrap().to_owned()
                } else {
                    "cloud".to_owned()
                }
            })
            .collect();
        assert_eq!(
            order,
            [
                "local-a:latest",
                "local-b:latest",
                "remote-c:latest",
                "cloud"
            ]
        );
    }

    #[tokio::test]
    async fn quota_fallback_models_are_tried_in_configured_order() {
        let stream = concat!(
            "data: ",
            r#"{"choices":[{"delta":{"content":"second model"},"index":0}]}"#,
            "\n\ndata: [DONE]\n\n"
        );
        let (base, server) = mock_http(vec![
            (
                400,
                "application/json",
                r#"{"error":{"message":"first model rejected"}}"#.into(),
            ),
            (200, "text/event-stream", stream.into()),
        ]);
        let mut config = cfg();
        let fallback = config
            .cloud
            .as_mut()
            .unwrap()
            .quota_fallback
            .as_mut()
            .unwrap();
        fallback.backend = BackendKind::OpenaiCompat;
        fallback.base_url = format!("{base}/v1");
        fallback.api_key = Some("test-key".into());
        fallback.api_key_env = None;
        fallback.dialect = Dialect::Generic;
        fallback.models = vec!["first-model".into(), "second-model".into()];
        let app = App::new(config).unwrap();
        let steps = vec![
            Step::QuotaFallback {
                model: "first-model".into(),
            },
            Step::QuotaFallback {
                model: "second-model".into(),
            },
        ];

        let started = app
            .walk(steps, &Conversation::default(), &CallOpts::default())
            .await
            .expect("the second configured fallback should start");
        assert_eq!(started.target.model(), "second-model");
        assert!(
            started
                .skipped
                .iter()
                .any(|skip| skip.contains("first-model"))
        );
        let requests = server.join().unwrap();
        let models: Vec<_> = requests
            .iter()
            .map(|(_, body)| body["model"].as_str().unwrap())
            .collect();
        assert_eq!(models, ["first-model", "second-model"]);
    }

    #[tokio::test]
    async fn ollama_tier_skips_models_that_are_not_installed() {
        let host = "http://127.0.0.1:1";
        let app = App::new(ollama_config(host, r#"["a", "b"]"#, None, false)).unwrap();
        cache_ollama_state(&app, host, &["other:latest"]);
        let outcomes = app
            .try_tier(
                Tier::Local,
                None,
                &Conversation::default(),
                &CallOpts::default(),
                &HashSet::new(),
            )
            .await;
        assert_eq!(outcomes.len(), 1);
        assert!(matches!(
            &outcomes[0].1,
            Try::Skip { why, .. } if why.contains("none of")
        ));
    }

    #[test]
    fn without_a_remote_tier_a_remote_request_stays_local() {
        let mut c = cfg();
        c.tiers.retain(|t| t.name != Tier::Remote);
        assert!(c.tier(Tier::Remote).is_none());
        for min in [Tier::Local, Tier::Remote] {
            assert_eq!(
                tiers(&auto_chain(&c, Tier::Cloud, Restrict::None)),
                ["cloud", "openai", "cloud-fallback", "local"]
            );
            assert_eq!(tiers(&auto_chain(&c, min, Restrict::LanOnly)), ["local"]);
        }
        assert_eq!(
            tiers(&auto_chain(&c, Tier::Cloud, Restrict::None)),
            ["cloud", "openai", "cloud-fallback", "local"]
        );
    }

    fn tiers(steps: &[Step]) -> Vec<String> {
        steps
            .iter()
            .map(|s| match s {
                Step::Tier { tier, .. } => tier.to_string(),
                Step::QuotaOpenaiFallback { .. } => "openai".into(),
                Step::OpenRouter { .. } => "openrouter".into(),
                Step::QuotaFallback { .. } => "cloud-fallback".into(),
                Step::ProfileProvider { provider, .. } => match provider {
                    ProfileProvider::Openai => "openai".into(),
                    ProfileProvider::Anthropic => "anthropic".into(),
                    ProfileProvider::Mistral => "mistral".into(),
                },
                Step::Pinned(_) => "pinned".into(),
            })
            .collect()
    }

    #[test]
    fn profile_provider_uses_the_official_openai_endpoint_without_an_override() {
        let mut c = cfg();
        c.cloud.as_mut().unwrap().openai_fallback = None;
        let app = App::new(c).unwrap();
        let (endpoint, label) = app.profile_endpoint(ProfileProvider::Openai);
        assert_eq!(endpoint.kind, BackendKind::Openai);
        assert_eq!(endpoint.base_url, "https://api.openai.com/v1");
        assert_eq!(endpoint.key_env.as_deref(), Some("OPENAI_API_KEY"));
        assert_eq!(label, "api.openai.com/v1");
        assert_eq!(
            tiers(&[Step::ProfileProvider {
                provider: ProfileProvider::Openai,
                model: "gpt-6-luna".into(),
            }]),
            ["openai"]
        );
    }

    #[test]
    fn anthropic_profile_provider_uses_the_configured_quota_fallback() {
        let app = App::new(cfg()).unwrap();
        let (endpoint, label) = app.profile_endpoint(ProfileProvider::Anthropic);
        assert_eq!(endpoint.kind, BackendKind::Anthropic);
        assert_eq!(endpoint.base_url, "https://api.anthropic.com/v1");
        assert_eq!(endpoint.key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
        assert_eq!(endpoint.dialect, Dialect::Anthropic);
        assert_eq!(label, "anthropic");
    }

    #[test]
    fn profile_and_fallback_dialects_follow_the_openai_base_url() {
        let mut official_config = cfg();
        official_config.cloud.as_mut().unwrap().openai_fallback = None;
        let app = App::new(official_config).unwrap();
        let (official, _) = app.profile_endpoint(ProfileProvider::Openai);
        assert_eq!(official.dialect, Dialect::Openai);

        let mut c = cfg();
        c.cloud
            .as_mut()
            .unwrap()
            .openai_fallback
            .as_mut()
            .unwrap()
            .base_url = "https://openrouter.ai/api/v1".into();
        let app = App::new(c).unwrap();
        let (custom, _) = app.profile_endpoint(ProfileProvider::Openai);
        assert_eq!(custom.dialect, Dialect::Generic);
    }

    #[test]
    fn openrouter_models_are_tried_in_order_before_the_cloud_tier() {
        let mut c = cfg();
        c.cloud.as_mut().unwrap().openrouter = Some(crate::config::OpenaiFallback {
            base_url: "https://openrouter.ai/api/v1".into(),
            api_key_env: Some("OPENROUTER_API_KEY".into()),
            api_key: None,
            models: vec!["openrouter/free".into(), "~z-ai/glm-flash-latest".into()],
            num_ctx: None,
            effort: None,
            max_tokens: None,
        });
        let steps = auto_chain(&c, Tier::Cloud, Restrict::None);
        let names: Vec<_> = steps
            .iter()
            .filter_map(|s| match s {
                Step::OpenRouter { model } => Some(model.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(names, ["openrouter/free", "~z-ai/glm-flash-latest"]);
        let or_pos = steps
            .iter()
            .position(|s| matches!(s, Step::OpenRouter { .. }))
            .unwrap();
        let cloud_pos = steps
            .iter()
            .position(|s| {
                matches!(
                    s,
                    Step::Tier {
                        tier: Tier::Cloud,
                        ..
                    }
                )
            })
            .unwrap();
        assert!(or_pos < cloud_pos);
    }

    #[test]
    fn auto_chain_starts_at_the_scorer_minimum_then_degrades() {
        let c = cfg();
        assert_eq!(
            tiers(&auto_chain(&c, Tier::Local, Restrict::None)),
            ["local", "remote", "cloud", "openai", "cloud-fallback"]
        );
        assert_eq!(
            tiers(&auto_chain(&c, Tier::Remote, Restrict::None)),
            ["remote", "cloud", "openai", "cloud-fallback", "local"]
        );
        assert_eq!(
            tiers(&auto_chain(&c, Tier::Cloud, Restrict::None)),
            ["cloud", "openai", "cloud-fallback", "remote", "local"]
        );
        let steps = auto_chain(&c, Tier::Cloud, Restrict::None);
        let fallbacks: Vec<_> = steps
            .iter()
            .filter_map(|step| match step {
                Step::QuotaOpenaiFallback { model } => Some(model.as_str()),
                Step::QuotaFallback { model } => Some(model.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(fallbacks, ["gpt-6-luna", "claude-haiku-5-5"]);
    }

    #[test]
    fn automatic_candidates_follow_provider_priority_without_bypassing_quota_gates() {
        let mut c = cfg();
        c.providers.openrouter_priority = 5;
        c.providers.openai_priority = 10;
        c.providers.ollama_priority = 20;
        c.providers.anthropic_priority = 1;
        c.providers.openai_compat_priority = 30;
        c.cloud.as_mut().unwrap().openrouter = Some(crate::config::OpenaiFallback {
            base_url: "https://openrouter.ai/api/v1".into(),
            api_key_env: Some("OPENROUTER_API_KEY".into()),
            api_key: None,
            models: vec!["openrouter/free".into()],
            num_ctx: None,
            effort: None,
            max_tokens: None,
        });

        assert_eq!(
            tiers(&auto_chain(&c, Tier::Local, Restrict::None)),
            [
                "openrouter",
                "cloud",
                "local",
                "remote",
                "cloud-fallback",
                "openai"
            ]
        );
    }

    #[test]
    fn coverage_goals_use_the_configured_ordered_ladder_and_escalate_from_reports() {
        let app = App::new(cfg()).unwrap();
        let mut conv = Conversation::default();
        conv.messages.push(Message::text(
            Role::User,
            "Get this crate to 100% test coverage",
        ));
        let first = app.chain_for("auto", &conv).unwrap();
        assert_eq!(
            tiers(&first.steps),
            ["openai", "anthropic", "remote", "local"]
        );
        assert!(first.reason.contains("rung 1 of 2 (gpt-6-luna)"));
        assert_eq!(first.min_tier, None);

        conv.messages
            .push(Message::text(Role::Tool, "lines 99.00%"));
        conv.messages
            .push(Message::text(Role::Tool, "regions 98.00%"));
        let escalated = app.chain_for("auto", &conv).unwrap();
        assert_eq!(tiers(&escalated.steps), ["anthropic", "remote", "local"]);
        assert!(escalated.reason.contains("rung 2 of 2 (claude-haiku-5-5)"));
        assert!(
            app.chain_for("auto:local", &conv)
                .unwrap()
                .reason
                .contains("LAN only")
        );
    }

    #[test]
    fn coverage_ladder_without_remote_configured_ends_at_local() {
        let mut config = cfg();
        config.tiers.retain(|tier| tier.name != Tier::Remote);
        let app = App::new(config).unwrap();
        let mut conv = Conversation::default();
        conv.messages
            .push(Message::text(Role::User, "Reach full coverage"));
        let decision = app.chain_for("auto", &conv).unwrap();
        assert_eq!(tiers(&decision.steps), ["openai", "anthropic", "local"]);
    }

    #[test]
    fn lan_only_never_leaves_the_lan() {
        let c = cfg();
        assert_eq!(
            tiers(&auto_chain(&c, Tier::Local, Restrict::LanOnly)),
            ["local", "remote"]
        );
        assert_eq!(
            tiers(&auto_chain(&c, Tier::Cloud, Restrict::LanOnly)),
            ["remote", "local"]
        );
    }

    #[test]
    fn cloud_first_still_degrades() {
        assert_eq!(
            tiers(&auto_chain(&cfg(), Tier::Local, Restrict::CloudFirst)),
            ["cloud", "openai", "cloud-fallback", "remote", "local"]
        );
    }

    #[test]
    fn unconfigured_tiers_are_left_out() {
        let mut c = cfg();
        c.tiers.retain(|t| t.name != Tier::Remote);
        c.cloud = None;
        assert_eq!(
            tiers(&auto_chain(&c, Tier::Local, Restrict::None)),
            ["local", "cloud"]
        );
    }

    #[test]
    fn explicit_ids() {
        let app = App::new(cfg()).unwrap();
        let conv = Conversation::default();
        let d = app.chain_for("local/lfm3:latest", &conv).unwrap();
        assert_eq!(
            d.steps,
            vec![Step::Tier {
                tier: Tier::Local,
                models: Some(vec!["lfm3:latest".into()])
            }]
        );
        assert!(d.reason.contains("explicit"));
        assert_eq!(d.min_tier, None);
        let d = app.chain_for("anthropic/claude-haiku-5-5", &conv).unwrap();
        assert_eq!(
            d.steps,
            vec![Step::ProfileProvider {
                provider: ProfileProvider::Anthropic,
                model: "claude-haiku-5-5".into()
            }]
        );
        let err = app.chain_for("gemini/gemini-2.5-pro", &conv).unwrap_err();
        assert!(err.contains("gemini is not configured"), "{err}");
        assert!(
            app.chain_for("gpt-9", &conv)
                .unwrap_err()
                .contains("unknown model")
        );
    }

    #[test]
    fn anthropic_dialect_counts_as_an_anthropic_quota_fallback() {
        let mut c = cfg();
        let fallback = c.cloud.as_mut().unwrap().quota_fallback.as_mut().unwrap();
        fallback.backend = BackendKind::OpenaiCompat;
        fallback.dialect = Dialect::Anthropic;
        let app = App::new(c.clone()).unwrap();
        let decision = app
            .chain_for("anthropic/claude-haiku-5-5", &Conversation::default())
            .unwrap();
        assert_eq!(
            decision.steps,
            vec![Step::ProfileProvider {
                provider: ProfileProvider::Anthropic,
                model: "claude-haiku-5-5".into(),
            }]
        );
    }

    #[test]
    fn openrouter_steps_use_the_openrouter_endpoint() {
        let mut c = cfg();
        c.cloud.as_mut().unwrap().openrouter = Some(crate::config::OpenaiFallback {
            base_url: "https://openrouter.ai/api/v1".into(),
            api_key_env: Some("OPENROUTER_API_KEY".into()),
            api_key: None,
            models: vec!["openrouter/free".into()],
            num_ctx: Some(4096),
            effort: Some("high".into()),
            max_tokens: Some(512),
        });
        let app = App::new(c).unwrap();
        let (target, endpoint) = app.openrouter_target("openrouter/free".into());
        assert_eq!(target.model(), "openrouter/free");
        assert_eq!(endpoint.base_url, "https://openrouter.ai/api/v1");
        assert_eq!(endpoint.key_env.as_deref(), Some("OPENROUTER_API_KEY"));
        assert_eq!(endpoint.native.effort.as_deref(), Some("high"));
        assert_eq!(endpoint.native.max_tokens, Some(512));
        assert_eq!(endpoint.num_ctx, Some(4096));
    }

    #[test]
    fn mistral_profile_provider_uses_the_mistral_endpoint() {
        let app = App::new(cfg()).unwrap();
        let (endpoint, label) = app.profile_endpoint(ProfileProvider::Mistral);
        assert_eq!(endpoint.kind, BackendKind::Mistral);
        assert_eq!(endpoint.base_url, "https://api.mistral.ai/v1");
        assert_eq!(endpoint.key_env.as_deref(), Some("MISTRAL_API_KEY"));
        assert_eq!(label, "api.mistral.ai/v1");
        assert_eq!(
            tiers(&[Step::ProfileProvider {
                provider: ProfileProvider::Mistral,
                model: "mistral-code-latest".into(),
            }]),
            ["mistral"]
        );
        assert_eq!(
            tiers(&[Step::OpenRouter { model: "m".into() }]),
            ["openrouter"]
        );
    }

    #[test]
    fn an_openai_fallback_alone_does_not_enable_explicit_gemini_ids() {
        let mut c = cfg();
        c.cloud.as_mut().unwrap().quota_fallback = None;
        let app = App::new(c).unwrap();
        let err = app
            .chain_for("gemini/gemini-4-hydrogen", &Conversation::default())
            .unwrap_err();
        assert!(err.contains("gemini is not configured"), "{err}");
    }

    #[test]
    fn the_openai_fallback_works_without_gemini() {
        let mut c = cfg();
        c.cloud.as_mut().unwrap().quota_fallback = None;
        assert_eq!(
            tiers(&auto_chain(&c, Tier::Local, Restrict::None)),
            ["local", "remote", "cloud", "openai"]
        );
    }

    #[test]
    fn cycle_mode_round_robins_across_ollama_and_openrouter() {
        let mut c = cfg();
        c.cloud.as_mut().unwrap().openrouter = Some(crate::config::OpenaiFallback {
            base_url: "https://openrouter.ai/api/v1".into(),
            api_key_env: Some("OPENROUTER_API_KEY".into()),
            models: vec!["ignored".into()],
            api_key: None,
            num_ctx: None,
            effort: None,
            max_tokens: None,
        });
        let app = App::new(c).unwrap();
        let conv = Conversation::default();

        let expected = [
            ("local", "qwen3.6:35b-a3b"),
            ("openrouter", "openrouter/free"),
            ("openrouter", "~z-ai/glm-flash-latest"),
            ("openrouter", "openai/gpt-6-luna"),
            ("openrouter", "anthropic/claude-haiku-5.5"),
        ];
        for start in 0..expected.len() {
            let d = app.chain_for("cycle", &conv).unwrap();
            let got: Vec<(&str, &str)> = d
                .steps
                .iter()
                .map(|s| match s {
                    Step::Tier { tier, models } => {
                        (tier.as_str(), models.as_deref().unwrap()[0].as_str())
                    }
                    Step::OpenRouter { model } => ("openrouter", model.as_str()),
                    other => panic!("unexpected step in cycle mode: {other:?}"),
                })
                .collect();
            let mut rotated = expected.to_vec();
            rotated.rotate_left(start);
            assert_eq!(got, rotated);
        }
    }

    #[test]
    fn the_scorer_picks_the_minimum_tier() {
        let app = App::new(cfg()).unwrap();
        let mut conv = Conversation::default();
        conv.messages.push(crate::ir::Message::text(
            crate::ir::Role::User,
            "is this deadlock real?",
        ));
        let d = app.chain_for("auto", &conv).unwrap();
        assert_eq!(d.min_tier, Some(Tier::Cloud));
        assert_eq!(
            d.reason,
            "auto: scorer: cloud (cloud_keyword `deadlock` +10.0) -> min cloud"
        );
        assert_eq!(
            tiers(&d.steps),
            ["cloud", "openai", "cloud-fallback", "remote", "local"]
        );
        let d = app.chain_for("auto:local", &conv).unwrap();
        assert!(d.reason.ends_with("min remote (LAN only)"), "{}", d.reason);
        assert_eq!(tiers(&d.steps), ["remote", "local"]);
        let d = app.chain_for("auto:cloud", &conv).unwrap();
        assert_eq!(d.min_tier, None);
    }

    #[test]
    fn sticky_expires() {
        let s = Sticky::new(Duration::from_millis(30));
        let t = Target::Ollama {
            tier: Tier::Local,
            host: "http://h:1".into(),
            model: "m".into(),
        };
        s.set(1, t.clone());
        assert_eq!(s.get(1), Some(t));
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(s.get(1), None);
    }

    #[test]
    fn private_hosts_bypass_proxies_and_the_network_probe() {
        for h in [
            "localhost",
            "127.0.0.1",
            "::1",
            "[::1]",
            "192.168.1.50",
            "10.0.0.2",
            "172.16.5.5",
            "169.254.1.1",
            "nas.local",
            "fd00::1",
        ] {
            assert!(is_private_host(h), "{h}");
        }
        for h in [
            "api.anthropic.com",
            "8.8.8.8",
            "172.32.0.1",
            "generativelanguage.googleapis.com",
            "2001:db8::1",
        ] {
            assert!(!is_private_host(h), "{h}");
        }
    }

    #[test]
    fn labels() {
        let t = Target::Ollama {
            tier: Tier::Remote,
            host: "http://192.168.1.50:11434/".into(),
            model: "m".into(),
        };
        assert_eq!(t.backend_label(), "ollama@192.168.1.50:11434");
        assert_eq!(t.tier_label(), "remote");
        let g = Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: true,
            provider: "gemini".into(),
            model: "x".into(),
        };
        assert_eq!(g.tier_label(), "cloud-fallback");
        assert!(!g.is_primary_cloud());
    }

    #[test]
    fn pinned_steps_are_described() {
        let pinned = Step::Pinned(Target::Ollama {
            tier: Tier::Local,
            host: "http://127.0.0.1:11434".into(),
            model: "m".into(),
        });
        assert_eq!(tiers(&[pinned]), ["pinned"]);
    }

    #[test]
    fn an_empty_record_is_not_an_answer() {
        let t = Target::Ollama {
            tier: Tier::Local,
            host: "http://h".into(),
            model: "m".into(),
        };
        assert!(replay(&t, vec![]).is_none());
    }

    #[tokio::test]
    async fn start_reports_a_stream_that_yields_nothing() {
        let empty: EventStream = Box::pin(futures_util::stream::empty());
        let r = start(Duration::from_secs(5), async { Ok(empty) }).await;
        let e = r.err().expect("an empty stream is not a success");
        assert_eq!(e.to_string(), "stream error: empty response");
    }

    #[tokio::test]
    async fn a_cached_network_answer_is_used_without_probing() {
        let app = App::new(cfg()).unwrap();
        app.health.store_net("cached.invalid", true);
        assert!(app.net_up("cached.invalid").await);
    }

    #[test]
    fn the_sticky_map_drops_expired_entries_once_it_is_large() {
        let sticky = Sticky::new(Duration::ZERO);
        let target = Target::Ollama {
            tier: Tier::Local,
            host: "http://127.0.0.1:11434".into(),
            model: "m".into(),
        };
        for key in 0..=10_001 {
            sticky.set(key, target.clone());
        }
        assert_eq!(lock(&sticky.map).len(), 1);
        assert!(sticky.get(0).is_none());
    }
}
