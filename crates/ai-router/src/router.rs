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
use crate::ollama_catalog::OllamaCatalog;
use crate::openai::{Event, Params};
use crate::profiles;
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
    /// An OpenAI-compatible endpoint reached through provider or legacy tier config.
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
    /// OpenAI-compatible fallback from legacy cloud-tier configuration.
    QuotaOpenaiFallback { model: String },
    /// One model of the OpenRouter provider definition.
    OpenRouter { model: String },
    /// A model from another configured OpenAI-compatible provider definition.
    Provider { name: String, model: String },
    /// Secondary provider from legacy cloud-fallback configuration, unless the chain
    /// has no cloud step (explicit `gemini/...`).
    QuotaFallback { model: String },
    /// A built-in provider model, independent of legacy cloud-tier configuration.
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

/// Builds the `auto` chain from the scorer's minimum internal tier. Cloud provider
/// candidates and configured tiers are ordered by provider priority; lower tiers
/// follow as degradation candidates.
pub fn auto_chain(cfg: &Config, min: Tier, restrict: Restrict) -> Vec<Step> {
    let configured = |t: Tier| {
        cfg.tier(t)
            .is_some_and(|tc| cfg.provider_enabled(tc.backend.as_str()))
            || (t == Tier::Local
                && cfg.provider("ollama").is_some_and(|provider| {
                    provider.backend == BackendKind::Ollama
                        && provider.enabled
                        && !provider.hosts.is_empty()
                }))
    };
    let tier = |t: Tier| {
        let tc = cfg.tier(t);
        let provider = (t == Tier::Local).then(|| cfg.provider("ollama")).flatten();
        let models = tc
            .map(|tc| tc.models.clone())
            .or_else(|| provider.map(|provider| provider.models.clone()))
            .unwrap_or_default();
        let backend = tc
            .map(|tc| tc.backend)
            .or_else(|| provider.map(|provider| provider.backend))
            .unwrap_or(BackendKind::Ollama);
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
                if t == Tier::Cloud {
                    if let Some(models) = cfg
                        .openrouter()
                        .map(|f| f.models.as_slice())
                        .filter(|models| !models.is_empty())
                    {
                        preferred.extend(
                            models
                                .iter()
                                .filter(|m| cfg.model_allowed("openrouter", m))
                                .cloned()
                                .map(|model| Step::OpenRouter { model }),
                        );
                    }
                    preferred.extend(
                        cfg.provider
                            .definition
                            .iter()
                            .filter(|d| {
                                d.enabled
                                    && d.backend == BackendKind::OpenaiCompat
                                    && d.name != "openrouter"
                                    && !d.models.is_empty()
                            })
                            .flat_map(|d| {
                                d.models
                                    .iter()
                                    .filter(|m| cfg.model_allowed(&d.name, m))
                                    .cloned()
                                    .map(|model| Step::Provider {
                                        name: d.name.clone(),
                                        model,
                                    })
                            }),
                    );
                }
                if configured(t) {
                    preferred.push(tier(t));
                }
                if t == Tier::Cloud {
                    if cfg.provider_enabled("openai_compat")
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
                        && cfg.provider_enabled(qf.backend.as_str())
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
        Step::Tier { tier, .. } => cfg.tier(*tier).map_or_else(
            || cfg.provider_priority("ollama"),
            |tier_config| {
                if tier_config.backend == BackendKind::OpenaiCompat {
                    tier_config.base_url.as_deref().map_or(
                        cfg.provider_priority(tier_config.backend.as_str()),
                        compat_priority,
                    )
                } else {
                    cfg.provider_priority(tier_config.backend.as_str())
                }
            },
        ),
        Step::OpenRouter { .. } => cfg.openrouter_priority(),
        Step::Provider { name, .. } => cfg.provider_priority(name),
        Step::QuotaOpenaiFallback { .. } => cfg
            .cloud
            .as_ref()
            .and_then(|cloud| cloud.openai_fallback.as_ref())
            .map_or(cfg.provider_priority("openai_compat"), |fallback| {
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
                    cfg.provider_priority(fallback.backend.as_str())
                }
            }),
        Step::ProfileProvider { provider, .. } => cfg.profile_provider_priority(*provider),
        Step::Pinned(_) => 100,
    }
}

/// Per-call options that may override backend defaults (including profile-stage settings).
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
    /// Not attempted. `unavailable` distinguishes skipped work from a backend error.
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
    pub ollama_catalog: OllamaCatalog,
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
struct OllamaHostTry<'a> {
    tier: Tier,
    host: &'a str,
    wanted: &'a [String],
    discover_all: bool,
    breaker_was_open: bool,
}

struct Endpoint {
    kind: BackendKind,
    base_url: String,
    key_lit: Option<String>,
    key_env: Option<String>,
    dialect: Dialect,
    num_ctx: Option<u32>,
    image_models: Vec<String>,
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
            .build()?;
        let cloud = reqwest::Client::builder()
            .connect_timeout(connect)
            .read_timeout(read)
            .build()?;
        let log_path = (!r.log_decisions.trim().is_empty())
            .then(|| crate::config::expand_home(&r.log_decisions));
        Ok(App {
            health: Health::new(
                Duration::from_secs(r.breaker_cooldown_seconds),
                Duration::from_secs(r.health_ttl_seconds),
                Duration::from_secs(r.network_probe_ttl_seconds),
            ),
            ollama_catalog: OllamaCatalog::open_default(),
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

    /// Ollama model names from the short-lived health cache or persistent catalog.
    pub async fn ollama_tags(&self, host: &str) -> Result<Vec<String>, String> {
        if let Some(r) = self.health.cached_tags(host) {
            return r;
        }
        if let Some(names) = self.ollama_catalog.cached_names(host) {
            self.health.store_tags(host, Ok(names.clone()));
            return Ok(names);
        }
        self.refresh_ollama_catalog(host)
            .await
            .map(|(names, _)| names)
    }

    async fn refresh_ollama_catalog(&self, host: &str) -> Result<(Vec<String>, bool), String> {
        let models = self
            .ollama(host)
            .model_catalog()
            .await
            .map_err(|error| error.to_string())?;
        let (names, changed) = self.ollama_catalog.update(host, models);
        if changed {
            self.health.clear_caps_for_host(host);
        }
        self.health.store_tags(host, Ok(names.clone()));
        Ok((names, changed))
    }

    /// Refreshes Ollama catalogs on startup and then at the configured cadence.
    /// The cache is durable; unchanged snapshots keep the existing model order.
    pub async fn run_ollama_background(self: Arc<Self>) {
        let hosts = self.ollama_startup_hosts();
        if hosts.is_empty() {
            return;
        }
        self.refresh_ollama_hosts(&hosts, true).await;

        let period = self.cfg.router.ollama_catalog_refresh_seconds;
        if period == 0 {
            return;
        }
        let period = Duration::from_secs(period);
        let first_refresh = tokio::time::Instant::now() + period;
        let mut interval = tokio::time::interval_at(first_refresh, period);
        loop {
            interval.tick().await;
            self.refresh_ollama_hosts(&hosts, false).await;
        }
    }

    fn ollama_startup_hosts(&self) -> Vec<(String, Vec<String>)> {
        if !self.cfg.provider_enabled("ollama") {
            return Vec::new();
        }
        let provider = self.cfg.provider("ollama");
        let provider_hosts = provider.map(|p| p.hosts.as_slice()).unwrap_or_default();
        let provider_models = provider.map(|p| p.models.as_slice()).unwrap_or_default();
        let mut hosts: Vec<(String, Vec<String>)> = provider_hosts
            .iter()
            .map(|host| ((*host).clone(), provider_models.to_vec()))
            .collect();

        for tier in self
            .cfg
            .tiers
            .iter()
            .filter(|tier| tier.backend == BackendKind::Ollama)
        {
            let tier_hosts = if tier.hosts.is_empty() {
                provider_hosts
            } else {
                tier.hosts.as_slice()
            };
            for host in tier_hosts {
                let models = if tier.models.is_empty() {
                    provider_models.to_vec()
                } else {
                    tier.models.clone()
                };
                if let Some((_, existing)) = hosts.iter_mut().find(|(known, _)| known == host) {
                    if !models.is_empty() {
                        *existing = models;
                    }
                } else {
                    hosts.push((host.clone(), models));
                }
            }
        }
        hosts
    }

    async fn refresh_ollama_hosts(&self, hosts: &[(String, Vec<String>)], startup: bool) {
        for (host, configured_models) in hosts {
            match self.refresh_ollama_catalog(host).await {
                Ok((installed, changed)) => {
                    if !startup && !changed {
                        continue;
                    }
                    info!(
                        "Ollama model catalog {} on {host}: {} models{}",
                        if changed { "updated" } else { "unchanged" },
                        installed.len(),
                        if startup { " (startup check)" } else { "" }
                    );
                    self.warm_first_ollama_model(host, configured_models, &installed)
                        .await;
                    for model in &installed {
                        let _ = self.ollama_has_capability(host, model, "tools").await;
                    }
                }
                Err(error) => debug!("Ollama startup catalog refresh failed for {host}: {error}"),
            }
        }
    }

    async fn warm_first_ollama_model(
        &self,
        host: &str,
        configured_models: &[String],
        installed: &[String],
    ) {
        let installed_set: HashSet<String> = installed
            .iter()
            .map(|model| ollama::normalize_model(model))
            .collect();
        let candidates: Vec<String> = if configured_models.is_empty() {
            installed.to_vec()
        } else {
            configured_models
                .iter()
                .map(|model| ollama::normalize_model(model))
                .filter(|model| installed_set.contains(model))
                .collect()
        };
        let Some(model) = candidates
            .into_iter()
            .find(|model| self.cfg.model_allowed_for(BackendKind::Ollama, model))
        else {
            debug!("no allowed installed Ollama model to preload on {host}");
            return;
        };

        if self.ollama(host).loaded().await.is_ok_and(|loaded| {
            loaded
                .iter()
                .any(|name| ollama::normalize_model(name) == model)
        }) {
            info!("Ollama startup model already warm: {model} on {host}");
            return;
        }

        info!("preloading Ollama model {model} on {host} in the background");
        self.ollama(host)
            .warm(&model, &self.cfg.router.ollama_startup_keep_alive, None)
            .await;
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

    /// Walks a normal routing chain and returns the first backend that starts answering.
    pub async fn walk(
        &self,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Result<Started, RouteFailure> {
        self.walk_with_provider_skip(steps, conv, opts, false).await
    }

    /// Cycle routing skips remaining steps from a provider after it is unavailable.
    pub(crate) async fn walk_cycle(
        &self,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Result<Started, RouteFailure> {
        self.walk_with_provider_skip(steps, conv, opts, true).await
    }

    async fn walk_with_provider_skip(
        &self,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
        skip_unavailable_provider: bool,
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
        let ollama_hosts = self
            .cfg
            .tiers
            .iter()
            .filter(|tc| tc.backend == BackendKind::Ollama)
            .flat_map(|tc| tc.hosts.iter())
            .chain(
                self.cfg
                    .provider("ollama")
                    .into_iter()
                    .flat_map(|provider| provider.hosts.iter()),
            );
        let initially_open_ollama: HashSet<String> = ollama_hosts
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

        let mut unavailable_provider: Option<String> = None;
        for (i, step) in steps.into_iter().enumerate() {
            let provider_key = self.cycle_provider_key(&step);
            if skip_unavailable_provider
                && unavailable_provider.as_deref() == Some(provider_key.as_str())
            {
                attempts.push(format!(
                    "provider {provider_key}: skipped after it was unavailable"
                ));
                continue;
            }
            unavailable_provider = None;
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
                        attempts
                            .push("OpenAI fallback: not used (no primary cloud failure)".into());
                        continue;
                    }
                    let Some((target, endpoint)) = self.openai_fallback_target(model.clone())
                    else {
                        continue;
                    };
                    let host = reqwest::Url::parse(&endpoint.base_url)
                        .ok()
                        .and_then(|url| url.host_str().map(str::to_owned));
                    let allowed = self.cfg.provider_enabled("openai_compat")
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
                    let Some((target, endpoint)) = self.openrouter_target(model.clone()) else {
                        continue;
                    };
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
                Step::Provider { name, model } => {
                    let Some(definition) = self.cfg.provider(&name) else {
                        continue;
                    };
                    let (target, endpoint) = self.provider_target(definition, model.clone());
                    let result = if definition.enabled && self.cfg.model_allowed(&name, &model) {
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
                Step::QuotaFallback { model } => {
                    if !fallback_allowed {
                        attempts
                            .push("provider fallback: not used (no primary cloud failure)".into());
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
                            self.cfg.provider_enabled(fallback.backend.as_str())
                                && self.cfg.model_allowed_for(fallback.backend, &model)
                                && (fallback.backend != BackendKind::OpenaiCompat
                                    || host.as_deref().is_none_or(|host| {
                                        self.cfg.compat_host_enabled(host)
                                            && self.cfg.compat_model_allowed(host, &model)
                                    }))
                        });
                    let Some(t) = self.fallback_target(model.clone()) else {
                        continue;
                    };
                    let result = if allowed {
                        self.try_target(&t, use_conv, opts).await
                    } else {
                        Try::Skip {
                            why: format!("fallback model `{model}` is disabled or not allowed"),
                            unavailable: true,
                        }
                    };
                    vec![(Some(t), result)]
                }
                Step::ProfileProvider { provider, model } => {
                    let Some((endpoint, label)) = self.profile_endpoint(provider) else {
                        continue;
                    };
                    let target = Target::Compat {
                        tier: Tier::Cloud,
                        quota_fallback: false,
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
                // OpenRouter failures do not unlock the legacy quota-fallback path.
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
                        debug!("candidate skipped (unavailable={unavailable}): {why}");
                        if fallback_source && unavailable {
                            fallback_allowed = true;
                        }
                        if skip_unavailable_provider && unavailable {
                            unavailable_provider = Some(provider_key.clone());
                        }
                        attempts.push(format!("{label}: skipped ({why})"));
                    }
                    Try::Failed(e) => {
                        if fallback_source {
                            fallback_allowed = true;
                        }
                        if skip_unavailable_provider
                            && matches!(&e, BackendError::Unreachable(_) | BackendError::Timeout(_))
                        {
                            unavailable_provider = Some(provider_key.clone());
                        }
                        attempts.push(format!("{label}: {e}"));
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
        let tc = self.cfg.tier(tier);
        let provider = (tier == Tier::Local)
            .then(|| self.cfg.provider("ollama"))
            .flatten()
            .filter(|definition| definition.backend == BackendKind::Ollama);
        let Some(backend) = tc
            .map(|config| config.backend)
            .or_else(|| provider.map(|definition| definition.backend))
        else {
            return vec![];
        };
        if backend != BackendKind::OpenaiCompat && !self.cfg.provider_enabled(backend.as_str()) {
            return vec![];
        }
        let compat_host = tc
            .filter(|config| config.backend == BackendKind::OpenaiCompat)
            .and_then(|config| config.base_url.as_deref())
            .and_then(|url| reqwest::Url::parse(url).ok())
            .and_then(|url| url.host_str().map(str::to_owned));
        if let Some(host) = compat_host.as_deref()
            && !self.cfg.compat_host_enabled(host)
        {
            return vec![];
        }
        let requested = models
            .map(<[String]>::to_vec)
            .or_else(|| tc.map(|config| config.models.clone()))
            .or_else(|| provider.map(|definition| definition.models.clone()))
            .unwrap_or_default();
        let discover_all_ollama = backend == BackendKind::Ollama && requested.is_empty();
        let wanted: Vec<String> = requested
            .into_iter()
            .filter(|model| {
                self.cfg.model_allowed_for(backend, model)
                    && compat_host
                        .as_deref()
                        .is_none_or(|host| self.cfg.compat_model_allowed(host, model))
            })
            .collect();
        match backend {
            BackendKind::Ollama => {
                let hosts = tc
                    .filter(|config| config.backend == BackendKind::Ollama)
                    .map(|config| config.hosts.as_slice())
                    .filter(|hosts| !hosts.is_empty())
                    .or_else(|| provider.map(|definition| definition.hosts.as_slice()))
                    .unwrap_or_default();
                let mut out = Vec::new();
                for host in hosts {
                    let breaker_key = format!("ollama@{}", strip_scheme(host));
                    let outcomes = self
                        .try_ollama_host(
                            OllamaHostTry {
                                tier,
                                host,
                                wanted: &wanted,
                                discover_all: discover_all_ollama,
                                breaker_was_open: initially_open_ollama.contains(&breaker_key),
                            },
                            conv,
                            opts,
                        )
                        .await;
                    let started = outcomes
                        .iter()
                        .any(|(_, result)| matches!(result, Try::Started(_)));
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
                let Some(config) = tc else {
                    return vec![];
                };
                let provider_name = provider_label(
                    config.backend,
                    config.dialect,
                    config.base_url.as_deref().unwrap_or(""),
                );
                let mut out = Vec::new();
                for model in &wanted {
                    let target = Target::Compat {
                        tier,
                        quota_fallback: false,
                        provider: provider_name.clone(),
                        model: model.clone(),
                    };
                    let result = self.try_target(&target, conv, opts).await;
                    let stop_provider = matches!(
                        &result,
                        Try::Started(_)
                            | Try::Skip {
                                unavailable: true,
                                ..
                            }
                            | Try::Failed(BackendError::Unreachable(_) | BackendError::Timeout(_))
                    );
                    out.push((Some(target), result));
                    if stop_provider {
                        break;
                    }
                }
                out
            }
        }
    }

    /// Only called when an enabled `openrouter` definition exists and its steps
    /// are in the chain.
    fn openrouter_target(&self, model: String) -> Option<(Target, Endpoint)> {
        self.cfg
            .openrouter_definition()
            .map(|definition| self.provider_target(definition, model))
    }

    fn provider_target(
        &self,
        definition: &crate::config::ProviderDefinition,
        model: String,
    ) -> (Target, Endpoint) {
        let base_url = definition.endpoint_url();
        let target = Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: strip_scheme(base_url).to_owned(),
            model,
        };
        let endpoint = Endpoint {
            kind: definition.backend,
            base_url: base_url.to_owned(),
            key_lit: definition.api_key.clone(),
            key_env: definition.api_key_env().map(str::to_owned),
            dialect: match definition.backend {
                BackendKind::Anthropic => Dialect::Anthropic,
                BackendKind::Gemini => Dialect::Gemini,
                BackendKind::Openai => Dialect::Openai,
                _ => Dialect::for_openai_base_url(base_url),
            },
            num_ctx: definition.num_ctx,
            image_models: definition.image_models.clone(),
            native: NativeOpts {
                effort: definition.effort.clone(),
                thinking_level: None,
                prompt_cache: PromptCache::Off,
                max_tokens: definition.max_tokens,
            },
        };
        (target, endpoint)
    }

    /// Only called when the configured OpenAI fallback has been added to the chain.
    fn openai_fallback_target(&self, model: String) -> Option<(Target, Endpoint)> {
        let fallback = self
            .cfg
            .cloud
            .as_ref()
            .and_then(|c| c.openai_fallback.as_ref())?;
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
            image_models: fallback.image_models.clone(),
            native: NativeOpts {
                effort: fallback.effort.clone(),
                thinking_level: None,
                prompt_cache: PromptCache::Off,
                max_tokens: fallback.max_tokens,
            },
        };
        Some((target, endpoint))
    }

    /// Only called when a fallback is configured and included in the chain.
    fn fallback_target(&self, model: String) -> Option<Target> {
        let qf = self
            .cfg
            .cloud
            .as_ref()
            .and_then(|c| c.quota_fallback.as_ref())?;
        Some(Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: true,
            provider: provider_label(qf.backend, qf.dialect, &qf.base_url),
            model,
        })
    }

    async fn try_ollama_host(
        &self,
        request: OllamaHostTry<'_>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Vec<(Option<Target>, Try)> {
        let OllamaHostTry {
            tier,
            host,
            wanted,
            discover_all,
            breaker_was_open,
        } = request;
        // a stored answer needs neither the host nor its model list
        for m in wanted {
            let t = Target::Ollama {
                tier,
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
                tier,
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
                    tier,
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
        let installed_set: HashSet<String> = tags
            .iter()
            .map(|model| ollama::normalize_model(model))
            .collect();
        let candidates: Vec<String> = if discover_all {
            tags.into_iter()
                .map(|model| ollama::normalize_model(&model))
                .collect()
        } else {
            wanted
                .iter()
                .map(|model| ollama::normalize_model(model))
                .collect()
        };
        let installed: Vec<String> = candidates
            .into_iter()
            .filter(|model| {
                installed_set.contains(model)
                    && self.cfg.model_allowed_for(BackendKind::Ollama, model)
            })
            .collect();
        if installed.is_empty() {
            let t = Target::Ollama {
                tier,
                host: host.into(),
                model: wanted.first().cloned().unwrap_or_default(),
            };
            let why = if discover_all {
                "no installed Ollama models are allowed by configuration".to_owned()
            } else {
                format!("none of {wanted:?} is pulled on this host")
            };
            return vec![(
                Some(t),
                Try::Skip {
                    why,
                    unavailable: true,
                },
            )];
        }
        let mut outcomes = Vec::with_capacity(installed.len());
        for model in installed {
            let t = Target::Ollama {
                tier,
                host: host.into(),
                model,
            };
            let r = self.call_target_impl(&t, conv, opts, false, None).await;
            let stop_host = matches!(
                &r,
                Try::Started(_)
                    | Try::Skip {
                        unavailable: true,
                        ..
                    }
                    | Try::Failed(BackendError::Unreachable(_) | BackendError::Timeout(_))
            );
            outcomes.push((Some(t), r));
            if stop_host {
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
                let provider = self.cfg.provider("ollama");
                let num_ctx = opts
                    .num_ctx
                    .or(tc.and_then(|config| config.num_ctx))
                    .or_else(|| provider.and_then(|definition| definition.num_ctx));
                (
                    "ollama".to_owned(),
                    num_ctx,
                    tc.and_then(|config| config.think),
                )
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
        let needs_images = conv.has_images();
        match t {
            Target::Ollama { tier, host, model } => {
                let tc = self.cfg.tier(*tier);
                let provider = self.cfg.provider("ollama");
                let num_ctx = opts
                    .num_ctx
                    .or(tc.and_then(|config| config.num_ctx))
                    .or_else(|| provider.and_then(|definition| definition.num_ctx));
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
                if needs_images && !self.ollama_has_capability(host, model, "vision").await {
                    return Try::Skip {
                        why: "model does not support images".into(),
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
                let timeout = provider
                    .and_then(|definition| definition.first_event_timeout_seconds)
                    .map_or_else(
                        || {
                            self.first_event_timeout().min(Duration::from_secs(
                                crate::config::DEFAULT_OLLAMA_FIRST_EVENT_TIMEOUT_SECS,
                            ))
                        },
                        Duration::from_secs,
                    );
                let r = start(timeout, is_answer, ollama.chat(conv, &chat)).await;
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
                    .then(|| self.endpoint(*tier, *quota_fallback))
                    .flatten();
                let Some(ep) = endpoint_override.or(configured_endpoint.as_ref()) else {
                    return Try::Skip {
                        why: format!("no endpoint is configured for {}", t.backend_label()),
                        unavailable: true,
                    };
                };
                if needs_images && !ep.image_models.iter().any(|m| m == model) {
                    return Try::Skip {
                        why: "model does not support images".into(),
                        unavailable: false,
                    };
                }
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
                profiles::add_model_style(&mut c2, model);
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
                let mut r = start(first_timeout, |_| true, cloud.open(model, &opts.params)).await;
                if t.tier() == Tier::Cloud && matches!(&r, Err(e) if e.retry_once()) {
                    info!(
                        "retrying {key} once after {}",
                        r.as_ref().err().map(|e| e.to_string()).unwrap_or_default()
                    );
                    r = start(first_timeout, |_| true, cloud.open(model, &opts.params)).await;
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

    /// Resolves a profile stage from its provider definition. Legacy cloud endpoint
    /// overrides remain supported for existing configurations.
    fn profile_endpoint(&self, provider: ProfileProvider) -> Option<(Endpoint, String)> {
        let has_legacy_override = match provider {
            ProfileProvider::Openai => self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.openai_fallback.as_ref())
                .is_some(),
            ProfileProvider::Anthropic => self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.quota_fallback.as_ref())
                .is_some(),
            ProfileProvider::Mistral => false,
        };
        if !has_legacy_override && let Some(definition) = self.cfg.provider(provider.as_str()) {
            let (target, endpoint) = self.provider_target(definition, String::new());
            return Some((endpoint, target.backend_label()));
        }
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
                Some((
                    Endpoint {
                        kind,
                        base_url,
                        key_lit,
                        key_env,
                        dialect,
                        num_ctx: None,
                        image_models: fallback
                            .map(|f| f.image_models.clone())
                            .or_else(|| {
                                self.cfg
                                    .provider(ProfileProvider::Openai.as_str())
                                    .map(|p| p.image_models.clone())
                            })
                            .unwrap_or_default(),
                        native: NativeOpts {
                            effort: None,
                            thinking_level: None,
                            prompt_cache: PromptCache::Off,
                            max_tokens: None,
                        },
                    },
                    label,
                ))
            }
            ProfileProvider::Mistral => {
                let base_url = MISTRAL_BASE_URL.to_owned();
                let label = strip_scheme(&base_url).to_owned();
                Some((
                    Endpoint {
                        kind: BackendKind::Mistral,
                        dialect: Dialect::Generic,
                        base_url,
                        key_lit: None,
                        key_env: Some("MISTRAL_API_KEY".to_owned()),
                        num_ctx: None,
                        image_models: Vec::new(),
                        native: NativeOpts {
                            effort: None,
                            thinking_level: None,
                            prompt_cache: PromptCache::Off,
                            max_tokens: None,
                        },
                    },
                    label,
                ))
            }
            ProfileProvider::Anthropic => {
                let fallback = self
                    .cfg
                    .cloud
                    .as_ref()
                    .and_then(|c| c.quota_fallback.as_ref())?;
                Some((
                    self.endpoint(Tier::Cloud, true)?,
                    provider_label(fallback.backend, fallback.dialect, &fallback.base_url),
                ))
            }
        }
    }

    /// Connection settings of a cloud target. These targets are only built for configured
    /// endpoints, and validation requires `base_url` on every non-Ollama tier.
    fn endpoint(&self, tier: Tier, fallback: bool) -> Option<Endpoint> {
        if fallback {
            let qf = self
                .cfg
                .cloud
                .as_ref()
                .and_then(|c| c.quota_fallback.as_ref())?;
            Some(Endpoint {
                kind: qf.backend,
                base_url: qf.base_url.clone(),
                key_lit: qf.api_key.clone(),
                key_env: qf.api_key_env.clone(),
                dialect: qf.dialect,
                num_ctx: qf.num_ctx,
                image_models: qf.image_models.clone(),
                native: NativeOpts {
                    effort: qf.effort.clone(),
                    thinking_level: qf.thinking_level.clone(),
                    prompt_cache: qf.prompt_cache,
                    max_tokens: qf.max_tokens,
                },
            })
        } else {
            let tc = self.cfg.tier(tier)?;
            Some(Endpoint {
                kind: tc.backend,
                base_url: tc.base_url.clone()?,
                key_lit: tc.api_key.clone(),
                key_env: tc.api_key_env.clone(),
                dialect: tc.dialect,
                num_ctx: tc.num_ctx,
                image_models: tc.image_models.clone(),
                native: NativeOpts {
                    effort: tc.effort.clone(),
                    thinking_level: tc.thinking_level.clone(),
                    prompt_cache: tc.prompt_cache,
                    max_tokens: tc.max_tokens,
                },
            })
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

    /// Accounts Anthropic tokens when the legacy monthly budget is configured.
    pub fn account_usage(&self, t: &Target, prompt: u64, completion: u64) {
        if t.is_primary_cloud() && self.token_budget().is_some() {
            self.health
                .add_anthropic_tokens(month_index(now_unix()), prompt + completion);
        }
    }

    fn same_provider_model(left: &Target, right: &Target) -> bool {
        match (left, right) {
            (
                Target::Ollama {
                    tier: lt,
                    model: lm,
                    ..
                },
                Target::Ollama {
                    tier: rt,
                    model: rm,
                    ..
                },
            ) => *lt == *rt && ollama::normalize_model(lm) == ollama::normalize_model(rm),
            (
                Target::Compat {
                    tier: lt,
                    provider: lp,
                    model: lm,
                    ..
                },
                Target::Compat {
                    tier: rt,
                    provider: rp,
                    model: rm,
                    ..
                },
            ) => lt == rt && lp == rp && lm == rm,
            _ => false,
        }
    }

    fn tier_matches_target(&self, tier: Tier, target: &Target) -> bool {
        let Some(config) = self.cfg.tier(tier) else {
            let Some(provider) = (tier == Tier::Local)
                .then(|| self.cfg.provider("ollama"))
                .flatten()
            else {
                return false;
            };
            return provider.backend == BackendKind::Ollama
                && matches!(target, Target::Ollama { tier: target_tier, .. } if *target_tier == tier);
        };
        match target {
            Target::Ollama {
                tier: target_tier, ..
            } => *target_tier == tier && config.backend == BackendKind::Ollama,
            Target::Compat {
                tier: target_tier,
                quota_fallback: false,
                provider,
                ..
            } => {
                *target_tier == tier
                    && provider
                        == &provider_label(
                            config.backend,
                            config.dialect,
                            config.base_url.as_deref().unwrap_or(""),
                        )
            }
            Target::Compat { .. } => false,
        }
    }

    fn step_matches_target(&self, step: &Step, target: &Target) -> bool {
        let candidate = match step {
            Step::Pinned(candidate) => return Self::same_provider_model(candidate, target),
            Step::Tier { .. } => return false,
            Step::OpenRouter { model } => self
                .openrouter_target(model.clone())
                .map(|(target, _)| target),
            Step::Provider { name, model } => self
                .cfg
                .provider(name)
                .map(|definition| self.provider_target(definition, model.clone()).0),
            Step::QuotaOpenaiFallback { model } => self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.openai_fallback.as_ref())
                .and_then(|_| self.openai_fallback_target(model.clone()))
                .map(|(target, _)| target),
            Step::QuotaFallback { model } => self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.quota_fallback.as_ref())
                .and_then(|_| self.fallback_target(model.clone())),
            Step::ProfileProvider { provider, model } => {
                self.profile_endpoint(*provider)
                    .map(|(_, label)| Target::Compat {
                        tier: Tier::Cloud,
                        quota_fallback: false,
                        provider: label,
                        model: model.clone(),
                    })
            }
        };
        candidate.is_some_and(|candidate| Self::same_provider_model(&candidate, target))
    }

    /// Advances after a backend produced a repeated tool-call loop. The existing
    /// chain is already priority-sorted; model order within each provider is kept.
    pub(crate) async fn advance_chain_after_target(
        &self,
        steps: Vec<Step>,
        active: &Target,
    ) -> Vec<Step> {
        let mut advanced = Vec::new();
        let mut found = false;
        for step in steps.iter().cloned() {
            if found {
                advanced.push(step);
                continue;
            }
            if let Step::Tier { tier, models } = &step {
                if !self.tier_matches_target(*tier, active) {
                    continue;
                }
                let config = self.cfg.tier(*tier);
                let provider = (*tier == Tier::Local)
                    .then(|| self.cfg.provider("ollama"))
                    .flatten();
                let mut candidates = models
                    .clone()
                    .or_else(|| config.map(|config| config.models.clone()))
                    .or_else(|| provider.map(|provider| provider.models.clone()))
                    .unwrap_or_default();
                if candidates.is_empty()
                    && let Target::Ollama { host, .. } = active
                    && let Ok(installed) = self.ollama_tags(host).await
                {
                    candidates = installed
                        .into_iter()
                        .filter(|model| self.cfg.model_allowed_for(BackendKind::Ollama, model))
                        .collect();
                }
                let active_model = active.model();
                let model_position = candidates.iter().position(|model| match active {
                    Target::Ollama { .. } => {
                        ollama::normalize_model(model) == ollama::normalize_model(active_model)
                    }
                    Target::Compat { .. } => model == active_model,
                });
                if let Some(position) = model_position {
                    let remaining: Vec<_> = candidates.into_iter().skip(position + 1).collect();
                    if !remaining.is_empty() {
                        advanced.push(Step::Tier {
                            tier: *tier,
                            models: Some(remaining),
                        });
                    }
                }
                found = true;
            } else if self.step_matches_target(&step, active) {
                found = true;
            }
        }
        if found { advanced } else { Vec::new() }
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
        if let Some((provider, requested)) = model.split_once('.')
            && let Some(definition) = self.cfg.provider(provider)
        {
            let Some(resolved) = definition.resolve_model(requested) else {
                return Err(format!(
                    "unknown model or alias `{requested}` for provider `{provider}`"
                ));
            };
            if definition.backend == BackendKind::Ollama {
                if definition.hosts.is_empty() && self.cfg.tier(Tier::Local).is_none() {
                    return Err(format!(
                        "provider `{provider}` has no configured Ollama hosts"
                    ));
                }
                return explicit(Tier::Local, resolved.as_ref());
            }
            let reason = format!("explicit {provider}/{requested} -> {resolved}");
            return Ok(Decision {
                steps: vec![Step::Provider {
                    name: provider.to_owned(),
                    model: resolved.into_owned(),
                }],
                reason,
                min_tier: None,
            });
        }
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
                .profile_provider_enabled(ProfileProvider::Anthropic)
                && (self.cfg.provider("anthropic").is_some()
                    || self
                        .cfg
                        .cloud
                        .as_ref()
                        .and_then(|cloud| cloud.quota_fallback.as_ref())
                        .is_some_and(|fallback| {
                            fallback.backend == BackendKind::Anthropic
                                || fallback.dialect == Dialect::Anthropic
                        }));
            if !is_anthropic {
                return Err("anthropic is not configured (define provider `anthropic`)".into());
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
            return self.cycle_decision(conv.has_repeated_tool_call_loop());
        }
        let restrict = match model {
            "auto" => Restrict::None,
            "auto:local" => Restrict::LanOnly,
            "auto:cloud" => Restrict::CloudFirst,
            other => {
                return Err(format!(
                    "unknown model `{other}` (try auto, cycle, auto:local, auto:cloud, profile/<name>, <provider>.<model-or-alias>, local/<model>, remote/<model>)"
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
    fn cycle_ollama_enabled(&self) -> bool {
        self.cfg.provider_enabled("ollama")
            && (self.cfg.provider("ollama").is_some_and(|provider| {
                provider.backend == BackendKind::Ollama && !provider.hosts.is_empty()
            }) || self
                .cfg
                .tier(Tier::Local)
                .is_some_and(|tier| tier.backend == BackendKind::Ollama))
    }

    fn cycle_provider_key(&self, step: &Step) -> String {
        match step {
            Step::Tier { tier, .. } => self
                .cfg
                .tier(*tier)
                .map(|config| {
                    if config.backend == BackendKind::OpenaiCompat {
                        config
                            .base_url
                            .as_deref()
                            .map(strip_scheme)
                            .unwrap_or(config.backend.as_str())
                            .to_owned()
                    } else {
                        config.backend.as_str().to_owned()
                    }
                })
                .or_else(|| {
                    (tier == &Tier::Local)
                        .then(|| self.cfg.provider("ollama"))
                        .flatten()
                        .map(|provider| provider.name.clone())
                })
                .unwrap_or_else(|| tier.as_str().to_owned()),
            Step::OpenRouter { .. } => "openrouter".to_owned(),
            Step::Provider { name, .. } => name.clone(),
            Step::QuotaOpenaiFallback { .. } => self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.openai_fallback.as_ref())
                .map(|fallback| strip_scheme(&fallback.base_url).to_owned())
                .unwrap_or_else(|| "openai_fallback".to_owned()),
            Step::QuotaFallback { .. } => self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.quota_fallback.as_ref())
                .map(|fallback| {
                    provider_label(fallback.backend, fallback.dialect, &fallback.base_url)
                })
                .unwrap_or_else(|| "quota_fallback".to_owned()),
            Step::ProfileProvider { provider, .. } => provider.as_str().to_owned(),
            Step::Pinned(target) => target.breaker_key(),
        }
    }

    fn order_cycle_steps(
        &self,
        preferred: Vec<Step>,
        fallback: Vec<Step>,
        loop_detected: bool,
    ) -> Vec<Step> {
        let mut groups: Vec<(String, Vec<Step>)> = Vec::new();
        let mut seen_steps = Vec::new();
        let mut weighted_provider_order = Vec::new();

        for step in preferred {
            let provider = self.cycle_provider_key(&step);
            if seen_steps.contains(&step) {
                weighted_provider_order.push(provider);
                continue;
            }
            seen_steps.push(step.clone());
            if !weighted_provider_order.contains(&provider) {
                weighted_provider_order.push(provider.clone());
            }
            if let Some((_, models)) = groups.iter_mut().find(|(key, _)| key == &provider) {
                models.push(step);
            } else {
                groups.push((provider, vec![step]));
            }
        }

        for step in fallback {
            if seen_steps.contains(&step) {
                continue;
            }
            seen_steps.push(step.clone());
            let provider = self.cycle_provider_key(&step);
            if !groups.iter().any(|(key, _)| key == &provider) {
                weighted_provider_order.push(provider.clone());
            }
            if let Some((_, models)) = groups.iter_mut().find(|(key, _)| key == &provider) {
                models.push(step);
            } else {
                groups.push((provider, vec![step]));
            }
        }

        if loop_detected {
            groups.sort_by_key(|(_, models)| {
                models
                    .first()
                    .map_or(u32::MAX, |step| step_provider_priority(&self.cfg, step))
            });
        } else if !weighted_provider_order.is_empty() {
            let start = self
                .cycle_cursor
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                % weighted_provider_order.len();
            let first_provider = &weighted_provider_order[start];
            if let Some(position) = groups.iter().position(|(key, _)| key == first_provider) {
                groups.rotate_left(position);
            }
        }

        groups.into_iter().flat_map(|(_, models)| models).collect()
    }

    /// A cycle rotates provider groups while preserving each provider's model order.
    /// Repeated tool-call loops restore provider-priority ordering.
    fn cycle_decision(&self, loop_detected: bool) -> Result<Decision, String> {
        let configured = !self.cfg.global.cycling_models_order.is_empty();
        let preferred = if configured {
            self.cfg
                .global
                .cycling_models_order
                .iter()
                .map(|selector| {
                    let (provider, model) =
                        self.cfg.resolve_cycle_selector(selector).ok_or_else(|| {
                            format!(
                                "cycle selector `{selector}` does not resolve to an enabled model"
                            )
                        })?;
                    let step = if provider.backend == BackendKind::Ollama {
                        Step::Tier {
                            tier: Tier::Local,
                            models: Some(vec![model.into_owned()]),
                        }
                    } else if provider.name == "openrouter" {
                        Step::OpenRouter {
                            model: model.into_owned(),
                        }
                    } else {
                        Step::Provider {
                            name: provider.name.clone(),
                            model: model.into_owned(),
                        }
                    };
                    Ok(step)
                })
                .collect::<Result<Vec<_>, String>>()?
        } else {
            let mut steps = Vec::new();
            if self.cycle_ollama_enabled() {
                steps.push(Step::Tier {
                    tier: Tier::Local,
                    models: None,
                });
            }
            if let Some(openrouter) = self.cfg.openrouter() {
                steps.extend(
                    openrouter
                        .models
                        .iter()
                        .filter(|model| self.cfg.model_allowed("openrouter", model))
                        .cloned()
                        .map(|model| Step::OpenRouter { model }),
                );
            }
            steps
        };

        if preferred.is_empty() {
            return Err(
                "cycle mode requires an enabled Ollama provider or OpenRouter provider".into(),
            );
        }
        let fallback = if configured
            && self.cycle_ollama_enabled()
            && !preferred.iter().any(|step| {
                matches!(
                    step,
                    Step::Tier {
                        tier: Tier::Local,
                        ..
                    }
                )
            }) {
            vec![Step::Tier {
                tier: Tier::Local,
                models: None,
            }]
        } else {
            Vec::new()
        };
        let steps = self.order_cycle_steps(preferred, fallback, loop_detected);
        Ok(Decision {
            steps,
            reason: if loop_detected {
                "cycle: provider priority after repeated tool-call loop".into()
            } else if configured {
                "cycle: configured provider order".into()
            } else {
                "cycle: round-robin".into()
            },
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
                    let has_anthropic_provider = self
                        .cfg
                        .profile_provider_enabled(ProfileProvider::Anthropic)
                        && (self.cfg.provider("anthropic").is_some()
                            || self
                                .cfg
                                .cloud
                                .as_ref()
                                .and_then(|cloud| cloud.quota_fallback.as_ref())
                                .is_some_and(|fallback| {
                                    fallback.backend == BackendKind::Anthropic
                                        || fallback.dialect == Dialect::Anthropic
                                }));
                    if has_anthropic_provider {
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
            if self.cfg.tier(tier).is_some()
                || (tier == Tier::Local
                    && self
                        .cfg
                        .provider("ollama")
                        .is_some_and(|provider| provider.enabled && !provider.hosts.is_empty()))
            {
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

/// Starts a backend call and waits (bounded) for its first answer event, so that a
/// failure or silent stall before any answer can still fall back to the next backend.
/// Reasoning and usage events do not count: a model that thinks silently is stalled
/// from the client's point of view. Events held back are replayed in front of the stream.
async fn start(
    first_timeout: Duration,
    is_answer: fn(&Event) -> bool,
    call: impl std::future::Future<Output = Result<EventStream, BackendError>>,
) -> Result<(Event, EventStream), BackendError> {
    let run = async {
        let mut s = call.await?;
        let mut held = Vec::new();
        loop {
            match s.next().await {
                Some(Ok(ev)) => {
                    let answered = is_answer(&ev);
                    held.push(ev);
                    if answered {
                        break;
                    }
                }
                Some(Err(e)) => return Err(e),
                None if held.is_empty() => {
                    return Err(BackendError::Stream("empty response".into()));
                }
                None => return Err(BackendError::Stream("no answer".into())),
            }
        }
        let first = held.remove(0);
        let rest = futures_util::stream::iter(held.into_iter().map(Ok::<_, BackendError>)).chain(s);
        Ok((first, Box::pin(rest) as EventStream))
    };
    match tokio::time::timeout(first_timeout, run).await {
        Ok(r) => r,
        Err(_) => Err(BackendError::Timeout(format!(
            "no answer within {}s",
            first_timeout.as_secs()
        ))),
    }
}

/// Events that show the model is actually answering. Reasoning, usage and router
/// progress do not: a silent thinking model would otherwise pass as started.
fn is_answer(ev: &Event) -> bool {
    matches!(ev, Event::Text(_) | Event::ToolCall(_) | Event::Done(_))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Message, Role};

    const EXAMPLE: &str = include_str!("../../../config.example.toml");
    const CYCLE_EXAMPLE: &str = include_str!("../../../config.cycle.example.toml");

    /// Extend the provider-first example with legacy tiers and fallbacks for tests
    /// that exercise tier-based routing.
    fn cfg() -> Config {
        let text = format!(
            r#"{EXAMPLE}
[cloud.openai_fallback]
base_url = "https://openrouter.ai/api/v1"
models = ["gpt-6-luna"]
[cloud.quota_fallback]
backend = "anthropic"
dialect = "anthropic"
base_url = "https://api.anthropic.com/v1"
models = ["claude-haiku-5-5"]
api_key_env = "ANTHROPIC_API_KEY"
[[tiers]]
name = "cloud"
backend = "openai"
base_url = "https://api.openai.com/v1"
models = ["gpt-6-luna"]
[[tiers]]
name = "local"
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = ["nemotron-3.5-lightning:latest"]
[[tiers]]
name = "remote"
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = ["glm-4.7-flash:latest"]
"#
        );
        let mut c = Config::from_toml_str(&text).unwrap();
        c.provider = Default::default();
        c.cache
            .as_mut()
            .expect("the example has a [cache]")
            .path
            .clear();
        c
    }

    /// Find or create a `[[provider.definition]]` entry, for tests that flip
    /// enable switches, priorities or whitelists.
    fn provider_mut<'a>(
        c: &'a mut Config,
        name: &str,
        backend: BackendKind,
        base_url: &str,
    ) -> &'a mut crate::config::ProviderDefinition {
        let definitions = &mut c.provider.definition;
        if let Some(pos) = definitions.iter().position(|d| d.name == name) {
            &mut definitions[pos]
        } else {
            definitions.push(crate::config::ProviderDefinition {
                name: name.to_owned(),
                enabled: true,
                priority: 100,
                backend,
                base_url: (!base_url.is_empty()).then(|| base_url.to_owned()),
                api_key_env: None,
                api_key: None,
                hosts: Vec::new(),
                models: Vec::new(),
                aliases: Default::default(),
                image_models: Vec::new(),
                num_ctx: None,
                effort: None,
                first_event_timeout_seconds: None,
                max_tokens: None,
            });
            definitions.last_mut().expect("just pushed")
        }
    }

    /// An enabled `openrouter` definition with an ordered model list.
    fn openrouter_def<'a>(
        c: &'a mut Config,
        models: &[&str],
        priority: u32,
    ) -> &'a mut crate::config::ProviderDefinition {
        let def = provider_mut(
            c,
            "openrouter",
            BackendKind::OpenaiCompat,
            "https://openrouter.ai/api/v1",
        );
        def.api_key_env = Some("OPENROUTER_API_KEY".into());
        def.priority = priority;
        def.models = models.iter().map(|m| (*m).to_owned()).collect();
        def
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

    #[test]
    fn provider_priority_covers_profile_pinned_and_fallback_variants() {
        let mut config = cfg();
        provider_mut(&mut config, "openai", BackendKind::Openai, "").priority = 11;
        provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").priority = 12;
        provider_mut(&mut config, "mistral", BackendKind::Mistral, "").priority = 13;
        let app = App::new(config).unwrap();
        let pinned = Target::Ollama {
            tier: Tier::Local,
            host: "http://127.0.0.1:11434".into(),
            model: "pinned".into(),
        };
        let cases = [
            (
                Step::ProfileProvider {
                    provider: ProfileProvider::Openai,
                    model: "m".into(),
                },
                11,
            ),
            (
                Step::ProfileProvider {
                    provider: ProfileProvider::Anthropic,
                    model: "m".into(),
                },
                12,
            ),
            (
                Step::ProfileProvider {
                    provider: ProfileProvider::Mistral,
                    model: "m".into(),
                },
                13,
            ),
            (Step::Pinned(pinned), 100),
        ];
        for (step, expected) in cases {
            assert_eq!(step_provider_priority(&app.cfg, &step), expected);
        }

        let mut config = cfg();
        let fallback = config
            .cloud
            .as_mut()
            .unwrap()
            .quota_fallback
            .as_mut()
            .unwrap();
        fallback.backend = BackendKind::OpenaiCompat;
        fallback.base_url = "https://api.cortecs.ai/v1".into();
        provider_mut(
            &mut config,
            "cortecs",
            BackendKind::OpenaiCompat,
            "https://api.cortecs.ai/v1",
        )
        .priority = 3;
        let app = App::new(config).unwrap();
        assert_eq!(
            step_provider_priority(&app.cfg, &Step::QuotaFallback { model: "m".into() }),
            3
        );
    }

    #[tokio::test]
    async fn openai_and_mistral_tier_adapters_stream_from_their_native_dispatches() {
        let response = concat!(
            "data: ",
            r#"{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#,
            "\n\ndata: [DONE]\n\n"
        );
        for (backend, model) in [
            (BackendKind::Openai, "openai-model"),
            (BackendKind::Mistral, "mistral-model"),
        ] {
            let (base, server) = mock_http(vec![(200, "text/event-stream", response.into())]);
            let mut config = cfg();
            let cloud = config
                .tiers
                .iter_mut()
                .find(|tier| tier.name == Tier::Cloud)
                .unwrap();
            cloud.backend = backend;
            cloud.base_url = Some(format!("{base}/v1"));
            cloud.api_key = Some("test-key".into());
            cloud.api_key_env = None;
            cloud.models = vec![model.into()];
            let app = App::new(config).unwrap();
            let started = app
                .walk(
                    vec![Step::Tier {
                        tier: Tier::Cloud,
                        models: Some(vec![model.into()]),
                    }],
                    &Conversation::default(),
                    &CallOpts::default(),
                )
                .await
                .expect("the selected native adapter should start");
            assert_eq!(started.target.model(), model);
            assert!(matches!(&started.first, Event::Text(text) if text == "ok"));
            let requests = server.join().unwrap();
            assert_eq!(requests.len(), 1);
            assert_eq!(requests[0].0, "/v1/chat/completions");
            assert_eq!(requests[0].1["model"], model);
        }
    }

    #[tokio::test]
    async fn tier_provider_host_and_whitelist_gates_return_no_candidates() {
        let host = "http://127.0.0.1:1";
        let mut config = ollama_config(host, r#"["blocked"]"#, None, true);
        provider_mut(
            &mut config,
            "openai_compat",
            BackendKind::OpenaiCompat,
            &format!("{host}/v1"),
        )
        .enabled = false;
        let app = App::new(config.clone()).unwrap();
        assert!(
            app.try_tier(
                Tier::Cloud,
                None,
                &Conversation::default(),
                &CallOpts::default(),
                &HashSet::new(),
            )
            .await
            .is_empty()
        );

        provider_mut(
            &mut config,
            "openai_compat",
            BackendKind::OpenaiCompat,
            &format!("{host}/v1"),
        )
        .models = vec!["allowed-only".into()];
        let app = App::new(config).unwrap();
        assert!(
            app.try_tier(
                Tier::Cloud,
                None,
                &Conversation::default(),
                &CallOpts::default(),
                &HashSet::new(),
            )
            .await
            .is_empty()
        );

        let mut config = cfg();
        let cloud = config
            .tiers
            .iter_mut()
            .find(|tier| tier.name == Tier::Cloud)
            .unwrap();
        cloud.backend = BackendKind::OpenaiCompat;
        cloud.base_url = Some("https://api.cortecs.invalid/v1".into());
        provider_mut(
            &mut config,
            "cortecs",
            BackendKind::OpenaiCompat,
            "https://api.cortecs.invalid/v1",
        )
        .enabled = false;
        let app = App::new(config).unwrap();
        assert!(
            app.try_tier(
                Tier::Cloud,
                None,
                &Conversation::default(),
                &CallOpts::default(),
                &HashSet::new(),
            )
            .await
            .is_empty()
        );

        let app = App::new(ollama_config(host, r#"["blocked"]"#, None, false)).unwrap();
        app.health
            .store_tags(host, Ok(vec!["installed:latest".into()]));
        let outcomes = app
            .try_tier(
                Tier::Local,
                None,
                &Conversation::default(),
                &CallOpts::default(),
                &HashSet::new(),
            )
            .await;
        assert!(matches!(
            outcomes.as_slice(),
            [(_, Try::Skip { why, unavailable: true })] if why.contains("none of [\"blocked\"]")
        ));
    }

    #[tokio::test]
    async fn provider_whitelists_skip_openrouter_quota_and_profile_steps() {
        let mut config = cfg();
        openrouter_def(&mut config, &["router-model"], 100).api_key_env =
            Some("OPENROUTER_API_KEY".into());
        let (base_url, server) = mock_http(vec![(
            429,
            "application/json",
            r#"{"error":{"message":"quota exceeded","type":"insufficient_quota"}}"#.into(),
        )]);
        let cloud = config
            .tiers
            .iter_mut()
            .find(|tier| tier.name == Tier::Cloud)
            .unwrap();
        cloud.base_url = Some(format!("{base_url}/v1"));
        cloud.api_key = Some("test-key".into());
        cloud.api_key_env = None;
        openrouter_def(&mut config, &["router-model"], 100).enabled = false;
        provider_mut(
            &mut config,
            "openai_compat",
            BackendKind::OpenaiCompat,
            "https://api.cortecs.ai/v1",
        )
        .enabled = false;
        provider_mut(&mut config, "gemini", BackendKind::Gemini, "").enabled = false;
        provider_mut(&mut config, "openai", BackendKind::Openai, "").enabled = true;

        provider_mut(
            &mut config,
            "openai_compat",
            BackendKind::OpenaiCompat,
            "https://api.cortecs.ai/v1",
        )
        .models = vec!["other".into()];
        provider_mut(&mut config, "gemini", BackendKind::Gemini, "").models = vec!["other".into()];
        provider_mut(&mut config, "mistral", BackendKind::Mistral, "").models =
            vec!["other".into()];
        provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").models =
            vec!["other".into()];
        let app = App::new(config).unwrap();
        let failure = app
            .walk(
                vec![
                    Step::Tier {
                        tier: Tier::Cloud,
                        models: None,
                    },
                    Step::OpenRouter {
                        model: "router-model".into(),
                    },
                    Step::QuotaOpenaiFallback {
                        model: "fallback-model".into(),
                    },
                    Step::QuotaFallback {
                        model: "gemini-model".into(),
                    },
                    Step::ProfileProvider {
                        provider: ProfileProvider::Openai,
                        model: "openai-model".into(),
                    },
                    Step::ProfileProvider {
                        provider: ProfileProvider::Mistral,
                        model: "mistral-model".into(),
                    },
                ],
                &Conversation::default(),
                &CallOpts::default(),
            )
            .await;
        let failure = match failure {
            Err(failure) => failure,
            Ok(_) => panic!("all steps should be skipped"),
        };
        assert!(
            failure
                .attempts
                .iter()
                .any(|attempt| attempt.contains("OpenRouter model"))
        );
        assert!(
            failure
                .attempts
                .iter()
                .any(|attempt| attempt.contains("fallback-model"))
        );
        assert!(
            failure
                .attempts
                .iter()
                .any(|attempt| attempt.contains("gemini-model"))
        );
        assert!(
            failure
                .attempts
                .iter()
                .any(|attempt| attempt.contains("openai-model"))
        );
        assert!(
            failure
                .attempts
                .iter()
                .any(|attempt| attempt.contains("mistral-model"))
        );
        let requests = server.join().unwrap();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].0, "/v1/chat/completions");
    }

    #[tokio::test]
    async fn direct_compat_calls_honor_a_disabled_provider_host() {
        let mut config = cfg();
        let fallback = config
            .cloud
            .as_mut()
            .unwrap()
            .quota_fallback
            .as_mut()
            .unwrap();
        fallback.backend = BackendKind::OpenaiCompat;
        fallback.base_url = "https://api.cortecs.invalid/v1".into();
        fallback.api_key = Some("test-key".into());
        fallback.api_key_env = None;
        provider_mut(
            &mut config,
            "cortecs",
            BackendKind::OpenaiCompat,
            "https://api.cortecs.invalid/v1",
        )
        .enabled = false;
        let app = App::new(config).unwrap();
        let target = Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: true,
            provider: "api.cortecs.invalid".into(),
            model: "model".into(),
        };
        assert!(matches!(
            app.call_target(&target, &Conversation::default(), &CallOpts::default()).await,
            Try::Skip { why, unavailable: true } if why.contains("provider api.cortecs.invalid is disabled")
        ));
    }

    #[test]
    fn cycle_mode_rejects_a_configuration_with_no_allowed_candidates() {
        let mut config = cfg();
        provider_mut(&mut config, "ollama", BackendKind::Ollama, "").enabled = false;
        if let Some(openrouter) = config
            .provider
            .definition
            .iter_mut()
            .find(|d| d.name == "openrouter")
        {
            openrouter.enabled = false;
        }
        let app = App::new(config).unwrap();
        let error = app
            .chain_for("cycle", &Conversation::default())
            .unwrap_err();
        assert!(
            error.contains("cycle mode requires an enabled Ollama provider or OpenRouter provider")
        );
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
    async fn configured_fallback_runs_after_a_request_rejection() {
        let stream = concat!(
            "data: ",
            r#"{"choices":[{"delta":{"content":"fallback answered"},"index":0}]}"#,
            "\n\ndata: [DONE]\n\n"
        );
        let (base, server) = mock_http(vec![
            (
                400,
                "application/json",
                r#"{"error":{"message":"request rejected"}}"#.into(),
            ),
            (200, "text/event-stream", stream.into()),
        ]);
        let mut config = cfg();
        let cloud = config
            .tiers
            .iter_mut()
            .find(|tier| tier.name == Tier::Cloud)
            .unwrap();
        cloud.base_url = Some(format!("{base}/v1"));
        cloud.api_key = Some("test-key".into());
        cloud.api_key_env = None;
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
        fallback.models = vec!["fallback-model".into()];

        let app = App::new(config).unwrap();
        let started = app
            .walk(
                vec![
                    Step::Tier {
                        tier: Tier::Cloud,
                        models: None,
                    },
                    Step::QuotaFallback {
                        model: "fallback-model".into(),
                    },
                ],
                &Conversation::default(),
                &CallOpts::default(),
            )
            .await
            .expect("a configured fallback should run after any primary failure");
        assert_eq!(started.target.model(), "fallback-model");
        let requests = server.join().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].1["model"], "gpt-6-luna");
        assert_eq!(requests[1].1["model"], "fallback-model");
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

    #[tokio::test]
    async fn ollama_stops_after_an_unreachable_installed_model() {
        let host = "http://127.0.0.1:1";
        let app = App::new(ollama_config(host, "[]", None, false)).unwrap();
        cache_ollama_state(&app, host, &["alpha:latest", "beta:latest"]);

        let outcomes = app
            .try_tier(
                Tier::Local,
                None,
                &Conversation::default(),
                &CallOpts::default(),
                &HashSet::new(),
            )
            .await;
        let models: Vec<_> = outcomes
            .iter()
            .filter_map(|(target, _)| target.as_ref().map(Target::model))
            .collect();
        assert_eq!(models, ["alpha:latest"]);
        assert!(matches!(
            outcomes.first().map(|(_, outcome)| outcome),
            Some(Try::Failed(BackendError::Unreachable(_)))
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
                Step::Provider { name, .. } => name.clone(),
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
        let (endpoint, label) = app
            .profile_endpoint(ProfileProvider::Openai)
            .expect("the built-in OpenAI profile endpoint is available");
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
        let (endpoint, label) = app
            .profile_endpoint(ProfileProvider::Anthropic)
            .expect("the configured Anthropic endpoint is available");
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
        let (official, _) = app
            .profile_endpoint(ProfileProvider::Openai)
            .expect("the built-in OpenAI profile endpoint is available");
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
        let (custom, _) = app
            .profile_endpoint(ProfileProvider::Openai)
            .expect("the configured OpenAI profile endpoint is available");
        assert_eq!(custom.dialect, Dialect::Generic);
    }

    #[test]
    fn openrouter_models_are_tried_in_order_before_the_cloud_tier() {
        let mut c = cfg();
        openrouter_def(&mut c, &["openrouter/free", "~z-ai/glm-flash-latest"], 100);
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

    #[tokio::test]
    async fn loop_fallback_advances_after_current_model_in_configured_order() {
        let mut config = cfg();
        openrouter_def(&mut config, &["first", "active", "last"], 10);
        let secondary = provider_mut(
            &mut config,
            "cortecs",
            BackendKind::OpenaiCompat,
            "https://api.cortecs.invalid/v1",
        );
        secondary.priority = 20;
        secondary.models = vec!["secondary-model".into()];
        let app = App::new(config).unwrap();
        let steps = auto_chain(&app.cfg, Tier::Cloud, Restrict::None);
        let active = app
            .openrouter_target("active".into())
            .expect("the test config defines OpenRouter")
            .0;

        let advanced = app.advance_chain_after_target(steps, &active).await;
        let remaining_openrouter: Vec<_> = advanced
            .iter()
            .filter_map(|step| match step {
                Step::OpenRouter { model } => Some(model.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(remaining_openrouter, ["last"]);
        assert!(advanced.iter().any(|step| matches!(
            step,
            Step::Provider { name, model }
                if name == "cortecs" && model == "secondary-model"
        )));
    }

    #[tokio::test]
    async fn loop_fallback_never_restarts_chain_when_active_target_is_missing() {
        let mut config = cfg();
        openrouter_def(&mut config, &["first", "last"], 10);
        let app = App::new(config).unwrap();
        let steps = auto_chain(&app.cfg, Tier::Cloud, Restrict::None);
        let unknown = app
            .openrouter_target("not-in-chain".into())
            .expect("the test config defines OpenRouter")
            .0;

        assert!(
            app.advance_chain_after_target(steps, &unknown)
                .await
                .is_empty()
        );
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
        provider_mut(&mut c, "openai", BackendKind::Openai, "").priority = 10;
        provider_mut(&mut c, "ollama", BackendKind::Ollama, "").priority = 20;
        provider_mut(&mut c, "anthropic", BackendKind::Anthropic, "").priority = 1;
        openrouter_def(&mut c, &["openrouter/free"], 5);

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
    fn provider_only_ollama_definition_routes_hosts_and_models() {
        let mut config = Config::from_toml_str(CYCLE_EXAMPLE).unwrap();
        config
            .provider
            .definition
            .iter_mut()
            .find(|provider| provider.name == "ollama")
            .unwrap()
            .enabled = true;
        assert!(config.tier(Tier::Local).is_none());
        assert!(
            auto_chain(&config, Tier::Local, Restrict::LanOnly).contains(&Step::Tier {
                tier: Tier::Local,
                models: None,
            })
        );

        let app = App::new(config).unwrap();
        assert_eq!(
            app.chain_for("ollama.sample", &Conversation::default())
                .unwrap()
                .steps,
            vec![Step::Tier {
                tier: Tier::Local,
                models: Some(vec!["sample".into()]),
            }]
        );
    }

    #[test]
    fn provider_aliases_select_the_configured_provider_without_ambiguous_bare_models() {
        let mut config = cfg();
        let openrouter = provider_mut(&mut config, "openrouter", BackendKind::OpenaiCompat, "");
        openrouter.models = vec!["openai/gpt-6-luna".into()];
        openrouter
            .aliases
            .insert("luna".into(), "openai/gpt-6-luna".into());

        let anthropic = provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "");
        anthropic.models = vec!["claude-haiku-5-5".into()];
        anthropic
            .aliases
            .insert("luna".into(), "claude-haiku-5-5".into());

        let app = App::new(config).unwrap();
        let conv = Conversation::default();
        assert_eq!(
            app.chain_for("openrouter.luna", &conv).unwrap().steps,
            vec![Step::Provider {
                name: "openrouter".into(),
                model: "openai/gpt-6-luna".into(),
            }]
        );
        assert_eq!(
            app.chain_for("anthropic.luna", &conv).unwrap().steps,
            vec![Step::Provider {
                name: "anthropic".into(),
                model: "claude-haiku-5-5".into(),
            }]
        );
        assert!(
            app.chain_for("gpt-6-luna", &conv)
                .unwrap_err()
                .contains("unknown model")
        );
        let (target, endpoint) = app.provider_target(
            app.cfg.provider("anthropic").unwrap(),
            "claude-haiku-5-5".into(),
        );
        assert_eq!(target.model(), "claude-haiku-5-5");
        assert_eq!(endpoint.base_url, "https://api.anthropic.com/v1");
        assert_eq!(endpoint.key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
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
        let openrouter = openrouter_def(&mut c, &["openrouter/free"], 100);
        openrouter.num_ctx = Some(4096);
        openrouter.effort = Some("high".into());
        openrouter.max_tokens = Some(512);
        let app = App::new(c).unwrap();
        let (target, endpoint) = app
            .openrouter_target("openrouter/free".into())
            .expect("the test config defines OpenRouter");
        assert_eq!(target.model(), "openrouter/free");
        assert_eq!(endpoint.base_url, "https://openrouter.ai/api/v1");
        assert_eq!(endpoint.key_env.as_deref(), Some("OPENROUTER_API_KEY"));
        assert_eq!(endpoint.native.effort.as_deref(), Some("high"));
        assert_eq!(endpoint.native.max_tokens, Some(512));
        assert_eq!(endpoint.num_ctx, Some(4096));
    }

    #[test]
    fn configured_compatible_provider_routes_without_a_tier() {
        let mut config = cfg();
        let definition = provider_mut(
            &mut config,
            "nebius",
            BackendKind::OpenaiCompat,
            "https://api.studio.nebius.com/v1/",
        );
        definition.models = vec!["nebius-model".into()];
        definition.api_key_env = Some("NEBIUS_API_KEY".into());
        definition.priority = 15;

        let steps = auto_chain(&config, Tier::Cloud, Restrict::None);
        assert!(steps.contains(&Step::Provider {
            name: "nebius".into(),
            model: "nebius-model".into(),
        }));
        let app = App::new(config).unwrap();
        let definition = app.cfg.provider("nebius").unwrap();
        let (target, endpoint) = app.provider_target(definition, "nebius-model".into());
        assert_eq!(target.model(), "nebius-model");
        assert_eq!(endpoint.kind, BackendKind::OpenaiCompat);
        assert_eq!(endpoint.base_url, "https://api.studio.nebius.com/v1/");
        assert_eq!(endpoint.key_env.as_deref(), Some("NEBIUS_API_KEY"));
    }

    #[test]
    fn mistral_profile_provider_uses_the_mistral_endpoint() {
        let app = App::new(cfg()).unwrap();
        let (endpoint, label) = app
            .profile_endpoint(ProfileProvider::Mistral)
            .expect("the built-in Mistral profile endpoint is available");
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
    fn configured_cycle_order_resolves_aliases_and_weights_provider_start() {
        let config = Config::from_toml_str(CYCLE_EXAMPLE).expect("cycle example parses");
        let app = App::new(config).unwrap();
        let conv = Conversation::default();

        let expected_ollama_first = [
            ("ollama", "all-installed"),
            ("openrouter", "openai/gpt-6-luna"),
            ("openrouter", "anthropic/claude-haiku-5.5"),
            ("openrouter", "google/gemini-4-hydrogen"),
            ("openrouter", "mistralai/mistral-large-4-0"),
        ];
        let expected_openrouter_first = [
            ("openrouter", "openai/gpt-6-luna"),
            ("openrouter", "anthropic/claude-haiku-5.5"),
            ("openrouter", "google/gemini-4-hydrogen"),
            ("openrouter", "mistralai/mistral-large-4-0"),
            ("ollama", "all-installed"),
        ];

        for expected_order in [
            expected_openrouter_first,
            expected_openrouter_first,
            expected_ollama_first,
        ] {
            let decision = app.chain_for("cycle", &conv).unwrap();
            let models: Vec<(&str, &str)> = decision
                .steps
                .iter()
                .map(|step| match step {
                    Step::Tier {
                        tier: Tier::Local,
                        models: None,
                    } => ("ollama", "all-installed"),
                    Step::OpenRouter { model } => ("openrouter", model.as_str()),
                    other => panic!("unexpected cycle step: {other:?}"),
                })
                .collect();
            assert_eq!(models, expected_order);
        }
    }

    #[test]
    fn configured_cycle_order_is_provider_agnostic_and_reorders_loops_by_priority() {
        let mut config = Config::from_toml_str(CYCLE_EXAMPLE).unwrap();
        provider_mut(&mut config, "ollama", BackendKind::Ollama, "").enabled = false;
        provider_mut(&mut config, "openai", BackendKind::Openai, "").enabled = true;
        provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").enabled = true;
        provider_mut(&mut config, "openai", BackendKind::Openai, "").priority = 20;
        provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").priority = 10;
        config.global.cycling_models_order = [
            "openai.gpt-6-luna".into(),
            "anthropic.haiku".into(),
            "openai.gpt-6-luna".into(),
        ]
        .into();
        let app = App::new(config).unwrap();
        let expected = [
            [("openai", "gpt-6-luna"), ("anthropic", "claude-haiku-5-5")],
            [("anthropic", "claude-haiku-5-5"), ("openai", "gpt-6-luna")],
            [("openai", "gpt-6-luna"), ("anthropic", "claude-haiku-5-5")],
        ];
        for expected_order in expected {
            let decision = app.chain_for("cycle", &Conversation::default()).unwrap();
            let models: Vec<(&str, &str)> = decision
                .steps
                .iter()
                .map(|step| match step {
                    Step::Provider { name, model } => (name.as_str(), model.as_str()),
                    other => panic!("unexpected cycle step: {other:?}"),
                })
                .collect();
            assert_eq!(models, expected_order);
        }
        let loop_decision = app.cycle_decision(true).unwrap();
        let loop_order: Vec<&str> = loop_decision
            .steps
            .iter()
            .map(|step| match step {
                Step::Provider { name, .. } => name.as_str(),
                other => panic!("unexpected cycle step: {other:?}"),
            })
            .collect();
        assert_eq!(loop_order, ["anthropic", "openai"]);
    }

    #[test]
    fn interleaved_cycle_selectors_are_grouped_by_provider() {
        let mut config = Config::from_toml_str(CYCLE_EXAMPLE).unwrap();
        provider_mut(&mut config, "ollama", BackendKind::Ollama, "").enabled = false;
        provider_mut(&mut config, "openai", BackendKind::Openai, "").enabled = true;
        config.global.cycling_models_order = [
            "openrouter.luna".into(),
            "openai.gpt-6-luna".into(),
            "openrouter.haiku".into(),
        ]
        .into();
        let app = App::new(config).unwrap();
        let steps = app
            .chain_for("cycle", &Conversation::default())
            .unwrap()
            .steps;
        let providers: Vec<(&str, &str)> = steps
            .iter()
            .map(|step| match step {
                Step::OpenRouter { model } => ("openrouter", model.as_str()),
                Step::Provider { name, model } => (name.as_str(), model.as_str()),
                other => panic!("unexpected cycle step: {other:?}"),
            })
            .collect();
        assert_eq!(
            providers,
            [
                ("openrouter", "openai/gpt-6-luna"),
                ("openrouter", "anthropic/claude-haiku-5.5"),
                ("openai", "gpt-6-luna"),
            ]
        );
    }

    #[test]
    fn cycle_mode_round_robins_across_ollama_and_openrouter_provider_groups() {
        let mut c = cfg();
        openrouter_def(
            &mut c,
            &[
                "openrouter/free",
                "~z-ai/glm-flash-latest",
                "openai/gpt-6-luna",
                "anthropic/claude-haiku-5.5",
            ],
            100,
        );
        let app = App::new(c).unwrap();
        let conv = Conversation::default();

        let local_first = [
            ("local", "all-installed"),
            ("openrouter", "openrouter/free"),
            ("openrouter", "~z-ai/glm-flash-latest"),
            ("openrouter", "openai/gpt-6-luna"),
            ("openrouter", "anthropic/claude-haiku-5.5"),
        ];
        let openrouter_first = [
            ("openrouter", "openrouter/free"),
            ("openrouter", "~z-ai/glm-flash-latest"),
            ("openrouter", "openai/gpt-6-luna"),
            ("openrouter", "anthropic/claude-haiku-5.5"),
            ("local", "all-installed"),
        ];
        for expected in [local_first, openrouter_first, local_first, openrouter_first] {
            let d = app.chain_for("cycle", &conv).unwrap();
            let got: Vec<(&str, &str)> = d
                .steps
                .iter()
                .map(|s| match s {
                    Step::Tier { tier, models } => (
                        tier.as_str(),
                        models.as_deref().map_or("all-installed", |m| m[0].as_str()),
                    ),
                    Step::OpenRouter { model } => ("openrouter", model.as_str()),
                    Step::Provider { name, model } => (name.as_str(), model.as_str()),
                    other => panic!("unexpected step in cycle mode: {other:?}"),
                })
                .collect();
            assert_eq!(got, expected);
        }
    }

    #[tokio::test]
    async fn an_unreachable_cycle_provider_skips_its_remaining_models() {
        let mut config = Config::from_toml_str(CYCLE_EXAMPLE).unwrap();
        let openrouter = provider_mut(
            &mut config,
            "openrouter",
            BackendKind::OpenaiCompat,
            "http://127.0.0.1:1/v1",
        );
        openrouter.base_url = Some("http://127.0.0.1:1/v1".into());
        openrouter.api_key = Some("test-key".into());
        let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
        openai.enabled = true;
        openai.api_key_env = Some("AI_ROUTER_CYCLE_TEST_MISSING_KEY".into());
        let app = App::new(config).unwrap();
        let Err(failure) = app
            .walk_cycle(
                vec![
                    Step::OpenRouter {
                        model: "first".into(),
                    },
                    Step::OpenRouter {
                        model: "second".into(),
                    },
                    Step::Provider {
                        name: "openai".into(),
                        model: "gpt-6-luna".into(),
                    },
                ],
                &Conversation::default(),
                &CallOpts::default(),
            )
            .await
        else {
            panic!("all test endpoints should fail without an upstream call");
        };

        assert_eq!(failure.attempts.len(), 3, "{failure:?}");
        assert!(failure.attempts[0].contains("first"), "{failure:?}");
        assert!(
            failure.attempts[1].contains("skipped after it was unavailable"),
            "{failure:?}"
        );
        assert!(failure.attempts[2].contains("no API key"), "{failure:?}");
    }

    #[tokio::test]
    async fn cycle_loop_fallback_uses_provider_priority_then_configured_model_order() {
        let mut config = cfg();
        provider_mut(&mut config, "ollama", BackendKind::Ollama, "").priority = 30;
        openrouter_def(&mut config, &["first", "active", "last"], 10);
        let app = App::new(config).unwrap();
        let mut conv = Conversation::default();
        conv.messages.push(Message::text(Role::User, "inspect"));
        let call = |id: &str| crate::ir::ToolCall {
            id: id.into(),
            name: "read_file".into(),
            arguments: r#"{"path":"a"}"#.into(),
        };
        let mut first = Message::text(Role::Assistant, "");
        first.tool_calls.push(call("call-1"));
        conv.messages.push(first);
        conv.messages.push(Message::text(Role::Tool, "result"));
        let mut repeated = Message::text(Role::Assistant, "");
        repeated.tool_calls.push(call("call-2"));
        conv.messages.push(repeated);
        conv.messages.push(Message::text(Role::Tool, "result"));

        let decision = app.chain_for("cycle", &conv).unwrap();
        assert!(decision.reason.contains("provider priority"));
        assert!(
            matches!(decision.steps.first(), Some(Step::OpenRouter { model }) if model == "first")
        );
        let active = app
            .openrouter_target("active".into())
            .expect("the test config defines OpenRouter")
            .0;
        let advanced = app
            .advance_chain_after_target(decision.steps, &active)
            .await;
        assert!(matches!(advanced.first(), Some(Step::OpenRouter { model }) if model == "last"));
        assert!(matches!(
            advanced.get(1),
            Some(Step::Tier {
                tier: Tier::Local,
                ..
            })
        ));
    }

    #[tokio::test]
    async fn a_cloud_target_without_an_endpoint_is_skipped_without_panicking() {
        let mut config = cfg();
        config.tiers.retain(|tier| tier.name != Tier::Cloud);
        let app = App::new(config).unwrap();
        let target = Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: "missing.example".into(),
            model: "model".into(),
        };

        let result = app
            .try_target(&target, &Conversation::default(), &CallOpts::default())
            .await;
        assert!(matches!(
            result,
            Try::Skip {
                unavailable: true,
                ..
            }
        ));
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
        let r = start(Duration::from_secs(5), |_| true, async { Ok(empty) }).await;
        let e = r.err().expect("an empty stream is not a success");
        assert_eq!(e.to_string(), "stream error: empty response");
    }

    #[tokio::test]
    async fn start_does_not_count_reasoning_as_an_answer() {
        let thinking: EventStream = Box::pin(
            futures_util::stream::iter(vec![Ok(Event::Reasoning("hmm".into()))])
                .chain(futures_util::stream::pending()),
        );
        let r = start(Duration::from_millis(50), is_answer, async { Ok(thinking) }).await;
        let e = r.err().expect("silent thinking is a stall, not a start");
        assert!(matches!(e, BackendError::Timeout(_)));
    }

    #[tokio::test]
    async fn start_replays_reasoning_before_the_first_answer() {
        let stream: EventStream = Box::pin(futures_util::stream::iter(vec![
            Ok(Event::Reasoning("hmm".into())),
            Ok(Event::Text("hi".into())),
            Ok(Event::Done(crate::openai::FinishReason::Stop)),
        ]));
        let (first, mut rest) = start(Duration::from_secs(5), is_answer, async { Ok(stream) })
            .await
            .unwrap();
        assert!(matches!(first, Event::Reasoning(ref t) if t == "hmm"));
        assert!(matches!(rest.next().await, Some(Ok(Event::Text(t))) if t == "hi"));
        assert!(matches!(rest.next().await, Some(Ok(Event::Done(_)))));
    }

    #[tokio::test]
    async fn start_reports_reasoning_that_ends_without_an_answer() {
        let stream: EventStream = Box::pin(futures_util::stream::iter(vec![Ok(Event::Reasoning(
            "hmm".into(),
        ))]));
        let r = start(Duration::from_secs(5), is_answer, async { Ok(stream) }).await;
        let e = r.err().expect("no answer is not a start");
        assert_eq!(e.to_string(), "stream error: no answer");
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
