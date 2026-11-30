#![deny(clippy::unwrap_used, clippy::expect_used)]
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
    BackendKind, Config, Dialect, LadderProvider, ProfileProvider, PromptCache, QuotaFallback,
    TierConfig,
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
use rand::RngExt;
use router_shared::Tier;
use router_shared::scorer::Scorer;
use serde_json::Value;
use serde_json::json;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A concrete backend + model the router can call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// A model served by an Ollama host.
    Ollama {
        /// Tier assigned to the host.
        tier: Tier,
        /// Base URL of the selected host.
        host: String,
        /// Selected model identifier.
        model: String,
    },
    /// An OpenAI-compatible endpoint reached through provider or legacy tier config.
    Compat {
        /// Tier assigned to the provider.
        tier: Tier,
        /// Whether this target is a quota fallback.
        quota_fallback: bool,
        /// Configured provider identifier.
        provider: String,
        /// Selected model identifier.
        model: String,
    },
}

impl Target {
    /// Returns the stable key used to track this target's circuit breaker.
    #[must_use]
    pub fn breaker_key(&self) -> Cow<'_, str> {
        match self {
            Target::Ollama { host, .. } => Cow::Owned(format!("ollama@{}", strip_scheme(host))),
            Target::Compat { provider, .. } => Cow::Borrowed(provider),
        }
    }

    /// Returns the backend identifier shown in routing results.
    #[must_use]
    pub fn backend_label(&self) -> String {
        self.breaker_key().into_owned()
    }

    /// Returns the display label for this target's routing tier.
    #[must_use]
    pub fn tier_label(&self) -> &'static str {
        match self {
            Target::Compat {
                quota_fallback: true,
                ..
            } => "cloud-fallback",
            Target::Ollama { tier, .. } | Target::Compat { tier, .. } => tier.as_str(),
        }
    }

    /// Returns the routing tier assigned to this target.
    #[must_use]
    pub fn tier(&self) -> Tier {
        match self {
            Target::Ollama { tier, .. } | Target::Compat { tier, .. } => *tier,
        }
    }

    /// Returns this target's model identifier.
    #[must_use]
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

fn endpoint_scheme(url: &str) -> &'static str {
    match url.split_once("://") {
        Some((scheme, _)) if scheme.eq_ignore_ascii_case("http") => "http",
        _ => "https",
    }
}

fn with_http_scheme(url: &str, default_scheme: &str) -> String {
    if let Some((scheme, rest)) = url.split_once("://")
        && (scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
    {
        return format!("{}://{rest}", scheme.to_ascii_lowercase());
    }
    format!("{default_scheme}://{}", strip_scheme(url))
}

/// The chain for one request and why it was chosen.
#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    /// Ordered candidates for the request.
    pub steps: Vec<Step>,
    /// Explanation of the chain selection.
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
        /// Tier to resolve.
        tier: Tier,
        /// Candidate models overriding the configured list when present.
        models: Option<Vec<String>>,
    },
    /// OpenAI-compatible fallback from legacy cloud-tier configuration.
    QuotaOpenaiFallback {
        /// Candidate model identifier.
        model: String,
    },
    /// One model of the OpenRouter provider definition.
    OpenRouter {
        /// Candidate model identifier.
        model: String,
    },
    /// A model from another configured OpenAI-compatible provider definition.
    Provider {
        /// Configured provider name.
        name: String,
        /// Candidate model identifier.
        model: String,
    },
    /// Secondary provider from legacy cloud-fallback configuration, unless the chain
    /// has no cloud step (explicit `gemini/...`).
    QuotaFallback {
        /// Candidate model identifier.
        model: String,
    },
    /// A built-in provider model, independent of legacy cloud-tier configuration.
    ProfileProvider {
        /// Built-in provider to use.
        provider: ProfileProvider,
        /// Candidate model identifier.
        model: String,
    },
}

/// Network scope permitted while constructing an automatic routing chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Restrict {
    /// Allow candidates from any configured network scope.
    None,
    /// Limit candidates to local-network providers.
    LanOnly,
    /// Prefer cloud candidates before lower tiers.
    CloudFirst,
}

/// Builds an auto chain by taking a priority-weighted random permutation of each
/// eligible tier group. Lower tiers remain degradation candidates.
#[must_use]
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
        let tier_config = cfg.tier(t);
        let ollama_provider = (t == Tier::Local).then(|| cfg.provider("ollama")).flatten();
        let models = tier_config
            .map(|tc| tc.models.as_slice())
            .or_else(|| ollama_provider.map(|provider| provider.models.as_slice()))
            .unwrap_or_default();
        let backend = tier_config
            .map(|tc| tc.backend)
            .or_else(|| ollama_provider.map(|provider| provider.backend))
            .unwrap_or(BackendKind::Ollama);
        let allowed: Vec<String> = models
            .iter()
            .filter(|m| cfg.model_allowed_for(backend, m))
            .cloned()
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
    let floor = if min == Tier::Remote && !configured(Tier::Remote) {
        Tier::Local
    } else {
        min
    };
    let mut steps = Vec::new();
    match restrict {
        Restrict::LanOnly => {
            let lan_floor = floor.min(Tier::Remote);
            let mut candidates = Vec::new();
            for t in [Tier::Local, Tier::Remote]
                .into_iter()
                .filter(|t| *t >= lan_floor)
            {
                if configured(t) {
                    candidates.push(tier(t));
                }
            }
            if lan_floor == Tier::Remote && configured(Tier::Local) {
                candidates.push(tier(Tier::Local));
            }
            steps.extend(weighted_shuffle_steps(
                cfg,
                individualize_tier_models(candidates),
            ));
        }
        Restrict::CloudFirst | Restrict::None => {
            let cloud_floor = if restrict == Restrict::CloudFirst {
                Tier::Cloud
            } else {
                floor
            };
            let mut preferred = Vec::new();
            let mut quota_fallbacks = Vec::new();
            let mut degraded = Vec::new();
            for t in Tier::ALL.into_iter().filter(|t| *t >= cloud_floor) {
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
                                    && d.backend != BackendKind::Ollama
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
            for t in Tier::ALL.into_iter().rev().filter(|t| *t < cloud_floor) {
                if configured(t) {
                    degraded.push(tier(t));
                }
            }
            preferred.extend(degraded);
            steps.extend(weighted_shuffle_steps(
                cfg,
                individualize_tier_models(preferred),
            ));
            steps.extend(weighted_shuffle_steps(cfg, quota_fallbacks));
        }
    }
    steps
}

fn individualize_tier_models(steps: Vec<Step>) -> Vec<Step> {
    steps
        .into_iter()
        .flat_map(|step| match step {
            Step::Tier {
                tier,
                models: Some(models),
            } => models
                .into_iter()
                .map(|model| Step::Tier {
                    tier,
                    models: Some(vec![model]),
                })
                .collect(),
            other => vec![other],
        })
        .collect()
}

fn weighted_shuffle_steps(cfg: &Config, steps: Vec<Step>) -> Vec<Step> {
    let mut source = rand::rng();
    let mut splitmix_state = source.random::<u64>();
    let mut borrow = 0u64;
    let mut provider_counts = HashMap::new();
    for step in &steps {
        *provider_counts
            .entry(step_provider_key(cfg, step))
            .or_insert(0u32) += 1;
    }
    let mut remaining: Vec<(Step, f64)> = steps
        .into_iter()
        .map(|step| {
            let provider_key = step_provider_key(cfg, &step);
            let priority = step_provider_priority(cfg, &step).max(1);
            let model_count = provider_counts.get(&provider_key).copied().unwrap_or(1);
            let weight = 1.0 / f64::from(priority) / f64::from(model_count);
            (step, weight)
        })
        .collect();
    let mut shuffled = Vec::with_capacity(remaining.len());

    while !remaining.is_empty() {
        let total_weight: f64 = remaining.iter().map(|(_, weight)| weight).sum();
        let mixed = knuth_m_random(&mut source, &mut splitmix_state, &mut borrow);
        // Both values are exact because they fit within f64's 53-bit significand.
        #[allow(clippy::cast_precision_loss)]
        let unit = (mixed >> 11) as f64 / ((1u64 << 53) as f64);
        let mut selected_weight = unit * total_weight;
        let selected = remaining
            .iter()
            .position(|(_, weight)| {
                if selected_weight < *weight {
                    true
                } else {
                    selected_weight -= *weight;
                    false
                }
            })
            .unwrap_or(remaining.len() - 1);
        shuffled.push(remaining.swap_remove(selected).0);
    }
    shuffled
}

/// Combines ChaCha output from the OS-seeded thread RNG with an independent
/// SplitMix64 stream using Knuth's subtract-with-borrow M recurrence.
fn knuth_m_random(source: &mut impl rand::Rng, splitmix_state: &mut u64, borrow: &mut u64) -> u64 {
    let first = source.random::<u64>();
    *splitmix_state = splitmix_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut second = *splitmix_state;
    second = (second ^ (second >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    second = (second ^ (second >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    second ^= second >> 31;

    let (difference, first_borrow) = first.overflowing_sub(second);
    let (mixed, second_borrow) = difference.overflowing_sub(*borrow);
    *borrow = u64::from(first_borrow || second_borrow);
    mixed
}

fn step_provider_key(cfg: &Config, step: &Step) -> String {
    match step {
        Step::Pinned(target) => match target {
            Target::Ollama { .. } => "ollama".into(),
            Target::Compat { provider, .. } => provider.clone(),
        },
        Step::Tier { tier, .. } => cfg.tier(*tier).map_or_else(
            || "ollama".into(),
            |tier_config| tier_config.backend.as_str().to_owned(),
        ),
        Step::OpenRouter { .. } => "openrouter".into(),
        Step::Provider { name, .. } => name.clone(),
        Step::QuotaOpenaiFallback { .. } => cfg
            .cloud
            .as_ref()
            .and_then(|cloud| cloud.openai_fallback.as_ref())
            .map_or_else(
                || "openai_compat".into(),
                |fallback| fallback.base_url.clone(),
            ),
        Step::QuotaFallback { .. } => cfg
            .cloud
            .as_ref()
            .and_then(|cloud| cloud.quota_fallback.as_ref())
            .map_or_else(
                || "quota_fallback".into(),
                |fallback| {
                    if fallback.backend == BackendKind::OpenaiCompat {
                        fallback.base_url.clone()
                    } else {
                        fallback.backend.as_str().to_owned()
                    }
                },
            ),
        Step::ProfileProvider { provider, .. } => format!("profile:{provider:?}"),
    }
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
    /// Sampling and output parameters passed to the backend.
    pub params: Params,
    /// Optional context window limit for the selected backend.
    pub num_ctx: Option<u32>,
    /// Optional backend-specific model lifetime setting.
    pub keep_alive: Option<String>,
    /// Optional reasoning effort requested from the model.
    pub effort: Option<String>,
    /// Whether the call may include conversation tools.
    pub with_tools: bool,
}

/// A backend response stream after its first event has arrived.
pub struct Started {
    /// Backend and model that started the response.
    pub target: Target,
    /// First event received from the backend.
    pub first: Event,
    /// Remaining events from the backend.
    pub rest: EventStream,
    /// What was tried before this target, for the reason header.
    pub skipped: Vec<String>,
    /// Replayed from the response cache: `target` did not run.
    pub cached: bool,
}

impl Started {
    /// The backend label, marked when the answer came from the cache.
    #[must_use]
    pub fn who(&self) -> String {
        let label = self.target.backend_label();
        if self.cached {
            format!("{label} (cache hit)")
        } else {
            label
        }
    }
}

/// Details collected when no candidate starts responding.
#[derive(Debug)]
pub struct RouteFailure {
    /// Candidate outcomes in routing order.
    pub attempts: Vec<String>,
    /// The last real backend error, if any (decides the HTTP status).
    pub last_error: Option<BackendError>,
    cycle_exhausted: bool,
}

impl RouteFailure {
    /// Formats the failure details for an API response.
    #[must_use]
    pub fn message(&self) -> String {
        if self.cycle_exhausted && !self.attempts.is_empty() {
            format!(
                "cycle exhausted after one full circle: all model candidates failed or were unavailable: {}",
                self.attempts.join("; ")
            )
        } else if self.attempts.is_empty() {
            "no backend is configured for this request".into()
        } else {
            format!(
                "no backend could serve the request: {}",
                self.attempts.join("; ")
            )
        }
    }
}

struct StartedResponse {
    first: Event,
    rest: EventStream,
    skipped: Vec<String>,
    cached: bool,
}

enum Try {
    Started(StartedResponse),
    /// Not attempted. `unavailable` distinguishes skipped work from a backend error.
    Skip {
        why: String,
        unavailable: bool,
    },
    Failed(BackendError),
}

/// Stores recently successful targets to keep related requests on one backend.
pub struct Sticky {
    ttl: Duration,
    map: Mutex<HashMap<u64, (Instant, Target)>>,
}

impl Sticky {
    /// Creates an empty target map with the supplied entry lifetime.
    #[must_use]
    pub fn new(ttl: Duration) -> Self {
        Sticky {
            ttl,
            map: Mutex::new(HashMap::new()),
        }
    }

    /// Returns an unexpired target associated with the request key, if any.
    pub fn get(&self, key: u64) -> Option<Target> {
        let m = lock(&self.map);
        m.get(&key)
            .filter(|(at, _)| at.elapsed() < self.ttl)
            .map(|(_, t)| t.clone())
    }

    /// Associates a target with a request key, refreshing its lifetime.
    pub fn set(&self, key: u64, t: Target) {
        let mut m = lock(&self.map);
        if m.len() > 10_000 {
            let ttl = self.ttl;
            m.retain(|_, (at, _)| at.elapsed() < ttl);
        }
        m.insert(key, (Instant::now(), t));
    }
}

/// Shared application state for routing and serving requests.
pub struct App {
    /// Validated router configuration.
    pub cfg: Config,
    /// HTTP client that bypasses environment proxies for LAN requests.
    pub lan: reqwest::Client,
    /// HTTP client that follows environment proxy configuration.
    pub cloud: reqwest::Client,
    /// Provider health and circuit-breaker state.
    pub health: Health,
    /// Cached Ollama model catalog.
    pub ollama_catalog: OllamaCatalog,
    /// Recent target assignments for request continuity.
    pub sticky: Sticky,
    /// Routing decisions recorded for diagnostics.
    pub log: DecisionLog,
    /// Picks the minimum tier of `auto` requests.
    pub scorer: Scorer,
    /// Prompt/response cache in front of every model call (`[cache]` in the config).
    pub cache: Option<Arc<ResponseCache>>,
    /// Shared artifact storage used while preparing requests.
    pub artifacts: Arc<Artifacts>,
    cycle_cursor: std::sync::atomic::AtomicUsize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WalkPolicy {
    Standard,
    Auto,
    Cycle,
}

impl WalkPolicy {
    fn check_breaker(self) -> bool {
        self != Self::Cycle
    }

    fn provider_unavailable(self, outcome: &Try) -> bool {
        match outcome {
            Try::Skip { unavailable, .. } => *unavailable,
            Try::Failed(BackendError::Unreachable(_)) => true,
            // A slow model does not establish a provider-wide outage in cycle mode.
            Try::Failed(BackendError::Timeout(_)) => self != Self::Cycle,
            _ => false,
        }
    }
}

struct OllamaHostTry<'a> {
    tier: Tier,
    provider: Option<&'a str>,
    host: &'a str,
    wanted: &'a [&'a str],
    discover_all: bool,
    breaker_was_open: bool,
}

/// Connection settings for one cloud call. Borrows from the config that outlives the
/// request; owned defaults (built-in base URLs, env names) are `Cow`.
struct Endpoint<'a> {
    kind: BackendKind,
    base_url: Cow<'a, str>,
    key_lit: Option<&'a str>,
    key_env: Option<Cow<'a, str>>,
    dialect: Dialect,
    num_ctx: Option<u32>,
    image_models: &'a [String],
    effort: Option<&'a str>,
    thinking_level: Option<&'a str>,
    prompt_cache: PromptCache,
    max_tokens: Option<u32>,
}

/// A cloud call ready to be sent (and sent again for the one retry).
enum Cloud<'a> {
    Compat(Compat, Value),
    Openai(Openai, Value),
    Anthropic(Anthropic, Cow<'a, Conversation>),
    Gemini(Gemini, Cow<'a, Conversation>),
    Mistral(Mistral, Value),
}

impl Cloud<'_> {
    async fn open(&self, model: &str, params: &Params) -> Result<EventStream, BackendError> {
        match self {
            Cloud::Compat(c, body) => c.chat_ref(body).await,
            Cloud::Openai(o, body) => o.chat_ref(body).await,
            Cloud::Anthropic(a, conv) => a.chat(model, conv.as_ref(), params).await,
            Cloud::Gemini(g, conv) => g.chat(model, conv.as_ref(), params).await,
            Cloud::Mistral(m, body) => m.chat_ref(body).await,
        }
    }
}

/// Why the application state could not be built.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AppError {
    /// An HTTP client could not be built.
    #[error("building an HTTP client")]
    Client(#[from] reqwest::Error),
    /// The configured scorer could not be loaded.
    #[error(transparent)]
    Config(#[from] crate::config::ConfigError),
}

/// Why a requested model name could not be turned into a routing chain.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ChainError {
    /// `<provider>.<name>` names neither a model nor an alias of that provider.
    #[error("unknown model or alias `{requested}` for provider `{provider}`")]
    UnknownAlias {
        /// The provider part of the request.
        provider: String,
        /// The model or alias part of the request.
        requested: String,
    },
    /// An Ollama provider has no hosts and there is no local tier to fall back to.
    #[error("provider `{provider}` has no configured Ollama hosts")]
    NoOllamaHosts {
        /// The provider name.
        provider: String,
    },
    /// `anthropic/<model>` was requested without an Anthropic provider.
    #[error("anthropic is not configured (define provider `anthropic`)")]
    AnthropicNotConfigured,
    /// `gemini/<model>` was requested without a Gemini quota fallback.
    #[error("gemini is not configured ([cloud.quota_fallback])")]
    GeminiNotConfigured,
    /// The model name matches no routing mode or explicit form.
    #[error(
        "unknown model `{model}` (try auto, cycle, auto:local, auto:cloud, profile/<name>, <provider>.<model-or-alias>, local/<model>, remote/<model>)"
    )]
    UnknownModel {
        /// The requested model name.
        model: String,
    },
    /// An entry of `cycling_models_order` does not name an enabled model.
    #[error("cycle selector `{selector}` does not resolve to an enabled model")]
    UnresolvedCycleSelector {
        /// The configured selector.
        selector: String,
    },
    /// Cycle mode found no enabled model to rotate through.
    #[error("cycle mode has no enabled configured models")]
    NoCycleModels,
}

fn build_clients(
    lan: impl FnOnce() -> reqwest::Result<reqwest::Client>,
    cloud: impl FnOnce() -> reqwest::Result<reqwest::Client>,
) -> reqwest::Result<(reqwest::Client, reqwest::Client)> {
    Ok((lan()?, cloud()?))
}

fn quota_fallback_endpoint(fallback: &QuotaFallback) -> Endpoint<'_> {
    Endpoint {
        kind: fallback.backend,
        base_url: Cow::Borrowed(&fallback.base_url),
        key_lit: fallback.api_key.as_deref(),
        key_env: fallback.api_key_env.as_deref().map(Cow::Borrowed),
        dialect: fallback.dialect,
        num_ctx: fallback.num_ctx,
        image_models: &fallback.image_models,
        effort: fallback.effort.as_deref(),
        thinking_level: fallback.thinking_level.as_deref(),
        prompt_cache: fallback.prompt_cache,
        max_tokens: fallback.max_tokens,
    }
}

fn exceeds_context(estimated_tokens: usize, num_ctx: u32) -> bool {
    // Estimates beyond u32::MAX exceed every representable context limit.
    u32::try_from(estimated_tokens).map_or(true, |estimate| estimate > num_ctx)
}

impl App {
    /// Initializes shared clients and runtime state from configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if client construction or scorer loading fails.
    pub fn new(cfg: Config) -> Result<App, AppError> {
        Self::with_client_builder(cfg, |connect, read| {
            build_clients(
                || {
                    reqwest::Client::builder()
                        .no_proxy()
                        .connect_timeout(connect)
                        .read_timeout(read)
                        .build()
                },
                || {
                    reqwest::Client::builder()
                        .connect_timeout(connect)
                        .read_timeout(read)
                        .build()
                },
            )
        })
    }

    fn with_client_builder(
        mut cfg: Config,
        client_builder: impl FnOnce(
            Duration,
            Duration,
        ) -> reqwest::Result<(reqwest::Client, reqwest::Client)>,
    ) -> Result<App, AppError> {
        let r = &cfg.router;
        let connect = Duration::from_secs(r.connect_timeout_seconds);
        // The client read timeout must not undercut a provider's own first-event override,
        // or a slow local model is cut off by reqwest before its configured timeout applies.
        let longest_override = cfg
            .provider
            .definition
            .iter()
            .filter_map(|provider| provider.first_event_timeout_seconds)
            .max()
            .unwrap_or(0);
        let read = Duration::from_secs(r.first_event_timeout_seconds.max(longest_override).max(30));
        // The LAN client bypasses environment proxies; the cloud client follows them.
        let (lan, cloud) = client_builder(connect, read)?;
        let log_path = (!r.log_decisions.trim().is_empty())
            .then(|| crate::config::expand_home(&r.log_decisions));
        Ok(App {
            health: Health::new(
                Duration::from_secs(r.breaker_cooldown_seconds),
                Duration::from_secs(r.health_ttl_seconds),
                Duration::from_secs(r.network_probe_ttl_seconds),
            ),
            // One-time startup read, before the server accepts requests.
            ollama_catalog: OllamaCatalog::open(if r.ollama_catalog_path.trim().is_empty() {
                OllamaCatalog::default_path()
            } else {
                crate::config::expand_home(&r.ollama_catalog_path)
            }),
            sticky: Sticky::new(Duration::from_secs(r.sticky_ttl_seconds)),
            log: DecisionLog::new(log_path),
            scorer: cfg.load_scorer()?,
            cache: cfg.cache.take().map(|c| Arc::new(ResponseCache::open(c))),
            artifacts: Arc::new(Artifacts::new(4096)),
            cycle_cursor: std::sync::atomic::AtomicUsize::new(0),
            lan,
            cloud,
            cfg,
        })
    }

    /// Creates an Ollama client using the LAN HTTP settings.
    pub fn ollama(&self, host: &str) -> Ollama {
        Ollama::new(self.lan.clone(), host)
    }

    /// Creates a llama.cpp client using the LAN HTTP settings.
    pub fn llama_cpp(&self, url: &str) -> crate::backends::llama_cpp::LlamaCpp {
        crate::backends::llama_cpp::LlamaCpp::new(self.lan.clone(), url)
    }

    /// Ollama model names from the short-lived health cache or persistent catalog.
    ///
    /// # Errors
    /// Returns the (possibly cached) error of the host's `/api/tags` probe.
    pub async fn ollama_tags(&self, host: &str) -> Result<Arc<[String]>, BackendError> {
        if let Some(r) = self.health.cached_tags(host) {
            return r;
        }
        if let Some(names) = self.ollama_catalog.cached_names(host) {
            self.health.store_tags(host, Ok(Arc::clone(&names)));
            return Ok(names);
        }
        self.refresh_ollama_catalog(host)
            .await
            .map(|(names, _)| names)
    }

    async fn refresh_ollama_catalog(
        &self,
        host: &str,
    ) -> Result<(Arc<[String]>, bool), BackendError> {
        let models = self.ollama(host).model_catalog().await?;
        let (names, changed) = self.ollama_catalog.update(host, models).await;
        if changed {
            self.health.clear_caps_for_host(host);
        }
        self.health.store_tags(host, Ok(Arc::clone(&names)));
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

        let period_seconds = self.cfg.router.ollama_catalog_refresh_seconds;
        if period_seconds == 0 {
            return;
        }
        let period = Duration::from_secs(period_seconds);
        let first_refresh = tokio::time::Instant::now() + period;
        let mut interval = tokio::time::interval_at(first_refresh, period);
        loop {
            interval.tick().await;
            self.refresh_ollama_hosts(&hosts, false).await;
        }
    }

    fn ollama_startup_hosts(&self) -> Vec<(Cow<'_, str>, Arc<[String]>)> {
        if !self.cfg.provider_enabled("ollama") {
            return Vec::new();
        }
        let provider = self.cfg.provider("ollama");
        let provider_hosts = provider.map(|p| p.hosts.as_slice()).unwrap_or_default();
        let provider_models = provider.map(|p| p.models.as_slice()).unwrap_or_default();
        let cycle_models: Vec<String> = self
            .cfg
            .global
            .cycling_models_order
            .iter()
            .filter_map(|selector| self.cfg.resolve_cycle_selector(selector))
            .filter(|(definition, _)| {
                definition.name == "ollama" && definition.backend == BackendKind::Ollama
            })
            .map(|(_, model)| model.into_owned())
            .collect();
        let has_cycle_models = !cycle_models.is_empty();
        let startup_models: Arc<[String]> = if has_cycle_models {
            cycle_models.into()
        } else {
            provider_models.to_vec().into()
        };
        let mut hosts: Vec<(Cow<'_, str>, Arc<[String]>)> = provider_hosts
            .iter()
            .map(|host| (Cow::Borrowed(host.as_str()), Arc::clone(&startup_models)))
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
                let models = if has_cycle_models || tier.models.is_empty() {
                    Arc::clone(&startup_models)
                } else {
                    Arc::from(tier.models.as_slice())
                };
                if let Some((_, existing)) = hosts
                    .iter_mut()
                    .find(|(known, _)| known.as_ref() == host.as_str())
                {
                    if !models.is_empty() {
                        *existing = models;
                    }
                } else {
                    hosts.push((Cow::Borrowed(host.as_str()), models));
                }
            }
        }
        hosts
    }

    async fn refresh_ollama_hosts(&self, hosts: &[(Cow<'_, str>, Arc<[String]>)], startup: bool) {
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
                    for model in installed.iter() {
                        // Probing only fills the capability cache; the answer is not needed here.
                        self.ollama_has_capability(host, model, "tools").await;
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
        let preferred = if configured_models.is_empty() {
            installed
                .iter()
                .map(|model| ollama::normalize_model(model))
                .find(|model| self.cfg.model_allowed_for(BackendKind::Ollama, model))
        } else {
            configured_models
                .iter()
                .map(|model| ollama::normalize_model(model))
                .find(|model| {
                    installed_set.contains(model)
                        && self.cfg.model_allowed_for(BackendKind::Ollama, model)
                })
        };
        let Some(model) = preferred else {
            debug!("no allowed installed Ollama model to preload on {host}");
            return;
        };

        // An unknown load state only costs a redundant preload request.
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
        if let Some(supported) = self.health.cached_cap(host, model, cap) {
            return supported;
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
        // A timeout and a refused or failed connect both answer the question: not up.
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
    ///
    /// # Errors
    /// Returns a [`RouteFailure`] listing every attempt when no step starts a response.
    pub async fn walk(
        &self,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Result<Started, RouteFailure> {
        self.walk_with_policy(steps, conv, opts, WalkPolicy::Standard)
            .await
    }

    /// Automatic routing also advances when a response is cut off by its output limit.
    pub(crate) async fn walk_auto(
        &self,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Result<Started, RouteFailure> {
        self.walk_with_policy(steps, conv, opts, WalkPolicy::Auto)
            .await
    }

    /// Cycle routing visits every model candidate once, marking remaining candidates from an
    /// unavailable provider skipped while continuing around the rest of the cycle.
    pub(crate) async fn walk_cycle(
        &self,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Result<Started, RouteFailure> {
        self.walk_with_policy(steps, conv, opts, WalkPolicy::Cycle)
            .await
    }

    pub(crate) async fn walk_auto_with_cycle(
        &self,
        mode: &str,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Result<Started, RouteFailure> {
        match self.walk_auto(steps, conv, opts).await {
            Ok(started) => Ok(started),
            Err(auto_failure) => {
                let auto_summary = auto_failure.message();
                let auto_last_error = auto_failure.last_error;
                let cycle_decision = match self.chain_for("cycle", conv) {
                    Ok(decision) => decision,
                    Err(error) => {
                        return Err(RouteFailure {
                            attempts: vec![
                                format!("auto failed ({auto_summary})"),
                                error.to_string(),
                            ],
                            last_error: auto_last_error,
                            cycle_exhausted: false,
                        });
                    }
                };
                let mut cycle = match self.walk_cycle(cycle_decision.steps, conv, opts).await {
                    Ok(started) => started,
                    Err(mut failure) => {
                        failure
                            .attempts
                            .insert(0, format!("auto exhausted all models ({auto_summary})"));
                        failure.last_error = failure.last_error.or(auto_last_error);
                        return Err(failure);
                    }
                };

                let cycle_model =
                    format!("{} {}", cycle.target.backend_label(), cycle.target.model());
                cycle.skipped.push(format!(
                    "auto exhausted all models ({auto_summary}); cycle found {cycle_model}; restarting {mode}"
                ));
                // A failed retry is not an error: the cycle response already in hand is
                // kept, and the note below records that the retry did not succeed.
                if let Ok(retry_decision) = self.chain_for(mode, conv)
                    && let Ok(mut retry) = self.walk_auto(retry_decision.steps, conv, opts).await
                {
                    retry.skipped.extend(cycle.skipped);
                    return Ok(retry);
                }
                cycle.skipped.push(format!(
                    "{mode} retry failed; retaining cycle response from {cycle_model}"
                ));
                Ok(cycle)
            }
        }
    }

    async fn walk_with_policy(
        &self,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
        policy: WalkPolicy,
    ) -> Result<Started, RouteFailure> {
        let mut attempts: Vec<String> = Vec::new();
        let mut last_error = None;
        let has_cloud_step = steps.iter().any(|step| match step {
            Step::Tier {
                tier: Tier::Cloud, ..
            }
            | Step::ProfileProvider { .. } => true,
            Step::Provider { name, .. } => self
                .cfg
                .provider(name)
                .is_some_and(|provider| provider.backend != BackendKind::Ollama),
            _ => false,
        });
        let mut fallback_allowed = !has_cloud_step;
        // Normal walks suppress hosts whose breakers were already open, but finish
        // the ordered Ollama walk if a breaker opens during this request.
        // Cycle ignores inherited cooldowns and tracks outages only within this walk.
        let ollama_hosts = self
            .cfg
            .tiers
            .iter()
            .filter(|tc| tc.backend == BackendKind::Ollama)
            .flat_map(|tc| tc.hosts.iter())
            .chain(
                self.cfg
                    .provider
                    .definition
                    .iter()
                    .filter(|provider| provider.backend == BackendKind::Ollama)
                    .flat_map(|provider| provider.hosts.iter()),
            );
        let initially_open_ollama: HashSet<String> = ollama_hosts
            .filter(|_| policy.check_breaker())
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

        let mut unavailable_providers: HashSet<String> = HashSet::new();
        for (i, step) in steps.into_iter().enumerate() {
            // Only cycle mode tracks provider availability; the key must be owned
            // because `step` is consumed below. Auto walks never allocate it.
            let provider_key =
                (policy == WalkPolicy::Cycle).then(|| self.cycle_provider_key(&step).into_owned());
            if let Some(key) = provider_key.as_deref()
                && unavailable_providers.contains(key)
            {
                attempts.push(format!("provider {key}: skipped after it was unavailable"));
                continue;
            }
            // A forced switch inside a tool loop: the new model gets the pending
            // exchange as text.
            let use_conv = match (&textualized, i) {
                (Some(t), 1..) => t,
                _ => conv,
            };
            let is_openrouter_step = matches!(step, Step::OpenRouter { .. });
            let tries: Vec<(Target, Try)> = match step {
                Step::Pinned(t) => {
                    let result = match self.endpoint_for_target(&t) {
                        Some(endpoint) => {
                            self.try_target_with_endpoint(&t, use_conv, opts, &endpoint, policy)
                                .await
                        }
                        None => self.try_target(&t, use_conv, opts, policy).await,
                    };
                    vec![(t, result)]
                }
                Step::Tier { tier, models } => {
                    self.try_tier(
                        tier,
                        models.as_deref(),
                        use_conv,
                        opts,
                        &initially_open_ollama,
                        policy,
                    )
                    .await
                }
                Step::QuotaOpenaiFallback { model } => {
                    if !fallback_allowed {
                        attempts
                            .push("OpenAI fallback: not used (no primary cloud failure)".into());
                        continue;
                    }
                    let Some((target, endpoint)) = self.openai_fallback_target(model) else {
                        continue;
                    };
                    let fallback_host = crate::config::url_host(&endpoint.base_url);
                    let allowed = self.cfg.provider_enabled("openai_compat")
                        && fallback_host.as_deref().is_none_or(|host| {
                            self.cfg.compat_host_enabled(host)
                                && self.cfg.compat_model_allowed(host, target.model())
                        });
                    let result = if allowed {
                        self.try_target_with_endpoint(&target, use_conv, opts, &endpoint, policy)
                            .await
                    } else {
                        Try::Skip {
                            why: format!(
                                "provider/model `{}` is disabled or not allowed",
                                target.model()
                            ),
                            unavailable: true,
                        }
                    };
                    vec![(target, result)]
                }
                Step::OpenRouter { model } => {
                    let allowed = self.cfg.openrouter_enabled()
                        && self.cfg.model_allowed("openrouter", &model);
                    let Some((target, endpoint)) = self.openrouter_target(model) else {
                        continue;
                    };
                    let result = if allowed {
                        self.try_target_with_endpoint(&target, use_conv, opts, &endpoint, policy)
                            .await
                    } else {
                        Try::Skip {
                            why: format!(
                                "OpenRouter model `{}` is disabled or not allowed",
                                target.model()
                            ),
                            unavailable: true,
                        }
                    };
                    vec![(target, result)]
                }
                Step::Provider { name, model } => {
                    let Some(definition) = self.cfg.provider(&name) else {
                        continue;
                    };
                    let resolved_model = definition
                        .resolve_model(&model)
                        .map_or_else(|| model.clone(), |resolved| resolved.into_owned());
                    if definition.backend == BackendKind::Ollama {
                        let hosts = if definition.hosts.is_empty() {
                            self.cfg
                                .tier(Tier::Local)
                                .filter(|tier| tier.backend == BackendKind::Ollama)
                                .map(|tier| tier.hosts.as_slice())
                                .unwrap_or_default()
                        } else {
                            definition.hosts.as_slice()
                        };
                        if !definition.enabled {
                            let target = Target::Ollama {
                                tier: Tier::Local,
                                host: hosts.first().map_or_else(String::new, Clone::clone),
                                model: resolved_model,
                            };
                            vec![(
                                target,
                                Try::Skip {
                                    why: format!("provider `{name}` is disabled"),
                                    unavailable: true,
                                },
                            )]
                        } else {
                            let wanted = [resolved_model.as_str()];
                            let mut outcomes = Vec::new();
                            for host in hosts {
                                let breaker_key = format!("ollama@{}", strip_scheme(host));
                                let host_outcomes = self
                                    .try_ollama_host(
                                        OllamaHostTry {
                                            tier: Tier::Local,
                                            provider: Some(&name),
                                            host,
                                            wanted: &wanted,
                                            discover_all: false,
                                            breaker_was_open: initially_open_ollama
                                                .contains(&breaker_key),
                                        },
                                        use_conv,
                                        opts,
                                        policy,
                                    )
                                    .await;
                                let started = host_outcomes
                                    .iter()
                                    .any(|(_, result)| matches!(result, Try::Started(_)));
                                outcomes.extend(host_outcomes);
                                if started {
                                    break;
                                }
                            }
                            outcomes
                        }
                    } else {
                        let allowed =
                            definition.enabled && self.cfg.model_allowed(&name, &resolved_model);
                        let (target, endpoint) = self.provider_target(definition, resolved_model);
                        let result = if allowed {
                            self.try_target_with_endpoint(
                                &target, use_conv, opts, &endpoint, policy,
                            )
                            .await
                        } else {
                            Try::Skip {
                                why: format!(
                                    "provider/model `{}` is disabled or not allowed",
                                    target.model()
                                ),
                                unavailable: true,
                            }
                        };
                        vec![(target, result)]
                    }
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
                            let fallback_host = crate::config::url_host(&fallback.base_url);
                            self.cfg.provider_enabled(fallback.backend.as_str())
                                && self.cfg.model_allowed_for(fallback.backend, &model)
                                && (fallback.backend != BackendKind::OpenaiCompat
                                    || fallback_host.as_deref().is_none_or(|host| {
                                        self.cfg.compat_host_enabled(host)
                                            && self.cfg.compat_model_allowed(host, &model)
                                    }))
                        });
                    let Some(t) = self.fallback_target(model) else {
                        continue;
                    };
                    let result = if allowed {
                        self.try_target(&t, use_conv, opts, policy).await
                    } else {
                        Try::Skip {
                            why: format!(
                                "fallback model `{}` is disabled or not allowed",
                                t.model()
                            ),
                            unavailable: true,
                        }
                    };
                    vec![(t, result)]
                }
                Step::ProfileProvider { provider, model } => {
                    let Some((endpoint, label)) = self.profile_endpoint(provider) else {
                        continue;
                    };
                    let target = Target::Compat {
                        tier: Tier::Cloud,
                        quota_fallback: false,
                        provider: label,
                        model,
                    };
                    let target_model = target.model();
                    let endpoint_host = crate::config::url_host(&endpoint.base_url);
                    let allowed = self.cfg.profile_provider_enabled(provider)
                        && self.cfg.profile_model_allowed(provider, target_model)
                        && (endpoint.kind != BackendKind::OpenaiCompat
                            || endpoint_host.as_deref().is_none_or(|host| {
                                self.cfg.compat_host_enabled(host)
                                    && self.cfg.compat_model_allowed(host, target_model)
                            }));
                    let result = if allowed {
                        self.try_target_with_endpoint(&target, use_conv, opts, &endpoint, policy)
                            .await
                    } else {
                        Try::Skip {
                            why: format!(
                                "provider/model `{target_model}` is disabled or not allowed"
                            ),
                            unavailable: true,
                        }
                    };
                    vec![(target, result)]
                }
            };
            // A failed host must not suppress models on another reachable host.
            let mark_provider_unavailable = policy == WalkPolicy::Cycle
                && !tries.is_empty()
                && tries
                    .iter()
                    .all(|(_, outcome)| policy.provider_unavailable(outcome));
            for (target, outcome) in tries {
                let label = format!("{} {}", target.backend_label(), target.model());
                // OpenRouter failures do not unlock the legacy quota-fallback path.
                let fallback_source = !is_openrouter_step && target.is_cloud_fallback_source();
                match outcome {
                    Try::Started(response) => {
                        let mut started = Started {
                            target,
                            first: response.first,
                            rest: response.rest,
                            skipped: response.skipped,
                            cached: response.cached,
                        };
                        if policy != WalkPolicy::Standard {
                            let mut events = vec![started.first];
                            let mut stream_failure = None;
                            while let Some(item) = started.rest.next().await {
                                match item {
                                    Ok(event) => events.push(event),
                                    Err(error) => {
                                        stream_failure = Some(error);
                                        break;
                                    }
                                }
                            }
                            if let Some(error) = stream_failure {
                                attempts.push(format!("{label}: {error}"));
                                last_error = Some(error);
                                continue;
                            }
                            if events.iter().any(|event| {
                                matches!(event, Event::Done(crate::openai::FinishReason::Length))
                            }) {
                                attempts
                                    .push(format!("{label}: response reached its output limit"));
                                continue;
                            }
                            started.first = events.remove(0);
                            started.rest = Box::pin(futures_util::stream::iter(
                                events.into_iter().map(Ok::<_, BackendError>),
                            ));
                        }
                        started.skipped = attempts;
                        return Ok(started);
                    }
                    Try::Skip { why, unavailable } => {
                        debug!("candidate skipped (unavailable={unavailable}): {why}");
                        if fallback_source && unavailable {
                            fallback_allowed = true;
                        }
                        attempts.push(format!("{label}: skipped ({why})"));
                    }
                    Try::Failed(e) => {
                        if fallback_source {
                            fallback_allowed = true;
                        }
                        attempts.push(format!("{label}: {e}"));
                        last_error = Some(e);
                    }
                }
            }
            if mark_provider_unavailable && let Some(provider) = provider_key {
                unavailable_providers.insert(provider);
            }
        }
        Err(RouteFailure {
            attempts,
            last_error,
            cycle_exhausted: policy == WalkPolicy::Cycle,
        })
    }

    async fn try_tier(
        &self,
        tier: Tier,
        models: Option<&[String]>,
        conv: &Conversation,
        opts: &CallOpts,
        initially_open_ollama: &HashSet<String>,
        policy: WalkPolicy,
    ) -> Vec<(Target, Try)> {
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
            .and_then(crate::config::url_host);
        if let Some(host) = compat_host.as_deref()
            && !self.cfg.compat_host_enabled(host)
        {
            return vec![];
        }
        let requested = models
            .map(Cow::Borrowed)
            .or_else(|| tc.map(|config| Cow::Borrowed(config.models.as_slice())))
            .or_else(|| provider.map(|definition| Cow::Borrowed(definition.models.as_slice())))
            .unwrap_or_default();
        let discover_all_ollama = backend == BackendKind::Ollama && requested.is_empty();
        let wanted: Vec<&str> = requested
            .iter()
            .filter(|model| {
                self.cfg.model_allowed_for(backend, model)
                    && compat_host
                        .as_deref()
                        .is_none_or(|host| self.cfg.compat_model_allowed(host, model))
            })
            .map(String::as_str)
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
                                provider: provider.map(|definition| definition.name.as_str()),
                                host,
                                wanted: &wanted,
                                discover_all: discover_all_ollama,
                                breaker_was_open: initially_open_ollama.contains(&breaker_key),
                            },
                            conv,
                            opts,
                            policy,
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
            | BackendKind::Mistral => futures_util::future::join_all(
                tc.into_iter()
                    .map(|config| self.try_cloud_tier(tier, config, &wanted, conv, opts, policy)),
            )
            .await
            .into_iter()
            .flatten()
            .collect(),
        }
    }

    async fn try_cloud_tier(
        &self,
        tier: Tier,
        config: &TierConfig,
        models: &[&str],
        conv: &Conversation,
        opts: &CallOpts,
        policy: WalkPolicy,
    ) -> Vec<(Target, Try)> {
        let provider_name = provider_label(
            config.backend,
            config.dialect,
            config.base_url.as_deref().unwrap_or(""),
        );
        let mut outcomes = Vec::new();
        for model in models {
            let target = Target::Compat {
                tier,
                quota_fallback: false,
                provider: provider_name.clone(),
                model: (*model).to_owned(),
            };
            let result = self.try_target(&target, conv, opts, policy).await;
            let stop_provider =
                matches!(&result, Try::Started(_)) || policy.provider_unavailable(&result);
            outcomes.push((target, result));
            if stop_provider {
                break;
            }
        }
        outcomes
    }

    /// Only called when an enabled `openrouter` definition exists and its steps
    /// are in the chain.
    fn openrouter_target(&self, model: String) -> Option<(Target, Endpoint<'_>)> {
        self.cfg
            .openrouter_definition()
            .map(|definition| self.provider_target(definition, model))
    }

    fn provider_target<'a>(
        &self,
        definition: &'a crate::config::ProviderDefinition,
        model: String,
    ) -> (Target, Endpoint<'a>) {
        let base_url = definition.endpoint_url();
        let target = Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: strip_scheme(base_url).to_owned(),
            model,
        };
        let endpoint = Endpoint {
            kind: definition.backend,
            base_url: Cow::Borrowed(base_url),
            key_lit: definition.api_key.as_deref(),
            key_env: definition.api_key_env().map(Cow::Borrowed),
            dialect: match definition.backend {
                BackendKind::Anthropic => Dialect::Anthropic,
                BackendKind::Gemini => Dialect::Gemini,
                BackendKind::Openai => Dialect::Openai,
                _ => Dialect::for_openai_base_url(base_url),
            },
            num_ctx: definition.num_ctx,
            image_models: &definition.image_models,
            effort: definition.effort.as_deref(),
            thinking_level: None,
            prompt_cache: PromptCache::Off,
            max_tokens: definition.max_tokens,
        };
        (target, endpoint)
    }

    /// Only called when the configured OpenAI fallback has been added to the chain.
    fn openai_fallback_target(&self, model: String) -> Option<(Target, Endpoint<'_>)> {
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
            base_url: Cow::Borrowed(&fallback.base_url),
            key_lit: fallback.api_key.as_deref(),
            key_env: fallback.api_key_env.as_deref().map(Cow::Borrowed),
            dialect: Dialect::for_openai_base_url(&fallback.base_url),
            num_ctx: fallback.num_ctx,
            image_models: &fallback.image_models,
            effort: fallback.effort.as_deref(),
            thinking_level: None,
            prompt_cache: PromptCache::Off,
            max_tokens: fallback.max_tokens,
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
        policy: WalkPolicy,
    ) -> Vec<(Target, Try)> {
        let OllamaHostTry {
            tier,
            provider,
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
            if let Some(hit) = self.cached_try(&t, conv, opts, provider) {
                return vec![(t, hit)];
            }
        }
        let key = format!("ollama@{}", strip_scheme(host));
        if breaker_was_open {
            let t = Target::Ollama {
                tier,
                host: host.into(),
                model: wanted.first().copied().unwrap_or_default().to_owned(),
            };
            let left = self.health.open_for(&key).unwrap_or_default();
            return vec![(
                t,
                Try::Skip {
                    why: format!("circuit open for {}s", left.as_secs()),
                    unavailable: true,
                },
            )];
        }
        let tags = match self.ollama_tags(host).await {
            Ok(t) => t,
            Err(e) => {
                let error = e.into_unreachable();
                self.health
                    .failure(&key, &error, self.cfg.router.breaker_failures);
                let t = Target::Ollama {
                    tier,
                    host: host.into(),
                    model: wanted.first().copied().unwrap_or_default().to_owned(),
                };
                return vec![(
                    t,
                    Try::Skip {
                        why: error.to_string(),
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
            tags.iter()
                .map(|model| ollama::normalize_model(model))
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
                    && provider.map_or_else(
                        || self.cfg.model_allowed_for(BackendKind::Ollama, model),
                        |name| self.cfg.model_allowed(name, model),
                    )
            })
            .collect();
        if installed.is_empty() {
            let t = Target::Ollama {
                tier,
                host: host.into(),
                model: wanted.first().copied().unwrap_or_default().to_owned(),
            };
            let why = if discover_all {
                "no installed Ollama models are allowed by configuration".to_owned()
            } else {
                format!("none of {wanted:?} is pulled on this host")
            };
            return vec![(
                t,
                Try::Skip {
                    why,
                    unavailable: false,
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
            let r = self
                .call_target_impl(&t, conv, opts, false, None, provider)
                .await;
            let stop_host = matches!(&r, Try::Started(_)) || policy.provider_unavailable(&r);
            outcomes.push((t, r));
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
        ollama_provider: Option<&str>,
    ) -> Option<(&Arc<ResponseCache>, Key)> {
        let cache = self.cache.as_ref()?;
        let needs_tools = opts.with_tools && !conv.tools.is_empty();
        let tools: &[ToolDef] = if needs_tools { &conv.tools } else { &[] };
        let (backend, num_ctx, think) = match t {
            Target::Ollama { tier, host, .. } => {
                let tc = self.cfg.tier(*tier);
                let provider = ollama_provider
                    .and_then(|name| self.cfg.provider(name))
                    .or_else(|| {
                        self.cfg.provider.definition.iter().find(|definition| {
                            definition.backend == BackendKind::Ollama
                                && definition.hosts.iter().any(|configured| configured == host)
                        })
                    });
                let num_ctx = opts
                    .num_ctx
                    .or(tc.and_then(|config| config.num_ctx))
                    .or_else(|| provider.and_then(|definition| definition.num_ctx));
                ("ollama", num_ctx, tc.and_then(|config| config.think))
            }
            Target::Compat { provider, .. } => (provider.as_str(), None, None),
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
    fn cached_try(
        &self,
        t: &Target,
        conv: &Conversation,
        opts: &CallOpts,
        ollama_provider: Option<&str>,
    ) -> Option<Try> {
        let (cache, key) = self.chat_key(t, conv, opts, ollama_provider)?;
        replay(cache.get(key)?)
    }

    /// The cache first, then the target itself.
    async fn try_target(
        &self,
        t: &Target,
        conv: &Conversation,
        opts: &CallOpts,
        policy: WalkPolicy,
    ) -> Try {
        match self.cached_try(t, conv, opts, None) {
            Some(hit) => hit,
            None => self.call_target(t, conv, opts, policy).await,
        }
    }

    async fn try_target_with_endpoint(
        &self,
        t: &Target,
        conv: &Conversation,
        opts: &CallOpts,
        endpoint: &Endpoint<'_>,
        policy: WalkPolicy,
    ) -> Try {
        match self.cached_try(t, conv, opts, None) {
            Some(hit) => hit,
            None => {
                self.call_target_impl(t, conv, opts, policy.check_breaker(), Some(endpoint), None)
                    .await
            }
        }
    }

    /// Applies the hard rules and calls the target, pulling the first event. A call that
    /// starts is recorded into the cache as it streams.
    async fn call_target(
        &self,
        t: &Target,
        conv: &Conversation,
        opts: &CallOpts,
        policy: WalkPolicy,
    ) -> Try {
        self.call_target_impl(t, conv, opts, policy.check_breaker(), None, None)
            .await
    }

    async fn call_target_impl(
        &self,
        t: &Target,
        conv: &Conversation,
        opts: &CallOpts,
        check_breaker: bool,
        endpoint_override: Option<&Endpoint<'_>>,
        ollama_provider: Option<&str>,
    ) -> Try {
        let record = self.chat_key(t, conv, opts, ollama_provider);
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
                let provider = ollama_provider
                    .and_then(|name| self.cfg.provider(name))
                    .or_else(|| {
                        self.cfg.provider.definition.iter().find(|definition| {
                            definition.backend == BackendKind::Ollama
                                && definition.hosts.iter().any(|configured| configured == host)
                        })
                    });
                let num_ctx = opts
                    .num_ctx
                    .or(tc.and_then(|config| config.num_ctx))
                    .or_else(|| provider.and_then(|definition| definition.num_ctx));
                if let Some(n) = num_ctx
                    && exceeds_context(est, n)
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
                    model,
                    num_ctx,
                    keep_alive: opts
                        .keep_alive
                        .as_deref()
                        .or_else(|| tc.and_then(|c| c.keep_alive.as_deref()))
                        .or_else(|| {
                            provider.and_then(|definition| definition.keep_alive.as_deref())
                        }),
                    think,
                    params: &opts.params,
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
                self.finish_try(&key, model, r, self.cfg.router.breaker_failures, record)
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
                    crate::config::resolve_secret(ep.key_lit, ep.key_env.as_deref())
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
                    && let Some(compat_host) = crate::config::url_host(&ep.base_url)
                    && !self.cfg.compat_host_enabled(&compat_host)
                {
                    return Try::Skip {
                        why: format!("provider {compat_host} is disabled"),
                        unavailable: true,
                    };
                }
                // Loopback and private-network endpoints (a local llama-server used as
                // an openai_compat tier, say) never go through an HTTP proxy.
                let endpoint_host = crate::config::url_host(&ep.base_url);
                let on_lan = endpoint_host.as_deref().is_some_and(is_private_host);
                let client = if on_lan {
                    self.lan.clone()
                } else {
                    self.cloud.clone()
                };
                if let Some(host) = endpoint_host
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
                    && exceeds_context(est, n)
                {
                    return Try::Skip {
                        why: format!("~{est} tokens exceed num_ctx {n}"),
                        unavailable: false,
                    };
                }
                let mut owned_conv;
                let c2 = if !needs_tools || model.contains("glm-flash") {
                    owned_conv = conv.clone();
                    if !needs_tools {
                        owned_conv.tools.clear();
                    }
                    profiles::add_model_style(&mut owned_conv, model);
                    &owned_conv
                } else {
                    conv
                };
                let artifacts = Arc::clone(&self.artifacts);
                let native = || NativeOpts {
                    effort: opts.effort.as_deref().or(ep.effort).map(str::to_owned),
                    thinking_level: ep.thinking_level.map(str::to_owned),
                    prompt_cache: ep.prompt_cache,
                    max_tokens: ep.max_tokens,
                };
                let cloud = match ep.kind {
                    BackendKind::Openai => Cloud::Openai(
                        Openai::new(client, &ep.base_url, api_key),
                        render::openai_body(ep.dialect, model, c2, &opts.params, true),
                    ),
                    BackendKind::Anthropic => Cloud::Anthropic(
                        Anthropic::new(client, &ep.base_url, api_key, native(), artifacts),
                        self.artifacts.attach(anthropic::PROVIDER, c2),
                    ),
                    BackendKind::Gemini => Cloud::Gemini(
                        Gemini::new(client, &ep.base_url, api_key, native(), artifacts),
                        self.artifacts.attach(gemini::PROVIDER, c2),
                    ),
                    BackendKind::Mistral => Cloud::Mistral(
                        Mistral::new(client, &ep.base_url, api_key),
                        render::openai_body(Dialect::Generic, model, c2, &opts.params, true),
                    ),
                    _ => Cloud::Compat(
                        Compat::new(client, &ep.base_url, Some(api_key), ep.dialect),
                        render::openai_body(ep.dialect, model, c2, &opts.params, true),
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
                self.finish_try(&key, model, r, 1, record)
            }
        }
    }

    fn finish_try(
        &self,
        key: &str,
        model: &str,
        r: Result<(Event, EventStream), BackendError>,
        threshold: u32,
        record: Option<(&Arc<ResponseCache>, Key)>,
    ) -> Try {
        match r {
            Ok((first, rest)) => {
                self.health.success(key);
                let recorded = match record {
                    Some((cache, k)) => tee(Arc::clone(cache), k, &first, rest),
                    None => rest,
                };
                Try::Started(StartedResponse {
                    first,
                    rest: recorded,
                    skipped: vec![],
                    cached: false,
                })
            }
            Err(e) => {
                info!("attempt failed: backend={key} model={model} error={e}");
                self.health.failure(key, &e, threshold);
                Try::Failed(e)
            }
        }
    }

    /// Resolves a profile stage from its provider definition. Legacy cloud endpoint
    /// overrides remain supported for existing configurations.
    fn profile_endpoint(&self, provider: ProfileProvider) -> Option<(Endpoint<'_>, String)> {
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
                        Cow::Borrowed(f.base_url.as_str()),
                        f.api_key.as_deref(),
                        f.api_key_env.as_deref().map(Cow::Borrowed),
                        BackendKind::OpenaiCompat,
                    ),
                    None => (
                        Cow::Borrowed("https://api.openai.com/v1"),
                        None,
                        Some(Cow::Borrowed("OPENAI_API_KEY")),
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
                        image_models: fallback.map_or(&[], |f| f.image_models.as_slice()),
                        effort: None,
                        thinking_level: None,
                        prompt_cache: PromptCache::Off,
                        max_tokens: None,
                    },
                    label,
                ))
            }
            ProfileProvider::Mistral => {
                let label = strip_scheme(MISTRAL_BASE_URL).to_owned();
                Some((
                    Endpoint {
                        kind: BackendKind::Mistral,
                        dialect: Dialect::Generic,
                        base_url: Cow::Borrowed(MISTRAL_BASE_URL),
                        key_lit: None,
                        key_env: Some(Cow::Borrowed("MISTRAL_API_KEY")),
                        num_ctx: None,
                        image_models: &[],
                        effort: None,
                        thinking_level: None,
                        prompt_cache: PromptCache::Off,
                        max_tokens: None,
                    },
                    label,
                ))
            }
            ProfileProvider::Anthropic => {
                let fallback = self
                    .cfg
                    .cloud
                    .as_ref()
                    .and_then(|cloud| cloud.quota_fallback.as_ref())?;
                Some((
                    quota_fallback_endpoint(fallback),
                    provider_label(fallback.backend, fallback.dialect, &fallback.base_url),
                ))
            }
        }
    }

    pub(crate) fn display_backend_label(&self, target: &Target) -> String {
        match target {
            Target::Ollama { host, .. } => {
                format!("ollama@{}", with_http_scheme(host, "http"))
            }
            Target::Compat { provider, .. } => {
                if provider.is_empty()
                    || matches!(
                        provider.as_str(),
                        "anthropic" | "gemini" | "mistral" | "openai"
                    )
                {
                    return provider.clone();
                }
                let Some(endpoint) = self.endpoint_for_target(target) else {
                    return with_http_scheme(provider, "https");
                };
                // `endpoint_for_target` only returns an endpoint whose stripped base
                // URL equals the provider label, so the scheme always comes from it.
                with_http_scheme(provider, endpoint_scheme(endpoint.base_url.as_ref()))
            }
        }
    }

    /// Re-resolve the connection for a sticky target. Targets retain a provider label so
    /// tool-loop continuations can preserve routing without storing credentials in the sticky
    /// map. Direct provider/profile endpoints may not have a legacy tier endpoint.
    fn endpoint_for_target(&self, target: &Target) -> Option<Endpoint<'_>> {
        let Target::Compat {
            tier,
            quota_fallback,
            provider,
            ..
        } = target
        else {
            return None;
        };

        let mut definitions = self.cfg.provider.definition.iter().filter(|definition| {
            definition.enabled && strip_scheme(definition.endpoint_url()) == provider
        });
        if let Some(definition) = definitions.next() {
            if definitions.next().is_none() {
                return Some(self.provider_target(definition, String::new()).1);
            }
            return None;
        }

        for profile_provider in [
            ProfileProvider::Openai,
            ProfileProvider::Anthropic,
            ProfileProvider::Mistral,
        ] {
            if let Some((endpoint, label)) = self.profile_endpoint(profile_provider)
                && &label == provider
            {
                return Some(endpoint);
            }
        }

        let endpoint = self.endpoint(*tier, *quota_fallback)?;
        let label = provider_label(endpoint.kind, endpoint.dialect, endpoint.base_url.as_ref());
        (label == *provider).then_some(endpoint)
    }

    /// Connection settings of a cloud target. These targets are only built for configured
    /// endpoints, and validation requires `base_url` on every non-Ollama tier.
    fn endpoint(&self, tier: Tier, fallback: bool) -> Option<Endpoint<'_>> {
        if fallback {
            let quota = self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.quota_fallback.as_ref())?;
            Some(quota_fallback_endpoint(quota))
        } else {
            let tc = self.cfg.tier(tier)?;
            Some(Endpoint {
                kind: tc.backend,
                base_url: Cow::Borrowed(tc.base_url.as_deref()?),
                key_lit: tc.api_key.as_deref(),
                key_env: tc.api_key_env.as_deref().map(Cow::Borrowed),
                dialect: tc.dialect,
                num_ctx: tc.num_ctx,
                image_models: &tc.image_models,
                effort: tc.effort.as_deref(),
                thinking_level: tc.thinking_level.as_deref(),
                prompt_cache: tc.prompt_cache,
                max_tokens: tc.max_tokens,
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

    pub(crate) fn step_matches_target(&self, step: &Step, target: &Target) -> bool {
        match step {
            Step::Pinned(candidate) => Self::same_provider_model(candidate, target),
            Step::Tier { tier, models } => {
                self.tier_matches_target(*tier, target)
                    && models.as_ref().is_none_or(|listed| {
                        listed.iter().any(|model| match target {
                            Target::Ollama {
                                model: target_model,
                                ..
                            } => {
                                ollama::normalize_model(model)
                                    == ollama::normalize_model(target_model)
                            }
                            _ => model == target.model(),
                        })
                    })
            }
            Step::OpenRouter { model } => {
                self.cfg.openrouter_definition().is_some_and(|definition| {
                    Self::compat_matches_target(
                        target,
                        Tier::Cloud,
                        strip_scheme(definition.endpoint_url()),
                        model,
                    )
                })
            }
            Step::Provider { name, model } => self.cfg.provider(name).is_some_and(|definition| {
                let resolved_model = definition
                    .aliases
                    .get(model)
                    .map_or(model.as_str(), String::as_str);
                if definition.backend == BackendKind::Ollama {
                    let hosts = if definition.hosts.is_empty() {
                        self.cfg
                            .tier(Tier::Local)
                            .filter(|tier| tier.backend == BackendKind::Ollama)
                            .map(|tier| tier.hosts.as_slice())
                            .unwrap_or_default()
                    } else {
                        definition.hosts.as_slice()
                    };
                    matches!(target, Target::Ollama { model: target_model, host, .. }
                        if hosts.iter().any(|candidate| candidate == host)
                            && ollama::normalize_model(resolved_model)
                                == ollama::normalize_model(target_model))
                } else {
                    Self::compat_matches_target(
                        target,
                        Tier::Cloud,
                        strip_scheme(definition.endpoint_url()),
                        resolved_model,
                    )
                }
            }),
            Step::QuotaOpenaiFallback { model } => self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.openai_fallback.as_ref())
                .is_some_and(|fallback| {
                    Self::compat_matches_target(
                        target,
                        Tier::Cloud,
                        strip_scheme(&fallback.base_url),
                        model,
                    )
                }),
            Step::QuotaFallback { model } => self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.quota_fallback.as_ref())
                .is_some_and(|fallback| {
                    Self::compat_matches_target(
                        target,
                        Tier::Cloud,
                        &provider_label(fallback.backend, fallback.dialect, &fallback.base_url),
                        model,
                    )
                }),
            Step::ProfileProvider { provider, model } => {
                self.profile_endpoint(*provider).is_some_and(|(_, label)| {
                    Self::compat_matches_target(target, Tier::Cloud, &label, model)
                })
            }
        }
    }

    fn compat_matches_target(target: &Target, tier: Tier, provider: &str, model: &str) -> bool {
        matches!(
            target,
            Target::Compat {
                tier: target_tier,
                provider: target_provider,
                model: target_model,
                ..
            } if *target_tier == tier && target_provider == provider && target_model == model
        )
    }

    /// Advances after a backend produced a repeated tool-call loop. Once the later
    /// candidates are exhausted, the chain wraps to the earlier ones so no provider is dropped.
    pub(crate) async fn advance_chain_after_target(
        &self,
        steps: Vec<Step>,
        active: &Target,
    ) -> Vec<Step> {
        let mut advanced = Vec::new();
        let mut prefix = Vec::new();
        let mut found = false;
        for step in steps {
            if found {
                advanced.push(step);
                continue;
            }
            match step {
                Step::Tier { tier, models } => {
                    if !self.tier_matches_target(tier, active) {
                        prefix.push(Step::Tier { tier, models });
                        continue;
                    }
                    let config = self.cfg.tier(tier);
                    let provider = (tier == Tier::Local)
                        .then(|| self.cfg.provider("ollama"))
                        .flatten();
                    let models_were_explicit = models.is_some();
                    let models_were_explicitly_empty = models.as_ref().is_some_and(Vec::is_empty);
                    let mut candidates = models
                        .map(Cow::Owned)
                        .or_else(|| {
                            config.map(|tier_config| Cow::Borrowed(tier_config.models.as_slice()))
                        })
                        .or_else(|| {
                            provider.map(|definition| Cow::Borrowed(definition.models.as_slice()))
                        })
                        .unwrap_or_default();
                    // A failed tags probe leaves the candidate list empty: the active model
                    // cannot be located, so the step is kept unchanged in the prefix below.
                    if candidates.is_empty()
                        && let Target::Ollama { host, .. } = active
                        && let Ok(installed) = self.ollama_tags(host).await
                    {
                        candidates = Cow::Owned(
                            installed
                                .iter()
                                .filter(|model| {
                                    self.cfg.model_allowed_for(BackendKind::Ollama, model)
                                })
                                .cloned()
                                .collect(),
                        );
                    }
                    let active_model = active.model();
                    let model_position = candidates.iter().position(|model| match active {
                        Target::Ollama { .. } => {
                            ollama::normalize_model(model) == ollama::normalize_model(active_model)
                        }
                        Target::Compat { .. } => model == active_model,
                    });
                    let Some(position) = model_position else {
                        let kept_models = if models_were_explicitly_empty {
                            Some(Vec::new())
                        } else {
                            models_were_explicit.then(|| candidates.into_owned())
                        };
                        prefix.push(Step::Tier {
                            tier,
                            models: kept_models,
                        });
                        continue;
                    };
                    let (earlier, remaining): (Vec<String>, Vec<String>) = match candidates {
                        Cow::Owned(owned) => {
                            let mut candidate_models = owned.into_iter();
                            let earlier = candidate_models.by_ref().take(position).collect();
                            let remaining = candidate_models.skip(1).collect();
                            (earlier, remaining)
                        }
                        Cow::Borrowed(borrowed) => (
                            borrowed[..position].to_vec(),
                            borrowed[position + 1..].to_vec(),
                        ),
                    };
                    if !earlier.is_empty() {
                        prefix.push(Step::Tier {
                            tier,
                            models: Some(earlier),
                        });
                    }
                    if !remaining.is_empty() {
                        advanced.push(Step::Tier {
                            tier,
                            models: Some(remaining),
                        });
                    }
                    found = true;
                }
                other if self.step_matches_target(&other, active) => found = true,
                other => prefix.push(other),
            }
        }
        if !found {
            return Vec::new();
        }
        advanced.extend(prefix);
        advanced
    }

    /// Decides the chain for a chat request.
    ///
    /// # Errors
    ///
    /// Returns a [`ChainError`] when `model` names no known mode, provider, alias or
    /// configured backend, or when cycle mode has nothing to rotate through.
    pub fn chain_for(&self, model: &str, conv: &Conversation) -> Result<Decision, ChainError> {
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
                return Err(ChainError::UnknownAlias {
                    provider: provider.to_owned(),
                    requested: requested.to_owned(),
                });
            };
            if definition.backend == BackendKind::Ollama {
                if definition.hosts.is_empty() && self.cfg.tier(Tier::Local).is_none() {
                    return Err(ChainError::NoOllamaHosts {
                        provider: provider.to_owned(),
                    });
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
                return Err(ChainError::AnthropicNotConfigured);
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
                return Err(ChainError::GeminiNotConfigured);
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
                return Err(ChainError::UnknownModel {
                    model: other.to_owned(),
                });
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

    fn cycle_provider_key<'a>(&'a self, step: &'a Step) -> Cow<'a, str> {
        match step {
            Step::Tier { tier, .. } => self
                .cfg
                .tier(*tier)
                .map(|config| -> Cow<'a, str> {
                    if config.backend == BackendKind::OpenaiCompat {
                        config
                            .base_url
                            .as_deref()
                            .map(strip_scheme)
                            .unwrap_or(config.backend.as_str())
                            .into()
                    } else {
                        config.backend.as_str().into()
                    }
                })
                .or_else(|| {
                    (tier == &Tier::Local)
                        .then(|| self.cfg.provider("ollama"))
                        .flatten()
                        .map(|provider| Cow::Borrowed(provider.name.as_str()))
                })
                .unwrap_or_else(|| tier.as_str().into()),
            Step::OpenRouter { .. } => "openrouter".into(),
            Step::Provider { name, .. } => Cow::Borrowed(name.as_str()),
            Step::QuotaOpenaiFallback { .. } => self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.openai_fallback.as_ref())
                .map(|fallback| Cow::Borrowed(strip_scheme(&fallback.base_url)))
                .unwrap_or_else(|| "openai_fallback".into()),
            Step::QuotaFallback { .. } => self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.quota_fallback.as_ref())
                .map(|fallback| {
                    Cow::Owned(provider_label(
                        fallback.backend,
                        fallback.dialect,
                        &fallback.base_url,
                    ))
                })
                .unwrap_or_else(|| "quota_fallback".into()),
            Step::ProfileProvider { provider, .. } => Cow::Borrowed(provider.as_str()),
            Step::Pinned(target) => target.breaker_key(),
        }
    }

    fn order_cycle_steps(&self, preferred: Vec<Step>, fallback: Vec<Step>) -> Vec<Step> {
        let mut steps = Vec::new();
        let mut weighted_start_order = Vec::new();

        for step in preferred {
            let index = match steps.iter().position(|existing| existing == &step) {
                Some(index) => index,
                None => {
                    steps.push(step);
                    steps.len() - 1
                }
            };
            weighted_start_order.push(index);
        }

        for step in fallback {
            if steps.contains(&step) {
                continue;
            }
            weighted_start_order.push(steps.len());
            steps.push(step);
        }

        // cycle_decision rejects empty candidate lists before ordering them.
        let ticket = self
            .cycle_cursor
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % weighted_start_order.len();
        steps.rotate_left(weighted_start_order[ticket]);

        steps
    }

    fn cycle_tier_steps(&self, tier: Tier) -> Vec<Step> {
        let config = self.cfg.tier(tier);
        let provider = (tier == Tier::Local)
            .then(|| self.cfg.provider("ollama"))
            .flatten()
            .filter(|definition| definition.backend == BackendKind::Ollama);
        let configured_models = config
            .map(|tier_config| tier_config.models.as_slice())
            .filter(|models| !models.is_empty())
            .or_else(|| provider.map(|definition| definition.models.as_slice()))
            .unwrap_or_default();
        let backend = config
            .map(|tier_config| tier_config.backend)
            .or_else(|| provider.map(|definition| definition.backend));
        let mut discovered_models = Vec::new();
        if configured_models.is_empty() && backend == Some(BackendKind::Ollama) {
            let hosts = config
                .filter(|tier_config| tier_config.backend == BackendKind::Ollama)
                .map(|tier_config| tier_config.hosts.as_slice())
                .filter(|hosts| !hosts.is_empty())
                .or_else(|| provider.map(|definition| definition.hosts.as_slice()))
                .unwrap_or_default();
            for host in hosts {
                // A cached probe failure means the host listed nothing; the persisted
                // catalog is the fallback for that case.
                let cached = self
                    .health
                    .cached_tags(host)
                    .and_then(Result::ok)
                    .or_else(|| self.ollama_catalog.cached_names(host));
                if let Some(names) = cached {
                    for model in names.iter() {
                        if !discovered_models.contains(model) {
                            discovered_models.push(model.clone());
                        }
                    }
                }
            }
        }
        let models = if configured_models.is_empty() {
            discovered_models.as_slice()
        } else {
            configured_models
        };

        if models.is_empty() {
            return vec![Step::Tier { tier, models: None }];
        }
        models
            .iter()
            .filter(|model| backend.is_none_or(|kind| self.cfg.model_allowed_for(kind, model)))
            .map(|model| Step::Tier {
                tier,
                models: Some(vec![model.clone()]),
            })
            .collect()
    }

    /// A cycle rotates individual model candidates and preserves selector order.
    /// Duplicate selectors weight starting positions, including during tool-call loops.
    fn cycle_decision(&self) -> Result<Decision, ChainError> {
        let configured = !self.cfg.global.cycling_models_order.is_empty();
        let preferred = if configured {
            self.cfg
                .global
                .cycling_models_order
                .iter()
                .map(|selector| {
                    if self.cfg.cycle_selector_provider_disabled(selector) {
                        return Ok(None);
                    }
                    let (provider, model) =
                        self.cfg.resolve_cycle_selector(selector).ok_or_else(|| {
                            ChainError::UnresolvedCycleSelector {
                                selector: selector.clone(),
                            }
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
                    Ok(Some(step))
                })
                .collect::<Result<Vec<_>, ChainError>>()?
                .into_iter()
                .flatten()
                .collect()
        } else {
            let mut steps = Vec::new();
            if self.cycle_ollama_enabled() {
                steps.extend(self.cycle_tier_steps(Tier::Local));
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
            self.cycle_tier_steps(Tier::Local)
        } else {
            Vec::new()
        };
        if preferred.is_empty() && fallback.is_empty() {
            return Err(ChainError::NoCycleModels);
        }
        let steps = self.order_cycle_steps(preferred, fallback);
        Ok(Decision {
            steps,
            reason: if configured {
                "cycle: configured model order".into()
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
#[must_use]
pub fn is_private_host(host: &str) -> bool {
    use std::net::IpAddr;
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    if bare.eq_ignore_ascii_case("localhost") || bare.to_ascii_lowercase().ends_with(".local") {
        return true;
    }
    // A host that is not an IP literal is a DNS name, which is not private.
    match bare.parse::<IpAddr>() {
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
fn replay(events: Vec<Event>) -> Option<Try> {
    let mut fresh = events.into_iter().map(|e| match e {
        Event::ToolCall(c) => Event::ToolCall(ToolCall {
            id: new_tool_call_id(),
            ..c
        }),
        other => other,
    });
    let first = fresh.next()?;
    let rest: Vec<Result<Event, BackendError>> = fresh.map(Ok).collect();
    Some(Try::Started(StartedResponse {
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
        let output_limited = matches!(events.last(), Some(Event::Done(crate::openai::FinishReason::Length)));
        let answered = events
            .iter()
            .any(|e| matches!(e, Event::Text(t) if !t.is_empty()) || matches!(e, Event::ToolCall(_)));
        if done && !output_limited && answered && !failed {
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
#[path = "../tests/unit_router.rs"]
mod tests;
