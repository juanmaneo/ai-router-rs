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
    BackendKind, Config, Dialect, LadderProvider, OpenRouterPreferences, OpenaiServiceTier,
    ProfileProvider, PromptCache, ProviderDefinition, QuotaFallback, TierConfig,
};
use crate::decisions::DecisionLog;
use crate::effort::EffortLevel;
use crate::health::{Health, month_index, now_unix, utc_day};
use crate::ir::{Conversation, ToolCall, ToolDef, new_tool_call_id};
use crate::ollama_catalog::OllamaCatalog;
use crate::openai::{Event, Params};
use crate::pricing::{Bill, PriceBook, Rate};
use crate::profiles;
use crate::render;
use crate::sync::lock;
use crate::{debug, info, warn};
use ai_router_shared::Tier;
use ai_router_shared::scorer::Scorer;
use futures_util::StreamExt;
use rand::RngExt;
use serde_json::Value;
use serde_json::json;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio_util::task::TaskTracker;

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

/// Config validation admits only `http://` or `https://` hosts and endpoints, so an explicit
/// scheme is always one of those two and only a bare host takes `default_scheme`.
fn with_http_scheme(url: &str, default_scheme: &str) -> String {
    match url.split_once("://") {
        Some((scheme, rest)) => format!("{}://{rest}", scheme.to_ascii_lowercase()),
        None => format!("{default_scheme}://{}", strip_scheme(url)),
    }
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
    /// Auto effort level the chain runs at; `None` for explicit model ids.
    pub effort: Option<EffortLevel>,
}

/// One entry of a routing chain, resolved lazily during the walk.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// A tier; `models` overrides the tier's configured model list.
    Tier {
        /// Tier to resolve.
        tier: Tier,
        /// Candidate models overriding the configured list when present.
        models: Option<Vec<String>>,
    },

    /// A model from another configured OpenAI-compatible provider definition.
    Provider {
        /// Configured provider name.
        name: String,
        /// Candidate model identifier.
        model: String,
        /// Provider-specific reasoning effort from the selected profile stage.
        effort: Option<String>,
    },
    /// Legacy `[cloud.quota_fallback]` provider, used by explicit `gemini/...` requests only.
    QuotaFallback {
        /// Candidate model identifier.
        model: String,
        /// Provider label the fallback answers under, as a sticky target records it.
        provider: String,
    },
    /// A built-in provider model, independent of legacy cloud-tier configuration.
    ProfileProvider {
        /// Built-in provider to use.
        provider: ProfileProvider,
        /// Candidate model identifier.
        model: String,
        /// Provider-specific reasoning effort from the selected profile stage.
        effort: Option<String>,
    },
}

/// Builds the LAN-only chain for `auto:local`: candidates at or above the scorer's
/// minimum tier are ordered by ascending provider priority, with weighted shuffling
/// only among candidates that share a priority.
#[must_use]
pub fn auto_chain(cfg: &Config, min: Tier) -> Vec<Step> {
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
        let models: Vec<&str> = tier_config.map_or_else(
            || ollama_provider.map_or_else(Vec::new, |provider| provider.model_ids().collect()),
            |tc| tc.models.iter().map(String::as_str).collect(),
        );
        let backend = tier_config
            .map(|tc| tc.backend)
            .or_else(|| ollama_provider.map(|provider| provider.backend))
            .unwrap_or(BackendKind::Ollama);
        let allowed: Vec<String> = models
            .into_iter()
            .filter(|m| cfg.model_allowed_for(backend, m))
            .map(str::to_owned)
            .collect();
        let (provider, priority) = tier_config.map_or_else(
            || ("ollama".to_owned(), cfg.provider_priority("ollama")),
            |tc| (tc.backend.as_str().to_owned(), tier_priority(cfg, tc)),
        );
        Candidate {
            steps: vec![Step::Tier {
                tier: t,
                models: if allowed.is_empty() {
                    None
                } else {
                    Some(allowed)
                },
            }],
            provider,
            priority,
        }
    };
    // Without a remote tier, "a LAN machine is enough" means this one, not the cloud.
    let floor = if min == Tier::Remote && !configured(Tier::Remote) {
        Tier::Local
    } else {
        min
    };
    // `auto:local` never reaches cloud tiers, so the floor is capped at the LAN.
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
    weighted_shuffle_steps(individualize_tier_models(candidates))
}

/// One attempt of a walk: the request's sticky target, which runs first, or a chain step.
enum Attempt {
    Sticky(Target),
    Step(Step),
}

/// A weighted routing candidate and its ordered failover steps.
struct Candidate {
    steps: Vec<Step>,
    /// Models sharing this key split their provider's weight.
    provider: String,
    /// Lower values are preferred.
    priority: u32,
}

#[derive(Clone, PartialEq, Eq)]
enum CycleProvider {
    BuiltIn(ProfileProvider),
    Defined(String),
}

impl CycleProvider {
    fn as_str(&self) -> &str {
        match self {
            Self::BuiltIn(provider) => provider.as_str(),
            Self::Defined(name) => name,
        }
    }
}

#[derive(PartialEq, Eq)]
struct LevelCandidate {
    attempts: Vec<CycleCandidate>,
    provider: String,
}

#[derive(Clone, PartialEq, Eq)]
struct CycleCandidate {
    provider: CycleProvider,
    model: String,
    effort: Option<String>,
}

impl CycleCandidate {
    fn into_step(self) -> Step {
        let Self {
            provider,
            model,
            effort,
        } = self;
        match provider {
            CycleProvider::BuiltIn(profile_provider) => Step::ProfileProvider {
                provider: profile_provider,
                model,
                effort,
            },
            CycleProvider::Defined(provider_name) => Step::Provider {
                name: provider_name,
                model,
                effort,
            },
        }
    }
}

fn supports_auto_effort(kind: BackendKind, dialect: Dialect, model: &str) -> bool {
    match kind {
        BackendKind::Openai | BackendKind::Anthropic => true,
        BackendKind::OpenaiCompat => {
            let model_name = model.rsplit('/').next().unwrap_or(model);
            if model_name.starts_with("gemini-") || dialect == Dialect::Gemini {
                return false;
            }
            matches!(dialect, Dialect::Openai | Dialect::Anthropic)
                || model_name.starts_with("gpt-")
                || model_name.starts_with("claude-")
                || ["o1", "o3", "o4"].iter().any(|family| {
                    model_name == *family
                        || model_name
                            .strip_prefix(family)
                            .is_some_and(|suffix| suffix.starts_with('-'))
                })
        }
        BackendKind::Gemini | BackendKind::Ollama | BackendKind::Mistral => false,
    }
}

/// Adds `candidate` to `pool` unless an equal stage group is already there; returns its position.
fn intern_level_candidate(pool: &mut Vec<LevelCandidate>, candidate: LevelCandidate) -> usize {
    match pool.iter().position(|existing| existing == &candidate) {
        Some(position) => position,
        None => {
            pool.push(candidate);
            pool.len() - 1
        }
    }
}

fn tier_priority(cfg: &Config, tc: &TierConfig) -> u32 {
    if tc.backend == BackendKind::OpenaiCompat {
        tc.base_url
            .as_deref()
            .map_or(cfg.provider_priority(tc.backend.as_str()), |url| {
                cfg.compat_host_priority(url)
            })
    } else {
        cfg.provider_priority(tc.backend.as_str())
    }
}

fn individualize_tier_models(candidates: Vec<Candidate>) -> Vec<Candidate> {
    candidates
        .into_iter()
        .flat_map(|candidate| match candidate.steps.as_slice() {
            [
                Step::Tier {
                    tier,
                    models: Some(models),
                },
            ] => models
                .iter()
                .map(|model| Candidate {
                    steps: vec![Step::Tier {
                        tier: *tier,
                        models: Some(vec![model.clone()]),
                    }],
                    provider: candidate.provider.clone(),
                    priority: candidate.priority,
                })
                .collect(),
            _ => vec![candidate],
        })
        .collect()
}

fn weighted_shuffle_steps(candidates: Vec<Candidate>) -> Vec<Step> {
    let mut source = rand::rng();
    let mut splitmix_state = source.random::<u64>();
    let mut borrow = 0u64;
    let mut provider_counts = HashMap::new();
    for candidate in &candidates {
        *provider_counts
            .entry(candidate.provider.clone())
            .or_insert(0u32) += 1;
    }
    let mut remaining: Vec<(Vec<Step>, u32, f64)> = candidates
        .into_iter()
        .map(|candidate| {
            let model_count = provider_counts
                .get(&candidate.provider)
                .copied()
                .unwrap_or(1);
            let weight = 1.0 / f64::from(model_count);
            (candidate.steps, candidate.priority, weight)
        })
        .collect();
    let mut shuffled = Vec::with_capacity(remaining.len());

    while !remaining.is_empty() {
        let mut best_priority = remaining[0].1;
        let mut selected = 0;
        for (index, (_, priority, _)) in remaining.iter().enumerate().skip(1) {
            if *priority < best_priority {
                best_priority = *priority;
                selected = index;
            }
        }
        let total_weight: f64 = remaining
            .iter()
            .filter(|(_, priority, _)| *priority == best_priority)
            .map(|(_, _, weight)| *weight)
            .sum();
        let mixed = knuth_m_random(&mut source, &mut splitmix_state, &mut borrow);
        // Both values are exact because they fit within f64's 53-bit significand.
        #[allow(clippy::cast_precision_loss)]
        let unit = (mixed >> 11) as f64 / ((1u64 << 53) as f64);
        let selected_weight = unit * total_weight;
        let mut cumulative_weight = 0.0;
        for (index, (_, priority, weight)) in remaining.iter().enumerate() {
            if *priority == best_priority {
                cumulative_weight += *weight;
                if selected_weight < cumulative_weight {
                    selected = index;
                    break;
                }
            }
        }
        shuffled.push(remaining.swap_remove(selected).0);
    }
    let mut steps = Vec::new();
    for step in shuffled.into_iter().flatten() {
        // One model can be a stage's alternate and another stage's primary.
        if !steps.contains(&step) {
            steps.push(step);
        }
    }
    steps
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
    /// Running cost of the request this call belongs to.
    pub bill: Bill,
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

/// Request-local ring position and each scheduled step's offset from it.
pub(crate) struct CycleSlot {
    thread_key: u64,
    claimed: usize,
    offsets: Vec<usize>,
}

/// Keeps a value per thread key for a bounded lifetime, such as the backend serving a tool loop.
pub struct Sticky<V = Target> {
    ttl: Duration,
    map: Mutex<HashMap<u64, (Instant, V)>>,
}

impl<V: Clone> Sticky<V> {
    /// Creates an empty map with the supplied entry lifetime.
    #[must_use]
    pub fn new(ttl: Duration) -> Self {
        Sticky {
            ttl,
            map: Mutex::new(HashMap::new()),
        }
    }

    /// Returns an unexpired value associated with the request key, if any.
    pub fn get(&self, key: u64) -> Option<V> {
        let m = lock(&self.map);
        m.get(&key)
            .filter(|(at, _)| at.elapsed() < self.ttl)
            .map(|(_, value)| value.clone())
    }

    /// Associates a value with a request key, refreshing its lifetime.
    pub fn set(&self, key: u64, value: V) {
        let mut m = lock(&self.map);
        if m.len() > 10_000 {
            let ttl = self.ttl;
            m.retain(|_, (at, _)| at.elapsed() < ttl);
        }
        m.insert(key, (Instant::now(), value));
    }
}

/// Ring position per agent thread. Positions never expire: a ring that restarted at the first
/// model after an idle period would look like the same bug again.
#[derive(Default)]
pub struct CycleCursors {
    map: Mutex<HashMap<u64, usize>>,
}

impl CycleCursors {
    /// Returns the thread's current slot and stores `advance(current)` in one step, so
    /// concurrent requests on the same thread never read the same value.
    pub fn claim(&self, key: u64, advance: impl FnOnce(usize) -> usize) -> usize {
        let mut m = lock(&self.map);
        let current = m.get(&key).copied().unwrap_or(0);
        Self::bound(&mut m);
        m.insert(key, advance(current));
        current
    }

    /// Moves the thread's position up to `next`, never backwards, so a slow request that
    /// finishes late cannot step the ring back.
    pub fn advance_to(&self, key: u64, next: usize) {
        let mut m = lock(&self.map);
        let current = m.get(&key).copied().unwrap_or(0);
        Self::bound(&mut m);
        m.insert(key, current.max(next));
    }

    /// Drops an arbitrary entry once the map is full, so distinct prompts cannot grow it forever.
    fn bound(m: &mut HashMap<u64, usize>) {
        const MAX_THREADS: usize = 100_000;
        if m.len() >= MAX_THREADS
            && let Some(&evicted) = m.keys().next()
        {
            m.remove(&evicted);
        }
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
    /// Per-token prices for the cost estimate, refreshed in the background.
    pub prices: PriceBook,
    /// Persistent monthly provider spend totals.
    pub spend: crate::spend::SpendLedger,
    /// Persistent per-model success and spend history for cheapest-candidate learning.
    pub stats: crate::model_stats::ModelStats,
    pub(crate) auth_token: Option<String>,
    /// Next ring slot for each agent thread. Subagents have their own threads, so each one
    /// walks the ring from its own start without advancing the main agent's position.
    cycle_cursors: CycleCursors,
    /// Paused code workflows, indexed by the client-visible tool-call id.
    pub(crate) code_workflows: Sticky<profiles::CodeWorkflowState>,
    // Requests run as detached tasks so a client disconnect cannot cancel their fallback chain.
    pub(crate) requests: TaskTracker,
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
}

/// Whether an outcome shows the whole endpoint is down, so its sibling models
/// on the same endpoint are not worth trying in this walk.
fn endpoint_down(outcome: &Try) -> bool {
    match outcome {
        Try::Started(_) | Try::Failed(BackendError::Unreachable(_)) => true,
        Try::Skip { unavailable, .. } => *unavailable,
        Try::Failed(_) => false,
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

/// Where an endpoint's image capability comes from: a tier or fallback allowlist, or
/// the per-model `support_image` flag of a provider definition.
#[derive(Clone, Copy)]
enum ImageSupport<'a> {
    Listed(&'a [String]),
    Provider(&'a ProviderDefinition),
}

impl ImageSupport<'_> {
    fn supports(self, model: &str) -> bool {
        match self {
            Self::Listed(models) => models.iter().any(|m| m == model),
            Self::Provider(definition) => definition.supports_images(model),
        }
    }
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
    image_models: ImageSupport<'a>,
    effort: Option<&'a str>,
    thinking_level: Option<&'a str>,
    prompt_cache: PromptCache,
    service_tier: Option<OpenaiServiceTier>,
    openrouter: Option<&'a OpenRouterPreferences>,
    max_tokens: Option<u32>,
    /// Whether this provider definition uses asynchronous batch requests.
    batch: bool,
    /// The `[[provider.definition]]` this endpoint came from; it keys `model_retries`.
    provider: Option<&'a str>,
}

/// A cloud call ready to be sent (and sent again for the one retry).
enum Cloud<'a> {
    Compat(Compat, Value, bool),
    Openai(Openai, Value, bool),
    Anthropic(Anthropic, Cow<'a, Conversation>, bool),
    Gemini(Gemini, Cow<'a, Conversation>, bool),
    Mistral(Mistral, Value, bool),
}

impl Cloud<'_> {
    async fn open(&self, model: &str, params: &Params) -> Result<EventStream, BackendError> {
        match self {
            Cloud::Compat(c, body, batch) => {
                if *batch {
                    c.batch_ref(body).await
                } else {
                    c.chat_ref(body).await
                }
            }
            Cloud::Openai(o, body, batch) => {
                if *batch {
                    o.batch_ref(body).await
                } else {
                    o.chat_ref(body).await
                }
            }
            Cloud::Anthropic(a, conv, batch) => {
                if *batch {
                    a.batch(model, conv.as_ref(), params).await
                } else {
                    a.chat(model, conv.as_ref(), params).await
                }
            }
            Cloud::Gemini(g, conv, batch) => {
                if *batch {
                    g.batch(model, conv.as_ref(), params).await
                } else {
                    g.chat(model, conv.as_ref(), params).await
                }
            }
            Cloud::Mistral(m, body, batch) => {
                if *batch {
                    m.batch_ref(body).await
                } else {
                    m.chat_ref(body).await
                }
            }
        }
    }
}

/// Why the application state could not be built.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AppError {
    /// An HTTP client could not be built.
    #[error("failed to build HTTP client: {0}")]
    Client(#[from] reqwest::Error),
    /// The configured scorer could not be loaded.
    #[error(transparent)]
    Config(#[from] crate::config::ConfigError),
    /// The decision log could not be prepared: it is unreadable, or encryption is on and an
    /// existing record is plaintext or does not authenticate under the storage key.
    #[error(transparent)]
    DecisionLog(#[from] crate::decisions::DecisionLogError),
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
    /// The level profile holds no enabled model, so the level cannot be served.
    #[error("auto effort level `{}` has no enabled model", level.profile_name())]
    NoLevelModels {
        /// The level that has no models.
        level: EffortLevel,
    },
}

fn quota_fallback_endpoint(fallback: &QuotaFallback) -> Endpoint<'_> {
    Endpoint {
        kind: fallback.backend,
        base_url: Cow::Borrowed(&fallback.base_url),
        key_lit: fallback.api_key.as_deref(),
        key_env: fallback.api_key_env.as_deref().map(Cow::Borrowed),
        dialect: fallback.dialect,
        num_ctx: fallback.num_ctx,
        image_models: ImageSupport::Listed(&fallback.image_models),
        effort: fallback.effort.as_deref(),
        thinking_level: fallback.thinking_level.as_deref(),
        prompt_cache: fallback.prompt_cache,
        service_tier: None,
        openrouter: None,
        max_tokens: fallback.max_tokens,
        batch: false,
        provider: None,
    }
}

fn exceeds_context(estimated_tokens: usize, num_ctx: u32) -> bool {
    // Estimates beyond u32::MAX exceed every representable context limit.
    u32::try_from(estimated_tokens).map_or(true, |estimate| estimate > num_ctx)
}

impl App {
    /// Initializes shared clients and runtime state from configuration.
    /// Performs blocking configuration and storage I/O; async callers must use the blocking pool.
    ///
    /// # Errors
    ///
    /// Returns an error if an HTTP client cannot be built, the scorer cannot be loaded, or encrypted logging is enabled for a plaintext or malformed existing log.
    pub fn new(mut cfg: Config) -> Result<App, AppError> {
        let auth_keys = cfg.resolve_auth_keys()?;
        let auth_token = auth_keys
            .as_ref()
            .map(|keys| keys.bearer_token().to_owned());
        let storage_key = if cfg.server.encrypt_storage {
            auth_keys
                .as_ref()
                .map(|keys| Arc::clone(keys.storage_key()))
        } else {
            None
        };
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
        let catalog_path = if r.ollama_catalog_path.trim().is_empty() {
            OllamaCatalog::default_path()
        } else {
            crate::config::expand_home(&r.ollama_catalog_path)
        };
        let spend_path = catalog_path.with_extension("spend.json");
        let stats_path = catalog_path.with_extension("stats.json");
        Ok(App {
            health: Health::new(
                Duration::from_secs(r.breaker_cooldown_seconds),
                Duration::from_secs(r.health_ttl_seconds),
                Duration::from_secs(r.network_probe_ttl_seconds),
            ),

            ollama_catalog: OllamaCatalog::open(catalog_path),
            sticky: Sticky::new(Duration::from_secs(r.sticky_ttl_seconds)),
            log: DecisionLog::with_storage_key(log_path, storage_key.as_ref().map(Arc::clone))?,
            scorer: cfg.load_scorer()?,
            cache: cfg.cache.take().map(|c| {
                Arc::new(ResponseCache::open_with_storage_key(
                    c,
                    storage_key.as_ref().map(Arc::clone),
                ))
            }),
            artifacts: Arc::new(Artifacts::new(4096)),
            prices: PriceBook::default(),
            spend: crate::spend::SpendLedger::new(spend_path),
            stats: crate::model_stats::ModelStats::new(stats_path),
            auth_token,
            cycle_cursors: CycleCursors::default(),
            code_workflows: Sticky::new(Duration::from_secs(r.sticky_ttl_seconds)),
            requests: TaskTracker::new(),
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
            self.health.clear_model_details_for_host(host);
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

    /// Fetches the price sources on startup and then every `[pricing].refresh_seconds`.
    /// A source that fails keeps its previous prices.
    pub async fn run_pricing_background(self: Arc<Self>) {
        let sources = crate::pricing::sources(&self.cfg.pricing);
        if sources.is_empty() {
            return;
        }
        self.refresh_prices(&sources).await;
        let period_seconds = self.cfg.pricing.refresh_seconds;
        if period_seconds == 0 {
            return;
        }
        let period = Duration::from_secs(period_seconds);
        let mut interval = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
        loop {
            interval.tick().await;
            self.refresh_prices(&sources).await;
        }
    }

    async fn refresh_prices(&self, sources: &[(crate::pricing::Source, &str)]) {
        for &(source, url) in sources {
            match self.prices.refresh_source(&self.cloud, source, url).await {
                Ok(count) => info!("pricing: {count} models from {url}"),
                Err(e) => warn!("pricing refresh failed: {e}; keeping the previous prices"),
            }
        }
    }

    fn ollama_startup_hosts(&self) -> Vec<(Cow<'_, str>, Arc<[String]>)> {
        if !self.cfg.provider_enabled("ollama") {
            return Vec::new();
        }
        let provider = self.cfg.provider("ollama");
        let provider_hosts = provider.map(|p| p.hosts.as_slice()).unwrap_or_default();
        let startup_models: Arc<[String]> = provider
            .map_or_else(Vec::new, |p| p.model_ids().map(str::to_owned).collect())
            .into();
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
                let models = if tier.models.is_empty() {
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

        let model_context = self
            .ollama_model_details(host, &model)
            .await
            .and_then(|details| details.context_length);
        let num_ctx = ollama::warm_num_ctx(
            &self.cfg.tiers,
            &self.cfg.provider.definition,
            host,
            model_context,
        );

        // A loaded model can still have different runner options (especially
        // num_ctx). Warm it with the chat request's resolved options so Ollama
        // does not reload it when the first prompt arrives.
        info!("aligning Ollama startup model {model} on {host} in the background");
        if let Err(error) = self
            .ollama(host)
            .warm(
                &model,
                &self.cfg.router.ollama_startup_keep_alive,
                None,
                num_ctx,
            )
            .await
        {
            warn!("Ollama preload of {model} on {host} failed: {error}");
        }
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

    /// Returns cached Ollama model details, probing `/api/show` if needed.
    async fn ollama_model_details(&self, host: &str, model: &str) -> Option<ollama::ModelDetails> {
        if let Some(details) = self.health.cached_model_details(host, model) {
            return Some(details);
        }
        match self.ollama(host).model_details(model).await {
            Ok(details) => {
                self.health
                    .store_model_details(host, model, details.clone());
                Some(details)
            }
            Err(error) => {
                debug!("model details probe of {model} on {host} failed: {error}");
                None
            }
        }
    }

    /// Whether Ollama reports `cap` (`tools`, `thinking`, ...) for `model` on
    /// `host`. Cached model details prevent repeated probes; unknown (the probe failed) = no.
    pub async fn ollama_has_capability(&self, host: &str, model: &str, cap: &str) -> bool {
        self.ollama_model_details(host, model)
            .await
            .is_some_and(|details| details.capabilities.iter().any(|value| value == cap))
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
        self.walk_sticky(None, steps, conv, opts).await
    }

    /// Walks a chain that first retries `sticky`, the backend that served the previous
    /// turn of this thread, before the chain's own steps.
    ///
    /// # Errors
    /// Returns a [`RouteFailure`] listing every attempt when no attempt starts a response.
    pub async fn walk_sticky(
        &self,
        sticky: Option<&Target>,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Result<Started, RouteFailure> {
        self.walk_with_policy(sticky, steps, conv, opts, WalkPolicy::Standard)
            .await
            .map(|(started, _, _)| started)
    }

    /// Automatic routing also advances when a response is cut off by its output limit.
    pub(crate) async fn walk_auto(
        &self,
        sticky: Option<&Target>,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Result<Started, RouteFailure> {
        self.walk_auto_events(sticky, steps, conv, opts)
            .await
            .map(|(started, _events)| started)
    }

    /// Like `walk_auto`, returning the already-validated response events as well as their replay stream.
    pub(crate) async fn walk_auto_events(
        &self,
        sticky: Option<&Target>,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Result<(Started, Vec<Event>), RouteFailure> {
        let (started, _served, events) = self
            .walk_with_policy(sticky, steps, conv, opts, WalkPolicy::Auto)
            .await?;
        Ok((started, events))
    }

    /// Cycle routing walks the steps of one prompt's slot in order and falls through every
    /// failure. Failed candidates are reported to the user as progress lines ahead of the
    /// response, and the ring resumes after the model that served.
    pub(crate) async fn walk_cycle(
        &self,
        slot: CycleSlot,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
    ) -> Result<Started, RouteFailure> {
        let (
            Started {
                target,
                first,
                rest,
                skipped,
                cached,
            },
            served,
            _events,
        ) = self
            .walk_with_policy(None, steps, conv, opts, WalkPolicy::Cycle)
            .await?;
        self.resume_cycle_after(&slot, served);
        let mut events: Vec<Event> = skipped
            .iter()
            .map(|attempt| Event::Progress(format!("  cycle: {attempt}; trying the next model\n")))
            .collect();
        events.push(first);
        let head = events.remove(0);
        Ok(Started {
            target,
            first: head,
            rest: Box::pin(
                futures_util::stream::iter(events.into_iter().map(Ok::<_, BackendError>))
                    .chain(rest),
            ),
            skipped,
            cached,
        })
    }

    pub(crate) async fn walk_auto_with_cycle(
        &self,
        mode: &str,
        sticky: Option<&Target>,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
        base: EffortLevel,
    ) -> Result<Started, RouteFailure> {
        let retry_steps = steps.clone();
        match self.walk_auto(sticky, steps, conv, opts).await {
            Ok(started) => Ok(started),
            Err(auto_failure) => {
                let auto_summary = auto_failure.message();
                let auto_last_error = auto_failure.last_error;
                let (cycle_decision, slot) = match self.cycle_chain(conv, base) {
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
                let mut cycle = match self
                    .walk_cycle(slot, cycle_decision.steps, conv, opts)
                    .await
                {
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
                // Reuse the selected chain; it was already validated before the first walk.
                match self.walk_auto(None, retry_steps, conv, opts).await {
                    Ok(mut retry) => {
                        retry.skipped.extend(cycle.skipped);
                        return Ok(retry);
                    }
                    Err(failure) => cycle.skipped.push(format!(
                        "{mode} retry failed: {}; retaining cycle response from {cycle_model}",
                        failure.message()
                    )),
                }
                Ok(cycle)
            }
        }
    }

    /// On success also returns the index of the attempt that served, in walk order.
    async fn walk_with_policy(
        &self,
        sticky: Option<&Target>,
        steps: Vec<Step>,
        conv: &Conversation,
        opts: &CallOpts,
        policy: WalkPolicy,
    ) -> Result<(Started, usize, Vec<Event>), RouteFailure> {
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
        let textualized = (sticky.is_some() && conv.in_tool_loop()).then(|| {
            let mut c = conv.clone();
            c.textualize_pending_tool_loop();
            c
        });
        let attempts_in_order = sticky
            .map(|target| Attempt::Sticky(target.clone()))
            .into_iter()
            .chain(steps.into_iter().map(Attempt::Step));

        for (i, attempt) in attempts_in_order.enumerate() {
            // A forced switch inside a tool loop: the new model gets the pending
            // exchange as text.
            let use_conv = match (&textualized, i) {
                (Some(t), 1..) => t,
                _ => conv,
            };
            let openrouter_step = matches!(
                &attempt,
                Attempt::Step(Step::Provider { name, .. }) if name == "openrouter"
            );
            let configured_effort = match &attempt {
                Attempt::Step(Step::Provider { effort, .. })
                | Attempt::Step(Step::ProfileProvider { effort, .. }) => effort.as_deref(),
                _ => None,
            };
            let attempt_opts = configured_effort.map_or_else(
                || opts.clone(),
                |effort| CallOpts {
                    effort: Some(effort.to_owned()),
                    ..opts.clone()
                },
            );
            let tries: Vec<(Target, Try)> = match attempt {
                Attempt::Sticky(t) => {
                    let result = match self.endpoint_for_target(&t) {
                        Some(endpoint) => {
                            self.try_target_with_endpoint(&t, use_conv, opts, &endpoint, policy)
                                .await
                        }
                        None => self.try_target(&t, use_conv, opts, policy).await,
                    };
                    vec![(t, result)]
                }
                Attempt::Step(Step::Tier { tier, models }) => {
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
                Attempt::Step(Step::Provider {
                    name,
                    model,
                    effort: _,
                }) => {
                    let Some(definition) = self.cfg.provider(&name) else {
                        attempts.push(format!("{name} {model}: skipped (provider is not defined)"));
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
                                        &attempt_opts,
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
                                &target,
                                use_conv,
                                &attempt_opts,
                                &endpoint,
                                policy,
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
                Attempt::Step(Step::QuotaFallback { model, .. }) => {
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
                            self.cfg.provider_enabled(fallback.backend.as_str())
                                && self.cfg.model_allowed_for(fallback.backend, &model)
                                && (fallback.backend != BackendKind::OpenaiCompat
                                    || (self.cfg.compat_host_enabled(&fallback.base_url)
                                        && self
                                            .cfg
                                            .compat_model_allowed(&fallback.base_url, &model)))
                        });
                    let Some(t) = self.fallback_target(&model) else {
                        attempts.push(format!(
                            "fallback {model}: skipped (no quota fallback configured)"
                        ));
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
                Attempt::Step(Step::ProfileProvider {
                    provider,
                    model: requested,
                    effort: _,
                }) => {
                    let Some((endpoint, label)) = self.profile_endpoint(provider) else {
                        attempts.push(format!(
                            "{} {requested}: skipped (provider has no endpoint)",
                            provider.as_str()
                        ));
                        continue;
                    };
                    let target = Target::Compat {
                        tier: Tier::Cloud,
                        quota_fallback: false,
                        provider: label,
                        model: self.profile_model(provider, &requested),
                    };
                    let target_model = target.model();
                    let allowed = self.profile_step_allowed(provider, &endpoint, target_model);
                    let result = if allowed {
                        self.try_target_with_endpoint(
                            &target,
                            use_conv,
                            &attempt_opts,
                            &endpoint,
                            policy,
                        )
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
            for (target, outcome) in tries {
                let label = format!("{} {}", target.backend_label(), target.model());
                // OpenRouter failures do not unlock the legacy quota-fallback path.
                let fallback_source = !openrouter_step && target.is_cloud_fallback_source();
                match outcome {
                    Try::Started(response) => {
                        let mut started = Started {
                            target,
                            first: response.first,
                            rest: response.rest,
                            skipped: response.skipped,
                            cached: response.cached,
                        };
                        let buffered_events = if policy != WalkPolicy::Standard {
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
                                matches!(
                                    event,
                                    Event::Done(crate::openai::FinishReason::ContentFilter)
                                )
                            }) {
                                let error = BackendError::Refusal(
                                    "model refused the prompt (content filter)".into(),
                                );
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
                            let replay_events = events.clone();
                            started.first = events.remove(0);
                            started.rest = Box::pin(futures_util::stream::iter(
                                events.into_iter().map(Ok::<_, BackendError>),
                            ));
                            replay_events
                        } else {
                            Vec::new()
                        };
                        started.skipped = attempts;
                        return Ok((started, i, buffered_events));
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
        let compat_url = tc
            .filter(|config| config.backend == BackendKind::OpenaiCompat)
            .and_then(|config| config.base_url.as_deref());
        if let Some(url) = compat_url
            && !self.cfg.compat_host_enabled(url)
        {
            return vec![];
        }
        let requested: Cow<'_, [String]> = models
            .map(Cow::Borrowed)
            .or_else(|| tc.map(|config| Cow::Borrowed(config.models.as_slice())))
            .or_else(|| {
                provider.map(|definition| {
                    Cow::Owned(definition.model_ids().map(str::to_owned).collect())
                })
            })
            .unwrap_or_default();
        let discover_all_ollama = backend == BackendKind::Ollama && requested.is_empty();
        let wanted: Vec<&str> = requested
            .iter()
            .filter(|model| {
                self.cfg.model_allowed_for(backend, model)
                    && compat_url.is_none_or(|url| self.cfg.compat_model_allowed(url, model))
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
            let stop_provider = endpoint_down(&result);
            outcomes.push((target, result));
            if stop_provider {
                break;
            }
        }
        outcomes
    }

    fn provider_target<'a>(
        &self,
        definition: &'a ProviderDefinition,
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
            image_models: ImageSupport::Provider(definition),
            effort: definition.effort.as_deref(),
            thinking_level: None,
            prompt_cache: definition.prompt_cache,
            service_tier: definition.service_tier,
            openrouter: definition.openrouter.as_ref(),
            max_tokens: definition.max_tokens,
            batch: definition.batch,
            provider: Some(definition.name.as_str()),
        };
        (target, endpoint)
    }

    /// Only called when a fallback is configured and included in the chain.
    fn fallback_target(&self, model: &str) -> Option<Target> {
        let qf = self
            .cfg
            .cloud
            .as_ref()
            .and_then(|c| c.quota_fallback.as_ref())?;
        Some(Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: true,
            provider: provider_label(qf.backend, qf.dialect, &qf.base_url),
            model: model.to_owned(),
        })
    }

    async fn try_ollama_host(
        &self,
        request: OllamaHostTry<'_>,
        conv: &Conversation,
        opts: &CallOpts,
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
            if let Some(hit) = self.cached_try(&t, conv, opts, provider, None).await {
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
            let stop_host = endpoint_down(&r);
            outcomes.push((t, r));
            if stop_host {
                break;
            }
        }
        outcomes
    }

    /// Cache identity includes the configured provider, endpoint and resolved model.
    fn chat_key(
        &self,
        t: &Target,
        conv: &Conversation,
        opts: &CallOpts,
        ollama_provider: Option<&str>,
        endpoint_override: Option<&Endpoint<'_>>,
    ) -> Option<(&Arc<ResponseCache>, Key)> {
        let cache = self.cache.as_ref()?;
        let needs_tools = opts.with_tools && !conv.tools.is_empty();
        let tools: &[ToolDef] = if needs_tools { &conv.tools } else { &[] };
        let inferred_endpoint = self.endpoint_for_target(t);
        let endpoint = endpoint_override.or(inferred_endpoint.as_ref());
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
                (
                    json!(["ollama", provider.map(|definition| &definition.name), host]),
                    num_ctx,
                    tc.and_then(|config| config.think),
                )
            }
            Target::Compat { provider, .. } => (
                endpoint.map_or_else(
                    || json!([provider]),
                    |configured| {
                        let name = match configured.image_models {
                            ImageSupport::Provider(definition) => definition.name.as_str(),
                            ImageSupport::Listed(_) => provider.as_str(),
                        };
                        json!([
                            name,
                            configured.kind.as_str(),
                            configured.base_url,
                            format!("{:?}", configured.dialect)
                        ])
                    },
                ),
                None,
                None,
            ),
        };
        let p = &opts.params;
        let material = json!([
            "chat-provider-model-v2",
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
    async fn cached_try(
        &self,
        t: &Target,
        conv: &Conversation,
        opts: &CallOpts,
        ollama_provider: Option<&str>,
        endpoint: Option<&Endpoint<'_>>,
    ) -> Option<Try> {
        let (cache, key) = self.chat_key(t, conv, opts, ollama_provider, endpoint)?;
        let hit = replay(cache.get_async(key).await?)?;
        let provider = match t {
            Target::Ollama { .. } => ollama_provider.unwrap_or("ollama"),
            Target::Compat { provider, .. } => provider,
        };
        opts.bill.add_cache_hit(provider, t.model());
        Some(hit)
    }

    /// The cache first, then the target itself.
    async fn try_target(
        &self,
        t: &Target,
        conv: &Conversation,
        opts: &CallOpts,
        policy: WalkPolicy,
    ) -> Try {
        match self.cached_try(t, conv, opts, None, None).await {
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
        match self.cached_try(t, conv, opts, None, Some(endpoint)).await {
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
        let record = self.chat_key(t, conv, opts, ollama_provider, endpoint_override);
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
                let details = self.ollama_model_details(host, model).await;
                let num_ctx = opts
                    .num_ctx
                    .or(tc.and_then(|config| config.num_ctx))
                    .or_else(|| provider.and_then(|definition| definition.num_ctx))
                    .or_else(|| {
                        details
                            .as_ref()
                            .and_then(|model_details| model_details.context_length)
                    })
                    .or(Some(ollama::DEFAULT_CONTEXT_LENGTH));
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
                let think = details.as_ref().map(|model_details| {
                    ollama::think_value(
                        model_details,
                        tc.and_then(|config| config.think),
                        opts.effort.as_deref().or_else(|| {
                            provider.and_then(|definition| definition.effort.as_deref())
                        }),
                    )
                });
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
                    .map_or_else(|| self.first_event_timeout(), Duration::from_secs);
                let r = start(timeout, is_answer, ollama.chat(conv, &chat)).await;
                let provider_name =
                    provider.map_or("ollama", |definition| definition.name.as_str());
                let charge = (Rate::Local, provider_name, &opts.bill);
                self.finish_try(
                    &key,
                    model,
                    r,
                    self.cfg.router.breaker_failures,
                    record,
                    charge,
                )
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
                if needs_images && !ep.image_models.supports(model) {
                    return Try::Skip {
                        why: "model does not support images".into(),
                        unavailable: false,
                    };
                }
                let quota_key = format!("{}/{}", ep.provider.unwrap_or(&t.backend_label()), model);
                let day = utc_day(now_unix());
                let quota_threshold = self.cfg.global.quota_error_threshold;
                if self
                    .health
                    .quota_error_marked(&quota_key, day, quota_threshold)
                {
                    return Try::Skip {
                        why: format!("daily quota error threshold reached for {quota_key}"),
                        unavailable: true,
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
                if ep.kind == BackendKind::OpenaiCompat
                    && !self.cfg.compat_host_enabled(&ep.base_url)
                {
                    return Try::Skip {
                        why: format!("provider {} is disabled", ep.base_url),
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
                // The cycle walk relies on the real request to decide; a probe would veto an
                // enabled model that is reachable but slow to answer a TCP connect.
                if check_breaker
                    && let Some(host) = endpoint_host
                    && !on_lan
                    && !self.net_up(&host).await
                {
                    let e = BackendError::Unreachable(format!("{host}: network is down").into());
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
                let batch = ep.batch
                    || (opts.params.prefer_batch
                        && ep.service_tier.is_none()
                        && (matches!(
                            ep.kind,
                            BackendKind::Openai
                                | BackendKind::Anthropic
                                | BackendKind::Gemini
                                | BackendKind::Mistral
                        ) || (ep.kind == BackendKind::OpenaiCompat
                            && ep.provider == Some("openrouter"))));
                let cloud = match ep.kind {
                    BackendKind::Openai => {
                        let mut params = opts.params.clone();
                        if params.max_tokens.is_none() {
                            params.max_tokens = ep.max_tokens.map(u64::from);
                        }
                        let mut body = render::openai_body_with_effort(
                            ep.dialect,
                            model,
                            c2,
                            &params,
                            true,
                            opts.effort.as_deref(),
                        );
                        if let Some(service_tier) = ep.service_tier {
                            body["service_tier"] = service_tier.as_str().into();
                        }
                        Cloud::Openai(Openai::new(client, &ep.base_url, api_key), body, batch)
                    }
                    BackendKind::Anthropic => Cloud::Anthropic(
                        Anthropic::new(client, &ep.base_url, api_key, native(), artifacts),
                        self.artifacts.attach(anthropic::PROVIDER, c2),
                        batch,
                    ),
                    BackendKind::Gemini => Cloud::Gemini(
                        Gemini::new(client, &ep.base_url, api_key, native(), artifacts),
                        self.artifacts.attach(gemini::PROVIDER, c2),
                        batch,
                    ),
                    BackendKind::Mistral => Cloud::Mistral(
                        Mistral::new(client, &ep.base_url, api_key),
                        render::openai_body(Dialect::Generic, model, c2, &opts.params, true),
                        batch,
                    ),
                    _ => {
                        let mut body =
                            render::openai_body(ep.dialect, model, c2, &opts.params, true);
                        if supports_auto_effort(ep.kind, ep.dialect, model)
                            && let Some(effort) = opts.effort.as_deref()
                        {
                            body["reasoning_effort"] = effort.into();
                        }
                        Cloud::Compat(
                            Compat::new(client, &ep.base_url, Some(api_key), ep.dialect)
                                .with_openrouter_preferences(
                                    ep.provider == Some("openrouter"),
                                    ep.openrouter.cloned(),
                                ),
                            body,
                            batch,
                        )
                    }
                };
                // Batch adapters poll for up to 24 hours, separate from the live-chat deadline.
                let first_timeout = if batch {
                    Duration::from_secs(25 * 60 * 60)
                } else {
                    self.first_event_timeout()
                };
                // Retries happen in place, so the breaker still counts one failure per walk attempt.
                let mut retries_left = ep
                    .provider
                    .and_then(|name| self.cfg.model_retries(name, model))
                    .unwrap_or(u32::from(t.tier() == Tier::Cloud));
                let mut r = start(first_timeout, |_| true, cloud.open(model, &opts.params)).await;
                loop {
                    if quota_threshold > 0
                        && let Err(BackendError::Quota { .. }) = &r
                    {
                        let errors_today = self.health.record_quota_error(&quota_key, day);
                        if errors_today >= quota_threshold {
                            warn!(
                                "daily quota threshold reached for {quota_key}: {errors_today} errors"
                            );
                            break;
                        }
                    }
                    // A failed poll does not mean the provider stopped the submitted job.
                    if batch || retries_left == 0 || !matches!(&r, Err(e) if e.retry_once()) {
                        break;
                    }
                    retries_left -= 1;
                    info!(
                        "retrying {key} {model} after {}",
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
                let rate = if on_lan && ep.kind == BackendKind::OpenaiCompat {
                    Rate::Local
                } else {
                    self.prices.rate(ep.kind, ep.dialect, model)
                };
                let fallback_provider = t.backend_label();
                let provider_name = ep.provider.unwrap_or(&fallback_provider);
                self.finish_try(&key, model, r, 1, record, (rate, provider_name, &opts.bill))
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
        (rate, provider, bill): (Rate, &str, &Bill),
    ) -> Try {
        match r {
            Ok((first, rest)) => {
                self.health.success(key);
                let teed = match record {
                    Some((cache, k)) => tee(Arc::clone(cache), k, &first, rest),
                    None => rest,
                };
                let recorded = crate::pricing::meter(rate, provider, model, bill, &first, teed);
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
                        image_models: ImageSupport::Listed(
                            fallback.map_or(&[], |f| f.image_models.as_slice()),
                        ),
                        effort: None,
                        thinking_level: None,
                        prompt_cache: PromptCache::Off,
                        service_tier: None,
                        openrouter: None,
                        max_tokens: None,
                        batch: false,
                        provider: None,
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
                        image_models: ImageSupport::Listed(&[]),
                        effort: None,
                        thinking_level: None,
                        prompt_cache: PromptCache::Off,
                        service_tier: None,
                        openrouter: None,
                        max_tokens: None,
                        batch: false,
                        provider: None,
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

    /// Connection settings of a cloud target, if its endpoint is configured.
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
                image_models: ImageSupport::Listed(&tc.image_models),
                effort: tc.effort.as_deref(),
                thinking_level: tc.thinking_level.as_deref(),
                prompt_cache: tc.prompt_cache,
                service_tier: None,
                openrouter: None,
                max_tokens: tc.max_tokens,
                batch: false,
                provider: None,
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

    fn tier_matches_target(&self, tier: Tier, target: &Target) -> bool {
        let Some(config) = self.cfg.tier(tier) else {
            // The only tier step without a tier config is the local tier derived from a
            // provider-only `ollama` definition; profile stages validate their tier exists.
            return self
                .cfg
                .provider("ollama")
                .is_some_and(|provider| provider.backend == BackendKind::Ollama)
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

    /// Reports whether `target` is the model a chain `step` would call, so a tool-loop
    /// follow-up can stay on the backend that served the previous turn.
    pub fn step_matches_target(&self, step: &Step, target: &Target) -> bool {
        match step {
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

            Step::Provider { name, model, .. } => {
                self.cfg.provider(name).is_some_and(|definition| {
                    let resolved_model = definition.alias_target(model).unwrap_or(model.as_str());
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
                })
            }

            Step::QuotaFallback { model, provider } => {
                Self::compat_matches_target(target, Tier::Cloud, provider, model)
            }
            Step::ProfileProvider {
                provider,
                model: requested,
                ..
            } => {
                let model = self.profile_model(*provider, requested);
                self.profile_endpoint(*provider).is_some_and(|(_, label)| {
                    Self::compat_matches_target(target, Tier::Cloud, &label, &model)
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

    /// Advances a Tier-only chain (the `auto:local` chain) after a backend produced a repeated
    /// tool-call loop. Steps after the active model's position are kept; an empty result means
    /// no later candidate exists or the active model is not in the chain.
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
                Step::Tier { tier, models } if self.tier_matches_target(tier, active) => {
                    let config = self.cfg.tier(tier);
                    let provider = (tier == Tier::Local)
                        .then(|| self.cfg.provider("ollama"))
                        .flatten();
                    let models_were_explicit = models.is_some();
                    let mut candidates: Vec<String> = models
                        .or_else(|| config.map(|tier_config| tier_config.models.clone()))
                        .or_else(|| {
                            provider.map(|definition| {
                                definition.model_ids().map(str::to_owned).collect()
                            })
                        })
                        .unwrap_or_default();
                    // A failed tags probe leaves the candidate list empty: the active model
                    // cannot be located, so the step is kept unchanged in the prefix below.
                    if candidates.is_empty()
                        && let Target::Ollama { host, .. } = active
                    {
                        match self.ollama_tags(host).await {
                            Ok(installed) => {
                                candidates = installed
                                    .iter()
                                    .filter(|model| {
                                        self.cfg.model_allowed_for(BackendKind::Ollama, model)
                                    })
                                    .cloned()
                                    .collect();
                            }
                            Err(error) => warn!(
                                "cannot refresh Ollama models from {host} while advancing after a stuck model: {error}"
                            ),
                        }
                    }
                    let active_model = active.model();
                    let model_position = candidates.iter().position(|model| match active {
                        Target::Ollama { .. } => {
                            ollama::normalize_model(model) == ollama::normalize_model(active_model)
                        }
                        Target::Compat { .. } => model == active_model,
                    });
                    let Some(position) = model_position else {
                        // Explicit model lists are never empty (chains individualize them),
                        // so an explicit list is kept as is and an implicit one stays implicit.
                        let kept_models = models_were_explicit.then_some(candidates);
                        prefix.push(Step::Tier {
                            tier,
                            models: kept_models,
                        });
                        continue;
                    };
                    let mut candidate_models = candidates.into_iter();
                    let earlier: Vec<String> = candidate_models.by_ref().take(position).collect();
                    let remaining: Vec<String> = candidate_models.skip(1).collect();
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
    /// `base` is the effort level estimated for the request; only `auto`, `auto:cloud`
    /// and `cycle` use it, raised while the newest tool-call batch keeps repeating.
    ///
    /// # Errors
    ///
    /// Returns a [`ChainError`] when `model` names no known mode, provider, alias or
    /// configured backend, or when cycle mode has nothing to rotate through.
    pub fn chain_for(
        &self,
        model: &str,
        conv: &Conversation,
        base: EffortLevel,
    ) -> Result<Decision, ChainError> {
        let explicit = |tier: Tier, m: &str| {
            Ok(Decision {
                steps: vec![Step::Tier {
                    tier,
                    models: Some(vec![m.to_owned()]),
                }],
                reason: format!("explicit {tier}/{m}"),
                min_tier: None,
                effort: None,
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
                    effort: None,
                }],
                reason,
                min_tier: None,
                effort: None,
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
                    effort: None,
                }],
                reason: format!("explicit anthropic/{m}"),
                min_tier: None,
                effort: None,
            });
        }
        if let Some(m) = model.strip_prefix("gemini/") {
            let fallback = self
                .cfg
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.quota_fallback.as_ref())
                .filter(|fallback| {
                    fallback.backend == BackendKind::Gemini || fallback.dialect == Dialect::Gemini
                })
                .ok_or(ChainError::GeminiNotConfigured)?;
            return Ok(Decision {
                steps: vec![Step::QuotaFallback {
                    model: m.to_owned(),
                    provider: provider_label(
                        fallback.backend,
                        fallback.dialect,
                        &fallback.base_url,
                    ),
                }],
                reason: format!("explicit gemini/{m}"),
                min_tier: None,
                effort: None,
            });
        }
        if model == "cycle" {
            return self.cycle_chain(conv, base).map(|(decision, _)| decision);
        }
        let level = base.escalated(conv.trailing_tool_repeats());
        let lan_only = match model {
            "auto" | "auto:cloud" => false,
            "auto:local" => true,
            other => {
                return Err(ChainError::UnknownModel {
                    model: other.to_owned(),
                });
            }
        };
        if classify::coverage_goal(model, conv) {
            return Ok(self.coverage_decision(conv));
        }
        if !lan_only {
            return Ok(Decision {
                steps: self.auto_effort_steps(level)?,
                reason: format!("{model}: auto effort {}", level.profile_name()),
                min_tier: None,
                effort: Some(level),
            });
        }
        Ok(self.auto_local_decision(conv, model))
    }

    /// Builds the infallible LAN-only auto decision shared with code workflows.
    pub(crate) fn auto_local_decision(&self, conv: &Conversation, model: &str) -> Decision {
        let d = self
            .scorer
            .decide(conv.last_user_text(), conv.estimated_tokens());
        Decision {
            steps: auto_chain(&self.cfg, d.tier),
            reason: format!(
                "{model}: {} -> min {} (LAN only)",
                d.reason,
                d.tier.min(Tier::Remote)
            ),
            min_tier: Some(d.tier),
            effort: None,
        }
    }

    /// Candidate steps for one auto-effort pool, with disabled providers and models filtered.
    /// Candidates with routing history are ordered by their learned average cost per
    /// successful answer, cheapest first; candidates without history keep the configured
    /// priority order (with weighted shuffling among equals) after them.
    pub(crate) fn auto_effort_steps(&self, level: EffortLevel) -> Result<Vec<Step>, ChainError> {
        let candidates = self.level_candidates(level);
        if candidates.is_empty() {
            return Err(ChainError::NoLevelModels { level });
        }
        let estimates = self.stats.estimates(crate::health::now_unix());
        let mut learned: Vec<(Candidate, f64)> = Vec::new();
        let mut unlearned: Vec<Candidate> = Vec::new();
        for candidate in candidates {
            let provider = candidate.provider;
            let priority = self.cfg.provider_priority(&provider);
            let estimate = candidate.attempts.first().and_then(|attempt| {
                estimates.get(&(attempt.provider.as_str().to_owned(), attempt.model.clone()))
            });
            let built = Candidate {
                priority,
                provider,
                steps: candidate
                    .attempts
                    .into_iter()
                    .map(CycleCandidate::into_step)
                    .collect(),
            };
            match estimate {
                Some(cost) => learned.push((built, *cost)),
                None => unlearned.push(built),
            }
        }
        learned.sort_by(|(a, a_cost), (b, b_cost)| {
            a_cost
                .total_cmp(b_cost)
                .then(a.priority.cmp(&b.priority))
                .then(a.provider.cmp(&b.provider))
        });
        let mut steps: Vec<Step> = Vec::new();
        let learned_steps = learned
            .into_iter()
            .flat_map(|(candidate, _)| candidate.steps)
            .chain(weighted_shuffle_steps(unlearned));
        extend_unique_steps(&mut steps, learned_steps);
        Ok(steps)
    }

    /// Records one successful non-pipeline answer as routing history: the billed
    /// spend of the answering model (zero for local models) feeds the
    /// cheapest-candidate estimate. Unpriced and cache-only answers carry no cost
    /// signal and are not recorded. The bill keys providers by definition name,
    /// which is what the pool candidates use, while a target only knows its host
    /// label, so the entry is found by model and must be unambiguous.
    pub(crate) fn record_routing_stats(&self, target: &Target, bill: &Bill) {
        let model = target.model();
        let billed = bill
            .model_totals()
            .into_iter()
            .filter(|(_, billed_model, _)| billed_model == model)
            .collect::<Vec<_>>();
        let [(provider, _, cost)] = billed.as_slice() else {
            return;
        };
        let billed_pico = if cost.local {
            Some(0)
        } else {
            cost.priced_pico
        };
        if let Some(pico) = billed_pico {
            self.stats
                .record_ok(provider, model, pico, crate::health::now_unix());
        }
    }
}

/// Appends routing steps without repeating one that another stage already added.
fn extend_unique_steps(steps: &mut Vec<Step>, additions: impl IntoIterator<Item = Step>) {
    for step in additions {
        if !steps.contains(&step) {
            steps.push(step);
        }
    }
}

/// Whether a stage uses `provider` as its primary or as one of its alternates.
fn names_provider_in_stage(name: &str, alternates: &[String], provider: &str) -> bool {
    name == provider
        || alternates
            .iter()
            .any(|alternate| alternate.as_str() == provider)
}

impl App {
    /// The primary, alternates, model, and effort of each named stage in a level profile.
    fn level_stages(
        &self,
        level: EffortLevel,
    ) -> impl Iterator<Item = (&str, &[String], &str, Option<&str>)> + '_ {
        self.cfg
            .profiles
            .iter()
            .filter(move |profile| profile.name == level.profile_name())
            .flat_map(|profile| profile.stages.iter())
            .filter_map(|stage| {
                stage.provider.as_deref().map(|name| {
                    (
                        name,
                        stage.alternate_providers.as_slice(),
                        stage.model.as_str(),
                        stage.effort.as_deref(),
                    )
                })
            })
    }

    /// The models of a level profile as stage-local candidate groups. Each eligible
    /// alternate follows its primary and shares the stage's auto-routing weight.
    fn level_candidates(&self, level: EffortLevel) -> Vec<LevelCandidate> {
        let mut candidates: Vec<LevelCandidate> = Vec::new();
        for (primary, alternates, model, stage_effort) in self.level_stages(level) {
            let mut attempts = Vec::new();
            for name in std::iter::once(primary).chain(alternates.iter().map(String::as_str)) {
                if let Some(candidate) = self.level_candidate(name, model, stage_effort)
                    && !attempts.contains(&candidate)
                {
                    attempts.push(candidate);
                }
            }
            let Some(provider) = attempts
                .first()
                .map(|candidate| candidate.provider.as_str().to_owned())
            else {
                continue;
            };
            let candidate = LevelCandidate { attempts, provider };
            if let Some(existing) = candidates
                .iter_mut()
                .find(|existing| existing.attempts.first() == candidate.attempts.first())
            {
                for attempt in candidate.attempts {
                    if !existing.attempts.contains(&attempt) {
                        existing.attempts.push(attempt);
                    }
                }
            } else {
                candidates.push(candidate);
            }
        }
        candidates
    }

    /// Turns one level stage model into a candidate when the configuration allows it.
    fn level_candidate(
        &self,
        name: &str,
        model: &str,
        stage_effort: Option<&str>,
    ) -> Option<CycleCandidate> {
        match profiles::built_in_provider(name) {
            Some(provider) => self.profile_level_candidate(provider, model, stage_effort),
            None => self.defined_level_candidate(name, model, stage_effort),
        }
    }

    fn profile_level_candidate(
        &self,
        provider: ProfileProvider,
        requested: &str,
        stage_effort: Option<&str>,
    ) -> Option<CycleCandidate> {
        let (endpoint, _) = self.profile_endpoint(provider)?;
        let model = self.profile_model(provider, requested);
        if !self.profile_step_allowed(provider, &endpoint, &model) {
            return None;
        }
        Some(CycleCandidate {
            provider: CycleProvider::BuiltIn(provider),
            effort: stage_effort
                .filter(|_| supports_auto_effort(endpoint.kind, endpoint.dialect, &model))
                .map(str::to_owned),
            model,
        })
    }

    fn defined_level_candidate(
        &self,
        name: &str,
        model: &str,
        stage_effort: Option<&str>,
    ) -> Option<CycleCandidate> {
        let definition = self.cfg.provider(name)?;
        let resolved = self.resolve_provider_model(name, model);
        if !definition.enabled || !self.cfg.model_allowed(name, &resolved) {
            return None;
        }
        Some(CycleCandidate {
            provider: CycleProvider::Defined(name.to_owned()),
            effort: stage_effort
                .filter(|_| {
                    supports_auto_effort(
                        definition.backend,
                        Dialect::for_openai_base_url(definition.endpoint_url()),
                        &resolved,
                    )
                })
                .map(str::to_owned),
            model: resolved,
        })
    }

    /// The model id a provider serves for `requested`. An alias is resolved; an unknown
    /// name is returned unchanged so that the allow check rejects it.
    fn resolve_provider_model(&self, name: &str, requested: &str) -> String {
        self.cfg
            .provider(name)
            .and_then(|definition| definition.resolve_model(requested))
            .map_or_else(|| requested.to_owned(), |resolved| resolved.into_owned())
    }

    /// The model id a profile stage's provider serves. A stage may name an alias; an
    /// unknown name is returned unchanged so that the allow check rejects it.
    fn profile_model(&self, provider: ProfileProvider, requested: &str) -> String {
        self.resolve_provider_model(provider.as_str(), requested)
    }

    /// Whether a built-in provider step may run: its provider and model are enabled and
    /// allowed, and so is the host of an OpenAI-compatible endpoint.
    fn profile_step_allowed(
        &self,
        provider: ProfileProvider,
        endpoint: &Endpoint<'_>,
        model: &str,
    ) -> bool {
        self.cfg.profile_provider_enabled(provider)
            && self.cfg.profile_model_allowed(provider, model)
            && (endpoint.kind != BackendKind::OpenaiCompat
                || (self.cfg.compat_host_enabled(&endpoint.base_url)
                    && self.cfg.compat_model_allowed(&endpoint.base_url, model)))
    }

    /// The candidate a `cycling_models_order` selector names for `level`. A selector is
    /// `provider.model`; one whose prefix is not a provider is a raw OpenRouter model id,
    /// so ids containing dots (`anthropic/claude-haiku-5.5`) keep working.
    fn cycle_selector_candidate(
        &self,
        selector: &str,
        level: EffortLevel,
    ) -> Option<CycleCandidate> {
        let (name, requested) = match selector.split_once('.') {
            Some((prefix, model)) if self.names_provider(prefix) => (prefix, model),
            _ if self.cfg.provider("openrouter").is_some() => ("openrouter", selector),
            _ => return None,
        };
        let model = self.resolve_provider_model(name, requested);
        let effort = self.cycle_effort(level, name, &model);
        self.level_candidate(name, &model, effort)
    }

    fn names_provider(&self, name: &str) -> bool {
        profiles::built_in_provider(name).is_some() || self.cfg.provider(name).is_some()
    }

    /// The thinking effort a cycled model runs with. Cycle has no stage for most models, so
    /// the effort comes from the same provider's stage in the level: the stage that names the
    /// model, otherwise the provider's first stage. A provider without a stage keeps none.
    fn cycle_effort(&self, level: EffortLevel, provider: &str, model: &str) -> Option<&str> {
        let stages: Vec<(&str, &[String], &str, Option<&str>)> = self
            .level_stages(level)
            .filter(|(name, alternates, _, _)| names_provider_in_stage(name, alternates, provider))
            .collect();
        let stage = stages
            .iter()
            .find(|(name, alternates, requested, _)| {
                names_provider_in_stage(name, alternates, provider)
                    && self.resolve_provider_model(provider, requested) == model
            })
            .or_else(|| stages.first())?;
        stage.3
    }

    /// The cycle chain at `base` raised for repeated tool-call batches.
    ///
    /// Every request claims the next slot, including tool follow-ups in the same thread.
    /// The slot travels with its request so concurrent completions cannot overwrite it.
    pub(crate) fn cycle_chain(
        &self,
        conv: &Conversation,
        base: EffortLevel,
    ) -> Result<(Decision, CycleSlot), ChainError> {
        let thread_key = conv.cycle_key();
        let claimed = self.cycle_cursors.claim(thread_key, |current| current + 1);
        let (decision, offsets) =
            self.cycle_decision(base.escalated(conv.trailing_tool_repeats()), claimed)?;
        Ok((
            decision,
            CycleSlot {
                thread_key,
                claimed,
                offsets,
            },
        ))
    }

    /// Selects one eligible cycle candidate at random for auto-estimator fallback.
    ///
    /// # Errors
    ///
    /// Returns [`ChainError::NoLevelModels`] when no configured cycle candidate is active.
    pub(crate) fn random_cycle_decision(
        &self,
        conv: &Conversation,
        base: EffortLevel,
    ) -> Result<Decision, ChainError> {
        let level = base.escalated(conv.trailing_tool_repeats());
        let mut candidates = Vec::new();
        for selector in &self.cfg.global.cycling_models_order {
            if let Some(candidate) = self.cycle_selector_candidate(selector, level) {
                candidates.push(LevelCandidate {
                    provider: candidate.provider.as_str().to_owned(),
                    attempts: vec![candidate],
                });
            }
        }
        if self.cfg.global.cycling_models_order.is_empty() {
            candidates = self.level_candidates(level);
        }
        if candidates.is_empty() {
            return Err(ChainError::NoLevelModels { level });
        }
        let index = rand::random_range(0..candidates.len());
        let candidate = candidates.swap_remove(index);
        let selected = candidate
            .attempts
            .first()
            .map(|attempt| format!("{}.{}", attempt.provider.as_str(), attempt.model))
            .unwrap_or_default();
        Ok(Decision {
            steps: candidate
                .attempts
                .into_iter()
                .map(CycleCandidate::into_step)
                .collect(),
            reason: format!("auto: random cycle model {selected}"),
            min_tier: None,
            effort: Some(level),
        })
    }

    /// Moves the thread's ring past the model that served this request, including failed slots.
    fn resume_cycle_after(&self, slot: &CycleSlot, served: usize) {
        let offset = slot.offsets.get(served).copied().unwrap_or(0);
        self.cycle_cursors
            .advance_to(slot.thread_key, slot.claimed + offset + 1);
    }

    /// A configured order is global: levels change effort, never membership or turn count.
    /// Repeated selectors weight the slots; failure visits each distinct candidate once,
    /// starting at the claimed slot. Also returns each step's ring offset from that slot.
    fn cycle_decision(
        &self,
        level: EffortLevel,
        claimed: usize,
    ) -> Result<(Decision, Vec<usize>), ChainError> {
        let mut ordered: Vec<LevelCandidate> = Vec::new();
        let mut starts: Vec<usize> = Vec::new();
        for selector in &self.cfg.global.cycling_models_order {
            if let Some(candidate) = self.cycle_selector_candidate(selector, level) {
                let provider = candidate.provider.as_str().to_owned();
                starts.push(intern_level_candidate(
                    &mut ordered,
                    LevelCandidate {
                        attempts: vec![candidate],
                        provider,
                    },
                ));
            }
        }
        if self.cfg.global.cycling_models_order.is_empty() {
            for candidate in self.level_candidates(level) {
                starts.push(intern_level_candidate(&mut ordered, candidate));
            }
        }
        if starts.is_empty() {
            return Err(ChainError::NoLevelModels { level });
        }
        let ring_len = starts.len();
        starts.rotate_left(claimed % ring_len);
        let mut remaining: Vec<Option<LevelCandidate>> = ordered.into_iter().map(Some).collect();
        let mut scheduled: Vec<(CycleCandidate, usize)> = Vec::new();
        for (offset, index) in starts.into_iter().enumerate() {
            if let Some(candidate) = remaining[index].take() {
                for attempt in candidate.attempts {
                    if !scheduled.iter().any(|(known, _)| *known == attempt) {
                        scheduled.push((attempt, offset));
                    }
                }
            }
        }
        let (steps, offsets) = scheduled
            .into_iter()
            .map(|(candidate, offset)| (candidate.into_step(), offset))
            .unzip();
        Ok((
            Decision {
                steps,
                reason: format!("cycle: auto effort {}, round-robin", level.profile_name()),
                min_tier: None,
                effort: Some(level),
            },
            offsets,
        ))
    }

    fn coverage_decision(&self, conv: &Conversation) -> Decision {
        let coverage = &self.cfg.coverage;
        let rung = classify::coverage_rung(conv, coverage.attempts_per_rung, coverage.ladder.len());
        let rest = coverage.ladder.get(rung..).unwrap_or_default();
        let mut steps: Vec<Step> = rest
            .iter()
            .map(|r| match &r.provider {
                LadderProvider::Openai => Step::ProfileProvider {
                    provider: ProfileProvider::Openai,
                    model: r.model.clone(),
                    effort: None,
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
                            effort: None,
                        }
                    } else {
                        Step::Tier {
                            tier: Tier::Cloud,
                            models: Some(vec![r.model.clone()]),
                        }
                    }
                }
                LadderProvider::Definition(name) => Step::Provider {
                    name: name.clone(),
                    model: r.model.clone(),
                    effort: None,
                },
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
            effort: None,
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
            cache.put_async(key, events).await;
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
            // Every backend stream ends with `Done` or an error, so the end-of-stream
            // error only documents that contract; it is built eagerly because the loop
            // only spins over the few held-back reasoning/usage events.
            let ev = s.next().await.unwrap_or(Err(BackendError::Stream(
                "the stream ended before an answer".into(),
            )))?;
            let answered = is_answer(&ev);
            held.push(ev);
            if answered {
                break;
            }
        }
        let first = held.remove(0);
        let rest = futures_util::stream::iter(held.into_iter().map(Ok::<_, BackendError>)).chain(s);
        Ok((first, Box::pin(rest) as EventStream))
    };
    match tokio::time::timeout(first_timeout, run).await {
        Ok(r) => r,
        Err(_) => Err(BackendError::Timeout(
            format!("no answer within {}s", first_timeout.as_secs()).into(),
        )),
    }
}

/// Events that show the model is actually answering. Reasoning, usage and router
/// progress do not: a silent thinking model would otherwise pass as started.
fn is_answer(ev: &Event) -> bool {
    matches!(ev, Event::Text(_) | Event::ToolCall(_) | Event::Done(_))
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::{App, Bill, Cloud, Step, Target, Tier, extend_unique_steps};
    use crate::config::Config;

    #[test]
    fn learned_steps_are_deduplicated_against_existing_steps() {
        let shared = Step::Provider {
            name: "openai".into(),
            model: "model".into(),
            effort: None,
        };
        let another = Step::Provider {
            name: "anthropic".into(),
            model: "model".into(),
            effort: None,
        };
        let mut steps = vec![shared.clone()];
        extend_unique_steps(&mut steps, [shared, another.clone()]);
        assert_eq!(
            steps,
            [
                Step::Provider {
                    name: "openai".into(),
                    model: "model".into(),
                    effort: None,
                },
                another,
            ]
        );
    }

    #[test]
    fn ambiguous_model_billing_is_not_used_for_learning() {
        let directory = tempfile::tempdir().expect("stats test directory should be created");
        let mut config = Config::from_toml_str(include_str!("../../../config.example.toml"))
            .expect("example config should parse");
        config.router.log_decisions.clear();
        config.router.ollama_catalog_path = directory
            .path()
            .join("ollama-models.json")
            .to_string_lossy()
            .into_owned();
        let app = App::new(config).expect("test app should initialize");
        let bill = Bill::default();
        bill.add_priced("openai", "shared-model", 100);
        bill.add_priced("anthropic", "shared-model", 200);
        let target = Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: "api.openai.com".into(),
            model: "shared-model".into(),
        };

        app.record_routing_stats(&target, &bill);

        assert!(
            app.stats.estimates(crate::health::now_unix()).is_empty(),
            "a model name shared by multiple billing providers is ambiguous"
        );
    }

    /// Builds a config whose profiles satisfy the auto-effort rules, so only `body` matters.
    fn config_with(body: &str) -> Config {
        let profiles: String = ["standard", "medium", "extra", "max"]
            .iter()
            .map(|level| {
                format!(
                    "[[profiles]]\nname = \"{level}\"\n\n  [[profiles.stages]]\n  name = \"{level}-stage\"\n  provider = \"unused\"\n  model = \"unused-model\"\n\n"
                )
            })
            .collect();
        let text = format!(
            "[[provider.definition]]\nname = \"unused\"\nbackend = \"openai\"\nmodels = [{{ id = \"unused-model\" }}]\n\n{body}\n{profiles}"
        );
        Config::from_toml_str(&text).expect("test config should parse")
    }

    fn local_ollama_target(model: &str) -> Target {
        Target::Ollama {
            tier: Tier::Local,
            host: "http://127.0.0.1:9".into(),
            model: model.into(),
        }
    }

    #[tokio::test]
    async fn stuck_model_keeps_earlier_candidates_in_prefix() {
        let app = App::new(config_with(
            "[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:9\"]\nmodels = [\"alpha\", \"beta\", \"gamma\", \"delta\"]\n",
        ))
        .expect("test app should initialize");
        let steps = vec![Step::Tier {
            tier: Tier::Local,
            models: None,
        }];

        let advanced = app
            .advance_chain_after_target(steps, &local_ollama_target("beta"))
            .await;

        assert_eq!(
            advanced,
            vec![
                Step::Tier {
                    tier: Tier::Local,
                    models: Some(vec!["gamma".into(), "delta".into()]),
                },
                Step::Tier {
                    tier: Tier::Local,
                    models: Some(vec!["alpha".into()]),
                },
            ]
        );
    }

    #[tokio::test]
    async fn stuck_model_in_provider_only_ollama_uses_provider_models() {
        let app = App::new(config_with(
            "[[provider.definition]]\nname = \"ollama\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:9\"]\nmodels = [{ id = \"alpha\" }, { id = \"beta\" }]\n",
        ))
        .expect("test app should initialize");
        let steps = vec![Step::Tier {
            tier: Tier::Local,
            models: None,
        }];

        let advanced = app
            .advance_chain_after_target(steps, &local_ollama_target("alpha"))
            .await;

        assert_eq!(
            advanced,
            vec![Step::Tier {
                tier: Tier::Local,
                models: Some(vec!["beta".into()]),
            }]
        );
    }

    #[test]
    fn ollama_startup_hosts_keeps_models_for_a_host_listed_by_two_tiers() {
        let app = App::new(config_with(
            "[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:9\"]\nmodels = [\"alpha\"]\n\n[[tiers]]\nname = \"remote\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:9\"]\n",
        ))
        .expect("test app should initialize");

        let hosts = app.ollama_startup_hosts();

        assert_eq!(hosts.len(), 1);
        assert_eq!(hosts[0].0.as_ref(), "http://127.0.0.1:9");
        assert_eq!(hosts[0].1.as_ref(), ["alpha".to_owned()]);
    }

    #[tokio::test]
    async fn cloud_batch_dispatches_to_every_supported_backend() {
        use crate::config::Dialect;
        use crate::ir::{Conversation, Message, Role};
        use std::borrow::Cow;
        use std::sync::Arc;

        let client = reqwest::Client::new();
        let base_url = "http://127.0.0.1:0/v1";
        let body = serde_json::json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        });
        let conversation = || Conversation {
            messages: vec![Message::text(Role::User, "hello")],
            tools: Vec::new(),
        };
        let clouds = [
            Cloud::Compat(
                crate::backends::compat::Compat::new(
                    client.clone(),
                    base_url,
                    Some("key".into()),
                    Dialect::Generic,
                )
                .with_openrouter_preferences(true, None),
                body.clone(),
                true,
            ),
            Cloud::Openai(
                crate::backends::openai::Openai::new(client.clone(), base_url, "key".into()),
                body.clone(),
                true,
            ),
            Cloud::Anthropic(
                crate::backends::anthropic::Anthropic::new(
                    client.clone(),
                    base_url,
                    "key".into(),
                    crate::backends::NativeOpts::default(),
                    Arc::new(crate::artifacts::Artifacts::new(8)),
                ),
                Cow::Owned(conversation()),
                true,
            ),
            Cloud::Gemini(
                crate::backends::gemini::Gemini::new(
                    client.clone(),
                    base_url,
                    "key".into(),
                    crate::backends::NativeOpts::default(),
                    Arc::new(crate::artifacts::Artifacts::new(8)),
                ),
                Cow::Owned(conversation()),
                true,
            ),
            Cloud::Mistral(
                crate::backends::mistral::Mistral::new(client, base_url, "key".into()),
                body,
                true,
            ),
        ];

        for cloud in clouds {
            assert!(
                cloud
                    .open("mock-model", &crate::openai::Params::default())
                    .await
                    .is_err()
            );
        }
    }
}
