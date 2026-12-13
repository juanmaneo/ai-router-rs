#![deny(clippy::unwrap_used, clippy::expect_used)]
//! TOML configuration: types, defaults and startup validation.
//!
//! Validation mirrors the Python agent's `load_config`: every problem is
//! reported with the offending key, and nothing that depends on the network
//! (model presence, API reachability) is checked here, so the router starts
//! even when Ollama or the internet is down.

pub use crate::crypto::CryptoError;
use crate::effort::EffortLevel;
use crate::{lang, prompts};
use ai_router_shared::Tier;
use ai_router_shared::scorer::{Scorer, Weights};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

#[derive(Debug, thiserror::Error)]
/// Configuration loading or validation failure.
pub enum ConfigError {
    /// The configuration file could not be read.
    #[error("cannot read config file {0}: {1}")]
    Read(PathBuf, #[source] std::io::Error),
    /// The API-key file could not be read.
    #[error("cannot read API keys file {0}: {1}")]
    ApiKeysRead(PathBuf, #[source] std::io::Error),
    /// The API-key file contains invalid TOML.
    #[error("invalid API keys file {0}: {1}")]
    ApiKeysParse(PathBuf, #[source] toml::de::Error),
    /// A cached API-key file failure, shared without losing its original cause.
    #[error("config: {0}")]
    CachedApiKeys(#[source] Arc<ConfigError>),
    /// The configuration text contains invalid TOML.
    #[error("invalid TOML: {0}")]
    Parse(#[from] toml::de::Error),
    /// The `router.weights` file could not be read.
    #[error("config: router.weights: cannot read {0}: {1}")]
    WeightsRead(PathBuf, #[source] std::io::Error),
    /// The `router.weights` file is not a valid scorer weights file.
    #[error("config: {0}: {1}")]
    WeightsParse(PathBuf, #[source] ai_router_shared::scorer::ScorerError),
    /// The built-in scorer weights were rejected. Unreachable in practice: the defaults are constants.
    #[error("config: built-in scorer weights are invalid: {0}")]
    BuiltinWeights(#[source] ai_router_shared::scorer::ScorerError),
    /// The configured listener is not a socket address.
    #[error(
        "config: server.listen `{listen}` is not a socket address like 127.0.0.1:8787: {source}"
    )]
    ListenAddr {
        /// The configured listener text that failed to parse.
        listen: String,
        /// The socket-address parser's original error.
        #[source]
        source: std::net::AddrParseError,
    },
    /// The parsed configuration violates a router constraint.
    #[error("config: {0}")]
    Invalid(String),
}

impl ConfigError {
    /// Returns the underlying I/O error kind, including for cached API-key failures.
    #[must_use]
    pub fn kind(&self) -> Option<std::io::ErrorKind> {
        match self {
            Self::Read(_, source) | Self::ApiKeysRead(_, source) | Self::WeightsRead(_, source) => {
                Some(source.kind())
            }
            Self::CachedApiKeys(source) => source.kind(),
            Self::ApiKeysParse(..)
            | Self::Parse(_)
            | Self::WeightsParse(..)
            | Self::BuiltinWeights(_)
            | Self::ListenAddr { .. }
            | Self::Invalid(_) => None,
        }
    }

    /// Returns the original operating-system error code, when available.
    #[must_use]
    pub fn raw_os_error(&self) -> Option<i32> {
        match self {
            Self::Read(_, source) | Self::ApiKeysRead(_, source) | Self::WeightsRead(_, source) => {
                source.raw_os_error()
            }
            Self::CachedApiKeys(source) => source.raw_os_error(),
            Self::ApiKeysParse(..)
            | Self::Parse(_)
            | Self::WeightsParse(..)
            | Self::BuiltinWeights(_)
            | Self::ListenAddr { .. }
            | Self::Invalid(_) => None,
        }
    }
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, ConfigError> {
    Err(ConfigError::Invalid(msg.into()))
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
/// Router configuration deserialized from TOML and validated before use.
pub struct Config {
    #[serde(default)]
    /// Listener and request-authentication settings.
    pub server: ServerConfig,
    #[serde(default)]
    /// Routing policy, timeouts, logging, and model-catalog settings.
    pub router: RouterConfig,
    #[serde(default)]
    /// Legacy backend tiers used by existing routes.
    pub tiers: Vec<TierConfig>,
    /// Legacy cloud fallback configuration.
    pub cloud: Option<CloudConfig>,
    #[serde(default)]
    /// Prompt pipeline definitions selected for matching requests.
    pub profiles: Vec<ProfileConfig>,
    /// Autocomplete model and fallback settings.
    pub completion: Option<CompletionConfig>,
    /// Prompt/response cache in front of every model call. Absent = no caching.
    pub cache: Option<CacheConfig>,
    /// Escalation for "reach 100% coverage" requests sent to `auto`.
    #[serde(default)]
    pub coverage: CoverageConfig,
    #[serde(default)]
    /// User-provided overrides for named stage prompt templates.
    pub prompts: BTreeMap<String, String>,
    #[serde(default)]
    /// Provider definitions and their enablement and priority settings.
    pub provider: ProviderSection,
    #[serde(default)]
    /// Global model denial and cycle-order settings.
    pub global: GlobalConfig,
    #[serde(default)]
    /// Online price sources used for the per-request cost estimate.
    pub pricing: PricingConfig,
    /// Opt-in OpenRouter spend reconciliation.
    #[serde(default)]
    pub analytics: AnalyticsConfig,
}

/// Whether to show a random citation, backend reasoning, or neither. The
/// protocol field used for reasoning is handled internally by the router.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningField {
    #[default]
    /// Include a randomly selected citation in the client-facing reasoning field.
    Citation,
    /// Expose the backend reasoning in the client-facing reasoning field.
    Reasoning,
    /// Hide reasoning from the client completely.
    None,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
/// HTTP listener and client-facing reasoning configuration.
pub struct ServerConfig {
    #[serde(default = "d_listen")]
    /// Socket address on which the HTTP server listens.
    pub listen: String,
    #[serde(default)]
    /// Environment-variable name for a master secret in `apikeys.toml` or the environment.
    pub auth_secret_env: Option<String>,
    #[serde(default)]
    /// Opt-in encryption for decision logs and disk cache values; requires `auth_secret_env`.
    pub encrypt_storage: bool,
    #[serde(default)]
    /// Selects citation, backend reasoning, or no client-facing reasoning.
    pub reasoning_field: ReasoningField,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: d_listen(),
            auth_secret_env: None,
            encrypt_storage: false,
            reasoning_field: ReasoningField::default(),
        }
    }
}

/// Resolved client and storage keys derived from the configured master secret.
pub struct ResolvedAuth {
    bearer_token: String,
    storage_key: Arc<crate::crypto::StorageKey>,
}

impl std::fmt::Debug for ResolvedAuth {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResolvedAuth")
            .field("bearer_token", &"[REDACTED]")
            .field("storage_key", &"[REDACTED]")
            .finish()
    }
}

impl ResolvedAuth {
    /// Returns the derived bearer token clients use to authenticate.
    #[must_use]
    pub fn bearer_token(&self) -> &str {
        &self.bearer_token
    }

    pub(crate) fn storage_key(&self) -> &Arc<crate::crypto::StorageKey> {
        &self.storage_key
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
/// Model used to estimate profile-stage timeouts and the auto-effort level.
pub enum TimeoutEstimatorModel {
    #[default]
    /// Use the built-in GPT-6 Luna timeout estimator.
    Gpt6Luna,
    /// Use the Anthropic Claude Haiku timeout estimator.
    Haiku55,
    /// Use the local Nemotron 3.5 Lightning timeout estimator.
    Nemotron35Lightning,
    /// Use GPT-6 Luna through OpenRouter.
    OpenRouterLuna,
    /// Use Claude Haiku through OpenRouter.
    OpenRouterHaiku,
    /// Use Gemini 4 Hydrogen through the Gemini provider.
    GeminiHydrogen,
    /// Use a model or alias from a named provider definition.
    Provider(String),
}

impl<'de> Deserialize<'de> for TimeoutEstimatorModel {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::de::Deserializer<'de>,
    {
        let name = String::deserialize(deserializer)?;
        Ok(match name.as_str() {
            "gpt-6-luna" => Self::Gpt6Luna,
            "claude-haiku-5-5" => Self::Haiku55,
            "nemotron-3.5-lightning:latest" => Self::Nemotron35Lightning,
            "openrouter.luna" => Self::OpenRouterLuna,
            "openrouter.haiku" => Self::OpenRouterHaiku,
            "gemini-4-hydrogen" => Self::GeminiHydrogen,
            other => Self::Provider(other.to_owned()),
        })
    }
}

impl TimeoutEstimatorModel {
    /// Returns the API model identifier corresponding to this estimator choice.
    #[must_use]
    pub fn model_id(&self) -> &str {
        match self {
            Self::Gpt6Luna => "gpt-6-luna",
            Self::Haiku55 => "claude-haiku-5-5",
            Self::Nemotron35Lightning => "nemotron-3.5-lightning:latest",
            Self::OpenRouterLuna => "openai/gpt-6-luna",
            Self::OpenRouterHaiku => "anthropic/claude-haiku-5.5",
            Self::GeminiHydrogen => "gemini-4-hydrogen",
            Self::Provider(selector) => selector
                .split_once('.')
                .map_or("", |(_, requested)| requested),
        }
    }

    /// Returns the provider part of a custom `<provider>.<model-or-alias>` choice;
    /// empty for built-in choices and malformed selectors.
    #[must_use]
    pub fn provider_name(&self) -> &str {
        match self {
            Self::Provider(selector) => selector
                .split_once('.')
                .map_or("", |(provider, _)| provider),
            _ => "",
        }
    }

    /// The value this choice takes in the configuration file.
    #[must_use]
    pub fn config_name(&self) -> &str {
        match self {
            Self::OpenRouterLuna => "openrouter.luna",
            Self::OpenRouterHaiku => "openrouter.haiku",
            Self::Provider(selector) => selector,
            other => other.model_id(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
/// How ordinary `auto` chooses its candidate pool.
pub enum AutoStrategy {
    /// Use the local transparent scorer; no additional model call is made.
    #[default]
    Scorer,
    /// Ask the configured estimator for an effort level; failures fall back to the scorer.
    Estimator,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
/// Policy for ordinary `auto` requests.
pub struct AutoConfig {
    /// `scorer` (default) or opt-in `estimator`.
    pub strategy: AutoStrategy,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
/// Controls model-based estimates for profile-stage deadlines and optional auto-effort selection.
pub struct TimeoutEstimatorConfig {
    /// Whether to ask the estimator; off by default because each estimate is a model call.
    pub enabled: bool,
    /// Provider model used to produce each estimate; accepts a built-in name or
    /// `<provider>.<model-or-alias>` from `[[provider.definition]]`.
    pub model: TimeoutEstimatorModel,
    /// Models tried in order when `model` fails or its provider is disabled.
    pub alternate_models: Vec<TimeoutEstimatorModel>,
    /// Hard deadline for the estimator call itself; it never estimates this value.
    pub timeout_seconds: u64,
    /// Minimum budget accepted from the estimator, unless a stage/global cap is lower.
    pub min_stage_timeout_seconds: u64,
    /// Absolute ceiling for one profile stage, even if the stage asks for more.
    pub max_stage_timeout_seconds: u64,
}

impl Default for TimeoutEstimatorConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model: TimeoutEstimatorModel::default(),
            alternate_models: Vec::new(),
            timeout_seconds: d_estimator_timeout(),
            min_stage_timeout_seconds: d_min_stage_timeout(),
            max_stage_timeout_seconds: d_max_stage_timeout(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
/// Vendor price pages fetched at startup and refreshed in the background.
/// An empty URL disables that source; its models are then priced as unknown.
pub struct PricingConfig {
    /// Seconds between refreshes; 0 fetches only at startup.
    pub refresh_seconds: u64,
    /// OpenAI pricing page (Markdown).
    pub openai_url: String,
    /// Anthropic pricing page (Markdown).
    pub anthropic_url: String,
    /// Gemini API pricing page (Markdown).
    pub gemini_url: String,
    /// OpenRouter model list (JSON with per-token prices).
    pub openrouter_url: String,
}

impl Default for PricingConfig {
    fn default() -> Self {
        Self {
            refresh_seconds: d_pricing_refresh(),
            openai_url: "https://developers.openai.com/api/docs/pricing.md".into(),
            anthropic_url: "https://platform.claude.com/docs/en/about-claude/pricing.md".into(),
            gemini_url: "https://ai.google.dev/gemini-api/docs/pricing.md.txt".into(),
            openrouter_url: "https://openrouter.ai/api/v1/models".into(),
        }
    }
}

/// Sparse OpenRouter Analytics snapshots for the router's inference key.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AnalyticsConfig {
    /// Whether to reconcile OpenRouter spend.
    pub enabled: bool,
    /// Seconds between pulls; zero is startup only.
    pub refresh_seconds: u32,
    /// Environment or local API-key-file entry for a read-only management key.
    pub management_key_env: String,
    /// Hash of the dedicated OpenRouter inference key, not the key itself.
    pub key_hash: Option<String>,
}

impl Default for AnalyticsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            refresh_seconds: 86_400,
            management_key_env: "OPENROUTER_MANAGEMENT_KEY".into(),
            key_hash: None,
        }
    }
}

fn d_pricing_refresh() -> u64 {
    86_400
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
/// Global routing, health, timeout, logging, and Ollama settings.
pub struct RouterConfig {
    /// Scoring weights (TOML, see `router-model init`). The built-in weights
    /// are used while unset.
    pub weights: Option<String>,
    /// Decision log path (JSONL). Empty string disables it.
    #[serde(default = "d_log")]
    pub log_decisions: String,
    #[serde(default = "d_health_ttl")]
    /// Seconds a backend health result remains fresh.
    pub health_ttl_seconds: u64,
    #[serde(default = "d_breaker_failures")]
    /// Consecutive failures that open a backend circuit breaker.
    pub breaker_failures: u32,
    #[serde(default = "d_breaker_cooldown")]
    /// Seconds an open circuit breaker waits before retrying.
    pub breaker_cooldown_seconds: u64,
    #[serde(default = "d_net_ttl")]
    /// Seconds a network probe result remains fresh.
    pub network_probe_ttl_seconds: u64,
    #[serde(default = "d_sticky_ttl")]
    /// Seconds a client remains pinned to its selected backend.
    pub sticky_ttl_seconds: u64,
    #[serde(default = "d_connect_timeout")]
    /// Maximum seconds allowed to establish a backend connection.
    pub connect_timeout_seconds: u64,
    /// Time allowed until the first event of a backend stream arrives. Local
    /// models can need tens of seconds to load, hence the generous default.
    #[serde(default = "d_first_event_timeout")]
    pub first_event_timeout_seconds: u64,
    /// Refresh the persistent Ollama model catalog in the background. Zero means startup only.
    #[serde(default = "d_ollama_catalog_refresh")]
    pub ollama_catalog_refresh_seconds: u64,
    /// Keep the startup-preloaded Ollama model resident for this long (`-1` means indefinitely).
    #[serde(default = "d_ollama_startup_keep_alive")]
    pub ollama_startup_keep_alive: String,
    /// Where the persistent Ollama model catalog lives. Empty means the default
    /// `~/.local/share/ai-router/ollama-models.json`. The monthly spend ledger
    /// (`ollama-models.spend.json`) is stored beside it.
    #[serde(default)]
    pub ollama_catalog_path: String,
    #[serde(default)]
    /// Policy used by ordinary `auto` routing. The scorer is local and deterministic.
    pub auto: AutoConfig,
    #[serde(default)]
    /// Model and bounds used for profile-stage timeouts and optional auto estimation.
    pub timeout_estimator: TimeoutEstimatorConfig,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            weights: None,
            log_decisions: d_log(),
            health_ttl_seconds: d_health_ttl(),
            breaker_failures: d_breaker_failures(),
            breaker_cooldown_seconds: d_breaker_cooldown(),
            network_probe_ttl_seconds: d_net_ttl(),
            sticky_ttl_seconds: d_sticky_ttl(),
            connect_timeout_seconds: d_connect_timeout(),
            first_event_timeout_seconds: d_first_event_timeout(),
            ollama_catalog_refresh_seconds: d_ollama_catalog_refresh(),
            ollama_startup_keep_alive: d_ollama_startup_keep_alive(),
            ollama_catalog_path: String::new(),
            auto: AutoConfig::default(),
            timeout_estimator: TimeoutEstimatorConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Backend protocol used by a tier or provider.
pub enum BackendKind {
    /// Use the Ollama native API.
    Ollama,
    /// Use the OpenAI API.
    Openai,
    /// Use an OpenAI-compatible endpoint.
    OpenaiCompat,
    /// Anthropic's own Messages API: thinking, signatures, prompt caching.
    Anthropic,
    /// Gemini's own `streamGenerateContent`: thoughts and thought signatures.
    Gemini,
    /// Mistral's native streaming API, with `MISTRAL_API_KEY`.
    Mistral,
}

impl BackendKind {
    /// Returns the configuration spelling for this backend.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            BackendKind::Ollama => "ollama",
            BackendKind::Openai => "openai",
            BackendKind::OpenaiCompat => "openai_compat",
            BackendKind::Anthropic => "anthropic",
            BackendKind::Gemini => "gemini",
            BackendKind::Mistral => "mistral",
        }
    }
}

/// Anthropic prompt caching: the lifetime of the cache entry each request writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
pub enum PromptCache {
    #[default]
    #[serde(rename = "5m")]
    /// Write Anthropic prompt-cache entries with a five-minute lifetime.
    FiveMinutes,
    /// Costs 2x on writes instead of 1.25x; for threads that pause longer than 5 minutes.
    #[serde(rename = "1h")]
    OneHour,
    #[serde(rename = "off")]
    /// Disable Anthropic prompt caching.
    Off,
}

/// OpenAI request processing tiers that can be selected per provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenaiServiceTier {
    /// Lower-cost processing with slower responses and occasional unavailability.
    Flex,
}

impl OpenaiServiceTier {
    /// The value sent to the OpenAI API.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Flex => "flex",
        }
    }
}

/// Wire quirks of an OpenAI-compatible endpoint (see `render`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Dialect {
    #[default]
    /// Use the generic OpenAI-compatible request and response format.
    Generic,
    /// Use Anthropic-compatible request and response conventions.
    Anthropic,
    /// Use Gemini-compatible request and response conventions.
    Gemini,
    /// api.openai.com: newer models reject `max_tokens` and take `max_completion_tokens`.
    Openai,
}

impl Dialect {
    /// The dialect for an OpenAI-compatible base URL: `Openai` only for api.openai.com,
    /// so other hosts keep the generic `max_tokens` wire format.
    #[must_use]
    pub fn for_openai_base_url(base_url: &str) -> Self {
        if url_host(base_url).as_deref() == Some("api.openai.com") {
            Dialect::Openai
        } else {
            Dialect::Generic
        }
    }
}

/// Legacy tier-based route configuration. Provider definitions are preferred for endpoint,
/// credential, and model selection; tiers remain supported for existing routes and autocomplete.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierConfig {
    /// Legacy tier selected by routes and autocomplete.
    pub name: Tier,
    /// Backend protocol used for this tier.
    pub backend: BackendKind,
    /// Ollama only: base URLs, tried in order.
    #[serde(default)]
    pub hosts: Vec<String>,
    /// openai_compat only.
    pub base_url: Option<String>,
    /// Environment variable name from which to resolve the API key.
    pub api_key_env: Option<String>,
    /// Literal API key, taking precedence over file and environment sources.
    pub api_key: Option<String>,
    #[serde(default)]
    /// Wire-format variant for an OpenAI-compatible backend.
    pub dialect: Dialect,
    /// Ollama models are ordered candidates: installed models are attempted in
    /// order until one starts; for openai_compat the first entry is used.
    #[serde(default)]
    pub models: Vec<String>,
    /// Context window used by the "prompt does not fit" hard rule.
    pub num_ctx: Option<u32>,
    /// Ollama model residency duration after a request.
    pub keep_alive: Option<String>,
    /// Overrides runtime tool-capability detection (`/api/show`).
    pub supports_tools: Option<bool>,
    /// Model IDs from this endpoint that accept images.
    #[serde(default)]
    pub image_models: Vec<String>,
    /// Ollama: override the model's `think` setting. Unset follows Zed's default
    /// (thinking off unless the request sets `reasoning_effort`); `true` opts in,
    /// and `false` forces it off.
    pub think: Option<bool>,
    /// anthropic: `output_config.effort` (low, medium, high, xhigh, max). Unset = the
    /// model's default.
    pub effort: Option<String>,
    /// gemini: `thinkingConfig.thinkingLevel` (minimal, low, medium, high, xhigh). Unset =
    /// the model's default.
    pub thinking_level: Option<String>,
    /// anthropic: provider prompt caching, "5m" (default), "1h" or "off".
    #[serde(default)]
    pub prompt_cache: PromptCache,
    /// anthropic, gemini: output limit when the request sets none. Thinking counts
    /// toward it.
    pub max_tokens: Option<u32>,
}

/// Legacy cloud-tier fallback configuration. Provider definitions are preferred for
/// new configs; these overrides remain supported for existing tier-based routes.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CloudConfig {
    /// Optional OpenAI-compatible hop after the primary legacy cloud tier.
    pub openai_fallback: Option<OpenaiFallback>,
    /// Optional secondary cloud provider after the primary tier and optional OpenAI fallback.
    pub quota_fallback: Option<QuotaFallback>,
}

/// Legacy OpenAI-compatible fallback used after the primary cloud tier.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenaiFallback {
    /// HTTP(S) base URL of the OpenAI-compatible fallback.
    pub base_url: String,
    /// Environment variable name from which to resolve the API key.
    pub api_key_env: Option<String>,
    /// Literal API key, taking precedence over file and environment sources.
    pub api_key: Option<String>,
    /// Ordered model identifiers available on this fallback.
    pub models: Vec<String>,
    /// Model IDs from this fallback that accept images.
    #[serde(default)]
    pub image_models: Vec<String>,
    /// Context-window size used by prompt-fit routing.
    pub num_ctx: Option<u32>,
    /// Optional provider effort level sent with requests.
    pub effort: Option<String>,
    /// Default output-token limit when a request sets none.
    pub max_tokens: Option<u32>,
}

/// Legacy secondary cloud provider used after the primary tier and optional OpenAI fallback.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuotaFallback {
    /// Backend protocol used by this secondary cloud provider.
    pub backend: BackendKind,
    /// HTTP(S) base URL of the secondary provider.
    pub base_url: String,
    /// Environment variable name from which to resolve the API key.
    pub api_key_env: Option<String>,
    /// Literal API key, taking precedence over file and environment sources.
    pub api_key: Option<String>,
    #[serde(default = "d_gemini_dialect")]
    /// Wire-format variant used by this provider.
    pub dialect: Dialect,
    /// Ordered model identifiers available on this provider.
    pub models: Vec<String>,
    /// Model IDs from this fallback that accept images.
    #[serde(default)]
    pub image_models: Vec<String>,
    /// Context-window size used by prompt-fit routing.
    pub num_ctx: Option<u32>,
    #[serde(default = "d_quota_cooldown")]
    /// Seconds to wait before retrying this provider after a quota response.
    pub quota_cooldown_seconds: u64,
    /// Optional router-side budget, counted from response `usage`. In-memory:
    /// it restarts with the process.
    pub anthropic_tokens_per_month: Option<u64>,
    /// As on a tier.
    pub effort: Option<String>,
    /// Optional Gemini thinking level sent with requests.
    pub thinking_level: Option<String>,
    #[serde(default)]
    /// Anthropic prompt-cache lifetime for requests to this provider.
    pub prompt_cache: PromptCache,
    /// Default output-token limit when a request sets none.
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
/// Request category used to select a matching profile.
pub enum Task {
    /// Implementation or code-generation request.
    Codegen,
    /// Documentation-writing request.
    Docs,
    /// Request to increase test coverage.
    Coverage,
    /// General conversational request.
    Chat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
/// Source text supplied to a profile stage.
pub enum InputMode {
    #[default]
    #[serde(rename = "request")]
    /// Use the original user request as stage input.
    Request,
    #[serde(rename = "previous")]
    /// Use the preceding stage output as stage input.
    Previous,
    #[serde(rename = "request+previous")]
    /// Use both the original request and preceding stage output.
    RequestAndPrevious,
}

impl InputMode {
    /// Reports whether this mode includes a preceding stage output.
    #[must_use]
    pub fn uses_previous(self) -> bool {
        !matches!(self, InputMode::Request)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Provider family selectable by a profile stage.
pub enum ProfileProvider {
    /// Use the OpenAI profile provider.
    Openai,
    /// Use the Anthropic profile provider.
    Anthropic,
    /// Mistral's native API, with `MISTRAL_API_KEY`.
    Mistral,
}

impl ProfileProvider {
    /// Returns the provider name used in configuration and lookups.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ProfileProvider::Openai => "openai",
            ProfileProvider::Anthropic => "anthropic",
            ProfileProvider::Mistral => "mistral",
        }
    }
}

/// One provider model, with its optional local alias and image capability.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDefinition {
    /// Non-blank model ID sent to the provider, unique within its definition.
    pub id: String,
    /// Optional provider-local name selected as `<provider>.<alias>`.
    pub alias: Option<String>,
    /// Whether this model accepts images; defaults to false.
    #[serde(default)]
    pub support_image: bool,
}

/// OpenRouter's upstream selection order.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenRouterSort {
    /// Prefer the lowest-priced upstream provider.
    Price,
    /// Prefer the highest-throughput upstream provider.
    Throughput,
    /// Prefer the lowest-latency upstream provider.
    Latency,
}

impl OpenRouterSort {
    /// API string for this upstream sorting preference.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Price => "price",
            Self::Throughput => "throughput",
            Self::Latency => "latency",
        }
    }
}

/// Maximum OpenRouter token prices and request/image costs.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OpenRouterMaxPrice {
    /// Maximum prompt-token price in USD per million tokens.
    pub prompt: Option<f64>,
    /// Maximum completion-token price in USD per million tokens.
    pub completion: Option<f64>,
    /// Maximum per-request price for providers with request-based pricing.
    pub request: Option<f64>,
    /// Maximum per-image price.
    pub image: Option<f64>,
}

/// Minimum provider throughput required by OpenRouter.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OpenRouterMinThroughput {
    /// Minimum p90 throughput in tokens per second.
    pub p90: Option<f64>,
}

/// Optional upstream constraints for an OpenRouter provider definition.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OpenRouterPreferences {
    /// Override the default price sort with price, throughput or latency ordering.
    pub sort: Option<OpenRouterSort>,
    /// Hard token, request or image price ceiling.
    pub max_price: Option<OpenRouterMaxPrice>,
    /// Upstream provider slugs to exclude.
    pub ignore: Vec<String>,
    /// Allowed weight quantizations, for example `fp16` and `bf16`.
    pub quantizations: Vec<String>,
    /// Optional minimum throughput constraint.
    pub preferred_min_throughput: Option<OpenRouterMinThroughput>,
}

/// One `[[provider.definition]]` entry: the single place holding a provider's
/// enable switch, priority, endpoint and model allowlist. Built-in providers
/// (openai, anthropic, gemini, mistral, ollama, openrouter) may omit optional
/// endpoint details when defaults exist.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderDefinition {
    /// Unique provider name used to reference this definition.
    pub name: String,
    #[serde(default = "d_true")]
    /// Whether automatic routing may select this provider.
    pub enabled: bool,
    #[serde(default = "d_provider_priority")]
    /// Relative provider preference; lower values are selected first.
    pub priority: u32,
    /// Backend protocol implemented by this provider.
    pub backend: BackendKind,
    /// Required for `openai_compat` definitions other than `openrouter`, whose
    /// endpoint defaults to the OpenRouter API.
    pub base_url: Option<String>,
    /// Environment variable name from which to resolve the API key.
    pub api_key_env: Option<String>,
    /// Literal API key, taking precedence over file and environment sources.
    pub api_key: Option<String>,
    /// Ollama base URLs, tried in order.
    #[serde(default)]
    pub hosts: Vec<String>,
    /// Required model allowlist; only these configured models can be routed.
    #[serde(default)]
    pub models: Vec<ModelDefinition>,
    /// Context-window size used by prompt-fit routing.
    pub num_ctx: Option<u32>,
    /// Ollama only: how long a loaded model stays in memory after a request (for example `30m`, or `-1` to keep it loaded).
    pub keep_alive: Option<String>,
    /// Optional provider effort level sent with requests.
    pub effort: Option<String>,
    /// OpenAI only: opt into the lower-cost Flex processing tier.
    pub service_tier: Option<OpenaiServiceTier>,
    /// OpenRouter-only upstream cost and performance constraints.
    pub openrouter: Option<OpenRouterPreferences>,
    /// Anthropic prompt-cache lifetime; defaults to five minutes.
    #[serde(default)]
    pub prompt_cache: PromptCache,
    /// Default output-token limit when a request sets none.
    pub max_tokens: Option<u32>,
    /// Submit requests through the provider's asynchronous batch API instead of streaming.
    /// Supported for OpenAI, Anthropic, Gemini, Mistral, and OpenRouter only.
    #[serde(default)]
    pub batch: bool,
    /// Ollama only: override how long to wait for the first answer before
    /// skipping this model. Defaults to `router.first_event_timeout_seconds`.
    pub first_event_timeout_seconds: Option<u64>,
}

impl ProviderDefinition {
    /// The endpoint URL: the configured one, or the OpenRouter default for the
    /// `openrouter` definition.
    #[must_use]
    pub fn endpoint_url(&self) -> &str {
        match &self.base_url {
            Some(url) => url,
            None => match self.backend {
                BackendKind::Openai => OPENAI_BASE_URL,
                BackendKind::OpenaiCompat if self.name == "openrouter" => OPENROUTER_BASE_URL,
                BackendKind::Anthropic => ANTHROPIC_BASE_URL,
                BackendKind::Gemini => GEMINI_BASE_URL,
                BackendKind::Mistral => MISTRAL_BASE_URL,
                BackendKind::Ollama | BackendKind::OpenaiCompat => "",
            },
        }
    }

    /// Environment variable name from which to resolve the API key.
    #[must_use]
    pub fn api_key_env(&self) -> Option<&str> {
        self.api_key_env.as_deref().or_else(|| match self.backend {
            BackendKind::Openai => Some("OPENAI_API_KEY"),
            BackendKind::OpenaiCompat if self.name == "openrouter" => Some("OPENROUTER_API_KEY"),
            BackendKind::Anthropic => Some("ANTHROPIC_API_KEY"),
            BackendKind::Gemini => Some("GEMINI_API_KEY"),
            BackendKind::Mistral => Some("MISTRAL_API_KEY"),
            BackendKind::Ollama | BackendKind::OpenaiCompat => None,
        })
    }

    /// Iterates over configured model IDs in declaration order.
    pub fn model_ids(&self) -> impl Iterator<Item = &str> {
        self.models.iter().map(|model| model.id.as_str())
    }

    /// Iterates over `(alias, model_id)` pairs in declaration order.
    pub fn model_aliases(&self) -> impl Iterator<Item = (&str, &str)> {
        self.models.iter().filter_map(|model| {
            model
                .alias
                .as_deref()
                .map(|alias| (alias, model.id.as_str()))
        })
    }

    /// The model ID behind `alias`, if a model declares that alias.
    #[must_use]
    pub fn alias_target(&self, alias: &str) -> Option<&str> {
        self.model_aliases()
            .find(|(candidate, _)| *candidate == alias)
            .map(|(_, id)| id)
    }

    /// Reports the image flag for an exact model ID, without alias or Ollama normalization.
    /// Unlisted model IDs do not support images.
    #[must_use]
    pub fn supports_images(&self, model: &str) -> bool {
        self.models
            .iter()
            .any(|definition| definition.id == model && definition.support_image)
    }

    /// Resolves an inline alias, or accepts an exact configured model ID.
    #[must_use]
    pub fn resolve_model<'a>(&'a self, requested: &'a str) -> Option<std::borrow::Cow<'a, str>> {
        if let Some(model) = self.alias_target(requested) {
            return Some(std::borrow::Cow::Borrowed(model));
        }
        self.model_whitelisted(requested, model_matches)
            .then_some(std::borrow::Cow::Borrowed(requested))
    }

    fn model_whitelisted(&self, model: &str, matches: fn(&str, &str) -> bool) -> bool {
        self.model_ids().any(|allowed| matches(allowed, model))
    }

    fn validate_models(&self) -> Result<(), ConfigError> {
        let mut ids = HashSet::new();
        for id in self.model_ids() {
            if id.trim().is_empty() {
                return invalid(format!(
                    "provider `{}`: model id must not be blank",
                    self.name
                ));
            }
            if !ids.insert(id) {
                return invalid(format!(
                    "provider `{}`: model id `{id}` is defined twice",
                    self.name
                ));
            }
        }
        let mut aliases = HashSet::new();
        for (alias, model) in self.model_aliases() {
            if alias.trim().is_empty() || alias.contains('/') {
                return invalid(format!(
                    "provider `{}`: aliases must be non-empty names without `/`",
                    self.name
                ));
            }
            if !aliases.insert(alias) {
                return invalid(format!(
                    "provider `{}`: alias `{alias}` is defined twice",
                    self.name
                ));
            }
            if alias != model && ids.contains(alias) {
                return invalid(format!(
                    "provider `{}`: alias `{alias}` collides with another model id",
                    self.name
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
/// Global model restrictions and cycle-mode ordering.
pub struct GlobalConfig {
    #[serde(default)]
    /// Model identifiers excluded from routing across all providers.
    pub deny_models: Vec<String>,
    #[serde(default)]
    /// Global ordered `<provider>.<model-or-alias>` selectors for cycle candidates.
    /// Repeated selectors weight which candidate starts successive requests. A non-empty
    /// order excludes unlisted models; an empty order uses the active effort profile.
    pub cycling_models_order: Vec<String>,
    #[serde(default)]
    /// Use a random eligible cycle model for auto routing instead of the effort estimator.
    pub random_estimator: bool,
    #[serde(default)]
    /// Repeat the response citation immediately before the time line in the footer.
    pub citation_before_time: bool,
    #[serde(default)]
    /// Extra in-place retries after a server error or timeout, keyed by
    /// `<provider>.<model-or-alias>`. Unlisted cloud models retry once.
    pub model_retries: BTreeMap<String, u32>,
    #[serde(default = "d_quota_error_threshold")]
    /// Quota-classified errors per provider/model in one UTC day before that model is
    /// skipped until the next day. 0 disables the daily skip.
    pub quota_error_threshold: u32,
}

impl Default for GlobalConfig {
    fn default() -> Self {
        Self {
            deny_models: Vec::new(),
            cycling_models_order: Vec::new(),
            random_estimator: false,
            citation_before_time: false,
            model_retries: BTreeMap::new(),
            quota_error_threshold: d_quota_error_threshold(),
        }
    }
}

/// The `[[provider.definition]]` list: every provider, built-in or not, is
/// declared here with its own `enabled`, `priority` and `models`.
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ProviderSection {
    #[serde(default)]
    /// Provider entries that declare endpoints, models, enablement, and priority.
    pub definition: Vec<ProviderDefinition>,
}

fn d_true() -> bool {
    true
}

fn d_provider_priority() -> u32 {
    100
}

const OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
const OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";
const ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com/v1";
const GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
const MISTRAL_BASE_URL: &str = "https://api.mistral.ai/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Output checks applied to a profile stage.
pub enum Guard {
    /// Reject output with large size changes or newly unbalanced brackets.
    CodePreserving,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
/// Settings for one ordered stage in a profile pipeline.
pub struct StageConfig {
    /// Unique stage name within its profile.
    pub name: String,
    /// Legacy routing tier. New configurations should select a provider directly.
    pub tier: Option<Tier>,
    /// Model identifier or provider-local alias requested for a static stage.
    #[serde(default)]
    pub model: String,
    /// Routing pool selected from the named effort-level profile, not provider reasoning effort.
    /// Mutually exclusive with static model/provider/tier routing and provider `effort`.
    pub auto_effort: Option<EffortLevel>,
    #[serde(default = "d_prompt")]
    /// Named prompt template applied before the stage call.
    pub prompt: String,
    #[serde(default)]
    /// Selects whether the stage receives the request, prior output, or both.
    pub input: InputMode,
    /// Forward request tools to this stage; disable only for text-only stages.
    #[serde(default = "d_stage_tools")]
    pub tools: bool,
    /// Provider-specific reasoning effort for this stage (`low`, `medium`, `high`, `xhigh`, `max`).
    pub effort: Option<String>,
    /// Optional sampling temperature sent to the backend.
    pub temperature: Option<f32>,
    /// Optional context-window override for this stage.
    pub num_ctx: Option<u32>,
    /// Optional Ollama model residency duration after this stage.
    pub keep_alive: Option<String>,
    #[serde(default = "d_stage_timeout")]
    /// Maximum seconds allowed for this stage call.
    pub timeout_seconds: u64,
    /// Name of the provider definition used by this stage.
    pub provider: Option<String>,
    /// Providers tried in order with the same model when `provider` is disabled or fails.
    #[serde(default)]
    pub alternate_providers: Vec<String>,
    /// Optional output validation applied before accepting this stage result.
    pub guard: Option<Guard>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Workflow behavior applied to a profile's ordered stages.
pub enum ProfileWorkflow {
    /// Coding workflow whose stages all route through auto-effort pools.
    Code,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
/// Request-matching profile and its ordered stages.
pub struct ProfileConfig {
    /// Profile name used for explicit selection and diagnostics.
    pub name: String,
    /// Optional workflow behavior; `code` requires auto-effort routing for every stage.
    pub workflow: Option<ProfileWorkflow>,
    /// Empty = any language.
    #[serde(default)]
    pub languages: Vec<String>,
    /// Empty = any task.
    #[serde(default)]
    pub tasks: Vec<Task>,
    #[serde(default)]
    /// Ordered model stages run for requests matched to this profile.
    pub stages: Vec<StageConfig>,
    /// Inline settings for a profile with exactly one stage.
    pub tier: Option<Tier>,
    /// Model identifier for a single inline stage.
    pub model: Option<String>,
    /// Routing pool for a single inline stage, separate from provider reasoning `effort`.
    pub auto_effort: Option<EffortLevel>,
    /// Prompt template for a single inline stage.
    pub prompt: Option<String>,
    /// Input source for a single inline stage.
    pub input: Option<InputMode>,
    /// Whether a single inline stage receives request tools.
    pub tools: Option<bool>,
    /// Provider effort level for a single inline stage.
    pub effort: Option<String>,
    /// Sampling temperature for a single inline stage.
    pub temperature: Option<f32>,
    /// Context-window override for a single inline stage.
    pub num_ctx: Option<u32>,
    /// Ollama model residency duration for a single inline stage.
    pub keep_alive: Option<String>,
    /// Maximum seconds for a single inline stage.
    pub timeout_seconds: Option<u64>,
    /// Provider definition name for a single inline stage.
    pub provider: Option<String>,
    /// Alternate providers for a single inline stage, tried in order.
    #[serde(default)]
    pub alternate_providers: Vec<String>,
    /// Output validation for a single inline stage.
    pub guard: Option<Guard>,
}

impl ProfileConfig {
    fn has_inline_stage(&self) -> bool {
        self.tier.is_some()
            || self.model.is_some()
            || self.auto_effort.is_some()
            || self.prompt.is_some()
            || self.input.is_some()
            || self.tools.is_some()
            || self.effort.is_some()
            || self.temperature.is_some()
            || self.num_ctx.is_some()
            || self.keep_alive.is_some()
            || self.timeout_seconds.is_some()
            || self.provider.is_some()
            || !self.alternate_providers.is_empty()
            || self.guard.is_some()
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
/// Autocomplete model, latency, and fallback settings.
pub struct CompletionConfig {
    /// Configured backend tier used for autocomplete.
    pub tier: Tier,
    /// Model identifier used to generate completions.
    pub model: String,
    #[serde(default = "d_minus_one")]
    /// Ollama model residency duration after autocomplete.
    pub keep_alive: String,
    #[serde(default = "d_completion_tokens")]
    /// Maximum number of completion output tokens.
    pub max_tokens: u32,
    #[serde(default = "d_completion_temp")]
    /// Sampling temperature used for autocomplete.
    pub temperature: f32,
    #[serde(default = "d_completion_timeout")]
    /// Maximum seconds allowed for an autocomplete request.
    pub timeout_seconds: u64,
    /// Layers of the autocomplete model on the GPU (Ollama `num_gpu`). 0 keeps
    /// it on the CPU, so it takes no VRAM from the chat model.
    #[serde(default)]
    pub num_gpu: u32,
    /// llama.cpp's `llama-server` (for example `http://127.0.0.1:8081`), asked before the
    /// tiers. The tiers answer when it is down or not set.
    #[serde(default)]
    pub llama_cpp_url: Option<String>,
    /// Further tiers to try when the first is down. Never cloud.
    #[serde(default)]
    pub fallback_tiers: Vec<Tier>,
}

/// Prompt/response cache: a model call identical to an earlier one is answered without
/// calling the model.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheConfig {
    /// Capacity, rounded up to a power of two of 8-way sets.
    #[serde(default = "d_cache_entries")]
    pub entries: usize,
    #[serde(default = "d_cache_ttl")]
    /// Seconds a cached model response remains valid.
    pub ttl_seconds: u64,
    /// Larger answers are not cached.
    #[serde(default = "d_cache_value_bytes")]
    pub max_value_bytes: usize,
    /// Directory of the on-disk copy (lumen-flashkv). Empty = memory only.
    #[serde(default = "d_cache_path")]
    pub path: String,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            entries: d_cache_entries(),
            ttl_seconds: d_cache_ttl(),
            max_value_bytes: d_cache_value_bytes(),
            path: d_cache_path(),
        }
    }
}

const MAX_CACHE_ENTRIES: usize = 1 << 20;

fn d_cache_entries() -> usize {
    1024
}
fn d_cache_ttl() -> u64 {
    86_400
}
fn d_cache_value_bytes() -> usize {
    64 * 1024
}
fn d_cache_path() -> String {
    "~/.local/share/ai-router/cache".into()
}

/// Which API a coverage-ladder rung calls: a built-in provider or any configured
/// `[[provider.definition]]` by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LadderProvider {
    /// OpenAI, through its provider definition or a legacy `[cloud.openai_fallback]`.
    Openai,
    /// Anthropic, through its provider definition or a legacy `[cloud.quota_fallback]`.
    Anthropic,
    /// A configured provider definition called by name, such as `openrouter`.
    Definition(String),
}

impl LadderProvider {
    /// The provider-definition name of a `Definition` rung, if it is one.
    #[must_use]
    pub fn definition_name(&self) -> Option<&str> {
        match self {
            Self::Definition(name) => Some(name),
            Self::Openai | Self::Anthropic => None,
        }
    }
}

impl<'de> Deserialize<'de> for LadderProvider {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::de::Deserializer<'de>,
    {
        let name = String::deserialize(deserializer)?;
        Ok(match name.as_str() {
            "openai" => Self::Openai,
            "anthropic" => Self::Anthropic,
            other => Self::Definition(other.to_owned()),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
/// One provider/model choice in the coverage escalation ladder.
pub struct LadderRung {
    /// Provider called for this escalation rung.
    pub provider: LadderProvider,
    /// Model identifier called for this escalation rung.
    pub model: String,
}

/// Escalation for a request whose goal is 100% coverage. The first rung answers
/// first; each `attempts_per_rung` coverage reports still below 100% move one rung up.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageConfig {
    #[serde(default = "d_coverage_attempts")]
    /// Incomplete coverage reports allowed before advancing one rung.
    pub attempts_per_rung: usize,
    #[serde(default = "d_coverage_ladder")]
    /// Ordered provider/model choices used for coverage escalation.
    pub ladder: Vec<LadderRung>,
}

impl Default for CoverageConfig {
    fn default() -> Self {
        Self {
            attempts_per_rung: d_coverage_attempts(),
            ladder: d_coverage_ladder(),
        }
    }
}

fn d_coverage_attempts() -> usize {
    2
}

fn d_coverage_ladder() -> Vec<LadderRung> {
    [
        (LadderProvider::Openai, "gpt-6-luna"),
        (LadderProvider::Anthropic, "claude-haiku-5-5"),
    ]
    .into_iter()
    .map(|(provider, model)| LadderRung {
        provider,
        model: model.into(),
    })
    .collect()
}

fn d_listen() -> String {
    "127.0.0.1:8787".into()
}

fn d_log() -> String {
    "~/.local/share/ai-router/decisions.jsonl".into()
}
fn d_health_ttl() -> u64 {
    10
}
fn d_ollama_catalog_refresh() -> u64 {
    86_400
}
fn d_ollama_startup_keep_alive() -> String {
    "30m".into()
}
fn d_breaker_failures() -> u32 {
    3
}
fn d_breaker_cooldown() -> u64 {
    30
}
fn d_net_ttl() -> u64 {
    30
}
fn d_sticky_ttl() -> u64 {
    1800
}

fn d_connect_timeout() -> u64 {
    3
}
fn d_first_event_timeout() -> u64 {
    120
}

fn d_estimator_timeout() -> u64 {
    10
}
fn d_min_stage_timeout() -> u64 {
    15
}
fn d_max_stage_timeout() -> u64 {
    600
}

fn d_quota_cooldown() -> u64 {
    300
}

fn d_quota_error_threshold() -> u32 {
    5
}
fn d_gemini_dialect() -> Dialect {
    Dialect::Gemini
}
fn d_prompt() -> String {
    prompts::CITATION.into()
}
fn d_stage_tools() -> bool {
    true
}
fn d_stage_timeout() -> u64 {
    600
}
fn d_minus_one() -> String {
    "-1".into()
}
fn d_completion_tokens() -> u32 {
    128
}
fn d_completion_temp() -> f32 {
    0.2
}
fn d_completion_timeout() -> u64 {
    10
}

impl Config {
    /// Loads configuration from a TOML file and validates it before returning.
    ///
    /// # Errors
    /// Returns an error if the file cannot be read, parsed, or validated.
    pub fn load(path: &Path) -> Result<Config, ConfigError> {
        let text =
            std::fs::read_to_string(path).map_err(|e| ConfigError::Read(path.to_path_buf(), e))?;
        Config::from_toml_str(&text)
    }

    /// Resolves the configured master secret and derives its client and storage keys.
    ///
    /// # Errors
    /// Returns an error if the API-key file is invalid or the configured secret is unavailable.
    pub fn resolve_auth_keys(&self) -> Result<Option<ResolvedAuth>, ConfigError> {
        let Some(env_name) = self.server.auth_secret_env.as_deref() else {
            return Ok(None);
        };
        validate_api_keys_file()?;
        let master_secret = resolve_secret(None, Some(env_name)).ok_or_else(|| {
            ConfigError::Invalid(format!(
                "server.auth_secret_env `{env_name}` is set but no non-empty key was found in apikeys.toml or the environment"
            ))
        })?;
        let (bearer_token, storage_key) = crate::crypto::derive_auth_keys(master_secret.as_bytes());
        Ok(Some(ResolvedAuth {
            bearer_token,
            storage_key: Arc::new(storage_key),
        }))
    }

    /// The routing scorer: the weights file when `router.weights` is set,
    /// otherwise the built-in weights.
    ///
    /// # Errors
    /// Returns an error if the configured weights file cannot be read or parsed.
    pub fn load_scorer(&self) -> Result<Scorer, ConfigError> {
        let Some(path) = self
            .router
            .weights
            .as_deref()
            .filter(|p| !p.trim().is_empty())
        else {
            return Scorer::new(Weights::default()).map_err(ConfigError::BuiltinWeights);
        };
        let weights_path = expand_home(path);
        let text = match std::fs::read_to_string(&weights_path) {
            Ok(text) => text,
            Err(error) => return Err(ConfigError::WeightsRead(weights_path, error)),
        };
        Scorer::from_toml_str(&text).map_err(|error| ConfigError::WeightsParse(weights_path, error))
    }

    /// Parses and validates a configuration document from TOML text.
    ///
    /// # Errors
    /// Returns an error if the document cannot be parsed or violates a configuration constraint.
    pub fn from_toml_str(text: &str) -> Result<Config, ConfigError> {
        let mut cfg: Config = toml::from_str(text)?;
        cfg.normalize_single_stage_profiles()?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn normalize_single_stage_profiles(&mut self) -> Result<(), ConfigError> {
        for profile in &mut self.profiles {
            if !profile.has_inline_stage() {
                continue;
            }
            if !profile.stages.is_empty() {
                return invalid(format!(
                    "profile `{}` cannot combine inline stage settings with `[[profiles.stages]]`",
                    profile.name
                ));
            }
            if profile.auto_effort.is_none()
                && (profile.model.is_none()
                    || (profile.tier.is_none() && profile.provider.is_none()))
            {
                return invalid(format!(
                    "profile `{}` inline stage settings require `model` and either `provider` or legacy `tier`, or `auto_effort`",
                    profile.name
                ));
            }
            let model = profile.model.take().unwrap_or_default();
            profile.stages.push(StageConfig {
                name: profile.name.clone(),
                tier: profile.tier,
                model,
                auto_effort: profile.auto_effort.take(),
                prompt: profile.prompt.take().unwrap_or_else(d_prompt),
                input: profile.input.take().unwrap_or_default(),
                tools: profile.tools.take().unwrap_or_else(d_stage_tools),
                effort: profile.effort.take(),
                temperature: profile.temperature.take(),
                num_ctx: profile.num_ctx.take(),
                keep_alive: profile.keep_alive.take(),
                timeout_seconds: profile
                    .timeout_seconds
                    .take()
                    .unwrap_or_else(d_stage_timeout),
                provider: profile.provider.take(),
                alternate_providers: std::mem::take(&mut profile.alternate_providers),
                guard: profile.guard.take(),
            });
            profile.tier = None;
        }
        Ok(())
    }

    /// Returns the legacy tier with this name, if configured.
    #[must_use]
    pub fn tier(&self, tier: Tier) -> Option<&TierConfig> {
        self.tiers.iter().find(|t| t.name == tier)
    }

    /// The definition named `name`, if the config declares one.
    #[must_use]
    pub fn provider(&self, name: &str) -> Option<&ProviderDefinition> {
        self.provider.definition.iter().find(|d| d.name == name)
    }

    /// Whether the provider named `name` is enabled. Providers without a
    /// definition default to enabled.
    #[must_use]
    pub fn provider_enabled(&self, name: &str) -> bool {
        self.provider(name).is_none_or(|d| d.enabled)
    }

    /// Priority of the provider named `name`. Lower values are preferred.
    pub fn provider_priority(&self, name: &str) -> u32 {
        self.provider(name)
            .map_or_else(d_provider_priority, |d| d.priority)
    }

    /// The `openai_compat` definition serving `base_url`, matched by origin (host and
    /// port): two endpoints on one host with different ports are different providers.
    fn compat_definition(&self, base_url: &str) -> Option<&ProviderDefinition> {
        let wanted = endpoint_origin(base_url)?;
        self.provider.definition.iter().find(|d| {
            d.backend == BackendKind::OpenaiCompat
                && endpoint_origin(d.endpoint_url()).as_ref() == Some(&wanted)
        })
    }

    /// Priority for an OpenAI-compatible endpoint: its definition's priority when
    /// one is declared, otherwise the default.
    pub fn compat_host_priority(&self, base_url: &str) -> u32 {
        self.compat_definition(base_url)
            .map_or_else(d_provider_priority, |d| d.priority)
    }

    /// Whether an OpenAI-compatible endpoint is enabled: true unless a definition
    /// for its origin disables it.
    #[must_use]
    pub fn compat_host_enabled(&self, base_url: &str) -> bool {
        self.compat_definition(base_url).is_none_or(|d| d.enabled)
    }

    /// Model whitelist check for an OpenAI-compatible endpoint.
    #[must_use]
    pub fn compat_model_allowed(&self, base_url: &str, model: &str) -> bool {
        self.compat_definition(base_url)
            .is_none_or(|d| self.model_allowed(&d.name, model))
    }

    /// Reports whether the selected profile provider is enabled.
    #[must_use]
    pub fn profile_provider_enabled(&self, provider: ProfileProvider) -> bool {
        self.provider_enabled(provider.as_str())
    }

    /// Checks a model against global denials and the profile provider allowlist.
    #[must_use]
    pub fn profile_model_allowed(&self, provider: ProfileProvider, model: &str) -> bool {
        self.model_allowed(provider.as_str(), model)
    }

    /// OpenRouter's definition, including disabled entries (used to construct
    /// explicit skipped attempts).
    #[must_use]
    pub fn openrouter_definition(&self) -> Option<&ProviderDefinition> {
        self.provider("openrouter")
    }

    /// The enabled `openrouter` definition; automatic routing needs one.
    #[must_use]
    pub fn openrouter(&self) -> Option<&ProviderDefinition> {
        self.openrouter_definition().filter(|d| d.enabled)
    }

    /// Whether `model` is allowed for the provider named `provider`.
    /// Global denials take precedence over per-provider whitelists.
    #[must_use]
    pub fn model_allowed(&self, provider: &str, model: &str) -> bool {
        let ollama = self.provider(provider).map_or_else(
            || provider == BackendKind::Ollama.as_str(),
            |definition| definition.backend == BackendKind::Ollama,
        );
        let matches = if ollama {
            ollama_model_matches
        } else {
            model_matches
        };
        !self
            .global
            .deny_models
            .iter()
            .any(|denied| matches(denied, model))
            && self
                .provider(provider)
                .is_none_or(|definition| definition.model_whitelisted(model, matches))
    }

    /// Whether `model` is allowed for a backend kind (uses the backend's name).
    #[must_use]
    pub fn model_allowed_for(&self, kind: BackendKind, model: &str) -> bool {
        self.model_allowed(kind.as_str(), model)
    }

    /// The in-place retry count set for `model` on `provider`. Both sides resolve
    /// through the provider's aliases, so `gemini.hydrogen` matches `gemini-4-hydrogen`.
    #[must_use]
    pub fn model_retries(&self, provider: &str, model: &str) -> Option<u32> {
        let definition = self.provider(provider)?;
        let target = definition.resolve_model(model)?.into_owned();
        self.global
            .model_retries
            .iter()
            .find_map(|(selector, retries)| {
                let (name, requested) = selector.split_once('.')?;
                (name == provider
                    && definition
                        .resolve_model(requested)
                        .is_some_and(|resolved| *resolved == target))
                .then_some(*retries)
            })
    }

    /// The template for a prompt key: user override first, then the default.
    #[must_use]
    pub fn prompt_template(&self, key: &str) -> Option<String> {
        self.prompts
            .get(key)
            .cloned()
            .or_else(|| prompts::default_template(key).map(str::to_owned))
    }

    /// Parses `server.listen` into the socket address the HTTP listener binds.
    ///
    /// # Errors
    /// Returns an error if `server.listen` is not a socket address.
    pub fn listen_addr(&self) -> Result<SocketAddr, ConfigError> {
        self.server
            .listen
            .parse()
            .map_err(|source| ConfigError::ListenAddr {
                listen: self.server.listen.clone(),
                source,
            })
    }

    /// One usable model is enough, so the estimator is valid as soon as a candidate
    /// passes. Otherwise every rejection is reported, not just the last one.
    fn validate_estimator_models(
        &self,
        estimator: &TimeoutEstimatorConfig,
    ) -> Result<(), ConfigError> {
        let candidates = std::iter::once((&estimator.model, "router.timeout_estimator.model"))
            .chain(
                estimator
                    .alternate_models
                    .iter()
                    .map(|model| (model, "router.timeout_estimator.alternate_models")),
            );
        let mut rejections = Vec::new();
        for (model, key) in candidates {
            match self.validate_estimator_model(model, key) {
                Ok(()) => return Ok(()),
                Err(error) => rejections.push(error.to_string()),
            }
        }
        invalid(format!(
            "router.timeout_estimator has no usable model: {}",
            rejections.join("; ")
        ))
    }

    fn validate_estimator_model(
        &self,
        model: &TimeoutEstimatorModel,
        key: &str,
    ) -> Result<(), ConfigError> {
        let name = model.config_name();
        match model {
            TimeoutEstimatorModel::Gpt6Luna => {
                if self.profile_provider_enabled(ProfileProvider::Openai)
                    && self.profile_model_allowed(ProfileProvider::Openai, model.model_id())
                {
                    Ok(())
                } else {
                    invalid(format!(
                        "{key} = `{name}` requires an enabled OpenAI provider that allows the model"
                    ))
                }
            }
            TimeoutEstimatorModel::Haiku55 => {
                let has_anthropic_endpoint = self
                    .profile_provider_enabled(ProfileProvider::Anthropic)
                    && (self
                        .provider("anthropic")
                        .is_some_and(|provider| provider.backend == BackendKind::Anthropic)
                        || self.tier(Tier::Cloud).is_some_and(|tier| {
                            tier.backend == BackendKind::Anthropic
                                || tier.dialect == Dialect::Anthropic
                        })
                        || self
                            .cloud
                            .as_ref()
                            .and_then(|cloud| cloud.quota_fallback.as_ref())
                            .is_some_and(|fallback| {
                                fallback.backend == BackendKind::Anthropic
                                    || fallback.dialect == Dialect::Anthropic
                            }));
                if has_anthropic_endpoint {
                    Ok(())
                } else {
                    invalid(format!(
                        "{key} = `{name}` requires an enabled Anthropic provider or legacy Anthropic tier/fallback"
                    ))
                }
            }
            TimeoutEstimatorModel::Nemotron35Lightning => {
                if self.provider_enabled("ollama")
                    && self
                        .tier(Tier::Local)
                        .is_some_and(|tier| tier.backend == BackendKind::Ollama)
                {
                    Ok(())
                } else {
                    invalid(format!(
                        "{key} = `{name}` requires an Ollama local tier on an enabled Ollama provider"
                    ))
                }
            }
            TimeoutEstimatorModel::OpenRouterLuna | TimeoutEstimatorModel::OpenRouterHaiku => {
                self.validate_provider_estimator_model("openrouter", model.model_id(), name, key)
            }
            TimeoutEstimatorModel::GeminiHydrogen => {
                self.validate_provider_estimator_model("gemini", model.model_id(), name, key)
            }
            TimeoutEstimatorModel::Provider(selector) => {
                let Some((provider, requested)) = selector.split_once('.') else {
                    return invalid(format!(
                        "{key} = `{name}` must name a provider and model as `<provider>.<model-or-alias>`"
                    ));
                };
                if provider.trim().is_empty() || requested.trim().is_empty() {
                    return invalid(format!(
                        "{key} = `{name}` must name a provider and model as `<provider>.<model-or-alias>`"
                    ));
                }
                self.validate_provider_estimator_model(provider, requested, name, key)
            }
        }
    }

    fn validate_provider_estimator_model(
        &self,
        provider: &str,
        requested: &str,
        selector: &str,
        key: &str,
    ) -> Result<(), ConfigError> {
        let usable = self.provider(provider).is_some_and(|definition| {
            definition.enabled
                && definition
                    .resolve_model(requested)
                    .is_some_and(|resolved| self.model_allowed(provider, &resolved))
        });
        if usable {
            Ok(())
        } else {
            invalid(format!(
                "{key} = `{selector}` requires an enabled {provider} provider that allows the model"
            ))
        }
    }

    /// Checks configuration constraints that do not require network access.
    ///
    /// # Errors
    /// Returns an error describing the first invalid or inconsistent setting.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.router.ollama_startup_keep_alive.trim().is_empty() {
            return invalid("router.ollama_startup_keep_alive must not be empty");
        }
        if self.analytics.enabled {
            if self.analytics.management_key_env.trim().is_empty() {
                return invalid("analytics.management_key_env must not be empty");
            }
            if !self.analytics.key_hash.as_deref().is_some_and(|hash| {
                hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
            }) {
                return invalid(
                    "analytics.key_hash must be the 64-character hex inference key hash",
                );
            }
        }
        let listen_addr = self.listen_addr()?;
        if self
            .server
            .auth_secret_env
            .as_deref()
            .is_some_and(|name| name.trim().is_empty())
        {
            return invalid("server.auth_secret_env must not be empty");
        }
        if !listen_addr.ip().is_loopback() && self.server.auth_secret_env.is_none() {
            return invalid(
                "non-loopback server.listen requires server.auth_secret_env to be configured",
            );
        }
        if self.server.encrypt_storage && self.server.auth_secret_env.is_none() {
            return invalid("server.encrypt_storage requires server.auth_secret_env");
        }

        let mut seen = HashSet::new();
        for t in &self.tiers {
            if !seen.insert(t.name) {
                return invalid(format!("tier `{}` is defined twice", t.name));
            }
            validate_tier(t, self.provider("ollama"))?;
        }
        let mut seen_providers: HashSet<&str> = HashSet::new();
        if self.tiers.is_empty()
            && !self.provider.definition.iter().any(|provider| {
                provider.enabled
                    && (provider.backend != BackendKind::Ollama || !provider.hosts.is_empty())
            })
        {
            return invalid(
                "at least one enabled provider definition or [[tiers]] entry is required",
            );
        }
        for d in &self.provider.definition {
            if d.name.trim().is_empty() {
                return invalid("provider.definition needs a name");
            }
            if !seen_providers.insert(d.name.as_str()) {
                return invalid(format!("provider `{}` is defined twice", d.name));
            }
            if d.priority == 0 {
                return invalid(format!("provider `{}`: priority must be positive", d.name));
            }
            if d.first_event_timeout_seconds == Some(0) {
                return invalid(format!(
                    "provider `{}`: first_event_timeout_seconds must be positive",
                    d.name
                ));
            }
            if d.batch
                && !matches!(
                    d.backend,
                    BackendKind::Openai
                        | BackendKind::Anthropic
                        | BackendKind::Gemini
                        | BackendKind::Mistral
                )
                && !(d.backend == BackendKind::OpenaiCompat && d.name == "openrouter")
            {
                return invalid(format!(
                    "provider `{}`: batch is supported only by OpenAI, Anthropic, Gemini, Mistral, and OpenRouter",
                    d.name
                ));
            }
            if d.service_tier.is_some() && d.backend != BackendKind::Openai {
                return invalid(format!(
                    "provider `{}`: service_tier is only supported with backend = \"openai\"",
                    d.name
                ));
            }
            if d.service_tier.is_some() && d.batch {
                return invalid(format!(
                    "provider `{}`: service_tier cannot be combined with batch = true",
                    d.name
                ));
            }
            if let Some(preferences) = &d.openrouter {
                if d.name != "openrouter" || d.backend != BackendKind::OpenaiCompat {
                    return invalid(format!(
                        "provider `{}`: openrouter preferences require name = \"openrouter\" and backend = \"openai_compat\"",
                        d.name
                    ));
                }
                if let Some(max_price) = &preferences.max_price {
                    let prices = [
                        max_price.prompt,
                        max_price.completion,
                        max_price.request,
                        max_price.image,
                    ];
                    let valid_price = |price: Option<f64>| {
                        price.is_none_or(|value| value.is_finite() && value >= 0.0)
                    };
                    if prices.iter().all(Option::is_none)
                        || prices.iter().any(|price| !valid_price(*price))
                    {
                        return invalid(
                            "provider `openrouter`: max_price needs a non-negative price limit",
                        );
                    }
                }
                if preferences
                    .ignore
                    .iter()
                    .any(|value| value.trim().is_empty())
                {
                    return invalid("provider `openrouter`: ignore entries must not be empty");
                }
                if preferences
                    .quantizations
                    .iter()
                    .any(|value| value.trim().is_empty())
                {
                    return invalid(
                        "provider `openrouter`: quantizations must not contain empty entries",
                    );
                }
                if let Some(throughput) = &preferences.preferred_min_throughput
                    && throughput
                        .p90
                        .is_none_or(|value| !value.is_finite() || value <= 0.0)
                {
                    return invalid(
                        "provider `openrouter`: preferred_min_throughput.p90 must be positive",
                    );
                }
            }
            if d.backend == BackendKind::Ollama {
                for host in &d.hosts {
                    if !is_http_url(host) {
                        return invalid(format!(
                            "provider `{}`: host `{host}` must start with http:// or https://",
                            d.name
                        ));
                    }
                }
                if d.enabled && d.hosts.is_empty() && self.tier(Tier::Local).is_none() {
                    return invalid(format!(
                        "provider `{}`: enabled Ollama needs hosts or a legacy local [[tiers]] entry",
                        d.name
                    ));
                }
            }
            if d.backend == BackendKind::OpenaiCompat && !is_http_url(d.endpoint_url()) {
                return invalid(format!(
                    "provider `{}`: openai_compat needs base_url = \"https://...\"",
                    d.name
                ));
            }
            if d.models.is_empty() {
                return invalid(format!("provider `{}`: models must not be empty", d.name));
            }
            d.validate_models()?;
        }
        if self.coverage.attempts_per_rung == 0 {
            return invalid("coverage.attempts_per_rung must be positive");
        }
        if self.coverage.ladder.is_empty() {
            return invalid("coverage.ladder needs at least one [[coverage.ladder]] rung");
        }
        if self
            .coverage
            .ladder
            .iter()
            .any(|r| r.model.trim().is_empty())
        {
            return invalid("coverage.ladder rungs need a model");
        }
        for name in self
            .coverage
            .ladder
            .iter()
            .filter_map(|r| r.provider.definition_name())
        {
            if self.provider(name).is_none() {
                return invalid(format!(
                    "coverage.ladder rung provider `{name}` needs a [[provider.definition]] with that name"
                ));
            }
        }
        let estimator = &self.router.timeout_estimator;
        if estimator.timeout_seconds == 0 {
            return invalid("router.timeout_estimator.timeout_seconds must be positive");
        }
        if estimator.min_stage_timeout_seconds == 0 {
            return invalid("router.timeout_estimator.min_stage_timeout_seconds must be positive");
        }
        if estimator.max_stage_timeout_seconds == 0 {
            return invalid("router.timeout_estimator.max_stage_timeout_seconds must be positive");
        }
        if estimator.min_stage_timeout_seconds > estimator.max_stage_timeout_seconds {
            return invalid(
                "router.timeout_estimator.min_stage_timeout_seconds must not exceed max_stage_timeout_seconds",
            );
        }
        // A disabled estimator never runs, so its models need not resolve to a provider.
        if estimator.enabled {
            self.validate_estimator_models(estimator)?;
        }
        self.validate_model_retries()?;
        if let Some(of) = self.cloud.as_ref().and_then(|c| c.openai_fallback.as_ref()) {
            if !is_http_url(&of.base_url) {
                return invalid(
                    "cloud.openai_fallback.base_url must start with http:// or https://",
                );
            }
            if of.models.is_empty() {
                return invalid("cloud.openai_fallback.models must not be empty");
            }
        }

        if let Some(qf) = self.cloud.as_ref().and_then(|c| c.quota_fallback.as_ref()) {
            if qf.backend == BackendKind::Ollama {
                return invalid(
                    "cloud.quota_fallback.backend must be a cloud backend (`openai`, `openai_compat`, `mistral`, `gemini` or `anthropic`)",
                );
            }
            if !is_http_url(&qf.base_url) {
                return invalid(
                    "cloud.quota_fallback.base_url must start with http:// or https://",
                );
            }
            if qf.models.is_empty() {
                return invalid("cloud.quota_fallback.models must not be empty");
            }
        }
        for (key, value) in &self.prompts {
            if key == prompts::PASSTHROUGH || key == prompts::CITATION {
                return invalid(format!("prompts.{key} is reserved"));
            }
            if value.trim().is_empty() {
                return invalid(format!("prompts.{key} is empty"));
            }
        }
        self.validate_profiles()?;
        self.load_scorer()?;
        if let Some(c) = &self.completion {
            if self.tier(c.tier).is_none() {
                return invalid(format!(
                    "completion.tier `{}` is not a configured tier",
                    c.tier
                ));
            }
            if c.model.trim().is_empty() {
                return invalid("completion.model must not be empty");
            }
            if c.llama_cpp_url.as_deref().is_some_and(|u| !is_http_url(u)) {
                return invalid("completion.llama_cpp_url must start with http:// or https://");
            }
            for t in &c.fallback_tiers {
                if *t == Tier::Cloud {
                    return invalid(
                        "completion.fallback_tiers must not contain `cloud` (keystroke latency and cost)",
                    );
                }
                if self.tier(*t).is_none() {
                    return invalid(format!(
                        "completion.fallback_tiers: `{t}` is not a configured tier"
                    ));
                }
            }
        }
        let pricing = &self.pricing;
        for (name, url) in [
            ("openai_url", &pricing.openai_url),
            ("anthropic_url", &pricing.anthropic_url),
            ("gemini_url", &pricing.gemini_url),
            ("openrouter_url", &pricing.openrouter_url),
        ] {
            if !url.is_empty() && !is_http_url(url) {
                return invalid(format!(
                    "pricing.{name} must start with http:// or https://"
                ));
            }
        }
        if let Some(c) = &self.cache {
            if !(1..=MAX_CACHE_ENTRIES).contains(&c.entries) {
                return invalid(format!(
                    "cache.entries must be between 1 and {MAX_CACHE_ENTRIES}"
                ));
            }
            if c.ttl_seconds == 0 {
                return invalid("cache.ttl_seconds must be at least 1");
            }
            if c.max_value_bytes == 0 {
                return invalid("cache.max_value_bytes must be at least 1");
            }
        }
        Ok(())
    }

    fn validate_model_retries(&self) -> Result<(), ConfigError> {
        for selector in self.global.model_retries.keys() {
            let Some((name, requested)) = selector.split_once('.') else {
                return invalid(format!(
                    "global.model_retries key `{selector}` must be `<provider>.<model-or-alias>`"
                ));
            };
            let Some(definition) = self.provider(name) else {
                return invalid(format!(
                    "global.model_retries key `{selector}`: provider `{name}` is not defined"
                ));
            };
            if definition.backend == BackendKind::Ollama {
                return invalid(format!(
                    "global.model_retries key `{selector}`: Ollama models are not retried"
                ));
            }
            if definition.resolve_model(requested).is_none() {
                return invalid(format!(
                    "global.model_retries key `{selector}`: model `{requested}` is not configured for provider `{name}`"
                ));
            }
        }
        Ok(())
    }

    fn validate_profiles(&self) -> Result<(), ConfigError> {
        let mut names: HashSet<&str> = HashSet::new();
        let mut claims: HashSet<(&'static str, Option<Task>)> = HashSet::new();
        for p in &self.profiles {
            let pn = &p.name;
            if pn.trim().is_empty() || pn.contains('/') || pn.contains(char::is_whitespace) {
                return invalid(format!(
                    "profile name `{pn}` must be non-empty, without spaces or `/`"
                ));
            }
            if !names.insert(pn.as_str()) {
                return invalid(format!("profile `{pn}` is defined twice"));
            }
            if p.stages.is_empty() {
                return invalid(format!(
                    "profile `{pn}` needs at least one [[profiles.stages]]"
                ));
            }
            for l in &p.languages {
                if lang::canonical(l).is_none() {
                    return invalid(format!(
                        "profile `{pn}`: unknown language `{l}` (known: {})",
                        lang::KNOWN.join(", ")
                    ));
                }
            }
            if !p.languages.is_empty() || !p.tasks.is_empty() {
                let langs: Vec<&'static str> = if p.languages.is_empty() {
                    vec!["*"]
                } else {
                    p.languages
                        .iter()
                        .filter_map(|language| lang::canonical(language))
                        .collect()
                };
                let tasks: Vec<Option<Task>> = if p.tasks.is_empty() {
                    vec![None]
                } else {
                    p.tasks.iter().copied().map(Some).collect()
                };
                for language in langs {
                    for task in &tasks {
                        if !claims.insert((language, *task)) {
                            let task_label = task
                                .map_or_else(|| "*".to_owned(), |claimed| format!("{claimed:?}"));
                            return invalid(format!(
                                "profile `{pn}` claims (language {language}, task {task_label}) which another profile already claims"
                            ));
                        }
                    }
                }
            }
            if EffortLevel::from_profile_name(pn).is_some()
                && p.stages.iter().any(|stage| stage.auto_effort.is_some())
            {
                return invalid(format!(
                    "profile `{pn}` is an auto effort level and must not reference `auto_effort` (recursive routing pools are not allowed)"
                ));
            }
            if p.workflow == Some(ProfileWorkflow::Code)
                && p.stages.iter().any(|stage| stage.auto_effort.is_none())
            {
                return invalid(format!(
                    "profile `{pn}`: workflow = \"code\" requires `auto_effort` on every stage; static stages are not allowed"
                ));
            }
            let mut stage_names: HashSet<&str> = HashSet::new();
            for (i, s) in p.stages.iter().enumerate() {
                self.validate_stage(pn, i, s, &mut stage_names)?;
            }
            let providers: Vec<&str> = p
                .stages
                .iter()
                .flat_map(|s| s.provider.iter().chain(s.alternate_providers.iter()))
                .map(String::as_str)
                .collect();
            if !providers.is_empty() && !providers.iter().any(|name| self.provider_enabled(name)) {
                return invalid(format!(
                    "profile `{pn}` has no enabled provider; enable at least one provider used by its stages"
                ));
            }
        }
        for level in EffortLevel::ALL {
            let Some(profile) = self
                .profiles
                .iter()
                .find(|p| p.name == level.profile_name())
            else {
                return invalid(format!(
                    "auto effort needs a profile named `{}` ([[profiles]] name = \"{}\")",
                    level.profile_name(),
                    level.profile_name()
                ));
            };
            if !profile.languages.is_empty() || !profile.tasks.is_empty() {
                return invalid(format!(
                    "profile `{}` is an auto effort level and must not declare languages or tasks",
                    profile.name
                ));
            }
            if profile.stages.iter().any(|s| s.provider.is_none()) {
                return invalid(format!(
                    "profile `{}` is an auto effort level and every stage must name a provider",
                    profile.name
                ));
            }
        }
        Ok(())
    }

    fn validate_stage<'a>(
        &self,
        profile: &str,
        idx: usize,
        s: &'a StageConfig,
        names: &mut HashSet<&'a str>,
    ) -> Result<(), ConfigError> {
        let at = format!("profile `{profile}` stage {} (`{}`)", idx + 1, s.name);
        if s.name.trim().is_empty() || !names.insert(s.name.as_str()) {
            return invalid(format!("{at}: stage name must be unique and non-empty"));
        }
        if s.auto_effort.is_some() {
            if !s.model.trim().is_empty()
                || s.provider.is_some()
                || s.tier.is_some()
                || !s.alternate_providers.is_empty()
                || s.effort.is_some()
            {
                return invalid(format!(
                    "{at}: auto_effort is mutually exclusive with model, provider, tier, alternate_providers and effort"
                ));
            }
        } else {
            if let Some(tier) = s.tier
                && self.tier(tier).is_none()
            {
                return invalid(format!("{at}: tier `{tier}` is not a configured tier"));
            }
            if s.tier.is_none() && s.provider.is_none() {
                return invalid(format!("{at}: define a provider (or a legacy tier)"));
            }
            if s.model.trim().is_empty() {
                return invalid(format!("{at}: model must not be empty"));
            }
        }
        if let Some(effort) = &s.effort
            && !matches!(effort.as_str(), "low" | "medium" | "high" | "xhigh" | "max")
        {
            return invalid(format!(
                "{at}: effort must be low, medium, high, xhigh or max"
            ));
        }
        if s.timeout_seconds == 0 {
            return invalid(format!("{at}: timeout_seconds must be positive"));
        }
        if idx == 0 && s.input.uses_previous() {
            return invalid(format!(
                "{at}: the first stage has no previous output, use input = \"request\""
            ));
        }
        if s.prompt == prompts::PASSTHROUGH || s.prompt == prompts::CITATION {
            if idx != 0 || s.input != InputMode::Request {
                return invalid(format!(
                    "{at}: prompt = \"{}\" forwards the conversation, so it is only valid on the first stage with input = \"request\"",
                    s.prompt
                ));
            }
        } else if self.prompt_template(&s.prompt).is_none() {
            return invalid(format!(
                "{at}: unknown prompt `{}` (define it under [prompts] or use draft/refine/cleanup/optimize/plan/docs)",
                s.prompt
            ));
        }

        if let Some(provider_name) = &s.provider {
            let definition = self.stage_provider(&at, provider_name)?;
            let effort_backend = definition.map(|provider| provider.backend).or_else(|| {
                s.tier
                    .and_then(|tier| self.tier(tier).map(|config| config.backend))
            });
            if s.effort.is_some() && effort_backend == Some(BackendKind::Ollama) {
                return invalid(format!(
                    "{at}: effort is not supported by the Ollama backend"
                ));
            }
            self.validate_stage_model(&at, provider_name, definition, &s.model)?;
        }

        let mut distinct: HashSet<&str> = s.provider.iter().map(String::as_str).collect();
        for alternate in &s.alternate_providers {
            if !distinct.insert(alternate.as_str()) {
                return invalid(format!(
                    "{at}: alternate_providers must name distinct providers other than provider"
                ));
            }
            let definition = self.stage_provider(&at, alternate)?;
            self.validate_stage_model(&at, alternate, definition, &s.model)?;
        }

        Ok(())
    }

    fn validate_stage_model(
        &self,
        at: &str,
        provider_name: &str,
        definition: Option<&ProviderDefinition>,
        model: &str,
    ) -> Result<(), ConfigError> {
        let resolved_model = definition
            .and_then(|provider| provider.resolve_model(model))
            .map_or_else(|| model.to_owned(), |resolved| resolved.into_owned());
        if self.model_allowed(provider_name, &resolved_model) {
            return Ok(());
        }
        let shown = if resolved_model == model {
            model.to_owned()
        } else {
            format!("{model} (`{resolved_model}`)")
        };
        invalid(format!(
            "{at}: model `{shown}` is not allowed by provider whitelist `{provider_name}`"
        ))
    }

    fn stage_provider(
        &self,
        at: &str,
        name: &str,
    ) -> Result<Option<&ProviderDefinition>, ConfigError> {
        let definition = self.provider(name);
        if definition.is_none() && !matches!(name, "openai" | "anthropic" | "mistral") {
            return invalid(format!(
                "{at}: provider `{name}` is not defined under [[provider.definition]]"
            ));
        }
        Ok(definition)
    }
}

fn is_http_url(s: &str) -> bool {
    if !(s.starts_with("http://") || s.starts_with("https://")) {
        return false;
    }
    // Base URLs end up in logs and error messages, so credentials must not be part of them.
    match reqwest::Url::parse(s) {
        Ok(u) => {
            u.username().is_empty()
                && u.password().is_none()
                && !u.query_pairs().any(|(name, _)| {
                    matches!(
                        name.to_ascii_lowercase().as_str(),
                        "key" | "api_key" | "apikey" | "token" | "access_token"
                    )
                })
        }
        Err(_) => true,
    }
}

fn validate_tier(
    t: &TierConfig,
    ollama_provider: Option<&ProviderDefinition>,
) -> Result<(), ConfigError> {
    let n = t.name;
    if t.backend != BackendKind::Ollama && t.models.is_empty() {
        return invalid(format!("tier `{n}`: models must not be empty"));
    }
    match t.backend {
        BackendKind::Ollama => {
            if t.hosts.is_empty()
                && ollama_provider.is_none_or(|provider| provider.hosts.is_empty())
            {
                return invalid(format!(
                    "tier `{n}`: Ollama hosts must be set on the tier or its provider definition"
                ));
            }
            for h in &t.hosts {
                if !is_http_url(h) {
                    return invalid(format!(
                        "tier `{n}`: host `{h}` must start with http:// or https://"
                    ));
                }
            }
        }
        kind => match &t.base_url {
            Some(u) if is_http_url(u) => {}
            _ => {
                return invalid(format!(
                    "tier `{n}`: {} backend needs base_url = \"https://...\"",
                    kind.as_str()
                ));
            }
        },
    }
    if t.num_ctx == Some(0) {
        return invalid(format!("tier `{n}`: num_ctx must be positive"));
    }
    Ok(())
}

/// API key precedence: endpoint `api_key`, then `keys.<api_key_env>` in
/// `~/.ai-router-rs/apikeys.toml`, then the environment variable.
pub fn resolve_secret(literal: Option<&str>, env_name: Option<&str>) -> Option<String> {
    if let Some(key) = literal.map(str::trim).filter(|key| !key.is_empty()) {
        return Some(key.to_owned());
    }
    let name = env_name?;
    api_key_from_file(name)
        // An unset or non-UTF-8 variable cannot hold a usable key; it counts as absent.
        .or_else(|| std::env::var(name).ok())
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// Read and validate the host-local API key file. The result is cached for the
/// process lifetime; missing files are allowed so environment-only setups work.
///
/// # Errors
/// Returns an error if the file exists but cannot be read or parsed.
pub fn validate_api_keys_file() -> Result<(), ConfigError> {
    API_KEYS
        .get_or_init(load_api_keys_file)
        .as_ref()
        .map(|_| ())
        .map_err(|error| ConfigError::CachedApiKeys(Arc::clone(error)))
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ApiKeysFile {
    #[serde(default)]
    keys: HashMap<String, String>,
}

static API_KEYS: OnceLock<Result<HashMap<String, String>, Arc<ConfigError>>> = OnceLock::new();

fn load_api_keys_file() -> Result<HashMap<String, String>, Arc<ConfigError>> {
    let Some(home) = std::env::var_os("HOME") else {
        return Ok(HashMap::new());
    };
    read_api_keys(&PathBuf::from(home).join(".ai-router-rs/apikeys.toml")).map_err(Arc::new)
}

fn read_api_keys(path: &Path) -> Result<HashMap<String, String>, ConfigError> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(HashMap::new()),
        Err(error) => return Err(ConfigError::ApiKeysRead(path.to_path_buf(), error)),
    };
    let file: ApiKeysFile = toml::from_str(&text)
        .map_err(|error| ConfigError::ApiKeysParse(path.to_path_buf(), error))?;
    Ok(file
        .keys
        .into_iter()
        .filter_map(|(name, raw)| {
            let value = raw.trim();
            (!value.is_empty()).then(|| (name, value.to_owned()))
        })
        .collect())
}

fn api_key_from_file(name: &str) -> Option<String> {
    // A broken key file is reported once at startup by `validate_api_keys_file`;
    // lookups then fall through to the environment.
    API_KEYS
        .get_or_init(load_api_keys_file)
        .as_ref()
        .ok()?
        .get(name)
        .cloned()
}

fn model_matches(allowed: &str, model: &str) -> bool {
    allowed == model
}

fn ollama_model_matches(allowed: &str, model: &str) -> bool {
    crate::backends::ollama::normalize_model(allowed)
        == crate::backends::ollama::normalize_model(model)
}

/// Expands a leading `~/` using `$HOME`; without a home directory the path is kept as is.
#[must_use]
pub fn expand_home(path: &str) -> PathBuf {
    match (path.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(path),
    }
}

/// The host of an absolute URL. A value that does not parse or has no host
/// yields `None`: there is no host-level policy to apply, so the parse error
/// itself carries nothing the callers act on.
pub(crate) fn url_host(url: &str) -> Option<String> {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|parsed| parsed.host_str().map(str::to_owned))
}

/// The host and port of an absolute URL, with the scheme's default port filled in.
/// `None` when the value does not parse or has no host.
fn endpoint_origin(url: &str) -> Option<(String, Option<u16>)> {
    let parsed = reqwest::Url::parse(url).ok()?;
    Some((
        parsed.host_str()?.to_ascii_lowercase(),
        parsed.port_or_known_default(),
    ))
}
