#![deny(clippy::unwrap_used, clippy::expect_used)]
//! TOML configuration: types, defaults and startup validation.
//!
//! Validation mirrors the Python agent's `load_config`: every problem is
//! reported with the offending key, and nothing that depends on the network
//! (model presence, API reachability) is checked here, so the router starts
//! even when Ollama or the internet is down.

use crate::{lang, prompts};
use router_shared::Tier;
use router_shared::scorer::Scorer;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read config file {0}: {1}")]
    Read(PathBuf, std::io::Error),
    #[error("cannot read API keys file {0}: {1}")]
    ApiKeysRead(PathBuf, std::io::Error),
    #[error("invalid API keys file {0}: {1}")]
    ApiKeysParse(PathBuf, toml::de::Error),
    #[error("invalid TOML: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("config: {0}")]
    Invalid(String),
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, ConfigError> {
    Err(ConfigError::Invalid(msg.into()))
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub router: RouterConfig,
    #[serde(default)]
    pub tiers: Vec<TierConfig>,
    pub cloud: Option<CloudConfig>,
    #[serde(default)]
    pub profiles: Vec<ProfileConfig>,
    pub completion: Option<CompletionConfig>,
    /// Prompt/response cache in front of every model call. Absent = no caching.
    pub cache: Option<CacheConfig>,
    /// Escalation for "reach 100% coverage" requests sent to `auto`.
    #[serde(default)]
    pub coverage: CoverageConfig,
    #[serde(default)]
    pub prompts: BTreeMap<String, String>,
    #[serde(default)]
    pub provider: ProviderSection,
    #[serde(default)]
    pub global: GlobalConfig,
}

/// Whether to show a random citation, backend reasoning, or neither. The
/// protocol field used for reasoning is handled internally by the router.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningField {
    #[default]
    Citation,
    Reasoning,
    /// Hide reasoning from the client completely.
    None,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    #[serde(default = "d_listen")]
    pub listen: String,
    pub auth_token: Option<String>,
    #[serde(default)]
    pub reasoning_field: ReasoningField,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: d_listen(),
            auth_token: None,
            reasoning_field: ReasoningField::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
pub enum TimeoutEstimatorModel {
    #[default]
    #[serde(rename = "gpt-6-luna")]
    Gpt6Luna,
    #[serde(rename = "claude-haiku-5-5")]
    Haiku55,
    #[serde(rename = "nemotron-3.5-lightning:latest")]
    Nemotron35Lightning,
    #[serde(rename = "openrouter.luna")]
    OpenRouterLuna,
    #[serde(rename = "openrouter.haiku")]
    OpenRouterHaiku,
}

impl TimeoutEstimatorModel {
    pub fn model_id(self) -> &'static str {
        match self {
            Self::Gpt6Luna => "gpt-6-luna",
            Self::Haiku55 => "claude-haiku-5-5",
            Self::Nemotron35Lightning => "nemotron-3.5-lightning:latest",
            Self::OpenRouterLuna => "openai/gpt-6-luna",
            Self::OpenRouterHaiku => "anthropic/claude-haiku-5.5",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TimeoutEstimatorConfig {
    pub enabled: bool,
    pub model: TimeoutEstimatorModel,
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
            enabled: true,
            model: TimeoutEstimatorModel::default(),
            timeout_seconds: d_estimator_timeout(),
            min_stage_timeout_seconds: d_min_stage_timeout(),
            max_stage_timeout_seconds: d_max_stage_timeout(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouterConfig {
    /// Scoring weights (TOML, see `router-model init`). The built-in weights
    /// are used while unset.
    pub weights: Option<String>,
    /// Decision log path (JSONL). Empty string disables it.
    #[serde(default = "d_log")]
    pub log_decisions: String,
    #[serde(default = "d_health_ttl")]
    pub health_ttl_seconds: u64,
    #[serde(default = "d_breaker_failures")]
    pub breaker_failures: u32,
    #[serde(default = "d_breaker_cooldown")]
    pub breaker_cooldown_seconds: u64,
    #[serde(default = "d_net_ttl")]
    pub network_probe_ttl_seconds: u64,
    #[serde(default = "d_sticky_ttl")]
    pub sticky_ttl_seconds: u64,
    #[serde(default = "d_connect_timeout")]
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
    /// `~/.local/share/ai-router/ollama-models.json`.
    #[serde(default)]
    pub ollama_catalog_path: String,
    #[serde(default)]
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
            timeout_estimator: TimeoutEstimatorConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    Ollama,
    Openai,
    OpenaiCompat,
    /// Anthropic's own Messages API: thinking, signatures, prompt caching.
    Anthropic,
    /// Gemini's own `streamGenerateContent`: thoughts and thought signatures.
    Gemini,
    /// Mistral's native streaming API, with `MISTRAL_API_KEY`.
    Mistral,
}

impl BackendKind {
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
    FiveMinutes,
    /// Costs 2x on writes instead of 1.25x; for threads that pause longer than 5 minutes.
    #[serde(rename = "1h")]
    OneHour,
    #[serde(rename = "off")]
    Off,
}

/// Wire quirks of an OpenAI-compatible endpoint (see `render`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Dialect {
    #[default]
    Generic,
    Anthropic,
    Gemini,
    /// api.openai.com: newer models reject `max_tokens` and take `max_completion_tokens`.
    Openai,
}

impl Dialect {
    /// The dialect for an OpenAI-compatible base URL: `Openai` only for api.openai.com,
    /// so other hosts keep the generic `max_tokens` wire format.
    pub fn for_openai_base_url(base_url: &str) -> Self {
        let host = reqwest::Url::parse(base_url)
            .ok()
            .and_then(|u| u.host_str().map(str::to_owned));
        if host.as_deref() == Some("api.openai.com") {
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
    pub name: Tier,
    pub backend: BackendKind,
    /// Ollama only: base URLs, tried in order.
    #[serde(default)]
    pub hosts: Vec<String>,
    /// openai_compat only.
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    pub api_key: Option<String>,
    #[serde(default)]
    pub dialect: Dialect,
    /// Ollama models are ordered candidates: installed models are attempted in
    /// order until one starts; for openai_compat the first entry is used.
    #[serde(default)]
    pub models: Vec<String>,
    /// Context window used by the "prompt does not fit" hard rule.
    pub num_ctx: Option<u32>,
    pub keep_alive: Option<String>,
    /// Overrides runtime tool-capability detection (`/api/show`).
    pub supports_tools: Option<bool>,
    /// Model IDs from this endpoint that accept images.
    #[serde(default)]
    pub image_models: Vec<String>,
    /// Ollama: send `think` to models that report the `thinking` capability.
    /// Unset or `true` = on where the model can think; `false` = off.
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
    pub quota_fallback: Option<QuotaFallback>,
}

/// Legacy OpenAI-compatible fallback used after the primary cloud tier.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenaiFallback {
    pub base_url: String,
    pub api_key_env: Option<String>,
    pub api_key: Option<String>,
    pub models: Vec<String>,
    /// Model IDs from this fallback that accept images.
    #[serde(default)]
    pub image_models: Vec<String>,
    pub num_ctx: Option<u32>,
    pub effort: Option<String>,
    pub max_tokens: Option<u32>,
}

/// Legacy secondary cloud provider used after the primary tier and optional OpenAI fallback.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuotaFallback {
    pub backend: BackendKind,
    pub base_url: String,
    pub api_key_env: Option<String>,
    pub api_key: Option<String>,
    #[serde(default = "d_gemini_dialect")]
    pub dialect: Dialect,
    pub models: Vec<String>,
    /// Model IDs from this fallback that accept images.
    #[serde(default)]
    pub image_models: Vec<String>,
    pub num_ctx: Option<u32>,
    #[serde(default = "d_quota_cooldown")]
    pub quota_cooldown_seconds: u64,
    /// Optional router-side budget, counted from response `usage`. In-memory:
    /// it restarts with the process.
    pub anthropic_tokens_per_month: Option<u64>,
    /// As on a tier.
    pub effort: Option<String>,
    pub thinking_level: Option<String>,
    #[serde(default)]
    pub prompt_cache: PromptCache,
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    Codegen,
    Docs,
    Coverage,
    Chat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
pub enum InputMode {
    #[default]
    #[serde(rename = "request")]
    Request,
    #[serde(rename = "previous")]
    Previous,
    #[serde(rename = "request+previous")]
    RequestAndPrevious,
}

impl InputMode {
    pub fn uses_previous(self) -> bool {
        !matches!(self, InputMode::Request)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OnError {
    #[default]
    Fail,
    Skip,
    Fallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileProvider {
    Openai,
    Anthropic,
    /// Mistral's native API, with `MISTRAL_API_KEY`.
    Mistral,
}

impl ProfileProvider {
    pub fn as_str(self) -> &'static str {
        match self {
            ProfileProvider::Openai => "openai",
            ProfileProvider::Anthropic => "anthropic",
            ProfileProvider::Mistral => "mistral",
        }
    }
}

/// One `[[provider.definition]]` entry: the single place holding a provider's
/// enable switch, priority, endpoint and model allowlist. Built-in providers
/// (openai, anthropic, gemini, mistral, ollama, openrouter) may omit optional
/// endpoint details when defaults exist.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderDefinition {
    pub name: String,
    #[serde(default = "d_true")]
    pub enabled: bool,
    #[serde(default = "d_provider_priority")]
    pub priority: u32,
    pub backend: BackendKind,
    /// Required for `openai_compat` definitions other than `openrouter`, whose
    /// endpoint defaults to the OpenRouter API.
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    pub api_key: Option<String>,
    /// Ollama base URLs, tried in order.
    #[serde(default)]
    pub hosts: Vec<String>,
    /// Optional model allowlist; empty means every model the provider offers.
    #[serde(default)]
    pub models: Vec<String>,
    /// Provider-local model aliases, selected as `<provider>.<alias>`.
    #[serde(default)]
    pub aliases: BTreeMap<String, String>,
    /// Provider model IDs that accept images.
    #[serde(default)]
    pub image_models: Vec<String>,
    pub num_ctx: Option<u32>,
    /// Ollama only: how long a loaded model stays in memory after a request (for example `30m`, or `-1` to keep it loaded).
    pub keep_alive: Option<String>,
    pub effort: Option<String>,
    pub max_tokens: Option<u32>,
    /// Ollama only: how long to wait for the first answer before skipping this
    /// model, capped by `router.first_event_timeout_seconds`.
    pub first_event_timeout_seconds: Option<u64>,
}

impl ProviderDefinition {
    /// The endpoint URL: the configured one, or the OpenRouter default for the
    /// `openrouter` definition.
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

    /// Resolves an alias, or accepts a model ID directly when permitted.
    pub fn resolve_model<'a>(&'a self, requested: &'a str) -> Option<std::borrow::Cow<'a, str>> {
        if let Some(model) = self.aliases.get(requested) {
            return Some(std::borrow::Cow::Borrowed(model));
        }
        (self.models.is_empty()
            || self
                .models
                .iter()
                .any(|allowed| model_matches(allowed, requested)))
        .then_some(std::borrow::Cow::Borrowed(requested))
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct GlobalConfig {
    #[serde(default)]
    pub deny_models: Vec<String>,
    /// Ordered provider models for cycle mode. Repeated identical selectors weight which
    /// provider starts requests; unique models for each provider retain their configured order.
    /// Bare model IDs remain OpenRouter selectors for compatibility.
    #[serde(default, alias = "cyling_models_order")]
    pub cycling_models_order: Vec<String>,
}

/// The `[[provider.definition]]` list: every provider, built-in or not, is
/// declared here with its own `enabled`, `priority` and `models`.
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ProviderSection {
    #[serde(default)]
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
pub enum Guard {
    CodePreserving,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageConfig {
    pub name: String,
    /// Legacy routing tier. New configurations should select a provider directly.
    pub tier: Option<Tier>,
    pub model: String,
    #[serde(default = "d_prompt")]
    pub prompt: String,
    #[serde(default)]
    pub input: InputMode,
    /// Forward request tools to this stage; disable for text-only profiles such as planning.
    #[serde(default = "d_stage_tools")]
    pub tools: bool,
    /// Anthropic effort override for this stage (`low`, `medium`, `high`, `xhigh`, `max`).
    pub effort: Option<String>,
    pub temperature: Option<f32>,
    pub num_ctx: Option<u32>,
    pub keep_alive: Option<String>,
    #[serde(default = "d_stage_timeout")]
    pub timeout_seconds: u64,
    #[serde(default)]
    pub on_error: OnError,
    pub provider: Option<ProfileProvider>,
    pub guard: Option<Guard>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ProfileConfig {
    pub name: String,
    /// Empty = any language.
    #[serde(default)]
    pub languages: Vec<String>,
    /// Empty = any task.
    #[serde(default)]
    pub tasks: Vec<Task>,
    #[serde(default)]
    pub stages: Vec<StageConfig>,
    /// Inline settings for a profile with exactly one stage.
    pub tier: Option<Tier>,
    pub model: Option<String>,
    pub prompt: Option<String>,
    pub input: Option<InputMode>,
    pub tools: Option<bool>,
    pub effort: Option<String>,
    pub temperature: Option<f32>,
    pub num_ctx: Option<u32>,
    pub keep_alive: Option<String>,
    pub timeout_seconds: Option<u64>,
    pub on_error: Option<OnError>,
    pub provider: Option<ProfileProvider>,
    pub guard: Option<Guard>,
}

impl ProfileConfig {
    fn has_inline_stage(&self) -> bool {
        self.tier.is_some()
            || self.model.is_some()
            || self.prompt.is_some()
            || self.input.is_some()
            || self.tools.is_some()
            || self.effort.is_some()
            || self.temperature.is_some()
            || self.num_ctx.is_some()
            || self.keep_alive.is_some()
            || self.timeout_seconds.is_some()
            || self.on_error.is_some()
            || self.provider.is_some()
            || self.guard.is_some()
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompletionConfig {
    pub tier: Tier,
    pub model: String,
    #[serde(default = "d_minus_one")]
    pub keep_alive: String,
    #[serde(default = "d_completion_tokens")]
    pub max_tokens: u32,
    #[serde(default = "d_completion_temp")]
    pub temperature: f32,
    #[serde(default = "d_completion_timeout")]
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

/// Which API a coverage-ladder rung calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LadderProvider {
    /// OpenAI, through its provider definition or a legacy `[cloud.openai_fallback]`.
    Openai,
    /// Anthropic, through its provider definition or a legacy `[cloud.quota_fallback]`.
    Anthropic,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LadderRung {
    pub provider: LadderProvider,
    pub model: String,
}

/// Escalation for a request whose goal is 100% coverage. The first rung answers
/// first; each `attempts_per_rung` coverage reports still below 100% move one rung up.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageConfig {
    #[serde(default = "d_coverage_attempts")]
    pub attempts_per_rung: usize,
    #[serde(default = "d_coverage_ladder")]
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
/// Ollama first-event wait when a provider does not set its own. It is still capped
/// by `router.first_event_timeout_seconds`.
pub const DEFAULT_OLLAMA_FIRST_EVENT_TIMEOUT_SECS: u64 = 30;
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
    pub fn load(path: &Path) -> Result<Config, ConfigError> {
        let text =
            std::fs::read_to_string(path).map_err(|e| ConfigError::Read(path.to_path_buf(), e))?;
        Config::from_toml_str(&text)
    }

    /// The routing scorer: the weights file when `router.weights` is set,
    /// otherwise the built-in weights.
    pub fn load_scorer(&self) -> Result<Scorer, ConfigError> {
        let Some(path) = self
            .router
            .weights
            .as_deref()
            .filter(|p| !p.trim().is_empty())
        else {
            return Ok(Scorer::default());
        };
        let path = expand_home(path);
        let text = std::fs::read_to_string(&path).map_err(|e| {
            ConfigError::Invalid(format!(
                "router.weights: cannot read {}: {e}",
                path.display()
            ))
        })?;
        Scorer::from_toml_str(&text)
            .map_err(|e| ConfigError::Invalid(format!("{}: {e}", path.display())))
    }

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
            let Some(model) = profile.model.take() else {
                return invalid(format!(
                    "profile `{}` inline stage settings require `model` and either `provider` or legacy `tier`",
                    profile.name
                ));
            };
            if profile.tier.is_none() && profile.provider.is_none() {
                return invalid(format!(
                    "profile `{}` inline stage settings require `model` and either `provider` or legacy `tier`",
                    profile.name
                ));
            }
            profile.stages.push(StageConfig {
                name: profile.name.clone(),
                tier: profile.tier,
                model,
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
                on_error: profile.on_error.take().unwrap_or_default(),
                provider: profile.provider.take(),
                guard: profile.guard.take(),
            });
            profile.tier = None;
        }
        Ok(())
    }

    pub fn tier(&self, tier: Tier) -> Option<&TierConfig> {
        self.tiers.iter().find(|t| t.name == tier)
    }

    /// The definition named `name`, if the config declares one.
    pub fn provider(&self, name: &str) -> Option<&ProviderDefinition> {
        self.provider.definition.iter().find(|d| d.name == name)
    }

    /// Whether the provider named `name` is enabled. Providers without a
    /// definition default to enabled.
    pub fn provider_enabled(&self, name: &str) -> bool {
        self.provider(name).is_none_or(|d| d.enabled)
    }

    /// Priority of the provider named `name`. Lower values are preferred.
    pub fn provider_priority(&self, name: &str) -> u32 {
        self.provider(name)
            .map_or_else(d_provider_priority, |d| d.priority)
    }

    /// The model allowlist of the provider named `name`; empty = no restriction.
    pub fn provider_models(&self, name: &str) -> &[String] {
        self.provider(name).map_or(&[], |d| d.models.as_slice())
    }

    /// The `openai_compat` definition serving `host`, matched by endpoint URL.
    fn compat_definition(&self, host: &str) -> Option<&ProviderDefinition> {
        let host = reqwest::Url::parse(host)
            .ok()
            .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
            .unwrap_or_else(|| host.to_ascii_lowercase());
        self.provider.definition.iter().find(|d| {
            d.backend == BackendKind::OpenaiCompat
                && reqwest::Url::parse(d.endpoint_url())
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_owned))
                    .is_some_and(|h| h.eq_ignore_ascii_case(&host))
        })
    }

    /// Priority for an OpenAI-compatible host: its definition's priority when
    /// one is declared, otherwise the default.
    pub fn compat_host_priority(&self, host: &str) -> u32 {
        self.compat_definition(host)
            .map_or_else(d_provider_priority, |d| d.priority)
    }

    /// Priority for a profile provider. Lower values are preferred.
    pub fn profile_provider_priority(&self, provider: ProfileProvider) -> u32 {
        self.provider_priority(provider.as_str())
    }

    /// Check if an OpenAI-compatible host is enabled: true unless a definition
    /// for its endpoint disables it.
    pub fn compat_host_enabled(&self, host: &str) -> bool {
        self.compat_definition(host).is_none_or(|d| d.enabled)
    }

    /// Model whitelist check for an OpenAI-compatible host.
    pub fn compat_model_allowed(&self, host: &str, model: &str) -> bool {
        self.compat_definition(host)
            .is_none_or(|d| self.model_allowed(&d.name, model))
    }

    pub fn profile_provider_enabled(&self, provider: ProfileProvider) -> bool {
        self.provider_enabled(provider.as_str())
    }

    pub fn profile_model_allowed(&self, provider: ProfileProvider, model: &str) -> bool {
        self.model_allowed(provider.as_str(), model)
    }

    /// Whether an `openrouter` definition is configured and enabled.
    pub fn openrouter_enabled(&self) -> bool {
        self.provider("openrouter").is_some_and(|d| d.enabled)
    }

    pub fn openrouter_priority(&self) -> u32 {
        self.provider("openrouter")
            .map_or_else(d_provider_priority, |d| d.priority)
    }

    /// OpenRouter's definition, including disabled entries (used to construct
    /// explicit skipped attempts).
    pub fn openrouter_definition(&self) -> Option<&ProviderDefinition> {
        self.provider("openrouter")
    }

    /// The enabled `openrouter` definition; automatic routing needs one.
    pub fn openrouter(&self) -> Option<&ProviderDefinition> {
        self.openrouter_definition().filter(|d| d.enabled)
    }

    /// Whether a cycle selector refers to a provider that is configured but disabled.
    /// Bare selectors retain their historic meaning as OpenRouter models.
    pub(crate) fn cycle_selector_provider_disabled(&self, selector: &str) -> bool {
        let name = selector
            .split_once('.')
            .filter(|(name, _)| self.provider(name).is_some())
            .map(|(name, _)| name)
            .unwrap_or("openrouter");
        self.provider(name)
            .is_some_and(|provider| !provider.enabled)
    }

    /// Resolves a cycle selector as `<provider>.<model-or-alias>`. Bare selectors
    /// retain their historic meaning as OpenRouter models.
    pub fn resolve_cycle_selector<'a>(
        &'a self,
        selector: &'a str,
    ) -> Option<(&'a ProviderDefinition, std::borrow::Cow<'a, str>)> {
        let (name, requested) = selector
            .split_once('.')
            .filter(|(name, _)| self.provider(name).is_some())
            .unwrap_or(("openrouter", selector));
        let provider = self.provider(name).filter(|provider| provider.enabled)?;
        if provider.backend == BackendKind::Ollama && provider.name != "ollama" {
            return None;
        }
        let model = provider.resolve_model(requested)?;
        self.model_allowed(name, &model)
            .then_some((provider, model))
    }

    /// Whether `model` is allowed for the provider named `provider`.
    /// Global denials take precedence over per-provider whitelists.
    pub fn model_allowed(&self, provider: &str, model: &str) -> bool {
        !self
            .global
            .deny_models
            .iter()
            .any(|denied| model_matches(denied, model))
            && self.model_whitelisted(provider, model)
    }

    fn model_whitelisted(&self, provider: &str, model: &str) -> bool {
        let list = self.provider_models(provider);
        list.is_empty() || list.iter().any(|allowed| model_matches(allowed, model))
    }

    /// Whether `model` is allowed for a backend kind (uses the backend's name).
    pub fn model_allowed_for(&self, kind: BackendKind, model: &str) -> bool {
        self.model_allowed(kind.as_str(), model)
    }

    /// The template for a prompt key: user override first, then the default.
    pub fn prompt_template(&self, key: &str) -> Option<String> {
        self.prompts
            .get(key)
            .cloned()
            .or_else(|| prompts::default_template(key).map(str::to_owned))
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.router.ollama_startup_keep_alive.trim().is_empty() {
            return invalid("router.ollama_startup_keep_alive must not be empty");
        }
        if self.server.listen.parse::<SocketAddr>().is_err() {
            return invalid(format!(
                "server.listen `{}` is not a socket address like 127.0.0.1:8787",
                self.server.listen
            ));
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
            if d.name == "openrouter" && d.models.is_empty() {
                return invalid("provider `openrouter`: models must not be empty");
            }
            for (alias, model) in &d.aliases {
                if alias.trim().is_empty() || alias.contains('/') {
                    return invalid(format!(
                        "provider `{}`: aliases must be non-empty names without `/`",
                        d.name
                    ));
                }
                if model.trim().is_empty() {
                    return invalid(format!(
                        "provider `{}`: alias `{alias}` must point to a model",
                        d.name
                    ));
                }
                if !d.models.is_empty()
                    && !d.models.iter().any(|allowed| model_matches(allowed, model))
                {
                    return invalid(format!(
                        "provider `{}`: alias `{alias}` targets `{model}`, which is not in models",
                        d.name
                    ));
                }
            }
        }
        for selector in &self.global.cycling_models_order {
            if self.cycle_selector_provider_disabled(selector) {
                continue;
            }
            if self.resolve_cycle_selector(selector).is_none() {
                return invalid(format!(
                    "global.cycling_models_order entry `{selector}` must resolve to an enabled provider and allowed model; use `<provider>.<model-or-alias>`"
                ));
            }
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
        let has_anthropic_endpoint =
            self.provider("anthropic").is_some_and(|provider| {
                provider.enabled && provider.backend == BackendKind::Anthropic
            }) || self.tier(Tier::Cloud).is_some_and(|tier| {
                tier.backend == BackendKind::Anthropic || tier.dialect == Dialect::Anthropic
            }) || self
                .cloud
                .as_ref()
                .and_then(|cloud| cloud.quota_fallback.as_ref())
                .is_some_and(|fallback| {
                    fallback.backend == BackendKind::Anthropic
                        || fallback.dialect == Dialect::Anthropic
                });
        match estimator.model {
            TimeoutEstimatorModel::Haiku55 if !has_anthropic_endpoint => {
                return invalid(
                    "router.timeout_estimator.model = `claude-haiku-5-5` requires an enabled Anthropic provider or legacy Anthropic tier/fallback",
                );
            }
            TimeoutEstimatorModel::Nemotron35Lightning
                if self
                    .tier(Tier::Local)
                    .is_none_or(|tier| tier.backend != BackendKind::Ollama) =>
            {
                return invalid(
                    "router.timeout_estimator.model = `nemotron-3.5-lightning:latest` requires an Ollama local tier",
                );
            }
            TimeoutEstimatorModel::OpenRouterLuna | TimeoutEstimatorModel::OpenRouterHaiku => {
                let model = estimator.model.model_id();
                if let Some(provider) = self.provider("openrouter").filter(|p| p.enabled)
                    && provider
                        .resolve_model(model)
                        .is_none_or(|resolved| !self.model_allowed("openrouter", &resolved))
                {
                    return invalid(format!(
                        "router.timeout_estimator.model = `{}` requires an allowed OpenRouter model",
                        match estimator.model {
                            TimeoutEstimatorModel::OpenRouterLuna => "openrouter.luna",
                            _ => "openrouter.haiku",
                        }
                    ));
                }
            }
            _ => {}
        }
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
                            let task_label =
                                task.map_or_else(|| "*".to_owned(), |task| format!("{task:?}"));
                            return invalid(format!(
                                "profile `{pn}` claims (language {language}, task {task_label}) which another profile already claims"
                            ));
                        }
                    }
                }
            }
            let mut stage_names: HashSet<&str> = HashSet::new();
            for (i, s) in p.stages.iter().enumerate() {
                self.validate_stage(pn, i, s, &mut stage_names)?;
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
        if let Some(effort) = &s.effort {
            if s.provider != Some(ProfileProvider::Anthropic) {
                return invalid(format!("{at}: effort requires provider = \"anthropic\""));
            }
            if !matches!(effort.as_str(), "low" | "medium" | "high" | "xhigh" | "max") {
                return invalid(format!(
                    "{at}: effort must be low, medium, high, xhigh or max"
                ));
            }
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

        if let Some(provider) = s.provider {
            let provider_name = match provider {
                ProfileProvider::Openai => "openai",
                ProfileProvider::Anthropic => "anthropic",
                ProfileProvider::Mistral => "mistral",
            };
            if !self.model_whitelisted(provider_name, &s.model) {
                return invalid(format!(
                    "{at}: model `{}` is not allowed by provider whitelist `{provider_name}`",
                    s.model
                ));
            }
        }

        Ok(())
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
    resolve_secret_with_sources(
        literal,
        env_name,
        |name| std::env::var(name).ok(),
        api_key_from_file,
    )
}

/// Read and validate the host-local API key file. The result is cached for the
/// process lifetime; missing files are allowed so environment-only setups work.
pub fn validate_api_keys_file() -> Result<(), ConfigError> {
    validate_api_keys_result(API_KEYS.get_or_init(load_api_keys_file))
}

fn validate_api_keys_result(
    result: &Result<HashMap<String, String>, ConfigError>,
) -> Result<(), ConfigError> {
    result
        .as_ref()
        .map(|_| ())
        .map_err(api_keys_error_for_startup)
}

fn api_keys_error_for_startup(error: &ConfigError) -> ConfigError {
    match error {
        ConfigError::ApiKeysRead(path, error) => ConfigError::Invalid(format!(
            "cannot read API keys file {}: {error}",
            path.display()
        )),
        ConfigError::ApiKeysParse(path, error) => {
            ConfigError::Invalid(format!("invalid API keys file {}: {error}", path.display()))
        }
        other => ConfigError::Invalid(other.to_string()),
    }
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ApiKeysFile {
    #[serde(default)]
    keys: HashMap<String, String>,
}

static API_KEYS: OnceLock<Result<HashMap<String, String>, ConfigError>> = OnceLock::new();

fn load_api_keys_file() -> Result<HashMap<String, String>, ConfigError> {
    let Some(home) = std::env::var_os("HOME") else {
        return Ok(HashMap::new());
    };
    read_api_keys(&PathBuf::from(home).join(".ai-router-rs/apikeys.toml"))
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
        .filter_map(|(name, value)| {
            let value = value.trim();
            (!value.is_empty()).then(|| (name, value.to_owned()))
        })
        .collect())
}

fn api_key_from_file(name: &str) -> Option<String> {
    api_key_from_result(API_KEYS.get_or_init(load_api_keys_file), name)
}

fn api_key_from_result(
    result: &Result<HashMap<String, String>, ConfigError>,
    name: &str,
) -> Option<String> {
    result.as_ref().ok()?.get(name).cloned()
}

fn model_matches(allowed: &str, model: &str) -> bool {
    allowed == model
}

#[doc(hidden)]
pub fn resolve_secret_with(
    literal: Option<&str>,
    env_name: Option<&str>,
    lookup: impl FnOnce(&str) -> Option<String>,
) -> Option<String> {
    resolve_secret_with_sources(literal, env_name, lookup, |_| None)
}

#[doc(hidden)]
pub fn resolve_secret_with_sources(
    literal: Option<&str>,
    env_name: Option<&str>,
    lookup_env: impl FnOnce(&str) -> Option<String>,
    lookup_file: impl FnOnce(&str) -> Option<String>,
) -> Option<String> {
    if let Some(key) = literal.map(str::trim).filter(|key| !key.is_empty()) {
        return Some(key.to_owned());
    }
    let name = env_name?;
    lookup_file(name)
        .or_else(|| lookup_env(name))
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// Expands a leading `~/` using `$HOME`.
pub fn expand_home(path: &str) -> PathBuf {
    expand_home_in(path, std::env::var_os("HOME").map(PathBuf::from).as_deref())
}

#[doc(hidden)]
pub fn expand_home_in(path: &str, home: Option<&Path>) -> PathBuf {
    match (path.strip_prefix("~/"), home) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(path),
    }
}

#[cfg(test)]
#[path = "../tests/unit_config.rs"]
mod tests;
