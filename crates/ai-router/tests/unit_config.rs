//! Public configuration parsing, validation, defaults, and file behavior.
use ai_router::config::*;
use ai_router::effort::EffortLevel;
use ai_router_shared::Tier;
use std::error::Error;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

const EXAMPLE: &str = include_str!("../../../config.example.toml");

fn err(text: &str) -> String {
    match Config::from_toml_str(text) {
        Ok(_) => panic!("expected a config error"),
        Err(e) => e.to_string(),
    }
}

fn profile_named<'a>(config: &'a Config, name: &str) -> &'a ProfileConfig {
    config
        .profiles
        .iter()
        .find(|p| p.name == name)
        .expect("test setup failed")
}

#[test]
fn global_defaults_and_optional_features_can_be_enabled() {
    let default = Config::from_toml_str(MIN).expect("minimal config should be valid");
    assert_eq!(default.global.quota_error_threshold, 5);
    assert!(!default.global.random_estimator);
    assert!(!default.global.citation_before_time);

    let configured = Config::from_toml_str(&format!(
        "{MIN}\n[global]\nquota_error_threshold = 0\nrandom_estimator = true\ncitation_before_time = true\n"
    ))
    .expect("global options should be valid");
    assert_eq!(configured.global.quota_error_threshold, 0);
    assert!(configured.global.random_estimator);
    assert!(configured.global.citation_before_time);
}

#[test]
fn analytics_requires_an_inference_key_hash_when_enabled() {
    let settings = format!("{MIN}\n[analytics]\nenabled = true\n");
    assert!(err(&settings).contains("analytics.key_hash"));
    let hash = "a".repeat(64);
    let enabled = format!("{settings}key_hash = \"{hash}\"\n");
    assert!(
        Config::from_toml_str(&enabled)
            .expect("valid analytics config")
            .analytics
            .enabled
    );
    assert!(
        err(&format!("{enabled}management_key_env = \" \"\n"))
            .contains("analytics.management_key_env")
    );
}

const MIN: &str = r#"
[[tiers]]
name = "local"
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = ["m"]

[[profiles]]
name = "standard"

  [[profiles.stages]]
  name = "standard-luna"
  provider = "openai"
  model = "gpt-6-luna"

[[profiles]]
name = "medium"

  [[profiles.stages]]
  name = "medium-luna"
  provider = "openai"
  model = "gpt-6-luna"

[[profiles]]
name = "extra"

  [[profiles.stages]]
  name = "extra-luna"
  provider = "openai"
  model = "gpt-6-luna"

[[profiles]]
name = "max"

  [[profiles.stages]]
  name = "max-luna"
  provider = "openai"
  model = "gpt-6-luna"
"#;

#[test]
fn example_enables_configured_providers_and_model_aliases() {
    let config = Config::from_toml_str(EXAMPLE).expect("config.example.toml must stay valid");
    for provider in ["openai", "anthropic", "gemini"] {
        assert!(
            config.provider_enabled(provider),
            "{provider} should be enabled"
        );
    }
    assert!(
        config.provider_enabled("ollama"),
        "Ollama should be enabled"
    );
    assert!(
        !config.provider_enabled("openrouter"),
        "OpenRouter should be configured but disabled"
    );
    assert!(config.tier(Tier::Local).is_none());
    assert_eq!(
        config.provider("ollama").expect("test setup failed").hosts,
        ["http://127.0.0.1:11434"]
    );
    assert_eq!(
        config
            .provider("ollama")
            .expect("test setup failed")
            .model_ids()
            .collect::<Vec<_>>(),
        [
            "lfm3:latest",
            "nemotron-3.5-lightning:latest",
            "gemma4:26b",
            "granite4.2:latest"
        ]
    );

    assert_eq!(
        config.router.timeout_estimator.model,
        TimeoutEstimatorModel::GeminiHydrogen
    );
    assert_eq!(
        config.router.timeout_estimator.alternate_models,
        vec![
            TimeoutEstimatorModel::Gpt6Luna,
            TimeoutEstimatorModel::Haiku55
        ],
        "the example should fall back to GPT-6 Luna, then Haiku, when Hydrogen is unavailable"
    );
    let with_local_tier = format!("{EXAMPLE}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\n");
    Config::from_toml_str(&with_local_tier)
        .expect("the local tier inherits its hosts from provider.definition");

    assert_eq!(
        config
            .provider("openrouter")
            .expect("test setup failed")
            .model_ids()
            .collect::<Vec<_>>(),
        [
            "openrouter/free",
            "openrouter/auto-code",
            "openai/gpt-6-luna",
            "openai/gpt-6.1-terra",
            "openai/gpt-6.2-sol",
            "anthropic/claude-haiku-5-5",
            "anthropic/claude-sonnet-5-5",
            "google/gemini-4-hydrogen",
            "google/gemini-4-neon",
            "google/gemini-4-carbon",
            "amazon/ergo-1.0",
            "mistralai/mistral-large-4-0",
            "mistralai/mistral-5-flash",
            "mistralai/devstral-2512",
            "mistralai/mistral-nemo"
        ]
    );
    assert_eq!(
        config
            .provider("openrouter")
            .expect("test setup failed")
            .resolve_model("le-chonk")
            .as_deref(),
        Some("mistralai/mistral-large-4-0")
    );
}

#[test]
fn provider_batch_is_opt_in_and_restricted_to_supported_backends() {
    let default = Config::from_toml_str(EXAMPLE).expect("example config is valid");
    assert!(
        !default
            .provider("openai")
            .expect("OpenAI is configured")
            .batch,
        "batch mode must remain opt-in"
    );

    let enabled_text = EXAMPLE.replace(
        "# batch = true # OpenAI Batch is lower cost (typically 50% off), but may take up to 24 hours.",
        "batch = true",
    );
    let enabled = Config::from_toml_str(&enabled_text).expect("OpenAI batch is supported");
    assert!(
        enabled
            .provider("openai")
            .expect("OpenAI is configured")
            .batch
    );

    let openrouter_batch_text = EXAMPLE.replace(
        "# batch = true # Opt in to asynchronous batches; often cheaper, but a normal chat waits for completion.",
        "batch = true",
    );
    let openrouter_batch =
        Config::from_toml_str(&openrouter_batch_text).expect("OpenRouter batch is supported");
    assert!(
        openrouter_batch
            .provider("openrouter")
            .expect("OpenRouter is configured")
            .batch
    );

    let unsupported_text = EXAMPLE.replace(
        "backend = \"ollama\"\nhosts =",
        "backend = \"ollama\"\nbatch = true\nhosts =",
    );
    assert!(err(&unsupported_text).contains("batch is supported only"));

    let conflicting_text = enabled_text.replace(
        "# service_tier = \"flex\" # optional lower-cost processing; slower and may be unavailable",
        "service_tier = \"flex\"",
    );
    assert!(err(&conflicting_text).contains("service_tier cannot be combined with batch = true"));
}

#[test]
fn example_config_parses_and_matches_the_decisions() {
    let c = Config::from_toml_str(EXAMPLE).expect("config.example.toml must stay valid");
    assert!(c.tiers.is_empty());
    assert!(c.tier(Tier::Local).is_none());
    assert!(
        c.provider("ollama")
            .is_some_and(|provider| provider.enabled)
    );
    assert!(
        c.provider_enabled("openai")
            && c.provider_enabled("anthropic")
            && c.provider_enabled("gemini")
    );
    assert!(c.provider_enabled("ollama"));
    assert!(c.openrouter().is_none());
    assert!(c.provider("mistral").is_none());
    assert!(c.model_allowed("openai", "gpt-6-luna"));
    assert!(!c.model_allowed("openai", "other-model"));
    assert_eq!(
        crate::support::provider_models(&c, "openai")
            .iter()
            .map(|model| model.id.as_str())
            .collect::<Vec<_>>(),
        ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"]
    );
    assert!(c.model_allowed("anthropic", "claude-haiku-5-5"));
    assert!(!c.model_allowed("anthropic", "claude-opus-5-5"));
    assert!(c.model_allowed("anthropic", "claude-sonnet-5-5"));
    assert!(!c.model_allowed("anthropic", "claude-fable-5-1"));
    assert!(!c.model_allowed("anthropic", "claude-fable-5-2"));
    assert!(!c.model_allowed("openai", "gpt-6.2-astra"));
    assert!(c.model_allowed("gemini", "gemini-4-hydrogen"));
    assert_eq!(
        crate::support::provider_models(&c, "gemini")
            .iter()
            .map(|model| model.id.as_str())
            .collect::<Vec<_>>(),
        ["gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"],
        "all configured Gemini models should be available"
    );
    assert_eq!(
        crate::support::provider_models(&c, "openrouter")
            .iter()
            .map(|model| model.id.as_str())
            .collect::<Vec<_>>(),
        [
            "openrouter/free",
            "openrouter/auto-code",
            "openai/gpt-6-luna",
            "openai/gpt-6.1-terra",
            "openai/gpt-6.2-sol",
            "anthropic/claude-haiku-5-5",
            "anthropic/claude-sonnet-5-5",
            "google/gemini-4-hydrogen",
            "google/gemini-4-neon",
            "google/gemini-4-carbon",
            "amazon/ergo-1.0",
            "mistralai/mistral-large-4-0",
            "mistralai/mistral-5-flash",
            "mistralai/devstral-2512",
            "mistralai/mistral-nemo",
        ],
        "OpenRouter models should match the latest configured allowlist"
    );
    assert_eq!(
        c.global.cycling_models_order,
        [
            "ollama.lfm",
            "ollama.nemotron",
            "ollama.granite",
            "ollama.gemma",
            "openrouter.free",
            "gemini.hydrogen",
            "openai.luna",
            "anthropic.haiku",
            "gemini.neon",
            "openai.terra",
            "anthropic.sonnet",
            "gemini.carbon",
            "openai.sol",
            "openrouter.nemo",
            "openrouter.devstral",
            "openrouter.ergo",
            "openrouter.nemochonk",
            "openrouter.hydrogen",
            "openrouter.luna",
            "openrouter.le-chonk",
            "openrouter.haiku",
            "openrouter.auto",
        ],
        "the example should preserve the configured cross-provider cycle order"
    );
    assert!(c.cloud.is_none());
    assert!(c.router.timeout_estimator.enabled);
    assert_eq!(
        c.router.timeout_estimator.model,
        TimeoutEstimatorModel::GeminiHydrogen
    );
    assert_eq!(c.router.timeout_estimator.timeout_seconds, 10);
    assert_eq!(c.router.timeout_estimator.min_stage_timeout_seconds, 15);
    assert_eq!(c.router.timeout_estimator.max_stage_timeout_seconds, 120);

    let code = c
        .profiles
        .iter()
        .find(|p| p.name == "code")
        .expect("test setup failed");
    assert_eq!(code.workflow, Some(ProfileWorkflow::Code));
    assert_eq!(code.stages.len(), 5);
    for (index, (stage, (name, level, prompt))) in code
        .stages
        .iter()
        .zip([
            ("plan", EffortLevel::Max, "code-plan"),
            ("tests", EffortLevel::Extra, "code-tests"),
            ("implement", EffortLevel::Medium, "code-implement"),
            ("docs", EffortLevel::Standard, "code-docs"),
            ("review", EffortLevel::Extra, "code-review"),
        ])
        .enumerate()
    {
        assert_eq!(stage.name, name);
        assert_eq!(stage.auto_effort, Some(level));
        assert_eq!(stage.prompt, prompt);
        assert_eq!(
            stage.input,
            if index == 0 {
                InputMode::Request
            } else {
                InputMode::RequestAndPrevious
            }
        );
        assert!(
            stage.tools,
            "{name} needs tools, including planning read tools"
        );
        assert_eq!(stage.timeout_seconds, 120);
        assert!(stage.model.is_empty());
        assert!(stage.provider.is_none());
        assert!(stage.tier.is_none());
        assert!(stage.alternate_providers.is_empty());
        assert!(stage.effort.is_none());
    }
    assert_eq!(code.tasks, [Task::Codegen]);
    assert_eq!(code.languages, Vec::<String>::new());
    let names: Vec<_> = c.profiles.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(
        names,
        ["code", "standard", "medium", "extra", "max"],
        "the example should define the code workflow and all four auto effort pools"
    );
    let extra = c
        .profiles
        .iter()
        .find(|profile| profile.name == "extra")
        .expect("test setup failed");
    let extra_models: Vec<_> = extra
        .stages
        .iter()
        .map(|stage| stage.model.as_str())
        .collect();
    assert_eq!(
        extra_models,
        ["carbon", "sol", "terra"],
        "extra effort should use Gemini Carbon, GPT-6 Sol and GPT-6.1 Terra"
    );
    for profile in &c.profiles {
        for stage in &profile.stages {
            if stage.auto_effort.is_some() {
                continue;
            }
            assert!(profile.workflow.is_none());
            let provider = stage
                .provider
                .as_deref()
                .and_then(|name| c.provider(name))
                .expect("every example stage should name a configured provider");
            assert!(
                provider.alias_target(&stage.model).is_some(),
                "stage `{}` of profile `{}` should name its model by the provider alias, got `{}`",
                stage.name,
                profile.name,
                stage.model
            );
        }
    }
    assert!(c.completion.is_none());
    let cache = c.cache.expect("test setup failed");
    assert_eq!(
        (cache.entries, cache.ttl_seconds, cache.max_value_bytes),
        (1024, 86_400, 65_536)
    );
    assert_eq!(cache.path, "~/.local/share/ai-router/cache");
}

#[test]
fn coverage_ladder_defaults_and_validation() {
    let c = Config::from_toml_str(MIN).expect("test setup failed");
    assert_eq!(c.coverage.attempts_per_rung, 2);
    assert_eq!(
        c.coverage
            .ladder
            .iter()
            .map(|r| (r.provider.clone(), r.model.as_str()))
            .collect::<Vec<_>>(),
        [
            (LadderProvider::Openai, "gpt-6-luna"),
            (LadderProvider::Anthropic, "claude-haiku-5-5"),
        ]
    );
    for (extra, expected) in [
        (
            "[coverage]\nattempts_per_rung = 0",
            "attempts_per_rung must be positive",
        ),
        ("[coverage]\nladder = []", "needs at least one"),
        (
            "[[coverage.ladder]]\nprovider = \"openai\"\nmodel = \" \"",
            "rungs need a model",
        ),
    ] {
        let error = err(&format!("{MIN}\n{extra}"));
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn coverage_ladder_rungs_accept_provider_definition_names() {
    let extra = r#"
[[provider.definition]]
name = "openrouter"
backend = "openai_compat"
models = [{ id = "openrouter/free" }]

[coverage]
attempts_per_rung = 5

[[coverage.ladder]]
provider = "openrouter"
model = "openrouter/free"

[[coverage.ladder]]
provider = "openai"
model = "gpt-6-luna"
"#;
    let c = Config::from_toml_str(&format!("{MIN}{extra}"))
        .expect("definition-name rungs should be valid");
    assert_eq!(c.coverage.attempts_per_rung, 5);
    assert_eq!(
        c.coverage.ladder[0].provider,
        LadderProvider::Definition("openrouter".into()),
        "any configured provider name should be accepted as a rung"
    );
    assert_eq!(c.coverage.ladder[0].model, "openrouter/free");
    assert_eq!(
        c.coverage.ladder[1].provider,
        LadderProvider::Openai,
        "built-in rungs keep their dedicated routing"
    );

    let unknown = format!("{MIN}\n[[coverage.ladder]]\nprovider = \"openroutor\"\nmodel = \"m\"\n");
    assert!(
        err(&unknown).contains("needs a [[provider.definition]]"),
        "a typo'd definition rung should be rejected at startup"
    );

    let not_a_string = format!("{MIN}\n[[coverage.ladder]]\nprovider = 5\nmodel = \"m\"\n");
    assert!(
        err(&not_a_string).contains("invalid type"),
        "a non-string rung provider should be a parse error"
    );
}

#[test]
fn timeout_estimator_limits_and_models_are_validated() {
    let zero_timeout = format!("{MIN}\n[router.timeout_estimator]\ntimeout_seconds = 0\n");
    assert!(err(&zero_timeout).contains("timeout_seconds must be positive"));

    let inverted = format!(
        "{MIN}\n[router.timeout_estimator]\nmin_stage_timeout_seconds = 30\nmax_stage_timeout_seconds = 20\n"
    );
    assert!(err(&inverted).contains("must not exceed"));

    let no_cloud = format!(
        "{MIN}\n[router.timeout_estimator]\nenabled = true\nmodel = \"claude-haiku-5-5\"\n"
    );
    assert!(err(&no_cloud).contains("requires an enabled Anthropic provider"));

    let zero_minimum =
        format!("{MIN}\n[router.timeout_estimator]\nmin_stage_timeout_seconds = 0\n");
    assert!(err(&zero_minimum).contains("min_stage_timeout_seconds must be positive"));

    let zero_maximum =
        format!("{MIN}\n[router.timeout_estimator]\nmax_stage_timeout_seconds = 0\n");
    assert!(err(&zero_maximum).contains("max_stage_timeout_seconds must be positive"));

    let no_local_ollama = format!(
        "{}\n[router.timeout_estimator]\nenabled = true\nmodel = \"nemotron-3.5-lightning:latest\"\n",
        MIN.replace("name = \"local\"", "name = \"remote\"")
    );
    assert!(err(&no_local_ollama).contains("requires an Ollama local tier"));

    let compat_local = "[[tiers]]\nname = \"local\"\nbackend = \"openai_compat\"\nbase_url = \"http://127.0.0.1:8080/v1\"\nmodels = [\"m\"]\n";
    let non_ollama_local = format!(
        "{compat_local}\n[router.timeout_estimator]\nenabled = true\nmodel = \"nemotron-3.5-lightning:latest\"\n"
    );
    assert!(err(&non_ollama_local).contains("requires an Ollama local tier"));

    let invalid_model =
        format!("{MIN}\n[router.timeout_estimator]\nenabled = true\nmodel = \"unknown\"\n");
    assert!(err(&invalid_model).contains("must name a provider and model"));
}

#[test]
fn auto_strategy_defaults_to_scorer_and_accepts_estimator_opt_in() {
    let default = Config::from_toml_str(MIN).expect("test setup failed");
    assert_eq!(default.router.auto.strategy, AutoStrategy::Scorer);

    let estimator =
        Config::from_toml_str(&format!("{MIN}\n[router.auto]\nstrategy = \"estimator\"\n"))
            .expect("the estimator strategy should parse");
    assert_eq!(estimator.router.auto.strategy, AutoStrategy::Estimator);

    let invalid = err(&format!("{MIN}\n[router.auto]\nstrategy = \"random\"\n"));
    assert!(invalid.contains("strategy"), "{invalid}");
}

#[test]
fn timeout_estimator_defaults_are_disabled_and_bounded() {
    let c = Config::from_toml_str(MIN).expect("test setup failed");
    let estimator = c.router.timeout_estimator;
    assert!(
        !estimator.enabled,
        "each estimate is a paid call, so it is opt-in"
    );
    assert_eq!(estimator.model, TimeoutEstimatorModel::Gpt6Luna);
    assert!(estimator.alternate_models.is_empty());
    assert_eq!(estimator.timeout_seconds, 10);
    assert_eq!(estimator.min_stage_timeout_seconds, 15);
    assert_eq!(estimator.max_stage_timeout_seconds, 600);
}

#[test]
fn an_empty_cache_section_takes_the_defaults_and_bad_sizes_are_refused() {
    let c = Config::from_toml_str(&format!("{MIN}\n[cache]\n")).expect("test setup failed");
    let cache = c.cache.expect("test setup failed");
    let d = CacheConfig::default();
    assert_eq!(
        (
            cache.entries,
            cache.ttl_seconds,
            cache.max_value_bytes,
            cache.path
        ),
        (d.entries, d.ttl_seconds, d.max_value_bytes, d.path)
    );
    for (field, msg) in [
        ("entries = 0", "cache.entries must be between 1 and 1048576"),
        (
            "entries = 1048577",
            "cache.entries must be between 1 and 1048576",
        ),
        ("ttl_seconds = 0", "cache.ttl_seconds must be at least 1"),
        (
            "max_value_bytes = 0",
            "cache.max_value_bytes must be at least 1",
        ),
    ] {
        let e = err(&format!("{MIN}\n[cache]\n{field}\n"));
        assert!(e.contains(msg), "{field}: {e}");
    }
}

#[test]
fn the_weights_file_is_loaded_and_checked_at_startup() {
    let dir = std::env::temp_dir().join(format!("ai-router-cfg-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("test setup failed");
    let path = dir.join("weights.toml");
    let with =
        |p: &std::path::Path| format!("[router]\nweights = {:?}\n{MIN}", p.display().to_string());

    let c = Config::from_toml_str(MIN).expect("test setup failed");
    assert_eq!(
        c.load_scorer().expect("test setup failed").weights(),
        &Default::default()
    );

    let mut w = ai_router_shared::scorer::Weights::default();
    w.local.bias = 7.0;
    std::fs::write(&path, w.to_toml_string()).expect("test setup failed");
    let with_weights = Config::from_toml_str(&with(&path)).expect("test setup failed");
    assert_eq!(
        with_weights
            .load_scorer()
            .expect("test setup failed")
            .weights()
            .local
            .bias,
        7.0
    );

    let missing = dir.join("nope.toml");
    assert!(err(&with(&missing)).contains("nope.toml"));
    let e = Config::from_toml_str(&with(&missing)).expect_err("test setup failed");
    assert!(
        matches!(&e, ConfigError::WeightsRead(p, _) if p == &missing),
        "{e}"
    );
    assert_eq!(e.kind(), Some(std::io::ErrorKind::NotFound));
    assert!(e.source().is_some(), "{e}");

    std::fs::write(&path, "[local]\nbias = 1.0\n").expect("test setup failed");
    let parse_error = Config::from_toml_str(&with(&path)).expect_err("test setup failed");
    assert!(
        matches!(&parse_error, ConfigError::WeightsParse(..))
            && parse_error.to_string().contains("weights.toml")
            && parse_error.to_string().contains("missing field"),
        "{parse_error}"
    );
    assert!(
        parse_error
            .source()
            .and_then(|s| s.downcast_ref::<ai_router_shared::scorer::ScorerError>())
            .is_some(),
        "the weights parse failure should keep its scorer cause: {parse_error}"
    );
    assert_eq!(parse_error.kind(), None);
    std::fs::remove_dir_all(&dir).expect("removing the test dir");
}

#[test]
fn minimal_config_gets_defaults() {
    let c = Config::from_toml_str(MIN).expect("test setup failed");
    assert_eq!(c.server.listen, "127.0.0.1:8787");
    assert_eq!(c.router.breaker_failures, 3);
    assert_eq!(c.router.ollama_catalog_refresh_seconds, 86_400);
    assert_eq!(c.router.ollama_startup_keep_alive, "30m");
    assert_eq!(c.server.reasoning_field, ReasoningField::Citation);
    let names: Vec<_> = c.profiles.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["standard", "medium", "extra", "max"]);
    assert!(c.completion.is_none());
}

#[test]
fn dialect_for_openai_base_url_is_openai_only_for_api_openai_com() {
    assert_eq!(
        Dialect::for_openai_base_url("https://api.openai.com/v1"),
        Dialect::Openai
    );
    assert_eq!(
        Dialect::for_openai_base_url("https://openrouter.ai/api/v1"),
        Dialect::Generic
    );
    assert_eq!(
        Dialect::for_openai_base_url("http://127.0.0.1:8000/v1"),
        Dialect::Generic
    );
    assert_eq!(Dialect::for_openai_base_url("not a url"), Dialect::Generic);
}

#[test]
fn provider_aliases_are_provider_scoped_and_restricted_to_allowed_models() {
    let text = format!(
        "{MIN}\n\
         [[provider.definition]]\nname = \"openai\"\nbackend = \"openai\"\n\
         models = [{{ id = \"gpt-6-luna\", alias = \"luna\" }}]\n\
         [[provider.definition]]\nname = \"openrouter\"\nbackend = \"openai_compat\"\n\
         models = [{{ id = \"openai/gpt-6-luna\", alias = \"luna\" }}]\n"
    );
    let config = Config::from_toml_str(&text).expect("test setup failed");
    assert_eq!(
        config
            .provider("openai")
            .expect("test setup failed")
            .resolve_model("luna")
            .as_deref(),
        Some("gpt-6-luna")
    );
    assert_eq!(
        config
            .provider("openrouter")
            .expect("test setup failed")
            .resolve_model("luna")
            .as_deref(),
        Some("openai/gpt-6-luna")
    );
    assert_eq!(
        config
            .provider("openrouter")
            .expect("test setup failed")
            .endpoint_url(),
        "https://openrouter.ai/api/v1"
    );
    assert_eq!(
        config
            .provider("openai")
            .expect("test setup failed")
            .api_key_env(),
        Some("OPENAI_API_KEY")
    );

    let conflicting_alias = format!(
        "{MIN}\n[[provider.definition]]\nname = \"x\"\nbackend = \"openai\"\n\
         models = [{{ id = \"other\" }}, {{ id = \"gpt-6-luna\", alias = \"other\" }}]\n"
    );
    assert!(err(&conflicting_alias).contains("alias `other` collides with another model id"));
    let invalid_alias = format!(
        "{MIN}\n[[provider.definition]]\nname = \"x\"\nbackend = \"openai\"\n\
         models = [{{ id = \"model\", alias = \"bad/name\" }}]\n"
    );
    assert!(err(&invalid_alias).contains("without `/`"));
}

#[test]
fn unknown_keys_are_rejected() {
    let e = err(&format!("{MIN}\n[server]\nlisen = \"x\"\n"));
    assert!(e.contains("lisen"), "{e}");
}

#[test]
fn inline_single_stage_profiles_are_normalized_and_cannot_mix_with_stages() {
    let text = format!(
        "{MIN}\n[[profiles]]\nname = \"one\"\ntier = \"local\"\nmodel = \"m\"\nprompt = \"passthrough\"\n"
    );
    let config = Config::from_toml_str(&text).expect("test setup failed");
    let stage = &profile_named(&config, "one").stages[0];
    assert_eq!(stage.name, "one");
    assert_eq!(stage.model, "m");
    assert_eq!(stage.prompt, "passthrough");
    assert_eq!(stage.timeout_seconds, 600);

    let mixed = format!(
        "{MIN}\n[[profiles]]\nname = \"one\"\ntier = \"local\"\nmodel = \"m\"\n\
         [[profiles.stages]]\nname = \"two\"\ntier = \"local\"\nmodel = \"m\"\n"
    );
    assert!(err(&mixed).contains("cannot combine inline stage settings"));

    let incomplete = format!("{MIN}\n[[profiles]]\nname = \"one\"\nmodel = \"m\"\n");
    assert!(err(&incomplete).contains("require `model` and either `provider` or legacy `tier`"));
}

#[test]
fn stage_count_is_free() {
    for n in [1, 2, 7] {
        let mut t = String::from(MIN);
        t.push_str("[[profiles]]\nname = \"p\"\nlanguages = [\"rust\"]\n");
        for i in 0..n {
            let input = if i == 0 { "request" } else { "previous" };
            t.push_str(&format!(
                "[[profiles.stages]]\nname = \"s{i}\"\ntier = \"local\"\nmodel = \"m\"\nprompt = \"{}\"\ninput = \"{input}\"\n",
                if i == 0 { "passthrough" } else { "cleanup" }
            ));
        }
        let c = Config::from_toml_str(&t).unwrap_or_else(|e| panic!("{n} stages: {e}"));
        assert_eq!(profile_named(&c, "p").stages.len(), n);
    }
}

#[test]
fn rejects_bad_listen_and_missing_providers_or_tiers() {
    assert!(err("[server]\nlisten = \"nope\"\n[[tiers]]\nname=\"local\"\nbackend=\"ollama\"\nhosts=[\"http://h\"]\nmodels=[\"m\"]").contains("server.listen"));
    assert!(err("").contains("at least one enabled provider definition or [[tiers]]"));
}

#[test]
fn non_loopback_listener_requires_configured_authentication() {
    let public_listener =
        EXAMPLE.replace("listen = \"127.0.0.1:8787\"", "listen = \"0.0.0.0:8787\"");
    assert!(
        err(&public_listener).contains("server.auth_secret_env"),
        "a non-loopback listener must require authentication"
    );

    let authenticated_listener = public_listener.replace(
        "listen = \"0.0.0.0:8787\"",
        "listen = \"0.0.0.0:8787\"\nauth_secret_env = \"AI_ROUTER_AUTH_SECRET\"",
    );
    Config::from_toml_str(&authenticated_listener)
        .expect("a non-loopback listener with configured authentication should be accepted");
}

#[test]
fn an_empty_auth_secret_environment_name_is_rejected() {
    let message = err("[server]\nauth_secret_env = \"  \"\n");
    assert!(
        message.contains("auth_secret_env must not be empty"),
        "an empty key source must be rejected: {message}"
    );
}

#[test]
fn auth_resolution_rejects_bad_key_files_and_redacts_resolved_secrets() {
    const CHILD: &str = "AI_ROUTER_CONFIG_AUTH_RESOLUTION_CHILD";
    const TEST: &str =
        "unit_config::auth_resolution_rejects_bad_key_files_and_redacts_resolved_secrets";
    if let Some(mode) = std::env::var_os(CHILD) {
        let mut config = Config::from_toml_str(MIN).expect("the minimal config should parse");
        config.server.auth_secret_env = Some("AI_ROUTER_TEST_MASTER".into());
        match mode.to_string_lossy().as_ref() {
            "invalid" => {
                let error = config
                    .resolve_auth_keys()
                    .expect_err("an invalid API-key file must fail resolution");
                assert!(
                    error.to_string().contains("apikeys.toml"),
                    "the invalid file error should name its source: {error}"
                );
            }
            "debug" => {
                let resolved = config
                    .resolve_auth_keys()
                    .expect("a valid API-key file should resolve")
                    .expect("auth keys should be configured");
                let debug = format!("{resolved:?}");
                assert!(
                    debug.contains("[REDACTED]"),
                    "resolved auth debug output should redact key material: {debug}"
                );
                assert!(
                    !debug.contains("test-only-master-secret"),
                    "resolved auth debug output must not reveal the source secret: {debug}"
                );
            }
            other => panic!("unknown isolated auth test mode: {other}"),
        }
        return;
    }

    for (mode, key_file) in [
        ("invalid", "[keys\ninvalid"),
        (
            "debug",
            "[keys]\nAI_ROUTER_TEST_MASTER = \"test-only-master-secret\"\n",
        ),
    ] {
        let home = tempfile::tempdir().expect("temporary home should be created");
        let key_dir = home.path().join(".ai-router-rs");
        std::fs::create_dir_all(&key_dir).expect("API-key directory should be created");
        std::fs::write(key_dir.join("apikeys.toml"), key_file)
            .expect("API-key file should be written");
        let output = Command::new(
            std::env::current_exe().expect("integration test executable should be known"),
        )
        .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
        .env("HOME", home.path())
        .env(CHILD, mode)
        .output()
        .expect("isolated auth-resolution test should run");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "isolated {mode} auth-resolution test failed: {stdout}\n{stderr}"
        );
        assert!(
            stdout.contains(&format!("test {TEST} ... ok")),
            "child must run the auth-resolution test: {stdout}"
        );
    }
}

#[test]
fn storage_encryption_requires_configured_authentication() {
    let config = EXAMPLE.replace("[server]\n", "[server]\nencrypt_storage = true\n");
    let error = err(&config);
    assert!(
        error.contains("server.encrypt_storage requires server.auth_secret_env"),
        "encryption without authentication should be rejected: {error}"
    );
}

#[test]
fn base_urls_carry_no_credentials() {
    let cloud = |url: &str| {
        format!(
            "[[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\nbase_url = \"{url}\"\nmodels = [\"m\"]\n"
        )
    };
    for url in [
        "https://user:secret@api.example/v1",
        "https://api.example/v1?key=secret",
        "https://api.example/v1?access_token=secret",
    ] {
        assert!(err(&cloud(url)).contains("base_url"), "{url}");
    }
    Config::from_toml_str(&format!(
        "{MIN}{}",
        cloud("https://api.example/v1?api-version=2024-06-01")
    ))
    .expect("non-credential query parameters stay allowed");
}

#[test]
fn rejects_duplicate_and_incomplete_tiers() {
    assert!(err(&format!("{MIN}{MIN}")).contains("defined twice"));
    assert!(err("[[tiers]]\nname=\"local\"\nbackend=\"ollama\"\nmodels=[\"m\"]").contains("hosts"));
    assert!(
        err("[[tiers]]\nname=\"local\"\nbackend=\"ollama\"\nhosts=[\"h:1\"]\nmodels=[\"m\"]")
            .contains("http")
    );
    assert!(
        err("[[tiers]]\nname=\"cloud\"\nbackend=\"openai_compat\"\nmodels=[\"m\"]")
            .contains("base_url")
    );
    assert!(Config::from_toml_str(MIN).is_ok());
}

#[test]
fn gemini_is_not_a_tier() {
    let e = err(
        "[[tiers]]\nname=\"gemini\"\nbackend=\"openai_compat\"\nbase_url=\"https://x\"\nmodels=[\"m\"]",
    );
    assert!(e.contains("gemini") || e.contains("variant"), "{e}");
}

fn profile(extra: &str) -> String {
    format!("{MIN}\n[[profiles]]\nname = \"p\"\nlanguages = [\"rust\"]\n{extra}")
}

fn example_with_stage(stage: &str) -> String {
    format!(
        "{EXAMPLE}\n[[profiles]]\nname = \"custom\"\nlanguages = [\"rust\"]\n[[profiles.stages]]\nname = \"s\"\n{stage}\n"
    )
}

#[test]
fn stage_effort_is_provider_configured_and_must_be_supported() {
    let bad_value = example_with_stage(
        "provider = \"anthropic\"\nmodel = \"claude-haiku-5-5\"\neffort = \"ultra\"",
    );
    assert!(err(&bad_value).contains("effort must be low, medium, high, xhigh or max"));

    let openai_effort =
        example_with_stage("provider = \"openai\"\nmodel = \"gpt-6-luna\"\neffort = \"xhigh\"");
    assert!(
        Config::from_toml_str(&openai_effort).is_ok(),
        "OpenAI stages should accept configured reasoning effort"
    );

    let ollama_effort = example_with_stage(
        "provider = \"ollama\"\nmodel = \"nemotron-3.5-lightning:latest\"\neffort = \"high\"",
    );
    assert!(err(&ollama_effort).contains("effort is not supported by the Ollama backend"));
}

#[test]
fn alternate_providers_must_be_distinct_defined_providers() {
    let same = example_with_stage(
        "provider = \"openai\"\nmodel = \"luna\"\nalternate_providers = [\"openai\"]",
    );
    assert!(err(&same).contains("alternate_providers must name distinct providers"));

    let repeated = example_with_stage(
        "provider = \"openai\"\nmodel = \"luna\"\nalternate_providers = [\"openrouter\", \"openrouter\"]",
    );
    assert!(err(&repeated).contains("alternate_providers must name distinct providers"));

    let undefined = example_with_stage(
        "provider = \"openai\"\nmodel = \"luna\"\nalternate_providers = [\"nowhere\"]",
    );
    assert!(err(&undefined).contains("provider `nowhere` is not defined"));
}

#[test]
fn profile_needs_at_least_one_enabled_provider() {
    let only_disabled =
        example_with_stage("provider = \"openrouter\"\nmodel = \"openrouter/free\"");
    assert!(err(&only_disabled).contains("has no enabled provider"));

    let disabled_primary = example_with_stage(
        "provider = \"openrouter\"\nmodel = \"luna\"\nalternate_providers = [\"openai\"]",
    );
    let mut config = Config::from_toml_str(&disabled_primary)
        .expect("a disabled primary with an enabled alternate is a valid fail-over setup");
    assert!(!config.provider_enabled("openrouter"));
    assert!(config.provider_enabled("openai"));
    config
        .provider
        .definition
        .iter_mut()
        .find(|definition| definition.name == "openai")
        .expect("the alternate provider should be defined")
        .enabled = false;
    let error = config
        .validate()
        .expect_err("a profile with both providers disabled must be rejected");
    assert!(
        error
            .to_string()
            .contains("profile `custom` has no enabled provider"),
        "the diagnostic should identify the unusable profile: {error}"
    );
}

#[test]
fn inline_profile_maps_alternate_providers_onto_its_stage() {
    let text = format!(
        "{EXAMPLE}\n[[profiles]]\nname = \"inline\"\nprovider = \"openai\"\nmodel = \"luna\"\nalternate_providers = [\"openrouter\"]\n"
    );
    let config = Config::from_toml_str(&text).expect("test setup failed");
    assert_eq!(
        profile_named(&config, "inline").stages[0].alternate_providers,
        ["openrouter"]
    );
}

#[test]
fn profile_needs_a_stage_on_a_known_tier() {
    assert!(err(&profile("")).contains("at least one"));
    let e = err(&profile(
        "[[profiles.stages]]\nname=\"a\"\ntier=\"remote\"\nmodel=\"m\"\n",
    ));
    assert!(e.contains("not a configured tier"), "{e}");
}

#[test]
fn first_stage_cannot_use_previous_and_passthrough_is_first_only() {
    let e = err(&profile(
        "[[profiles.stages]]\nname=\"a\"\ntier=\"local\"\nmodel=\"m\"\nprompt=\"cleanup\"\ninput=\"previous\"\n",
    ));
    assert!(e.contains("first stage"), "{e}");

    let two = "[[profiles.stages]]\nname=\"a\"\ntier=\"local\"\nmodel=\"m\"\n\
               [[profiles.stages]]\nname=\"b\"\ntier=\"local\"\nmodel=\"m\"\nprompt=\"passthrough\"\ninput=\"previous\"\n";
    let passthrough_error = err(&profile(two));
    assert!(
        passthrough_error.contains("passthrough"),
        "{passthrough_error}"
    );
}

#[test]
fn unknown_prompt_and_first_stage_input_are_validated() {
    let e = err(&profile(
        "[[profiles.stages]]\nname=\"a\"\ntier=\"local\"\nmodel=\"m\"\nprompt=\"nope\"\n",
    ));
    assert!(e.contains("unknown prompt"), "{e}");
    let valid_first_stage =
        profile("[[profiles.stages]]\nname=\"a\"\ntier=\"local\"\nmodel=\"m\"\n");
    assert!(Config::from_toml_str(&valid_first_stage).is_ok());
    let removed_on_error_setting = profile(
        "[[profiles.stages]]\nname=\"a\"\ntier=\"local\"\nmodel=\"m\"\non_error=\"skip\"\n",
    );
    let on_error_error = err(&removed_on_error_setting);
    assert!(
        on_error_error.contains("unknown field `on_error`"),
        "{on_error_error}"
    );
    let cannot_use_previous_without_request = profile(
        "[[profiles.stages]]\nname=\"a\"\ntier=\"local\"\nmodel=\"m\"\ninput=\"previous\"\n",
    );
    let no_previous_error = err(&cannot_use_previous_without_request);
    assert!(
        no_previous_error.contains("first stage has no previous output"),
        "{no_previous_error}"
    );
}

#[test]
fn user_prompts_can_be_added_and_used() {
    let t = format!(
        "{}\n[prompts]\nmine = \"do {{previous}}\"\n",
        profile(
            "[[profiles.stages]]\nname=\"a\"\ntier=\"local\"\nmodel=\"m\"\n\
                 [[profiles.stages]]\nname=\"b\"\ntier=\"local\"\nmodel=\"m\"\nprompt=\"mine\"\ninput=\"previous\"\n"
        )
    );
    // `[prompts]` comes after the profile tables, which TOML allows
    let c = Config::from_toml_str(&t).expect("test setup failed");
    assert_eq!(
        c.prompt_template("mine").expect("test setup failed"),
        "do {previous}"
    );
    assert!(c.prompt_template("draft").is_some());
}

#[test]
fn unknown_language_is_rejected_with_the_known_list() {
    let e = err(&format!(
        "{MIN}\n[[profiles]]\nname=\"p\"\nlanguages=[\"klingon\"]\n[[profiles.stages]]\nname=\"a\"\ntier=\"local\"\nmodel=\"m\"\n"
    ));
    assert!(e.contains("klingon") && e.contains("rust"), "{e}");
}

#[test]
fn duplicate_claims_are_rejected_but_aliases_collapse() {
    let stage = "[[profiles.stages]]\nname=\"a\"\ntier=\"local\"\nmodel=\"m\"\n";
    let t = format!(
        "{MIN}\n[[profiles]]\nname=\"a\"\nlanguages=[\"js\"]\n{stage}\n[[profiles]]\nname=\"b\"\nlanguages=[\"javascript\"]\n{stage}"
    );
    assert!(err(&t).contains("already claims"));
    let duplicate_task = format!(
        "{MIN}\n[[profiles]]\nname=\"a\"\nlanguages=[\"js\"]\ntasks=[\"codegen\"]\n{stage}\n[[profiles]]\nname=\"b\"\nlanguages=[\"javascript\"]\ntasks=[\"codegen\"]\n{stage}"
    );
    assert!(err(&duplicate_task).contains("already claims"));
    let different_tasks = format!(
        "{MIN}\n[[profiles]]\nname=\"a\"\nlanguages=[\"js\"]\ntasks=[\"codegen\"]\n{stage}\n[[profiles]]\nname=\"b\"\nlanguages=[\"js\"]\ntasks=[\"chat\"]\n{stage}"
    );
    assert!(Config::from_toml_str(&different_tasks).is_ok());
}

#[test]
fn profile_names_are_url_safe() {
    let stage = "[[profiles.stages]]\nname=\"a\"\ntier=\"local\"\nmodel=\"m\"\n";
    let t = format!("{MIN}\n[[profiles]]\nname=\"a/b\"\n{stage}");
    assert!(err(&t).contains("without spaces"));
}

#[test]
fn completion_llama_cpp_url_must_be_http() {
    let base = format!("{MIN}\n[completion]\ntier=\"local\"\nmodel=\"m\"\n");
    assert!(err(&format!("{base}llama_cpp_url=\"127.0.0.1:8081\"\n")).contains("llama_cpp_url"));
    let ok = Config::from_toml_str(&format!("{base}llama_cpp_url=\"http://127.0.0.1:8081\"\n"))
        .expect("test setup failed");
    assert_eq!(
        ok.completion
            .expect("test setup failed")
            .llama_cpp_url
            .as_deref(),
        Some("http://127.0.0.1:8081")
    );
}

#[test]
fn completion_never_falls_back_to_cloud() {
    let t =
        format!("{MIN}\n[completion]\ntier=\"local\"\nmodel=\"m\"\nfallback_tiers=[\"cloud\"]\n");
    assert!(err(&t).contains("cloud"));
    let remote_completion = format!("{MIN}\n[completion]\ntier=\"remote\"\nmodel=\"m\"\n");
    assert!(err(&remote_completion).contains("not a configured tier"));
}

#[test]
fn malformed_api_key_file_falls_back_to_environment_in_public_resolver() {
    if std::env::var_os("AI_ROUTER_RESOLVE_SECRET_CHILD").is_some() {
        let key = resolve_secret(None, Some("AI_ROUTER_TEST_KEY"));
        assert_eq!(key.as_deref(), Some("environment-key"));
        return;
    }

    let home = tempfile::tempdir().expect("temporary home should be created");
    let key_dir = home.path().join(".ai-router-rs");
    std::fs::create_dir_all(&key_dir).expect("API-key directory should be created");
    std::fs::write(key_dir.join("apikeys.toml"), "[keys\ninvalid")
        .expect("key file should be written");

    let test_binary = std::env::current_exe().expect("integration test executable should be known");
    let child = Command::new(test_binary)
        .arg("--exact")
        .arg("unit_config::malformed_api_key_file_falls_back_to_environment_in_public_resolver")
        .arg("--nocapture")
        .env("HOME", home.path())
        .env("AI_ROUTER_RESOLVE_SECRET_CHILD", "1")
        .env("AI_ROUTER_TEST_KEY", "  environment-key  ")
        .output()
        .expect("child integration test should run");
    assert!(
        child.status.success(),
        "public resolver should fall back to the trimmed environment key; stdout: {}; stderr: {}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    assert!(
        String::from_utf8_lossy(&child.stdout).contains("1 passed; 0 failed; 0 ignored"),
        "the child must execute the resolver regression test"
    );
}

#[test]
fn resolve_secret_without_a_key_source_returns_none() {
    assert_eq!(resolve_secret(None, None), None);
}

#[test]
fn home_expansion_uses_the_process_home_for_tilde_paths() {
    assert_eq!(expand_home("/abs/x"), PathBuf::from("/abs/x"));
    let expanded = expand_home("~/a/b");
    match std::env::var_os("HOME") {
        Some(home) => assert_eq!(expanded, PathBuf::from(home).join("a/b")),
        None => assert_eq!(expanded, PathBuf::from("~/a/b")),
    }
}

#[test]
fn a_blank_weights_path_means_the_built_in_weights() {
    let c = Config::from_toml_str(&format!("[router]\nweights = \"  \"\n{MIN}"))
        .expect("test setup failed");
    assert_eq!(
        c.load_scorer().expect("test setup failed").weights(),
        &Default::default()
    );
}

#[test]
fn openrouter_needs_an_http_endpoint_and_models() {
    let openrouter = |extra: &str| {
        format!(
            "{MIN}\n[[provider.definition]]\nname = \"openrouter\"\nbackend = \"openai_compat\"\nmodels = [{{ id = \"openrouter/free\" }}]\n{extra}"
        )
    };
    let ok = Config::from_toml_str(&openrouter("")).expect("test setup failed");
    let definition = ok.provider("openrouter").expect("test setup failed");
    assert_eq!(
        definition.model_ids().collect::<Vec<_>>(),
        ["openrouter/free"]
    );
    assert_eq!(definition.endpoint_url(), "https://openrouter.ai/api/v1");

    let e = err(&openrouter("base_url = \"openrouter.ai\"\n"));
    assert!(
        e.contains("provider `openrouter`: openai_compat needs base_url"),
        "{e}"
    );
    let empty_models_error = err(&openrouter("").replace(r#"[{ id = "openrouter/free" }]"#, "[]"));
    assert!(
        empty_models_error.contains("provider `openrouter`: models must not be empty"),
        "{empty_models_error}"
    );
}

#[test]
fn openrouter_preferences_parse_and_validate_cost_constraints() {
    let text = [
        MIN,
        "[[provider.definition]]",
        "name = \"openrouter\"",
        "backend = \"openai_compat\"",
        "models = [{ id = \"m\" }]",
        "openrouter = { sort = \"throughput\", max_price = { prompt = 0.25, completion = 1.5, request = 0.01, image = 0.05 }, ignore = [\"slow-provider\"], quantizations = [\"fp16\", \"bf16\"], preferred_min_throughput = { p90 = 50.0 } }",
    ]
    .join("\n");
    let config = Config::from_toml_str(&text).expect("valid OpenRouter preferences should parse");
    let preferences = config
        .provider("openrouter")
        .and_then(|provider| provider.openrouter.as_ref())
        .expect("OpenRouter preferences should be retained");
    assert_eq!(
        preferences.sort.map(OpenRouterSort::as_str),
        Some("throughput")
    );
    assert_eq!(
        preferences.max_price.as_ref().and_then(|p| p.prompt),
        Some(0.25)
    );
    assert_eq!(
        preferences.max_price.as_ref().and_then(|p| p.completion),
        Some(1.5)
    );
    assert_eq!(
        preferences.max_price.as_ref().and_then(|p| p.request),
        Some(0.01)
    );
    assert_eq!(
        preferences.max_price.as_ref().and_then(|p| p.image),
        Some(0.05)
    );
    assert_eq!(preferences.ignore, ["slow-provider"]);
    assert_eq!(preferences.quantizations, ["fp16", "bf16"]);
    assert_eq!(
        preferences
            .preferred_min_throughput
            .as_ref()
            .and_then(|throughput| throughput.p90),
        Some(50.0)
    );
}

#[test]
fn invalid_openrouter_preferences_are_rejected() {
    let config_for = |provider_name: &str, backend: &str, preferences: &str| {
        format!(
            "{MIN}\n[[provider.definition]]\nname = \"{provider_name}\"\nbackend = \"{backend}\"\nmodels = [{{ id = \"m\" }}]\nopenrouter = {preferences}\n"
        )
    };
    let cases = [
        (
            config_for("openai", "openai", "{}"),
            "openrouter preferences require name",
        ),
        (
            config_for("openrouter", "openai", "{}"),
            "openrouter preferences require name",
        ),
        (
            config_for("openrouter", "openai_compat", "{ max_price = {} }"),
            "max_price needs a non-negative",
        ),
        (
            config_for(
                "openrouter",
                "openai_compat",
                "{ max_price = { prompt = -1.0 } }",
            ),
            "max_price needs a non-negative",
        ),
        (
            config_for(
                "openrouter",
                "openai_compat",
                "{ max_price = { completion = -1.0 } }",
            ),
            "max_price needs a non-negative",
        ),
        (
            config_for("openrouter", "openai_compat", "{ ignore = [\" \"] }"),
            "ignore entries must not be empty",
        ),
        (
            config_for("openrouter", "openai_compat", "{ quantizations = [\"\"] }"),
            "quantizations must not contain empty entries",
        ),
        (
            config_for(
                "openrouter",
                "openai_compat",
                "{ preferred_min_throughput = {} }",
            ),
            "preferred_min_throughput.p90 must be positive",
        ),
        (
            config_for(
                "openrouter",
                "openai_compat",
                "{ preferred_min_throughput = { p90 = 0.0 } }",
            ),
            "preferred_min_throughput.p90 must be positive",
        ),
    ];
    for (text, expected) in cases {
        let error = err(&text);
        assert!(
            error.contains(expected),
            "expected {expected:?}, got {error}"
        );
    }
}

#[test]
fn an_unreadable_config_file_is_reported_with_its_path() {
    let missing = std::env::temp_dir().join(format!("ai-router-no-{}.toml", std::process::id()));
    let e = Config::load(&missing).expect_err("test setup failed");
    assert!(matches!(e, ConfigError::Read(..)), "{e}");
    assert!(e.to_string().contains("ai-router-no-"), "{e}");
    assert_eq!(e.kind(), Some(std::io::ErrorKind::NotFound));
    assert!(e.source().is_some(), "{e}");
}

#[test]
fn a_profile_stage_can_select_a_provider_without_a_tier() {
    let config = Config::from_toml_str(&profile(
        "[[profiles.stages]]\nname=\"a\"\nprovider=\"openai\"\nmodel=\"gpt-6-luna\"\n",
    ))
    .expect("test setup failed");
    let stage = &profile_named(&config, "p").stages[0];
    assert_eq!(stage.provider.as_deref(), Some("openai"));
    assert_eq!(stage.tier, None);
}

#[test]
fn ollama_provider_allowlists_and_denials_match_implicit_latest_tags() {
    let config = Config::from_toml_str(&format!(
        r#"{MIN}
[global]
deny_models = ["blocked-model"]

[[provider.definition]]
name = "private-ollama"
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = [{{ id = "stage-model" }}]
"#
    ))
    .expect("test setup failed");

    assert!(config.model_allowed("private-ollama", "stage-model:latest"));
    assert!(
        !config.model_allowed("private-ollama", "blocked-model:latest"),
        "global denials should match Ollama's implicit latest tag"
    );
    assert!(
        !config.model_allowed("private-ollama", "other-model:latest"),
        "the provider allowlist should reject unlisted Ollama models"
    );
}

#[test]
fn profile_stages_accept_every_declared_provider_and_reject_undefined_names() {
    let definitions = r#"
[[provider.definition]]
name = "ollama"
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = [{ id = "local-model" }]

[[provider.definition]]
name = "gemini"
backend = "gemini"
models = [{ id = "gemini-model" }]

[[provider.definition]]
name = "private-gateway"
backend = "openai_compat"
base_url = "https://gateway.example/v1"
models = [{ id = "gateway-model" }]
api_key_env = "GATEWAY_KEY"
"#;
    let stages = r#"
[[profiles.stages]]
name = "local"
provider = "ollama"
model = "local-model"

[[profiles.stages]]
name = "native-cloud"
provider = "gemini"
model = "gemini-model"
prompt = "refine"
input = "request+previous"

[[profiles.stages]]
name = "custom-cloud"
provider = "private-gateway"
model = "gateway-model"
prompt = "refine"
input = "request+previous"
"#;
    let config = Config::from_toml_str(&format!(
        "{MIN}{definitions}\n[[profiles]]\nname = \"providers\"\nlanguages = [\"rust\"]\n{stages}"
    ))
    .expect("every provider definition should be selectable from a profile stage");
    assert_eq!(
        profile_named(&config, "providers")
            .stages
            .iter()
            .map(|stage| stage.provider.as_deref())
            .collect::<Vec<_>>(),
        [Some("ollama"), Some("gemini"), Some("private-gateway")]
    );

    let undefined = profile("[[profiles.stages]]\nname=\"a\"\nprovider=\"missing\"\nmodel=\"m\"\n");
    assert!(err(&undefined).contains("provider `missing` is not defined"));
}

#[test]
fn openai_quota_fallback_requires_an_http_endpoint_and_models() {
    let fallback = |extra: &str| {
        format!(
            r#"{MIN}
[cloud.openai_fallback]
base_url = "https://openai.example/v1"
models = ["gpt-6-luna"]
{extra}"#
        )
    };
    let config = Config::from_toml_str(&fallback(r#"api_key_env = "OPENAI_API_KEY""#))
        .expect("test setup failed");
    let f = config
        .cloud
        .expect("test setup failed")
        .openai_fallback
        .expect("test setup failed");
    assert_eq!(f.models, ["gpt-6-luna"]);
    assert_eq!(f.api_key_env.as_deref(), Some("OPENAI_API_KEY"));

    let bad_url = err(&fallback("").replace("https://openai.example/v1", "openai.example"));
    assert!(
        bad_url.contains("cloud.openai_fallback.base_url"),
        "{bad_url}"
    );
    let no_models = err(&fallback("").replace(r#"["gpt-6-luna"]"#, "[]"));
    assert!(
        no_models.contains("cloud.openai_fallback.models"),
        "{no_models}"
    );
}

#[test]
fn quota_fallback_is_an_https_cloud_endpoint_with_models() {
    let q = |extra: &str| {
        format!(
            "{MIN}\n[cloud.quota_fallback]\nbackend = \"openai_compat\"\nbase_url = \"https://g.example\"\nmodels = [\"m\"]\n{extra}"
        )
    };
    let e = err(&q("").replace("openai_compat", "ollama"));
    assert!(e.contains("must be a cloud backend"), "{e}");
    let scheme_error = err(&q("").replace("https://g.example", "g.example"));
    assert!(
        scheme_error.contains("must start with http"),
        "{scheme_error}"
    );
    let empty = format!(
        "{MIN}\n[cloud.quota_fallback]\nbackend = \"openai_compat\"\nbase_url = \"https://g.example\"\nmodels = []\n"
    );
    let empty_models_error = err(&empty);
    assert!(
        empty_models_error.contains("cloud.quota_fallback.models"),
        "{empty_models_error}"
    );

    let c = Config::from_toml_str(&q("")).expect("test setup failed");
    let qf = c
        .cloud
        .expect("test setup failed")
        .quota_fallback
        .expect("test setup failed");
    assert_eq!(qf.dialect, Dialect::Gemini);

    let native =
        q("thinking_level = \"low\"\nmax_tokens = 900\nprompt_cache = \"1h\"\neffort = \"low\"")
            .replace("openai_compat", "gemini");
    let native_fallback = Config::from_toml_str(&native)
        .expect("test setup failed")
        .cloud
        .expect("test setup failed")
        .quota_fallback
        .expect("test setup failed");
    assert_eq!(native_fallback.backend, BackendKind::Gemini);
    assert_eq!(native_fallback.thinking_level.as_deref(), Some("low"));
    assert_eq!(
        (native_fallback.max_tokens, native_fallback.prompt_cache),
        (Some(900), PromptCache::OneHour)
    );
}

#[test]
fn native_tiers_need_a_base_url_and_take_their_settings() {
    let tier = |extra: &str| {
        format!(
            "{MIN}\n[[tiers]]\nname = \"cloud\"\nbackend = \"anthropic\"\nmodels = [\"claude\"]\n{extra}"
        )
    };
    let e = err(&tier(""));
    assert!(
        e.contains("tier `cloud`: anthropic backend needs base_url"),
        "{e}"
    );
    let gemini_error = err(&tier("").replace("anthropic", "gemini"));
    assert!(
        gemini_error.contains("tier `cloud`: gemini backend needs base_url"),
        "{gemini_error}"
    );
    let compat_error = err(&tier("").replace("anthropic", "openai_compat"));
    assert!(
        compat_error.contains("openai_compat backend needs base_url"),
        "{compat_error}"
    );

    let c = Config::from_toml_str(&tier(
        "base_url = \"https://a.example/v1\"\neffort = \"high\"\nprompt_cache = \"off\"",
    ))
    .expect("test setup failed");
    let t = c.tier(Tier::Cloud).expect("test setup failed");
    assert_eq!(t.effort.as_deref(), Some("high"));
    assert_eq!(t.prompt_cache, PromptCache::Off);
    let cache_error = err(&tier(
        "base_url = \"https://a.example\"\nprompt_cache = \"2h\"",
    ));
    assert!(
        cache_error.contains("unknown variant `2h`"),
        "{cache_error}"
    );
    assert_eq!(BackendKind::Ollama.as_str(), "ollama");

    let example = Config::from_toml_str(EXAMPLE).expect("test setup failed");
    assert!(example.tiers.is_empty());
    assert!(example.cloud.is_none());
    assert_eq!(
        example
            .provider("openai")
            .expect("test setup failed")
            .backend,
        BackendKind::Openai
    );
    assert_eq!(
        example
            .provider("anthropic")
            .expect("test setup failed")
            .backend,
        BackendKind::Anthropic
    );
}

#[test]
fn provider_prompt_cache_defaults_to_five_minutes_and_can_be_overridden() {
    let provider = |extra: &str| {
        format!(
            "{MIN}\n[[provider.definition]]\nname = \"anthropic\"\nbackend = \"anthropic\"\nmodels = [{{ id = \"claude-haiku-5-5\" }}]\n{extra}"
        )
    };
    let default = Config::from_toml_str(&provider("")).expect("provider config should parse");
    assert_eq!(
        default
            .provider("anthropic")
            .expect("provider should exist")
            .prompt_cache,
        PromptCache::FiveMinutes
    );

    for (value, expected) in [("1h", PromptCache::OneHour), ("off", PromptCache::Off)] {
        let config = Config::from_toml_str(&provider(&format!("prompt_cache = \"{value}\"\n")))
            .expect("prompt-cache policy should parse");
        assert_eq!(
            config
                .provider("anthropic")
                .expect("provider should exist")
                .prompt_cache,
            expected
        );
    }
}

#[test]
fn openai_service_tier_is_optional_and_limited_to_openai_providers() {
    let config = |name: &str, backend: &str, extra: &str| {
        format!(
            "{MIN}\n[[provider.definition]]\nname = \"{name}\"\nbackend = \"{backend}\"\nmodels = [{{ id = \"gpt-6-luna\" }}]\n{extra}"
        )
    };
    let default = Config::from_toml_str(&config("openai", "openai", ""))
        .expect("OpenAI provider without a service tier should parse");
    assert_eq!(
        default
            .provider("openai")
            .and_then(|provider| provider.service_tier),
        None
    );

    let flex = Config::from_toml_str(&config("openai", "openai", "service_tier = \"flex\"\n"))
        .expect("Flex should be accepted for OpenAI");
    assert_eq!(
        flex.provider("openai")
            .and_then(|provider| provider.service_tier)
            .map(OpenaiServiceTier::as_str),
        Some("flex")
    );

    let incompatible = err(&config(
        "anthropic",
        "anthropic",
        "service_tier = \"flex\"\n",
    ));
    assert!(
        incompatible.contains("service_tier is only supported with backend = \"openai\""),
        "{incompatible}"
    );
}

#[test]
fn prompts_are_checked() {
    let e = err(&format!("{MIN}\n[prompts]\npassthrough = \"x\"\n"));
    assert!(e.contains("reserved"), "{e}");
    let empty_prompt_error = err(&format!("{MIN}\n[prompts]\nmine = \"   \"\n"));
    assert!(
        empty_prompt_error.contains("prompts.mine is empty"),
        "{empty_prompt_error}"
    );
}

#[test]
fn completion_needs_a_model_and_configured_fallbacks() {
    let e = err(&format!(
        "{MIN}\n[completion]\ntier=\"local\"\nmodel=\" \"\n"
    ));
    assert!(e.contains("completion.model"), "{e}");
    let unknown_fallback_error = err(&format!(
        "{MIN}\n[completion]\ntier=\"local\"\nmodel=\"m\"\nfallback_tiers=[\"remote\"]\n"
    ));
    assert!(
        unknown_fallback_error.contains("`remote` is not a configured tier"),
        "{unknown_fallback_error}"
    );
}

#[test]
fn provider_switches_and_host_specific_model_whitelists_work() {
    let config = Config::from_toml_str(&format!(
        "{MIN}\n[[provider.definition]]\nname=\"openai\"\nbackend=\"openai\"\nenabled=true\nmodels=[{{ id = \"gpt-6-luna\" }}]\n[[provider.definition]]\nname=\"cortecs\"\nbackend=\"openai_compat\"\nbase_url=\"https://api.cortecs.ai/v1\"\nenabled=false\nmodels=[{{ id = \"cortecs-model\" }}]\n[[provider.definition]]\nname=\"zenmux\"\nbackend=\"openai_compat\"\nbase_url=\"https://zenmux.ai/api/v1\"\nenabled=true\nmodels=[{{ id = \"zen-model\" }}]\n[[provider.definition]]\nname=\"tensorx\"\nbackend=\"openai_compat\"\nbase_url=\"https://api.tensorx.ai/v1\"\nenabled=true\nmodels=[{{ id = \"tensor-model\" }}]\n"
    ))
    .expect("test setup failed");
    assert!(config.provider_enabled("openai"));
    let disabled_openai = format!(
        "{MIN}\n[[provider.definition]]\nname=\"openai\"\nbackend=\"openai\"\nenabled=false\nmodels=[{{ id = \"gpt-6-luna\" }}]\n"
    );
    assert!(
        err(&disabled_openai).contains("has no enabled provider"),
        "profiles whose only provider is disabled must be refused"
    );
    assert!(!config.compat_host_enabled("https://api.cortecs.ai/v1"));
    assert!(config.compat_host_enabled("https://zenmux.ai/api/v1"));
    assert!(config.compat_host_enabled("https://api.tensorx.ai/v1"));
    assert!(config.compat_model_allowed("https://zenmux.ai/api/v1", "zen-model"));
    assert!(!config.compat_model_allowed("https://zenmux.ai/api/v1", "zen-model-v2"));
    assert!(!config.compat_model_allowed("https://zenmux.ai/api/v1", "other-model"));
    assert!(config.compat_model_allowed("https://api.tensorx.ai/v1", "tensor-model"));
    assert!(!config.compat_model_allowed("https://api.tensorx.ai/v1", "shared-model"));
}

#[test]
fn timeout_estimator_models_map_to_their_model_ids() {
    assert_eq!(TimeoutEstimatorModel::Gpt6Luna.model_id(), "gpt-6-luna");
    assert_eq!(
        TimeoutEstimatorModel::Haiku55.model_id(),
        "claude-haiku-5-5"
    );
    assert_eq!(
        TimeoutEstimatorModel::Nemotron35Lightning.model_id(),
        "nemotron-3.5-lightning:latest"
    );
    assert_eq!(
        TimeoutEstimatorModel::OpenRouterLuna.model_id(),
        "openai/gpt-6-luna"
    );
    assert_eq!(
        TimeoutEstimatorModel::OpenRouterHaiku.model_id(),
        "anthropic/claude-haiku-5.5"
    );
    assert_eq!(
        TimeoutEstimatorModel::GeminiHydrogen.model_id(),
        "gemini-4-hydrogen"
    );
}

#[test]
fn timeout_estimator_accepts_any_defined_provider_model_or_alias() {
    let text = EXAMPLE
        .replace(
            "model = \"gemini-4-hydrogen\"",
            "model = \"openrouter.free\"",
        )
        .replace(
            "alternate_models = [\"gpt-6-luna\", \"claude-haiku-5-5\"]",
            "alternate_models = [\"openrouter.glm\"]",
        )
        .replace(
            "name = \"openrouter\"\nenabled = false",
            "name = \"openrouter\"\nenabled = true",
        );
    let config = Config::from_toml_str(&text).expect("defined OpenRouter aliases should validate");
    assert_eq!(
        config.router.timeout_estimator.model,
        TimeoutEstimatorModel::Provider("openrouter.free".into())
    );
    assert_eq!(
        config.router.timeout_estimator.alternate_models,
        [TimeoutEstimatorModel::Provider("openrouter.glm".into())]
    );
    assert!(
        err(&format!("{MIN}\n[router.timeout_estimator]\nmodel = 5\n")).contains("invalid TOML"),
        "a non-string estimator model is a parse error"
    );
}

#[test]
fn builtin_provider_urls_and_key_env_names_follow_the_backend() {
    let config = Config::from_toml_str(EXAMPLE).expect("test setup failed");
    let base = |name: &str| {
        config
            .provider(name)
            .expect("test setup failed")
            .endpoint_url()
            .to_owned()
    };
    let key = |name: &str| {
        config
            .provider(name)
            .expect("test setup failed")
            .api_key_env()
            .map(str::to_owned)
    };
    assert_eq!(
        base("gemini"),
        "https://generativelanguage.googleapis.com/v1beta"
    );
    assert_eq!(key("gemini").as_deref(), Some("GEMINI_API_KEY"));
    let gemini_without_explicit_key_env = Config::from_toml_str(&format!(
        "{EXAMPLE}\n[[provider.definition]]\nname = \"gemini-default-key\"\nenabled = false\nbackend = \"gemini\"\nmodels = [{{ id = \"gemini-test\" }}]\n"
    ))
    .expect("a Gemini provider without api_key_env should be valid");
    assert_eq!(
        gemini_without_explicit_key_env
            .provider("gemini-default-key")
            .expect("test setup failed")
            .api_key_env(),
        Some("GEMINI_API_KEY"),
        "Gemini should default to GEMINI_API_KEY when the setting is omitted"
    );
    let with_mistral = Config::from_toml_str(&format!(
        "{EXAMPLE}\n[[provider.definition]]\nname = \"mistral\"\nenabled = false\nbackend = \"mistral\"\napi_key_env = \"MISTRAL_API_KEY\"\nmodels = [{{ id = \"mistral-test\" }}]\n"
    ))
    .expect("test setup failed");
    assert_eq!(
        with_mistral
            .provider("mistral")
            .expect("test setup failed")
            .endpoint_url(),
        "https://api.mistral.ai/v1"
    );
    assert_eq!(base("anthropic"), "https://api.anthropic.com/v1");
    assert_eq!(key("anthropic").as_deref(), Some("ANTHROPIC_API_KEY"));
    assert_eq!(base("openai"), "https://api.openai.com/v1");
    assert_eq!(key("openai").as_deref(), Some("OPENAI_API_KEY"));
    assert_eq!(base("openrouter"), "https://openrouter.ai/api/v1");
    assert_eq!(key("openrouter").as_deref(), Some("OPENROUTER_API_KEY"));
    assert_eq!(base("ollama"), "");
    assert_eq!(key("ollama"), None);
}

#[test]
fn profile_stage_inline_settings_cannot_mix_with_explicit_stages() {
    let mixed = profile(
        "model=\"gpt-6-luna\"\nprovider=\"openai\"\n[[profiles.stages]]\nname=\"a\"\nprovider=\"openai\"\nmodel=\"gpt-6-luna\"\n",
    );
    assert!(err(&mixed).contains("cannot combine inline stage settings"));

    let no_model = profile("provider=\"openai\"\n");
    assert!(err(&no_model).contains("inline stage settings require `model`"));
}

#[test]
fn an_ollama_backend_under_another_name_is_not_routable() {
    let with_ollama_stage = format!(
        "{EXAMPLE}\n[[profiles]]\nname = \"local-stage\"\nprovider = \"ollama\"\nmodel = \"lfm3:latest\"\nprompt = \"draft\"\n"
    );
    let enabled_ollama = with_ollama_stage.replace(
        "name = \"ollama\"\nenabled = false",
        "name = \"ollama\"\nenabled = true",
    );
    let renamed_definition = enabled_ollama.replace("name = \"ollama\"", "name = \"local-ollama\"");
    let error = err(&renamed_definition);
    assert!(
        error.contains("provider `ollama` is not defined under [[provider.definition]]"),
        "{error}"
    );
    let renamed =
        renamed_definition.replace("provider = \"ollama\"", "provider = \"local-ollama\"");
    let config = Config::from_toml_str(&renamed)
        .expect("a renamed Ollama definition is valid when every stage uses its new name");
    assert!(config.provider("ollama").is_none());
    assert!(config.provider("local-ollama").is_some());
}

#[test]
fn ollama_startup_keep_alive_must_not_be_blank() {
    let blank = EXAMPLE.replace(
        "ollama_startup_keep_alive = \"30m\"",
        "ollama_startup_keep_alive = \"  \"",
    );
    assert!(err(&blank).contains("router.ollama_startup_keep_alive must not be empty"));
}

#[test]
fn explicit_anthropic_profile_models_must_be_whitelisted() {
    let unlisted = example_with_stage("provider = \"anthropic\"\nmodel = \"claude-unlisted-5-5\"");
    let error = err(&unlisted);
    assert!(error.contains("claude-unlisted-5-5"), "{error}");
    assert!(
        error.contains("not allowed by provider whitelist"),
        "{error}"
    );
}

#[test]
fn provider_model_denylist_applies_across_providers() {
    let config = Config::from_toml_str(&format!(
        "{MIN}\n[global]\ndeny_models = [\"blocked-model\"]\n"
    ))
    .expect("test setup failed");
    assert!(!config.model_allowed("openai", "blocked-model"));
    assert!(!config.model_allowed("anthropic", "blocked-model"));
    assert!(!config.model_allowed("openrouter", "blocked-model"));
    assert!(config.model_allowed("openai", "allowed-model"));
}

#[test]
fn provider_definitions_reject_duplicates_and_compatible_endpoints_without_urls() {
    let duplicate = format!(
        "{MIN}\n[[provider.definition]]\nname=\"x\"\nbackend=\"openai\"\nmodels=[{{ id = \"m\" }}]\n[[provider.definition]]\nname=\"x\"\nbackend=\"openai\"\nmodels=[{{ id = \"m\" }}]\n"
    );
    assert!(err(&duplicate).contains("provider `x` is defined twice"));
    let missing_url = format!(
        "{MIN}\n[[provider.definition]]\nname=\"custom\"\nbackend=\"openai_compat\"\nmodels=[{{ id = \"m\" }}]\n"
    );
    assert!(err(&missing_url).contains("provider `custom`: openai_compat needs base_url"));
}

#[test]
fn provider_priorities_default_positive_and_reject_zero() {
    let config = Config::from_toml_str(MIN).expect("test setup failed");
    for provider in ["ollama", "openai", "anthropic", "gemini", "mistral"] {
        assert_eq!(config.provider_priority(provider), 100);
    }
    assert!(crate::support::provider_models(&config, "openai").is_empty());
    assert_eq!(config.provider_priority("openrouter"), 100);

    for (name, backend) in [
        ("ollama", "ollama"),
        ("openai", "openai"),
        ("anthropic", "anthropic"),
        ("gemini", "gemini"),
        ("mistral", "mistral"),
    ] {
        let error = err(&format!(
            "{MIN}\n[[provider.definition]]\nname=\"{name}\"\nbackend=\"{backend}\"\npriority=0\n"
        ));
        assert!(
            error.contains(&format!("provider `{name}`: priority must be positive")),
            "{error}"
        );
    }
    let nebius = Config::from_toml_str(&format!(
        "{MIN}\n[[provider.definition]]\nname=\"nebius\"\nbackend=\"openai_compat\"\nbase_url=\"https://api.studio.nebius.com/v1\"\nenabled=false\nmodels=[{{ id = \"nebius-test\" }}]\n"
    )).expect("test setup failed");
    assert!(!nebius.provider_enabled("nebius"));
}

#[test]
fn profile_names_are_unique() {
    let stage = "[[profiles.stages]]\nname=\"a\"\ntier=\"local\"\nmodel=\"m\"\n";
    let t = format!(
        "{MIN}\n[[profiles]]\nname=\"p\"\nlanguages=[\"rust\"]\n{stage}\n[[profiles]]\nname=\"p\"\nlanguages=[\"go\"]\n{stage}"
    );
    assert!(err(&t).contains("defined twice"));
}

#[test]
fn stage_names_models_and_timeouts_are_checked() {
    let stage = |name: &str, model: &str, extra: &str| {
        format!(
            "[[profiles.stages]]\nname=\"{name}\"\ntier=\"local\"\nmodel=\"{model}\"\n{extra}\n"
        )
    };
    let e = err(&profile(&format!(
        "{}{}",
        stage("a", "m", ""),
        stage("a", "m", "input = \"previous\"\n")
    )));
    assert!(e.contains("stage name must be unique"), "{e}");
    assert!(err(&profile(&stage("  ", "m", ""))).contains("stage name must be unique"));
    assert!(err(&profile(&stage("a", " ", ""))).contains("model must not be empty"));
    let timeout_error = err(&profile(&stage("a", "m", "timeout_seconds = 0\n")));
    assert!(
        timeout_error.contains("timeout_seconds must be positive"),
        "{timeout_error}"
    );
}

#[test]
fn num_ctx_must_be_positive() {
    let t = "[[tiers]]\nname=\"local\"\nbackend=\"ollama\"\nhosts=[\"http://h\"]\nmodels=[\"m\"]\nnum_ctx=0\n";
    assert!(err(t).contains("num_ctx must be positive"));
}

#[test]
fn provider_validation_rejects_invalid_definitions_and_aliases() {
    for (definition, expected) in [
        ("name=\" \"\nbackend=\"openai\"", "needs a name"),
        (
            "name=\"x\"\nbackend=\"openai\"\nfirst_event_timeout_seconds=0",
            "first_event_timeout_seconds must be positive",
        ),
        (
            "name=\"ollama\"\nbackend=\"ollama\"\nhosts=[\"ftp://ollama\"]",
            "host `ftp://ollama` must start with http:// or https://",
        ),
        (
            "name=\"x\"\nbackend=\"openai\"\nmodels=[{id=\"m\",alias=\"bad/name\"}]",
            "aliases must be non-empty names without `/`",
        ),
        (
            "name=\"x\"\nbackend=\"openai\"\nmodels=[{id=\" \",alias=\"a\"}]",
            "model id must not be blank",
        ),
        (
            "name=\"x\"\nbackend=\"openai\"\nmodels=[{id=\"m\",alias=\"a\"},{id=\"other\",alias=\"a\"}]",
            "alias `a` is defined twice",
        ),
    ] {
        let text = format!("{MIN}\n[[provider.definition]]\n{definition}\n");
        let message = err(&text);
        assert!(
            message.contains(expected),
            "expected {expected:?}, got {message:?}"
        );
    }
}

#[test]
fn provider_and_global_validation_cover_rejections() {
    let mut config = Config::from_toml_str(EXAMPLE).expect("example parses");
    config.global.deny_models = ["gemini-4-carbon".into()].into();
    let message = config
        .validate()
        .expect_err("a denied model used by a level profile must fail validation")
        .to_string();
    assert!(
        message.contains("high-carbon-code") && message.contains("gemini-4-carbon"),
        "{message}"
    );

    let mut ollama_without_hosts = Config::from_toml_str(EXAMPLE).expect("example parses");
    let ollama = ollama_without_hosts
        .provider
        .definition
        .iter_mut()
        .find(|provider| provider.name == "ollama")
        .expect("example defines Ollama");
    ollama.enabled = true;
    ollama.hosts.clear();
    assert!(ollama_without_hosts.validate().is_err());
}

#[test]
fn provider_and_tier_requirements_are_validated_without_a_provider() {
    assert!(err("").contains("at least one enabled provider definition"));
    let text = format!(
        "{MIN}\n[[tiers]]\nname=\"cloud\"\nbackend=\"openai\"\nbase_url=\"https://api.openai.com/v1\"\n"
    );
    assert!(err(&text).contains("tier `cloud`: models must not be empty"));
}

/// The example config with its estimator fallback removed, so only the primary is validated.
fn example_primary_only() -> Config {
    let mut config = Config::from_toml_str(EXAMPLE).expect("example parses");
    config.router.timeout_estimator.alternate_models.clear();
    config
}

#[test]
fn timeout_estimator_provider_requirements_are_checked() {
    let mut config = Config::from_toml_str(MIN).expect("minimal config parses");
    config.router.timeout_estimator.enabled = true;
    config.router.timeout_estimator.model = TimeoutEstimatorModel::Haiku55;
    assert!(config.validate().is_err());

    let mut no_legacy_local = example_primary_only();
    no_legacy_local.router.timeout_estimator.model = TimeoutEstimatorModel::Nemotron35Lightning;
    assert!(no_legacy_local.validate().is_err());

    let mut openrouter = example_primary_only();
    openrouter.router.timeout_estimator.model = TimeoutEstimatorModel::OpenRouterHaiku;
    let openrouter_definition = openrouter
        .provider
        .definition
        .iter_mut()
        .find(|provider| provider.name == "openrouter")
        .expect("example defines OpenRouter");
    openrouter_definition.enabled = true;
    openrouter_definition.models.clear();
    openrouter.global.deny_models = ["anthropic/claude-haiku-5.5".into()].into();
    assert!(openrouter.validate().is_err());

    let mut luna = example_primary_only();
    luna.router.timeout_estimator.model = TimeoutEstimatorModel::OpenRouterLuna;
    let luna_definition = luna
        .provider
        .definition
        .iter_mut()
        .find(|definition| definition.name == "openrouter")
        .expect("example defines OpenRouter");
    luna_definition.enabled = true;
    luna_definition.models.clear();
    assert!(luna.validate().is_err());

    let mut denied_haiku = example_primary_only();
    denied_haiku
        .provider
        .definition
        .iter_mut()
        .find(|definition| definition.name == "openrouter")
        .expect("example defines OpenRouter")
        .enabled = true;
    denied_haiku.router.timeout_estimator.model = TimeoutEstimatorModel::OpenRouterHaiku;
    denied_haiku
        .global
        .deny_models
        .push("anthropic/claude-haiku-5.5".into());
    assert!(denied_haiku.validate().is_err());

    let mut denied_luna = example_primary_only();
    denied_luna
        .provider
        .definition
        .iter_mut()
        .find(|definition| definition.name == "openrouter")
        .expect("example defines OpenRouter")
        .enabled = true;
    denied_luna.router.timeout_estimator.model = TimeoutEstimatorModel::OpenRouterLuna;
    denied_luna
        .global
        .deny_models
        .push("openai/gpt-6-luna".into());
    assert!(denied_luna.validate().is_err());

    let mut disabled_provider = example_primary_only();
    disabled_provider
        .provider
        .definition
        .iter_mut()
        .find(|definition| definition.name == "openrouter")
        .expect("example defines OpenRouter")
        .enabled = false;
    disabled_provider.router.timeout_estimator.model = TimeoutEstimatorModel::OpenRouterLuna;
    assert!(
        disabled_provider.validate().is_err(),
        "a disabled OpenRouter provider must not serve the estimator"
    );
}

#[test]
fn an_estimator_on_an_undefined_provider_is_rejected() {
    let openrouter = err(&format!(
        "{MIN}\n[router.timeout_estimator]\nenabled = true\nmodel = \"openrouter.haiku\"\n"
    ));
    assert!(
        openrouter.contains("requires an enabled openrouter provider"),
        "an undefined OpenRouter provider cannot serve the estimator: {openrouter}"
    );

    let gemini = err(&format!(
        "{MIN}\n[router.timeout_estimator]\nenabled = true\nmodel = \"gemini-4-hydrogen\"\n"
    ));
    assert!(
        gemini.contains("requires an enabled gemini provider"),
        "an undefined Gemini provider cannot serve the estimator: {gemini}"
    );
}

#[test]
fn custom_estimator_selectors_require_defined_enabled_allowed_models() {
    let mut undefined = Config::from_toml_str(MIN).expect("minimal config parses");
    undefined.router.timeout_estimator.enabled = true;
    undefined.router.timeout_estimator.model =
        TimeoutEstimatorModel::Provider("missing.free".into());
    assert!(
        undefined.validate().is_err(),
        "custom selectors need a provider definition"
    );

    let mut disabled = example_primary_only();
    disabled.router.timeout_estimator.model =
        TimeoutEstimatorModel::Provider("openrouter.free".into());
    assert!(
        disabled.validate().is_err(),
        "custom selectors cannot use a disabled provider"
    );

    let mut missing_model = example_primary_only();
    missing_model.router.timeout_estimator.model =
        TimeoutEstimatorModel::Provider("openrouter.unknown".into());
    missing_model
        .provider
        .definition
        .iter_mut()
        .find(|definition| definition.name == "openrouter")
        .expect("example defines OpenRouter")
        .enabled = true;
    assert!(
        missing_model.validate().is_err(),
        "custom selectors must resolve to a configured model or alias"
    );

    let mut denied = example_primary_only();
    denied.router.timeout_estimator.model =
        TimeoutEstimatorModel::Provider("openrouter.free".into());
    denied
        .provider
        .definition
        .iter_mut()
        .find(|definition| definition.name == "openrouter")
        .expect("example defines OpenRouter")
        .enabled = true;
    denied.global.deny_models.push("openrouter/free".into());
    assert!(
        denied.validate().is_err(),
        "global model denials apply to the estimator"
    );

    for selector in ["free", ".free", "openrouter."] {
        let mut malformed = example_primary_only();
        malformed.router.timeout_estimator.model = TimeoutEstimatorModel::Provider(selector.into());
        malformed
            .provider
            .definition
            .iter_mut()
            .find(|definition| definition.name == "openrouter")
            .expect("example defines OpenRouter")
            .enabled = true;
        assert!(malformed.validate().is_err(), "`{selector}` is incomplete");
    }

    assert_eq!(
        TimeoutEstimatorModel::Provider("openrouter.free".into()).model_id(),
        "free"
    );
    assert_eq!(
        TimeoutEstimatorModel::Provider("malformed".into()).model_id(),
        ""
    );
    assert_eq!(
        TimeoutEstimatorModel::Provider("malformed".into()).provider_name(),
        ""
    );
    assert_eq!(
        TimeoutEstimatorModel::Provider("openrouter.free".into()).provider_name(),
        "openrouter"
    );
    assert_eq!(TimeoutEstimatorModel::Gpt6Luna.provider_name(), "");
}

#[test]
fn a_gpt6_luna_estimator_requires_an_enabled_openai_provider() {
    let mut disabled = example_primary_only();
    disabled.router.timeout_estimator.model = TimeoutEstimatorModel::Gpt6Luna;
    disabled
        .provider
        .definition
        .iter_mut()
        .find(|definition| definition.name == "openai")
        .expect("example defines OpenAI")
        .enabled = false;
    assert!(
        disabled.validate().is_err(),
        "a disabled OpenAI provider must not serve the GPT-6 Luna estimator"
    );

    disabled.router.timeout_estimator.alternate_models = vec![TimeoutEstimatorModel::Haiku55];
    assert!(
        disabled.validate().is_ok(),
        "an enabled alternate should serve the estimator when the primary's provider is disabled"
    );
}

#[test]
fn a_disabled_anthropic_provider_cannot_serve_a_haiku_estimator_through_a_legacy_fallback() {
    let config = err(&format!(
        "{MIN}\n[cloud.quota_fallback]\nbackend = \"openai_compat\"\ndialect = \"anthropic\"\nbase_url = \"https://a.example\"\nmodels = [\"claude-haiku-5-5\"]\n\n[[provider.definition]]\nname = \"anthropic\"\nenabled = false\nbackend = \"anthropic\"\napi_key_env = \"ANTHROPIC_API_KEY\"\nmodels = [{{ id = \"claude-haiku-5-5\" }}]\n\n[router.timeout_estimator]\nenabled = true\nmodel = \"claude-haiku-5-5\"\n"
    ));
    assert!(
        config.contains("requires an enabled Anthropic provider"),
        "a disabled Anthropic provider must not serve Haiku even with a legacy fallback: {config}"
    );
}

#[test]
fn a_nemotron_estimator_requires_an_enabled_ollama_provider() {
    let disabled = err(&format!(
        "{MIN}\n[[provider.definition]]\nname = \"ollama\"\nenabled = false\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:11434\"]\nmodels = [{{ id = \"nemotron-3.5-lightning:latest\" }}]\n\n[router.timeout_estimator]\nenabled = true\nmodel = \"nemotron-3.5-lightning:latest\"\n"
    ));
    assert!(
        disabled.contains("requires an Ollama local tier on an enabled Ollama provider"),
        "a disabled Ollama provider must not serve the Nemotron estimator: {disabled}"
    );

    let enabled = Config::from_toml_str(&format!(
        "{MIN}\n[router.timeout_estimator]\nenabled = true\nmodel = \"nemotron-3.5-lightning:latest\"\n"
    ))
    .expect("an enabled Ollama provider should serve the Nemotron estimator");
    assert!(
        enabled.validate().is_ok(),
        "an undefined Ollama provider with a local tier should serve the Nemotron estimator"
    );
}

#[test]
fn a_haiku_estimator_is_valid_with_an_enabled_anthropic_provider() {
    let mut config = example_primary_only();
    config.router.timeout_estimator.model = TimeoutEstimatorModel::Haiku55;
    assert!(
        config.validate().is_ok(),
        "the example's enabled Anthropic provider should serve a Haiku estimator"
    );
}

#[test]
fn a_haiku_estimator_is_valid_with_an_anthropic_quota_fallback() {
    let mut config = Config::from_toml_str(&format!(
        "{MIN}\n[cloud.quota_fallback]\nbackend = \"openai_compat\"\ndialect = \"anthropic\"\nbase_url = \"https://a.example\"\nmodels = [\"claude-haiku-5-5\"]\n"
    ))
    .expect("an Anthropic quota fallback should parse");
    config.router.timeout_estimator.enabled = true;
    config.router.timeout_estimator.model = TimeoutEstimatorModel::Haiku55;
    assert!(
        config.validate().is_ok(),
        "an Anthropic quota fallback should serve a Haiku estimator"
    );
}

#[test]
fn a_usable_alternate_estimator_model_covers_an_unusable_primary() {
    let mut config = Config::from_toml_str(MIN).expect("minimal config parses");
    config.router.timeout_estimator.model = TimeoutEstimatorModel::Haiku55;
    config.router.timeout_estimator.enabled = true;
    config.router.timeout_estimator.alternate_models = vec![TimeoutEstimatorModel::Gpt6Luna];
    assert!(
        config.validate().is_ok(),
        "the GPT-6 Luna alternate should make an Anthropic-less estimator valid"
    );
}

#[test]
fn every_rejected_estimator_candidate_is_reported() {
    let mut config = Config::from_toml_str(MIN).expect("minimal config parses");
    config.router.timeout_estimator.model = TimeoutEstimatorModel::Haiku55;
    config.router.timeout_estimator.enabled = true;
    config.router.timeout_estimator.alternate_models = vec![TimeoutEstimatorModel::GeminiHydrogen];
    let error = config
        .validate()
        .expect_err("unusable estimator models should be rejected")
        .to_string();
    assert!(
        error.contains("router.timeout_estimator.model = `claude-haiku-5-5`"),
        "the error should keep the primary model's rejection: {error}"
    );
    assert!(
        error.contains("router.timeout_estimator.alternate_models = `gemini-4-hydrogen`"),
        "the error should keep the alternate model's rejection: {error}"
    );
}

#[test]
fn the_alternate_estimator_models_are_read_from_the_config_file() {
    let config = Config::from_toml_str(&format!(
        "{MIN}\n[router.timeout_estimator]\nalternate_models = [\"nemotron-3.5-lightning:latest\", \"gpt-6-luna\"]\n"
    ))
    .expect("alternate estimator models should parse");
    assert_eq!(
        config.router.timeout_estimator.alternate_models,
        vec![
            TimeoutEstimatorModel::Nemotron35Lightning,
            TimeoutEstimatorModel::Gpt6Luna,
        ],
        "alternate_models should list the fallback estimators in order"
    );
}

#[test]
fn a_later_usable_alternate_estimator_model_covers_earlier_unusable_ones() {
    let mut config = Config::from_toml_str(MIN).expect("minimal config parses");
    config.router.timeout_estimator.model = TimeoutEstimatorModel::Haiku55;
    config.router.timeout_estimator.alternate_models = vec![
        TimeoutEstimatorModel::Haiku55,
        TimeoutEstimatorModel::Gpt6Luna,
    ];
    assert!(
        config.validate().is_ok(),
        "a usable alternate further down the list should make the estimator valid"
    );
}

#[test]
fn a_gemini_hydrogen_estimator_requires_an_allowed_gemini_model() {
    let mut config = example_primary_only();
    config.router.timeout_estimator.model = TimeoutEstimatorModel::GeminiHydrogen;
    assert!(
        config.validate().is_ok(),
        "the example's enabled Gemini provider should serve a Hydrogen estimator"
    );

    let mut without_models = example_primary_only();
    without_models.router.timeout_estimator.model = TimeoutEstimatorModel::GeminiHydrogen;
    without_models
        .provider
        .definition
        .iter_mut()
        .find(|definition| definition.name == "gemini")
        .expect("example defines Gemini")
        .models
        .retain(|model| model.id != "gemini-4-hydrogen");
    assert!(
        without_models.validate().is_err(),
        "a Hydrogen estimator needs the model in the Gemini provider's list"
    );

    let mut denied = example_primary_only();
    denied.router.timeout_estimator.model = TimeoutEstimatorModel::GeminiHydrogen;
    denied.global.deny_models.push("gemini-4-hydrogen".into());
    assert!(
        denied.validate().is_err(),
        "a denied Hydrogen model cannot serve the estimator"
    );
}

#[test]
fn auto_effort_stages_deserialize_every_level_without_a_model() {
    for level in EffortLevel::ALL {
        let text = profile(&format!(
            "[[profiles.stages]]\nname = \"dynamic\"\nauto_effort = \"{}\"\n",
            level.profile_name()
        ));
        let config = Config::from_toml_str(&text).expect("auto-effort stage should parse");
        let profile = profile_named(&config, "p");
        assert!(profile.workflow.is_none());
        let stage = &profile.stages[0];
        assert_eq!(stage.auto_effort, Some(level));
        assert!(stage.model.is_empty());
        assert!(stage.provider.is_none());
        assert!(stage.tier.is_none());
    }
}

#[test]
fn auto_effort_and_workflow_values_are_snake_case_and_known() {
    for value in ["Standard", "MAX", "low", "high", "unknown"] {
        for settings in [
            format!("auto_effort = \"{value}\"\n"),
            format!("[[profiles.stages]]\nname = \"s\"\nauto_effort = \"{value}\"\n"),
        ] {
            let message = err(&profile(&settings));
            assert!(message.contains("unknown variant"), "{value}: {message}");
            assert!(message.contains("standard"), "{value}: {message}");
        }
    }
    for value in ["Code", "CODE", "unknown"] {
        let message = err(&profile(&format!(
            "workflow = \"{value}\"\nauto_effort = \"standard\"\n"
        )));
        assert!(message.contains("unknown variant"), "{value}: {message}");
        assert!(message.contains("code"), "{value}: {message}");
    }
}

#[test]
fn auto_effort_rejects_static_routing_and_provider_effort_inline_and_explicitly() {
    for conflict in [
        "model = \"m\"",
        "provider = \"openai\"",
        "tier = \"local\"",
        "alternate_providers = [\"openai\"]",
        "effort = \"high\"",
    ] {
        for inline in [false, true] {
            let stage_header = if inline {
                ""
            } else {
                "[[profiles.stages]]\nname = \"s\"\n"
            };
            let message = err(&profile(&format!(
                "{stage_header}auto_effort = \"medium\"\n{conflict}\n"
            )));
            assert!(
                message.contains("auto_effort is mutually exclusive"),
                "{conflict}, inline={inline}: {message}"
            );
        }
    }
}

#[test]
fn auto_effort_preserves_other_stage_settings_inline_and_explicitly() {
    for inline in [false, true] {
        let stage_header = if inline {
            ""
        } else {
            "[[profiles.stages]]\nname = \"s\"\n"
        };
        let text = profile(&format!(
            "{stage_header}auto_effort = \"extra\"\nmodel = \"\"\n\
             alternate_providers = []\nprompt = \"plan\"\ninput = \"request\"\n\
             tools = false\ntemperature = 0.25\nnum_ctx = 4096\nkeep_alive = \"5m\"\n\
             timeout_seconds = 120\nguard = \"code_preserving\"\n"
        ));
        let config = Config::from_toml_str(&text).expect("non-routing overrides are allowed");
        let profile = profile_named(&config, "p");
        assert_eq!(profile.stages.len(), 1);
        assert!(profile.auto_effort.is_none(), "inline routing is consumed");
        let stage = &profile.stages[0];
        assert_eq!(stage.auto_effort, Some(EffortLevel::Extra));
        assert_eq!(stage.name, if inline { "p" } else { "s" });
        assert!(stage.model.is_empty());
        assert_eq!(stage.prompt, "plan");
        assert_eq!(stage.input, InputMode::Request);
        assert!(!stage.tools);
        assert_eq!(stage.temperature, Some(0.25));
        assert_eq!(stage.num_ctx, Some(4096));
        assert_eq!(stage.keep_alive.as_deref(), Some("5m"));
        assert_eq!(stage.timeout_seconds, 120);
        assert_eq!(stage.guard, Some(Guard::CodePreserving));
    }
}

#[test]
fn auto_effort_keeps_shared_stage_validation() {
    for (settings, expected) in [
        ("name = \"\"", "stage name must be unique and non-empty"),
        ("timeout_seconds = 0", "timeout_seconds must be positive"),
        ("input = \"previous\"", "first stage has no previous output"),
        ("prompt = \"missing\"", "unknown prompt"),
    ] {
        let name = if settings.starts_with("name") {
            ""
        } else {
            "name = \"s\"\n"
        };
        let message = err(&profile(&format!(
            "[[profiles.stages]]\n{name}auto_effort = \"standard\"\n{settings}\n"
        )));
        assert!(message.contains(expected), "{settings}: {message}");
    }
}

#[test]
fn static_stages_still_require_a_model() {
    for route in ["provider = \"openai\"", "tier = \"local\""] {
        let message = err(&profile(&format!(
            "[[profiles.stages]]\nname = \"s\"\n{route}\n"
        )));
        assert!(message.contains("model must not be empty"), "{message}");
    }
}

#[test]
fn code_workflow_allows_custom_stage_counts_and_order() {
    for count in [1, 3, 7] {
        let mut text = profile("workflow = \"code\"\n");
        for index in 0..count {
            let level = EffortLevel::ALL[index % EffortLevel::ALL.len()];
            let input = if index == 0 {
                "request"
            } else {
                "request+previous"
            };
            text.push_str(&format!(
                "[[profiles.stages]]\nname = \"custom-{index}\"\nauto_effort = \"{}\"\n\
                 prompt = \"refine\"\ninput = \"{input}\"\n",
                level.profile_name()
            ));
        }
        let config = Config::from_toml_str(&text).expect("custom code workflow should parse");
        let profile = profile_named(&config, "p");
        assert_eq!(profile.workflow, Some(ProfileWorkflow::Code));
        assert_eq!(profile.stages.len(), count);
        for (index, stage) in profile.stages.iter().enumerate() {
            assert_eq!(stage.name, format!("custom-{index}"));
            assert_eq!(
                stage.auto_effort,
                Some(EffortLevel::ALL[index % EffortLevel::ALL.len()])
            );
        }
    }
    let config = Config::from_toml_str(&profile("workflow = \"code\"\nauto_effort = \"max\"\n"))
        .expect("an unambiguous inline auto-effort stage is a valid code workflow");
    let profile = profile_named(&config, "p");
    assert_eq!(profile.workflow, Some(ProfileWorkflow::Code));
    assert_eq!(profile.stages.len(), 1);
    assert_eq!(profile.stages[0].auto_effort, Some(EffortLevel::Max));
}

#[test]
fn code_workflow_rejects_static_stages_and_requires_at_least_one_stage() {
    let static_stage =
        "[[profiles.stages]]\nname = \"static\"\nprovider = \"openai\"\nmodel = \"m\"\n";
    let dynamic_stage = "[[profiles.stages]]\nname = \"dynamic\"\nauto_effort = \"max\"\n";
    for stages in [
        static_stage.to_owned(),
        format!("{dynamic_stage}{static_stage}"),
        format!("{static_stage}{dynamic_stage}"),
        "provider = \"openai\"\nmodel = \"m\"\n".to_owned(),
    ] {
        let message = err(&profile(&format!("workflow = \"code\"\n{stages}")));
        assert!(
            message.contains("workflow = \"code\" requires `auto_effort` on every stage"),
            "{message}"
        );
    }
    assert!(err(&profile("workflow = \"code\"\n")).contains("needs at least one"));
}

#[test]
fn workflow_metadata_does_not_hide_inline_stage_ambiguity() {
    for settings in [
        "auto_effort = \"standard\"",
        "alternate_providers = [\"openai\"]",
        "tools = true",
    ] {
        let text = profile(&format!(
            "workflow = \"code\"\n{settings}\n\
             [[profiles.stages]]\nname = \"s\"\nauto_effort = \"max\"\n"
        ));
        let message = err(&text);
        assert!(
            message.contains("cannot combine inline stage settings"),
            "{settings}: {message}"
        );
    }
}

#[test]
fn auto_effort_level_profiles_cannot_reference_any_routing_pool() {
    for level in EffortLevel::ALL {
        let name = level.profile_name();
        let static_stage = format!(
            "  [[profiles.stages]]\n  name = \"{name}-luna\"\n  provider = \"openai\"\n  model = \"gpt-6-luna\""
        );
        for target in EffortLevel::ALL {
            for inline in [false, true] {
                let header = if inline {
                    String::new()
                } else {
                    format!("[[profiles.stages]]\nname = \"{name}-dynamic\"\n")
                };
                let text = MIN.replace(
                    &static_stage,
                    &format!("{header}auto_effort = \"{}\"", target.profile_name()),
                );
                assert_ne!(text, MIN, "test setup must replace the pool's stage");
                let message = err(&text);
                assert!(
                    message.contains(&format!(
                        "profile `{name}` is an auto effort level and must not reference `auto_effort`"
                    )),
                    "{} -> {}, inline={inline}: {message}",
                    name,
                    target.profile_name()
                );
                assert!(message.contains("recursive routing pools"), "{message}");
            }
        }
    }
}

#[test]
fn a_profile_stage_must_select_a_provider_or_legacy_tier() {
    let invalid = format!(
        "{MIN}\n[[profiles]]\nname=\"p\"\nlanguages=[\"rust\"]\n[[profiles.stages]]\nname=\"s\"\nmodel=\"m\"\n"
    );
    assert!(err(&invalid).contains("define a provider (or a legacy tier)"));
}

#[test]
fn each_auto_effort_level_needs_its_profile() {
    for level in EffortLevel::ALL {
        let name = level.profile_name();
        let text = MIN.replace(&format!("name = \"{name}\""), "name = \"renamed\"");
        let message = err(&text);
        assert!(
            message.contains(&format!("auto effort needs a profile named `{name}`")),
            "without the `{name}` profile validation must fail: {message}"
        );
    }
}

#[test]
fn auto_effort_levels_declare_no_languages_or_tasks() {
    for level in EffortLevel::ALL {
        let name = level.profile_name();
        for declaration in ["languages = [\"rust\"]", "tasks = [\"codegen\"]"] {
            let text = MIN.replace(
                &format!("name = \"{name}\"\n"),
                &format!("name = \"{name}\"\n{declaration}\n"),
            );
            let message = err(&text);
            assert!(
                message.contains(&format!(
                    "profile `{name}` is an auto effort level and must not declare languages or tasks"
                )),
                "`{declaration}` on `{name}` must fail validation: {message}"
            );
        }
    }
}

#[test]
fn auto_effort_level_stages_must_name_a_provider() {
    let text = MIN.replacen("provider = \"openai\"", "tier = \"local\"", 1);
    let message = err(&text);
    assert!(
        message.contains(
            "profile `standard` is an auto effort level and every stage must name a provider"
        ),
        "a level stage without a provider must fail validation: {message}"
    );
}

#[test]
fn a_profile_cannot_take_an_auto_effort_level_name() {
    for header in [
        "[[profiles]]\nname = \"max\"\n",
        "[[profiles]]\nname = \"max\"\nlanguages = [\"rust\"]\n",
    ] {
        let text = format!(
            "{MIN}\n{header}\n  [[profiles.stages]]\n  name = \"dup\"\n  tier = \"local\"\n  model = \"m\"\n"
        );
        let message = err(&text);
        assert!(
            message.contains("profile `max` is defined twice"),
            "{header}: a user profile must not reuse a level name: {message}"
        );
    }
}

#[test]
fn a_config_with_all_four_auto_effort_levels_loads() {
    let config = Config::from_toml_str(MIN)
        .expect("one provider stage per auto effort level should be a valid config");
    for level in EffortLevel::ALL {
        let profile = profile_named(&config, level.profile_name());
        assert!(
            profile.languages.is_empty(),
            "`{}` must not claim languages",
            profile.name
        );
        assert!(
            profile.tasks.is_empty(),
            "`{}` must not claim tasks",
            profile.name
        );
        let providers: Vec<_> = profile
            .stages
            .iter()
            .map(|stage| stage.provider.as_deref())
            .collect();
        assert_eq!(
            providers,
            [Some("openai")],
            "`{}` stages should name their provider",
            profile.name
        );
    }
}

#[test]
fn cycling_models_order_is_loaded_from_global_config() {
    let text =
        format!("{MIN}\n[global]\ncycling_models_order = [\"openai.luna\", \"anthropic.haiku\"]\n");
    let config = Config::from_toml_str(&text).expect("cycle model order should be accepted");
    assert_eq!(
        config.global.cycling_models_order,
        ["openai.luna", "anthropic.haiku"],
        "configured cycle selectors should retain their order"
    );
}

#[test]
fn model_retries_resolve_aliases_and_ids_and_default_to_none() {
    let config = example_primary_only();
    assert_eq!(
        config.model_retries("gemini", "gemini-4-hydrogen"),
        Some(5),
        "the configured selector should match the model id"
    );
    assert_eq!(
        config.model_retries("gemini", "hydrogen"),
        Some(5),
        "the configured selector should match the alias"
    );
    assert_eq!(
        config.model_retries("gemini", "gemini-4-neon"),
        None,
        "an unlisted model should have no configured retry count"
    );
    assert_eq!(
        config.model_retries("openai", "gpt-6-luna"),
        None,
        "a selector must match its provider"
    );
    assert_eq!(
        config.model_retries("unknown", "hydrogen"),
        None,
        "an undefined provider should have no configured retry count"
    );
    assert_eq!(
        config.model_retries("gemini", "unknown"),
        None,
        "an unconfigured model should have no configured retry count"
    );
}

#[test]
fn model_retries_ignore_a_selector_without_a_provider_separator() {
    let mut config = example_primary_only();
    config.global.model_retries = [("hydrogen".to_owned(), 2)].into();
    assert_eq!(
        config.model_retries("gemini", "hydrogen"),
        None,
        "a selector without `<provider>.` must match no model"
    );
}

#[test]
fn model_retries_selectors_must_name_a_configured_cloud_model() {
    let with_selector = |selector: &str| {
        let mut config = example_primary_only();
        config.global.model_retries = [(selector.to_owned(), 2)].into();
        config.validate()
    };
    assert!(
        with_selector("gemini.gemini-4-hydrogen").is_ok(),
        "a model id is a valid selector"
    );
    assert!(
        with_selector("gemini").is_err(),
        "a selector without a model must be rejected"
    );
    assert!(
        with_selector("nowhere.hydrogen").is_err(),
        "an undefined provider must be rejected"
    );
    assert!(
        with_selector("ollama.lfm").is_err(),
        "Ollama models are not retried, so their selector must be rejected"
    );
    assert!(
        with_selector("gemini.missing").is_err(),
        "an unconfigured model must be rejected"
    );
}

#[test]
fn model_definitions_are_inline_tables_with_id_alias_and_support_image() {
    let text = format!(
        "{MIN}\n[[provider.definition]]\nname = \"openai\"\nbackend = \"openai\"\nmodels = [{{ id = \"gpt-6-luna\", alias = \"luna\", support_image = true }}, {{ id = \"gpt-6-sol\" }}]\n"
    );
    let config = Config::from_toml_str(&text).expect("inline model tables should parse");
    let models: &[ModelDefinition] = crate::support::provider_models(&config, "openai");
    assert_eq!(models.len(), 2, "both model tables should be kept");
    assert_eq!(models[0].id, "gpt-6-luna");
    assert_eq!(models[0].alias.as_deref(), Some("luna"));
    assert!(models[0].support_image, "explicit true should be kept");
    assert_eq!(models[1].id, "gpt-6-sol");
    assert_eq!(models[1].alias, None, "an alias is optional");
    assert!(!models[1].support_image, "image support defaults to false");
}

#[test]
fn model_entries_must_be_inline_tables_with_known_keys() {
    for (models, expected) in [
        ("[\"gpt-6-luna\"]", "invalid type"),
        (
            "[{ id = \"gpt-6-luna\", support_images = true }]",
            "unknown field `support_images`",
        ),
    ] {
        let text = format!(
            "{MIN}\n[[provider.definition]]\nname = \"openai\"\nbackend = \"openai\"\nmodels = {models}\n"
        );
        let error = Config::from_toml_str(&text)
            .expect_err("a model string or an unknown model key must not deserialize");
        assert!(matches!(error, ConfigError::Parse(_)), "{models}: {error}");
        assert!(error.to_string().contains(expected), "{models}: {error}");
    }
}

#[test]
fn an_invalid_listener_keeps_its_text_and_parse_cause() {
    let text = EXAMPLE.replace("listen = \"127.0.0.1:8787\"", "listen = \"nope\"");
    let e = Config::from_toml_str(&text).expect_err("an invalid listener must not load");
    assert!(
        matches!(&e, ConfigError::ListenAddr { listen, .. } if listen == "nope"),
        "{e}"
    );
    assert!(
        e.source()
            .and_then(|s| s.downcast_ref::<std::net::AddrParseError>())
            .is_some(),
        "{e}"
    );
    assert_eq!(e.kind(), None);
    assert_eq!(e.raw_os_error(), None);
}

#[test]
fn config_errors_expose_io_details_only_for_io_causes() {
    let os_error = std::io::Error::from_raw_os_error(2);
    let kind = os_error.kind();
    let read = ConfigError::Read(PathBuf::from("config.toml"), os_error);
    assert_eq!(read.kind(), Some(kind));
    assert_eq!(read.raw_os_error(), Some(2));

    let cached = ConfigError::CachedApiKeys(Arc::new(ConfigError::ApiKeysRead(
        PathBuf::from("apikeys.toml"),
        std::io::Error::from_raw_os_error(2),
    )));
    assert_eq!(cached.kind(), Some(kind));
    assert_eq!(cached.raw_os_error(), Some(2));

    let no_os_code = ConfigError::WeightsRead(
        PathBuf::from("weights.toml"),
        std::io::Error::from(std::io::ErrorKind::NotFound),
    );
    assert_eq!(no_os_code.kind(), Some(std::io::ErrorKind::NotFound));
    assert_eq!(no_os_code.raw_os_error(), None);

    let parse = Config::from_toml_str("[server\n").expect_err("malformed TOML must not load");
    assert!(matches!(parse, ConfigError::Parse(_)));
    assert!(parse.source().is_some());
    assert_eq!(parse.kind(), None);
    assert_eq!(parse.raw_os_error(), None);

    let invalid = ConfigError::Invalid("bad".into());
    assert!(invalid.source().is_none());
    assert_eq!(invalid.kind(), None);
    assert_eq!(invalid.raw_os_error(), None);
}

#[test]
fn cached_api_key_file_failures_keep_their_typed_causes() {
    const CHILD: &str = "AI_ROUTER_CACHED_API_KEYS_CHILD";
    const TEST: &str = "unit_config::cached_api_key_file_failures_keep_their_typed_causes";
    if let Some(mode) = std::env::var_os(CHILD) {
        let key_file = PathBuf::from(std::env::var_os("HOME").expect("HOME should be set"))
            .join(".ai-router-rs/apikeys.toml");
        let first = validate_api_keys_file().expect_err("a broken API-key file must be reported");
        let second = validate_api_keys_file().expect_err("the cached API-key failure must repeat");
        let (ConfigError::CachedApiKeys(first_cause), ConfigError::CachedApiKeys(second_cause)) =
            (&first, &second)
        else {
            panic!("cached API-key failures should keep the cached cause: {first}");
        };
        assert!(
            Arc::ptr_eq(first_cause, second_cause),
            "repeated validation should share the original failure"
        );
        let cause: &ConfigError = first_cause;
        match mode.to_string_lossy().as_ref() {
            "read" => {
                let direct = std::fs::read_to_string(&key_file)
                    .expect_err("the API-key path should be unreadable");
                assert!(
                    matches!(cause, ConfigError::ApiKeysRead(path, _) if path == &key_file),
                    "{cause}"
                );
                let io = cause
                    .source()
                    .and_then(|s| s.downcast_ref::<std::io::Error>())
                    .expect("the read failure should keep its I/O cause");
                assert_eq!(io.kind(), direct.kind());
                assert_eq!(io.raw_os_error(), direct.raw_os_error());
                assert_eq!(first.kind(), Some(direct.kind()));
                assert_eq!(first.raw_os_error(), direct.raw_os_error());
            }
            "parse" => {
                assert!(
                    matches!(cause, ConfigError::ApiKeysParse(path, _) if path == &key_file),
                    "{cause}"
                );
                assert!(
                    cause
                        .source()
                        .and_then(|s| s.downcast_ref::<toml::de::Error>())
                        .is_some(),
                    "the parse failure should keep its TOML cause: {cause}"
                );
                assert_eq!(first.kind(), None);
                assert_eq!(first.raw_os_error(), None);
            }
            other => panic!("unknown isolated cached-key test mode: {other}"),
        }
        return;
    }

    for (mode, key_file) in [("read", None), ("parse", Some("[keys\ninvalid"))] {
        let home = tempfile::tempdir().expect("temporary home should be created");
        let key_dir = home.path().join(".ai-router-rs");
        std::fs::create_dir_all(&key_dir).expect("API-key directory should be created");
        let key_path = key_dir.join("apikeys.toml");
        match key_file {
            Some(text) => std::fs::write(&key_path, text).expect("API-key file should be written"),
            None => std::fs::create_dir(&key_path).expect("API-key path should be a directory"),
        }
        let output = Command::new(
            std::env::current_exe().expect("integration test executable should be known"),
        )
        .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
        .env("HOME", home.path())
        .env(CHILD, mode)
        .output()
        .expect("isolated cached-key test should run");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "isolated {mode} cached-key test failed: {stdout}\n{stderr}"
        );
        assert!(
            stdout.contains(&format!("test {TEST} ... ok")),
            "child must run the cached-key test: {stdout}"
        );
    }
}
