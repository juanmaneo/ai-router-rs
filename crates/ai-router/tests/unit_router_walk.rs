#![allow(clippy::expect_used)]
//! Router walking tests through public routing and HTTP entry points.

#[path = "unit_support.rs"]
mod support;

use ai_router::cache::Key;
use ai_router::config::{
    BackendKind, CacheConfig, Config, Dialect, LadderProvider, LadderRung, ProfileProvider,
};
use ai_router::ir::{Conversation, Image, Message, Role};
use ai_router::ollama_catalog::OllamaModelInfo;
use ai_router::openai::{Event, FinishReason};
use ai_router::router::{
    App, CallOpts, Restrict, Started, Step, Sticky, Target, auto_chain, is_private_host,
};
use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use futures_util::StreamExt;
use router_shared::Tier;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use support::{Harness, Mock, spawn_compat, spawn_ollama, start};

const SETTINGS: &str = r#"
[router]
log_decisions = ""
first_event_timeout_seconds = 2
connect_timeout_seconds = 1
breaker_failures = 1
ollama_catalog_refresh_seconds = 0
[router.timeout_estimator]
enabled = false
"#;

fn config(text: &str) -> Config {
    let fallback = format!(
        "{text}\n[[provider.definition]]\nname = \"inert\"\nbackend = \"openai_compat\"\nbase_url = \"http://127.0.0.1:1/v1\"\napi_key = \"unused\"\nmodels = []\n"
    );
    let mut parsed = Config::from_toml_str(text)
        .or_else(|_| Config::from_toml_str(&fallback))
        .expect("the test TOML should be valid");
    parsed.router.ollama_catalog_path = std::env::temp_dir()
        .join(format!("router-walk-{}.json", uuid::Uuid::new_v4()))
        .to_str()
        .expect("the temporary catalog path should be UTF-8")
        .to_owned();
    parsed
}

fn app(text: &str) -> App {
    App::new(config(text)).expect("the router should initialize")
}

fn user(text: &str) -> Conversation {
    Conversation {
        messages: vec![Message::text(Role::User, text)],
        ..Conversation::default()
    }
}

fn messages() -> Value {
    json!([{"role": "user", "content": "hello"}])
}

fn tier_step(tier: Tier) -> Step {
    Step::Tier { tier, models: None }
}

fn provider_step(name: &str, model: &str) -> Step {
    Step::Provider {
        name: name.into(),
        model: model.into(),
    }
}

fn ollama_toml(host: &str, models: &[&str], provider_only: bool) -> String {
    let definition = if provider_only {
        "[[provider.definition]]\nname = \"ollama\""
    } else {
        "[[tiers]]\nname = \"local\""
    };
    let model_list = if provider_only {
        provider_models_toml(models)
    } else {
        json!(models).to_string()
    };
    format!(
        "{SETTINGS}\n{definition}\nbackend = \"ollama\"\nhosts = [{host:?}]\nmodels = {model_list}\n"
    )
}

fn compat_root(host: &str) -> &str {
    let normalized = host.trim_end_matches('/');
    normalized.strip_suffix("/v1").unwrap_or(normalized)
}

fn provider_models_toml(models: &[&str]) -> String {
    let entries = models
        .iter()
        .map(|id| format!("{{ id = {id:?} }}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{entries}]")
}

fn compat_definition(name: &str, host: &str, models: &[&str]) -> String {
    format!(
        r#"
[[provider.definition]]
name = {name:?}
backend = "openai_compat"
base_url = "{}/v1"
api_key = "mock-key"
models = {}
"#,
        compat_root(host),
        provider_models_toml(models)
    )
}

fn compat_target(host: &str, model: &str) -> Target {
    Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: false,
        provider: format!("{}/v1", compat_root(host).trim_start_matches("http://")),
        model: model.into(),
    }
}

fn ollama_target(host: &str, model: &str) -> Target {
    Target::Ollama {
        tier: Tier::Local,
        host: host.into(),
        model: model.into(),
    }
}

async fn events(started: Started) -> Vec<Event> {
    let mut collected = vec![started.first];
    let mut remaining = started.rest;
    while let Some(next) = remaining.next().await {
        collected.push(next.expect("the started response should finish without a stream error"));
    }
    collected
}

async fn failure(
    router: &App,
    steps: Vec<Step>,
    conversation: &Conversation,
    opts: &CallOpts,
) -> ai_router::router::RouteFailure {
    router
        .walk(steps, conversation, opts)
        .await
        .err()
        .expect("no candidate should start a response")
}

fn sorted_tiers(steps: &[Step]) -> Vec<&str> {
    let mut labels: Vec<_> = steps
        .iter()
        .map(|step| match step {
            Step::Tier { tier, .. } => tier.as_str(),
            Step::QuotaOpenaiFallback { .. } => "openai",
            Step::QuotaFallback { .. } => "cloud-fallback",
            Step::OpenRouter { .. } => "openrouter",
            Step::Provider { name, .. } => name.as_str(),
            Step::ProfileProvider { provider, .. } => provider.as_str(),
            Step::Pinned(_) => "pinned",
        })
        .collect();
    labels.sort_unstable();
    labels
}

#[test]
fn scorer_and_auto_chain_preserve_network_restrictions() {
    let example = include_str!("../../../config.example.toml");
    let mut settings = config(&format!(
        r#"{example}
[cloud.openai_fallback]
base_url = "https://openrouter.ai/api/v1"
models = ["gpt-test"]
[cloud.quota_fallback]
backend = "anthropic"
base_url = "https://api.anthropic.com/v1"
models = ["claude-test"]
[[tiers]]
name = "cloud"
backend = "openai"
base_url = "https://api.openai.com/v1"
models = ["gpt-test"]
[[tiers]]
name = "local"
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = ["local-model"]
[[tiers]]
name = "remote"
backend = "ollama"
hosts = ["http://127.0.0.1:11435"]
models = ["remote-model"]
"#
    ));
    settings.provider = Default::default();
    settings.global.cycling_models_order.clear();
    settings.cache = None;
    let router = App::new(settings).expect("the example scorer should load");
    let conversation = user("is this deadlock real?");
    let decision = router
        .chain_for("auto", &conversation)
        .expect("auto should classify the request");
    assert_eq!(decision.min_tier, Some(Tier::Cloud));
    assert_eq!(
        decision.reason,
        "auto: scorer: cloud (cloud_keyword `deadlock` +10.0) -> min cloud"
    );
    assert_eq!(
        sorted_tiers(&decision.steps),
        ["cloud", "cloud-fallback", "local", "openai", "remote"]
    );
    let local = router
        .chain_for("auto:local", &conversation)
        .expect("LAN-only auto should classify");
    assert!(
        local.reason.ends_with("min remote (LAN only)"),
        "{}",
        local.reason
    );
    assert_eq!(sorted_tiers(&local.steps), ["local", "remote"]);
    let cloud = router
        .chain_for("auto:cloud", &conversation)
        .expect("cloud-first auto should classify");
    assert_eq!(cloud.min_tier, None);
    assert_eq!(
        sorted_tiers(&auto_chain(&router.cfg, Tier::Local, Restrict::LanOnly)),
        ["local", "remote"]
    );
}

#[test]
fn sticky_expiration_and_large_map_cleanup_are_observable() {
    let sticky = Sticky::new(Duration::from_millis(20));
    let target = ollama_target("http://h:1", "m");
    sticky.set(1, target.clone());
    assert_eq!(sticky.get(1), Some(target.clone()));
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(sticky.get(1), None);
    let expired = Sticky::new(Duration::ZERO);
    for key in 0..=10_001 {
        expired.set(key, target.clone());
    }
    assert!(
        expired.get(0).is_none(),
        "expired entries must not survive large-map maintenance"
    );
}

#[test]
fn private_host_classification_and_public_target_labels() {
    for host in [
        "localhost",
        "LOCALHOST",
        "127.0.0.1",
        "::1",
        "[::1]",
        "192.168.1.50",
        "10.0.0.2",
        "172.16.5.5",
        "169.254.1.1",
        "nas.local",
        "fd00::1",
        "fe80::1",
    ] {
        assert!(
            is_private_host(host),
            "{host} should bypass public-network probes"
        );
    }
    for host in ["api.anthropic.com", "8.8.8.8", "172.32.0.1", "2001:db8::1"] {
        assert!(!is_private_host(host), "{host} is not a private host");
    }
    let target = Target::Ollama {
        tier: Tier::Remote,
        host: "http://192.168.1.50:11434/".into(),
        model: "m".into(),
    };
    assert_eq!(target.backend_label(), "ollama@192.168.1.50:11434");
    assert_eq!(target.tier_label(), "remote");
    assert_eq!(target.tier(), Tier::Remote);
    assert_eq!(target.model(), "m");
    for endpoint in ["http://gateway.test/v1", "https://gateway.test/v1"] {
        let endpoint_target = Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: endpoint.into(),
            model: "m".into(),
        };
        assert_eq!(endpoint_target.backend_label(), endpoint);
    }
    let fallback = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: true,
        provider: "unknown-provider".into(),
        model: "x".into(),
    };
    assert_eq!(fallback.backend_label(), "unknown-provider");
    assert_eq!(fallback.tier_label(), "cloud-fallback");
    assert_eq!(fallback.breaker_key(), "unknown-provider");
    assert_eq!(fallback.tier(), Tier::Cloud);
    assert_eq!(fallback.model(), "x");
}

#[tokio::test]
async fn http_route_headers_display_compat_and_ollama_backends() {
    let compat = spawn_compat().await;
    let compat_harness = start(&format!(
        "{SETTINGS}{}",
        compat_definition("custom", &compat.url, &["m"])
    ))
    .await;
    let compat_response = compat_harness.chat("custom.m", messages(), false).await;
    assert_eq!(compat_response.status, 200, "{}", compat_response.body);
    assert_eq!(
        compat_response.header("x-ai-router-backend"),
        format!(
            "{}/v1",
            compat_root(&compat.url).trim_start_matches("http://")
        )
    );
    assert_eq!(compat_response.header("x-ai-router-tier"), "cloud");

    let ollama = spawn_ollama(&["m:latest"], &[]).await;
    let ollama_harness = start(&ollama_toml(&ollama.url, &["m"], true)).await;
    let ollama_response = ollama_harness.chat("ollama.m", messages(), false).await;
    assert_eq!(ollama_response.status, 200, "{}", ollama_response.body);
    assert_eq!(
        ollama_response.header("x-ai-router-backend"),
        format!("ollama@{}", ollama.url.trim_start_matches("http://"))
    );
    assert_eq!(ollama_response.header("x-ai-router-tier"), "local");
}

#[test]
fn explicit_provider_errors_are_reported_by_chain_for() {
    let router = app(&format!(
        "{SETTINGS}{}",
        compat_definition("openrouter", "http://127.0.0.1:1", &["m"])
    ));
    let alias = router
        .chain_for("openrouter.no-such-alias", &Conversation::default())
        .expect_err("unknown alias must fail");
    assert!(
        alias
            .to_string()
            .contains("unknown model or alias `no-such-alias`")
    );
    let no_hosts = app(&format!(
        "{SETTINGS}\n[[provider.definition]]\nname = \"ollama\"\nbackend = \"ollama\"\nenabled = false\nmodels = [{{ id = \"m:latest\" }}]"
    ));
    assert!(
        no_hosts
            .chain_for("ollama.m:latest", &Conversation::default())
            .expect_err("hostless Ollama must fail")
            .to_string()
            .contains("has no configured Ollama hosts")
    );
    assert_eq!(
        router
            .chain_for("anthropic/claude-test", &Conversation::default())
            .expect_err("missing Anthropic must fail")
            .to_string(),
        "anthropic is not configured (define provider `anthropic`)"
    );
}

#[test]
fn cycle_selectors_weight_starts_and_append_local_fallback() {
    let text = format!(
        "{}\n[global]\ncycling_models_order = [\"openrouter.a\", \"openrouter.a\", \"openrouter.b\"]\n{}",
        ollama_toml("http://127.0.0.1:1", &["local"], false),
        compat_definition("openrouter", "http://127.0.0.1:2", &["a", "b"])
    );
    let router = app(&text);
    let expected = ["a", "a", "b", "local"];
    for model in expected {
        let decision = router
            .chain_for("cycle", &Conversation::default())
            .expect("cycle should resolve configured selectors");
        assert_eq!(
            decision.steps.len(),
            3,
            "duplicate selectors weight starts, not attempts"
        );
        assert_eq!(decision.reason, "cycle: configured model order");
        match decision
            .steps
            .first()
            .expect("cycle should have a first step")
        {
            Step::OpenRouter { model: selected } => assert_eq!(selected, model),
            Step::Tier {
                models: Some(selected),
                ..
            } => assert_eq!(selected, &[model]),
            unexpected => panic!("unexpected first cycle step: {unexpected:?}"),
        }
    }
}

#[test]
fn cycle_handles_aliases_disabled_selectors_and_missing_models() {
    let text = format!(
        "{SETTINGS}\n[[provider.definition]]\nname = \"ollama\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:1\"]\nmodels = [{{ id = \"m:latest\", alias = \"local\" }}]\n[global]\ncycling_models_order = [\"ollama.local\"]"
    );
    let router = app(&text);
    let decision = router
        .chain_for("cycle", &Conversation::default())
        .expect("the Ollama alias should resolve");
    assert_eq!(
        decision.steps,
        [Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["m:latest".into()])
        }]
    );
    let mut disabled = config(&text);
    disabled.provider.definition[0].enabled = false;
    let disabled_app = App::new(disabled).expect("disabled config should load");
    assert_eq!(
        disabled_app
            .chain_for("cycle", &Conversation::default())
            .expect_err("all disabled candidates should fail")
            .to_string(),
        "cycle mode has no enabled configured models"
    );
    let mut unresolved = config(&ollama_toml("http://127.0.0.1:1", &["m"], true));
    unresolved.global.cycling_models_order = vec!["missing.alias".into()];
    let unresolved_app = App::new(unresolved).expect("mutable config should initialize");
    assert!(
        unresolved_app
            .chain_for("cycle", &Conversation::default())
            .expect_err("missing selector should fail")
            .to_string()
            .contains("does not resolve to an enabled model")
    );
    assert_eq!(
        app(SETTINGS)
            .chain_for("cycle", &Conversation::default())
            .expect_err("empty cycle should fail")
            .to_string(),
        "cycle mode has no enabled configured models"
    );
}

#[test]
fn coverage_goal_drives_ladder_provider_and_legacy_paths() {
    for dialect_only in [false, true] {
        let mut settings = config(&format!(
            r#"{SETTINGS}
[cloud.quota_fallback]
backend = "anthropic"
base_url = "http://127.0.0.1:1/v1"
models = ["claude-test"]
[[provider.definition]]
name = "ollama"
backend = "ollama"
hosts = ["http://127.0.0.1:2"]
"#
        ));
        if dialect_only {
            let legacy = settings
                .cloud
                .as_mut()
                .expect("cloud config should exist")
                .quota_fallback
                .as_mut()
                .expect("fallback should exist");
            legacy.backend = BackendKind::OpenaiCompat;
            legacy.dialect = Dialect::Anthropic;
        }
        settings.coverage.attempts_per_rung = 1;
        settings.coverage.ladder = vec![
            LadderRung {
                provider: LadderProvider::Anthropic,
                model: "claude-test".into(),
            },
            LadderRung {
                provider: LadderProvider::Openai,
                model: "gpt-test".into(),
            },
        ];
        let router = App::new(settings).expect("coverage config should load");
        let mut conversation = user("Get this crate to 100% test coverage");
        let initial = router
            .chain_for("auto", &conversation)
            .expect("coverage goal should select ladder");
        assert!(matches!(
            initial.steps.first(),
            Some(Step::ProfileProvider {
                provider: ProfileProvider::Anthropic,
                ..
            })
        ));
        assert!(
            initial.steps.contains(&tier_step(Tier::Local)),
            "provider-only Ollama remains a ladder fallback"
        );
        conversation
            .messages
            .push(Message::text(Role::Tool, "lines 99.00%"));
        let escalated = router
            .chain_for("auto", &conversation)
            .expect("a short report should escalate");
        assert!(
            matches!(escalated.steps.first(), Some(Step::ProfileProvider { provider: ProfileProvider::Openai, model }) if model == "gpt-test")
        );
        assert!(escalated.reason.contains("rung 2 of 2"));
    }
    let mut missing = config(SETTINGS);
    missing.coverage.ladder = vec![LadderRung {
        provider: LadderProvider::Anthropic,
        model: "legacy".into(),
    }];
    let legacy_app = App::new(missing).expect("legacy ladder should load");
    assert_eq!(
        legacy_app
            .chain_for("auto", &user("100% coverage"))
            .expect("coverage goal should route")
            .steps,
        [Step::Tier {
            tier: Tier::Cloud,
            models: Some(vec!["legacy".into()])
        }]
    );
}

#[tokio::test]
async fn normal_walk_keeps_an_output_limited_answer() {
    let mock = spawn_compat().await;
    mock.set(|behavior| behavior.raw = Some("data: {\"choices\":[{\"delta\":{\"content\":\"truncated\"},\"finish_reason\":null}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n".into()));
    let router = app(&format!(
        "{SETTINGS}{}",
        compat_definition("openrouter", &mock.url, &["first"])
    ));
    let started = router
        .walk(
            vec![Step::OpenRouter {
                model: "first".into(),
            }],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await
        .expect("normal walk should retain a truncated response");
    assert_eq!(started.target.model(), "first");
    assert_eq!(
        events(started).await,
        [
            Event::Text("truncated".into()),
            Event::Done(FinishReason::Length)
        ]
    );
    assert_eq!(mock.seen("/v1/chat/completions")[0]["model"], "first");
}

#[tokio::test]
async fn stream_start_rejects_empty_and_reasoning_only_answers() {
    let mock = spawn_ollama(&["m:latest"], &[]).await;
    mock.set(|behavior| behavior.raw = Some(String::new()));
    let router = app(&ollama_toml(&mock.url, &["m"], false));
    let failed = failure(
        &router,
        vec![tier_step(Tier::Local)],
        &user("hello"),
        &CallOpts::default(),
    )
    .await;
    assert!(
        failed.message().contains("empty response"),
        "{}",
        failed.message()
    );
    assert!(failed.last_error.is_some());
    assert_eq!(mock.count("/api/chat"), 1);
    let reasoning_mock = spawn_ollama(&["m:latest"], &[]).await;
    reasoning_mock.set(|behavior| {
        behavior.raw = Some("{\"message\":{\"thinking\":\"hmm\"},\"done\":false}\n".into())
    });
    let reasoning_router = app(&ollama_toml(&reasoning_mock.url, &["m"], false));
    let started = reasoning_router
        .walk(
            vec![tier_step(Tier::Local)],
            &user("hello"),
            &CallOpts::default(),
        )
        .await
        .expect("a reasoning-only stream starts through the public walk");
    let recorded = events(started).await;
    assert!(recorded.contains(&Event::Reasoning("hmm".into())));
    assert!(!recorded.iter().any(|event| matches!(event, Event::Text(_))));
    assert_eq!(reasoning_mock.count("/api/chat"), 1);
}

#[tokio::test]
async fn stream_start_replays_reasoning_before_the_answer() {
    let mock = spawn_ollama(&["m:latest"], &[]).await;
    mock.set(|behavior| behavior.thinking = Some("hmm".into()));
    let router = app(&ollama_toml(&mock.url, &["m"], false));
    let started = router
        .walk(
            vec![tier_step(Tier::Local)],
            &user("hello"),
            &CallOpts::default(),
        )
        .await
        .expect("reasoning followed by an answer should start");
    assert_eq!(started.first, Event::Reasoning("hmm".into()));
    let recorded = events(started).await;
    let text: String = recorded
        .iter()
        .filter_map(|event| match event {
            Event::Text(part) => Some(part.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "reply from m:latest");
    assert!(recorded.contains(&Event::Done(FinishReason::Stop)));
}

#[tokio::test]
async fn walk_skips_unconfigured_and_disabled_steps() {
    let router = app(SETTINGS);
    let failed = failure(
        &router,
        vec![
            provider_step("missing", "m"),
            Step::OpenRouter { model: "m".into() },
            Step::QuotaOpenaiFallback { model: "m".into() },
            Step::QuotaFallback { model: "m".into() },
            Step::ProfileProvider {
                provider: ProfileProvider::Anthropic,
                model: "m".into(),
            },
            tier_step(Tier::Local),
            tier_step(Tier::Cloud),
        ],
        &Conversation::default(),
        &CallOpts::default(),
    )
    .await;
    assert!(
        failed
            .attempts
            .iter()
            .all(|entry| entry.contains("no primary cloud failure")),
        "{:?}",
        failed.attempts
    );
    let empty = failure(
        &router,
        Vec::new(),
        &Conversation::default(),
        &CallOpts::default(),
    )
    .await;
    assert_eq!(empty.message(), "no backend is configured for this request");
    for kind in ["openai", "openai_compat"] {
        let mock = spawn_compat().await;
        let text = format!(
            r#"{SETTINGS}
[[tiers]]
name = "cloud"
backend = "{kind}"
base_url = "{}/v1"
models = ["m"]
[[provider.definition]]
name = "openai"
backend = "{kind}"
base_url = "{}/v1"
enabled = false
models = [{{ id = "m" }}]
"#,
            compat_root(&mock.url),
            compat_root(&mock.url)
        );
        let disabled = app(&text);
        let rejected = failure(
            &disabled,
            vec![tier_step(Tier::Cloud)],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await;
        assert_eq!(
            rejected.message(),
            "no backend is configured for this request"
        );
        assert_eq!(mock.count("/v1/chat/completions"), 0);
    }
}

#[tokio::test]
async fn provider_only_ollama_and_tier_walk_stop_at_the_first_started_host() {
    for provider_only in [false, true] {
        let first = spawn_ollama(&["m:latest"], &[]).await;
        let later = spawn_ollama(&["m:latest"], &[]).await;
        let mut settings = config(&ollama_toml(&first.url, &["m"], provider_only));
        if provider_only {
            settings.provider.definition[0]
                .hosts
                .push(later.url.clone());
        } else {
            settings.tiers[0].hosts.push(later.url.clone());
        }
        let router = App::new(settings).expect("multiple hosts should configure");
        for step in [tier_step(Tier::Local), provider_step("ollama", "m")] {
            if !provider_only && matches!(step, Step::Provider { .. }) {
                continue;
            }
            let started = router
                .walk(vec![step], &user("hello"), &CallOpts::default())
                .await
                .expect("the first host should start");
            assert_eq!(started.target, ollama_target(&first.url, "m:latest"));
            assert!(
                events(started)
                    .await
                    .contains(&Event::Done(FinishReason::Stop))
            );
        }
        assert_eq!(
            later.count("/api/chat"),
            0,
            "a started first host should stop host traversal"
        );
        assert!(first.count("/api/chat") >= 1);
    }
}

#[tokio::test]
async fn ollama_discovery_and_missing_requested_models_have_distinct_results() {
    let empty = spawn_ollama(&[], &[]).await;
    let empty_app = app(&ollama_toml(&empty.url, &[], false));
    let no_models = failure(
        &empty_app,
        vec![tier_step(Tier::Local)],
        &Conversation::default(),
        &CallOpts::default(),
    )
    .await;
    assert!(
        no_models.message().contains("no installed Ollama models"),
        "{}",
        no_models.message()
    );
    let installed = spawn_ollama(&["found:latest"], &[]).await;
    let discovery = app(&ollama_toml(&installed.url, &[], false));
    let started = discovery
        .walk(
            vec![tier_step(Tier::Local)],
            &user("hello"),
            &CallOpts::default(),
        )
        .await
        .expect("an empty configured list should discover installed models");
    assert_eq!(started.target.model(), "found:latest");
    let missing = failure(
        &discovery,
        vec![Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["absent".into()]),
        }],
        &user("hello"),
        &CallOpts::default(),
    )
    .await;
    assert!(
        missing
            .message()
            .contains("none of [\"absent\"] is pulled on this host"),
        "{}",
        missing.message()
    );
    assert_eq!(installed.count("/api/chat"), 1);
    let mut duplicated = config(&ollama_toml(&installed.url, &[], false));
    duplicated.tiers[0].hosts.push(installed.url.clone());
    let catalog_app = App::new(duplicated).expect("duplicate discovery hosts should configure");
    assert_eq!(
        catalog_app
            .ollama_tags(&installed.url)
            .await
            .expect("tags should load")
            .as_ref(),
        ["found:latest"]
    );
    assert_eq!(
        catalog_app
            .chain_for("cycle", &Conversation::default())
            .expect("cycle should discover cached models")
            .steps,
        [Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["found:latest".into()])
        }]
    );
}

#[tokio::test]
async fn image_and_context_gates_skip_without_chat_requests() {
    let mock = support::spawn_ollama_with_vision(&["plain:latest"], &[], &[], &[]).await;
    let router = app(&ollama_toml(&mock.url, &["plain"], false));
    let mut image = user("describe this");
    image.messages[0].images.push(Image {
        url: "data:image/png;base64,AAAA".into(),
    });
    let image_failure = failure(
        &router,
        vec![tier_step(Tier::Local)],
        &image,
        &CallOpts::default(),
    )
    .await;
    assert!(
        image_failure
            .message()
            .contains("model does not support images")
    );
    let context_failure = failure(
        &router,
        vec![tier_step(Tier::Local)],
        &user("This prompt is longer than one token."),
        &CallOpts {
            num_ctx: Some(1),
            ..CallOpts::default()
        },
    )
    .await;
    assert!(context_failure.message().contains("exceed num_ctx 1"));
    assert_eq!(mock.count("/api/chat"), 0);
    let compat = spawn_compat().await;
    let compat_app = app(&format!(
        "{SETTINGS}{}",
        compat_definition("plain", &compat.url, &["m"])
    ));
    let rejected = failure(
        &compat_app,
        vec![provider_step("plain", "m")],
        &image,
        &CallOpts::default(),
    )
    .await;
    assert!(
        rejected.message().contains("images"),
        "{}",
        rejected.message()
    );
    assert_eq!(compat.count("/v1/chat/completions"), 0);
    mock.set(|behavior| behavior.show_status = Some(500));
    assert!(
        !router
            .ollama_has_capability(&mock.url, "unprobed", "vision")
            .await
    );
}

#[tokio::test]
async fn pinned_walk_resolves_unique_ambiguous_and_missing_endpoints() {
    for duplicate in [false, true] {
        let mock = spawn_compat().await;
        let mut text = format!(
            "{SETTINGS}{}\n[[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\nbase_url = \"{}/v1\"\napi_key = \"mock-key\"\nmodels = [\"m\"]",
            compat_definition("pinned", &mock.url, &["m"]),
            compat_root(&mock.url)
        );
        if duplicate {
            text.push_str(&compat_definition("duplicate", &mock.url, &["m"]));
        }
        let router = app(&text);
        let target = compat_target(&mock.url, "m");
        let started = router
            .walk(
                vec![Step::Pinned(target.clone())],
                &user("hello"),
                &CallOpts::default(),
            )
            .await
            .expect("the pinned endpoint should resolve");
        assert_eq!(started.target, target);
        assert_eq!(mock.count("/v1/chat/completions"), 1);
    }
    let router = app(SETTINGS);
    for quota_fallback in [false, true] {
        let target = Target::Compat {
            tier: Tier::Cloud,
            quota_fallback,
            provider: "missing.invalid".into(),
            model: "m".into(),
        };
        let rejected = failure(
            &router,
            vec![Step::Pinned(target)],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await;
        assert!(rejected.message().contains("no endpoint is configured"));
    }
}

#[tokio::test]
async fn provider_context_participates_in_real_cached_responses() {
    let mock = spawn_ollama(&["m:latest"], &[]).await;
    let text = format!(
        "{}\nnum_ctx = 8192\n[cache]\npath = \"\"",
        ollama_toml(&mock.url, &["m"], true)
    );
    let router = app(&text);
    let conversation = user("repeatable prompt");
    let initial = router
        .walk(
            vec![tier_step(Tier::Local)],
            &conversation,
            &CallOpts::default(),
        )
        .await
        .expect("initial request should start");
    assert!(!initial.cached);
    let expected = events(initial).await;
    let cached = router
        .walk(
            vec![tier_step(Tier::Local)],
            &conversation,
            &CallOpts::default(),
        )
        .await
        .expect("second request should replay");
    assert!(cached.cached, "completed first answer should be cached");
    let replayed = events(cached).await;
    let replayed_text: String = replayed
        .iter()
        .filter_map(|event| match event {
            Event::Text(part) => Some(part.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(replayed_text, "reply from m:latest");
    assert!(expected.contains(&Event::Done(FinishReason::Stop)));
    assert_eq!(mock.count("/api/chat"), 1);
    assert_eq!(mock.seen("/api/chat")[0]["options"]["num_ctx"], 8192);
}

#[tokio::test]
async fn cached_network_state_prevents_the_public_probe() {
    let router = app(&format!(
        "{SETTINGS}{}",
        compat_definition("offline", "http://router-walk.invalid", &["m"])
    ));
    router.health.store_net("router-walk.invalid", false);
    let rejected = failure(
        &router,
        vec![provider_step("offline", "m")],
        &user("hello"),
        &CallOpts::default(),
    )
    .await;
    assert!(
        rejected.message().contains("offline"),
        "{}",
        rejected.message()
    );
    assert!(
        rejected.last_error.is_none(),
        "a cached offline probe skips rather than calls the backend"
    );
}

#[tokio::test]
async fn cycle_http_skips_the_remaining_models_of_an_unavailable_provider() {
    for provider_only in [false, true] {
        let mock = ProbeServer::spawn(&[], &[], StatusCode::SERVICE_UNAVAILABLE, false).await;
        let harness = start(&ollama_toml(&mock.url, &["first", "second"], provider_only)).await;
        let response = harness.chat("cycle", messages(), false).await;
        assert_eq!(response.status, 503, "{}", response.body);
        assert!(
            response
                .body
                .contains("cycle exhausted after one full circle"),
            "{}",
            response.body
        );
        assert!(
            response
                .body
                .contains("provider ollama: skipped after it was unavailable"),
            "{}",
            response.body
        );
        assert_eq!(mock.seen("/api/tags").len(), 1);
        assert!(mock.seen("/api/chat").is_empty());
    }
}

#[tokio::test]
async fn auto_cycle_retries_a_host_after_auto_opens_its_breaker() {
    let mock = spawn_ollama(&["bad:latest"], &[]).await;
    mock.set(|behavior| {
        behavior.model_error_sequences.insert(
            "bad:latest".into(),
            vec![
                (503, "{\"error\":\"auto failure\"}".into()),
                (503, "{\"error\":\"cycle failure\"}".into()),
            ],
        );
    });
    let harness = start(&ollama_toml(&mock.url, &["bad"], false)).await;
    let response = harness.chat("auto:local", messages(), false).await;
    assert_eq!(response.status, 502, "{}", response.body);
    assert!(response.body.contains("auto exhausted all models"));
    assert!(response.body.contains("cycle failure"));
    assert_eq!(
        mock.count("/api/chat"),
        2,
        "cycle must ignore the breaker opened by auto"
    );
}

#[tokio::test]
async fn auto_cycle_success_restarts_auto_and_retains_cycle_on_retry_failure() {
    for retry_fails in [false, true] {
        let mock = spawn_ollama(&["m:latest"], &[]).await;
        mock.set(|behavior| {
            behavior.model_outcome_sequences.insert(
                "m:latest".into(),
                vec![
                    Some((503, "{\"error\":\"initial failure\"}".into())),
                    None,
                    retry_fails.then(|| (503, "{\"error\":\"retry failure\"}".into())),
                ],
            );
        });
        let harness = start(&ollama_toml(&mock.url, &["m"], false)).await;
        let response = harness.chat("auto:local", messages(), false).await;
        assert_eq!(response.status, 200, "{}", response.body);
        assert_eq!(
            response.json()["choices"][0]["message"]["content"],
            "reply from m:latest"
        );
        let reason = response.header("x-ai-router-reason");
        assert!(reason.contains("restarting auto:local"), "{reason}");
        assert_eq!(
            reason.contains("auto:local retry failed; retaining cycle response"),
            retry_fails,
            "{reason}"
        );
        assert_eq!(mock.count("/api/chat"), 3);
    }
}

#[tokio::test]
async fn auto_failure_preserves_skips_when_cycle_cannot_supply_a_backend() {
    // A custom provider feeds auto but never cycle, which only rotates Ollama and OpenRouter.
    let no_cycle_config = format!(
        "{SETTINGS}{}",
        compat_definition("dead", "http://127.0.0.1:1", &["m"])
    );
    let no_cycle = start(&no_cycle_config).await;
    let empty = no_cycle.chat("auto:cloud", messages(), false).await;
    assert_eq!(empty.status, 502, "{}", empty.body);
    assert!(empty.body.contains("auto failed"), "{}", empty.body);
    assert!(
        empty
            .body
            .contains("cycle mode has no enabled configured models"),
        "{}",
        empty.body
    );
    let missing_key = format!("ROUTER_WALK_MISSING_{}", uuid::Uuid::new_v4().simple());
    let text = format!(
        r#"{SETTINGS}
[global]
cycling_models_order = ["cycle-only.model"]
[[provider.definition]]
name = "cycle-only"
backend = "openai_compat"
base_url = "http://127.0.0.1:1/v1"
api_key_env = "{missing_key}"
models = [{{ id = "model" }}]
"#
    );
    let no_key = start(&text).await;
    let skipped = no_key.chat("auto", messages(), false).await;
    assert_eq!(skipped.status, 503, "{}", skipped.body);
    assert!(skipped.body.contains("auto exhausted all models"));
    assert!(skipped.body.contains("no API key"));
}

fn repeated_messages() -> Value {
    json!([
        {"role": "user", "content": "inspect"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a\"}"}}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "result"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a\"}"}}]},
        {"role": "tool", "tool_call_id": "call-2", "content": "result"}
    ])
}

fn pin(harness: &Harness, target: Target) {
    harness.app.sticky.set(user("inspect").thread_key(), target);
}

fn requested_models(mock: &Mock, path: &str) -> Vec<String> {
    mock.seen(path)
        .iter()
        .map(|body| {
            body["model"]
                .as_str()
                .expect("backend requests should name a model")
                .to_owned()
        })
        .collect()
}

/// Discovered Ollama models keep the catalog order, so the loop advances to the model
/// after the active one and wraps to the earlier one when that fails.
#[tokio::test]
async fn sticky_compat_target_without_a_matching_endpoint_uses_safe_https_label() {
    let mock = spawn_compat().await;
    let harness = start(&format!("{SETTINGS}{}", cloud_tier_definition(&mock.url))).await;
    pin(
        &harness,
        Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: "ftp://fallback.invalid/v1".into(),
            model: "active".into(),
        },
    );
    let response = harness
        .chat(
            "auto:cloud",
            json!([
                {"role": "user", "content": "inspect"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call-1", "content": "result"}
            ]),
            false,
        )
        .await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.header("x-ai-router-backend"),
        "ftp://fallback.invalid/v1",
        "the routing header should retain the sticky target's backend identifier"
    );
    let body = response.json();
    let citation = body["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .expect("the response should include its backend citation");
    assert!(
        citation.contains("Provider: https://fallback.invalid/v1"),
        "an unmatched sticky endpoint citation should use the safe HTTPS default: {citation}"
    );
    assert_eq!(mock.count("/v1/chat/completions"), 1);
}

/// A tier target is labelled by its host only; when an enabled provider definition
/// names the same host, the citation takes the scheme from that definition.
#[tokio::test]
async fn tier_target_label_takes_the_scheme_of_the_matching_provider_definition() {
    let mock = spawn_compat().await;
    let host = compat_root(&mock.url)
        .strip_prefix("http://")
        .expect("the mock backend should listen on plain http");
    let config = format!(
        r#"{SETTINGS}{}
[[provider.definition]]
name = "shadow"
backend = "openai_compat"
base_url = "https://{host}/v1"
api_key = "mock-key"
models = [{{ id = "active" }}]
"#,
        cloud_tier_definition(&mock.url)
    );
    let harness = start(&config).await;
    let response = harness.chat("cloud/active", messages(), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.header("x-ai-router-backend"),
        format!("{host}/v1"),
        "the routing header should keep the scheme-less tier label"
    );
    let body = response.json();
    let citation = body["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .expect("the response should include its backend citation");
    assert!(
        citation.contains(&format!("Provider: https://{host}/v1")),
        "the citation should take the https scheme of the shadowing provider definition: {citation}"
    );
    assert_eq!(mock.count("/v1/chat/completions"), 1);
}

#[tokio::test]
async fn empty_cached_answer_is_treated_as_a_miss_by_the_public_walk() {
    let mock = spawn_compat().await;
    let text = format!(
        "{SETTINGS}{}",
        compat_definition("openrouter", &mock.url, &["r"])
    );
    let mut settings = config(&text);
    settings.cache = Some(CacheConfig::default());
    let router = App::new(settings).expect("the router with response caching should initialize");
    let conversation = user("hello");
    let opts = CallOpts::default();
    let target = compat_target(&mock.url, "r");
    let material = json!([
        "chat",
        match &target {
            Target::Compat { provider, .. } => provider,
            Target::Ollama { .. } => unreachable!(),
        },
        target.model(),
        conversation.messages,
        [],
        Option::<u64>::None,
        Option::<bool>::None,
        opts.params.max_tokens,
        opts.params.temperature,
        opts.params.top_p,
        opts.params.stop,
        opts.params.tool_choice,
        opts.params.parallel_tool_calls,
        opts.effort
    ]);
    router
        .cache
        .as_ref()
        .expect("the configured response cache should be available")
        .put(Key::of(&material), &Vec::<Event>::new());
    let started = router
        .walk(
            vec![Step::OpenRouter { model: "r".into() }],
            &conversation,
            &opts,
        )
        .await
        .expect("an empty cached record should fall through to the backend");
    assert_eq!(started.target.model(), "r");
    assert_eq!(mock.count("/v1/chat/completions"), 1);
    assert!(
        events(started)
            .await
            .iter()
            .any(|event| matches!(event, Event::Text(_)))
    );
}

#[tokio::test]
async fn repeated_loop_advances_and_wraps_discovered_ollama_models() {
    for provider_only in [false, true] {
        let mock = spawn_ollama(&["before:latest", "active:latest", "after:latest"], &[]).await;
        mock.set(|behavior| {
            behavior.model_errors.insert(
                "after:latest".into(),
                (400, "{\"error\":\"bad model\"}".into()),
            );
        });
        let harness = start(&ollama_toml(&mock.url, &[], provider_only)).await;
        pin(&harness, ollama_target(&mock.url, "active:latest"));
        let response = harness.chat("auto:local", repeated_messages(), false).await;
        assert_eq!(response.status, 200, "{}", response.body);
        assert_eq!(response.json()["model"], "before:latest");
        assert!(
            response
                .header("x-ai-router-reason")
                .starts_with("loop-of-death detected; advancing")
        );
        assert_eq!(
            requested_models(&mock, "/api/chat"),
            ["after:latest", "before:latest"]
        );
    }
}

/// Asserts that a loop-of-death continuation was answered by exactly one request to a
/// model other than `active`.
fn assert_advanced_past_active(response: &support::Resp, requested: &[String], active: &str) {
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response
            .header("x-ai-router-reason")
            .starts_with("loop-of-death detected; advancing")
    );
    assert_eq!(requested.len(), 1, "{requested:?}");
    assert_ne!(requested[0], active, "the active model must not be retried");
    assert_eq!(response.json()["model"], requested[0]);
}

/// Configured models are shuffled into individual auto steps; whatever the order, the
/// first model tried is never the active one.
#[tokio::test]
async fn repeated_loop_skips_the_active_configured_ollama_model() {
    for provider_only in [false, true] {
        let mock = spawn_ollama(&["before:latest", "active:latest", "after:latest"], &[]).await;
        let harness = start(&ollama_toml(
            &mock.url,
            &["before", "active", "after"],
            provider_only,
        ))
        .await;
        pin(&harness, ollama_target(&mock.url, "active:latest"));
        let response = harness.chat("auto:local", repeated_messages(), false).await;
        assert_advanced_past_active(
            &response,
            &requested_models(&mock, "/api/chat"),
            "active:latest",
        );
    }
}

#[tokio::test]
async fn repeated_loop_rejects_missing_active_models_and_exhausted_chains() {
    for (installed, active) in [
        (vec!["only:latest"], "only:latest"),
        (vec!["other:latest"], "missing:latest"),
    ] {
        let mock = spawn_ollama(&installed, &[]).await;
        let harness = start(&ollama_toml(&mock.url, &[], false)).await;
        pin(&harness, ollama_target(&mock.url, active));
        let response = harness.chat("auto:local", repeated_messages(), false).await;
        assert_eq!(response.status, 503, "{}", response.body);
        assert!(
            response.body.contains(
                "repeated tool-call loop detected; no later configured model is available"
            )
        );
        assert_eq!(mock.count("/api/chat"), 0);
    }
    let dead = support::dead_url().await;
    let harness = start(&ollama_toml(&dead, &[], false)).await;
    pin(&harness, ollama_target(&dead, "missing"));
    let response = harness.chat("auto:local", repeated_messages(), false).await;
    assert_eq!(response.status, 503);
    assert!(response.body.contains("no later configured model"));
}

fn cloud_tier_definition(host: &str) -> String {
    format!(
        "\n[[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\nbase_url = \"{}/v1\"\napi_key = \"mock-key\"\nmodels = [\"before\", \"active\", \"after\"]\n",
        compat_root(host)
    )
}

/// The active model is recognised whether it came from an OpenRouter step, a generic
/// provider step or a cloud tier step, and is never the one retried.
#[tokio::test]
async fn repeated_loop_matches_openrouter_generic_provider_and_cloud_tier_targets() {
    for kind in ["openrouter", "custom", "tier"] {
        let mock = spawn_compat().await;
        let definition = if kind == "tier" {
            cloud_tier_definition(&mock.url)
        } else {
            compat_definition(kind, &mock.url, &["before", "active", "after"])
        };
        let harness = start(&format!("{SETTINGS}{definition}")).await;
        pin(&harness, compat_target(&mock.url, "active"));
        let response = harness.chat("auto:cloud", repeated_messages(), false).await;
        assert_advanced_past_active(
            &response,
            &requested_models(&mock, "/v1/chat/completions"),
            "active",
        );
    }
}

/// When no tier model passes the allowlist the auto step carries no model list, so the
/// loop advances through the configured tier models instead; all of them being denied,
/// the advanced chain is non-empty yet nothing is called.
#[tokio::test]
async fn repeated_loop_advances_through_configured_tier_models_when_the_step_lists_none() {
    let mock = spawn_compat().await;
    let text = format!(
        "{SETTINGS}{}[global]\ndeny_models = [\"before\", \"active\", \"after\"]\n",
        cloud_tier_definition(&mock.url)
    );
    let harness = start(&text).await;
    pin(&harness, compat_target(&mock.url, "active"));
    let response = harness.chat("auto:cloud", repeated_messages(), false).await;
    assert_eq!(response.status, 503, "{}", response.body);
    assert!(
        !response.body.contains("no later configured model"),
        "{}",
        response.body
    );
    assert_eq!(mock.count("/v1/chat/completions"), 0);
}

#[tokio::test]
async fn cycle_http_rotates_during_repeated_tool_loops_instead_of_pinning() {
    let mock = spawn_ollama(&["first:latest", "active:latest", "last:latest"], &[]).await;
    let harness = start(&ollama_toml(&mock.url, &["first", "active", "last"], true)).await;
    pin(&harness, ollama_target(&mock.url, "active:latest"));
    for expected in ["first:latest", "active:latest", "last:latest"] {
        let response = harness.chat("cycle", repeated_messages(), false).await;
        assert_eq!(response.status, 200, "{}", response.body);
        assert_eq!(response.json()["model"], expected);
        assert!(
            response
                .header("x-ai-router-reason")
                .starts_with("cycle: round-robin")
        );
    }
    assert_eq!(
        requested_models(&mock, "/api/chat"),
        ["first:latest", "active:latest", "last:latest"]
    );
}

// This backend models endpoints not configurable in unit_support: loaded models,
// catalog failures, and a response that thinks forever without yielding an answer.
struct ProbeState {
    installed: Mutex<Vec<String>>,
    loaded: Vec<String>,
    tags_status: StatusCode,
    stall: bool,
    requests: Mutex<Vec<(String, Value)>>,
}

struct ProbeServer {
    url: String,
    state: Arc<ProbeState>,
    task: tokio::task::JoinHandle<()>,
}

impl ProbeServer {
    async fn spawn(
        installed: &[&str],
        loaded: &[&str],
        tags_status: StatusCode,
        stall: bool,
    ) -> Self {
        let state = Arc::new(ProbeState {
            installed: Mutex::new(installed.iter().map(|name| (*name).to_owned()).collect()),
            loaded: loaded.iter().map(|name| (*name).to_owned()).collect(),
            tags_status,
            stall,
            requests: Mutex::new(Vec::new()),
        });
        let service = Router::new()
            .fallback(probe_request)
            .with_state(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("the probe server should bind");
        let address = listener
            .local_addr()
            .expect("the probe server should have an address");
        let task = tokio::spawn(async move {
            axum::serve(listener, service)
                .await
                .expect("the probe server should serve until cancelled");
        });
        Self {
            url: format!("http://{address}"),
            state,
            task,
        }
    }

    fn set_installed(&self, installed: &[&str]) {
        *self
            .state
            .installed
            .lock()
            .expect("installed model list should not be poisoned") =
            installed.iter().map(|name| (*name).to_owned()).collect();
    }

    fn seen(&self, path: &str) -> Vec<Value> {
        self.state
            .requests
            .lock()
            .expect("request recording should not be poisoned")
            .iter()
            .filter(|(uri, _)| uri == path)
            .map(|(_, body)| body.clone())
            .collect()
    }

    async fn stop(self) {
        self.task.abort();
        assert!(
            self.task
                .await
                .expect_err("the stopped probe task should be cancelled")
                .is_cancelled()
        );
    }
}

async fn probe_request(State(state): State<Arc<ProbeState>>, request: Request) -> Response {
    let path = request.uri().path().to_owned();
    let bytes = to_bytes(request.into_body(), 1024 * 1024)
        .await
        .expect("the probe request should fit its limit");
    let body = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).expect("the router should send JSON")
    };
    state
        .requests
        .lock()
        .expect("request recording should not be poisoned")
        .push((path.clone(), body));
    match path.as_str() {
        "/api/tags" => {
            let installed = state
                .installed
                .lock()
                .expect("installed model list should not be poisoned");
            (
                state.tags_status,
                Json(json!({"models": installed.iter().map(|name| json!({"name": name})).collect::<Vec<_>>()})),
            )
                .into_response()
        },
        "/api/ps" => Json(json!({"models": state.loaded.iter().map(|name| json!({"name": name})).collect::<Vec<_>>()})).into_response(),
        "/api/show" => Json(json!({"capabilities": ["completion", "thinking"]})).into_response(),
        "/api/generate" => Json(json!({"response": "", "done": true})).into_response(),
        "/api/chat" if state.stall => {
            let stream = futures_util::stream::once(async { Ok::<_, std::io::Error>("{\"message\":{\"thinking\":\"hmm\"},\"done\":false}\n") }).chain(futures_util::stream::pending());
            ([("content-type", "application/x-ndjson")], Body::from_stream(stream)).into_response()
        }
        _ => (StatusCode::NOT_FOUND, "unexpected request").into_response(),
    }
}

#[tokio::test]
async fn reasoning_without_an_answer_times_out_through_walk() {
    let mock = ProbeServer::spawn(&["m:latest"], &[], StatusCode::OK, true).await;
    let mut settings = config(&ollama_toml(&mock.url, &["m"], false));
    settings.router.first_event_timeout_seconds = 1;
    let router = App::new(settings).expect("a short startup deadline should configure");
    let rejected = failure(
        &router,
        vec![tier_step(Tier::Local)],
        &user("hello"),
        &CallOpts::default(),
    )
    .await;
    assert!(
        matches!(
            rejected.last_error,
            Some(ai_router::backends::BackendError::Timeout(_))
        ),
        "{:?}",
        rejected.last_error
    );
    assert_eq!(mock.seen("/api/chat").len(), 1);
    mock.stop().await;
}

#[tokio::test]
async fn background_catalog_persists_and_skips_an_already_loaded_model() {
    let mock = ProbeServer::spawn(&["m:latest"], &["m"], StatusCode::OK, false).await;
    let settings = config(&ollama_toml(&mock.url, &["m"], true));
    let restored_settings = settings.clone();
    let router = Arc::new(App::new(settings).expect("background config should load"));
    Arc::clone(&router).run_ollama_background().await;
    assert_eq!(mock.seen("/api/tags").len(), 1);
    assert_eq!(mock.seen("/api/ps").len(), 1);
    assert!(
        mock.seen("/api/generate").is_empty(),
        "an already loaded model should not be warmed again"
    );
    assert_eq!(mock.seen("/api/show")[0]["model"], "m:latest");
    drop(router);
    let restored = App::new(restored_settings).expect("the persistent catalog should reopen");
    assert_eq!(
        restored
            .ollama_tags(&mock.url)
            .await
            .expect("persisted names should load")
            .as_ref(),
        ["m:latest"]
    );
    assert_eq!(
        mock.seen("/api/tags").len(),
        1,
        "restoring tags should not probe the server again"
    );
    mock.stop().await;
}

#[tokio::test]
async fn background_handles_no_hosts_disabled_ollama_and_catalog_failures() {
    Arc::new(app(SETTINGS)).run_ollama_background().await;
    let mock =
        ProbeServer::spawn(&["m:latest"], &[], StatusCode::INTERNAL_SERVER_ERROR, false).await;
    let mut disabled = config(&ollama_toml(&mock.url, &["m"], true));
    disabled.provider.definition[0].enabled = false;
    Arc::new(App::new(disabled).expect("disabled provider should configure"))
        .run_ollama_background()
        .await;
    assert!(mock.seen("/api/tags").is_empty());
    Arc::new(app(&ollama_toml(&mock.url, &[], true)))
        .run_ollama_background()
        .await;
    assert_eq!(mock.seen("/api/tags").len(), 1);
    assert!(mock.seen("/api/show").is_empty());
    assert!(mock.seen("/api/generate").is_empty());
    mock.stop().await;
}

#[tokio::test]
async fn background_warms_only_the_first_allowed_installed_model() {
    for (configured, expected) in [
        (vec![], Some("first:latest")),
        (vec!["missing", "second", "first"], Some("second:latest")),
        (vec!["missing"], None),
    ] {
        let mock = ProbeServer::spawn(
            &["first:latest", "second:latest"],
            &[],
            StatusCode::OK,
            false,
        )
        .await;
        Arc::new(app(&ollama_toml(&mock.url, &configured, false)))
            .run_ollama_background()
            .await;
        let warmed = mock.seen("/api/generate");
        match expected {
            Some(model) => {
                assert_eq!(warmed.len(), 1);
                assert_eq!(warmed[0]["model"], model);
                assert_eq!(warmed[0]["keep_alive"], "30m");
            }
            None => assert!(warmed.is_empty(), "no configured model is installed"),
        }
        assert_eq!(
            mock.seen("/api/show").len(),
            2,
            "capability probes include every installed model"
        );
        mock.stop().await;
    }
    let empty = ProbeServer::spawn(&[], &[], StatusCode::OK, false).await;
    Arc::new(app(&ollama_toml(&empty.url, &[], false)))
        .run_ollama_background()
        .await;
    assert!(empty.seen("/api/ps").is_empty());
    assert!(empty.seen("/api/show").is_empty());
    empty.stop().await;
}

#[tokio::test]
async fn background_host_precedence_and_cycle_models_control_warmup() {
    for cycle_override in [false, true] {
        let primary = ProbeServer::spawn(
            &["provider:latest", "tier:latest", "cycle:latest"],
            &[],
            StatusCode::OK,
            false,
        )
        .await;
        let remote = ProbeServer::spawn(
            &["provider:latest", "tier:latest", "cycle:latest"],
            &[],
            StatusCode::OK,
            false,
        )
        .await;
        let mut text = format!(
            r#"{}
[[tiers]]
name = "local"
backend = "ollama"
hosts = []
models = ["tier"]
[[tiers]]
name = "remote"
backend = "ollama"
hosts = [{:?}]
models = []
"#,
            ollama_toml(&primary.url, &["provider", "tier", "cycle"], true),
            remote.url
        );
        if cycle_override {
            text.push_str("\n[global]\ncycling_models_order = [\"ollama.cycle\"]\n");
        }
        Arc::new(app(&text)).run_ollama_background().await;
        assert_eq!(
            primary.seen("/api/tags").len(),
            1,
            "duplicate tier/provider hosts should be refreshed once"
        );
        assert_eq!(
            primary.seen("/api/generate")[0]["model"],
            if cycle_override {
                "cycle:latest"
            } else {
                "tier:latest"
            }
        );
        assert_eq!(
            remote.seen("/api/generate")[0]["model"],
            if cycle_override {
                "cycle:latest"
            } else {
                "provider:latest"
            }
        );
        primary.stop().await;
        remote.stop().await;
    }
}

#[tokio::test]
async fn periodic_unchanged_catalog_refresh_does_not_warm_again() {
    let mock = ProbeServer::spawn(&["m:latest"], &[], StatusCode::OK, false).await;
    let mut settings = config(&ollama_toml(&mock.url, &["m"], true));
    settings.router.ollama_catalog_refresh_seconds = 1;
    let router = Arc::new(App::new(settings).expect("periodic refresh should configure"));
    let task = tokio::spawn(Arc::clone(&router).run_ollama_background());
    tokio::time::timeout(Duration::from_secs(5), async {
        while mock.seen("/api/tags").len() < 2 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the catalog refresh interval should tick");
    task.abort();
    assert!(
        task.await
            .expect_err("the background loop should be cancelled")
            .is_cancelled()
    );
    assert_eq!(
        mock.seen("/api/generate").len(),
        1,
        "unchanged periodic snapshots should not warm again"
    );
    assert_eq!(
        router
            .ollama_tags(&mock.url)
            .await
            .expect("refreshed names should remain cached")
            .as_ref(),
        ["m:latest"]
    );
    mock.stop().await;
}

#[tokio::test]
async fn catalog_refresh_covers_empty_duplicate_host_and_changed_background_snapshot() {
    let mock = ProbeServer::spawn(&["m:latest"], &[], StatusCode::OK, false).await;
    let text = format!(
        "{}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [{:?}]\nmodels = []\n",
        ollama_toml(&mock.url, &[], true),
        mock.url
    );
    let mut settings = config(&text);
    settings.router.ollama_catalog_refresh_seconds = 1;
    let router = Arc::new(App::new(settings).expect("duplicate-host config should initialize"));
    let _ = router
        .ollama_catalog
        .update(
            &mock.url,
            vec![OllamaModelInfo {
                name: "m:latest".into(),
                digest: String::new(),
                size: 0,
            }],
        )
        .await;
    let task = tokio::spawn(Arc::clone(&router).run_ollama_background());
    tokio::time::timeout(Duration::from_secs(3), async {
        while mock.seen("/api/tags").is_empty() || mock.seen("/api/generate").is_empty() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("startup unchanged catalog should be checked and warmed");
    mock.set_installed(&["n:latest"]);
    tokio::time::timeout(Duration::from_secs(4), async {
        while mock.seen("/api/tags").len() < 2 || mock.seen("/api/generate").len() < 2 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("changed background catalog should refresh and warm the new model");
    task.abort();
    assert!(
        task.await
            .expect_err("background catalog task should be cancelled")
            .is_cancelled()
    );
    let warmed = mock.seen("/api/generate");
    assert_eq!(warmed[0]["model"], "m:latest");
    assert_eq!(warmed[1]["model"], "n:latest");
    mock.stop().await;
}

#[tokio::test]
async fn loop_advancement_compares_legacy_quota_fallback_steps() {
    let cloud = spawn_compat().await;
    let openai_fallback = spawn_compat().await;
    let quota_fallback = spawn_compat().await;
    let text = format!(
        "{SETTINGS}{}\n[cloud.openai_fallback]\nbase_url = \"{}/v1\"\napi_key = \"key\"\nmodels = [\"gpt-6-luna\"]\n[cloud.quota_fallback]\nbackend = \"anthropic\"\nbase_url = \"{}/v1\"\napi_key = \"key\"\nmodels = [\"claude\"]\n",
        cloud_tier_definition(&cloud.url),
        compat_root(&openai_fallback.url),
        compat_root(&quota_fallback.url)
    );
    for active in [
        Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: true,
            provider: format!(
                "{}/v1",
                compat_root(&openai_fallback.url).trim_start_matches("http://")
            ),
            model: "gpt-6-luna".into(),
        },
        Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: true,
            provider: "anthropic".into(),
            model: "claude".into(),
        },
    ] {
        let harness = start(&text).await;
        pin(&harness, active);
        let response = harness.chat("auto:cloud", repeated_messages(), false).await;
        assert_eq!(response.status, 200, "{}", response.body);
        assert!(
            response
                .header("x-ai-router-reason")
                .starts_with("loop-of-death detected; advancing")
        );
    }
    assert_eq!(cloud.count("/v1/chat/completions"), 2);
    assert!(openai_fallback.seen("/v1/chat/completions").is_empty());
    assert!(quota_fallback.seen("/v1/chat/completions").is_empty());
}

#[tokio::test]
async fn auto_retries_profile_provider_stage_after_selecting_legacy_openai_fallback() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        behavior.model_error_sequences.insert(
            "gpt-6-luna".into(),
            vec![(400, "{\"error\":\"first stage failure\"}".into())],
        );
    });
    let text = format!(
        r#"{SETTINGS}
[[provider.definition]]
name = "ollama"
backend = "ollama"
hosts = ["http://127.0.0.1:1"]
models = []
[cloud.openai_fallback]
base_url = "{}/v1"
api_key = "key"
models = ["gpt-6-luna"]
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "main"
  provider = "openai"
  model = "gpt-6-luna"
  prompt = "passthrough"
"#,
        compat_root(&mock.url)
    );
    let harness = start(&text).await;
    let response = harness
        .chat(
            "auto",
            json!([{"role":"user","content":"Write a function in Rust that adds two numbers"}]),
            false,
        )
        .await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("recovered after auto selected a profile-stage model"),
        "{}",
        response.header("x-ai-router-reason")
    );
    assert_eq!(mock.seen("/v1/chat/completions").len(), 3);
}

#[tokio::test]
async fn cycle_fallback_deduplicates_repeated_local_models() {
    let mock = spawn_compat().await;
    let text = format!(
        "{SETTINGS}\n[[provider.definition]]\nname = \"ollama\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:1\"]\nmodels = [{{ id = \"m\" }}]\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nmodels = [\"m\", \"m\"]\n{}\n[global]\ncycling_models_order = [\"custom.c\"]\n",
        compat_definition("custom", &mock.url, &["c"])
    );
    let decision = app(&text)
        .chain_for("cycle", &user("hello"))
        .expect("the custom provider selector should resolve");
    assert_eq!(
        decision.steps,
        [
            provider_step("custom", "c"),
            Step::Tier {
                tier: Tier::Local,
                models: Some(vec!["m".into()]),
            },
        ],
        "the local fallback should contain one copy of each duplicate model"
    );
}

#[tokio::test]
async fn auto_profile_tier_stage_matches_its_selected_compat_target() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        behavior.model_error_sequences.insert(
            "gpt-6-luna".into(),
            vec![(400, "{\"error\":\"first stage failure\"}".into())],
        );
    });
    let text = format!(
        r#"{SETTINGS}
[[tiers]]
name = "cloud"
backend = "openai_compat"
base_url = "{}/v1"
api_key = "key"
models = ["gpt-6-luna"]
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "main"
  tier = "cloud"
  model = "gpt-6-luna"
  prompt = "passthrough"
"#,
        compat_root(&mock.url)
    );
    let harness = start(&text).await;
    let response = harness
        .chat(
            "auto",
            json!([{"role":"user","content":"Write a function in Rust that adds two numbers"}]),
            false,
        )
        .await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.header("x-ai-router-profile"), "rust");
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("recovered after auto selected a profile-stage model"),
        "the auto-selected tier target should match the profile stage"
    );
    assert_eq!(mock.count("/v1/chat/completions"), 3);
}

#[tokio::test]
async fn cycle_deduplicates_steps_discovers_provider_hosts_and_walks_compat_endpoints() {
    let ollama = ProbeServer::spawn(&["m:latest"], &[], StatusCode::OK, false).await;
    let text = format!(
        "{}\n[global]\ncycling_models_order = [\"ollama.m\"]\n",
        ollama_toml(&ollama.url, &["m"], true)
    );
    let configured = app(&text);
    let decision = configured
        .chain_for("cycle", &user("hello"))
        .expect("configured cycle should resolve");
    assert_eq!(
        decision.steps,
        [Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["m".into()])
        }],
        "the fallback pass should not duplicate an already preferred local step"
    );

    let provider_only_text = ollama_toml(&ollama.url, &[], true);
    let provider_only = app(&provider_only_text);
    provider_only
        .health
        .store_tags(&ollama.url, Ok(vec!["discovered:latest".into()].into()));
    let discovered = provider_only
        .chain_for("cycle", &user("hello"))
        .expect("provider-only cycle should use cached installed models");
    assert!(discovered.steps.contains(&Step::Tier {
        tier: Tier::Local,
        models: Some(vec!["discovered:latest".into()])
    }));

    let compat = spawn_compat().await;
    let compat_text = format!(
        "{SETTINGS}\n[[provider.definition]]\nname = \"ollama\"\nbackend = \"ollama\"\nhosts = [{:?}]\nmodels = []\n[[tiers]]\nname = \"local\"\nbackend = \"openai_compat\"\nbase_url = \"{}/v1\"\napi_key = \"test\"\nmodels = [\"m\"]\n",
        ollama.url,
        compat_root(&compat.url)
    );
    let compat_harness = start(&compat_text).await;
    let compat_response = compat_harness.chat("cycle", messages(), false).await;
    assert_eq!(compat_response.status, 200, "{}", compat_response.body);
    assert_eq!(compat.seen("/v1/chat/completions").len(), 1);

    let openrouter = spawn_compat().await;
    let openrouter_harness = start(&format!(
        "{SETTINGS}{}",
        compat_definition("openrouter", &openrouter.url, &["r"])
    ))
    .await;
    let openrouter_response = openrouter_harness.chat("cycle", messages(), false).await;
    assert_eq!(
        openrouter_response.status, 200,
        "{}",
        openrouter_response.body
    );
    assert_eq!(openrouter.seen("/v1/chat/completions").len(), 1);
    ollama.stop().await;
}
