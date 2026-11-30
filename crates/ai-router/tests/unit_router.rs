#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::router`, exercising the public API.

use ai_router::backends::BackendError;
use ai_router::config::{
    BackendKind, Config, Dialect, ModelDefinition, ProfileProvider, ProviderDefinition,
};
use ai_router::ir::{Conversation, Message, Role, ToolDef};
use ai_router::openai::Event;
use ai_router::router::*;
use futures_util::StreamExt;
use router_shared::Tier;
use serde_json::{Value, json};

#[path = "unit_support.rs"]
mod unit_support;
use std::sync::Arc;
use std::time::Duration;

const EXAMPLE: &str = include_str!("../../../config.example.toml");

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
    let mut c = Config::from_toml_str(&text).expect("test setup failed");
    c.provider = Default::default();
    c.global.cycling_models_order.clear();
    c.cache
        .as_mut()
        .expect("the example has a [cache]")
        .path
        .clear();
    c
}

async fn chat_payload(app: &Arc<App>, body: Value) -> unit_support::Resp {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("router listener should bind");
    let address = listener
        .local_addr()
        .expect("listener should have an address");
    let router = ai_router::server::build_router(Arc::clone(app));
    let (shutdown, stopped) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async { stopped.await.expect("shutdown should be signalled") })
            .await
            .expect("router should serve the request");
    });
    let harness = unit_support::Harness {
        base: format!("http://{address}"),
        app: Arc::clone(app),
        client: reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .build()
            .expect("HTTP client should build"),
    };
    let response = harness.post("/v1/chat/completions", body).await;
    drop(harness);
    shutdown.send(()).expect("router should still be running");
    task.await.expect("router task should finish");
    response
}

async fn chat(app: &Arc<App>, model: &str, messages: Value) -> unit_support::Resp {
    chat_payload(
        app,
        json!({"model": model, "messages": messages, "stream": false}),
    )
    .await
}

fn user_message() -> Value {
    json!([{"role": "user", "content": "hello"}])
}

async fn failed_walk(app: &App, steps: Vec<Step>) -> RouteFailure {
    match app
        .walk(steps, &Conversation::default(), &CallOpts::default())
        .await
    {
        Err(failure) => failure,
        Ok(_) => panic!("the configured candidates should not serve a response"),
    }
}

async fn successful_walk(app: &App, steps: Vec<Step>) -> (Target, Vec<Event>) {
    let started = app
        .walk(steps, &Conversation::default(), &CallOpts::default())
        .await
        .expect("a mock backend should serve the configured candidate");
    let target = started.target.clone();
    let mut events = vec![started.first];
    events.extend(
        started
            .rest
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .filter_map(Result::ok),
    );
    (target, events)
}

#[tokio::test]
async fn display_backend_labels_include_the_endpoint_scheme() {
    let backend = unit_support::spawn_compat().await;
    let mut config = cfg();
    let provider = provider_mut(
        &mut config,
        "custom-http",
        BackendKind::OpenaiCompat,
        &backend.url,
    );
    provider.api_key = Some("test-key".into());
    provider.models = vec![model_definition("model")];
    let app = Arc::new(App::new(config).expect("app should initialize"));
    let response = chat(&app, "custom-http.model", user_message()).await;
    assert_eq!(response.status, 200, "{}", response.body);
    let body = response.json();
    let citation = body["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .expect("provider citation should be present");
    assert!(
        citation.contains(&format!("Provider: {}", backend.url)),
        "{citation}"
    );
    assert!(citation.contains("Model: model"), "{citation}");

    let ollama = unit_support::spawn_ollama(&["model:latest"], &[]).await;
    let local = Arc::new(
        App::new(ollama_config(&ollama.url, r#"["model"]"#, None, false))
            .expect("local app should initialize"),
    );
    cache_ollama_state(&local, &ollama.url, &["model:latest"]);
    let local_response = chat(&local, "local/model", user_message()).await;
    assert_eq!(local_response.status, 200, "{}", local_response.body);
    let local_body = local_response.json();
    let local_citation = local_body["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .expect("Ollama citation should be present");
    assert!(
        local_citation.contains(&format!("Provider: ollama@{}", ollama.url)),
        "{local_citation}"
    );
}

fn model_definition(id: &str) -> ModelDefinition {
    ModelDefinition {
        id: id.to_owned(),
        alias: None,
        support_image: false,
    }
}

/// Find or create a `[[provider.definition]]` entry, for tests that flip
/// enable switches, priorities or whitelists.
fn provider_mut<'a>(
    c: &'a mut Config,
    name: &str,
    backend: BackendKind,
    base_url: &str,
) -> &'a mut ProviderDefinition {
    let definitions = &mut c.provider.definition;
    if let Some(pos) = definitions.iter().position(|d| d.name == name) {
        &mut definitions[pos]
    } else {
        definitions.push(ProviderDefinition {
            name: name.to_owned(),
            enabled: true,
            priority: 100,
            backend,
            base_url: (!base_url.is_empty()).then(|| base_url.to_owned()),
            api_key_env: None,
            api_key: None,
            hosts: Vec::new(),
            models: Vec::new(),

            num_ctx: None,
            keep_alive: None,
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
) -> &'a mut ProviderDefinition {
    let def = provider_mut(
        c,
        "openrouter",
        BackendKind::OpenaiCompat,
        "https://openrouter.ai/api/v1",
    );
    def.api_key_env = Some("OPENROUTER_API_KEY".into());
    def.priority = priority;
    def.models = models.iter().map(|id| model_definition(id)).collect();
    def
}

fn mock_http(
    responses: Vec<(u16, &'static str, String)>,
) -> (String, std::thread::JoinHandle<Vec<(String, Value)>>) {
    use std::io::{BufRead, BufReader, Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let address = listener.local_addr().expect("test setup failed");
    let server = std::thread::spawn(move || {
        let mut requests = Vec::new();
        for (status, content_type, response_body) in responses {
            let (mut stream, _) = listener.accept().expect("test setup failed");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("test setup failed");
            let mut reader = BufReader::new(&mut stream);
            let mut headers = String::new();
            while !headers.ends_with("\r\n\r\n") {
                reader.read_line(&mut headers).expect("test setup failed");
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
            reader
                .read_exact(&mut body_bytes)
                .expect("test setup failed");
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
                .expect("test setup failed");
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
    let mut config = Config::from_toml_str(&text).expect("test setup failed");
    config.router.ollama_catalog_path = std::env::temp_dir()
        .join(format!(
            "ai-router-ollama-catalog-{}.json",
            uuid::Uuid::new_v4()
        ))
        .to_string_lossy()
        .into_owned();
    config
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
fn quota_fallback_order_uses_the_compatible_host_priority() {
    let mut config = cfg();
    let fallback = config
        .cloud
        .as_mut()
        .expect("cloud is configured")
        .quota_fallback
        .as_mut()
        .expect("quota fallback is configured");
    fallback.backend = BackendKind::OpenaiCompat;
    fallback.dialect = Dialect::Generic;
    fallback.base_url = "https://api.cortecs.ai/v1".into();
    provider_mut(
        &mut config,
        "cortecs",
        BackendKind::OpenaiCompat,
        "https://api.cortecs.ai/v1",
    )
    .priority = 1;
    let preferred_first = (0..256)
        .filter(|_| {
            let steps = auto_chain(&config, Tier::Cloud, Restrict::None);
            matches!(
                steps.iter().find(|step| matches!(
                    step,
                    Step::QuotaFallback { .. } | Step::QuotaOpenaiFallback { .. }
                )),
                Some(Step::QuotaFallback { .. })
            )
        })
        .count();
    assert!(
        preferred_first > 230,
        "the lower host priority should lead the fallback group; got {preferred_first}/256"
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
        (BackendKind::Openai, "z-ai/glm-flash-latest"),
    ] {
        let (base, server) = mock_http(vec![(200, "text/event-stream", response.into())]);
        let mut config = cfg();
        let cloud = config
            .tiers
            .iter_mut()
            .find(|tier| tier.name == Tier::Cloud)
            .expect("test setup failed");
        cloud.backend = backend;
        cloud.base_url = Some(format!("{base}/v1"));
        cloud.api_key = Some("test-key".into());
        cloud.api_key_env = None;
        cloud.models = vec![model.into()];
        let app = App::new(config).expect("test setup failed");
        let conversation = Conversation {
            tools: vec![ToolDef {
                name: "test-tool".into(),
                description: None,
                parameters: None,
            }],
            ..Conversation::default()
        };
        let started = app
            .walk(
                vec![Step::Tier {
                    tier: Tier::Cloud,
                    models: Some(vec![model.into()]),
                }],
                &conversation,
                &CallOpts {
                    with_tools: model.contains("glm-flash"),
                    ..CallOpts::default()
                },
            )
            .await
            .expect("the selected native adapter should start");
        assert_eq!(started.target.model(), model);
        assert!(matches!(&started.first, Event::Text(text) if text == "ok"));
        let requests = server.join().expect("test setup failed");
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].0, "/v1/chat/completions");
        assert_eq!(requests[0].1["model"], model);
        assert_eq!(
            requests[0].1.get("tools").is_some(),
            model.contains("glm-flash"),
            "only the tool-capable GLM Flash request should include tools"
        );
    }
}

#[tokio::test]
async fn tier_provider_host_and_whitelist_gates_return_no_candidates() {
    let host = "http://127.0.0.1:1";
    let mut config = ollama_config(host, r#"["blocked"]"#, None, true);
    let cloud = config
        .tiers
        .iter_mut()
        .find(|tier| tier.name == Tier::Cloud)
        .expect("cloud tier is configured");
    cloud.api_key = Some("test-key".into());
    provider_mut(
        &mut config,
        "openai_compat",
        BackendKind::OpenaiCompat,
        &format!("{host}/v1"),
    )
    .enabled = false;
    let disabled = App::new(config.clone()).expect("disabled config should initialize");
    let disabled_failure = failed_walk(
        &disabled,
        vec![Step::Tier {
            tier: Tier::Cloud,
            models: None,
        }],
    )
    .await;
    assert!(
        disabled_failure.attempts.is_empty(),
        "disabled provider should yield no candidates"
    );
    assert_eq!(
        disabled_failure.message(),
        "no backend is configured for this request"
    );

    provider_mut(
        &mut config,
        "openai_compat",
        BackendKind::OpenaiCompat,
        &format!("{host}/v1"),
    )
    .enabled = true;
    provider_mut(
        &mut config,
        "openai_compat",
        BackendKind::OpenaiCompat,
        &format!("{host}/v1"),
    )
    .models = vec![model_definition("allowed-only")];
    let whitelist = App::new(config).expect("whitelist config should initialize");
    let whitelist_failure = failed_walk(
        &whitelist,
        vec![Step::Tier {
            tier: Tier::Cloud,
            models: None,
        }],
    )
    .await;
    assert!(
        whitelist_failure.attempts.is_empty(),
        "whitelist mismatch should yield no candidates"
    );

    let mut cortecs_config = cfg();
    let cortecs_cloud = cortecs_config
        .tiers
        .iter_mut()
        .find(|tier| tier.name == Tier::Cloud)
        .expect("cloud tier is configured");
    cortecs_cloud.backend = BackendKind::OpenaiCompat;
    cortecs_cloud.base_url = Some("https://api.cortecs.invalid/v1".into());
    provider_mut(
        &mut cortecs_config,
        "cortecs",
        BackendKind::OpenaiCompat,
        "https://api.cortecs.invalid/v1",
    )
    .enabled = false;
    let cortecs = App::new(cortecs_config).expect("disabled host config should initialize");
    let cortecs_failure = failed_walk(
        &cortecs,
        vec![Step::Tier {
            tier: Tier::Cloud,
            models: None,
        }],
    )
    .await;
    assert!(
        cortecs_failure.attempts.is_empty(),
        "disabled Cortecs host should yield no candidates"
    );

    let local = App::new(ollama_config(host, r#"["blocked"]"#, None, false))
        .expect("local config should initialize");
    cache_ollama_state(&local, host, &["installed:latest"]);
    let local_failure = failed_walk(
        &local,
        vec![Step::Tier {
            tier: Tier::Local,
            models: None,
        }],
    )
    .await;
    assert!(
        local_failure.attempts.iter().any(|attempt| {
            attempt.contains("none of [\"blocked\"]") && attempt.contains("skipped")
        }),
        "installed models outside the whitelist should be skipped: {local_failure:?}"
    );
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
        .expect("test setup failed");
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
    .models = vec![model_definition("other")];
    provider_mut(&mut config, "gemini", BackendKind::Gemini, "").models =
        vec![model_definition("other")];
    provider_mut(&mut config, "mistral", BackendKind::Mistral, "").models =
        vec![model_definition("other")];
    provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").models =
        vec![model_definition("other")];
    let app = App::new(config).expect("test setup failed");
    let walk_result = app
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
    let failure = match walk_result {
        Err(walk_failure) => walk_failure,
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
    let requests = server.join().expect("test setup failed");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].0, "/v1/chat/completions");
}

#[tokio::test]
async fn direct_compat_calls_honor_a_disabled_provider_host() {
    let mut config = cfg();
    let fallback = config
        .cloud
        .as_mut()
        .expect("test setup failed")
        .quota_fallback
        .as_mut()
        .expect("test setup failed");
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
    let app = App::new(config).expect("test setup failed");
    let target = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: true,
        provider: "api.cortecs.invalid".into(),
        model: "model".into(),
    };
    let failure = failed_walk(&app, vec![Step::Pinned(target)]).await;
    assert!(
        failure
            .attempts
            .iter()
            .any(|attempt| attempt.contains("provider api.cortecs.invalid is disabled")),
        "disabled compat host should be visible in attempts: {failure:?}"
    );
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
    let app = App::new(config).expect("test setup failed");
    let error = app
        .chain_for("cycle", &Conversation::default())
        .expect_err("cycle mode without enabled models should be refused");
    assert_eq!(
        error,
        ChainError::NoCycleModels,
        "cycle mode should report that no models are enabled"
    );
    assert_eq!(
        error.to_string(),
        "cycle mode has no enabled configured models",
        "the cycle error message should be stable"
    );
}

#[tokio::test]
async fn named_ollama_provider_profile_stage_uses_its_configured_host() {
    let success = concat!(
        r#"{"message":{"role":"assistant","content":"ok"},"done":false}"#,
        "\n",
        r#"{"done":true}"#,
        "\n"
    );
    let (host, server) = mock_http(vec![(200, "application/x-ndjson", success.into())]);
    let mut config = ollama_config(&host, r#"["stage-model"]"#, None, false);
    let provider = provider_mut(&mut config, "private-ollama", BackendKind::Ollama, "");
    provider.hosts = vec![host.clone()];
    provider.models = vec![model_definition("stage-model")];
    let app = App::new(config).expect("test setup failed");
    cache_ollama_state(&app, &host, &["stage-model:latest"]);

    let started = app
        .walk(
            vec![Step::Provider {
                name: "private-ollama".into(),
                model: "stage-model".into(),
            }],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await
        .expect("the named Ollama provider should route to its configured host");
    assert!(matches!(
        started.target,
        Target::Ollama { host: ref target_host, .. } if target_host == &host
    ));
    let requests = server.join().expect("mock server should finish");
    assert_eq!(
        requests.len(),
        1,
        "the provider stage should call Ollama once"
    );
    assert_eq!(requests[0].0, "/api/chat");
    assert_eq!(requests[0].1["model"], "stage-model:latest");
}

#[tokio::test]
async fn disabled_named_ollama_provider_is_skipped_without_calling_its_host() {
    let (host, server) = mock_http(vec![]);
    let mut config = ollama_config(&host, r#"["local-model"]"#, None, false);
    let provider = provider_mut(&mut config, "private-ollama", BackendKind::Ollama, "");
    provider.enabled = false;
    provider.hosts = vec![host];
    provider.models = vec![model_definition("allowed-model")];
    let app = App::new(config).expect("test setup failed");

    let error = match app
        .walk(
            vec![Step::Provider {
                name: "private-ollama".into(),
                model: "unlisted-model".into(),
            }],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await
    {
        Ok(_) => panic!("a disabled provider should not start a request"),
        Err(error) => error,
    };

    assert!(
        error
            .attempts
            .join(" ")
            .contains("provider `private-ollama` is disabled")
    );
    assert!(server.join().expect("mock server should finish").is_empty());
}

#[tokio::test]
async fn ollama_tier_uses_custom_provider_settings_when_the_host_matches() {
    let success = concat!(
        r#"{"message":{"role":"assistant","content":"ok"},"done":false}"#,
        "\n",
        r#"{"done":true}"#,
        "\n"
    );
    let (host, server) = mock_http(vec![(200, "application/x-ndjson", success.into())]);
    let mut config = cfg();
    config.provider.definition.clear();
    config
        .tiers
        .iter_mut()
        .find(|tier| tier.name == Tier::Local)
        .expect("local tier should exist")
        .hosts = vec![host.clone()];
    let provider = provider_mut(&mut config, "private-ollama", BackendKind::Ollama, "");
    provider.hosts = vec![host.clone()];
    provider.models = vec![model_definition("stage-model")];
    provider.keep_alive = Some("45m".into());
    provider.num_ctx = Some(8192);
    let app = App::new(config).expect("test setup failed");
    cache_ollama_state(&app, &host, &["stage-model:latest"]);

    app.walk(
        vec![Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["stage-model".into()]),
        }],
        &Conversation::default(),
        &CallOpts::default(),
    )
    .await
    .expect("the tier should use the Ollama provider configured for its host");

    let requests = server.join().expect("mock server should finish");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].1["keep_alive"], "45m");
    assert_eq!(requests[0].1["options"]["num_ctx"], 8192);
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
    .expect("test setup failed");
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
    let requests = server.join().expect("test setup failed");
    let models: Vec<_> = requests
        .iter()
        .map(|(_, body)| body["model"].as_str().expect("test setup failed"))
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
    .expect("test setup failed");
    cache_ollama_state(
        &app,
        &host,
        &["local-a:latest", "local-b:latest", "remote-c:latest"],
    );
    let steps = vec![
        Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["local-a".into()]),
        },
        Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["local-b".into()]),
        },
        Step::Tier {
            tier: Tier::Remote,
            models: Some(vec!["remote-c".into()]),
        },
        Step::Tier {
            tier: Tier::Cloud,
            models: None,
        },
    ];

    let started = app
        .walk(steps, &Conversation::default(), &CallOpts::default())
        .await
        .expect("cloud should start after the minimum-tier Ollama candidates fail");
    assert_eq!(started.target.tier(), Tier::Cloud);
    let requests = server.join().expect("test setup failed");
    let order: Vec<_> = requests
        .iter()
        .map(|(path, body)| {
            if path == "/api/chat" {
                body["model"]
                    .as_str()
                    .expect("test setup failed")
                    .to_owned()
            } else {
                "cloud".to_owned()
            }
        })
        .collect();
    let mut ollama_order = order;
    assert_eq!(ollama_order.pop().as_deref(), Some("cloud"));
    ollama_order.sort();
    assert_eq!(
        ollama_order,
        ["local-a:latest", "local-b:latest", "remote-c:latest"]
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
        .expect("test setup failed")
        .quota_fallback
        .as_mut()
        .expect("test setup failed");
    fallback.backend = BackendKind::OpenaiCompat;
    fallback.base_url = format!("{base}/v1");
    fallback.api_key = Some("test-key".into());
    fallback.api_key_env = None;
    fallback.dialect = Dialect::Generic;
    fallback.models = vec!["first-model".into(), "second-model".into()];
    let app = App::new(config).expect("test setup failed");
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
    let requests = server.join().expect("test setup failed");
    let models: Vec<_> = requests
        .iter()
        .map(|(_, body)| body["model"].as_str().expect("test setup failed"))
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
        .expect("test setup failed");
    cloud.base_url = Some(format!("{base}/v1"));
    cloud.api_key = Some("test-key".into());
    cloud.api_key_env = None;
    let fallback = config
        .cloud
        .as_mut()
        .expect("test setup failed")
        .quota_fallback
        .as_mut()
        .expect("test setup failed");
    fallback.backend = BackendKind::OpenaiCompat;
    fallback.base_url = format!("{base}/v1");
    fallback.api_key = Some("test-key".into());
    fallback.api_key_env = None;
    fallback.dialect = Dialect::Generic;
    fallback.models = vec!["fallback-model".into()];

    let app = App::new(config).expect("test setup failed");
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
    let requests = server.join().expect("test setup failed");
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].1["model"], "gpt-6-luna");
    assert_eq!(requests[1].1["model"], "fallback-model");
}

#[tokio::test]
async fn ollama_tier_skips_uninstalled_models_and_stops_after_unreachable_first_install() {
    let host = "http://127.0.0.1:1";
    let app = App::new(ollama_config(host, r#"["a", "b"]"#, None, false))
        .expect("test setup should initialize");
    cache_ollama_state(&app, host, &["other:latest"]);
    let uninstalled = failed_walk(
        &app,
        vec![Step::Tier {
            tier: Tier::Local,
            models: None,
        }],
    )
    .await;
    assert_eq!(
        uninstalled.attempts.len(),
        1,
        "one tier skip should be recorded"
    );
    assert!(
        uninstalled.attempts[0].contains("none of"),
        "configured models absent from tags should be skipped: {uninstalled:?}"
    );

    let unavailable_app = App::new(ollama_config(host, "[]", None, false))
        .expect("unreachable-host config should initialize");
    cache_ollama_state(&unavailable_app, host, &["alpha:latest", "beta:latest"]);
    let unavailable = failed_walk(
        &unavailable_app,
        vec![Step::Tier {
            tier: Tier::Local,
            models: None,
        }],
    )
    .await;
    assert_eq!(
        unavailable.attempts.len(),
        1,
        "routing stops after the first installed model is unreachable"
    );
    assert!(
        unavailable.attempts[0].contains("alpha:latest"),
        "first installed model should be the only attempted candidate: {unavailable:?}"
    );
    assert!(
        matches!(unavailable.last_error, Some(BackendError::Unreachable(_))),
        "unreachable backend error should be preserved: {unavailable:?}"
    );
}

#[test]
fn without_a_remote_tier_a_remote_request_stays_local() {
    let mut c = cfg();
    c.tiers.retain(|t| t.name != Tier::Remote);
    assert!(c.tier(Tier::Remote).is_none());
    for min in [Tier::Local, Tier::Remote] {
        assert_eq!(
            sorted_tiers(&auto_chain(&c, Tier::Cloud, Restrict::None)),
            ["cloud", "cloud-fallback", "local", "openai"]
        );
        assert_eq!(tiers(&auto_chain(&c, min, Restrict::LanOnly)), ["local"]);
    }
    assert_eq!(
        sorted_tiers(&auto_chain(&c, Tier::Cloud, Restrict::None)),
        ["cloud", "cloud-fallback", "local", "openai"]
    );
}

fn sorted_tiers(steps: &[Step]) -> Vec<String> {
    let mut names = tiers(steps);
    names.sort();
    names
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

#[tokio::test]
async fn profile_provider_uses_the_configured_openai_endpoint() {
    let backend = unit_support::spawn_compat().await;
    let mut config = cfg();
    config
        .cloud
        .as_mut()
        .expect("cloud tier is configured")
        .openai_fallback = None;
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, &backend.url);
    openai.api_key = Some("test-key".into());
    openai.models = vec![model_definition("gpt-6-luna")];
    let app = App::new(config).expect("configured profile app should initialize");
    let (target, events) = successful_walk(
        &app,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Openai,
            model: "gpt-6-luna".into(),
        }],
    )
    .await;
    assert_eq!(target.model(), "gpt-6-luna");
    assert!(
        events.iter().any(|event| matches!(event, Event::Text(_))),
        "OpenAI profile should stream a response"
    );
    let requests = backend.seen("/v1/chat/completions");
    assert_eq!(
        requests.len(),
        1,
        "the configured profile endpoint should receive one request"
    );
    assert_eq!(requests[0]["model"], "gpt-6-luna");
    assert_eq!(
        tiers(&[Step::ProfileProvider {
            provider: ProfileProvider::Openai,
            model: "gpt-6-luna".into()
        }]),
        ["openai"]
    );
}

#[tokio::test]
async fn anthropic_profile_provider_uses_the_configured_quota_fallback() {
    let backend = unit_support::spawn_native().await;
    backend.reply(200, unit_support::sse(&[
        json!({"type":"message_start","message":{"usage":{"input_tokens":1}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}),
        json!({"type":"message_stop"}),
    ]));
    let mut config = cfg();
    let fallback = config
        .cloud
        .as_mut()
        .expect("cloud is configured")
        .quota_fallback
        .as_mut()
        .expect("fallback is configured");
    fallback.backend = BackendKind::Anthropic;
    fallback.base_url = format!("{}/v1", backend.url);
    fallback.api_key = Some("test-key".into());
    fallback.api_key_env = None;
    let app = App::new(config).expect("Anthropic fallback app should initialize");
    let (target, events) = successful_walk(
        &app,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Anthropic,
            model: "claude-haiku-5-5".into(),
        }],
    )
    .await;
    assert_eq!(target.backend_label(), "anthropic");
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Text(text) if text == "ok")),
        "Anthropic profile should stream its response"
    );
    let requests = backend.calls("/v1/messages");
    assert_eq!(
        requests.len(),
        1,
        "the configured quota fallback should receive the profile request"
    );
    assert_eq!(requests[0].body["model"], "claude-haiku-5-5");
}

#[tokio::test]
async fn profile_and_fallback_dialects_follow_the_openai_base_url() {
    let standard_backend = unit_support::spawn_compat().await;
    let mut standard_config = cfg();
    standard_config
        .cloud
        .as_mut()
        .expect("cloud is configured")
        .openai_fallback = None;
    let openai = provider_mut(
        &mut standard_config,
        "openai",
        BackendKind::Openai,
        &standard_backend.url,
    );
    openai.api_key = Some("test-key".into());
    let standard_app = App::new(standard_config).expect("OpenAI endpoint config should initialize");
    successful_walk(
        &standard_app,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Openai,
            model: "model".into(),
        }],
    )
    .await;
    assert_eq!(
        standard_backend.seen("/v1/chat/completions").len(),
        1,
        "the official OpenAI dialect should use chat completions"
    );

    let generic_backend = unit_support::spawn_compat().await;
    let mut generic_config = cfg();
    let fallback = generic_config
        .cloud
        .as_mut()
        .expect("cloud is configured")
        .openai_fallback
        .as_mut()
        .expect("OpenAI fallback is configured");
    fallback.base_url = generic_backend.url.clone();
    fallback.api_key = Some("test-key".into());
    fallback.api_key_env = None;
    let generic_app =
        App::new(generic_config).expect("compatible endpoint config should initialize");
    successful_walk(
        &generic_app,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Openai,
            model: "model".into(),
        }],
    )
    .await;
    assert_eq!(
        generic_backend.seen("/v1/chat/completions").len(),
        1,
        "the generic OpenAI-compatible dialect should use chat completions"
    );
}

#[test]
fn openrouter_models_are_candidates_alongside_the_cloud_tier() {
    let mut c = cfg();
    openrouter_def(&mut c, &["openrouter/free", "~z-ai/glm-flash-latest"], 100);
    let steps = auto_chain(&c, Tier::Cloud, Restrict::None);
    let mut names: Vec<_> = steps
        .iter()
        .filter_map(|s| match s {
            Step::OpenRouter { model } => Some(model.as_str()),
            _ => None,
        })
        .collect();
    names.sort();
    assert_eq!(names, ["openrouter/free", "~z-ai/glm-flash-latest"]);
    assert!(steps.iter().any(|s| matches!(
        s,
        Step::Tier {
            tier: Tier::Cloud,
            ..
        }
    )));
}

fn repeated_tool_messages() -> Value {
    json!([
        {"role":"user","content":"inspect"},
        {"role":"assistant","content":"","tool_calls":[{"id":"call-1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a\"}"}}]},
        {"role":"tool","tool_call_id":"call-1","content":"result"},
        {"role":"assistant","content":"","tool_calls":[{"id":"call-2","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a\"}"}}]},
        {"role":"tool","tool_call_id":"call-2","content":"result"}
    ])
}

#[tokio::test]
async fn loop_fallback_advances_after_current_model_and_missing_active_returns_503() {
    let backend = unit_support::spawn_compat().await;
    let mut config = cfg();
    let openrouter = openrouter_def(&mut config, &["first", "active", "last"], 10);
    openrouter.base_url = Some(backend.url.clone());
    openrouter.api_key = Some("test-key".into());
    openrouter.api_key_env = None;
    config.tiers.clear();
    config.cloud = None;
    let app = Arc::new(App::new(config.clone()).expect("loop app should initialize"));
    let messages = repeated_tool_messages();
    let (conversation, _) = ai_router::openai::ingest(
        messages.as_array().expect("messages are an array").clone(),
        None,
    );
    assert!(
        conversation.has_repeated_tool_call_loop(),
        "the request should contain a repeated tool-call loop"
    );
    let active = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: false,
        provider: backend.url.trim_start_matches("http://").to_owned(),
        model: "active".into(),
    };
    app.sticky.set(conversation.thread_key(), active);
    let response = chat_payload(
        &app,
        json!({"model":"auto","messages":messages,"stream":false}),
    )
    .await;
    assert_eq!(
        response.status, 200,
        "a later configured model should serve: {}",
        response.body
    );
    let requests = backend.seen("/v1/chat/completions");
    assert_eq!(requests.len(), 1, "one later model should be called");
    let served_model = requests[0]["model"]
        .as_str()
        .expect("request should identify its model");
    assert!(
        matches!(served_model, "first" | "last"),
        "loop fallback should advance beyond active: {served_model}"
    );

    let mut missing_config = config;
    openrouter_def(&mut missing_config, &["first", "last"], 10).base_url =
        Some("http://127.0.0.1:1/v1".into());
    let missing_app =
        Arc::new(App::new(missing_config).expect("missing-active app should initialize"));
    let (missing_conversation, _) = ai_router::openai::ingest(
        repeated_tool_messages()
            .as_array()
            .expect("messages are an array")
            .clone(),
        None,
    );
    missing_app.sticky.set(
        missing_conversation.thread_key(),
        Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: "127.0.0.1:1/v1".into(),
            model: "missing-active".into(),
        },
    );
    let missing = chat_payload(
        &missing_app,
        json!({"model":"auto","messages":repeated_tool_messages(),"stream":false}),
    )
    .await;
    assert_eq!(
        missing.status, 503,
        "an unknown active model must not restart the chain"
    );
    assert!(
        missing
            .body
            .contains("repeated tool-call loop detected; no later configured model is available"),
        "{}",
        missing.body
    );
}

#[test]
fn auto_chain_starts_at_the_scorer_minimum_then_degrades() {
    let c = cfg();
    assert_eq!(
        sorted_tiers(&auto_chain(&c, Tier::Local, Restrict::None)),
        ["cloud", "cloud-fallback", "local", "openai", "remote"]
    );
    assert_eq!(
        sorted_tiers(&auto_chain(&c, Tier::Remote, Restrict::None)),
        ["cloud", "cloud-fallback", "local", "openai", "remote"]
    );
    assert_eq!(
        sorted_tiers(&auto_chain(&c, Tier::Cloud, Restrict::None)),
        ["cloud", "cloud-fallback", "local", "openai", "remote"]
    );
    let steps = auto_chain(&c, Tier::Cloud, Restrict::None);
    let mut fallbacks: Vec<_> = steps
        .iter()
        .filter_map(|step| match step {
            Step::QuotaOpenaiFallback { model } => Some(model.as_str()),
            Step::QuotaFallback { model } => Some(model.as_str()),
            _ => None,
        })
        .collect();
    fallbacks.sort();
    assert_eq!(fallbacks, ["claude-haiku-5-5", "gpt-6-luna"]);
}

#[test]
fn automatic_candidates_include_enabled_providers_and_quota_fallbacks() {
    let mut c = cfg();
    provider_mut(&mut c, "openai", BackendKind::Openai, "").priority = 10;
    provider_mut(&mut c, "ollama", BackendKind::Ollama, "").priority = 20;
    provider_mut(&mut c, "anthropic", BackendKind::Anthropic, "").priority = 1;
    openrouter_def(&mut c, &["openrouter/free"], 5);

    assert_eq!(
        sorted_tiers(&auto_chain(&c, Tier::Local, Restrict::None)),
        [
            "cloud",
            "cloud-fallback",
            "local",
            "openai",
            "openrouter",
            "remote"
        ]
    );

    let cortecs = provider_mut(
        &mut c,
        "cortecs",
        BackendKind::OpenaiCompat,
        "https://api.cortecs.invalid/v1",
    );
    cortecs.models = vec![model_definition("secondary")];
    cortecs.enabled = false;
    assert!(
        !auto_chain(&c, Tier::Local, Restrict::None)
            .iter()
            .any(|step| matches!(step, Step::Provider { name, .. } if name == "cortecs"))
    );
}

#[test]
fn weighted_auto_candidates_favor_priority_over_model_count() {
    let mut config = cfg();
    config.cloud = None;
    config.tiers.clear();
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
    openai.priority = 1;
    openai.models = vec![model_definition("preferred")];
    let cortecs = provider_mut(
        &mut config,
        "cortecs",
        BackendKind::OpenaiCompat,
        "https://api.cortecs.invalid/v1",
    );
    cortecs.priority = 100;
    cortecs.models = (0..20)
        .map(|index| model_definition(&format!("secondary-{index}")))
        .collect();
    let openai_first = (0..256)
        .filter(|_| {
            matches!(
                auto_chain(&config, Tier::Cloud, Restrict::None).first(),
                Some(Step::Provider { name, model }) if name == "openai" && model == "preferred"
            )
        })
        .count();
    assert!(
        openai_first > 230,
        "priority should dominate model count; OpenAI was first only {openai_first}/256 times"
    );
}

#[test]
fn coverage_goals_use_the_configured_ordered_ladder_and_escalate_from_reports() {
    let app = App::new(cfg()).expect("test setup failed");
    let mut conv = Conversation::default();
    conv.messages.push(Message::text(
        Role::User,
        "Get this crate to 100% test coverage",
    ));
    let first = app.chain_for("auto", &conv).expect("test setup failed");
    assert_eq!(
        tiers(&first.steps),
        ["openai", "anthropic", "remote", "local"]
    );
    assert!(first.reason.contains("rung 1 of 2 (gpt-6-luna)"));
    assert_eq!(first.min_tier, None);

    for _ in 0..4 {
        conv.messages
            .push(Message::text(Role::Tool, "lines 99.00%"));
    }
    assert_eq!(
        tiers(
            &app.chain_for("auto", &conv)
                .expect("test setup failed")
                .steps
        ),
        ["openai", "anthropic", "remote", "local"],
        "rung 1 holds until attempts_per_rung short reports"
    );
    conv.messages
        .push(Message::text(Role::Tool, "regions 98.00%"));
    let escalated = app.chain_for("auto", &conv).expect("test setup failed");
    assert_eq!(tiers(&escalated.steps), ["anthropic", "remote", "local"]);
    assert!(escalated.reason.contains("rung 2 of 2 (claude-haiku-5-5)"));
    assert!(
        app.chain_for("auto:local", &conv)
            .expect("test setup failed")
            .reason
            .contains("LAN only")
    );
}

#[test]
fn coverage_ladder_without_remote_configured_ends_at_local() {
    let mut config = cfg();
    config.tiers.retain(|tier| tier.name != Tier::Remote);
    let app = App::new(config).expect("test setup failed");
    let mut conv = Conversation::default();
    conv.messages
        .push(Message::text(Role::User, "Reach full coverage"));
    let decision = app.chain_for("auto", &conv).expect("test setup failed");
    assert_eq!(
        sorted_tiers(&decision.steps),
        ["anthropic", "local", "openai"]
    );
}

#[test]
fn lan_only_never_leaves_the_lan() {
    let c = cfg();
    assert_eq!(
        sorted_tiers(&auto_chain(&c, Tier::Local, Restrict::LanOnly)),
        ["local", "remote"]
    );
    assert_eq!(
        sorted_tiers(&auto_chain(&c, Tier::Cloud, Restrict::LanOnly)),
        ["local", "remote"]
    );
}

#[test]
fn cloud_first_still_degrades() {
    assert_eq!(
        sorted_tiers(&auto_chain(&cfg(), Tier::Local, Restrict::CloudFirst)),
        ["cloud", "cloud-fallback", "local", "openai", "remote"]
    );
}

#[test]
fn unconfigured_tiers_are_left_out() {
    let mut c = cfg();
    c.tiers.retain(|t| t.name != Tier::Remote);
    c.cloud = None;
    assert_eq!(
        sorted_tiers(&auto_chain(&c, Tier::Local, Restrict::None)),
        ["cloud", "local"]
    );
}

#[test]
fn provider_only_ollama_definition_routes_hosts_and_models() {
    let mut config = Config::from_toml_str(EXAMPLE).expect("test setup failed");
    let ollama = config
        .provider
        .definition
        .iter_mut()
        .find(|provider| provider.name == "ollama")
        .expect("test setup failed");
    ollama.enabled = true;
    ollama.models.clear();
    assert!(config.tier(Tier::Local).is_none());
    assert!(
        auto_chain(&config, Tier::Local, Restrict::LanOnly).contains(&Step::Tier {
            tier: Tier::Local,
            models: None,
        })
    );

    let app = App::new(config).expect("test setup failed");
    assert_eq!(
        app.chain_for("ollama.sample", &Conversation::default())
            .expect("test setup failed")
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
    openrouter.models = vec![ModelDefinition {
        alias: Some("luna".into()),
        ..model_definition("openai/gpt-6-luna")
    }];

    let anthropic = provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "");
    anthropic.models = vec![ModelDefinition {
        alias: Some("luna".into()),
        ..model_definition("claude-haiku-5-5")
    }];

    let app = App::new(config).expect("test setup failed");
    let conv = Conversation::default();
    assert_eq!(
        app.chain_for("openrouter.luna", &conv)
            .expect("test setup failed")
            .steps,
        vec![Step::Provider {
            name: "openrouter".into(),
            model: "openai/gpt-6-luna".into(),
        }]
    );
    assert_eq!(
        app.chain_for("anthropic.luna", &conv)
            .expect("test setup failed")
            .steps,
        vec![Step::Provider {
            name: "anthropic".into(),
            model: "claude-haiku-5-5".into(),
        }]
    );
    assert!(
        app.chain_for("gpt-6-luna", &conv)
            .expect_err("test setup failed")
            .to_string()
            .contains("unknown model")
    );
}

#[test]
fn explicit_ids() {
    let app = App::new(cfg()).expect("test setup failed");
    let conv = Conversation::default();
    let d = app
        .chain_for("local/lfm3:latest", &conv)
        .expect("test setup failed");
    assert_eq!(
        d.steps,
        vec![Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["lfm3:latest".into()])
        }]
    );
    assert!(d.reason.contains("explicit"));
    assert_eq!(d.min_tier, None);
    let anthropic = app
        .chain_for("anthropic/claude-haiku-5-5", &conv)
        .expect("test setup failed");
    assert_eq!(
        anthropic.steps,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Anthropic,
            model: "claude-haiku-5-5".into()
        }]
    );
    let err = app
        .chain_for("gemini/gemini-2.5-pro", &conv)
        .expect_err("test setup failed");
    assert!(
        err.to_string().contains("gemini is not configured"),
        "{err}"
    );
    assert!(
        app.chain_for("gpt-9", &conv)
            .expect_err("test setup failed")
            .to_string()
            .contains("unknown model")
    );
}

#[test]
fn anthropic_dialect_counts_as_an_anthropic_quota_fallback() {
    let mut c = cfg();
    let fallback = c
        .cloud
        .as_mut()
        .expect("test setup failed")
        .quota_fallback
        .as_mut()
        .expect("test setup failed");
    fallback.backend = BackendKind::OpenaiCompat;
    fallback.dialect = Dialect::Anthropic;
    let app = App::new(c.clone()).expect("test setup failed");
    let decision = app
        .chain_for("anthropic/claude-haiku-5-5", &Conversation::default())
        .expect("test setup failed");
    assert_eq!(
        decision.steps,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Anthropic,
            model: "claude-haiku-5-5".into(),
        }]
    );
}

#[tokio::test]
async fn openrouter_steps_use_the_configured_endpoint_and_request_options() {
    let backend = unit_support::spawn_compat().await;
    let mut config = cfg();
    let openrouter = openrouter_def(&mut config, &["openrouter/free"], 100);
    openrouter.base_url = Some(backend.url.clone());
    openrouter.api_key = Some("test-key".into());
    openrouter.api_key_env = None;
    openrouter.num_ctx = Some(4096);
    openrouter.effort = Some("high".into());
    openrouter.max_tokens = Some(512);
    let app = App::new(config).expect("OpenRouter app should initialize");
    let (target, _) = successful_walk(
        &app,
        vec![Step::OpenRouter {
            model: "openrouter/free".into(),
        }],
    )
    .await;
    assert_eq!(target.model(), "openrouter/free");
    let requests = backend.seen("/v1/chat/completions");
    assert_eq!(
        requests.len(),
        1,
        "the configured OpenRouter endpoint should receive the call"
    );
    assert_eq!(requests[0]["model"], "openrouter/free");
    assert_eq!(requests[0]["stream"], true);
}

#[tokio::test]
async fn provider_definition_effort_and_max_tokens_reach_a_native_provider() {
    let backend = unit_support::spawn_native().await;
    backend.reply(200, unit_support::sse(&[
        json!({"type":"message_start","message":{"usage":{"input_tokens":1}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}),
        json!({"type":"message_stop"}),
    ]));
    let mut config = cfg();
    let anthropic = provider_mut(
        &mut config,
        "anthropic",
        BackendKind::Anthropic,
        &format!("{}/v1", backend.url),
    );
    anthropic.api_key = Some("test-key".into());
    anthropic.models = vec![model_definition("claude-haiku-5-5")];
    anthropic.effort = Some("high".into());
    anthropic.max_tokens = Some(512);
    let app = App::new(config).expect("Anthropic provider app should initialize");
    let (target, events) = successful_walk(
        &app,
        vec![Step::Provider {
            name: "anthropic".into(),
            model: "claude-haiku-5-5".into(),
        }],
    )
    .await;
    assert_eq!(target.model(), "claude-haiku-5-5");
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Text(text) if text == "ok")),
        "the provider should stream its response"
    );
    let requests = backend.calls("/v1/messages");
    assert_eq!(requests.len(), 1, "{requests:?}");
    assert_eq!(requests[0].body["model"], "claude-haiku-5-5");
    assert_eq!(requests[0].body["max_tokens"], 512);
    assert_eq!(requests[0].body["output_config"]["effort"], "high");
}

#[tokio::test]
async fn configured_compatible_provider_routes_without_a_tier() {
    let backend = unit_support::spawn_compat().await;
    let mut config = cfg();
    let definition = provider_mut(
        &mut config,
        "nebius",
        BackendKind::OpenaiCompat,
        &backend.url,
    );
    definition.models = vec![model_definition("nebius-model")];
    definition.api_key = Some("test-key".into());
    definition.api_key_env = None;
    definition.priority = 15;
    let steps = auto_chain(&config, Tier::Cloud, Restrict::None);
    assert!(steps.contains(&Step::Provider {
        name: "nebius".into(),
        model: "nebius-model".into()
    }));
    let app = App::new(config).expect("provider app should initialize");
    let (target, _) = successful_walk(
        &app,
        vec![Step::Provider {
            name: "nebius".into(),
            model: "nebius-model".into(),
        }],
    )
    .await;
    assert_eq!(target.model(), "nebius-model");
    let requests = backend.seen("/v1/chat/completions");
    assert_eq!(
        requests.len(),
        1,
        "configured compatible provider should receive its routed request"
    );
    assert_eq!(requests[0]["model"], "nebius-model");
}

#[tokio::test]
async fn mistral_profile_provider_uses_its_configured_endpoint() {
    let backend = unit_support::spawn_compat().await;
    let mut config = cfg();
    let mistral = provider_mut(&mut config, "mistral", BackendKind::Mistral, &backend.url);
    mistral.api_key = Some("test-key".into());
    let app = App::new(config).expect("Mistral profile app should initialize");
    let (target, _) = successful_walk(
        &app,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Mistral,
            model: "mistral-code-latest".into(),
        }],
    )
    .await;
    assert_eq!(target.model(), "mistral-code-latest");
    let requests = backend.seen("/v1/chat/completions");
    assert_eq!(
        requests.len(),
        1,
        "Mistral profile should call its configured endpoint"
    );
    assert_eq!(requests[0]["model"], "mistral-code-latest");
    assert_eq!(
        tiers(&[Step::ProfileProvider {
            provider: ProfileProvider::Mistral,
            model: "mistral-code-latest".into()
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
    c.cloud.as_mut().expect("test setup failed").quota_fallback = None;
    let app = App::new(c).expect("test setup failed");
    let err = app
        .chain_for("gemini/gemini-4-hydrogen", &Conversation::default())
        .expect_err("test setup failed");
    assert!(
        err.to_string().contains("gemini is not configured"),
        "{err}"
    );
}

#[test]
fn the_openai_fallback_works_without_gemini() {
    let mut c = cfg();
    c.cloud.as_mut().expect("test setup failed").quota_fallback = None;
    assert_eq!(
        sorted_tiers(&auto_chain(&c, Tier::Local, Restrict::None)),
        ["cloud", "local", "openai", "remote"]
    );
}

#[test]
fn configured_cycle_order_rotates_across_each_model_and_wraps() {
    let config = Config::from_toml_str(EXAMPLE).expect("cycle example parses");
    let app = App::new(config).expect("test setup failed");
    let conv = Conversation::default();
    let circle = [
        ("ollama", "lfm3:latest"),
        ("openrouter", "openrouter/free"),
        ("gemini", "gemini-4-hydrogen"),
        ("openai", "gpt-6-luna"),
        ("anthropic", "claude-haiku-5-5"),
        ("openrouter", "~z-ai/glm-flash-latest"),
        ("openrouter", "openai/gpt-6-luna"),
        ("openrouter", "anthropic/claude-haiku-5.5"),
        ("openrouter", "google/gemini-4-hydrogen"),
        ("openrouter", "mistralai/mistral-large-4-0"),
        ("openrouter", "openrouter/auto-code"),
    ];

    for start in 0..circle.len() * 2 {
        let decision = app.chain_for("cycle", &conv).expect("test setup failed");
        let models: Vec<(&str, &str)> = decision
            .steps
            .iter()
            .map(|step| match step {
                Step::Tier {
                    tier: Tier::Local,
                    models: Some(models),
                } => {
                    assert_eq!(models.len(), 1, "each Ollama model has its own step");
                    ("ollama", models[0].as_str())
                }
                Step::OpenRouter { model } => ("openrouter", model.as_str()),
                Step::Provider { name, model } => (name.as_str(), model.as_str()),
                other => panic!("unexpected cycle step: {other:?}"),
            })
            .collect();
        let expected: Vec<_> = circle
            .iter()
            .cycle()
            .skip(start % circle.len())
            .take(circle.len())
            .copied()
            .collect();
        assert_eq!(models, expected, "wrong cycle at request {start}");
    }
}

#[test]
fn configured_cycle_order_is_provider_agnostic_and_advances_during_loops() {
    let mut config = Config::from_toml_str(EXAMPLE).expect("test setup failed");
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
    let app = App::new(config).expect("test setup failed");
    let expected = [
        [("openai", "gpt-6-luna"), ("anthropic", "claude-haiku-5-5")],
        [("anthropic", "claude-haiku-5-5"), ("openai", "gpt-6-luna")],
        [("openai", "gpt-6-luna"), ("anthropic", "claude-haiku-5-5")],
    ];
    let mut loop_conv = Conversation::default();
    loop_conv
        .messages
        .push(Message::text(Role::User, "inspect"));
    for id in ["call-1", "call-2"] {
        let mut assistant = Message::text(Role::Assistant, "");
        assistant.tool_calls.push(ai_router::ir::ToolCall {
            id: id.into(),
            name: "read_file".into(),
            arguments: r#"{"path":"a"}"#.into(),
        });
        loop_conv.messages.push(assistant);
        loop_conv.messages.push(Message::text(Role::Tool, "result"));
    }
    assert!(loop_conv.has_repeated_tool_call_loop());
    let ordinary_conv = Conversation::default();
    for (request, expected_order) in expected.into_iter().cycle().take(9).enumerate() {
        let conv = if request % 3 == 0 {
            &ordinary_conv
        } else {
            &loop_conv
        };
        let decision = app.chain_for("cycle", conv).expect("test setup failed");
        assert_eq!(decision.reason, "cycle: configured model order");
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
}

#[test]
fn disabled_cycle_provider_aliases_are_skipped() {
    let mut config = Config::from_toml_str(EXAMPLE).expect("test setup failed");
    provider_mut(&mut config, "ollama", BackendKind::Ollama, "").enabled = false;
    provider_mut(&mut config, "openrouter", BackendKind::OpenaiCompat, "").enabled = false;
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
    openai.enabled = true;
    openai.models = vec![model_definition("gpt-6-luna")];
    let anthropic = provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "");
    anthropic.enabled = true;
    anthropic.models = vec![ModelDefinition {
        alias: Some("haiku".into()),
        ..model_definition("claude-haiku-5-5")
    }];
    config.global.cycling_models_order = [
        "openrouter.free".into(),
        "openai.gpt-6-luna".into(),
        "openrouter.le-chonk".into(),
        "anthropic.haiku".into(),
    ]
    .into();
    config
        .validate()
        .expect("disabled provider selectors should be ignored by validation");

    let app = App::new(config).expect("disabled cycle selectors should not invalidate config");
    let decision = app
        .chain_for("cycle", &Conversation::default())
        .expect("test setup failed");
    let models: Vec<(&str, &str)> = decision
        .steps
        .iter()
        .map(|step| match step {
            Step::Provider { name, model } => (name.as_str(), model.as_str()),
            other => panic!("unexpected cycle step: {other:?}"),
        })
        .collect();

    assert_eq!(
        models,
        [("openai", "gpt-6-luna"), ("anthropic", "claude-haiku-5-5"),]
    );
}

#[test]
fn disabled_cycle_selectors_can_fall_back_to_enabled_ollama() {
    let mut config = Config::from_toml_str(EXAMPLE).expect("test setup failed");
    provider_mut(&mut config, "openrouter", BackendKind::OpenaiCompat, "").enabled = false;
    config.global.cycling_models_order = ["openrouter.free".into()].into();
    config
        .validate()
        .expect("disabled provider selectors should be ignored by validation");

    let app = App::new(config).expect("disabled provider selectors should be ignored");
    let decision = app
        .chain_for("cycle", &Conversation::default())
        .expect("test setup failed");

    let models: Vec<&str> = decision
        .steps
        .iter()
        .map(|step| match step {
            Step::Tier {
                tier: Tier::Local,
                models: Some(models),
            } => models[0].as_str(),
            other => panic!("unexpected fallback step: {other:?}"),
        })
        .collect();
    assert_eq!(
        models,
        [
            "lfm3:latest",
            "nemotron-3.5-lightning:latest",
            "gemma4:26b",
            "granite4.2:latest",
        ]
    );
}

#[tokio::test]
async fn ollama_startup_preload_uses_active_cycle_models_not_the_full_allowlist() {
    let mock = unit_support::spawn_ollama(&["lfm3:latest", "gemma4:26b"], &[]).await;
    let text = format!(
        "{EXAMPLE}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{}\"]\nmodels = [\"gemma4:26b\"]\n",
        mock.url
    );
    let mut config = Config::from_toml_str(&text).expect("test setup failed");
    config.router.ollama_catalog_refresh_seconds = 0;
    config.router.ollama_catalog_path = std::env::temp_dir()
        .join(format!(
            "ai-router-ollama-startup-{}.json",
            uuid::Uuid::new_v4()
        ))
        .to_string_lossy()
        .into_owned();
    let ollama = provider_mut(&mut config, "ollama", BackendKind::Ollama, "");
    ollama.hosts = vec![mock.url.clone()];
    ollama.models = [("lfm3:latest", "lfm"), ("gemma4:26b", "gemm4")]
        .into_iter()
        .map(|(id, alias)| ModelDefinition {
            alias: Some(alias.into()),
            ..model_definition(id)
        })
        .collect();
    config.global.cycling_models_order = ["ollama.lfm".into()].into();

    let app = Arc::new(App::new(config).expect("test setup failed"));
    // A zero refresh period makes the background task return right after the startup pass.
    Arc::clone(&app).run_ollama_background().await;

    let warmed: Vec<String> = mock
        .seen("/api/generate")
        .iter()
        .map(|body| body["model"].as_str().unwrap_or("").to_owned())
        .collect();
    assert_eq!(
        warmed,
        ["lfm3:latest"],
        "only the active cycle model is preloaded, once, on the single shared host"
    );
    let mut tags = app
        .ollama_tags(&mock.url)
        .await
        .expect("startup refresh should have cached the catalog")
        .to_vec();
    tags.sort();
    assert_eq!(tags, ["gemma4:26b", "lfm3:latest"]);
}

#[test]
fn interleaved_cycle_selectors_keep_model_order() {
    let mut config = Config::from_toml_str(EXAMPLE).expect("test setup failed");
    provider_mut(&mut config, "ollama", BackendKind::Ollama, "").enabled = false;
    provider_mut(&mut config, "openai", BackendKind::Openai, "").enabled = true;
    config.global.cycling_models_order = [
        "openrouter.luna".into(),
        "openai.gpt-6-luna".into(),
        "openrouter.haiku".into(),
    ]
    .into();
    let app = App::new(config).expect("test setup failed");
    let steps = app
        .chain_for("cycle", &Conversation::default())
        .expect("test setup failed")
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
            ("openai", "gpt-6-luna"),
            ("openrouter", "anthropic/claude-haiku-5.5"),
        ]
    );
}

#[test]
fn cycle_mode_round_robins_across_each_model() {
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
    let app = App::new(c).expect("test setup failed");
    let conv = Conversation::default();

    let circle = [
        ("local", "nemotron-3.5-lightning:latest"),
        ("openrouter", "openrouter/free"),
        ("openrouter", "~z-ai/glm-flash-latest"),
        ("openrouter", "openai/gpt-6-luna"),
        ("openrouter", "anthropic/claude-haiku-5.5"),
    ];
    for start in 0..circle.len() * 2 {
        let d = app.chain_for("cycle", &conv).expect("test setup failed");
        let got: Vec<(&str, &str)> = d
            .steps
            .iter()
            .map(|s| match s {
                Step::Tier {
                    tier: Tier::Local,
                    models: Some(models),
                } => ("local", models[0].as_str()),
                Step::OpenRouter { model } => ("openrouter", model.as_str()),
                other => panic!("unexpected step in cycle mode: {other:?}"),
            })
            .collect();
        let expected: Vec<_> = circle
            .iter()
            .cycle()
            .skip(start % circle.len())
            .take(circle.len())
            .copied()
            .collect();
        assert_eq!(got, expected, "wrong cycle at request {start}");
    }
}

#[test]
fn cycle_expands_and_rotates_discovered_ollama_models_after_catalog_warmup() {
    let host = "http://127.0.0.1:11434";
    let app = App::new(ollama_config(host, "[]", None, false)).expect("test setup failed");

    let conv = Conversation::default();
    let initial = app.chain_for("cycle", &conv).expect("test setup failed");
    assert!(matches!(
        initial.steps.as_slice(),
        [Step::Tier { models: None, .. }]
    ));

    cache_ollama_state(&app, host, &["alpha:latest", "beta:latest"]);
    let next = app.chain_for("cycle", &conv).expect("test setup failed");
    let models: Vec<&str> = next
        .steps
        .iter()
        .map(|step| match step {
            Step::Tier {
                tier: Tier::Local,
                models: Some(models),
            } => models[0].as_str(),
            other => panic!("unexpected cycle step: {other:?}"),
        })
        .collect();
    assert_eq!(models, ["beta:latest", "alpha:latest"]);
}

/// The example config with its on-disk cache turned into a per-process memory cache,
/// so HTTP-level tests never touch the user's real cache directory.
fn example_cfg() -> Config {
    let mut config = Config::from_toml_str(EXAMPLE).expect("test setup failed");
    config
        .cache
        .as_mut()
        .expect("the example has a [cache]")
        .path
        .clear();
    config
}

/// `error.attempts` of a failed chat response, in order.
fn error_attempts(response: &unit_support::Resp) -> Vec<String> {
    response.json()["error"]["attempts"]
        .as_array()
        .unwrap_or_else(|| panic!("attempts should be listed: {}", response.body))
        .iter()
        .map(|attempt| attempt.as_str().unwrap_or("").to_owned())
        .collect()
}

#[tokio::test]
async fn an_unreachable_cycle_provider_skips_its_remaining_models() {
    let mut config = example_cfg();
    provider_mut(&mut config, "ollama", BackendKind::Ollama, "").enabled = false;
    let openrouter = provider_mut(
        &mut config,
        "openrouter",
        BackendKind::OpenaiCompat,
        "http://127.0.0.1:1/v1",
    );
    openrouter.base_url = Some("http://127.0.0.1:1/v1".into());
    openrouter.api_key = Some("test-key".into());
    openrouter.api_key_env = None;
    openrouter.models = vec![model_definition("first"), model_definition("second")];
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
    openai.enabled = true;
    openai.api_key_env = Some("AI_ROUTER_CYCLE_TEST_MISSING_KEY".into());
    config.global.cycling_models_order = [
        "openrouter.first".into(),
        "openrouter.second".into(),
        "openai.gpt-6-luna".into(),
    ]
    .into();
    let app = Arc::new(App::new(config).expect("test setup failed"));

    // First circle: first -> second -> openai.
    let response = chat(&app, "cycle", user_message()).await;
    assert_eq!(response.status, 502, "{}", response.body);
    let error = response.json()["error"].clone();
    assert_eq!(error["type"], "upstream_error", "{}", response.body);
    assert!(
        error["message"]
            .as_str()
            .unwrap_or("")
            .contains("cycle exhausted after one full circle"),
        "{}",
        response.body
    );
    let attempts = error_attempts(&response);
    assert_eq!(attempts.len(), 3, "{attempts:?}");
    assert!(attempts[0].contains("first"), "{attempts:?}");
    assert!(
        attempts[1].contains("skipped after it was unavailable"),
        "{attempts:?}"
    );
    assert!(attempts[2].contains("no API key"), "{attempts:?}");

    // Second circle starts one model later: second -> openai -> first.
    let next_response = chat(&app, "cycle", user_message()).await;
    assert_eq!(next_response.status, 502, "{}", next_response.body);
    let next_attempts = error_attempts(&next_response);
    assert_eq!(next_attempts.len(), 3, "{next_attempts:?}");
    assert!(next_attempts[0].contains("second"), "{next_attempts:?}");
    assert!(
        !next_attempts[0].contains("circuit open"),
        "{next_attempts:?}"
    );
    assert!(next_attempts[1].contains("no API key"), "{next_attempts:?}");
    assert!(
        next_attempts[2].contains("skipped after it was unavailable"),
        "{next_attempts:?}"
    );
}

#[tokio::test]
async fn cycle_continues_to_installed_ollama_model_after_an_unpulled_candidate() {
    let mock = unit_support::spawn_ollama(&["good:latest"], &[]).await;
    let app = Arc::new(
        App::new(ollama_config(
            &mock.url,
            r#"["not-installed", "good"]"#,
            None,
            false,
        ))
        .expect("test setup failed"),
    );

    let response = chat(&app, "cycle", user_message()).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.json()["model"], "good:latest");
    let reason = response.header("x-ai-router-reason");
    assert!(
        reason.contains("skipped") && reason.contains("not-installed"),
        "{reason}"
    );
    let requests = mock.seen("/api/chat");
    assert_eq!(requests.len(), 1, "{requests:?}");
    assert_eq!(requests[0]["model"], "good:latest");
}

#[tokio::test]
async fn cycle_403_and_404_fall_through_to_the_next_model_and_provider() {
    let (auth_base, auth_server) = mock_http(vec![
        (
            403,
            "application/json",
            r#"{"error":{"message":"You have no permission to access this resource"}}"#.into(),
        ),
        (
            404,
            "application/json",
            r#"{"error":{"message":"No endpoint found for this model"}}"#.into(),
        ),
    ]);
    let (zdr_base, zdr_server) = mock_http(vec![(
        404,
        "application/json",
        r#"{"error":{"message":"No endpoints found matching your data policy (ZDR)"}}"#.into(),
    )]);
    let mut config = example_cfg();
    provider_mut(&mut config, "ollama", BackendKind::Ollama, "").enabled = false;
    let zenmux = provider_mut(
        &mut config,
        "zenmux",
        BackendKind::OpenaiCompat,
        &format!("{auth_base}/v1"),
    );
    zenmux.base_url = Some(format!("{auth_base}/v1"));
    zenmux.api_key = Some("test-key".into());
    zenmux.api_key_env = None;
    zenmux.models = vec![model_definition("first"), model_definition("second")];
    let openrouter = provider_mut(
        &mut config,
        "openrouter",
        BackendKind::OpenaiCompat,
        &format!("{zdr_base}/v1"),
    );
    openrouter.api_key = Some("test-key".into());
    openrouter.api_key_env = None;
    openrouter.base_url = Some(format!("{zdr_base}/v1"));
    openrouter.models = vec![model_definition("zdr-model")];
    config.global.cycling_models_order = [
        "zenmux.first".into(),
        "zenmux.second".into(),
        "openrouter.zdr-model".into(),
    ]
    .into();
    let app = Arc::new(App::new(config).expect("test setup failed"));

    let response = chat(&app, "cycle", user_message()).await;

    // The last answer was a plain 404 without a model hint: a rejected request.
    assert_eq!(response.status, 400, "{}", response.body);
    assert_eq!(
        response.json()["error"]["type"],
        "invalid_request_error",
        "{}",
        response.body
    );
    let attempts = error_attempts(&response);
    assert_eq!(attempts.len(), 3, "{attempts:?}");
    assert!(attempts[0].contains("first"), "{attempts:?}");
    assert!(attempts[1].contains("second"), "{attempts:?}");
    assert!(attempts[2].contains("zdr-model"), "{attempts:?}");
    let auth_requests = auth_server.join().expect("ZenMux mock should finish");
    let zdr_requests = zdr_server.join().expect("OpenRouter mock should finish");
    assert_eq!(
        auth_requests.len(),
        2,
        "both ZenMux models must be attempted"
    );
    assert_eq!(
        zdr_requests.len(),
        1,
        "OpenRouter must be attempted after ZenMux"
    );
}

#[tokio::test]
async fn cycle_length_response_is_discarded_and_falls_through_to_next_model() {
    let first_response = concat!(
        "data: ",
        r#"{"choices":[{"delta":{"content":"truncated"},"finish_reason":null}]}"#,
        "\n\ndata: ",
        r#"{"choices":[{"delta":{},"finish_reason":"length"}]}"#,
        "\n\ndata: [DONE]\n\n"
    );
    let next_response = concat!(
        "data: ",
        r#"{"choices":[{"delta":{"content":"complete"},"finish_reason":null}]}"#,
        "\n\ndata: ",
        r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        "\n\ndata: [DONE]\n\n"
    );
    let (base, server) = mock_http(vec![
        (200, "text/event-stream", first_response.into()),
        (200, "text/event-stream", next_response.into()),
    ]);
    let mut config = example_cfg();
    provider_mut(&mut config, "ollama", BackendKind::Ollama, "").enabled = false;
    let provider = openrouter_def(&mut config, &["first", "second"], 10);
    provider.base_url = Some(format!("{base}/v1"));
    provider.api_key = Some("test-key".into());
    provider.api_key_env = None;
    config.global.cycling_models_order =
        ["openrouter.first".into(), "openrouter.second".into()].into();
    let app = Arc::new(App::new(config).expect("test setup failed"));

    let response = chat(&app, "cycle", user_message()).await;

    assert_eq!(response.status, 200, "{}", response.body);
    let body = response.json();
    assert_eq!(body["model"], "second", "{}", response.body);
    assert_eq!(body["choices"][0]["message"]["content"], "complete");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    let reason = response.header("x-ai-router-reason");
    assert!(
        reason.contains("first") && reason.contains("response reached its output limit"),
        "{reason}"
    );
    let requests = server.join().expect("test setup failed");
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].1["model"], "first");
    assert_eq!(requests[1].1["model"], "second");
}

/// Auto mode shares the output-limit discard with cycle mode; after auto runs out of
/// candidates, the cycle answer is taken and auto is restarted once more.
#[tokio::test]
async fn auto_length_response_is_discarded_then_cycle_answers_and_auto_restarts() {
    let first_response = concat!(
        "data: ",
        r#"{"choices":[{"delta":{"content":"truncated"},"finish_reason":null}]}"#,
        "\n\ndata: ",
        r#"{"choices":[{"delta":{},"finish_reason":"length"}]}"#,
        "\n\ndata: [DONE]\n\n"
    );
    let next_response = concat!(
        "data: ",
        r#"{"choices":[{"delta":{"content":"complete"},"finish_reason":null}]}"#,
        "\n\ndata: ",
        r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        "\n\ndata: [DONE]\n\n"
    );
    let (base, server) = mock_http(vec![
        (200, "text/event-stream", first_response.into()),
        (200, "text/event-stream", next_response.into()),
        (200, "text/event-stream", next_response.into()),
    ]);
    let mut config = example_cfg();
    // No cache: the auto restart must reach the backend instead of replaying the cycle answer.
    config.cache = None;
    // Leave openrouter as the only enabled provider so auto has exactly one candidate.
    for definition in &mut config.provider.definition {
        definition.enabled = definition.name == "openrouter";
    }
    let provider = openrouter_def(&mut config, &["first"], 10);
    provider.base_url = Some(format!("{base}/v1"));
    provider.api_key = Some("test-key".into());
    provider.api_key_env = None;
    config.global.cycling_models_order = ["openrouter.first".into()].into();
    let app = Arc::new(App::new(config).expect("test setup failed"));

    let response = chat(&app, "auto", user_message()).await;

    assert_eq!(response.status, 200, "{}", response.body);
    let body = response.json();
    assert_eq!(body["model"], "first", "{}", response.body);
    assert_eq!(body["choices"][0]["message"]["content"], "complete");
    let reason = response.header("x-ai-router-reason");
    assert!(
        reason.contains("response reached its output limit"),
        "{reason}"
    );
    assert!(
        reason.contains("cycle found") && reason.contains("first; restarting auto"),
        "{reason}"
    );
    assert!(!reason.contains("retry failed"), "{reason}");
    let requests = server.join().expect("test setup failed");
    let models: Vec<&str> = requests
        .iter()
        .map(|(_, request)| request["model"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(
        models,
        ["first", "first", "first"],
        "auto (discarded), cycle, then the auto retry"
    );
}

#[tokio::test]
async fn unconfigured_quota_steps_are_skipped_without_attempts() {
    let app = App::new(ollama_config(
        "http://127.0.0.1:1",
        "[\"local\"]",
        None,
        false,
    ))
    .expect("local-only config should initialize");
    for step in [
        Step::QuotaOpenaiFallback {
            model: "missing-openai-fallback".into(),
        },
        Step::QuotaFallback {
            model: "missing-provider-fallback".into(),
        },
    ] {
        let failure = failed_walk(&app, vec![step]).await;
        assert!(
            failure.attempts.is_empty(),
            "unconfigured fallback should not become a candidate: {failure:?}"
        );
        assert!(failure.last_error.is_none());
    }
}

#[tokio::test]
async fn disabled_provider_and_gemini_backend_are_exercised_through_walk() {
    let mut disabled_config = cfg();
    let disabled = provider_mut(
        &mut disabled_config,
        "disabled-provider",
        BackendKind::OpenaiCompat,
        "http://127.0.0.1:1/v1",
    );
    disabled.enabled = false;
    disabled.models = vec![model_definition("blocked-model")];
    let disabled_app = App::new(disabled_config).expect("disabled provider config should load");
    let disabled_failure = failed_walk(
        &disabled_app,
        vec![Step::Provider {
            name: "disabled-provider".into(),
            model: "blocked-model".into(),
        }],
    )
    .await;
    assert!(disabled_failure.attempts.iter().any(|attempt| {
        attempt.contains("provider/model `blocked-model` is disabled or not allowed")
    }));

    let mut gemini_config = cfg();
    let gemini = provider_mut(
        &mut gemini_config,
        "gemini",
        BackendKind::Gemini,
        "http://127.0.0.1:1/v1",
    );
    gemini.api_key = Some("test-key".into());
    gemini.models = vec![model_definition("gemini-test")];
    let gemini_app = App::new(gemini_config).expect("Gemini provider config should load");
    let gemini_failure = failed_walk(
        &gemini_app,
        vec![Step::Provider {
            name: "gemini".into(),
            model: "gemini-test".into(),
        }],
    )
    .await;
    assert!(
        gemini_failure.last_error.is_some(),
        "Gemini request should reach the configured endpoint"
    );
    assert!(
        gemini_failure
            .attempts
            .iter()
            .any(|attempt| attempt.contains("gemini-test"))
    );
}
