//! Unit tests for `ai_router::router`, exercising the public API.

use ai_router::backends::BackendError;
use ai_router::config::{
    BackendKind, Config, Dialect, ModelDefinition, OpenaiServiceTier, ProfileProvider, PromptCache,
    ProviderDefinition,
};
use ai_router::effort::EffortLevel;
use ai_router::ir::{Conversation, Message, Role, ToolDef};
use ai_router::openai::Event;
use ai_router::router::*;
use ai_router_shared::Tier;
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::support as unit_support;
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
    let app = Arc::new(crate::support::new_app(config).expect("app should initialize"));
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
        crate::support::new_app(ollama_config(&ollama.url, r#"["model"]"#, None, false))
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
            prompt_cache: PromptCache::default(),
            service_tier: None,
            openrouter: None,
            first_event_timeout_seconds: None,
            max_tokens: None,
            batch: false,
        });
        definitions.last_mut().expect("just pushed")
    }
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

/// Auto effort needs one profile per level. These stages name a disabled provider with an
/// enabled `anthropic` alternate, so the level pools stay empty and no test reaches a real
/// cloud endpoint.
const DISABLED_LEVEL_PROFILES: &str = r#"
[[provider.definition]]
name = "openai"
enabled = false
backend = "openai"
models = [{ id = "gpt-6-luna" }]

[[profiles]]
name = "standard"

  [[profiles.stages]]
  name = "standard-disabled"
  provider = "openai"
  alternate_providers = ["anthropic"]
  model = "gpt-6-luna"

[[profiles]]
name = "medium"

  [[profiles.stages]]
  name = "medium-disabled"
  provider = "openai"
  alternate_providers = ["anthropic"]
  model = "gpt-6-luna"

[[profiles]]
name = "extra"

  [[profiles.stages]]
  name = "extra-disabled"
  provider = "openai"
  alternate_providers = ["anthropic"]
  model = "gpt-6-luna"

[[profiles]]
name = "max"

  [[profiles.stages]]
  name = "max-disabled"
  provider = "openai"
  alternate_providers = ["anthropic"]
  model = "gpt-6-luna"
"#;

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
    text.push_str(DISABLED_LEVEL_PROFILES);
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
        app.health.store_model_details(
            host,
            model,
            ai_router::backends::ollama::ModelDetails::default(),
        );
    }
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
        let app = crate::support::new_app(config).expect("test setup failed");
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
    let disabled =
        crate::support::new_app(config.clone()).expect("disabled config should initialize");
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
    let whitelist = crate::support::new_app(config).expect("whitelist config should initialize");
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
    let cortecs =
        crate::support::new_app(cortecs_config).expect("disabled host config should initialize");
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

    let local = crate::support::new_app(ollama_config(host, r#"["blocked"]"#, None, false))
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
async fn provider_whitelists_skip_quota_and_profile_steps() {
    let mut config = cfg();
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
    provider_mut(
        &mut config,
        "openai_compat",
        BackendKind::OpenaiCompat,
        "https://api.cortecs.ai/v1",
    )
    .enabled = false;
    provider_mut(&mut config, "gemini", BackendKind::Gemini, "").enabled = false;
    provider_mut(&mut config, "openai", BackendKind::Openai, "").models =
        vec![model_definition("gpt-6-luna")];

    provider_mut(
        &mut config,
        "openai_compat",
        BackendKind::OpenaiCompat,
        "https://api.cortecs.ai/v1",
    )
    .models = vec![model_definition("other")];
    provider_mut(&mut config, "gemini", BackendKind::Gemini, "").models =
        vec![model_definition("gemini-model")];
    provider_mut(&mut config, "mistral", BackendKind::Mistral, "").models =
        vec![model_definition("other")];
    provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").models =
        vec![model_definition("other")];
    let app = crate::support::new_app(config).expect("test setup failed");
    let walk_result = app
        .walk(
            vec![
                Step::Tier {
                    tier: Tier::Cloud,
                    models: None,
                },
                Step::QuotaFallback {
                    model: "gemini-model".into(),
                    provider: "anthropic".into(),
                },
                Step::ProfileProvider {
                    provider: ProfileProvider::Openai,
                    model: "openai-model".into(),
                    effort: None,
                },
                Step::ProfileProvider {
                    provider: ProfileProvider::Mistral,
                    model: "mistral-model".into(),
                    effort: None,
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
            .any(|attempt| attempt.contains("gemini-model")),
        "expected the blocked fallback model in attempts: {failure:?}"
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
    let app = crate::support::new_app(config).expect("test setup failed");
    let target = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: true,
        provider: "api.cortecs.invalid".into(),
        model: "model".into(),
    };
    let failure = match app
        .walk_sticky(
            Some(&target),
            vec![],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await
    {
        Err(failure) => failure,
        Ok(_) => panic!("the disabled sticky endpoint should not serve a response"),
    };
    assert!(
        failure
            .attempts
            .iter()
            .any(|attempt| attempt.contains("provider https://api.cortecs.invalid/v1 is disabled")),
        "disabled compat host should be visible in attempts: {failure:?}"
    );
}

#[test]
fn cycle_mode_rejects_a_level_without_an_enabled_model() {
    let mut config = example_cfg();
    for definition in &mut config.provider.definition {
        definition.enabled = false;
    }
    let app = crate::support::new_app(config).expect("test setup failed");
    let error = app
        .chain_for("cycle", &Conversation::default(), EffortLevel::Standard)
        .expect_err("cycle mode without any enabled model should be refused");
    assert_eq!(
        error,
        ChainError::NoLevelModels {
            level: EffortLevel::Standard
        },
        "cycle mode should report that the standard level has no enabled model"
    );
    assert_eq!(
        error.to_string(),
        "auto effort level `standard` has no enabled model",
        "the level error message should be stable"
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
    let app = crate::support::new_app(config).expect("test setup failed");
    cache_ollama_state(&app, &host, &["stage-model:latest"]);

    let started = app
        .walk(
            vec![Step::Provider {
                name: "private-ollama".into(),
                model: "stage-model".into(),
                effort: None,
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
    let app = crate::support::new_app(config).expect("test setup failed");

    let error = match app
        .walk(
            vec![Step::Provider {
                name: "private-ollama".into(),
                model: "unlisted-model".into(),
                effort: None,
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
    let app = crate::support::new_app(config).expect("test setup failed");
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
    let app = crate::support::new_app(ollama_config(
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
    let app = crate::support::new_app(ollama_config(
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
    let app = crate::support::new_app(config).expect("test setup failed");
    let steps = vec![
        Step::QuotaFallback {
            model: "first-model".into(),
            provider: "quota-fallback".into(),
        },
        Step::QuotaFallback {
            model: "second-model".into(),
            provider: "quota-fallback".into(),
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

    let app = crate::support::new_app(config).expect("test setup failed");
    let started = app
        .walk(
            vec![
                Step::Tier {
                    tier: Tier::Cloud,
                    models: None,
                },
                Step::QuotaFallback {
                    model: "fallback-model".into(),
                    provider: "quota-fallback".into(),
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
    let app = crate::support::new_app(ollama_config(host, r#"["a", "b"]"#, None, false))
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

    let unavailable_app = crate::support::new_app(ollama_config(host, "[]", None, false))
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
            tiers(&auto_chain(&c, min)),
            ["local"],
            "without a remote tier, a remote request should stay on the local tier"
        );
    }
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

            Step::Provider { name, .. } => name.clone(),
            Step::QuotaFallback { .. } => "cloud-fallback".into(),
            Step::ProfileProvider { provider, .. } => match provider {
                ProfileProvider::Openai => "openai".into(),
                ProfileProvider::Anthropic => "anthropic".into(),
                ProfileProvider::Mistral => "mistral".into(),
            },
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
    let app = crate::support::new_app(config).expect("configured profile app should initialize");
    let (target, events) = successful_walk(
        &app,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Openai,
            model: "gpt-6-luna".into(),
            effort: None,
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
            model: "gpt-6-luna".into(),
            effort: None,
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
    let app = crate::support::new_app(config).expect("Anthropic fallback app should initialize");
    let (target, events) = successful_walk(
        &app,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Anthropic,
            model: "claude-haiku-5-5".into(),
            effort: None,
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
    openai.models = vec![model_definition("model")];
    let standard_app =
        crate::support::new_app(standard_config).expect("OpenAI endpoint config should initialize");
    successful_walk(
        &standard_app,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Openai,
            model: "model".into(),
            effort: None,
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
    provider_mut(&mut generic_config, "openai", BackendKind::Openai, "").models =
        vec![model_definition("model")];
    let generic_app = crate::support::new_app(generic_config)
        .expect("compatible endpoint config should initialize");
    successful_walk(
        &generic_app,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Openai,
            model: "model".into(),
            effort: None,
        }],
    )
    .await;
    assert_eq!(
        generic_backend.seen("/v1/chat/completions").len(),
        1,
        "the generic OpenAI-compatible dialect should use chat completions"
    );
}

/// The messages of a tool loop for the user turn "inspect": one `read_file` call per
/// argument string, each answered by a tool result. Equal argument strings repeat a batch.
fn tool_loop(arguments: &[&str]) -> Vec<Value> {
    let mut messages = vec![json!({"role": "user", "content": "inspect"})];
    for (index, args) in arguments.iter().enumerate() {
        let call_id = format!("rt_call-{index}");
        messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": &call_id, "type": "function", "function": {"name": "read_file", "arguments": args}}]
        }));
        messages.push(json!({"role": "tool", "tool_call_id": &call_id, "content": "result"}));
    }
    messages
}

fn conversation_with_batches(arguments: &[&str]) -> Conversation {
    let (conversation, dropped) = ai_router::openai::ingest(tool_loop(arguments), None);
    assert!(
        dropped.is_empty(),
        "the tool loop should ingest without drops"
    );
    conversation
}

fn anthropic_text_stream(text: &str) -> String {
    unit_support::sse(&[
        json!({"type":"message_start","message":{"usage":{"input_tokens":1}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":text}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}),
        json!({"type":"message_stop"}),
    ])
}

fn auto_effort(app: &App, conv: &Conversation) -> Option<EffortLevel> {
    app.chain_for("auto", conv, EffortLevel::Standard)
        .expect("auto should route")
        .effort
}

/// The `provider/model` pair and effort of one chain step.
fn step_entry(step: &Step) -> (String, Option<&str>) {
    match step {
        Step::ProfileProvider {
            provider,
            model,
            effort,
        } => (format!("{}/{model}", provider.as_str()), effort.as_deref()),
        Step::Provider {
            name,
            model,
            effort,
        } => (format!("{name}/{model}"), effort.as_deref()),
        other => panic!("cycle and auto steps should be provider steps, got {other:?}"),
    }
}

fn pool_names(steps: &[Step]) -> Vec<String> {
    steps.iter().map(|step| step_entry(step).0).collect()
}

fn pool_efforts(steps: &[Step]) -> Vec<(String, Option<&str>)> {
    steps.iter().map(step_entry).collect()
}

fn auto_pool(app: &App, conv: &Conversation) -> Vec<String> {
    let mut names = pool_names(
        &app.chain_for("auto", conv, EffortLevel::Standard)
            .expect("auto should route")
            .steps,
    );
    names.sort();
    names
}

#[test]
fn fresh_and_once_repeated_tool_loops_stay_on_the_standard_level() {
    let app = crate::support::new_app(example_cfg()).expect("test setup failed");
    assert_eq!(
        auto_effort(&app, &conversation_with_batches(&[])),
        Some(EffortLevel::Standard),
        "a conversation without a tool loop should run at the standard level"
    );
    assert_eq!(
        auto_effort(&app, &conversation_with_batches(&["{}"])),
        Some(EffortLevel::Standard),
        "one tool batch is normal and should keep the standard level"
    );
}

#[test]
fn each_repeated_tool_batch_escalates_one_level_up_to_max() {
    let app = crate::support::new_app(example_cfg()).expect("test setup failed");
    for (batches, expected) in [
        (&["{}", "{}"][..], EffortLevel::Medium),
        (&["{}", "{}", "{}"][..], EffortLevel::Extra),
        (&["{}", "{}", "{}", "{}"][..], EffortLevel::Max),
        (&["{}", "{}", "{}", "{}", "{}", "{}"][..], EffortLevel::Max),
    ] {
        assert_eq!(
            auto_effort(&app, &conversation_with_batches(batches)),
            Some(expected),
            "{} identical tool batches should run auto at {expected:?}",
            batches.len()
        );
    }
}

#[test]
fn escalation_starts_from_the_estimated_level() {
    let app = crate::support::new_app(example_cfg()).expect("test setup failed");
    for (base, batches, expected) in [
        (EffortLevel::Medium, &[][..], EffortLevel::Medium),
        (EffortLevel::Extra, &["{}"][..], EffortLevel::Extra),
        (EffortLevel::Medium, &["{}", "{}"][..], EffortLevel::Extra),
        (
            EffortLevel::Extra,
            &["{}", "{}", "{}"][..],
            EffortLevel::Max,
        ),
    ] {
        let decision = app
            .chain_for("auto", &conversation_with_batches(batches), base)
            .expect("auto should route");
        assert_eq!(
            decision.effort,
            Some(expected),
            "estimated {base:?} with {} identical batches should run at {expected:?}",
            batches.len()
        );
    }
}

#[test]
fn an_unstuck_tool_batch_returns_to_the_standard_level() {
    let app = crate::support::new_app(example_cfg()).expect("test setup failed");
    assert_eq!(
        auto_effort(
            &app,
            &conversation_with_batches(&["{}", "{}", r#"{"path":"b"}"#])
        ),
        Some(EffortLevel::Standard),
        "a batch that differs from the one before should end the stuck count"
    );
}

#[test]
fn standard_level_pool_holds_only_the_standard_profile_models() {
    let app = crate::support::new_app(example_cfg()).expect("test setup failed");
    assert_eq!(
        auto_pool(&app, &Conversation::default()),
        [
            "anthropic/claude-haiku-5-5",
            "gemini/gemini-4-hydrogen",
            "openai/gpt-6-luna"
        ],
        "the standard level should draw only from the standard profile"
    );
}

#[test]
fn medium_level_pool_holds_only_the_medium_profile_models() {
    let app = crate::support::new_app(example_cfg()).expect("test setup failed");
    assert_eq!(
        auto_pool(&app, &conversation_with_batches(&["{}", "{}"])),
        [
            "anthropic/claude-sonnet-5-5",
            "gemini/gemini-4-neon",
            "openai/gpt-6.1-terra"
        ],
        "the medium level should draw only from the medium profile"
    );
}

#[test]
fn extra_level_pool_holds_only_the_extra_profile_models() {
    let app = crate::support::new_app(example_cfg()).expect("test setup failed");
    assert_eq!(
        auto_pool(&app, &conversation_with_batches(&["{}", "{}", "{}"])),
        [
            "gemini/gemini-4-carbon",
            "openai/gpt-6.1-terra",
            "openai/gpt-6.2-sol"
        ],
        "the extra level should draw only from the extra profile"
    );
}

#[test]
fn max_level_pool_holds_only_the_max_profile_models() {
    let app = crate::support::new_app(example_cfg()).expect("test setup failed");
    assert_eq!(
        auto_pool(&app, &conversation_with_batches(&["{}", "{}", "{}", "{}"])),
        ["gemini/gemini-4-carbon", "openai/gpt-6.2-sol"],
        "the max level should draw only from the max profile"
    );
}

#[test]
fn disabled_provider_leaves_the_level_pool() {
    let mut config = example_cfg();
    provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").enabled = false;
    let app = crate::support::new_app(config).expect("test setup failed");
    assert_eq!(
        auto_pool(&app, &Conversation::default()),
        ["gemini/gemini-4-hydrogen", "openai/gpt-6-luna"],
        "models of a disabled provider should not be level candidates"
    );
}

#[test]
fn denied_models_leave_the_level_pool() {
    let mut config = example_cfg();
    config.global.deny_models = vec!["claude-haiku-5-5".into()];
    let app = crate::support::new_app(config).expect("test setup failed");
    assert_eq!(
        auto_pool(&app, &Conversation::default()),
        ["gemini/gemini-4-hydrogen", "openai/gpt-6-luna"],
        "a model listed in deny_models should not be a level candidate"
    );
}

#[test]
fn auto_at_the_max_level_is_refused_when_no_max_model_is_enabled() {
    let mut config = example_cfg();
    config.global.deny_models = vec!["gpt-6.2-sol".into(), "gemini-4-carbon".into()];
    let app = crate::support::new_app(config).expect("test setup failed");
    let error = app
        .chain_for(
            "auto",
            &conversation_with_batches(&["{}", "{}", "{}", "{}"]),
            EffortLevel::Standard,
        )
        .expect_err("auto at the max level should be refused without a max model");
    assert_eq!(
        error,
        ChainError::NoLevelModels {
            level: EffortLevel::Max
        },
        "the max level should report that it has no enabled model"
    );
}

fn set_stage_effort(config: &mut Config, profile_name: &str, stage_name: &str, effort: &str) {
    let stage = config
        .profiles
        .iter_mut()
        .find(|profile| profile.name == profile_name)
        .and_then(|profile| {
            profile
                .stages
                .iter_mut()
                .find(|stage| stage.name == stage_name)
        })
        .expect("the configured profile stage should exist");
    stage.effort = Some(effort.to_owned());
}

#[test]
fn auto_effort_uses_the_selected_profile_stages_configured_effort() {
    let mut config = example_cfg();
    set_stage_effort(&mut config, "standard", "low-hydrogen-code", "low");
    set_stage_effort(&mut config, "standard", "low-luna-code", "low");
    set_stage_effort(&mut config, "standard", "low-haiku-review", "low");
    set_stage_effort(&mut config, "extra", "high-carbon-code", "xhigh");
    set_stage_effort(&mut config, "extra", "high-sol-code", "xhigh");
    set_stage_effort(&mut config, "extra", "high-terra-review", "xhigh");
    set_stage_effort(&mut config, "max", "max-carbon-code", "high");
    set_stage_effort(&mut config, "max", "max-sol-review", "high");
    let app = crate::support::new_app(config).expect("test setup failed");
    type Efforts = &'static [Option<&'static str>];
    // Anthropic has no stage at extra or max, so it contributes no step there.
    let cases: [(Vec<&str>, usize, Efforts, Efforts); 3] = [
        (vec![], 3, &[Some("low")], &[Some("low")]),
        (
            vec!["{}", "{}", "{}"],
            3,
            &[Some("xhigh"), Some("xhigh")],
            &[],
        ),
        (vec!["{}", "{}", "{}", "{}"], 2, &[Some("high")], &[]),
    ];
    for (arguments, expected_steps, expected_openai, expected_anthropic) in cases {
        let decision = app
            .chain_for(
                "auto",
                &conversation_with_batches(&arguments),
                EffortLevel::Standard,
            )
            .expect("auto should route");
        assert_eq!(
            decision.steps.len(),
            expected_steps,
            "every enabled model of the {:?} level should remain",
            decision.effort
        );
        for provider in [ProfileProvider::Anthropic, ProfileProvider::Openai] {
            let efforts: Vec<Option<&str>> = decision
                .steps
                .iter()
                .filter_map(|step| match step {
                    Step::ProfileProvider {
                        provider: candidate,
                        effort,
                        ..
                    } if *candidate == provider => Some(effort.as_deref()),
                    _ => None,
                })
                .collect();
            let expected_efforts = if provider == ProfileProvider::Anthropic {
                expected_anthropic
            } else {
                expected_openai
            };
            assert_eq!(
                efforts, expected_efforts,
                "auto effort {:?} should apply stage settings for {provider:?}",
                decision.effort
            );
        }
        let gemini_efforts: Vec<Option<&str>> = decision
            .steps
            .iter()
            .filter_map(|step| match step {
                Step::Provider { name, effort, .. } if name == "gemini" => Some(effort.as_deref()),
                _ => None,
            })
            .collect();
        assert_eq!(
            gemini_efforts,
            [None],
            "Gemini should remain a candidate without unsupported automatic effort"
        );
    }
}

#[test]
fn cycle_starts_each_request_at_the_next_model_and_wraps_around() {
    let mut config = example_cfg_with_ollama();
    config.global.cycling_models_order = vec![
        "ollama.lfm".into(),
        "gemini.hydrogen".into(),
        "openai.luna".into(),
        "anthropic.haiku".into(),
    ];
    let app = crate::support::new_app(config).expect("test setup failed");
    let conv = Conversation::default();
    for (request, expected) in [
        [
            "ollama/lfm3:latest",
            "gemini/gemini-4-hydrogen",
            "openai/gpt-6-luna",
            "anthropic/claude-haiku-5-5",
        ],
        [
            "gemini/gemini-4-hydrogen",
            "openai/gpt-6-luna",
            "anthropic/claude-haiku-5-5",
            "ollama/lfm3:latest",
        ],
        [
            "openai/gpt-6-luna",
            "anthropic/claude-haiku-5-5",
            "ollama/lfm3:latest",
            "gemini/gemini-4-hydrogen",
        ],
        [
            "anthropic/claude-haiku-5-5",
            "ollama/lfm3:latest",
            "gemini/gemini-4-hydrogen",
            "openai/gpt-6-luna",
        ],
        [
            "ollama/lfm3:latest",
            "gemini/gemini-4-hydrogen",
            "openai/gpt-6-luna",
            "anthropic/claude-haiku-5-5",
        ],
    ]
    .into_iter()
    .enumerate()
    {
        let names = pool_names(
            &app.chain_for("cycle", &conv, EffortLevel::Standard)
                .expect("cycle should route")
                .steps,
        );
        assert_eq!(
            names, expected,
            "request {request} should start at its position in the circle"
        );
    }
}

#[test]
fn cycle_pool_lists_every_enabled_model_in_configured_order() {
    let app = crate::support::new_app(example_cfg_with_ollama()).expect("test setup failed");
    let names = pool_names(
        &app.chain_for("cycle", &Conversation::default(), EffortLevel::Standard)
            .expect("cycle should route")
            .steps,
    );
    assert_eq!(
        names,
        [
            "ollama/lfm3:latest",
            "ollama/nemotron-3.5-lightning:latest",
            "ollama/granite4.2:latest",
            "ollama/gemma4:26b",
            "gemini/gemini-4-hydrogen",
            "openai/gpt-6-luna",
            "anthropic/claude-haiku-5-5",
            "gemini/gemini-4-neon",
            "openai/gpt-6.1-terra",
            "anthropic/claude-sonnet-5-5",
            "gemini/gemini-4-carbon",
            "openai/gpt-6.2-sol",
        ],
        "cycle should try every enabled model in the configured order"
    );
}

#[test]
fn cycle_pool_excludes_unlisted_level_models() {
    let mut config = example_cfg_with_ollama();
    config.global.cycling_models_order = vec!["ollama.lfm".into()];
    let app = crate::support::new_app(config).expect("test setup failed");
    for arguments in [vec![], vec!["{}", "{}"], vec!["{}", "{}", "{}"], vec![]] {
        let names = pool_names(
            &app.chain_for(
                "cycle",
                &conversation_with_batches(&arguments),
                EffortLevel::Standard,
            )
            .expect("cycle should route")
            .steps,
        );
        assert_eq!(
            names,
            ["ollama/lfm3:latest"],
            "unlisted level models must not change the configured cycle membership or turns"
        );
    }
}

#[test]
fn cycle_skips_selectors_naming_an_unknown_provider_without_openrouter() {
    let mut config = example_cfg();
    config
        .provider
        .definition
        .retain(|definition| definition.name != "openrouter");
    config.global.cycling_models_order = vec!["nowhere.model".into(), "openai.luna".into()];
    let app = crate::support::new_app(config).expect("test setup failed");
    let names = pool_names(
        &app.chain_for("cycle", &Conversation::default(), EffortLevel::Standard)
            .expect("cycle should route")
            .steps,
    );
    assert_eq!(
        names,
        ["openai/gpt-6-luna"],
        "an unknown provider must be skipped without substituting OpenRouter or unlisted level models"
    );
}

#[test]
fn cycle_without_an_order_rotates_over_the_standard_level() {
    let mut config = example_cfg();
    config.global.cycling_models_order.clear();
    let app = crate::support::new_app(config).expect("test setup failed");
    let conv = Conversation::default();
    let first = pool_names(
        &app.chain_for("cycle", &conv, EffortLevel::Standard)
            .expect("cycle should route")
            .steps,
    );
    let second = pool_names(
        &app.chain_for("cycle", &conv, EffortLevel::Standard)
            .expect("cycle should route")
            .steps,
    );
    assert_eq!(
        first,
        [
            "gemini/gemini-4-hydrogen",
            "openai/gpt-6-luna",
            "anthropic/claude-haiku-5-5",
        ],
        "without an order the first request should start at the first standard model"
    );
    assert_eq!(
        second,
        [
            "openai/gpt-6-luna",
            "anthropic/claude-haiku-5-5",
            "gemini/gemini-4-hydrogen",
        ],
        "without an order the second request should start at the next standard model"
    );
}

#[test]
fn cycle_effort_follows_the_active_level_for_each_provider() {
    let mut config = example_cfg_with_ollama();
    config.global.cycling_models_order = vec![
        "ollama.lfm".into(),
        "gemini.hydrogen".into(),
        "openai.luna".into(),
        "openai.terra".into(),
        "anthropic.haiku".into(),
        "anthropic.sonnet".into(),
    ];
    let app = crate::support::new_app(config).expect("test setup failed");
    let steps = app
        .chain_for("cycle", &Conversation::default(), EffortLevel::Standard)
        .expect("cycle should route")
        .steps;
    let pool = pool_efforts(&steps);
    let efforts: Vec<(&str, Option<&str>)> = pool
        .iter()
        .map(|(name, effort)| (name.as_str(), *effort))
        .collect();
    assert_eq!(
        efforts,
        [
            ("ollama/lfm3:latest", None),
            ("gemini/gemini-4-hydrogen", None),
            ("openai/gpt-6-luna", Some("low")),
            ("openai/gpt-6.1-terra", Some("low")),
            ("anthropic/claude-haiku-5-5", Some("low")),
            ("anthropic/claude-sonnet-5-5", Some("low")),
        ],
        "cycle should take supported effort from the standard profile, leaving Ollama and Gemini without effort"
    );
}

#[test]
fn extra_level_cycle_efforts_respect_each_providers_capabilities() {
    let mut config = example_cfg();
    config.global.cycling_models_order = vec![
        "openai.luna".into(),
        "anthropic.haiku".into(),
        "anthropic.sonnet".into(),
        "openai.sol".into(),
        "gemini.carbon".into(),
        "openai.terra".into(),
    ];
    let app = crate::support::new_app(config).expect("test setup failed");
    let steps = app
        .chain_for(
            "cycle",
            &conversation_with_batches(&["{}", "{}", "{}"]),
            EffortLevel::Standard,
        )
        .expect("cycle should route")
        .steps;
    let pool = pool_efforts(&steps);
    let efforts: Vec<(&str, Option<&str>)> = pool
        .iter()
        .map(|(name, effort)| (name.as_str(), *effort))
        .collect();
    assert_eq!(
        efforts,
        [
            ("openai/gpt-6-luna", Some("high")),
            ("anthropic/claude-haiku-5-5", None),
            ("anthropic/claude-sonnet-5-5", None),
            ("openai/gpt-6.2-sol", Some("high")),
            ("gemini/gemini-4-carbon", None),
            ("openai/gpt-6.1-terra", Some("high")),
        ],
        "the extra level should apply high effort to OpenAI, and no effort to Anthropic (no extra stage) or Gemini"
    );
}

#[test]
fn disabled_providers_leave_the_cycle_pool() {
    let mut config = example_cfg_with_ollama();
    provider_mut(&mut config, "openai", BackendKind::Openai, "").enabled = false;
    provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").enabled = false;
    let app = crate::support::new_app(config).expect("test setup failed");
    let names = pool_names(
        &app.chain_for("cycle", &Conversation::default(), EffortLevel::Standard)
            .expect("cycle should route")
            .steps,
    );
    assert_eq!(
        names,
        [
            "ollama/lfm3:latest",
            "ollama/nemotron-3.5-lightning:latest",
            "ollama/granite4.2:latest",
            "ollama/gemma4:26b",
            "gemini/gemini-4-hydrogen",
            "gemini/gemini-4-neon",
            "gemini/gemini-4-carbon",
        ],
        "disabled providers should not appear in the cycle pool"
    );
}

#[test]
fn cycle_selectors_resolve_openrouter_models_by_alias_or_raw_id() {
    let mut config = example_cfg();
    provider_mut(&mut config, "openrouter", BackendKind::OpenaiCompat, "").enabled = true;
    config.global.cycling_models_order = vec!["openai/gpt-6-luna".into(), "openrouter.free".into()];
    let app = crate::support::new_app(config).expect("test setup failed");
    let names = pool_names(
        &app.chain_for("cycle", &Conversation::default(), EffortLevel::Standard)
            .expect("cycle should route")
            .steps,
    );
    assert_eq!(
        names[..2],
        ["openrouter/openai/gpt-6-luna", "openrouter/openrouter/free"],
        "openrouter selectors should be raw model ids or aliases of the openrouter definition"
    );
}

#[test]
fn lower_provider_priority_is_always_tried_first() {
    let mut config = example_cfg();
    provider_mut(&mut config, "openai", BackendKind::Openai, "").priority = 100;
    provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").priority = 200;
    let app = crate::support::new_app(config).expect("test setup failed");
    for _ in 0..16 {
        assert!(
            matches!(
                app.chain_for("auto", &Conversation::default(), EffortLevel::Standard)
                    .expect("test setup failed")
                    .steps
                    .first(),
                Some(Step::ProfileProvider {
                    provider: ProfileProvider::Openai,
                    ..
                })
            ),
            "priority 100 (OpenAI) must precede priority 200 (Anthropic)"
        );
    }
}

/// The model ID behind a provider alias in `config`, for seeding routing stats.
fn model_id(config: &Config, provider: &str, alias: &str) -> String {
    config
        .provider(provider)
        .and_then(|definition| definition.alias_target(alias))
        .map(str::to_owned)
        .unwrap_or_else(|| panic!("{config:?} should define {provider}.{alias}"))
}

fn auto_pool_order(app: &App) -> Vec<String> {
    pool_names(
        &app.chain_for("auto", &Conversation::default(), EffortLevel::Standard)
            .expect("auto should route")
            .steps,
    )
}

#[test]
fn learned_stats_put_the_cheapest_pool_candidate_first() {
    let config = example_cfg();
    let app = crate::support::new_app(config.clone()).expect("test setup failed");
    let luna_id = model_id(&config, "openai", "luna");
    let haiku_id = model_id(&config, "anthropic", "haiku");
    let hydrogen_id = model_id(&config, "gemini", "hydrogen");
    let luna = format!("openai/{luna_id}");
    let haiku = format!("anthropic/{haiku_id}");
    let hydrogen = format!("gemini/{hydrogen_id}");
    assert_eq!(
        auto_pool_order(&app),
        [luna.clone(), haiku.clone(), hydrogen.clone()],
        "without history the pool follows provider priority"
    );
    app.stats.record_ok(
        "openai",
        &luna_id,
        5_000_000_000_000,
        ai_router::health::now_unix(),
    );
    app.stats.record_ok(
        "gemini",
        &hydrogen_id,
        1_000_000_000_000,
        ai_router::health::now_unix(),
    );
    assert_eq!(
        auto_pool_order(&app),
        [hydrogen, luna, haiku],
        "learned candidates go cheapest first, ahead of unlearned priority order"
    );
}

#[test]
fn stats_older_than_the_half_life_restore_priority_order() {
    let config = example_cfg();
    let app = crate::support::new_app(config.clone()).expect("test setup failed");
    let now = ai_router::health::now_unix();
    let hydrogen = model_id(&config, "gemini", "hydrogen");
    app.stats.record_ok(
        "gemini",
        &hydrogen,
        1,
        now.saturating_sub(4 * ai_router::model_stats::HALF_LIFE_SECS),
    );
    assert!(
        app.stats.estimates(now).is_empty(),
        "one success four half-lives ago decays below the one-success threshold"
    );
    assert_eq!(
        auto_pool_order(&app).first().map(String::as_str),
        Some("openai/gpt-6-luna"),
        "faded history must not reorder the pool"
    );
}

#[test]
fn routing_stats_survive_a_restart() {
    let directory = tempfile::tempdir().expect("stats test directory should be created");
    let mut config = example_cfg();
    config.router.ollama_catalog_path = directory
        .path()
        .join("ollama-models.json")
        .to_string_lossy()
        .into_owned();
    let app = App::new(config.clone()).expect("test setup failed");
    let hydrogen = model_id(&config, "gemini", "hydrogen");
    app.stats.record_ok(
        "gemini",
        &hydrogen,
        1_000_000_000_000,
        ai_router::health::now_unix(),
    );
    drop(app);
    let restarted = App::new(config).expect("test setup failed");
    assert_eq!(
        auto_pool_order(&restarted).first().map(String::as_str),
        Some("gemini/gemini-4-hydrogen"),
        "the learned order must come from the persisted stats file"
    );
}

#[test]
fn explicit_cycle_order_is_preserved_over_provider_priority() {
    let mut config = example_cfg();
    provider_mut(&mut config, "openai", BackendKind::Openai, "").priority = 10;
    provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").priority = 200;
    config.global.cycling_models_order = vec!["anthropic.haiku".into(), "openai.luna".into()];
    let app = crate::support::new_app(config).expect("test setup failed");

    let names = pool_names(
        &app.chain_for("cycle", &Conversation::default(), EffortLevel::Standard)
            .expect("cycle should route")
            .steps,
    );
    assert_eq!(
        names[..2],
        ["anthropic/claude-haiku-5-5", "openai/gpt-6-luna"],
        "an explicit cycle ring is an ordering contract, not an auto-priority chain"
    );
}

#[test]
fn lower_priority_compatible_endpoint_precedes_local_tier_in_auto_chain() {
    let mut config = cfg();
    let local = config
        .tiers
        .iter_mut()
        .find(|tier| tier.name == Tier::Local)
        .expect("local tier should exist");
    let local_backend = local.backend;
    provider_mut(&mut config, "ollama", local_backend, "").priority = 200;

    let remote_url = "https://priority.example/v1";
    let remote = config
        .tiers
        .iter_mut()
        .find(|tier| tier.name == Tier::Remote)
        .expect("remote tier should exist");
    remote.backend = BackendKind::OpenaiCompat;
    remote.base_url = Some(remote_url.to_owned());
    remote.models = vec!["priority-model".into()];
    let definition = provider_mut(
        &mut config,
        "priority-endpoint",
        BackendKind::OpenaiCompat,
        remote_url,
    );
    definition.priority = 10;
    definition.models = vec![model_definition("priority-model")];

    let steps = auto_chain(&config, Tier::Remote);
    assert!(
        matches!(
            steps.first(),
            Some(Step::Tier {
                tier: Tier::Remote,
                ..
            })
        ),
        "priority 10 compatible endpoint must precede priority 200 Ollama tier: {steps:?}"
    );
}

#[test]
fn coverage_goals_use_the_configured_ordered_ladder_and_escalate_from_reports() {
    let app = crate::support::new_app(cfg()).expect("test setup failed");
    let mut conv = Conversation::default();
    conv.messages.push(Message::text(
        Role::User,
        "Get this crate to 100% test coverage",
    ));
    let first = app
        .chain_for("auto", &conv, EffortLevel::Standard)
        .expect("test setup failed");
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
            &app.chain_for("auto", &conv, EffortLevel::Standard)
                .expect("test setup failed")
                .steps
        ),
        ["openai", "anthropic", "remote", "local"],
        "rung 1 holds until attempts_per_rung short reports"
    );
    conv.messages
        .push(Message::text(Role::Tool, "regions 98.00%"));
    let escalated = app
        .chain_for("auto", &conv, EffortLevel::Standard)
        .expect("test setup failed");
    assert_eq!(tiers(&escalated.steps), ["anthropic", "remote", "local"]);
    assert!(escalated.reason.contains("rung 2 of 2 (claude-haiku-5-5)"));
    assert!(
        app.chain_for("auto:local", &conv, EffortLevel::Standard)
            .expect("test setup failed")
            .reason
            .contains("LAN only")
    );
}

#[test]
fn coverage_ladder_without_remote_configured_ends_at_local() {
    let mut config = cfg();
    config.tiers.retain(|tier| tier.name != Tier::Remote);
    let app = crate::support::new_app(config).expect("test setup failed");
    let mut conv = Conversation::default();
    conv.messages
        .push(Message::text(Role::User, "Reach full coverage"));
    let decision = app
        .chain_for("auto", &conv, EffortLevel::Standard)
        .expect("test setup failed");
    assert_eq!(
        sorted_tiers(&decision.steps),
        ["anthropic", "local", "openai"]
    );
}

#[test]
fn lan_only_never_leaves_the_lan() {
    let c = cfg();
    assert_eq!(
        sorted_tiers(&auto_chain(&c, Tier::Local)),
        ["local", "remote"]
    );
    assert_eq!(
        sorted_tiers(&auto_chain(&c, Tier::Cloud)),
        ["local", "remote"]
    );
}

#[test]
fn unconfigured_tiers_are_left_out() {
    let mut c = cfg();
    c.tiers.retain(|t| t.name != Tier::Remote);
    c.cloud = None;
    assert_eq!(tiers(&auto_chain(&c, Tier::Local)), ["local"]);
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
    ollama.models = vec![model_definition("sample")];
    assert!(config.tier(Tier::Local).is_none());
    assert!(auto_chain(&config, Tier::Local).contains(&Step::Tier {
        tier: Tier::Local,
        models: Some(vec!["sample".into()]),
    }));

    let app = crate::support::new_app(config).expect("test setup failed");
    assert_eq!(
        app.chain_for(
            "ollama.sample",
            &Conversation::default(),
            EffortLevel::Standard
        )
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

    let app = crate::support::new_app(config).expect("test setup failed");
    let conv = Conversation::default();
    assert_eq!(
        app.chain_for("openrouter.luna", &conv, EffortLevel::Standard)
            .expect("test setup failed")
            .steps,
        vec![Step::Provider {
            name: "openrouter".into(),
            model: "openai/gpt-6-luna".into(),
            effort: None,
        }]
    );
    assert_eq!(
        app.chain_for("anthropic.luna", &conv, EffortLevel::Standard)
            .expect("test setup failed")
            .steps,
        vec![Step::Provider {
            name: "anthropic".into(),
            model: "claude-haiku-5-5".into(),
            effort: None,
        }]
    );
    assert!(
        app.chain_for("gpt-6-luna", &conv, EffortLevel::Standard)
            .expect_err("test setup failed")
            .to_string()
            .contains("unknown model")
    );
}

#[test]
fn explicit_ids() {
    let app = crate::support::new_app(cfg()).expect("test setup failed");
    let conv = Conversation::default();
    let d = app
        .chain_for("local/lfm3:latest", &conv, EffortLevel::Standard)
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
        .chain_for("anthropic/claude-haiku-5-5", &conv, EffortLevel::Standard)
        .expect("test setup failed");
    assert_eq!(
        anthropic.steps,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Anthropic,
            model: "claude-haiku-5-5".into(),
            effort: None,
        }]
    );
    let err = app
        .chain_for("gemini/gemini-2.5-pro", &conv, EffortLevel::Standard)
        .expect_err("test setup failed");
    assert!(
        err.to_string().contains("gemini is not configured"),
        "{err}"
    );
    assert!(
        app.chain_for("gpt-9", &conv, EffortLevel::Standard)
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
    let app = crate::support::new_app(c.clone()).expect("test setup failed");
    let decision = app
        .chain_for(
            "anthropic/claude-haiku-5-5",
            &Conversation::default(),
            EffortLevel::Standard,
        )
        .expect("test setup failed");
    assert_eq!(
        decision.steps,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Anthropic,
            model: "claude-haiku-5-5".into(),
            effort: None,
        }]
    );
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
    let app = crate::support::new_app(config).expect("Anthropic provider app should initialize");
    let (target, events) = successful_walk(
        &app,
        vec![Step::Provider {
            name: "anthropic".into(),
            model: "claude-haiku-5-5".into(),
            effort: None,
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
async fn provider_definition_flex_and_output_limit_reach_openai() {
    let backend = unit_support::spawn_compat().await;
    let mut config = cfg();
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, &backend.url);
    openai.api_key = Some("test-key".into());
    openai.models = vec![model_definition("gpt-6-luna")];
    openai.service_tier = Some(OpenaiServiceTier::Flex);
    openai.max_tokens = Some(321);
    let app = crate::support::new_app(config).expect("OpenAI provider app should initialize");
    let (target, _) = successful_walk(
        &app,
        vec![Step::Provider {
            name: "openai".into(),
            model: "gpt-6-luna".into(),
            effort: None,
        }],
    )
    .await;

    assert_eq!(target.model(), "gpt-6-luna");
    let requests = backend.seen("/v1/chat/completions");
    assert_eq!(
        requests.len(),
        1,
        "the OpenAI provider should be called once"
    );
    assert_eq!(requests[0]["service_tier"], "flex");
    assert_eq!(requests[0]["max_completion_tokens"], 321);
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
    let app = crate::support::new_app(config).expect("provider app should initialize");
    let (target, _) = successful_walk(
        &app,
        vec![Step::Provider {
            name: "nebius".into(),
            model: "nebius-model".into(),
            effort: None,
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
    mistral.models = vec![model_definition("mistral-code-latest")];
    let app = crate::support::new_app(config).expect("Mistral profile app should initialize");
    let (target, _) = successful_walk(
        &app,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Mistral,
            model: "mistral-code-latest".into(),
            effort: None,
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
            model: "mistral-code-latest".into(),
            effort: None,
        }]),
        ["mistral"]
    );
}

#[test]
fn an_openai_fallback_alone_does_not_enable_explicit_gemini_ids() {
    let mut c = cfg();
    c.cloud.as_mut().expect("test setup failed").quota_fallback = None;
    let app = crate::support::new_app(c).expect("test setup failed");
    let err = app
        .chain_for(
            "gemini/gemini-4-hydrogen",
            &Conversation::default(),
            EffortLevel::Standard,
        )
        .expect_err("test setup failed");
    assert!(
        err.to_string().contains("gemini is not configured"),
        "{err}"
    );
}

/// The example config with its on-disk cache turned into a per-process memory cache,
/// so HTTP-level tests never touch the user's real cache directory, and without the
/// estimator, whose calls would consume the scripted upstream replies.
fn example_cfg() -> Config {
    let mut config = Config::from_toml_str(EXAMPLE).expect("test setup failed");
    config
        .cache
        .as_mut()
        .expect("the example has a [cache]")
        .path
        .clear();
    config.router.timeout_estimator.enabled = false;
    config
}

fn example_cfg_with_ollama() -> Config {
    let mut config = example_cfg();
    provider_mut(&mut config, "ollama", BackendKind::Ollama, "").enabled = true;
    config
}

/// The example config with only OpenAI and Anthropic enabled and a two-model cycle, so
/// cycle tests that reach upstream never touch a real local Ollama or Gemini.
fn cycle_pair_cfg() -> Config {
    let mut config = example_cfg();
    for definition in &mut config.provider.definition {
        definition.enabled = matches!(definition.name.as_str(), "openai" | "anthropic");
    }
    config.global.cycling_models_order = vec!["openai.luna".into(), "anthropic.haiku".into()];
    config
}

fn error_attempts(response: &unit_support::Resp) -> Vec<String> {
    response.json()["error"]["attempts"]
        .as_array()
        .unwrap_or_else(|| panic!("attempts should be listed: {}", response.body))
        .iter()
        .map(|attempt| attempt.as_str().unwrap_or("").to_owned())
        .collect()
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
    let (base, server) = mock_http(vec![(200, "text/event-stream", first_response.into())]);
    let native = unit_support::spawn_native().await;
    native.reply(200, anthropic_text_stream("ok"));
    let mut config = cycle_pair_cfg();
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
    openai.base_url = Some(format!("{base}/v1"));
    openai.api_key = Some("test-key".into());
    openai.api_key_env = None;
    let anthropic = provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "");
    anthropic.base_url = Some(format!("{}/v1", native.url));
    anthropic.api_key = Some("test-key".into());
    anthropic.api_key_env = None;
    let app = Arc::new(crate::support::new_app(config).expect("test setup failed"));

    let response = chat(&app, "cycle", user_message()).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "ok",
        "the next model in the circle should answer after the length response is discarded"
    );
    let reason = response.header("x-ai-router-reason");
    assert!(
        reason.contains("gpt-6-luna") && reason.contains("response reached its output limit"),
        "{reason}"
    );
    let requests = server.join().expect("test setup failed");
    assert_eq!(requests.len(), 1, "the openai model should be called once");
    assert_eq!(
        native.calls("/v1/messages").len(),
        1,
        "the anthropic model should be called once"
    );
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
    // Isolate the normal router retry path from code-mode classification.
    config.profiles.retain(|profile| profile.name != "code");
    // Leave openai as the only enabled provider so the standard level has exactly one candidate.
    for definition in &mut config.provider.definition {
        definition.enabled = definition.name == "openai";
    }
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
    openai.base_url = Some(format!("{base}/v1"));
    openai.api_key = Some("test-key".into());
    openai.api_key_env = None;
    let app = Arc::new(crate::support::new_app(config).expect("test setup failed"));

    let response = chat(&app, "auto", user_message()).await;

    assert_eq!(response.status, 200, "{}", response.body);
    let body = response.json();
    assert_eq!(body["model"], "gpt-6-luna", "{}", response.body);
    assert_eq!(response.answer(), "complete");
    let reason = response.header("x-ai-router-reason");
    assert!(
        reason.contains("response reached its output limit"),
        "{reason}"
    );
    assert!(
        reason.contains("cycle found") && reason.contains("gpt-6-luna; restarting auto"),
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
        ["gpt-6-luna", "gpt-6-luna", "gpt-6-luna"],
        "auto (discarded), cycle, then the auto retry"
    );
}

#[tokio::test]
async fn configured_effort_reaches_upstream_in_auto_and_cycle_modes() {
    let native = unit_support::spawn_native().await;
    for _ in 0..4 {
        native.reply(200, anthropic_text_stream("ok"));
    }
    let mut config = cycle_pair_cfg();
    config.cache = None;
    // This test verifies auto/cycle provider effort, not code-mode classification.
    config.profiles.retain(|profile| profile.name != "code");
    set_stage_effort(&mut config, "standard", "low-haiku-review", "low");
    set_stage_effort(&mut config, "medium", "medium-sonnet-review", "xhigh");
    provider_mut(&mut config, "openai", BackendKind::Openai, "").enabled = false;
    let anthropic = provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "");
    anthropic.base_url = Some(format!("{}/v1", native.url));
    anthropic.api_key = Some("test-key".into());
    anthropic.api_key_env = None;
    let app = Arc::new(crate::support::new_app(config).expect("test setup failed"));
    let cases: [(Vec<&str>, &str); 2] = [(vec![], "low"), (vec!["{}", "{}"], "xhigh")];

    for (arguments, expected) in cases {
        for model in ["auto", "cycle"] {
            let response = chat(&app, model, json!(tool_loop(&arguments))).await;
            assert_eq!(response.status, 200, "{}", response.body);
        }
        let calls = native.calls("/v1/messages");
        assert_eq!(
            calls[calls.len() - 2].body["output_config"]["effort"],
            expected,
            "auto should send the selected stage's configured effort upstream"
        );
        assert_eq!(
            calls[calls.len() - 1].body["output_config"]["effort"],
            expected,
            "cycle should send the selected stage's configured effort upstream"
        );
    }
}

#[tokio::test]
async fn explicit_profile_sends_its_stage_configured_effort_upstream() {
    let native = unit_support::spawn_native().await;
    native.reply(200, anthropic_text_stream("ok"));
    let mut config = example_cfg();
    config.cache = None;
    config.router.timeout_estimator.enabled = false;
    set_stage_effort(&mut config, "standard", "low-haiku-review", "low");
    provider_mut(&mut config, "gemini", BackendKind::Gemini, "").enabled = false;
    provider_mut(&mut config, "openai", BackendKind::Openai, "").enabled = false;
    let anthropic = provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "");
    anthropic.base_url = Some(format!("{}/v1", native.url));
    anthropic.api_key = Some("test-key".into());
    anthropic.api_key_env = None;
    let app = Arc::new(crate::support::new_app(config).expect("test setup failed"));

    let response = chat(&app, "profile/standard", user_message()).await;

    assert_eq!(response.status, 200, "{}", response.body);
    let calls = native.calls("/v1/messages");
    assert_eq!(
        calls
            .last()
            .expect("the explicit profile should call Anthropic")
            .body["output_config"]["effort"],
        "low",
        "an explicit profile should send its stage's configured effort upstream"
    );
}

#[tokio::test]
async fn cycle_retests_a_failing_model_on_every_turn_of_the_ring() {
    let native = unit_support::spawn_native().await;
    for _ in 0..3 {
        native.reply(200, anthropic_text_stream("ok"));
    }
    let mut config = cycle_pair_cfg();
    config.cache = None;
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
    openai.base_url = Some(format!("{}/v1", unit_support::dead_url().await));
    openai.api_key = Some("test-key".into());
    openai.api_key_env = None;
    let anthropic = provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "");
    anthropic.base_url = Some(format!("{}/v1", native.url));
    anthropic.api_key = Some("test-key".into());
    anthropic.api_key_env = None;
    let app = Arc::new(crate::support::new_app(config).expect("test setup failed"));

    // Luna is dead and Haiku serves every prompt, so the ring wraps back to Luna each
    // time and retries it before Haiku answers again.
    for _ in 0..3 {
        let response = chat(&app, "cycle", user_message()).await;
        assert_eq!(response.status, 200, "{}", response.body);
        assert!(
            response
                .header("x-ai-router-reason")
                .contains("gpt-6-luna:"),
            "Luna should be retried on every prompt while Haiku keeps serving"
        );
    }
    assert_eq!(native.calls("/v1/messages").len(), 3);
}

#[tokio::test]
async fn cycle_exhaustion_reports_that_every_model_failed_in_a_full_circle() {
    let native = unit_support::spawn_native().await;
    for _ in 0..2 {
        native.reply(500, r#"{"error":{"message":"anthropic is down"}}"#);
    }
    let mut config = cycle_pair_cfg();
    config.cache = None;
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
    openai.base_url = Some(format!("{}/v1", unit_support::dead_url().await));
    openai.api_key = Some("test-key".into());
    openai.api_key_env = None;
    let anthropic = provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "");
    anthropic.base_url = Some(format!("{}/v1", native.url));
    anthropic.api_key = Some("test-key".into());
    anthropic.api_key_env = None;
    let app = Arc::new(crate::support::new_app(config).expect("test setup failed"));

    let first = chat(&app, "cycle", user_message()).await;
    let second = chat(&app, "cycle", user_message()).await;

    assert_eq!(first.status, 502, "{}", first.body);
    assert_eq!(second.status, 502, "{}", second.body);
    let message = first.json()["error"]["message"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    assert!(
        message.contains("cycle exhausted after one full circle")
            && message.contains("all model candidates failed"),
        "an exhausted circle should say every model failed in one full circle: {message}"
    );
    let attempts = error_attempts(&second);
    assert!(
        attempts
            .first()
            .is_some_and(|attempt| attempt.contains("claude-haiku-5-5")),
        "the second circle should start at claude-haiku-5-5: {attempts:?}"
    );
}

#[tokio::test]
async fn unconfigured_quota_fallback_is_reported_as_skipped() {
    let app = crate::support::new_app(ollama_config(
        "http://127.0.0.1:1",
        "[\"local\"]",
        None,
        false,
    ))
    .expect("local-only config should initialize");
    let failure = failed_walk(
        &app,
        vec![Step::QuotaFallback {
            model: "missing-provider-fallback".into(),
            provider: "quota-fallback".into(),
        }],
    )
    .await;
    assert_eq!(
        failure.attempts,
        ["fallback missing-provider-fallback: skipped (no quota fallback configured)"],
        "an unconfigured fallback should be shown as skipped, not tried: {failure:?}"
    );
    assert!(failure.last_error.is_none());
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
    let disabled_app =
        crate::support::new_app(disabled_config).expect("disabled provider config should load");
    let disabled_failure = failed_walk(
        &disabled_app,
        vec![Step::Provider {
            name: "disabled-provider".into(),
            model: "blocked-model".into(),
            effort: None,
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
    let gemini_app =
        crate::support::new_app(gemini_config).expect("Gemini provider config should load");
    let gemini_failure = failed_walk(
        &gemini_app,
        vec![Step::Provider {
            name: "gemini".into(),
            model: "gemini-test".into(),
            effort: None,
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

#[test]
fn cycle_cursor_bound_eviction_preserves_the_active_ring_position() {
    const MAX_THREADS: u64 = 100_000;
    let cursors = CycleCursors::default();

    for key in 0..MAX_THREADS {
        assert_eq!(cursors.claim(key, |slot| slot + 1), 0);
    }

    // The next claim forces arbitrary HashMap eviction; the active cursor must still
    // progress as a ring regardless of which unrelated entry was removed.
    let overflow_key = MAX_THREADS;
    assert_eq!(cursors.claim(overflow_key, |slot| slot + 1), 0);
    assert_eq!(cursors.claim(overflow_key, |slot| (slot + 1) % 3), 1);
    assert_eq!(cursors.claim(overflow_key, |slot| (slot + 1) % 3), 2);
    assert_eq!(cursors.claim(overflow_key, |slot| (slot + 1) % 3), 0);

    cursors.advance_to(overflow_key, 8);
    cursors.advance_to(overflow_key, 3);
    assert_eq!(cursors.claim(overflow_key, |slot| (slot + 1) % 3), 8);
}

#[tokio::test]
async fn daily_quota_threshold_skips_the_provider_after_five_quota_errors() {
    let quota_response = r#"{"error":{"message":"quota exceeded","type":"insufficient_quota"}}"#;
    let (base, server) = mock_http(vec![(429, "application/json", quota_response.into()); 5]);
    let mut config = example_cfg();
    config.cache = None;
    assert_eq!(config.global.quota_error_threshold, 5);
    config.global.model_retries.insert("openai.luna".into(), 0);
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
    openai.base_url = Some(format!("{base}/v1"));
    openai.api_key = Some("test-key".into());
    openai.api_key_env = None;
    let app = crate::support::new_app(config).expect("test setup failed");
    let step = || Step::Provider {
        name: "openai".into(),
        model: "gpt-6-luna".into(),
        effort: None,
    };

    for _ in 0..5 {
        let failure = failed_walk(&app, vec![step()]).await;
        assert!(
            matches!(
                failure.last_error.as_ref(),
                Some(BackendError::Quota { .. })
            ),
            "each request should reach the provider and receive a quota error: {failure:?}"
        );
    }

    let day = ai_router::health::utc_day(ai_router::health::now_unix());
    let quota_errors = app.health.quota_error_views(day, 5);
    assert_eq!(quota_errors.len(), 1);
    assert_eq!(quota_errors[0].key, "openai/gpt-6-luna");
    assert_eq!(quota_errors[0].errors_today, 5);
    assert!(quota_errors[0].marked);

    // This sixth walk must skip before opening a network request.
    let skipped = failed_walk(&app, vec![step()]).await;
    assert!(skipped.last_error.is_none(), "{skipped:?}");
    assert!(
        skipped.attempts.iter().any(|attempt| {
            attempt.contains("daily quota error threshold reached for openai/gpt-6-luna")
        }),
        "the marked provider/model should be reported as skipped: {skipped:?}"
    );
    let requests = server.join().expect("mock server should finish");
    assert_eq!(
        requests.len(),
        5,
        "only the five quota errors should go upstream"
    );
}

#[tokio::test]
async fn zero_daily_quota_threshold_does_not_mark_or_block_the_provider() {
    let quota_response = r#"{"error":{"message":"quota exceeded","type":"insufficient_quota"}}"#;
    let (base, server) = mock_http(vec![(429, "application/json", quota_response.into()); 3]);
    let mut config = example_cfg();
    config.cache = None;
    config.global.quota_error_threshold = 0;
    config.global.model_retries.insert("openai.luna".into(), 0);
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
    openai.base_url = Some(format!("{base}/v1"));
    openai.api_key = Some("test-key".into());
    openai.api_key_env = None;
    let app = crate::support::new_app(config).expect("test setup failed");
    let step = || Step::Provider {
        name: "openai".into(),
        model: "gpt-6-luna".into(),
        effort: None,
    };

    for _ in 0..3 {
        let failure = failed_walk(&app, vec![step()]).await;
        assert!(
            matches!(
                failure.last_error.as_ref(),
                Some(BackendError::Quota { .. })
            ),
            "a zero threshold should continue trying the provider: {failure:?}"
        );
        assert!(
            !failure
                .attempts
                .iter()
                .any(|attempt| attempt.contains("daily quota error threshold reached")),
            "a zero threshold must not report a daily skip: {failure:?}"
        );
    }

    let day = ai_router::health::utc_day(ai_router::health::now_unix());
    assert!(
        app.health.quota_error_views(day, 0).is_empty(),
        "a disabled threshold should not record daily quota errors"
    );
    let requests = server.join().expect("mock server should finish");
    assert_eq!(
        requests.len(),
        3,
        "each request should still reach the provider"
    );
}
