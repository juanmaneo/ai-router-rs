#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::router`, exercising the public API.

use super::*;
use ai_router::ir::{Message, Role, ToolDef};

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

#[test]
fn display_backend_labels_include_the_endpoint_scheme() {
    let mut config = cfg();
    provider_mut(
        &mut config,
        "custom-http",
        BackendKind::OpenaiCompat,
        "http://127.0.0.1:8080/v1",
    );
    let app = App::new(config).expect("test setup failed");
    let definition = app
        .cfg
        .provider("custom-http")
        .expect("provider definition is present");
    let (target, _) = app.provider_target(definition, "model".into());

    assert_eq!(
        app.display_backend_label(&target),
        "http://127.0.0.1:8080/v1"
    );

    let ollama = Target::Ollama {
        tier: Tier::Local,
        host: "127.0.0.1:11434".into(),
        model: "model".into(),
    };
    assert_eq!(
        app.display_backend_label(&ollama),
        "ollama@http://127.0.0.1:11434"
    );
    assert_eq!(
        with_http_scheme("https://api.example.com/v1", "http"),
        "https://api.example.com/v1"
    );
}

/// Find or create a `[[provider.definition]]` entry, for tests that flip
/// enable switches, priorities or whitelists.
fn provider_mut<'a>(
    c: &'a mut Config,
    name: &str,
    backend: BackendKind,
    base_url: &str,
) -> &'a mut ai_router::config::ProviderDefinition {
    let definitions = &mut c.provider.definition;
    if let Some(pos) = definitions.iter().position(|d| d.name == name) {
        &mut definitions[pos]
    } else {
        definitions.push(ai_router::config::ProviderDefinition {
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
) -> &'a mut ai_router::config::ProviderDefinition {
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
fn provider_priority_covers_profile_pinned_and_fallback_variants() {
    let mut config = cfg();
    provider_mut(&mut config, "openai", BackendKind::Openai, "").priority = 11;
    provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").priority = 12;
    provider_mut(&mut config, "mistral", BackendKind::Mistral, "").priority = 13;
    let app = App::new(config).expect("test setup failed");
    let pinned = Target::Ollama {
        tier: Tier::Local,
        host: "http://127.0.0.1:11434".into(),
        model: "pinned".into(),
    };
    let pinned_compat = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: false,
        provider: "pinned-compat".into(),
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
        (Step::Pinned(pinned_compat), 100),
    ];
    for (step, expected) in cases {
        assert_eq!(step_provider_priority(&app.cfg, &step), expected);
    }

    let mut quota_config = cfg();
    let fallback = quota_config
        .cloud
        .as_mut()
        .expect("test setup failed")
        .quota_fallback
        .as_mut()
        .expect("test setup failed");
    fallback.backend = BackendKind::OpenaiCompat;
    fallback.base_url = "https://api.cortecs.ai/v1".into();
    provider_mut(
        &mut quota_config,
        "cortecs",
        BackendKind::OpenaiCompat,
        "https://api.cortecs.ai/v1",
    )
    .priority = 3;
    let quota_app = App::new(quota_config).expect("test setup failed");
    assert_eq!(
        step_provider_priority(&quota_app.cfg, &Step::QuotaFallback { model: "m".into() }),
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
    provider_mut(
        &mut config,
        "openai_compat",
        BackendKind::OpenaiCompat,
        &format!("{host}/v1"),
    )
    .enabled = false;
    let app = App::new(config.clone()).expect("test setup failed");
    assert!(
        app.try_tier(
            Tier::Cloud,
            None,
            &Conversation::default(),
            &CallOpts::default(),
            &HashSet::new(),
            WalkPolicy::Standard,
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
    let whitelist_app = App::new(config).expect("test setup failed");
    assert!(
        whitelist_app
            .try_tier(
                Tier::Cloud,
                None,
                &Conversation::default(),
                &CallOpts::default(),
                &HashSet::new(),
                WalkPolicy::Standard,
            )
            .await
            .is_empty()
    );

    let mut cortecs_config = cfg();
    let cloud = cortecs_config
        .tiers
        .iter_mut()
        .find(|tier| tier.name == Tier::Cloud)
        .expect("test setup failed");
    cloud.backend = BackendKind::OpenaiCompat;
    cloud.base_url = Some("https://api.cortecs.invalid/v1".into());
    provider_mut(
        &mut cortecs_config,
        "cortecs",
        BackendKind::OpenaiCompat,
        "https://api.cortecs.invalid/v1",
    )
    .enabled = false;
    let cortecs_app = App::new(cortecs_config).expect("test setup failed");
    assert!(
        cortecs_app
            .try_tier(
                Tier::Cloud,
                None,
                &Conversation::default(),
                &CallOpts::default(),
                &HashSet::new(),
                WalkPolicy::Standard,
            )
            .await
            .is_empty()
    );

    let local_app =
        App::new(ollama_config(host, r#"["blocked"]"#, None, false)).expect("test setup failed");
    local_app
        .health
        .store_tags(host, Ok(Arc::from(["installed:latest".into()])));
    let outcomes = local_app
        .try_tier(
            Tier::Local,
            None,
            &Conversation::default(),
            &CallOpts::default(),
            &HashSet::new(),
            WalkPolicy::Standard,
        )
        .await;
    assert!(matches!(
        outcomes.as_slice(),
        [(_, Try::Skip { why, unavailable: false })] if why.contains("none of [\"blocked\"]")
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
    .models = vec!["other".into()];
    provider_mut(&mut config, "gemini", BackendKind::Gemini, "").models = vec!["other".into()];
    provider_mut(&mut config, "mistral", BackendKind::Mistral, "").models = vec!["other".into()];
    provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "").models =
        vec!["other".into()];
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
    assert!(matches!(
        app.call_target(&target, &Conversation::default(), &CallOpts::default(), WalkPolicy::Standard).await,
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
    provider.models = vec!["stage-model".into()];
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
    provider.models = vec!["allowed-model".into()];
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
    provider.models = vec!["stage-model".into()];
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
async fn ollama_tier_skips_models_that_are_not_installed() {
    let host = "http://127.0.0.1:1";
    let app =
        App::new(ollama_config(host, r#"["a", "b"]"#, None, false)).expect("test setup failed");
    cache_ollama_state(&app, host, &["other:latest"]);
    let outcomes = app
        .try_tier(
            Tier::Local,
            None,
            &Conversation::default(),
            &CallOpts::default(),
            &HashSet::new(),
            WalkPolicy::Standard,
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
    let app = App::new(ollama_config(host, "[]", None, false)).expect("test setup failed");
    cache_ollama_state(&app, host, &["alpha:latest", "beta:latest"]);

    let outcomes = app
        .try_tier(
            Tier::Local,
            None,
            &Conversation::default(),
            &CallOpts::default(),
            &HashSet::new(),
            WalkPolicy::Standard,
        )
        .await;
    let models: Vec<_> = outcomes.iter().map(|(target, _)| target.model()).collect();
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

#[test]
fn profile_provider_uses_the_official_openai_endpoint_without_an_override() {
    let mut c = cfg();
    c.cloud.as_mut().expect("test setup failed").openai_fallback = None;
    let app = App::new(c).expect("test setup failed");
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
    let app = App::new(cfg()).expect("test setup failed");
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
    official_config
        .cloud
        .as_mut()
        .expect("test setup failed")
        .openai_fallback = None;
    let app = App::new(official_config).expect("test setup failed");
    let (official, _) = app
        .profile_endpoint(ProfileProvider::Openai)
        .expect("the built-in OpenAI profile endpoint is available");
    assert_eq!(official.dialect, Dialect::Openai);

    let mut c = cfg();
    c.cloud
        .as_mut()
        .expect("test setup failed")
        .openai_fallback
        .as_mut()
        .expect("test setup failed")
        .base_url = "https://openrouter.ai/api/v1".into();
    let custom_app = App::new(c).expect("test setup failed");
    let (custom, _) = custom_app
        .profile_endpoint(ProfileProvider::Openai)
        .expect("the configured OpenAI profile endpoint is available");
    assert_eq!(custom.dialect, Dialect::Generic);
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
    let app = App::new(config).expect("test setup failed");
    let steps = auto_chain(&app.cfg, Tier::Cloud, Restrict::None);
    let active = app
        .openrouter_target("active".into())
        .expect("the test config defines OpenRouter")
        .0;

    let original_openrouter: Vec<String> = steps
        .iter()
        .filter_map(|step| match step {
            Step::OpenRouter { model } => Some(model.clone()),
            _ => None,
        })
        .collect();
    let active_index = original_openrouter
        .iter()
        .position(|model| model == "active")
        .expect("active model is included in the auto chain");
    let expected_openrouter: Vec<_> = original_openrouter[active_index + 1..]
        .iter()
        .chain(&original_openrouter[..active_index])
        .map(String::as_str)
        .collect();
    let advanced = app.advance_chain_after_target(steps, &active).await;
    let remaining_openrouter: Vec<_> = advanced
        .iter()
        .filter_map(|step| match step {
            Step::OpenRouter { model } => Some(model.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(remaining_openrouter, expected_openrouter);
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
    let app = App::new(config).expect("test setup failed");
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
    cortecs.models = vec!["secondary".into()];
    cortecs.enabled = false;
    assert!(
        !auto_chain(&c, Tier::Local, Restrict::None)
            .iter()
            .any(|step| matches!(step, Step::Provider { name, .. } if name == "cortecs"))
    );
}

#[test]
fn weighted_random_candidates_favor_lower_numeric_priority_without_model_count_bias() {
    let mut c = cfg();
    provider_mut(&mut c, "openai", BackendKind::Openai, "").priority = 1;
    provider_mut(
        &mut c,
        "cortecs",
        BackendKind::OpenaiCompat,
        "https://api.cortecs.invalid/v1",
    )
    .priority = 100;
    c.cloud = None;
    let candidates = std::iter::once(Step::Provider {
        name: "openai".into(),
        model: "preferred".into(),
    })
    .chain((0..20).map(|index| Step::Provider {
        name: "cortecs".into(),
        model: format!("secondary-{index}"),
    }))
    .chain([
        Step::Pinned(Target::Ollama {
            tier: Tier::Local,
            host: "http://127.0.0.1:11434".into(),
            model: "pinned-local".into(),
        }),
        Step::Pinned(Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: "pinned-compat".into(),
            model: "pinned-compat-model".into(),
        }),
        Step::QuotaOpenaiFallback {
            model: "openai-fallback".into(),
        },
        Step::QuotaFallback {
            model: "quota-fallback".into(),
        },
        Step::ProfileProvider {
            provider: ProfileProvider::Mistral,
            model: "profile-model".into(),
        },
    ])
    .collect::<Vec<_>>();
    let openai_first = (0..256)
        .filter(|_| {
            matches!(
                weighted_shuffle_steps(&c, candidates.clone()).first(),
                Some(Step::Provider { name, .. }) if name == "openai"
            )
        })
        .count();
    assert!(
        openai_first > 230,
        "provider priority should dominate model count; OpenAI was first only {openai_first}/256 times"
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
    openrouter.models = vec!["openai/gpt-6-luna".into()];
    openrouter
        .aliases
        .insert("luna".into(), "openai/gpt-6-luna".into());

    let anthropic = provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "");
    anthropic.models = vec!["claude-haiku-5-5".into()];
    anthropic
        .aliases
        .insert("luna".into(), "claude-haiku-5-5".into());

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
    let (target, endpoint) = app.provider_target(
        app.cfg.provider("anthropic").expect("test setup failed"),
        "claude-haiku-5-5".into(),
    );
    assert_eq!(target.model(), "claude-haiku-5-5");
    assert_eq!(endpoint.base_url, "https://api.anthropic.com/v1");
    assert_eq!(endpoint.key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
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

#[test]
fn openrouter_steps_use_the_openrouter_endpoint() {
    let mut c = cfg();
    let openrouter = openrouter_def(&mut c, &["openrouter/free"], 100);
    openrouter.num_ctx = Some(4096);
    openrouter.effort = Some("high".into());
    openrouter.max_tokens = Some(512);
    let app = App::new(c).expect("test setup failed");
    let (target, endpoint) = app
        .openrouter_target("openrouter/free".into())
        .expect("the test config defines OpenRouter");
    assert_eq!(target.model(), "openrouter/free");
    assert_eq!(endpoint.base_url, "https://openrouter.ai/api/v1");
    assert_eq!(endpoint.key_env.as_deref(), Some("OPENROUTER_API_KEY"));
    assert_eq!(endpoint.effort, Some("high"));
    assert_eq!(endpoint.max_tokens, Some(512));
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
    let app = App::new(config).expect("test setup failed");
    let nebius = app.cfg.provider("nebius").expect("test setup failed");
    let (target, endpoint) = app.provider_target(nebius, "nebius-model".into());
    assert_eq!(target.model(), "nebius-model");
    assert_eq!(endpoint.kind, BackendKind::OpenaiCompat);
    assert_eq!(endpoint.base_url, "https://api.studio.nebius.com/v1/");
    assert_eq!(endpoint.key_env.as_deref(), Some("NEBIUS_API_KEY"));
}

#[test]
fn mistral_profile_provider_uses_the_mistral_endpoint() {
    let app = App::new(cfg()).expect("test setup failed");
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
    openai.models = vec!["gpt-6-luna".into()];
    let anthropic = provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "");
    anthropic.enabled = true;
    anthropic.models = vec!["claude-haiku-5-5".into()];
    anthropic.aliases.clear();
    anthropic
        .aliases
        .insert("haiku".into(), "claude-haiku-5-5".into());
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
    let decision = app.cycle_decision().expect("test setup failed");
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
    let decision = app.cycle_decision().expect("test setup failed");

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

#[test]
fn ollama_startup_preload_uses_active_cycle_models_not_the_full_allowlist() {
    let text = format!(
        "{EXAMPLE}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:11434\"]\nmodels = [\"gemma4:26b\"]\n"
    );
    let mut config = Config::from_toml_str(&text).expect("test setup failed");
    let ollama = provider_mut(&mut config, "ollama", BackendKind::Ollama, "");
    ollama.models = ["lfm3:latest", "gemma4:26b"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    ollama.aliases.insert("lfm".into(), "lfm3:latest".into());
    ollama.aliases.insert("gemm4".into(), "gemma4:26b".into());
    config.global.cycling_models_order = ["ollama.lfm".into()].into();

    let app = App::new(config).expect("test setup failed");
    let hosts = app.ollama_startup_hosts();

    assert_eq!(hosts.len(), 1);
    assert_eq!(hosts[0].1.len(), 1);
    assert_eq!(hosts[0].1[0], "lfm3:latest");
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

    let initial = app.cycle_decision().expect("test setup failed");
    assert!(matches!(
        initial.steps.as_slice(),
        [Step::Tier { models: None, .. }]
    ));

    cache_ollama_state(&app, host, &["alpha:latest", "beta:latest"]);
    let next = app.cycle_decision().expect("test setup failed");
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

#[tokio::test]
async fn an_unreachable_cycle_provider_skips_its_remaining_models() {
    let mut config = Config::from_toml_str(EXAMPLE).expect("test setup failed");
    let openrouter = provider_mut(
        &mut config,
        "openrouter",
        BackendKind::OpenaiCompat,
        "http://127.0.0.1:1/v1",
    );
    openrouter.base_url = Some("http://127.0.0.1:1/v1".into());
    openrouter.api_key = Some("test-key".into());
    openrouter.models = vec!["first".into(), "second".into()];
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
    openai.enabled = true;
    openai.api_key_env = Some("AI_ROUTER_CYCLE_TEST_MISSING_KEY".into());
    let app = App::new(config).expect("test setup failed");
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
    assert!(
        matches!(failure.last_error, Some(BackendError::Unreachable(_))),
        "{failure:?}"
    );
    assert!(failure.attempts[0].contains("first"), "{failure:?}");
    assert!(
        failure.attempts[1].contains("skipped after it was unavailable"),
        "{failure:?}"
    );
    assert!(failure.attempts[2].contains("no API key"), "{failure:?}");
    assert!(
        failure
            .message()
            .contains("cycle exhausted after one full circle"),
        "{}",
        failure.message()
    );

    let Err(next_failure) = app
        .walk_cycle(
            vec![
                Step::OpenRouter {
                    model: "second".into(),
                },
                Step::OpenRouter {
                    model: "first".into(),
                },
            ],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await
    else {
        panic!("provider is still unreachable")
    };
    assert!(
        matches!(next_failure.last_error, Some(BackendError::Unreachable(_))),
        "{next_failure:?}"
    );
    assert!(
        next_failure.attempts[0].contains("second"),
        "{next_failure:?}"
    );
    assert!(
        !next_failure.attempts[0].contains("circuit open"),
        "{next_failure:?}"
    );
    assert!(
        next_failure.attempts[1].contains("skipped after it was unavailable"),
        "{next_failure:?}"
    );
}

#[tokio::test]
async fn cycle_continues_to_installed_ollama_model_after_an_unpulled_candidate() {
    let success = concat!(
        r#"{"message":{"role":"assistant","content":"ok"},"done":false}"#,
        "\n",
        r#"{"done":true}"#,
        "\n"
    );
    let (host, server) = mock_http(vec![(200, "application/x-ndjson", success.into())]);
    let app = App::new(ollama_config(
        &host,
        r#"["not-installed", "good"]"#,
        None,
        false,
    ))
    .expect("test setup failed");
    cache_ollama_state(&app, &host, &["good:latest"]);

    let steps = app
        .cycle_decision()
        .expect("cycle should include configured Ollama models")
        .steps;
    let started = app
        .walk_cycle(steps, &Conversation::default(), &CallOpts::default())
        .await
        .expect("cycle should try the installed model after an unpulled one");

    assert_eq!(started.target.model(), "good:latest");
    assert!(
        started
            .skipped
            .iter()
            .any(|attempt| attempt.contains("not-installed"))
    );
    let requests = server.join().expect("mock server thread");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].1["model"], "good:latest");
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
    let mut config = Config::from_toml_str(EXAMPLE).expect("test setup failed");
    let zenmux = provider_mut(
        &mut config,
        "zenmux",
        BackendKind::OpenaiCompat,
        &format!("{auth_base}/v1"),
    );
    zenmux.api_key = Some("test-key".into());
    zenmux.models = vec!["first".into(), "second".into()];
    let openrouter = provider_mut(
        &mut config,
        "openrouter",
        BackendKind::OpenaiCompat,
        &format!("{zdr_base}/v1"),
    );
    openrouter.api_key = Some("test-key".into());
    openrouter.base_url = Some(format!("{zdr_base}/v1"));
    openrouter.models = vec!["zdr-model".into()];
    let app = App::new(config).expect("test setup failed");
    let steps = vec![
        Step::Provider {
            name: "zenmux".into(),
            model: "first".into(),
        },
        Step::Provider {
            name: "zenmux".into(),
            model: "second".into(),
        },
        Step::OpenRouter {
            model: "zdr-model".into(),
        },
    ];

    let Err(failure) = app
        .walk_cycle(steps, &Conversation::default(), &CallOpts::default())
        .await
    else {
        panic!("every test endpoint rejects the request");
    };

    assert_eq!(failure.attempts.len(), 3, "{failure:?}");
    assert!(failure.attempts[0].contains("first"), "{failure:?}");
    assert!(failure.attempts[1].contains("second"), "{failure:?}");
    assert!(failure.attempts[2].contains("zdr-model"), "{failure:?}");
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
    let mut config = cfg();
    let provider = openrouter_def(&mut config, &["first", "second"], 10);
    provider.base_url = Some(format!("{base}/v1"));
    provider.api_key = Some("test-key".into());
    provider.api_key_env = None;
    let app = App::new(config).expect("test setup failed");

    let started = app
        .walk_cycle(
            vec![
                Step::OpenRouter {
                    model: "first".into(),
                },
                Step::OpenRouter {
                    model: "second".into(),
                },
            ],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await
        .expect("the next model should serve a complete response");

    assert_eq!(started.target.model(), "second");
    let mut events = vec![started.first];
    events.extend(
        started
            .rest
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .filter_map(Result::ok),
    );
    assert_eq!(
        events,
        [
            Event::Text("complete".into()),
            Event::Done(ai_router::openai::FinishReason::Stop),
        ]
    );
    let requests = server.join().expect("test setup failed");
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].1["model"], "first");
    assert_eq!(requests[1].1["model"], "second");
}

#[tokio::test]
async fn auto_length_response_is_discarded_and_falls_through_to_next_model() {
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
    let mut config = cfg();
    let provider = openrouter_def(&mut config, &["first", "second"], 10);
    provider.base_url = Some(format!("{base}/v1"));
    provider.api_key = Some("test-key".into());
    provider.api_key_env = None;
    let app = App::new(config).expect("test setup failed");
    let steps = vec![
        Step::OpenRouter {
            model: "first".into(),
        },
        Step::OpenRouter {
            model: "second".into(),
        },
    ];

    let started = app
        .walk_auto(steps, &Conversation::default(), &CallOpts::default())
        .await
        .expect("the next model should serve a complete response");

    assert_eq!(started.target.model(), "second");
    let mut events = vec![started.first];
    events.extend(
        started
            .rest
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .filter_map(Result::ok),
    );
    assert_eq!(
        events,
        [
            Event::Text("complete".into()),
            Event::Done(ai_router::openai::FinishReason::Stop),
        ]
    );
    let requests = server.join().expect("test setup failed");
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].1["model"], "first");
    assert_eq!(requests[1].1["model"], "second");
}

#[tokio::test]
async fn normal_walk_still_returns_an_output_limited_response() {
    let response = concat!(
        "data: ",
        r#"{"choices":[{"delta":{"content":"truncated"},"finish_reason":null}]}"#,
        "\n\ndata: ",
        r#"{"choices":[{"delta":{},"finish_reason":"length"}]}"#,
        "\n\ndata: [DONE]\n\n"
    );
    let (base, server) = mock_http(vec![(200, "text/event-stream", response.into())]);
    let mut config = cfg();
    let provider = openrouter_def(&mut config, &["first"], 10);
    provider.base_url = Some(format!("{base}/v1"));
    provider.api_key = Some("test-key".into());
    provider.api_key_env = None;
    let app = App::new(config).expect("test setup failed");

    let started = app
        .walk(
            vec![Step::OpenRouter {
                model: "first".into(),
            }],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await
        .expect("normal routing keeps the first started response");

    assert_eq!(started.target.model(), "first");
    let mut events = vec![started.first];
    events.extend(
        started
            .rest
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .filter_map(Result::ok),
    );
    assert_eq!(
        events,
        [
            Event::Text("truncated".into()),
            Event::Done(ai_router::openai::FinishReason::Length),
        ]
    );
    assert_eq!(server.join().expect("test setup failed").len(), 1);
}

#[tokio::test]
async fn cycle_loop_fallback_wraps_after_later_configured_candidates() {
    let mut config = cfg();
    provider_mut(&mut config, "ollama", BackendKind::Ollama, "").priority = 30;
    openrouter_def(&mut config, &["first", "active", "last"], 10);
    let app = App::new(config).expect("test setup failed");
    let mut conv = Conversation::default();
    conv.messages.push(Message::text(Role::User, "inspect"));
    let call = |id: &str| ai_router::ir::ToolCall {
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

    let decision = app.chain_for("cycle", &conv).expect("test setup failed");
    assert_eq!(decision.reason, "cycle: round-robin");
    assert!(matches!(
        decision.steps.first(),
        Some(Step::Tier {
            tier: Tier::Local,
            ..
        })
    ));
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
    assert!(matches!(
        advanced.get(2),
        Some(Step::OpenRouter { model }) if model == "first"
    ));
}

#[tokio::test]
async fn cycle_wrap_skips_the_active_model_among_individual_ollama_steps() {
    let app = App::new(cfg()).expect("test setup failed");
    let active = Target::Ollama {
        tier: Tier::Local,
        host: "http://127.0.0.1:11434".into(),
        model: "active".into(),
    };
    let steps = vec![
        Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["first".into()]),
        },
        Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["active".into()]),
        },
        Step::OpenRouter {
            model: "later-provider-model".into(),
        },
        Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["later-ollama-model".into()]),
        },
    ];

    let wrapped = app.advance_chain_after_target(steps, &active).await;

    assert_eq!(
        wrapped,
        [
            Step::OpenRouter {
                model: "later-provider-model".into()
            },
            Step::Tier {
                tier: Tier::Local,
                models: Some(vec!["later-ollama-model".into()]),
            },
            Step::Tier {
                tier: Tier::Local,
                models: Some(vec!["first".into()]),
            },
        ]
    );
}

#[tokio::test]
async fn auto_loop_fallback_keeps_earlier_providers_after_later_ones_are_exhausted() {
    let mut config = cfg();
    provider_mut(&mut config, "ollama", BackendKind::Ollama, "").priority = 10;
    openrouter_def(&mut config, &["first"], 20);
    let zen = provider_mut(
        &mut config,
        "zenmux",
        BackendKind::OpenaiCompat,
        "https://zenmux.invalid/api/v1",
    );
    zen.priority = 700;
    zen.models = vec!["zen-model".into()];
    let app = App::new(config).expect("test setup failed");
    let steps = vec![
        Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["local-model".into()]),
        },
        Step::OpenRouter {
            model: "first".into(),
        },
        Step::Provider {
            name: "zenmux".into(),
            model: "zen-model".into(),
        },
    ];
    let zen_definition = app.cfg.provider("zenmux").expect("zenmux is configured");
    let active = app.provider_target(zen_definition, "zen-model".into()).0;

    let advanced = app.advance_chain_after_target(steps, &active).await;

    assert!(matches!(
        advanced.as_slice(),
        [Step::Tier { tier: Tier::Local, .. }, Step::OpenRouter { model }] if model == "first"
    ));
}

#[tokio::test]
async fn a_cloud_target_without_an_endpoint_is_skipped_without_panicking() {
    let mut config = cfg();
    config.tiers.retain(|tier| tier.name != Tier::Cloud);
    let app = App::new(config).expect("test setup failed");
    let target = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: false,
        provider: "missing.example".into(),
        model: "model".into(),
    };

    let result = app
        .try_target(
            &target,
            &Conversation::default(),
            &CallOpts::default(),
            WalkPolicy::Standard,
        )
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
    let app = App::new(cfg()).expect("test setup failed");
    let mut conv = Conversation::default();
    conv.messages.push(ai_router::ir::Message::text(
        ai_router::ir::Role::User,
        "is this deadlock real?",
    ));
    let d = app.chain_for("auto", &conv).expect("test setup failed");
    assert_eq!(d.min_tier, Some(Tier::Cloud));
    assert_eq!(
        d.reason,
        "auto: scorer: cloud (cloud_keyword `deadlock` +10.0) -> min cloud"
    );
    assert_eq!(
        sorted_tiers(&d.steps),
        ["cloud", "cloud-fallback", "local", "openai", "remote"]
    );
    let local_only = app
        .chain_for("auto:local", &conv)
        .expect("test setup failed");
    assert!(
        local_only.reason.ends_with("min remote (LAN only)"),
        "{}",
        local_only.reason
    );
    assert_eq!(sorted_tiers(&local_only.steps), ["local", "remote"]);
    let cloud_only = app
        .chain_for("auto:cloud", &conv)
        .expect("test setup failed");
    assert_eq!(cloud_only.min_tier, None);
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
    assert!(replay(vec![]).is_none());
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
        Ok(Event::Done(ai_router::openai::FinishReason::Stop)),
    ]));
    let (first, mut rest) = start(Duration::from_secs(5), is_answer, async { Ok(stream) })
        .await
        .expect("test setup failed");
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
    let app = App::new(cfg()).expect("test setup failed");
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

#[tokio::test]
async fn ollama_tags_can_be_restored_from_the_persistent_catalog() -> Result<(), String> {
    let path = std::env::temp_dir().join(format!(
        "ai-router-router-catalog-{}.json",
        uuid::Uuid::new_v4()
    ));
    let catalog = crate::ollama_catalog::OllamaCatalog::open(path.clone());
    let (_, changed) = catalog
        .update(
            "http://catalog-host",
            vec![crate::ollama_catalog::OllamaModelInfo {
                name: "catalog-model:latest".into(),
                digest: "digest".into(),
                size: 1,
            }],
        )
        .await;
    if !changed {
        return Err("initial catalog update must persist".into());
    }
    drop(catalog);
    let mut c = cfg();
    c.router.ollama_catalog_path = path.to_string_lossy().into_owned();
    let app = App::new(c).map_err(|e| e.to_string())?;
    let names = app
        .ollama_tags("http://catalog-host")
        .await
        .map_err(|e| e.to_string())?;
    std::fs::remove_file(path).map_err(|error| format!("removing the test catalog: {error}"))?;
    if names.as_ref() != ["catalog-model:latest"] {
        return Err(format!("unexpected catalog names: {names:?}"));
    }
    Ok(())
}

#[tokio::test]
async fn startup_refreshes_and_persists_ollama_catalog() -> Result<(), String> {
    let model = "catalog-model:latest";
    let (host, server) = mock_http(vec![
        (
            200,
            "application/json",
            format!("{{\"models\":[{{\"name\":\"{model}\"}}]}}"),
        ),
        (
            200,
            "application/json",
            format!("{{\"models\":[{{\"name\":\"{model}\"}}]}}"),
        ),
        (
            200,
            "application/json",
            "{\"capabilities\":[\"tools\"]}".into(),
        ),
    ]);
    let mut c = ollama_config(&host, "[\"catalog-model:latest\"]", None, false);
    let provider = provider_mut(&mut c, "ollama", BackendKind::Ollama, "");
    provider.hosts = vec![host.clone()];
    provider.models = vec![model.to_owned()];
    let path = std::env::temp_dir().join(format!(
        "ai-router-startup-catalog-{}.json",
        uuid::Uuid::new_v4()
    ));
    c.router.ollama_catalog_path = path.to_string_lossy().into_owned();
    c.router.ollama_catalog_refresh_seconds = 0;
    let app = Arc::new(App::new(c).map_err(|e| e.to_string())?);
    app.clone().run_ollama_background().await;
    let names = app
        .ollama_tags(&host)
        .await
        .map_err(|error| error.to_string())?;
    let requests = server
        .join()
        .map_err(|panic| format!("mock Ollama server thread failed: {panic:?}"))?;
    std::fs::remove_file(path)
        .map_err(|error| format!("removing the persisted catalog: {error}"))?;
    if names.as_ref() != ["catalog-model:latest"] {
        return Err(format!("unexpected startup catalog: {names:?}"));
    }
    if requests.len() != 3 {
        return Err(format!(
            "expected tags, loaded-models, and show requests; got {requests:?}"
        ));
    }
    Ok(())
}

#[test]
fn an_explicit_provider_alias_that_does_not_resolve_is_refused() -> Result<(), String> {
    let mut c = cfg();
    openrouter_def(&mut c, &["gpt-6-luna"], 10);
    let app = App::new(c).map_err(|e| e.to_string())?;
    let conv = Conversation::default();
    let Err(message) = app.chain_for("openrouter.no-such-alias", &conv) else {
        return Err("an unknown alias must not route".into());
    };
    if !message
        .to_string()
        .contains("unknown model or alias `no-such-alias`")
    {
        return Err(format!("unexpected message: {message}"));
    }
    Ok(())
}

#[test]
fn an_ollama_provider_without_hosts_or_a_local_tier_is_refused() -> Result<(), String> {
    let mut c = cfg();
    c.tiers.retain(|t| t.name != Tier::Local);
    let definition = provider_mut(&mut c, "ollama", BackendKind::Ollama, "");
    definition.hosts.clear();
    definition.models = vec!["m:latest".into()];
    let app = App::new(c).map_err(|e| e.to_string())?;
    let Err(message) = app.chain_for("ollama.m:latest", &Conversation::default()) else {
        return Err("an Ollama provider with no hosts must not route".into());
    };
    if !message
        .to_string()
        .contains("has no configured Ollama hosts")
    {
        return Err(format!("unexpected message: {message}"));
    }
    Ok(())
}

#[test]
fn an_anthropic_request_without_an_anthropic_provider_is_refused() -> Result<(), String> {
    let mut c = cfg();
    c.provider.definition.retain(|p| p.name != "anthropic");
    c.cloud = None;
    let app = App::new(c).map_err(|e| e.to_string())?;
    let Err(message) = app.chain_for("anthropic/claude-haiku-5-5", &Conversation::default()) else {
        return Err("anthropic/ must be refused without an anthropic provider".into());
    };
    if message.to_string() != "anthropic is not configured (define provider `anthropic`)" {
        return Err(format!("unexpected message: {message}"));
    }
    Ok(())
}

#[test]
fn router_target_comparisons_cover_normalization_and_tier_configuration() {
    let app = App::new(cfg()).expect("test setup failed");
    let ollama = |tier, model: &str| Target::Ollama {
        tier,
        host: "http://localhost:11434".into(),
        model: model.into(),
    };
    let compat = |tier, fallback, provider: &str, model: &str| Target::Compat {
        tier,
        quota_fallback: fallback,
        provider: provider.into(),
        model: model.into(),
    };
    assert!(App::same_provider_model(
        &ollama(Tier::Local, "foo"),
        &ollama(Tier::Local, "foo:latest")
    ));
    assert!(!App::same_provider_model(
        &ollama(Tier::Local, "foo"),
        &ollama(Tier::Remote, "foo")
    ));
    assert!(App::same_provider_model(
        &compat(Tier::Cloud, false, "host", "m"),
        &compat(Tier::Cloud, true, "host", "m")
    ));
    assert!(!App::same_provider_model(
        &compat(Tier::Cloud, false, "host", "m"),
        &ollama(Tier::Cloud, "m")
    ));

    assert!(app.tier_matches_target(Tier::Local, &ollama(Tier::Local, "m")));
    assert!(!app.tier_matches_target(Tier::Cloud, &ollama(Tier::Local, "m")));
    let cloud_label = app
        .cfg
        .tier(Tier::Cloud)
        .map(|config| {
            provider_label(
                config.backend,
                config.dialect,
                config.base_url.as_deref().unwrap_or(""),
            )
        })
        .expect("cloud tier configured");
    assert!(app.tier_matches_target(Tier::Cloud, &compat(Tier::Cloud, false, &cloud_label, "m")));
    assert!(!app.tier_matches_target(Tier::Cloud, &compat(Tier::Cloud, true, &cloud_label, "m")));

    let mut no_local_tier = cfg();
    no_local_tier.tiers.retain(|tier| tier.name != Tier::Local);
    let local_provider = provider_mut(&mut no_local_tier, "ollama", BackendKind::Ollama, "");
    local_provider.hosts = vec!["http://localhost:11434".into()];
    let no_local_app = App::new(no_local_tier).expect("test setup failed");
    assert!(no_local_app.tier_matches_target(Tier::Local, &ollama(Tier::Local, "m")));
    assert!(no_local_app.tier_matches_target(Tier::Remote, &ollama(Tier::Remote, "m")));

    let mut wrong_backend = cfg();
    wrong_backend.tiers.retain(|tier| tier.name != Tier::Local);
    provider_mut(
        &mut wrong_backend,
        "ollama",
        BackendKind::OpenaiCompat,
        "https://example.com",
    );
    let wrong_backend_app = App::new(wrong_backend).expect("test setup failed");
    assert!(!wrong_backend_app.tier_matches_target(Tier::Local, &ollama(Tier::Local, "m")));
}

#[test]
fn router_step_matching_covers_each_step_constructor() {
    let mut config = cfg();
    openrouter_def(&mut config, &["router-model"], 10);
    provider_mut(
        &mut config,
        "zenmux",
        BackendKind::OpenaiCompat,
        "https://zenmux.example/v1",
    )
    .models = vec!["zen-model".into()];
    let app = App::new(config).expect("test setup failed");
    let target = app
        .openrouter_target("router-model".into())
        .expect("OpenRouter configured")
        .0;
    assert!(app.step_matches_target(
        &Step::OpenRouter {
            model: "router-model".into()
        },
        &target
    ));
    assert!(
        app.step_matches_target(
            &Step::Provider {
                name: "zenmux".into(),
                model: "zen-model".into()
            },
            &app.provider_target(
                app.cfg.provider("zenmux").expect("ZenMux configured"),
                "zen-model".into()
            )
            .0
        )
    );
    assert!(!app.step_matches_target(
        &Step::Pinned(target.clone()),
        &Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: "different".into(),
            model: "router-model".into()
        }
    ));
    assert!(!app.step_matches_target(
        &Step::Tier {
            tier: Tier::Cloud,
            models: None
        },
        &target
    ));
    assert!(!app.step_matches_target(
        &Step::Provider {
            name: "missing".into(),
            model: "m".into()
        },
        &target
    ));

    let mut no_fallbacks = cfg();
    no_fallbacks.cloud = None;
    openrouter_def(&mut no_fallbacks, &["router-model"], 10);
    let no_fallback_app = App::new(no_fallbacks).expect("test setup failed");
    assert!(
        !no_fallback_app
            .step_matches_target(&Step::QuotaOpenaiFallback { model: "m".into() }, &target)
    );
    assert!(
        !no_fallback_app.step_matches_target(&Step::QuotaFallback { model: "m".into() }, &target)
    );
}

#[tokio::test]
async fn router_ollama_startup_selection_and_empty_warmup_are_safe() {
    let mut config = cfg();
    let provider = provider_mut(&mut config, "ollama", BackendKind::Ollama, "");
    provider.hosts = vec!["http://localhost:11434".into()];
    provider.models = vec!["first:latest".into(), "second:latest".into()];
    let app = App::new(config).expect("test setup failed");
    let hosts = app.ollama_startup_hosts();
    assert!(hosts.iter().any(|(host, models)| {
        host == "http://localhost:11434" && models.iter().any(|model| model == "first:latest")
    }));
    app.warm_first_ollama_model("http://127.0.0.1:1", &[], &[])
        .await;

    let mut disabled = cfg();
    provider_mut(&mut disabled, "ollama", BackendKind::Ollama, "").enabled = false;
    let disabled_app = Arc::new(App::new(disabled).expect("test setup failed"));
    assert!(disabled_app.ollama_startup_hosts().is_empty());
    disabled_app.run_ollama_background().await;
}

#[tokio::test]
async fn router_tier_and_target_constructors_cover_missing_and_legacy_endpoints() {
    let mut config = cfg();
    openrouter_def(&mut config, &["m"], 10);
    config
        .tiers
        .retain(|tier| tier.name != Tier::Cloud && tier.name != Tier::Local);
    config
        .provider
        .definition
        .retain(|definition| definition.name != "ollama");
    let app = App::new(config).expect("test setup failed");
    assert!(
        app.try_tier(
            Tier::Cloud,
            None,
            &Conversation::default(),
            &CallOpts::default(),
            &HashSet::new(),
            WalkPolicy::Standard,
        )
        .await
        .is_empty()
    );
    assert!(app.endpoint(Tier::Cloud, false).is_none());
    assert!(app.openrouter_target("m".into()).is_some());
    assert!(app.openai_fallback_target("m".into()).is_some());
    assert!(app.fallback_target("m".into()).is_some());
    assert_eq!(app.quota_cooldown(), 300);

    let mut no_cloud_config = cfg();
    no_cloud_config.cloud = None;
    no_cloud_config
        .provider
        .definition
        .retain(|definition| definition.name != "openai");
    let no_cloud_app = App::new(no_cloud_config).expect("test setup failed");
    let (endpoint, label) = no_cloud_app
        .profile_endpoint(ProfileProvider::Openai)
        .expect("built-in OpenAI endpoint");
    assert_eq!(endpoint.base_url, "https://api.openai.com/v1");
    assert_eq!(label, "api.openai.com/v1");
    assert!(
        no_cloud_app
            .profile_endpoint(ProfileProvider::Anthropic)
            .is_none()
    );
    assert!(no_cloud_app.endpoint(Tier::Cloud, true).is_none());

    let mut no_base_config = cfg();
    let cloud = no_base_config
        .tiers
        .iter_mut()
        .find(|tier| tier.name == Tier::Cloud)
        .expect("cloud tier configured");
    cloud.base_url = None;
    let no_base_app = App::new(no_base_config).expect("test setup failed");
    assert!(no_base_app.endpoint(Tier::Cloud, false).is_none());
}

#[test]
fn cycle_order_and_fallback_keys_cover_missing_configuration() {
    let mut config = cfg();
    config.cloud = None;
    config.tiers.clear();
    config
        .provider
        .definition
        .retain(|provider| provider.name != "ollama");
    let app = App::new(config).expect("test setup failed");
    assert_eq!(
        app.cycle_provider_key(&Step::Tier {
            tier: Tier::Local,
            models: None
        }),
        "local"
    );
    assert_eq!(
        app.cycle_provider_key(&Step::QuotaOpenaiFallback { model: "m".into() }),
        "openai_fallback"
    );
    assert_eq!(
        app.cycle_provider_key(&Step::QuotaFallback { model: "m".into() }),
        "quota_fallback"
    );
    assert!(!app.cycle_ollama_enabled());
    assert!(app.cycle_decision().is_err());

    let preferred = vec![
        Step::Provider {
            name: "one".into(),
            model: "a".into(),
        },
        Step::Provider {
            name: "one".into(),
            model: "a".into(),
        },
        Step::Provider {
            name: "one".into(),
            model: "b".into(),
        },
    ];
    let fallback = vec![
        Step::Provider {
            name: "one".into(),
            model: "a".into(),
        },
        Step::OpenRouter {
            model: "third".into(),
        },
    ];
    let ordered = app.order_cycle_steps(preferred, fallback);
    assert_eq!(ordered.len(), 3);
    assert!(matches!(ordered.first(), Some(Step::Provider { model, .. }) if model == "a"));
}

#[test]
fn cycle_provider_keys_follow_configured_fallbacks_and_pinned_targets() {
    let app = App::new(cfg()).expect("test setup failed");
    assert_eq!(
        app.cycle_provider_key(&Step::Tier {
            tier: Tier::Cloud,
            models: None
        }),
        "openai"
    );
    let mut compat = cfg();
    compat.tiers[0].backend = BackendKind::OpenaiCompat;
    compat.tiers[0].base_url = Some("https://gateway.example/v1/".into());
    let compat_app = App::new(compat).expect("test setup failed");
    assert_eq!(
        compat_app.cycle_provider_key(&Step::Tier {
            tier: Tier::Cloud,
            models: None
        }),
        "gateway.example/v1"
    );
    let mut pinned_ollama = cfg();
    pinned_ollama
        .provider
        .definition
        .retain(|provider| provider.name != "ollama");
    let pinned_ollama_app = App::new(pinned_ollama).expect("test setup failed");
    let pinned_ollama_step = Step::Pinned(Target::Ollama {
        tier: Tier::Local,
        host: "http://127.0.0.1:11434".into(),
        model: "m".into(),
    });
    assert_eq!(
        pinned_ollama_app.cycle_provider_key(&pinned_ollama_step),
        "ollama@127.0.0.1:11434"
    );
    assert_eq!(
        app.cycle_provider_key(&Step::QuotaOpenaiFallback { model: "m".into() }),
        "openrouter.ai/api/v1"
    );
    assert_eq!(
        app.cycle_provider_key(&Step::QuotaFallback { model: "m".into() }),
        "anthropic"
    );
    assert_eq!(
        app.cycle_provider_key(&Step::ProfileProvider {
            provider: ProfileProvider::Mistral,
            model: "m".into(),
        }),
        "mistral"
    );
    let pinned = Step::Pinned(Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: false,
        provider: "pinned-provider".into(),
        model: "m".into(),
    });
    assert_eq!(app.cycle_provider_key(&pinned), "pinned-provider");
}

#[tokio::test]
async fn advance_chain_handles_missing_targets_and_local_model_chunks() {
    let app = App::new(cfg()).expect("test setup failed");
    let active = Target::Ollama {
        tier: Tier::Local,
        host: "http://127.0.0.1:11434".into(),
        model: "active:latest".into(),
    };
    let steps = vec![
        Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["before".into(), "active".into(), "after".into()]),
        },
        Step::OpenRouter {
            model: "later".into(),
        },
    ];
    let advanced = app.advance_chain_after_target(steps, &active).await;
    assert!(
        matches!(advanced.first(), Some(Step::Tier { models: Some(models), .. }) if models == &["after"])
    );
    assert!(matches!(advanced.get(1), Some(Step::OpenRouter { model }) if model == "later"));
    assert!(
        matches!(advanced.get(2), Some(Step::Tier { models: Some(models), .. }) if models == &["before"])
    );
    assert!(
        app.advance_chain_after_target(
            vec![Step::OpenRouter {
                model: "other".into()
            }],
            &active
        )
        .await
        .is_empty()
    );

    let cloud_label = app
        .cfg
        .tier(Tier::Cloud)
        .map(|config| {
            provider_label(
                config.backend,
                config.dialect,
                config.base_url.as_deref().unwrap_or(""),
            )
        })
        .expect("cloud tier configured");
    let compat = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: false,
        provider: cloud_label,
        model: "gpt-6-luna".into(),
    };
    let cloud_steps = vec![Step::Tier {
        tier: Tier::Cloud,
        models: Some(vec!["earlier".into(), "gpt-6-luna".into(), "later".into()]),
    }];
    assert!(app.advance_chain_after_target(cloud_steps, &compat).await.iter().any(|step| matches!(step, Step::Tier { models: Some(models), .. } if models == &["later"])));
}

#[tokio::test]
async fn ollama_background_refresh_returns_on_no_hosts_and_handles_refresh_failure() {
    let mut no_hosts = cfg();
    no_hosts.tiers.clear();
    no_hosts
        .provider
        .definition
        .retain(|provider| provider.name != "ollama");
    let app = Arc::new(App::new(no_hosts).expect("test setup failed"));
    app.clone().run_ollama_background().await;

    let (host, server) = mock_http(vec![(500, "application/json", "{}".into())]);
    let mut config = ollama_config(&host, "[]", None, false);
    let provider = provider_mut(&mut config, "ollama", BackendKind::Ollama, "");
    provider.hosts = vec![host];
    provider.models.clear();
    config.router.ollama_catalog_refresh_seconds = 0;
    let refresh_app = Arc::new(App::new(config).expect("test setup failed"));
    refresh_app.clone().run_ollama_background().await;
    assert!(server.join().expect("mock server thread").len() == 1);
}

#[test]
fn provider_priority_defaults_and_all_target_endpoint_kinds_are_covered() {
    let mut config = cfg();
    config.tiers.clear();
    config.cloud = None;
    config.provider.definition.clear();
    let fallback = step_provider_priority(
        &config,
        &Step::Tier {
            tier: Tier::Remote,
            models: None,
        },
    );
    assert_eq!(fallback, config.provider_priority("ollama"));
    assert_eq!(
        step_provider_priority(&config, &Step::QuotaFallback { model: "m".into() }),
        100
    );
    assert_eq!(
        step_provider_priority(&config, &Step::QuotaOpenaiFallback { model: "m".into() }),
        config.provider_priority("openai_compat")
    );

    let mut provider_config = cfg();
    let app = App::new(provider_config.clone()).expect("test setup failed");
    for (name, backend, base_url) in [
        (
            "anthropic",
            BackendKind::Anthropic,
            "https://api.anthropic.com/v1",
        ),
        (
            "gemini",
            BackendKind::Gemini,
            "https://generativelanguage.googleapis.com/v1beta",
        ),
        ("openai", BackendKind::Openai, "https://api.openai.com/v1"),
        ("mistral", BackendKind::Mistral, "https://api.mistral.ai/v1"),
    ] {
        let definition = provider_mut(&mut provider_config, name, backend, base_url);
        definition.api_key_env = Some("TEST_KEY".into());
        let (target, endpoint) = app.provider_target(definition, "model".into());
        assert_eq!(target.model(), "model");
        assert_eq!(endpoint.kind, backend);
    }
}

#[tokio::test]
async fn compat_image_gate_and_ollama_catalog_empty_candidates_are_covered() {
    let app = App::new(cfg()).expect("test setup failed");
    let mut image_conv = Conversation::default();
    let mut message = Message::text(Role::User, "describe");
    message.images.push(ai_router::ir::Image {
        url: "https://example.test/image.png".into(),
    });
    image_conv.messages.push(message);
    let target = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: false,
        provider: "api.openai.com".into(),
        model: "unsupported-image-model".into(),
    };
    let endpoint = Endpoint {
        kind: BackendKind::OpenaiCompat,
        base_url: "https://example.invalid/v1".into(),
        key_lit: Some("test-key"),
        key_env: None,
        dialect: Dialect::Generic,
        num_ctx: None,
        image_models: &[],
        effort: None,
        thinking_level: None,
        prompt_cache: PromptCache::Off,
        max_tokens: None,
    };
    assert!(matches!(
        app.call_target_impl(
            &target,
            &image_conv,
            &CallOpts::default(),
            true,
            Some(&endpoint),
            None
        )
        .await,
        Try::Skip {
            unavailable: false,
            ..
        }
    ));

    let (host, server) = mock_http(vec![(200, "application/json", r#"{"models":[]}"#.into())]);
    let catalog_app = App::new(ollama_config(&host, "[]", None, false)).expect("test setup failed");
    let result = catalog_app
        .try_tier(
            Tier::Local,
            None,
            &Conversation::default(),
            &CallOpts::default(),
            &HashSet::new(),
            WalkPolicy::Standard,
        )
        .await;
    assert!(
        matches!(result.as_slice(), [(_, Try::Skip { why, unavailable: false })] if why.contains("no installed Ollama models"))
    );
    assert_eq!(server.join().expect("mock server thread").len(), 1);
}

#[test]
fn chat_cache_key_uses_provider_context_when_local_tier_is_absent() {
    let mut config = cfg();
    config.tiers.retain(|tier| tier.name != Tier::Local);
    config
        .cache
        .as_mut()
        .expect("cache config present")
        .path
        .clear();
    let provider = provider_mut(&mut config, "ollama", BackendKind::Ollama, "");
    provider.num_ctx = Some(8192);
    let app = App::new(config).expect("test setup failed");
    let target = Target::Ollama {
        tier: Tier::Local,
        host: "http://localhost:11434".into(),
        model: "model".into(),
    };
    assert!(
        app.chat_key(
            &target,
            &Conversation::default(),
            &CallOpts::default(),
            None
        )
        .is_some()
    );
}

#[test]
fn profile_provider_step_matching_uses_legacy_and_builtin_endpoints() {
    let mut config = cfg();
    config
        .provider
        .definition
        .retain(|provider| provider.name != "anthropic");
    let app = App::new(config).expect("test setup failed");
    let target = app
        .profile_endpoint(ProfileProvider::Anthropic)
        .map(|(_, label)| Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: label,
            model: "claude-haiku-5-5".into(),
        })
        .expect("legacy Anthropic fallback configured");
    assert!(app.step_matches_target(
        &Step::ProfileProvider {
            provider: ProfileProvider::Anthropic,
            model: "claude-haiku-5-5".into(),
        },
        &target
    ));
}

#[tokio::test]
async fn advance_chain_discovers_installed_models_and_tolerates_tag_errors() {
    for (response, expect_advanced) in [
        (
            r#"{"models":[{"name":"before:latest"},{"name":"active:latest"},{"name":"after:latest"}]}"#,
            true,
        ),
        (r#"{"error":"offline"}"#, false),
    ] {
        let status = if expect_advanced { 200 } else { 500 };
        let (host, server) = mock_http(vec![(status, "application/json", response.into())]);
        let config = ollama_config(&host, "[]", None, false);
        let app = App::new(config).expect("test setup failed");
        let active = Target::Ollama {
            tier: Tier::Local,
            host,
            model: "active:latest".into(),
        };
        let result = app
            .advance_chain_after_target(
                vec![Step::Tier {
                    tier: Tier::Local,
                    models: None,
                }],
                &active,
            )
            .await;
        assert_eq!(!result.is_empty(), expect_advanced);
        assert_eq!(server.join().expect("mock server thread").len(), 1);
    }

    let (host, server) = mock_http(vec![(
        200,
        "application/json",
        r#"{"models":[{"name":"other:latest"}]}"#.into(),
    )]);
    let app = App::new(ollama_config(&host, "[]", None, false)).expect("test setup failed");
    let active = Target::Ollama {
        tier: Tier::Local,
        host,
        model: "active:latest".into(),
    };
    let result = app
        .advance_chain_after_target(
            vec![Step::Tier {
                tier: Tier::Local,
                models: Some(Vec::new()),
            }],
            &active,
        )
        .await;
    assert!(
        result.is_empty(),
        "an unmatched active model must not restart the chain"
    );
    assert_eq!(server.join().expect("mock server thread").len(), 1);
}

/// A real `reqwest::Error`: a relative URL cannot become a request.
fn reqwest_builder_error() -> reqwest::Error {
    reqwest::Client::new()
        .get("not a url")
        .build()
        .expect_err("a relative URL should not build a request")
}

#[test]
fn client_builder_propagates_lan_and_cloud_errors() {
    let lan_error = build_clients(
        || Err(reqwest_builder_error()),
        || Ok(reqwest::Client::new()),
    );
    assert!(lan_error.is_err());

    let cloud_error = build_clients(
        || Ok(reqwest::Client::new()),
        || Err(reqwest_builder_error()),
    );
    assert!(cloud_error.is_err());
}

#[test]
fn cycle_selector_errors_and_coverage_ladder_choose_provider_paths() {
    let mut config = cfg();
    config.global.cycling_models_order = vec!["missing.alias".into()];
    let app = App::new(config).expect("test setup failed");
    assert!(app.chain_for("cycle", &Conversation::default()).is_err());

    let mut ladder_config = cfg();
    ladder_config.coverage.ladder = vec![
        ai_router::config::LadderRung {
            provider: ai_router::config::LadderProvider::Anthropic,
            model: "claude-test".into(),
        },
        ai_router::config::LadderRung {
            provider: ai_router::config::LadderProvider::Openai,
            model: "gpt-test".into(),
        },
    ];
    let ladder_app = App::new(ladder_config).expect("test setup failed");
    let steps = ladder_app.coverage_decision(&Conversation::default()).steps;
    assert!(matches!(
        steps.first(),
        Some(Step::ProfileProvider {
            provider: ProfileProvider::Anthropic,
            ..
        })
    ));
    assert!(steps.iter().any(|step| matches!(
        step,
        Step::ProfileProvider {
            provider: ProfileProvider::Openai,
            ..
        }
    )));

    let mut no_cloud_config = cfg();
    no_cloud_config.cloud = None;
    no_cloud_config.coverage.ladder = vec![ai_router::config::LadderRung {
        provider: ai_router::config::LadderProvider::Anthropic,
        model: "claude-test".into(),
    }];
    let no_cloud_app = App::new(no_cloud_config).expect("test setup failed");
    assert!(matches!(
        no_cloud_app
            .coverage_decision(&Conversation::default())
            .steps
            .first(),
        Some(Step::Tier {
            tier: Tier::Cloud,
            ..
        })
    ));
}

#[test]
fn startup_host_selection_preserves_provider_fallback_and_distinct_hosts() {
    let mut config = cfg();
    let provider = provider_mut(&mut config, "ollama", BackendKind::Ollama, "");
    provider.hosts = vec!["http://127.0.0.1:11434".into()];
    provider.models.clear();
    config.tiers = vec![ai_router::config::TierConfig {
        name: Tier::Local,
        backend: BackendKind::Ollama,
        base_url: None,
        api_key_env: None,
        api_key: None,
        hosts: vec![
            "http://127.0.0.1:11434".into(),
            "http://127.0.0.1:11435".into(),
        ],
        models: vec!["tier-model".into()],
        image_models: Vec::new(),
        num_ctx: None,
        keep_alive: None,
        think: None,
        supports_tools: None,
        effort: None,
        thinking_level: None,
        max_tokens: None,
        dialect: Dialect::Generic,
        prompt_cache: PromptCache::Off,
    }];
    let mut empty_remote = config.tiers[0].clone();
    empty_remote.name = Tier::Remote;
    empty_remote.hosts = vec!["http://127.0.0.1:11434".into()];
    empty_remote.models.clear();
    config.tiers.push(empty_remote);
    let app = App::new(config).expect("test setup failed");
    let hosts = app.ollama_startup_hosts();
    assert_eq!(hosts.len(), 2);
    assert!(
        hosts
            .iter()
            .any(|(host, models)| host.ends_with(":11434") && models.as_ref() == ["tier-model"])
    );
    assert!(
        hosts
            .iter()
            .any(|(host, models)| host.ends_with(":11435") && models.as_ref() == ["tier-model"])
    );
}

#[tokio::test]
async fn unchanged_catalog_skips_warmup_and_configured_warmup_loads_model() {
    let model = "warm-model:latest";
    let (host, server) = mock_http(vec![
        (
            200,
            "application/json",
            format!("{{\"models\":[{{\"name\":\"{model}\"}}]}}"),
        ),
        (200, "application/json", r#"{"models":[]}"#.into()),
        (200, "application/json", r#"{"models":[]}"#.into()),
        (
            200,
            "application/json",
            r#"{"response":"","done":true}"#.into(),
        ),
    ]);
    let mut config = ollama_config(&host, "[]", None, false);
    let provider = provider_mut(&mut config, "ollama", BackendKind::Ollama, "");
    provider.hosts = vec![host.clone()];
    provider.models = vec![model.to_owned()];
    config.router.ollama_catalog_refresh_seconds = 0;
    let app = App::new(config).expect("test setup failed");
    let host_config = vec![(
        Cow::Borrowed(host.as_str()),
        Arc::<[String]>::from(vec![model.to_owned()]),
    )];
    app.refresh_ollama_catalog(&host)
        .await
        .expect("initial refresh");
    app.refresh_ollama_hosts(&host_config, false).await;
    app.refresh_ollama_hosts(&host_config, true).await;
    app.warm_first_ollama_model(&host, &[model.to_owned()], &[model.to_owned()])
        .await;
    app.warm_first_ollama_model(&host, &[], &[model.to_owned()])
        .await;
    let requests = server.join().expect("mock server thread");
    assert_eq!(requests.len(), 4);
}

#[tokio::test]
async fn walk_skips_unconfigured_steps_and_rejects_disabled_provider_tiers() {
    let mut config = cfg();
    config.cloud = None;
    config.provider.definition.clear();
    let app = App::new(config).expect("test setup failed");
    let steps = vec![
        Step::Provider {
            name: "missing".into(),
            model: "m".into(),
        },
        Step::OpenRouter { model: "m".into() },
        Step::QuotaOpenaiFallback { model: "m".into() },
        Step::QuotaFallback { model: "m".into() },
        Step::ProfileProvider {
            provider: ProfileProvider::Anthropic,
            model: "m".into(),
        },
        Step::Tier {
            tier: Tier::Cloud,
            models: None,
        },
    ];
    assert!(
        app.walk(steps, &Conversation::default(), &CallOpts::default())
            .await
            .is_err()
    );

    let mut disabled_openai_config = cfg();
    disabled_openai_config.provider.definition.clear();
    provider_mut(
        &mut disabled_openai_config,
        "openai",
        BackendKind::Openai,
        "https://api.openai.com/v1",
    )
    .enabled = false;
    let disabled_openai_app = App::new(disabled_openai_config).expect("test setup failed");
    assert!(
        disabled_openai_app
            .try_tier(
                Tier::Cloud,
                None,
                &Conversation::default(),
                &CallOpts::default(),
                &HashSet::new(),
                WalkPolicy::Standard,
            )
            .await
            .is_empty()
    );

    let mut blocked_config = cfg();
    let cloud_tier = blocked_config
        .tiers
        .iter_mut()
        .find(|tier| tier.name == Tier::Cloud)
        .expect("cloud tier configured");
    cloud_tier.backend = BackendKind::OpenaiCompat;
    cloud_tier.base_url = Some("https://blocked.example/v1".into());
    let blocked_provider = provider_mut(
        &mut blocked_config,
        "example",
        BackendKind::OpenaiCompat,
        "https://blocked.example/v1",
    );
    blocked_provider.enabled = false;
    blocked_provider.models = vec!["m".into()];
    let blocked_app = App::new(blocked_config).expect("test setup failed");
    assert!(
        blocked_app
            .try_tier(
                Tier::Cloud,
                None,
                &Conversation::default(),
                &CallOpts::default(),
                &HashSet::new(),
                WalkPolicy::Standard,
            )
            .await
            .is_empty()
    );

    let mut local_provider_config = cfg();
    local_provider_config
        .tiers
        .retain(|tier| tier.name != Tier::Local);
    let ollama_provider = provider_mut(
        &mut local_provider_config,
        "ollama",
        BackendKind::Ollama,
        "",
    );
    ollama_provider.models = vec!["provider-model".into()];
    ollama_provider.hosts = vec!["http://127.0.0.1:1".into()];
    let local_provider_app = App::new(local_provider_config).expect("test setup failed");
    let outcome = local_provider_app
        .try_tier(
            Tier::Local,
            None,
            &Conversation::default(),
            &CallOpts::default(),
            &HashSet::new(),
            WalkPolicy::Standard,
        )
        .await;
    assert!(!outcome.is_empty());

    let mut no_provider_config = cfg();
    no_provider_config.provider.definition.clear();
    no_provider_config
        .tiers
        .retain(|tier| tier.name != Tier::Local);
    let no_provider_app = App::new(no_provider_config).expect("test setup failed");
    let absent = Target::Ollama {
        tier: Tier::Local,
        host: "http://localhost:11434".into(),
        model: "m".into(),
    };
    assert!(!no_provider_app.tier_matches_target(Tier::Local, &absent));

    let mut no_cloud_config = cfg();
    no_cloud_config.cloud = None;
    no_cloud_config
        .tiers
        .retain(|tier| tier.name != Tier::Cloud);
    let no_cloud_app = App::new(no_cloud_config).expect("test setup failed");
    assert!(no_cloud_app.endpoint(Tier::Cloud, false).is_none());

    let mut openai_config = cfg();
    openai_config
        .cloud
        .as_mut()
        .expect("cloud config")
        .openai_fallback = None;
    openai_config.provider.definition.clear();
    let provider = provider_mut(
        &mut openai_config,
        "openai",
        BackendKind::Openai,
        "https://api.openai.com/v1",
    );
    provider.image_models = vec!["vision-model".into()];
    let openai_app = App::new(openai_config).expect("test setup failed");
    let (endpoint, _) = openai_app
        .profile_endpoint(ProfileProvider::Openai)
        .expect("OpenAI profile endpoint");
    assert_eq!(endpoint.image_models, ["vision-model"]);
}

#[tokio::test]
async fn background_catalog_refresh_ticks_and_uses_provider_hosts_for_empty_tiers() {
    let (host, server) = mock_http(vec![
        (200, "application/json", r#"{"models":[]}"#.into()),
        (200, "application/json", r#"{"models":[]}"#.into()),
    ]);
    let mut config = ollama_config(&host, "[]", None, false);
    let provider = provider_mut(&mut config, "ollama", BackendKind::Ollama, "");
    provider.hosts = vec![host];
    config.tiers[0].hosts.clear();
    config.router.ollama_catalog_refresh_seconds = 1;
    let app = Arc::new(App::new(config).expect("test setup failed"));
    let task = tokio::spawn(Arc::clone(&app).run_ollama_background());
    tokio::time::sleep(Duration::from_millis(1100)).await;
    task.abort();
    let aborted = task.await;
    assert!(
        matches!(aborted, Err(ref error) if error.is_cancelled()),
        "the aborted refresh task should report cancellation"
    );
    assert_eq!(server.join().expect("mock server thread").len(), 2);
}

#[test]
fn cycle_order_fallback_dedup_and_unconfigured_ollama_paths_are_covered() {
    let mut config = cfg();
    config.global.cycling_models_order.clear();
    openrouter_def(&mut config, &["m"], 10);
    let app = App::new(config).expect("test setup failed");
    assert!(app.cycle_decision().is_ok());

    let preferred = vec![Step::Provider {
        name: "provider".into(),
        model: "first".into(),
    }];
    let fallback = vec![
        Step::Provider {
            name: "provider".into(),
            model: "first".into(),
        },
        Step::Provider {
            name: "provider".into(),
            model: "second".into(),
        },
        Step::OpenRouter {
            model: "third".into(),
        },
    ];
    let ordered = app.order_cycle_steps(preferred, fallback);
    assert_eq!(ordered.len(), 3);

    let mut provider_only_config = cfg();
    provider_only_config
        .tiers
        .retain(|tier| tier.name != Tier::Local);
    provider_only_config.provider.definition.clear();
    provider_mut(&mut provider_only_config, "ollama", BackendKind::Ollama, "").hosts =
        vec!["http://127.0.0.1:11434".into()];
    let provider_only_app = App::new(provider_only_config).expect("test setup failed");
    assert!(provider_only_app.cycle_decision().is_ok());
}

#[tokio::test]
async fn advance_chain_uses_provider_models_when_the_local_tier_is_absent() {
    let mut config = cfg();
    config.tiers.retain(|tier| tier.name != Tier::Local);
    let provider = provider_mut(&mut config, "ollama", BackendKind::Ollama, "");
    provider.models = vec!["active:latest".into(), "later:latest".into()];
    provider.hosts = vec!["http://127.0.0.1:11434".into()];
    let app = App::new(config).expect("test setup failed");
    let active = Target::Ollama {
        tier: Tier::Local,
        host: "http://127.0.0.1:11434".into(),
        model: "active:latest".into(),
    };
    let chain = app
        .advance_chain_after_target(
            vec![Step::Tier {
                tier: Tier::Local,
                models: None,
            }],
            &active,
        )
        .await;
    assert!(
        matches!(chain.first(), Some(Step::Tier { models: Some(models), .. }) if models == &["later:latest"])
    );
}

#[test]
fn coverage_ladder_checks_anthropic_dialect_and_provider_only_local_availability() {
    let mut config = cfg();
    if let Some(fallback) = config
        .cloud
        .as_mut()
        .and_then(|cloud| cloud.quota_fallback.as_mut())
    {
        fallback.backend = BackendKind::OpenaiCompat;
        fallback.dialect = Dialect::Anthropic;
    }
    config.coverage.ladder = vec![ai_router::config::LadderRung {
        provider: ai_router::config::LadderProvider::Anthropic,
        model: "claude-test".into(),
    }];
    let app = App::new(config).expect("test setup failed");
    assert!(matches!(
        app.coverage_decision(&Conversation::default())
            .steps
            .first(),
        Some(Step::ProfileProvider {
            provider: ProfileProvider::Anthropic,
            ..
        })
    ));

    let mut no_local_config = cfg();
    no_local_config
        .tiers
        .retain(|tier| tier.name != Tier::Local);
    let provider = provider_mut(&mut no_local_config, "ollama", BackendKind::Ollama, "");
    provider.hosts = vec!["http://127.0.0.1:11434".into()];
    let no_local_app = App::new(no_local_config).expect("test setup failed");
    assert!(
        no_local_app
            .coverage_decision(&Conversation::default())
            .steps
            .iter()
            .any(|step| matches!(
                step,
                Step::Tier {
                    tier: Tier::Local,
                    ..
                }
            ))
    );
}

#[tokio::test]
async fn walk_continues_past_missing_fallbacks_and_disabled_provider_models() {
    let mut config = cfg();
    config.cloud.as_mut().expect("cloud config").openai_fallback = None;
    config.cloud.as_mut().expect("cloud config").quota_fallback = None;
    let cloud = config
        .tiers
        .iter_mut()
        .find(|tier| tier.name == Tier::Cloud)
        .expect("cloud tier configured");
    cloud.models = vec!["missing-key-model".into()];
    cloud.api_key = None;
    cloud.api_key_env = Some("AI_ROUTER_TEST_UNSET_KEY".into());
    let provider = provider_mut(
        &mut config,
        "disabled-provider",
        BackendKind::OpenaiCompat,
        "https://disabled.example/v1",
    );
    provider.enabled = false;
    provider.models = vec!["blocked-model".into()];
    let app = App::new(config).expect("test setup failed");
    let steps = vec![
        Step::Tier {
            tier: Tier::Cloud,
            models: Some(vec!["missing-key-model".into()]),
        },
        Step::QuotaOpenaiFallback {
            model: "missing-openai-fallback".into(),
        },
        Step::QuotaFallback {
            model: "missing-quota-fallback".into(),
        },
        Step::Provider {
            name: "disabled-provider".into(),
            model: "blocked-model".into(),
        },
    ];
    assert!(
        app.walk(steps, &Conversation::default(), &CallOpts::default())
            .await
            .is_err()
    );
}

#[test]
fn app_propagates_client_builder_failures() {
    let result = App::with_client_builder(cfg(), |_, _| Err(reqwest_builder_error()));
    assert!(
        matches!(&result, Err(AppError::Client(_))),
        "a client builder failure should surface as AppError::Client"
    );
    assert!(
        matches!(result, Err(error) if error.to_string() == "building an HTTP client"),
        "the client error should say what was being built"
    );
}

#[test]
fn cycle_decision_builds_an_ollama_tier_from_a_provider_alias() {
    let mut config = cfg();
    config.global.cycling_models_order = vec!["ollama.local".into()];
    let provider = provider_mut(&mut config, "ollama", BackendKind::Ollama, "");
    provider
        .aliases
        .insert("local".into(), "llama:latest".into());
    provider.models = vec!["llama:latest".into()];
    provider.hosts = vec!["http://127.0.0.1:11434".into()];
    let app = App::new(config).expect("test setup failed");
    let decision = app.cycle_decision().expect("Ollama cycle selector");
    assert!(matches!(
        decision.steps.first(),
        Some(Step::Tier {
            tier: Tier::Local,
            models: Some(models)
        }) if models == &["llama:latest"]
    ));
}

#[tokio::test]
async fn public_ollama_apis_cover_probe_failure_image_skip_and_discovered_cycle_models() {
    let dead_host = "http://127.0.0.1:1";
    let dead_app =
        App::new(ollama_config(dead_host, "[]", None, false)).expect("test setup failed");
    assert!(
        !dead_app
            .ollama_has_capability(dead_host, "missing-model", "vision")
            .await,
        "an unreachable capability probe should report unsupported"
    );

    let (host, server) = mock_http(vec![
        (
            200,
            "application/json",
            r#"{"models":[{"name":"visionless:latest"}]}"#.into(),
        ),
        (
            200,
            "application/json",
            r#"{"capabilities":["completion"]}"#.into(),
        ),
    ]);
    let app = App::new(ollama_config(&host, "[\"visionless:latest\"]", None, false))
        .expect("test setup failed");
    let mut conversation = Conversation::default();
    let mut image_message = Message::text(Role::User, "describe this");
    image_message.images.push(ai_router::ir::Image {
        url: "https://example.test/image.png".into(),
    });
    conversation.messages.push(image_message);
    let failure = match app
        .walk(
            vec![Step::Tier {
                tier: Tier::Local,
                models: None,
            }],
            &conversation,
            &CallOpts::default(),
        )
        .await
    {
        Ok(_) => panic!("a model without vision support must be skipped"),
        Err(failure) => failure,
    };
    assert!(
        failure.message().contains("model does not support images"),
        "the public route should explain why the image candidate was skipped"
    );
    assert_eq!(server.join().expect("mock server thread").len(), 2);

    let model = "discovered:latest";
    let (catalog_host, catalog_server) = mock_http(vec![(
        200,
        "application/json",
        format!(r#"{{"models":[{{"name":"{model}"}}]}}"#),
    )]);
    let mut config = ollama_config(&catalog_host, "[]", None, false);
    config.tiers[0].hosts = vec![catalog_host.clone(), catalog_host.clone()];
    let catalog_app = App::new(config).expect("test setup failed");
    let installed = catalog_app
        .ollama_tags(&catalog_host)
        .await
        .expect("the catalog request should succeed");
    assert_eq!(installed.as_ref(), [model]);
    let decision = catalog_app
        .chain_for("cycle", &Conversation::default())
        .expect("the public cycle decision should include discovered models");
    assert!(matches!(
        decision.steps.as_slice(),
        [Step::Tier {
            tier: Tier::Local,
            models: Some(models)
        }] if models == &[model]
    ));
    assert_eq!(catalog_server.join().expect("mock server thread").len(), 1);
}

#[tokio::test]
async fn public_walk_skips_ollama_model_when_context_limit_is_too_small() {
    let (host, server) = mock_http(vec![(
        200,
        "application/json",
        r#"{"models":[{"name":"small-context:latest"}]}"#.into(),
    )]);
    let app = App::new(ollama_config(
        &host,
        r#"["small-context:latest"]"#,
        None,
        false,
    ))
    .expect("test setup failed");
    let mut conversation = Conversation::default();
    conversation.messages.push(Message::text(
        Role::User,
        "This prompt is longer than one token.",
    ));

    let failure = match app
        .walk(
            vec![Step::Tier {
                tier: Tier::Local,
                models: None,
            }],
            &conversation,
            &CallOpts {
                num_ctx: Some(1),
                ..CallOpts::default()
            },
        )
        .await
    {
        Ok(_) => panic!("the model should be skipped when its context limit is too small"),
        Err(failure) => failure,
    };
    assert!(failure.message().contains("exceed num_ctx 1"));
    assert_eq!(server.join().expect("mock server thread").len(), 1);
}

#[tokio::test]
async fn public_pinned_walk_resolves_ambiguous_and_missing_provider_endpoints() {
    let response = concat!(
        "data: ",
        r#"{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#,
        "\n\ndata: [DONE]\n\n"
    );
    for duplicate_definition in [false, true] {
        let (host, server) = mock_http(vec![(200, "text/event-stream", response.into())]);
        let base_url = format!("{host}/v1");
        let mut config = cfg();
        let provider = provider_mut(
            &mut config,
            "pinned-provider",
            BackendKind::OpenaiCompat,
            &base_url,
        );
        provider.api_key = Some("test-key".into());
        provider.models = vec!["pinned-model".into()];
        if duplicate_definition {
            let duplicate = provider_mut(
                &mut config,
                "duplicate-provider",
                BackendKind::OpenaiCompat,
                &base_url,
            );
            duplicate.api_key = Some("test-key".into());
        }
        let cloud = config
            .tiers
            .iter_mut()
            .find(|tier| tier.name == Tier::Cloud)
            .expect("cloud tier configured");
        cloud.base_url = Some(base_url);
        cloud.api_key = Some("test-key".into());
        cloud.api_key_env = None;
        let app = App::new(config).expect("test setup failed");
        let target = Target::Compat {
            tier: Tier::Cloud,
            quota_fallback: false,
            provider: host
                .strip_prefix("http://")
                .expect("mock server uses HTTP")
                .to_owned()
                + "/v1",
            model: "pinned-model".into(),
        };
        let started = app
            .walk(
                vec![Step::Pinned(target)],
                &Conversation::default(),
                &CallOpts::default(),
            )
            .await
            .expect("a pinned target should resolve through the configured endpoint");
        assert_eq!(started.target.model(), "pinned-model");
        let requests = server.join().expect("mock server thread");
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].0, "/v1/chat/completions");
    }

    let mut config = cfg();
    config.cloud = None;
    config.tiers.retain(|tier| tier.name != Tier::Cloud);
    config.provider.definition.clear();
    let app = App::new(config).expect("test setup failed");
    let target = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: false,
        provider: "unconfigured.example/v1".into(),
        model: "unavailable-model".into(),
    };
    let failure = match app
        .walk(
            vec![Step::Pinned(target)],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await
    {
        Ok(_) => panic!("a pinned target without an endpoint must fail"),
        Err(failure) => failure,
    };
    assert!(
        failure.message().contains("no endpoint is configured"),
        "the failure should identify the missing pinned endpoint"
    );
}

#[test]
fn display_backend_labels_use_https_for_secure_endpoints() {
    let mut config = cfg();
    provider_mut(
        &mut config,
        "secure",
        BackendKind::OpenaiCompat,
        "https://api.example.com/v1",
    );
    let app = App::new(config).expect("test setup failed");
    let definition = app
        .cfg
        .provider("secure")
        .expect("provider definition is present");
    let (target, _) = app.provider_target(definition, "model".into());

    assert_eq!(
        app.display_backend_label(&target),
        "https://api.example.com/v1",
        "an https endpoint should keep the https scheme in its display label"
    );
}

#[test]
fn display_backend_labels_presume_https_for_unknown_providers() {
    let app = App::new(cfg()).expect("test setup failed");
    let target = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: false,
        provider: "gateway.internal:9000/v1".into(),
        model: "model".into(),
    };

    assert_eq!(
        app.display_backend_label(&target),
        "https://gateway.internal:9000/v1",
        "a provider without a configured endpoint should display as an https URL"
    );
}

#[test]
fn tier_model_lists_match_compat_targets_by_model_name() {
    let app = App::new(cfg()).expect("test setup failed");
    let step = Step::Tier {
        tier: Tier::Cloud,
        models: Some(vec!["gpt-6-luna".into()]),
    };
    let target = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: false,
        provider: "openai".into(),
        model: "gpt-6-luna".into(),
    };

    assert!(
        app.step_matches_target(&step, &target),
        "a tier step with a model list should match a compat target on the same model"
    );
}

#[test]
fn tier_model_lists_reject_compat_targets_with_other_models() {
    let app = App::new(cfg()).expect("test setup failed");
    let step = Step::Tier {
        tier: Tier::Cloud,
        models: Some(vec!["gpt-6-luna".into()]),
    };
    let target = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: false,
        provider: "openai".into(),
        model: "claude-haiku-5-5".into(),
    };

    assert!(
        !app.step_matches_target(&step, &target),
        "a tier step with a model list should not match a compat target on a different model"
    );
}

#[tokio::test]
async fn cycle_marks_remaining_models_skipped_for_a_provider_only_ollama_definition() {
    let mut config = Config::from_toml_str(EXAMPLE).expect("test setup failed");
    config
        .cache
        .as_mut()
        .expect("the cycle example has a [cache]")
        .path
        .clear();
    let ollama = config
        .provider
        .definition
        .iter_mut()
        .find(|provider| provider.name == "ollama")
        .expect("test setup failed");
    ollama.hosts = vec!["http://127.0.0.1:1".into()];
    assert!(config.tier(Tier::Local).is_none());
    let app = App::new(config).expect("test setup failed");

    let Err(failure) = app
        .walk_cycle(
            vec![
                Step::Tier {
                    tier: Tier::Local,
                    models: Some(vec!["lfm3:latest".into()]),
                },
                Step::Tier {
                    tier: Tier::Local,
                    models: Some(vec!["gemma4:26b".into()]),
                },
            ],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await
    else {
        panic!("the only Ollama host is unreachable, so the cycle must fail");
    };

    assert_eq!(failure.attempts.len(), 2, "{failure:?}");
    assert!(
        failure.attempts[0].contains("127.0.0.1:1") && failure.attempts[0].contains("lfm3:latest"),
        "the first local step should try the provider's host: {failure:?}"
    );
    assert_eq!(
        failure.attempts[1], "provider ollama: skipped after it was unavailable",
        "the second local step should be skipped under the Ollama provider's name"
    );
}

#[tokio::test]
async fn auto_cycle_retries_host_after_auto_opens_breaker() {
    let (host, server) = mock_http(vec![
        (
            503,
            "application/json",
            r#"{"error":"auto failure"}"#.into(),
        ),
        (
            503,
            "application/json",
            r#"{"error":"cycle failure"}"#.into(),
        ),
    ]);
    let app = App::new(ollama_config(&host, r#"["bad"]"#, None, false)).expect("test setup failed");
    cache_ollama_state(&app, &host, &["bad:latest"]);

    let Err(failure) = app
        .walk_auto_with_cycle(
            "auto:local",
            vec![Step::Tier {
                tier: Tier::Local,
                models: Some(vec!["bad".into()]),
            }],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await
    else {
        panic!("both auto and cycle should receive a 503");
    };

    assert_eq!(failure.attempts.len(), 2, "{failure:?}");
    assert!(
        failure.attempts[0].starts_with("auto exhausted all models"),
        "{failure:?}"
    );
    assert!(
        failure.attempts[1].contains("cycle failure"),
        "cycle must retry the host despite auto's open circuit: {failure:?}"
    );
    assert!(
        failure
            .last_error
            .as_ref()
            .is_some_and(|error| error.to_string().contains("cycle failure")),
        "the last error must come from the cycle's actual attempt: {failure:?}"
    );
    let requests = server.join().expect("mock server thread");
    assert_eq!(
        requests.len(),
        2,
        "auto and cycle must each attempt the host"
    );
}

#[tokio::test]
async fn auto_failure_without_backend_error_stays_error_when_cycle_has_none() {
    let mut config = cfg();
    config.tiers.retain(|tier| tier.name != Tier::Local);
    let key_env = format!("AI_ROUTER_TEST_NO_KEY_{}", uuid::Uuid::new_v4());
    config.global.cycling_models_order = vec!["cycle-only.model".into()];
    let provider = provider_mut(
        &mut config,
        "cycle-only",
        BackendKind::OpenaiCompat,
        "http://127.0.0.1:1/v1",
    );
    provider.api_key_env = Some(key_env);
    provider.models = vec!["model".into()];
    let app = App::new(config).expect("test setup failed");
    let conv = Conversation::default();
    let cycle_steps = app
        .chain_for("cycle", &conv)
        .expect("configured cycle selector")
        .steps;
    assert!(
        matches!(
            cycle_steps.as_slice(),
            [Step::Provider { name, model }] if name == "cycle-only" && model == "model"
        ),
        "unexpected cycle decision: {cycle_steps:?}"
    );

    let Err(failure) = app
        .walk_auto_with_cycle(
            "auto:local",
            vec![Step::Provider {
                name: "cycle-only".into(),
                model: "model".into(),
            }],
            &conv,
            &CallOpts::default(),
        )
        .await
    else {
        panic!("both walks should skip the provider because no API key is configured");
    };

    assert!(
        failure.last_error.is_none(),
        "skipped candidates should not produce a backend error: {failure:?}"
    );
    assert!(
        failure.attempts[0].starts_with("auto exhausted all models"),
        "the auto failure should be prepended to the cycle failure: {failure:?}"
    );
    assert!(
        failure
            .attempts
            .iter()
            .any(|attempt| attempt.contains("no API key")),
        "both routing attempts should report the missing key: {failure:?}"
    );
}

#[tokio::test]
async fn auto_keeps_the_cycle_response_when_the_restart_fails() {
    let success = concat!(
        r#"{"message":{"role":"assistant","content":"ok"},"done":false}"#,
        "\n",
        r#"{"done":true}"#,
        "\n"
    );
    let (host, server) = mock_http(vec![
        (
            503,
            "application/json",
            r#"{"error":"temporary failure"}"#.into(),
        ),
        (200, "application/x-ndjson", success.into()),
        (
            503,
            "application/json",
            r#"{"error":"temporary failure"}"#.into(),
        ),
    ]);
    let app = App::new(ollama_config(&host, r#"["m"]"#, None, false)).expect("test setup failed");
    cache_ollama_state(&app, &host, &["m:latest"]);

    let started = app
        .walk_auto_with_cycle(
            "auto:local",
            vec![Step::Tier {
                tier: Tier::Local,
                models: Some(vec!["m".into()]),
            }],
            &Conversation::default(),
            &CallOpts::default(),
        )
        .await
        .expect("the cycle should succeed after auto fails and be kept when the restart fails");

    assert_eq!(started.target.model(), "m:latest");
    assert!(
        started
            .skipped
            .iter()
            .any(|entry| entry.contains("auto exhausted all models")
                && entry.contains("restarting auto:local")),
        "the cycle success should note the restart: {:?}",
        started.skipped
    );
    assert!(
        started
            .skipped
            .iter()
            .any(|entry| entry.contains("auto:local retry failed; retaining cycle response")),
        "a failed restart should keep the cycle response: {:?}",
        started.skipped
    );
    let requests = server.join().expect("mock server thread");
    assert_eq!(
        requests.len(),
        3,
        "auto, cycle and the restart each call the host once"
    );
}
