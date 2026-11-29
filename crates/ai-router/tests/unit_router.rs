#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::router`, exercising the public API.

use super::*;
use ai_router::ir::{Message, Role};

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
    let mut c = Config::from_toml_str(&text).expect("test setup failed");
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
    Config::from_toml_str(&text).expect("test setup failed")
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
        .expect("test setup failed")
        .quota_fallback
        .as_mut()
        .expect("test setup failed");
    fallback.backend = BackendKind::OpenaiCompat;
    fallback.base_url = "https://api.cortecs.ai/v1".into();
    provider_mut(
        &mut config,
        "cortecs",
        BackendKind::OpenaiCompat,
        "https://api.cortecs.ai/v1",
    )
    .priority = 3;
    let app = App::new(config).expect("test setup failed");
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
            .expect("test setup failed");
        cloud.backend = backend;
        cloud.base_url = Some(format!("{base}/v1"));
        cloud.api_key = Some("test-key".into());
        cloud.api_key_env = None;
        cloud.models = vec![model.into()];
        let app = App::new(config).expect("test setup failed");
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
        let requests = server.join().expect("test setup failed");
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
    let app = App::new(config.clone()).expect("test setup failed");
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
    let app = App::new(config).expect("test setup failed");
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
        .expect("test setup failed");
    cloud.backend = BackendKind::OpenaiCompat;
    cloud.base_url = Some("https://api.cortecs.invalid/v1".into());
    provider_mut(
        &mut config,
        "cortecs",
        BackendKind::OpenaiCompat,
        "https://api.cortecs.invalid/v1",
    )
    .enabled = false;
    let app = App::new(config).expect("test setup failed");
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

    let app =
        App::new(ollama_config(host, r#"["blocked"]"#, None, false)).expect("test setup failed");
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
    let app = App::new(config).expect("test setup failed");
    let error = app
        .chain_for("cycle", &Conversation::default())
        .expect_err("test setup failed");
    assert!(error.contains("cycle mode has no enabled configured models"));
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
    let steps = auto_chain(&app.cfg, Tier::Local, Restrict::None);
    assert_eq!(tiers(&steps), ["local", "remote", "cloud"]);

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
    let app = App::new(c).expect("test setup failed");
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
        .expect("test setup failed");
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
        .expect("test setup failed");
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
    let app = App::new(config).expect("test setup failed");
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
    assert_eq!(remaining_openrouter, ["last", "first"]);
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

    conv.messages
        .push(Message::text(Role::Tool, "lines 99.00%"));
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
    let mut config = Config::from_toml_str(CYCLE_EXAMPLE).expect("test setup failed");
    config
        .provider
        .definition
        .iter_mut()
        .find(|provider| provider.name == "ollama")
        .expect("test setup failed")
        .enabled = true;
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
    let d = app
        .chain_for("anthropic/claude-haiku-5-5", &conv)
        .expect("test setup failed");
    assert_eq!(
        d.steps,
        vec![Step::ProfileProvider {
            provider: ProfileProvider::Anthropic,
            model: "claude-haiku-5-5".into()
        }]
    );
    let err = app
        .chain_for("gemini/gemini-2.5-pro", &conv)
        .expect_err("test setup failed");
    assert!(err.contains("gemini is not configured"), "{err}");
    assert!(
        app.chain_for("gpt-9", &conv)
            .expect_err("test setup failed")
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
    let app = App::new(config).expect("test setup failed");
    let definition = app.cfg.provider("nebius").expect("test setup failed");
    let (target, endpoint) = app.provider_target(definition, "nebius-model".into());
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
    assert!(err.contains("gemini is not configured"), "{err}");
}

#[test]
fn the_openai_fallback_works_without_gemini() {
    let mut c = cfg();
    c.cloud.as_mut().expect("test setup failed").quota_fallback = None;
    assert_eq!(
        tiers(&auto_chain(&c, Tier::Local, Restrict::None)),
        ["local", "remote", "cloud", "openai"]
    );
}

#[test]
fn configured_cycle_order_resolves_aliases_and_weights_provider_start() {
    let config = Config::from_toml_str(CYCLE_EXAMPLE).expect("cycle example parses");
    let app = App::new(config).expect("test setup failed");
    let conv = Conversation::default();

    let expected_ollama_first = [
        ("ollama", "all-installed"),
        ("openrouter", "openrouter/free"),
        ("openrouter", "openai/gpt-6-luna"),
        ("openrouter", "anthropic/claude-haiku-5.5"),
        ("openrouter", "google/gemini-4-hydrogen"),
        ("openrouter", "mistralai/mistral-large-4-0"),
    ];
    let expected_openrouter_first = [
        ("openrouter", "openrouter/free"),
        ("openrouter", "openai/gpt-6-luna"),
        ("openrouter", "anthropic/claude-haiku-5.5"),
        ("openrouter", "google/gemini-4-hydrogen"),
        ("openrouter", "mistralai/mistral-large-4-0"),
        ("ollama", "all-installed"),
    ];

    for expected_order in [
        expected_openrouter_first,
        expected_ollama_first,
        expected_openrouter_first,
    ] {
        let decision = app.chain_for("cycle", &conv).expect("test setup failed");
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
fn configured_cycle_order_is_provider_agnostic_and_preserved_after_loops() {
    let mut config = Config::from_toml_str(CYCLE_EXAMPLE).expect("test setup failed");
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
    for expected_order in expected {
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
        assert_eq!(models, expected_order);
    }
    let loop_decision = app.cycle_decision(true).expect("test setup failed");
    let loop_order: Vec<&str> = loop_decision
        .steps
        .iter()
        .map(|step| match step {
            Step::Provider { name, .. } => name.as_str(),
            other => panic!("unexpected cycle step: {other:?}"),
        })
        .collect();
    assert_eq!(loop_order, ["openai", "anthropic"]);
}

#[test]
fn disabled_cycle_provider_aliases_are_skipped() {
    let mut config = Config::from_toml_str(CYCLE_EXAMPLE).expect("test setup failed");
    provider_mut(&mut config, "ollama", BackendKind::Ollama, "").enabled = false;
    provider_mut(&mut config, "openrouter", BackendKind::OpenaiCompat, "").enabled = false;
    let openai = provider_mut(&mut config, "openai", BackendKind::Openai, "");
    openai.enabled = true;
    openai.models = vec!["gpt-6-luna".into()];
    let anthropic = provider_mut(&mut config, "anthropic", BackendKind::Anthropic, "");
    anthropic.enabled = true;
    anthropic.models = vec!["claude-haiku-5-5".into()];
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
    let decision = app.cycle_decision(false).expect("test setup failed");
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
    let mut config = Config::from_toml_str(CYCLE_EXAMPLE).expect("test setup failed");
    provider_mut(&mut config, "openrouter", BackendKind::OpenaiCompat, "").enabled = false;
    config.global.cycling_models_order = ["openrouter.free".into()].into();
    config
        .validate()
        .expect("disabled provider selectors should be ignored by validation");

    let app = App::new(config).expect("disabled provider selectors should be ignored");
    let decision = app.cycle_decision(false).expect("test setup failed");

    assert!(matches!(
        decision.steps.as_slice(),
        [Step::Tier {
            tier: Tier::Local,
            models: None,
        }]
    ));
}

#[test]
fn ollama_startup_preload_uses_active_cycle_models_not_the_full_allowlist() {
    let text = format!(
        "{CYCLE_EXAMPLE}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:11434\"]\nmodels = [\"gemma4:26b\"]\n"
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
fn interleaved_cycle_selectors_are_grouped_by_provider() {
    let mut config = Config::from_toml_str(CYCLE_EXAMPLE).expect("test setup failed");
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
    let app = App::new(c).expect("test setup failed");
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
        let d = app.chain_for("cycle", &conv).expect("test setup failed");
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
    let mut config = Config::from_toml_str(CYCLE_EXAMPLE).expect("test setup failed");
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
    assert!(failure.attempts[0].contains("first"), "{failure:?}");
    assert!(
        failure.attempts[1].contains("skipped after it was unavailable"),
        "{failure:?}"
    );
    assert!(failure.attempts[2].contains("no API key"), "{failure:?}");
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
    let mut config = Config::from_toml_str(CYCLE_EXAMPLE).expect("test setup failed");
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
    assert!(decision.reason.contains("configured base order"));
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
        tiers(&d.steps),
        ["cloud", "openai", "cloud-fallback", "remote", "local"]
    );
    let d = app
        .chain_for("auto:local", &conv)
        .expect("test setup failed");
    assert!(d.reason.ends_with("min remote (LAN only)"), "{}", d.reason);
    assert_eq!(tiers(&d.steps), ["remote", "local"]);
    let d = app
        .chain_for("auto:cloud", &conv)
        .expect("test setup failed");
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
    let (_, changed) = catalog.update(
        "http://catalog-host",
        vec![crate::ollama_catalog::OllamaModelInfo {
            name: "catalog-model:latest".into(),
            digest: "digest".into(),
            size: 1,
        }],
    );
    if !changed {
        return Err("initial catalog update must persist".into());
    }
    drop(catalog);
    let mut c = cfg();
    c.router.ollama_catalog_path = path.to_string_lossy().into_owned();
    let app = App::new(c).map_err(|e| e.to_string())?;
    let names = app.ollama_tags("http://catalog-host").await?;
    let _ = std::fs::remove_file(path);
    if names != ["catalog-model:latest"] {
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
    let names = app.ollama_tags(&host).await?;
    let requests = server
        .join()
        .map_err(|_| "mock Ollama server thread failed".to_owned())?;
    let _ = std::fs::remove_file(path);
    if names != ["catalog-model:latest"] {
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
    if !message.contains("unknown model or alias `no-such-alias`") {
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
    if !message.contains("has no configured Ollama hosts") {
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
    if message != "anthropic is not configured (define provider `anthropic`)" {
        return Err(format!("unexpected message: {message}"));
    }
    Ok(())
}
