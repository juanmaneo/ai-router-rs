#![allow(clippy::expect_used)]
//! How a request is routed when backends fail, are missing, or are configured unusually.
//! These use the mock servers only, and never a network address that could be reached.

#[path = "unit_support.rs"]
mod common;

use ai_router::config::ProfileProvider;
use ai_router::ir::Conversation;
use ai_router::router::{CallOpts, Step, Target};
use common::*;
use router_shared::Tier;
use serde_json::{Value, json};
use std::time::Duration;

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "ls", "description": "list", "parameters": {"type": "object"}}}])
}

/// Shared router settings: one failure opens a circuit, and the first-event timeout is set.
fn router_section(first_event_seconds: u64) -> String {
    format!(
        "[router]\nlog_decisions = \"\"\nbreaker_failures = 1\nfirst_event_timeout_seconds = {first_event_seconds}\n"
    )
}

fn ollama_tier(name: &str, host: &str, num_ctx: Option<u32>, extra: &str) -> String {
    let ctx = num_ctx
        .map(|n| format!("num_ctx = {n}\n"))
        .unwrap_or_default();
    format!(
        "\n[[tiers]]\nname = \"{name}\"\nbackend = \"ollama\"\nhosts = [\"{host}\"]\nmodels = [\"{QWEN}\"]\n{ctx}{extra}"
    )
}

/// An Anthropic-style cloud tier. `key` is the TOML line(s) that provide its key.
fn cloud_tier(base_url: &str, key: &str, num_ctx: Option<u32>) -> String {
    let ctx = num_ctx
        .map(|n| format!("num_ctx = {n}\n"))
        .unwrap_or_default();
    format!(
        "\n[[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\ndialect = \"anthropic\"\nbase_url = \"{base_url}\"\n{key}\nmodels = [\"claude-haiku-5-5\"]\n{ctx}"
    )
}

/// The model named by each request a mock received on `path`, in arrival order.
fn asked_models(mock: &Mock, path: &str) -> Vec<String> {
    mock.seen(path)
        .iter()
        .map(|body| body["model"].as_str().unwrap_or_default().to_owned())
        .collect()
}

fn gemini_section(base_url: &str, extra: &str) -> String {
    format!(
        "\n[cloud.quota_fallback]\nbackend = \"openai_compat\"\ndialect = \"gemini\"\nbase_url = \"{base_url}\"\napi_key = \"gemini-key\"\nmodels = [\"gemini-flash-latest\"]\n{extra}"
    )
}

#[tokio::test]
async fn cycle_cloud_failures_do_not_suppress_order_or_later_turns() {
    for name in ["gateway", "openrouter"] {
        let cloud = spawn_compat().await;
        cloud.set(|b| {
            for model in ["first", "third"] {
                b.model_error_sequences.insert(
                    model.into(),
                    vec![(503, r#"{"error":"temporary failure"}"#.into()); 2],
                );
            }
            b.model_error_sequences.insert(
                "second".into(),
                vec![(401, r#"{"error":{"message":"model denied"}}"#.into())],
            );
        });
        let fallback = spawn_compat().await;
        let h = start(&format!(
            r#"{}
[global]
cycling_models_order = ["{name}.first", "{name}.second", "{name}.third"]
[[provider.definition]]
name = "{name}"
enabled = true
backend = "openai_compat"
base_url = "{}"
api_key = "test-key"
# Both mocks share 127.0.0.1, so this host whitelist also governs the fallback.
models = [{{ id = "first" }}, {{ id = "second" }}, {{ id = "third" }}, {{ id = "fallback" }}]
[cloud.openai_fallback]
base_url = "{}"
api_key = "test-key"
models = ["fallback"]
"#,
            router_section(20),
            cloud.url,
            fallback.url
        ))
        .await;

        let failed = h.chat("cycle", user("exhaust the cycle"), false).await;
        assert_eq!(failed.status, 502, "{}", failed.body);
        assert!(failed.body.contains("cycle exhausted"), "{}", failed.body);
        assert!(!failed.body.contains("skipped"), "{}", failed.body);
        assert_eq!(cloud.count("/v1/chat/completions"), 5);
        assert_eq!(fallback.count("/v1/chat/completions"), 0);

        let explicit = h
            .chat(&format!("{name}.first"), user("explicit"), false)
            .await;
        assert_eq!(explicit.status, 503, "{}", explicit.body);
        assert!(explicit.body.contains("circuit open"), "{}", explicit.body);
        // A healthy normal fallback prevents auto from legitimately entering cycle.
        let auto = h.chat("auto:cloud", user("auto"), false).await;
        assert_eq!(auto.status, 200, "{}", auto.body);
        assert_eq!(auto.json()["model"], "fallback");
        assert!(auto.header("x-ai-router-reason").contains("circuit open"));
        assert_eq!(cloud.count("/v1/chat/completions"), 5);

        // In-request failures and ordinary requests must not consume cycle turns.
        for expected in ["second", "third", "first"] {
            let r = h.chat("cycle", user(expected), false).await;
            assert_eq!(r.status, 200, "{}", r.body);
            assert_eq!(r.json()["model"], expected);
        }
        assert_eq!(
            asked_models(&cloud, "/v1/chat/completions"),
            [
                "first", "first", "second", "third", "third", "second", "third", "first"
            ]
        );
    }
}

#[tokio::test]
async fn cycle_ollama_bypasses_inherited_cooldowns_and_retries_failed_turns() {
    let local = spawn_ollama(&["first:latest", "second:latest"], &[]).await;
    local.set(|b| {
        b.model_error_sequences.insert(
            "first:latest".into(),
            vec![(503, r#"{"error":"temporary failure"}"#.into()); 2],
        );
        b.model_error_sequences.insert(
            "second:latest".into(),
            vec![(503, r#"{"error":"temporary failure"}"#.into())],
        );
    });
    let h = start(&format!(
        r#"{}
[[provider.definition]]
name = "ollama"
enabled = true
backend = "ollama"
hosts = ["{}"]
models = [{{ id = "first:latest" }}, {{ id = "second:latest" }}]
"#,
        router_section(20),
        local.url
    ))
    .await;
    let failed = h
        .chat("ollama.first:latest", user("open the breaker"), false)
        .await;
    assert_eq!(failed.status, 502, "{}", failed.body);
    assert!(failed.body.contains("temporary failure"), "{}", failed.body);

    // These normal dispatch paths share the host breaker opened by the HTTP failure.
    for step in [
        Step::Tier {
            tier: Tier::Local,
            models: Some(vec!["first:latest".into()]),
        },
        Step::Provider {
            name: "ollama".into(),
            model: "first:latest".into(),
        },
        Step::Pinned(Target::Ollama {
            tier: Tier::Local,
            host: local.url.clone(),
            model: "first:latest".into(),
        }),
    ] {
        let Err(failure) = h
            .app
            .walk(vec![step], &Conversation::default(), &CallOpts::default())
            .await
        else {
            panic!("normal routing must honor the open circuit");
        };
        assert_eq!(failure.attempts.len(), 1, "{failure:?}");
        assert!(failure.attempts[0].contains("circuit open"), "{failure:?}");
    }
    assert_eq!(local.count("/api/chat"), 1);

    let cycle_failure = h
        .chat("cycle", user("try both despite cooldown"), false)
        .await;
    assert_eq!(cycle_failure.status, 502, "{}", cycle_failure.body);
    assert!(
        cycle_failure.body.contains("cycle exhausted"),
        "{}",
        cycle_failure.body
    );
    assert!(
        !cycle_failure.body.contains("skipped"),
        "{}",
        cycle_failure.body
    );
    for expected in ["second:latest", "first:latest"] {
        let r = h.chat("cycle", user(expected), false).await;
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(r.json()["model"], expected);
    }
    assert_eq!(
        asked_models(&local, "/api/chat"),
        [
            "first:latest",
            "first:latest",
            "second:latest",
            "second:latest",
            "first:latest"
        ]
    );
}

#[tokio::test]
async fn cycle_reachable_host_keeps_later_models_after_http_or_stream_failure() {
    for stream_failure in [false, true] {
        for stream in [false, true] {
            let local = spawn_ollama(&["bad:latest", "good:latest"], &[]).await;
            local.set(|b| {
                if stream_failure {
                    b.model_stream_sequences
                        .insert("bad:latest".into(), vec![Some("stream failure".into())]);
                } else {
                    b.model_error_sequences.insert(
                        "bad:latest".into(),
                        vec![(503, r#"{"error":"temporary failure"}"#.into())],
                    );
                }
            });
            let dead = dead_url().await;
            let h = start(&format!(
                r#"{}
[[tiers]]
name = "local"
backend = "ollama"
hosts = ["{dead}", "{}"]
models = ["bad:latest", "good:latest"]
"#,
                router_section(20),
                local.url
            ))
            .await;
            for (request, expected) in ["good:latest", "good:latest", "bad:latest"]
                .into_iter()
                .enumerate()
            {
                let r = h
                    .chat("cycle", user(&format!("request {request}")), stream)
                    .await;
                assert_eq!(r.status, 200, "{}", r.body);
                let content = if stream {
                    r.sse_text("content")
                } else {
                    assert_eq!(r.json()["model"], expected);
                    r.json()["choices"][0]["message"]["content"]
                        .as_str()
                        .expect("answer")
                        .to_owned()
                };
                assert_eq!(
                    content,
                    format!("reply from {expected}"),
                    "failed partial stream must be discarded"
                );
                // Streaming responses send route headers before the walk finishes.
                if request == 0 && !stream {
                    let reason = r.header("x-ai-router-reason");
                    assert!(reason.contains("failure"), "{reason}");
                    assert!(
                        !reason.contains("skipped after it was unavailable"),
                        "{reason}"
                    );
                }
            }
            assert_eq!(
                asked_models(&local, "/api/chat"),
                ["bad:latest", "good:latest", "good:latest", "bad:latest"]
            );
        }
    }
}

#[tokio::test]
async fn cycle_model_timeout_does_not_skip_later_models() {
    for cloud in [false, true] {
        let (backend, provider, path, slow_calls, expected) = if cloud {
            (
                spawn_compat().await,
                "gateway",
                "/v1/chat/completions",
                2,
                "fast",
            )
        } else {
            (
                spawn_ollama(&["slow:latest", "fast:latest"], &[]).await,
                "ollama",
                "/api/chat",
                1,
                "fast:latest",
            )
        };
        let endpoint = if cloud {
            format!(
                "backend = \"openai_compat\"\nbase_url = \"{}\"\napi_key = \"test-key\"",
                backend.url
            )
        } else {
            format!("backend = \"ollama\"\nhosts = [\"{}\"]", backend.url)
        };
        let h = start(&format!(
            r#"{}
[global]
cycling_models_order = ["{provider}.slow", "{provider}.fast"]
[[provider.definition]]
name = "{provider}"
enabled = true
{endpoint}
models = [{{ id = "slow" }}, {{ id = "fast" }}]
"#,
            router_section(1)
        ))
        .await;
        backend.set(|b| b.delay = Some(Duration::from_secs(3)));
        let release_fast = async {
            tokio::time::timeout(Duration::from_secs(10), async {
                while backend.count(path) < slow_calls {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("slow attempts reached the mock");
            // The mock snapshots delay before yielding. On this current-thread runtime,
            // observing the last slow call lets us release only subsequent model calls.
            backend.set(|b| b.delay = None);
        };
        let (r, ()) = tokio::join!(h.chat("cycle", user("slow then fast"), false), release_fast);
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(r.json()["model"], expected);
        assert!(
            r.header("x-ai-router-reason")
                .contains("timed out: no answer within 1s")
        );
        let expected_calls: &[&str] = if cloud {
            &["slow", "slow", "fast"]
        } else {
            &["slow:latest", "fast:latest"]
        };
        assert_eq!(asked_models(&backend, path), expected_calls);
    }
}

#[tokio::test]
async fn cycle_recovers_shared_breaker_for_legacy_and_fallback_routes() {
    let cloud = spawn_compat().await;
    let h = start(&format!(
        r#"{}
[global]
cycling_models_order = ["gateway.recovery"]
[[provider.definition]]
name = "gateway"
enabled = true
backend = "openai_compat"
base_url = "{base}"
api_key = "test-key"
# Every endpoint below shares this host, so its whitelist covers each route's model.
models = [{{ id = "recovery" }}, {{ id = "legacy" }}, {{ id = "openai-fallback" }}, {{ id = "quota-fallback" }}, {{ id = "profile" }}, {{ id = "pinned" }}]
[[tiers]]
name = "cloud"
backend = "openai_compat"
base_url = "{base}"
api_key = "test-key"
models = ["legacy"]
[cloud.openai_fallback]
base_url = "{base}"
api_key = "test-key"
models = ["openai-fallback"]
[cloud.quota_fallback]
backend = "openai_compat"
# Generic compat endpoints share their host breaker; Gemini uses a provider-wide key.
dialect = "generic"
base_url = "{base}"
api_key = "test-key"
models = ["quota-fallback"]
"#,
        router_section(20),
        base = cloud.url
    ))
    .await;
    let steps = [
        (
            "legacy",
            Step::Tier {
                tier: Tier::Cloud,
                models: None,
            },
        ),
        (
            "openai-fallback",
            Step::QuotaOpenaiFallback {
                model: "openai-fallback".into(),
            },
        ),
        (
            "quota-fallback",
            Step::QuotaFallback {
                model: "quota-fallback".into(),
            },
        ),
        (
            "profile",
            Step::ProfileProvider {
                provider: ProfileProvider::Openai,
                model: "profile".into(),
            },
        ),
        (
            "pinned",
            Step::Pinned(Target::Compat {
                tier: Tier::Cloud,
                quota_fallback: true,
                provider: cloud.url.trim_start_matches("http://").to_owned(),
                model: "pinned".into(),
            }),
        ),
    ];
    let conv = Conversation::default();
    let opts = CallOpts::default();
    let mut expected_calls = Vec::new();
    for (model, step) in steps {
        cloud.set(|b| {
            b.status = Some(503);
            b.error_body = r#"{"error":"temporary failure"}"#.into();
        });
        let Err(failure) = h.app.walk(vec![step.clone()], &conv, &opts).await else {
            panic!("upstream failure must open the shared breaker");
        };
        assert_eq!(failure.attempts.len(), 1, "{failure:?}");
        assert!(
            failure.attempts[0].contains("temporary failure"),
            "{failure:?}"
        );
        expected_calls.extend([model, model]);
        cloud.set(|b| b.status = None);
        let Err(blocked) = h.app.walk(vec![step.clone()], &conv, &opts).await else {
            panic!("normal routing must still honor the breaker after upstream recovers");
        };
        assert_eq!(blocked.attempts.len(), 1, "{blocked:?}");
        assert!(blocked.attempts[0].contains("circuit open"), "{blocked:?}");
        assert_eq!(cloud.count("/v1/chat/completions"), expected_calls.len());

        let recovered = h.chat("cycle", user(model), false).await;
        assert_eq!(recovered.status, 200, "{}", recovered.body);
        assert_eq!(recovered.json()["model"], "recovery");
        let normal = h
            .app
            .walk(vec![step], &conv, &opts)
            .await
            .expect("cycle success clears the shared breaker");
        assert_eq!(normal.target.model(), model);
        assert!(normal.skipped.is_empty(), "{:?}", normal.skipped);
        expected_calls.extend(["recovery", model]);
    }
    assert_eq!(asked_models(&cloud, "/v1/chat/completions"), expected_calls);
}

#[tokio::test]
async fn an_explicit_tier_that_is_not_configured_is_a_clear_503() {
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}",
        router_section(20),
        ollama_tier("remote", &remote.url, None, "")
    );
    let h = start(&toml).await;
    let r = h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    assert_eq!(r.status, 503, "{}", r.body);
    assert!(
        r.body.contains("no backend is configured for this request"),
        "{}",
        r.body
    );
}

#[tokio::test]
async fn gemini_by_name_needs_a_quota_fallback_in_the_config() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}",
        router_section(20),
        ollama_tier("local", &local.url, None, "")
    );
    let h = start(&toml).await;
    let r = h
        .chat("gemini/gemini-flash-latest", user("hi"), false)
        .await;
    assert_eq!(r.status, 404, "{}", r.body);
    assert!(r.body.contains("gemini is not configured"), "{}", r.body);
}

#[tokio::test]
async fn a_tool_support_flag_of_true_is_trusted_without_probing() {
    // The mock reports no tool support at all, so only the flag can make local take tools.
    let local = spawn_ollama(&[QWEN], &[]).await;
    let remote = spawn_ollama(&[QWEN], &[]).await;
    let toml = format!(
        "{}{}{}",
        router_section(20),
        ollama_tier("local", &local.url, None, "supports_tools = true\n"),
        ollama_tier("remote", &remote.url, None, "")
    );
    let h = start(&toml).await;
    let r = h
        .post(
            "/v1/chat/completions",
            json!({"model": "auto", "stream": false, "tools": tools(), "messages": user("list the files")}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "local");
}

#[tokio::test]
async fn a_tool_support_flag_of_false_skips_a_backend_that_has_tools() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}",
        router_section(20),
        ollama_tier("local", &local.url, None, "supports_tools = false\n")
    );
    let h = start(&toml).await;
    let r = h
        .post(
            "/v1/chat/completions",
            json!({"model": "auto", "stream": false, "tools": tools(), "messages": user("list the files")}),
        )
        .await;
    assert_eq!(r.status, 503, "{}", r.body);
    assert_eq!(local.count("/api/chat"), 0);
    assert_eq!(
        local.count("/api/chat"),
        0,
        "unsupported tools must skip Ollama"
    );
}

#[tokio::test]
async fn a_failing_cloud_is_retried_once_then_skipped_while_its_circuit_is_open() {
    let cloud = spawn_compat().await;
    cloud.set(|b| {
        b.status = Some(500);
        b.error_body = "{}".into();
    });
    let gem = spawn_compat().await;
    let toml = format!(
        "{}{}{}",
        router_section(20),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", None),
        gemini_section(&gem.url, "")
    );
    let h = start(&toml).await;

    let first = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert_eq!(first.header("x-ai-router-tier"), "cloud-fallback");
    assert_eq!(cloud.count("/v1/chat/completions"), 2, "one retry");

    let second = h.chat("auto:cloud", user("again"), false).await;
    assert_eq!(second.header("x-ai-router-tier"), "cloud-fallback");
    assert_eq!(
        cloud.count("/v1/chat/completions"),
        2,
        "the open circuit spares the cloud"
    );
    assert!(
        second.header("x-ai-router-reason").contains("circuit open"),
        "{}",
        second.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn a_cloud_model_error_falls_back_to_the_configured_provider() {
    let cloud = spawn_compat().await;
    cloud.set(|b| {
        b.status = Some(404);
        b.error_body = r#"{"error":{"message":"model claude-haiku-5-5 not found"}}"#.into();
    });
    let openai = spawn_compat().await;
    let toml = format!(
        "{}{}\n[cloud.openai_fallback]\nbase_url = \"{}\"\napi_key = \"openai-key\"\nmodels = [\"gpt-6-luna\"]\n",
        router_section(20),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", None),
        openai.url
    );
    let h = start(&toml).await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "cloud-fallback");
    assert_eq!(openai.count("/v1/chat/completions"), 1);
}

#[tokio::test]
async fn cloud_models_are_tried_in_order_until_one_answers() {
    let cloud = spawn_compat().await;
    cloud.set(|b| {
        b.model_errors.insert(
            "gpt-6-luna".into(),
            (
                404,
                r#"{"error":{"message":"model gpt-6-luna not found"}}"#.into(),
            ),
        );
    });
    let toml = format!(
        "{}\n[[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\ndialect = \"openai\"\nbase_url = \"{}\"\napi_key = \"cloud-key\"\nmodels = [\"gpt-6-luna\", \"gpt-6-sol\"]\n",
        router_section(20),
        cloud.url
    );
    let h = start(&toml).await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.body.contains("reply from gpt-6-sol"), "{}", r.body);
    let asked: Vec<_> = cloud
        .seen("/v1/chat/completions")
        .iter()
        .map(|b| b["model"].clone())
        .collect();
    assert!(!asked.is_empty());
    assert!(asked.contains(&serde_json::json!("gpt-6-sol")));
    assert!(
        asked
            .iter()
            .all(|model| model == "gpt-6-luna" || model == "gpt-6-sol")
    );
}

#[tokio::test]
async fn an_ordinary_rejection_falls_through_to_the_next_cloud_model() {
    let cloud = spawn_compat().await;
    cloud.set(|b| {
        b.model_errors.insert(
            "gpt-6-luna".into(),
            (400, r#"{"error":{"message":"invalid tool schema"}}"#.into()),
        );
    });
    let toml = format!(
        "{}\n[[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\ndialect = \"openai\"\nbase_url = \"{}\"\napi_key = \"cloud-key\"\nmodels = [\"gpt-6-luna\", \"gpt-6-sol\"]\n",
        router_section(20),
        cloud.url
    );
    let h = start(&toml).await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let asked: Vec<_> = cloud
        .seen("/v1/chat/completions")
        .iter()
        .map(|b| b["model"].clone())
        .collect();
    assert!(!asked.is_empty(), "auto should try an eligible cloud model");
    assert!(asked.contains(&serde_json::json!("gpt-6-sol")));
    assert!(
        asked
            .iter()
            .all(|model| model == "gpt-6-luna" || model == "gpt-6-sol")
    );
}

#[tokio::test]
async fn the_anthropic_token_budget_sends_cloud_traffic_to_gemini_once_spent() {
    let cloud = spawn_compat().await;
    let gem = spawn_compat().await;
    let toml = format!(
        "{}{}{}",
        router_section(20),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", None),
        gemini_section(&gem.url, "anthropic_tokens_per_month = 1\n")
    );
    let h = start(&toml).await;

    let first = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(first.header("x-ai-router-tier"), "cloud", "{}", first.body);

    let second = h.chat("auto:cloud", user("again"), false).await;
    assert_eq!(second.header("x-ai-router-tier"), "cloud-fallback");
    assert!(
        second
            .header("x-ai-router-reason")
            .contains("router budget used"),
        "{}",
        second.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn a_cloud_tier_without_a_key_is_skipped_and_says_which_key_it_wants() {
    let (gem, cloud) = (spawn_compat().await, spawn_compat().await);
    let keys = [
        (
            "api_key_env = \"AI_ROUTER_TEST_UNSET_KEY\"",
            "no API key (set AI_ROUTER_TEST_UNSET_KEY)",
        ),
        ("", "no API key (set api_key)"),
    ];
    for (key, message) in keys {
        let toml = format!(
            "{}{}{}",
            router_section(20),
            cloud_tier(&cloud.url, key, None),
            gemini_section(&gem.url, "")
        );
        let h = start(&toml).await;
        let r = h.chat("auto:cloud", user("hi"), false).await;
        assert_eq!(r.header("x-ai-router-tier"), "cloud-fallback", "{}", r.body);
        assert!(
            r.header("x-ai-router-reason").contains(message),
            "{message}: {}",
            r.header("x-ai-router-reason")
        );
    }
    assert_eq!(
        gem.count("/v1/chat/completions"),
        2,
        "Gemini is the only fallback"
    );
}

#[tokio::test]
async fn a_request_too_big_for_the_cloud_context_skips_it_without_fallback() {
    let cloud = spawn_compat().await;
    let gem = spawn_compat().await;
    let toml = format!(
        "{}{}{}",
        router_section(20),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", Some(1)),
        gemini_section(&gem.url, "")
    );
    let h = start(&toml).await;
    let r = h.chat("auto:cloud", user("hi there"), false).await;
    assert_eq!(r.status, 503, "{}", r.body);
    assert!(r.body.contains("tokens exceed num_ctx 1"), "{}", r.body);
    assert_eq!(cloud.count("/v1/chat/completions"), 0);
}

#[tokio::test]
async fn a_cloud_context_that_fits_the_prompt_serves_it() {
    let cloud = spawn_compat().await;
    let toml = format!(
        "{}{}",
        router_section(20),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", Some(100_000))
    );
    let h = start(&toml).await;
    let r = h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "cloud");
    assert_eq!(cloud.count("/v1/chat/completions"), 1);
}

#[tokio::test]
async fn a_cloud_tier_without_a_quota_fallback_has_no_budget() {
    let cloud = spawn_compat().await;
    let toml = format!(
        "{}\n[cloud]\n{}",
        router_section(20),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", None)
    );
    let h = start(&toml).await;
    for _ in 0..2 {
        let r = h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
        assert_eq!(r.header("x-ai-router-tier"), "cloud", "{}", r.body);
    }
}

#[tokio::test]
async fn a_cloud_url_without_a_host_is_not_probed() {
    let gem = spawn_compat().await;
    let toml = format!(
        "{}{}{}",
        router_section(20),
        cloud_tier("http://", "api_key = \"anthropic-key\"", None),
        gemini_section(&gem.url, "")
    );
    let h = start(&toml).await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "cloud-fallback");
    assert!(
        !r.header("x-ai-router-reason").contains("offline"),
        "no host, so no probe: {}",
        r.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn a_tier_without_num_ctx_has_no_context_limit() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}",
        router_section(20),
        ollama_tier("local", &local.url, None, "")
    );
    let h = start(&toml).await;
    let r = h.chat("auto", user("rename x"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "local");
}

#[tokio::test]
async fn a_generic_openai_compatible_tier_is_labelled_by_its_host() {
    let cloud = spawn_compat().await;
    let toml = format!(
        "{}\n[[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\nbase_url = \"{}\"\napi_key = \"k\"\nmodels = [\"m\"]\n",
        router_section(20),
        cloud.url
    );
    let h = start(&toml).await;
    let r = h.chat("cloud/m", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        r.header("x-ai-router-backend"),
        cloud.url.trim_start_matches("http://")
    );
}

#[tokio::test]
async fn auto_can_answer_when_a_local_backend_returns_an_empty_reply() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    local.set(|b| b.raw = Some(String::new()));
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}{}",
        router_section(20),
        ollama_tier("local", &local.url, None, ""),
        ollama_tier("remote", &remote.url, None, "")
    );
    let h = start(&toml).await;
    let r = h.chat("auto", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
}

#[tokio::test]
async fn an_empty_answer_from_the_cloud_is_a_failure_not_a_reply() {
    let cloud = spawn_compat().await;
    cloud.set(|b| b.raw = Some(String::new()));
    let toml = format!(
        "{}{}",
        router_section(20),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", None)
    );
    let h = start(&toml).await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 502, "{}", r.body);
    assert!(r.body.contains("empty response"), "{}", r.body);
}

#[tokio::test]
async fn a_garbled_first_event_moves_on() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    local.set(|b| b.raw = Some("this is not json\n".into()));
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}{}",
        router_section(20),
        ollama_tier("local", &local.url, None, ""),
        ollama_tier("remote", &remote.url, None, "")
    );
    let h = start(&toml).await;
    let r = h.chat("auto", user("rename x"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
}

#[tokio::test]
async fn auto_can_reach_a_fast_backend_when_another_backend_is_slow() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    local.set(|b| b.delay = Some(Duration::from_secs(3)));
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}{}",
        router_section(1),
        ollama_tier("local", &local.url, None, ""),
        ollama_tier("remote", &remote.url, None, "")
    );
    let h = start(&toml).await;
    let r = h.chat("auto", user("rename x"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
}

#[tokio::test]
async fn a_provider_first_event_timeout_skips_a_slow_ollama_host() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    local.set(|b| b.delay = Some(Duration::from_secs(3)));
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}\n[[provider.definition]]\nname = \"ollama\"\nenabled = true\npriority = 10\nbackend = \"ollama\"\nhosts = [\"{}\", \"{}\"]\nmodels = [{{ id = \"{QWEN}\" }}]\nfirst_event_timeout_seconds = 1\n",
        router_section(120),
        local.url,
        remote.url,
    );
    let h = start(&toml).await;
    let r = h.chat("auto", user("rename x"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(
        r.header("x-ai-router-reason")
            .contains("no answer within 1s"),
        "{}",
        r.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn a_dead_ollama_host_does_not_block_an_available_remote_tier() {
    let dead = dead_url().await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}{}",
        router_section(20),
        ollama_tier("local", &dead, None, ""),
        ollama_tier("remote", &remote.url, None, "")
    );
    let h = start(&toml).await;

    let first = h.chat("auto", user("rename x"), false).await;
    assert_eq!(first.header("x-ai-router-tier"), "remote", "{}", first.body);

    let second = h.chat("auto", user("rename y"), false).await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert_eq!(second.header("x-ai-router-tier"), "remote");
}

#[tokio::test]
async fn a_partial_config_routes_through_the_tiers_it_has() {
    // No local and no cloud tier: the chain still names them, and skips them at run time.
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let gem = spawn_compat().await;
    let toml = format!(
        "{}{}{}",
        router_section(20),
        ollama_tier("remote", &remote.url, None, ""),
        gemini_section(&gem.url, "")
    );
    let h = start(&toml).await;
    let lan = h.chat("auto:local", user("rename x"), false).await;
    assert_eq!(lan.header("x-ai-router-tier"), "remote", "{}", lan.body);
    let hard = h
        .chat("auto", user("why does this deadlock under load?"), false)
        .await;
    assert_eq!(hard.status, 200, "{}", hard.body);
    assert!(
        ["remote", "cloud-fallback"].contains(&hard.header("x-ai-router-tier").as_str()),
        "{}",
        hard.body
    );
}
