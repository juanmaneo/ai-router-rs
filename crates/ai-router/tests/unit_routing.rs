//! How a request is routed when backends fail, are missing, or are configured unusually.
//! These use the mock servers only, and never a network address that could be reached.

use crate::support as common;

use ai_router::config::ProfileProvider;
use ai_router::ir::Conversation;
use ai_router::router::{CallOpts, Step, Target};
use ai_router_shared::Tier;
use common::*;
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

fn model_list(models: &[&str]) -> String {
    models
        .iter()
        .map(|model| format!("{{ id = \"{model}\" }}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn compat_provider(name: &str, base_url: &str, models: &[&str]) -> String {
    format!(
        "\n[[provider.definition]]\nname = \"{name}\"\nenabled = true\nbackend = \"openai_compat\"\nbase_url = \"{base_url}\"\napi_key = \"test-key\"\nmodels = [{}]\n",
        model_list(models)
    )
}

/// An Ollama `[[provider.definition]]`; its hosts are tried in order.
fn ollama_provider(name: &str, hosts: &[&str], models: &[&str]) -> String {
    let quoted_hosts = hosts
        .iter()
        .map(|host| format!("\"{host}\""))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "\n[[provider.definition]]\nname = \"{name}\"\nenabled = true\nbackend = \"ollama\"\nhosts = [{quoted_hosts}]\nmodels = [{}]\n",
        model_list(models)
    )
}

fn effort_levels(provider: &str, models: &[&str]) -> String {
    ["standard", "medium", "extra", "max"]
        .iter()
        .map(|level| {
            let stages: String = models
                .iter()
                .map(|model| {
                    format!(
                        "[[profiles.stages]]\nname = \"{model}\"\nprovider = \"{provider}\"\nmodel = \"{model}\"\nprompt = \"draft\"\n"
                    )
                })
                .collect();
            format!("\n[[profiles]]\nname = \"{level}\"\n{stages}")
        })
        .collect()
}

/// Effort levels over a provider that is never reachable, for requests that never use auto or cycle.
/// It is an Ollama provider: an OpenAI-compatible one would share its host (not its port) with the
/// loopback cloud mocks and hide their model lists.
async fn idle_levels() -> String {
    let dead = dead_url().await;
    format!(
        "{}{}",
        ollama_provider("idle", &[dead.as_str()], &["idle-model"]),
        effort_levels("idle", &["idle-model"])
    )
}

#[tokio::test]
async fn citation_footer_reuses_the_reasoning_citation_or_selects_its_own() {
    let cloud = spawn_compat().await;
    let models = ["footer-test-model"];
    let provider = compat_provider("gateway", &cloud.url, &models);
    let levels = effort_levels("gateway", &models);

    for (field, stream) in [("citation", false), ("citation", true), ("none", false)] {
        let config = format!(
            "{}\n[server]\nreasoning_field = \"{field}\"\n[global]\ncitation_before_time = true\n{}{}",
            router_section(20),
            provider,
            levels
        );
        let h = start(&config).await;
        let response = h
            .chat("gateway.footer-test-model", user("hello"), stream)
            .await;
        assert_eq!(response.status, 200, "{}", response.body);

        let (content, reasoning) = if stream {
            (
                response.sse_text("content"),
                response.sse_text("reasoning_content"),
            )
        } else {
            let message = response.json()["choices"][0]["message"].clone();
            (
                message["content"].as_str().unwrap_or_default().to_owned(),
                message["reasoning_content"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
            )
        };
        let footer = content
            .rsplit_once("\n\n")
            .map(|(_, footer)| footer)
            .expect("footer should have a blank-line separator");
        let footer_citation = footer.lines().next().unwrap_or_default().trim_end();

        if field == "citation" {
            let reasoning_citation = reasoning
                .rsplit_once("\n\n")
                .map(|(_, citation)| citation)
                .expect("citation reasoning should include provider attribution");
            assert_eq!(footer_citation, reasoning_citation);
        } else {
            let belongs_to_pool = ai_router::prompts::citations()
                .iter()
                .chain(ai_router::prompts::haiku())
                .any(|citation| {
                    footer_citation == format!("{} ({})", citation.text, citation.source)
                });
            assert!(belongs_to_pool, "footer citation was not in a bundled pool");
            assert!(reasoning.is_empty(), "none mode must not expose reasoning");
        }
    }
}

#[tokio::test]
async fn cycle_uses_configured_order_aliases_and_duplicate_start_weights() {
    let cloud = spawn_compat().await;
    let provider = format!(
        r#"
[[provider.definition]]
name = "gateway"
enabled = true
backend = "openai_compat"
base_url = "{}"
api_key = "test-key"
models = [{{ id = "first", alias = "one" }}, {{ id = "second", alias = "two" }}, {{ id = "third", alias = "three" }}]
"#,
        cloud.url
    );
    let cycle_order = r#"
[global]
cycling_models_order = ["gateway.three", "gateway.one", "gateway.one"]
"#;
    let models = ["first", "second", "third"];
    let h = start(&format!(
        "{}{}{}{}",
        router_section(20),
        cycle_order,
        provider,
        effort_levels("gateway", &models)
    ))
    .await;

    for expected in ["third", "first", "first", "third", "first", "first"] {
        let response = h.chat("cycle", user("fix the build"), false).await;
        assert_eq!(response.status, 200, "{}", response.body);
        assert_eq!(response.json()["model"], expected);
    }
    assert_eq!(
        asked_models(&cloud, "/v1/chat/completions"),
        ["third", "first", "first", "third", "first", "first"],
        "cycle should wrap with duplicate start weighting without appending the unlisted second model"
    );
}

#[tokio::test]
async fn cycle_cloud_failures_do_not_suppress_order_or_later_turns() {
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
    let models = ["first", "second", "third"];
    let h = start(&format!(
        "{}{}{}",
        router_section(20),
        compat_provider("gateway", &cloud.url, &models),
        effort_levels("gateway", &models)
    ))
    .await;

    let failed = h.chat("cycle", user("exhaust the cycle"), false).await;
    assert_eq!(failed.status, 502, "{}", failed.body);
    assert!(failed.body.contains("cycle exhausted"), "{}", failed.body);
    assert!(!failed.body.contains("skipped"), "{}", failed.body);
    assert_eq!(cloud.count("/v1/chat/completions"), 5);

    let explicit = h.chat("gateway.first", user("explicit"), false).await;
    assert_eq!(explicit.status, 503, "{}", explicit.body);
    assert!(explicit.body.contains("circuit open"), "{}", explicit.body);
    assert_eq!(cloud.count("/v1/chat/completions"), 5);

    // In-request failures and ordinary requests must not consume cycle turns.
    for expected in ["second", "third", "first"] {
        let r = h.chat("cycle", user("exhaust the cycle"), false).await;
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
    let models = ["first:latest", "second:latest"];
    let h = start(&format!(
        "{}{}{}",
        router_section(20),
        ollama_provider("ollama", &[local.url.as_str()], &models),
        effort_levels("ollama", &models)
    ))
    .await;
    let failed = h
        .chat("ollama.first:latest", user("open the breaker"), false)
        .await;
    assert_eq!(failed.status, 502, "{}", failed.body);
    assert!(failed.body.contains("temporary failure"), "{}", failed.body);

    // These normal dispatch paths share the host breaker opened by the HTTP failure.
    let pinned = Target::Ollama {
        tier: Tier::Local,
        host: local.url.clone(),
        model: "first:latest".into(),
    };
    for (sticky, steps) in [
        (
            None,
            vec![Step::Tier {
                tier: Tier::Local,
                models: Some(vec!["first:latest".into()]),
            }],
        ),
        (
            None,
            vec![Step::Provider {
                name: "ollama".into(),
                model: "first:latest".into(),
                effort: None,
            }],
        ),
        (Some(&pinned), vec![]),
    ] {
        let Err(failure) = h
            .app
            .walk_sticky(
                sticky,
                steps,
                &Conversation::default(),
                &CallOpts::default(),
            )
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
        let r = h
            .chat("cycle", user("try both despite cooldown"), false)
            .await;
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
            let models = ["bad:latest", "good:latest"];
            let h = start(&format!(
                "{}{}{}",
                router_section(20),
                ollama_provider("local", &[dead.as_str(), local.url.as_str()], &models),
                effort_levels("local", &models)
            ))
            .await;
            // Request 1 falls through to good; the ring resumes after good, so request 2
            // wraps back to bad, which has recovered.
            for (request, expected) in ["good:latest", "bad:latest", "good:latest"]
                .into_iter()
                .enumerate()
            {
                let r = h.chat("cycle", user("fix the build"), stream).await;
                assert_eq!(r.status, 200, "{}", r.body);
                let content = if stream {
                    r.streamed_answer()
                } else {
                    assert_eq!(r.json()["model"], expected);
                    r.answer()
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
                ["bad:latest", "good:latest", "bad:latest", "good:latest"],
                "the ring resumes after the model that served, so bad is retried on the next prompt"
            );
        }
    }
}

#[tokio::test]
async fn cycle_model_timeout_does_not_skip_later_models() {
    for cloud in [false, true] {
        let (backend, provider, path, slow_calls, expected, models) = if cloud {
            (
                spawn_compat().await,
                "gateway",
                "/v1/chat/completions",
                2,
                "fast",
                ["slow", "fast"],
            )
        } else {
            (
                spawn_ollama(&["slow:latest", "fast:latest"], &[]).await,
                "ollama",
                "/api/chat",
                1,
                "fast:latest",
                ["slow:latest", "fast:latest"],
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
            "{}\n[[provider.definition]]\nname = \"{provider}\"\nenabled = true\n{endpoint}\nmodels = [{}]\n{}",
            router_section(1),
            model_list(&models),
            effort_levels(provider, &models)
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
async fn an_unreachable_compat_endpoint_does_not_skip_its_sibling_models_in_cycle() {
    let dead = dead_url().await;
    let models = ["missing-a", "missing-b"];
    let h = start(&format!(
        "{}{}{}",
        router_section(20),
        compat_provider("down", &dead, &models),
        effort_levels("down", &models)
    ))
    .await;
    let r = h.chat("cycle", user("try both"), false).await;
    assert_eq!(r.status, 502, "{}", r.body);
    for model in models {
        assert!(
            r.body.contains(&format!("{model}: ")),
            "cycle must attempt {model} even though its endpoint is unreachable: {}",
            r.body
        );
    }
}

#[tokio::test]
async fn auto_local_answers_from_the_lan_without_calling_the_cloud_level_pool() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let cloud = spawn_compat().await;
    let models = ["claude-haiku-5-5"];
    let h = start(&format!(
        "{}{}{}{}",
        router_section(20),
        ollama_tier("local", &local.url, None, ""),
        compat_provider("gateway", &cloud.url, &models),
        effort_levels("gateway", &models)
    ))
    .await;
    let r = h.chat("auto:local", user("rename x"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "local", "{}", r.body);
    assert_eq!(
        cloud.count("/v1/chat/completions"),
        0,
        "auto:local is LAN only: the cloud level pool must not be called while the LAN answers"
    );
}

#[tokio::test]
async fn cycle_recovers_shared_breaker_for_legacy_and_fallback_routes() {
    let cloud = spawn_compat().await;
    let models = ["recovery", "legacy", "quota-fallback", "profile", "pinned"];
    let h = start(&format!(
        r#"{}
{}{}
[[tiers]]
name = "cloud"
backend = "openai_compat"
base_url = "{base}"
api_key = "test-key"
models = ["legacy"]
[cloud.openai_fallback]
base_url = "{base}"
api_key = "test-key"
models = ["profile"]
[cloud.quota_fallback]
backend = "openai_compat"
# Generic compat endpoints share their host breaker; Gemini uses a provider-wide key.
dialect = "generic"
base_url = "{base}"
api_key = "test-key"
models = ["quota-fallback"]
"#,
        router_section(20),
        // Every endpoint below shares this host, so its whitelist covers each route's model.
        compat_provider("gateway", &cloud.url, &models),
        effort_levels("gateway", &["recovery"]),
        base = cloud.url
    ))
    .await;
    let pinned = Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: true,
        provider: cloud.url.trim_start_matches("http://").to_owned(),
        model: "pinned".into(),
    };
    let cases = [
        (
            "legacy",
            None,
            vec![Step::Tier {
                tier: Tier::Cloud,
                models: None,
            }],
        ),
        (
            "quota-fallback",
            None,
            vec![Step::QuotaFallback {
                model: "quota-fallback".into(),
                provider: "gemini".into(),
            }],
        ),
        (
            "profile",
            None,
            vec![Step::ProfileProvider {
                provider: ProfileProvider::Openai,
                model: "profile".into(),
                effort: None,
            }],
        ),
        ("pinned", Some(pinned), vec![]),
    ];
    let conv = Conversation::default();
    let opts = CallOpts::default();
    let mut expected_calls = Vec::new();
    for (model, sticky, steps) in cases {
        cloud.set(|b| {
            b.status = Some(503);
            b.error_body = r#"{"error":"temporary failure"}"#.into();
        });
        let Err(failure) = h
            .app
            .walk_sticky(sticky.as_ref(), steps.clone(), &conv, &opts)
            .await
        else {
            panic!("upstream failure must open the shared breaker");
        };
        assert_eq!(failure.attempts.len(), 1, "{failure:?}");
        assert!(
            failure.attempts[0].contains("temporary failure"),
            "{failure:?}"
        );
        expected_calls.extend([model, model]);
        cloud.set(|b| b.status = None);
        let Err(blocked) = h
            .app
            .walk_sticky(sticky.as_ref(), steps.clone(), &conv, &opts)
            .await
        else {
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
            .walk_sticky(sticky.as_ref(), steps, &conv, &opts)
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
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{idle}",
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
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{idle}",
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
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{}{idle}",
        router_section(20),
        ollama_tier("local", &local.url, None, "supports_tools = true\n"),
        ollama_tier("remote", &remote.url, None, "")
    );
    let h = start(&toml).await;
    let r = h
        .post(
            "/v1/chat/completions",
            json!({"model": "auto:local", "stream": false, "tools": tools(), "messages": user("list the files")}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "local");
}

#[tokio::test]
async fn a_tool_support_flag_of_false_skips_a_backend_that_has_tools() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{idle}",
        router_section(20),
        ollama_tier("local", &local.url, None, "supports_tools = false\n")
    );
    let h = start(&toml).await;
    let r = h
        .post(
            "/v1/chat/completions",
            json!({"model": "auto:local", "stream": false, "tools": tools(), "messages": user("list the files")}),
        )
        .await;

    assert_eq!(r.status, 503, "{}", r.body);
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
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{idle}",
        router_section(20),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", None)
    );
    let h = start(&toml).await;

    let first = h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    assert_eq!(first.status, 502, "{}", first.body);
    assert_eq!(cloud.count("/v1/chat/completions"), 2, "one retry");

    let second = h.chat("cloud/claude-haiku-5-5", user("again"), false).await;
    assert_eq!(second.status, 503, "{}", second.body);
    assert_eq!(
        cloud.count("/v1/chat/completions"),
        2,
        "the open circuit spares the cloud"
    );
    assert!(second.body.contains("circuit open"), "{}", second.body);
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
    let models = ["gpt-6-luna", "gpt-6-sol"];
    let h = start(&format!(
        "{}{}{}",
        router_section(20),
        compat_provider("cloud", &cloud.url, &models),
        effort_levels("cloud", &models)
    ))
    .await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.body.contains("reply from gpt-6-sol"), "{}", r.body);
    let asked = asked_models(&cloud, "/v1/chat/completions");
    assert!(asked.contains(&"gpt-6-sol".to_owned()), "{asked:?}");
    assert!(
        asked
            .iter()
            .all(|model| model == "gpt-6-luna" || model == "gpt-6-sol"),
        "{asked:?}"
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
    let models = ["gpt-6-luna", "gpt-6-sol"];
    let h = start(&format!(
        "{}{}{}",
        router_section(20),
        compat_provider("cloud", &cloud.url, &models),
        effort_levels("cloud", &models)
    ))
    .await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let asked = asked_models(&cloud, "/v1/chat/completions");
    assert!(
        asked.contains(&"gpt-6-sol".to_owned()),
        "auto should try an eligible cloud model: {asked:?}"
    );
    assert!(
        asked
            .iter()
            .all(|model| model == "gpt-6-luna" || model == "gpt-6-sol"),
        "{asked:?}"
    );
}

#[tokio::test]
async fn the_anthropic_token_budget_stops_cloud_traffic_once_spent() {
    let cloud = spawn_compat().await;
    let gem = spawn_compat().await;
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{}{idle}",
        router_section(20),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", None),
        gemini_section(&gem.url, "anthropic_tokens_per_month = 1\n")
    );
    let h = start(&toml).await;

    let first = h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    assert_eq!(first.header("x-ai-router-tier"), "cloud", "{}", first.body);

    let second = h.chat("cloud/claude-haiku-5-5", user("again"), false).await;
    assert!(
        second.body.contains("router budget used"),
        "the spent budget must stop the second cloud call: {}",
        second.body
    );
    assert_eq!(cloud.count("/v1/chat/completions"), 1);
}

#[tokio::test]
async fn a_cloud_tier_without_a_key_is_skipped_and_says_which_key_it_wants() {
    let cloud = spawn_compat().await;
    let keys = [
        (
            "api_key_env = \"AI_ROUTER_TEST_UNSET_KEY\"",
            "no API key (set AI_ROUTER_TEST_UNSET_KEY)",
        ),
        ("", "no API key (set api_key)"),
    ];
    for (key, message) in keys {
        let h = start(&format!(
            "{}\n[[provider.definition]]\nname = \"cloud\"\nenabled = true\nbackend = \"openai_compat\"\nbase_url = \"{}\"\n{key}\nmodels = [{{ id = \"claude-haiku-5-5\" }}]\n{}",
            router_section(20),
            cloud.url,
            effort_levels("cloud", &["claude-haiku-5-5"])
        ))
        .await;
        let r = h.chat("auto:cloud", user("hi"), false).await;
        assert!(r.body.contains(message), "{message}: {}", r.body);
    }
    assert_eq!(
        cloud.count("/v1/chat/completions"),
        0,
        "a keyless provider must not be called"
    );
}

#[tokio::test]
async fn a_request_too_big_for_the_cloud_context_skips_it_without_fallback() {
    let cloud = spawn_compat().await;
    let gem = spawn_compat().await;
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{}{idle}",
        router_section(20),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", Some(1)),
        gemini_section(&gem.url, "")
    );
    let h = start(&toml).await;
    let r = h
        .chat("cloud/claude-haiku-5-5", user("hi there"), false)
        .await;
    assert_eq!(r.status, 503, "{}", r.body);
    assert!(r.body.contains("tokens exceed num_ctx 1"), "{}", r.body);
    assert_eq!(cloud.count("/v1/chat/completions"), 0);
}

#[tokio::test]
async fn a_cloud_context_that_fits_the_prompt_serves_it() {
    let cloud = spawn_compat().await;
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{idle}",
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
    let idle = idle_levels().await;
    let toml = format!(
        "{}\n[cloud]\n{}{idle}",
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
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{idle}",
        router_section(20),
        cloud_tier("http://", "api_key = \"anthropic-key\"", None)
    );
    let h = start(&toml).await;
    let r = h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    assert_ne!(r.status, 200, "{}", r.body);
    assert!(
        !r.body.contains("offline"),
        "no host, so no probe: {}",
        r.body
    );
}

#[tokio::test]
async fn a_tier_without_num_ctx_has_no_context_limit() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{idle}",
        router_section(20),
        ollama_tier("local", &local.url, None, "")
    );
    let h = start(&toml).await;
    let r = h.chat("auto:local", user("rename x"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "local");
}

#[tokio::test]
async fn a_generic_openai_compatible_tier_is_labelled_by_its_host() {
    let cloud = spawn_compat().await;
    let idle = idle_levels().await;
    let toml = format!(
        "{}\n[[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\nbase_url = \"{}\"\napi_key = \"k\"\nmodels = [\"m\"]\n{idle}",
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
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{}{idle}",
        router_section(20),
        ollama_tier("local", &local.url, None, ""),
        ollama_tier("remote", &remote.url, None, "")
    );
    let h = start(&toml).await;
    let r = h.chat("auto:local", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
}

#[tokio::test]
async fn an_empty_answer_from_the_cloud_is_a_failure_not_a_reply() {
    let cloud = spawn_compat().await;
    cloud.set(|b| b.raw = Some(String::new()));
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{idle}",
        router_section(20),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", None)
    );
    let h = start(&toml).await;
    let r = h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    assert_eq!(r.status, 502, "{}", r.body);
    assert!(r.body.contains("empty response"), "{}", r.body);
}

#[tokio::test]
async fn a_garbled_first_event_moves_on() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    local.set(|b| b.raw = Some("this is not json\n".into()));
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{}{idle}",
        router_section(20),
        ollama_tier("local", &local.url, None, ""),
        ollama_tier("remote", &remote.url, None, "")
    );
    let h = start(&toml).await;
    let r = h.chat("auto:local", user("rename x"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
}

#[tokio::test]
async fn auto_can_reach_a_fast_backend_when_another_backend_is_slow() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    local.set(|b| b.delay = Some(Duration::from_secs(3)));
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{}{idle}",
        router_section(1),
        ollama_tier("local", &local.url, None, ""),
        ollama_tier("remote", &remote.url, None, "")
    );
    let h = start(&toml).await;
    let r = h.chat("auto:local", user("rename x"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
}

#[tokio::test]
async fn a_provider_first_event_timeout_skips_a_slow_ollama_host() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    local.set(|b| b.delay = Some(Duration::from_secs(3)));
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}\n[[provider.definition]]\nname = \"ollama\"\nenabled = true\npriority = 10\nbackend = \"ollama\"\nhosts = [\"{}\", \"{}\"]\nmodels = [{{ id = \"{QWEN}\" }}]\nfirst_event_timeout_seconds = 1\n{}",
        router_section(120),
        local.url,
        remote.url,
        effort_levels("ollama", &[QWEN]),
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
    let idle = idle_levels().await;
    let toml = format!(
        "{}{}{}{idle}",
        router_section(20),
        ollama_tier("local", &dead, None, ""),
        ollama_tier("remote", &remote.url, None, "")
    );
    let h = start(&toml).await;

    let first = h.chat("auto:local", user("rename x"), false).await;
    assert_eq!(first.header("x-ai-router-tier"), "remote", "{}", first.body);

    let second = h.chat("auto:local", user("rename y"), false).await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert_eq!(second.header("x-ai-router-tier"), "remote");
}

#[tokio::test]
async fn a_partial_config_routes_through_the_tiers_it_has() {
    // No local and no cloud tier: the LAN chain still names them, and skips them at run time.
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}{}{}",
        router_section(20),
        ollama_tier("remote", &remote.url, None, ""),
        ollama_provider("pool", &[remote.url.as_str()], &[QWEN]),
        effort_levels("pool", &[QWEN])
    );
    let h = start(&toml).await;
    let lan = h.chat("auto:local", user("rename x"), false).await;
    assert_eq!(lan.header("x-ai-router-tier"), "remote", "{}", lan.body);
    let hard = h
        .chat("auto", user("why does this deadlock under load?"), false)
        .await;
    assert_eq!(hard.status, 200, "{}", hard.body);
    assert!(
        hard.header("x-ai-router-reason")
            .contains("auto effort standard"),
        "{}",
        hard.header("x-ai-router-reason")
    );
}
