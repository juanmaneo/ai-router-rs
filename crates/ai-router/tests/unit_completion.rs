#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::completion`, exercising the public API.

use crate::support;

use ai_router::backends::BackendError;
use ai_router::completion::*;
use ai_router::router::App;

use serde_json::json;
use std::error::Error;
use std::time::Duration;

fn fim(p: &str, s: &str) -> Fim {
    Fim {
        prefix: p.into(),
        suffix: s.into(),
    }
}

#[test]
fn star_coder_format() {
    let p = "<fim_prefix>fn main() {\n    let x = <fim_suffix>;\n}<fim_middle>";
    assert_eq!(parse_fim(p, None), fim("fn main() {\n    let x = ", ";\n}"));
}

#[test]
fn qwen_and_codegemma_format() {
    let p = "<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>";
    assert_eq!(parse_fim(p, None), fim("a", "b"));
}

#[test]
fn mellum_order_suffix_first() {
    let p = "<fim_suffix>tail<fim_prefix>head<fim_middle>";
    assert_eq!(parse_fim(p, None), fim("head", "tail"));
}

#[test]
fn code_llama_padding_is_stripped() {
    assert_eq!(
        parse_fim("<PRE> head <SUF> tail <MID>", None),
        fim("head", "tail")
    );
}

#[test]
fn deepseek_format() {
    let p = "<｜fim▁begin｜>head<｜fim▁hole｜>tail<｜fim▁end｜>";
    assert_eq!(parse_fim(p, None), fim("head", "tail"));
}

#[test]
fn codestral_format_has_suffix_first() {
    assert_eq!(
        parse_fim("[SUFFIX]tail[PREFIX]head", None),
        fim("head", "tail")
    );
}

#[test]
fn no_markers_is_all_prefix_and_suffix_field_wins() {
    assert_eq!(parse_fim("just text", None), fim("just text", ""));
    assert_eq!(parse_fim("pre", Some("post")), fim("pre", "post"));
}

#[test]
fn code_that_mentions_markers_in_the_middle_of_the_prefix_still_splits_once() {
    // a literal marker inside the *prefix text* is indistinguishable; we only
    // promise a deterministic split at the first marker of each kind
    let p = "<fim_prefix>let s = \"x\";<fim_suffix>\n<fim_middle>";
    let f = parse_fim(p, None);
    assert_eq!(f.prefix, "let s = \"x\";");
    assert_eq!(f.suffix, "\n");
}

#[test]
fn request_prompt_can_be_an_array_and_stops_parse() {
    let r: CompletionRequest = serde_json::from_value(
        json!({"model": "autocomplete", "prompt": ["a", "b"], "stop": ["x"], "max_tokens": 5}),
    )
    .expect("test setup failed");
    assert_eq!(r.prompt_text(), "ab");
}

fn completion_config(local: &str) -> String {
    format!(
        r#"
[router]
log_decisions = ""

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["{local}"]
models = ["{}"]

[completion]
tier = "local"
model = "mellum"
{}"#,
        support::QWEN,
        support::DISABLED_LEVEL_PROFILES
    )
}

#[tokio::test]
async fn a_stop_list_is_sent_and_a_stop_of_another_shape_is_ignored() {
    let local = support::spawn_ollama(&["mellum:latest"], &[]).await;
    let h = support::start(&completion_config(&local.url)).await;
    let listed: CompletionRequest = serde_json::from_value(
        json!({"prompt": "<fim_prefix>a<fim_suffix>b<fim_middle>", "stop": ["x", 1, "y"]}),
    )
    .expect("a stop list should deserialize");
    complete(&h.app, &listed)
        .await
        .expect("the local host has the model and should answer");
    let odd: CompletionRequest = serde_json::from_value(json!({"prompt": "c", "stop": 7}))
        .expect("a numeric stop should deserialize");
    complete(&h.app, &odd)
        .await
        .expect("the local host has the model and should answer");
    let sent = local.seen("/api/generate");
    assert_eq!(
        sent[0]["options"]["stop"],
        json!(["x", "y"]),
        "only the string entries of a stop list should be sent"
    );
    assert!(
        sent[1]["options"].get("stop").is_none(),
        "a stop that is neither text nor a list should be dropped: {}",
        sent[1]
    );
}

#[tokio::test]
async fn a_completion_tier_missing_from_the_config_is_a_503()
-> Result<(), Box<dyn std::error::Error>> {
    let toml = r#"
[router]
log_decisions = ""

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["http://127.0.0.1:1"]
models = ["qwen3.6:35b-a3b"]

[completion]
tier = "local"
model = "autocomplete"
"#;
    let mut cfg = ai_router::config::Config::from_toml_str(&format!(
        "{toml}{}",
        support::DISABLED_LEVEL_PROFILES
    ))?;
    cfg.tiers.clear();
    cfg.router.ollama_catalog_path = std::env::temp_dir()
        .join(format!(
            "ai-router-completion-{}.json",
            uuid::Uuid::new_v4()
        ))
        .display()
        .to_string();
    let app = App::new(cfg)?;
    let req: CompletionRequest = serde_json::from_value(json!({"prompt": "fn a() {"}))?;
    match complete(&app, &req).await {
        Ok(_) => Err("a completion without its tier must not succeed".into()),
        Err(error) => {
            assert_eq!(error.status(), 503, "a missing tier should be a 503");
            let message = error.to_string();
            assert!(message.contains("`local` is not configured"), "{message}");
            Ok(())
        }
    }
}

fn cached_config(host: &str, dir: &std::path::Path) -> ai_router::config::Config {
    let mut cfg = ai_router::config::Config::from_toml_str(&completion_config(host))
        .expect("the completion config should parse");
    cfg.router.ollama_catalog_path = dir.join("catalog.json").display().to_string();
    cfg.cache = Some(ai_router::config::CacheConfig {
        path: dir.join("cache").display().to_string(),
        ..ai_router::config::CacheConfig::default()
    });
    cfg
}

#[test]
fn completion_cache_lookups_wait_for_the_blocking_pool() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .expect("the single-worker runtime should build");
    for valid in [true, false] {
        let dir = tempfile::tempdir().expect("the cache directory should be created");
        let mut cfg = cached_config("http://127.0.0.1:1", dir.path());
        // A miss must fail locally, without DNS or network work using the blocking pool.
        cfg.tiers.clear();
        let c = cfg.completion.as_ref().expect("completion is configured");
        let key = ai_router::cache::Key::of(&json!([
            "fim",
            c.model,
            "prefix",
            "",
            c.max_tokens,
            c.temperature,
            null,
            []
        ]));
        let app = App::new(cfg).expect("the app should initialize");
        let cache = app.cache.as_ref().expect("the cache is configured");
        let body = if valid {
            json!({"text": "cached", "finish": "stop", "backend": "offline", "tier": "local"})
        } else {
            json!("incompatible completion shape")
        };
        cache.put(key, &body);
        let req: CompletionRequest =
            serde_json::from_value(json!({"prompt": "prefix"})).expect("the request should parse");
        runtime.block_on(async {
            let (release, wait) = std::sync::mpsc::channel();
            let (ready, started) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                ready.send(()).expect("the test should still be waiting");
                wait.recv_timeout(std::time::Duration::from_secs(10))
                    .expect("the blocking worker should be released");
            });
            started.await.expect("the blocking worker should start");
            let pending = complete(&app, &req);
            tokio::pin!(pending);
            assert!(
                futures_util::poll!(&mut pending).is_pending(),
                "a cache lookup must yield while the blocking pool is occupied"
            );
            assert_eq!(cache.stats()["hits"], 0, "the lookup has not run inline");
            assert_eq!(cache.stats()["misses"], 0, "deletion has not run inline");
            release
                .send(())
                .expect("the blocking worker should be alive");
            blocker.await.expect("the blocking worker should finish");
            let result = tokio::time::timeout(std::time::Duration::from_secs(10), pending)
                .await
                .expect("the lookup should finish after the pool is released");
            if valid {
                let done = result.expect("the cached answer needs no backend");
                assert!(done.cached, "the answer should be a cache hit");
                assert_eq!(done.text, "cached");
            } else {
                assert!(
                    matches!(result, Err(CompletionError::TierNotConfigured(_))),
                    "an incompatible answer should be a miss, not a request-level cache error"
                );
            }
        });
        drop(app);
        let db = lumen_flashkv::Db::open(
            &dir.path().join("cache"),
            lumen_flashkv::DbOptions::default(),
        )
        .expect("no detached cache operation should retain the store");
        assert_eq!(
            db.scan(&[], None)
                .expect("the disk rows should be readable")
                .len(),
            usize::from(valid),
            "an incompatible row should be deleted before the completion returns"
        );
    }
}

#[tokio::test]
async fn completion_stores_are_finished_before_return_and_survive_restart() {
    let dir = tempfile::tempdir().expect("the cache directory should be created");
    let local = support::spawn_ollama(&["mellum:latest"], &[]).await;
    let cfg = cached_config(&local.url, dir.path());
    let app = App::new(cfg.clone()).expect("the app should initialize");
    let req: CompletionRequest =
        serde_json::from_value(json!({"prompt": "prefix"})).expect("the request should parse");
    let first = complete(&app, &req)
        .await
        .expect("the backend should answer");
    assert!(!first.cached);
    assert_eq!(
        app.cache.as_ref().expect("cache configured").stats()["stores"],
        1
    );
    drop(app);

    let reopened = App::new(cfg).expect("the app should reopen its disk cache");
    let second = complete(&reopened, &req)
        .await
        .expect("the disk cache should answer");
    assert!(
        second.cached,
        "the completed store should survive reopening"
    );
    assert_eq!(second.text, first.text);
    assert_eq!(
        local.count("/api/generate"),
        1,
        "no second generation is needed"
    );
}

#[tokio::test]
async fn completion_source_skips_missing_models_and_exposes_the_first_backend_failure() {
    let missing = support::spawn_ollama(&[support::QWEN], &[]).await;
    let first = support::spawn_ollama(&["mellum:latest"], &[]).await;
    first.set(|behavior| {
        behavior.status = Some(503);
        behavior.error_body = "warming up".into();
    });
    let last = support::spawn_ollama(&["mellum:latest"], &[]).await;
    last.set(|behavior| {
        behavior.status = Some(401);
        behavior.error_body = "credentials expired".into();
    });
    let config = completion_config(&missing.url).replace(
        &format!("hosts = [\"{}\"]", missing.url),
        &format!(
            "hosts = [\"{}\", \"{}\", \"{}\"]",
            missing.url, first.url, last.url
        ),
    );
    let harness = support::start(&config).await;
    let request: CompletionRequest = serde_json::from_value(json!({"prompt": "prefix"}))
        .expect("the completion request should parse");
    let Err(error) = complete(&harness.app, &request).await else {
        panic!("missing models and failed generation must exhaust the candidates");
    };
    let CompletionError::NoBackend(failures) = &error else {
        panic!("the completion should retain the failed candidates: {error:?}");
    };
    assert_eq!(error.status(), 503);
    assert_eq!(
        failures.0.len(),
        3,
        "all candidate failures should remain available"
    );
    assert!(matches!(
        failures.0[0],
        CompletionAttemptError::ModelNotPulled { .. }
    ));
    assert!(matches!(
        failures.0[2],
        CompletionAttemptError::Backend {
            source: BackendError::Auth { status: 401, .. },
            ..
        }
    ));
    let aggregate = error
        .source()
        .expect("the completion error should expose its candidate failures")
        .downcast_ref::<CompletionFailures>()
        .expect("the first source should be the typed failure collection");
    assert!(std::ptr::eq(aggregate, failures));
    let attempt = aggregate
        .source()
        .expect("the source should skip missing models and find a backend failure")
        .downcast_ref::<CompletionAttemptError>()
        .expect("the source should retain the backend attempt and its label");
    assert!(
        std::ptr::eq(attempt, &failures.0[1]),
        "the first backend failure should win over subsequent failures"
    );
    let backend = attempt
        .source()
        .expect("the failed attempt should expose its backend error")
        .downcast_ref::<BackendError>()
        .expect("the backend failure should remain typed");
    assert!(matches!(backend, BackendError::Server { status: 503, .. }));
    let message = backend
        .source()
        .expect("the provider message should remain a cause");
    assert_eq!(message.to_string(), "warming up");
    assert!(
        message.source().is_none(),
        "a provider message should end the chain"
    );
    assert_eq!(missing.count("/api/generate"), 0);
    assert_eq!(first.count("/api/generate"), 1);
    assert_eq!(last.count("/api/generate"), 1);
}

#[test]
fn completion_failures_without_backend_attempts_have_no_source() {
    let empty = CompletionFailures(vec![]);
    assert!(
        empty.source().is_none(),
        "an empty failure list has no cause"
    );
    assert_eq!(empty.to_string(), "");

    let skipped = CompletionFailures(vec![
        CompletionAttemptError::CircuitOpen {
            backend: "ollama@offline".into(),
            remaining: Duration::from_secs(30),
        },
        CompletionAttemptError::ModelNotPulled {
            backend: "ollama@missing".into(),
            model: "mellum:latest".into(),
        },
    ]);
    assert!(
        skipped.source().is_none(),
        "skipped candidates do not invent an underlying backend error"
    );
    assert_eq!(
        skipped.to_string(),
        "ollama@offline: circuit open for 30s; ollama@missing: mellum:latest is not pulled"
    );
}

#[test]
fn completion_failure_display_propagates_item_and_separator_write_errors() {
    use std::io::{ErrorKind, Write};

    let failures = CompletionFailures(vec![
        CompletionAttemptError::ModelNotPulled {
            backend: "ollama@first".into(),
            model: "mellum:latest".into(),
        },
        CompletionAttemptError::Backend {
            backend: "ollama@second".into(),
            source: BackendError::Server {
                status: 503,
                message: "warming up".into(),
            },
        },
    ]);
    let first = "ollama@first: mellum:latest is not pulled";
    let expected = format!("{first}; ollama@second: server error (HTTP 503): warming up");
    for capacity in [0, first.len(), first.len() + 2, expected.len() - 1] {
        let mut buffer = vec![0; capacity];
        let error = write!(buffer.as_mut_slice(), "{failures}")
            .expect_err("a full output buffer must propagate a formatting failure");
        assert_eq!(error.kind(), ErrorKind::WriteZero);
        assert_eq!(
            buffer,
            expected.as_bytes()[..capacity],
            "formatting should stop at the failed item or separator write"
        );
    }
    let mut complete_buffer = vec![0; expected.len()];
    write!(complete_buffer.as_mut_slice(), "{failures}")
        .expect("an exactly sized buffer should hold every failure and separator");
    assert_eq!(complete_buffer, expected.as_bytes());
}

#[test]
fn a_segment_runs_to_the_end_when_no_marker_follows_it() {
    // Codestral has no middle marker, so the trailing prefix segment ends the prompt.
    assert_eq!(parse_fim("[SUFFIX]b[PREFIX]a", None), fim("a", "b"));
    assert_eq!(
        parse_fim("<fim_prefix><fim_suffix>tail<fim_middle>", None),
        fim("", "tail")
    );
    // Code Llama padding is stripped on both sides, even without a middle marker
    assert_eq!(parse_fim("<PRE> a b <SUF> c ", None), fim("a b", "c"));
}
