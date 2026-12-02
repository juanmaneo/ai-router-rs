#![allow(clippy::expect_used)]
//! The prompt/response cache in front of every model call: a call identical to an
//! earlier one is answered without reaching the model.

use crate::support as common;

use ai_router::effort::EffortLevel;
use common::*;
use serde_json::{Value, json};

const CACHE: &str = "\n[cache]\npath = \"\"\n";

const COMPLETION: &str = "\n[completion]\ntier = \"local\"\nmodel = \"mellum\"\n";

const PIPELINE: &str = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "draft"
  tier = "local"
  model = "draft-m"
  prompt = "draft"
  input = "request"
  [[profiles.stages]]
  name = "final"
  tier = "local"
  model = "final-m"
  prompt = "refine"
  input = "request+previous"
"#;

const ASK: &str = "Write a function in Rust that adds two numbers";

struct World {
    local: Mock,
    remote: Mock,
    cloud: Mock,
    gem: Mock,
    h: Harness,
}

impl World {
    fn chat_calls(&self) -> usize {
        self.local.count("/api/chat")
            + self.remote.count("/api/chat")
            + self.cloud.count("/v1/chat/completions")
            + self.gem.count("/v1/chat/completions")
    }
}

async fn world(extra: &str) -> World {
    let local = spawn_ollama(
        &[QWEN, "mellum:latest", "draft-m:latest", "final-m:latest"],
        &[QWEN],
    )
    .await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &format!("{COMPLETION}{PIPELINE}{extra}"),
    ))
    .await;
    World {
        local,
        remote,
        cloud,
        gem,
        h,
    }
}

fn fim(suffix: &str) -> Value {
    json!({"model": "autocomplete", "prompt": format!("<fim_prefix>fn a() {{<fim_suffix>{suffix}<fim_middle>")})
}

fn user(t: &str) -> Value {
    json!([{"role": "user", "content": t}])
}

/// Completions actually generated (a pipeline also warms Mellum, without a prompt).
fn generated(local: &Mock) -> usize {
    local
        .seen("/api/generate")
        .iter()
        .filter(|b| b["prompt"] == "fn a() {")
        .count()
}

#[tokio::test]
async fn a_repeated_completion_is_answered_from_the_cache() {
    let w = world(CACHE).await;
    let first = w.h.post("/v1/completions", fim("}")).await;
    let second = w.h.post("/v1/completions", fim("}")).await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert_eq!(generated(&w.local), 1);
    assert_eq!(
        second.json()["choices"][0]["text"],
        first.json()["choices"][0]["text"]
    );
    assert_eq!(
        second.header("x-ai-router-reason"),
        "autocomplete (FIM), cache hit"
    );
    assert_eq!(
        second.header("x-ai-router-backend"),
        first.header("x-ai-router-backend")
    );

    w.h.post("/v1/completions", fim("};")).await;
    assert_eq!(generated(&w.local), 2);
    let s = w.h.get("/v1/router/status").await.json();
    assert_eq!(s["cache"]["hits"], 1);
    assert_eq!(s["cache"]["stores"], 2);
    assert_eq!(s["cache"]["on_disk"], false);
}

#[tokio::test]
async fn chat_cache_is_isolated_by_configured_provider_and_model() {
    for backend in ["ollama", "openai_compat"] {
        let models = ["first:latest", "second:latest"];
        let mock = if backend == "ollama" {
            spawn_ollama(&models, &models).await
        } else {
            spawn_compat().await
        };
        let mut definitions = String::from(CACHE);
        for name in ["left", "right"] {
            definitions.push_str(&format!(
                "\n[[provider.definition]]\nname = {name:?}\nbackend = {backend:?}\nhosts = [{url:?}]\nbase_url = {url:?}\napi_key = \"mock-only\"\nmodels = [{{ id = {first:?} }}, {{ id = {second:?} }}]\n",
                url = mock.url,
                first = models[0],
                second = models[1],
            ));
            for (index, model) in models.iter().enumerate() {
                definitions.push_str(&format!(
                    "\n[[profiles]]\nname = \"{name}-{index}\"\nprovider = {name:?}\nmodel = {model:?}\nprompt = \"passthrough\"\ninput = \"request\"\n"
                ));
            }
        }
        let harness = start(&config(
            &mock.url,
            &mock.url,
            &mock.url,
            &mock.url,
            &definitions,
        ))
        .await;
        let path = if backend == "ollama" {
            "/api/chat"
        } else {
            "/v1/chat/completions"
        };
        for stream in [false, true] {
            for name in ["left", "right"] {
                for (index, model) in models.iter().enumerate() {
                    let response = harness
                        .chat(&format!("profile/{name}-{index}"), user("hello"), stream)
                        .await;
                    assert_eq!(
                        response.status, 200,
                        "{backend}/{name}/{model}: {}",
                        response.body
                    );
                }
            }
            assert_eq!(
                mock.count(path),
                4,
                "{backend}: each provider/model pair must have its own entry; only its own repeat may hit"
            );
        }
        let requested: Vec<String> = mock
            .seen(path)
            .iter()
            .map(|request| {
                request["model"]
                    .as_str()
                    .expect("backend request must identify its model")
                    .to_owned()
            })
            .collect();
        assert_eq!(
            requested,
            models.repeat(2),
            "{backend}: neither provider nor model may reuse another pair's response"
        );
    }
}

#[tokio::test]
async fn chat_cache_is_isolated_between_ollama_hosts() {
    let w = world(CACHE).await;
    for _ in 0..2 {
        for tier in ["local", "remote"] {
            let response = w.h.chat(&format!("{tier}/{QWEN}"), user("hi"), false).await;
            assert_eq!(
                response.status, 200,
                "{tier} must answer: {}",
                response.body
            );
            assert_eq!(
                response.header("x-ai-router-tier"),
                tier,
                "cache hits must retain the selected target"
            );
        }
    }
    assert_eq!(
        w.local.count("/api/chat"),
        1,
        "local must populate only its own cache entry"
    );
    assert_eq!(
        w.remote.count("/api/chat"),
        1,
        "remote must not reuse the local answer even for the same model"
    );
}

#[tokio::test]
async fn completion_fallback_cache_does_not_replace_the_primary_backend() {
    let llama = spawn_llama_cpp().await;
    llama.set(|behavior| {
        behavior.status = Some(500);
        behavior.generate = "llama answer".into();
    });
    let ollama = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    ollama.set(|behavior| behavior.generate = "ollama answer".into());
    let settings = config(
        &ollama.url,
        &ollama.url,
        &ollama.url,
        &ollama.url,
        &format!("{COMPLETION}llama_cpp_url = {:?}\n{CACHE}", llama.url),
    )
    .replace("breaker_failures = 1", "breaker_failures = 100");
    let harness = start(&settings).await;
    for _ in 0..2 {
        let response = harness.post("/v1/completions", fim("}")).await;
        assert_eq!(
            response.status, 200,
            "fallback must answer: {}",
            response.body
        );
        assert_eq!(
            response.json()["choices"][0]["text"],
            "ollama answer",
            "fallback must serve its own answer"
        );
    }
    llama.set(|behavior| behavior.status = None);
    for _ in 0..2 {
        let response = harness.post("/v1/completions", fim("}")).await;
        assert_eq!(
            response.status, 200,
            "primary must answer: {}",
            response.body
        );
        assert_eq!(
            response.json()["choices"][0]["text"],
            "llama answer",
            "a recovered primary must not reuse the fallback cache entry"
        );
        assert!(
            response
                .header("x-ai-router-backend")
                .starts_with("llama_cpp@"),
            "the cache must preserve the actual backend identity"
        );
    }
    assert_eq!(
        llama.count("/completion"),
        3,
        "primary must be attempted before consulting the fallback cache and then hit its own cache"
    );
    assert_eq!(
        generated(&ollama),
        1,
        "fallback repeats must hit only the fallback cache entry"
    );
}

#[tokio::test]
async fn an_empty_completion_is_asked_again() {
    let w = world(CACHE).await;
    w.local.set(|b| b.generate = String::new());
    w.h.post("/v1/completions", fim("}")).await;
    w.h.post("/v1/completions", fim("}")).await;
    assert_eq!(generated(&w.local), 2);
}

#[tokio::test]
async fn a_repeated_chat_is_replayed_with_its_reasoning_whatever_the_sampling() {
    let w = world(CACHE).await;
    w.local.set(|b| b.thinking = Some("pondering".into()));
    let ask = |stream: bool| {
        w.h.post(
            "/v1/chat/completions",
            json!({"model": format!("local/{QWEN}"), "messages": user("hi"), "stream": stream, "temperature": 0.7}),
        )
    };
    let first = ask(true).await;
    let second = ask(true).await;
    assert_eq!(w.chat_calls(), 1);
    assert_eq!(second.sse_text("content"), first.sse_text("content"));
    let citation = second.sse_text("reasoning_content");
    assert!(citation.contains(" ("), "{citation}");
    assert!(!citation.contains("pondering"));
    // Streaming headers are flushed before the router can inspect the cache or
    // choose a backend; the single backend call above confirms this was a cache hit.
    assert!(second.header("x-ai-router-reason").contains("local"));
    assert_eq!(second.header("x-ai-router-backend"), "routing");
    assert_eq!(second.header("x-ai-router-tier"), "pending");

    // streaming or not is the same call to the model
    let third = ask(false).await;
    assert_eq!(
        third.json()["choices"][0]["message"]["content"],
        format!("reply from {QWEN}")
    );
    assert_eq!(w.chat_calls(), 1);

    // other sampling is another call
    w.h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    assert_eq!(w.chat_calls(), 2);
}

#[tokio::test]
async fn every_stage_of_a_pipeline_goes_through_the_cache() {
    let w = world(CACHE).await;
    let first = w.h.chat("auto", user(ASK), true).await;
    let second = w.h.chat("auto", user(ASK), true).await;
    assert_eq!(second.sse_text("content"), first.sse_text("content"));
    assert_eq!(w.local.count("/api/chat"), 2, "each stage ran once");
    assert_eq!(second.header("x-ai-router-profile"), "rust");
}

#[tokio::test]
async fn a_cached_answer_is_served_while_its_backend_is_down() {
    let w = world(CACHE).await;
    w.h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    // another question fails and opens the local breaker (one failure in the tests)
    w.local.set(|b| b.status = Some(500));
    w.h.chat(&format!("local/{QWEN}"), user("other"), false)
        .await;
    let calls = w.local.count("/api/chat");

    let r = w.h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        r.json()["choices"][0]["message"]["content"],
        format!("reply from {QWEN}")
    );
    assert_eq!(r.header("x-ai-router-tier"), "local");
    assert_eq!(
        w.local.count("/api/chat"),
        calls,
        "the model was not called"
    );
}

#[tokio::test]
async fn cloud_answers_are_cached_too() {
    let w = world(CACHE).await;
    let first = w.h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    let second = w.h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert_eq!(second.status, 200, "{}", second.body);
    assert_eq!(w.cloud.count("/v1/chat/completions"), 1);

    let first_json = first.json();
    let second_json = second.json();
    let first_message = &first_json["choices"][0]["message"];
    let second_message = &second_json["choices"][0]["message"];
    assert_eq!(second_message["content"], first_message["content"]);

    let has_haiku_citation = |message: &Value| {
        let reasoning = message["reasoning_content"].as_str().unwrap_or_default();
        ai_router::prompts::haiku()
            .iter()
            .any(|haiku| reasoning.ends_with(&format!("{} ({})", haiku.text, haiku.source)))
    };
    assert!(has_haiku_citation(first_message), "{first_message}");
    assert!(has_haiku_citation(second_message), "{second_message}");
    let second_reasoning = second_message["reasoning_content"]
        .as_str()
        .unwrap_or_default();
    assert!(second_reasoning.contains("Provider:"), "{second_reasoning}");
    assert!(second_reasoning.contains("Model:"), "{second_reasoning}");
    assert_eq!(
        second.json()["usage"]["total_tokens"],
        0,
        "a replay costs nothing"
    );
}

#[tokio::test]
async fn a_replayed_tool_call_gets_a_fresh_id() {
    let w = world(CACHE).await;
    w.local.set(|b| {
        b.reply = Reply::ToolCall {
            name: "ls".into(),
            args: json!({}),
        }
    });
    let ask = || {
        w.h.post(
            "/v1/chat/completions",
            json!({"model": format!("local/{QWEN}"), "messages": user("list"), "tools": tools()}),
        )
    };
    let first = ask().await.json();
    let second = ask().await.json();
    assert_eq!(w.local.count("/api/chat"), 1);
    let call = |v: &Value| v["choices"][0]["message"]["tool_calls"][0].clone();
    assert_eq!(call(&second)["function"], call(&first)["function"]);
    assert_ne!(call(&second)["id"], call(&first)["id"]);
}

#[tokio::test]
async fn broken_and_empty_answers_are_not_cached() {
    let w = world(CACHE).await;
    w.local.set(|b| {
        b.raw = Some(
            "{\"message\":{\"role\":\"assistant\",\"content\":\"half\"},\"done\":false}\nnot json\n"
                .into(),
        )
    });
    w.h.chat(&format!("local/{QWEN}"), user("hi"), true).await;
    w.h.chat(&format!("local/{QWEN}"), user("hi"), true).await;
    assert_eq!(w.local.count("/api/chat"), 2);

    w.local.set(|b| {
        b.raw = None;
        b.reply = Reply::Text(String::new());
    });
    w.h.chat(&format!("local/{QWEN}"), user("hello"), true)
        .await;
    w.h.chat(&format!("local/{QWEN}"), user("hello"), true)
        .await;
    assert_eq!(w.local.count("/api/chat"), 4);
}

#[tokio::test]
async fn chat_stream_stores_are_joined_and_survive_restart() {
    use ai_router::config::{CacheConfig, Config};
    use ai_router::ir::{Conversation, Message, Role};
    use ai_router::router::{App, CallOpts};
    use futures_util::StreamExt;

    let dir = tokio::task::spawn_blocking(tempfile::tempdir)
        .await
        .expect("cache directory creation should join")
        .expect("the cache directory should be created");
    let local = spawn_ollama(&[QWEN], &[]).await;
    let text = config(&local.url, &local.url, &local.url, &local.url, "");
    let mut cfg = Config::from_toml_str(&text).expect("the router config should parse");
    cfg.router.ollama_catalog_path = dir.path().join("catalog.json").display().to_string();
    cfg.cache = Some(CacheConfig {
        path: dir.path().join("cache").display().to_string(),
        ..CacheConfig::default()
    });
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, "persist this answer")],
        ..Conversation::default()
    };
    let opts = CallOpts::default();
    for cached in [false, true] {
        let router_cfg = cfg.clone();
        let app = tokio::task::spawn_blocking(move || App::new(router_cfg))
            .await
            .expect("router initialization should join")
            .expect("the router should open its cache");
        let decision = app
            .chain_for(
                &format!("local/{QWEN}"),
                &conversation,
                EffortLevel::Standard,
            )
            .expect("the explicit local route should resolve");
        let mut started = app
            .walk(decision.steps, &conversation, &opts)
            .await
            .expect("the backend or cache should answer");
        assert_eq!(
            started.cached, cached,
            "the second router should replay from disk"
        );
        while let Some(event) = started.rest.next().await {
            event.expect("the response stream should finish normally");
        }
        assert_eq!(
            app.cache.as_ref().expect("cache configured").stats()["stores"],
            u64::from(!cached),
            "the store should finish before the stream ends, not run detached"
        );
        tokio::task::spawn_blocking(move || drop((started, app)))
            .await
            .expect("router shutdown should join before reopening");
    }
    assert_eq!(
        local.count("/api/chat"),
        1,
        "reopening should not call the model again"
    );
    tokio::task::spawn_blocking(move || dir.close())
        .await
        .expect("cache directory cleanup should join")
        .expect("the cache directory should be removed");
}

struct CacheTripwire(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

impl std::io::Write for CacheTripwire {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let line = String::from_utf8_lossy(bytes).into_owned();
        let failed_write = line.contains("cache: disk write failed:");
        self.0
            .lock()
            .expect("the captured log should be accessible")
            .push(line);
        assert!(!failed_write, "the cache worker's logging sink failed");
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

enum CacheFailure {
    Lookup,
    Store,
}

async fn assert_cache_chat(app: &ai_router::router::App, cached: bool) {
    use ai_router::ir::{Conversation, Message, Role};
    use ai_router::openai::Event;
    use ai_router::router::CallOpts;
    use futures_util::StreamExt;

    let conversation = Conversation {
        messages: vec![Message::text(
            Role::User,
            "answer despite the cache worker failure",
        )],
        ..Conversation::default()
    };
    let decision = app
        .chain_for(
            &format!("local/{QWEN}"),
            &conversation,
            EffortLevel::Standard,
        )
        .expect("the explicit local route should resolve");
    let mut started = app
        .walk(decision.steps, &conversation, &CallOpts::default())
        .await
        .expect("a cache worker panic must not prevent the backend from answering");
    assert_eq!(started.cached, cached);
    let mut events = vec![started.first];
    while let Some(event) = started.rest.next().await {
        events.push(event.expect("a cache worker panic must not interrupt the response"));
    }
    let text: String = events
        .iter()
        .filter_map(|event| match event {
            Event::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        text,
        format!("reply from {QWEN}"),
        "the entire answer should arrive"
    );
    assert!(
        events.iter().any(|event| matches!(event, Event::Done(_))),
        "the response should finish normally"
    );
}

fn cache_worker_panic(failure: &CacheFailure) {
    use ai_router::cache::Key;
    use ai_router::config::{CacheConfig, Config};
    use ai_router::router::App;
    use std::sync::{Arc, Mutex};

    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured = Arc::clone(&lines);
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || CacheTripwire(Arc::clone(&captured)))
            .finish(),
    )
    .expect("the isolated process should have only one subscriber");
    let dir = tempfile::tempdir().expect("the cache fixture directory should be created");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("the router runtime should start");
    runtime.block_on(async {
        let local = spawn_ollama(&[QWEN], &[]).await;
        let text = config(&local.url, &local.url, &local.url, &local.url, "");
        let mut cfg = Config::from_toml_str(&text).expect("the cache router config should parse");
        cfg.router.ollama_catalog_path = dir.path().join("catalog.json").display().to_string();
        let cache_path = dir.path().join("cache");
        let displaced = dir.path().join("displaced-cache");
        cfg.cache = Some(CacheConfig {
            path: cache_path.display().to_string(),
            ttl_seconds: match failure {
                CacheFailure::Lookup => 0,
                CacheFailure::Store => 3600,
            },
            max_value_bytes: 8 << 20,
            ..CacheConfig::default()
        });
        let app = tokio::task::spawn_blocking(move || App::new(cfg))
            .await
            .expect("cache router startup should join")
            .expect("the cache router should start");
        if matches!(failure, CacheFailure::Lookup) {
            assert_cache_chat(&app, false).await;
        }
        let cache = Arc::clone(
            app.cache
                .as_ref()
                .expect("the disk cache should be configured"),
        );
        tokio::task::spawn_blocking(move || {
            // The open WAL remains writable, but its next rotation must fail even as root.
            std::fs::rename(&cache_path, displaced)
                .expect("the active cache directory should move");
            std::fs::write(cache_path, "not a directory")
                .expect("the rotation path should be blocked");
            cache.put(Key(1), &"x".repeat(5 << 20));
            assert_eq!(
                cache.stats()["on_disk"],
                true,
                "the existing WAL should accept the fill"
            );
        })
        .await
        .expect("the disk failure setup should join");
        assert_cache_chat(&app, false).await;
        assert_eq!(
            app.cache
                .as_ref()
                .expect("the cache should remain configured")
                .stats()["on_disk"],
            false,
            "the failed disk must be disabled before the worker panics"
        );
        match failure {
            CacheFailure::Lookup => {
                assert_eq!(
                    local.count("/api/chat"),
                    2,
                    "a failed lookup should retry the backend"
                );
            }
            CacheFailure::Store => {
                assert_cache_chat(&app, true).await;
                assert_eq!(
                    local.count("/api/chat"),
                    1,
                    "the in-memory answer should survive a failed store"
                );
            }
        }
        tokio::task::spawn_blocking(move || drop(app))
            .await
            .expect("router shutdown should join");
    });
    let logged = lines
        .lock()
        .expect("captured cache warnings should remain readable");
    assert_eq!(
        logged
            .iter()
            .filter(|line| line.contains("cache: disk write failed:"))
            .count(),
        1,
        "only the first failed disk write should reach the logging tripwire"
    );
    let (expected, unexpected) = match failure {
        CacheFailure::Lookup => ("cache: lookup task failed:", "cache: store task failed:"),
        CacheFailure::Store => ("cache: store task failed:", "cache: lookup task failed:"),
    };
    assert!(
        logged
            .iter()
            .any(|line| line.contains(expected) && line.contains("panicked")),
        "the worker JoinError should be reported: {logged:?}"
    );
    assert!(
        !logged.iter().any(|line| line.contains(unexpected)),
        "{logged:?}"
    );
}

#[test]
fn cache_lookup_worker_panic_falls_back_to_the_backend() {
    if common::process::run_isolated(concat!(
        module_path!(),
        "::cache_lookup_worker_panic_falls_back_to_the_backend"
    )) {
        return;
    }
    cache_worker_panic(&CacheFailure::Lookup);
}

#[test]
fn cache_store_worker_panic_preserves_the_answer() {
    if common::process::run_isolated(concat!(
        module_path!(),
        "::cache_store_worker_panic_preserves_the_answer"
    )) {
        return;
    }
    cache_worker_panic(&CacheFailure::Store);
}

#[test]
fn encrypted_cache_open_failures_are_logged_and_purged() {
    use super::unit_cache::store;
    use common::process::{Scratch, Server, ai_router, free_port, wait_healthy};

    let scratch = Scratch::new("cache-decryption-warning");
    let cache_path = scratch.path("cache");
    let db = store(&cache_path);
    db.put(&1_u128.to_be_bytes(), b"unsupported-envelope-sentinel")
        .expect("the unsupported envelope should be written");
    let mut forged = vec![0; 29];
    forged[0] = 1;
    db.put(&2_u128.to_be_bytes(), &forged)
        .expect("the forged authentication tag should be written");
    drop(db);

    let port = free_port();
    let config_path = scratch.write("router.toml", &format!(
        "[server]\nlisten = \"127.0.0.1:{port}\"\nauth_secret_env = \"CACHE_TEST_SECRET\"\nencrypt_storage = true\n\
         [router]\nlog_decisions = \"\"\n\
         [[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:1\"]\nmodels = [\"{QWEN}\"]\n\
         {}\n[cache]\npath = \"{}\"\n",
        DISABLED_LEVEL_PROFILES, cache_path.display()
    ));
    let mut command = ai_router(&scratch);
    command
        .arg("--config")
        .arg(config_path)
        .env("CACHE_TEST_SECRET", "cache-test-secret-not-for-logs");
    let server = Server::start(&mut command, &scratch);
    wait_healthy(port);
    let (exit, stderr) = server.stop();
    assert!(
        exit.success(),
        "bad cache rows must not fail startup: {stderr}"
    );
    assert!(
        stderr.contains("cache: cannot decrypt row"),
        "the purge should be observable: {stderr}"
    );
    assert!(
        stderr.contains("unsupported format"),
        "the format failure should be logged: {stderr}"
    );
    assert!(
        stderr.contains("record is invalid"),
        "the authentication failure should be logged: {stderr}"
    );
    assert!(
        !stderr.contains("unsupported-envelope-sentinel"),
        "row contents must not be logged"
    );
    assert!(
        !stderr.contains("cache-test-secret-not-for-logs"),
        "secrets must not be logged"
    );
    let reopened = store(&cache_path);
    assert!(
        reopened
            .scan(&[], None)
            .expect("the rows should be readable")
            .is_empty(),
        "both unusable encrypted rows should still be purged"
    );
}

#[tokio::test]
async fn without_a_cache_section_nothing_is_cached() {
    let w = world("").await;
    w.h.post("/v1/completions", fim("}")).await;
    w.h.post("/v1/completions", fim("}")).await;
    w.h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    w.h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    assert_eq!(generated(&w.local), 2);
    assert_eq!(w.local.count("/api/chat"), 2);
    assert_eq!(
        w.h.get("/v1/router/status").await.json()["cache"],
        Value::Null
    );
}
