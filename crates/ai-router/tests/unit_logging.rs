#![allow(clippy::expect_used)]
//! Debug log lines with a subscriber isolated from the tests that run without one.

use crate::support as common;

use common::*;
use serde_json::json;
use std::io::Write;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Captured {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().expect("test setup failed")).into_owned()
    }
}

impl Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .expect("test setup failed")
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn user(text: &str) -> serde_json::Value {
    json!([{"role": "user", "content": text}])
}

fn install() -> Captured {
    static LOG: OnceLock<Captured> = OnceLock::new();
    LOG.get_or_init(|| {
        let log = Captured::default();
        let writer = log.clone();
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .init();
        log
    })
    .clone()
}

/// The background re-warm runs after the response, so its line can arrive late.
async fn wait_for(log: &Captured, needle: &str) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !log.text().contains(needle) {
        assert!(
            Instant::now() < deadline,
            "no `{needle}` in the log:\n{}",
            log.text()
        );
        // Async, so that spawned tasks (the re-warm) get to run on this runtime.
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

const COMPLETION: &str =
    "\n[completion]\ntier = \"local\"\nmodel = \"mellum\"\nfallback_tiers = [\"remote\"]\n";

/// Auto effort draws from the level profiles. The `standard` pool holds the local Ollama,
/// whose capability probe fails, and then the remote one, so a request has to get past the
/// failed probe. `extra` and `max` reuse the same two providers.
fn probe_levels(local: &str, remote: &str) -> String {
    let providers = format!(
        "[[provider.definition]]\nname = \"local-ollama\"\nbackend = \"ollama\"\nhosts = [\"{local}\"]\nmodels = [{{ id = \"{QWEN}\" }}]\n\n[[provider.definition]]\nname = \"remote-ollama\"\nbackend = \"ollama\"\nhosts = [\"{remote}\"]\nmodels = [{{ id = \"{QWEN}\" }}]\n"
    );
    let stage = |level: &str| {
        format!(
            "[[profiles]]\nname = \"{level}\"\n\n[[profiles.stages]]\nname = \"{level}-local\"\nprovider = \"local-ollama\"\nmodel = \"{QWEN}\"\nprompt = \"draft\"\n\n[[profiles.stages]]\nname = \"{level}-remote\"\nprovider = \"remote-ollama\"\nmodel = \"{QWEN}\"\nprompt = \"draft\"\n"
        )
    };
    format!(
        "{providers}{}{}{}{}",
        stage("standard"),
        stage("medium"),
        stage("extra"),
        stage("max")
    )
}

const RUST_PROFILE: &str = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "draft"
  tier = "local"
  model = "draft-m"
  prompt = "draft"
"#;

#[tokio::test]
async fn completions_are_logged_with_their_backend_and_sizes() {
    if process::run_isolated(concat!(
        module_path!(),
        "::completions_are_logged_with_their_backend_and_sizes"
    )) {
        return;
    }
    let log = install();
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        COMPLETION,
    ))
    .await;
    let r = h
        .post(
            "/v1/completions",
            json!({"model": "autocomplete", "prompt": "<fim_prefix>fn a() {<fim_suffix>}<fim_middle>"}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    wait_for(&log, "completion: backend=").await;
    assert!(log.text().contains("prefix=8 suffix=1"), "{}", log.text());
}

#[tokio::test]
async fn dropped_history_is_logged() {
    if process::run_isolated(concat!(module_path!(), "::dropped_history_is_logged")) {
        return;
    }
    let log = install();
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(&local.url, &remote.url, &cloud.url, &gem.url, "")).await;
    let r = h
        .chat(&format!("local/{QWEN}"), messy_history(), false)
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    wait_for(&log, "sanitized the history: dropped").await;
}

#[tokio::test]
async fn re_warming_the_autocomplete_model_is_logged() {
    if process::run_isolated(concat!(
        module_path!(),
        "::re_warming_the_autocomplete_model_is_logged"
    )) {
        return;
    }
    let log = install();
    let local = spawn_ollama(&[QWEN, "draft-m:latest", "mellum:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let extra = format!("{RUST_PROFILE}{COMPLETION}");
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &extra,
    ))
    .await;
    let r = h
        .chat(
            "auto",
            user("Write a function in Rust that adds two numbers"),
            false,
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-profile"), "rust", "{}", r.body);
    wait_for(&log, "re-warmed mellum:latest").await;
}

#[tokio::test]
async fn a_failed_capability_probe_does_not_block_auto_routing() {
    if process::run_isolated(concat!(
        module_path!(),
        "::a_failed_capability_probe_does_not_block_auto_routing"
    )) {
        return;
    }
    let log = install();
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    local.set(|b| b.show_status = Some(500));
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let levels = probe_levels(&local.url, &remote.url);
    let h = start(&config_with_levels(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &levels,
        "",
    ))
    .await;
    let r = h
        .post(
            "/v1/chat/completions",
            json!({"model": "auto", "stream": false, "tools": tools(), "messages": [{"role": "user", "content": "list the files"}]}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(!r.header("x-ai-router-tier").is_empty());
    if !local.seen("/api/show").is_empty() {
        wait_for(&log, "capability probe of").await;
    }
}
