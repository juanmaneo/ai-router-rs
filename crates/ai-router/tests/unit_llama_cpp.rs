#![allow(clippy::expect_used)]
//! Autocomplete through llama.cpp's `llama-server` (`[completion] llama_cpp_url`), and how it
//! hands over to the Ollama tiers when it cannot answer.

#[path = "unit_support.rs"]
mod common;

use common::*;
use serde_json::json;

const FIM: &str = "<fim_prefix>def add(a, b):\n    return <fim_suffix>\n<fim_middle>";

/// `[completion]` with llama-server first, then Ollama's local tier and then remote.
fn completion(llama_url: &str) -> String {
    format!(
        "\n[completion]\ntier = \"local\"\nmodel = \"mellum\"\nfallback_tiers = [\"remote\"]\nllama_cpp_url = \"{llama_url}\"\n"
    )
}

/// The backend label the router prints for a llama-server URL.
fn label(url: &str) -> String {
    format!("llama_cpp@{}", url.trim_start_matches("http://"))
}

#[tokio::test]
async fn llama_cpp_answers_and_ollama_is_not_asked() {
    let llama = spawn_llama_cpp().await;
    llama.set(|b| b.generate = "a + b".into());
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &completion(&llama.url),
    ))
    .await;
    let r = h
        .post(
            "/v1/completions",
            json!({"model": "autocomplete", "prompt": FIM, "max_tokens": 32, "top_p": 0.9, "stop": ["\n"]}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["choices"][0]["text"], "a + b");
    assert_eq!(r.json()["choices"][0]["finish_reason"], "stop");
    assert_eq!(r.header("x-ai-router-backend"), label(&llama.url));
    assert_eq!(r.header("x-ai-router-tier"), "local");

    let sent = &llama.seen("/completion")[0];
    assert_eq!(
        sent["prompt"],
        "<fim_suffix>\n<fim_prefix>def add(a, b):\n    return <fim_middle>"
    );
    assert_eq!(sent["n_predict"], 32);
    let top_p = sent["top_p"].as_f64().expect("test setup failed");
    assert!((top_p - 0.9).abs() < 1e-6, "{top_p}");
    assert_eq!(sent["stop"][0], "\n");
    assert_eq!(sent["stream"], false);
    assert_eq!(local.count("/api/generate"), 0, "Ollama was not needed");
}

#[tokio::test]
async fn an_answer_cut_by_the_limit_says_so() {
    let llama = spawn_llama_cpp().await;
    llama.set(|b| b.llama_stop = "limit".into());
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &completion(&llama.url),
    ))
    .await;
    let r = h
        .post(
            "/v1/completions",
            json!({"model": "autocomplete", "prompt": FIM}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn a_failing_llama_cpp_hands_over_to_ollama() {
    let llama = spawn_llama_cpp().await;
    llama.set(|b| b.status = Some(500));
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &completion(&llama.url),
    ))
    .await;
    let r = h
        .post(
            "/v1/completions",
            json!({"model": "autocomplete", "prompt": FIM}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "local");
    assert!(r.header("x-ai-router-backend").starts_with("ollama@"));
    assert_eq!(llama.count("/completion"), 1);
    assert_eq!(local.count("/api/generate"), 1);
}

#[tokio::test]
async fn a_failed_llama_cpp_is_skipped_while_its_circuit_is_open() {
    let llama = spawn_llama_cpp().await;
    llama.set(|b| b.status = Some(500));
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &completion(&llama.url),
    ))
    .await;
    for _ in 0..2 {
        let r = h
            .post(
                "/v1/completions",
                json!({"model": "autocomplete", "prompt": FIM}),
            )
            .await;
        assert_eq!(r.status, 200, "{}", r.body);
    }
    assert_eq!(
        llama.count("/completion"),
        1,
        "the second request never reached llama-server"
    );
    assert_eq!(local.count("/api/generate"), 2);
}

#[tokio::test]
async fn when_llama_cpp_and_ollama_both_fail_the_error_names_both() {
    let down = dead_url().await;
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &completion(&down),
    ))
    .await;
    let r = h
        .post(
            "/v1/completions",
            json!({"model": "autocomplete", "prompt": FIM}),
        )
        .await;
    assert_eq!(r.status, 503, "{}", r.body);
    assert!(r.body.contains("llama_cpp@"), "{}", r.body);
    assert!(r.body.contains("is not pulled"), "{}", r.body);
}
