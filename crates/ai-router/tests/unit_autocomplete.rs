#![allow(clippy::expect_used)]
//! `POST /v1/completions`: the fill-in-the-middle endpoint, and how it moves between hosts.

#[path = "unit_support.rs"]
mod common;

use common::*;
use serde_json::{Value, json};

const COMPLETION: &str =
    "\n[completion]\ntier = \"local\"\nmodel = \"mellum\"\nfallback_tiers = [\"remote\"]\n";

const FIM: &str = "<fim_prefix>fn a() {<fim_suffix>}<fim_middle>";

fn request(prompt: &Value) -> Value {
    json!({"model": "autocomplete", "prompt": prompt})
}

#[tokio::test]
async fn a_host_without_the_model_is_passed_over() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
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
    let r = h.post("/v1/completions", request(&json!(FIM))).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
    assert_eq!(local.count("/api/generate"), 0);
}

#[tokio::test]
async fn a_dead_host_is_skipped_and_its_circuit_stays_open_for_the_next_request() {
    let dead = dead_url().await;
    let remote = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &dead,
        &remote.url,
        &cloud.url,
        &gem.url,
        COMPLETION,
    ))
    .await;

    let first = h.post("/v1/completions", request(&json!(FIM))).await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert_eq!(first.header("x-ai-router-tier"), "remote");

    let second = h.post("/v1/completions", request(&json!(FIM))).await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert_eq!(second.header("x-ai-router-tier"), "remote");
}

#[tokio::test]
async fn a_failing_generate_call_moves_on_to_the_next_host() {
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    local.set(|b| b.status = Some(500));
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
    let r = h.post("/v1/completions", request(&json!(FIM))).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
    assert_eq!(local.count("/api/generate"), 1, "the failure was real");
}

#[tokio::test]
async fn when_no_host_answers_the_reasons_are_listed() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        COMPLETION,
    ))
    .await;
    let r = h.post("/v1/completions", request(&json!(FIM))).await;
    assert_eq!(r.status, 503, "{}", r.body);
    assert!(
        r.body.contains("no autocomplete backend answered: ollama@")
            && r.body.contains("mellum:latest is not pulled"),
        "{}",
        r.body
    );
    assert_eq!(gem.count("/v1/chat/completions"), 0, "never the cloud");
}

#[tokio::test]
async fn prompts_as_lists_and_stops_as_one_string_are_understood() {
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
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
            json!({
                "model": "autocomplete",
                "prompt": ["<fim_prefix>fn a() {", "<fim_suffix>}<fim_middle>"],
                "stop": "END",
                "top_p": 0.9
            }),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let g = &local.seen("/api/generate")[0];
    assert_eq!(g["prompt"], "fn a() {");
    assert_eq!(g["suffix"], "}");
    assert_eq!(g["options"]["stop"], json!(["END"]));
    let top_p = g["options"]["top_p"].as_f64().expect("test setup failed");
    assert!((top_p - 0.9).abs() < 1e-6, "{top_p}");

    // a prompt that is neither text nor a list is an empty prompt
    let non_text = h.post("/v1/completions", request(&json!(42))).await;
    assert_eq!(non_text.status, 200, "{}", non_text.body);
    assert_eq!(local.seen("/api/generate")[1]["prompt"], "");
}
