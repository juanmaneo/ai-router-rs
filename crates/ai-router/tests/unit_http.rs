//! HTTP details that the chat flows do not reach: the model list, the status page, and the
//! error answers a client sees when nothing can serve a request.

#[path = "unit_support.rs"]
mod common;

use common::*;
use serde_json::json;
use std::time::Duration;

fn router_section() -> &'static str {
    "[router]\nlog_decisions = \"\"\nbreaker_failures = 1\nfirst_event_timeout_seconds = 1\n"
}

fn cloud_tier(base_url: &str) -> String {
    format!(
        "\n[[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\ndialect = \"anthropic\"\n\
         base_url = \"{base_url}\"\napi_key = \"anthropic-key\"\nmodels = [\"claude-haiku-5-5\"]\n"
    )
}

#[tokio::test]
async fn the_model_list_offers_gemini_only_when_it_is_configured() {
    let cloud = spawn_compat().await;
    let without = format!("{}{}", router_section(), cloud_tier(&cloud.url));
    let h = start(&without).await;
    let ids: Vec<String> = h.get("/v1/models").await.json()["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_owned())
        .collect();
    assert!(ids.contains(&"auto".to_owned()));
    assert!(ids.iter().all(|id| !id.starts_with("gemini/")), "{ids:?}");

    let gem = spawn_compat().await;
    let with = format!(
        "{}{}\n[cloud.quota_fallback]\nbackend = \"openai_compat\"\ndialect = \"gemini\"\n\
         base_url = \"{}\"\napi_key = \"g\"\nmodels = [\"gemini-flash-latest\"]\n",
        router_section(),
        cloud_tier(&cloud.url),
        gem.url
    );
    let h = start(&with).await;
    let body = h.get("/v1/models").await.body;
    assert!(body.contains("gemini/gemini-flash-latest"), "{body}");
}

#[tokio::test]
async fn the_status_page_names_the_decision_log_when_there_is_one() {
    let scratch = std::env::temp_dir().join(format!("ai-router-http-{}", std::process::id()));
    let log = scratch.join("decisions.jsonl");
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "[router]\nlog_decisions = \"{}\"\n\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\n\
         hosts = [\"{}\"]\nmodels = [\"{QWEN}\"]\n",
        log.display(),
        local.url
    );
    let h = start(&toml).await;
    let status = h.get("/v1/router/status").await.json();
    assert_eq!(status["decision_log"], log.display().to_string());
    std::fs::remove_dir_all(&scratch).ok();
}

#[tokio::test]
async fn a_request_whose_messages_all_drop_out_is_rejected() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{}\"]\nmodels = [\"{QWEN}\"]\n",
        router_section(),
        local.url
    );
    let h = start(&toml).await;
    let r = h
        .post(
            "/v1/chat/completions",
            json!({"model": "auto", "messages": [{"role": "function", "content": "x"}]}),
        )
        .await;
    assert_eq!(r.status, 400, "{}", r.body);
    assert!(
        r.body.contains("no usable messages after sanitizing"),
        "{}",
        r.body
    );
}

#[tokio::test]
async fn an_unreadable_completion_body_is_a_bad_request() {
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let toml = format!(
        "{}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{}\"]\nmodels = [\"{QWEN}\"]\n\n\
         [completion]\ntier = \"local\"\nmodel = \"mellum\"\n",
        router_section(),
        local.url
    );
    let h = start(&toml).await;
    let r = h
        .client
        .post(format!("{}/v1/completions", h.base))
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);
}

#[tokio::test]
async fn a_streamed_completion_is_one_event_and_done() {
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let toml = format!(
        "{}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{}\"]\nmodels = [\"{QWEN}\"]\n\n\
         [completion]\ntier = \"local\"\nmodel = \"mellum\"\n",
        router_section(),
        local.url
    );
    let h = start(&toml).await;
    let r = h
        .post(
            "/v1/completions",
            json!({"model": "autocomplete", "stream": true, "prompt": "<fim_prefix>a<fim_suffix>b<fim_middle>"}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "local");
    assert!(r.body.trim_end().ends_with("data: [DONE]"), "{}", r.body);
    let events = r.sse();
    assert_eq!(events.len(), 1, "{}", r.body);
    assert_eq!(events[0]["choices"][0]["text"], "completion!");
}

#[tokio::test]
async fn when_every_backend_is_out_of_quota_the_answer_is_429() {
    let cloud = spawn_compat().await;
    cloud.set(|b| {
        b.status = Some(429);
        b.error_body = r#"{"error":{"message":"usage limit reached"}}"#.into();
    });
    let gem = spawn_compat().await;
    gem.set(|b| {
        b.status = Some(429);
        b.error_body = r#"{"error":{"message":"RESOURCE_EXHAUSTED"}}"#.into();
    });
    let toml = format!(
        "{}{}\n[cloud.quota_fallback]\nbackend = \"openai_compat\"\ndialect = \"gemini\"\n\
         base_url = \"{}\"\napi_key = \"g\"\nmodels = [\"gemini-flash-latest\"]\n",
        router_section(),
        cloud_tier(&cloud.url),
        gem.url
    );
    let h = start(&toml).await;
    let r = h
        .chat(
            "auto:cloud",
            json!([{"role": "user", "content": "hi"}]),
            false,
        )
        .await;
    assert_eq!(r.status, 429, "{}", r.body);
    assert!(r.body.contains("rate_limit_exceeded"), "{}", r.body);
}

#[tokio::test]
async fn a_cloud_that_is_too_slow_with_nothing_else_to_try_is_a_504() {
    let cloud = spawn_compat().await;
    cloud.set(|b| b.delay = Some(Duration::from_secs(3)));
    let toml = format!("{}{}", router_section(), cloud_tier(&cloud.url));
    let h = start(&toml).await;
    let r = h
        .chat(
            "cloud/claude-haiku-5-5",
            json!([{"role": "user", "content": "hi"}]),
            false,
        )
        .await;
    assert_eq!(r.status, 504, "{}", r.body);
    assert!(r.body.contains("upstream_timeout"), "{}", r.body);
}
