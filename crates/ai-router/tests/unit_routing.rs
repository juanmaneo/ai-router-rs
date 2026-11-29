#![allow(clippy::expect_used)]
//! How a request is routed when backends fail, are missing, or are configured unusually.
//! These use the mock servers only, and never a network address that could be reached.

#[path = "unit_support.rs"]
mod common;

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

fn gemini_section(base_url: &str, extra: &str) -> String {
    format!(
        "\n[cloud.quota_fallback]\nbackend = \"openai_compat\"\ndialect = \"gemini\"\nbase_url = \"{base_url}\"\napi_key = \"gemini-key\"\nmodels = [\"gemini-flash-latest\"]\n{extra}"
    )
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
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}{}",
        router_section(20),
        ollama_tier("local", &local.url, None, "supports_tools = false\n"),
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
    assert_eq!(r.header("x-ai-router-tier"), "remote");
    assert!(
        r.header("x-ai-router-reason")
            .contains("model does not support tools"),
        "{}",
        r.header("x-ai-router-reason")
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
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}{}{}",
        router_section(20),
        ollama_tier("local", &local.url, None, ""),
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
    let gem = spawn_compat().await;
    let openai = spawn_compat().await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}{}{}\n[cloud.openai_fallback]\nbase_url = \"{}\"\napi_key = \"openai-key\"\nmodels = [\"gpt-6-luna\"]\n",
        router_section(20),
        ollama_tier("remote", &remote.url, None, ""),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", None),
        gemini_section(&gem.url, ""),
        openai.url
    );
    let h = start(&toml).await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "cloud-fallback");
    assert_eq!(openai.count("/v1/chat/completions"), 1);
    assert_eq!(gem.count("/v1/chat/completions"), 0);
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
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}\n[[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\ndialect = \"openai\"\nbase_url = \"{}\"\napi_key = \"cloud-key\"\nmodels = [\"gpt-6-luna\", \"gpt-6-sol\"]\n",
        router_section(20),
        ollama_tier("remote", &remote.url, None, ""),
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
    assert_eq!(asked, ["gpt-6-luna", "gpt-6-sol"]);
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
    assert_eq!(asked, ["gpt-6-luna", "gpt-6-sol"]);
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
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let keys = [
        (
            "api_key_env = \"AI_ROUTER_TEST_UNSET_KEY\"",
            "no API key (set AI_ROUTER_TEST_UNSET_KEY)",
        ),
        ("", "no API key (set api_key)"),
    ];
    for (key, message) in keys {
        let toml = format!(
            "{}{}{}{}",
            router_section(20),
            ollama_tier("remote", &remote.url, None, ""),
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
    assert_eq!(remote.count("/api/chat"), 0, "gemini answered");
}

#[tokio::test]
async fn a_request_too_big_for_the_cloud_context_skips_it_without_fallback() {
    let cloud = spawn_compat().await;
    let gem = spawn_compat().await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}{}{}",
        router_section(20),
        ollama_tier("remote", &remote.url, None, ""),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", Some(1)),
        gemini_section(&gem.url, "")
    );
    let h = start(&toml).await;
    let r = h.chat("auto:cloud", user("hi there"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
    assert!(
        r.header("x-ai-router-reason")
            .contains("tokens exceed num_ctx 1"),
        "{}",
        r.header("x-ai-router-reason")
    );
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
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}{}{}",
        router_section(20),
        ollama_tier("remote", &remote.url, None, ""),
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
async fn an_empty_answer_from_a_backend_moves_on() {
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
    let r = h.chat("auto", user("rename x"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
    assert!(
        r.header("x-ai-router-reason").contains("empty response"),
        "{}",
        r.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn an_empty_answer_from_the_cloud_is_a_failure_not_a_reply() {
    let cloud = spawn_compat().await;
    cloud.set(|b| b.raw = Some(String::new()));
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}{}{}",
        router_section(20),
        ollama_tier("remote", &remote.url, None, ""),
        cloud_tier(&cloud.url, "api_key = \"anthropic-key\"", None)
    );
    let h = start(&toml).await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
    assert!(
        r.header("x-ai-router-reason").contains("empty response"),
        "{}",
        r.header("x-ai-router-reason")
    );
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
async fn a_backend_slower_than_the_first_event_timeout_is_skipped() {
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
    assert!(
        r.header("x-ai-router-reason")
            .contains("no answer within 1s"),
        "{}",
        r.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn a_provider_first_event_timeout_skips_a_slow_ollama_host() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    local.set(|b| b.delay = Some(Duration::from_secs(3)));
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}\n[[provider.definition]]\nname = \"ollama\"\nenabled = true\npriority = 10\nbackend = \"ollama\"\nhosts = [\"{}\", \"{}\"]\nmodels = [\"{QWEN}\"]\nfirst_event_timeout_seconds = 1\n",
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
async fn a_dead_ollama_host_opens_its_circuit_for_the_next_request() {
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
    assert!(
        first.header("x-ai-router-reason").contains("unreachable"),
        "{}",
        first.header("x-ai-router-reason")
    );

    let second = h.chat("auto", user("rename y"), false).await;
    assert_eq!(second.header("x-ai-router-tier"), "remote");
    assert!(
        second.header("x-ai-router-reason").contains("circuit open"),
        "{}",
        second.header("x-ai-router-reason")
    );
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
    assert_eq!(hard.header("x-ai-router-tier"), "cloud-fallback");
}
