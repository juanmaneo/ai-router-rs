#![allow(clippy::expect_used)]
//! Auto effort failing over to the coverage ladder, and quota skips on the primary cloud
//! tier: the cooldown a 429 starts with and without a configured quota fallback.

#[path = "unit_support.rs"]
mod support;

use serde_json::{Value, json};
use support::*;

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

fn quoted(items: &[&str]) -> String {
    let inner: Vec<String> = items.iter().map(|item| format!("\"{item}\"")).collect();
    format!("[{}]", inner.join(", "))
}

/// Router settings, then the given `[[tiers]]` and extra tables.
fn base(tiers: &str, extra: &str) -> String {
    format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 1
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false
{tiers}
{extra}
"#
    )
}

fn ollama_tier(name: &str, url: &str, models: &[&str]) -> String {
    format!(
        "[[tiers]]\nname = \"{name}\"\nbackend = \"ollama\"\nhosts = [\"{url}\"]\nmodels = {}\nnum_ctx = 32768\n",
        quoted(models)
    )
}

/// An anthropic-dialect cloud tier, which the router treats as the primary cloud.
fn anthropic_tier(name: &str, url: &str, models: &[&str]) -> String {
    format!(
        "[[tiers]]\nname = \"{name}\"\nbackend = \"openai_compat\"\ndialect = \"anthropic\"\nbase_url = \"{url}\"\napi_key = \"anthropic-key\"\nmodels = {}\n",
        quoted(models)
    )
}

/// The seconds in a `retry in Ns` quota message.
fn retry_seconds(body: &str) -> u64 {
    let after = body
        .split("retry in ")
        .nth(1)
        .expect("the quota skip should name a retry time");
    let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
    digits
        .parse()
        .expect("the retry time should be a number of seconds")
}

#[tokio::test]
async fn auto_with_coverage_goal_reports_both_failures_when_no_level_is_enabled() {
    let openai = spawn_compat().await;
    openai.set(|b| b.status = Some(500));
    let cloud = spawn_compat().await;
    cloud.set(|b| b.status = Some(500));
    let dead = dead_url().await;
    let tiers = format!(
        "{}{}{}",
        ollama_tier("local", &dead, &[QWEN]),
        ollama_tier("remote", &dead, &[QWEN]),
        anthropic_tier("cloud", &cloud.url, &["claude-haiku-5-5"]),
    );
    let extra = format!(
        "[cloud.openai_fallback]\nbase_url = \"{}\"\napi_key = \"test-key\"\nmodels = [\"gpt-6-luna\"]\n\n{DISABLED_LEVEL_PROFILES}",
        openai.url
    );
    let h = start(&base(&tiers, &extra)).await;

    let response = h
        .chat("auto", user("Get this crate to 100% test coverage"), false)
        .await;
    assert_eq!(
        response.status, 502,
        "every coverage step and the cycle fallback should fail: {}",
        response.body
    );
    assert!(
        response.body.contains("auto failed ("),
        "the failed coverage walk should be reported as an auto failure: {}",
        response.body
    );
    assert!(
        response
            .body
            .contains("auto effort level `standard` has no enabled model"),
        "with no enabled level, the cycle fallback should explain why it cannot run: {}",
        response.body
    );
}

#[tokio::test]
async fn quota_skip_on_the_primary_cloud_uses_the_default_cooldown() {
    let cloud = spawn_compat().await;
    cloud.set(|b| b.status = Some(429));
    let h = start(&base(
        &anthropic_tier("cloud", &cloud.url, &["claude-haiku-5-5"]),
        DISABLED_LEVEL_PROFILES,
    ))
    .await;

    let first = h.chat("cloud/claude-haiku-5-5", user("hello"), false).await;
    assert_eq!(first.status, 429, "{}", first.body);
    assert_eq!(cloud.count("/v1/chat/completions"), 1);

    let second = h.chat("cloud/claude-haiku-5-5", user("hello"), false).await;
    assert!(
        second.body.contains("quota exhausted ("),
        "after a 429 the primary cloud should be skipped as quota exhausted: {}",
        second.body
    );
    let seconds = retry_seconds(&second.body);
    assert!(
        (295..=300).contains(&seconds),
        "without a quota fallback the cooldown should default to 300 seconds, got {seconds}: {}",
        second.body
    );
    assert_eq!(
        cloud.count("/v1/chat/completions"),
        1,
        "the exhausted cloud should not be called again during its cooldown"
    );
}

#[tokio::test]
async fn quota_skip_uses_the_configured_cooldown() {
    let cloud = spawn_compat().await;
    cloud.set(|b| b.status = Some(429));
    let gemini = spawn_compat().await;
    let extra = format!(
        "[cloud.quota_fallback]\nbackend = \"openai_compat\"\ndialect = \"gemini\"\nbase_url = \"{}\"\napi_key = \"gemini-key\"\nmodels = [\"gemini-flash-latest\"]\nquota_cooldown_seconds = 42\n\n{DISABLED_LEVEL_PROFILES}",
        gemini.url
    );
    let h = start(&base(
        &anthropic_tier("cloud", &cloud.url, &["claude-haiku-5-5"]),
        &extra,
    ))
    .await;

    let first = h.chat("cloud/claude-haiku-5-5", user("hello"), false).await;
    assert_eq!(first.status, 429, "{}", first.body);
    assert_eq!(cloud.count("/v1/chat/completions"), 1);

    let second = h.chat("cloud/claude-haiku-5-5", user("hello"), false).await;
    assert!(
        second.body.contains("quota exhausted ("),
        "after a 429 the primary cloud should be skipped as quota exhausted: {}",
        second.body
    );
    let seconds = retry_seconds(&second.body);
    assert!(
        (41..=42).contains(&seconds),
        "the quota fallback's 42 second cooldown should apply, got {seconds}: {}",
        second.body
    );
}
