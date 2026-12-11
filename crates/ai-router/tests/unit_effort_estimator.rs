//! Tests for the auto-effort estimator through the HTTP surface: the estimator's answer
//! picks the starting level, its alternate model covers a failed or disabled primary,
//! and auto falls back to the local scorer when estimation fails.

use crate::support;

use serde_json::{Value, json};
use std::time::Duration;
use support::*;

const DISABLED_ESTIMATOR: &str = "[router.timeout_estimator]\nenabled = false";

/// Mock backends: `gateway` serves the level models, `cloud` the legacy Anthropic tier
/// (the Haiku alternate) and `openai` the GPT-6 Luna estimator.
struct World {
    cloud: Mock,
    gateway: Mock,
    openai: Mock,
    h: Harness,
}

/// One stage per auto effort level on the `gateway` provider, each model named after
/// its level so the answer shows which level served it.
fn effort_levels(gateway: &str) -> String {
    let stage = |level: &str| {
        format!(
            "[[profiles]]\nname = \"{level}\"\n[[profiles.stages]]\nname = \"{level}-stage\"\nprovider = \"gateway\"\nmodel = \"{level}-model\"\n"
        )
    };
    format!(
        "[[provider.definition]]\nname = \"gateway\"\nbackend = \"openai_compat\"\nbase_url = \"{gateway}\"\napi_key = \"gateway-key\"\nmodels = [{{ id = \"standard-model\" }}, {{ id = \"medium-model\" }}, {{ id = \"extra-model\" }}, {{ id = \"max-model\" }}]\n{}{}{}{}",
        stage("standard"),
        stage("medium"),
        stage("extra"),
        stage("max")
    )
}

/// Starts a router whose estimator settings are `estimator` and whose `openai`
/// provider (the GPT-6 Luna estimator) is `openai_enabled`.
async fn world(estimator: &str, openai_enabled: bool, extra: &str) -> World {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let gateway = spawn_compat().await;
    let cloud = spawn_compat().await;
    let gem = spawn_compat().await;
    let openai = spawn_compat().await;
    let openai_provider = format!(
        "[[provider.definition]]\nname = \"openai\"\nbackend = \"openai\"\nenabled = {openai_enabled}\nbase_url = \"{}\"\napi_key = \"openai-key\"\nmodels = [{{ id = \"gpt-6-luna\" }}]\n{extra}",
        openai.url
    );
    let toml = config_with_levels(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &effort_levels(&gateway.url),
        &openai_provider,
    );
    assert!(
        toml.contains(DISABLED_ESTIMATOR),
        "the base test config should disable the estimator"
    );
    let h = start(&toml.replace(
        DISABLED_ESTIMATOR,
        &format!("[router.auto]\nstrategy = \"estimator\"\n\n[router.timeout_estimator]\nenabled = true\n{estimator}"),
    ))
    .await;
    World {
        cloud,
        gateway,
        openai,
        h,
    }
}

const LUNA_THEN_HAIKU: &str =
    "model = \"gpt-6-luna\"\nalternate_models = [\"claude-haiku-5-5\"]\ntimeout_seconds = 5";

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

fn assert_served_by(response: &Resp, model: &str, why: &str) {
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.answer().contains(model),
        "{why}; expected {model}, got: {}",
        response.answer()
    );
}

fn haiku_answers(cloud: &Mock, level: &str) {
    let answer = level.to_owned();
    cloud.set(move |behavior| behavior.reply = Reply::Text(answer));
}

#[tokio::test]
async fn auto_starts_at_the_level_the_estimator_picks() {
    let w = world(LUNA_THEN_HAIKU, true, "").await;
    w.openai
        .set(|behavior| behavior.reply = Reply::Text("Extra.".into()));
    let response =
        w.h.chat("auto", user("redesign the storage layer"), false)
            .await;
    assert_served_by(
        &response,
        "extra-model",
        "auto should use the estimated level",
    );
    let asked = w.openai.seen("/v1/chat/completions");
    assert_eq!(asked.len(), 1, "the estimator should be asked once");
    assert_eq!(asked[0]["model"], "gpt-6-luna", "GPT-6 Luna is the primary");
    assert!(
        asked[0].to_string().contains("redesign the storage layer"),
        "the estimator should see the last user message: {}",
        asked[0]
    );
}

#[tokio::test]
async fn cycle_starts_at_the_level_the_estimator_picks() {
    let w = world(LUNA_THEN_HAIKU, true, "").await;
    w.openai
        .set(|behavior| behavior.reply = Reply::Text("max".into()));
    let response = w.h.chat("cycle", user("hello"), false).await;
    assert_served_by(
        &response,
        "max-model",
        "cycle should use the estimated level",
    );
}

#[tokio::test]
async fn the_alternate_estimator_answers_when_the_primary_fails() {
    let w = world(LUNA_THEN_HAIKU, true, "").await;
    w.openai.set(|behavior| behavior.status = Some(500));
    haiku_answers(&w.cloud, "medium");
    let response = w.h.chat("auto", user("hello"), false).await;
    assert_served_by(
        &response,
        "medium-model",
        "the Haiku alternate should pick the level after GPT-6 Luna fails",
    );
}

#[tokio::test]
async fn the_alternate_estimator_answers_when_the_primary_provider_is_disabled() {
    let w = world(LUNA_THEN_HAIKU, false, "").await;
    haiku_answers(&w.cloud, "extra");
    let response = w.h.chat("auto", user("hello"), false).await;
    assert_served_by(
        &response,
        "extra-model",
        "the Haiku alternate should pick the level when OpenAI is disabled",
    );
    assert_eq!(
        w.openai.count("/v1/chat/completions"),
        0,
        "a disabled provider must not be asked"
    );
}

#[tokio::test]
async fn an_answer_without_a_level_falls_back_to_the_local_scorer() {
    let w = world(LUNA_THEN_HAIKU, true, "").await;
    w.openai
        .set(|behavior| behavior.reply = Reply::Text("hard to say".into()));
    let response = w.h.chat("auto", user("hello"), false).await;
    assert_served_by(
        &response,
        QWEN,
        "an invalid estimate should fall back to local scoring",
    );
}

#[tokio::test]
async fn cycle_with_an_answer_without_a_level_starts_at_standard() {
    let w = world(LUNA_THEN_HAIKU, true, "").await;
    w.openai
        .set(|behavior| behavior.reply = Reply::Text("hard to say".into()));
    let response = w.h.chat("cycle", user("hello"), false).await;
    assert_served_by(
        &response,
        "standard-model",
        "an unparseable cycle estimate should use standard",
    );
}

#[tokio::test]
async fn cycle_with_a_failed_estimator_starts_at_standard() {
    let w = world(LUNA_THEN_HAIKU, true, "").await;
    w.openai.set(|behavior| behavior.status = Some(500));
    w.cloud.set(|behavior| behavior.status = Some(500));
    let response = w.h.chat("cycle", user("hello"), false).await;
    assert_served_by(
        &response,
        "standard-model",
        "a failed cycle estimator should use standard",
    );
}

#[tokio::test]
async fn estimator_failure_falls_back_to_the_local_scorer() {
    let order = "[[provider.definition]]\nname = \"inactive\"\nenabled = false\nbackend = \"openai_compat\"\nbase_url = \"https://inactive.example\"\nmodels = [{ id = \"inactive-model\" }]\n[global]\ncycling_models_order = [\"inactive.inactive-model\", \"gateway.standard-model\", \"gateway.medium-model\", \"gateway.extra-model\", \"gateway.max-model\"]";
    let w = world(LUNA_THEN_HAIKU, true, order).await;
    w.openai.set(|behavior| behavior.status = Some(429));
    w.cloud.set(|behavior| behavior.status = Some(429));
    let response = w.h.chat("auto", user("hello"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.answer().contains(QWEN),
        "a failed estimate should use the local scorer's LAN candidate: {}",
        response.answer()
    );
    assert_eq!(
        w.gateway.count("/v1/chat/completions"),
        0,
        "scorer fallback should not pick a random cycle model"
    );
}

#[tokio::test]
async fn random_estimator_setting_skips_the_effort_estimator() {
    let options = "[global]\nrandom_estimator = true\ncycling_models_order = [\"gateway.medium-model\", \"gateway.max-model\"]";
    let w = world(LUNA_THEN_HAIKU, true, options).await;
    let response = w.h.chat("auto", user("hello"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    let routed = w.gateway.seen("/v1/chat/completions");
    assert_eq!(routed.len(), 1, "random estimator should select one model");
    assert!(
        ["medium-model", "max-model"].contains(&routed[0]["model"].as_str().unwrap_or_default()),
        "forced random selection must use the configured cycle list: {routed:?}"
    );
    assert_eq!(
        w.openai.count("/v1/chat/completions"),
        0,
        "forced random selection must not ask the estimator"
    );
}

#[tokio::test]
async fn random_estimator_uses_the_active_effort_pool_when_cycle_order_is_empty() {
    let options = "[global]\nrandom_estimator = true\ncycling_models_order = []";
    let w = world(LUNA_THEN_HAIKU, true, options).await;
    let response = w.h.chat("auto", user("hello"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.answer().contains("standard-model"),
        "an empty cycle order should select from the active standard pool: {}",
        response.answer()
    );
    assert_eq!(w.gateway.count("/v1/chat/completions"), 1);
    assert_eq!(
        w.openai.count("/v1/chat/completions"),
        0,
        "random mode must not ask the effort estimator"
    );
}

#[tokio::test]
async fn random_estimator_without_active_candidates_falls_back_to_the_scorer() {
    let options = "[global]\nrandom_estimator = true\ncycling_models_order = [\"inactive.inactive-model\"]\n[[provider.definition]]\nname = \"inactive\"\nenabled = false\nbackend = \"openai_compat\"\nbase_url = \"https://inactive.example\"\nmodels = [{ id = \"inactive-model\" }]";
    let w = world(LUNA_THEN_HAIKU, true, options).await;
    let response = w.h.chat("auto", user("hello"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.answer().contains(QWEN),
        "no active random candidate should fall back to the local scorer: {}",
        response.answer()
    );
    assert_eq!(w.gateway.count("/v1/chat/completions"), 0);
    assert_eq!(
        w.openai.count("/v1/chat/completions"),
        0,
        "the legacy random fallback must not ask the effort estimator"
    );
}

#[tokio::test]
async fn an_estimator_past_its_deadline_falls_back_to_the_scorer() {
    let w = world("model = \"gpt-6-luna\"\ntimeout_seconds = 1", true, "").await;
    w.openai.set(|behavior| {
        behavior.reply = Reply::Text("max".into());
        behavior.delay = Some(Duration::from_secs(3));
    });
    let response = w.h.chat("auto", user("hello"), false).await;
    assert_served_by(
        &response,
        QWEN,
        "a late estimate should fall back to the scorer",
    );
}

#[tokio::test]
async fn an_estimator_stream_error_falls_back_to_the_scorer() {
    let w = world("model = \"gpt-6-luna\"", true, "").await;
    w.openai
        .set(|behavior| behavior.raw = Some("data: {not json}\n\n".into()));
    let response = w.h.chat("auto", user("hello"), false).await;
    assert_served_by(
        &response,
        QWEN,
        "a broken estimate should fall back to the scorer",
    );
}

#[tokio::test]
async fn an_estimator_stream_failing_after_its_first_event_falls_back_to_the_scorer() {
    let w = world("model = \"gpt-6-luna\"", true, "").await;
    w.openai.set(|behavior| {
        behavior.raw = Some(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"max\"}}]}\n\ndata: {not json}\n\n"
                .into(),
        );
    });
    let response = w.h.chat("auto", user("hello"), false).await;
    assert_served_by(
        &response,
        QWEN,
        "an estimate cut off mid-stream should fall back to the scorer",
    );
}

#[tokio::test]
async fn a_stuck_tool_loop_escalates_from_the_estimated_level() {
    let w = world(LUNA_THEN_HAIKU, true, "").await;
    w.openai
        .set(|behavior| behavior.reply = Reply::Text("medium".into()));
    let mut messages = vec![json!({"role": "user", "content": "fix the build"})];
    for n in 0..2 {
        messages.push(json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": format!("call-{n}"),
                "type": "function",
                "function": {"name": "run_build", "arguments": "{}"}
            }]
        }));
        messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("call-{n}"),
            "content": "build failed"
        }));
    }
    let response = w.h.chat("auto", Value::Array(messages), false).await;
    assert_served_by(
        &response,
        "extra-model",
        "a repeated tool batch should raise the estimated medium level by one",
    );
}

#[tokio::test]
async fn a_failed_profile_falls_back_to_auto_at_the_estimated_level() {
    let dead = dead_url().await;
    let broken = format!(
        "[[provider.definition]]\nname = \"dead\"\nbackend = \"openai_compat\"\nbase_url = \"{dead}\"\napi_key = \"dead-key\"\nmodels = [{{ id = \"gone\" }}]\n[[profiles]]\nname = \"broken\"\n[[profiles.stages]]\nname = \"broken-stage\"\nprovider = \"dead\"\nmodel = \"gone\"\n"
    );
    let w = world(LUNA_THEN_HAIKU, true, &broken).await;
    w.openai
        .set(|behavior| behavior.reply = Reply::Text("max".into()));
    let response = w.h.chat("profile/broken", user("hello"), false).await;
    assert_served_by(
        &response,
        "max-model",
        "the auto fallback after a failed profile should use the estimated level",
    );
    assert!(
        response.body.contains("switching to auto"),
        "the profile failure should be reported: {}",
        response.body
    );
}
