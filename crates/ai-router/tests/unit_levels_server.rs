#![allow(clippy::expect_used)]
//! Server behaviour for auto effort: the quota status shown on `/v1/router/status`, and a
//! sticky tool loop that is no longer stuck.

#[path = "unit_support.rs"]
mod support;

use serde_json::{Value, json};
use support::*;

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

/// The three auto effort levels. Each has one stage on the `gateway` provider, and its
/// model is named after the level, so an answer shows which level served it.
fn effort_levels(gateway: &str) -> String {
    let stage = |level: &str| {
        format!(
            "[[profiles]]\nname = \"{level}\"\n[[profiles.stages]]\nname = \"{level}-stage\"\nprovider = \"gateway\"\nmodel = \"{level}-model\"\n"
        )
    };
    format!(
        "[[provider.definition]]\nname = \"gateway\"\nbackend = \"openai_compat\"\nbase_url = \"{gateway}\"\napi_key = \"gateway-key\"\nmodels = [{{ id = \"standard-model\" }}, {{ id = \"extra-model\" }}, {{ id = \"max-model\" }}]\n{}{}{}",
        stage("standard"),
        stage("extra"),
        stage("max")
    )
}

/// A conversation whose user turn is followed by one tool-call batch per name in `names`.
fn tool_loop(names: &[&str]) -> Value {
    let mut messages = vec![json!({"role": "user", "content": "fix the build"})];
    for (n, name) in names.iter().enumerate() {
        messages.push(json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": format!("call-{n}"),
                "type": "function",
                "function": {"name": name, "arguments": "{}"}
            }]
        }));
        messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("call-{n}"),
            "content": "build failed"
        }));
    }
    Value::Array(messages)
}

struct World {
    anthropic: Mock,
    gateway: Mock,
    h: Harness,
}

/// The gateway's `openai_compat` definition also governs every other `openai_compat`
/// endpoint on the same host, so it is addressed by `localhost` to keep the cloud tier,
/// which is on `127.0.0.1`, out of its model whitelist.
fn gateway_on_its_own_host(gateway: &Mock) -> String {
    gateway.url.replace("127.0.0.1", "localhost")
}

/// The primary cloud (`anthropic`), its quota fallback (`gem`) and the auto effort
/// `gateway` are three separate mocks, so each can be inspected on its own.
async fn world() -> World {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let anthropic = spawn_compat().await;
    let gem = spawn_compat().await;
    let gateway = spawn_compat().await;
    let h = start(&config_with_levels(
        &local.url,
        &remote.url,
        &anthropic.url,
        &gem.url,
        &effort_levels(&gateway_on_its_own_host(&gateway)),
        "",
    ))
    .await;
    World {
        anthropic,
        gateway,
        h,
    }
}

#[tokio::test]
async fn a_cloud_quota_error_is_reported_on_the_status_endpoint_with_its_cooldown() {
    let w = world().await;
    w.anthropic.set(|b| {
        b.model_errors.insert(
            "claude-haiku-5-5".into(),
            (429, "{\"error\":{\"message\":\"usage limit\"}}".into()),
        );
    });

    let r =
        w.h.chat("cloud/claude-haiku-5-5", user("hello"), false)
            .await;
    assert_eq!(
        r.status, 429,
        "the quota error should reach the client: {}",
        r.body
    );
    assert_eq!(
        w.anthropic.count("/v1/chat/completions"),
        1,
        "the anthropic cloud should have been called once and answered with a quota error"
    );

    let status = w.h.get("/v1/router/status").await.json();
    let quota = &status["anthropic_quota"];
    assert_eq!(
        quota["exhausted"], true,
        "a quota error from the primary cloud should mark its quota exhausted: {status}"
    );
    let retry_in = quota["retry_in_seconds"]
        .as_u64()
        .expect("retry_in_seconds should be a whole number of seconds");
    assert!(
        (290..=300).contains(&retry_in),
        "the default quota cooldown is 300 seconds, minus the time already elapsed; got {retry_in}"
    );
    let reason = quota["reason"]
        .as_str()
        .expect("the quota reason should be reported as a string");
    assert!(
        reason.starts_with("out of quota"),
        "the quota reason should say the cloud is out of quota, got {reason:?}"
    );
}

#[tokio::test]
async fn a_sticky_tool_loop_that_is_no_longer_stuck_sends_its_pending_exchange_as_text() {
    let w = world().await;
    let first =
        w.h.chat("auto", tool_loop(&["run_build", "run_build"]), false)
            .await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert!(
        first.answer().contains("extra-model"),
        "two identical batches should escalate to the extra level: {}",
        first.answer()
    );

    let second =
        w.h.chat(
            "auto",
            tool_loop(&["run_build", "run_build", "run_tests"]),
            false,
        )
        .await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert!(
        second.answer().contains("standard-model"),
        "a batch that differs from the previous one is not stuck, so the standard level should answer: {}",
        second.answer()
    );
    assert!(
        !second.header("x-ai-router-reason").contains("stuck"),
        "the tool loop is not stuck, so the reason should not say so: {}",
        second.header("x-ai-router-reason")
    );

    let sent = w
        .gateway
        .seen("/v1/chat/completions")
        .pop()
        .expect("the gateway should have received the second request");
    let roles: Vec<&str> = sent["messages"]
        .as_array()
        .expect("the backend request should carry messages")
        .iter()
        .filter_map(|message| message["role"].as_str())
        .collect();
    assert!(
        !roles.contains(&"tool"),
        "a sticky tool loop moving to another model should send its pending exchange as text, got roles {roles:?}"
    );
}
