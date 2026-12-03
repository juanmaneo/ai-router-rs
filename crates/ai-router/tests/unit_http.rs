//! HTTP details that the chat flows do not reach: the model list, the status page, and the
//! error answers a client sees when nothing can serve a request.

use crate::support as common;

use common::*;
use serde_json::{Value, json};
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

fn compat_provider(name: &str, base_url: &str) -> String {
    format!(
        "\n[[provider.definition]]\nname = \"{name}\"\nbackend = \"openai_compat\"\n\
         base_url = \"{base_url}\"\napi_key = \"key-{name}\"\nmodels = [{{ id = \"claude-haiku-5-5\" }}]\n"
    )
}

/// Level profiles whose `standard` and `extra` pools list the named providers in order.
/// `max` uses the same pool as `extra`.
fn level_profiles(standard: &[&str], extra: &[&str]) -> String {
    // Only a profile's first stage may forward the conversation (the citation default), so
    // later stages use a template prompt. Level pools read the providers and ignore prompts.
    let stages = |names: &[&str]| -> String {
        names
            .iter()
            .enumerate()
            .map(|(idx, name)| {
                let prompt = if idx == 0 { "citation" } else { "draft" };
                format!(
                    "\n  [[profiles.stages]]\n  name = \"{name}\"\n  provider = \"{name}\"\n  model = \"claude-haiku-5-5\"\n  prompt = \"{prompt}\"\n"
                )
            })
            .collect()
    };
    format!(
        "\n[[profiles]]\nname = \"standard\"\n{}\n[[profiles]]\nname = \"medium\"\n{}\n[[profiles]]\nname = \"extra\"\n{}\n[[profiles]]\nname = \"max\"\n{}",
        stages(standard),
        stages(extra),
        stages(extra),
        stages(extra)
    )
}

#[tokio::test]
async fn the_model_list_offers_gemini_only_when_it_is_configured() {
    let cloud = spawn_compat().await;
    let without = format!(
        "{}{}{}",
        router_section(),
        cloud_tier(&cloud.url),
        DISABLED_LEVEL_PROFILES
    );
    let h = start(&without).await;
    let ids: Vec<String> = h.get("/v1/models").await.json()["data"]
        .as_array()
        .expect("test setup failed")
        .iter()
        .map(|m| m["id"].as_str().expect("test setup failed").to_owned())
        .collect();
    assert!(ids.contains(&"auto".to_owned()));
    assert!(ids.iter().all(|id| !id.starts_with("gemini/")), "{ids:?}");

    let gem = spawn_compat().await;
    let with = format!(
        "{}{}\n[cloud.quota_fallback]\nbackend = \"openai_compat\"\ndialect = \"gemini\"\n\
         base_url = \"{}\"\napi_key = \"g\"\nmodels = [\"gemini-flash-latest\"]\n{}",
        router_section(),
        cloud_tier(&cloud.url),
        gem.url,
        DISABLED_LEVEL_PROFILES
    );
    let with_quota_fallback = start(&with).await;
    let body = with_quota_fallback.get("/v1/models").await.body;
    assert!(body.contains("gemini/gemini-flash-latest"), "{body}");
}

#[tokio::test]
async fn code_workflow_profiles_are_hidden_from_the_model_list_but_still_selectable() {
    let cloud = spawn_compat().await;
    let toml = format!(
        "{}{}{}\n[[profiles]]\nname = \"code\"\nworkflow = \"code\"\ntasks = [\"codegen\"]\n\n\
         [[profiles.stages]]\nname = \"implement\"\nauto_effort = \"medium\"\nprompt = \"code-implement\"\n\
         input = \"request\"\ntools = true\n",
        router_section(),
        cloud_tier(&cloud.url),
        DISABLED_LEVEL_PROFILES
    );
    let h = start(&toml).await;
    let ids: Vec<String> = h.get("/v1/models").await.json()["data"]
        .as_array()
        .expect("test setup failed")
        .iter()
        .map(|m| m["id"].as_str().expect("test setup failed").to_owned())
        .collect();
    assert!(ids.contains(&"profile/standard".to_owned()), "{ids:?}");
    assert!(!ids.contains(&"profile/code".to_owned()), "{ids:?}");

    let response = h
        .chat(
            "profile/code",
            json!([{"role": "user", "content": "hello"}]),
            false,
        )
        .await;
    assert!(
        !response.body.contains("unknown profile"),
        "{}",
        response.body
    );
}

#[tokio::test]
async fn the_status_page_names_the_decision_log_when_there_is_one() {
    let scratch = std::env::temp_dir().join(format!("ai-router-http-{}", std::process::id()));
    let log = scratch.join("decisions.jsonl");
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "[router]\nlog_decisions = \"{}\"\n\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\n\
         hosts = [\"{}\"]\nmodels = [\"{QWEN}\"]\n{}",
        log.display(),
        local.url,
        DISABLED_LEVEL_PROFILES
    );
    let h = start(&toml).await;
    let status = h.get("/v1/router/status").await.json();
    assert_eq!(status["decision_log"], log.display().to_string());
    if let Err(error) = std::fs::remove_dir_all(&scratch) {
        // The log file is only created by the first decision, so there may be nothing to remove.
        assert_eq!(
            error.kind(),
            std::io::ErrorKind::NotFound,
            "the scratch dir should be removable: {error}"
        );
    }
}

#[tokio::test]
async fn a_request_whose_messages_all_drop_out_is_rejected() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{}\"]\nmodels = [\"{QWEN}\"]\n{}",
        router_section(),
        local.url,
        DISABLED_LEVEL_PROFILES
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
         [completion]\ntier = \"local\"\nmodel = \"mellum\"\n{}",
        router_section(),
        local.url,
        DISABLED_LEVEL_PROFILES
    );
    let h = start(&toml).await;
    let r = h
        .client
        .post(format!("{}/v1/completions", h.base))
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .expect("test setup failed");
    assert_eq!(r.status(), 400);
}

#[tokio::test]
async fn a_streamed_completion_is_one_event_and_done() {
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let toml = format!(
        "{}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{}\"]\nmodels = [\"{QWEN}\"]\n\n\
         [completion]\ntier = \"local\"\nmodel = \"mellum\"\n{}",
        router_section(),
        local.url,
        DISABLED_LEVEL_PROFILES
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
        "{}{}{}{}",
        router_section(),
        compat_provider("cloud-mock", &cloud.url),
        compat_provider("gem-mock", &gem.url),
        level_profiles(&["cloud-mock", "gem-mock"], &["gem-mock"])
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

/// A conversation whose current turn repeats the same assistant tool call twice in a row,
/// so the last message is a tool result and the auto effort escalation rule applies.
fn tool_loop_messages(user_text: &str) -> Value {
    let call = json!([{"id": "call_1", "type": "function",
                      "function": {"name": "ls", "arguments": "{\"path\":\".\"}"}}]);
    json!([
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": null, "tool_calls": call},
        {"role": "tool", "tool_call_id": "call_1", "content": "a"},
        {"role": "assistant", "content": null, "tool_calls": call},
        {"role": "tool", "tool_call_id": "call_1", "content": "a"},
    ])
}

#[tokio::test]
async fn a_repeated_tool_loop_escalates_auto_to_the_medium_level() -> std::io::Result<()> {
    let standard = spawn_compat().await;
    let extra = spawn_compat().await;
    let toml = format!(
        "{}{}{}{}",
        router_section(),
        compat_provider("standard-mock", &standard.url),
        compat_provider("extra-mock", &extra.url),
        level_profiles(&["standard-mock"], &["extra-mock"])
    );
    let h = start(&toml).await;
    let r = h
        .chat("auto", tool_loop_messages("list the files"), false)
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let reason = r.header("x-ai-router-reason");
    assert!(
        reason.contains("stuck after 2 identical tool-call batches"),
        "{reason}"
    );
    assert!(reason.contains("auto effort medium"), "{reason}");
    assert_eq!(
        standard.count("/v1/chat/completions"),
        0,
        "a stuck request should not be sent to the standard pool"
    );
    assert_eq!(
        extra.count("/v1/chat/completions"),
        1,
        "the stuck request should be answered by the medium pool"
    );
    Ok(())
}

#[tokio::test]
async fn a_repeated_tool_loop_on_lan_only_auto_with_no_later_model_is_a_503() -> std::io::Result<()>
{
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{}\"]\nmodels = [\"{QWEN}\"]\n{}",
        router_section(),
        local.url,
        DISABLED_LEVEL_PROFILES
    );
    let h = start(&toml).await;
    let first = h
        .chat(
            "auto:local",
            json!([{"role": "user", "content": "list the files"}]),
            false,
        )
        .await;
    assert_eq!(first.status, 200, "{}", first.body);
    let r = h
        .chat("auto:local", tool_loop_messages("list the files"), false)
        .await;
    assert_eq!(r.status, 503, "{}", r.body);
    assert!(
        r.body.contains("repeated tool-call loop detected"),
        "{}",
        r.body
    );
    Ok(())
}

#[tokio::test]
async fn a_stuck_profile_request_falls_back_to_auto_at_the_medium_level() -> std::io::Result<()> {
    let standard = spawn_compat().await;
    let extra = spawn_compat().await;
    let toml = format!(
        "{}{}{}{}",
        router_section(),
        compat_provider("standard-mock", &standard.url),
        compat_provider("extra-mock", &extra.url),
        level_profiles(&["standard-mock"], &["extra-mock"])
    );
    let h = start(&toml).await;
    let r = h
        .chat(
            "profile/standard",
            tool_loop_messages("list the files"),
            false,
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(
        r.header("x-ai-router-reason")
            .contains("auto effort medium"),
        "a stuck profile request should fall back to auto at the medium level: {}",
        r.body
    );
    assert_eq!(
        standard.count("/v1/chat/completions"),
        0,
        "a stuck profile request should not be sent to the standard pool"
    );
    Ok(())
}

#[tokio::test]
async fn a_coverage_goal_is_not_held_to_loop_advancement() -> std::io::Result<()> {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let toml = format!(
        "{}\n[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{}\"]\nmodels = [\"{QWEN}\"]\n{}",
        router_section(),
        local.url,
        DISABLED_LEVEL_PROFILES
    );
    let h = start(&toml).await;
    let r = h
        .chat(
            "auto",
            tool_loop_messages("Get the coverage to 100% for router.rs"),
            false,
        )
        .await;
    assert!(
        !r.header("x-ai-router-reason").contains("stuck after"),
        "{}",
        r.body
    );
    Ok(())
}

#[tokio::test]
async fn an_upstream_that_rejects_the_request_is_passed_back_as_a_400() {
    let cloud = spawn_compat().await;
    cloud.set(|b| {
        b.status = Some(400);
        b.error_body = r#"{"error":{"message":"bad field"}}"#.into();
    });
    let toml = format!(
        "{}{}{}",
        router_section(),
        cloud_tier(&cloud.url),
        DISABLED_LEVEL_PROFILES
    );
    let h = start(&toml).await;
    let r = h
        .chat(
            "cloud/claude-haiku-5-5",
            json!([{"role": "user", "content": "hi"}]),
            false,
        )
        .await;
    assert_eq!(r.status, 400, "{}", r.body);
    assert!(r.body.contains("invalid_request_error"), "{}", r.body);
}

#[tokio::test]
async fn a_cloud_that_is_too_slow_with_nothing_else_to_try_is_a_504() {
    let cloud = spawn_compat().await;
    cloud.set(|b| b.delay = Some(Duration::from_secs(3)));
    let toml = format!(
        "{}{}{}",
        router_section(),
        cloud_tier(&cloud.url),
        DISABLED_LEVEL_PROFILES
    );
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
