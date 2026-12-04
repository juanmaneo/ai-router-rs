//! Tests for `ai_router::server` through its HTTP surface (`build_router`): bearer-token
//! checks, response-header sanitizing, the system instructions injected before routing,
//! and the cycle error and model listing on the example configuration.

use crate::support;

use ai_router::config::Config;
use ai_router::server::build_router;
use ai_router_shared::Tier;
use serde_json::{Value, json};
use std::sync::Arc;
use support::*;

const EXAMPLE: &str = include_str!("../../../config.example.toml");

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

struct World {
    local: Mock,
    remote: Mock,
    h: Harness,
}

async fn world(extra: &str) -> World {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let cloud = spawn_compat().await;
    let gem = spawn_compat().await;
    let h = start(&config_with_levels(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &effort_levels(&cloud.url),
        extra,
    ))
    .await;
    World { local, remote, h }
}

/// The four auto effort levels. Each has one stage on the `gateway` provider, and its
/// model is named after the level, so an answer shows which level served it.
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

fn last_local_messages(local: &Mock) -> Vec<(String, String)> {
    let sent = local
        .seen("/api/chat")
        .pop()
        .expect("the local model should have been called");
    sent["messages"]
        .as_array()
        .expect("the backend request should carry messages")
        .iter()
        .map(|message| {
            (
                message["role"]
                    .as_str()
                    .expect("backend message role should be a string")
                    .to_owned(),
                message["content"]
                    .as_str()
                    .expect("backend message content should be a string")
                    .to_owned(),
            )
        })
        .collect()
}

fn lan_counts(w: &World) -> (usize, usize) {
    (w.local.count("/api/chat"), w.remote.count("/api/chat"))
}

fn new_lan_messages(w: &World, before: (usize, usize)) -> Vec<(String, String)> {
    let after = lan_counts(w);
    match (after.0 - before.0, after.1 - before.1) {
        (1, 0) => last_local_messages(&w.local),
        (0, 1) => last_local_messages(&w.remote),
        changes => panic!("exactly one LAN backend should be called, got {changes:?}"),
    }
}

fn roles(messages: &[(String, String)]) -> Vec<&str> {
    messages.iter().map(|(role, _)| role.as_str()).collect()
}

fn generic_rules() -> &'static str {
    ai_router::code_rules::for_language(None)
        .first()
        .copied()
        .expect("the generic rules should exist")
}

fn language_rules(language: &str) -> &'static str {
    ai_router::code_rules::for_language(Some(language))
        .get(1)
        .copied()
        .expect("the language rules should follow the generic rules")
}

fn passthrough_profile(name: &str) -> String {
    format!(
        "[[profiles]]\nname = \"{name}\"\n[[profiles.stages]]\nname = \"only\"\ntier = \"local\"\nmodel = \"{QWEN}\"\nprompt = \"passthrough\"\n"
    )
}

#[tokio::test]
async fn route_headers_are_printable_ascii_and_bounded() {
    let long_name = "p".repeat(1000);
    let w = world(&format!(
        "{}{}",
        passthrough_profile("h\\u00e9llo\\u0007world"),
        passthrough_profile(&long_name)
    ))
    .await;

    let odd =
        w.h.chat("profile/h\u{e9}llo\u{7}world", user("hi"), false)
            .await;
    assert_eq!(odd.status, 200, "{}", odd.body);
    assert_eq!(
        odd.header("x-ai-router-profile"),
        "h?llo?world",
        "non-ASCII and control characters become `?`"
    );
    assert!(
        odd.header("x-ai-router-reason")
            .contains("explicit profile/h?llo?world"),
        "the reason is sanitized the same way: {}",
        odd.header("x-ai-router-reason")
    );

    let long =
        w.h.chat(&format!("profile/{long_name}"), user("hi"), false)
            .await;
    assert_eq!(long.status, 200, "{}", long.body);
    assert_eq!(
        long.header("x-ai-router-profile"),
        "p".repeat(400),
        "header values are cut at 400 characters"
    );
    assert_eq!(
        long.header("x-ai-router-reason").chars().count(),
        400,
        "the reason is cut at 400 characters"
    );
}

#[tokio::test]
async fn auto_gets_the_style_instruction_after_the_client_system_prompt() {
    let w = world("").await;
    let before = lan_counts(&w);
    let response =
        w.h.chat(
            "auto:local",
            json!([
                {"role": "system", "content": "existing system instruction"},
                {"role": "user", "content": "hello"}
            ]),
            false,
        )
        .await;
    assert_eq!(response.status, 200, "{}", response.body);

    let messages = new_lan_messages(&w, before);
    assert_eq!(
        roles(&messages),
        ["system", "system", "user"],
        "{messages:?}"
    );
    assert_eq!(messages[0].1, "existing system instruction");
    assert!(
        messages[1].1.starts_with("Be concise."),
        "the auto style instruction follows the client's own: {messages:?}"
    );
    assert_eq!(messages[2].1, "hello");
}

#[tokio::test]
async fn the_style_instruction_is_not_repeated_when_the_client_sends_it_back() {
    let w = world("").await;
    let before_first = lan_counts(&w);
    let first = w.h.chat("auto:local", user("hello"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);
    let style = new_lan_messages(&w, before_first)
        .into_iter()
        .find(|(role, _)| role == "system")
        .map(|(_, text)| text)
        .expect("auto:local should get the style instruction");
    assert!(style.starts_with("Be concise."), "{style}");

    let before_second = lan_counts(&w);
    let second =
        w.h.chat(
            "auto:local",
            json!([
                {"role": "system", "content": style},
                {"role": "user", "content": "hello"}
            ]),
            false,
        )
        .await;
    assert_eq!(second.status, 200, "{}", second.body);
    let messages = new_lan_messages(&w, before_second);
    assert_eq!(
        messages.iter().filter(|(_, text)| *text == style).count(),
        1,
        "an instruction already present is not inserted again: {messages:?}"
    );
    assert_eq!(roles(&messages), ["system", "user"], "{messages:?}");
}

#[tokio::test]
async fn a_pinned_model_gets_no_style_instruction_for_a_question() {
    let w = world("").await;
    let response =
        w.h.chat(&format!("local/{QWEN}"), user("What is a monad?"), false)
            .await;
    assert_eq!(response.status, 200, "{}", response.body);
    let messages = last_local_messages(&w.local);
    assert_eq!(
        roles(&messages),
        ["user"],
        "a question to a pinned model is forwarded untouched: {messages:?}"
    );
}

#[tokio::test]
async fn code_generation_gets_the_workflow_then_the_generic_rules() {
    let w = world("").await;
    let response =
        w.h.chat(&format!("local/{QWEN}"), user("Implement a parser"), false)
            .await;
    assert_eq!(response.status, 200, "{}", response.body);
    let messages = last_local_messages(&w.local);
    assert_eq!(
        roles(&messages),
        ["system", "system", "user"],
        "{messages:?}"
    );
    assert!(
        messages[0]
            .1
            .starts_with("For coding tasks, plan the work before implementation."),
        "the workflow instruction comes first: {messages:?}"
    );
    assert_eq!(messages[1].1, generic_rules(), "then the generic rules");
    assert_eq!(messages[2].1, "Implement a parser");
}

#[tokio::test]
async fn rust_code_generation_adds_error_handling_and_rust_rules() {
    let w = world("").await;
    let response =
        w.h.chat(
            &format!("local/{QWEN}"),
            user("Implement a Rust parser"),
            false,
        )
        .await;
    assert_eq!(response.status, 200, "{}", response.body);
    let messages = last_local_messages(&w.local);
    assert_eq!(
        roles(&messages),
        ["system", "system", "system", "system", "user"],
        "{messages:?}"
    );
    assert!(
        messages[0].1.starts_with("For coding tasks"),
        "{messages:?}"
    );
    assert!(
        messages[1]
            .1
            .starts_with("For Rust code, follow the embedded Rust rules exactly"),
        "the Rust error-handling instruction follows the workflow: {messages:?}"
    );
    assert!(
        messages[1]
            .1
            .contains("Do not introduce Rust `unsafe` autonomously"),
        "Rust unsafe code requires human approval: {messages:?}"
    );
    assert_eq!(messages[2].1, generic_rules(), "generic rules come first");
    assert_eq!(messages[3].1, language_rules("rust"), "then the Rust rules");
}

#[tokio::test]
async fn python_code_generation_gets_the_generic_and_python_rules_only() {
    let w = world("").await;
    let response =
        w.h.chat(
            &format!("local/{QWEN}"),
            user("Implement a parser in Python\n```python\ndef f(): pass\n```"),
            false,
        )
        .await;
    assert_eq!(response.status, 200, "{}", response.body);
    let texts: Vec<String> = last_local_messages(&w.local)
        .into_iter()
        .map(|(_, text)| text)
        .collect();
    let generic = texts.iter().position(|text| text == generic_rules());
    let python = texts
        .iter()
        .position(|text| text == language_rules("python"));
    assert!(
        generic.is_some() && python.is_some() && generic < python,
        "the generic rules precede the Python rules: {texts:?}"
    );
    assert!(
        !texts.iter().any(|text| text.starts_with("For Rust code")),
        "the Rust instruction is for Rust only: {texts:?}"
    );
}

#[tokio::test]
async fn an_explicit_docs_profile_gets_no_router_instruction() {
    let w = world(&passthrough_profile("docs")).await;
    let response =
        w.h.chat(
            "profile/docs",
            user("Write documentation for this crate"),
            false,
        )
        .await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.header("x-ai-router-profile"), "docs");
    let messages = last_local_messages(&w.local);
    assert_eq!(
        roles(&messages),
        ["user"],
        "documentation is neither auto nor code generation: {messages:?}"
    );
}

/// A conversation whose user turn is followed by `count` identical tool-call batches.
fn tool_batches(count: usize) -> Value {
    let mut messages = vec![json!({"role": "user", "content": "fix the build"})];
    for n in 0..count {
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
    Value::Array(messages)
}

#[tokio::test]
async fn a_fresh_auto_request_is_served_by_the_standard_level() {
    let w = world("").await;
    let response = w.h.chat("auto", user("hello"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.answer().contains("standard-model"),
        "a fresh auto request should use the standard level: {}",
        response.answer()
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("auto effort standard"),
        "{}",
        response.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn two_identical_tool_call_batches_escalate_auto_to_the_medium_level() {
    let w = world("").await;
    let response = w.h.chat("auto", tool_batches(2), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.answer().contains("medium-model"),
        "two identical tool-call batches should escalate to the medium level: {}",
        response.answer()
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .starts_with("stuck after 2 identical tool-call batches"),
        "{}",
        response.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn three_identical_tool_call_batches_escalate_auto_to_the_extra_level() {
    let w = world("").await;
    let response = w.h.chat("auto", tool_batches(3), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.answer().contains("extra-model"),
        "three identical tool-call batches should escalate to the extra level: {}",
        response.answer()
    );
}

#[tokio::test]
async fn four_identical_tool_call_batches_escalate_auto_to_the_max_level() {
    let w = world("").await;
    let response = w.h.chat("auto", tool_batches(4), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.answer().contains("max-model"),
        "four identical tool-call batches should escalate to the max level: {}",
        response.answer()
    );
}

/// Serves `cfg` with its own Ollama catalog file and returns the base URL.
async fn serve(mut cfg: Config) -> String {
    let catalog = tempfile::NamedTempFile::new().expect("a temp catalog file should be created");
    cfg.router.ollama_catalog_path = catalog.path().to_string_lossy().into_owned();
    let app = Arc::new(
        crate::support::new_app(cfg).expect("the example configuration should build an app"),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port should be free");
    let addr = listener
        .local_addr()
        .expect("the listener should have an address");
    tokio::spawn(async move {
        // The catalog file lives as long as the server task.
        let _catalog = catalog;
        axum::serve(listener, build_router(app))
            .await
            .expect("the test server should keep serving");
    });
    format!("http://{addr}")
}

fn provider<'a>(
    config: &'a mut Config,
    name: &str,
) -> &'a mut ai_router::config::ProviderDefinition {
    config
        .provider
        .definition
        .iter_mut()
        .find(|provider| provider.name == name)
        .expect("the example configuration should define the provider")
}

#[tokio::test]
async fn cycle_attempts_each_standard_level_model_once_and_reports_every_attempt() {
    let mut config =
        Config::from_toml_str(EXAMPLE).expect("the example configuration should parse");
    let anthropic = provider(&mut config, "anthropic");
    anthropic.base_url = Some(dead_url().await);
    anthropic.api_key = Some("test-key".into());
    provider(&mut config, "openai").api_key_env = Some("AI_ROUTER_CYCLE_TEST_MISSING_KEY".into());
    provider(&mut config, "ollama").enabled = false;
    provider(&mut config, "gemini").enabled = false;
    config.global.cycling_models_order = vec!["openai.luna".into(), "anthropic.haiku".into()];
    let base = serve(config).await;

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "cycle", "messages": user("hello")}))
        .send()
        .await
        .expect("the router should answer");
    assert!(
        !response.status().is_success(),
        "every cycle backend is down or unconfigured"
    );
    let body: Value = response
        .json()
        .await
        .expect("the error body should be JSON");
    let attempts: Vec<&str> = body["error"]["attempts"]
        .as_array()
        .expect("the error should list the attempts")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(attempts.len(), 2, "{attempts:#?}");
    assert!(attempts[0].contains("gpt-6-luna"), "{attempts:#?}");
    assert!(attempts[0].contains("no API key"), "{attempts:#?}");
    assert!(attempts[1].contains("claude-haiku-5-5"), "{attempts:#?}");
    assert!(!attempts[1].contains("no API key"), "{attempts:#?}");
}

async fn post_chat(base: &str, model: &str) -> reqwest::Response {
    reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": model, "messages": user("hello")}))
        .send()
        .await
        .expect("the router should answer")
}

async fn serve_with_empty_standard_level() -> String {
    let mut config =
        Config::from_toml_str(EXAMPLE).expect("the example configuration should parse");
    for name in ["openai", "anthropic", "ollama", "gemini"] {
        provider(&mut config, name).enabled = false;
    }
    serve(config).await
}

#[tokio::test]
async fn cycle_reports_a_missing_level_model_when_the_standard_pool_is_empty() {
    let base = serve_with_empty_standard_level().await;
    let response = post_chat(&base, "cycle").await;
    assert_eq!(response.status(), 404, "no level model can serve cycle");
    let body: Value = response
        .json()
        .await
        .expect("the error body should be JSON");
    assert_eq!(
        body["error"]["message"], "auto effort level `standard` has no enabled model",
        "{body}"
    );
}

#[tokio::test]
async fn a_profile_level_with_an_empty_pool_reports_the_missing_level_model() {
    let base = serve_with_empty_standard_level().await;
    let response = post_chat(&base, "profile/standard").await;
    let status = response.status();
    let body: Value = response
        .json()
        .await
        .expect("the error body should be JSON");
    assert_eq!(status, 404, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains(
                "auto could not start (auto effort level `standard` has no enabled model)"
            )),
        "the failed fallback to auto should name the empty level: {body}"
    );
}

#[tokio::test]
async fn cycle_maps_a_provider_refusal_to_content_filter() {
    let refusal = spawn_compat().await;
    refusal.set(|behavior| {
        behavior.model_raw.insert(
            "gpt-6-luna".into(),
            concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"I cannot help with that.\"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\n",
                "data: [DONE]\n\n"
            )
            .into(),
        );
    });

    let mut config =
        Config::from_toml_str(EXAMPLE).expect("the example configuration should parse");
    let openai = provider(&mut config, "openai");
    openai.base_url = Some(refusal.url.clone());
    openai.api_key = Some("test-key".into());
    config.global.cycling_models_order = vec!["openai.luna".into()];
    let base = serve(config).await;

    let response = post_chat(&base, "cycle").await;
    let status = response.status();
    let body: Value = response
        .json()
        .await
        .expect("the error body should be JSON");
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["type"], "content_filter", "{body}");
}

#[tokio::test]
async fn auto_local_profile_failure_reports_progress_and_fallback_failure() {
    let profile = format!(
        "[[profiles]]\nname = \"local-chat\"\ntasks = [\"chat\"]\n[[profiles.stages]]\nname = \"local-chat-stage\"\ntier = \"local\"\nmodel = \"{QWEN}\"\nprompt = \"passthrough\"\n"
    );
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = dead_url().await;
    let gateway = spawn_compat().await;
    let config_toml = config_with_levels(
        &local.url,
        &remote,
        &gateway.url,
        &gateway.url,
        &effort_levels(&gateway.url),
        &profile,
    );
    let mut config =
        Config::from_toml_str(&config_toml).expect("the integration configuration should parse");
    config.tiers.retain(|tier| tier.name != Tier::Remote);
    local.set(|behavior| {
        behavior.status = Some(400);
        behavior.error_body = json!({"error": "local backend rejected the request"}).to_string();
    });
    let base = serve(config).await;

    let response = post_chat(&base, "auto:local").await;
    let status = response.status();
    let body: Value = response
        .json()
        .await
        .expect("the error body should be JSON");
    assert_eq!(status, 400, "{body}");
    let message = body["error"]["message"]
        .as_str()
        .expect("the error message should be a string");
    let (progress_line, _) = message
        .split_once('\n')
        .expect("the profile progress should precede the failure details");
    let duration = progress_line
        .strip_prefix("  done in ")
        .and_then(|line| line.strip_suffix('s'))
        .and_then(|seconds| seconds.parse::<f64>().ok());
    assert!(
        duration.is_some(),
        "the complete progress line should be present: {message:?}"
    );
    let local_host = local
        .url
        .strip_prefix("http://")
        .expect("the local mock should use HTTP");

    let rejected = "request rejected (HTTP 400): local backend rejected the request";
    let profile_failure = format!(
        "stream error: stage 1/1 local-chat-stage ({QWEN}) failed: stream error: no backend could serve the request: ollama@{local_host} {QWEN}: {rejected}"
    );
    let local_failure =
        format!("no backend could serve the request: ollama@{local_host} {QWEN}: {rejected}");
    assert_eq!(
        message,
        format!(
            "{progress_line}\n  profile local-chat failed ({profile_failure}); switching to auto:local\n\nprofile failed ({profile_failure}); auto:local could not start ({local_failure})"
        ),
        "the complete progress and both failures should be reported: {message}"
    );
}

#[tokio::test]
async fn model_listing_includes_enabled_provider_aliases() {
    let mut config =
        Config::from_toml_str(EXAMPLE).expect("the example configuration should parse");
    config
        .provider
        .definition
        .iter_mut()
        .find(|provider| provider.name == "openrouter")
        .expect("the example should define OpenRouter")
        .enabled = true;
    let base = serve(config).await;
    let body: Value = reqwest::Client::new()
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .expect("the router should answer")
        .json()
        .await
        .expect("the model list should be JSON");
    let ids: Vec<&str> = body["data"]
        .as_array()
        .expect("the model list should be an array")
        .iter()
        .filter_map(|model| model["id"].as_str())
        .collect();
    for alias in ["openrouter.le-chonk", "openrouter.hydrogen", "openai.luna"] {
        assert!(ids.contains(&alias), "{alias} should be listed: {ids:?}");
    }
}
