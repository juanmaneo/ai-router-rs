#![allow(clippy::expect_used)]
//! The native Anthropic and Gemini backends: thinking streamed as reasoning, provider
//! prompt caching, and each provider's own blocks sent back to it, and only to it.

#[path = "unit_support.rs"]
mod common;

use common::*;
use serde_json::{Value, json};

fn native_config(local: &str, cloud: &str, gemini: &str) -> String {
    native_config_with_levels(local, cloud, gemini, DISABLED_LEVEL_PROFILES)
}

fn native_config_with_levels(local: &str, cloud: &str, gemini: &str, levels: &str) -> String {
    format!(
        r#"
[server]
reasoning_field = "reasoning"

[router]
log_decisions = ""
breaker_failures = 1
first_event_timeout_seconds = 20

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["{local}"]
models = ["{QWEN}"]

[[tiers]]
name = "cloud"
backend = "anthropic"
base_url = "{cloud}/v1"
api_key = "anthropic-key"
models = ["claude-haiku-5-5"]
effort = "medium"

[cloud.quota_fallback]
backend = "gemini"
base_url = "{gemini}/v1beta"
api_key = "gemini-key"
models = ["gemini-x"]
thinking_level = "low"
{levels}"#
    )
}

/// Level profiles for auto effort. `standard` runs `standard_stages` over `providers`, and
/// `extra` and `max` use the disabled `unused` provider.
fn level_profiles(providers: &str, standard_stages: &str) -> String {
    format!(
        r#"{providers}
[[provider.definition]]
name = "unused"
enabled = false
backend = "openai"

[[profiles]]
name = "standard"
{standard_stages}
[[profiles]]
name = "extra"

  [[profiles.stages]]
  name = "extra-disabled"
  provider = "unused"
  model = "gpt-6-luna"

[[profiles]]
name = "max"

  [[profiles.stages]]
  name = "max-disabled"
  provider = "unused"
  model = "gpt-6-luna"
"#
    )
}

/// A `claude-cloud` provider definition: the native Anthropic endpoint at `base`.
fn claude_provider(base: &str) -> String {
    format!(
        r#"
[[provider.definition]]
name = "claude-cloud"
backend = "anthropic"
base_url = "{base}/v1"
api_key = "anthropic-key"
models = [{{ id = "claude-haiku-5-5" }}]
"#
    )
}

/// A `lan` provider definition: the Ollama host `local`, serving `QWEN`.
fn lan_provider(local: &str) -> String {
    format!(
        r#"
[[provider.definition]]
name = "lan"
backend = "ollama"
hosts = ["{local}"]
models = [{{ id = "{QWEN}" }}]
"#
    )
}

const CLAUDE_STAGE: &str = r#"
[[profiles.stages]]
name = "claude"
provider = "claude-cloud"
model = "claude-haiku-5-5"
"#;

fn lan_stage() -> String {
    format!(
        r#"
[[profiles.stages]]
name = "lan"
provider = "lan"
model = "{QWEN}"
prompt = "draft"
"#
    )
}

async fn world() -> (Mock, NativeMock, Harness) {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let cloud = spawn_native().await;
    let h = start(&native_config(&local.url, &cloud.url, &cloud.url)).await;
    (local, cloud, h)
}

fn user(t: &str) -> Value {
    json!([{"role": "user", "content": t}])
}

/// Claude answering with summarized thinking, then text.
fn claude_text(text: &str) -> String {
    sse(&[
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 5, "cache_read_input_tokens": 300, "cache_creation_input_tokens": 20}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Pondering"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG-TEXT"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}}),
        json!({"type": "message_stop"}),
    ])
}

/// Claude thinking, then calling `ls`.
fn claude_tool_call() -> String {
    sse(&[
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 50}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "I should list."}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG-1"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {}}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{}"}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 12}}),
        json!({"type": "message_stop"}),
    ])
}

fn gemini_text(text: &str) -> String {
    sse(&[
        json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "Hmm", "thought": true}]}}]}),
        json!({"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
               "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 4, "cachedContentTokenCount": 700}}),
    ])
}

fn gemini_tool_call() -> String {
    sse(&[json!({
        "candidates": [{"content": {"role": "model", "parts": [
            {"text": "Hmm", "thought": true},
            {"functionCall": {"name": "ls", "args": {}}, "thoughtSignature": "GSIG"}
        ]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 3}
    })])
}

/// The tool call of a non-streaming answer.
fn tool_call_of(r: &Resp) -> Value {
    let v = r.json();
    v["choices"][0]["message"]["tool_calls"][0].clone()
}

/// The history after one tool call and its result.
fn after_tool(call: &Value) -> Value {
    json!([
        {"role": "user", "content": "list the files"},
        {"role": "assistant", "content": null, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "a.rs"}
    ])
}

#[tokio::test]
async fn anthropic_profile_stage_uses_quota_fallback_not_the_openai_primary() {
    let openai = spawn_compat().await;
    let anthropic = spawn_native().await;
    anthropic.reply(200, claude_text("Claude profile reply"));
    let config = format!(
        r#"
[router]
log_decisions = ""

[router.timeout_estimator]
enabled = false

[[tiers]]
name = "cloud"
backend = "openai_compat"
dialect = "openai"
base_url = "{}"
api_key = "openai-key"
models = ["gpt-6-luna"]

[cloud.quota_fallback]
backend = "anthropic"
dialect = "anthropic"
base_url = "{}/v1"
api_key = "anthropic-key"
models = ["claude-haiku-5-5"]

[[profiles]]
name = "chat"

  [[profiles.stages]]
  name = "main"
  tier = "cloud"
  provider = "anthropic"
  model = "claude-haiku-5-5"
  prompt = "passthrough"
{DISABLED_LEVEL_PROFILES}"#,
        openai.url, anthropic.url
    );
    let h = start(&config).await;
    let response = h.chat("profile/chat", user("hello"), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(response.body.contains("Claude profile reply"));
    let calls = anthropic.calls("/v1/messages");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].body["model"], "claude-haiku-5-5");
    assert_eq!(openai.count("/v1/chat/completions"), 0);
}

/// Only provider definitions, no tiers or `[cloud]`: the sticky tool-loop follow-up must
/// reach the same provider endpoint as the profile stage that made the call.
#[tokio::test]
async fn a_tool_loop_follow_up_reaches_a_profile_provider_without_a_cloud_tier() {
    let anthropic = spawn_native().await;
    anthropic.reply(200, claude_tool_call());
    anthropic.reply(200, claude_text("two files"));
    let config = format!(
        r#"
[router]
log_decisions = ""

[router.timeout_estimator]
enabled = false

[cache]
path = ""

[[profiles]]
name = "code"

  [[profiles.stages]]
  name = "claude"
  provider = "claude-cloud"
  model = "claude-haiku-5-5"
  prompt = "passthrough"
{}"#,
        level_profiles(&claude_provider(&anthropic.url), CLAUDE_STAGE)
    );
    let h = start(&config).await;
    let first = h
        .post(
            "/v1/chat/completions",
            json!({"model": "profile/code", "stream": false, "tools": tools(), "messages": user("list the files")}),
        )
        .await;
    assert_eq!(first.status, 200, "{}", first.body);
    let call = tool_call_of(&first);
    assert_eq!(call["function"]["name"], "ls", "{}", first.body);

    let second = h
        .post(
            "/v1/chat/completions",
            json!({"model": "profile/code", "stream": true, "tools": tools(), "messages": after_tool(&call)}),
        )
        .await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert!(
        second.sse_text("content").contains("two files"),
        "{}",
        second.body
    );
    assert_eq!(anthropic.calls("/v1/messages").len(), 2);
}

#[tokio::test]
async fn opus_plan_uses_high_effort_and_never_receives_tools() {
    let openai = spawn_compat().await;
    let anthropic = spawn_native().await;
    anthropic.reply(200, claude_text("Implementation plan"));
    anthropic.reply(200, claude_text("Escalation result"));
    let config = format!(
        r#"
[router]
log_decisions = ""

[router.timeout_estimator]
enabled = false

[[tiers]]
name = "cloud"
backend = "openai_compat"
dialect = "openai"
base_url = "{}"
api_key = "openai-key"
models = ["gpt-6-luna"]

[cloud.quota_fallback]
backend = "anthropic"
dialect = "anthropic"
base_url = "{}/v1"
api_key = "anthropic-key"
models = ["claude-haiku-5-5"]

[[profiles]]
name = "plan"

  [[profiles.stages]]
  name = "plan"
  tier = "cloud"
  provider = "anthropic"
  model = "claude-opus-5-5"
  effort = "high"
  tools = false
  prompt = "plan"

[[profiles]]
name = "sonnet-xhigh"

  [[profiles.stages]]
  name = "sonnet-assist"
  tier = "cloud"
  provider = "anthropic"
  model = "claude-sonnet-5-5"
  effort = "xhigh"
  prompt = "draft"
{DISABLED_LEVEL_PROFILES}"#,
        openai.url, anthropic.url
    );
    let h = start(&config).await;
    let response = h
        .post(
            "/v1/chat/completions",
            json!({"model": "profile/plan", "messages": user("Plan the change"), "tools": tools()}),
        )
        .await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(response.body.contains("Implementation plan"));
    let calls = anthropic.calls("/v1/messages");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].body["model"], "claude-opus-5-5");
    assert_eq!(calls[0].body["output_config"]["effort"], "high");
    assert!(calls[0].body.get("tools").is_none());

    let escalation = h
        .post(
            "/v1/chat/completions",
            json!({"model": "profile/sonnet-xhigh", "messages": user("Implement the remaining small part"), "tools": tools()}),
        )
        .await;
    assert_eq!(escalation.status, 200, "{}", escalation.body);
    let all_calls = anthropic.calls("/v1/messages");
    assert_eq!(all_calls.len(), 2);
    assert_eq!(all_calls[1].body["model"], "claude-sonnet-5-5");
    assert_eq!(all_calls[1].body["output_config"]["effort"], "xhigh");
    assert!(all_calls[1].body.get("tools").is_some());
    assert_eq!(openai.count("/v1/chat/completions"), 0);
}

#[tokio::test]
async fn claude_thinks_streams_reasoning_and_caches_the_prompt() {
    let (_, cloud, h) = world().await;
    cloud.reply(200, claude_text("Hello"));
    let r = h
        .post(
            "/v1/chat/completions",
            json!({"model": "cloud/claude-haiku-5-5", "messages": user("hi"), "stream": true, "temperature": 0.5}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let reasoning = r.sse_text("reasoning_content");
    assert!(reasoning.contains("Provider: anthropic"), "{reasoning}");
    assert!(reasoning.contains("Model: claude-haiku-5-5"), "{reasoning}");
    assert!(reasoning.ends_with("Pondering"), "{reasoning}");
    assert_eq!(r.sse_text("content"), "Hello");
    let usage: Vec<Value> = r
        .sse()
        .iter()
        .map(|c| c["usage"].clone())
        .filter(|u| !u.is_null())
        .collect();
    assert_eq!(
        usage[0]["prompt_tokens"], 325,
        "cache reads and writes are input too"
    );

    let call = &cloud.calls("/v1/messages")[0];
    assert_eq!(call.headers["x-api-key"], "anthropic-key");
    assert_eq!(call.headers["anthropic-version"], "2023-06-01");
    let b = &call.body;
    assert_eq!(
        b["thinking"],
        json!({"type": "adaptive", "display": "summarized"})
    );
    assert_eq!(b["output_config"], json!({"effort": "medium"}));
    assert_eq!(b["cache_control"], json!({"type": "ephemeral"}));
    assert!(
        b.get("temperature").is_none(),
        "Claude 5 refuses sampling settings"
    );

    let s = h.get("/v1/router/status").await.json();
    assert_eq!(s["provider_artifacts"]["turns_kept"], 1);
    assert_eq!(
        s["provider_artifacts"]["prompt_cache_tokens"]["anthropic"],
        json!({"read": 300, "written": 20})
    );
}

#[tokio::test]
async fn thinking_blocks_go_back_to_claude_in_a_tool_loop_and_to_no_one_else() {
    let (local, cloud, h) = world().await;
    let tools = tools();
    let ask = |model: &str, messages: Value| {
        h.post(
            "/v1/chat/completions",
            json!({"model": model, "messages": messages, "tools": tools}),
        )
    };
    cloud.reply(200, claude_tool_call());
    let first = ask("cloud/claude-haiku-5-5", user("list the files")).await;
    let call = tool_call_of(&first);
    let id = call["id"].as_str().expect("test setup failed").to_owned();
    assert!(id.starts_with("rt_"), "{id}");

    cloud.reply(200, claude_text("There is a.rs."));
    let second = ask("cloud/claude-haiku-5-5", after_tool(&call)).await;
    assert_eq!(
        second.json()["choices"][0]["message"]["content"],
        "There is a.rs."
    );
    let sent = &cloud.calls("/v1/messages")[1].body["messages"];
    assert_eq!(
        sent[1]["content"],
        json!([
            {"type": "thinking", "thinking": "I should list.", "signature": "SIG-1"},
            {"type": "tool_use", "id": id, "name": "ls", "input": {}}
        ]),
        "the turn goes back exactly as Claude wrote it"
    );

    // the same history on another backend carries no trace of Claude's blocks
    ask(&format!("local/{QWEN}"), after_tool(&call)).await;
    let ollama = local.seen("/api/chat")[0].to_string();
    assert!(
        !ollama.contains("SIG-1") && !ollama.contains("I should list"),
        "{ollama}"
    );
    cloud.reply(200, gemini_text("ok"));
    ask("gemini/gemini-x", after_tool(&call)).await;
    let to_gemini = cloud.calls("/v1beta")[0].body.to_string();
    assert!(!to_gemini.contains("SIG-1"), "{to_gemini}");
    assert!(
        to_gemini.contains("skip_thought_signature_validator"),
        "a call Gemini did not sign gets the validator-skip value: {to_gemini}"
    );
}

#[tokio::test]
async fn gemini_streams_thoughts_and_gets_its_signatures_back() {
    let (_, cloud, h) = world().await;
    let tools = tools();
    cloud.reply(200, gemini_tool_call());
    let first = h
        .post(
            "/v1/chat/completions",
            json!({"model": "gemini/gemini-x", "messages": user("list the files"), "tools": tools, "stream": true}),
        )
        .await;
    let reasoning = first.sse_text("reasoning_content");
    assert!(reasoning.contains("Provider: gemini"), "{reasoning}");
    assert!(reasoning.contains("Model: gemini-x"), "{reasoning}");
    assert!(reasoning.ends_with("Hmm"), "{reasoning}");
    let call = first
        .sse()
        .iter()
        .find_map(|c| c["choices"][0]["delta"]["tool_calls"].get(0).cloned())
        .expect("test setup failed");
    assert!(
        first
            .sse()
            .iter()
            .any(|c| c["choices"][0]["finish_reason"] == "tool_calls")
    );

    cloud.reply(200, gemini_text("There is a.rs."));
    let second = h
        .post(
            "/v1/chat/completions",
            json!({"model": "gemini/gemini-x", "messages": after_tool(&call), "tools": tools}),
        )
        .await;
    assert_eq!(
        second.json()["choices"][0]["message"]["content"],
        "There is a.rs."
    );
    let calls = cloud.calls("/v1beta");
    assert_eq!(
        calls[0].uri,
        "/v1beta/models/gemini-x:streamGenerateContent?alt=sse"
    );
    assert_eq!(calls[0].headers["x-goog-api-key"], "gemini-key");
    assert_eq!(
        calls[0].body["generationConfig"]["thinkingConfig"],
        json!({"includeThoughts": true, "thinkingLevel": "low"})
    );
    assert_eq!(
        calls[1].body["contents"][1],
        json!({"role": "model", "parts": [
            {"text": "Hmm", "thought": true},
            {"functionCall": {"name": "ls", "args": {}}, "thoughtSignature": "GSIG"}
        ]})
    );
    let s = h.get("/v1/router/status").await.json();
    assert_eq!(
        s["provider_artifacts"]["prompt_cache_tokens"]["gemini"],
        json!({"read": 700, "written": 0})
    );
}

#[tokio::test]
async fn an_overloaded_claude_is_retried_once_and_the_retry_answers() {
    let cloud = spawn_native().await;
    let overloaded =
        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;
    cloud.reply(529, overloaded);
    cloud.reply(200, claude_text("retried answer"));
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let levels = level_profiles(&claude_provider(&cloud.url), CLAUDE_STAGE);
    let h = start(&native_config_with_levels(
        &local.url, &cloud.url, &cloud.url, &levels,
    ))
    .await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(
        r.status, 200,
        "an overloaded claude is retried once, and the retry answers: {}",
        r.body
    );
    assert_eq!(
        cloud.calls("/v1/messages").len(),
        2,
        "an overloaded claude is called once, then retried once: {}",
        r.body
    );
}

#[tokio::test]
async fn an_overloaded_claude_that_fails_again_is_reported_as_upstream_error() {
    let cloud = spawn_native().await;
    let overloaded =
        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;
    // The auto walk and the cycle walk each try the only candidate, and each try retries it once.
    for _ in 0..4 {
        cloud.reply(529, overloaded);
    }
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let levels = level_profiles(&claude_provider(&cloud.url), CLAUDE_STAGE);
    let h = start(&native_config_with_levels(
        &local.url, &cloud.url, &cloud.url, &levels,
    ))
    .await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(
        r.status, 502,
        "an overloaded claude with no other candidate is an upstream error: {}",
        r.body
    );
    assert!(r.body.contains("upstream_error"), "{}", r.body);
}

#[tokio::test]
async fn an_out_of_quota_claude_is_a_429_when_it_is_the_only_candidate() {
    let cloud = spawn_native().await;
    let quota = r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#;
    // The auto walk and the cycle walk each try the only candidate once.
    cloud.reply(429, quota);
    cloud.reply(429, quota);
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let levels = level_profiles(&claude_provider(&cloud.url), CLAUDE_STAGE);
    let h = start(&native_config_with_levels(
        &local.url, &cloud.url, &cloud.url, &levels,
    ))
    .await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 429, "{}", r.body);
    assert!(r.body.contains("rate_limit_exceeded"), "{}", r.body);
}

#[tokio::test]
async fn a_quota_exhausted_cloud_candidate_does_not_block_a_lan_answer() {
    let cloud = spawn_native().await;
    cloud.reply(
        429,
        r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#,
    );
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let providers = format!(
        "{}{}",
        claude_provider(&cloud.url),
        lan_provider(&local.url)
    );
    let levels = level_profiles(&providers, &format!("{CLAUDE_STAGE}{}", lan_stage()));
    let h = start(&native_config_with_levels(
        &local.url, &cloud.url, &cloud.url, &levels,
    ))
    .await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "local", "{}", r.body);
}

#[tokio::test]
async fn streams_that_stop_early_are_errors() {
    let (_, cloud, h) = world().await;
    cloud.reply(
        200,
        sse(&[
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "half"}}),
        ]),
    );
    let r = h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    assert_eq!(r.status, 502, "{}", r.body);
    assert!(r.body.contains("before message_stop"), "{}", r.body);

    cloud.reply(
        200,
        sse(&[json!({"candidates": [{"content": {"parts": [{"text": "half"}]}}]})]),
    );
    let unfinished = h.chat("gemini/gemini-x", user("hi"), false).await;
    assert_eq!(unfinished.status, 502, "{}", unfinished.body);
    assert!(
        unfinished.body.contains("without a finish reason"),
        "{}",
        unfinished.body
    );
}

#[tokio::test]
async fn auto_cloud_answers_from_a_lan_provider_when_the_cloud_candidate_is_unreachable() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let dead = dead_url().await;
    let providers = format!("{}{}", claude_provider(&dead), lan_provider(&local.url));
    let levels = level_profiles(&providers, &format!("{CLAUDE_STAGE}{}", lan_stage()));
    let h = start(&native_config_with_levels(
        &local.url, &dead, &dead, &levels,
    ))
    .await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(
        r.status, 200,
        "the walk degrades to the LAN provider: {}",
        r.body
    );
    assert_eq!(r.header("x-ai-router-tier"), "local", "{}", r.body);
}
