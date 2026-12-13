//! End-to-end tests: the whole router against mock Ollama and OpenAI-compatible servers.

use crate::support as common;

use common::*;
use serde_json::{Value, json};

/// A `[[provider.definition]]` for an OpenAI-compatible mock. Mock `base_url`s already end in `/v1`.
fn compat_provider(name: &str, base_url: &str, model: &str) -> String {
    format!(
        "\n[[provider.definition]]\nname = \"{name}\"\nenabled = true\nbackend = \"openai_compat\"\nbase_url = \"{base_url}\"\napi_key = \"test-key\"\nmodels = [{{ id = \"{model}\", support_image = true }}]\n"
    )
}

fn ollama_provider(name: &str, host: &str, models: &[&str]) -> String {
    let ids: Vec<String> = models
        .iter()
        .map(|model| format!("{{ id = \"{model}\" }}"))
        .collect();
    format!(
        "\n[[provider.definition]]\nname = \"{name}\"\nenabled = true\nbackend = \"ollama\"\nhosts = [\"{host}\"]\nnum_ctx = 32768\nmodels = [{}]\n",
        ids.join(", ")
    )
}

/// The `standard`, `extra` and `max` profiles, each holding the same `(provider, model)`
/// stages. Stuck escalation can move a request up a level, so every level needs the pool.
fn pool(stages: &[(&str, &str)]) -> String {
    let mut levels = String::new();
    for level in ["standard", "medium", "extra", "max"] {
        levels.push_str(&format!("\n[[profiles]]\nname = \"{level}\"\n"));
        for (i, (provider, model)) in stages.iter().enumerate() {
            levels.push_str(&format!(
                "\n  [[profiles.stages]]\n  name = \"{level}-{i}\"\n  provider = \"{provider}\"\n  model = \"{model}\"\n  prompt = \"draft\"\n"
            ));
        }
    }
    levels
}

/// The `x-ai-router-backend` of a pool OpenAI-compatible provider: its base URL without the scheme.
fn compat_backend(mock: &Mock) -> &str {
    mock.url.trim_start_matches("http://")
}

async fn start_pool(
    local: &str,
    remote: &str,
    cloud: &str,
    gemini: &str,
    stages: &[(&str, &str)],
    providers: &str,
) -> Harness {
    start(&config_with_levels(
        local,
        remote,
        cloud,
        gemini,
        &pool(stages),
        providers,
    ))
    .await
}

fn user(t: &str) -> Value {
    json!([{"role": "user", "content": t}])
}

struct World {
    local: Mock,
    remote: Mock,
    cloud: Mock,
    gem: Mock,
    h: Harness,
}

async fn world(extra: &str) -> World {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let cloud = spawn_compat().await;
    let gem = spawn_compat().await;
    let providers = format!(
        "{}{}{extra}",
        ollama_provider("local_pool", &local.url, &[QWEN]),
        ollama_provider("remote_pool", &remote.url, &[QWEN])
    );
    let h = start_pool(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &[("local_pool", QWEN), ("remote_pool", QWEN)],
        &providers,
    )
    .await;
    World {
        local,
        remote,
        cloud,
        gem,
        h,
    }
}

#[tokio::test]
async fn cycle_retries_a_failed_model_on_each_ring_turn_until_it_recovers() {
    let (luna, haiku) = (spawn_compat().await, spawn_compat().await);
    luna.set(|behavior| {
        behavior
            .model_errors
            .insert("gpt-6-luna".into(), (503, "temporarily unavailable".into()));
    });
    let providers = format!(
        "{}{}",
        compat_provider("luna", &luna.url, "gpt-6-luna"),
        compat_provider("haiku", &haiku.url, "claude-haiku-5-5")
    );
    let levels = pool(&[("luna", "gpt-6-luna"), ("haiku", "claude-haiku-5-5")]);
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let gem = spawn_compat().await;
    let h = start(&config_with_levels(
        &local.url,
        &remote.url,
        &luna.url,
        &gem.url,
        &levels,
        &providers,
    ))
    .await;

    // The ring resumes after the model that served: while Luna fails, Haiku answers and
    // the next prompt wraps back to Luna, which is retried on every prompt until it recovers.
    let first = h.chat("cycle", user("fix the build"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert_eq!(
        first.json()["model"],
        "claude-haiku-5-5",
        "Luna fails, so Haiku answers the first prompt"
    );
    // A 503 is retried once on the same model, so each Luna attempt is two calls.
    assert_eq!(
        luna.count("/v1/chat/completions"),
        2,
        "Luna should be tried first, with one immediate retry"
    );

    let second = h.chat("cycle", user("fix the build"), false).await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert_eq!(
        second.json()["model"],
        "claude-haiku-5-5",
        "the ring wraps to Luna, which fails again, so Haiku answers the second prompt"
    );
    assert_eq!(
        luna.count("/v1/chat/completions"),
        4,
        "Luna is retried on the prompt after Haiku served"
    );

    let third = h.chat("cycle", user("fix the build"), false).await;
    assert_eq!(third.status, 200, "{}", third.body);
    assert_eq!(
        third.json()["model"],
        "claude-haiku-5-5",
        "Luna fails a third time, so Haiku answers"
    );
    assert_eq!(
        luna.count("/v1/chat/completions"),
        6,
        "Luna is retried on every prompt while Haiku keeps serving"
    );

    luna.set(|behavior| behavior.model_errors.clear());
    let fourth = h.chat("cycle", user("fix the build"), false).await;
    assert_eq!(fourth.status, 200, "{}", fourth.body);
    assert_eq!(
        fourth.json()["model"],
        "gpt-6-luna",
        "the recovered model should answer as soon as the ring returns to it"
    );
    assert_eq!(
        luna.count("/v1/chat/completions"),
        7,
        "the recovered Luna answers once without a retry"
    );

    let fifth = h.chat("cycle", user("fix the build"), false).await;
    assert_eq!(fifth.status, 200, "{}", fifth.body);
    assert_eq!(
        fifth.json()["model"],
        "claude-haiku-5-5",
        "the prompt after Luna served goes to Haiku"
    );
    assert_eq!(
        haiku.count("/v1/chat/completions"),
        4,
        "Haiku answers every prompt except the fourth"
    );
}

#[tokio::test]
async fn model_retries_set_the_in_place_retry_count_for_a_busy_model() {
    let (luna, haiku) = (spawn_compat().await, spawn_compat().await);
    luna.set(|behavior| {
        behavior
            .model_errors
            .insert("gpt-6-luna".into(), (503, "temporarily unavailable".into()));
    });
    let providers = format!(
        "{}{}\n[global]\nmodel_retries = {{ \"luna.gpt-6-luna\" = 3 }}\n",
        compat_provider("luna", &luna.url, "gpt-6-luna"),
        compat_provider("haiku", &haiku.url, "claude-haiku-5-5")
    );
    let levels = pool(&[("luna", "gpt-6-luna"), ("haiku", "claude-haiku-5-5")]);
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let gem = spawn_compat().await;
    let h = start(&config_with_levels(
        &local.url,
        &remote.url,
        &luna.url,
        &gem.url,
        &levels,
        &providers,
    ))
    .await;

    let first = h.chat("cycle", user("first"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert_eq!(
        first.json()["model"],
        "claude-haiku-5-5",
        "Luna's slot fails after its retries, so Haiku answers"
    );
    assert_eq!(
        luna.count("/v1/chat/completions"),
        4,
        "Luna should get one call plus the three configured retries"
    );
}

#[tokio::test]
async fn cycle_rotates_on_every_request_including_tool_follow_ups() {
    let models = ["first:latest", "second:latest", "third:latest"];
    let local = spawn_ollama(&models, &models).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let levels = pool(&[
        ("local_pool", "first:latest"),
        ("local_pool", "second:latest"),
        ("local_pool", "third:latest"),
    ]);
    let providers = ollama_provider("local_pool", &local.url, &models);
    let harness = start(&config_with_levels(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &levels,
        &providers,
    ))
    .await;
    local.set(|behavior| {
        behavior.reply = Reply::ToolCall {
            name: "ls".into(),
            args: json!({}),
        };
    });
    let request = |messages: &Value| json!({"model": "cycle", "stream": false, "tools": tools(), "messages": messages});
    let first = harness
        .post("/v1/chat/completions", request(&user("list the files")))
        .await;
    assert_eq!(
        first.status, 200,
        "the first model should start the tool exchange: {}",
        first.body
    );
    assert_eq!(first.json()["model"], "first:latest");
    let first_call = first.json()["choices"][0]["message"]["tool_calls"][0].clone();
    let history = json!([
        {"role": "user", "content": "list the files"},
        {"role": "assistant", "content": null, "tool_calls": [first_call]},
        {"role": "tool", "tool_call_id": first_call["id"], "content": "a.txt b.txt"}
    ]);
    local.set(|behavior| behavior.reply = Reply::Text("two files".into()));
    let second = harness
        .post("/v1/chat/completions", request(&history))
        .await;
    assert_eq!(
        second.status, 200,
        "the tool follow-up should continue the exchange: {}",
        second.body
    );
    assert_eq!(
        second.json()["model"],
        "second:latest",
        "a tool follow-up must claim the next scheduled model"
    );
    let mut repeated = history
        .as_array()
        .expect("history should be an array")
        .clone();
    repeated.extend([
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "repeat-call", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]}),
        json!({"role": "tool", "tool_call_id": "repeat-call", "content": "a.txt b.txt"}),
    ]);
    let repeated_messages = Value::Array(repeated);
    let third = harness
        .post("/v1/chat/completions", request(&repeated_messages))
        .await;
    assert_eq!(
        third.status, 200,
        "the repeated tool loop should be served: {}",
        third.body
    );
    assert_eq!(
        third.json()["model"],
        "third:latest",
        "a repeated tool loop must claim the next scheduled model"
    );
    let next_prompt = harness
        .post(
            "/v1/chat/completions",
            request(&user("list the files again")),
        )
        .await;
    assert_eq!(
        next_prompt.status, 200,
        "the next prompt should be served: {}",
        next_prompt.body
    );
    assert_eq!(
        next_prompt.json()["model"],
        "first:latest",
        "a new prompt must wrap after the tool follow-ups consumed their slots"
    );
    let attempted: Vec<_> = local
        .seen("/api/chat")
        .into_iter()
        .map(|body| body["model"].clone())
        .collect();
    assert_eq!(
        attempted,
        [
            "first:latest",
            "second:latest",
            "third:latest",
            "first:latest"
        ],
        "each HTTP request must call exactly its next scheduled model, including tool follow-ups"
    );
}

#[tokio::test]
async fn a_turn_that_writes_code_gets_the_coding_rules_on_a_pinned_model() {
    let w = world("").await;
    let history = json!([
        {"role": "user", "content": "make it so"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "rt_w1", "type": "function",
            "function": {"name": "edit_file", "arguments": "{\"path\":\"src/lib.rs\"}"}}]},
        {"role": "tool", "tool_call_id": "rt_w1", "content": "edited"}
    ]);
    let r = w
        .h
        .post(
            "/v1/chat/completions",
            json!({"model": format!("local/{QWEN}"), "stream": false, "tools": tools(), "messages": history}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    let sent = w
        .local
        .seen("/api/chat")
        .pop()
        .expect("the pinned model should be called");
    let systems: Vec<&str> = sent["messages"]
        .as_array()
        .expect("the backend request should carry messages")
        .iter()
        .filter(|m| m["role"] == "system")
        .filter_map(|m| m["content"].as_str())
        .collect();
    assert!(
        systems.iter().any(|s| s.starts_with("# Generic rules")),
        "a turn that edited a file should carry the generic rules: {systems:?}"
    );
    assert!(
        systems.iter().any(|s| s.starts_with("# Rust rules")),
        "editing src/lib.rs should add the Rust rules: {systems:?}"
    );
}

#[tokio::test]
async fn pinned_local_model_streams_openai_chunks() {
    let w = world("").await;
    w.local.set(|b| b.thinking = Some("pondering".into()));
    let r =
        w.h.chat(&format!("local/{QWEN}"), user("rename this variable"), true)
            .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.streamed_answer(), format!("reply from {QWEN}"));
    let thinking = r.sse_text("reasoning_content");
    assert!(thinking.contains(" ("));
    assert!(thinking.contains("Provider: ollama@"), "{thinking}");
    assert!(thinking.contains(&format!("Model: {QWEN}")), "{thinking}");
    assert!(!thinking.contains("pondering"));
    assert!(
        r.sse()
            .iter()
            .any(|c| c["choices"][0]["finish_reason"] == "stop")
    );
    assert!(r.body.trim_end().ends_with("data: [DONE]"), "{}", r.body);
    // SSE headers are flushed before the backend is selected so slow model
    // startup cannot leave the HTTP request idle.
    assert_eq!(r.header("x-ai-router-tier"), "pending");
    assert_eq!(r.header("x-ai-router-backend"), "routing");
    assert_eq!(w.local.seen("/api/chat")[0]["options"]["num_ctx"], 32768);
    assert_eq!(
        w.remote.count("/api/chat") + w.cloud.count("/v1/chat/completions"),
        0
    );
}

#[tokio::test]
async fn a_mid_stream_backend_error_closes_with_a_completion_chunk() {
    let w = world("").await;
    w.cloud.set(|b| {
        b.raw = Some(
            concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
                "data: {malformed}\n\n"
            )
            .into(),
        );
    });
    let r = w.h.chat("cloud/claude-haiku-5-5", user("hi"), true).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let chunks = r.sse();
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["delta"]["content"] == "partial")
    );
    assert!(chunks.iter().any(|c| {
        c["choices"][0]["delta"]["content"]
            .as_str()
            .is_some_and(|text| text.contains("ai-router error"))
    }));
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["finish_reason"] == "stop")
    );
    assert!(r.body.trim_end().ends_with("data: [DONE]"), "{}", r.body);
}

#[tokio::test]
async fn non_streaming_response_is_a_normal_completion() {
    let w = world("").await;
    let r = w.h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    let v = r.json();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(r.answer(), format!("reply from {QWEN}"));
    assert_eq!(v["usage"]["total_tokens"], 10);
}

#[tokio::test]
async fn auto_can_select_remote_when_local_is_down() {
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &dead_url().await,
        &remote.url,
        &cloud.url,
        &gem.url,
        "",
    ))
    .await;
    let r = h.chat("auto:local", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-tier"), "remote");
}

#[tokio::test]
async fn image_requests_skip_ollama_without_vision_and_use_an_allowed_cloud_model() {
    let local = spawn_ollama_with_vision(&[QWEN], &[QWEN], &[QWEN], &[]).await;
    let remote = spawn_ollama_with_vision(&[QWEN], &[QWEN], &[QWEN], &[]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let providers = format!(
        "{}{}",
        ollama_provider("local_pool", &local.url, &[QWEN]),
        compat_provider("cloud_a", &cloud.url, "claude-haiku-5-5")
    );
    let h = start_pool(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &[("local_pool", QWEN), ("cloud_a", "claude-haiku-5-5")],
        &providers,
    )
    .await;
    let request = json!([{
        "role": "user",
        "content": [
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]
    }]);
    let r = h.chat("auto", request, false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-backend"), compat_backend(&cloud));
    assert_eq!(local.count("/api/chat") + remote.count("/api/chat"), 0);
    assert_eq!(cloud.count("/v1/chat/completions"), 1);
    assert!(
        cloud.seen("/v1/chat/completions")[0]
            .to_string()
            .contains("AAAA")
    );
}

#[tokio::test]
async fn oversized_prompt_skips_lan_tiers_by_hard_rule() {
    let (local, remote, cloud, gem) = (
        spawn_ollama(&[QWEN], &[QWEN]).await,
        spawn_ollama(&[QWEN], &[QWEN]).await,
        spawn_compat().await,
        spawn_compat().await,
    );
    let providers = format!(
        "{}{}{}",
        ollama_provider("local_pool", &local.url, &[QWEN]),
        ollama_provider("remote_pool", &remote.url, &[QWEN]),
        compat_provider("cloud_a", &cloud.url, "claude-haiku-5-5")
    );
    let h = start_pool(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &[
            ("local_pool", QWEN),
            ("remote_pool", QWEN),
            ("cloud_a", "claude-haiku-5-5"),
        ],
        &providers,
    )
    .await;
    let big = "x ".repeat(70_000); // ~35k tokens > num_ctx 32768
    // Cycle starts at the local pool model, so the LAN hard rule is what skips it.
    let r = h.chat("cycle", user(&big), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-backend"), compat_backend(&cloud));

    assert_eq!(
        local.count("/api/chat") + remote.count("/api/chat"),
        0,
        "an oversized prompt must not reach a LAN model"
    );
}

#[tokio::test]
async fn openai_cloud_primary_falls_back_to_the_configured_anthropic_model() {
    let (openai, anthropic) = (spawn_compat().await, spawn_compat().await);
    openai.set(|b| b.status = Some(503));
    let providers = format!(
        "{}{}",
        compat_provider("openai_pool", &openai.url, "gpt-6-luna"),
        compat_provider("anthropic_pool", &anthropic.url, "claude-haiku-5-5")
    );
    let h = start_pool(
        &dead_url().await,
        &dead_url().await,
        &dead_url().await,
        &dead_url().await,
        &[
            ("openai_pool", "gpt-6-luna"),
            ("anthropic_pool", "claude-haiku-5-5"),
        ],
        &providers,
    )
    .await;
    // Cycle starts at the OpenAI model, which is unavailable, so the Anthropic model answers.
    let r = h.chat("cycle", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.answer(), "reply from claude-haiku-5-5");
    // A 503 from a cloud model is retried once on the same model, so it is hit twice.
    assert_eq!(
        openai.count("/v1/chat/completions"),
        2,
        "the OpenAI model should be tried once and retried once after its 503"
    );
    assert_eq!(
        anthropic.count("/v1/chat/completions"),
        1,
        "the Anthropic model should answer once"
    );
}

#[tokio::test]
async fn cycle_retries_a_rate_limited_provider_when_the_ring_wraps_to_it() {
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    cloud.set(|b| {
        b.status = Some(429);
        b.error_body = r#"{"type":"error","error":{"type":"rate_limit_error","message":"usage limit reached"}}"#.into();
    });
    let providers = format!(
        "{}{}",
        compat_provider("cloud_a", &cloud.url, "claude-haiku-5-5"),
        compat_provider("gem", &gem.url, "gemini-flash-latest")
    );
    let h = start_pool(
        &dead_url().await,
        &dead_url().await,
        &cloud.url,
        &gem.url,
        &[
            ("cloud_a", "claude-haiku-5-5"),
            ("gem", "gemini-flash-latest"),
        ],
        &providers,
    )
    .await;

    // cloud_a is rate limited, so gem answers every prompt; since the ring resumes after
    // the model that served, each prompt wraps back to cloud_a and tries it again.
    let first = h.chat("cycle", user("hi"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert_eq!(first.header("x-ai-router-backend"), compat_backend(&gem));
    assert_eq!(
        cloud.count("/v1/chat/completions"),
        1,
        "a 429 is not retried in place"
    );
    let second = h.chat("cycle", user("again"), false).await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert_eq!(second.header("x-ai-router-backend"), compat_backend(&gem));
    assert_eq!(
        cloud.count("/v1/chat/completions"),
        2,
        "the ring wraps to the rate-limited provider on the prompt after gem served"
    );
    let third = h.chat("cycle", user("third"), false).await;
    assert_eq!(third.status, 200, "{}", third.body);
    assert_eq!(third.header("x-ai-router-backend"), compat_backend(&gem));
    assert_eq!(
        cloud.count("/v1/chat/completions"),
        3,
        "an enabled provider must be tried on every ring turn even after a rate limit"
    );
    assert_eq!(gem.count("/v1/chat/completions"), 3);
}

#[tokio::test]
async fn a_rate_limited_cloud_is_replaced_by_one_of_the_fallbacks() {
    let (cloud, openai, gemini) = (
        spawn_compat().await,
        spawn_compat().await,
        spawn_compat().await,
    );
    cloud.set(|b| {
        b.status = Some(429);
        b.error_body = r#"{"type":"error","error":{"type":"rate_limit_error","message":"usage limit reached"}}"#.into();
    });
    let providers = format!(
        "{}{}{}",
        compat_provider("cloud_a", &cloud.url, "claude-haiku-5-5"),
        compat_provider("openai_pool", &openai.url, "gpt-6-luna"),
        compat_provider("gem", &gemini.url, "gemini-flash-latest")
    );
    let h = start_pool(
        &dead_url().await,
        &dead_url().await,
        &cloud.url,
        &gemini.url,
        &[
            ("cloud_a", "claude-haiku-5-5"),
            ("openai_pool", "gpt-6-luna"),
            ("gem", "gemini-flash-latest"),
        ],
        &providers,
    )
    .await;

    // The fallback order is weighted at random, so either fallback may answer.
    let response = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        openai.count("/v1/chat/completions") + gemini.count("/v1/chat/completions"),
        1,
        "exactly one fallback should answer the rate-limited request"
    );
}

#[tokio::test]
async fn unsupported_parameter_rejection_uses_a_configured_fallback() {
    let (cloud, openai, gemini) = (
        spawn_compat().await,
        spawn_compat().await,
        spawn_compat().await,
    );
    cloud.set(|b| {
        b.status = Some(400);
        b.error_body = r#"{"error":{"message":"Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."}}"#.into();
    });
    let providers = format!(
        "{}{}{}",
        compat_provider("cloud_a", &cloud.url, "claude-haiku-5-5"),
        compat_provider("openai_pool", &openai.url, "gpt-6-luna"),
        compat_provider("gem", &gemini.url, "gemini-flash-latest")
    );
    let h = start_pool(
        &dead_url().await,
        &dead_url().await,
        &cloud.url,
        &gemini.url,
        &[
            ("cloud_a", "claude-haiku-5-5"),
            ("openai_pool", "gpt-6-luna"),
            ("gem", "gemini-flash-latest"),
        ],
        &providers,
    )
    .await;

    // Cycle starts at cloud_a, which rejects the parameter, so the next model answers.
    let response = h.chat("cycle", user("hi"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.header("x-ai-router-backend"),
        compat_backend(&openai)
    );
    assert_eq!(
        openai.seen("/v1/chat/completions")[0]["model"],
        "gpt-6-luna"
    );
    assert_eq!(openai.count("/v1/chat/completions"), 1);
    assert_eq!(gemini.count("/v1/chat/completions"), 0);
    assert_eq!(cloud.count("/v1/chat/completions"), 1);
}

#[tokio::test]
async fn a_failed_cloud_fallback_still_uses_an_available_provider() {
    let (cloud_a, cloud_b, gem) = (
        spawn_compat().await,
        spawn_compat().await,
        spawn_compat().await,
    );
    cloud_a.set(|b| {
        b.status = Some(429);
        b.error_body = r#"{"type":"error","error":{"type":"rate_limit_error","message":"usage limit reached"}}"#.into();
    });
    cloud_b.set(|b| {
        b.status = Some(503);
        b.error_body = r#"{"error":{"message":"unavailable"}}"#.into();
    });
    let providers = format!(
        "{}{}{}",
        compat_provider("cloud_a", &cloud_a.url, "claude-haiku-5-5"),
        compat_provider("cloud_b", &cloud_b.url, "gpt-6-luna"),
        compat_provider("gem", &gem.url, "gemini-flash-latest")
    );
    let h = start_pool(
        &dead_url().await,
        &dead_url().await,
        &cloud_a.url,
        &gem.url,
        &[
            ("cloud_a", "claude-haiku-5-5"),
            ("cloud_b", "gpt-6-luna"),
            ("gem", "gemini-flash-latest"),
        ],
        &providers,
    )
    .await;

    // Cycle starts at cloud_a, then cloud_b, then gem: both failures must be walked past.
    let response = h.chat("cycle", user("hi"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.header("x-ai-router-backend"), compat_backend(&gem));
    assert_eq!(
        cloud_a.count("/v1/chat/completions"),
        1,
        "cloud_a should be tried once"
    );
    // A 503 from a cloud model is retried once on the same model, so it is hit twice.
    assert_eq!(
        cloud_b.count("/v1/chat/completions"),
        2,
        "cloud_b should be tried once and retried once after its 503"
    );
    assert_eq!(
        gem.count("/v1/chat/completions"),
        1,
        "gem should answer once"
    );
}

#[tokio::test]
async fn anthropic_offline_goes_to_gemini() {
    let gem = spawn_compat().await;
    let dead = format!("{}/v1", dead_url().await);
    let providers = format!(
        "{}{}",
        compat_provider("cloud_a", &dead, "claude-haiku-5-5"),
        compat_provider("gem", &gem.url, "gemini-flash-latest")
    );
    let h = start_pool(
        &dead_url().await,
        &dead_url().await,
        &dead,
        &gem.url,
        &[
            ("cloud_a", "claude-haiku-5-5"),
            ("gem", "gemini-flash-latest"),
        ],
        &providers,
    )
    .await;
    // Cycle starts at the offline cloud_a, so the request must move on to gem.
    let r = h.chat("cycle", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        r.header("x-ai-router-backend"),
        compat_backend(&gem),
        "{}",
        r.body
    );
}

#[tokio::test]
async fn anthropic_and_gemini_offline_degrade_to_the_lan() {
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (dead_a, dead_g) = (
        format!("{}/v1", dead_url().await),
        format!("{}/v1", dead_url().await),
    );
    let providers = format!(
        "{}{}{}",
        compat_provider("cloud_a", &dead_a, "claude-haiku-5-5"),
        compat_provider("gem", &dead_g, "gemini-flash-latest"),
        ollama_provider("remote_pool", &remote.url, &[QWEN])
    );
    let h = start_pool(
        &dead_url().await,
        &remote.url,
        &dead_a,
        &dead_g,
        &[
            ("cloud_a", "claude-haiku-5-5"),
            ("gem", "gemini-flash-latest"),
            ("remote_pool", QWEN),
        ],
        &providers,
    )
    .await;
    let r = h.chat("auto:cloud", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        remote.count("/api/chat"),
        1,
        "the LAN model should answer once both cloud providers are offline"
    );
}

#[tokio::test]
async fn a_request_anthropic_rejection_falls_back_to_the_next_provider() {
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    cloud.set(|b| {
        b.status = Some(400);
        b.error_body = r#"{"type":"error","error":{"type":"invalid_request_error","message":"tools.0: bad schema"}}"#.into();
    });
    let providers = format!(
        "{}{}",
        compat_provider("cloud_a", &cloud.url, "claude-haiku-5-5"),
        compat_provider("gem", &gem.url, "gemini-flash-latest")
    );
    // Cycle starts at cloud_a, which rejects the request, so gem must answer.
    let h = start_pool(
        &dead_url().await,
        &dead_url().await,
        &cloud.url,
        &gem.url,
        &[
            ("cloud_a", "claude-haiku-5-5"),
            ("gem", "gemini-flash-latest"),
        ],
        &providers,
    )
    .await;
    let r = h.chat("cycle", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        gem.count("/v1/chat/completions"),
        1,
        "gem should answer after cloud_a rejects the request"
    );
}

#[tokio::test]
async fn gemini_is_never_used_while_anthropic_is_healthy() {
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let providers = format!(
        "{}{}",
        compat_provider("cloud_a", &cloud.url, "claude-haiku-5-5"),
        compat_provider("gem", &gem.url, "gemini-flash-latest")
    );
    // Cycle's first request starts at the first model of the pool, so the healthy cloud
    // model answers before gem is reached.
    let h = start_pool(
        &dead_url().await,
        &dead_url().await,
        &cloud.url,
        &gem.url,
        &[
            ("cloud_a", "claude-haiku-5-5"),
            ("gem", "gemini-flash-latest"),
        ],
        &providers,
    )
    .await;
    let r = h.chat("cycle", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        r.header("x-ai-router-backend"),
        compat_backend(&cloud),
        "the healthy cloud model should answer"
    );
    assert_eq!(
        gem.count("/v1/chat/completions"),
        0,
        "gemini should not be used while the cloud model is healthy"
    );
}

#[tokio::test]
async fn a_history_with_model_bound_artifacts_is_replayable_on_every_backend() {
    let w = world("").await;
    for model in [
        "cloud/claude-haiku-5-5",
        "gemini/gemini-flash-latest",
        &format!("local/{QWEN}"),
        &format!("remote/{QWEN}"),
    ] {
        let r = w.h.chat(model, messy_history(), false).await;
        assert_eq!(r.status, 200, "{model}: {}", r.body);
    }
    for (name, body) in [
        ("anthropic", w.cloud.seen("/v1/chat/completions").remove(0)),
        ("gemini", w.gem.seen("/v1/chat/completions").remove(0)),
        ("local", w.local.seen("/api/chat").remove(0)),
        ("remote", w.remote.seen("/api/chat").remove(0)),
    ] {
        // Gemini's own marker for calls it did not sign is deliberate (see
        // `render::sign_tool_calls_for_gemini`); any other signature is a leak.
        const MARKER: &str = r#""extra_content":{"google":{"thought_signature":"skip_thought_signature_validator"}}"#;
        let raw = body.to_string();
        assert_eq!(raw.contains(MARKER), name == "gemini", "{name}: {raw}");
        let s = raw.replace(MARKER, "");
        for forbidden in [
            "reasoning",
            "signature",
            "thinking",
            "toolu_",
            "call_unknown",
        ] {
            assert!(
                !s.contains(forbidden),
                "{name}: `{forbidden}` leaked into {s}"
            );
        }
        assert!(
            s.contains("rt_"),
            "{name}: tool ids must be router ids: {s}"
        );
    }
    let a = w.cloud.seen("/v1/chat/completions").remove(0);
    assert_eq!(a["messages"][0]["role"], "system");
    assert_eq!(a["max_tokens"], 8192);
    let roles: Vec<&str> = a["messages"]
        .as_array()
        .expect("test setup failed")
        .iter()
        .map(|m| m["role"].as_str().expect("test setup failed"))
        .collect();
    assert_eq!(roles.last(), Some(&"user"));
    for w2 in roles[1..].windows(2) {
        assert!(
            !(w2[0] == w2[1] && w2[0] != "tool"),
            "consecutive {} turns in {roles:?}",
            w2[0]
        );
    }
    let l = w.local.seen("/api/chat").remove(0);
    assert_eq!(l["messages"][1]["images"][0], "AAAA");
    assert!(
        l["messages"]
            .as_array()
            .expect("test setup failed")
            .iter()
            .any(|m| m["tool_name"] == "read_file")
    );
}

#[tokio::test]
async fn tool_loop_is_sticky_and_a_forced_switch_is_textualized() {
    let w = world("").await;
    w.local.set(|b| {
        b.reply = Reply::ToolCall {
            name: "ls".into(),
            args: json!({}),
        }
    });
    let first = w
        .h
        .post("/v1/chat/completions", json!({"model": format!("local/{QWEN}"), "stream": false, "tools": tools(), "messages": user("list the files")}))
        .await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert_eq!(first.header("x-ai-router-tier"), "local");
    let call = first.json()["choices"][0]["message"]["tool_calls"][0].clone();
    let id = call["id"].as_str().expect("test setup failed").to_owned();
    assert!(id.starts_with("rt_"), "{id}");

    let history = json!([
        {"role": "user", "content": "list the files"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": id, "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": id, "content": "a.txt b.txt"}
    ]);
    let body =
        |m: &Value| json!({"model": "auto", "stream": false, "tools": tools(), "messages": m});

    w.local.set(|b| b.reply = Reply::Text("two files".into()));
    let second = w.h.post("/v1/chat/completions", body(&history)).await;
    assert_eq!(
        second.header("x-ai-router-tier"),
        "local",
        "{}",
        second.header("x-ai-router-reason")
    );
    assert!(second.header("x-ai-router-reason").contains("sticky"));
    let sent = w.local.seen("/api/chat").pop().expect("test setup failed");
    assert!(
        sent["messages"]
            .as_array()
            .expect("test setup failed")
            .iter()
            .any(|m| m["role"] == "tool")
    );
    assert_eq!(w.remote.count("/api/chat"), 0);

    // local dies in the middle of the loop: the remote gets the exchange as text
    w.local.set(|b| {
        b.status = Some(500);
        b.error_body = r#"{"error":"boom"}"#.into();
    });
    let third = w.h.post("/v1/chat/completions", body(&history)).await;
    assert_eq!(third.status, 200, "{}", third.body);
    assert!(
        third
            .header("x-ai-router-backend")
            .contains(w.remote.url.trim_start_matches("http://")),
        "the exchange should move to the remote pool model once local fails: {}",
        third.header("x-ai-router-backend")
    );
    let remote_sent = w.remote.seen("/api/chat").pop();
    let cloud_sent = w.cloud.seen("/v1/chat/completions").pop();
    let fallback_sent = remote_sent
        .or(cloud_sent)
        .expect("fallback backend received the request");
    let msgs = fallback_sent["messages"]
        .as_array()
        .expect("test setup failed");
    assert!(
        msgs.iter()
            .all(|m| m["role"] != "tool" && m.get("tool_calls").is_none()),
        "{fallback_sent}"
    );
    let last = msgs.last().expect("test setup failed");
    assert_eq!(last["role"], "user");
    let text = last["content"].as_str().expect("test setup failed");
    assert!(
        text.contains("was called with") && text.contains("a.txt b.txt") && text.contains("ls"),
        "{text}"
    );
}

#[tokio::test]
async fn gemini_gets_the_unsigned_call_marker_and_nobody_else_does() {
    let w = world("").await;
    let history = json!([
        {"role": "user", "content": "list the files"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "toolu_FOREIGN", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "toolu_FOREIGN", "content": "a.txt"}
    ]);
    for model in ["gemini/gemini-flash-latest", "cloud/claude-haiku-5-5"] {
        let r =
            w.h.post(
                "/v1/chat/completions",
                json!({"model": model, "stream": false, "tools": tools(), "messages": history}),
            )
            .await;
        assert_eq!(r.status, 200, "{model}: {}", r.body);
    }

    let call_of = |mock: &Mock| {
        let sent = mock
            .seen("/v1/chat/completions")
            .pop()
            .expect("test setup failed");
        sent["messages"]
            .as_array()
            .expect("test setup failed")
            .iter()
            .find(|m| m.get("tool_calls").is_some())
            .expect("test setup failed")["tool_calls"][0]
            .clone()
    };
    let to_gemini = call_of(&w.gem);
    assert_eq!(
        to_gemini["extra_content"]["google"]["thought_signature"],
        "skip_thought_signature_validator"
    );
    assert!(
        to_gemini["id"]
            .as_str()
            .expect("test setup failed")
            .starts_with("rt_")
    );
    let to_anthropic = call_of(&w.cloud);
    assert!(
        to_anthropic.get("extra_content").is_none(),
        "{to_anthropic}"
    );
}

const RUST_PIPELINE: &str = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "draft"
  tier = "local"
  model = "draft-m"
  prompt = "draft"

  [[profiles.stages]]
  name = "refine"
  tier = "local"
  model = "refine-m"
  prompt = "refine"
  input = "request+previous"

  [[profiles.stages]]
  name = "optimize"
  tier = "local"
  model = "opt-m"
  prompt = "optimize"
  input = "previous"
"#;

async fn pipeline_world(extra: &str) -> (Mock, Harness) {
    let local = spawn_ollama(
        &[
            QWEN,
            "draft-m:latest",
            "refine-m:latest",
            "opt-m:latest",
            "clean-m:latest",
        ],
        &[QWEN],
    )
    .await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    // The level pool is the local QWEN model, so `auto` fallbacks have a model to run.
    let providers = format!(
        "{}{extra}",
        ollama_provider("local_pool", &local.url, &[QWEN])
    );
    let h = start_pool(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &[("local_pool", QWEN)],
        &providers,
    )
    .await;
    (local, h)
}

fn per_model(pairs: &[(&str, &str)]) -> Reply {
    Reply::PerModel(
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
    )
}

const ASK: &str = "Write a function in Rust that adds two numbers";

#[tokio::test]
async fn every_attempted_pipeline_stage_reports_its_time_when_the_profile_fails() {
    let (local, h) = pipeline_world(RUST_PIPELINE).await;
    local.set(|b| {
        b.reply = per_model(&[
            ("draft-m:latest", "DRAFT_CODE"),
            ("opt-m:latest", "FINAL_CODE"),
        ]);
        b.model_errors
            .insert("refine-m:latest".into(), (500, "{}".into()));
    });
    let r = h.chat("auto", user(ASK), true).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let progress = r.sse_text("reasoning_content");
    assert_eq!(progress.matches("▸ stage").count(), 3, "{progress}");
    assert_eq!(progress.matches("done in").count(), 3, "{progress}");
    assert!(
        progress.contains("stage 2/3 refine (refine-m) failed"),
        "{progress}"
    );
    assert!(
        progress.contains("skipping to the next stage"),
        "{progress}"
    );
    assert!(progress.contains("stage 3/3 optimize"), "{progress}");
    assert!(progress.contains("profile rust failed"), "{progress}");
    assert!(progress.contains("switching to auto"), "{progress}");
}

#[tokio::test]
async fn rust_pipeline_chains_stages_and_streams_only_the_last() {
    let (local, h) = pipeline_world(RUST_PIPELINE).await;
    local.set(|b| {
        b.reply = per_model(&[
            ("draft-m:latest", "DRAFT_CODE"),
            ("refine-m:latest", "REFINED_CODE"),
            ("opt-m:latest", "FINAL_CODE"),
        ])
    });
    let r = h.chat("auto", user(ASK), true).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let content = r.sse_text("content");
    assert!(
        content.starts_with("FINAL_CODE\n\nTime: ")
            && content.contains("\nRequest cost estimation: "),
        "intermediate output must not reach the client, only the final stage and its summary: {content}"
    );
    let progress = r.sse_text("reasoning_content");
    assert!(
        progress.contains(")\n▸ stage 1/3 draft (draft-m)"),
        "{progress}"
    );
    assert!(
        progress.contains("stage 1/3 draft (draft-m)")
            && progress.contains("stage 3/3 optimize (opt-m)"),
        "{progress}"
    );
    assert!(!progress.contains("Provider:"), "{progress}");
    assert!(!progress.contains("Model:"), "{progress}");
    assert!(progress.contains("\n\n▸ stage 2/3 refine"), "{progress}");
    assert!(progress.contains("\n\n▸ stage 3/3 optimize"), "{progress}");
    assert_eq!(progress.matches("done in").count(), 2, "{progress}");
    let chunks = r.sse();
    let finish_chunks: Vec<_> = chunks
        .iter()
        .enumerate()
        .filter(|(_, chunk)| !chunk["choices"][0]["finish_reason"].is_null())
        .collect();
    assert_eq!(finish_chunks.len(), 1, "{chunks:?}");
    assert_eq!(finish_chunks[0].0, chunks.len() - 1, "{chunks:?}");
    assert_eq!(finish_chunks[0].1["choices"][0]["finish_reason"], "stop");
    assert_eq!(r.header("x-ai-router-profile"), "rust");
    assert_eq!(r.header("x-ai-router-backend"), "pipeline:rust");

    let sent = local.seen("/api/chat");
    let models: Vec<&str> = sent
        .iter()
        .map(|b| b["model"].as_str().expect("test setup failed"))
        .collect();
    assert_eq!(
        models,
        ["draft-m:latest", "refine-m:latest", "opt-m:latest"]
    );
    let prompt = |i: usize| {
        sent[i]["messages"]
            .as_array()
            .expect("test setup failed")
            .last()
            .expect("test setup failed")["content"]
            .as_str()
            .expect("test setup failed")
            .to_owned()
    };
    assert!(prompt(0).contains(ASK));
    assert!(prompt(1).contains(ASK) && prompt(1).contains("DRAFT_CODE"));
    assert!(
        prompt(2).contains("REFINED_CODE") && !prompt(2).contains(ASK),
        "input = previous must not include the request"
    );
    assert!(sent.iter().all(|b| b.get("tools").is_none()));
}

#[tokio::test]
async fn pipeline_non_streaming_returns_the_last_stage_only() {
    let (local, h) = pipeline_world(RUST_PIPELINE).await;
    local.set(|b| {
        b.reply = per_model(&[
            ("draft-m:latest", "D"),
            ("refine-m:latest", "R"),
            ("opt-m:latest", "FINAL"),
        ])
    });
    let r = h.chat("profile/rust", user("anything"), false).await;
    let content = r.json()["choices"][0]["message"]["content"].clone();
    assert!(
        content
            .as_str()
            .is_some_and(|text| text.starts_with("FINAL\n\nTime: ")
                && text.contains("\nRequest cost estimation: ")),
        "the last stage output and its summary must be returned: {content}"
    );
}

#[tokio::test]
async fn a_chat_question_about_rust_does_not_start_the_pipeline() {
    let (local, h) = pipeline_world(RUST_PIPELINE).await;
    let r = h
        .chat(
            &format!("local/{QWEN}"),
            user("what is a lifetime in Rust?"),
            false,
        )
        .await;
    assert_eq!(r.header("x-ai-router-profile"), "");
    assert_eq!(local.seen("/api/chat")[0]["model"], QWEN);
}

#[tokio::test]
async fn a_cleanup_guard_failure_skips_to_the_next_stage() {
    let extra = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "draft"
  tier = "local"
  model = "draft-m"
  prompt = "draft"
  [[profiles.stages]]
  name = "cleanup"
  tier = "local"
  model = "clean-m"
  prompt = "cleanup"
  input = "previous"
  guard = "code_preserving"
  [[profiles.stages]]
  name = "optimize"
  tier = "local"
  model = "opt-m"
  prompt = "optimize"
  input = "previous"
"#;
    let (local, h) = pipeline_world(extra).await;
    let draft = "```rust\nfn add(a: i32, b: i32) -> i32 { a + b }\n```";
    local.set(|b| {
        b.reply = per_model(&[
            ("draft-m:latest", draft),
            ("clean-m:latest", "x"),
            ("opt-m:latest", "DONE"),
        ])
    });
    let r = h.chat("auto", user(ASK), true).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.body.contains("guard rejected the output"), "{}", r.body);
    assert!(r.body.contains("skipping to the next stage"), "{}", r.body);
    assert!(r.body.contains("DONE"), "{}", r.body);
    assert!(
        local
            .seen("/api/chat")
            .iter()
            .any(|call| call["model"] == "opt-m:latest"),
        "the optimize stage should run after cleanup is skipped"
    );
}

#[tokio::test]
async fn a_failing_final_profile_stage_falls_back_to_auto() {
    let extra = RUST_PIPELINE.replace("model = \"opt-m\"", "model = \"not-pulled\"");
    let (_local, h) = pipeline_world(&extra).await;
    let r = h.chat("auto", user(ASK), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.body.contains("reply from "), "{}", r.body);
    assert!(r.body.contains("profile rust failed"), "{}", r.body);
    assert!(r.body.contains("switching to auto"), "{}", r.body);
    assert!(
        r.body.contains("stage 3/3 optimize (not-pulled) failed"),
        "{}",
        r.body
    );
    assert!(!r.body.contains("skipping to the next stage"), "{}", r.body);
}

#[tokio::test]
async fn auto_retries_a_failed_profile_when_it_selects_the_profile_model() {
    let extra = format!(
        r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "main"
  tier = "local"
  model = "{QWEN}"
  prompt = "passthrough"
"#
    );
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = dead_url().await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let providers = format!(
        "{}{extra}",
        ollama_provider("local_pool", &local.url, &[QWEN])
    );
    let toml = config_with_levels(
        &local.url,
        &remote,
        &cloud.url,
        &gem.url,
        &pool(&[("local_pool", QWEN)]),
        &providers,
    )
    .replace("breaker_failures = 1", "breaker_failures = 5");
    let h = start(&toml).await;
    local.set(|behavior| {
        behavior.model_error_sequences.insert(
            QWEN.into(),
            vec![(503, "{\"error\":\"temporary failure\"}".into())],
        );
    });

    let response = h.chat("auto:local", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.header("x-ai-router-profile"),
        "rust",
        "reason={} body={}",
        response.header("x-ai-router-reason"),
        response.body
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("recovered after auto selected a profile-stage model"),
        "{}",
        response.header("x-ai-router-reason")
    );
    assert_eq!(
        local.count("/api/chat"),
        3,
        "the failed profile, auto attempt, and retried profile should reach the backend"
    );
}

const CYCLE_ONLY_PROFILE: &str = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "cycle"
  tier = "local"
  model = "cycle-m:latest"
  prompt = "passthrough"
"#;

const CYCLE_RETRY_PROFILE: &str = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "auto"
  tier = "local"
  model = "auto-m"
  prompt = "passthrough"
  [[profiles.stages]]
  name = "cycle"
  tier = "local"
  model = "cycle-m"
  prompt = "refine"
  input = "previous"
"#;

const CYCLE_RESTART_RETRY_PROFILE: &str = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "missing"
  tier = "local"
  model = "not-pulled"
  prompt = "passthrough"
  [[profiles.stages]]
  name = "auto"
  tier = "local"
  model = "auto-m"
  prompt = "refine"
  input = "previous"
"#;

const PROFILE_CYCLE_MISMATCH: &str = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "profile"
  tier = "local"
  model = "auto-m:latest"
  prompt = "passthrough"
"#;

const PROFILE_MISSING_STAGE: &str = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "missing"
  tier = "local"
  model = "not-pulled"
  prompt = "passthrough"
"#;

async fn cycle_retry_world(profile: &str) -> (Mock, Mock, Harness) {
    let auto_host = if profile == CYCLE_ONLY_PROFILE {
        spawn_ollama(&["auto-m:latest", "cycle-m:latest"], &[QWEN]).await
    } else if profile == PROFILE_CYCLE_MISMATCH {
        spawn_ollama(&["auto-m:latest", "profile-m:latest"], &[QWEN]).await
    } else {
        spawn_ollama(&["auto-m:latest"], &[QWEN]).await
    };
    let cycle_host = spawn_ollama(&["cycle-m:latest"], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let remote = dead_url().await;
    let tier_models = if profile == CYCLE_ONLY_PROFILE {
        "models = [\"auto-m:latest\", \"cycle-m:latest\"]"
    } else if profile == PROFILE_CYCLE_MISMATCH {
        "models = [\"auto-m:latest\", \"profile-m:latest\"]"
    } else {
        "models = [\"auto-m:latest\"]"
    };
    let base_toml = config_with_levels(
        &auto_host.url,
        &remote,
        &cloud.url,
        &gem.url,
        &pool(&[("pool", "auto-m:latest"), ("pool", "cycle-m:latest")]),
        "",
    )
    .replace("breaker_failures = 1", "breaker_failures = 20")
    .replace(
        &format!("hosts = [\"{}\"]", auto_host.url),
        &format!("hosts = [\"{}\", \"{}\"]", auto_host.url, cycle_host.url),
    )
    .replace(&format!("models = [\"{QWEN}\"]"), tier_models);
    let pool_provider = format!(
        "\n[[provider.definition]]\nname = \"pool\"\nenabled = true\nbackend = \"ollama\"\nhosts = [\"{}\", \"{}\"]\nnum_ctx = 32768\nmodels = [{{ id = \"auto-m:latest\" }}, {{ id = \"cycle-m:latest\" }}]\n",
        auto_host.url, cycle_host.url
    );
    let h = start(&format!("{base_toml}{pool_provider}{profile}")).await;
    (auto_host, cycle_host, h)
}

#[tokio::test]
async fn a_missing_intermediate_stage_does_not_prevent_the_profile_answer() {
    let extra = format!(
        r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "missing"
  tier = "local"
  model = "not-pulled"
  prompt = "passthrough"
  [[profiles.stages]]
  name = "main"
  tier = "local"
  model = "{QWEN}"
  prompt = "refine"
  input = "previous"
"#
    );
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let remote_tier = format!(
        "[[tiers]]\nname = \"remote\"\nbackend = \"ollama\"\nhosts = [\"{}\"]\nmodels = [\"{QWEN}\"]\nnum_ctx = 32768\n",
        remote.url
    );
    let restricted = config(&local.url, &remote.url, &cloud.url, &gem.url, &extra)
        .replace(&remote_tier, "")
        .replace("breaker_failures = 1", "breaker_failures = 5");
    let no_compat_auto = format!(
        "{restricted}\n[[provider.definition]]\nname = \"openai_compat\"\nbackend = \"openai_compat\"\nbase_url = \"https://api.openai.com/v1\"\nenabled = false\nmodels = [{{ id = \"gpt-6-luna\" }}]\n"
    );
    let h = start(&no_compat_auto).await;

    let response = h.chat("auto:local", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.answer(), format!("reply from {QWEN}"));
    assert!(
        response.body.contains("skipping to the next stage"),
        "the missing intermediate stage should be skipped: {}",
        response.body
    );
    assert_eq!(response.header("x-ai-router-profile"), "rust");
    assert!(
        !response.body.contains("switching to auto"),
        "the successful final stage should prevent mode fallback: {}",
        response.body
    );
}

#[tokio::test]
async fn profile_stream_error_falls_back_to_an_unmatched_cycle_after_auto_start_failures() {
    let (auto_host, cycle_host, h) = cycle_retry_world(PROFILE_CYCLE_MISMATCH).await;
    auto_host.set(|behavior| {
        behavior.stream_error_after_answer = Some("stream broke".into());
    });
    cycle_host.set(|behavior| {
        behavior.model_outcome_sequences.insert(
            "cycle-m:latest".into(),
            vec![
                Some((503, "unavailable".into())),
                None,
                Some((503, "unavailable".into())),
            ],
        );
    });

    let response = h.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "reply from cycle-m:latest",
        "the cycle answer should survive the started profile and auto stream failures"
    );
    assert!(
        response
            .body
            .contains("profile rust failed (stream error: stream broke)")
            && response.body.contains("auto could not start ("),
        "the profile stream error and auto routing failure should be retained in history: {}",
        response.body
    );
    assert!(
        !response.body.contains("partial"),
        "non-progress answer events from the failed profile attempt should not be copied into history: {}",
        response.body
    );
    assert!(
        response.body.contains("auto restart failed ("),
        "the restarted auto stream failure should be retained: {}",
        response.body
    );
    assert!(
        !response.body.contains("retaining the cycle response"),
        "cycle target profile retry should be skipped when the selected cycle model is outside the profile: {}",
        response.body
    );
    assert_eq!(
        cycle_host.count("/api/chat"),
        3,
        "auto start, the cycle walk, and the restarted auto should each reach cycle-m once, and an unmatched cycle target should not trigger a profile retry"
    );
}

#[tokio::test]
async fn a_failed_auto_stage_is_skipped_before_the_cycle_profile_stage() {
    let (auto_host, _cycle_host, h) = cycle_retry_world(CYCLE_RETRY_PROFILE).await;
    auto_host.set(|behavior| {
        behavior.raw = Some(
            "{\"message\":{\"role\":\"assistant\",\"content\":\"partial\"},\"done\":false}\nnot json\n"
                .into(),
        );
    });

    let response = h.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "reply from cycle-m:latest",
        "the successful cycle response should survive failed retries"
    );
    assert!(
        response.body.contains("stage 1/2 auto (auto-m) failed")
            && response.body.contains("skipping to the next stage"),
        "the failed intermediate auto stage should be skipped: {}",
        response.body
    );
    assert!(
        response.body.contains("stage 2/2 cycle (cycle-m)"),
        "the cycle profile stage should run after auto is skipped: {}",
        response.body
    );
    assert_eq!(response.header("x-ai-router-profile"), "rust");
}

#[tokio::test]
async fn an_unavailable_auto_profile_stage_is_skipped_to_the_cycle_stage() {
    let (auto_host, _cycle_host, h) = cycle_retry_world(CYCLE_RETRY_PROFILE).await;
    auto_host.set(|behavior| {
        behavior.model_errors.insert(
            "auto-m:latest".into(),
            (503, "{\"error\":\"unavailable\"}".into()),
        );
    });

    let response = h.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "reply from cycle-m:latest",
        "the cycle answer should be returned after auto routing fails"
    );
    assert!(
        response.body.contains("stage 1/2 auto (auto-m) failed")
            && response.body.contains("skipping to the next stage"),
        "the unavailable intermediate stage should be skipped: {}",
        response.body
    );
    assert!(
        response.body.contains("stage 2/2 cycle (cycle-m)"),
        "{}",
        response.body
    );
    assert_eq!(response.header("x-ai-router-profile"), "rust");
}

#[tokio::test]
async fn auto_stream_errors_fall_back_to_a_successful_cycle_response() {
    let (auto_host, cycle_host, harness) = cycle_retry_world(PROFILE_MISSING_STAGE).await;
    auto_host.set(|behavior| {
        behavior.stream_error_after_answer = Some("auto stream broke".into());
    });
    cycle_host.set(|behavior| {
        behavior.model_outcome_sequences.insert(
            "cycle-m:latest".into(),
            vec![
                Some((503, "unavailable".into())),
                None,
                Some((503, "unavailable".into())),
            ],
        );
    });

    let response = harness.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "reply from cycle-m:latest",
        "the successful cycle result should be retained after auto stream failures"
    );
    assert!(
        response.body.contains("auto could not start")
            && response.body.contains("auto restart failed")
            && response.body.contains("auto stream broke"),
        "both auto stream failures should be reported before the cycle answer: {}",
        response.body
    );
}

#[tokio::test]
async fn cycle_stream_error_is_reported_after_auto_and_profile_fail() {
    let (auto_host, cycle_host, harness) = cycle_retry_world(PROFILE_MISSING_STAGE).await;
    auto_host.set(|behavior| {
        behavior.model_errors.insert(
            "auto-m:latest".into(),
            (503, "{\"error\":\"auto unavailable\"}".into()),
        );
    });
    cycle_host.set(|behavior| {
        behavior.stream_error_after_answer = Some("cycle stream broke".into());
    });

    let response = harness.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 502, "{}", response.body);
    assert!(
        response.body.contains("auto could not start")
            && response.body.contains("cycle could not start")
            && response.body.contains("cycle stream broke"),
        "the combined error should preserve the auto and cycle failures: {}",
        response.body
    );
    assert!(
        response.body.contains("switching to cycle"),
        "progress from the initial profile failure should accompany the cycle error: {}",
        response.body
    );
}

#[tokio::test]
async fn cycle_start_failure_keeps_prior_progress_in_the_api_error() {
    let (auto_host, cycle_host, harness) = cycle_retry_world(PROFILE_MISSING_STAGE).await;
    auto_host.set(|behavior| {
        behavior.model_errors.insert(
            "auto-m:latest".into(),
            (503, "{\"error\":\"auto unavailable\"}".into()),
        );
    });
    cycle_host.set(|behavior| {
        behavior.status = Some(503);
        behavior.error_body = "{\"error\":\"cycle unavailable\"}".into();
    });

    let response = harness.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 502, "{}", response.body);
    assert!(
        response.body.contains("switching to auto")
            && response.body.contains("switching to cycle")
            && response.body.contains("cycle could not start"),
        "the route error should include fallback progress and the cycle failure: {}",
        response.body
    );
}

#[tokio::test]
async fn a_successful_auto_model_retries_the_profile_after_a_stage_failure() {
    let (auto_host, cycle_host, h) = cycle_retry_world(CYCLE_RESTART_RETRY_PROFILE).await;
    auto_host.set(|behavior| {
        behavior.model_error_sequences.insert(
            "auto-m:latest".into(),
            vec![(503, "{\"error\":\"temporary failure\"}".into())],
        );
    });
    // Auto candidate order is random; pin cycle-m to fail so auto always lands on auto-m.
    cycle_host.set(|behavior| {
        behavior.model_errors.insert(
            "cycle-m:latest".into(),
            (503, "{\"error\":\"cycle unavailable\"}".into()),
        );
    });

    let response = h.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "reply from auto-m:latest",
        "the successful profile retry should use the auto model"
    );
    assert_eq!(response.header("x-ai-router-profile"), "rust");
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("recovered after auto selected a profile-stage model"),
        "the successful retried profile should be selected: {}",
        response.header("x-ai-router-reason")
    );
    assert!(
        response.body.contains("skipping to the next stage"),
        "the missing stage should be skipped on the profile retry: {}",
        response.body
    );
}

#[tokio::test]
async fn cycle_retry_profile_is_retried_after_cycle_selects_its_stage() {
    let (auto_host, cycle_host, h) = cycle_retry_world(CYCLE_ONLY_PROFILE).await;
    auto_host.set(|behavior| {
        behavior.model_errors.insert(
            "auto-m:latest".into(),
            (503, "{\"error\":\"auto unavailable\"}".into()),
        );
        behavior.model_errors.insert(
            "cycle-m:latest".into(),
            (
                503,
                "{\"error\":\"profile stage unavailable on auto host\"}".into(),
            ),
        );
    });
    cycle_host.set(|behavior| {
        behavior.model_outcome_sequences.insert(
            "cycle-m:latest".into(),
            vec![
                Some((503, "{\"error\":\"initial profile failure\"}".into())),
                Some((503, "{\"error\":\"auto profile-stage failure\"}".into())),
                None,
                Some((503, "{\"error\":\"auto restart failure\"}".into())),
                None,
            ],
        );
    });

    let response = h.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.header("x-ai-router-profile"),
        "rust",
        "the successful profile retry should be selected; response={} reason={}",
        response.body,
        response.header("x-ai-router-reason")
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("recovered after cycle selected a profile-stage model"),
        "the cycle-based profile retry should be identified: {}",
        response.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn a_streaming_cycle_failure_returns_the_combined_fallback_error() {
    let (auto_host, cycle_host, h) = cycle_retry_world(CYCLE_RETRY_PROFILE).await;
    auto_host.set(|behavior| {
        behavior.model_errors.insert(
            "auto-m:latest".into(),
            (503, "{\"error\":\"unavailable\"}".into()),
        );
    });
    cycle_host.set(|behavior| {
        behavior.raw = Some(
            "{\"message\":{\"role\":\"assistant\",\"content\":\"partial\"},\"done\":false}\nnot json\n"
                .into(),
        );
    });

    let response = h.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 502, "{}", response.body);
    assert!(
        response.body.contains("auto could not start")
            && response.body.contains("cycle could not start"),
        "the API error should describe both failed fallback routes: {}",
        response.body
    );
    assert!(
        response.body.contains("switching to cycle"),
        "profile fallback progress should precede the combined error: {}",
        response.body
    );
}

#[tokio::test]
async fn profile_fallback_stream_encodes_cycle_failure() {
    let (auto_host, cycle_host, h) = cycle_retry_world(CYCLE_RETRY_PROFILE).await;
    auto_host.set(|behavior| {
        behavior.model_errors.insert(
            "auto-m:latest".into(),
            (503, "{\"error\":\"unavailable\"}".into()),
        );
    });
    cycle_host.set(|behavior| {
        behavior.raw = Some(
            "{\"message\":{\"role\":\"assistant\",\"content\":\"partial\"},\"done\":false}\nnot json\n"
                .into(),
        );
    });

    let response = h.chat("auto", user(ASK), true).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response
            .sse_text("content")
            .contains("cycle could not start"),
        "the streamed fallback should include the cycle failure: {}",
        response.body
    );
    assert!(
        response.body.contains("[DONE]"),
        "the streamed error should still terminate the SSE response: {}",
        response.body
    );
}

#[tokio::test]
async fn profile_auto_fallback_includes_auto_selection_reason() {
    let extra = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "missing"
  tier = "local"
  model = "not-pulled"
  prompt = "passthrough"
"#;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let local_url = dead_url().await;
    let providers = format!(
        "{}{extra}",
        ollama_provider("remote_pool", &remote.url, &[QWEN])
    );
    let h = start(&config_with_levels(
        &local_url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &pool(&[("remote_pool", QWEN)]),
        &providers,
    ))
    .await;

    let response = h.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response
            .header("x-ai-router-backend")
            .contains(remote.url.trim_start_matches("http://")),
        "auto should be served by the remote pool model: {}",
        response.header("x-ai-router-backend")
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("auto effort standard"),
        "the reason should include the auto effort level it ran at: {}",
        response.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn a_failed_profile_uses_a_cycle_response_then_restarts_auto() {
    let extra = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "main"
  tier = "local"
  model = "not-pulled"
  prompt = "passthrough"
"#;
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    local.set(|behavior| {
        behavior.model_error_sequences.insert(
            QWEN.into(),
            vec![(503, "{\"error\":\"temporary failure\"}".into())],
        );
    });
    let remote = dead_url().await;
    let cloud = format!("{}/v1", dead_url().await);
    let gem = format!("{}/v1", dead_url().await);
    let providers = format!(
        "{}{extra}\n[cache]\npath = \"\"\n",
        ollama_provider("local_pool", &local.url, &[QWEN])
    );
    let toml = config_with_levels(
        &local.url,
        &remote,
        &cloud,
        &gem,
        &pool(&[("local_pool", QWEN)]),
        &providers,
    )
    .replace("breaker_failures = 1", "breaker_failures = 5");
    let h = start(&toml).await;

    let response = h.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.body.contains("profile rust failed"),
        "{}",
        response.body
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("cycle found"),
        "{}",
        response.header("x-ai-router-reason")
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("restarted auto"),
        "{}",
        response.header("x-ai-router-reason")
    );

    assert_eq!(
        local.count("/api/chat"),
        2,
        "the cycle response should be reused by restarted auto from the cache"
    );
}

#[tokio::test]
async fn a_stage_the_backend_cut_off_is_passed_on_as_it_is() {
    let (local, h) = pipeline_world(RUST_PIPELINE).await;
    // Every stage answers with text and then stops without `done`.
    local.set(|b| {
        b.raw = Some(
            "{\"message\":{\"role\":\"assistant\",\"content\":\"partial\"},\"done\":false}\n"
                .into(),
        )
    });
    let r = h.chat("auto", user(ASK), true).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        without_summary(&r.sse_text("content")),
        "partial",
        "{}",
        r.body
    );
}

#[tokio::test]
async fn a_profile_stage_stream_error_falls_back_to_auto() {
    let local = spawn_ollama(
        &[QWEN, "draft-m:latest", "refine-m:latest", "opt-m:latest"],
        &[QWEN],
    )
    .await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let providers = format!(
        "{}{}{RUST_PIPELINE}",
        ollama_provider("local_pool", &local.url, &[QWEN]),
        ollama_provider("remote_pool", &remote.url, &[QWEN])
    );
    // The broken local stream fails every local model, so auto must fall back to the remote pool model.
    let h = start_pool(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &[("local_pool", QWEN), ("remote_pool", QWEN)],
        &providers,
    )
    .await;
    local.set(|b| {
        b.raw = Some(
            "{\"message\":{\"role\":\"assistant\",\"content\":\"half\"},\"done\":false}\nnot json\n"
                .into(),
        )
    });
    let r = h.chat("auto", user(ASK), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.body.contains("profile rust failed"), "{}", r.body);
    assert!(r.body.contains("switching to auto"), "{}", r.body);
}

const JS_PROFILE: &str = r#"
[[profiles]]
name = "javascript"
languages = ["javascript", "typescript"]
  [[profiles.stages]]
  name = "main"
  tier = "local"
  model = "glm-m"
  prompt = "passthrough"
"#;

#[tokio::test]
async fn tools_restrict_a_profile_to_tool_capable_last_stages() {
    let local = spawn_ollama(&[QWEN, "glm-m:latest"], &[QWEN]).await; // glm-m has no tools
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let providers = format!(
        "{}{JS_PROFILE}",
        ollama_provider("local_pool", &local.url, &[QWEN])
    );
    let h = start_pool(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &[("local_pool", QWEN)],
        &providers,
    )
    .await;
    let ask = "how does array.map work in javascript?";

    let plain = h.chat("auto", user(ask), false).await;
    assert_eq!(plain.header("x-ai-router-profile"), "javascript");
    assert_eq!(local.seen("/api/chat")[0]["model"], "glm-m:latest");

    remote.set(|b| b.status = Some(500));
    cloud.set(|b| b.status = Some(500));
    gem.set(|b| b.status = Some(500));
    let with_tools = h
        .post(
            "/v1/chat/completions",
            json!({"model": "auto", "stream": false, "tools": tools(), "messages": user(ask)}),
        )
        .await;
    assert_eq!(with_tools.status, 200, "{}", with_tools.body);
    assert_eq!(with_tools.header("x-ai-router-profile"), "");
    assert!(
        with_tools
            .header("x-ai-router-reason")
            .contains("cannot use tools"),
        "{}",
        with_tools.header("x-ai-router-reason")
    );
    assert_eq!(local.seen("/api/chat")[1]["model"], QWEN);
    assert!(local.seen("/api/chat")[1].get("tools").is_some());
}

#[tokio::test]
async fn a_tool_capable_profile_serves_requests_with_tools() {
    let local = spawn_ollama(&[QWEN, "glm-m:latest"], &[QWEN, "glm-m:latest"]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        JS_PROFILE,
    ))
    .await;
    let r = h
        .post("/v1/chat/completions", json!({"model": "auto", "stream": false, "tools": tools(), "messages": user("fix this javascript bug")}))
        .await;
    assert_eq!(
        r.header("x-ai-router-profile"),
        "javascript",
        "{}",
        r.header("x-ai-router-reason")
    );
    let sent = &local.seen("/api/chat")[0];
    assert_eq!(sent["model"], "glm-m:latest");
    assert_eq!(sent["tools"][0]["function"]["name"], "ls");
}

#[tokio::test]
async fn documentation_goes_to_the_docs_profile_and_comments_in_code_stay_code() {
    let extra = format!(
        "{JS_PROFILE}\n[[profiles]]\nname = \"docs\"\ntasks = [\"docs\"]\n  [[profiles.stages]]\n  name = \"main\"\n  tier = \"local\"\n  model = \"gemma-m\"\n  prompt = \"passthrough\"\n"
    );
    let local = spawn_ollama(&[QWEN, "glm-m:latest", "gemma-m:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &extra,
    ))
    .await;
    let r = h
        .chat(
            "auto",
            user("Add doc comments to this javascript function"),
            false,
        )
        .await;
    assert_eq!(r.header("x-ai-router-profile"), "javascript");
    assert_eq!(local.seen("/api/chat")[0]["model"], "glm-m:latest");
    let docs = h
        .chat(
            "auto",
            user("write the README for this javascript project"),
            false,
        )
        .await;
    assert_eq!(docs.header("x-ai-router-profile"), "docs");
    assert_eq!(local.seen("/api/chat")[1]["model"], "gemma-m:latest");
}

const COMPLETION: &str =
    "\n[completion]\ntier = \"local\"\nmodel = \"mellum\"\nfallback_tiers = [\"remote\"]\n";

#[tokio::test]
async fn completions_endpoint_parses_fim_and_calls_generate() {
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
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
    let r = h
        .post(
            "/v1/completions",
            json!({"model": "autocomplete", "prompt": "<fim_prefix>fn a() {<fim_suffix>}<fim_middle>", "max_tokens": 64, "stop": ["<|endoftext|>"]}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["choices"][0]["text"], "completion!");
    assert_eq!(r.header("x-ai-router-tier"), "local");
    let g = &local.seen("/api/generate")[0];
    assert_eq!(g["model"], "mellum:latest");
    assert_eq!(g["prompt"], "fn a() {");
    assert_eq!(g["suffix"], "}");
    assert_eq!(g["options"]["num_predict"], 64);
    assert_eq!(g["options"]["stop"][0], "<|endoftext|>");
    assert_eq!(g["keep_alive"], -1);
    assert_eq!(g["stream"], false);
    assert_eq!(g["options"]["num_gpu"], 0);
}

#[tokio::test]
async fn completion_num_gpu_is_passed_to_ollama() {
    let local = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let extra = format!("{COMPLETION}num_gpu = 12\n");
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &extra,
    ))
    .await;
    let r = h
        .post(
            "/v1/completions",
            json!({"model": "autocomplete", "prompt": "<fim_prefix>fn a() {<fim_suffix>}<fim_middle>"}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(local.seen("/api/generate")[0]["options"]["num_gpu"], 12);
}

#[tokio::test]
async fn thinking_models_think_only_when_asked() {
    let w = world("").await;
    let model = format!("local/{QWEN}");
    let r = w.h.chat(&model, user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(w.local.seen("/api/chat")[0]["think"], false);

    let asked = w
        .h
        .post(
            "/v1/chat/completions",
            json!({"model": model, "messages": user("hi"), "stream": false, "reasoning_effort": "high"}),
        )
        .await;
    assert_eq!(asked.status, 200, "{}", asked.body);
    assert_eq!(w.local.seen("/api/chat")[1]["think"], true);
}

#[tokio::test]
async fn a_tier_can_turn_thinking_off() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    // the first num_ctx in the template belongs to the local tier
    let toml = config(&local.url, &remote.url, &cloud.url, &gem.url, "").replacen(
        "num_ctx = 32768\n",
        "num_ctx = 32768\nthink = false\n",
        1,
    );
    let h = start(&toml).await;
    let r = h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(local.seen("/api/chat")[0]["think"], false);
}

#[tokio::test]
async fn models_without_the_thinking_capability_get_thinking_disabled() {
    let local = spawn_ollama_with(&[QWEN], &[QWEN], &[]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(&local.url, &remote.url, &cloud.url, &gem.url, "")).await;
    let r = h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(local.seen("/api/chat")[0]["think"], false);
}

#[tokio::test]
async fn completions_fall_back_to_remote_and_never_to_cloud() {
    let remote = spawn_ollama(&[QWEN, "mellum:latest"], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &dead_url().await,
        &remote.url,
        &cloud.url,
        &gem.url,
        COMPLETION,
    ))
    .await;
    let r = h
        .post("/v1/completions", json!({"prompt": "fn a() {"}))
        .await;
    assert_eq!(r.header("x-ai-router-tier"), "remote", "{}", r.body);

    let h2 = start(&config(
        &dead_url().await,
        &dead_url().await,
        &cloud.url,
        &gem.url,
        COMPLETION,
    ))
    .await;
    let unreachable = h2
        .post("/v1/completions", json!({"prompt": "fn a() {"}))
        .await;
    assert_eq!(unreachable.status, 503);
    assert_eq!(cloud.count("/v1/chat/completions"), 0);
}

#[tokio::test]
async fn completions_without_config_is_404() {
    let w = world("").await;
    assert_eq!(
        w.h.post("/v1/completions", json!({"prompt": "x"}))
            .await
            .status,
        404
    );
}

#[tokio::test]
async fn models_and_status_describe_the_setup() {
    let plan_profile = r#"
[[profiles]]
name = "plan"

  [[profiles.stages]]
  name = "plan"
  tier = "cloud"
  provider = "openai"
  model = "gpt-6-luna"
  prompt = "plan"
"#;
    let w = world(&format!("{JS_PROFILE}{COMPLETION}{plan_profile}")).await;
    let ids: Vec<String> = w.h.get("/v1/models").await.json()["data"]
        .as_array()
        .expect("test setup failed")
        .iter()
        .map(|m| m["id"].as_str().expect("test setup failed").to_owned())
        .collect();
    for want in [
        "auto",
        "auto:local",
        "auto:cloud",
        "profile/javascript",
        "profile/plan",
        "autocomplete",
        &format!("local/{QWEN}"),
        "anthropic/claude-haiku-5-5",
        "gemini/gemini-flash-latest",
    ] {
        assert!(ids.iter().any(|i| i == want), "{want} missing from {ids:?}");
    }
    let st = w.h.get("/v1/router/status").await.json();
    let hosts = st["ollama"].as_array().expect("test setup failed");
    assert_eq!(hosts.len(), 2);
    assert!(
        hosts
            .iter()
            .all(|h| h["reachable"] == true && h["models"][0]["pulled"] == true)
    );
    assert_eq!(st["anthropic"]["api_key_configured"], true);
    assert!(
        !st.to_string().contains("anthropic-key"),
        "secrets must never appear in the status"
    );
}

#[tokio::test]
async fn bad_requests_get_openai_style_errors() {
    let w = world("").await;
    let r =
        w.h.post(
            "/v1/chat/completions",
            json!({"model": "gpt-9", "messages": [{"role": "user", "content": "x"}]}),
        )
        .await;
    assert_eq!(r.status, 404);
    assert_eq!(r.json()["error"]["type"], "model_not_found");
    let empty_messages =
        w.h.post(
            "/v1/chat/completions",
            json!({"model": "auto", "messages": []}),
        )
        .await;
    assert_eq!(empty_messages.status, 400);
    let not_an_object =
        w.h.post("/v1/chat/completions", json!("not an object"))
            .await;
    assert_eq!(not_an_object.status, 400);
    let unknown_profile = w.h.chat("profile/nope", user("x"), false).await;
    assert_eq!(unknown_profile.status, 404);
}

#[tokio::test]
async fn nothing_reachable_is_a_503_with_the_attempts() {
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    cloud.set(|b| b.status = Some(503));
    gem.set(|b| b.status = Some(503));
    let providers = format!(
        "{}{}",
        compat_provider("cloud_a", &cloud.url, "claude-haiku-5-5"),
        compat_provider("gem", &gem.url, "gemini-flash-latest")
    );
    let (local, remote) = (dead_url().await, dead_url().await);
    let h = start_pool(
        &local,
        &remote,
        &cloud.url,
        &gem.url,
        &[
            ("cloud_a", "claude-haiku-5-5"),
            ("gem", "gemini-flash-latest"),
        ],
        &providers,
    )
    .await;
    let r = h.chat("auto", user("hi"), false).await;
    assert!(
        r.status == 502 || r.status == 503,
        "{} {}",
        r.status,
        r.body
    );
    assert!(
        !r.json()["error"]["attempts"]
            .as_array()
            .expect("test setup failed")
            .is_empty()
    );
}

#[tokio::test]
async fn decisions_are_logged_with_the_prompt() {
    let dir = std::env::temp_dir().join(format!("ai-router-e2e-{}", std::process::id()));
    let path = dir.join("decisions.jsonl");
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let toml = config(&local.url, &remote.url, &cloud.url, &gem.url, "").replace(
        "log_decisions = \"\"",
        &format!("log_decisions = \"{}\"", path.display()),
    );
    let h = start(&toml).await;
    let r = h
        .chat(&format!("local/{QWEN}"), user("rename foo to bar"), false)
        .await;
    assert_eq!(r.status, 200);
    let mut line = String::new();
    for _ in 0..40 {
        line = std::fs::read_to_string(&path).unwrap_or_default();
        if !line.is_empty() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    let rec: Value =
        serde_json::from_str(line.lines().next().expect("a log line")).expect("test setup failed");
    assert_eq!(rec["prompt"], "rename foo to bar");
    assert_eq!(rec["tier"], "local");
    assert_eq!(rec["ok"], true);
    std::fs::remove_dir_all(dir).expect("removing the test dir");
}

#[tokio::test]
async fn auto_local_does_not_cycle_to_the_cloud_pool_when_local_fails() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    local.set(|behavior| {
        behavior.model_errors.insert(
            QWEN.into(),
            (503, "{\"error\":\"temporary failure\"}".into()),
        );
    });
    let remote_url = dead_url().await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let providers = compat_provider("cloud_a", &cloud.url, "claude-haiku-5-5");
    let toml = config_with_levels(
        &local.url,
        &remote_url,
        &cloud.url,
        &gem.url,
        &pool(&[("cloud_a", "claude-haiku-5-5")]),
        &providers,
    )
    .replace("breaker_failures = 1", "breaker_failures = 5");
    let h = start(&toml).await;

    let response = h.chat("auto:local", user("hi"), false).await;

    assert_eq!(
        response.status, 502,
        "auto:local stays on the LAN and should fail with 502 when local fails: {}",
        response.body
    );
    assert_eq!(
        cloud.count("/v1/chat/completions"),
        0,
        "auto:local must not reach the cloud pool"
    );
}

#[tokio::test]
async fn failed_profile_and_auto_report_when_cycle_alternates_also_fail() {
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    cloud.set(|behavior| behavior.status = Some(503));
    gem.set(|behavior| behavior.status = Some(503));

    let extra = "\n[[profiles]]\nname = \"javascript\"\nlanguages = [\"javascript\"]\n  [[profiles.stages]]\n  name = \"main\"\n  tier = \"cloud\"\n  model = \"claude-haiku-5-5\"\n  prompt = \"passthrough\"\n";
    let h = start(&config(
        &dead_url().await,
        &dead_url().await,
        &cloud.url,
        &gem.url,
        extra,
    ))
    .await;

    let response = h
        .chat("auto", user("write a javascript function"), false)
        .await;

    assert_eq!(response.status, 502, "{}", response.body);
    assert!(
        response
            .body
            .contains("cycle could not start (cycle exhausted after one full circle"),
        "{}",
        response.body
    );
}
