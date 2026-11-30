#![allow(clippy::expect_used)]
//! The prompt/response cache in front of every model call: a call identical to an
//! earlier one is answered without reaching the model.

#[path = "unit_support.rs"]
mod common;

use common::*;
use serde_json::{Value, json};

const CACHE: &str = "\n[cache]\npath = \"\"\n";

const COMPLETION: &str = "\n[completion]\ntier = \"local\"\nmodel = \"mellum\"\n";

const PIPELINE: &str = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]
  [[profiles.stages]]
  name = "draft"
  tier = "local"
  model = "draft-m"
  prompt = "draft"
  input = "request"
  [[profiles.stages]]
  name = "final"
  tier = "local"
  model = "final-m"
  prompt = "refine"
  input = "request+previous"
"#;

const ASK: &str = "Write a function in Rust that adds two numbers";

struct World {
    local: Mock,
    remote: Mock,
    cloud: Mock,
    gem: Mock,
    h: Harness,
}

impl World {
    fn chat_calls(&self) -> usize {
        self.local.count("/api/chat")
            + self.remote.count("/api/chat")
            + self.cloud.count("/v1/chat/completions")
            + self.gem.count("/v1/chat/completions")
    }
}

async fn world(extra: &str) -> World {
    let local = spawn_ollama(
        &[QWEN, "mellum:latest", "draft-m:latest", "final-m:latest"],
        &[QWEN],
    )
    .await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &format!("{COMPLETION}{PIPELINE}{extra}"),
    ))
    .await;
    World {
        local,
        remote,
        cloud,
        gem,
        h,
    }
}

fn fim(suffix: &str) -> Value {
    json!({"model": "autocomplete", "prompt": format!("<fim_prefix>fn a() {{<fim_suffix>{suffix}<fim_middle>")})
}

fn user(t: &str) -> Value {
    json!([{"role": "user", "content": t}])
}

/// Completions actually generated (a pipeline also warms Mellum, without a prompt).
fn generated(local: &Mock) -> usize {
    local
        .seen("/api/generate")
        .iter()
        .filter(|b| b["prompt"] == "fn a() {")
        .count()
}

#[tokio::test]
async fn a_repeated_completion_is_answered_from_the_cache() {
    let w = world(CACHE).await;
    let first = w.h.post("/v1/completions", fim("}")).await;
    let second = w.h.post("/v1/completions", fim("}")).await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert_eq!(generated(&w.local), 1);
    assert_eq!(
        second.json()["choices"][0]["text"],
        first.json()["choices"][0]["text"]
    );
    assert_eq!(
        second.header("x-ai-router-reason"),
        "autocomplete (FIM), cache hit"
    );
    assert_eq!(
        second.header("x-ai-router-backend"),
        first.header("x-ai-router-backend")
    );

    // another hole is another prompt
    w.h.post("/v1/completions", fim("};")).await;
    assert_eq!(generated(&w.local), 2);
    let s = w.h.get("/v1/router/status").await.json();
    assert_eq!(s["cache"]["hits"], 1);
    assert_eq!(s["cache"]["stores"], 2);
    assert_eq!(s["cache"]["on_disk"], false);
}

#[tokio::test]
async fn an_empty_completion_is_asked_again() {
    let w = world(CACHE).await;
    w.local.set(|b| b.generate = String::new());
    w.h.post("/v1/completions", fim("}")).await;
    w.h.post("/v1/completions", fim("}")).await;
    assert_eq!(generated(&w.local), 2);
}

#[tokio::test]
async fn a_repeated_chat_is_replayed_with_its_reasoning_whatever_the_sampling() {
    let w = world(CACHE).await;
    w.local.set(|b| b.thinking = Some("pondering".into()));
    let ask = |stream: bool| {
        w.h.post(
            "/v1/chat/completions",
            json!({"model": format!("local/{QWEN}"), "messages": user("hi"), "stream": stream, "temperature": 0.7}),
        )
    };
    let first = ask(true).await;
    let second = ask(true).await;
    assert_eq!(w.chat_calls(), 1);
    assert_eq!(second.sse_text("content"), first.sse_text("content"));
    let citation = second.sse_text("reasoning_content");
    assert!(citation.contains(" ("), "{citation}");
    assert!(!citation.contains("pondering"));
    // Streaming headers are flushed before the router can inspect the cache or
    // choose a backend; the single backend call above confirms this was a cache hit.
    assert!(second.header("x-ai-router-reason").contains("local"));
    assert_eq!(second.header("x-ai-router-backend"), "routing");
    assert_eq!(second.header("x-ai-router-tier"), "pending");

    // streaming or not is the same call to the model
    let third = ask(false).await;
    assert_eq!(
        third.json()["choices"][0]["message"]["content"],
        format!("reply from {QWEN}")
    );
    assert_eq!(w.chat_calls(), 1);

    // other sampling is another call
    w.h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    assert_eq!(w.chat_calls(), 2);
}

#[tokio::test]
async fn every_stage_of_a_pipeline_goes_through_the_cache() {
    let w = world(CACHE).await;
    let first = w.h.chat("auto", user(ASK), true).await;
    let second = w.h.chat("auto", user(ASK), true).await;
    assert_eq!(second.sse_text("content"), first.sse_text("content"));
    assert_eq!(w.local.count("/api/chat"), 2, "each stage ran once");
    assert_eq!(second.header("x-ai-router-profile"), "rust");
}

#[tokio::test]
async fn a_cached_answer_is_served_while_its_backend_is_down() {
    let w = world(CACHE).await;
    w.h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    // another question fails and opens the local breaker (one failure in the tests)
    w.local.set(|b| b.status = Some(500));
    w.h.chat(&format!("local/{QWEN}"), user("other"), false)
        .await;
    let calls = w.local.count("/api/chat");

    let r = w.h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        r.json()["choices"][0]["message"]["content"],
        format!("reply from {QWEN}")
    );
    assert_eq!(r.header("x-ai-router-tier"), "local");
    assert_eq!(
        w.local.count("/api/chat"),
        calls,
        "the model was not called"
    );
}

#[tokio::test]
async fn cloud_answers_are_cached_too() {
    let w = world(CACHE).await;
    let first = w.h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    let second = w.h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert_eq!(second.status, 200, "{}", second.body);
    assert_eq!(w.cloud.count("/v1/chat/completions"), 1);

    let first_json = first.json();
    let second_json = second.json();
    let first_message = &first_json["choices"][0]["message"];
    let second_message = &second_json["choices"][0]["message"];
    assert_eq!(second_message["content"], first_message["content"]);

    let has_haiku_citation = |message: &Value| {
        let reasoning = message["reasoning_content"].as_str().unwrap_or_default();
        ai_router::prompts::haiku()
            .iter()
            .any(|haiku| reasoning.ends_with(&format!("{} ({})", haiku.text, haiku.source)))
    };
    assert!(has_haiku_citation(first_message), "{first_message}");
    assert!(has_haiku_citation(second_message), "{second_message}");
    let second_reasoning = second_message["reasoning_content"]
        .as_str()
        .unwrap_or_default();
    assert!(second_reasoning.contains("Provider:"), "{second_reasoning}");
    assert!(second_reasoning.contains("Model:"), "{second_reasoning}");
    assert_eq!(
        second.json()["usage"]["total_tokens"],
        0,
        "a replay costs nothing"
    );
}

#[tokio::test]
async fn a_replayed_tool_call_gets_a_fresh_id() {
    let w = world(CACHE).await;
    w.local.set(|b| {
        b.reply = Reply::ToolCall {
            name: "ls".into(),
            args: json!({}),
        }
    });
    let ask = || {
        w.h.post(
            "/v1/chat/completions",
            json!({"model": format!("local/{QWEN}"), "messages": user("list"), "tools": tools()}),
        )
    };
    let first = ask().await.json();
    let second = ask().await.json();
    assert_eq!(w.local.count("/api/chat"), 1);
    let call = |v: &Value| v["choices"][0]["message"]["tool_calls"][0].clone();
    assert_eq!(call(&second)["function"], call(&first)["function"]);
    assert_ne!(call(&second)["id"], call(&first)["id"]);
}

#[tokio::test]
async fn broken_and_empty_answers_are_not_cached() {
    let w = world(CACHE).await;
    w.local.set(|b| {
        b.raw = Some(
            "{\"message\":{\"role\":\"assistant\",\"content\":\"half\"},\"done\":false}\nnot json\n"
                .into(),
        )
    });
    w.h.chat(&format!("local/{QWEN}"), user("hi"), true).await;
    w.h.chat(&format!("local/{QWEN}"), user("hi"), true).await;
    assert_eq!(w.local.count("/api/chat"), 2);

    w.local.set(|b| {
        b.raw = None;
        b.reply = Reply::Text(String::new());
    });
    w.h.chat(&format!("local/{QWEN}"), user("hello"), true)
        .await;
    w.h.chat(&format!("local/{QWEN}"), user("hello"), true)
        .await;
    assert_eq!(w.local.count("/api/chat"), 4);
}

#[tokio::test]
async fn without_a_cache_section_nothing_is_cached() {
    let w = world("").await;
    w.h.post("/v1/completions", fim("}")).await;
    w.h.post("/v1/completions", fim("}")).await;
    w.h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    w.h.chat(&format!("local/{QWEN}"), user("hi"), false).await;
    assert_eq!(generated(&w.local), 2);
    assert_eq!(w.local.count("/api/chat"), 2);
    assert_eq!(
        w.h.get("/v1/router/status").await.json()["cache"],
        Value::Null
    );
}
