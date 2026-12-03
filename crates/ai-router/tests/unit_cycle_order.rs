//! Cycle scheduling and inferred effort through the public HTTP API and mock backends.

use crate::support::{
    Harness, Mock, NO_PRICING, NativeMock, spawn_compat, spawn_native, spawn_ollama, sse, start,
    tools,
};
use ai_router::config::Config;
use ai_router::server::ServerError;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::time::Duration;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

const MODELS: &[(&str, &str)] = &[
    ("first", "one"),
    ("second", "two"),
    ("third", "three"),
    ("denied", "blocked"),
];

fn messages(repeats: usize) -> Value {
    thread_messages("fix the build", repeats)
}

fn thread_messages(prompt: &str, repeats: usize) -> Value {
    let mut history = vec![json!({"role": "user", "content": prompt})];
    for index in 0..repeats {
        history.push(json!({
            "role": "assistant", "content": null,
            "tool_calls": [{"id": format!("call-{index}"), "type": "function",
                "function": {"name": "run_build", "arguments": "{}"}}]
        }));
        history.push(json!({
            "role": "tool", "tool_call_id": format!("call-{index}"), "content": "build failed"
        }));
    }
    Value::Array(history)
}

fn provider(name: &str, backend: &str, url: &str, models: &[(&str, &str)]) -> String {
    let entries = models
        .iter()
        .map(|(id, alias)| format!("{{ id = {id:?}, alias = {alias:?} }}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "\n[[provider.definition]]\nname = {name:?}\nenabled = true\nbackend = {backend:?}\nbase_url = {url:?}\napi_key = \"mock-only\"\nmodels = [{entries}]\n"
    )
}

fn levels(provider_name: &str, stages: &[(&str, Option<&str>)]) -> String {
    ["standard", "medium", "extra", "max"]
        .iter()
        .map(|level| {
            let definitions: String = stages
                .iter()
                .enumerate()
                .map(|(index, (model, effort))| {
                    let effort_line =
                        effort.map_or_else(String::new, |value| format!("effort = {value:?}\n"));
                    format!(
                        "[[profiles.stages]]\nname = \"stage-{index}\"\nprovider = {provider_name:?}\nmodel = {model:?}\nprompt = \"draft\"\n{effort_line}"
                    )
                })
                .collect();
            format!("\n[[profiles]]\nname = {level:?}\n{definitions}")
        })
        .collect()
}

fn alternate_levels(primary: &str, alternate: &str, model: &str, effort: Option<&str>) -> String {
    ["standard", "medium", "extra", "max"]
        .iter()
        .map(|level| {
            let effort_line = effort.map_or_else(String::new, |value| format!("effort = {value:?}\n"));
            format!(
                "\n[[profiles]]\nname = {level:?}\n[[profiles.stages]]\nname = \"alternate-stage\"\nprovider = {primary:?}\nalternate_providers = [{alternate:?}]\nmodel = {model:?}\nprompt = \"draft\"\n{effort_line}"
            )
        })
        .collect()
}

fn ollama_provider(name: &str, host: &str, model: &str, alias: &str) -> String {
    format!(
        "\n[[provider.definition]]\nname = {name:?}\nenabled = true\nbackend = \"ollama\"\nhosts = [{host:?}]\nmodels = [{{ id = {model:?}, alias = {alias:?} }}]\n"
    )
}

fn configuration(order: &[&str], definitions: &str, profiles: &str, denied: &[&str]) -> String {
    format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 1
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false

[global]
cycling_models_order = {order:?}
deny_models = {denied:?}
{definitions}
{profiles}
"#
    )
}

async fn gateway(mock: &Mock, order: &[&str]) -> Harness {
    start(&configuration(
        order,
        &provider("gateway", "openai_compat", &mock.url, MODELS),
        &levels("gateway", &[("one", None), ("three", None)]),
        &[],
    ))
    .await
}

fn asked_models(mock: &Mock) -> Vec<String> {
    mock.seen("/v1/chat/completions")
        .iter()
        .map(|body| {
            body["model"]
                .as_str()
                .expect("every completion request should identify its model")
                .to_owned()
        })
        .collect()
}

/// The mock records a request before it delays it, so a recorded model proves the cycle has
/// already claimed that model's slot.
async fn wait_until_asked(mock: &Mock, model: &str) {
    for _ in 0..500 {
        if asked_models(mock).iter().any(|asked| asked == model) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the mock never received a request for {model}");
}

async fn assert_turn(harness: &Harness, repeats: usize, expected: &str) {
    assert_history(harness, messages(repeats), expected).await;
}

async fn assert_history(harness: &Harness, history: Value, expected: &str) {
    let response = harness.chat("cycle", history, false).await;
    assert_eq!(
        response.status, 200,
        "cycle should serve {expected}: {}",
        response.body
    );
    assert_eq!(
        response.json()["model"],
        expected,
        "cycle should serve the next scheduled model, regardless of the active effort level"
    );
}

fn anthropic_reply() -> String {
    anthropic_text("answer")
}

fn anthropic_text(text: &str) -> String {
    sse(&[
        json!({"type":"message_start","message":{"usage":{"input_tokens":5}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":text}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}),
        json!({"type":"message_stop"}),
    ])
}

fn gemini_reply() -> String {
    sse(&[json!({
        "candidates":[{"content":{"role":"model","parts":[{"text":"answer"}]},"finishReason":"STOP"}]
    })])
}

fn mocked_example(local: &Mock, openai: &Mock, native: &NativeMock) -> String {
    let mut example: toml::Value = toml::from_str(include_str!("../../../config.example.toml"))
        .expect("the checked-in example should be valid TOML");
    example["router"]["log_decisions"] = "".into();
    example["router"]["timeout_estimator"]["enabled"] = false.into();
    example
        .as_table_mut()
        .expect("the example should be a TOML table")
        .remove("cache")
        .expect("the example cache must be disabled so every turn reaches its mock");
    for definition in example["provider"]["definition"]
        .as_array_mut()
        .expect("the example should define providers")
    {
        if definition["backend"].as_str() == Some("ollama") {
            definition["enabled"] = true.into();
            definition["hosts"] = toml::Value::Array(vec![local.url.clone().into()]);
        } else {
            let url = match definition["backend"].as_str() {
                Some("anthropic") => format!("{}/v1", native.url),
                Some("gemini") => format!("{}/v1beta", native.url),
                Some("openai" | "openai_compat") => openai.url.clone(),
                other => panic!("the example needs a mock for backend {other:?}"),
            };
            let fields = definition
                .as_table_mut()
                .expect("each provider should be a TOML table");
            fields.insert("base_url".into(), url.into());
            fields.insert("api_key".into(), "mock-only".into());
        }
    }
    toml::to_string(&example).expect("the mocked example should serialize")
}

/// The user's cycle order: OpenRouter selectors stay listed but are skipped while it is disabled.
fn user_order_config(local: &Mock, openai: &Mock, native: &NativeMock) -> String {
    let mut example: toml::Value =
        toml::from_str(&mocked_example(local, openai, native)).expect("valid TOML");
    example["global"]["cycling_models_order"] = toml::Value::Array(
        [
            "ollama.lfm",
            "ollama.nemotron",
            "ollama.granite",
            "ollama.gemma",
            "openrouter.nemo",
            "gemini.hydrogen",
            "openai.luna",
            "anthropic.haiku",
            "gemini.neon",
            "openai.terra",
            "anthropic.sonnet",
            "gemini.argon",
            "openai.sol",
            "gemini.carbon",
            "openrouter.auto",
        ]
        .map(toml::Value::from)
        .to_vec(),
    );
    toml::to_string(&example).expect("the user order config should serialize")
}

/// The user's order with the effort estimator on, as in their config: every cycle request first
/// asks the estimator model, which is Anthropic and so shares the Anthropic mock.
fn estimated_order_config(local: &Mock, openai: &Mock, native: &NativeMock) -> String {
    let mut example: toml::Value =
        toml::from_str(&user_order_config(local, openai, native)).expect("valid TOML");
    example["router"]["timeout_estimator"]["enabled"] = true.into();
    example["router"]["timeout_estimator"]["model"] = "claude-haiku-5-5".into();
    toml::to_string(&example).expect("the estimated order config should serialize")
}

/// The wire effort each provider receives at a repeat count (standard=0, medium=2, extra=3,
/// max=4), as set by the stages of `config.example.toml`. Anthropic has no extra or max stage.
fn example_effort(provider: &str, repeats: usize) -> Option<&'static str> {
    match (provider, repeats) {
        ("openai", 0) | ("anthropic", 0) => Some("low"),
        ("openai", 2) | ("openai", 4) | ("anthropic", 2) => Some("medium"),
        ("openai", 3) => Some("high"),
        _ => None,
    }
}

#[tokio::test]
async fn default_order_rotates_every_request_in_the_same_agent_thread() {
    for stream in [false, true] {
        let locals = [
            "lfm3:latest",
            "nemotron-3.5-lightning:latest",
            "granite4.2:latest",
            "gemma4:26b",
        ];
        let local = spawn_ollama(&locals, &locals).await;
        let openai = spawn_compat().await;
        let native = spawn_native().await;
        let mut config: toml::Value =
            toml::from_str(&mocked_example(&local, &openai, &native)).expect("valid TOML");
        config["router"]["timeout_estimator"]["enabled"] = true.into();
        config["router"]["timeout_estimator"]["model"] = "claude-haiku-5-5".into();
        for definition in config["provider"]["definition"]
            .as_array_mut()
            .expect("the example should define providers")
        {
            definition["enabled"] = matches!(
                definition["name"].as_str(),
                Some("ollama" | "openai" | "anthropic")
            )
            .into();
        }
        let harness = start(&toml::to_string(&config).expect("valid config")).await;
        let expected = [
            "lfm3:latest",
            "nemotron-3.5-lightning:latest",
            "granite4.2:latest",
            "gemma4:26b",
            "gpt-6-luna",
            "claude-haiku-5-5",
            "gpt-6.1-terra",
            "claude-sonnet-5-5",
            "gpt-6.2-sol",
        ];
        for (request, model) in expected.iter().cycle().take(expected.len() * 2).enumerate() {
            native.reply_to("/v1/messages", 200, anthropic_text("standard"));
            if model.starts_with("claude") {
                native.reply_to("/v1/messages", 200, anthropic_reply());
            }
            let response = harness.chat("cycle", messages(request), stream).await;
            assert_eq!(response.status, 200, "{}", response.body);
            let actual = if stream {
                response.sse()[0]["model"].clone()
            } else {
                response.json()["model"].clone()
            };
            assert_eq!(
                actual, *model,
                "request {request} must take the next filtered ring slot, including tool follow-ups (stream={stream})"
            );
        }
        let local_models: Vec<_> = local
            .seen("/api/chat")
            .iter()
            .map(|body| body["model"].as_str().expect("model id").to_owned())
            .collect();
        assert_eq!(local_models, locals.repeat(2));
        assert_eq!(
            asked_models(&openai),
            ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"].repeat(2)
        );
    }
}

#[tokio::test]
async fn default_order_with_only_openai_and_anthropic_rotates_every_request() {
    for stream in [false, true] {
        let locals = [
            "lfm3:latest",
            "nemotron-3.5-lightning:latest",
            "granite4.2:latest",
            "gemma4:26b",
        ];
        let local = spawn_ollama(&locals, &locals).await;
        let openai = spawn_compat().await;
        let native = spawn_native().await;
        let mut config: toml::Value =
            toml::from_str(&mocked_example(&local, &openai, &native)).expect("valid TOML");
        config["router"]["timeout_estimator"]["enabled"] = true.into();
        config["router"]["timeout_estimator"]["model"] = "claude-haiku-5-5".into();
        for definition in config["provider"]["definition"]
            .as_array_mut()
            .expect("the example should define providers")
        {
            definition["enabled"] =
                matches!(definition["name"].as_str(), Some("openai" | "anthropic")).into();
        }
        let harness = start(&toml::to_string(&config).expect("valid config")).await;
        let expected = [
            "gpt-6-luna",
            "claude-haiku-5-5",
            "gpt-6.1-terra",
            "claude-sonnet-5-5",
            "gpt-6.2-sol",
        ];
        let mut expected_native_models = Vec::new();
        for (request, model) in expected.iter().cycle().take(expected.len() * 2).enumerate() {
            native.reply_to("/v1/messages", 200, anthropic_text("standard"));
            expected_native_models.push("claude-haiku-5-5");
            if model.starts_with("claude") {
                native.reply_to("/v1/messages", 200, anthropic_reply());
                expected_native_models.push(*model);
            }
            let response = harness.chat("cycle", messages(request), stream).await;
            assert_eq!(response.status, 200, "{}", response.body);
            let actual = if stream {
                response.sse()[0]["model"].clone()
            } else {
                response.json()["model"].clone()
            };
            assert_eq!(
                actual, *model,
                "request {request} must take the next OpenAI/Anthropic ring slot, including tool follow-ups (stream={stream})"
            );
        }
        assert_eq!(
            asked_models(&openai),
            ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"].repeat(2)
        );
        let native_models: Vec<_> = native
            .calls("/v1/messages")
            .iter()
            .map(|call| call.body["model"].as_str().expect("model id").to_owned())
            .collect();
        assert_eq!(native_models, expected_native_models);
        assert!(
            local.seen("/api/chat").is_empty(),
            "disabled Ollama must not serve any cycle requests"
        );
        assert!(
            native.calls("/v1beta/models/").is_empty(),
            "disabled Gemini must not serve any cycle requests"
        );
    }
}

/// Clients such as agent CLIs put a date or request id in the system prompt, so every request
/// carries different system text. The ring must still advance.
#[tokio::test]
async fn default_order_with_a_changing_system_prompt_still_rotates() {
    let locals = [
        "lfm3:latest",
        "nemotron-3.5-lightning:latest",
        "granite4.2:latest",
        "gemma4:26b",
    ];
    let local = spawn_ollama(&locals, &locals).await;
    let openai = spawn_compat().await;
    let native = spawn_native().await;
    let mut config: toml::Value =
        toml::from_str(&mocked_example(&local, &openai, &native)).expect("valid TOML");
    config["router"]["timeout_estimator"]["enabled"] = false.into();
    let harness = start(&toml::to_string(&config).expect("valid config")).await;
    let expected = [
        "lfm3:latest",
        "nemotron-3.5-lightning:latest",
        "granite4.2:latest",
        "gemma4:26b",
        "gemini-4-hydrogen",
        "gpt-6-luna",
        "claude-haiku-5-5",
        "gemini-4-neon",
    ];
    for (request, model) in expected.iter().enumerate() {
        native.reply_to("/v1/messages", 200, anthropic_text("standard"));
        match *model {
            m if m.starts_with("gemini") => native.reply(200, gemini_reply()),
            "claude-haiku-5-5" => native.reply_to("/v1/messages", 200, anthropic_reply()),
            _ => {}
        }
        let history = json!([
            {"role": "system", "content": format!("date: 2026-12-{request:02}")},
            {"role": "user", "content": "fix the build"},
        ]);
        let response = harness.chat("cycle", history, false).await;
        assert_eq!(response.status, 200, "{}", response.body);
        assert_eq!(
            response.json()["model"],
            *model,
            "request {request} must advance past the previous model despite a new system prompt"
        );
    }
}

#[tokio::test]
async fn default_config_with_all_four_providers_walks_the_bundled_ring_in_order() {
    let locals = [
        "lfm3:latest",
        "nemotron-3.5-lightning:latest",
        "granite4.2:latest",
        "gemma4:26b",
    ];
    let local = spawn_ollama(&locals, &locals).await;
    let openai = spawn_compat().await;
    let native = spawn_native().await;
    let mut config: toml::Value =
        toml::from_str(&mocked_example(&local, &openai, &native)).expect("valid TOML");
    config["router"]["timeout_estimator"]["enabled"] = true.into();
    config["router"]["timeout_estimator"]["model"] = "claude-haiku-5-5".into();
    let harness = start(&toml::to_string(&config).expect("valid config")).await;
    let expected = [
        "lfm3:latest",
        "nemotron-3.5-lightning:latest",
        "granite4.2:latest",
        "gemma4:26b",
        "gemini-4-hydrogen",
        "gpt-6-luna",
        "claude-haiku-5-5",
        "gemini-4-neon",
        "gpt-6.1-terra",
        "claude-sonnet-5-5",
        "gemini-4-argon",
        "gpt-6.2-sol",
        "gemini-4-carbon",
    ];
    for (request, model) in expected.iter().cycle().take(expected.len() * 2).enumerate() {
        native.reply_to("/v1/messages", 200, anthropic_text("standard"));
        match *model {
            "claude-haiku-5-5" | "claude-sonnet-5-5" => {
                native.reply_to("/v1/messages", 200, anthropic_reply());
            }
            m if m.starts_with("gemini") => native.reply(200, gemini_reply()),
            _ => {}
        }
        let response = harness.chat("cycle", messages(request), false).await;
        assert_eq!(response.status, 200, "{}", response.body);
        assert_eq!(
            response.json()["model"],
            *model,
            "request {request} must take the next ring slot across all four providers"
        );
    }
}

#[tokio::test]
async fn cycle_sends_openai_tool_requests_with_effort_to_responses_and_skips_gemini_quota() {
    for stream in [false, true] {
        let openai = spawn_compat().await;
        let native = spawn_native().await;
        let definitions = [
            provider(
                "openai",
                "openai",
                &openai.url,
                &[("gpt-6-luna", "luna"), ("gpt-6.1-terra", "terra")],
            ),
            provider(
                "gemini",
                "gemini",
                &format!("{}/v1beta", native.url),
                &[("gemini-4-hydrogen", "hydrogen"), ("gemini-4-neon", "neon")],
            ),
            provider(
                "anthropic",
                "anthropic",
                &format!("{}/v1", native.url),
                &[("claude-haiku-5-5", "haiku")],
            ),
        ]
        .concat();
        let harness = start(&configuration(
            &[
                "gemini.hydrogen",
                "openai.luna",
                "anthropic.haiku",
                "gemini.neon",
                "openai.terra",
            ],
            &definitions,
            &levels(
                "openai",
                &[("luna", Some("low")), ("terra", Some("medium"))],
            ),
            &[],
        ))
        .await;
        native.reply_to("/v1beta/models/gemini-4-hydrogen:", 200, gemini_reply());
        native.reply_to("/v1/messages", 200, anthropic_reply());
        native.reply_to(
            "/v1beta/models/gemini-4-neon:",
            429,
            json!({"error":{"message":"Quota exceeded"}}).to_string(),
        );
        native.reply_to("/v1beta/models/gemini-4-hydrogen:", 200, gemini_reply());
        let expected = [
            "gemini-4-hydrogen",
            "gpt-6-luna",
            "claude-haiku-5-5",
            "gpt-6.1-terra",
            "gemini-4-hydrogen",
        ];
        for (turn, model) in expected.into_iter().enumerate() {
            let response = harness.post("/v1/chat/completions", json!({
                "model": "cycle", "messages": messages(turn), "tools": tools(), "stream": stream,
            })).await;
            assert_eq!(response.status, 200, "{model}: {}", response.body);
            let served = if stream {
                response.sse()[0]["model"].clone()
            } else {
                response.json()["model"].clone()
            };
            assert_eq!(served, model, "turn {turn} (stream={stream})");
        }
        assert!(openai.seen("/v1/chat/completions").is_empty());
        let calls = openai.seen("/v1/responses");
        let asked: Vec<Value> = calls.iter().map(|call| call["model"].clone()).collect();
        assert_eq!(asked, ["gpt-6-luna", "gpt-6.1-terra"]);
        for (call, effort) in calls.iter().zip(["low", "medium"]) {
            assert_eq!(call["reasoning"]["effort"], effort);
            assert_eq!(call["tools"][0]["name"], "ls");
            assert!(call["tools"][0].get("function").is_none());
            assert_eq!(call["store"], false);
            assert_eq!(call["stream"], true);
        }
        let luna_input = calls[0]["input"]
            .as_array()
            .expect("responses input is a list");
        assert!(
            luna_input
                .iter()
                .all(|item| item["type"] != "function_call"
                    && item["type"] != "function_call_output"),
            "cycle turns are textualized, so no dangling tool items reach the model"
        );
        let handoff = luna_input.last().expect("handoff note is present");
        assert_eq!(handoff["role"], "user");
        assert!(
            handoff["content"]
                .as_str()
                .is_some_and(|text| text.contains("build failed"))
        );
        assert_eq!(native.calls("/v1beta/models/gemini-4-neon:").len(), 1);
    }
}

#[tokio::test]
async fn each_agent_thread_walks_the_ring_from_its_own_start() {
    let mock = spawn_compat().await;
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    assert_history(&harness, thread_messages("main task", 0), "first").await;
    assert_history(&harness, thread_messages("subagent task", 0), "first").await;
    assert_history(&harness, thread_messages("main task", 0), "second").await;
    assert_history(&harness, thread_messages("subagent task", 0), "second").await;
    assert_history(&harness, thread_messages("subagent task", 0), "third").await;
    assert_history(&harness, thread_messages("main task", 0), "third").await;
}

#[tokio::test]
async fn example_cycles_all_interleaved_models_and_wraps_at_every_effort_level() {
    let locals = [
        "lfm3:latest",
        "nemotron-3.5-lightning:latest",
        "granite4.2:latest",
        "gemma4:26b",
    ];
    let local = spawn_ollama(&locals, &locals).await;
    let openai = spawn_compat().await;
    let native = spawn_native().await;
    let harness = start(&mocked_example(&local, &openai, &native)).await;
    let expected = [
        ("ollama", "lfm3:latest"),
        ("ollama", "nemotron-3.5-lightning:latest"),
        ("ollama", "granite4.2:latest"),
        ("ollama", "gemma4:26b"),
        ("gemini", "gemini-4-hydrogen"),
        ("openai", "gpt-6-luna"),
        ("anthropic", "claude-haiku-5-5"),
        ("gemini", "gemini-4-neon"),
        ("openai", "gpt-6.1-terra"),
        ("anthropic", "claude-sonnet-5-5"),
        ("gemini", "gemini-4-argon"),
        ("openai", "gpt-6.2-sol"),
        ("gemini", "gemini-4-carbon"),
    ];
    // Each model runs at all four levels, with the level also changing mid-cycle.
    for round in 0..4 {
        for (index, (provider_name, model)) in expected.iter().enumerate() {
            let repeats = [0, 2, 3, 4][(round + index) % 4];
            let effort = example_effort(provider_name, repeats);
            match *provider_name {
                "anthropic" => native.reply(200, anthropic_reply()),
                "gemini" => native.reply(200, gemini_reply()),
                _ => {}
            }
            assert_history(&harness, thread_messages("fix the build", repeats), model).await;
            match *provider_name {
                "openai" => {
                    let requests = openai.seen("/v1/chat/completions");
                    let body = requests.last().expect("OpenAI should receive its turn");
                    assert_eq!(
                        body["model"], *model,
                        "the alias should resolve on the wire"
                    );
                    assert_eq!(
                        body["reasoning_effort"].as_str(),
                        effort,
                        "OpenAI should inherit the active provider stage's effort"
                    );
                }
                "anthropic" => {
                    let requests = native.calls("/v1/messages");
                    let call = requests.last().expect("Anthropic should receive its turn");
                    assert_eq!(
                        call.body["model"], *model,
                        "the alias should resolve on the wire"
                    );
                    assert_eq!(
                        call.body["output_config"]["effort"].as_str(),
                        effort,
                        "Anthropic should inherit the active provider stage's effort"
                    );
                }
                "gemini" => {
                    let requests = native.calls("/v1beta/models/");
                    let call = requests.last().expect("Gemini should receive its turn");
                    assert!(
                        call.uri.contains(model),
                        "Gemini should receive the listed model: {}",
                        call.uri
                    );
                    assert!(
                        call.body["generationConfig"]["thinkingConfig"]
                            .get("thinkingLevel")
                            .is_none(),
                        "Gemini must not receive inferred thinking effort: {}",
                        call.body
                    );
                    assert!(
                        call.body.get("reasoning_effort").is_none(),
                        "Gemini must not receive OpenAI effort: {}",
                        call.body
                    );
                }
                "ollama" => {
                    let requests = local.seen("/api/chat");
                    let body = requests.last().expect("Ollama should receive its turn");
                    assert_eq!(
                        body["model"], *model,
                        "the alias should resolve on the wire"
                    );
                    assert!(
                        body.get("effort").is_none()
                            && body.get("reasoning_effort").is_none()
                            && body["options"].get("reasoning_effort").is_none(),
                        "Ollama must not receive inferred effort: {body}"
                    );
                }
                other => panic!("missing wire assertion for {other}"),
            }
        }
    }
    assert_turn(&harness, 0, "lfm3:latest").await;
    assert_eq!(
        local.seen("/api/chat").len(),
        17,
        "all four local models should run once per cycle, then wrap"
    );
    assert_eq!(
        openai.seen("/v1/chat/completions").len(),
        12,
        "disabled OpenRouter entries must not add requests or turns"
    );
    assert_eq!(
        native.calls("/v1/messages").len(),
        8,
        "both enabled Anthropic models should run once per cycle"
    );
    assert_eq!(
        native.calls("/v1beta/models/").len(),
        16,
        "all four Gemini models should run once per cycle"
    );
}

#[tokio::test]
async fn explicit_order_skips_disabled_denied_unknown_and_unlisted_candidates() {
    let mock = spawn_compat().await;
    let native = spawn_native().await;
    let disabled = format!(
        "{}{}",
        provider("disabled", "openai", &mock.url, &[("hidden", "hidden")]),
        provider(
            "anthropic",
            "anthropic",
            &native.url,
            &[("claude-haiku-5-5", "haiku")]
        )
    )
    .replace("enabled = true", "enabled = false");
    let harness = start(&configuration(
        &[
            "unknown.model",
            "disabled.hidden",
            "anthropic.haiku",
            "gateway.blocked",
            "gateway.missing",
            "gateway.two",
            "gateway.one",
        ],
        &format!(
            "{}{disabled}",
            provider("gateway", "openai_compat", &mock.url, MODELS)
        ),
        &levels("gateway", &[("one", None), ("three", None)]),
        &["denied"],
    ))
    .await;
    let turns = [(0, "second"), (2, "first"), (3, "second"), (0, "first")];
    for (repeats, model) in turns {
        assert_history(&harness, thread_messages("fix the build", repeats), model).await;
    }
    assert_eq!(
        asked_models(&mock),
        ["second", "first", "second", "first"],
        "only allowed listed models should be attempted; the profile's third model must not be appended"
    );
    assert!(
        native.calls("/v1/messages").is_empty(),
        "a disabled built-in provider should never be contacted"
    );
}

#[tokio::test]
async fn unusable_explicit_order_does_not_fall_back_to_profile_models() {
    let mock = spawn_compat().await;
    let harness = gateway(&mock, &["gateway.missing", "unknown.model"]).await;
    let response = harness.chat("cycle", messages(0), false).await;
    assert_eq!(
        response.status, 404,
        "an unusable configured order should fail before dispatch: {}",
        response.body
    );
    assert!(
        response.body.contains("no enabled model"),
        "the error should explain why no cycle candidate can run: {}",
        response.body
    );
    assert!(
        asked_models(&mock).is_empty(),
        "valid but unlisted profile models must not be attempted"
    );
}

#[tokio::test]
async fn empty_order_preserves_profile_fallback_and_wraps() {
    let mock = spawn_compat().await;
    let harness = gateway(&mock, &[]).await;
    for model in ["first", "third", "first"] {
        assert_turn(&harness, 0, model).await;
    }
    assert_eq!(
        asked_models(&mock),
        ["first", "third", "first"],
        "only an empty configured order should fall back to profile candidates"
    );
}

#[tokio::test]
async fn failover_resumes_after_the_model_that_served_and_explicit_requests_keep_the_ring() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        for model in ["first", "second"] {
            behavior.model_error_sequences.insert(
                model.into(),
                vec![(401, r#"{"error":{"message":"model denied"}}"#.into())],
            );
        }
    });
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    assert_turn(&harness, 0, "third").await;
    let explicit = harness.chat("gateway.three", messages(0), false).await;
    assert_eq!(
        explicit.status, 200,
        "the intervening explicit request should succeed: {}",
        explicit.body
    );
    for model in ["first", "second", "third"] {
        assert_turn(&harness, 0, model).await;
    }
    assert_eq!(
        asked_models(&mock),
        [
            "first", "second", "third", "third", "first", "second", "third"
        ],
        "the ring should resume after the model that served, explicit requests should claim no slot, and open breakers should not skip a model in cycle"
    );
}

#[tokio::test]
async fn exhausted_cycle_consumes_only_one_scheduled_turn() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        for model in ["first", "second", "third"] {
            behavior.model_error_sequences.insert(
                model.into(),
                vec![(401, r#"{"error":{"message":"model denied"}}"#.into())],
            );
        }
    });
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    let exhausted = harness.chat("cycle", messages(0), false).await;
    assert_eq!(
        exhausted.status, 502,
        "all failed candidates should exhaust the cycle: {}",
        exhausted.body
    );
    assert!(
        exhausted.body.contains("cycle exhausted"),
        "the failure should identify cycle exhaustion: {}",
        exhausted.body
    );
    for model in ["second", "third", "first"] {
        assert_turn(&harness, 0, model).await;
    }
    assert_eq!(
        asked_models(&mock),
        ["first", "second", "third", "second", "third", "first"],
        "a completely failed walk must advance the schedule only once"
    );
}

#[tokio::test]
async fn repeated_selectors_weight_turns_and_each_prompt_takes_the_next_slot() {
    let mock = spawn_compat().await;
    let harness = gateway(
        &mock,
        &["gateway.one", "gateway.two", "gateway.one", "gateway.three"],
    )
    .await;
    for model in ["first", "second", "first", "third", "first", "second"] {
        assert_turn(&harness, 0, model).await;
    }
    mock.set(|behavior| {
        behavior.model_errors.insert(
            "first".into(),
            (401, r#"{"error":{"message":"model denied"}}"#.into()),
        );
    });
    assert_turn(&harness, 0, "third").await;
    assert_turn(&harness, 0, "second").await;
    assert_turn(&harness, 0, "third").await;
    assert_eq!(
        asked_models(&mock),
        [
            "first", "second", "first", "third", "first", "second", "first", "third", "first",
            "second", "first", "third"
        ],
        "a failing slot falls through to the next model within its own prompt; the next prompt resumes after the model that served"
    );
    mock.set(|behavior| {
        for model in ["second", "third"] {
            behavior.model_errors.insert(
                model.into(),
                (401, r#"{"error":{"message":"model denied"}}"#.into()),
            );
        }
    });
    let exhausted = harness.chat("cycle", messages(0), false).await;
    assert_eq!(
        exhausted.status, 502,
        "the failed weighted cycle should exhaust: {}",
        exhausted.body
    );
    assert_eq!(
        &asked_models(&mock)[12..],
        ["first", "second", "third"],
        "duplicate selectors must not duplicate failure attempts within one walk"
    );
}

#[tokio::test]
async fn compat_effort_prefers_exact_stages_then_extrapolates_only_to_supported_models() {
    let mock = spawn_compat().await;
    let models = [
        ("openai/gpt-6-luna", "anchor"),
        ("openai/gpt-6.1-terra", "exact"),
        ("openai/o1", "o1"),
        ("openai/o3-mini", "o3"),
        ("openai/o4-mini", "o4"),
        ("anthropic/claude-haiku-5.5", "haiku"),
        ("google/gemini-4-hydrogen", "hydrogen"),
        ("mistralai/devstral-2512", "other"),
        ("some/o10-model", "near"),
        ("openai/gpt-6.2-sol", "silent"),
    ];
    let harness = start(&configuration(
        &[
            "openrouter.anchor",
            "openrouter.exact",
            "openrouter.o1",
            "openrouter.o3",
            "openrouter.o4",
            "anthropic/claude-haiku-5.5",
            "openrouter.hydrogen",
            "openrouter.other",
            "openrouter.near",
            "openrouter.silent",
        ],
        &provider("openrouter", "openai_compat", &mock.url, &models),
        &levels(
            "openrouter",
            &[
                ("anchor", Some("low")),
                ("exact", Some("high")),
                ("silent", None),
            ],
        ),
        &[],
    ))
    .await;
    let efforts = [
        Some("low"),
        Some("high"),
        Some("low"),
        Some("low"),
        Some("low"),
        Some("low"),
        None,
        None,
        None,
        None,
    ];
    for ((model, _), effort) in models.iter().zip(efforts) {
        let response = harness
            .post(
                "/v1/chat/completions",
                json!({"model": "cycle", "messages": messages(0), "max_tokens": 128}),
            )
            .await;
        assert_eq!(
            response.status, 200,
            "the listed compat model should respond: {}",
            response.body
        );
        assert_eq!(
            response.json()["model"],
            *model,
            "raw OpenRouter IDs containing dots and aliases should preserve order"
        );
        let requests = mock.seen("/v1/chat/completions");
        let body = requests
            .last()
            .expect("the compat model should receive a request");
        assert_eq!(
            body.get("reasoning_effort").and_then(Value::as_str),
            effort,
            "{model} should use exact stage effort (including none), otherwise the provider's first stage only if supported"
        );
        assert_eq!(
            body["max_tokens"], 128,
            "generic compat endpoints must retain their generic token-limit format"
        );
        assert!(
            body.get("max_completion_tokens").is_none(),
            "adding compat effort must not force the OpenAI dialect"
        );
    }
}

#[tokio::test]
async fn provider_without_an_active_stage_receives_no_inferred_effort() {
    let mock = spawn_compat().await;
    let harness = start(&configuration(
        &["gateway.luna"],
        &format!(
            "{}{}",
            provider(
                "gateway",
                "openai_compat",
                &mock.url,
                &[("gpt-6-luna", "luna")]
            ),
            provider("openai", "openai", &mock.url, &[("gpt-6-luna", "luna")])
        ),
        &levels("openai", &[("luna", Some("high"))]),
        &[],
    ))
    .await;
    assert_turn(&harness, 0, "gpt-6-luna").await;
    let requests = mock.seen("/v1/chat/completions");
    let body = requests
        .first()
        .expect("the stage-less provider should still be cycled");
    assert!(
        body.get("reasoning_effort").is_none(),
        "effort must not leak from another provider's stage, even for the same model"
    );
}

#[tokio::test]
async fn auto_uses_enabled_alternate_and_resolves_its_own_model_alias() {
    let primary = spawn_compat().await;
    let alternate = spawn_compat().await;
    let primary_definition = provider(
        "primary",
        "openai_compat",
        &primary.url,
        &[("gpt-6-luna", "shared")],
    )
    .replace("enabled = true", "enabled = false");
    let alternate_definition = provider(
        "alternate",
        "openai_compat",
        &alternate.url,
        &[("gpt-6.1-terra", "shared")],
    );
    let harness = start(&configuration(
        &[],
        &format!("{primary_definition}{alternate_definition}"),
        &alternate_levels("primary", "alternate", "shared", Some("high")),
        &[],
    ))
    .await;

    let response = harness.chat("auto", messages(0), false).await;
    assert_eq!(
        response.status, 200,
        "auto should use the enabled alternate: {}",
        response.body
    );
    assert_eq!(response.json()["model"], "gpt-6.1-terra");
    assert!(
        primary.seen("/v1/chat/completions").is_empty(),
        "a disabled primary must not receive a request"
    );
    let alternate_calls = alternate.seen("/v1/chat/completions");
    assert_eq!(alternate_calls.len(), 1, "the alternate should run once");
    assert_eq!(alternate_calls[0]["model"], "gpt-6.1-terra");
    assert_eq!(
        alternate_calls[0]["reasoning_effort"], "high",
        "the alternate should receive the effort inferred from its own stage"
    );
}

#[tokio::test]
async fn auto_skips_a_disabled_alternate_provider() {
    let primary = spawn_compat().await;
    let alternate = spawn_compat().await;
    primary.set(|behavior| {
        behavior.model_errors.insert(
            "gpt-6-luna".into(),
            (401, r#"{"error":{"message":"primary unavailable"}}"#.into()),
        );
    });
    let alternate_definition = provider(
        "alternate",
        "openai_compat",
        &alternate.url,
        &[("gpt-6.1-terra", "shared")],
    )
    .replace("enabled = true", "enabled = false");
    let harness = start(&configuration(
        &[],
        &format!(
            "{}{}",
            provider(
                "primary",
                "openai_compat",
                &primary.url,
                &[("gpt-6-luna", "shared")]
            ),
            alternate_definition
        ),
        &alternate_levels("primary", "alternate", "shared", None),
        &[],
    ))
    .await;

    let response = harness.chat("auto", messages(0), false).await;
    assert_eq!(
        response.status, 502,
        "auto must not select a disabled alternate provider: {}",
        response.body
    );
    assert_eq!(
        primary.seen("/v1/chat/completions").len(),
        2,
        "the primary is tried once by auto and once by its cycle fallback"
    );
    assert!(
        alternate.seen("/v1/chat/completions").is_empty(),
        "a disabled alternate provider is not a candidate"
    );
}

#[tokio::test]
async fn auto_cloud_tries_alternate_after_primary_failure_with_stage_effort() {
    let primary = spawn_compat().await;
    let alternate = spawn_compat().await;
    primary.set(|behavior| {
        behavior.model_errors.insert(
            "gpt-6-luna".into(),
            (401, r#"{"error":{"message":"primary unavailable"}}"#.into()),
        );
    });
    let harness = start(&configuration(
        &[],
        &format!(
            "{}{}",
            provider(
                "primary",
                "openai_compat",
                &primary.url,
                &[("gpt-6-luna", "shared")]
            ),
            provider(
                "alternate",
                "openai_compat",
                &alternate.url,
                &[("gpt-6.1-terra", "shared")]
            ),
        ),
        &alternate_levels("primary", "alternate", "shared", Some("medium")),
        &[],
    ))
    .await;

    let response = harness.chat("auto:cloud", messages(0), false).await;
    assert_eq!(
        response.status, 200,
        "auto:cloud should fail over to the alternate: {}",
        response.body
    );
    assert_eq!(response.json()["model"], "gpt-6.1-terra");
    assert_eq!(
        primary
            .seen("/v1/chat/completions")
            .first()
            .expect("primary should be tried")["model"],
        "gpt-6-luna",
        "the primary alias should resolve independently"
    );
    let alternate_calls = alternate.seen("/v1/chat/completions");
    assert_eq!(
        alternate_calls.len(),
        1,
        "the alternate should be tried once after failure"
    );
    assert_eq!(alternate_calls[0]["model"], "gpt-6.1-terra");
    assert_eq!(alternate_calls[0]["reasoning_effort"], "medium");
}

#[tokio::test]
async fn empty_order_cycle_tries_alternate_after_primary_failure() {
    let primary = spawn_compat().await;
    let alternate = spawn_compat().await;
    primary.set(|behavior| {
        behavior.model_errors.insert(
            "gpt-6-luna".into(),
            (401, r#"{"error":{"message":"primary unavailable"}}"#.into()),
        );
    });
    let harness = start(&configuration(
        &[],
        &format!(
            "{}{}",
            provider(
                "primary",
                "openai_compat",
                &primary.url,
                &[("gpt-6-luna", "shared")]
            ),
            provider(
                "alternate",
                "openai_compat",
                &alternate.url,
                &[("gpt-6.1-terra", "shared")]
            ),
        ),
        &alternate_levels("primary", "alternate", "shared", Some("low")),
        &[],
    ))
    .await;

    let response = harness.chat("cycle", messages(0), false).await;
    assert_eq!(
        response.status, 200,
        "empty-order cycle should try the stage alternate: {}",
        response.body
    );
    assert_eq!(response.json()["model"], "gpt-6.1-terra");
    assert_eq!(primary.seen("/v1/chat/completions").len(), 1);
    let alternate_calls = alternate.seen("/v1/chat/completions");
    assert_eq!(alternate_calls.len(), 1);
    assert_eq!(
        alternate_calls[0]["reasoning_effort"], "low",
        "the alternate cycle attempt should use effort from this stage"
    );
}

#[tokio::test]
async fn explicit_cycle_order_does_not_append_a_stage_alternate() {
    let primary = spawn_compat().await;
    let alternate = spawn_compat().await;
    primary.set(|behavior| {
        behavior.model_errors.insert(
            "gpt-6-luna".into(),
            (401, r#"{"error":{"message":"primary unavailable"}}"#.into()),
        );
    });
    let harness = start(&configuration(
        &["primary.shared"],
        &format!(
            "{}{}",
            provider(
                "primary",
                "openai_compat",
                &primary.url,
                &[("gpt-6-luna", "shared")]
            ),
            provider(
                "alternate",
                "openai_compat",
                &alternate.url,
                &[("gpt-6.1-terra", "shared")]
            ),
        ),
        &alternate_levels("primary", "alternate", "shared", None),
        &[],
    ))
    .await;

    let response = harness.chat("cycle", messages(0), false).await;
    assert_eq!(
        response.status, 502,
        "the listed primary alone should exhaust: {}",
        response.body
    );
    assert_eq!(primary.seen("/v1/chat/completions").len(), 1);
    assert!(
        alternate.seen("/v1/chat/completions").is_empty(),
        "an explicit order is authoritative and must not inherit profile alternates"
    );
}

#[tokio::test]
async fn inferred_effort_is_not_sent_to_gemini_alternate() {
    let primary = spawn_compat().await;
    let native = spawn_native().await;
    let primary_definition = provider(
        "primary",
        "openai_compat",
        &primary.url,
        &[("gpt-6-luna", "shared")],
    )
    .replace("enabled = true", "enabled = false");
    let gemini_definition = provider(
        "alternate",
        "gemini",
        &format!("{}/v1beta", native.url),
        &[("gemini-4-hydrogen", "shared")],
    );
    let harness = start(&configuration(
        &[],
        &format!("{primary_definition}{gemini_definition}"),
        &alternate_levels("primary", "alternate", "shared", Some("high")),
        &[],
    ))
    .await;
    native.reply(200, gemini_reply());

    let response = harness.chat("auto", messages(0), false).await;
    assert_eq!(
        response.status, 200,
        "Gemini alternate should serve auto: {}",
        response.body
    );
    assert!(primary.seen("/v1/chat/completions").is_empty());
    let requests = native.calls("/v1beta/models/");
    assert_eq!(
        requests.len(),
        1,
        "the Gemini alternate should receive one request"
    );
    assert!(
        requests[0].body["generationConfig"]["thinkingConfig"]
            .get("thinkingLevel")
            .is_none(),
        "a stage effort must not be inferred as Gemini thinking effort"
    );
    assert!(
        requests[0].body.get("reasoning_effort").is_none(),
        "a stage effort must not be sent using OpenAI's effort field"
    );
}

#[tokio::test]
async fn ollama_alternate_receives_no_inferred_effort() {
    let local = spawn_ollama(&["qwen3:latest"], &[]).await;
    let primary = spawn_compat().await;
    let primary_definition = provider(
        "primary",
        "openai_compat",
        &primary.url,
        &[("gpt-6-luna", "shared")],
    )
    .replace("enabled = true", "enabled = false");
    let harness = start(&configuration(
        &[],
        &format!(
            "{primary_definition}{}",
            ollama_provider("local-alt", &local.url, "qwen3:latest", "shared")
        ),
        &alternate_levels("primary", "local-alt", "shared", None),
        &[],
    ))
    .await;

    let response = harness.chat("auto", messages(0), false).await;
    assert_eq!(
        response.status, 200,
        "Ollama alternate should serve auto: {}",
        response.body
    );
    assert!(primary.seen("/v1/chat/completions").is_empty());
    let requests = local.seen("/api/chat");
    assert_eq!(
        requests.len(),
        1,
        "the Ollama alternate should receive one request"
    );
    assert_eq!(requests[0]["model"], "qwen3:latest");
    assert!(
        requests[0].get("effort").is_none()
            && requests[0].get("reasoning_effort").is_none()
            && requests[0]["options"].get("reasoning_effort").is_none(),
        "Ollama must not receive inferred effort"
    );
}

#[tokio::test]
async fn auto_effort_does_not_add_gemini_thinking_effort() {
    let native = spawn_native().await;
    let harness = start(&configuration(
        &[],
        &provider(
            "google",
            "gemini",
            &format!("{}/v1beta", native.url),
            &[("gemini-4-hydrogen", "hydrogen")],
        ),
        &levels("google", &[("hydrogen", Some("high"))]),
        &[],
    ))
    .await;
    for repeats in [0, 2, 3] {
        native.reply(200, gemini_reply());
        let response = harness.chat("auto", messages(repeats), false).await;
        assert_eq!(
            response.status, 200,
            "Gemini should serve auto at every effort level: {}",
            response.body
        );
    }
    let requests = native.calls("/v1beta/models/");
    assert_eq!(
        requests.len(),
        3,
        "each auto request should reach Gemini exactly once"
    );
    for call in requests {
        assert!(
            call.body["generationConfig"]["thinkingConfig"]
                .get("thinkingLevel")
                .is_none(),
            "auto must not turn a profile's effort into Gemini thinking effort: {}",
            call.body
        );
    }
}

fn stage_pairs_levels(stages: &[(&str, &str)]) -> String {
    ["standard", "medium", "extra", "max"]
        .iter()
        .map(|level| {
            let definitions: String = stages
                .iter()
                .enumerate()
                .map(|(index, (primary, alternate))| {
                    format!(
                        "[[profiles.stages]]\nname = \"stage-{index}\"\nprovider = {primary:?}\nalternate_providers = [{alternate:?}]\nmodel = \"shared\"\nprompt = \"draft\"\n"
                    )
                })
                .collect();
            format!("\n[[profiles]]\nname = {level:?}\n{definitions}")
        })
        .collect()
}

fn refusing(mock: &Mock, model: &str) {
    mock.set(|behavior| {
        behavior.model_errors.insert(
            model.into(),
            (401, r#"{"error":{"message":"unavailable"}}"#.into()),
        );
    });
}

#[tokio::test]
async fn stages_sharing_a_primary_pool_their_alternates_in_order() {
    let primary = spawn_compat().await;
    let first = spawn_compat().await;
    let second = spawn_compat().await;
    refusing(&primary, "model-p");
    refusing(&first, "model-a");
    let definitions = [
        provider(
            "primary",
            "openai_compat",
            &primary.url,
            &[("model-p", "shared")],
        ),
        provider(
            "first",
            "openai_compat",
            &first.url,
            &[("model-a", "shared")],
        ),
        provider(
            "second",
            "openai_compat",
            &second.url,
            &[("model-b", "shared")],
        ),
    ]
    .concat();
    let harness = start(&configuration(
        &[],
        &definitions,
        &stage_pairs_levels(&[("primary", "first"), ("primary", "second")]),
        &[],
    ))
    .await;

    let response = harness.chat("cycle", messages(0), false).await;
    assert_eq!(
        response.status, 200,
        "the second stage's alternate should serve after the primary and first alternate fail: {}",
        response.body
    );
    assert_eq!(response.json()["model"], "model-b");
    for (name, mock) in [
        ("primary", &primary),
        ("first", &first),
        ("second", &second),
    ] {
        assert_eq!(
            mock.seen("/v1/chat/completions").len(),
            1,
            "{name} should be tried exactly once"
        );
    }
}

#[tokio::test]
async fn an_alternate_shared_by_two_stages_is_tried_once() {
    // auto:cloud walks once, then falls back to a cycle walk, so it reaches the model twice.
    for (model, walks) in [("cycle", 1), ("auto:cloud", 2)] {
        let left = spawn_compat().await;
        let right = spawn_compat().await;
        let shared = spawn_compat().await;
        refusing(&left, "model-l");
        refusing(&right, "model-r");
        refusing(&shared, "model-x");
        let definitions = [
            provider("left", "openai_compat", &left.url, &[("model-l", "shared")]),
            provider(
                "right",
                "openai_compat",
                &right.url,
                &[("model-r", "shared")],
            ),
            provider(
                "common",
                "openai_compat",
                &shared.url,
                &[("model-x", "shared")],
            ),
        ]
        .concat();
        let harness = start(&configuration(
            &[],
            &definitions,
            &stage_pairs_levels(&[("left", "common"), ("right", "common")]),
            &[],
        ))
        .await;

        let response = harness.chat(model, messages(0), false).await;
        assert_eq!(
            response.status, 502,
            "{model} should report failure when every model refuses: {}",
            response.body
        );
        assert_eq!(
            shared.seen("/v1/chat/completions").len(),
            walks,
            "{model} must try an alternate shared by two stages only once per walk"
        );
    }
}

#[tokio::test]
async fn cycle_wraps_back_to_the_start_after_the_last_enabled_model() {
    let locals = [
        "lfm3:latest",
        "nemotron-3.5-lightning:latest",
        "granite4.2:latest",
        "gemma4:26b",
    ];
    let local = spawn_ollama(&locals, &locals).await;
    let openai = spawn_compat().await;
    let native = spawn_native().await;
    let harness = start(&user_order_config(&local, &openai, &native)).await;
    let expected = [
        "lfm3:latest",
        "nemotron-3.5-lightning:latest",
        "granite4.2:latest",
        "gemma4:26b",
        "gemini-4-hydrogen",
        "gpt-6-luna",
        "claude-haiku-5-5",
        "gemini-4-neon",
        "gpt-6.1-terra",
        "claude-sonnet-5-5",
        "gemini-4-argon",
        "gpt-6.2-sol",
        "gemini-4-carbon",
    ];
    for model in expected.iter().chain(expected.iter()) {
        match *model {
            "gemini-4-hydrogen" | "gemini-4-neon" | "gemini-4-argon" | "gemini-4-carbon" => {
                native.reply(200, gemini_reply());
            }
            "claude-haiku-5-5" | "claude-sonnet-5-5" => {
                native.reply(200, anthropic_reply());
            }
            _ => {}
        }
        let response = harness.chat("cycle", messages(0), false).await;
        assert_eq!(
            response.status, 200,
            "cycle should serve {model}: {}",
            response.body
        );
        assert!(
            response.body.contains(model),
            "cycle should serve {model} next, not the previous model: {}",
            response.body
        );
    }
}

#[tokio::test]
async fn cycle_moves_past_a_failing_gemini_model_to_the_next_enabled_model() {
    let locals = [
        "lfm3:latest",
        "nemotron-3.5-lightning:latest",
        "granite4.2:latest",
        "gemma4:26b",
    ];
    let local = spawn_ollama(&locals, &locals).await;
    let openai = spawn_compat().await;
    let native = spawn_native().await;
    let harness = start(&user_order_config(&local, &openai, &native)).await;
    // Gemini is never scripted: each Gemini slot fails, the next enabled model serves it and
    // the ring resumes after that model, so one full round serves nine models.
    let served = [
        "lfm3:latest",
        "nemotron-3.5-lightning:latest",
        "granite4.2:latest",
        "gemma4:26b",
        "gpt-6-luna",
        "claude-haiku-5-5",
        "gpt-6.1-terra",
        "claude-sonnet-5-5",
        "gpt-6.2-sol",
    ];
    for model in served.iter().chain(served.iter()) {
        if model.starts_with("claude") {
            native.reply(200, anthropic_reply());
        }
        assert_turn(&harness, 0, model).await;
    }
}

#[tokio::test]
async fn the_ring_resumes_after_the_model_that_served_a_failover() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        behavior.model_errors.insert(
            "first".into(),
            (401, r#"{"error":{"message":"model denied"}}"#.into()),
        );
    });
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    for model in ["second", "third", "second", "third"] {
        assert_turn(&harness, 0, model).await;
    }
    assert_eq!(
        asked_models(&mock),
        ["first", "second", "third", "first", "second", "third"],
        "a failed slot falls through within its own prompt; the next prompt resumes after the model that served"
    );
}

#[tokio::test]
async fn streamed_and_system_prefixed_prompts_resume_after_the_model_that_served() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        behavior.model_errors.insert(
            "first".into(),
            (401, r#"{"error":{"message":"model denied"}}"#.into()),
        );
    });
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    let streamed = harness.chat("cycle", messages(0), true).await;
    assert_eq!(
        streamed.status, 200,
        "the streamed prompt should be served: {}",
        streamed.body
    );
    assert_eq!(
        streamed.sse()[0]["model"],
        "second",
        "the streamed prompt should fall through to second"
    );
    let with_system = json!([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "fix the build"},
    ]);
    assert_history(&harness, with_system, "third").await;
    assert_turn(&harness, 0, "second").await;
    assert_eq!(
        asked_models(&mock),
        ["first", "second", "third", "first", "second"],
        "streamed and system-prefixed prompts should resume the ring after the model that served"
    );
}

#[tokio::test]
async fn the_ring_wraps_after_a_failover_that_served_its_last_model() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        behavior.model_errors.insert(
            "second".into(),
            (401, r#"{"error":{"message":"model denied"}}"#.into()),
        );
    });
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    for model in ["first", "third", "first", "third"] {
        assert_turn(&harness, 0, model).await;
    }
    assert_eq!(
        asked_models(&mock),
        ["first", "second", "third", "first", "second", "third"],
        "serving the last ring model after a failover should wrap the next prompt to the start"
    );
}

#[tokio::test]
async fn cycle_rotation_and_failover_do_not_depend_on_sticky_ttl() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        behavior.model_errors.insert(
            "first".into(),
            (401, r#"{"error":{"message":"model denied"}}"#.into()),
        );
    });
    let config = configuration(
        &["gateway.one", "gateway.two", "gateway.three"],
        &provider("gateway", "openai_compat", &mock.url, MODELS),
        &levels("gateway", &[("one", None), ("three", None)]),
        &[],
    )
    .replacen("[router]\n", "[router]\nsticky_ttl_seconds = 0\n", 1);
    let harness = start(&config).await;
    for model in ["second", "third", "second", "third"] {
        assert_turn(&harness, 0, model).await;
    }
    assert_eq!(
        asked_models(&mock),
        ["first", "second", "third", "first", "second", "third"],
        "request-local slots must resume after the serving model even with sticky sessions disabled"
    );
}

#[tokio::test]
async fn the_ring_position_survives_the_sticky_session_lifetime() {
    let mock = spawn_compat().await;
    let config = configuration(
        &["gateway.one", "gateway.two", "gateway.three"],
        &provider("gateway", "openai_compat", &mock.url, MODELS),
        &levels("gateway", &[("one", None), ("three", None)]),
        &[],
    )
    .replacen("[router]\n", "[router]\nsticky_ttl_seconds = 0\n", 1);
    let harness = start(&config).await;
    for model in ["first", "second", "third"] {
        assert_turn(&harness, 0, model).await;
    }
    assert_eq!(
        asked_models(&mock),
        ["first", "second", "third"],
        "the ring must not restart at the first model when its sticky lifetime expires"
    );
}

#[tokio::test]
async fn a_changing_system_prompt_keeps_the_same_ring() {
    let mock = spawn_compat().await;
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    for (index, model) in ["first", "second", "third"].into_iter().enumerate() {
        let history = json!([
            {"role": "system", "content": format!("today is request {index}")},
            {"role": "user", "content": "fix the build"},
        ]);
        assert_history(&harness, history, model).await;
    }
}

#[tokio::test]
async fn cycle_shows_each_failed_model_before_the_answer() {
    for stream in [false, true] {
        let mock = spawn_compat().await;
        mock.set(|behavior| {
            behavior.model_errors.insert(
                "first".into(),
                (401, r#"{"error":{"message":"model denied"}}"#.into()),
            );
        });
        let harness = gateway(&mock, &["gateway.one", "gateway.two"]).await;
        let response = harness.chat("cycle", messages(0), stream).await;
        assert_eq!(
            response.status, 200,
            "second should answer: {}",
            response.body
        );
        let progress = if stream {
            response.sse_text("reasoning_content")
        } else {
            response.json()["choices"][0]["message"]["reasoning_content"]
                .as_str()
                .expect("a cycle failover should report progress")
                .to_owned()
        };
        let failure = progress
            .lines()
            .find(|line| line.contains("trying the next model"))
            .unwrap_or_else(|| panic!("the failed model should be reported: {progress}"));
        assert!(
            failure.contains("cycle:") && failure.contains("first"),
            "the progress line should name the failed model (stream={stream}): {failure}"
        );
    }
}

#[tokio::test]
async fn cycle_with_effort_estimator_visits_every_enabled_model_in_ring_order() {
    let locals = [
        "lfm3:latest",
        "nemotron-3.5-lightning:latest",
        "granite4.2:latest",
        "gemma4:26b",
    ];
    let local = spawn_ollama(&locals, &locals).await;
    let openai = spawn_compat().await;
    let native = spawn_native().await;
    let harness = start(&estimated_order_config(&local, &openai, &native)).await;
    // Gemini is never scripted: each Gemini slot fails, the next enabled model serves it and
    // the ring resumes after that model, so one full round serves nine models.
    let served = [
        "lfm3:latest",
        "nemotron-3.5-lightning:latest",
        "granite4.2:latest",
        "gemma4:26b",
        "gpt-6-luna",
        "claude-haiku-5-5",
        "gpt-6.1-terra",
        "claude-sonnet-5-5",
        "gpt-6.2-sol",
    ];
    for model in served.iter().chain(served.iter()) {
        native.reply_to("/v1/messages", 200, anthropic_text("standard"));
        if model.starts_with("claude") {
            native.reply_to("/v1/messages", 200, anthropic_reply());
        }
        assert_turn(&harness, 0, model).await;
    }
}

#[tokio::test]
async fn a_slow_request_finishing_late_does_not_step_the_ring_back() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        behavior
            .model_delays
            .insert("first".into(), Duration::from_millis(1500));
    });
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    let slow = harness.chat("cycle", messages(0), false);
    let overtaking = async {
        wait_until_asked(&mock, "first").await;
        assert_turn(&harness, 0, "second").await;
        assert_turn(&harness, 0, "third").await;
    };
    let (slow_response, ()) = tokio::join!(slow, overtaking);
    assert_eq!(
        slow_response.status, 200,
        "the slow request should still be served: {}",
        slow_response.body
    );
    assert_turn(&harness, 0, "first").await;
}

#[tokio::test]
async fn concurrent_failover_uses_its_own_slot_in_the_same_thread() {
    let mock = spawn_compat().await;
    deny_first_after_delay(&mock);
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    let slow = harness.chat("cycle", messages(0), false);
    let overtaking = async {
        wait_until_asked(&mock, "first").await;
        assert_turn(&harness, 0, "second").await;
    };
    let (response, ()) = tokio::join!(slow, overtaking);
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.json()["model"], "second");
    assert_turn(&harness, 0, "third").await;
    assert_eq!(asked_models(&mock), ["first", "second", "second", "third"]);
}

#[tokio::test]
async fn an_abandoned_request_still_uses_up_its_ring_slot() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        behavior
            .model_delays
            .insert("first".into(), Duration::from_millis(1500));
    });
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    let abandoned = tokio::time::timeout(
        Duration::from_millis(400),
        harness.chat("cycle", messages(0), false),
    )
    .await;
    assert!(
        abandoned.is_err(),
        "the delayed request should still be running when the client gives up"
    );
    assert_turn(&harness, 0, "second").await;
    assert_turn(&harness, 0, "third").await;
    assert_turn(&harness, 0, "first").await;
}

#[tokio::test]
async fn cycle_sends_an_enabled_cloud_model_and_reports_its_real_failure() {
    let local = spawn_ollama(&[], &[]).await;
    let openai = spawn_compat().await;
    let native = spawn_native().await;
    let mut config: toml::Value =
        toml::from_str(&mocked_example(&local, &openai, &native)).expect("valid TOML");
    config["global"]["cycling_models_order"] = toml::Value::Array(
        ["openai.luna", "anthropic.haiku"]
            .map(toml::Value::from)
            .to_vec(),
    );
    let openai_definition = config["provider"]["definition"]
        .as_array_mut()
        .expect("the example should define providers")
        .iter_mut()
        .find(|definition| definition["name"].as_str() == Some("openai"))
        .expect("the example should define openai");
    openai_definition["base_url"] = "https://api.invalid/v1".into();
    let harness = start(&toml::to_string(&config).expect("the config should serialize")).await;
    native.reply(200, anthropic_reply());
    let response = harness.chat("cycle", messages(0), false).await;
    assert_eq!(
        response.status, 200,
        "haiku should answer after openai fails: {}",
        response.body
    );
    assert_eq!(response.json()["model"], "claude-haiku-5-5");
    let progress = response.json()["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .expect("a cycle failover should report progress")
        .to_owned();
    let failure = progress
        .lines()
        .find(|line| line.contains("trying the next model"))
        .unwrap_or_else(|| panic!("the failed openai model should be reported: {progress}"));
    assert!(
        failure.contains("gpt-6-luna") && !failure.contains("offline"),
        "openai must be attempted and fail on its own error, not be vetoed as offline: {failure}"
    );
}

#[tokio::test]
async fn tool_follow_ups_advance_past_the_model_that_served() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        behavior.model_errors.insert(
            "first".into(),
            (401, r#"{"error":{"message":"model denied"}}"#.into()),
        );
    });
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    assert_turn(&harness, 0, "second").await;
    assert_turn(&harness, 1, "third").await;
    assert_turn(&harness, 0, "second").await;
    assert_eq!(
        asked_models(&mock),
        ["first", "second", "third", "first", "second"],
        "every request, including a tool follow-up, should resume after the model that served"
    );
}

#[tokio::test]
async fn each_request_advances_one_slot_during_a_tool_loop_and_wraps() {
    let mock = spawn_compat().await;
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    for (repeats, model) in [
        (0, "first"),
        (1, "second"),
        (2, "third"),
        (0, "first"),
        (1, "second"),
        (0, "third"),
        (0, "first"),
    ] {
        assert_turn(&harness, repeats, model).await;
    }
    assert_eq!(
        asked_models(&mock),
        [
            "first", "second", "third", "first", "second", "third", "first"
        ],
        "tool follow-ups must not pin the ring to the thread's first model"
    );
}

#[tokio::test]
async fn tool_follow_up_on_a_fresh_thread_claims_one_slot() {
    let mock = spawn_compat().await;
    let harness = gateway(&mock, &["gateway.one", "gateway.two", "gateway.three"]).await;
    let response = harness
        .chat("cycle", thread_messages("fix the build", 1), false)
        .await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.json()["model"], "first");
    assert_turn(&harness, 0, "second").await;
}

/// `first` is denied only after a delay, so a client that leaves early misses the answer.
fn deny_first_after_delay(mock: &Mock) {
    mock.set(|behavior| {
        behavior
            .model_delays
            .insert("first".into(), Duration::from_millis(400));
        behavior.model_errors.insert(
            "first".into(),
            (401, r#"{"error":{"message":"model denied"}}"#.into()),
        );
    });
}

fn cycle_request(client: &reqwest::Client, base: &str, stream: bool) -> reqwest::RequestBuilder {
    client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "cycle", "messages": messages(0), "stream": stream}))
}

/// Drops the client once the mock has recorded `first`, so the request is abandoned mid-flight.
async fn abandon_once_first_is_asked(request: reqwest::RequestBuilder, mock: &Mock) {
    tokio::select! {
        _ = request.send() => panic!("the request should still be waiting on its first model"),
        () = wait_until_asked(mock, "first") => {}
    }
}

/// A streamed response's headers arrive before any model answers, so the stream is read once
/// to prove it opened, then dropped after `first` is asked.
async fn abandon_streamed_once_first_is_asked(request: reqwest::RequestBuilder, mock: &Mock) {
    let mut response = request.send().await.expect("the stream should start");
    assert!(
        response
            .chunk()
            .await
            .expect("the stream should send its selecting comment")
            .is_some(),
        "the stream should open before the first model answers"
    );
    wait_until_asked(mock, "first").await;
    drop(response);
}

/// How the abandoned client holds its connection.
enum Delivery {
    Buffered,
    Streamed,
}

#[tokio::test]
async fn a_streamed_cycle_request_falls_back_after_the_client_disconnects() {
    let mock = spawn_compat().await;
    deny_first_after_delay(&mock);
    let asked = abandon_then_stop(&mock, &["gateway.one", "gateway.two"], Delivery::Streamed).await;
    assert_eq!(
        asked.iter().filter(|model| *model == "second").count(),
        1,
        "the fallback should still reach second after the stream was dropped: {asked:?}"
    );
}

#[tokio::test]
async fn an_abandoned_cycle_request_still_falls_back_to_the_next_model() {
    let mock = spawn_compat().await;
    deny_first_after_delay(&mock);
    let harness = gateway(&mock, &["gateway.one", "gateway.two"]).await;
    abandon_once_first_is_asked(cycle_request(&harness.client, &harness.base, false), &mock).await;
    wait_until_asked(&mock, "second").await;
}

/// Abandons one `cycle` request once `first` is asked, then stops the server. Stopping waits for
/// every request task, so the models asked afterwards are the complete fallback chain.
async fn abandon_then_stop(mock: &Mock, order: &[&str], delivery: Delivery) -> Vec<String> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("the test client should build");
    let definitions = provider("gateway", "openai_compat", &mock.url, MODELS);
    let profiles = levels("gateway", &[("one", None), ("three", None)]);
    let (listen, trigger, server) = run_gateway(&client, order, &definitions, &profiles).await;
    let base = format!("http://{listen}");
    match delivery {
        Delivery::Buffered => {
            abandon_once_first_is_asked(cycle_request(&client, &base, false), mock).await;
        }
        Delivery::Streamed => {
            abandon_streamed_once_first_is_asked(cycle_request(&client, &base, true), mock).await;
        }
    }
    trigger
        .send(())
        .expect("the server should still be running");
    server
        .await
        .expect("the server task should not panic")
        .expect("the server should stop cleanly");
    asked_models(mock)
}

const BIND_ATTEMPTS: usize = 5;

/// Starts `server::run` on a loopback port and returns once `/health` answers.
///
/// `server::run` binds the address itself, so a port probed here can be taken by another process
/// before the bind. A lost race is retried on a fresh port; any other startup failure fails the test.
async fn run_gateway(
    client: &reqwest::Client,
    order: &[&str],
    definitions: &str,
    profiles: &str,
) -> (
    SocketAddr,
    oneshot::Sender<()>,
    JoinHandle<Result<(), ServerError>>,
) {
    for _ in 0..BIND_ATTEMPTS {
        let listen = std::net::TcpListener::bind("127.0.0.1:0")
            .expect("loopback must be available")
            .local_addr()
            .expect("the probe listener should have an address");
        let toml = format!(
            "{}\n[server]\nlisten = {:?}\n{NO_PRICING}",
            configuration(order, definitions, profiles, &[]),
            listen.to_string()
        );
        let mut cfg = Config::from_toml_str(&toml).expect("the shutdown test config should parse");
        cfg.router.ollama_catalog_path = std::env::temp_dir()
            .join(format!(
                "ai-router-test-{}-ollama-models.json",
                uuid::Uuid::new_v4()
            ))
            .to_string_lossy()
            .into_owned();
        let (trigger, stopped) = oneshot::channel::<()>();
        let server = tokio::spawn(ai_router::server::run(cfg, async move {
            stopped
                .await
                .expect("the test keeps the shutdown trigger alive until it stops the server");
        }));
        if wait_until_serving(client, listen, &server).await {
            return (listen, trigger, server);
        }
        let error = server
            .await
            .expect("the server task should not panic")
            .expect_err("a server that stopped before serving should have failed to bind");
        assert!(
            matches!(error, ServerError::Bind { .. }),
            "only a lost port race should be retried: {error}"
        );
    }
    panic!("no loopback port stayed free for the server after {BIND_ATTEMPTS} attempts");
}

/// Polls `/health` until it answers. Returns `false` when the server task has already ended,
/// which means startup failed.
async fn wait_until_serving(
    client: &reqwest::Client,
    listen: SocketAddr,
    server: &JoinHandle<Result<(), ServerError>>,
) -> bool {
    let health = format!("http://{listen}/health");
    for _ in 0..500 {
        if server.is_finished() {
            return false;
        }
        match client.get(&health).send().await {
            Ok(response) if response.status().is_success() => return true,
            // The server task may still be binding; refused connections are expected until it is up.
            _ => tokio::time::sleep(Duration::from_millis(10)).await,
        }
    }
    panic!("the server did not answer /health on {listen} within 5 seconds");
}

#[tokio::test]
async fn shutdown_waits_for_a_request_its_client_abandoned() {
    let mock = spawn_compat().await;
    deny_first_after_delay(&mock);
    let asked = abandon_then_stop(&mock, &["gateway.one", "gateway.two"], Delivery::Buffered).await;
    assert_eq!(
        asked.iter().filter(|model| *model == "second").count(),
        1,
        "shutdown should return only after the abandoned request fell back to second: {asked:?}"
    );
}

#[tokio::test]
async fn an_abandoned_request_that_every_model_refuses_still_ends_cleanly() {
    let mock = spawn_compat().await;
    deny_first_after_delay(&mock);
    mock.set(|behavior| {
        behavior.model_errors.insert(
            "second".into(),
            (401, r#"{"error":{"message":"model denied"}}"#.into()),
        );
    });
    let asked = abandon_then_stop(&mock, &["gateway.one", "gateway.two"], Delivery::Buffered).await;
    assert_eq!(
        asked.iter().filter(|model| *model == "second").count(),
        1,
        "the failed chain should reach second before shutdown returns: {asked:?}"
    );
}

#[tokio::test]
async fn a_streamed_cycle_that_every_model_refuses_ends_with_an_error_chunk() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        for model in ["first", "second"] {
            behavior.model_errors.insert(
                model.into(),
                (401, r#"{"error":{"message":"model denied"}}"#.into()),
            );
        }
    });
    let harness = gateway(&mock, &["gateway.one", "gateway.two"]).await;
    let response = harness.chat("cycle", messages(0), true).await;
    assert_eq!(
        response.status, 200,
        "the stream should open before the models fail: {}",
        response.body
    );
    assert!(
        response.body.contains("[ai-router error:"),
        "the stream should report that every model refused: {}",
        response.body
    );
    assert!(
        response.body.trim_end().ends_with("data: [DONE]"),
        "the stream should end with [DONE] after the error: {}",
        response.body
    );
}

#[tokio::test]
async fn reasoning_none_hides_failover_progress_from_a_streamed_cycle() {
    let mock = spawn_compat().await;
    mock.set(|behavior| {
        behavior.model_errors.insert(
            "first".into(),
            (401, r#"{"error":{"message":"model denied"}}"#.into()),
        );
    });
    let config = format!(
        "{}\n[server]\nreasoning_field = \"none\"\n",
        configuration(
            &["gateway.one", "gateway.two"],
            &provider("gateway", "openai_compat", &mock.url, MODELS),
            &levels("gateway", &[("one", None), ("three", None)]),
            &[],
        )
    );
    let harness = start(&config).await;
    let response = harness.chat("cycle", messages(0), true).await;
    assert_eq!(
        response.status, 200,
        "second should answer: {}",
        response.body
    );
    assert!(
        !response.body.contains("trying the next model"),
        "reasoning_field = none must hide the failover progress: {}",
        response.body
    );
    assert!(
        response.body.trim_end().ends_with("data: [DONE]"),
        "the stream should still end with [DONE]: {}",
        response.body
    );
}
