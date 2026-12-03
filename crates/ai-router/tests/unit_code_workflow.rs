//! Dedicated non-regression tests for the code workflow through the client HTTP API.

use crate::support::*;
use ai_router::config::{Config, ProfileWorkflow, Task};
use ai_router::effort::EffortLevel;
use ai_router::ir::{Conversation, Message, Role};
use ai_router::openai::{Event, Params};
use ai_router::pricing::Bill;
use ai_router::profiles::{Piped, run};
use ai_router::router::App;
use futures_util::TryStreamExt;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;

const CHAT: &str = "/v1/chat/completions";
const ASK: &str = "Write a Rust function that adds two numbers";
const LEVELS: [&str; 4] = ["standard", "medium", "extra", "max"];
const MODELS: [&str; 4] = [
    "gpt-code-standard",
    "gpt-code-medium",
    "gpt-code-extra",
    "gpt-code-max",
];
const EFFORTS: [&str; 4] = ["low", "medium", "high", "xhigh"];
const REFUSAL_STREAM: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"REFUSAL_MARKER I cannot help with that\"}}]}\n\ndata: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\ndata: [DONE]\n\n";
const ARTIFACTS: [&str; 4] = [
    "DOCUMENTATION_ARTIFACT",
    "IMPLEMENTATION_ARTIFACT",
    "TEST_ARTIFACT",
    "PLAN_ARTIFACT",
];
// Stage name, routing-pool index, and a distinctive part of its built-in instruction.
const STAGES: [(&str, usize, &str); 5] = [
    ("plan", 3, "Code workflow: plan before making changes."),
    ("tests", 2, "Code workflow: write or update tests first"),
    (
        "implement",
        1,
        "Code workflow: implement the requested behavior",
    ),
    (
        "docs",
        0,
        "Code workflow: document the implemented solution",
    ),
    ("review", 2, "Code workflow: review and deliver"),
];

const CODE_PROFILE: &str = r#"
[[profiles]]
name = "code"
workflow = "code"
tasks = ["codegen"]

[[profiles.stages]]
name = "plan"
auto_effort = "max"
prompt = "code-plan"
input = "request"
tools = true

[[profiles.stages]]
name = "tests"
auto_effort = "extra"
prompt = "code-tests"
input = "request+previous"
tools = true

[[profiles.stages]]
name = "implement"
auto_effort = "medium"
prompt = "code-implement"
input = "request+previous"
tools = true

[[profiles.stages]]
name = "docs"
auto_effort = "standard"
prompt = "code-docs"
input = "request+previous"
tools = true

[[profiles.stages]]
name = "review"
auto_effort = "extra"
prompt = "code-review"
input = "request+previous"
tools = true
"#;

struct World {
    // Usually clones of one gateway, giving one ordered request log. Separate
    // endpoints let a single phase return tools while preceding phases return text.
    pools: [Mock; 4],
    alternate: Mock,
    local: Mock,
    remote: Mock,
    cloud: Mock,
    gemini: Mock,
    h: Harness,
}

fn provider(name: &str, mock: &Mock, enabled: bool) -> String {
    let models = MODELS.map(|id| format!("{{ id = \"{id}\" }}")).join(", ");
    format!(
        r#"
[[provider.definition]]
name = "{name}"
enabled = {enabled}
backend = "openai_compat"
base_url = "{}"
api_key = "test-key"
models = [{models}]
"#,
        mock.url
    )
}

async fn world() -> World {
    world_with(false, |config| config).await
}

async fn world_with(split_pools: bool, configure: impl FnOnce(String) -> String) -> World {
    let gateway = spawn_compat().await;
    let pools = if split_pools {
        [
            gateway,
            spawn_compat().await,
            spawn_compat().await,
            spawn_compat().await,
        ]
    } else {
        std::array::from_fn(|_| gateway.clone())
    };
    let alternate = spawn_compat().await;
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let cloud = spawn_compat().await;
    let gemini = spawn_compat().await;
    let mut levels = provider("alternate", &alternate, false);
    if !split_pools {
        levels.push_str(&provider("gateway", &pools[0], true));
    }
    for (index, level) in LEVELS.iter().enumerate() {
        text_reply(&pools[index]);
        let name = if split_pools {
            format!("gateway-{level}")
        } else {
            "gateway".to_owned()
        };
        if split_pools {
            levels.push_str(&provider(&name, &pools[index], true));
        }
        levels.push_str(&format!(
            r#"
[[profiles]]
name = "{level}"
[[profiles.stages]]
name = "{level}-candidate"
provider = "{name}"
alternate_providers = ["alternate"]
model = "{}"
effort = "{}"
"#,
            MODELS[index], EFFORTS[index]
        ));
    }
    text_reply(&alternate);
    let config = config_with_levels(
        &local.url,
        &remote.url,
        &cloud.url,
        &gemini.url,
        &levels,
        CODE_PROFILE,
    );
    let h = start(&configure(config)).await;
    World {
        pools,
        alternate,
        local,
        remote,
        cloud,
        gemini,
        h,
    }
}

fn text_reply(mock: &Mock) {
    mock.set(|behavior| {
        behavior.raw = None;
        behavior.reply = Reply::PerModel(
            MODELS
                .iter()
                .zip(ARTIFACTS)
                .map(|(model, artifact)| ((*model).to_owned(), artifact.to_owned()))
                .collect(),
        );
    });
}

fn tool_reply(mock: &Mock, path: &str) {
    mock.set(|behavior| {
        behavior.raw = None;
        behavior.reply = Reply::ToolCall {
            name: "read_file".into(),
            args: json!({"path": path}),
        };
    });
}

fn conversation() -> Value {
    json!([
        {"role": "system", "content": "CLIENT_SYSTEM: preserve the public API."},
        {"role": "user", "content": "CLIENT_CONTEXT: the target is src/math.rs."},
        {"role": "assistant", "content": "CLIENT_ASSISTANT: I will inspect the existing file."},
        {"role": "assistant", "content": null, "tool_calls": [{
            "id": "rt_history", "type": "function",
            "function": {"name": "read_file", "arguments": "{\"path\":\"src/math.rs\"}"}
        }]},
        {"role": "tool", "tool_call_id": "rt_history", "content": "CLIENT_TOOL_RESULT: the file is empty."},
        {"role": "user", "content": ASK}
    ])
}

fn client_tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "read_file", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]
        }}},
        {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "run_tests", "parameters": {"type": "object"}}}
    ])
}

fn direct_run(app: Arc<App>, task: Option<Task>, conversation: Conversation) -> Piped {
    let profile = app
        .cfg
        .profiles
        .iter()
        .find(|profile| profile.name == "code")
        .expect("the test config must include the code profile")
        .clone();
    run(
        app,
        profile,
        None,
        task,
        conversation,
        Params::default(),
        Bill::default(),
    )
}

async fn request(w: &World, model: &str, messages: &Value, stream: bool) -> Resp {
    w.h.post(
        CHAT,
        json!({"model": model, "messages": messages, "tools": client_tools(), "stream": stream}),
    )
    .await
}

fn answer(response: &Resp, stream: bool) -> String {
    assert_eq!(response.status, 200, "{}", response.body);
    if stream {
        assert!(response.body.contains("data: [DONE]"), "{}", response.body);
        response.streamed_answer()
    } else {
        response.answer()
    }
}

fn assert_no_legacy_calls(w: &World) {
    assert_eq!(w.local.count("/api/chat"), 0, "no local answer/estimator");
    assert_eq!(w.remote.count("/api/chat"), 0, "no remote answer/estimator");
    assert_eq!(w.cloud.count(CHAT), 0, "no cloud answer/estimator");
    assert_eq!(w.gemini.count(CHAT), 0, "no Gemini answer/estimator");
}

fn is_classifier(body: &Value) -> bool {
    body["messages"]
        .to_string()
        .contains("ai-router code-mode classifier")
}

fn pool_counts(w: &World) -> [usize; 4] {
    std::array::from_fn(|index| {
        w.pools[index]
            .seen(CHAT)
            .iter()
            .filter(|body| body["model"] == MODELS[index] && !is_classifier(body))
            .count()
    })
}

fn last_request(w: &World, pool: usize) -> Value {
    w.pools[pool]
        .seen(CHAT)
        .pop()
        .expect("the phase should have called its gateway")
}

fn assert_history(body: &Value, original: &Value) {
    let sent = body["messages"].as_array().expect("backend messages");
    let mut remaining = sent.as_slice();
    for message in original.as_array().expect("client messages") {
        let position = remaining.iter().position(|candidate| {
            candidate["role"] == message["role"]
                && if message["tool_calls"].is_array() {
                    candidate["tool_calls"][0]["function"] == message["tool_calls"][0]["function"]
                } else {
                    candidate["content"] == message["content"]
                }
        });
        let index = position.unwrap_or_else(|| {
            panic!("client message must survive in order: {message}\nbackend: {body}")
        });
        remaining = &remaining[index + 1..];
    }
}

fn assert_stage(body: &Value, stage: usize, prior_stages: usize) {
    let instruction = body["messages"]
        .as_array()
        .expect("backend messages")
        .iter()
        .filter_map(|message| message["content"].as_str())
        .find(|text| text.contains(STAGES[stage].2))
        .unwrap_or_else(|| panic!("missing {} instruction: {body}", STAGES[stage].0));
    assert_eq!(instruction.matches(STAGES[stage].2).count(), 1);
    let mut previous_position = 0;
    for (name, pool, _) in STAGES.iter().take(prior_stages) {
        let position = instruction
            .find(ARTIFACTS[*pool])
            .unwrap_or_else(|| panic!("missing {name} artifact: {instruction}"));
        assert!(position >= previous_position, "artifacts must stay ordered");
        // Accept Markdown or plain-text headings, but require a label next to
        // the artifact rather than a stray phase name elsewhere in the prompt.
        let label = instruction[..position]
            .lines()
            .rev()
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            label.contains(name),
            "unlabeled {name} artifact: {instruction}"
        );
        previous_position = position;
    }
    assert_eq!(
        body["tools"],
        client_tools(),
        "stage tools must reach the client backend"
    );
}

fn assert_pipeline(mock: &Mock, original: &Value) {
    let all_calls = mock.seen(CHAT);
    let classifier = all_calls
        .iter()
        .find(|body| is_classifier(body))
        .expect("code-mode workflow must classify the request first");
    assert_eq!(classifier["reasoning_effort"], "low");
    assert!(
        classifier["tools"]
            .as_array()
            .is_none_or(|tools| tools.is_empty())
    );
    let calls = all_calls
        .into_iter()
        .filter(|body| !is_classifier(body))
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 5, "exactly five stage calls: {calls:#?}");
    for (stage, (_, pool, _)) in STAGES.iter().enumerate() {
        assert_eq!(calls[stage]["model"], MODELS[*pool], "stage {stage}");
        assert_eq!(calls[stage]["reasoning_effort"], EFFORTS[*pool]);
        assert_history(&calls[stage], original);
        assert_stage(&calls[stage], stage, stage);
    }
}

fn tool_message(response: &Resp, stream: bool) -> Value {
    assert_eq!(response.status, 200, "{}", response.body);
    let calls = if stream {
        let events = response.sse();
        assert!(
            events
                .iter()
                .any(|event| event["choices"][0]["finish_reason"] == "tool_calls")
        );
        assert!(response.body.contains("data: [DONE]"));
        events
            .iter()
            .filter_map(|event| event["choices"][0]["delta"]["tool_calls"].as_array())
            .flatten()
            .cloned()
            .map(|mut call| {
                call.as_object_mut()
                    .expect("tool call object")
                    .remove("index");
                call
            })
            .collect::<Vec<_>>()
    } else {
        let body = response.json();
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls", "{body}");
        body["choices"][0]["message"]["tool_calls"]
            .as_array()
            .expect("intermediate tools must be returned to the client")
            .clone()
    };
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0]["function"]["name"], "read_file");
    assert!(calls[0]["id"].as_str().is_some_and(|id| !id.is_empty()));
    json!({"role": "assistant", "content": null, "tool_calls": calls})
}

fn complete_tool(messages: &mut Value, assistant: Value, result: &str) {
    let id = assistant["tool_calls"][0]["id"].clone();
    let client_messages = messages.as_array_mut().expect("client messages");
    client_messages.push(assistant);
    client_messages.push(json!({"role": "tool", "tool_call_id": id, "content": result}));
}

#[test]
fn example_code_workflow_defaults_use_auto_effort_not_fixed_providers() {
    let config = Config::from_toml_str(include_str!("../../../config.example.toml"))
        .expect("the example config must be valid");
    let code = config
        .profiles
        .iter()
        .find(|profile| profile.name == "code")
        .expect("code profile");
    assert_eq!(code.workflow, Some(ProfileWorkflow::Code));
    assert_eq!(code.stages.len(), STAGES.len());
    for (stage, (name, pool, _)) in code.stages.iter().zip(STAGES) {
        assert_eq!(stage.name, name);
        assert_eq!(stage.prompt, format!("code-{name}"));
        assert_eq!(stage.auto_effort, Some(EffortLevel::ALL[pool]));
        assert!(stage.model.is_empty());
        assert!(stage.provider.is_none());
        assert!(stage.tier.is_none());
        assert!(stage.effort.is_none());
        assert!(stage.tools, "{name} must be able to request client tools");
    }
}

async fn hello_uses_standard(stream: bool) {
    let w = world_with(false, |config| {
        config.replace(
            "[router.timeout_estimator]\nenabled = false",
            "[router.timeout_estimator]\nenabled = true\nmodel = \"claude-haiku-5-5\"",
        )
    })
    .await;
    w.pools[0].set(|behavior| behavior.classifier_reply = Some("CHITCHAT".into()));
    let response =
        w.h.chat(
            "profile/code",
            json!([{"role": "user", "content": "hello"}]),
            stream,
        )
        .await;
    assert_eq!(answer(&response, stream), ARTIFACTS[0]);
    let all_calls = w.pools[0].seen(CHAT);
    let classifier = all_calls
        .iter()
        .find(|body| is_classifier(body))
        .expect("code-mode request must be classified");
    assert_eq!(classifier["reasoning_effort"], "low");
    assert!(
        classifier["tools"]
            .as_array()
            .is_none_or(|tools| tools.is_empty())
    );
    let calls = all_calls
        .into_iter()
        .filter(|body| !is_classifier(body))
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 1, "chitchat bypasses the five-stage workflow");
    assert_eq!(calls[0]["model"], MODELS[0]);
    assert_eq!(calls[0]["reasoning_effort"], EFFORTS[0]);
    assert!(!calls[0].to_string().contains("Code workflow:"));
    assert_no_legacy_calls(&w);
    assert_eq!(w.alternate.count(CHAT), 0);
}

#[tokio::test]
async fn explicit_code_hello_uses_one_standard_call_without_an_estimator() {
    hello_uses_standard(false).await;
}

#[tokio::test]
async fn streamed_explicit_code_hello_uses_one_standard_call_without_an_estimator() {
    hello_uses_standard(true).await;
}

#[tokio::test]
async fn classifier_chitchat_decision_overrides_code_keywords() {
    let w = world().await;
    w.pools[0].set(|behavior| behavior.classifier_reply = Some("CHITCHAT".into()));
    let response =
        w.h.chat(
            "profile/code",
            json!([{
                "role": "user",
                "content": "Write a Rust function that adds two numbers"
            }]),
            false,
        )
        .await;

    assert_eq!(answer(&response, false), ARTIFACTS[0]);
    let calls = w.pools[0]
        .seen(CHAT)
        .into_iter()
        .filter(|body| !is_classifier(body))
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 1, "chitchat bypasses the code stages");
    assert_eq!(calls[0]["model"], MODELS[0]);
    assert_eq!(calls[0]["reasoning_effort"], EFFORTS[0]);
    assert!(!calls[0].to_string().contains("Code workflow:"));
}

async fn coding_pipeline(model: &str, stream: bool) {
    let w = world().await;
    let original = conversation();
    let response = request(&w, model, &original, stream).await;
    assert_eq!(
        answer(&response, stream),
        ARTIFACTS[2],
        "only review text is client-visible"
    );
    assert_eq!(response.header("x-ai-router-profile"), "code");
    assert_pipeline(&w.pools[0], &original);
    assert_eq!(
        w.alternate.count(CHAT),
        0,
        "disabled alternate must never be called"
    );
    assert_no_legacy_calls(&w);
}

#[tokio::test]
async fn direct_code_run_classifies_locally_and_does_not_resume_an_orphan_tool_result() {
    let w = world().await;
    let conversation = Conversation {
        messages: vec![
            Message::text(Role::User, ASK),
            Message::text(Role::Tool, "orphan tool result"),
        ],
        tools: vec![],
    };
    let piped = direct_run(Arc::clone(&w.h.app), None, conversation);
    let events = piped
        .stream
        .try_collect::<Vec<_>>()
        .await
        .expect("the direct code workflow should complete");
    let visible = events
        .iter()
        .filter_map(|event| match event {
            Event::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .collect::<String>();

    assert!(visible.contains(ARTIFACTS[2]), "{visible}");
    let plan = w.pools[3]
        .seen(CHAT)
        .into_iter()
        .find(|body| body["messages"].to_string().contains("Code workflow: plan"))
        .expect("a dangling tool result should start the workflow at plan");
    assert_eq!(plan["model"], MODELS[3]);
    assert_eq!(pool_counts(&w), [1, 1, 2, 1]);
}

#[tokio::test]
async fn direct_code_chat_uses_standard_routing_and_reports_failures() {
    let w = world().await;
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, "hello")],
        tools: vec![],
    };
    let piped = direct_run(Arc::clone(&w.h.app), Some(Task::Chat), conversation.clone());
    let events = piped
        .stream
        .try_collect::<Vec<_>>()
        .await
        .expect("chat should route to the standard pool");
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Text(text) if text == ARTIFACTS[0]))
    );
    assert_eq!(w.pools[0].count(CHAT), 1);
    assert!(
        !w.pools[0].seen(CHAT)[0]["messages"]
            .to_string()
            .contains("Code workflow:")
    );

    let failed = world().await;
    failed.pools[0].set(|behavior| {
        behavior
            .model_errors
            .insert(MODELS[0].into(), (503, "chat backend unavailable".into()));
    });
    let failed_piped = direct_run(Arc::clone(&failed.h.app), Some(Task::Chat), conversation);
    let result = failed_piped.stream.try_collect::<Vec<_>>().await;
    let failed_error = match result {
        Ok(unexpected_events) => panic!("chat unexpectedly succeeded: {unexpected_events:?}"),
        Err(error) => error,
    };
    assert!(
        failed_error
            .to_string()
            .contains("chat backend unavailable"),
        "{failed_error}"
    );
}

#[tokio::test]
async fn direct_code_chat_reports_missing_standard_effort_candidates() {
    let w = world().await;
    let mut config = w.h.app.cfg.clone();
    config.profiles.retain(|profile| profile.name != "standard");
    let app = Arc::new(new_app(config).expect("test config should build without standard"));
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, "hello")],
        tools: vec![],
    };
    let piped = direct_run(app, Some(Task::Chat), conversation);
    let result = piped.stream.try_collect::<Vec<_>>().await;
    let error = match result {
        Ok(events) => panic!("chat unexpectedly succeeded: {events:?}"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("standard"), "{error}");
}

#[tokio::test]
async fn direct_code_workflow_reports_missing_auto_effort_candidates() {
    let w = world().await;
    let mut config = w.h.app.cfg.clone();
    config.profiles.retain(|profile| profile.name != "max");
    let app = Arc::new(new_app(config).expect("test config should build without max"));
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, ASK)],
        tools: vec![],
    };
    let piped = direct_run(app, Some(Task::Codegen), conversation);
    let result = piped.stream.try_collect::<Vec<_>>().await;
    let error = match result {
        Ok(events) => panic!("code workflow unexpectedly succeeded: {events:?}"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("max"), "{error}");
}

#[tokio::test]
async fn buffered_coding_runs_five_ordered_pools_and_retains_labeled_artifacts_and_history() {
    coding_pipeline("profile/code", false).await;
}

#[tokio::test]
async fn streamed_coding_runs_five_ordered_pools_and_retains_labeled_artifacts_and_history() {
    coding_pipeline("profile/code", true).await;
}

#[tokio::test]
async fn auto_selects_the_code_workflow_for_coding() {
    coding_pipeline("auto", false).await;
}

#[tokio::test]
async fn streamed_auto_selects_the_code_workflow_for_coding() {
    coding_pipeline("auto", true).await;
}

#[tokio::test]
async fn auto_local_keeps_classifier_and_every_code_stage_on_lan() {
    let w = world().await;
    let original = conversation();
    let response = request(&w, "auto:local", &original, false).await;

    assert_eq!(answer(&response, false), format!("reply from {QWEN}"));
    assert_eq!(response.header("x-ai-router-profile"), "code");
    let lan_calls = w.local.seen("/api/chat").len() + w.remote.seen("/api/chat").len();
    assert_eq!(lan_calls, 6, "one classifier call and five code stages");
    let classifier_calls = w
        .local
        .seen("/api/chat")
        .into_iter()
        .chain(w.remote.seen("/api/chat"))
        .filter(is_classifier)
        .count();
    assert_eq!(
        classifier_calls, 1,
        "the intent decision must also stay on LAN"
    );
    for pool in &w.pools {
        assert_eq!(
            pool.count(CHAT),
            0,
            "auto:local must not use effort cloud pools"
        );
    }
    assert_eq!(w.alternate.count(CHAT), 0);
    assert_eq!(w.cloud.count(CHAT), 0);
    assert_eq!(w.gemini.count(CHAT), 0);
}

#[tokio::test]
async fn auto_local_keeps_chitchat_classifier_and_reply_on_lan() {
    let w = world().await;
    w.local
        .set(|behavior| behavior.classifier_reply = Some("CHITCHAT".into()));
    w.remote
        .set(|behavior| behavior.classifier_reply = Some("CHITCHAT".into()));
    let response =
        w.h.chat(
            "auto:local",
            json!([{"role": "user", "content": "hello"}]),
            false,
        )
        .await;

    assert_eq!(answer(&response, false), format!("reply from {QWEN}"));
    let lan_calls = w.local.seen("/api/chat").len() + w.remote.seen("/api/chat").len();
    assert_eq!(lan_calls, 2, "one classifier call and one low-effort reply");
    assert_eq!(
        w.local
            .seen("/api/chat")
            .into_iter()
            .chain(w.remote.seen("/api/chat"))
            .filter(is_classifier)
            .count(),
        1
    );
    for pool in &w.pools {
        assert_eq!(
            pool.count(CHAT),
            0,
            "auto:local must not use effort cloud pools"
        );
    }
    assert_eq!(w.alternate.count(CHAT), 0);
    assert_eq!(w.cloud.count(CHAT), 0);
    assert_eq!(w.gemini.count(CHAT), 0);
}

#[tokio::test]
async fn classifier_decision_routes_question_form_coding_request_to_workflow() {
    let w = world().await;
    let original = json!([{
        "role": "user",
        "content": "Why does the parser panic on empty input?"
    }]);
    let response = request(&w, "auto", &original, false).await;

    assert_eq!(answer(&response, false), ARTIFACTS[2]);
    assert_eq!(response.header("x-ai-router-profile"), "code");
    assert_pipeline(&w.pools[0], &original);
}

#[tokio::test]
async fn invalid_classifier_output_fails_closed_without_running_code_stages() {
    let w = world().await;
    w.pools[0].set(|behavior| behavior.classifier_reply = Some("uncertain".into()));
    let response =
        w.h.chat(
            "profile/code",
            json!([{"role": "user", "content": "hello"}]),
            false,
        )
        .await;

    assert_eq!(response.status, 502, "{}", response.body);
    assert!(response.body.contains("invalid label"), "{}", response.body);
    assert_eq!(pool_counts(&w), [0; 4]);
    assert_eq!(w.pools[0].count(CHAT), 1, "only the classifier should run");
}

#[tokio::test]
async fn public_classifier_returns_its_label_and_propagates_route_and_label_failures() {
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, ASK)],
        tools: vec![],
    };
    let w = world().await;
    let task = ai_router::profiles::classify_code_intent(&w.h.app, &conversation, &Bill::default())
        .await
        .expect("the public classifier should return the backend's coding label");
    assert_eq!(task, ai_router::config::Task::Codegen);
    let classifier = w.pools[0]
        .seen(CHAT)
        .into_iter()
        .find(is_classifier)
        .expect("public classification must use the classifier prompt");
    assert_eq!(classifier["reasoning_effort"], "low");

    let invalid = world().await;
    invalid.pools[0].set(|behavior| behavior.classifier_reply = Some("not a task".into()));
    let error =
        ai_router::profiles::classify_code_intent(&invalid.h.app, &conversation, &Bill::default())
            .await
            .expect_err("an unrecognized label must fail classification");
    assert!(error.to_string().contains("invalid label"), "{error}");

    let failed = world().await;
    failed.pools[0].set(|behavior| {
        behavior.model_errors.insert(
            MODELS[0].into(),
            (503, "classifier provider unavailable".into()),
        );
    });
    let failed_error =
        ai_router::profiles::classify_code_intent(&failed.h.app, &conversation, &Bill::default())
            .await
            .expect_err("a classifier route failure must be surfaced");
    assert!(
        failed_error
            .to_string()
            .contains("classifier provider unavailable"),
        "{failed_error}"
    );
}

#[tokio::test]
async fn public_classifier_enforces_its_deadline() {
    let w = world_with(false, |config| {
        config.replace(
            "[router.timeout_estimator]\nenabled = false",
            "[router.timeout_estimator]\nenabled = false\ntimeout_seconds = 1",
        )
    })
    .await;
    w.pools[0].set(|behavior| {
        behavior
            .model_delays
            .insert(MODELS[0].into(), Duration::from_millis(1_200));
    });
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, ASK)],
        tools: vec![],
    };

    let error =
        ai_router::profiles::classify_code_intent(&w.h.app, &conversation, &Bill::default())
            .await
            .expect_err("the delayed classifier must exceed its one-second deadline");
    assert!(
        error
            .to_string()
            .contains("classification exceeded its deadline"),
        "{error}"
    );
}

async fn tool_continuation(stream: bool) {
    let w = world_with(true, |config| config).await;
    let mut messages = conversation();
    tool_reply(&w.pools[3], "src/math.rs");
    let first_response = request(&w, "profile/code", &messages, stream).await;
    let first_assistant = tool_message(&first_response, stream);
    assert_eq!(
        pool_counts(&w),
        [0, 0, 0, 1],
        "planning tools must pause the workflow"
    );
    assert_eq!(
        answer(&first_response, stream),
        "",
        "tool responses must not invent a text deliverable"
    );
    assert_stage(&last_request(&w, 3), 0, 0);
    complete_tool(
        &mut messages,
        first_assistant,
        "PLAN_READ_RESULT: existing implementation",
    );

    text_reply(&w.pools[3]);
    tool_reply(&w.pools[2], "tests/math.rs");
    let second_response = request(&w, "profile/code", &messages, stream).await;
    let second_assistant = tool_message(&second_response, stream);
    assert_eq!(
        pool_counts(&w),
        [0, 0, 1, 2],
        "resume plan, then pause tests"
    );
    assert_history(&last_request(&w, 3), &messages);
    assert_stage(&last_request(&w, 3), 0, 0);
    assert_stage(&last_request(&w, 2), 1, 1);
    complete_tool(
        &mut messages,
        second_assistant,
        "TEST_READ_RESULT: existing tests",
    );

    text_reply(&w.pools[2]);
    let final_response = request(&w, "profile/code", &messages, stream).await;
    assert_eq!(answer(&final_response, stream), ARTIFACTS[2]);
    assert_eq!(final_response.header("x-ai-router-profile"), "code");
    assert_eq!(
        pool_counts(&w),
        [1, 1, 3, 2],
        "tests must resume without replanning"
    );
    let test_calls = w.pools[2].seen(CHAT);
    assert_history(&test_calls[1], &messages);
    assert_stage(&test_calls[1], 1, 1);
    assert_history(&test_calls[2], &messages);
    assert_stage(&test_calls[2], 4, 4);
    assert_no_legacy_calls(&w);
    assert_eq!(w.alternate.count(CHAT), 0);
}

#[tokio::test]
async fn buffered_intermediate_tools_return_to_the_client_and_resume_the_same_stage() {
    tool_continuation(false).await;
}

#[tokio::test]
async fn streamed_intermediate_tools_return_to_the_client_and_resume_the_same_stage() {
    tool_continuation(true).await;
}

async fn stage_escalation(stage: usize, escalated_pools: &[usize]) {
    let w = world_with(true, |config| config).await;
    let base = STAGES[stage].1;
    let mut messages = conversation();
    tool_reply(&w.pools[base], "src/math.rs");
    let initial_response = request(&w, "profile/code", &messages, false).await;
    let mut assistant = tool_message(&initial_response, false);
    assert_stage(&last_request(&w, base), stage, stage);
    for mock in &w.pools {
        tool_reply(mock, "src/math.rs");
    }

    for (index, pool) in escalated_pools.iter().copied().enumerate() {
        complete_tool(
            &mut messages,
            assistant,
            "CLIENT_EXECUTED: still needs work",
        );
        let before = pool_counts(&w);
        // Return a different argument batch on the last capped attempt. The
        // following request must reset to the phase base, not global Standard.
        if index + 1 == escalated_pools.len() {
            tool_reply(&w.pools[pool], "src/other.rs");
        }
        let continuation_response = request(&w, "profile/code", &messages, false).await;
        assistant = tool_message(&continuation_response, false);
        let mut expected = before;
        expected[pool] += 1;
        assert_eq!(
            pool_counts(&w),
            expected,
            "continuation {index}: no stage may restart or advance"
        );
        let sent = last_request(&w, pool);
        assert_eq!(sent["model"], MODELS[pool]);
        assert_eq!(sent["reasoning_effort"], EFFORTS[pool]);
        assert_stage(&sent, stage, stage);
        assert_history(&sent, &messages);
    }

    complete_tool(&mut messages, assistant, "CLIENT_EXECUTED: changed batch");
    let before = pool_counts(&w);
    let changed_batch_response = request(&w, "profile/code", &messages, false).await;
    let changed_batch_assistant = tool_message(&changed_batch_response, false);
    let mut expected = before;
    expected[base] += 1;
    assert_eq!(
        pool_counts(&w),
        expected,
        "changed arguments reset to this phase's base pool"
    );
    assert_stage(&last_request(&w, base), stage, stage);

    complete_tool(
        &mut messages,
        changed_batch_assistant,
        "CLIENT_EXECUTED: done",
    );
    for mock in &w.pools {
        text_reply(mock);
    }
    let final_response = request(&w, "profile/code", &messages, false).await;
    assert_eq!(answer(&final_response, false), ARTIFACTS[2]);
    assert_stage(&last_request(&w, 2), 4, 4);
    assert_no_legacy_calls(&w);
}

#[tokio::test]
async fn tests_escalate_extra_to_max_and_changed_arguments_reset_to_extra() {
    stage_escalation(1, &[2, 3, 3]).await;
}

#[tokio::test]
async fn implementation_escalates_medium_extra_max_and_resets_to_medium() {
    stage_escalation(2, &[1, 2, 3, 3]).await;
}

#[tokio::test]
async fn docs_escalate_standard_medium_extra_max_and_reset_before_review() {
    stage_escalation(3, &[0, 1, 2, 3, 3]).await;
}

#[tokio::test]
async fn tool_ids_keep_same_thread_workflows_at_their_own_stages() {
    let w = world_with(true, |config| config).await;
    let mut first = conversation();
    first
        .as_array_mut()
        .expect("messages")
        .last_mut()
        .expect("request")["content"] = json!(format!("{ASK}. First task."));
    let mut second = conversation();
    second
        .as_array_mut()
        .expect("messages")
        .last_mut()
        .expect("request")["content"] = json!(format!("{ASK}. Second task."));

    tool_reply(&w.pools[0], "first-task.rs");
    let first_response = request(&w, "profile/code", &first, false).await;
    let first_call = tool_message(&first_response, false);
    tool_reply(&w.pools[3], "second-task.rs");
    let second_response = request(&w, "profile/code", &second, false).await;
    let second_call = tool_message(&second_response, false);
    assert_ne!(
        first_call["tool_calls"][0]["id"],
        second_call["tool_calls"][0]["id"]
    );

    complete_tool(&mut first, first_call, "FIRST_TASK_RESULT");
    text_reply(&w.pools[0]);
    let before = pool_counts(&w);
    let resumed_first_response = request(&w, "profile/code", &first, false).await;
    assert_eq!(answer(&resumed_first_response, false), ARTIFACTS[2]);
    assert_eq!(
        pool_counts(&w),
        [before[0] + 1, before[1], before[2] + 1, before[3]]
    );
    assert_stage(&last_request(&w, 0), 3, 3);
    assert_history(&last_request(&w, 0), &first);

    complete_tool(&mut second, second_call, "SECOND_TASK_RESULT");
    text_reply(&w.pools[3]);
    let resumed_second_response = request(&w, "profile/code", &second, false).await;
    assert_eq!(answer(&resumed_second_response, false), ARTIFACTS[2]);
    assert_stage(&last_request(&w, 3), 0, 0);
    assert_history(&last_request(&w, 3), &second);
    assert!(
        !last_request(&w, 3)
            .to_string()
            .contains("FIRST_TASK_RESULT")
    );
}

#[tokio::test]
async fn expired_tool_continuation_does_not_resume_stale_stage_state() {
    let w = world_with(true, |config| {
        config.replace(
            "log_decisions = \"\"",
            "log_decisions = \"\"\nsticky_ttl_seconds = 1",
        )
    })
    .await;
    let mut messages = conversation();
    tool_reply(&w.pools[0], "src/math.rs");
    let initial_response = request(&w, "profile/code", &messages, false).await;
    complete_tool(
        &mut messages,
        tool_message(&initial_response, false),
        "EXPIRED_TOOL_RESULT",
    );
    text_reply(&w.pools[0]);
    let before = pool_counts(&w);
    tokio::time::sleep(Duration::from_millis(1_100)).await;
    let resumed_response = request(&w, "profile/code", &messages, false).await;
    assert_eq!(answer(&resumed_response, false), ARTIFACTS[2]);
    assert_eq!(
        pool_counts(&w),
        [before[0] + 1, before[1] + 1, before[2] + 2, before[3] + 1]
    );
    assert_stage(&last_request(&w, 3), 0, 0);
    assert_history(&last_request(&w, 3), &messages);
}

fn enable_alternate(config: &str) -> String {
    config.replace(
        "name = \"alternate\"\nenabled = false",
        "name = \"alternate\"\nenabled = true",
    )
}

#[tokio::test]
async fn disabled_primary_is_filtered_and_the_enabled_alternate_runs_each_pool() {
    let w = world_with(false, |config| {
        enable_alternate(&config).replace(
            "name = \"gateway\"\nenabled = true",
            "name = \"gateway\"\nenabled = false",
        )
    })
    .await;
    let messages = conversation();
    let response = request(&w, "profile/code", &messages, false).await;
    assert_eq!(answer(&response, false), ARTIFACTS[2]);
    assert_eq!(
        w.pools[0].count(CHAT),
        0,
        "disabled primary must be filtered before calls"
    );
    assert_pipeline(&w.alternate, &messages);
    assert_no_legacy_calls(&w);
}

#[tokio::test]
async fn refusals_retry_the_same_pipeline_stage_and_the_final_stage() {
    let w = world_with(true, |config| enable_alternate(&config)).await;
    w.pools[2].set(|behavior| {
        behavior
            .model_raw
            .insert(MODELS[2].into(), REFUSAL_STREAM.into());
    });
    let messages = conversation();

    let response = request(&w, "profile/code", &messages, false).await;

    assert_eq!(answer(&response, false), ARTIFACTS[2], "{}", response.body);
    assert!(
        !response.body.contains("REFUSAL_MARKER"),
        "{}",
        response.body
    );
    let alternate = w.alternate.seen(CHAT);
    assert_eq!(
        alternate.len(),
        2,
        "tests and final review each retry on the alternate"
    );
    assert!(alternate.iter().all(|body| body["model"] == MODELS[2]));
    assert!(alternate[0]["messages"].to_string().contains(STAGES[1].2));
    assert!(alternate[1]["messages"].to_string().contains(STAGES[4].2));
    let implementation = w.pools[1]
        .seen(CHAT)
        .into_iter()
        .find(|body| !is_classifier(body))
        .expect("the implementation stage should run");
    assert!(
        implementation["messages"]
            .to_string()
            .contains(ARTIFACTS[2]),
        "the next stage should receive the alternate's successful tests output: {implementation}"
    );
}

#[tokio::test]
async fn refusals_from_every_pipeline_candidate_return_a_clear_failure() {
    let w = world_with(true, |config| enable_alternate(&config)).await;
    for mock in [&w.pools[3], &w.alternate] {
        mock.set(|behavior| {
            behavior
                .model_raw
                .insert(MODELS[3].into(), REFUSAL_STREAM.into());
        });
    }

    let response = request(&w, "profile/code", &conversation(), false).await;

    assert_eq!(response.status, 400, "{}", response.body);
    assert_eq!(response.json()["error"]["type"], "content_filter");
    assert!(
        response.body.contains("model refused the prompt"),
        "{}",
        response.body
    );
    assert!(
        !response.body.contains("REFUSAL_MARKER"),
        "{}",
        response.body
    );
    assert_eq!(
        w.pools[0].count(CHAT),
        1,
        "classification succeeds before planning"
    );
    assert_eq!(
        w.pools[1].count(CHAT),
        0,
        "the workflow must not advance after refusal"
    );
}

#[tokio::test]
async fn failing_primary_uses_its_pool_alternate_without_restarting_the_workflow() {
    let w = world_with(false, |config| {
        format!(
            "{}\n[global]\nmodel_retries = {{ \"gateway.gpt-code-max\" = 0 }}\n",
            enable_alternate(&config)
        )
    })
    .await;
    w.pools[0].set(|behavior| {
        behavior.model_errors.insert(
            MODELS[3].into(),
            (
                404,
                "{\"error\":{\"message\":\"plan model unavailable\"}}".into(),
            ),
        );
    });
    let messages = conversation();
    let response = request(&w, "profile/code", &messages, false).await;
    assert_eq!(answer(&response, false), ARTIFACTS[2]);
    assert_eq!(response.header("x-ai-router-profile"), "code");
    let primary = w.pools[0]
        .seen(CHAT)
        .into_iter()
        .filter(|body| !is_classifier(body))
        .collect::<Vec<_>>();
    let alternate = w.alternate.seen(CHAT);
    assert_eq!(primary.len(), 5, "one primary attempt per stage");
    assert_eq!(
        alternate.len(),
        1,
        "only the failed plan needs the alternate"
    );
    assert_eq!(alternate[0]["model"], MODELS[3]);
    assert_eq!(alternate[0]["reasoning_effort"], EFFORTS[3]);
    assert_stage(&alternate[0], 0, 0);
    for (stage, body) in primary.iter().enumerate().skip(1) {
        assert_stage(body, stage, stage);
        assert_history(body, &messages);
    }
    assert_no_legacy_calls(&w);
}

#[tokio::test]
async fn tool_result_without_an_assistant_tool_batch_starts_from_the_first_stage() {
    let w = world().await;
    let messages = json!([
        {"role": "user", "content": ASK},
        {"role": "tool", "tool_call_id": "orphaned-call", "content": "orphan result"}
    ]);

    let response = request(&w, "profile/code", &messages, false).await;

    assert_eq!(answer(&response, false), ARTIFACTS[2]);
    assert_eq!(pool_counts(&w), [1, 1, 2, 1]);
    let plan = w.pools[3]
        .seen(CHAT)
        .into_iter()
        .find(|body| !is_classifier(body))
        .expect("the plan stage should run when no resumable tool call exists");
    assert_stage(&plan, 0, 0);
}

#[tokio::test]
async fn previous_only_stage_omits_the_request_and_disables_client_tools() {
    let w = world_with(false, |config| {
        config.replace(
            "name = \"tests\"\nauto_effort = \"extra\"\nprompt = \"code-tests\"\ninput = \"request+previous\"\ntools = true",
            "name = \"tests\"\nauto_effort = \"extra\"\nprompt = \"code-tests\"\ninput = \"previous\"\ntools = false",
        )
    })
    .await;
    let response = request(&w, "profile/code", &conversation(), false).await;

    assert_eq!(answer(&response, false), ARTIFACTS[2]);
    let tests = w.pools[2]
        .seen(CHAT)
        .into_iter()
        .find(|body| {
            body["model"] == MODELS[2]
                && body["messages"]
                    .to_string()
                    .contains("Code workflow: write or update tests first")
        })
        .expect("the tests stage should run");
    let prompt = tests["messages"]
        .as_array()
        .and_then(|messages| messages.last())
        .and_then(|message| message["content"].as_str())
        .expect("the stage prompt should be the last user message");
    assert!(
        !prompt.contains(ASK),
        "Previous-only prompt included request: {prompt}"
    );
    assert!(
        prompt.contains(ARTIFACTS[3]),
        "previous output missing: {prompt}"
    );
    assert!(tests["tools"].as_array().is_none_or(Vec::is_empty));
}

#[tokio::test]
async fn code_step_selection_errors_are_reported_when_cloud_effort_has_no_candidates() {
    let w = world().await;
    let mut config = w.h.app.cfg.clone();
    config.profiles.retain(|profile| profile.name != "standard");
    let app = new_app(config).expect("an in-memory test config should build");
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, ASK)],
        tools: vec![],
    };

    let error = ai_router::profiles::classify_code_intent(&app, &conversation, &Bill::default())
        .await
        .expect_err("classification should fail with no enabled standard-effort providers");

    assert!(error.to_string().contains("standard"), "{error}");
    assert_eq!(
        w.pools[0].count(CHAT),
        0,
        "selection fails before a request"
    );
}

#[tokio::test]
async fn intermediate_stage_stream_errors_fail_the_workflow_without_advancing() {
    let w = world().await;
    w.pools[0].set(|behavior| {
        behavior.model_raw.insert(
            MODELS[3].into(),
            concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n",
                "data: {\"error\":\"stage stream failed\"}\n\n"
            )
            .into(),
        );
    });

    let response = request(&w, "profile/code", &conversation(), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.body.contains("stage stream failed"),
        "{}",
        response.body
    );
    let stage_calls = w.pools[0]
        .seen(CHAT)
        .into_iter()
        .filter(|body| body["messages"].to_string().contains("Code workflow:"))
        .collect::<Vec<_>>();
    assert_eq!(stage_calls.len(), 1, "the failed plan must not advance");
    assert!(stage_calls.iter().all(|body| {
        body["messages"]
            .to_string()
            .contains("Code workflow: plan before making changes.")
    }));
}

#[tokio::test]
async fn chitchat_route_failure_is_returned_without_entering_the_stages() {
    let w = world().await;
    w.pools[0].set(|behavior| {
        behavior.classifier_reply = Some("CHITCHAT".into());
        behavior.model_outcome_sequences.insert(
            MODELS[0].into(),
            vec![None, Some((503, "chat backend unavailable".into()))],
        );
    });

    let response =
        w.h.chat(
            "profile/code",
            json!([{"role": "user", "content": "hello"}]),
            false,
        )
        .await;

    assert_eq!(response.status, 200, "{}", response.body);
    let calls = w.pools[0].seen(CHAT);
    assert_eq!(
        calls.iter().filter(|body| is_classifier(body)).count(),
        1,
        "the classifier should run exactly once"
    );
    assert_eq!(
        pool_counts(&w),
        [2, 0, 0, 0],
        "chitchat and HTTP fallback only"
    );
    assert!(
        calls
            .iter()
            .filter(|body| !is_classifier(body))
            .all(|body| !body["messages"].to_string().contains("Code workflow:")),
        "a chitchat failure must not enter code stages: {calls:?}"
    );
}

#[tokio::test]
async fn chitchat_request_timeout_is_distinct_from_classifier_timeout() {
    let w = world_with(false, |config| {
        config.replace(
            "[router.timeout_estimator]\nenabled = false",
            "[router.timeout_estimator]\nenabled = false\ntimeout_seconds = 5\nmin_stage_timeout_seconds = 1\nmax_stage_timeout_seconds = 1",
        )
    })
    .await;
    w.pools[0].set(|behavior| {
        behavior.classifier_reply = Some("CHITCHAT".into());
        behavior
            .model_delays
            .insert(MODELS[0].into(), Duration::from_millis(1_200));
    });

    let response =
        w.h.chat(
            "profile/code",
            json!([{"role": "user", "content": "hello"}]),
            false,
        )
        .await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response
            .body
            .contains("chitchat request exceeded its deadline"),
        "{}",
        response.body
    );
    assert_eq!(
        pool_counts(&w),
        [2, 0, 0, 0],
        "chat timeout and HTTP fallback"
    );
}

#[tokio::test]
async fn code_workflow_without_stages_fails_after_classification() {
    let w = world().await;
    let mut config = w.h.app.cfg.clone();
    config
        .profiles
        .iter_mut()
        .find(|profile| profile.name == "code")
        .expect("code profile")
        .stages
        .clear();
    let app = std::sync::Arc::new(new_app(config).expect("app should accept a parsed test config"));
    let router = ai_router::server::build_router(app);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback listener");
    let base = format!("http://{}", listener.local_addr().expect("bound address"));
    let server = tokio::spawn(async move {
        axum::serve(listener, router)
            .await
            .expect("test router should remain available");
    });

    let response =
        w.h.client
            .post(format!("{base}{CHAT}"))
            .json(&json!({"model": "profile/code", "messages": [{"role": "user", "content": ASK}]}))
            .send()
            .await
            .expect("test request should complete");
    let status = response.status();
    let body = response.text().await.expect("response body");
    server.abort();

    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    assert!(body.contains("code workflow has no stages"), "{body}");
    let calls = w.pools[0].seen(CHAT);
    assert_eq!(calls.iter().filter(|call| is_classifier(call)).count(), 1);
    assert_eq!(
        pool_counts(&w),
        [1, 0, 0, 0],
        "the only non-classifier call is HTTP fallback"
    );
    assert!(
        calls
            .iter()
            .filter(|call| !is_classifier(call))
            .all(|call| !call["messages"].to_string().contains("Code workflow:"))
    );
}

#[tokio::test]
async fn stage_route_failure_is_returned_without_running_later_stages() {
    let w = world().await;
    w.pools[0].set(|behavior| {
        behavior
            .model_errors
            .insert(MODELS[3].into(), (503, "plan backend unavailable".into()));
    });

    let response = request(&w, "profile/code", &conversation(), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.body.contains("plan backend unavailable"),
        "{}",
        response.body
    );
    assert_eq!(pool_counts(&w), [2, 0, 0, 2]);
    let calls = w.pools[0].seen(CHAT);
    assert_eq!(calls.iter().filter(|call| is_classifier(call)).count(), 1);
    let stage_prompts = calls
        .iter()
        .filter_map(|call| {
            let messages = call["messages"].to_string();
            messages.contains("Code workflow:").then_some(messages)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        stage_prompts.len(),
        2,
        "the failed plan is retried by HTTP fallback"
    );
    assert!(
        stage_prompts
            .iter()
            .all(|prompt| prompt.contains("Code workflow: plan before making changes."))
    );
    assert!(
        stage_prompts
            .iter()
            .all(|prompt| !prompt.contains("Code workflow: write or update tests first"))
    );
}

#[tokio::test]
async fn stage_deadline_cancels_a_slow_backend_before_the_next_stage() {
    let w = world_with(false, |config| {
        config.replace(
            "name = \"plan\"\nauto_effort = \"max\"\nprompt = \"code-plan\"\ninput = \"request\"\ntools = true",
            "name = \"plan\"\nauto_effort = \"max\"\nprompt = \"code-plan\"\ninput = \"request\"\ntools = true\ntimeout_seconds = 1",
        )
    })
    .await;
    w.pools[0].set(|behavior| {
        behavior
            .model_delays
            .insert(MODELS[3].into(), Duration::from_millis(1_200));
    });

    let response = request(&w, "profile/code", &conversation(), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.body.contains("stage plan exceeded its deadline"),
        "{}",
        response.body
    );
    assert_eq!(pool_counts(&w), [1, 0, 0, 1]);
}

#[tokio::test]
async fn intermediate_refusal_and_empty_text_stop_before_following_stages() {
    let refusal = world().await;
    refusal.pools[0].set(|behavior| {
        behavior
            .model_raw
            .insert(MODELS[3].into(), REFUSAL_STREAM.into());
    });
    let response = request(&refusal, "profile/code", &conversation(), false).await;
    assert_eq!(response.status, 400, "{}", response.body);
    assert_eq!(response.json()["error"]["type"], "content_filter");
    assert_eq!(pool_counts(&refusal), [0, 0, 0, 1]);

    let empty = world().await;
    empty.pools[0].set(|behavior| {
        behavior.model_raw.insert(
            MODELS[3].into(),
            concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n"
            )
            .into(),
        );
    });
    let empty_response = request(&empty, "profile/code", &conversation(), false).await;
    assert_eq!(empty_response.status, 200, "{}", empty_response.body);
    assert!(
        empty_response.body.contains("stage plan returned no text"),
        "{}",
        empty_response.body
    );
    assert_eq!(pool_counts(&empty), [1, 0, 0, 1]);
    let calls = empty.pools[0].seen(CHAT);
    assert_eq!(calls.iter().filter(|call| is_classifier(call)).count(), 1);
    assert_eq!(
        calls
            .iter()
            .filter(|call| call["messages"].to_string().contains("Code workflow:"))
            .count(),
        1,
        "an empty intermediate stage must stop the workflow"
    );
}

#[tokio::test]
async fn classifier_collect_text_returns_refusal_events_as_refusal_errors() {
    let w = world().await;
    w.pools[0].set(|behavior| {
        behavior
            .model_raw
            .insert(MODELS[0].into(), REFUSAL_STREAM.into());
    });
    let conversation = Conversation {
        messages: vec![Message::text(Role::User, ASK)],
        tools: vec![],
    };

    let error =
        ai_router::profiles::classify_code_intent(&w.h.app, &conversation, &Bill::default())
            .await
            .expect_err("content-filter events must not be collected as classifier text");

    assert!(
        error.to_string().contains("model refused the prompt"),
        "{error}"
    );
}
