//! Tests for `ai_router::profiles` through its public API: profile selection, the
//! cleanup guard, and pipeline execution (`profiles::run`) observed from mock backends.

use crate::support;

use ai_router::config::{
    Config, Guard, InputMode, ProfileConfig, ProfileWorkflow, StageConfig, Task,
    TimeoutEstimatorModel,
};
use ai_router::effort::EffortLevel;
use ai_router::ir::{Conversation, Message, Role, ToolDef};
use ai_router::openai::{Event, Params};
use ai_router::pricing::Bill;
use ai_router::profiles::{ProfileError, guard_rejects, run, select, tools_ok};
use ai_router::router::App;
use ai_router_shared::Tier;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use support::*;

const EXAMPLE: &str = include_str!("../../../config.example.toml");

fn cfg() -> Config {
    let text = format!(
        r#"{EXAMPLE}
[cloud.quota_fallback]
backend = "anthropic"
base_url = "https://api.anthropic.com/v1"
models = ["claude-haiku-5-5"]
[[tiers]]
name = "cloud"
backend = "openai"
base_url = "https://api.openai.com/v1"
models = ["gpt-6-luna"]
[[tiers]]
name = "local"
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = ["nemotron-3.5-lightning:latest", "local-secondary"]
[[tiers]]
name = "remote"
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = ["glm-4.7-flash:latest"]
[[profiles]]
name = "chat"
tasks = ["chat"]
provider = "anthropic"
model = "claude-haiku-5-5"
prompt = "passthrough"
[[profiles]]
name = "docs"
tasks = ["docs"]
provider = "anthropic"
model = "claude-haiku-5-5"
prompt = "passthrough"
"#
    );
    let mut config = Config::from_toml_str(&text).expect("test setup failed");
    config
        .provider
        .definition
        .iter_mut()
        .find(|provider| provider.name == "openrouter")
        .expect("test setup failed")
        .enabled = false;
    config.router.timeout_estimator.model = TimeoutEstimatorModel::Gpt6Luna;
    config
}

fn conv(text: &str) -> Conversation {
    let mut c = Conversation::default();
    c.messages.push(Message::text(Role::User, text));
    c
}

fn pick(model: &str, text: &str) -> Option<String> {
    let c = cfg();
    select(&c, model, &conv(text))
        .expect("test setup failed")
        .map(|s| s.profile.name.clone())
}

#[test]
fn codegen_goes_to_the_code_pipeline() {
    assert_eq!(
        pick("auto", "Write a function in Rust that parses ISO dates").as_deref(),
        Some("code")
    );
    let code = cfg()
        .profiles
        .into_iter()
        .find(|p| p.name == "code")
        .expect("test setup failed");
    assert_eq!(code.workflow, Some(ProfileWorkflow::Code));
    assert_eq!(
        code.stages
            .iter()
            .map(|stage| stage.auto_effort)
            .collect::<Vec<_>>(),
        [
            Some(EffortLevel::Max),
            Some(EffortLevel::Extra),
            Some(EffortLevel::Medium),
            Some(EffortLevel::Standard),
            Some(EffortLevel::Extra),
        ]
    );
    assert!(code.stages.iter().all(|stage| stage.provider.is_none()));
    assert_eq!(code.stages[1].input, InputMode::RequestAndPrevious);
}

#[test]
fn profiles_without_a_language_or_task_are_explicit_only() {
    let mut config = cfg();
    config.profiles.push(ProfileConfig {
        name: "plan".into(),
        languages: vec![],
        tasks: vec![],
        stages: vec![],
        ..ProfileConfig::default()
    });
    let c = conv("write a small function");
    assert_eq!(
        select(&config, "auto", &c)
            .expect("test setup failed")
            .map(|s| s.profile.name.as_str())
            .filter(|n| *n == "plan"),
        None
    );
    assert_eq!(
        select(&config, "profile/plan", &c)
            .expect("test setup failed")
            .map(|s| s.profile.name.as_str()),
        Some("plan")
    );
}

#[test]
fn coverage_requests_only_match_explicit_coverage_profiles() {
    let c = conv("Get this Rust code to 100% test coverage");
    let mut config = cfg();
    assert!(
        select(&config, "auto", &c)
            .expect("test setup failed")
            .is_none()
    );
    config.profiles.push(ProfileConfig {
        name: "coverage".into(),
        languages: vec![],
        tasks: vec![Task::Coverage],
        stages: vec![],
        ..ProfileConfig::default()
    });
    assert_eq!(
        select(&config, "auto", &c)
            .expect("test setup failed")
            .map(|s| s.profile.name.as_str()),
        Some("coverage")
    );
}

#[test]
fn rust_chat_uses_the_chat_profile_not_the_codegen_pipeline() {
    assert_eq!(
        pick("auto", "what is a lifetime in Rust?").as_deref(),
        Some("chat")
    );
}

#[test]
fn codegen_in_javascript_and_typescript_uses_the_code_profile() {
    assert_eq!(
        pick("auto", "Write a JavaScript function that formats dates").as_deref(),
        Some("code")
    );
    assert_eq!(
        pick("auto", "fix this:\n```ts\nconst a: number = 'x'\n```").as_deref(),
        Some("code")
    );
}

#[test]
fn comments_in_code_are_code() {
    assert_eq!(
        pick(
            "auto",
            "Add doc comments to this Rust struct:\n```rust\nstruct A;\n```"
        )
        .as_deref(),
        Some("code")
    );
    assert_eq!(
        pick("auto", "Add doc comments to this JavaScript function").as_deref(),
        Some("code")
    );
}

#[test]
fn documentation_beats_language() {
    assert_eq!(
        pick("auto", "write the README for this javascript project").as_deref(),
        Some("docs")
    );
}

#[test]
fn language_unknown_chat_uses_the_chat_profile() {
    assert_eq!(
        pick("auto", "what is the capital of France?").as_deref(),
        Some("chat")
    );
}

#[test]
fn explicit_and_restricted_ids() {
    assert_eq!(pick("profile/docs", "anything").as_deref(), Some("docs"));
    let unknown = select(&cfg(), "profile/nope", &conv("x"))
        .expect_err("an unconfigured explicit profile should be rejected");
    assert!(
        matches!(&unknown, ProfileError::Unknown { name, .. } if name == "nope"),
        "the error should name the requested profile, got {unknown:?}"
    );
    let message = unknown.to_string();
    assert!(
        message.starts_with("unknown profile `nope` (configured: ") && message.contains("docs"),
        "the message should list the configured profiles, got {message}"
    );
    assert_eq!(pick("auto:cloud", "write a rust function"), None);
    assert_eq!(pick("local/x", "write a rust function"), None);
    assert_eq!(
        pick("auto:local", "write a rust function that parses").as_deref(),
        Some("code")
    );
}

#[test]
fn guard_accepts_cosmetic_changes_and_rejects_mangling() {
    let code = "```rust\nfn main() {\n    let v = vec![1, 2];\n    println!(\"{:?}\", v);\n}\n```";
    let tidy = "```rust\nfn main() {\n    let v = vec![1, 2]; // numbers\n    println!(\"{:?}\", v);\n}\n```";
    assert_eq!(guard_rejects(Guard::CodePreserving, code, tidy), None);

    assert!(
        guard_rejects(Guard::CodePreserving, code, "fn main() {}")
            .expect("test setup failed")
            .contains("fences")
    );
    assert!(
        guard_rejects(Guard::CodePreserving, code, "```rust\nfn\n```")
            .expect("test setup failed")
            .contains("size")
    );
    let huge = format!("```rust\n{}\n```", "x".repeat(400));
    assert!(
        guard_rejects(Guard::CodePreserving, code, &huge)
            .expect("test setup failed")
            .contains("size")
    );
}

#[test]
fn guard_flags_unbalanced_output_when_input_was_balanced() {
    let input = "```rust\nfn a() { b(); }\nfn c() { d(); }\n```";
    let out = "```rust\nfn a() { b(; }\nfn c() { d(); }\n```";
    assert!(
        guard_rejects(Guard::CodePreserving, input, out)
            .expect("test setup failed")
            .contains("unbalanced")
    );
}

#[test]
fn guard_checks_the_whole_text_when_there_are_no_fences() {
    let input = "call parse with the input and the options";
    assert_eq!(
        guard_rejects(
            Guard::CodePreserving,
            input,
            "call parse with the options and the input"
        ),
        None,
        "reordered plain text with no brackets should pass the guard"
    );
    let rejected = guard_rejects(
        Guard::CodePreserving,
        input,
        "call parse(input with the options",
    )
    .expect("an unclosed bracket in unfenced output should be rejected");
    assert!(
        rejected.contains("unbalanced"),
        "the reason should name the unbalanced brackets, got {rejected}"
    );
}

#[tokio::test]
async fn tools_and_completion_rewarm_handle_missing_stage_configuration() {
    let mut config = cfg();
    config.tiers.clear();
    let app = std::sync::Arc::new(crate::support::new_app(config).expect("test app builds"));
    let mut conversation = conv("hi");
    assert!(tools_ok(&app, &ProfileConfig::default(), &conversation).await);
    conversation.tools.push(ai_router::ir::ToolDef {
        name: "tool".into(),
        description: None,
        parameters: None,
    });
    assert!(!tools_ok(&app, &ProfileConfig::default(), &conversation).await);

    let mut profile = ProfileConfig::default();
    profile.stages.push(ai_router::config::StageConfig {
        name: "local".into(),
        tier: Some(Tier::Local),
        model: "model".into(),
        prompt: String::new(),
        input: InputMode::default(),
        tools: true,
        effort: None,
        auto_effort: None,
        temperature: None,
        num_ctx: None,
        keep_alive: None,
        timeout_seconds: 1,
        provider: None,
        alternate_providers: Vec::new(),
        guard: None,
    });
    assert!(!tools_ok(&app, &profile, &conversation).await);
    app.rewarm_completion_model(&profile).await;

    let mut completion_config = cfg();
    completion_config
        .tiers
        .retain(|tier| tier.name != Tier::Local);
    completion_config.completion = Some(ai_router::config::CompletionConfig {
        tier: Tier::Local,
        model: "completion-model".into(),
        keep_alive: "-1".into(),
        max_tokens: 128,
        temperature: 0.0,
        timeout_seconds: 1,
        num_gpu: 0,
        llama_cpp_url: None,
        fallback_tiers: Vec::new(),
    });
    let completion_app =
        std::sync::Arc::new(crate::support::new_app(completion_config).expect("test app builds"));
    completion_app.rewarm_completion_model(&profile).await;
}

#[test]
fn the_most_specific_matching_profile_wins_whatever_the_order() {
    let stage = "[[profiles.stages]]\nname = \"a\"\ntier = \"local\"\nmodel = \"m\"\n";
    let base = "[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:1\"]\nmodels = [\"m\"]\n";
    let any = format!("[[profiles]]\nname = \"any\"\n{stage}");
    let rust = format!("[[profiles]]\nname = \"rust\"\nlanguages = [\"rust\"]\n{stage}");
    let codegen = format!(
        "[[profiles]]\nname = \"codegen\"\nlanguages = [\"rust\"]\ntasks = [\"codegen\"]\n{stage}"
    );
    let docs = format!("[[profiles]]\nname = \"docs\"\ntasks = [\"docs\"]\n{stage}");
    let ask = |text: &str| {
        let mut conv = Conversation::default();
        conv.messages.push(Message::text(Role::User, text));
        conv
    };
    let rust_codegen = ask("Write a function in Rust that adds two numbers");
    let rust_docs = ask("Write the README for this javascript project");

    for order in [
        [&any, &rust, &codegen, &docs],
        [&codegen, &docs, &any, &rust],
    ] {
        let text = format!(
            "{base}{}{DISABLED_LEVEL_PROFILES}",
            order.iter().map(|p| p.as_str()).collect::<String>()
        );
        let cfg = Config::from_toml_str(&text).expect("test setup failed");
        let chosen = select(&cfg, "auto", &rust_codegen)
            .expect("test setup failed")
            .expect("test setup failed");
        assert_eq!(chosen.profile.name, "codegen");
        let docs_chosen = select(&cfg, "auto", &rust_docs)
            .expect("test setup failed")
            .expect("test setup failed");
        assert_eq!(docs_chosen.profile.name, "docs");
    }
}

#[tokio::test]
async fn pipeline_eof_waits_for_completion_rewarm() {
    let w = world(
        "",
        r#"
[completion]
tier = "local"
model = "completion-model"
keep_alive = "5m"
num_gpu = 3

[[profiles]]
name = "rewarm"
[[profiles.stages]]
name = "draft"
tier = "local"
model = "draft-m"
prompt = "passthrough"
"#,
    )
    .await;
    let outcome = run_profile(&w, "rewarm", conv("hello")).await;
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    let request = only_request(&w.local, "/api/generate", "completion-model:latest");
    assert_eq!(
        request["keep_alive"], "5m",
        "EOF must wait for the warmup with the configured retention"
    );
    assert_eq!(
        request["options"]["num_gpu"], 3,
        "warmup must retain GPU settings"
    );
}

#[tokio::test]
async fn completion_rewarm_skips_a_profile_using_only_the_completion_model() {
    let w = world(
        "",
        r#"
[completion]
tier = "local"
model = "draft-m"

[[profiles]]
name = "already-warm"
[[profiles.stages]]
name = "draft"
tier = "local"
model = "draft-m"
prompt = "passthrough"
"#,
    )
    .await;
    let outcome = run_profile(&w, "already-warm", conv("hello")).await;
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert_eq!(
        w.local.count("/api/generate"),
        0,
        "a pipeline using only the completion model must not reload it"
    );
}

const ASK: &str = "Write a function in Rust that adds two numbers";
const NEMOTRON: &str = "nemotron-3.5-lightning:latest";
const LOCAL_MODELS: &[&str] = &[
    QWEN,
    "draft-m:latest",
    "refine-m:latest",
    "clean-m:latest",
    NEMOTRON,
];

struct World {
    local: Mock,
    cloud: Mock,
    gem: Mock,
    h: Harness,
}

/// The four standard mock backends plus `extra` (where `CLOUD_URL` stands for the
/// cloud mock), with the timeout estimator enabled by `estimator` lines when given.
async fn world(estimator: &str, extra: &str) -> World {
    let local = spawn_ollama(LOCAL_MODELS, LOCAL_MODELS).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let base = config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &extra.replace("CLOUD_URL", &cloud.url),
    );
    let toml = if estimator.is_empty() {
        base
    } else {
        base.replace(
            "[router.timeout_estimator]\nenabled = false",
            &format!("[router.timeout_estimator]\nenabled = true\n{estimator}"),
        )
    };
    let h = start(&toml).await;
    World {
        local,
        cloud,
        gem,
        h,
    }
}

#[derive(Default)]
struct Outcome {
    text: String,
    progress: String,
    errors: Vec<String>,
}

async fn drive(app: Arc<App>, profile: ProfileConfig, conversation: Conversation) -> Outcome {
    let mut piped = run(
        app,
        profile,
        Some("rust"),
        None,
        conversation,
        Params::default(),
        Bill::default(),
    );
    let mut outcome = Outcome::default();
    while let Some(item) = piped.stream.next().await {
        match item {
            Ok(Event::Text(text)) => outcome.text.push_str(&text),
            Ok(Event::Progress(progress)) => outcome.progress.push_str(&progress),
            Ok(_) => {}
            Err(error) => outcome.errors.push(error.to_string()),
        }
    }
    outcome
}

async fn run_profile(w: &World, name: &str, conversation: Conversation) -> Outcome {
    let profile =
        w.h.app
            .cfg
            .profiles
            .iter()
            .find(|profile| profile.name == name)
            .cloned()
            .expect("the profile should be configured");
    drive(Arc::clone(&w.h.app), profile, conversation).await
}

fn requests_for(mock: &Mock, path: &str, model: &str) -> Vec<Value> {
    mock.seen(path)
        .into_iter()
        .filter(|body| body["model"] == model)
        .collect()
}

fn only_request(mock: &Mock, path: &str, model: &str) -> Value {
    let requests = requests_for(mock, path, model);
    assert_eq!(
        requests.len(),
        1,
        "exactly one {model} request was expected, got {requests:?}"
    );
    requests
        .into_iter()
        .next()
        .expect("one request was checked")
}

fn messages_of(body: &Value) -> Vec<(String, String)> {
    body["messages"]
        .as_array()
        .expect("the request should carry messages")
        .iter()
        .map(|message| {
            let role = message["role"]
                .as_str()
                .expect("backend message role should be a string")
                .to_owned();
            let text = message["content"]
                .as_str()
                .expect("backend message content should be a string")
                .to_owned();
            (role, text)
        })
        .collect()
}

fn has_tools(body: &Value) -> bool {
    body["tools"]
        .as_array()
        .is_some_and(|tools| !tools.is_empty())
}

fn per_model(pairs: &[(&str, &str)]) -> Reply {
    Reply::PerModel(
        pairs
            .iter()
            .map(|(model, text)| ((*model).to_owned(), (*text).to_owned()))
            .collect(),
    )
}

/// A request with a client system prompt, a router code rule and one tool.
fn request_with_tools(text: &str) -> Conversation {
    Conversation {
        messages: vec![
            Message::text(Role::System, "You are a pirate."),
            Message::text(Role::System, generic_rule()),
            Message::text(Role::User, text),
        ],
        tools: vec![ToolDef {
            name: "lookup".into(),
            description: None,
            parameters: None,
        }],
    }
}

fn generic_rule() -> &'static str {
    ai_router::code_rules::for_language(None)[0]
}

const CHAIN: &str = r#"
[[profiles]]
name = "chain"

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
  name = "clean"
  tier = "local"
  model = "clean-m"
  prompt = "cleanup"
  input = "previous"

[[profiles]]
name = "forward"

  [[profiles.stages]]
  name = "forward"
  tier = "local"
  model = "draft-m"
  prompt = "passthrough"

  [[profiles.stages]]
  name = "clean"
  tier = "local"
  model = "clean-m"
  prompt = "cleanup"
  input = "previous"

[[profiles]]
name = "forward-only"

  [[profiles.stages]]
  name = "forward"
  tier = "local"
  model = "draft-m"
  prompt = "passthrough"
"#;

#[tokio::test]
async fn templated_stages_get_their_input_mode_router_rules_and_tools_only_last() {
    let w = world("", CHAIN).await;
    w.local.set(|behavior| {
        behavior.reply = per_model(&[
            ("draft-m:latest", "DRAFT_OUT"),
            ("refine-m:latest", "REFINE_OUT"),
            ("clean-m:latest", "CLEAN_OUT"),
        ]);
    });

    let outcome = run_profile(&w, "chain", request_with_tools(ASK)).await;

    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert_eq!(outcome.text, "CLEAN_OUT", "only the last stage streams");
    let draft = only_request(&w.local, "/api/chat", "draft-m:latest");
    let draft_messages = messages_of(&draft);
    assert_eq!(
        draft_messages.len(),
        2,
        "a templated stage keeps only router rules, then its rendered prompt: {draft_messages:?}"
    );
    assert_eq!(
        draft_messages[0],
        ("system".to_owned(), generic_rule().to_owned()),
        "the router's code rule should survive, the client persona should not"
    );
    assert_eq!(draft_messages[1].0, "user");
    assert!(
        draft_messages[1].1.contains(ASK),
        "input = request renders the request: {}",
        draft_messages[1].1
    );
    assert!(!has_tools(&draft), "an intermediate stage gets no tools");

    let refine = only_request(&w.local, "/api/chat", "refine-m:latest");
    let refine_prompt = &messages_of(&refine)[1].1;
    assert!(
        refine_prompt.contains(ASK) && refine_prompt.contains("DRAFT_OUT"),
        "input = request+previous renders both: {refine_prompt}"
    );
    assert!(!has_tools(&refine), "an intermediate stage gets no tools");

    let clean = only_request(&w.local, "/api/chat", "clean-m:latest");
    let clean_prompt = &messages_of(&clean)[1].1;
    assert!(
        clean_prompt.contains("REFINE_OUT") && !clean_prompt.contains(ASK),
        "input = previous renders only the previous output: {clean_prompt}"
    );
    assert!(has_tools(&clean), "the last stage gets the request's tools");
}

#[tokio::test]
async fn passthrough_stages_forward_the_whole_conversation() {
    let w = world("", CHAIN).await;
    w.local.set(|behavior| {
        behavior.reply = per_model(&[("draft-m:latest", "FORWARDED"), ("clean-m:latest", "DONE")]);
    });

    let outcome = run_profile(&w, "forward", request_with_tools(ASK)).await;

    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert_eq!(outcome.text, "DONE");
    let forwarded = only_request(&w.local, "/api/chat", "draft-m:latest");
    let forwarded_messages = messages_of(&forwarded);
    assert!(
        forwarded_messages.contains(&("system".to_owned(), "You are a pirate.".to_owned()))
            && forwarded_messages.contains(&("user".to_owned(), ASK.to_owned())),
        "an intermediate passthrough stage sees the client's conversation: {forwarded_messages:?}"
    );
    assert!(
        !has_tools(&forwarded),
        "an intermediate passthrough stage gets no tools"
    );
    let clean_prompt = &messages_of(&only_request(&w.local, "/api/chat", "clean-m:latest"))[1].1;
    assert!(
        clean_prompt.contains("FORWARDED"),
        "the next stage reads the passthrough output: {clean_prompt}"
    );

    let single = world("", CHAIN).await;
    let alone = run_profile(&single, "forward-only", request_with_tools(ASK)).await;
    assert!(alone.errors.is_empty(), "{:?}", alone.errors);
    assert_eq!(alone.text, "reply from draft-m:latest");
    let last = only_request(&single.local, "/api/chat", "draft-m:latest");
    assert!(
        messages_of(&last).contains(&("system".to_owned(), "You are a pirate.".to_owned())),
        "a last passthrough stage sees the client's conversation"
    );
    assert!(has_tools(&last), "a last passthrough stage keeps the tools");
}

const RUST_DRAFT: &str = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "draft"
  tier = "local"
  model = "draft-m"
  prompt = "draft"
"#;

#[tokio::test]
async fn router_style_instructions_reach_a_templated_profile_stage() {
    let w = world("", RUST_DRAFT).await;

    let response =
        w.h.chat("auto", json!([{"role": "user", "content": ASK}]), false)
            .await;

    assert_eq!(response.status, 200, "{}", response.body);
    let stage_messages = messages_of(&only_request(&w.local, "/api/chat", "draft-m:latest"));
    let systems: Vec<&str> = stage_messages
        .iter()
        .filter(|(role, _)| role == "system")
        .map(|(_, text)| text.as_str())
        .collect();
    for fragment in [
        "Be concise.",
        "For coding tasks, plan the work before implementation.",
        "For Rust code, follow the embedded Rust rules exactly",
    ] {
        assert!(
            systems.iter().any(|text| text.starts_with(fragment)),
            "the stage should keep the router instruction {fragment:?}: {systems:?}"
        );
    }
    let rules = ai_router::code_rules::for_language(Some("rust"));
    for rule in &rules {
        assert!(
            systems.contains(rule),
            "the stage should keep every Rust code rule: {systems:?}"
        );
    }
    let last = stage_messages.last().expect("the stage has messages");
    assert!(
        last.0 == "user" && last.1.contains(ASK),
        "the rendered stage prompt comes last: {last:?}"
    );
}

const PROVIDER_STAGES: &str = r#"
[[provider.definition]]
name = "mistral"
backend = "openai_compat"
base_url = "CLOUD_URL"
api_key = "mistral-key"
models = [{ id = "z-ai/glm-flash-latest" }]

[[profiles]]
name = "providers"

  [[profiles.stages]]
  name = "first"
  provider = "anthropic"
  model = "claude-haiku-5-5"
  prompt = "draft"

  [[profiles.stages]]
  name = "second"
  provider = "mistral"
  model = "z-ai/glm-flash-latest"
  prompt = "refine"
  input = "request+previous"
"#;

#[tokio::test]
async fn anthropic_and_mistral_stages_call_their_providers_and_glm_flash_is_told_to_be_terse() {
    let w = world("", PROVIDER_STAGES).await;

    let outcome = run_profile(&w, "providers", conv(ASK)).await;

    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert_eq!(outcome.text, "reply from z-ai/glm-flash-latest");
    only_request(&w.gem, "/v1/chat/completions", "claude-haiku-5-5");
    let glm = only_request(&w.cloud, "/v1/chat/completions", "z-ai/glm-flash-latest");
    let glm_messages = messages_of(&glm);
    assert_eq!(glm_messages[0].0, "system");
    assert!(
        glm_messages[0].1.starts_with("Answer tersely."),
        "GLM Flash should get its terse style prompt first: {glm_messages:?}"
    );
    assert!(
        glm_messages
            .last()
            .is_some_and(|(_, text)| text.contains("reply from claude-haiku-5-5")),
        "the mistral stage reads the anthropic stage output: {glm_messages:?}"
    );
}

const DISABLED_PRIMARY_STAGE: &str = r#"
[[provider.definition]]
name = "mistral"
enabled = false
backend = "openai_compat"
base_url = "CLOUD_URL"
api_key = "mistral-key"
models = [{ id = "claude-haiku-5-5" }]

[[profiles]]
name = "fallback"

  [[profiles.stages]]
  name = "only"
  provider = "mistral"
  alternate_providers = ["anthropic"]
  model = "claude-haiku-5-5"
  prompt = "passthrough"
  input = "request"
"#;

#[tokio::test]
async fn a_disabled_primary_provider_hands_the_stage_to_its_alternate() {
    let w = world("", DISABLED_PRIMARY_STAGE).await;

    let outcome = run_profile(&w, "fallback", conv(ASK)).await;

    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    only_request(&w.gem, "/v1/chat/completions", "claude-haiku-5-5");
    assert_eq!(
        w.cloud.count("/v1/chat/completions"),
        0,
        "a disabled primary provider must not receive any request"
    );
}

#[tokio::test]
async fn a_stage_without_provider_or_tier_fails_without_calling_any_backend() {
    let w = world("", "").await;
    let profile = ProfileConfig {
        name: "bare".into(),
        stages: vec![StageConfig {
            name: "bare".into(),
            tier: None,
            model: "bare-m".into(),
            prompt: "draft".into(),
            input: InputMode::Request,
            tools: false,
            effort: None,
            auto_effort: None,
            temperature: None,
            num_ctx: None,
            keep_alive: None,
            timeout_seconds: 5,
            provider: None,
            alternate_providers: Vec::new(),
            guard: None,
        }],
        ..ProfileConfig::default()
    };

    let outcome = drive(Arc::clone(&w.h.app), profile, conv(ASK)).await;

    assert_eq!(outcome.errors.len(), 1, "{:?}", outcome.errors);
    assert!(
        outcome.errors[0].contains("stage 1/1 bare (bare-m) failed"),
        "{:?}",
        outcome.errors
    );
    assert!(outcome.text.is_empty());
    assert_eq!(w.local.count("/api/chat"), 0, "no backend should be called");
    assert_eq!(w.cloud.count("/v1/chat/completions"), 0);
    assert_eq!(w.gem.count("/v1/chat/completions"), 0);
}

const CAPPED: &str = r#"
[[profiles]]
name = "short"

  [[profiles.stages]]
  name = "short"
  tier = "local"
  model = "draft-m"
  prompt = "passthrough"
  timeout_seconds = 7

[[profiles]]
name = "long"

  [[profiles.stages]]
  name = "long"
  tier = "local"
  model = "draft-m"
  prompt = "passthrough"
"#;

fn estimator_prompts(mock: &Mock, path: &str, model: &str) -> Vec<String> {
    // Model-specific style prompts (GLM Flash) may precede the estimate prompt.
    requests_for(mock, path, model)
        .iter()
        .flat_map(|body| messages_of(body).into_iter().map(|(_, text)| text))
        .filter(|text| text.starts_with("Estimate a safe maximum runtime"))
        .collect()
}

#[tokio::test]
async fn the_local_estimator_sees_the_stage_cap_and_a_bounded_excerpt() {
    let w = world(
        &format!("model = \"{NEMOTRON}\"\nmax_stage_timeout_seconds = 60"),
        CAPPED,
    )
    .await;
    // "0" is no estimate: the stage keeps its hard cap and still answers.
    w.local
        .set(|behavior| behavior.reply = per_model(&[(NEMOTRON, "0")]));

    let short = run_profile(&w, "short", conv(&"é".repeat(2000))).await;
    let long = run_profile(&w, "long", conv("hello")).await;

    for outcome in [&short, &long] {
        assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
        assert_eq!(outcome.text, "reply from draft-m:latest");
    }
    let prompts = estimator_prompts(&w.local, "/api/chat", NEMOTRON);
    assert_eq!(prompts.len(), 2, "one estimate per stage: {prompts:?}");
    let short_prompt = prompts
        .iter()
        .find(|prompt| prompt.contains("Pipeline stage: short"))
        .expect("the short stage was estimated");
    assert!(
        short_prompt.contains("Hard maximum: 7 seconds"),
        "a stage timeout below the global maximum is the cap: {short_prompt}"
    );
    let excerpt = short_prompt
        .split("Input excerpt:\n")
        .nth(1)
        .expect("the prompt ends with the input excerpt");
    assert_eq!(excerpt.chars().count(), 1200, "the excerpt is bounded");
    let long_prompt = prompts
        .iter()
        .find(|prompt| prompt.contains("Pipeline stage: long"))
        .expect("the long stage was estimated");
    assert!(
        long_prompt.contains("Hard maximum: 60 seconds"),
        "the global maximum caps a longer stage timeout: {long_prompt}"
    );
}

const ONE_STAGE: &str = r#"
[[profiles]]
name = "solo"

  [[profiles.stages]]
  name = "solo"
  tier = "local"
  model = "draft-m"
  prompt = "passthrough"
  timeout_seconds = 30
"#;

#[tokio::test]
async fn the_haiku_estimator_uses_the_anthropic_fallback_and_its_answer_is_clamped() {
    let local = spawn_ollama(LOCAL_MODELS, LOCAL_MODELS).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    local.set(|behavior| behavior.delay = Some(Duration::from_millis(1500)));
    let toml = config(&local.url, &remote.url, &cloud.url, &gem.url, ONE_STAGE)
        .replace("dialect = \"gemini\"", "dialect = \"anthropic\"")
        .replace(
            "[router.timeout_estimator]\nenabled = false",
            "[router.timeout_estimator]\nenabled = true\nmodel = \"claude-haiku-5-5\"\nmin_stage_timeout_seconds = 1\nmax_stage_timeout_seconds = 1",
        );
    let h = start(&toml).await;
    // Far above the hard maximum: clamped to it rather than rejected.
    gem.set(|behavior| behavior.reply = Reply::Text("900".into()));
    let w = World {
        local,
        cloud,
        gem,
        h,
    };

    let outcome = run_profile(&w, "solo", conv("hello")).await;

    assert_eq!(outcome.errors.len(), 1, "the slow stage should hit its cap");
    assert!(
        outcome.errors[0].contains("timed out after 1s"),
        "the estimator's 900s answer must be clamped to the 1s maximum: {:?}",
        outcome.errors
    );
    assert!(
        outcome.text.is_empty(),
        "the delayed answer must not escape"
    );
    let prompts = estimator_prompts(&w.gem, "/v1/chat/completions", "claude-haiku-5-5");
    assert_eq!(
        prompts.len(),
        1,
        "the anthropic quota fallback should answer the estimate"
    );
    assert!(
        prompts[0].contains("Hard maximum: 1 seconds"),
        "{}",
        prompts[0]
    );
    assert!(
        estimator_prompts(&w.cloud, "/v1/chat/completions", "claude-haiku-5-5").is_empty(),
        "the cloud tier is not asked when an anthropic provider exists"
    );
}

#[tokio::test]
async fn openrouter_estimators_call_the_openrouter_definition() {
    for (setting, model) in [
        ("openrouter.luna", "openai/gpt-6-luna"),
        ("openrouter.haiku", "anthropic/claude-haiku-5.5"),
        ("openrouter.free", "openrouter/free"),
        ("openrouter.glm", "z-ai/glm-flash-latest"),
    ] {
        let extra = format!(
            "{ONE_STAGE}\n[[provider.definition]]\nname = \"openrouter\"\nbackend = \"openai_compat\"\nbase_url = \"CLOUD_URL\"\napi_key = \"openrouter-key\"\nmodels = [{{ id = \"openai/gpt-6-luna\" }}, {{ id = \"anthropic/claude-haiku-5.5\" }}, {{ id = \"openrouter/free\", alias = \"free\" }}, {{ id = \"z-ai/glm-flash-latest\", alias = \"glm\" }}]\n"
        );
        let w = world(
            &format!("model = \"{setting}\"\nmin_stage_timeout_seconds = 3\nmax_stage_timeout_seconds = 5"),
            &extra,
        ).await;
        w.local
            .set(|behavior| behavior.delay = Some(Duration::from_millis(1500)));
        // A 1s estimate must be raised to 3s for the delayed stage to finish.
        w.cloud
            .set(|behavior| behavior.reply = Reply::Text("1".into()));

        let outcome = run_profile(&w, "solo", conv("hello")).await;

        assert!(outcome.errors.is_empty(), "{setting}: {:?}", outcome.errors);
        assert_eq!(outcome.text, "reply from draft-m:latest");
        let prompts = estimator_prompts(&w.cloud, "/v1/chat/completions", model);
        assert_eq!(
            prompts.len(),
            1,
            "{setting} should ask OpenRouter for {model}"
        );
        assert!(
            prompts[0].contains("Hard maximum: 5 seconds"),
            "{}",
            prompts[0]
        );
    }
}
