#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::profiles`, exercising the public API.

use super::*;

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
    assert_eq!(
        code.stages
            .iter()
            .map(|stage| stage.model.as_str())
            .collect::<Vec<_>>(),
        ["gpt-6-luna", "claude-haiku-5-5"]
    );
    assert!(
        code.stages
            .iter()
            .all(|stage| stage.on_error == OnError::Skip)
    );
    assert_eq!(
        code.stages[0].provider,
        Some(ai_router::config::ProfileProvider::Openai)
    );
    assert_eq!(code.stages[1].tier, None);
    assert_eq!(
        code.stages[1].provider,
        Some(ai_router::config::ProfileProvider::Anthropic)
    );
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
    assert!(
        select(&cfg(), "profile/nope", &conv("x"))
            .expect_err("test setup failed")
            .contains("docs")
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
    // ( and ) counts differ: balanced input vs unbalanced output
    assert!(
        guard_rejects(Guard::CodePreserving, input, out)
            .expect("test setup failed")
            .contains("unbalanced")
    );
}

#[test]
fn stage_prompt_rendering_respects_input_mode() {
    let c = cfg();
    let code = c
        .profiles
        .iter()
        .find(|p| p.name == "code")
        .expect("test setup failed");
    let mut conversation = conv("make a parser");
    let draft = stage_conversation(&c, &code.stages[0], &mut conversation, "", "rust", false);
    assert!(draft.messages[0].text.contains("make a parser"));
    assert!(draft.tools.is_empty());
    let refine = stage_conversation(
        &c,
        &code.stages[1],
        &mut conversation,
        "PREV",
        "rust",
        false,
    );
    assert!(
        refine.messages[0].text.contains("make a parser")
            && refine.messages[0].text.contains("PREV")
    );
    let mut cleanup_stage = code.stages[1].clone();
    cleanup_stage.input = InputMode::Previous;
    cleanup_stage.prompt = "cleanup".into();
    let cleanup = stage_conversation(&c, &cleanup_stage, &mut conversation, "PREV", "rust", false);
    assert!(
        cleanup.messages[0].text.contains("PREV")
            && !cleanup.messages[0].text.contains("make a parser")
    );
}

#[test]
fn router_style_instructions_survive_profile_prompt_rendering() {
    let c = cfg();
    let code = c
        .profiles
        .iter()
        .find(|p| p.name == "code")
        .expect("test setup failed");
    let mut conversation = conv("make a parser");
    conversation
        .messages
        .insert(0, Message::text(Role::System, AUTO_STYLE_PROMPT));
    conversation
        .messages
        .insert(1, Message::text(Role::System, CODEGEN_WORKFLOW_PROMPT));
    conversation
        .messages
        .insert(2, Message::text(Role::System, RUST_ERROR_HANDLING_PROMPT));
    let stage = stage_conversation(&c, &code.stages[0], &mut conversation, "", "rust", false);
    assert_eq!(stage.messages[0].role, Role::System);
    assert_eq!(stage.messages[0].text, AUTO_STYLE_PROMPT);
    assert_eq!(stage.messages[1].role, Role::System);
    assert_eq!(stage.messages[1].text, CODEGEN_WORKFLOW_PROMPT);
    assert_eq!(stage.messages[2].role, Role::System);
    assert_eq!(stage.messages[2].text, RUST_ERROR_HANDLING_PROMPT);
}

#[test]
fn glm_style_prompt_is_added_only_for_glm_flash() {
    let mut glm = conv("hi");
    add_model_style(&mut glm, "~z-ai/glm-flash-latest");
    assert_eq!(glm.messages[0].text, GLM_STYLE_PROMPT);
    let mut other = conv("hi");
    add_model_style(&mut other, "openai/gpt-6-luna");
    assert_eq!(other.messages.len(), 1);
    assert!(!AUTO_STYLE_PROMPT.contains("GLM"));
}

#[test]
fn only_the_last_stage_gets_tools_and_passthrough_keeps_the_conversation() {
    let c = cfg();
    let chat = c
        .profiles
        .iter()
        .find(|p| p.name == "chat")
        .expect("test setup failed");
    let mut conversation = conv("hi");
    conversation.tools.push(ai_router::ir::ToolDef {
        name: "t".into(),
        description: None,
        parameters: None,
    });
    let mut passthrough_last = conversation.clone();
    let s = stage_conversation(
        &c,
        &chat.stages[0],
        &mut passthrough_last,
        "",
        "unknown",
        true,
    );
    assert_eq!(s, conversation);
    assert_eq!(passthrough_last, Conversation::default());

    let mut passthrough_intermediate = conversation.clone();
    let intermediate = stage_conversation(
        &c,
        &chat.stages[0],
        &mut passthrough_intermediate,
        "",
        "unknown",
        false,
    );
    assert_eq!(intermediate, conversation);
    assert_eq!(passthrough_intermediate, conversation);

    let code = c
        .profiles
        .iter()
        .find(|p| p.name == "code")
        .expect("test setup failed");
    let mut intermediate_conversation = conversation.clone();
    let mid = stage_conversation(
        &c,
        &code.stages[0],
        &mut intermediate_conversation,
        "p",
        "rust",
        false,
    );
    assert!(mid.tools.is_empty());
    let mut final_conversation = conversation.clone();
    let end = stage_conversation(
        &c,
        code.stages.last().expect("test setup failed"),
        &mut final_conversation,
        "p",
        "rust",
        true,
    );
    assert_eq!(end.tools.len(), 1);
    assert!(final_conversation.tools.is_empty());
}

#[test]
fn fallback_tries_other_models_before_higher_tiers() {
    let c = cfg();
    let mut stage = c.profiles[0].stages[0].clone();
    stage.provider = None;
    stage.tier = Some(Tier::Local);
    stage.model = "nemotron-3.5-lightning:latest".into();
    assert_eq!(stage_steps(&stage, &c).len(), 1);
    stage.on_error = OnError::Fallback;
    let steps = stage_steps(&stage, &c);
    assert_eq!(steps.len(), 3);
    assert!(matches!(
        &steps[0],
        Step::Tier { models: Some(models), .. }
            if models[0] == stage.model
                && models.contains(&"local-secondary".to_owned())
    ));

    stage.tier = Some(Tier::Remote);
    stage.model = "glm-4.7-flash:latest".into();
    stage.provider = None;
    let remote_steps = stage_steps(&stage, &c);
    assert!(matches!(
        remote_steps.as_slice(),
        [
            Step::Tier {
                tier: Tier::Remote,
                ..
            },
            Step::Tier {
                tier: Tier::Local,
                models: None
            },
            Step::Tier {
                tier: Tier::Cloud,
                models: None
            },
        ]
    ));

    stage.tier = None;
    assert!(stage_steps(&stage, &c).is_empty());
}

#[tokio::test]
async fn tools_and_completion_rewarm_handle_missing_stage_configuration() {
    let mut config = cfg();
    config.tiers.clear();
    let app = std::sync::Arc::new(App::new(config).expect("test app builds"));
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
        temperature: None,
        num_ctx: None,
        keep_alive: None,
        timeout_seconds: 1,
        on_error: OnError::default(),
        provider: None,
        guard: None,
    });
    assert!(!tools_ok(&app, &profile, &conversation).await);
    app.rewarm_completion_model(&profile);

    let mut config = cfg();
    config.tiers.retain(|tier| tier.name != Tier::Local);
    config.completion = Some(ai_router::config::CompletionConfig {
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
    let app = std::sync::Arc::new(App::new(config).expect("test app builds"));
    app.rewarm_completion_model(&profile);
}

#[test]
fn a_provider_stage_goes_straight_to_that_provider() {
    let c = cfg();
    let code = c
        .profiles
        .iter()
        .find(|p| p.name == "code")
        .expect("test setup failed");
    assert_eq!(
        stage_steps(&code.stages[0], &c),
        [Step::ProfileProvider {
            provider: ai_router::config::ProfileProvider::Openai,
            model: "gpt-6-luna".into(),
        }]
    );
}

#[test]
fn provider_stage_fallback_tries_the_configured_quota_fallback() {
    let c = cfg();
    let mut stage = c.profiles[0].stages[0].clone();
    stage.tier = Some(Tier::Cloud);
    stage.provider = Some(ai_router::config::ProfileProvider::Openai);
    stage.model = "gpt-6-luna".into();
    stage.on_error = OnError::Fallback;
    assert_eq!(
        stage_steps(&stage, &c),
        [
            Step::ProfileProvider {
                provider: ai_router::config::ProfileProvider::Openai,
                model: "gpt-6-luna".into(),
            },
            Step::QuotaFallback {
                model: c
                    .cloud
                    .as_ref()
                    .expect("test setup failed")
                    .quota_fallback
                    .as_ref()
                    .expect("test setup failed")
                    .models[0]
                    .clone(),
            },
        ]
    );
}

#[test]
fn mistral_provider_stage_falls_back_to_the_openrouter_models() {
    let c = cfg();
    let mut stage = c.profiles[0].stages[0].clone();
    stage.tier = Some(Tier::Cloud);
    stage.provider = Some(ai_router::config::ProfileProvider::Mistral);
    stage.model = "mistral-code-latest".into();
    stage.on_error = OnError::Fallback;

    let mut with_or = c.clone();
    let openrouter = with_or
        .provider
        .definition
        .iter_mut()
        .find(|definition| definition.name == "openrouter")
        .expect("the example defines OpenRouter");
    openrouter.enabled = true;
    openrouter.models = vec!["openrouter/free".into(), "~z-ai/glm-flash-latest".into()];
    assert_eq!(
        stage_steps(&stage, &with_or),
        [
            Step::ProfileProvider {
                provider: ai_router::config::ProfileProvider::Mistral,
                model: "mistral-code-latest".into(),
            },
            Step::OpenRouter {
                model: "openrouter/free".into(),
            },
            Step::OpenRouter {
                model: "~z-ai/glm-flash-latest".into(),
            },
        ]
    );

    // Without an OpenRouter provider definition there is nothing to fall back to.
    assert_eq!(
        stage_steps(&stage, &c),
        [Step::ProfileProvider {
            provider: ai_router::config::ProfileProvider::Mistral,
            model: "mistral-code-latest".into(),
        }]
    );
}

#[test]
fn openai_provider_stage_without_a_quota_fallback_has_no_fallback_steps() {
    let mut c = cfg();
    c.cloud.as_mut().expect("test setup failed").quota_fallback = None;
    let mut stage = c.profiles[0].stages[0].clone();
    stage.tier = Some(Tier::Cloud);
    stage.provider = Some(ai_router::config::ProfileProvider::Openai);
    stage.on_error = OnError::Fallback;
    assert_eq!(
        stage_steps(&stage, &c),
        [Step::ProfileProvider {
            provider: ai_router::config::ProfileProvider::Openai,
            model: stage.model.clone(),
        }]
    );
}

#[test]
fn anthropic_provider_stage_falls_back_to_the_primary_cloud_tier() {
    let c = cfg();
    let mut stage = c.profiles[0].stages[0].clone();
    stage.tier = Some(Tier::Cloud);
    stage.provider = Some(ai_router::config::ProfileProvider::Anthropic);
    stage.model = "claude-haiku-5-5".into();
    stage.on_error = OnError::Fallback;
    assert_eq!(
        stage_steps(&stage, &c),
        [
            Step::ProfileProvider {
                provider: ai_router::config::ProfileProvider::Anthropic,
                model: "claude-haiku-5-5".into(),
            },
            Step::Tier {
                tier: Tier::Cloud,
                models: Some(
                    c.tier(Tier::Cloud)
                        .expect("test setup failed")
                        .models
                        .clone()
                ),
            },
        ]
    );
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
            "{base}{}",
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

#[test]
fn fenced_code_is_the_code_and_plain_text_is_all_code() {
    assert_eq!(code_of("plain text"), "plain text");
    assert_eq!(code_of("intro\n```rust\nfn a() {}\n```\n"), "fn a() {}\n");
}

#[test]
fn timeout_classifier_budgets_are_hard_capped_and_model_selectable() {
    let mut c = cfg();
    let stage = c.profiles[0].stages[0].clone();
    assert_eq!(stage_timeout_cap(&stage, &c), Duration::from_secs(120));
    assert_eq!(
        parse_timeout_estimate("30", 15, 60),
        Some(Duration::from_secs(30))
    );
    assert_eq!(
        parse_timeout_estimate("1", 15, 60),
        Some(Duration::from_secs(15))
    );
    assert_eq!(
        parse_timeout_estimate("900", 15, 60),
        Some(Duration::from_secs(60))
    );
    assert_eq!(parse_timeout_estimate("0", 15, 60), None);
    assert_eq!(parse_timeout_estimate("about 30 seconds", 15, 60), None);

    c.router.timeout_estimator.max_stage_timeout_seconds = 45;
    assert_eq!(stage_timeout_cap(&stage, &c), Duration::from_secs(45));
    let short_stage = StageConfig {
        timeout_seconds: 30,
        ..stage.clone()
    };
    assert_eq!(stage_timeout_cap(&short_stage, &c), Duration::from_secs(30));
    assert!(matches!(
        timeout_estimator_steps(&c).as_slice(),
        [Step::ProfileProvider { model, .. }] if model == "gpt-6-luna"
    ));
    c.router.timeout_estimator.model = TimeoutEstimatorModel::OpenRouterLuna;
    assert_eq!(
        timeout_estimator_steps(&c),
        [Step::OpenRouter {
            model: "openai/gpt-6-luna".into(),
        }]
    );
    c.router.timeout_estimator.model = TimeoutEstimatorModel::Haiku55;
    assert_eq!(
        timeout_estimator_steps(&c),
        [Step::ProfileProvider {
            provider: ai_router::config::ProfileProvider::Anthropic,
            model: "claude-haiku-5-5".into(),
        }]
    );
    c.router.timeout_estimator.model = TimeoutEstimatorModel::Nemotron35Lightning;
    assert!(matches!(
        timeout_estimator_steps(&c).as_slice(),
        [Step::Tier { tier: Tier::Local, models: Some(models) }]
            if models == &["nemotron-3.5-lightning:latest"]
    ));
}

#[test]
fn timeout_classifier_prompt_only_includes_a_bounded_input_excerpt() {
    let c = cfg();
    let stage = &c.profiles[0].stages[0];
    let conv = conv(&"é".repeat(2000));
    let prompt = estimator_prompt(stage, &conv, Duration::from_secs(60));
    let excerpt = prompt
        .split("Input excerpt:\n")
        .nth(1)
        .expect("test setup failed");
    assert_eq!(excerpt.chars().count(), 1200);
    assert!(prompt.contains("Hard maximum: 60 seconds"));
}
