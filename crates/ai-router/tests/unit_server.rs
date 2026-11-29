#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::server`, exercising the public API.

use super::*;

#[test]
fn invalid_header_parser_falls_back_to_empty_header() {
    let value = header_value_or_empty("invalid", |_| Err::<HeaderValue, _>("invalid"));
    assert!(value.is_empty());
}

#[tokio::test]
async fn cycle_chat_skips_remaining_models_after_provider_unavailable() {
    let mut config = match Config::from_toml_str(include_str!("../../../config.cycle.example.toml"))
    {
        Ok(config) => config,
        Err(error) => panic!("cycle example must parse: {error}"),
    };
    if let Some(ollama) = config
        .provider
        .definition
        .iter_mut()
        .find(|provider| provider.name == "ollama")
    {
        ollama.enabled = false;
    }
    let Some(openrouter) = config
        .provider
        .definition
        .iter_mut()
        .find(|provider| provider.name == "openrouter")
    else {
        panic!("cycle example must define OpenRouter");
    };
    openrouter.base_url = Some("http://127.0.0.1:1/v1".into());
    openrouter.api_key = Some("test-key".into());

    let Some(openai) = config
        .provider
        .definition
        .iter_mut()
        .find(|provider| provider.name == "openai")
    else {
        panic!("cycle example must define OpenAI");
    };
    openai.enabled = true;
    openai.models = vec!["gpt-6-luna".into()];
    openai.api_key_env = Some("AI_ROUTER_CYCLE_TEST_MISSING_KEY".into());
    config.global.cycling_models_order =
        ["openrouter.luna", "openrouter.haiku", "openai.gpt-6-luna"]
            .into_iter()
            .map(str::to_owned)
            .collect();

    let app = match App::new(config) {
        Ok(app) => Arc::new(app),
        Err(error) => panic!("cycle test app must build: {error}"),
    };
    let body = match serde_json::to_vec(&json!({
        "model": "cycle",
        "messages": [{"role": "user", "content": "hello"}],
    })) {
        Ok(body) => body,
        Err(error) => panic!("cycle request must serialize: {error}"),
    };
    let error = match chat(State(app), Bytes::from(body)).await {
        Ok(_) => panic!("all configured cycle test backends must fail"),
        Err(error) => error,
    };

    assert_eq!(error.attempts.len(), 3, "{:#?}", error.attempts);
    assert!(error.attempts[0].contains("luna"), "{:#?}", error.attempts);
    assert!(
        error.attempts[1].contains("skipped after it was unavailable"),
        "{:#?}",
        error.attempts
    );
    assert!(
        error.attempts[2].contains("no API key"),
        "{:#?}",
        error.attempts
    );
}

#[tokio::test]
async fn model_listing_includes_enabled_provider_aliases() {
    let config = ai_router::config::Config::from_toml_str(include_str!(
        "../../../config.cycle.example.toml"
    ))
    .expect("cycle example parses");
    let Json(response) = models(State(Arc::new(App::new(config).expect("app builds")))).await;
    let ids: Vec<&str> = response["data"]
        .as_array()
        .expect("model list is an array")
        .iter()
        .filter_map(|model| model["id"].as_str())
        .collect();

    assert!(ids.contains(&"openrouter.le-chonk"));
    assert!(ids.contains(&"openrouter.hydrogen"));
    assert!(!ids.iter().any(|id| id.starts_with("openai.")));
}

#[test]
fn auto_style_is_auto_only_and_codegen_workflow_is_task_based() {
    let mut auto = ai_router::ir::Conversation::default();
    auto.messages.push(ai_router::ir::Message::text(
        ai_router::ir::Role::System,
        "existing system instruction",
    ));
    auto.messages.push(ai_router::ir::Message::text(
        ai_router::ir::Role::User,
        "hello",
    ));
    apply_request_style(&mut auto, "auto");
    assert_eq!(auto.messages.len(), 3);
    assert_eq!(auto.messages[1].text, profiles::AUTO_STYLE_PROMPT);
    assert_eq!(auto.messages[2].role, ai_router::ir::Role::User);

    let mut coding = ai_router::ir::Conversation::default();
    coding.messages.push(ai_router::ir::Message::text(
        ai_router::ir::Role::User,
        "Implement a parser",
    ));
    apply_request_style(&mut coding, "openai.luna");
    assert_eq!(coding.messages.len(), 3);
    assert_eq!(coding.messages[0].text, profiles::CODEGEN_WORKFLOW_PROMPT);
    assert_eq!(
        coding.messages[1].text,
        ai_router::code_rules::for_language(None)[0]
    );

    let mut rust_coding = ai_router::ir::Conversation::default();
    rust_coding.messages.push(ai_router::ir::Message::text(
        ai_router::ir::Role::User,
        "Implement a Rust parser",
    ));
    apply_request_style(&mut rust_coding, "openai.luna");
    assert_eq!(rust_coding.messages.len(), 5);
    assert_eq!(
        rust_coding.messages[0].text,
        profiles::CODEGEN_WORKFLOW_PROMPT
    );
    assert_eq!(
        rust_coding.messages[1].text,
        profiles::RUST_ERROR_HANDLING_PROMPT
    );
    assert_eq!(
        rust_coding.messages[2].text,
        ai_router::code_rules::for_language(None)[0]
    );
    assert_eq!(
        rust_coding.messages[3].text,
        ai_router::code_rules::for_language(Some("rust"))[1]
    );

    let mut chat = ai_router::ir::Conversation::default();
    chat.messages.push(ai_router::ir::Message::text(
        ai_router::ir::Role::User,
        "What is a monad?",
    ));
    apply_request_style(&mut chat, "openai.luna");
    assert_eq!(chat.messages.len(), 1);

    let mut docs = ai_router::ir::Conversation::default();
    docs.messages.push(ai_router::ir::Message::text(
        ai_router::ir::Role::User,
        "Write documentation for this crate",
    ));
    apply_request_style(&mut docs, "profile/docs");
    assert_eq!(docs.messages.len(), 1);
}

#[test]
fn codegen_injects_generic_then_language_rules() {
    let mut conv = ai_router::ir::Conversation::default();
    conv.messages.push(ai_router::ir::Message::text(
        ai_router::ir::Role::User,
        "Implement a parser in Python\n```python\ndef f(): pass\n```",
    ));
    apply_request_style(&mut conv, "openai.luna");
    let texts: Vec<&str> = conv.messages.iter().map(|m| m.text.as_str()).collect();
    let generic = ai_router::code_rules::for_language(None)[0];
    let python = ai_router::code_rules::for_language(Some("python"))[1];
    assert!(texts.contains(&generic));
    assert!(texts.contains(&python));
}

#[test]
fn router_instructions_are_not_inserted_twice() {
    let mut conv = ai_router::ir::Conversation::default();
    conv.messages.push(ai_router::ir::Message::text(
        ai_router::ir::Role::User,
        "hello",
    ));
    apply_request_style(&mut conv, "auto");
    let once = conv.messages.len();
    apply_request_style(&mut conv, "auto");
    assert_eq!(conv.messages.len(), once);
    assert_eq!(conv.messages[0].text, profiles::AUTO_STYLE_PROMPT);
}

#[test]
fn constant_time_compare() {
    assert!(ct_eq("abc", "abc"));
    assert!(!ct_eq("abc", "abd"));
    assert!(!ct_eq("abc", "abcd"));
    assert!(ct_eq("", ""));
}

#[test]
fn header_values_are_sanitized() {
    let v = header_value("héllo\nworld");
    assert_eq!(v.to_str().expect("test setup failed"), "h?llo?world");
    assert!(header_value(&"x".repeat(1000)).len() <= 400);
    assert!(header_value_or_empty("clean", |_| Err(())).is_empty());
}

#[test]
fn auto_and_profile_ids() {
    assert!(
        is_auto_or_profile("auto")
            && is_auto_or_profile("auto:local")
            && is_auto_or_profile("auto:cloud")
            && is_auto_or_profile("cycle")
            && is_auto_or_profile("profile/code")
    );
    assert!(!is_auto_or_profile("local/x"));
}
