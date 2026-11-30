#![allow(clippy::expect_used)]
//! Provider model schema contracts through public configuration and HTTP APIs.

#[path = "unit_support.rs"]
mod support;

use ai_router::config::{Config, ConfigError, ModelDefinition};
use serde_json::{Value, json};
use support::{spawn_compat, start};

fn config_text(provider_fields: &str) -> String {
    format!(
        r#"
[router]
log_decisions = ""
[router.timeout_estimator]
enabled = false

[[provider.definition]]
name = "openai"
backend = "openai"
{provider_fields}
"#
    )
}

fn parse_models(models: &str) -> Config {
    Config::from_toml_str(&config_text(&format!("models = {models}")))
        .expect("valid inline model definitions should parse and validate")
}

#[test]
fn inline_definitions_preserve_order_and_expose_metadata() {
    let config = parse_models(
        r#"[
            { id = "z-vision", alias = "see", support_image = true },
            { id = "a-text" },
            { id = "m-text", alias = "write", support_image = false },
        ]"#,
    );
    let provider = config.provider("openai").expect("openai should be defined");
    assert_eq!(
        provider.model_ids().collect::<Vec<_>>(),
        ["z-vision", "a-text", "m-text"],
        "model IDs should retain declaration order rather than sort order"
    );
    assert_eq!(
        provider.model_aliases().collect::<Vec<_>>(),
        [("see", "z-vision"), ("write", "m-text")],
        "alias iteration should skip unaliased models without changing order"
    );
    let definitions: &[ModelDefinition] = config.provider_models("openai");
    assert_eq!(definitions.len(), 3, "all definitions should be exposed");
    assert_eq!(definitions[0].id, "z-vision");
    assert_eq!(definitions[0].alias.as_deref(), Some("see"));
    assert!(
        definitions[0].support_image,
        "explicit true should be retained"
    );
    assert_eq!(definitions[1].id, "a-text");
    assert_eq!(definitions[1].alias, None, "an alias is optional");
    assert!(
        !definitions[1].support_image,
        "image support defaults to false"
    );
    assert!(
        !definitions[2].support_image,
        "explicit false should be retained"
    );
    assert!(
        config.provider_models("undefined").is_empty(),
        "an undefined provider should expose no model definitions"
    );
}

#[test]
fn omitted_and_empty_model_lists_allow_unlisted_ids_without_image_support() {
    for fields in ["", "models = []"] {
        let config = Config::from_toml_str(&config_text(fields))
            .expect("an omitted or empty allowlist should be valid for openai");
        let provider = config.provider("openai").expect("openai should be defined");
        assert!(config.provider_models("openai").is_empty());
        assert_eq!(provider.model_ids().count(), 0);
        assert_eq!(provider.model_aliases().count(), 0);
        assert_eq!(
            provider.resolve_model("unlisted").as_deref(),
            Some("unlisted")
        );
        assert!(config.model_allowed("openai", "unlisted"));
        assert!(
            !provider.supports_images("unlisted"),
            "an unrestricted allowlist does not imply image support"
        );
    }
}

#[test]
fn model_and_alias_resolution_is_exact_and_self_aliases_are_allowed() {
    let config =
        parse_models(r#"[{ id = "Model-v1", alias = "Fast" }, { id = "self", alias = "self" }]"#);
    let provider = config.provider("openai").expect("openai should be defined");
    for (requested, expected) in [
        ("Model-v1", "Model-v1"),
        ("Fast", "Model-v1"),
        ("self", "self"),
    ] {
        assert_eq!(
            provider.resolve_model(requested).as_deref(),
            Some(expected),
            "{requested} should resolve to its exact configured ID"
        );
    }
    for requested in [
        "model-v1",
        "fast",
        " Fast",
        "Fast ",
        "Model-v1:latest",
        "missing",
    ] {
        assert!(
            provider.resolve_model(requested).is_none(),
            "resolution must not normalize or invent a match for {requested:?}"
        );
    }
}

#[test]
fn image_support_uses_exact_ids_not_aliases_or_implicit_tags() {
    let config = parse_models(
        r#"[
            { id = "vision:latest", alias = "see", support_image = true },
            { id = "text" },
            { id = "disabled", support_image = false },
        ]"#,
    );
    let provider = config.provider("openai").expect("openai should be defined");
    assert!(provider.supports_images("vision:latest"));
    for model in [
        "see",
        "vision",
        "Vision:latest",
        "text",
        "disabled",
        "unknown",
    ] {
        assert!(
            !provider.supports_images(model),
            "only an exact ID with support_image = true supports images: {model}"
        );
    }
    let resolved = provider.resolve_model("see").expect("see should resolve");
    assert!(
        provider.supports_images(&resolved),
        "resolve aliases before checking images"
    );
}

#[test]
fn invalid_ids_and_aliases_are_rejected_during_validation() {
    for (models, diagnostic) in [
        (r#"[{ id = "" }]"#, "model id must not be blank"),
        (r#"[{ id = " \t" }]"#, "model id must not be blank"),
        (
            r#"[{ id = "same" }, { id = "same", alias = "other" }]"#,
            "model id `same` is defined twice",
        ),
        (r#"[{ id = "m", alias = "" }]"#, "aliases must be non-empty"),
        (
            r#"[{ id = "m", alias = " \t" }]"#,
            "aliases must be non-empty",
        ),
        (r#"[{ id = "m", alias = "bad/alias" }]"#, "without `/`"),
        (
            r#"[{ id = "a", alias = "same" }, { id = "b", alias = "same" }]"#,
            "alias `same` is defined twice",
        ),
        (
            r#"[{ id = "a", alias = "b" }, { id = "b" }]"#,
            "collides with another model id",
        ),
        (
            r#"[{ id = "b" }, { id = "a", alias = "b" }]"#,
            "collides with another model id",
        ),
    ] {
        let error = Config::from_toml_str(&config_text(&format!("models = {models}")))
            .expect_err("invalid model IDs and aliases must fail configuration validation");
        assert!(
            matches!(error, ConfigError::Invalid(_)),
            "expected a validation error: {error}"
        );
        let message = error.to_string();
        assert!(
            message.contains("openai") && message.contains(diagnostic),
            "{models}: {message}"
        );
    }
}

#[test]
fn malformed_model_definitions_are_rejected_during_deserialization() {
    for models in [
        r#"[{ alias = "missing-id" }]"#,
        r#"[{ id = 42 }]"#,
        r#"[{ id = true }]"#,
        r#"[{ id = ["m"] }]"#,
        r#"[{ id = "m", alias = 42 }]"#,
        r#"[{ id = "m", alias = ["short"] }]"#,
        r#"[{ id = "m", support_image = "true" }]"#,
        r#"[{ id = "m", support_image = 1 }]"#,
        r#"[{ id = "m", support_images = true }]"#,
        r#"[{ id = "m", unknown = "field" }]"#,
        r#"{ id = "m" }"#,
        r#""m""#,
        "[42]",
    ] {
        let error = Config::from_toml_str(&config_text(&format!("models = {models}")))
            .expect_err("missing IDs, wrong types, and unknown fields must not deserialize");
        assert!(matches!(error, ConfigError::Parse(_)), "{models}: {error}");
    }
}

#[test]
fn legacy_provider_model_syntax_is_intentionally_rejected() {
    for fields in [
        r#"models = ["m"]"#,
        r#"models = [{ id = "m" }, "legacy"]"#,
        "models = [{ id = \"m\" }]\naliases = { short = \"m\" }",
        "models = [{ id = \"m\" }]\nimage_models = [\"m\"]",
        "models = [{ id = \"m\" }]\n[provider.definition.aliases]\nshort = \"m\"",
    ] {
        let error = Config::from_toml_str(&config_text(fields))
            .expect_err("legacy string entries and provider-level metadata must be rejected");
        assert!(matches!(error, ConfigError::Parse(_)), "{fields}: {error}");
    }
}

#[test]
fn ids_and_aliases_are_scoped_to_each_provider() {
    let text = format!(
        "{}\n{}",
        config_text(r#"models = [{ id = "shared", alias = "short" }]"#),
        r#"
[[provider.definition]]
name = "mistral"
backend = "mistral"
models = [{ id = "different", alias = "short" }, { id = "shared" }]
"#
    );
    let config = Config::from_toml_str(&text)
        .expect("different providers may reuse model IDs and alias names");
    for (selector, name, id) in [
        ("openai.short", "openai", "shared"),
        ("mistral.short", "mistral", "different"),
    ] {
        let (provider, resolved) = config
            .resolve_cycle_selector(selector)
            .expect("a provider-scoped alias should resolve");
        assert_eq!((provider.name.as_str(), resolved.as_ref()), (name, id));
    }
}

#[test]
fn cycle_selectors_resolve_inline_aliases_and_keep_configured_order() {
    let text = format!(
        "{}\n{}",
        config_text(r#"models = [{ id = "m", alias = "short" }]"#),
        r#"
[[provider.definition]]
name = "openrouter"
backend = "openai_compat"
models = [{ id = "vendor/model", alias = "remote" }]
[global]
cycling_models_order = ["openai.short", "openrouter.remote", "openai.m", "vendor/model", "openai.short"]
"#
    );
    let config =
        Config::from_toml_str(&text).expect("inline aliases should be valid cycle selectors");
    assert_eq!(
        config.global.cycling_models_order,
        [
            "openai.short",
            "openrouter.remote",
            "openai.m",
            "vendor/model",
            "openai.short"
        ],
        "cycle order and repeated weighting entries should be preserved"
    );
    let resolved: Vec<_> = config
        .global
        .cycling_models_order
        .iter()
        .map(|selector| {
            let (provider, model) = config
                .resolve_cycle_selector(selector)
                .expect("every configured cycle selector should resolve");
            (provider.name.as_str(), model.into_owned())
        })
        .collect();
    assert_eq!(
        resolved,
        [
            ("openai", "m".to_owned()),
            ("openrouter", "vendor/model".to_owned()),
            ("openai", "m".to_owned()),
            ("openrouter", "vendor/model".to_owned()),
            ("openai", "m".to_owned()),
        ]
    );
    assert!(config.resolve_cycle_selector("openai.unknown").is_none());
}

#[test]
fn a_denied_model_cannot_be_selected_through_its_alias() {
    let text = format!(
        "{}\n[global]\ndeny_models = [\"blocked\"]\n",
        config_text(r#"models = [{ id = "blocked", alias = "short" }, { id = "allowed" }]"#)
    );
    let config =
        Config::from_toml_str(&text).expect("allowlisted models may also be globally denied");
    assert!(!config.model_allowed("openai", "blocked"));
    assert!(config.model_allowed("openai", "allowed"));
    assert!(config.resolve_cycle_selector("openai.blocked").is_none());
    assert!(config.resolve_cycle_selector("openai.short").is_none());
    let cycle_error =
        Config::from_toml_str(&format!("{text}cycling_models_order = [\"openai.short\"]"))
            .expect_err("a cycle alias must not bypass denial of its resolved ID");
    assert!(
        cycle_error.to_string().contains("cycling_models_order"),
        "{cycle_error}"
    );
    let profile_error = Config::from_toml_str(&format!(
        "{text}\n[[profiles]]\nname = \"blocked-profile\"\nprovider = \"openai\"\nmodel = \"short\"\nprompt = \"passthrough\""
    )).expect_err("a profile alias must not bypass denial of its resolved ID");
    assert!(
        profile_error.to_string().contains("not allowed"),
        "{profile_error}"
    );
}

#[test]
fn profile_stages_accept_inline_aliases_but_reject_unlisted_models() {
    for model in ["short", "m"] {
        let text = format!(
            "{}\n[[profiles]]\nname = \"writer\"\nprovider = \"openai\"\nmodel = \"{model}\"\nprompt = \"passthrough\"",
            config_text(r#"models = [{ id = "m", alias = "short" }]"#)
        );
        let config = Config::from_toml_str(&text)
            .expect("profile stages should accept either the inline alias or exact ID");
        let stage = &config.profiles[0].stages[0];
        assert_eq!(stage.provider.as_deref(), Some("openai"));
        assert_eq!(
            stage.model, model,
            "normalization should preserve the stage selector"
        );
    }
    let invalid = format!(
        "{}\n[[profiles]]\nname = \"writer\"\nprovider = \"openai\"\nmodel = \"unknown\"",
        config_text(r#"models = [{ id = "m", alias = "short" }]"#)
    );
    let error =
        Config::from_toml_str(&invalid).expect_err("an unlisted profile model should be rejected");
    assert!(error.to_string().contains("not allowed"), "{error}");
}

#[tokio::test]
async fn http_model_list_includes_inline_ids_and_aliases_but_not_denied_or_disabled_models() {
    let text = format!(
        "{}\n{}",
        config_text(
            r#"models = [{ id = "vision", alias = "see", support_image = true }, { id = "text" }, { id = "blocked", alias = "hidden" }]"#
        ),
        r#"
[[provider.definition]]
name = "mistral"
backend = "mistral"
enabled = false
models = [{ id = "disabled", alias = "off" }]
[global]
deny_models = ["blocked"]
"#
    );
    let harness = start(&text).await;
    let response = harness.get("/v1/models").await;
    assert_eq!(response.status, 200, "{}", response.body);
    let body = response.json();
    let ids: Vec<_> = body["data"]
        .as_array()
        .expect("model listing should contain a data array")
        .iter()
        .map(|entry| {
            entry["id"]
                .as_str()
                .expect("each listed model should have a string ID")
        })
        .collect();
    for id in ["openai.vision", "openai.see", "openai.text"] {
        assert!(ids.contains(&id), "{id} should be listed: {ids:?}");
    }
    for id in [
        "openai.blocked",
        "openai.hidden",
        "mistral.disabled",
        "mistral.off",
    ] {
        assert!(!ids.contains(&id), "{id} must not be advertised: {ids:?}");
    }
}

fn image_messages() -> Value {
    json!([{"role": "user", "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}
    ]}])
}

#[tokio::test]
async fn http_image_requests_resolve_aliases_and_use_inline_support_flags() {
    let upstream = spawn_compat().await;
    let text = config_text(&format!(
        r#"
base_url = "{}"
api_key = "test-key"
models = [
    {{ id = "vision", alias = "see", support_image = true }},
    {{ id = "text", alias = "write" }},
    {{ id = "no-vision", alias = "blind", support_image = false }},
]
"#,
        upstream.url
    ));
    let harness = start(&text).await;
    for selector in ["openai.vision", "openai.see"] {
        let response = harness.chat(selector, image_messages(), false).await;
        assert_eq!(response.status, 200, "{selector}: {}", response.body);
        let calls = upstream.seen("/v1/chat/completions");
        let request = calls
            .last()
            .expect("an image-capable model should reach the upstream");
        assert_eq!(
            request["model"], "vision",
            "the backend should receive the ID, not the alias"
        );
        assert_eq!(request["messages"][0]["content"][1]["type"], "image_url");
    }
    for selector in [
        "openai.text",
        "openai.write",
        "openai.no-vision",
        "openai.blind",
    ] {
        let before = upstream.count("/v1/chat/completions");
        let response = harness.chat(selector, image_messages(), false).await;
        assert!(
            (400..600).contains(&response.status),
            "{selector}: {}",
            response.body
        );
        assert!(
            response.body.contains("does not support images"),
            "{selector}: {}",
            response.body
        );
        assert_eq!(
            upstream.count("/v1/chat/completions"),
            before,
            "unsupported images must not reach the backend"
        );
    }
    let text_response = harness
        .chat(
            "openai.write",
            json!([{"role": "user", "content": "hello"}]),
            false,
        )
        .await;
    assert_eq!(
        text_response.status, 200,
        "text-only models should still handle text: {}",
        text_response.body
    );
}

#[tokio::test]
async fn http_profile_stage_sends_the_inline_alias_target_to_the_backend() {
    let upstream = spawn_compat().await;
    let text = config_text(&format!(
        r#"
base_url = "{}"
api_key = "test-key"
models = [{{ id = "canonical", alias = "short" }}]

[[profiles]]
name = "writer"
provider = "openai"
model = "short"
prompt = "passthrough"
tools = false
"#,
        upstream.url
    ));
    let harness = start(&text).await;
    let response = harness
        .chat(
            "profile/writer",
            json!([{"role": "user", "content": "hello"}]),
            false,
        )
        .await;
    assert_eq!(response.status, 200, "{}", response.body);
    let calls = upstream.seen("/v1/chat/completions");
    assert_eq!(
        calls.len(),
        1,
        "one profile stage should make one backend call"
    );
    assert_eq!(
        calls[0]["model"], "canonical",
        "profile aliases must resolve before dispatch"
    );
}
