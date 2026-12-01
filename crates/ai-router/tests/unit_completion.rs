#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::completion`, exercising the public API.

#[path = "unit_support.rs"]
mod support;

use ai_router::completion::*;
use ai_router::router::App;

use serde_json::json;

fn fim(p: &str, s: &str) -> Fim {
    Fim {
        prefix: p.into(),
        suffix: s.into(),
    }
}

#[test]
fn star_coder_format() {
    let p = "<fim_prefix>fn main() {\n    let x = <fim_suffix>;\n}<fim_middle>";
    assert_eq!(parse_fim(p, None), fim("fn main() {\n    let x = ", ";\n}"));
}

#[test]
fn qwen_and_codegemma_format() {
    let p = "<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>";
    assert_eq!(parse_fim(p, None), fim("a", "b"));
}

#[test]
fn mellum_order_suffix_first() {
    let p = "<fim_suffix>tail<fim_prefix>head<fim_middle>";
    assert_eq!(parse_fim(p, None), fim("head", "tail"));
}

#[test]
fn code_llama_padding_is_stripped() {
    assert_eq!(
        parse_fim("<PRE> head <SUF> tail <MID>", None),
        fim("head", "tail")
    );
}

#[test]
fn deepseek_format() {
    let p = "<｜fim▁begin｜>head<｜fim▁hole｜>tail<｜fim▁end｜>";
    assert_eq!(parse_fim(p, None), fim("head", "tail"));
}

#[test]
fn codestral_format_has_suffix_first() {
    assert_eq!(
        parse_fim("[SUFFIX]tail[PREFIX]head", None),
        fim("head", "tail")
    );
}

#[test]
fn no_markers_is_all_prefix_and_suffix_field_wins() {
    assert_eq!(parse_fim("just text", None), fim("just text", ""));
    assert_eq!(parse_fim("pre", Some("post")), fim("pre", "post"));
}

#[test]
fn code_that_mentions_markers_in_the_middle_of_the_prefix_still_splits_once() {
    // a literal marker inside the *prefix text* is indistinguishable; we only
    // promise a deterministic split at the first marker of each kind
    let p = "<fim_prefix>let s = \"x\";<fim_suffix>\n<fim_middle>";
    let f = parse_fim(p, None);
    assert_eq!(f.prefix, "let s = \"x\";");
    assert_eq!(f.suffix, "\n");
}

#[test]
fn request_prompt_can_be_an_array_and_stops_parse() {
    let r: CompletionRequest = serde_json::from_value(
        json!({"model": "autocomplete", "prompt": ["a", "b"], "stop": ["x"], "max_tokens": 5}),
    )
    .expect("test setup failed");
    assert_eq!(r.prompt_text(), "ab");
}

fn completion_config(local: &str) -> String {
    format!(
        r#"
[router]
log_decisions = ""

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["{local}"]
models = ["{}"]

[completion]
tier = "local"
model = "mellum"
{}"#,
        support::QWEN,
        support::DISABLED_LEVEL_PROFILES
    )
}

#[tokio::test]
async fn a_stop_list_is_sent_and_a_stop_of_another_shape_is_ignored() {
    let local = support::spawn_ollama(&["mellum:latest"], &[]).await;
    let h = support::start(&completion_config(&local.url)).await;
    let listed: CompletionRequest = serde_json::from_value(
        json!({"prompt": "<fim_prefix>a<fim_suffix>b<fim_middle>", "stop": ["x", 1, "y"]}),
    )
    .expect("a stop list should deserialize");
    complete(&h.app, &listed)
        .await
        .expect("the local host has the model and should answer");
    let odd: CompletionRequest = serde_json::from_value(json!({"prompt": "c", "stop": 7}))
        .expect("a numeric stop should deserialize");
    complete(&h.app, &odd)
        .await
        .expect("the local host has the model and should answer");
    let sent = local.seen("/api/generate");
    assert_eq!(
        sent[0]["options"]["stop"],
        json!(["x", "y"]),
        "only the string entries of a stop list should be sent"
    );
    assert!(
        sent[1]["options"].get("stop").is_none(),
        "a stop that is neither text nor a list should be dropped: {}",
        sent[1]
    );
}

#[tokio::test]
async fn a_completion_tier_missing_from_the_config_is_a_503()
-> Result<(), Box<dyn std::error::Error>> {
    let toml = r#"
[router]
log_decisions = ""

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["http://127.0.0.1:1"]
models = ["qwen3.6:35b-a3b"]

[completion]
tier = "local"
model = "autocomplete"
"#;
    let mut cfg = ai_router::config::Config::from_toml_str(&format!(
        "{toml}{}",
        support::DISABLED_LEVEL_PROFILES
    ))?;
    cfg.tiers.clear();
    cfg.router.ollama_catalog_path = std::env::temp_dir()
        .join(format!(
            "ai-router-completion-{}.json",
            uuid::Uuid::new_v4()
        ))
        .display()
        .to_string();
    let app = App::new(cfg)?;
    let req: CompletionRequest = serde_json::from_value(json!({"prompt": "fn a() {"}))?;
    match complete(&app, &req).await {
        Ok(_) => Err("a completion without its tier must not succeed".into()),
        Err(error) => {
            assert_eq!(error.status(), 503, "a missing tier should be a 503");
            let message = error.to_string();
            assert!(message.contains("`local` is not configured"), "{message}");
            Ok(())
        }
    }
}

#[test]
fn a_segment_runs_to_the_end_when_no_marker_follows_it() {
    // Codestral has no middle marker, so the trailing prefix segment ends the prompt.
    assert_eq!(parse_fim("[SUFFIX]b[PREFIX]a", None), fim("a", "b"));
    // an empty segment between adjacent markers stays empty
    assert_eq!(
        parse_fim("<fim_prefix><fim_suffix>tail<fim_middle>", None),
        fim("", "tail")
    );
    // Code Llama padding is stripped on both sides, even without a middle marker
    assert_eq!(parse_fim("<PRE> a b <SUF> c ", None), fim("a b", "c"));
}
