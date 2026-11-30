#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::completion`, exercising the public API.

use super::*;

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
    assert_eq!(r.stops(), ["x"]);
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
    let mut cfg = ai_router::config::Config::from_toml_str(toml)?;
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
fn a_segment_start_that_is_not_a_marker_is_empty() {
    // parse_fim only asks for the two marker positions it found, so this
    // branch is defensive; the helper is what makes it reachable.
    assert_eq!(segment("abc", &[], 0, false), "");
    assert_eq!(segment("abc", &[(0, 1, true)], 9, true), "");
    // and the normal path still takes the text up to the next marker
    assert_eq!(
        segment("aXbY", &[(0, 1, true), (2, 1, false)], 0, false),
        "X"
    );
    assert_eq!(
        segment("aXbY", &[(0, 1, true), (2, 1, false)], 2, false),
        "Y"
    );
    assert_eq!(
        segment(" a b ", &[(0, 1, true), (4, 1, false)], 0, true),
        "a b"
    );
}
