#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::prompts`, exercising the public API.

use super::*;

#[test]
fn renders_placeholders() {
    let out = render("{language}: {request} / {previous}", "r", "p", "rust");
    assert_eq!(out, "rust: r / p");
}

#[test]
fn plan_prompt_forbids_implementation_and_execution() {
    let plan = default_template("plan").expect("test setup failed");
    assert!(plan.contains("implementation plan only"));
    assert!(plan.contains("Do not implement the plan, edit files, or run commands"));
}

#[test]
fn all_default_keys_exist() {
    for k in ["draft", "refine", "cleanup", "optimize", "plan", "docs"] {
        assert!(default_template(k).is_some(), "{k}");
    }
    assert!(default_template("nope").is_none());
    assert!(default_template(PASSTHROUGH).is_none());
    assert!(default_template(CITATION).is_none());
}

#[test]
fn citations_are_randomly_selected_from_the_correct_pool() {
    assert!(citations().len() > 1);
    for citation in citations() {
        assert!(!citation.text.is_empty() && !citation.source.is_empty());
    }
    let belongs_to = |shown: &str, pool: &[Citation]| {
        pool.iter()
            .any(|citation| shown == format!("{} ({})", citation.text, citation.source))
    };
    for _ in 0..100 {
        assert!(belongs_to(&random_citation(), citations()));
        assert!(belongs_to(
            &random_citation_for("claude-haiku-5-5"),
            haiku()
        ));
    }
}

#[test]
fn haiku_models_get_their_dedicated_citation_pool() {
    assert!(haiku().len() > 1);
    for h in haiku() {
        assert!(!h.text.is_empty() && !h.source.contains("Anthropic"));
    }
    assert!(is_haiku_model("claude-haiku-5-5"));
    assert!(is_haiku_model("anthropic/claude-haiku-5.5"));
    assert!(!is_haiku_model("openai/gpt-6-luna"));
    let shown = random_citation_for("claude-haiku-5-5");
    assert!(
        haiku()
            .iter()
            .any(|h| shown == format!("{} ({})", h.text, h.source))
    );
    let general = random_citation_for("openai/gpt-6-luna");
    assert!(
        citations()
            .iter()
            .any(|c| general == format!("{} ({})", c.text, c.source))
    );
}

#[test]
fn zen_proverb_is_only_in_the_haiku_model_pool() {
    let proverb = "To follow the path:";
    assert!(haiku().iter().any(|entry| entry.text.starts_with(proverb)));
    assert!(
        !citations()
            .iter()
            .any(|entry| entry.text.starts_with(proverb))
    );
}

#[test]
fn spanish_proverbs_are_kept_in_spanish() {
    for proverb in [
        "Ojos que no ven, corazón que no siente.",
        "Más vale malo conocido que bueno por conocer.",
        "Cuando una puerta se cierra, ciento se abren.",
        "Dios tarda, pero no olvida.",
    ] {
        assert!(
            citations().iter().any(|entry| entry.text == proverb),
            "{proverb}"
        );
    }
}

#[test]
fn french_proverbs_are_kept_in_french() {
    for proverb in [
        "On ne peut pas être au four et au moulin.",
        "Petit à petit, l'oiseau fait son nid.",
        "Qui vivra verra.",
        "Les jours se suivent et ne se ressemblent pas.",
        "Qui trop embrasse mal étreint.",
    ] {
        assert!(
            citations().iter().any(|entry| entry.text == proverb),
            "{proverb}"
        );
    }
}

#[test]
fn buddhist_and_taoist_passages_are_in_the_general_citation_pool() {
    let cited_passages = [
        (
            "follow that wise man; it will be better, not worse, for those who follow him.",
            "Dhammapada 76, translated by F. Max Müller (1881)",
        ),
        (
            "he is the greatest of conquerors.",
            "Dhammapada 103, translated by F. Max Müller (1881)",
        ),
        (
            "as the tongue perceives the taste of soup.",
            "Dhammapada 65, translated by F. Max Müller (1881)",
        ),
        (
            "He who overcomes others is strong; he who overcomes himself is mighty.",
            "Tâo Teh King 33, traditionally attributed to Laozi; translated by James Legge (1891)",
        ),
        (
            "The man of skill is a master (to be looked up to)",
            "Tâo Teh King 27, traditionally attributed to Laozi; translated by James Legge (1891)",
        ),
    ];

    for (text_fragment, source_fragment) in cited_passages {
        assert!(
            citations().iter().any(|entry| {
                entry.text.contains(text_fragment) && entry.source.contains(source_fragment)
            }),
            "missing sourced passage: {text_fragment}"
        );
        assert!(
            !haiku()
                .iter()
                .any(|entry| entry.text.contains(text_fragment)),
            "non-haiku passage incorrectly placed in haiku pool: {text_fragment}"
        );
    }
}

#[test]
fn substituted_text_is_not_reinterpreted() {
    // user code containing a placeholder-looking token must survive as-is
    let out = render("{request}\n{previous}", "use {previous} here", "x", "rust");
    assert_eq!(out, "use {previous} here\nx");
}

#[test]
fn unknown_braces_survive() {
    let out = render("fn f() { {nope} } {language}", "", "", "rust");
    assert_eq!(out, "fn f() { {nope} } rust");
}

#[test]
fn bundled_pool_parser_and_fallback_paths_are_safe() {
    let parsed =
        parse_pool::<CitationFile>(r#"quote = [{ text = "hello", source = "test" }]"#, |file| {
            file.quote
        })
        .expect("valid test pool should parse");
    assert_eq!(parsed[0].text, "hello");
    let broken = parse_pool::<CitationFile>("not = [valid", |file| file.quote)
        .expect_err("malformed TOML should be rejected");
    assert!(
        matches!(broken, PoolError::Parse(_)) && !broken.to_string().is_empty(),
        "malformed TOML should be a parse error with the TOML message, got {broken:?}"
    );
    let empty = parse_pool::<CitationFile>("quote = []", |file| file.quote)
        .expect_err("an empty pool should be rejected");
    assert_eq!(
        empty.to_string(),
        "the bundled pool is empty",
        "an empty pool should be reported as empty"
    );

    let fallback = fallback_citation();
    assert!(fallback.text.is_empty());
    assert!(fallback.source.is_empty());
    assert_eq!(fallback_pool().len(), 1);
    assert_eq!(random_citation_from(&[]), " ()");

    static BROKEN_CACHE: std::sync::OnceLock<PoolResult> = std::sync::OnceLock::new();
    let pool = cached_pool::<CitationFile>(&BROKEN_CACHE, "quote = []", "test", |file| file.quote);
    assert_eq!(pool.len(), 1);
    assert_eq!(pool[0].text, "");
}
