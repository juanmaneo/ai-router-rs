//! Unit tests for `ai_router::prompts`, exercising the public API.

use super::*;

#[test]
fn renders_placeholders() {
    let out = render("{language}: {request} / {previous}", "r", "p", "rust");
    assert_eq!(out, "rust: r / p");
}

#[test]
fn plan_prompt_forbids_implementation_and_execution() {
    let plan = default_template("plan").unwrap();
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
fn citation_rotates_by_day_and_stays_in_bounds() {
    assert!(citations().len() > 1);
    for c in citations() {
        assert!(!c.text.is_empty() && !c.source.is_empty());
    }
    for day in [0u64, 1, 7, 8, 365, 20_000] {
        let c = citation_at(day * 86_400);
        assert!(citations().iter().any(|q| std::ptr::eq(q, c)));
    }
    assert!(std::ptr::eq(citation_at(0), citation_at(86_399)));
    assert!(!std::ptr::eq(citation_at(0), citation_at(86_400)));
    assert!(
        citations()
            .iter()
            .any(|c| { citation_of_the_day() == format!("{} ({})", c.text, c.source) })
    );
}

#[test]
fn haiku_models_get_haiku_citations() {
    assert!(haiku().len() > 1);
    for h in haiku() {
        assert!(!h.text.is_empty() && !h.source.contains("Anthropic"));
    }
    assert!(is_haiku_model("claude-haiku-5-5"));
    assert!(is_haiku_model("anthropic/claude-haiku-5.5"));
    assert!(!is_haiku_model("openai/gpt-6-luna"));
    let shown = citation_of_the_day_for("claude-haiku-5-5");
    assert!(
        haiku()
            .iter()
            .any(|h| shown == format!("{} ({})", h.text, h.source))
    );
    let general = citation_of_the_day_for("openai/gpt-6-luna");
    assert!(
        citations()
            .iter()
            .any(|c| general == format!("{} ({})", c.text, c.source))
    );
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
