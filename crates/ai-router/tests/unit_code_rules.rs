#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::code_rules`, exercising the public API.

use ai_router::code_rules::{for_language, for_text, is_code_rule};

#[test]
fn generic_rules_come_first_for_every_language() {
    let generic = for_language(None)[0];
    assert!(generic.starts_with("# Generic rules"));
    for language in ["rust", "python", "javascript", "shell", "sql", "c", "cpp"] {
        assert_eq!(for_language(Some(language))[0], generic, "{language}");
    }
}

#[test]
fn unknown_or_missing_language_injects_only_generic_rules() {
    assert_eq!(for_language(None).len(), 1);
    assert_eq!(for_language(Some("klingon")).len(), 1);
}

#[test]
fn c_and_cpp_inject_both_files_in_either_order() {
    let c = for_language(Some("c"));
    let cpp = for_language(Some("cpp"));
    assert_eq!(c.len(), 3);
    assert_eq!(cpp.len(), 3);
    assert!(c[1].starts_with("# C rules"));
    assert!(c[2].starts_with("# C++ rules"));
    assert!(cpp[1].starts_with("# C++ rules"));
    assert!(cpp[2].starts_with("# C rules"));
}

#[test]
fn each_language_injects_its_own_file() {
    let cases = [
        ("rust", "# Rust rules"),
        ("python", "# Python rules"),
        ("javascript", "# JavaScript / TypeScript rules"),
        ("typescript", "# JavaScript / TypeScript rules"),
        ("shell", "# Shell script rules"),
        ("sql", "# SQL rules"),
    ];
    for (language, heading) in cases {
        let rules = for_language(Some(language));
        assert_eq!(rules.len(), 2, "{language}");
        assert!(rules[1].starts_with(heading), "{language}");
    }
}

#[test]
fn for_text_detects_the_language_of_the_request() {
    let rules = for_text("fix this:\n```python\nprint(1)\n```\n");
    assert_eq!(rules.len(), 2);
    assert!(rules[1].starts_with("# Python rules"));
    assert_eq!(for_text("what is a monad?").len(), 1);
}

#[test]
fn is_code_rule_matches_only_embedded_rule_texts() {
    for rules in [for_language(Some("c")), for_language(Some("sql"))] {
        for rule in rules {
            assert!(is_code_rule(rule));
        }
    }
    assert!(!is_code_rule("hello"));
}
