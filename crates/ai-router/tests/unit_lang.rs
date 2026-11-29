#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::lang`, exercising the public API.

use super::*;

#[test]
fn aliases() {
    assert_eq!(canonical("RS"), Some("rust"));
    assert_eq!(canonical(".tsx"), Some("typescript"));
    assert_eq!(canonical("c++"), Some("cpp"));
    assert_eq!(canonical("klingon"), None);
    assert!(KNOWN.iter().all(|k| canonical(k) == Some(*k)));
}

#[test]
fn detects_from_fence() {
    assert_eq!(
        detect("fix this:\n```rust\nfn main() {}\n```\n"),
        Some("rust")
    );
    assert_eq!(detect("```ts\nconst a = 1\n```"), Some("typescript"));
}

#[test]
fn detects_from_path_and_keyword() {
    assert_eq!(detect("look at src/server.rs please"), Some("rust"));
    assert_eq!(detect("how do I use cargo features"), Some("rust"));
}

#[test]
fn unsure_means_none() {
    assert_eq!(detect("what is the capital of France"), None);
    // two languages with similar weight: no profile should fire
    assert_eq!(detect("compare main.py and main.go"), None);
}

#[test]
fn dominant_signal_wins() {
    let t = "```rust\nfn a() {}\n```\nand a mention of python once";
    assert_eq!(detect(t), Some("rust"));
}

#[test]
fn unknown_fences_paths_and_words_name_no_language() {
    assert_eq!(detect("```brainfuck\n+++\n```"), None);
    assert_eq!(detect("look at docs/guide.zzz and frobnicate"), None);
    assert_eq!(detect("```rust\nfn main() {}\n```"), Some("rust"));
}

#[test]
fn a_keyword_names_its_language_and_a_tie_names_none() {
    assert_eq!(detect("cargo build"), Some("rust"));
    assert_eq!(detect("rust and python"), None);
}

#[test]
fn detection_without_compiled_regexes_is_conservative() {
    assert_eq!(
        detect_with_regexes("```rust\\nsrc/main.rs\\ncargo", None, None, None),
        None
    );
}
