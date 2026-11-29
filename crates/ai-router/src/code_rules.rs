#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Coding rules injected as system messages for codegen requests. The rule files
//! are embedded at compile time, so the binary carries them and has no runtime
//! file dependency. The generic rules always come first; the language rules follow.

use crate::lang;

const GENERIC: &str = include_str!("../rules/generic_rules.md");
const C: &str = include_str!("../rules/c_rules.md");
const CPP: &str = include_str!("../rules/cpp_rules.md");
const RUST: &str = include_str!("../rules/rust_rules.md");
const PYTHON: &str = include_str!("../rules/python_rules.md");
const JS: &str = include_str!("../rules/js_rules.md");
const SHELL: &str = include_str!("../rules/shell_rules.md");
const SQL: &str = include_str!("../rules/sql_rules.md");

/// Rule texts for the detected language, in injection order. The generic rules
/// are always first. C and C++ both inject their file so the model picks the
/// one that fits the request.
pub fn for_language(language: Option<&str>) -> Vec<&'static str> {
    let mut rules = vec![GENERIC];
    match language {
        Some("c") => rules.extend([C, CPP]),
        Some("cpp") => rules.extend([CPP, C]),
        Some("rust") => rules.push(RUST),
        Some("python") => rules.push(PYTHON),
        Some("javascript" | "typescript") => rules.push(JS),
        Some("shell") => rules.push(SHELL),
        Some("sql") => rules.push(SQL),
        _ => {}
    }
    rules
}

/// Detects the language of `text` and returns its rule texts.
pub fn for_text(text: &str) -> Vec<&'static str> {
    for_language(lang::detect(text))
}

/// Whether `text` is one of the embedded rule files.
pub fn is_code_rule(text: &str) -> bool {
    [GENERIC, C, CPP, RUST, PYTHON, JS, SHELL, SQL].contains(&text)
}
