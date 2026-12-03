#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Coding rules injected as system messages for requests that produce code. The
//! rule files are embedded at compile time, so the binary carries them and has no
//! runtime file dependency. The generic rules always come first; the language
//! rules follow.

use crate::config::Task;
use crate::ir::{Conversation, Role, ToolCall};
use crate::{classify, lang};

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
#[must_use]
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

/// A request that produces code, with the language it is written in when known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodeRequest {
    /// Canonical language name (see [`lang::KNOWN`]), `None` when undetected.
    pub language: Option<&'static str>,
}

impl CodeRequest {
    /// Rule texts to inject for this request, generic rules first.
    #[must_use]
    pub fn rules(self) -> Vec<&'static str> {
        for_language(self.language)
    }
}

/// Detects whether `conv` produces code, in any routing mode. It does when the
/// last user message asks for code or tests (codegen or coverage task), or when
/// the current user turn already called a file-writing tool. The language comes
/// from the user's message first, then from the paths the write calls touched.
#[must_use]
pub fn detect(conv: &Conversation) -> Option<CodeRequest> {
    detect_with_intent(conv, None)
}

/// Detects a code request using the supplied model decision instead of task keywords.
#[must_use]
pub fn detect_with_intent(conv: &Conversation, is_coding: Option<bool>) -> Option<CodeRequest> {
    let writes: Vec<&ToolCall> = current_turn_write_calls(conv).collect();
    let asks_code =
        is_coding.unwrap_or_else(|| matches!(classify::task(conv), Task::Codegen | Task::Coverage));
    if !asks_code && writes.is_empty() {
        return None;
    }
    let language = lang::detect(conv.last_user_text()).or_else(|| {
        let touched: Vec<&str> = writes.iter().map(|call| call.arguments.as_str()).collect();
        lang::detect(&touched.join("\n"))
    });
    Some(CodeRequest { language })
}

/// Assistant tool calls after the last user message whose tool writes files.
fn current_turn_write_calls(conv: &Conversation) -> impl Iterator<Item = &ToolCall> {
    let turn_start = conv
        .messages
        .iter()
        .rposition(|message| message.role == Role::User)
        .map_or(0, |index| index + 1);
    conv.messages
        .iter()
        .skip(turn_start)
        .filter(|message| message.role == Role::Assistant)
        .flat_map(|message| &message.tool_calls)
        .filter(|call| is_write_tool(&call.name))
}

/// Client tools differ in naming (`edit_file`, `Write`, `apply_patch`,
/// `str_replace`, `MultiEdit`), so match on the verbs they share.
fn is_write_tool(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    ["edit", "write", "patch", "replace", "insert", "create_file"]
        .iter()
        .any(|verb| lower.contains(verb))
}

/// Whether `text` is one of the embedded rule files.
#[must_use]
pub fn is_code_rule(text: &str) -> bool {
    [GENERIC, C, CPP, RUST, PYTHON, JS, SHELL, SQL].contains(&text)
}
