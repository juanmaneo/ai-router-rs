#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Task kind of a request, used to select profiles. The
//! minimum tier is decided by `router_shared::scorer`, not here.

use crate::config::Task;
use crate::ir::{Conversation, Role};
use regex::Regex;
use std::sync::OnceLock;

/// Phrase `xtask coverage` prints when its gate fails; `percent_re` alone reads it as 100%.
const GATE_FAILURE: &str = "coverage is not 100%";

fn coverage_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(
        r"(?i)(100\s*%|\bfull(y)?\b|\bcomplete(ly)?\b).{0,40}\b(coverage|covered)\b|\b(coverage|covered)\b.{0,40}(100\s*%|\bfull(y)?\b|\bcomplete(ly)?\b)",
    ).ok()).as_ref()
}

fn percent_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
        r"(?i)\b(lines?|regions?|branch(?:es)?|functions?|coverage)\b[^\n%]{0,40}?(\d+(?:\.\d+)?)%",
    ).ok()
    })
    .as_ref()
}

fn docs_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\b(documentation|readme|write (the )?docs)\b").ok())
        .as_ref()
}

fn codegen_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(
        r"(?i)\b(write|implement|create|generate|add|build|code|refactor|fix|rewrite|port|convert)\b.{0,60}\b(function|fn|method|struct|enum|trait|class|module|crate|component|endpoint|test|tests|program|script|cli|parser|impl|code|bug|it|this)\b",
    ).ok()).as_ref()
}

/// Task kind of the latest request; `Chat` when unsure.
#[must_use]
pub fn task(conv: &Conversation) -> Task {
    let text = conv.last_user_text();
    // judge the instruction, not pasted code/file contents
    let mut in_fence = false;
    let instruction: String = text
        .lines()
        .filter(|l| {
            if l.trim_start().starts_with("```") {
                in_fence = !in_fence;
                return false;
            }
            !in_fence
        })
        .take(12)
        .collect::<Vec<_>>()
        .join("\n");
    let head = if instruction.len() > 800 {
        &instruction[..floor_boundary(&instruction, 800)]
    } else {
        instruction.as_str()
    };
    if coverage_re().is_some_and(|re| re.is_match(head)) {
        Task::Coverage
    } else if docs_re().is_some_and(|re| re.is_match(head)) {
        Task::Docs
    } else if codegen_re().is_some_and(|re| re.is_match(head)) {
        Task::Codegen
    } else {
        Task::Chat
    }
}

/// `auto` asked to reach 100% coverage: answered by the coverage ladder, not the scorer.
#[must_use]
pub fn coverage_goal(model: &str, conv: &Conversation) -> bool {
    model == "auto" && task(conv) == Task::Coverage
}

/// `Some(true)` when a coverage report in `text` is below 100%, `Some(false)` when every
/// reported figure is 100%, `None` when `text` reports no coverage figure.
#[must_use]
pub fn coverage_report_is_short(text: &str) -> Option<bool> {
    if text.contains(GATE_FAILURE) {
        return Some(true);
    }
    coverage_report_is_short_with_regex(text, percent_re())
}

fn coverage_report_is_short_with_regex(text: &str, regex: Option<&Regex>) -> Option<bool> {
    let percent_re = regex?;
    let values: Vec<f64> = percent_re
        .captures_iter(text)
        .filter_map(|c| c.get(2))
        .filter_map(|m| m.as_str().parse().ok())
        .collect();
    if values.is_empty() {
        return None;
    }
    Some(values.iter().any(|v| *v < 100.0))
}

/// Escalation rung for a coverage goal: one rung up for every `attempts_per_rung`
/// coverage reports below 100% since the latest user message, capped at the last rung.
#[must_use]
pub fn coverage_rung(conv: &Conversation, attempts_per_rung: usize, rungs: usize) -> usize {
    let start = conv
        .messages
        .iter()
        .rposition(|m| m.role == Role::User)
        .unwrap_or(0);
    let short = conv.messages[start..]
        .iter()
        .filter(|m| m.role == Role::Tool && coverage_report_is_short(&m.text) == Some(true))
        .count();
    (short / attempts_per_rung.max(1)).min(rungs.saturating_sub(1))
}

fn floor_boundary(s: &str, mut i: usize) -> usize {
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

#[cfg(test)]
#[path = "../tests/unit_classify.rs"]
mod tests;
