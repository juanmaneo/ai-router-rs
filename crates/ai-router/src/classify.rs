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
pub fn task(conv: &Conversation) -> Task {
    let text = conv.last_user_text();
    // judge the instruction, not pasted code/file contents
    let mut in_fence = false;
    let head: String = text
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
    let head = if head.len() > 800 {
        &head[..floor_boundary(&head, 800)]
    } else {
        head.as_str()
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
pub fn coverage_goal(model: &str, conv: &Conversation) -> bool {
    model == "auto" && task(conv) == Task::Coverage
}

/// `Some(true)` when a coverage report in `text` is below 100%, `Some(false)` when every
/// reported figure is 100%, `None` when `text` reports no coverage figure.
pub fn coverage_report_is_short(text: &str) -> Option<bool> {
    if text.contains(GATE_FAILURE) {
        return Some(true);
    }
    let percent_re = percent_re()?;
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
mod tests {
    use super::*;
    use crate::ir::{Message, Role};

    fn conv(text: &str) -> Conversation {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, text));
        c
    }

    #[test]
    fn tasks() {
        assert_eq!(task(&conv("write the README for this crate")), Task::Docs);
        assert_eq!(
            task(&conv("Add doc comments to this struct")),
            Task::Codegen
        );
        assert_eq!(
            task(&conv(
                "Write a Rust function that adds two numbers. Add a doc comment."
            )),
            Task::Codegen
        );
        assert_eq!(task(&conv("document this javascript function")), Task::Chat);
        assert_eq!(
            task(&conv("Write a function that parses ISO dates")),
            Task::Codegen
        );
        assert_eq!(task(&conv("fix this bug please")), Task::Codegen);
        assert_eq!(task(&conv("what is a monad?")), Task::Chat);
    }

    #[test]
    fn coverage_goal_precedes_docs_and_codegen() {
        assert_eq!(
            task(&conv("Get this Rust function to 100% test coverage")),
            Task::Coverage
        );
        assert_eq!(
            task(&conv("Reach full coverage for this module")),
            Task::Coverage
        );
        assert_eq!(task(&conv("Make coverage complete")), Task::Coverage);
        assert!(coverage_goal("auto", &conv("Get 100% coverage")));
        assert!(!coverage_goal("auto:local", &conv("Get 100% coverage")));
        assert!(!coverage_goal("auto", &conv("What is coverage?")));
    }

    #[test]
    fn coverage_reports_distinguish_missing_short_and_complete() {
        assert_eq!(coverage_report_is_short("no report yet"), None);
        assert_eq!(
            coverage_report_is_short("Lines 100.00%; regions 100%; branches 100%; functions 100%"),
            Some(false)
        );
        assert_eq!(coverage_report_is_short("lines 99.9%"), Some(true));
        assert_eq!(
            coverage_report_is_short("lines 100%; regions 99%"),
            Some(true)
        );
        assert_eq!(
            coverage_report_is_short("error: coverage is not 100%"),
            Some(true)
        );
    }

    #[test]
    fn coverage_rung_counts_only_short_reports_since_latest_user() {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::Tool, "lines 10%"));
        c.messages
            .push(Message::text(Role::User, "get to 100% coverage"));
        c.messages.push(Message::text(Role::Tool, "no report"));
        c.messages.push(Message::text(Role::Tool, "lines 99%"));
        c.messages.push(Message::text(Role::Tool, "regions 98%"));
        assert_eq!(coverage_rung(&c, 2, 5), 1);
        assert_eq!(coverage_rung(&c, 0, 5), 2);
        assert_eq!(coverage_rung(&c, 1, 2), 1);
        assert_eq!(coverage_rung(&c, 2, 0), 0);
        assert_eq!(coverage_rung(&Conversation::default(), 2, 5), 0);
    }

    #[test]
    fn task_ignores_pasted_code() {
        let t = "what does this do?\n```rust\n/// document this\nfn write_function() {}\n```";
        assert_eq!(task(&conv(t)), Task::Chat);
    }

    #[test]
    fn a_long_request_is_cut_on_a_character_boundary() {
        // 801 bytes: the 800-byte cut falls inside the last two-byte character
        let mut conv = Conversation::default();
        conv.messages
            .push(Message::text(Role::User, format!("a{}", "é".repeat(400))));
        assert_eq!(task(&conv), Task::Chat);
    }
}
