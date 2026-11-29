#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::classify`, exercising the public API.

use super::*;

use ai_router::ir::{Message, Role};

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

#[test]
fn report_parser_without_a_valid_percent_regex_has_no_result() {
    assert_eq!(coverage_report_is_short_with_regex("lines 99%", None), None);
}
