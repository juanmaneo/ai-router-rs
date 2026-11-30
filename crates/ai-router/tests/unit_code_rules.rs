#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::code_rules`, exercising the public API.

use ai_router::code_rules::{CodeRequest, detect, for_language, is_code_rule};
use ai_router::ir::{Conversation, Message, Role, ToolCall};

fn user(text: &str) -> Conversation {
    Conversation {
        messages: vec![Message::text(Role::User, text)],
        tools: vec![],
    }
}

fn with_call(mut conv: Conversation, name: &str, arguments: &str) -> Conversation {
    let mut assistant = Message::text(Role::Assistant, "");
    assistant.tool_calls.push(ToolCall {
        id: "rt_1".into(),
        name: name.into(),
        arguments: arguments.into(),
    });
    conv.messages.push(assistant);
    let mut result = Message::text(Role::Tool, "ok");
    result.tool_call_id = Some("rt_1".into());
    conv.messages.push(result);
    conv
}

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
fn codegen_request_produces_code_in_the_language_of_the_message() {
    let request = detect(&user(
        "Implement a parser in Python\n```python\nprint(1)\n```\n",
    ))
    .expect("a codegen request should be detected as producing code");
    assert_eq!(request.language, Some("python"));
    let rules = request.rules();
    assert_eq!(rules.len(), 2, "generic then python rules");
    assert!(rules[1].starts_with("# Python rules"));
}

#[test]
fn coverage_request_produces_code() {
    let request = detect(&user("Raise coverage to 100% for src/lib.rs"))
        .expect("a coverage request should be detected as producing code");
    assert_eq!(request.language, Some("rust"));
}

#[test]
fn codegen_request_without_language_injects_only_generic_rules() {
    let request = detect(&user("Implement a parser"))
        .expect("a codegen request should be detected as producing code");
    assert_eq!(request, CodeRequest { language: None });
    assert_eq!(request.rules().len(), 1, "only the generic rules");
}

#[test]
fn chat_without_write_calls_produces_no_code() {
    assert_eq!(detect(&user("What is a monad?")), None);
    assert_eq!(
        detect(&with_call(
            user("What is a monad?"),
            "read_file",
            r#"{"path":"src/lib.rs"}"#
        )),
        None,
        "a read-only tool call does not produce code"
    );
}

#[test]
fn write_tool_call_in_the_current_turn_produces_code_in_the_touched_language() {
    for name in [
        "edit_file",
        "Write",
        "apply_patch",
        "str_replace",
        "insert",
        "create_file",
    ] {
        let conv = with_call(user("Make it so."), name, r#"{"path":"src/main.rs"}"#);
        assert_eq!(
            detect(&conv),
            Some(CodeRequest {
                language: Some("rust")
            }),
            "{name} should count as a write and its path should give the language"
        );
    }
}

#[test]
fn user_message_language_wins_over_touched_paths() {
    let conv = with_call(
        user("Update the python script"),
        "edit_file",
        r#"{"path":"src/main.rs"}"#,
    );
    assert_eq!(
        detect(&conv),
        Some(CodeRequest {
            language: Some("python")
        })
    );
}

#[test]
fn write_calls_from_an_earlier_turn_do_not_count() {
    let mut conv = with_call(
        user("Make it so."),
        "edit_file",
        r#"{"path":"src/main.rs"}"#,
    );
    conv.messages.push(Message::text(Role::Assistant, "Done."));
    conv.messages
        .push(Message::text(Role::User, "Thanks, what is a monad?"));
    assert_eq!(detect(&conv), None);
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
