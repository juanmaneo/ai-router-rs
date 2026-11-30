//! Runs the real `xtask` binary. Only tasks that spawn nothing are exercised here: the
//! ones that would start `cargo llvm-cov` or `cargo test` recursively are covered by the
//! unit tests through a fake runner.

// Tests are the exception to the no-`expect` rule: `expect("...")` is the assertion.
#![allow(clippy::expect_used)]

use std::process::{Command, Output};

fn xtask(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(args)
        .output()
        .expect("xtask binary runs")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn no_arguments_print_the_help() {
    let output = xtask(&[]);
    assert!(output.status.success());
    let stdout = text(&output.stdout);
    assert!(stdout.contains("Usage: cargo xtask <task>"), "{stdout}");
    assert!(stdout.contains("coverage"), "{stdout}");
}

#[test]
fn help_lists_the_tasks() {
    let output = xtask(&["help"]);
    assert!(output.status.success());
    let stdout = text(&output.stdout);
    assert!(
        stdout.contains("coverage") && stdout.contains("ci"),
        "{stdout}"
    );
}

#[test]
fn an_unknown_task_exits_2_and_says_so_on_stderr() {
    let output = xtask(&["frobnicate"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(text(&output.stderr).contains("unknown task `frobnicate`"));
}

#[test]
fn an_unknown_coverage_option_exits_2() {
    let output = xtask(&["coverage", "--nope"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(text(&output.stderr).contains("unknown `coverage` option `--nope`"));
}
