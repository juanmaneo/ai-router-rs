//! Error values as callers see them: equality, the cause chain, the I/O kind and OS code,
//! the text shown for each, and what a task does when its output cannot be written.

// Tests are the exception to the no-`expect` rule: `expect("...")` is the assertion.
#![allow(clippy::expect_used)]

use std::io::{self, ErrorKind};
use std::path::Path;

use serde_json::Value;
use xtask::runner::{Cmd, step};
use xtask::{Error, execute};

#[path = "unit_support.rs"]
mod support;
use support::{FailAfter, Fake};

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(ToString::to_string).collect()
}

fn json_error(text: &str) -> serde_json::Error {
    serde_json::from_str::<Value>(text).expect_err("test setup failed")
}

fn io_error(context: &str, kind: ErrorKind, message: &str) -> Error {
    Error::Io {
        context: context.into(),
        source: io::Error::new(kind, message),
    }
}

fn parse_failure(context: &str, text: &str) -> Error {
    Error::Parse {
        context: context.into(),
        source: json_error(text),
    }
}

fn output_failure(kind: ErrorKind, message: &str) -> Error {
    Error::Output(io::Error::new(kind, message))
}

// ---- equality --------------------------------------------------------------------------

#[test]
fn io_errors_with_the_same_context_kind_and_message_are_equal() {
    assert_eq!(
        io_error("reading", ErrorKind::NotFound, "missing"),
        io_error("reading", ErrorKind::NotFound, "missing"),
        "io errors with the same context, kind and message should be equal"
    );
}

#[test]
fn io_errors_with_a_different_context_are_not_equal() {
    assert_ne!(
        io_error("reading", ErrorKind::NotFound, "missing"),
        io_error("writing", ErrorKind::NotFound, "missing"),
        "io errors with different contexts should not be equal"
    );
}

#[test]
fn io_errors_with_a_different_kind_are_not_equal() {
    assert_ne!(
        io_error("reading", ErrorKind::NotFound, "missing"),
        io_error("reading", ErrorKind::PermissionDenied, "missing"),
        "io errors with different kinds should not be equal"
    );
}

#[test]
fn io_errors_with_a_different_message_are_not_equal() {
    assert_ne!(
        io_error("reading", ErrorKind::NotFound, "missing"),
        io_error("reading", ErrorKind::NotFound, "gone"),
        "io errors with different messages should not be equal"
    );
}

#[test]
fn parse_errors_with_the_same_context_and_message_are_equal() {
    assert_eq!(
        parse_failure("reading", "{"),
        parse_failure("reading", "{"),
        "parse errors with the same context and message should be equal"
    );
}

#[test]
fn parse_errors_with_a_different_context_are_not_equal() {
    assert_ne!(
        parse_failure("reading", "{"),
        parse_failure("writing", "{"),
        "parse errors with different contexts should not be equal"
    );
}

#[test]
fn parse_errors_with_a_different_message_are_not_equal() {
    assert_ne!(
        parse_failure("reading", "{"),
        parse_failure("reading", "x"),
        "parse errors with different messages should not be equal"
    );
}

#[test]
fn output_errors_with_the_same_kind_and_message_are_equal() {
    assert_eq!(
        output_failure(ErrorKind::BrokenPipe, "stdout closed"),
        output_failure(ErrorKind::BrokenPipe, "stdout closed"),
        "output errors with the same kind and message should be equal"
    );
}

#[test]
fn output_errors_with_a_different_kind_are_not_equal() {
    assert_ne!(
        output_failure(ErrorKind::BrokenPipe, "closed"),
        output_failure(ErrorKind::NotFound, "closed"),
        "output errors with different kinds should not be equal"
    );
}

#[test]
fn output_errors_with_a_different_message_are_not_equal() {
    assert_ne!(
        output_failure(ErrorKind::BrokenPipe, "stdout closed"),
        output_failure(ErrorKind::BrokenPipe, "stderr closed"),
        "output errors with different messages should not be equal"
    );
}

#[test]
fn errors_of_different_variants_are_never_equal() {
    let pairs = [
        (
            Error::Usage("stop".into()),
            Error::CommandFailed {
                command: "stop".into(),
            },
        ),
        (
            Error::CommandFailed {
                command: "stop".into(),
            },
            io_error("stop", ErrorKind::NotFound, "stop"),
        ),
        (
            Error::MissingSecurityTool {
                subcommand: "audit".into(),
                package: "cargo-audit".into(),
            },
            Error::CoverageIncomplete {
                below_files: 1,
                missing_sources: 0,
            },
        ),
        (Error::MissingCoverageTool, Error::MissingLlvmTools),
        (Error::EmptyCoverageExport, Error::Usage("stop".into())),
        (
            io_error("stop", ErrorKind::NotFound, "stop"),
            parse_failure("stop", "{"),
        ),
        (
            parse_failure("stop", "{"),
            output_failure(ErrorKind::NotFound, "stop"),
        ),
        (
            output_failure(ErrorKind::NotFound, "stop"),
            Error::Usage("stop".into()),
        ),
    ];
    for (left, right) in pairs {
        assert_ne!(
            left, right,
            "errors of different variants should never be equal"
        );
    }
}

#[test]
fn missing_security_tool_errors_compare_subcommand_and_package() {
    let expected = Error::MissingSecurityTool {
        subcommand: "audit".into(),
        package: "cargo-audit".into(),
    };
    assert_eq!(
        expected,
        Error::MissingSecurityTool {
            subcommand: "audit".into(),
            package: "cargo-audit".into(),
        },
        "missing-tool errors with matching values should be equal"
    );
    assert_ne!(
        expected,
        Error::MissingSecurityTool {
            subcommand: "deny".into(),
            package: "cargo-audit".into(),
        },
        "missing-tool errors with different subcommands should not be equal"
    );
    assert_ne!(
        expected,
        Error::MissingSecurityTool {
            subcommand: "audit".into(),
            package: "another-package".into(),
        },
        "missing-tool errors with different packages should not be equal"
    );
}

#[test]
fn coverage_incomplete_errors_compare_both_counts() {
    let expected = Error::CoverageIncomplete {
        below_files: 1,
        missing_sources: 2,
    };
    assert_eq!(
        expected,
        Error::CoverageIncomplete {
            below_files: 1,
            missing_sources: 2,
        },
        "coverage errors with matching counts should be equal"
    );
    assert_ne!(
        expected,
        Error::CoverageIncomplete {
            below_files: 2,
            missing_sources: 2,
        },
        "coverage errors with different below-file counts should not be equal"
    );
    assert_ne!(
        expected,
        Error::CoverageIncomplete {
            below_files: 1,
            missing_sources: 3,
        },
        "coverage errors with different missing-source counts should not be equal"
    );
}

// ---- cause chain -----------------------------------------------------------------------

#[test]
fn io_errors_expose_their_io_error_as_the_source() {
    let error = io_error("reading", ErrorKind::NotFound, "missing config");
    assert_eq!(
        std::error::Error::source(&error).map(ToString::to_string),
        Some("missing config".to_string()),
        "an io error should expose its io::Error as the source"
    );
}

#[test]
fn parse_errors_expose_their_json_error_as_the_source() {
    let error = parse_failure("reading", "x");
    assert_eq!(
        std::error::Error::source(&error).map(ToString::to_string),
        Some(json_error("x").to_string()),
        "a parse error should expose its serde_json::Error as the source"
    );
}

#[test]
fn output_errors_expose_their_io_error_as_the_source() {
    let error = output_failure(ErrorKind::BrokenPipe, "stdout closed");
    assert_eq!(
        std::error::Error::source(&error).map(ToString::to_string),
        Some("stdout closed".to_string()),
        "an output error should expose its io::Error as the source"
    );
}

#[test]
fn messages_without_a_cause_have_no_source() {
    for error in [
        Error::Usage("bad".into()),
        Error::CommandFailed {
            command: "broke".into(),
        },
    ] {
        assert!(
            std::error::Error::source(&error).is_none(),
            "{error} has no underlying cause, so it should have no source"
        );
    }
}

// ---- conversion and os codes -----------------------------------------------------------

#[test]
fn an_io_error_converts_into_an_output_error() {
    let error = Error::from(io::Error::new(ErrorKind::BrokenPipe, "stdout closed"));
    assert_eq!(
        error,
        output_failure(ErrorKind::BrokenPipe, "stdout closed"),
        "an io::Error should convert into an output error"
    );
}

#[test]
fn output_errors_report_the_os_error_behind_them() {
    let error = Error::Output(io::Error::from_raw_os_error(2));
    assert_eq!(
        error.kind(),
        Some(ErrorKind::NotFound),
        "an output error should report the kind of its io::Error"
    );
    assert_eq!(
        error.raw_os_error(),
        Some(2),
        "an output error should report the OS error code behind it"
    );
}

#[test]
fn output_errors_without_an_os_code_have_no_raw_os_error() {
    let error = output_failure(ErrorKind::BrokenPipe, "stdout closed");
    assert_eq!(error.kind(), Some(ErrorKind::BrokenPipe));
    assert_eq!(
        error.raw_os_error(),
        None,
        "an output error made from a kind alone should have no OS code"
    );
}

#[test]
fn io_errors_report_the_kind_and_os_error_of_their_source() {
    let error = Error::Io {
        context: "reading".into(),
        source: io::Error::from_raw_os_error(2),
    };
    assert_eq!(
        error.kind(),
        Some(ErrorKind::NotFound),
        "an io error should report the kind of its source"
    );
    assert_eq!(
        error.raw_os_error(),
        Some(2),
        "an io error should report the OS error code of its source"
    );
}

#[test]
fn io_errors_without_an_os_code_have_no_raw_os_error() {
    let error = io_error("reading", ErrorKind::PermissionDenied, "denied");
    assert_eq!(error.kind(), Some(ErrorKind::PermissionDenied));
    assert_eq!(
        error.raw_os_error(),
        None,
        "an io error made from a kind alone should have no OS code"
    );
}

#[test]
fn errors_other_than_io_and_output_have_no_io_kind_or_os_code() {
    for error in [
        Error::Usage("bad".into()),
        Error::CommandFailed {
            command: "broke".into(),
        },
        Error::MissingSecurityTool {
            subcommand: "audit".into(),
            package: "cargo-audit".into(),
        },
        Error::CoverageIncomplete {
            below_files: 1,
            missing_sources: 0,
        },
        Error::MissingCoverageTool,
        Error::MissingLlvmTools,
        Error::EmptyCoverageExport,
        parse_failure("reading", "{"),
    ] {
        assert_eq!(error.kind(), None, "{error} should have no io kind");
        assert_eq!(
            error.raw_os_error(),
            None,
            "{error} should have no OS error code"
        );
    }
}

#[test]
fn output_errors_say_the_task_output_could_not_be_written() {
    assert_eq!(
        output_failure(ErrorKind::BrokenPipe, "stdout closed").to_string(),
        "cannot write task output: stdout closed",
        "an output error should name the failed task output"
    );
}

// ---- writing output fails --------------------------------------------------------------

#[test]
fn a_usage_error_that_cannot_be_written_exits_1() {
    let code = execute(
        &args(&["nope"]),
        Path::new("."),
        &mut Fake::default(),
        &mut Vec::new(),
        &mut FailAfter::new(0),
    );
    assert_eq!(
        code, 1,
        "when stderr is closed the task should exit 1, not the usage status 2"
    );
}

#[test]
fn a_usage_hint_that_cannot_be_written_exits_1() {
    const ERROR_LINE: &str = "error: unknown task `nope`\n";
    let code = execute(
        &args(&["nope"]),
        Path::new("."),
        &mut Fake::default(),
        &mut Vec::new(),
        &mut FailAfter::new(ERROR_LINE.len()),
    );
    assert_eq!(
        code, 1,
        "when the usage hint cannot be written the task should exit 1, not the usage status 2"
    );
}

#[test]
fn help_that_cannot_be_written_exits_1_and_says_why() {
    let mut stderr_bytes = Vec::new();
    let code = execute(
        &args(&["help"]),
        Path::new("."),
        &mut Fake::default(),
        &mut FailAfter::new(0),
        &mut stderr_bytes,
    );
    let stderr = String::from_utf8(stderr_bytes).expect("test setup failed");
    assert_eq!(code, 1, "help that cannot be printed should exit 1");
    assert!(
        stderr.contains("error: cannot write task output: "),
        "the failed write should be reported on stderr: {stderr}"
    );
}

/// The complete output of a task that passes with a fake runner.
fn passing_output(task: &str) -> String {
    let mut out = Vec::new();
    let code = execute(
        &args(&[task]),
        Path::new("."),
        &mut Fake::default(),
        &mut out,
        &mut Vec::new(),
    );
    assert_eq!(code, 0, "`{task}` should pass with a fake runner");
    String::from_utf8(out).expect("test setup failed")
}

/// Runs `task` with output that closes just before its final line, `verdict`. Returns the
/// exit status and the output written before the failure, with the output it should match.
fn close_before_verdict(task: &str, verdict: &str) -> (u8, String, String) {
    let full = passing_output(task);
    let before = full
        .strip_suffix(verdict)
        .expect("the task should end with its verdict line");
    let mut out = FailAfter::new(before.len());
    let code = execute(
        &args(&[task]),
        Path::new("."),
        &mut Fake::default(),
        &mut out,
        &mut Vec::new(),
    );
    let written = String::from_utf8(out.written).expect("test setup failed");
    (code, written, before.to_string())
}

#[test]
fn ci_that_cannot_print_its_verdict_exits_1() {
    let (code, written, expected) = close_before_verdict("ci", "ci: all checks passed\n");
    assert_eq!(
        code, 1,
        "a verdict line that cannot be written should fail the task"
    );
    assert_eq!(
        written, expected,
        "every line before the verdict should still be written"
    );
}

#[test]
fn security_that_cannot_print_its_verdict_exits_1() {
    let (code, written, expected) =
        close_before_verdict("security", "security: all checks passed\n");
    assert_eq!(
        code, 1,
        "a verdict line that cannot be written should fail the task"
    );
    assert_eq!(
        written, expected,
        "every line before the verdict should still be written"
    );
}

#[test]
fn a_command_is_not_run_when_its_announcement_cannot_be_written() {
    let mut fake = Fake::default();
    let result = step(&mut fake, &mut FailAfter::new(0), &Cmd::cargo(&["test"]));
    assert_eq!(
        result
            .expect_err("step should fail when its announcement cannot be written")
            .kind(),
        Some(ErrorKind::BrokenPipe),
        "the failure should be the output error from the announcement"
    );
    assert!(
        fake.ran.is_empty(),
        "the command should not run when its announcement cannot be written: {:?}",
        fake.ran
    );
}
