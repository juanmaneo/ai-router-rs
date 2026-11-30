//! Task dispatch, argument parsing, commands, the system runner and the step helper, through
//! the library API with a fake runner.

// Tests are the exception to the no-`expect` rule: `expect("...")` is the assertion.
#![allow(clippy::expect_used)]

use std::io::{self, Write};
use std::path::Path;
use xtask::cli::{CoverageOptions, HELP, Task, parse};
use xtask::runner::{say, step};
use xtask::{Cmd, Error, Runner, System, execute, workspace_root};

#[path = "unit_support.rs"]
mod support;
use support::{Fake, captured, error_message};

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(ToString::to_string).collect()
}

/// Runs a task against a fake runner; returns (status, stdout, stderr).
fn exec(list: &[&str], fake: &mut Fake) -> (u8, String, String) {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = execute(&args(list), Path::new("."), fake, &mut out, &mut err);
    (
        code,
        String::from_utf8(out).expect("test setup failed"),
        String::from_utf8(err).expect("test setup failed"),
    )
}

#[test]
fn error_exit_codes_and_messages() {
    assert_eq!(Error::Usage("bad".into()).exit_code(), 2);
    let failed_command = Error::CommandFailed {
        command: "broke".into(),
    };
    assert_eq!(failed_command.exit_code(), 1);
    assert_eq!(Error::Usage("bad".into()).to_string(), "bad");
    assert_eq!(failed_command.to_string(), "`broke` failed");
}

#[test]
fn workspace_root_holds_the_workspace_manifest() {
    let manifest =
        std::fs::read_to_string(workspace_root().join("Cargo.toml")).expect("test setup failed");
    assert!(manifest.contains("[workspace]"));
}

#[test]
fn help_goes_to_stdout_and_runs_nothing() {
    let mut fake = Fake::default();
    let (code, out, err) = exec(&["help"], &mut fake);
    assert_eq!((code, err.as_str()), (0, ""));
    assert!(out.contains("Usage: cargo xtask"));
    assert!(fake.ran.is_empty() && fake.captured.is_empty());
}

#[test]
fn usage_errors_exit_2_with_a_hint() {
    let (code, out, err) = exec(&["nope"], &mut Fake::default());
    assert_eq!((code, out.as_str()), (2, ""));
    assert!(err.contains("error: unknown task `nope`"));
    assert!(err.contains("cargo xtask help"));
}

#[test]
fn coverage_is_dispatched_and_its_failures_exit_1() {
    let mut fake = Fake::default().capture_returns(Ok(captured(false, "")));
    let (code, out, err) = exec(&["coverage"], &mut fake);
    assert_eq!((code, out.as_str()), (1, ""));
    assert!(
        err.contains("error: cargo-llvm-cov is not installed"),
        "{err}"
    );
    assert!(
        !err.contains("cargo xtask help"),
        "only usage errors hint at the help"
    );
}

#[test]
fn security_runs_audit_then_deny_advisories() {
    let mut fake = Fake::default();
    let (code, out, _) = exec(&["security"], &mut fake);
    assert_eq!(code, 0);
    assert_eq!(
        fake.captured,
        ["cargo audit --version", "cargo deny --version"]
    );
    assert_eq!(fake.ran, ["cargo audit", "cargo deny check advisories"]);
    assert!(out.ends_with("security: all checks passed\n"));
}

#[test]
fn security_names_the_missing_tool_and_runs_nothing() {
    let mut fake = Fake::default().capture_returns(Ok(captured(false, "")));
    let (code, _, err) = exec(&["security"], &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("cargo audit is not installed"), "{err}");
    assert!(err.contains("cargo install --locked cargo-audit"), "{err}");
    assert!(fake.ran.is_empty());
}

#[test]
fn security_reports_a_probe_spawn_error() {
    let mut fake = Fake::default().capture_returns(Err(io::ErrorKind::NotFound.into()));
    let (code, _, err) = exec(&["security"], &mut fake);
    assert_eq!(code, 1);
    assert!(
        err.contains("could not check whether cargo audit is installed"),
        "spawn errors should not be reported as a missing tool: {err}"
    );
}

#[test]
fn security_checks_deny_when_audit_is_installed_but_deny_is_not() {
    let mut fake = Fake::default()
        .capture_returns(Ok(captured(true, "")))
        .capture_returns(Ok(captured(false, "")));
    let (code, _, err) = exec(&["security"], &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("cargo deny is not installed"), "{err}");
    assert!(fake.ran.is_empty());
}

#[test]
fn security_stops_when_the_audit_finds_a_vulnerability() {
    let mut fake = Fake::default().run_returns(Ok(false));
    let (code, _, err) = exec(&["security"], &mut fake);
    assert_eq!(code, 1);
    assert_eq!(
        fake.ran,
        ["cargo audit"],
        "deny must not run after audit failed"
    );
    assert!(err.contains("`cargo audit` failed"), "{err}");
}

#[test]
fn ci_runs_fmt_clippy_and_tests_in_order() {
    let mut fake = Fake::default();
    let (code, out, _) = exec(&["ci"], &mut fake);
    assert_eq!(code, 0);
    assert_eq!(
        fake.ran,
        [
            "cargo fmt --all --check",
            "cargo clippy --workspace --all-targets -- -D warnings",
            "cargo test --workspace",
        ]
    );
    assert!(out.ends_with("ci: all checks passed\n"));
}

#[test]
fn ci_stops_at_the_first_failing_check() {
    let mut fake = Fake::default().run_returns(Ok(true)).run_returns(Ok(false));
    let (code, out, err) = exec(&["ci"], &mut fake);
    assert_eq!(code, 1);
    assert_eq!(fake.ran.len(), 2, "tests must not run after clippy failed");
    assert!(err.contains("`cargo clippy"));
    assert!(!out.contains("all checks passed"));
}

fn parsed(list: &[&str]) -> Result<Task, Error> {
    parse(&args(list))
}

#[test]
fn no_arguments_and_help_spellings_show_help() {
    for spelling in [&[][..], &["help"], &["-h"], &["--help"]] {
        assert_eq!(parsed(spelling), Ok(Task::Help), "{spelling:?}");
    }
}

#[test]
fn ci_takes_no_options() {
    assert_eq!(parsed(&["ci"]), Ok(Task::Ci));
    assert_eq!(
        parsed(&["ci", "--fast"]),
        Err(Error::Usage("`ci` takes no options".into()))
    );
}

#[test]
fn security_takes_no_options() {
    assert_eq!(parsed(&["security"]), Ok(Task::Security));
    assert_eq!(
        parsed(&["security", "--fast"]),
        Err(Error::Usage("`security` takes no options".into()))
    );
}

#[test]
fn coverage_defaults_to_a_full_run_without_extra_reports() {
    assert_eq!(
        parsed(&["coverage"]),
        Ok(Task::Coverage(CoverageOptions::default()))
    );
}

#[test]
fn coverage_flags_combine() {
    assert_eq!(
        parsed(&["coverage", "--report-only", "--lcov", "--text", "--html"]),
        Ok(Task::Coverage(CoverageOptions {
            report_only: true,
            html: true,
            open: false,
            lcov: true,
            text: true,
        }))
    );
}

#[test]
fn open_implies_html() {
    assert_eq!(
        parsed(&["coverage", "--open"]),
        Ok(Task::Coverage(CoverageOptions {
            html: true,
            open: true,
            ..CoverageOptions::default()
        }))
    );
}

#[test]
fn unknown_input_is_a_usage_error_naming_it() {
    assert_eq!(
        parsed(&["frobnicate"]),
        Err(Error::Usage("unknown task `frobnicate`".into()))
    );
    assert_eq!(
        parsed(&["coverage", "--nope"]),
        Err(Error::Usage("unknown `coverage` option `--nope`".into()))
    );
}

#[test]
fn help_text_documents_every_flag() {
    for flag in ["--report-only", "--html", "--open", "--lcov", "--text"] {
        assert!(HELP.contains(flag), "{flag} is missing from the help");
    }
}

#[test]
fn cmd_renders_program_and_arguments() {
    let cmd = Cmd::cargo(&["llvm-cov", "--workspace"]);
    assert_eq!(cmd.program, "cargo");
    assert_eq!(cmd.args, ["llvm-cov", "--workspace"]);
    assert_eq!(cmd.display(), "cargo llvm-cov --workspace");
    assert_eq!(Cmd::new("rustup", &[]).display(), "rustup");
}

#[test]
fn system_runner_reports_exit_status() {
    let mut system = System::new(std::env::current_dir().expect("test setup failed"));
    assert!(
        system
            .run(&Cmd::cargo(&["--version"]))
            .expect("test setup failed")
    );
    assert!(
        !system
            .run(&Cmd::cargo(&["xtask-no-such-subcommand"]))
            .expect("test setup failed")
    );
}

#[test]
fn system_runner_reports_spawn_failure() {
    let mut system = System::new(std::env::current_dir().expect("test setup failed"));
    let missing = Cmd::new("xtask-no-such-program", &[]);
    assert!(system.run(&missing).is_err());
    assert!(system.capture(&missing).is_err());
}

#[test]
fn system_runner_captures_stdout() {
    let mut system = System::new(std::env::current_dir().expect("test setup failed"));
    let ok = system
        .capture(&Cmd::cargo(&["--version"]))
        .expect("test setup failed");
    assert!(ok.success);
    assert!(ok.stdout.starts_with("cargo "));
    let failed = system
        .capture(&Cmd::cargo(&["xtask-no-such-subcommand"]))
        .expect("test setup failed");
    assert!(!failed.success);
}

#[test]
fn system_runner_uses_its_working_directory() {
    let locate = Cmd::cargo(&["locate-project"]);

    let mut inside = System::new(env!("CARGO_MANIFEST_DIR").into());
    assert!(inside.capture(&locate).expect("test setup failed").success);

    // An empty directory has no Cargo.toml above it, so the same command fails there.
    let dir = tempfile::tempdir().expect("test setup failed");
    let mut outside = System::new(dir.path().to_path_buf());
    assert!(!outside.capture(&locate).expect("test setup failed").success);
}

#[test]
fn say_reports_write_errors() {
    struct Closed;
    impl Write for Closed {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let error = say(&mut Closed, "dropped").expect_err("closed output should fail");
    assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
    let mut buffer = Vec::new();
    say(&mut buffer, "kept").expect("buffer should accept output");
    assert_eq!(
        String::from_utf8(buffer).expect("test setup failed"),
        "kept\n"
    );
}

#[test]
fn step_distinguishes_success_failure_and_spawn_errors() {
    let cmd = Cmd::cargo(&["test"]);
    let mut out = Vec::new();

    let mut passes = Fake::default();
    assert_eq!(step(&mut passes, &mut out, &cmd), Ok(()));

    let mut fails = Fake::default().run_returns(Ok(false));
    assert_eq!(
        step(&mut fails, &mut out, &cmd),
        Err(Error::CommandFailed {
            command: "cargo test".into(),
        })
    );

    let mut cannot_spawn = Fake::default().run_returns(Err(io::ErrorKind::NotFound.into()));
    let message = error_message(step(&mut cannot_spawn, &mut out, &cmd));
    assert!(message.starts_with("could not run `cargo test`: "));

    assert!(
        String::from_utf8(out)
            .expect("test setup failed")
            .contains("$ cargo test")
    );
}
