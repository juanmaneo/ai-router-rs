//! Workspace automation, run as `cargo xtask <task>` (see `.cargo/config.toml`).
//!
//! All logic lives here, behind the [`Runner`] trait, so it can be tested without spawning
//! real processes. `main.rs` only wires in the real one.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

mod cli;
mod coverage;
mod runner;
#[cfg(test)]
mod testing;

use std::fmt;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub use runner::{Captured, Cmd, Runner, System};

use cli::Task;
use runner::{say, step};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The command line was wrong. Exit status 2.
    Usage(String),
    /// A task ran and failed. Exit status 1.
    Failure(String),
}

impl Error {
    pub fn exit_code(&self) -> u8 {
        match self {
            Error::Usage(_) => 2,
            Error::Failure(_) => 1,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Error::Usage(message) | Error::Failure(message)) = self;
        f.write_str(message)
    }
}

/// The workspace root: the parent of this crate's manifest directory.
pub fn workspace_root() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest.parent().unwrap_or(manifest).to_path_buf()
}

/// Entry point of the binary.
pub fn main(args: &[String]) -> ExitCode {
    let root = workspace_root();
    let mut runner = System::new(root.clone());
    let code = execute(
        args,
        &root,
        &mut runner,
        &mut io::stdout(),
        &mut io::stderr(),
    );
    ExitCode::from(code)
}

/// Runs one task and returns the process exit status.
pub fn execute(
    args: &[String],
    root: &Path,
    runner: &mut dyn Runner,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    match dispatch(args, root, runner, out) {
        Ok(()) => 0,
        Err(error) => {
            say(err, &format!("error: {error}"));
            if matches!(error, Error::Usage(_)) {
                say(err, "run `cargo xtask help` for usage");
            }
            error.exit_code()
        }
    }
}

fn dispatch(
    args: &[String],
    root: &Path,
    runner: &mut dyn Runner,
    out: &mut dyn Write,
) -> Result<(), Error> {
    match cli::parse(args)? {
        Task::Help => {
            say(out, cli::HELP);
            Ok(())
        }
        Task::Ci => ci(runner, out),
        Task::Security => security(runner, out),
        Task::Coverage(options) => coverage::run(&options, root, runner, out),
    }
}

/// The checks CI runs, in the order they fail fastest.
fn ci(runner: &mut dyn Runner, out: &mut dyn Write) -> Result<(), Error> {
    let checks = [
        Cmd::cargo(&["fmt", "--all", "--check"]),
        Cmd::cargo(&[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ]),
        Cmd::cargo(&["test", "--workspace"]),
    ];
    for check in &checks {
        step(runner, out, check)?;
    }
    say(out, "ci: all checks passed");
    Ok(())
}

/// Dependency audit: RustSec advisories via cargo-audit and cargo-deny. Needs network access
/// to fetch the advisory database, so it is not part of `ci`.
fn security(runner: &mut dyn Runner, out: &mut dyn Write) -> Result<(), Error> {
    for (subcommand, package) in [("audit", "cargo-audit"), ("deny", "cargo-deny")] {
        require_installed(runner, subcommand, package)?;
    }
    let checks = [
        Cmd::cargo(&["audit"]),
        Cmd::cargo(&["deny", "check", "advisories"]),
    ];
    for check in &checks {
        step(runner, out, check)?;
    }
    say(out, "security: all checks passed");
    Ok(())
}

fn require_installed(
    runner: &mut dyn Runner,
    subcommand: &str,
    package: &str,
) -> Result<(), Error> {
    let probe = Cmd::cargo(&[subcommand, "--version"]);
    let installed = runner
        .capture(&probe)
        .map(|captured| captured.success)
        .unwrap_or(false);
    if installed {
        Ok(())
    } else {
        Err(Error::Failure(format!(
            "cargo {subcommand} is not installed. Install it with:\n  cargo install --locked {package}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{Fake, captured};

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(ToString::to_string).collect()
    }

    /// Runs a task against a fake runner; returns (status, stdout, stderr).
    fn exec(list: &[&str], fake: &mut Fake) -> (u8, String, String) {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = execute(&args(list), Path::new("."), fake, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    #[test]
    fn error_exit_codes_and_messages() {
        assert_eq!(Error::Usage("bad".into()).exit_code(), 2);
        assert_eq!(Error::Failure("broke".into()).exit_code(), 1);
        assert_eq!(Error::Usage("bad".into()).to_string(), "bad");
        assert_eq!(Error::Failure("broke".into()).to_string(), "broke");
    }

    #[test]
    fn workspace_root_holds_the_workspace_manifest() {
        let manifest = std::fs::read_to_string(workspace_root().join("Cargo.toml")).unwrap();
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
    fn security_treats_a_probe_that_cannot_spawn_as_missing() {
        let mut fake = Fake::default().capture_returns(Err(io::ErrorKind::NotFound.into()));
        let (code, _, err) = exec(&["security"], &mut fake);
        assert_eq!(code, 1);
        assert!(err.contains("cargo audit is not installed"), "{err}");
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
}
