//! Workspace automation, run as `cargo xtask <task>` (see `.cargo/config.toml`).
//!
//! All logic lives here, behind the [`Runner`] trait, so it can be tested without spawning
//! real processes. `main.rs` only wires in the real one.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

#[doc(hidden)]
pub mod cli;
#[doc(hidden)]
pub mod coverage;
#[doc(hidden)]
pub mod runner;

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
