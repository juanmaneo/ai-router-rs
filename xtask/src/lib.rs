//! Workspace automation, run as `cargo xtask <task>` (see `.cargo/config.toml`).
//!
//! All logic lives here, behind the [`Runner`] trait, so it can be tested without spawning
//! real processes. `main.rs` only wires in the real one.

#![deny(clippy::unwrap_used, clippy::expect_used)]

pub mod cli;
pub mod coverage;
pub mod runner;

use std::fmt;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub use runner::{Captured, Cmd, Runner, System};

use cli::Task;
use runner::{say, step};

/// An error that determines the task's process exit status.
#[derive(Debug)]
pub enum Error {
    /// The command line was wrong. Exit status 2.
    Usage(String),
    /// A check ran and failed, with no underlying cause to report. Exit status 1.
    Failure(String),
    /// A file or command could not be read, written or spawned. Exit status 1.
    Io { context: String, source: io::Error },
    /// A file did not hold the JSON the task expects. Exit status 1.
    Parse {
        context: String,
        source: serde_json::Error,
    },
    /// Writing task output failed.
    Output(io::Error),
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Error::Usage(left), Error::Usage(right))
            | (Error::Failure(left), Error::Failure(right)) => left == right,
            (
                Error::Io {
                    context: left_context,
                    source: left,
                },
                Error::Io {
                    context: right_context,
                    source: right,
                },
            ) => {
                left_context == right_context
                    && left.kind() == right.kind()
                    && left.to_string() == right.to_string()
            }
            (
                Error::Parse {
                    context: left_context,
                    source: left,
                },
                Error::Parse {
                    context: right_context,
                    source: right,
                },
            ) => left_context == right_context && left.to_string() == right.to_string(),
            (Error::Output(left), Error::Output(right)) => {
                left.kind() == right.kind() && left.to_string() == right.to_string()
            }
            _ => false,
        }
    }
}

impl Eq for Error {}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            Error::Parse { source, .. } => Some(source),
            Error::Output(error) => Some(error),
            Error::Usage(_) | Error::Failure(_) => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Error::Output(error)
    }
}

impl Error {
    /// Returns the I/O error kind when output failed.
    pub fn kind(&self) -> Option<io::ErrorKind> {
        match self {
            Error::Output(error) => Some(error.kind()),
            Error::Usage(_) | Error::Failure(_) | Error::Io { .. } | Error::Parse { .. } => None,
        }
    }

    /// Returns the raw operating-system error when output failed and one is available.
    pub fn raw_os_error(&self) -> Option<i32> {
        match self {
            Error::Output(error) => error.raw_os_error(),
            Error::Usage(_) | Error::Failure(_) | Error::Io { .. } | Error::Parse { .. } => None,
        }
    }

    /// Returns the process exit code associated with this error.
    pub fn exit_code(&self) -> u8 {
        match self {
            Error::Usage(_) => 2,
            Error::Failure(_) | Error::Io { .. } | Error::Parse { .. } | Error::Output(_) => 1,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Usage(message) | Error::Failure(message) => f.write_str(message),
            Error::Io { context, source } => write!(f, "{context}: {source}"),
            Error::Parse { context, source } => write!(f, "{context}: {source}"),
            Error::Output(error) => write!(f, "cannot write task output: {error}"),
        }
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
            let code = error.exit_code();
            if say(err, &format!("error: {error}")).is_err() {
                return 1;
            }
            if matches!(error, Error::Usage(_))
                && say(err, "run `cargo xtask help` for usage").is_err()
            {
                return 1;
            }
            code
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
            say(out, cli::HELP)?;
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
    say(out, "ci: all checks passed")?;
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
    say(out, "security: all checks passed")?;
    Ok(())
}

fn require_installed(
    runner: &mut dyn Runner,
    subcommand: &str,
    package: &str,
) -> Result<(), Error> {
    let probe = Cmd::cargo(&[subcommand, "--version"]);
    let captured = runner.capture(&probe).map_err(|source| Error::Io {
        context: format!("could not check whether cargo {subcommand} is installed"),
        source,
    })?;
    if captured.success {
        Ok(())
    } else {
        Err(Error::Failure(format!(
            "cargo {subcommand} is not installed. Install it with:\n  cargo install --locked {package}"
        )))
    }
}
