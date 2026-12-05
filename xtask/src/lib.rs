//! Workspace automation, run as `cargo xtask <task>` (see `.cargo/config.toml`).
//!
//! All logic lives here, behind the [`Runner`] trait, so it can be tested without spawning
//! real processes. `main.rs` only wires in the real one.

#![deny(clippy::unwrap_used, clippy::expect_used)]

pub mod cli;
pub mod coverage;
pub mod release;
pub mod runner;

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub use runner::{Captured, Cmd, Runner, System};

use cli::Task;
use runner::{say, step};

/// An error that determines the task's process exit status.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The command line was wrong. Exit status 2.
    #[error("{0}")]
    Usage(String),
    /// A command completed unsuccessfully.
    #[error("`{command}` failed")]
    CommandFailed {
        /// Rendered command that returned a nonzero status.
        command: String,
    },
    /// A required cargo subcommand is not installed.
    #[error(
        "cargo {subcommand} is not installed. Install it with:\n  cargo install --locked {package}"
    )]
    MissingSecurityTool {
        /// Cargo subcommand that was probed.
        subcommand: String,
        /// Crate installed to provide the subcommand.
        package: String,
    },
    /// Coverage did not reach 100% for all reported source files.
    #[error("{}", crate::coverage::summary(*.below_files, *.missing_sources))]
    CoverageIncomplete {
        /// Reported files below the coverage threshold.
        below_files: usize,
        /// Product source files absent from the report.
        missing_sources: usize,
    },
    /// cargo-llvm-cov is not installed.
    #[error("{}", crate::coverage::MISSING_TOOL)]
    MissingCoverageTool,
    /// The llvm-tools rustup component is not installed.
    #[error("{}", crate::coverage::MISSING_COMPONENT)]
    MissingLlvmTools,
    /// The coverage export contains no data.
    #[error("{} contains no coverage data", crate::coverage::EXPORT_JSON)]
    EmptyCoverageExport,
    /// A file or command could not be read, written or spawned. Exit status 1.
    #[error("{context}: {source}")]
    Io {
        /// Operation context shown before the underlying I/O error.
        context: String,
        /// The original filesystem or process error.
        #[source]
        source: io::Error,
    },
    /// A file did not hold the JSON the task expects. Exit status 1.
    #[error("{context}: {source}")]
    Parse {
        /// Parsing context shown before the underlying JSON error.
        context: String,
        /// The original JSON parsing error.
        #[source]
        source: serde_json::Error,
    },
    /// A release or publish precondition is not met. Exit status 1.
    #[error("{0}")]
    Refused(String),
    /// Writing task output failed.
    #[error("cannot write task output: {0}")]
    Output(#[from] io::Error),
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Error::Usage(left), Error::Usage(right)) => left == right,
            (Error::Refused(left), Error::Refused(right)) => left == right,
            (Error::CommandFailed { command: left }, Error::CommandFailed { command: right }) => {
                left == right
            }
            (
                Error::MissingSecurityTool {
                    subcommand: left_command,
                    package: left_package,
                },
                Error::MissingSecurityTool {
                    subcommand: right_command,
                    package: right_package,
                },
            ) => left_command == right_command && left_package == right_package,
            (
                Error::CoverageIncomplete {
                    below_files: left_below,
                    missing_sources: left_missing,
                },
                Error::CoverageIncomplete {
                    below_files: right_below,
                    missing_sources: right_missing,
                },
            ) => left_below == right_below && left_missing == right_missing,
            (Error::MissingCoverageTool, Error::MissingCoverageTool)
            | (Error::MissingLlvmTools, Error::MissingLlvmTools)
            | (Error::EmptyCoverageExport, Error::EmptyCoverageExport) => true,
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

impl Error {
    /// Returns the I/O error kind when an I/O operation failed.
    #[must_use]
    pub fn kind(&self) -> Option<io::ErrorKind> {
        match self {
            Error::Output(error) => Some(error.kind()),
            Error::Io { source, .. } => Some(source.kind()),
            Error::Usage(_)
            | Error::Refused(_)
            | Error::CommandFailed { .. }
            | Error::MissingSecurityTool { .. }
            | Error::CoverageIncomplete { .. }
            | Error::MissingCoverageTool
            | Error::MissingLlvmTools
            | Error::EmptyCoverageExport
            | Error::Parse { .. } => None,
        }
    }

    /// Returns the raw operating-system error when an I/O operation failed and one is available.
    #[must_use]
    pub fn raw_os_error(&self) -> Option<i32> {
        match self {
            Error::Output(error) => error.raw_os_error(),
            Error::Io { source, .. } => source.raw_os_error(),
            Error::Usage(_)
            | Error::Refused(_)
            | Error::CommandFailed { .. }
            | Error::MissingSecurityTool { .. }
            | Error::CoverageIncomplete { .. }
            | Error::MissingCoverageTool
            | Error::MissingLlvmTools
            | Error::EmptyCoverageExport
            | Error::Parse { .. } => None,
        }
    }

    /// Returns the process exit code associated with this error.
    #[must_use]
    pub fn exit_code(&self) -> u8 {
        match self {
            Error::Usage(_) => 2,
            Error::Refused(_)
            | Error::CommandFailed { .. }
            | Error::MissingSecurityTool { .. }
            | Error::CoverageIncomplete { .. }
            | Error::MissingCoverageTool
            | Error::MissingLlvmTools
            | Error::EmptyCoverageExport
            | Error::Io { .. }
            | Error::Parse { .. }
            | Error::Output(_) => 1,
        }
    }
}

/// The workspace root: the parent of this crate's manifest directory.
#[must_use]
pub fn workspace_root() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    // Not an error: an absolute manifest directory always has a parent; the fallback only
    // keeps this total for a manifest at the filesystem root.
    manifest.parent().unwrap_or(manifest).to_path_buf()
}

/// Runs the binary entry point and returns its process status.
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

/// Runs one task and returns its process exit status, reporting failures to `err`.
pub fn execute(
    args: &[String],
    root: &Path,
    runner: &mut dyn Runner,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    match dispatch(args, root, runner, out, err) {
        Ok(()) => 0,
        Err(error) => {
            let code = error.exit_code();
            // This is the edge: the report is going to stderr, so a failed write has nowhere
            // left to be reported. The exit status 1 is all that remains to signal it.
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
    err: &mut dyn Write,
) -> Result<(), Error> {
    match cli::parse(args)? {
        Task::Help => {
            say(out, cli::HELP)?;
            Ok(())
        }
        Task::Ci => ci(runner, out),
        Task::Security => security(runner, out),
        Task::Coverage(options) => coverage::run(&options, root, runner, out),
        Task::Release(version) => release::release(&version, root, runner, out),
        Task::Publish => release::publish(root, runner, out, err),
        Task::InstallHooks => release::install_hooks(root, runner, out),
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
        Cmd::cargo(&["audit", "--deny", "warnings"]),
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
        Err(Error::MissingSecurityTool {
            subcommand: subcommand.into(),
            package: package.into(),
        })
    }
}
