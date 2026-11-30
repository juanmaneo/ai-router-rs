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
    /// A command completed unsuccessfully.
    CommandFailed {
        /// Rendered command that returned a nonzero status.
        command: String,
    },
    /// A required cargo subcommand is not installed.
    MissingSecurityTool {
        /// Cargo subcommand that was probed.
        subcommand: String,
        /// Crate installed to provide the subcommand.
        package: String,
    },
    /// Coverage did not reach 100% for all reported source files.
    CoverageIncomplete {
        /// Reported files below the coverage threshold.
        below_files: usize,
        /// Product source files absent from the report.
        missing_sources: usize,
    },
    /// cargo-llvm-cov is not installed.
    MissingCoverageTool,
    /// The llvm-tools rustup component is not installed.
    MissingLlvmTools,
    /// The coverage export contains no data.
    EmptyCoverageExport,
    /// A file or command could not be read, written or spawned. Exit status 1.
    Io {
        /// Operation context shown before the underlying I/O error.
        context: String,
        /// The original filesystem or process error.
        source: io::Error,
    },
    /// A file did not hold the JSON the task expects. Exit status 1.
    Parse {
        /// Parsing context shown before the underlying JSON error.
        context: String,
        /// The original JSON parsing error.
        source: serde_json::Error,
    },
    /// Writing task output failed.
    Output(io::Error),
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Error::Usage(left), Error::Usage(right)) => left == right,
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

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            Error::Parse { source, .. } => Some(source),
            Error::Output(error) => Some(error),
            Error::Usage(_)
            | Error::CommandFailed { .. }
            | Error::MissingSecurityTool { .. }
            | Error::CoverageIncomplete { .. }
            | Error::MissingCoverageTool
            | Error::MissingLlvmTools
            | Error::EmptyCoverageExport => None,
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
            Error::Usage(_)
            | Error::CommandFailed { .. }
            | Error::MissingSecurityTool { .. }
            | Error::CoverageIncomplete { .. }
            | Error::MissingCoverageTool
            | Error::MissingLlvmTools
            | Error::EmptyCoverageExport
            | Error::Io { .. }
            | Error::Parse { .. } => None,
        }
    }

    /// Returns the raw operating-system error when output failed and one is available.
    pub fn raw_os_error(&self) -> Option<i32> {
        match self {
            Error::Output(error) => error.raw_os_error(),
            Error::Usage(_)
            | Error::CommandFailed { .. }
            | Error::MissingSecurityTool { .. }
            | Error::CoverageIncomplete { .. }
            | Error::MissingCoverageTool
            | Error::MissingLlvmTools
            | Error::EmptyCoverageExport
            | Error::Io { .. }
            | Error::Parse { .. } => None,
        }
    }

    /// Returns the process exit code associated with this error.
    pub fn exit_code(&self) -> u8 {
        match self {
            Error::Usage(_) => 2,
            Error::CommandFailed { .. }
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

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Usage(message) => f.write_str(message),
            Error::CommandFailed { command } => write!(f, "`{command}` failed"),
            Error::MissingSecurityTool {
                subcommand,
                package,
            } => write!(
                f,
                "cargo {subcommand} is not installed. Install it with:\n  cargo install --locked {package}"
            ),
            Error::CoverageIncomplete {
                below_files,
                missing_sources,
            } => f.write_str(&crate::coverage::summary(*below_files, *missing_sources)),
            Error::MissingCoverageTool => f.write_str(crate::coverage::MISSING_TOOL),
            Error::MissingLlvmTools => f.write_str(crate::coverage::MISSING_COMPONENT),
            Error::EmptyCoverageExport => {
                write!(
                    f,
                    "{} contains no coverage data",
                    crate::coverage::EXPORT_JSON
                )
            }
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
        Err(Error::MissingSecurityTool {
            subcommand: subcommand.into(),
            package: package.into(),
        })
    }
}
