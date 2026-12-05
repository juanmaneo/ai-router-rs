#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Argument parsing. Pure: no I/O, no process state.

use crate::Error;

/// Usage text printed by the help task.
pub const HELP: &str = "\
Usage: cargo xtask <task> [options]

Tasks:
  coverage   Run the whole test suite under cargo-llvm-cov and require 100% of
             lines, regions and functions in every source file
  ci         cargo fmt --check, cargo clippy -D warnings, cargo test
  security   cargo audit and cargo deny check advisories (needs network access)
  release VERSION  bump every crate to VERSION, release the Unreleased section of CHANGELOG.md
                   (or the commit subjects since the last tag if it is empty), run the checks and
                   a publish dry run, then commit and tag vVERSION (nothing is pushed)
  publish          cargo publish every crate of the tagged HEAD, in dependency order, one a
                   minute; waits out crates.io's rate limit, and skips versions already on crates.io
  install-hooks  Configure git to use .githooks
  help       Show this message

coverage options:
  --report-only   Skip the test run and reuse the profile data of the last run
  --html          Also write an HTML report (target/llvm-cov/html)
  --open          Write the HTML report and open it in a browser
  --lcov          Also write target/llvm-cov/lcov.info
  --text          Also write an annotated report (target/llvm-cov/coverage.txt)";

/// A parsed workspace task and its options.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Task {
    /// Print usage information.
    Help,
    /// Run formatting, lint, and test checks.
    Ci,
    /// Run dependency security audits.
    Security,
    /// Prepare, verify, commit and tag a workspace release.
    Release(String),
    /// Publish crates from the tagged HEAD.
    Publish,
    /// Configure git to use the repository's hooks.
    InstallHooks,
    /// Run the coverage gate with the selected reports.
    Coverage(CoverageOptions),
}

/// Optional reports and run mode for the coverage task.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CoverageOptions {
    /// Reuse existing profile data instead of running tests.
    pub report_only: bool,
    /// Write the HTML report.
    pub html: bool,
    /// Open the HTML report after writing it.
    pub open: bool,
    /// Write an LCOV report.
    pub lcov: bool,
    /// Write an annotated text report.
    pub text: bool,
}

/// Parses task arguments without performing I/O.
///
/// # Errors
///
/// Returns [`Error::Usage`] when a task or option is invalid.
pub fn parse(args: &[String]) -> Result<Task, Error> {
    let Some((task, rest)) = args.split_first() else {
        return Ok(Task::Help);
    };
    match task.as_str() {
        "help" | "-h" | "--help" => Ok(Task::Help),
        "ci" if rest.is_empty() => Ok(Task::Ci),
        "ci" => Err(Error::Usage("`ci` takes no options".into())),
        "security" if rest.is_empty() => Ok(Task::Security),
        "security" => Err(Error::Usage("`security` takes no options".into())),
        "release" if rest.len() == 1 => Ok(Task::Release(rest[0].clone())),
        "release" => Err(Error::Usage(
            "release needs the new version, like 0.2.0".into(),
        )),
        "publish" if rest.is_empty() => Ok(Task::Publish),
        "publish" => Err(Error::Usage("`publish` takes no options".into())),
        "install-hooks" if rest.is_empty() => Ok(Task::InstallHooks),
        "install-hooks" => Err(Error::Usage("`install-hooks` takes no options".into())),
        "coverage" => parse_coverage(rest).map(Task::Coverage),
        other => Err(Error::Usage(format!("unknown task `{other}`"))),
    }
}

fn parse_coverage(args: &[String]) -> Result<CoverageOptions, Error> {
    let mut options = CoverageOptions::default();
    for arg in args {
        match arg.as_str() {
            "--report-only" => options.report_only = true,
            "--html" => options.html = true,
            "--open" => {
                options.html = true;
                options.open = true;
            }
            "--lcov" => options.lcov = true,
            "--text" => options.text = true,
            other => {
                return Err(Error::Usage(format!("unknown `coverage` option `{other}`")));
            }
        }
    }
    Ok(options)
}
