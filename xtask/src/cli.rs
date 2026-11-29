#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Argument parsing. Pure: no I/O, no process state.

use crate::Error;

pub const HELP: &str = "\
Usage: cargo xtask <task> [options]

Tasks:
  coverage   Run the whole test suite under cargo-llvm-cov and require 100% of
             lines, regions and functions in every source file
  ci         cargo fmt --check, cargo clippy -D warnings, cargo test
  security   cargo audit and cargo deny check advisories (needs network access)
  help       Show this message

coverage options:
  --report-only   Skip the test run and reuse the profile data of the last run
  --html          Also write an HTML report (target/llvm-cov/html)
  --open          Write the HTML report and open it in a browser
  --lcov          Also write target/llvm-cov/lcov.info
  --text          Also write an annotated report (target/llvm-cov/coverage.txt)";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Task {
    Help,
    Ci,
    Security,
    Coverage(CoverageOptions),
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CoverageOptions {
    pub report_only: bool,
    pub html: bool,
    pub open: bool,
    pub lcov: bool,
    pub text: bool,
}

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
