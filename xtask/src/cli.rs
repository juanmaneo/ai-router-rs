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

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(args: &[&str]) -> Result<Task, Error> {
        let args: Vec<String> = args.iter().map(ToString::to_string).collect();
        parse(&args)
    }

    #[test]
    fn no_arguments_and_help_spellings_show_help() {
        for args in [&[][..], &["help"], &["-h"], &["--help"]] {
            assert_eq!(parsed(args), Ok(Task::Help), "{args:?}");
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
}
