#![deny(clippy::unwrap_used, clippy::expect_used)]
//! `cargo xtask coverage`: run the suite under cargo-llvm-cov and require 100% of lines,
//! regions and functions in every source file.
//!
//! What is measured. cargo-llvm-cov reports every source region once per test binary that
//! compiles it: the library's unit-test build, the normal library build that the integration
//! tests and the binary link, and one copy of each generic function per binary that
//! instantiates it. Its per-file summary counts every copy, so a branch that only the unit
//! tests reach shows as missed in the integration copy, and the other way round. This gate
//! merges the copies instead: a region is covered when any copy ran it, a function when any
//! copy ran it, and a line when a region starting on it ran. That is the view llvm-cov's own
//! line and HTML reports show.
//!
//! The gate is per file, not per total: one fully covered file cannot hide a gap in another.
//! Every `src/**/*.rs` file of the workspace must also appear in the report, so a file that is
//! never compiled into any test binary cannot pass by being absent.
//!
//! cargo-llvm-cov excludes `tests/`, `examples/` and `benches`. "All code" therefore means the
//! product code under each crate's `src/` directory; tests live in separate `tests/unit_*.rs` files.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::ops::Add;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::Error;
use crate::cli::CoverageOptions;
use crate::runner::{Cmd, Runner, say, step};

/// Directory containing coverage report artifacts.
pub const REPORT_DIR: &str = "target/llvm-cov";
/// Build directory cleared before collecting new coverage data.
pub const LLVM_BUILD_DIR: &str = "target/llvm-cov-target";
/// Path to the JSON coverage export consumed by the gate.
pub const EXPORT_JSON: &str = "target/llvm-cov/export.json";
/// Path to the optional LCOV report.
pub const LCOV: &str = "target/llvm-cov/lcov.info";
/// Path to the optional annotated text report.
pub const TEXT: &str = "target/llvm-cov/coverage.txt";
/// Path to the index of the optional HTML report.
pub const HTML_INDEX: &str = "target/llvm-cov/html/index.html";

/// Installation instructions shown when cargo-llvm-cov is unavailable.
pub const MISSING_TOOL: &str = "cargo-llvm-cov is not installed. Install it with:\n  \
                            cargo install cargo-llvm-cov --locked";
/// Installation instructions shown when llvm-tools is unavailable.
pub const MISSING_COMPONENT: &str = "the llvm-tools component is not installed. Install it with:\n  \
                                 rustup component add llvm-tools-preview";

/// Directory names cargo-llvm-cov leaves out of its report. (It also leaves out
/// `tests.rs` and `*_tests.rs` files; see [`is_product_source`].)
pub const NOT_REPORTED: [&str; 3] = ["tests", "examples", "benches"];

/// Region kind of an ordinary code region (the others are expansions, gaps and skips).
pub const CODE_REGION: u8 = 0;

/// Runs coverage collection, report generation, and the per-file gate.
///
/// # Errors
///
/// Returns an I/O, parse, tool, command, output, or coverage-verdict error.
pub fn run(
    options: &CoverageOptions,
    root: &Path,
    runner: &mut dyn Runner,
    out: &mut dyn Write,
) -> Result<(), Error> {
    preflight(runner)?;
    // cargo-llvm-cov writes `--output-path` files but does not create their directory.
    fs::create_dir_all(root.join(REPORT_DIR)).map_err(|source| Error::Io {
        context: format!("cannot create {REPORT_DIR}"),
        source,
    })?;
    for cmd in plan(options) {
        step(runner, out, &cmd)?;
    }

    let json = fs::read_to_string(root.join(EXPORT_JSON)).map_err(|source| Error::Io {
        context: format!("cannot read {EXPORT_JSON}"),
        source,
    })?;
    let merged = merge(&parse_export(&json)?, root);
    let sources = find_sources(root)?;

    let mut files = Vec::new();
    let mut missing = Vec::new();
    for (path, source) in &sources {
        match merged.get(path) {
            Some(found) => files.push(coverage_of(path, found, source)),
            None => missing.push(path.clone()),
        }
    }
    let verdict = verify(files, missing);
    for line in verdict.render() {
        say(out, &line)?;
    }
    for (enabled, path) in [
        (options.html, HTML_INDEX),
        (options.lcov, LCOV),
        (options.text, TEXT),
    ] {
        if enabled {
            say(out, &format!("report written: {path}"))?;
        }
    }

    match verdict.problems() {
        0 => Ok(()),
        _ => Err(Error::CoverageIncomplete {
            below_files: verdict.below().len(),
            missing_sources: verdict.missing.len(),
        }),
    }
}

/// Checks required coverage tools before starting the test run.
///
/// # Errors
///
/// Returns an I/O error or a typed missing-tool error.
pub fn preflight(runner: &mut dyn Runner) -> Result<(), Error> {
    let tool = runner
        .capture(&Cmd::cargo(&["llvm-cov", "--version"]))
        .map_err(|source| Error::Io {
            context: "could not check cargo-llvm-cov installation".into(),
            source,
        })?;
    if !tool.success {
        return Err(Error::MissingCoverageTool);
    }

    // Without rustup (a distribution toolchain) there is nothing to ask; cargo-llvm-cov
    // reports a missing component itself in that case.
    let components = runner
        .capture(&Cmd::new("rustup", &["component", "list", "--installed"]))
        .map_err(|source| Error::Io {
            context: "could not check installed rustup components".into(),
            source,
        })?;
    if components.success && !components.stdout.contains("llvm-tools") {
        return Err(Error::MissingLlvmTools);
    }
    Ok(())
}

/// The commands to run, in order. The JSON export is always written: it is what the gate
/// reads, and it holds the region records the summary would otherwise hide.
#[must_use]
pub fn plan(options: &CoverageOptions) -> Vec<Cmd> {
    let mut steps = Vec::new();
    if !options.report_only {
        // Artifacts left by an earlier run make the merged report lose most of its regions, and
        // `cargo llvm-cov clean` does not remove them, so the build directory starts empty.
        steps.push(Cmd::new("rm", &["-rf", LLVM_BUILD_DIR]));
        steps.push(Cmd::cargo(&["llvm-cov", "--workspace", "--no-report"]));
    }
    steps.push(report(&["--json", "--output-path", EXPORT_JSON]));
    if options.html {
        steps.push(if options.open {
            report(&["--html", "--open"])
        } else {
            report(&["--html"])
        });
    }
    if options.lcov {
        steps.push(report(&["--lcov", "--output-path", LCOV]));
    }
    if options.text {
        steps.push(report(&["--text", "--output-path", TEXT]));
    }
    steps
}

/// Builds a `cargo llvm-cov report` command.
#[must_use]
pub fn report(args: &[&str]) -> Cmd {
    let mut all = vec!["llvm-cov", "report"];
    all.extend_from_slice(args);
    Cmd::cargo(&all)
}

// ---- the export ------------------------------------------------------------------------

/// `cargo llvm-cov report --json`, reduced to the records the gate merges.
#[derive(Debug, Deserialize)]
pub struct Export {
    /// Coverage data records emitted by llvm-cov.
    pub data: Vec<Data>,
}

/// One data record in the llvm-cov export.
#[derive(Debug, Deserialize)]
pub struct Data {
    /// Function coverage records contained in this data record.
    pub functions: Vec<Function>,
}

/// Function execution counts and source regions from llvm-cov.
#[derive(Debug, Deserialize)]
pub struct Function {
    /// Maximum execution count reported for this function copy.
    pub count: u64,
    /// Files that the regions below refer to by index.
    pub filenames: Vec<String>,
    /// Source regions attributed to this function.
    pub regions: Vec<Region>,
}

/// `[line_start, col_start, line_end, col_end, count, file_id, expanded_file_id, kind]`. The
/// expanded file id is part of the record but the gate has no use for it.
// The expanded file id (field 6) must be deserialized to keep the tuple positions right, but
// nothing reads it, which `dead_code` would otherwise reject.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct Region(u64, u64, u64, u64, u64, usize, usize, u8);

/// A source span as llvm-cov writes it: start line, start column, end line, end column.
pub type Span = (u64, u64, u64, u64);

/// Parses the llvm-cov JSON export and rejects exports with no data.
///
/// # Errors
///
/// Returns a parse error for invalid JSON or an empty-export error.
pub fn parse_export(json: &str) -> Result<Export, Error> {
    let export: Export = serde_json::from_str(json).map_err(|source| Error::Parse {
        context: format!("cannot parse {EXPORT_JSON}"),
        source,
    })?;
    if export.data.is_empty() {
        return Err(Error::EmptyCoverageExport);
    }
    Ok(export)
}

/// Everything the copies of one source file say, merged.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Merged {
    /// Each code region, with the highest count any copy gave it.
    pub spans: BTreeMap<Span, u64>,
    /// Each function, keyed by where its first region starts, with the highest count.
    pub functions: BTreeMap<(u64, u64), u64>,
}

/// Merges every copy of every function into one view per source file, keyed by the file's
/// path relative to `root` (with `/` separators).
#[must_use]
pub fn merge(export: &Export, root: &Path) -> BTreeMap<String, Merged> {
    let mut files: BTreeMap<String, Merged> = BTreeMap::new();
    for function in export.data.iter().flat_map(|d| &d.functions) {
        let mut first: Option<(String, (u64, u64))> = None;
        for region in &function.regions {
            if region.7 != CODE_REGION {
                continue;
            }
            let Some(reported) = function.filenames.get(region.5) else {
                continue;
            };
            let reported_path = Path::new(reported);
            // Not an error: a file outside `root` (a dependency, the standard library) is kept
            // under its reported path.
            let file = slashed(reported_path.strip_prefix(root).unwrap_or(reported_path));
            let span = (region.0, region.1, region.2, region.3);
            let count = files
                .entry(file.clone())
                .or_default()
                .spans
                .entry(span)
                .or_insert(0);
            *count = (*count).max(region.4);
            first.get_or_insert((file, (region.0, region.1)));
        }
        if let Some((file, start)) = first {
            let count = files
                .entry(file)
                .or_default()
                .functions
                .entry(start)
                .or_insert(0);
            *count = (*count).max(function.count);
        }
    }
    files
}

/// Converts platform path separators to `/` for report keys.
#[must_use]
pub fn slashed(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

// ---- per-file coverage -----------------------------------------------------------------

/// Counts, not percentages: "covered == count" is the exact statement the gate wants.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Metric {
    /// Number of executable items.
    pub count: usize,
    /// Number of executable items that ran.
    pub covered: usize,
}

impl Metric {
    /// Returns the number of uncovered items.
    #[must_use]
    pub fn missed(self) -> usize {
        self.count.saturating_sub(self.covered)
    }

    /// Returns whether every counted item is covered.
    #[must_use]
    pub fn complete(self) -> bool {
        self.missed() == 0
    }

    /// Truncated, never rounded up, so that anything short of 100% cannot print as 100.00.
    #[must_use]
    pub fn percent(self) -> f64 {
        if self.count == 0 {
            return 100.0;
        }
        // Float math for the two-decimal report only: counts above 2^52 would lose precision,
        // far beyond any source tree, and the gate itself compares the exact integer counts.
        #[allow(clippy::cast_precision_loss)] // display-only float math, see above
        let percent = self.covered as f64 * 100.0 / self.count as f64;
        (percent * 100.0).floor() / 100.0
    }
}

impl Add for Metric {
    type Output = Metric;

    fn add(self, other: Metric) -> Metric {
        Metric {
            count: self.count + other.count,
            covered: self.covered + other.covered,
        }
    }
}

/// A region no test ran, with the start of its source line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Missed {
    /// One-based source line of the uncovered region.
    pub line: u64,
    /// One-based source column of the uncovered region.
    pub column: u64,
    /// Trimmed source line text.
    pub text: String,
}

/// Coverage counts and missed regions for one product source file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileCoverage {
    /// Relative to the workspace root, with `/` separators.
    pub path: String,
    /// Executable line coverage for this file.
    pub lines: Metric,
    /// Code-region coverage for this file.
    pub regions: Metric,
    /// Function coverage for this file.
    pub functions: Metric,
    /// Uncovered regions and their source snippets.
    pub missed: Vec<Missed>,
}

impl FileCoverage {
    /// Returns the line, region, and function metrics in report order.
    #[must_use]
    pub fn metrics(&self) -> [(&'static str, Metric); 3] {
        [
            ("lines", self.lines),
            ("regions", self.regions),
            ("functions", self.functions),
        ]
    }

    /// Returns whether all three coverage metrics are complete.
    #[must_use]
    pub fn complete(&self) -> bool {
        self.metrics().iter().all(|(_, metric)| metric.complete())
    }
}

/// A line is executable when a region starts on it; it is covered when such a region ran.
#[must_use]
pub fn coverage_of(path: &str, merged: &Merged, source: &str) -> FileCoverage {
    let mut lines: BTreeMap<u64, bool> = BTreeMap::new();
    let mut missed = Vec::new();
    for (&(line, column, _, _), &count) in &merged.spans {
        let hit = lines.entry(line).or_insert(false);
        *hit |= count > 0;
        if count == 0 {
            missed.push(Missed {
                line,
                column,
                text: snippet(source, line),
            });
        }
    }
    FileCoverage {
        path: path.to_owned(),
        lines: Metric {
            count: lines.len(),
            covered: lines.values().filter(|hit| **hit).count(),
        },
        regions: Metric {
            count: merged.spans.len(),
            covered: merged.spans.values().filter(|count| **count > 0).count(),
        },
        functions: Metric {
            count: merged.functions.len(),
            covered: merged
                .functions
                .values()
                .filter(|count| **count > 0)
                .count(),
        },
        missed,
    }
}

/// The source line a missed region starts on, shortened for the report.
#[must_use]
pub fn snippet(source: &str, line: u64) -> String {
    let mut remaining = line.saturating_sub(1);
    let mut text = "";
    for source_line in source.lines() {
        if remaining == 0 {
            text = source_line;
            break;
        }
        remaining -= 1;
    }
    let trimmed = text.trim();
    if trimmed.chars().count() > 100 {
        format!("{}...", trimmed.chars().take(97).collect::<String>())
    } else {
        trimmed.to_owned()
    }
}

// ---- source discovery ------------------------------------------------------------------

/// Every product source file under `root` that has code in it, keyed by its `/`-separated
/// relative path, with its text.
///
/// # Errors
///
/// Returns [`Error::Io`] naming the directory that cannot be listed, the entry whose
/// metadata cannot be read, or the source file that cannot be read as UTF-8.
pub fn find_sources(root: &Path) -> Result<BTreeMap<String, String>, Error> {
    let mut sources = BTreeMap::new();
    let mut pending = vec![(root.to_path_buf(), PathBuf::new())];
    while let Some((listed, dir)) = pending.pop() {
        let entries = fs::read_dir(&listed)
            .and_then(|entries| entries.collect::<io::Result<Vec<_>>>())
            .map_err(|source| Error::Io {
                context: format!("cannot list {}", listed.display()),
                source,
            })?;
        for entry in entries {
            let relative = dir.join(entry.file_name());
            let path = listed.join(entry.file_name());
            let metadata = fs::metadata(&path).map_err(|source| Error::Io {
                context: format!("cannot inspect {}", path.display()),
                source,
            })?;
            if metadata.is_dir() {
                if !is_skipped_dir(&entry.file_name().to_string_lossy()) {
                    pending.push((path, relative));
                }
            } else if is_product_source(&relative) {
                let text = fs::read_to_string(&path).map_err(|source| Error::Io {
                    context: format!("cannot read {}", path.display()),
                    source,
                })?;
                if !only_declarations(&text) {
                    sources.insert(slashed(&relative), text);
                }
            }
        }
    }
    Ok(sources)
}

/// Returns whether source discovery should skip a directory name.
#[must_use]
pub fn is_skipped_dir(name: &str) -> bool {
    name == "target" || name.starts_with('.')
}

/// A `.rs` file under a `src` directory that cargo-llvm-cov does not leave out: not in
/// `tests`, `examples` or `benches`, and not a `tests.rs` / `*_tests.rs` test module.
#[must_use]
pub fn is_product_source(relative: &Path) -> bool {
    let names: Vec<String> = relative
        .components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect();
    let inside = |wanted: &str| names.iter().any(|name| name == wanted);

    let is_rust = relative.extension().is_some_and(|ext| ext == "rs");
    let in_src = inside("src");
    let in_left_out_dir = NOT_REPORTED.iter().any(|dir| inside(dir));
    let is_test_module = names.last().is_some_and(|name| {
        name == "tests.rs" || name.ends_with("_tests.rs") || name.ends_with("-tests.rs")
    });
    is_rust && in_src && !in_left_out_dir && !is_test_module
}

/// True for a file that only declares modules and imports, such as a `lib.rs` that lists
/// `pub mod ...;`. It has no executable code, so llvm-cov never reports it and there is
/// nothing to cover.
#[must_use]
pub fn only_declarations(source: &str) -> bool {
    const DECLARATIONS: [&str; 6] = [
        "mod ",
        "pub mod ",
        "pub(crate) mod ",
        "use ",
        "pub use ",
        "extern crate self as ",
    ];
    source
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with("//"))
        .all(|line| {
            let declaration =
                DECLARATIONS.iter().any(|keyword| line.starts_with(keyword)) && line.ends_with(';');
            declaration || line.starts_with("#[") || line.starts_with("#![")
        })
}

// ---- verdict ---------------------------------------------------------------------------

pub(crate) fn summary(below_files: usize, missing_sources: usize) -> String {
    format!(
        "coverage is not 100%: {below_files} file(s) below it, {missing_sources} source file(s) missing from the report"
    )
}

/// Coverage results for reported files and source files absent from the report.
#[derive(Debug)]
pub struct Verdict {
    /// Coverage metrics for files present in the report.
    pub files: Vec<FileCoverage>,
    /// Product source paths absent from the report.
    pub missing: Vec<String>,
}

/// Creates a verdict from covered and missing source files.
#[must_use]
pub fn verify(files: Vec<FileCoverage>, missing: Vec<String>) -> Verdict {
    Verdict { files, missing }
}

impl Verdict {
    /// Sums one selected metric across all reported files.
    #[must_use]
    pub fn total(&self, pick: fn(&FileCoverage) -> Metric) -> Metric {
        self.files
            .iter()
            .fold(Metric::default(), |total, file| total + pick(file))
    }

    /// Returns files that are incomplete in at least one metric.
    #[must_use]
    pub fn below(&self) -> Vec<&FileCoverage> {
        self.files.iter().filter(|file| !file.complete()).collect()
    }

    /// Counts incomplete files and missing source files.
    #[must_use]
    pub fn problems(&self) -> usize {
        self.below().len() + self.missing.len()
    }

    /// Formats the compact failure message for this verdict.
    #[must_use]
    pub fn summary(&self) -> String {
        summary(self.below().len(), self.missing.len())
    }

    /// Formats the detailed coverage report.
    #[must_use]
    pub fn render(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "coverage over {} source files",
            self.files.len() + self.missing.len()
        )];
        for (name, metric) in [
            ("lines", self.total(|f| f.lines)),
            ("regions", self.total(|f| f.regions)),
            ("functions", self.total(|f| f.functions)),
        ] {
            lines.push(format!(
                "  {name:<10}{:>7.2}%  ({} of {})",
                metric.percent(),
                metric.covered,
                metric.count
            ));
        }

        for file in self.below() {
            lines.push(format!("below 100%: {}", file.path));
            for (name, metric) in file.metrics() {
                if !metric.complete() {
                    lines.push(format!(
                        "  {name:<10}{} missed of {} ({:.2}%)",
                        metric.missed(),
                        metric.count,
                        metric.percent()
                    ));
                }
            }
            for missed in &file.missed {
                lines.push(format!(
                    "    {}:{}  {}",
                    missed.line, missed.column, missed.text
                ));
            }
        }

        if !self.missing.is_empty() {
            lines.push("not in the coverage report (never compiled, or excluded):".into());
            lines.extend(self.missing.iter().map(|path| format!("  {path}")));
        }
        lines
    }
}
