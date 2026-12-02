//! The coverage task through its public API: the command plan, the tool preflight, export
//! parsing and merging, per-file metrics, source discovery and the gate itself.

#![allow(clippy::expect_used)]

use std::fs;
use std::io;
use std::path::Path;

use serde_json::{Value, json};
use tempfile::TempDir;
use xtask::cli::CoverageOptions;
use xtask::coverage::*;
use xtask::{Cmd, Error};

use crate::unit_support::{FailAfter, Fake, captured, error_message};

const RUN_TESTS: &str = "cargo llvm-cov --workspace --no-report";
const WRITE_JSON: &str = "cargo llvm-cov report --json --output-path target/llvm-cov/export.json";
const WIPE: &str = "rm -rf target/llvm-cov-target";

/// A function record as llvm-cov writes it: one code region per `(line, count)`, all in
/// `file` (relative to `root`). Region `i` starts in column `i + 1`, so regions on the same
/// line are distinct spans.
fn function(root: &Path, file: &str, count: u64, regions: &[(u64, u64)]) -> Value {
    json!({
        "name": "f",
        "count": count,
        "filenames": [root.join(file).to_string_lossy()],
        "regions": regions
            .iter()
            .enumerate()
            .map(|(i, (line, hits))| json!([line, i + 1, line, 9, hits, 0, 0, 0]))
            .collect::<Vec<_>>(),
    })
}

fn export(functions: &[Value]) -> String {
    json!({"data": [{"functions": functions}]}).to_string()
}

struct Workspace {
    dir: TempDir,
}

impl Workspace {
    fn new(files: &[&str]) -> Self {
        let workspace = Self {
            dir: tempfile::tempdir().expect("test setup failed"),
        };
        for file in files {
            workspace.write(file, "fn main() {}\n");
        }
        workspace
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn write(&self, relative: &str, content: impl AsRef<[u8]>) {
        let path = self.root().join(relative);
        fs::create_dir_all(path.parent().expect("test setup failed")).expect("test setup failed");
        fs::write(path, content).expect("test setup failed");
    }

    fn write_export(&self, json: &str) {
        self.write(EXPORT_JSON, json);
    }
}

fn options() -> CoverageOptions {
    CoverageOptions::default()
}

fn displayed(commands: &[Cmd]) -> Vec<String> {
    commands.iter().map(Cmd::display).collect()
}

fn run_in(
    workspace: &Workspace,
    options: &CoverageOptions,
    fake: &mut Fake,
) -> (Result<(), Error>, String) {
    let mut out = Vec::new();
    let result = run(options, workspace.root(), fake, &mut out);
    (result, String::from_utf8(out).expect("test setup failed"))
}

#[test]
fn plan_runs_the_tests_then_writes_the_export_the_gate_reads() {
    assert_eq!(displayed(&plan(&options())), [WIPE, RUN_TESTS, WRITE_JSON]);
}

#[test]
fn plan_can_reuse_the_previous_run() {
    let reuse = CoverageOptions {
        report_only: true,
        ..options()
    };
    assert_eq!(displayed(&plan(&reuse)), [WRITE_JSON]);
}

#[test]
fn plan_adds_the_requested_reports_after_the_export() {
    let everything = CoverageOptions {
        html: true,
        open: true,
        lcov: true,
        text: true,
        ..options()
    };
    assert_eq!(
        displayed(&plan(&everything)),
        [
            WIPE,
            RUN_TESTS,
            WRITE_JSON,
            "cargo llvm-cov report --html --open",
            "cargo llvm-cov report --lcov --output-path target/llvm-cov/lcov.info",
            "cargo llvm-cov report --text --output-path target/llvm-cov/coverage.txt",
        ]
    );

    let html_only = CoverageOptions {
        html: true,
        ..options()
    };
    assert_eq!(
        displayed(&plan(&html_only))[3..],
        ["cargo llvm-cov report --html"]
    );
}

#[test]
fn preflight_passes_when_both_tools_are_there() {
    let mut fake = Fake::default();
    assert_eq!(preflight(&mut fake), Ok(()));
    assert_eq!(
        fake.captured,
        [
            "cargo llvm-cov --version",
            "rustup component list --installed"
        ]
    );
}

#[test]
fn preflight_explains_how_to_install_cargo_llvm_cov() {
    let mut cannot_spawn = Fake::default().capture_returns(Err(io::ErrorKind::NotFound.into()));
    let mut exits_nonzero = Fake::default().capture_returns(Ok(captured(false, "")));
    let error = preflight(&mut cannot_spawn).expect_err("spawn errors should be reported");
    assert!(
        error
            .to_string()
            .contains("could not check cargo-llvm-cov installation")
    );
    assert_eq!(cannot_spawn.captured.len(), 1, "stops after a spawn error");
    let missing_tool = preflight(&mut exits_nonzero)
        .expect_err("missing cargo-llvm-cov should be reported as a typed error");
    assert_eq!(missing_tool, Error::MissingCoverageTool);
    assert_eq!(missing_tool.to_string(), MISSING_TOOL);
    assert_eq!(
        exits_nonzero.captured.len(),
        1,
        "stops at the first missing tool"
    );
    assert!(MISSING_TOOL.contains("cargo install cargo-llvm-cov --locked"));
}

#[test]
fn preflight_explains_how_to_install_llvm_tools() {
    let mut fake = Fake::default()
        .capture_returns(Ok(captured(true, "cargo-llvm-cov 0.9.1")))
        .capture_returns(Ok(captured(
            true,
            "cargo-x86_64\nclippy-x86_64\nrustfmt-x86_64",
        )));
    let missing_component =
        preflight(&mut fake).expect_err("missing llvm-tools should be reported as a typed error");
    assert_eq!(missing_component, Error::MissingLlvmTools);
    assert_eq!(missing_component.to_string(), MISSING_COMPONENT);
    assert!(MISSING_COMPONENT.contains("rustup component add llvm-tools-preview"));
}

#[test]
fn preflight_reports_rustup_probe_errors_and_accepts_a_non_rustup_toolchain() {
    let tool = || Ok(captured(true, "cargo-llvm-cov 0.9.1"));
    let mut no_rustup = Fake::default()
        .capture_returns(tool())
        .capture_returns(Err(io::ErrorKind::NotFound.into()));
    let mut rustup_fails = Fake::default()
        .capture_returns(tool())
        .capture_returns(Ok(captured(false, "")));
    let error = preflight(&mut no_rustup).expect_err("rustup spawn errors should be reported");
    assert!(
        error
            .to_string()
            .contains("could not check installed rustup components")
    );
    assert_eq!(preflight(&mut rustup_fails), Ok(()));
}

#[test]
fn metric_arithmetic() {
    let metric = Metric {
        count: 10,
        covered: 7,
    };
    assert_eq!(metric.missed(), 3);
    assert!(!metric.complete());
    assert!(Metric::default().complete());
    assert_eq!(
        metric
            + Metric {
                count: 5,
                covered: 5
            },
        Metric {
            count: 15,
            covered: 12
        }
    );
    // Bad input must not underflow.
    assert_eq!(
        Metric {
            count: 1,
            covered: 2
        }
        .missed(),
        0
    );
}

#[test]
fn percent_is_truncated_so_a_gap_never_prints_as_100() {
    let percent = |count, covered| Metric { count, covered }.percent();
    assert_eq!(percent(0, 0), 100.0);
    assert_eq!(percent(8, 8), 100.0);
    assert_eq!(percent(4, 1), 25.0);
    assert_eq!(percent(100_000, 99_999), 99.99);
}

#[test]
fn parse_export_rejects_unusable_input() {
    let error = error_message(parse_export("not json"));
    assert!(
        error.starts_with("cannot parse target/llvm-cov/export.json: "),
        "{error}"
    );
    let empty =
        parse_export(r#"{"data": []}"#).expect_err("an export without coverage data should fail");
    assert_eq!(empty, Error::EmptyCoverageExport);
    assert_eq!(
        empty.to_string(),
        "target/llvm-cov/export.json contains no coverage data"
    );
}

#[test]
fn parse_export_rejects_malformed_region_records() {
    for (region, category) in [
        (
            json!([3, 2, 4, 9, 7, 0, 42]),
            serde_json::error::Category::Data,
        ),
        (
            json!([3, 2, 4, 9, 7, 0, 42, 0, 0]),
            serde_json::error::Category::Syntax,
        ),
        (
            json!([3, 2, 4, 9, 7, 0, 42, 256]),
            serde_json::error::Category::Data,
        ),
    ] {
        let record = json!({
            "count": 13,
            "filenames": ["src/lib.rs"],
            "regions": [region],
        });
        let error = parse_export(&export(&[record]))
            .expect_err("invalid region length or kind should fail parsing");
        assert!(
            matches!(&error, Error::Parse { source, .. } if source.classify() == category),
            "malformed region {region} should retain its typed deserialization error: {error}"
        );
    }
}

#[test]
fn merge_ignores_expanded_file_ids_without_shifting_region_fields() {
    let root = Path::new("/work/repo");
    let record = json!({
        "count": 13,
        "filenames": [
            root.join("crates/a/src/unused.rs").to_string_lossy(),
            root.join("crates/a/src/lib.rs").to_string_lossy(),
        ],
        "regions": [
            [3, 2, 4, 9, 7, 1, 42, 0],
            [5, 1, 5, 8, 99, 1, 0, 1],
        ],
    });
    let parsed = parse_export(&export(&[record]))
        .expect("nonzero expanded file IDs should be consumed without affecting code regions");
    let merged = merge(&parsed, root);
    assert_eq!(
        merged.len(),
        1,
        "only the code region's file should be merged"
    );
    assert_eq!(
        merged["crates/a/src/lib.rs"],
        Merged {
            spans: [((3, 2, 4, 9), 7)].into_iter().collect(),
            functions: [((3, 2), 13)].into_iter().collect(),
        },
        "the region's span, count, file ID and kind must retain their tuple positions"
    );
}

#[test]
fn merge_keeps_the_highest_count_of_each_copy_of_a_region() {
    let root = Path::new("/work/repo");
    let export = parse_export(&export(&[
        function(root, "crates/a/src/lib.rs", 0, &[(3, 0), (4, 2)]),
        function(root, "crates/a/src/lib.rs", 5, &[(3, 5)]),
    ]))
    .expect("test setup failed");
    let merged = merge(&export, root);
    let file = &merged["crates/a/src/lib.rs"];
    assert_eq!(file.spans[&(3, 1, 3, 9)], 5, "the second copy ran it");
    assert_eq!(file.spans[&(4, 2, 4, 9)], 2);
    assert_eq!(file.functions[&(3, 1)], 5, "keyed by the first region");
    assert_eq!(file.functions.len(), 1, "both copies are one function");
}

#[test]
fn merge_ignores_regions_that_are_not_code_and_files_it_cannot_place() {
    let root = Path::new("/work/repo");
    let mut expansion = function(root, "crates/a/src/lib.rs", 1, &[(7, 1)]);
    expansion["regions"][0][7] = json!(1);
    let dangling = json!({
        "name": "f", "count": 1,
        "filenames": [root.join("crates/a/src/lib.rs").to_string_lossy()],
        "regions": [[9, 1, 9, 5, 1, 4, 0, 0]],
    });
    let no_code = json!({"name": "g", "count": 1, "filenames": [], "regions": []});
    let export = parse_export(&export(&[expansion, dangling, no_code])).expect("test setup failed");
    assert!(merge(&export, root).is_empty());
}

#[test]
fn merge_keys_files_relative_to_the_root_and_keeps_outsiders_by_their_path() {
    let root = Path::new("/work/repo");
    let outside = json!({
        "name": "f", "count": 1,
        "filenames": ["/elsewhere/outside.rs"],
        "regions": [[1, 1, 1, 2, 1, 0, 0, 0]],
    });
    let export = parse_export(&export(&[
        function(root, "crates/b/src/z.rs", 1, &[(1, 1)]),
        outside,
    ]))
    .expect("test setup failed");
    let merged = merge(&export, root);
    let keys: Vec<&str> = merged.keys().map(String::as_str).collect();
    assert_eq!(keys, ["/elsewhere/outside.rs", "crates/b/src/z.rs"]);
}

#[test]
fn slashed_normalizes_separators() {
    assert_eq!(slashed(Path::new("a\\b\\c.rs")), "a/b/c.rs");
    assert_eq!(slashed(Path::new("a/b/c.rs")), "a/b/c.rs");
}

#[test]
fn coverage_of_counts_lines_regions_and_functions() {
    let root = Path::new("/work/repo");
    let export = parse_export(&export(&[
        function(root, "src/a.rs", 2, &[(1, 2), (2, 0)]),
        function(root, "src/a.rs", 0, &[(2, 0)]),
    ]))
    .expect("test setup failed");
    let merged = merge(&export, root);
    let source = "let a = 1;\n    let b = 2;\n";
    let file = coverage_of("src/a.rs", &merged["src/a.rs"], source);

    assert_eq!(
        file.lines,
        Metric {
            count: 2,
            covered: 1
        }
    );
    assert_eq!(
        file.regions,
        Metric {
            count: 3,
            covered: 1
        }
    );
    assert_eq!(
        file.functions,
        Metric {
            count: 2,
            covered: 1
        }
    );
    assert!(!file.complete());
    assert_eq!(file.missed.len(), 2, "two regions on line 2 never ran");
    assert_eq!(file.missed[0].column, 1);
    assert_eq!(file.missed[0].text, "let b = 2;");
}

#[test]
fn a_line_is_covered_when_any_region_starting_on_it_ran() {
    let root = Path::new("/work/repo");
    let export = parse_export(&export(&[function(
        root,
        "src/a.rs",
        1,
        &[(1, 0), (1, 0), (1, 4)],
    )]))
    .expect("test setup failed");
    let merged = merge(&export, root);
    let file = coverage_of("src/a.rs", &merged["src/a.rs"], "x");
    assert_eq!(
        file.lines,
        Metric {
            count: 1,
            covered: 1
        }
    );
    assert_eq!(file.missed.len(), 2, "two regions never ran");
}

#[test]
fn snippets_are_trimmed_shortened_and_empty_past_the_end() {
    assert_eq!(snippet("  let x = 1;  \n", 1), "let x = 1;");
    let long = "y".repeat(150);
    let shown = snippet(&long, 1);
    assert_eq!(shown.chars().count(), 100);
    assert!(shown.ends_with("..."));
    assert_eq!(snippet("only line", 9), "");
    assert_eq!(
        snippet("only line", 0),
        "only line",
        "line 0 reads the first line"
    );
}

#[test]
fn product_sources_are_rs_files_under_src_outside_tests_examples_and_benches() {
    let yes = [
        "crates/a/src/lib.rs",
        "xtask/src/main.rs",
        "crates/a/src/contests.rs",
    ];
    let no = [
        "crates/a/src/config/tests.rs",
        "crates/a/src/router_tests.rs",
        "crates/a/src/router-tests.rs",
        "crates/a/build.rs",
        "crates/a/src/data.json",
        "crates/a/tests/it.rs",
        "crates/a/src/tests/helper.rs",
        "crates/a/examples/demo/src/main.rs",
        "crates/a/benches/speed.rs",
        "src",
    ];
    for path in yes {
        assert!(is_product_source(Path::new(path)), "{path}");
    }
    for path in no {
        assert!(!is_product_source(Path::new(path)), "{path}");
    }
}

#[test]
fn target_and_hidden_directories_are_skipped() {
    assert!(is_skipped_dir("target"));
    assert!(is_skipped_dir(".git"));
    assert!(!is_skipped_dir("crates"));
}

#[test]
fn find_sources_walks_the_tree_and_skips_build_output() {
    let workspace = Workspace::new(&[
        "crates/b/src/z.rs",
        "crates/a/src/deep/er/y.rs",
        "crates/a/src/main.rs",
        "crates/a/src/config/tests.rs",
        "crates/a/tests/it.rs",
        "target/debug/build/gen/src/out.rs",
        ".git/src/hook.rs",
        "README.md",
    ]);
    workspace.write("crates/a/src/lib.rs", "pub mod deep;\n");
    assert_eq!(
        find_sources(workspace.root())
            .expect("test setup failed")
            .into_keys()
            .collect::<Vec<_>>(),
        [
            "crates/a/src/deep/er/y.rs",
            "crates/a/src/main.rs",
            "crates/b/src/z.rs"
        ]
    );
}

#[test]
fn files_that_only_declare_modules_have_no_code_to_cover() {
    let declarations = "\
//! Crate docs.
pub mod a;
mod b;
pub(crate) mod c;
use d::e;
pub use f::g;
#[cfg(test)]
mod tests;
";
    assert!(only_declarations(declarations));
    assert!(only_declarations(""));
    assert!(only_declarations(
        "#[cfg(test)]\nextern crate self as ai_router;\n"
    ));

    for code in [
        "fn main() {}",
        "mod inline {\n}",
        "use a::{\n    b,\n};",
        "pub mod a;\nfn f() {}",
    ] {
        assert!(!only_declarations(code), "{code}");
    }
}

#[test]
fn find_sources_leaves_out_files_that_only_declare_modules() {
    let workspace = Workspace::new(&["crates/a/src/lib.rs", "crates/a/src/code.rs"]);
    workspace.write("crates/a/src/lib.rs", "pub mod code;\n");
    assert_eq!(
        find_sources(workspace.root())
            .expect("test setup failed")
            .into_keys()
            .collect::<Vec<_>>(),
        ["crates/a/src/code.rs"],
        "a file that only declares modules has no code to cover"
    );
}

#[test]
fn find_sources_fails_for_a_missing_root_naming_it() {
    let workspace = Workspace::new(&[]);
    let missing = workspace.root().join("does-not-exist");
    let error = find_sources(&missing).expect_err("a missing root should fail the listing");
    assert!(
        error
            .to_string()
            .starts_with(&format!("cannot list {}: ", missing.display())),
        "the error should name the directory that cannot be listed: {error}"
    );
    assert!(
        std::error::Error::source(&error).is_some(),
        "the io::Error should be kept as the source"
    );
}

#[test]
fn run_passes_when_every_region_ran_and_every_source_is_reported() {
    let workspace = Workspace::new(&["crates/a/src/lib.rs", "crates/a/src/b.rs"]);
    workspace.write_export(&export(&[
        function(workspace.root(), "crates/a/src/lib.rs", 3, &[(1, 3)]),
        function(workspace.root(), "crates/a/src/b.rs", 1, &[(1, 1)]),
    ]));
    let mut fake = Fake::default();

    let (result, out) = run_in(&workspace, &options(), &mut fake);

    assert_eq!(result, Ok(()));
    assert_eq!(fake.ran, [WIPE, RUN_TESTS, WRITE_JSON]);
    assert!(out.contains("coverage over 2 source files"), "{out}");
    for line in ["lines", "regions", "functions"] {
        assert!(
            out.contains(&format!("{line:<10}{:>7.2}%  (2 of 2)", 100.0)),
            "{out}"
        );
    }
    assert!(!out.contains("below 100%") && !out.contains("not in the coverage report"));
}

#[test]
fn run_fails_naming_each_file_and_listing_its_uncovered_regions() {
    let workspace = Workspace::new(&["crates/a/src/lib.rs", "crates/a/src/b.rs"]);
    workspace.write(
        "crates/a/src/b.rs",
        "fn b() {\n    if false {\n        panic!();\n    }\n}\n",
    );
    workspace.write_export(&export(&[
        function(workspace.root(), "crates/a/src/lib.rs", 1, &[(1, 1)]),
        function(workspace.root(), "crates/a/src/b.rs", 1, &[(1, 1), (3, 0)]),
    ]));

    let (result, out) = run_in(&workspace, &options(), &mut Fake::default());

    assert_eq!(
        result,
        Err(Error::CoverageIncomplete {
            below_files: 1,
            missing_sources: 0,
        })
    );
    assert_eq!(
        result
            .expect_err("an incomplete coverage verdict should fail")
            .to_string(),
        "coverage is not 100%: 1 file(s) below it, 0 source file(s) missing from the report"
    );
    assert!(out.contains("below 100%: crates/a/src/b.rs"), "{out}");
    assert!(out.contains("regions   1 missed of 2 (50.00%)"), "{out}");
    assert!(out.contains("    3:2  panic!();"), "{out}");
    assert!(!out.contains("below 100%: crates/a/src/lib.rs"), "{out}");
}

#[test]
fn run_fails_for_a_source_file_that_is_absent_from_the_report() {
    let workspace = Workspace::new(&["crates/a/src/lib.rs", "crates/a/src/b.rs"]);
    workspace.write_export(&export(&[function(
        workspace.root(),
        "crates/a/src/lib.rs",
        1,
        &[(1, 1)],
    )]));

    let (result, out) = run_in(&workspace, &options(), &mut Fake::default());

    assert_eq!(
        result,
        Err(Error::CoverageIncomplete {
            below_files: 0,
            missing_sources: 1,
        })
    );
    assert_eq!(
        result
            .expect_err("a missing source file should fail the coverage verdict")
            .to_string(),
        "coverage is not 100%: 0 file(s) below it, 1 source file(s) missing from the report"
    );
    assert!(out.contains("not in the coverage report"), "{out}");
    assert!(out.contains("  crates/a/src/b.rs"), "{out}");
}

#[test]
fn run_announces_the_reports_it_was_asked_for() {
    let workspace = Workspace::new(&[]);
    workspace.write_export(&export(&[]));
    let all = CoverageOptions {
        report_only: true,
        html: true,
        lcov: true,
        text: true,
        ..options()
    };

    let (result, out) = run_in(&workspace, &all, &mut Fake::default());

    assert_eq!(result, Ok(()));
    for path in [HTML_INDEX, LCOV, TEXT] {
        assert!(out.contains(&format!("report written: {path}")), "{out}");
    }

    let (_, quiet) = run_in(&workspace, &options(), &mut Fake::default());
    assert!(!quiet.contains("report written"), "{quiet}");
}

#[test]
fn run_stops_before_the_gate_when_a_command_fails() {
    let workspace = Workspace::new(&["crates/a/src/lib.rs"]);
    workspace.write_export(&export(&[]));
    let mut fake = Fake::default().run_returns(Ok(true)).run_returns(Ok(false));

    let (result, _) = run_in(&workspace, &options(), &mut fake);

    assert_eq!(
        result,
        Err(Error::CommandFailed {
            command: RUN_TESTS.into(),
        })
    );
    assert_eq!(fake.ran, [WIPE, RUN_TESTS]);
}

#[test]
fn run_does_not_start_without_the_tools() {
    let workspace = Workspace::new(&[]);
    let mut fake = Fake::default().capture_returns(Ok(captured(false, "")));

    let (result, out) = run_in(&workspace, &options(), &mut fake);

    assert_eq!(result, Err(Error::MissingCoverageTool));
    assert_eq!(
        result
            .expect_err("missing cargo-llvm-cov should fail the coverage run")
            .to_string(),
        MISSING_TOOL
    );
    assert!(fake.ran.is_empty());
    assert_eq!(out, "");
}

#[test]
fn run_creates_the_report_directory_before_cargo_llvm_cov_needs_it() {
    let workspace = Workspace::new(&[]);
    let (result, _) = run_in(&workspace, &options(), &mut Fake::default());
    let error = result
        .expect_err("run should reach the missing export after creating its report directory");
    assert!(
        error
            .to_string()
            .contains("cannot read target/llvm-cov/export.json"),
        "expected the missing export to stop the run, got {error}"
    );
    assert!(workspace.root().join(REPORT_DIR).is_dir());
}

#[test]
fn run_reports_a_report_directory_that_cannot_be_created() {
    let workspace = Workspace::new(&[]);
    // `target` is a file, so nothing can be created below it.
    workspace.write("target", "not a directory");
    let mut fake = Fake::default();

    let (result, _) = run_in(&workspace, &options(), &mut fake);

    let message = error_message(result);
    assert!(
        message.starts_with("cannot create target/llvm-cov: "),
        "{message}"
    );
    assert!(fake.ran.is_empty());
}

#[test]
fn run_reports_a_missing_or_broken_export() {
    let workspace = Workspace::new(&[]);
    let (result, _) = run_in(&workspace, &options(), &mut Fake::default());
    let message = error_message(result);
    assert!(
        message.starts_with("cannot read target/llvm-cov/export.json: "),
        "{message}"
    );

    workspace.write_export("{");
    let (broken, _) = run_in(&workspace, &options(), &mut Fake::default());
    assert!(error_message(broken).starts_with("cannot parse "));
}

#[test]
fn a_failing_check_names_the_cause_for_each_problem() {
    let file = FileCoverage {
        path: "src/a.rs".into(),
        lines: Metric {
            count: 2,
            covered: 1,
        },
        regions: Metric {
            count: 2,
            covered: 2,
        },
        functions: Metric {
            count: 1,
            covered: 1,
        },
        missed: vec![Missed {
            line: 2,
            column: 5,
            text: "b()".into(),
        }],
    };
    let verdict = verify(vec![file], vec!["src/gone.rs".into()]);
    assert_eq!(verdict.problems(), 2);
    let lines = verdict.render();
    assert!(
        lines.contains(&"below 100%: src/a.rs".to_owned()),
        "{lines:?}"
    );
    assert!(lines.contains(&"    2:5  b()".to_owned()), "{lines:?}");
    assert!(
        lines.contains(&"not in the coverage report (never compiled, or excluded):".to_owned()),
        "{lines:?}"
    );
    assert!(lines.contains(&"  src/gone.rs".to_owned()), "{lines:?}");
}

#[test]
fn verdict_summary_reports_incomplete_and_missing_file_counts() {
    let verdict = verify(
        vec![FileCoverage {
            path: "src/a.rs".into(),
            lines: Metric {
                count: 1,
                covered: 0,
            },
            regions: Metric::default(),
            functions: Metric::default(),
            missed: vec![],
        }],
        vec!["src/gone.rs".into()],
    );

    assert_eq!(
        verdict.summary(),
        "coverage is not 100%: 1 file(s) below it, 1 source file(s) missing from the report"
    );
}

/// A symlink whose target was deleted, so its metadata cannot be read.
#[cfg(unix)]
fn dangling_link(workspace: &Workspace, relative: &str) {
    std::os::unix::fs::symlink(
        workspace.root().join("deleted.rs"),
        workspace.root().join(relative),
    )
    .expect("test setup failed");
}

#[cfg(unix)]
#[test]
fn find_sources_fails_for_a_dangling_symlink() {
    let workspace = Workspace::new(&["crates/a/src/lib.rs"]);
    dangling_link(&workspace, "crates/a/src/gone.rs");
    assert!(
        find_sources(workspace.root()).is_err(),
        "a dangling symlink should fail the source listing"
    );
}

#[test]
fn find_sources_fails_for_a_source_file_that_is_not_utf8() {
    let workspace = Workspace::new(&["crates/a/src/lib.rs"]);
    workspace.write("crates/a/src/bytes.rs", b"\xff\xfe");
    assert!(
        find_sources(workspace.root()).is_err(),
        "a product source file that cannot be read should fail the source listing"
    );
}

#[test]
fn find_sources_never_reads_files_outside_the_product_sources() {
    let workspace = Workspace::new(&["crates/a/src/lib.rs"]);
    workspace.write("crates/a/build.rs", b"\xff\xfe");
    workspace.write("crates/a/tests/it.rs", b"\xff\xfe");
    assert_eq!(
        find_sources(workspace.root())
            .expect("test setup failed")
            .into_keys()
            .collect::<Vec<_>>(),
        ["crates/a/src/lib.rs"],
        "files that are not product sources should not be read"
    );
}

#[cfg(unix)]
#[test]
fn run_reports_a_source_tree_it_cannot_list() {
    let workspace = Workspace::new(&["crates/a/src/lib.rs"]);
    dangling_link(&workspace, "crates/a/src/gone.rs");
    workspace.write_export(&export(&[]));
    let (result, _) = run_in(&workspace, &options(), &mut Fake::default());
    let message = error_message(result);
    let gone = workspace.root().join("crates/a/src/gone.rs");
    assert!(
        message.starts_with(&format!("cannot inspect {}: ", gone.display())),
        "an unreadable source entry should be reported by its path: {message}"
    );
}

#[test]
fn run_reports_a_source_file_it_cannot_read() {
    let workspace = Workspace::new(&["crates/a/src/lib.rs"]);
    workspace.write("crates/a/src/bytes.rs", b"\xff\xfe");
    workspace.write_export(&export(&[]));
    let (result, _) = run_in(&workspace, &options(), &mut Fake::default());
    let message = error_message(result);
    let bytes = workspace.root().join("crates/a/src/bytes.rs");
    assert!(
        message.starts_with(&format!("cannot read {}: ", bytes.display())),
        "an unreadable source file should be reported by its path: {message}"
    );
}

#[test]
fn run_reports_output_that_closes_while_printing_the_verdict() {
    let workspace = Workspace::new(&["crates/a/src/lib.rs"]);
    workspace.write_export(&export(&[function(
        workspace.root(),
        "crates/a/src/lib.rs",
        1,
        &[(1, 1)],
    )]));
    let (result, full) = run_in(&workspace, &options(), &mut Fake::default());
    assert_eq!(result, Ok(()), "setup: the run should pass with all output");

    let verdict_at = full
        .find("coverage over")
        .expect("the verdict should be printed");
    let mut out = FailAfter::new(verdict_at);
    let closed = run(&options(), workspace.root(), &mut Fake::default(), &mut out);
    assert_eq!(
        closed
            .expect_err("a closed output should fail the run")
            .kind(),
        Some(io::ErrorKind::BrokenPipe),
        "the failure should be the output error from the verdict"
    );
}

#[test]
fn run_reports_output_that_closes_while_announcing_a_report() {
    let workspace = Workspace::new(&[]);
    workspace.write_export(&export(&[]));
    let html = CoverageOptions {
        report_only: true,
        html: true,
        ..options()
    };
    let (result, full) = run_in(&workspace, &html, &mut Fake::default());
    assert_eq!(result, Ok(()), "setup: the run should pass with all output");

    let announced_at = full
        .find("report written:")
        .expect("the report should be announced");
    let mut out = FailAfter::new(announced_at);
    let closed = run(&html, workspace.root(), &mut Fake::default(), &mut out);
    assert_eq!(
        closed
            .expect_err("a closed output should fail the run")
            .kind(),
        Some(io::ErrorKind::BrokenPipe),
        "the failure should be the output error from the report announcement"
    );
}
