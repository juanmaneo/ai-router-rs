//! `release`, `publish`, `install-hooks` and their argument parsing, through a fake runner and
//! temporary workspaces. Nothing here touches git, cargo or crates.io.

use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Duration;

use tempfile::TempDir;
use xtask::cli::{CoverageOptions, Task, parse};
use xtask::coverage;
use xtask::{Cmd, Error, execute};

use crate::unit_support::{FailAfter, Fake, captured, failed_with_stderr};

const CHANGELOG: &str =
    "# Changelog\n\n## [Unreleased]\n\n- Added things\n\n## [0.1.0] - 2026-01-01\n\n- First\n";

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(ToString::to_string).collect()
}

fn exec(list: &[&str], root: &Path, fake: &mut Fake) -> (u8, String, String) {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = execute(&args(list), root, fake, &mut out, &mut err);
    (
        code,
        String::from_utf8(out).expect("test setup failed"),
        String::from_utf8(err).expect("test setup failed"),
    )
}

fn exec_with_writer(
    list: &[&str],
    root: &Path,
    fake: &mut Fake,
    out: &mut dyn Write,
) -> (u8, String) {
    let mut err = Vec::new();
    let code = execute(&args(list), root, fake, out, &mut err);
    (code, String::from_utf8(err).expect("test setup failed"))
}

fn release_before_commit(subjects: &str) -> Fake {
    let mut fake = release_fake(subjects);
    for _ in 0..7 {
        fake = fake.run_returns(Ok(true));
    }
    fake
}

fn release_output_before_final_message() -> usize {
    let before_coverage = [
        Cmd::cargo(&["update", "--workspace"]),
        Cmd::cargo(&["fmt", "--all", "--", "--check"]),
        Cmd::cargo(&[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ]),
    ];
    let after_coverage = [Cmd::cargo(&[
        "publish",
        "--workspace",
        "--dry-run",
        "--allow-dirty",
    ])];
    let coverage_plan = coverage::plan(&CoverageOptions::default());
    let announcements = before_coverage
        .iter()
        .chain(coverage_plan.iter())
        .chain(after_coverage.iter())
        .map(|cmd| format!("xtask: {}\n", cmd.display()).len())
        .sum::<usize>();
    let rendered = coverage::verify(vec![], vec![])
        .render()
        .iter()
        .map(|line| line.len() + 1)
        .sum::<usize>();
    announcements + rendered
}

fn publish_output_before_final_message() -> usize {
    let mut output = 0;
    for (index, name) in ["ai-router-shared", "ai-router-model", "ai-router-rs"]
        .iter()
        .enumerate()
    {
        let command = Cmd::cargo(&["publish", "-p", name]);
        output += format!("xtask: {}\n", command.display()).len();
        if index < 2 {
            output += "xtask: 60 s before the next crate\n".len();
        }
    }
    output
}

fn workspace(version: &str, changelog: &str) -> TempDir {
    let dir = tempfile::tempdir().expect("test setup failed");
    let manifest = format!(
        "[workspace]\nmembers = []\n\n[workspace.package]\nversion = \"{version}\"\n\n[workspace.dependencies]\nai-router-shared = {{ version = \"{version}\", path = \"crates/router-shared\" }}\n"
    );
    fs::write(dir.path().join("Cargo.toml"), manifest).expect("test setup failed");
    fs::write(dir.path().join("CHANGELOG.md"), changelog).expect("test setup failed");
    let report = dir.path().join(coverage::REPORT_DIR);
    fs::create_dir_all(&report).expect("test setup failed");
    fs::write(
        dir.path().join(coverage::EXPORT_JSON),
        r#"{"data":[{"functions":[]}]}"#,
    )
    .expect("test setup failed");
    dir
}

/// Answers the captures `release` makes before it writes anything: a clean tree, no tag, the
/// commit subjects since the last tag, and today's date.
fn release_fake(subjects: &str) -> Fake {
    Fake::default()
        .capture_returns(Ok(captured(true, "")))
        .capture_returns(Ok(captured(true, "")))
        .capture_returns(Ok(captured(true, subjects)))
        .capture_returns(Ok(captured(true, "2026-12-04\n")))
}

/// Answers the captures `publish` makes before it publishes: HEAD tagged, clean tree.
fn publish_fake(tags_at_head: &str) -> Fake {
    Fake::default()
        .capture_returns(Ok(captured(true, tags_at_head)))
        .capture_returns(Ok(captured(true, "")))
}

fn text(path: &Path, name: &str) -> String {
    fs::read_to_string(path.join(name)).expect("test setup failed")
}

#[test]
fn release_bumps_versions_rolls_the_changelog_and_commits_and_tags_without_pushing() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = release_fake("- Commit\n");
    let (code, out, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");

    let manifest = text(root.path(), "Cargo.toml");
    assert!(manifest.contains("version = \"0.2.0\""));
    assert!(manifest.contains("ai-router-shared = { version = \"0.2.0\", path"));
    let changelog = text(root.path(), "CHANGELOG.md");
    assert!(changelog.contains("## [Unreleased]\n\n## [0.2.0] - 2026-12-04\n\n- Added things"));
    assert!(changelog.contains("## [0.1.0] - 2026-01-01"));

    assert!(fake.ran.iter().any(|c| c == "cargo update --workspace"));
    assert!(
        fake.ran
            .iter()
            .any(|c| c.starts_with("git commit -q -a -m Release 0.2.0"))
    );
    assert!(
        fake.ran
            .iter()
            .any(|c| c.starts_with("git tag -a --cleanup=verbatim v0.2.0"))
    );
    assert!(out.contains("nothing pushed"));
    assert!(
        !fake
            .ran
            .iter()
            .chain(fake.captured.iter())
            .any(|c| c.contains("push"))
    );
}

#[test]
fn release_keeps_a_manifest_without_a_trailing_newline_without_one() {
    let root = workspace("0.1.0", CHANGELOG);
    let manifest = fs::read_to_string(root.path().join("Cargo.toml")).expect("test setup failed");
    fs::write(
        root.path().join("Cargo.toml"),
        manifest.trim_end_matches('\n'),
    )
    .expect("test setup failed");
    let mut fake = release_fake("- Commit\n");
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!((code, err.as_str()), (0, ""));
    let bumped = text(root.path(), "Cargo.toml");
    assert!(bumped.contains("version = \"0.2.0\""));
    assert!(!bumped.ends_with('\n'));
}

#[test]
fn release_uses_the_commit_subjects_when_the_unreleased_section_is_empty() {
    let root = workspace("0.1.0", "## [Unreleased]\n\n## [0.1.0] - 2026-01-01\n");
    let mut fake = release_fake("- Generated\n");
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!((code, err.as_str()), (0, ""));
    assert!(text(root.path(), "CHANGELOG.md").contains("## [0.2.0] - 2026-12-04\n\n- Generated"));
}

#[test]
fn release_refuses_an_empty_changelog_without_commits() {
    let root = workspace("0.1.0", "## [Unreleased]\n\n## [0.1.0] - 2026-01-01\n");
    let mut fake = release_fake("");
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("nothing to release"), "{err}");
}

#[test]
fn release_refuses_a_changelog_without_an_unreleased_section() {
    let root = workspace("0.1.0", "# Changelog\n");
    let mut fake = release_fake("- Commit\n");
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("[Unreleased]"), "{err}");
}

#[test]
fn release_refuses_a_dirty_working_tree() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = Fake::default().capture_returns(Ok(captured(true, " M Cargo.toml\n")));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("the working tree has changes"), "{err}");
    assert!(fake.ran.is_empty());
}

#[test]
fn release_refuses_an_existing_tag() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = Fake::default()
        .capture_returns(Ok(captured(true, "")))
        .capture_returns(Ok(captured(true, "v0.2.0\n")));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("tag v0.2.0 already exists"), "{err}");
}

#[test]
fn release_refuses_a_version_that_is_not_newer() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = release_fake("- Commit\n");
    let (code, _, err) = exec(&["release", "0.1.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(
        err.contains("0.1.0 does not come after the current version 0.1.0"),
        "{err}"
    );
}

#[test]
fn release_rejects_a_malformed_version_as_a_usage_error() {
    let root = workspace("0.1.0", CHANGELOG);
    for version in ["", "1", "1.2", "1.2.3.4", "x.2.3", "1.x.3"] {
        let mut fake = Fake::default();
        let (code, _, err) = exec(&["release", version], root.path(), &mut fake);
        assert_eq!(code, 2);
        assert!(
            err.contains(&format!("invalid version {version:?}")),
            "{err}"
        );
    }
}

#[test]
fn release_refuses_a_manifest_without_a_workspace_version() {
    let root = workspace("0.1.0", CHANGELOG);
    fs::write(
        root.path().join("Cargo.toml"),
        "[package]\nversion = \"0.1.0\"\n",
    )
    .expect("test setup failed");
    let mut fake = Fake::default()
        .capture_returns(Ok(captured(true, "")))
        .capture_returns(Ok(captured(true, "")));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("no version in [workspace.package]"), "{err}");
}

#[test]
fn release_refuses_an_invalid_current_version() {
    let root = workspace("0.1.x", CHANGELOG);
    let mut fake = Fake::default()
        .capture_returns(Ok(captured(true, "")))
        .capture_returns(Ok(captured(true, "")));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(
        err.contains("invalid current workspace version \"0.1.x\""),
        "{err}"
    );
}

#[test]
fn release_reports_a_git_command_that_fails() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = Fake::default().capture_returns(Ok(captured(false, "")));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("`git status --porcelain` failed"), "{err}");
}

#[test]
fn release_reports_a_git_command_that_cannot_start() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = Fake::default().capture_returns(Err(io::Error::from(io::ErrorKind::NotFound)));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(
        err.contains("could not run `git status --porcelain`"),
        "{err}"
    );
}

#[test]
fn release_reports_a_missing_changelog() {
    let root = workspace("0.1.0", CHANGELOG);
    fs::remove_file(root.path().join("CHANGELOG.md")).expect("test setup failed");
    let mut fake = release_fake("- Commit\n");
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("cannot read"), "{err}");
}

#[test]
fn release_reports_a_manifest_that_cannot_be_read() {
    let root = workspace("0.1.0", CHANGELOG);
    fs::remove_file(root.path().join("Cargo.toml")).expect("test setup failed");
    let mut fake = release_fake("- Commit\n");
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("cannot read"), "{err}");
}

#[test]
fn release_reports_tag_log_and_date_probe_spawn_failures() {
    let root = workspace("0.1.0", CHANGELOG);
    for failed_at in 1..=3 {
        let mut fake = Fake::default().capture_returns(Ok(captured(true, "")));
        for _ in 1..failed_at {
            fake = fake.capture_returns(Ok(captured(true, "")));
        }
        fake = fake.capture_returns(Err(io::Error::from(io::ErrorKind::NotFound)));
        let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
        assert_eq!(code, 1);
        assert!(err.contains("could not run `"), "{err}");
    }
}

#[test]
fn release_reports_a_changelog_that_cannot_be_written() {
    let root = workspace("0.1.0", CHANGELOG);
    let changelog_path = root.path().join("CHANGELOG.md");
    let mut permissions = fs::metadata(&changelog_path)
        .expect("test setup failed")
        .permissions();
    permissions.set_readonly(true);
    fs::set_permissions(&changelog_path, permissions).expect("test setup failed");
    let mut fake = release_fake("- Commit\n");
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("cannot write"), "{err}");
}

#[test]
fn release_reports_a_manifest_that_cannot_be_written() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut permissions = fs::metadata(root.path().join("Cargo.toml"))
        .expect("test setup failed")
        .permissions();
    permissions.set_readonly(true);
    fs::set_permissions(root.path().join("Cargo.toml"), permissions).expect("test setup failed");
    let mut fake = release_fake("- Commit\n");
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("cannot write"), "{err}");
}

#[test]
fn release_reports_commit_and_tag_failures() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut commit_fake = release_before_commit("- Commit\n").run_returns(Ok(false));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut commit_fake);
    assert_eq!(code, 1);
    assert!(err.contains("`git commit -q -a -m"), "{err}");

    let tag_root = workspace("0.1.0", CHANGELOG);
    let mut tag_fake = release_before_commit("- Commit\n")
        .run_returns(Ok(true))
        .run_returns(Ok(false));
    let (tag_code, _, tag_err) = exec(&["release", "0.2.0"], tag_root.path(), &mut tag_fake);
    assert_eq!(tag_code, 1);
    assert!(
        tag_err.contains("`git tag -a --cleanup=verbatim v0.2.0"),
        "{tag_err}"
    );
}

#[test]
fn release_reports_a_failed_final_output_write() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = release_before_commit("- Commit\n")
        .run_returns(Ok(true))
        .run_returns(Ok(true));
    let mut out = FailAfter::new(release_output_before_final_message());
    let (code, err) = exec_with_writer(&["release", "0.2.0"], root.path(), &mut fake, &mut out);
    assert_eq!(code, 1);
    assert!(err.contains("cannot write task output"), "{err}");
}

#[test]
fn release_stops_when_a_check_fails_after_the_files_are_written() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = release_fake("- Commit\n").run_returns(Ok(false));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("release validation failed"), "{err}");
    assert!(err.contains("`cargo update --workspace` failed"), "{err}");
    assert!(!fake.ran.iter().any(|c| c.starts_with("git commit")));
}

#[test]
fn release_stops_on_a_failing_check_command() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = release_fake("- Commit\n");
    fake = fake.run_returns(Ok(true)).run_returns(Ok(false));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("`cargo fmt --all -- --check` failed"), "{err}");
}

#[test]
fn release_reports_a_missing_coverage_tool_after_the_version_files_are_written() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = release_fake("- Commit\n").capture_returns(Ok(captured(false, "")));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("release validation failed"), "{err}");
    assert!(err.contains("cargo-llvm-cov is not installed"), "{err}");
    assert!(
        !fake
            .ran
            .iter()
            .any(|command| command.starts_with("git commit"))
    );
}

#[test]
fn release_reports_a_check_command_that_cannot_start() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake =
        release_fake("- Commit\n").run_returns(Err(io::Error::from(io::ErrorKind::NotFound)));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(
        err.contains("could not run `cargo update --workspace`"),
        "{err}"
    );
}

#[test]
fn release_stops_at_whichever_check_step_fails() {
    for failed_at in 0..7 {
        let root = workspace("0.1.0", CHANGELOG);
        let mut fake = release_fake("- Commit\n");
        for _ in 0..failed_at {
            fake = fake.run_returns(Ok(true));
        }
        fake = fake.run_returns(Ok(false));
        let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
        assert_eq!(code, 1, "step {failed_at}");
        assert!(err.contains("release validation failed"), "{err}");
        assert!(!fake.ran.iter().any(|c| c.starts_with("git commit")));
    }
}

#[test]
fn release_reports_a_coverage_probe_that_cannot_start() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake =
        release_fake("- Commit\n").capture_returns(Err(io::Error::from(io::ErrorKind::NotFound)));
    let (code, _, err) = exec(&["release", "0.2.0"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(
        err.contains("could not check cargo-llvm-cov installation"),
        "{err}"
    );
}

#[test]
fn release_reports_a_failed_step_announcement_write() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = release_fake("- Commit\n");
    let mut out = FailAfter::new(0);
    let (code, err) = exec_with_writer(&["release", "0.2.0"], root.path(), &mut fake, &mut out);
    assert_eq!(code, 1);
    assert!(err.contains("cannot write task output"), "{err}");
}

#[test]
fn publish_publishes_the_crates_in_dependency_order_one_minute_apart() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = publish_fake("v0.1.0\n");
    let (code, out, err) = exec(&["publish"], root.path(), &mut fake);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    assert_eq!(
        fake.captured[2..],
        [
            "cargo publish -p ai-router-shared",
            "cargo publish -p ai-router-model",
            "cargo publish -p ai-router-rs",
        ]
    );
    assert_eq!(
        fake.paused,
        vec![Duration::from_secs(60), Duration::from_secs(60)]
    );
    assert!(
        out.contains("every crate of v0.1.0 is on crates.io"),
        "{out}"
    );
    assert!(out.contains("xtask: 60 s before the next crate"));
    assert!(!fake.captured.iter().any(|c| c.contains("push")));
}

#[test]
fn publish_skips_versions_already_on_crates_io() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = publish_fake("v0.1.0\n").capture_returns(Ok(failed_with_stderr(
        "error: crate version `0.1.0` already exists",
    )));
    let (code, out, _) = exec(&["publish"], root.path(), &mut fake);
    assert_eq!(code, 0);
    assert!(
        out.contains("ai-router-shared 0.1.0: already on crates.io"),
        "{out}"
    );
}

#[test]
fn publish_retries_rate_limits_then_succeeds() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = publish_fake("v0.1.0\n").capture_returns(Ok(failed_with_stderr(
        "error: failed to publish: status 429 Too Many Requests",
    )));
    let (code, out, _) = exec(&["publish"], root.path(), &mut fake);
    assert_eq!(code, 0);
    assert!(out.contains("retry 1/15"), "{out}");
    assert!(
        out.contains("xtask: cargo publish -p ai-router-shared"),
        "{out}"
    );
    assert_eq!(fake.paused.len(), 3);
}

#[test]
fn publish_gives_up_after_fifteen_rate_limit_retries() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = publish_fake("v0.1.0\n");
    for _ in 0..16 {
        fake = fake.capture_returns(Ok(failed_with_stderr("status 429 Too Many Requests")));
    }
    let (code, _, err) = exec(&["publish"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(
        err.contains("crates.io still refuses it (rate limit) after 15 retries"),
        "{err}"
    );
    assert_eq!(fake.captured.len(), 2 + 16);
}

#[test]
fn publish_stops_on_any_other_failure_and_prints_its_stderr() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake =
        publish_fake("v0.1.0\n").capture_returns(Ok(failed_with_stderr("error: invalid manifest")));
    let (code, out, err) = exec(&["publish"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(
        out.contains("xtask: cargo publish -p ai-router-shared"),
        "{out}"
    );
    assert!(err.contains("error: invalid manifest"), "{err}");
    assert!(
        err.contains("`cargo publish -p ai-router-shared` failed"),
        "{err}"
    );
    assert_eq!(fake.captured.len(), 3);
}

#[test]
fn publish_requires_head_to_be_tagged() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = publish_fake("v0.0.9\n");
    let (code, _, err) = exec(&["publish"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(
        err.contains("HEAD is not tagged v0.1.0: make the release with"),
        "{err}"
    );
}

#[test]
fn publish_refuses_a_dirty_working_tree() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = Fake::default()
        .capture_returns(Ok(captured(true, "v0.1.0\n")))
        .capture_returns(Ok(captured(true, "?? new\n")));
    let (code, _, err) = exec(&["publish"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("the working tree has changes"), "{err}");
    assert!(!fake.captured.iter().any(|c| c.starts_with("cargo publish")));
}

#[test]
fn publish_refuses_a_manifest_without_a_workspace_version() {
    let root = workspace("0.1.0", CHANGELOG);
    fs::write(
        root.path().join("Cargo.toml"),
        "[package]\nversion = \"0.1.0\"\n",
    )
    .expect("test setup failed");
    let mut fake = Fake::default();
    let (code, _, err) = exec(&["publish"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("no version in [workspace.package]"), "{err}");
}

#[test]
fn publish_reports_a_manifest_that_cannot_be_read() {
    let root = workspace("0.1.0", CHANGELOG);
    fs::remove_file(root.path().join("Cargo.toml")).expect("test setup failed");
    let mut fake = Fake::default();
    let (code, _, err) = exec(&["publish"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("cannot read"), "{err}");
}

#[test]
fn publish_reports_tag_and_status_probe_spawn_failures() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut tag_fake =
        Fake::default().capture_returns(Err(io::Error::from(io::ErrorKind::NotFound)));
    let (code, _, err) = exec(&["publish"], root.path(), &mut tag_fake);
    assert_eq!(code, 1);
    assert!(
        err.contains("could not run `git tag --points-at HEAD`"),
        "{err}"
    );

    let mut status_fake = Fake::default()
        .capture_returns(Ok(captured(true, "v0.1.0\n")))
        .capture_returns(Err(io::Error::from(io::ErrorKind::NotFound)));
    let (status_code, _, status_err) = exec(&["publish"], root.path(), &mut status_fake);
    assert_eq!(status_code, 1);
    assert!(
        status_err.contains("could not run `git status --porcelain`"),
        "{status_err}"
    );
}

#[test]
fn publish_reports_a_crate_that_cannot_be_published_to_start() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake =
        publish_fake("v0.1.0\n").capture_returns(Err(io::Error::from(io::ErrorKind::NotFound)));
    let (code, _, err) = exec(&["publish"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(
        err.contains("could not run `cargo publish -p ai-router-shared`"),
        "{err}"
    );
}

#[test]
fn publish_reports_output_write_failures_for_each_result_path() {
    let root = workspace("0.1.0", CHANGELOG);
    let first_command = "xtask: cargo publish -p ai-router-shared\n";

    let mut header_fake = publish_fake("v0.1.0\n");
    let mut header_out = FailAfter::new(0);
    let (header_code, header_err) =
        exec_with_writer(&["publish"], root.path(), &mut header_fake, &mut header_out);
    assert_eq!(header_code, 1);
    assert!(
        header_err.contains("cannot write task output"),
        "{header_err}"
    );

    let mut success_fake = publish_fake("v0.1.0\n").capture_returns(Ok(captured(true, "")));
    let mut success_out = FailAfter::new(first_command.len());
    let (success_code, success_err) = exec_with_writer(
        &["publish"],
        root.path(),
        &mut success_fake,
        &mut success_out,
    );
    assert_eq!(success_code, 1);
    assert!(
        success_err.contains("cannot write task output"),
        "{success_err}"
    );

    let mut existing_fake = publish_fake("v0.1.0\n")
        .capture_returns(Ok(failed_with_stderr("crate version already exists")));
    let mut existing_out = FailAfter::new(first_command.len());
    let (existing_code, existing_err) = exec_with_writer(
        &["publish"],
        root.path(),
        &mut existing_fake,
        &mut existing_out,
    );
    assert_eq!(existing_code, 1);
    assert!(
        existing_err.contains("cannot write task output"),
        "{existing_err}"
    );

    let mut retry_fake =
        publish_fake("v0.1.0\n").capture_returns(Ok(failed_with_stderr("status 429")));
    let mut retry_out = FailAfter::new(first_command.len());
    let (retry_code, retry_err) =
        exec_with_writer(&["publish"], root.path(), &mut retry_fake, &mut retry_out);
    assert_eq!(retry_code, 1);
    assert!(
        retry_err.contains("cannot write task output"),
        "{retry_err}"
    );

    let mut error_fake =
        publish_fake("v0.1.0\n").capture_returns(Ok(failed_with_stderr("invalid")));
    let mut error_out = FailAfter::new(first_command.len());
    let (error_code, error_err) =
        exec_with_writer(&["publish"], root.path(), &mut error_fake, &mut error_out);
    assert_eq!(error_code, 1);
    assert!(
        error_err.contains("`cargo publish -p ai-router-shared` failed"),
        "{error_err}"
    );
}

#[test]
fn publish_reports_a_failed_final_output_write() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = publish_fake("v0.1.0\n");
    let mut out = FailAfter::new(publish_output_before_final_message());
    let (code, err) = exec_with_writer(&["publish"], root.path(), &mut fake, &mut out);
    assert_eq!(code, 1);
    assert!(err.contains("cannot write task output"), "{err}");
}

#[test]
fn publish_reports_a_failed_stderr_write_of_a_refused_publish() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = publish_fake("v0.1.0\n").capture_returns(Ok(failed_with_stderr("invalid")));
    let (mut out, mut err) = (Vec::new(), FailAfter::new(0));
    let code = execute(
        &args(&["publish"]),
        root.path(),
        &mut fake,
        &mut out,
        &mut err,
    );
    assert_eq!(code, 1);
}

#[test]
fn install_hooks_points_git_at_the_hooks_directory() {
    let root = workspace("0.1.0", CHANGELOG);
    fs::create_dir(root.path().join(".githooks")).expect("test setup failed");
    fs::write(root.path().join(".githooks/pre-push"), "#!/bin/sh\n").expect("test setup failed");
    let mut fake = Fake::default();
    let (code, out, err) = exec(&["install-hooks"], root.path(), &mut fake);
    assert_eq!((code, err.as_str()), (0, ""));
    assert_eq!(fake.ran, vec!["git config core.hooksPath .githooks"]);
    assert!(out.contains("hooks installed"));
}

#[test]
fn install_hooks_needs_a_pre_push_hook() {
    let root = workspace("0.1.0", CHANGELOG);
    let mut fake = Fake::default();
    let (code, _, err) = exec(&["install-hooks"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(err.contains("cannot read"), "{err}");
    assert!(fake.ran.is_empty());
}

#[test]
fn install_hooks_reports_a_failed_success_message_write() {
    let root = workspace("0.1.0", CHANGELOG);
    fs::create_dir(root.path().join(".githooks")).expect("test setup failed");
    fs::write(root.path().join(".githooks/pre-push"), "#!/bin/sh\n").expect("test setup failed");
    let mut fake = Fake::default();
    let mut out = FailAfter::new("$ git config core.hooksPath .githooks\n".len());
    let (code, err) = exec_with_writer(&["install-hooks"], root.path(), &mut fake, &mut out);
    assert_eq!(code, 1);
    assert!(err.contains("cannot write task output"), "{err}");
}

#[test]
fn install_hooks_reports_a_failed_git_config() {
    let root = workspace("0.1.0", CHANGELOG);
    fs::create_dir(root.path().join(".githooks")).expect("test setup failed");
    fs::write(root.path().join(".githooks/pre-push"), "#!/bin/sh\n").expect("test setup failed");
    let mut fake = Fake::default().run_returns(Ok(false));
    let (code, _, err) = exec(&["install-hooks"], root.path(), &mut fake);
    assert_eq!(code, 1);
    assert!(
        err.contains("`git config core.hooksPath .githooks` failed"),
        "{err}"
    );
}

#[test]
fn new_tasks_parse_their_arguments() {
    assert_eq!(
        parse(&args(&["release", "0.2.0"])).expect("parses"),
        Task::Release("0.2.0".into())
    );
    assert_eq!(parse(&args(&["publish"])).expect("parses"), Task::Publish);
    assert_eq!(
        parse(&args(&["install-hooks"])).expect("parses"),
        Task::InstallHooks
    );
    for bad in [
        &["release"][..],
        &["release", "1", "2"],
        &["publish", "--x"],
        &["install-hooks", "x"],
    ] {
        assert!(matches!(parse(&args(bad)), Err(Error::Usage(_))), "{bad:?}");
    }
}

#[test]
fn refusals_compare_and_exit_with_status_one() {
    assert_eq!(Error::Refused("x".into()), Error::Refused("x".into()));
    assert_ne!(Error::Refused("x".into()), Error::Refused("y".into()));
    assert_eq!(Error::Refused("x".into()).exit_code(), 1);
    assert_eq!(Error::Refused("x".into()).kind(), None);
    assert_eq!(Error::Refused("x".into()).raw_os_error(), None);
}
