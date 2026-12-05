//! Release preparation and crates.io publishing, in the steps and messages of LumenDB's xtask.

use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Duration;

use crate::cli::CoverageOptions;
use crate::runner::{run_checked, say};
use crate::{Captured, Cmd, Error, Runner};

/// The crates published to crates.io, each after the ones it depends on.
const PUBLISH_ORDER: [&str; 3] = ["ai-router-shared", "ai-router-model", "ai-router-rs"];

/// Pause after each crate `cargo xtask publish` publishes: crates.io lets one
/// new version of an existing crate through per minute (after a burst).
const PUBLISH_PAUSE: Duration = Duration::from_secs(60);

/// How many times `cargo xtask publish` retries a crate crates.io refused
/// (429), after a pause each time. crates.io asks ten minutes between new
/// crates after the first five, which this covers with room to spare.
const PUBLISH_RETRIES: u32 = 15;

fn io_error(context: String, source: io::Error) -> Error {
    Error::Io { context, source }
}

fn capture(runner: &mut dyn Runner, cmd: &Cmd) -> Result<Captured, Error> {
    runner
        .capture(cmd)
        .map_err(|source| io_error(format!("could not run `{}`", cmd.display()), source))
}

fn git_output(runner: &mut dyn Runner, args: &[&str]) -> Result<String, Error> {
    output_of(runner, &Cmd::new("git", args))
}

fn output_of(runner: &mut dyn Runner, cmd: &Cmd) -> Result<String, Error> {
    let captured = capture(runner, cmd)?;
    if captured.success {
        Ok(captured.stdout)
    } else {
        Err(Error::CommandFailed {
            command: cmd.display(),
        })
    }
}

/// Announces a command and runs it, failing with the command line.
fn step(runner: &mut dyn Runner, out: &mut dyn Write, cmd: &Cmd) -> Result<(), Error> {
    say(out, &format!("xtask: {}", cmd.display())).map_err(Error::Output)?;
    run_checked(runner, cmd)
}

fn read(path: &Path) -> Result<String, Error> {
    fs::read_to_string(path)
        .map_err(|source| io_error(format!("cannot read {}", path.display()), source))
}

fn write(path: &Path, contents: &str) -> Result<(), Error> {
    fs::write(path, contents)
        .map_err(|source| io_error(format!("cannot write {}", path.display()), source))
}

/// Parses `MAJOR.MINOR.PATCH` into comparable parts.
fn version_parts(version: &str) -> Option<[u64; 3]> {
    let parts = version
        .split('.')
        .map(|part| part.parse().ok())
        .collect::<Option<Vec<u64>>>()?;
    match parts[..] {
        [major, minor, patch] => Some([major, minor, patch]),
        _ => None,
    }
}

/// The version in `[workspace.package]` of the root manifest.
fn workspace_version(manifest: &str) -> Option<&str> {
    let head = "[workspace.package]";
    let start = manifest.find(head)? + head.len();
    let end = manifest[start..]
        .find("\n[")
        .map_or(manifest.len(), |i| start + i);
    manifest[start..end]
        .lines()
        .find_map(|line| line.trim().strip_prefix("version = \"")?.strip_suffix('"'))
}

/// The root manifest with the workspace version and the path dependencies on the
/// workspace crates moved from `old` to `new`.
fn bump_manifest(manifest: &str, old: &str, new: &str) -> String {
    let from = format!("version = \"{old}\"");
    let to = format!("version = \"{new}\"");
    let mut bumped: String = manifest
        .lines()
        .map(|line| {
            if line.trim() == from || (line.contains("path = \"crates/") && line.contains(&from)) {
                line.replace(&from, &to)
            } else {
                line.to_owned()
            }
        })
        .map(|line| line + "\n")
        .collect();
    if !manifest.ends_with('\n') {
        bumped.pop();
    }
    bumped
}

/// The CHANGELOG with its `[Unreleased]` section released as `version` on `date`, and the
/// notes of that release. An empty section is filled with `generated`.
fn release_notes(
    text: &str,
    version: &str,
    date: &str,
    generated: &str,
) -> Result<(String, String), Error> {
    let marker = "## [Unreleased]\n";
    let start = text
        .find(marker)
        .ok_or_else(|| Error::Refused("CHANGELOG.md has no \"## [Unreleased]\" section".into()))?
        + marker.len();
    let rest = &text[start..];
    let end = start + rest.find("\n## [").map_or(rest.len(), |i| i + 1);
    let written = text[start..end].trim();
    let notes = if written.is_empty() {
        generated.trim()
    } else {
        written
    };
    if notes.is_empty() {
        return Err(Error::Refused(
            "nothing to release: the Unreleased section of CHANGELOG.md is empty, and nothing was committed since the last release".into(),
        ));
    }
    let released = format!(
        "{}\n## [{version}] - {date}\n\n{notes}\n\n{}",
        &text[..start],
        &text[end..]
    );
    Ok((released.trim_end().to_owned() + "\n", notes.to_owned()))
}

/// The checks a release passes before it is committed.
fn check(root: &Path, runner: &mut dyn Runner, out: &mut dyn Write) -> Result<(), Error> {
    step(runner, out, &Cmd::cargo(&["update", "--workspace"]))?;
    if !runner
        .capture(&Cmd::cargo(&["llvm-cov", "--version"]))
        .map_err(|source| io_error("could not check cargo-llvm-cov installation".into(), source))?
        .success
    {
        return Err(Error::MissingCoverageTool);
    }
    step(runner, out, &Cmd::cargo(&["fmt", "--all", "--", "--check"]))?;
    step(
        runner,
        out,
        &Cmd::cargo(&[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ]),
    )?;
    // The raw llvm-cov summary counts every generic instantiation separately, so a region
    // covered in one copy of a generic function shows as missed in another and fails a file
    // that is fully covered. The merged gate is the project's definition of 100%.
    crate::coverage::run(&CoverageOptions::default(), root, runner, out)?;
    step(
        runner,
        out,
        &Cmd::cargo(&["publish", "--workspace", "--dry-run", "--allow-dirty"]),
    )
}

pub(crate) fn release(
    version: &str,
    root: &Path,
    runner: &mut dyn Runner,
    out: &mut dyn Write,
) -> Result<(), Error> {
    let new = version_parts(version).ok_or_else(|| {
        Error::Usage(format!(
            "invalid version {version:?}: expected MAJOR.MINOR.PATCH"
        ))
    })?;
    let changes = git_output(runner, &["status", "--porcelain"])?;
    if !changes.is_empty() {
        return Err(Error::Refused(format!(
            "the working tree has changes: commit or stash them first\n{changes}"
        )));
    }
    let tag = format!("v{version}");
    if !git_output(runner, &["tag", "--list", &tag])?
        .trim()
        .is_empty()
    {
        return Err(Error::Refused(format!("tag {tag} already exists")));
    }
    let manifest_path = root.join("Cargo.toml");
    let changelog_path = root.join("CHANGELOG.md");
    let manifest = read(&manifest_path)?;
    let old = workspace_version(&manifest)
        .ok_or_else(|| Error::Refused("Cargo.toml has no version in [workspace.package]".into()))?;
    let current = version_parts(old)
        .ok_or_else(|| Error::Refused(format!("invalid current workspace version {old:?}")))?;
    if current >= new {
        return Err(Error::Refused(format!(
            "{version} does not come after the current version {old}"
        )));
    }
    let since = git_output(runner, &["log", "--format=- %s", &format!("v{old}..HEAD")])?;
    let date = output_of(runner, &Cmd::new("date", &["-u", "+%F"]))?;
    let (changelog, notes) = release_notes(&read(&changelog_path)?, version, date.trim(), &since)?;
    write(&manifest_path, &bump_manifest(&manifest, old, version))?;
    write(&changelog_path, &changelog)?;
    check(root, runner, out).map_err(|source| {
        Error::Refused(format!(
            "release validation failed; the new version is left in the working tree for inspection: {source}"
        ))
    })?;
    run_checked(
        runner,
        &Cmd::new(
            "git",
            &[
                "commit",
                "-q",
                "-a",
                "-m",
                &format!("Release {version}\n\n{notes}\n"),
            ],
        ),
    )?;
    run_checked(
        runner,
        &Cmd::new(
            "git",
            &[
                "tag",
                "-a",
                "--cleanup=verbatim",
                &tag,
                "-m",
                &format!("ai-router-rs {version}\n\n{notes}\n"),
            ],
        ),
    )?;
    say(
        out,
        &format!(
            "released {version}: commit and tag {tag} made, nothing pushed\n\
             next: `cargo xtask publish`, then `git push origin HEAD {tag}`"
        ),
    )
    .map_err(Error::Output)?;
    Ok(())
}

pub(crate) fn publish(
    root: &Path,
    runner: &mut dyn Runner,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<(), Error> {
    let manifest = read(&root.join("Cargo.toml"))?;
    let version = workspace_version(&manifest)
        .ok_or_else(|| Error::Refused("Cargo.toml has no version in [workspace.package]".into()))?;
    let tag = format!("v{version}");
    if !git_output(runner, &["tag", "--points-at", "HEAD"])?
        .lines()
        .any(|line| line == tag)
    {
        return Err(Error::Refused(format!(
            "HEAD is not tagged {tag}: make the release with `cargo xtask release VERSION` first"
        )));
    }
    let changes = git_output(runner, &["status", "--porcelain"])?;
    if !changes.is_empty() {
        return Err(Error::Refused(format!(
            "the working tree has changes: commit or stash them first\n{changes}"
        )));
    }
    let wait = PUBLISH_PAUSE.as_secs();
    let mut done = String::new();
    for (index, name) in PUBLISH_ORDER.iter().enumerate() {
        let cmd = Cmd::cargo(&["publish", "-p", name]);
        let mut refused = 0;
        loop {
            say(out, &format!("xtask: {}", cmd.display())).map_err(Error::Output)?;
            let captured = capture(runner, &cmd)?;
            err.write_all(captured.stderr.as_bytes())
                .map_err(Error::Output)?;
            if captured.success {
                done.push_str(&format!("{name} {version}: published\n"));
                if index + 1 < PUBLISH_ORDER.len() {
                    say(out, &format!("xtask: {wait} s before the next crate"))
                        .map_err(Error::Output)?;
                    runner.pause(PUBLISH_PAUSE);
                }
                break;
            }
            if captured.stderr.contains("already exists") {
                done.push_str(&format!("{name} {version}: already on crates.io\n"));
                break;
            }
            if captured.stderr.contains("status 429") {
                if refused == PUBLISH_RETRIES {
                    return Err(Error::Refused(format!(
                        "{done}{name}: crates.io still refuses it (rate limit) after {PUBLISH_RETRIES} retries; run `cargo xtask publish` again later (what is published is skipped)"
                    )));
                }
                refused += 1;
                say(
                    out,
                    &format!(
                        "xtask: crates.io refused {name} (rate limit): retry {refused}/{PUBLISH_RETRIES} in {wait} s"
                    ),
                )
                .map_err(Error::Output)?;
                runner.pause(PUBLISH_PAUSE);
                continue;
            }
            return Err(Error::Refused(format!("{done}`{}` failed", cmd.display())));
        }
    }
    say(
        out,
        &format!(
            "{done}every crate of {tag} is on crates.io; push with `git push origin HEAD {tag}`"
        ),
    )
    .map_err(Error::Output)?;
    Ok(())
}

pub(crate) fn install_hooks(
    root: &Path,
    runner: &mut dyn Runner,
    out: &mut dyn Write,
) -> Result<(), Error> {
    read(&root.join(".githooks").join("pre-push"))?;
    crate::runner::step(
        runner,
        out,
        &Cmd::new("git", &["config", "core.hooksPath", ".githooks"]),
    )?;
    say(
        out,
        "hooks installed: git runs .githooks/pre-push before every push",
    )
    .map_err(Error::Output)?;
    Ok(())
}
