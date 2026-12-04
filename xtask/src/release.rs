//! Release preparation and crates.io publishing.

use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Duration;

use crate::runner::{say, step};
use crate::{Captured, Cmd, Error, Runner};

/// Crates published in dependency order: each depends only on the ones before it.
const PUBLISH_ORDER: [&str; 3] = ["ai-router-shared", "ai-router-model", "ai-router-rs"];

/// Wait after each publish so crates.io can index the new version before its dependents.
const PUBLISH_PAUSE: Duration = Duration::from_secs(60);

/// Retries for crates.io rate limiting (HTTP 429) before giving up.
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
        .ok_or_else(|| Error::Refused("CHANGELOG.md has no `## [Unreleased]` section".into()))?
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
            "nothing to release: [Unreleased] is empty and no commits follow the last tag".into(),
        ));
    }
    let released = format!(
        "{}\n## [{version}] - {date}\n\n{notes}\n\n{}",
        &text[..start],
        &text[end..]
    );
    Ok((released.trim_end().to_owned() + "\n", notes.to_owned()))
}

pub(crate) fn release(
    version: &str,
    root: &Path,
    runner: &mut dyn Runner,
    out: &mut dyn Write,
) -> Result<(), Error> {
    let new = version_parts(version).ok_or_else(|| {
        Error::Usage(format!(
            "invalid release version `{version}`: expected MAJOR.MINOR.PATCH"
        ))
    })?;
    let changes = git_output(runner, &["status", "--porcelain"])?;
    if !changes.is_empty() {
        return Err(Error::Refused(format!(
            "the working tree has uncommitted changes:\n{changes}"
        )));
    }
    let tag = format!("v{version}");
    if !git_output(runner, &["tag", "--list", &tag])?
        .trim()
        .is_empty()
    {
        return Err(Error::Refused(format!("tag `{tag}` already exists")));
    }
    let manifest_path = root.join("Cargo.toml");
    let changelog_path = root.join("CHANGELOG.md");
    let manifest = read(&manifest_path)?;
    let old = workspace_version(&manifest)
        .ok_or_else(|| Error::Refused("Cargo.toml has no [workspace.package] version".into()))?;
    let current = version_parts(old)
        .ok_or_else(|| Error::Refused(format!("invalid workspace version `{old}`")))?;
    if current >= new {
        return Err(Error::Refused(format!(
            "release {version} must be greater than the current version {old}"
        )));
    }
    let since = git_output(runner, &["log", "--format=- %s", &format!("v{old}..HEAD")])?;
    let date = output_of(runner, &Cmd::new("date", &["-u", "+%F"]))?;
    let (changelog, notes) = release_notes(&read(&changelog_path)?, version, date.trim(), &since)?;
    write(&manifest_path, &bump_manifest(&manifest, old, version))?;
    write(&changelog_path, &changelog)?;
    for cmd in [
        Cmd::cargo(&["update", "--workspace"]),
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
        Cmd::cargo(&["publish", "--workspace", "--dry-run", "--allow-dirty"]),
    ] {
        step(runner, out, &cmd)?;
    }
    let message = format!("[release] Release {version}\n\n{notes}\n");
    step(
        runner,
        out,
        &Cmd::new("git", &["commit", "-a", "-m", &message]),
    )?;
    let tag_message = format!("ai-router-rs {version}\n\n{notes}\n");
    step(
        runner,
        out,
        &Cmd::new(
            "git",
            &["tag", "-a", "--cleanup=verbatim", &tag, "-m", &tag_message],
        ),
    )?;
    say(
        out,
        &format!(
            "released {version}: commit and tag {tag} created, nothing pushed\n\
             next: `cargo xtask publish`, then `git push origin HEAD {tag}`"
        ),
    )?;
    Ok(())
}

pub(crate) fn publish(
    root: &Path,
    runner: &mut dyn Runner,
    out: &mut dyn Write,
) -> Result<(), Error> {
    let manifest = read(&root.join("Cargo.toml"))?;
    let version = workspace_version(&manifest)
        .ok_or_else(|| Error::Refused("Cargo.toml has no [workspace.package] version".into()))?;
    let tag = format!("v{version}");
    if !git_output(runner, &["tag", "--points-at", "HEAD"])?
        .lines()
        .any(|line| line == tag)
    {
        return Err(Error::Refused(format!(
            "HEAD is not tagged `{tag}`: run `cargo xtask release` first"
        )));
    }
    let changes = git_output(runner, &["status", "--porcelain"])?;
    if !changes.is_empty() {
        return Err(Error::Refused(format!(
            "the working tree has uncommitted changes:\n{changes}"
        )));
    }
    for (index, name) in PUBLISH_ORDER.iter().enumerate() {
        let cmd = Cmd::cargo(&["publish", "-p", name]);
        let mut refused = 0;
        loop {
            say(out, &format!("$ {}", cmd.display())).map_err(Error::Output)?;
            let captured = capture(runner, &cmd)?;
            if captured.success {
                say(out, &format!("{name} {version}: published")).map_err(Error::Output)?;
                break;
            }
            if captured.stderr.contains("already exists") {
                say(out, &format!("{name} {version}: already on crates.io"))
                    .map_err(Error::Output)?;
                break;
            }
            if captured.stderr.contains("status 429") && refused < PUBLISH_RETRIES {
                refused += 1;
                say(
                    out,
                    &format!(
                        "crates.io refused {name} (rate limit): retry {refused}/{PUBLISH_RETRIES}"
                    ),
                )
                .map_err(Error::Output)?;
                runner.pause(PUBLISH_PAUSE);
                continue;
            }
            say(out, captured.stderr.trim()).map_err(Error::Output)?;
            return Err(Error::CommandFailed {
                command: cmd.display(),
            });
        }
        if index + 1 < PUBLISH_ORDER.len() {
            runner.pause(PUBLISH_PAUSE);
        }
    }
    say(
        out,
        &format!("every crate of {tag} is on crates.io, nothing pushed; push with `git push origin HEAD {tag}`"),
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
    step(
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
