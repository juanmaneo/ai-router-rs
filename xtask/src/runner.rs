#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Process execution behind a trait, so tasks can be tested without spawning anything.

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::Command;

use crate::Error;

/// A program and its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cmd {
    /// Executable name passed to the process runner.
    pub program: String,
    /// Arguments passed to the executable in order.
    pub args: Vec<String>,
}

impl Cmd {
    /// Builds a command from borrowed program and argument strings.
    #[must_use]
    pub fn new(program: &str, args: &[&str]) -> Self {
        Self {
            program: program.to_string(),
            args: args.iter().map(ToString::to_string).collect(),
        }
    }

    /// `cargo <args...>`.
    #[must_use]
    pub fn cargo(args: &[&str]) -> Self {
        Self::new("cargo", args)
    }

    /// Shell-style rendering, for logs and error messages.
    #[must_use]
    pub fn display(&self) -> String {
        let mut parts = vec![self.program.as_str()];
        parts.extend(self.args.iter().map(String::as_str));
        parts.join(" ")
    }
}

/// What a captured command printed on stdout and whether it succeeded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Captured {
    /// Whether the process exited successfully.
    pub success: bool,
    /// Captured standard output, decoded lossily as UTF-8.
    pub stdout: String,
    /// Captured standard error, decoded lossily as UTF-8.
    pub stderr: String,
}

/// Runs commands for workspace tasks.
pub trait Runner {
    /// Runs with inherited stdio. `Ok(true)` means exit status 0.
    ///
    /// # Errors
    ///
    /// Returns the I/O error if the process cannot be spawned or waited on.
    fn run(&mut self, cmd: &Cmd) -> io::Result<bool>;
    /// Runs with stdout captured and stderr discarded. For cheap probes.
    ///
    /// # Errors
    ///
    /// Returns the I/O error if the process cannot be spawned or waited on.
    fn capture(&mut self, cmd: &Cmd) -> io::Result<Captured>;
    /// Waits between rate-limited publish attempts. Test runners may return immediately.
    fn pause(&mut self, duration: std::time::Duration) {
        std::thread::sleep(duration);
    }
}

/// Spawns real processes from a fixed working directory (the workspace root).
#[derive(Debug)]
pub struct System {
    dir: PathBuf,
}

impl System {
    /// Creates a process runner rooted at `dir`.
    #[must_use]
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    fn command(&self, cmd: &Cmd) -> Command {
        let mut command = Command::new(&cmd.program);
        command.args(&cmd.args).current_dir(&self.dir);
        command
    }
}

impl Runner for System {
    fn run(&mut self, cmd: &Cmd) -> io::Result<bool> {
        self.command(cmd).status().map(|status| status.success())
    }

    fn capture(&mut self, cmd: &Cmd) -> io::Result<Captured> {
        self.command(cmd).output().map(|output| Captured {
            success: output.status.success(),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        })
    }
}

/// Writes one line to the provided output stream.
///
/// # Errors
///
/// Returns the writer's I/O error if the line cannot be written.
pub fn say(out: &mut dyn Write, line: &str) -> io::Result<()> {
    writeln!(out, "{line}")
}

/// Announces and runs one command, turning every way it can fail into an [`Error`].
///
/// # Errors
///
/// Returns an output, process, or command-failure error.
pub fn step(runner: &mut dyn Runner, out: &mut dyn Write, cmd: &Cmd) -> Result<(), Error> {
    say(out, &format!("$ {}", cmd.display())).map_err(Error::Output)?;
    run_checked(runner, cmd)
}

/// Runs one command without announcing it, turning every way it can fail into an [`Error`].
///
/// # Errors
///
/// Returns a process or command-failure error.
pub fn run_checked(runner: &mut dyn Runner, cmd: &Cmd) -> Result<(), Error> {
    match runner.run(cmd) {
        Ok(true) => Ok(()),
        Ok(false) => Err(Error::CommandFailed {
            command: cmd.display(),
        }),
        Err(source) => Err(Error::Io {
            context: format!("could not run `{}`", cmd.display()),
            source,
        }),
    }
}
