//! Process execution behind a trait, so tasks can be tested without spawning anything.

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::Command;

use crate::Error;

/// A program and its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cmd {
    pub program: String,
    pub args: Vec<String>,
}

impl Cmd {
    pub fn new(program: &str, args: &[&str]) -> Self {
        Self {
            program: program.to_string(),
            args: args.iter().map(ToString::to_string).collect(),
        }
    }

    /// `cargo <args...>`.
    pub fn cargo(args: &[&str]) -> Self {
        Self::new("cargo", args)
    }

    /// Shell-style rendering, for logs and error messages.
    pub fn display(&self) -> String {
        let mut parts = vec![self.program.as_str()];
        parts.extend(self.args.iter().map(String::as_str));
        parts.join(" ")
    }
}

/// What a captured command printed on stdout and whether it succeeded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Captured {
    pub success: bool,
    pub stdout: String,
}

pub trait Runner {
    /// Runs with inherited stdio. `Ok(true)` means exit status 0.
    fn run(&mut self, cmd: &Cmd) -> io::Result<bool>;
    /// Runs with stdout captured and stderr discarded. For cheap probes.
    fn capture(&mut self, cmd: &Cmd) -> io::Result<Captured>;
}

/// Spawns real processes from a fixed working directory (the workspace root).
pub struct System {
    dir: PathBuf,
}

impl System {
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
        })
    }
}

/// Writes a line to a console stream. A closed pipe must not turn into a task failure.
pub fn say(out: &mut dyn Write, line: &str) {
    let _ = writeln!(out, "{line}");
}

/// Announces and runs one command, turning every way it can fail into an [`Error`].
pub fn step(runner: &mut dyn Runner, out: &mut dyn Write, cmd: &Cmd) -> Result<(), Error> {
    say(out, &format!("$ {}", cmd.display()));
    match runner.run(cmd) {
        Ok(true) => Ok(()),
        Ok(false) => Err(Error::Failure(format!("`{}` failed", cmd.display()))),
        Err(error) => Err(Error::Failure(format!(
            "could not run `{}`: {error}",
            cmd.display()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{Fake, error_message};

    #[test]
    fn cmd_renders_program_and_arguments() {
        let cmd = Cmd::cargo(&["llvm-cov", "--workspace"]);
        assert_eq!(cmd.program, "cargo");
        assert_eq!(cmd.args, ["llvm-cov", "--workspace"]);
        assert_eq!(cmd.display(), "cargo llvm-cov --workspace");
        assert_eq!(Cmd::new("rustup", &[]).display(), "rustup");
    }

    #[test]
    fn system_runner_reports_exit_status() {
        let mut system = System::new(std::env::current_dir().unwrap());
        assert!(system.run(&Cmd::cargo(&["--version"])).unwrap());
        assert!(
            !system
                .run(&Cmd::cargo(&["xtask-no-such-subcommand"]))
                .unwrap()
        );
    }

    #[test]
    fn system_runner_reports_spawn_failure() {
        let mut system = System::new(std::env::current_dir().unwrap());
        let missing = Cmd::new("xtask-no-such-program", &[]);
        assert!(system.run(&missing).is_err());
        assert!(system.capture(&missing).is_err());
    }

    #[test]
    fn system_runner_captures_stdout() {
        let mut system = System::new(std::env::current_dir().unwrap());
        let ok = system.capture(&Cmd::cargo(&["--version"])).unwrap();
        assert!(ok.success);
        assert!(ok.stdout.starts_with("cargo "));
        let failed = system
            .capture(&Cmd::cargo(&["xtask-no-such-subcommand"]))
            .unwrap();
        assert!(!failed.success);
    }

    #[test]
    fn system_runner_uses_its_working_directory() {
        let locate = Cmd::cargo(&["locate-project"]);

        let mut inside = System::new(env!("CARGO_MANIFEST_DIR").into());
        assert!(inside.capture(&locate).unwrap().success);

        // An empty directory has no Cargo.toml above it, so the same command fails there.
        let dir = tempfile::tempdir().unwrap();
        let mut outside = System::new(dir.path().to_path_buf());
        assert!(!outside.capture(&locate).unwrap().success);
    }

    #[test]
    fn say_ignores_write_errors() {
        struct Closed;
        impl Write for Closed {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        say(&mut Closed, "dropped");
        assert!(Closed.flush().is_ok());
        let mut buffer = Vec::new();
        say(&mut buffer, "kept");
        assert_eq!(String::from_utf8(buffer).unwrap(), "kept\n");
    }

    #[test]
    fn step_distinguishes_success_failure_and_spawn_errors() {
        let cmd = Cmd::cargo(&["test"]);
        let mut out = Vec::new();

        let mut fake = Fake::default();
        assert_eq!(step(&mut fake, &mut out, &cmd), Ok(()));

        let mut fake = Fake::default().run_returns(Ok(false));
        assert_eq!(
            step(&mut fake, &mut out, &cmd),
            Err(Error::Failure("`cargo test` failed".into()))
        );

        let mut fake = Fake::default().run_returns(Err(io::ErrorKind::NotFound.into()));
        let message = error_message(step(&mut fake, &mut out, &cmd));
        assert!(message.starts_with("could not run `cargo test`: "));

        assert!(String::from_utf8(out).unwrap().contains("$ cargo test"));
    }
}
