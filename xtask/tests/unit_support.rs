//! Test helpers compiled once and shared by the integration test suites.

use std::collections::VecDeque;
use std::fmt::Debug;
use std::io::{self, Write};
use std::time::Duration;

use xtask::{Captured, Cmd, Error, Runner};

/// The display text of the error `result` must hold.
///
/// # Panics
///
/// Panics when `result` is `Ok`.
pub(super) fn error_message<T: Debug>(result: Result<T, Error>) -> String {
    result.expect_err("test setup failed").to_string()
}

/// A [`Runner`] that records every command and answers with queued results.
#[derive(Debug, Default)]
pub(super) struct Fake {
    /// Commands passed to [`Runner::run`], rendered, in order.
    pub(super) ran: Vec<String>,
    /// Commands passed to [`Runner::capture`], rendered, in order.
    pub(super) captured: Vec<String>,
    /// Pauses requested through [`Runner::pause`], in order. None of them sleep.
    pub(super) paused: Vec<Duration>,
    run_results: VecDeque<io::Result<bool>>,
    capture_results: VecDeque<io::Result<Captured>>,
}

impl Fake {
    /// Queues the result of the next unanswered `run`. Without one, `run` succeeds.
    #[must_use]
    pub(super) fn run_returns(mut self, result: io::Result<bool>) -> Self {
        self.run_results.push_back(result);
        self
    }

    /// Queues the result of the next unanswered `capture`. Without one, `capture` succeeds
    /// with output listing llvm-tools.
    #[must_use]
    pub(super) fn capture_returns(mut self, result: io::Result<Captured>) -> Self {
        self.capture_results.push_back(result);
        self
    }
}

/// A captured command result.
#[must_use]
pub(super) fn captured(success: bool, stdout: &str) -> Captured {
    Captured {
        success,
        stdout: stdout.to_string(),
        stderr: String::new(),
    }
}

/// A failed captured command with the given stderr.
#[must_use]
pub(super) fn failed_with_stderr(stderr: &str) -> Captured {
    Captured {
        success: false,
        stdout: String::new(),
        stderr: stderr.to_string(),
    }
}

/// Keeps the first `limit` bytes it is given, then fails the way a closed pipe does.
#[derive(Debug)]
pub(super) struct FailAfter {
    /// The bytes accepted before the failure.
    pub(super) written: Vec<u8>,
    limit: usize,
}

impl FailAfter {
    /// A writer that accepts `limit` bytes.
    #[must_use]
    pub(super) fn new(limit: usize) -> Self {
        Self {
            written: Vec::new(),
            limit,
        }
    }
}

impl Write for FailAfter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let room = self.limit - self.written.len();
        if room == 0 {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        let taken = room.min(buf.len());
        self.written.extend_from_slice(&buf[..taken]);
        Ok(taken)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Runner for Fake {
    fn pause(&mut self, duration: Duration) {
        self.paused.push(duration);
    }

    fn run(&mut self, cmd: &Cmd) -> io::Result<bool> {
        self.ran.push(cmd.display());
        self.run_results.pop_front().unwrap_or(Ok(true))
    }

    fn capture(&mut self, cmd: &Cmd) -> io::Result<Captured> {
        self.captured.push(cmd.display());
        self.capture_results
            .pop_front()
            .unwrap_or_else(|| Ok(captured(true, "llvm-tools-x86_64-unknown-linux-gnu")))
    }
}
