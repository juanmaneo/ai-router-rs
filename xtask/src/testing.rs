//! Test doubles shared by the unit tests.

use std::collections::VecDeque;
use std::fmt::Debug;
use std::io;

use crate::Error;
use crate::runner::{Captured, Cmd, Runner};

/// The message of an expected error. Written without `let ... else { panic!() }` because an
/// unexecuted panic branch in a test is itself an uncovered region.
pub fn error_message<T: Debug>(result: Result<T, Error>) -> String {
    result.unwrap_err().to_string()
}

/// A scripted [`Runner`]. Records every command; answers from queues, then falls back to
/// "success" (`run`) and "everything installed" (`capture`).
#[derive(Default)]
pub struct Fake {
    pub ran: Vec<String>,
    pub captured: Vec<String>,
    run_results: VecDeque<io::Result<bool>>,
    capture_results: VecDeque<io::Result<Captured>>,
}

impl Fake {
    pub fn run_returns(mut self, result: io::Result<bool>) -> Self {
        self.run_results.push_back(result);
        self
    }

    pub fn capture_returns(mut self, result: io::Result<Captured>) -> Self {
        self.capture_results.push_back(result);
        self
    }
}

pub fn captured(success: bool, stdout: &str) -> Captured {
    Captured {
        success,
        stdout: stdout.to_string(),
    }
}

impl Runner for Fake {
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
