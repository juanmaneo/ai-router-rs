#![allow(clippy::expect_used)]
#![allow(dead_code)]

use std::collections::VecDeque;
use std::fmt::Debug;
use std::io::{self, Write};

use xtask::{Captured, Cmd, Error, Runner};

pub fn error_message<T: Debug>(result: Result<T, Error>) -> String {
    result.expect_err("test setup failed").to_string()
}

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

/// Keeps the first `limit` bytes it is given, then fails the way a closed pipe does.
pub struct FailAfter {
    pub written: Vec<u8>,
    limit: usize,
}

impl FailAfter {
    pub fn new(limit: usize) -> Self {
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
