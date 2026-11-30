#![allow(clippy::expect_used)]
//! Running the `ai-router` binary as a child process, for tests that need its real startup,
//! its environment handling or its signal handling.

use std::fs::File;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus};
use std::time::{Duration, Instant};

/// A directory that is removed when the test ends.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("ai-router-{}-{name}", std::process::id()));
        if let Err(error) = std::fs::remove_dir_all(&dir) {
            assert_eq!(
                error.kind(),
                std::io::ErrorKind::NotFound,
                "a scratch dir left by an earlier run should be removable: {error}"
            );
        }
        std::fs::create_dir_all(&dir).expect("test setup failed");
        Scratch(dir)
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    pub fn write(&self, name: &str, text: &str) -> PathBuf {
        let path = self.path(name);
        std::fs::create_dir_all(path.parent().expect("test setup failed"))
            .expect("test setup failed");
        std::fs::write(&path, text).expect("test setup failed");
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        report_cleanup_failure("removing the scratch dir", std::fs::remove_dir_all(&self.0));
    }
}

/// The binary in a predictable environment: its working directory and `$HOME` are the
/// scratch directory, so nothing on the developer's machine is discovered by accident.
/// Other variables, including the ones coverage tooling sets, are inherited.
pub fn ai_router(scratch: &Scratch) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ai-router"));
    cmd.current_dir(&scratch.0)
        .env("HOME", &scratch.0)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("AI_ROUTER_CONFIG")
        .env_remove("RUST_LOG");
    cmd
}

/// Runs to completion; returns (status, stdout, stderr).
pub fn run(cmd: &mut Command, scratch: &Scratch) -> (ExitStatus, String, String) {
    let status = cmd
        .stdout(File::create(scratch.path("stdout.log")).expect("test setup failed"))
        .stderr(File::create(scratch.path("stderr.log")).expect("test setup failed"))
        .status()
        .expect("test setup failed");
    let read = |name: &str| std::fs::read_to_string(scratch.path(name)).expect("test setup failed");
    (status, read("stdout.log"), read("stderr.log"))
}

/// A server started in the background. Killed on drop, so a failing test cannot leave it
/// running.
pub struct Server {
    child: Child,
    stderr: PathBuf,
}

impl Server {
    pub fn start(cmd: &mut Command, scratch: &Scratch) -> Server {
        let stderr = scratch.path("stderr.log");
        let child = cmd
            .stdout(File::create(scratch.path("stdout.log")).expect("test setup failed"))
            .stderr(File::create(&stderr).expect("test setup failed"))
            .spawn()
            .expect("test setup failed");
        Server { child, stderr }
    }

    /// Sends Ctrl-C (SIGINT) and returns how the server exited, with its stderr.
    pub fn stop(mut self) -> (ExitStatus, String) {
        let sent = Command::new("kill")
            .arg("-INT")
            .arg(self.child.id().to_string())
            .status()
            .expect("test setup failed");
        assert!(sent.success(), "could not send SIGINT");
        let deadline = Instant::now() + Duration::from_secs(20);
        let status = loop {
            if let Some(status) = self.child.try_wait().expect("test setup failed") {
                break status;
            }
            assert!(
                Instant::now() < deadline,
                "the server did not stop after SIGINT"
            );
            std::thread::sleep(Duration::from_millis(50));
        };
        (
            status,
            std::fs::read_to_string(&self.stderr).expect("test setup failed"),
        )
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        report_cleanup_failure("killing the server", self.child.kill());
        report_cleanup_failure("reaping the server", self.child.wait());
    }
}

/// Cleanup in `Drop` cannot fail the test, so a failure is only reported.
fn report_cleanup_failure<T>(what: &str, result: std::io::Result<T>) {
    if let Err(error) = result {
        eprintln!("test cleanup: {what} failed: {error}");
    }
}

pub fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("test setup failed")
        .local_addr()
        .expect("test setup failed")
        .port()
}

/// A raw HTTP/1.1 GET. `None` while nothing is listening.
pub fn get(port: u16, path: &str) -> Option<String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    std::io::Write::write_all(
        &mut stream,
        format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes(),
    )
    .ok()?;
    let mut response = String::new();
    std::io::Read::read_to_string(&mut stream, &mut response).ok()?;
    Some(response)
}

/// Waits until `/health` answers 200.
pub fn wait_healthy(port: u16) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !get(port, "/health").is_some_and(|r| r.starts_with("HTTP/1.1 200")) {
        assert!(
            Instant::now() < deadline,
            "nothing answered /health on port {port}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}
