#![allow(clippy::expect_used)]
//! Running the `ai-router` binary as a child process, for tests that need its real startup,
//! its environment handling or its signal handling.

use std::fs::File;
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus};
use std::time::{Duration, Instant};

/// Runs one test in a child to isolate process-global state; returns false in that child.
pub fn run_isolated(qualified_test: &str) -> bool {
    const CHILD: &str = "AI_ROUTER_ISOLATED_TEST";
    let (_, test) = qualified_test
        .split_once("::")
        .expect("the test name should include its crate");
    if std::env::var_os(CHILD).as_deref() == Some(std::ffi::OsStr::new(test)) {
        return false;
    }
    let output =
        Command::new(std::env::current_exe().expect("test executable should be available"))
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env(CHILD, test)
            .output()
            .expect("the isolated test process should start");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "isolated test {test} failed: {stdout}\n{stderr}"
    );
    assert!(
        stdout.contains(&format!("test {test} ... ok"))
            && stdout.contains("1 passed; 0 failed; 0 ignored"),
        "the child must execute and pass exactly the named test: {stdout}\n{stderr}"
    );
    true
}

/// A directory that is removed when the test ends.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Scratch {
        let dir = tempfile::Builder::new()
            .prefix(&format!("ai-router-{name}-"))
            .tempdir()
            .expect("a unique scratch directory should be created");
        Scratch(dir.keep())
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

    /// Waits until the server logs the port it bound, so the port is never guessed in advance.
    pub fn bound_port(&mut self) -> u16 {
        const MARKER: &str = "listening on http://127.0.0.1:";
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let log = std::fs::read_to_string(&self.stderr).expect("test setup failed");
            if let Some((_, rest)) = log.split_once(MARKER) {
                let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                // A digit run that reaches the end of the log may still be growing.
                if !digits.is_empty() && digits.len() < rest.len() {
                    return digits.parse().expect("the logged port should be a number");
                }
            }
            assert!(
                self.child.try_wait().expect("test setup failed").is_none(),
                "the server exited before logging its port: {log}"
            );
            assert!(
                Instant::now() < deadline,
                "the server did not log its port: {log}"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Waits until the server answers `/health` with 200; returns the port it bound.
    pub fn wait_healthy(&mut self) -> u16 {
        let port = self.bound_port();
        let deadline = Instant::now() + Duration::from_secs(20);
        while !get(port, "/health").is_some_and(|r| r.starts_with("HTTP/1.1 200")) {
            assert!(
                Instant::now() < deadline,
                "nothing answered /health on port {port}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        port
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

/// A raw HTTP/1.1 GET. `None` while nothing is listening.
pub fn get(port: u16, path: &str) -> Option<String> {
    let mut stream = match TcpStream::connect(("127.0.0.1", port)) {
        Ok(stream) => stream,
        Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused => return None,
        Err(error) => panic!("could not connect to HTTP fixture on port {port}: {error}"),
    };
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("the HTTP fixture read timeout should be set");
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .expect("the HTTP fixture write timeout should be set");
    std::io::Write::write_all(
        &mut stream,
        format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes(),
    )
    .expect("the request should reach the listening HTTP fixture");
    let mut response = String::new();
    std::io::Read::read_to_string(&mut stream, &mut response)
        .expect("the HTTP fixture should send a complete response");
    Some(response)
}
