#![allow(clippy::expect_used)]
//! `server::run`: the startup checks and the bind, in process. Serving and shutdown run in the
//! binary, in `unit_binary.rs`, because only a child process reveals the port it bound.

use crate::support as common;

use ai_router::config::Config;
use ai_router::server;
use common::config;
use std::future::pending;
use std::time::Duration;

fn cfg(listen: &str, extra: &str) -> Config {
    let server = format!("[server]\nlisten = \"{listen}\"\n{extra}");
    let text = config(
        "http://127.0.0.1:9",
        "http://127.0.0.1:9",
        "https://anthropic.test/v1",
        "https://gemini.test/v1",
        &server,
    );
    Config::from_toml_str(&text).expect("test config is valid")
}

#[tokio::test]
async fn refuses_a_listen_address_it_cannot_parse() {
    let mut c = cfg("127.0.0.1:0", "");
    c.server.listen = "nope".into();
    let e = server::run(c, pending())
        .await
        .expect_err("test setup failed");
    assert!(format!("{e:#}").contains("server.listen `nope`"), "{e:#}");
}

#[tokio::test]
async fn refuses_weights_that_do_not_load() {
    let mut c = cfg("127.0.0.1:0", "");
    c.router.weights = Some("/nonexistent/ai-router/weights.toml".into());
    let e = server::run(c, pending())
        .await
        .expect_err("test setup failed");
    assert!(format!("{e:#}").contains("weights.toml"), "{e:#}");
}

#[cfg(target_os = "linux")]
#[test]
fn application_initialization_does_not_block_the_async_executor() {
    let directory = tempfile::tempdir().expect("weights directory should be created");
    let weights = directory.path().join("weights.fifo");
    let created = std::process::Command::new("mkfifo")
        .arg(&weights)
        .status()
        .expect("mkfifo should be available on Linux");
    assert!(created.success(), "the weights FIFO should be created");
    let mut settings = cfg("127.0.0.1:0", "");
    settings.router.weights = Some(weights.display().to_string());
    let (progress, progressed) = std::sync::mpsc::channel();
    let writer = std::thread::spawn(move || {
        // A watchdog releases even a regressed synchronous startup instead of hanging the test.
        let responsive = progressed.recv_timeout(Duration::from_secs(3));
        std::fs::write(weights, b"invalid weights")
            .expect("the blocked scorer read should be released");
        responsive
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("the single-thread runtime should build");
    let result = runtime.block_on(async {
        let startup = server::run(settings, pending());
        tokio::pin!(startup);
        match futures_util::poll!(&mut startup) {
            std::task::Poll::Pending => {
                progress
                    .send(())
                    .expect("the watchdog should await progress");
                startup.await
            }
            std::task::Poll::Ready(finished) => finished,
        }
    });
    writer
        .join()
        .expect("the weights writer should finish normally")
        .expect("async startup should yield while blocking scorer I/O is pending");
    assert!(
        matches!(result, Err(server::ServerError::App(_))),
        "invalid scorer data must retain its application error: {result:?}"
    );
}

#[tokio::test]
async fn reports_a_listen_address_that_is_taken() {
    let busy = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test setup failed");
    let addr = busy.local_addr().expect("test setup failed");
    let e = server::run(cfg(&addr.to_string(), ""), pending())
        .await
        .expect_err("test setup failed");
    assert!(
        format!("{e:#}").contains(&format!("cannot bind {addr}")),
        "{e:#}"
    );
    drop(busy);
}

#[tokio::test]
async fn refuses_a_non_loopback_listener_without_authentication() {
    let mut config = cfg("127.0.0.1:0", "");
    config.server.listen = "0.0.0.0:8787".into();
    let error = server::run(config, pending())
        .await
        .expect_err("an exposed listener without authentication must be rejected");
    assert!(
        format!("{error:#}").contains("non-loopback server.listen requires server.auth_secret_env"),
        "{error:#}"
    );
}
