#![allow(clippy::expect_used)]
//! `server::run`: the startup checks, bind, serving and shutdown, in process.

#[path = "unit_support.rs"]
mod common;

use ai_router::config::Config;
use ai_router::server;
use common::config;
use std::future::pending;
use std::time::Duration;
use tokio::sync::oneshot;

/// A validated config that listens on `listen`, with `extra` appended.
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

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .expect("test setup failed")
        .local_addr()
        .expect("test setup failed")
        .port()
}

/// Polls `/health` until the server answers, or gives up after ten seconds.
async fn wait_healthy(port: u16) {
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed");
    let url = format!("http://127.0.0.1:{port}/health");
    for _ in 0..200 {
        if let Ok(r) = client.get(&url).send().await
            && r.status().is_success()
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("nothing answered on {url}");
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
async fn serves_until_shutdown_then_returns_ok() {
    let port = free_port();
    let (stop, stopped) = oneshot::channel::<()>();
    let server = tokio::spawn(server::run(
        cfg(&format!("127.0.0.1:{port}"), ""),
        async move {
            stopped
                .await
                .expect("the test signals the stop before dropping the sender");
        },
    ));
    wait_healthy(port).await;
    stop.send(()).expect("test setup failed");
    server
        .await
        .expect("test setup failed")
        .expect("test setup failed");
}

#[tokio::test]
async fn exposed_without_a_token_is_still_served() {
    // The warning is only a log line; the server must still come up on every interface.
    for extra in ["", "auth_token = \"secret\"\n"] {
        let port = free_port();
        let (stop, stopped) = oneshot::channel::<()>();
        let server = tokio::spawn(server::run(
            cfg(&format!("0.0.0.0:{port}"), extra),
            async move {
                stopped
                    .await
                    .expect("the test signals the stop before dropping the sender");
            },
        ));
        wait_healthy(port).await;
        stop.send(()).expect("test setup failed");
        server
            .await
            .expect("test setup failed")
            .expect("test setup failed");
    }
}
