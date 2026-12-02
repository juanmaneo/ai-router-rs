#![allow(clippy::expect_used)]
//! `server::run`: the startup checks, bind, serving and shutdown, in process.

use crate::support as common;

use ai_router::config::Config;
use ai_router::server;
use common::config;
use std::future::pending;
use std::time::Duration;
use tokio::sync::oneshot;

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
async fn one_shot_catalog_refresh_finishes_without_stopping_the_server() {
    let backend = common::spawn_ollama(&["startup-model"], &[]).await;
    let directory = tempfile::tempdir().expect("catalog directory should be created");
    let port = free_port();
    let mut settings = cfg(&format!("127.0.0.1:{port}"), "");
    settings
        .tiers
        .retain(|tier| tier.name == router_shared::Tier::Local);
    settings.tiers[0].hosts = vec![backend.url.clone()];
    settings.tiers[0].models = vec!["startup-model".into()];
    settings.router.ollama_catalog_path =
        directory.path().join("catalog.json").display().to_string();
    settings.router.ollama_catalog_refresh_seconds = 0;
    let (stop, stopped) = oneshot::channel();
    let serving = server::run(settings, async move {
        stopped
            .await
            .expect("the controller should signal shutdown");
    });
    let controller = async {
        tokio::time::timeout(Duration::from_secs(5), async {
            while backend.count("/api/generate") == 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            wait_healthy(port).await;
        })
        .await
        .expect("one-shot catalog refresh and warmup should run alongside HTTP");
        stop.send(())
            .expect("the server should still be running after refresh");
    };
    let (result, ()) = tokio::join!(serving, controller);
    result.expect("shutdown should succeed after the refresh future has finished");
    assert_eq!(
        backend.count("/api/generate"),
        1,
        "one-shot refresh should warm once"
    );
}

#[tokio::test]
async fn shutdown_cancels_an_in_flight_catalog_refresh() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("mock listener should bind");
    let address = listener
        .local_addr()
        .expect("mock address should be available");
    let requested = std::sync::Arc::new(tokio::sync::Notify::new());
    let request_signal = std::sync::Arc::clone(&requested);
    let mock = axum::Router::new().route(
        "/api/tags",
        axum::routing::get(move || async move {
            request_signal.notify_one();
            pending::<String>().await
        }),
    );
    let mock_serving = async { axum::serve(listener, mock).await };
    tokio::pin!(mock_serving);
    let directory = tempfile::tempdir().expect("catalog directory should be created");
    let port = free_port();
    let mut settings = cfg(&format!("127.0.0.1:{port}"), "");
    settings
        .tiers
        .retain(|tier| tier.name == router_shared::Tier::Local);
    settings.tiers[0].hosts = vec![format!("http://{address}")];
    settings.router.ollama_catalog_path =
        directory.path().join("catalog.json").display().to_string();
    let (stop, stopped) = oneshot::channel();
    let serving = server::run(settings, async move {
        stopped
            .await
            .expect("the controller should signal shutdown");
    });
    let controller = async {
        requested.notified().await;
        wait_healthy(port).await;
        stop.send(())
            .expect("the server should be serving during refresh");
    };
    tokio::select! {
        result = &mut mock_serving => panic!("mock server stopped early: {result:?}"),
        result = tokio::time::timeout(Duration::from_secs(5), async {
            let (served, ()) = tokio::join!(serving, controller);
            served.expect("shutdown should not wait for the hung catalog probe");
        }) => result.expect("shutdown must cancel the in-flight catalog probe"),
    }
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
