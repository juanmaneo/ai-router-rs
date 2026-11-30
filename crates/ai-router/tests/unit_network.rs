#![allow(clippy::expect_used)]
//! The reachability probe for cloud hosts. It depends on the proxy environment, so these run
//! the binary with that environment set explicitly, instead of inheriting the developer's.
//! The hostname is under `.invalid`, which never resolves, so the probe fails everywhere.

#[path = "unit_support.rs"]
mod common;

use common::process::*;
use common::*;
use serde_json::json;
use std::process::Command;

const UNRESOLVABLE_CLOUD: &str = "https://api.anthropic.invalid/v1";

/// Local Ollama, an unresolvable Anthropic endpoint, and Gemini (a mock). Asks for `auto:cloud`.
async fn start_child(
    scratch: &Scratch,
    env: &[(&str, &str)],
    unset: &[&str],
) -> (Server, u16, Mock) {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let gem = spawn_compat().await;
    let port = free_port();
    let config = scratch.write(
        "config.toml",
        &format!(
            "[server]\nlisten = \"127.0.0.1:{port}\"\n\n\
             [router]\nlog_decisions = \"\"\n\n\
             [[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{local}\"]\nmodels = [\"not-pulled\"]\n\n\
             [[tiers]]\nname = \"cloud\"\nbackend = \"openai_compat\"\ndialect = \"anthropic\"\n\
             base_url = \"{UNRESOLVABLE_CLOUD}\"\napi_key = \"anthropic-key\"\nmodels = [\"claude-haiku-5-5\"]\n\n\
             [cloud.quota_fallback]\nbackend = \"openai_compat\"\ndialect = \"gemini\"\n\
             base_url = \"{gem}\"\napi_key = \"gemini-key\"\nmodels = [\"gemini-flash-latest\"]\n",
            local = local.url,
            gem = gem.url,
        ),
    );
    let mut cmd: Command = ai_router(scratch);
    cmd.arg("--config").arg(&config);
    for name in unset {
        cmd.env_remove(name);
    }
    for (name, value) in env {
        cmd.env(name, value);
    }
    let server = Server::start(&mut cmd, scratch);
    wait_healthy(port);
    (server, port, gem)
}

async fn ask_cloud(port: u16) -> reqwest::Response {
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test setup failed")
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .json(&json!({"model": "auto:cloud", "stream": false, "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .expect("test setup failed")
}

async fn ask_cloud_until_fallback(port: u16) -> reqwest::Response {
    for _ in 0..64 {
        let response = ask_cloud(port).await;
        assert_eq!(
            response.status(),
            200,
            "auto:cloud should find a working candidate"
        );
        if response
            .headers()
            .get("x-ai-router-tier")
            .is_some_and(|tier| tier == "cloud-fallback")
        {
            return response;
        }
        response.bytes().await.expect("test setup failed");
    }
    panic!("auto:cloud should eventually select the configured cloud fallback");
}

const PROXY_VARS: [&str; 4] = ["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"];

#[tokio::test]
async fn without_a_proxy_a_direct_probe_finds_the_internet_down() {
    let scratch = Scratch::new("net-direct");
    let (server, port, gem) = start_child(&scratch, &[], &PROXY_VARS).await;

    let r = ask_cloud_until_fallback(port).await;
    assert_eq!(r.headers()["x-ai-router-tier"], "cloud-fallback");
    let reason = r.headers()["x-ai-router-reason"]
        .to_str()
        .expect("test setup failed")
        .to_owned();
    assert!(reason.contains("offline"), "{reason}");

    // The second request reuses the cached probe result.
    let again = ask_cloud_until_fallback(port).await;
    assert_eq!(again.headers()["x-ai-router-tier"], "cloud-fallback");
    assert_eq!(gem.count("/v1/chat/completions"), 2);

    let (status, stderr) = server.stop();
    assert!(status.success(), "{stderr}");
}

#[tokio::test]
async fn a_proxy_in_the_environment_replaces_the_direct_probe() {
    let scratch = Scratch::new("net-proxy");
    // Nothing listens on port 9, so the request through the proxy fails to connect.
    let (server, port, _gem) = start_child(
        &scratch,
        &[("HTTPS_PROXY", "http://127.0.0.1:9")],
        &PROXY_VARS,
    )
    .await;

    let r = ask_cloud_until_fallback(port).await;
    assert_eq!(r.headers()["x-ai-router-tier"], "cloud-fallback");
    let reason = r.headers()["x-ai-router-reason"]
        .to_str()
        .expect("test setup failed")
        .to_owned();
    assert!(
        !reason.contains("offline"),
        "the proxy is trusted, so no direct probe: {reason}"
    );
    assert!(reason.contains("unreachable"), "{reason}");

    let (status, stderr) = server.stop();
    assert!(status.success(), "{stderr}");
}
