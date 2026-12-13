//! The reachability probe for cloud hosts. It depends on the proxy environment, so these run
//! the binary with that environment set explicitly, instead of inheriting the developer's.
//! The hostname is under `.invalid`, which never resolves, so the probe fails everywhere.

use crate::support as common;

use common::process::*;
use common::*;
use serde_json::json;
use std::process::Command;

const UNRESOLVABLE_CLOUD: &str = "https://api.anthropic.invalid/v1";

/// Local Ollama and an unresolvable Anthropic endpoint. The `standard` pool holds only the
/// cloud model, so `auto:cloud` can reach nothing but that endpoint.
async fn start_child(scratch: &Scratch, env: &[(&str, &str)], unset: &[&str]) -> (Server, u16) {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let config = scratch.write(
        "config.toml",
        &format!(
            "[server]\nlisten = \"127.0.0.1:0\"\n\n\
             [router]\nlog_decisions = \"\"\n\n\
             [[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{local}\"]\nmodels = [\"not-pulled\"]\n\n\
             [[provider.definition]]\nname = \"cloud\"\nbackend = \"openai_compat\"\n\
             base_url = \"{UNRESOLVABLE_CLOUD}\"\napi_key = \"anthropic-key\"\n\
             models = [{{ id = \"claude-haiku-5-5\" }}]\n\n\
             [[provider.definition]]\nname = \"unused\"\nenabled = false\nbackend = \"openai\"\nmodels = [{{ id = \"gpt-6-luna\" }}]\n\
             [[profiles]]\nname = \"standard\"\n\n\
             [[profiles.stages]]\nname = \"cloud\"\nprovider = \"cloud\"\nmodel = \"claude-haiku-5-5\"\n\n\
             [[profiles]]\nname = \"medium\"\n\n\
             [[profiles.stages]]\nname = \"medium-disabled\"\nprovider = \"unused\"\nalternate_providers = [\"anthropic\"]\nmodel = \"gpt-6-luna\"\n\n\
             [[profiles]]\nname = \"extra\"\n\n\
             [[profiles.stages]]\nname = \"extra-disabled\"\nprovider = \"unused\"\nalternate_providers = [\"anthropic\"]\nmodel = \"gpt-6-luna\"\n\n\
             [[profiles]]\nname = \"max\"\n\n\
             [[profiles.stages]]\nname = \"max-disabled\"\nprovider = \"unused\"\nalternate_providers = [\"anthropic\"]\nmodel = \"gpt-6-luna\"\n",
            local = local.url,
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
    let mut server = Server::start(&mut cmd, scratch);
    let port = server.wait_healthy();
    (server, port)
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

async fn attempts_of(response: reqwest::Response) -> String {
    let body: serde_json::Value = response.json().await.expect("test setup failed");
    body["error"]["attempts"].to_string()
}

const PROXY_VARS: [&str; 4] = ["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"];

#[tokio::test]
async fn without_a_proxy_a_direct_probe_finds_the_internet_down() {
    let scratch = Scratch::new("net-direct");
    let (server, port) = start_child(&scratch, &[], &PROXY_VARS).await;

    // `auto` skips the offline host; the cycle fallback then tries it for real and reports that failure.
    let r = ask_cloud(port).await;
    assert_eq!(
        r.status(),
        502,
        "the cloud host should be tried by the cycle fallback and fail"
    );
    let attempts = attempts_of(r).await;
    assert!(
        attempts.contains("skipped (offline)") && attempts.contains("unreachable"),
        "the direct probe should mark the cloud host offline and the fallback should report its real failure: {attempts}"
    );

    // The second request is skipped again, now by the breaker the first failure opened.
    let again = ask_cloud(port).await;
    assert_eq!(
        again.status(),
        502,
        "the cloud host should still fail on the next request"
    );
    let again_attempts = attempts_of(again).await;
    assert!(
        again_attempts.contains("skipped (circuit open") && again_attempts.contains("unreachable"),
        "{again_attempts}"
    );

    let (status, stderr) = server.stop();
    assert!(status.success(), "{stderr}");
}

#[tokio::test]
async fn a_proxy_in_the_environment_replaces_the_direct_probe() {
    let scratch = Scratch::new("net-proxy");
    // Nothing listens on port 9, so the request through the proxy fails to connect.
    let (server, port) = start_child(
        &scratch,
        &[("HTTPS_PROXY", "http://127.0.0.1:9")],
        &PROXY_VARS,
    )
    .await;

    let r = ask_cloud(port).await;
    assert_eq!(
        r.status(),
        502,
        "a refused proxy connection should fail the only candidate as an upstream error"
    );
    let attempts = attempts_of(r).await;
    assert!(
        !attempts.contains("offline"),
        "the proxy is trusted, so no direct probe: {attempts}"
    );
    assert!(attempts.contains("unreachable"), "{attempts}");

    let (status, stderr) = server.stop();
    assert!(status.success(), "{stderr}");
}
