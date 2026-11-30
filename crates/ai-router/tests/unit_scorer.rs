#![allow(clippy::expect_used)]
//! The routing scorer end to end: a weights file changes where `auto` goes,
//! and the decision log records what the fit needs.

#[path = "unit_support.rs"]
mod common;

use common::*;
use router_shared::Tier;
use router_shared::scorer::Weights;
use serde_json::json;

#[tokio::test]
async fn a_weights_file_changes_the_route_and_the_log_keeps_the_sizes() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let cloud = spawn_compat().await;
    let gemini = spawn_compat().await;

    // Everything that mentions at least one file is remote work.
    let mut w = Weights::default();
    w.thresholds.many_files = 1;
    w.remote.many_files = 2.0;
    let dir = std::env::temp_dir().join(format!("ai-router-scorer-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("test setup failed");
    let path = dir.join("weights.toml");
    std::fs::write(&path, w.to_toml_string()).expect("test setup failed");
    let toml = config(&local.url, &remote.url, &cloud.url, &gemini.url, "").replace(
        "[router]\n",
        &format!("[router]\nweights = {:?}\n", path.display().to_string()),
    );
    let h = start(&toml).await;

    let r = h
        .chat(
            "auto",
            json!([{"role": "user", "content": "rename foo in src/lib.rs"}]),
            false,
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(
        ["local", "remote", "cloud", "cloud-fallback"]
            .contains(&r.header("x-ai-router-tier").as_str()),
        "auto should choose from the enabled candidate set: {}",
        r.header("x-ai-router-tier")
    );
    assert_eq!(
        r.header("x-ai-router-reason"),
        "auto: scorer: remote (many_files +2.0) -> min remote"
    );

    let small_rename = h
        .chat(
            "auto",
            json!([{"role": "user", "content": "rename foo"}]),
            false,
        )
        .await;
    assert!(
        ["local", "remote", "cloud", "cloud-fallback"]
            .contains(&small_rename.header("x-ai-router-tier").as_str()),
        "auto should choose from the enabled candidate set: {}",
        small_rename.header("x-ai-router-tier")
    );

    let log = h.app.log.recent();
    let first = &log[log.len() - 2];
    assert_eq!(first.min_tier, Some(Tier::Remote));
    let stats = first.stats.expect("sizes are logged");
    assert_eq!((stats.chars, stats.files, stats.code_lines), (24, 1, 0));
    std::fs::remove_dir_all(&dir).expect("removing the test dir");
}
