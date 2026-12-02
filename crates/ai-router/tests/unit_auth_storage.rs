#![allow(clippy::expect_used)]
//! Authentication and persistent-storage behavior through the real binary and HTTP API.

#[path = "unit_support.rs"]
mod common;

use common::process::{Scratch, Server, ai_router, free_port, run, wait_healthy};
use common::{QWEN, spawn_ollama};
use lumen_flashkv::{Db, DbOptions};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const AUTH_ENV: &str = "AI_ROUTER_AUTH_SECRET";
const MASTER_SECRET: &str = "test-only-master-secret";
const PROMPT: &str = "private-prompt-for-storage-test";
const LEGACY_SENTINEL: &str = "previously-logged-private-decision";

fn storage_sentinel() -> String {
    let mut sentinel = String::with_capacity(2048);
    for _ in 0..64 {
        sentinel.push_str(&uuid::Uuid::new_v4().simple().to_string());
    }
    sentinel
}

fn write_keys(scratch: &Scratch, secret: &str) {
    scratch.write(
        ".ai-router-rs/apikeys.toml",
        &format!("[keys]\n{AUTH_ENV} = \"{secret}\"\n"),
    );
}

#[derive(Clone, Copy)]
enum Protection {
    None,
    Auth,
    AuthAndEncryption,
}

fn config_text(
    listen: u16,
    host: &str,
    log_path: &Path,
    cache_path: Option<&Path>,
    protection: Protection,
) -> String {
    let auth = match protection {
        Protection::None => String::new(),
        Protection::Auth => format!("auth_secret_env = \"{AUTH_ENV}\"\n"),
        Protection::AuthAndEncryption => {
            format!("auth_secret_env = \"{AUTH_ENV}\"\nencrypt_storage = true\n")
        }
    };
    let cache = cache_path.map_or_else(String::new, |path| {
        format!("\n[cache]\npath = \"{}\"\n", path.display())
    });
    format!(
        "[server]\nlisten = \"127.0.0.1:{listen}\"\n{auth}\n\
         [router]\nlog_decisions = \"{}\"\nfirst_event_timeout_seconds = 10\n\
         [[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{host}\"]\n\
         models = [\"{QWEN}\"]\n{}\n{cache}",
        log_path.display(),
        common::DISABLED_LEVEL_PROFILES
    )
}

fn write_config(
    scratch: &Scratch,
    name: &str,
    listen: u16,
    host: &str,
    log_path: &Path,
    cache_path: Option<&Path>,
    protection: Protection,
) -> PathBuf {
    scratch.write(
        name,
        &config_text(listen, host, log_path, cache_path, protection),
    )
}

fn invoke(
    scratch: &Scratch,
    config: &Path,
    argument: &str,
) -> (std::process::ExitStatus, String, String) {
    let mut command = ai_router(scratch);
    command
        .arg("--config")
        .arg(config)
        .arg(argument)
        .env_remove(AUTH_ENV);
    run(&mut command, scratch)
}

fn print_token(scratch: &Scratch, config: &Path) -> String {
    let (status, stdout, stderr) = invoke(scratch, config, "--print-token");
    assert!(status.success(), "{stderr}");
    let token = stdout.trim().to_owned();
    assert!(
        !token.is_empty(),
        "the derived bearer token should be printed"
    );
    token
}

fn start_server(scratch: &Scratch, config: &Path) -> Server {
    let mut command = ai_router(scratch);
    command.arg("--config").arg(config).env_remove(AUTH_ENV);
    Server::start(&mut command, scratch)
}

async fn get_status_with_authorization(port: u16, path: &str, authorization: Option<&str>) -> u16 {
    let client = reqwest::Client::new();
    let mut request = client.get(format!("http://127.0.0.1:{port}{path}"));
    if let Some(value) = authorization {
        request = request.header(reqwest::header::AUTHORIZATION, value);
    }
    request
        .send()
        .await
        .expect("the request should reach the local router")
        .status()
        .as_u16()
}

async fn get_status(port: u16, path: &str, token: Option<&str>) -> u16 {
    let authorization = token.map(|bearer| format!("Bearer {bearer}"));
    get_status_with_authorization(port, path, authorization.as_deref()).await
}

async fn router_status(port: u16, token: Option<&str>) -> Value {
    let client = reqwest::Client::new();
    let mut request = client.get(format!("http://127.0.0.1:{port}/v1/router/status"));
    if let Some(bearer) = token {
        request = request.bearer_auth(bearer);
    }
    request
        .send()
        .await
        .expect("the status request should reach the local router")
        .json()
        .await
        .expect("the router status should be valid JSON")
}

async fn post_chat(port: u16, token: Option<&str>, prompt: &str) -> (u16, String) {
    let client = reqwest::Client::new();
    let mut request = client
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .json(&json!({
            "model": format!("local/{QWEN}"),
            "messages": [{"role": "user", "content": prompt}],
            "stream": false
        }));
    if let Some(bearer) = token {
        request = request.bearer_auth(bearer);
    }
    let response = request
        .send()
        .await
        .expect("the chat request should reach the local router");
    let status = response.status().as_u16();
    let body = response
        .text()
        .await
        .expect("the router response should be readable");
    (status, body)
}

fn tree_contains(path: &Path, needle: &[u8]) -> bool {
    if path.is_file() {
        let content = std::fs::read(path).expect("cache files should be readable");
        return content.windows(needle.len()).any(|window| window == needle);
    }
    if !path.exists() {
        return false;
    }
    for entry in std::fs::read_dir(path).expect("cache directory should be readable") {
        let child = entry.expect("cache directory entries should be readable");
        if tree_contains(&child.path(), needle) {
            return true;
        }
    }
    false
}

fn cache_contains_response(path: &Path, response: &str) -> bool {
    let split = response.len() / 2;
    tree_contains(path, &response.as_bytes()[..split])
        && tree_contains(path, &response.as_bytes()[split..])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auth_uses_the_key_file_and_the_printed_derived_token() {
    let scratch = Scratch::new("derived-auth");
    write_keys(&scratch, MASTER_SECRET);
    let port = free_port();
    let log_path = scratch.path("decisions.jsonl");
    let config = write_config(
        &scratch,
        "config.toml",
        port,
        "http://127.0.0.1:9",
        &log_path,
        None,
        Protection::Auth,
    );

    let token = print_token(&scratch, &config);
    assert_ne!(
        token, MASTER_SECRET,
        "the master secret must not be the client token"
    );

    let server = start_server(&scratch, &config);
    wait_healthy(port);
    assert_eq!(get_status(port, "/health", None).await, 200);
    assert_eq!(get_status(port, "/v1/models", None).await, 401);
    assert_eq!(
        get_status(port, "/v1/router/status", None).await,
        401,
        "router status must also require authentication"
    );
    assert_eq!(get_status(port, "/v1/models", Some(&token)).await, 200);
    assert_eq!(
        get_status(port, "/v1/models", Some(MASTER_SECRET)).await,
        401,
        "the master secret must not authenticate as a bearer token"
    );

    let mut wrong_token = token.clone();
    assert!(
        wrong_token.pop().is_some(),
        "the derived token is not empty"
    );
    wrong_token.push(if token.ends_with('0') { '1' } else { '0' });
    assert_eq!(
        get_status(port, "/v1/models", Some(&wrong_token)).await,
        401,
        "a same-length token that differs must be rejected"
    );
    assert_eq!(
        get_status_with_authorization(port, "/v1/models", Some("Bearer ")).await,
        401,
        "an empty bearer value must be rejected"
    );
    assert_eq!(
        get_status_with_authorization(port, "/v1/models", Some(&token)).await,
        401,
        "a token without the Bearer scheme must be rejected"
    );
    let (rejected_status, rejected_body) = post_chat(port, Some(&wrong_token), PROMPT).await;
    assert_eq!(rejected_status, 401, "{rejected_body}");
    let (status, stderr) = server.stop();
    assert!(status.success(), "{stderr}");
}

#[test]
fn derived_token_is_stable_for_a_known_secret() {
    let scratch = Scratch::new("known-answer-token");
    write_keys(&scratch, MASTER_SECRET);
    let config = write_config(
        &scratch,
        "config.toml",
        free_port(),
        "http://127.0.0.1:9",
        &scratch.path("decisions.jsonl"),
        None,
        Protection::Auth,
    );
    assert_eq!(
        print_token(&scratch, &config),
        "63e23ae4717a20ed09d1a2a56f560ff53cd5172358532fa296d9ee726396c783",
        "the HKDF-SHA256 bearer token must not change between releases"
    );
}

#[test]
fn print_token_requires_auth_configuration() {
    let scratch = Scratch::new("print-token-without-auth");
    let config = write_config(
        &scratch,
        "config.toml",
        free_port(),
        "http://127.0.0.1:9",
        &scratch.path("decisions.jsonl"),
        None,
        Protection::None,
    );
    let (status, _, stderr) = invoke(&scratch, &config, "--print-token");
    assert!(!status.success(), "printing a missing token must fail");
    assert!(
        stderr.contains("--print-token requires [server].auth_secret_env"),
        "the missing auth configuration should be explained: {stderr}"
    );
}

#[test]
fn configured_auth_without_a_resolvable_secret_fails_startup() {
    let scratch = Scratch::new("missing-auth-secret");
    let port = free_port();
    let log_path = scratch.path("decisions.jsonl");
    let config = write_config(
        &scratch,
        "config.toml",
        port,
        "http://127.0.0.1:9",
        &log_path,
        None,
        Protection::Auth,
    );
    let (status, _, stderr) = invoke(&scratch, &config, "--check");
    assert!(!status.success(), "configured auth without a key must fail");
    assert!(stderr.contains(AUTH_ENV), "{stderr}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn opted_in_storage_is_encrypted_and_cache_rows_are_secret_bound() {
    let scratch = Scratch::new("encrypted-storage");
    let mock = spawn_ollama(&[QWEN], &[]).await;
    let response_text = storage_sentinel();
    mock.set(|behavior| behavior.reply = common::Reply::Text(response_text.clone()));
    let log_path = scratch.path("decisions.jsonl");
    let cache_path = scratch.path("private/cache");
    std::fs::write(
        &log_path,
        format!("{{\"message\":\"{LEGACY_SENTINEL}\"}}\n"),
    )
    .expect("a prior plaintext decision log should be written");

    write_keys(&scratch, MASTER_SECRET);
    let first_port = free_port();
    let first_config = write_config(
        &scratch,
        "first.toml",
        first_port,
        &mock.url,
        &log_path,
        Some(&cache_path),
        Protection::AuthAndEncryption,
    );
    let first_token = print_token(&scratch, &first_config);
    let first_server = start_server(&scratch, &first_config);
    wait_healthy(first_port);
    let (first_status, first_body) = post_chat(first_port, Some(&first_token), PROMPT).await;
    assert_eq!(first_status, 200, "{first_body}");
    let first_cache = router_status(first_port, Some(&first_token)).await;
    assert_eq!(first_cache["cache"]["on_disk"], true, "{first_cache}");
    let (first_exit, first_stderr) = first_server.stop();
    assert!(first_exit.success(), "{first_stderr}");

    let encrypted_log = std::fs::read_to_string(&log_path).expect("the decision log should exist");
    assert!(
        !encrypted_log.contains(PROMPT),
        "encrypted decision logs must not contain the user prompt in plaintext"
    );
    assert!(
        !encrypted_log.contains(LEGACY_SENTINEL),
        "opting into encryption must encrypt prior plaintext decision-log records too"
    );
    assert!(
        !cache_contains_response(&cache_path, &response_text),
        "encrypted cache files must not contain model output in plaintext"
    );

    write_keys(&scratch, "a-different-master-secret");
    let second_port = free_port();
    let second_config = write_config(
        &scratch,
        "second.toml",
        second_port,
        &mock.url,
        &log_path,
        Some(&cache_path),
        Protection::AuthAndEncryption,
    );
    let second_token = print_token(&scratch, &second_config);
    let second_server = start_server(&scratch, &second_config);
    wait_healthy(second_port);
    let (second_status, second_body) = post_chat(second_port, Some(&second_token), PROMPT).await;
    assert_eq!(second_status, 200, "{second_body}");
    let (second_exit, second_stderr) = second_server.stop();
    assert!(second_exit.success(), "{second_stderr}");
    assert_eq!(
        mock.count("/api/chat"),
        2,
        "a cache entry encrypted with another secret must be treated as a miss"
    );
}

#[test]
fn encrypted_decision_log_migration_reports_invalid_paths() {
    let scratch = Scratch::new("encrypted-log-migration-errors");
    write_keys(&scratch, MASTER_SECRET);
    let mock_url = "http://127.0.0.1:1";
    let directory = scratch.path("decision-log-directory");
    std::fs::create_dir(&directory).expect("the decision-log directory should be created");

    for (name, log_path, expected) in [
        ("directory.toml", directory.as_path(), "Is a directory"),
        ("no-filename.toml", Path::new("/"), "must name a file"),
    ] {
        let config = write_config(
            &scratch,
            name,
            free_port(),
            mock_url,
            log_path,
            None,
            Protection::AuthAndEncryption,
        );
        let mut command = ai_router(&scratch);
        command.arg("--config").arg(config).env_remove(AUTH_ENV);
        let (status, _, stderr) = run(&mut command, &scratch);
        assert!(
            !status.success(),
            "invalid encrypted log path {log_path:?} should prevent startup"
        );
        assert!(
            stderr.contains(expected),
            "startup should report the decision-log migration failure: {stderr}"
        );
    }

    let leftovers = std::fs::read_dir(scratch.path("."))
        .expect("the scratch directory should be readable")
        .map(|entry| entry.expect("each scratch directory entry should be readable"))
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
        .count();
    assert_eq!(
        leftovers, 0,
        "a failed migration should remove its temporary log file"
    );
}

#[test]
fn encrypted_decision_log_rejects_a_file_as_its_parent() {
    let scratch = Scratch::new("encrypted-log-file-parent");
    write_keys(&scratch, MASTER_SECRET);
    let parent_file = scratch.write("not-a-directory", LEGACY_SENTINEL);
    let log_path = parent_file.join("decisions.jsonl");
    let config = write_config(
        &scratch,
        "file-parent.toml",
        free_port(),
        "http://127.0.0.1:1",
        &log_path,
        None,
        Protection::AuthAndEncryption,
    );
    let mut command = ai_router(&scratch);
    command.arg("--config").arg(config).env_remove(AUTH_ENV);
    let (status, _, stderr) = run(&mut command, &scratch);
    assert!(
        !status.success() && stderr.contains("Not a directory"),
        "an unreadable migration source should prevent startup with its I/O error: {stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(parent_file).expect("the parent file should remain readable"),
        LEGACY_SENTINEL,
        "a failed migration must leave the obstructing file unchanged"
    );
}

#[cfg(unix)]
#[test]
fn encrypted_decision_log_preserves_source_when_temporary_creation_fails() {
    let scratch = Scratch::new("encrypted-log-temp-creation");
    write_keys(&scratch, MASTER_SECRET);
    // The source fits the filesystem's filename limit, but the migration suffix does not.
    let log_path = scratch.write(&"d".repeat(255), LEGACY_SENTINEL);
    let config = write_config(
        &scratch,
        "long-log-name.toml",
        free_port(),
        "http://127.0.0.1:1",
        &log_path,
        None,
        Protection::AuthAndEncryption,
    );
    let mut command = ai_router(&scratch);
    command.arg("--config").arg(config).env_remove(AUTH_ENV);
    let (status, _, stderr) = run(&mut command, &scratch);
    assert!(
        !status.success() && stderr.to_ascii_lowercase().contains("file name too long"),
        "temporary log creation should fail before serving requests: {stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(log_path)
            .expect("the original decision log should remain readable"),
        LEGACY_SENTINEL,
        "a temporary-file creation failure must preserve the original log"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn encrypted_decision_log_migrates_a_relative_path() {
    let scratch = Scratch::new("encrypted-relative-log-migration");
    let mock = spawn_ollama(&[QWEN], &[]).await;
    let relative_log = PathBuf::from("relative-decisions.jsonl");
    let log_path = scratch.path("relative-decisions.jsonl");
    std::fs::write(&log_path, format!("{{\"message\":\"{LEGACY_SENTINEL}\"}}"))
        .expect("a prior plaintext decision log should be written");
    write_keys(&scratch, MASTER_SECRET);

    let port = free_port();
    let config = write_config(
        &scratch,
        "relative-log.toml",
        port,
        &mock.url,
        &relative_log,
        None,
        Protection::AuthAndEncryption,
    );
    let _token = print_token(&scratch, &config);
    let server = start_server(&scratch, &config);
    wait_healthy(port);
    let (exit, stderr) = server.stop();
    assert!(exit.success(), "{stderr}");

    let migrated = std::fs::read_to_string(&log_path).expect("the migrated log should exist");
    assert!(
        migrated.starts_with("ai-router-v1:"),
        "a relative log path should migrate to the encrypted format"
    );
    assert!(
        !migrated.contains(LEGACY_SENTINEL),
        "migrating a relative log path must remove plaintext decision data"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn encrypted_cache_round_trips_and_purges_invalid_envelopes() {
    let scratch = Scratch::new("encrypted-cache-round-trip");
    let mock = spawn_ollama(&[QWEN], &[]).await;
    let log_path = scratch.path("decisions.jsonl");
    let cache_path = scratch.path("cache");
    write_keys(&scratch, MASTER_SECRET);

    let first_port = free_port();
    let first_config = write_config(
        &scratch,
        "first.toml",
        first_port,
        &mock.url,
        &log_path,
        Some(&cache_path),
        Protection::AuthAndEncryption,
    );
    let first_token = print_token(&scratch, &first_config);
    let first_server = start_server(&scratch, &first_config);
    wait_healthy(first_port);
    let (first_status, first_body) = post_chat(first_port, Some(&first_token), PROMPT).await;
    assert_eq!(
        first_status, 200,
        "the first request should populate cache: {first_body}"
    );
    let (first_exit, first_stderr) = first_server.stop();
    assert!(
        first_exit.success(),
        "the first server should stop: {first_stderr}"
    );

    let second_port = free_port();
    let second_config = write_config(
        &scratch,
        "second.toml",
        second_port,
        &mock.url,
        &log_path,
        Some(&cache_path),
        Protection::AuthAndEncryption,
    );
    let second_token = print_token(&scratch, &second_config);
    let second_server = start_server(&scratch, &second_config);
    wait_healthy(second_port);
    let (second_status, second_body) = post_chat(second_port, Some(&second_token), PROMPT).await;
    assert_eq!(
        second_status, 200,
        "the reopened encrypted cache should serve: {second_body}"
    );
    let (second_exit, second_stderr) = second_server.stop();
    assert!(
        second_exit.success(),
        "the second server should stop: {second_stderr}"
    );
    assert_eq!(
        mock.count("/api/chat"),
        1,
        "the same storage key should decrypt and serve the cache row"
    );

    // Envelope layout: version byte, 12-byte nonce, ciphertext ending in a 16-byte tag.
    let unknown_version = vec![0x02];
    let truncated_nonce = vec![0x01; 6];
    let mut truncated_tag = vec![0x01; 13];
    truncated_tag.extend_from_slice(&[0; 8]);
    let corruptions = [
        ("unknown version", unknown_version),
        ("truncated nonce", truncated_nonce),
        ("truncated tag", truncated_tag),
    ];
    for (round, (label, envelope)) in corruptions.iter().enumerate() {
        let db = Db::open(&cache_path, DbOptions::default()).expect("the disk cache should open");
        let rows = db
            .scan(&[], None)
            .expect("the encrypted cache rows should be readable");
        assert_eq!(
            rows.len(),
            1,
            "one cached response should be present before the {label} round"
        );
        for (key, _) in rows {
            db.put(&key, envelope)
                .expect("the corrupt envelope should be written");
        }
        drop(db);

        let port = free_port();
        let config = write_config(
            &scratch,
            &format!("corrupt-{round}.toml"),
            port,
            &mock.url,
            &log_path,
            Some(&cache_path),
            Protection::AuthAndEncryption,
        );
        let token = print_token(&scratch, &config);
        let server = start_server(&scratch, &config);
        wait_healthy(port);
        let (status, body) = post_chat(port, Some(&token), PROMPT).await;
        assert_eq!(
            status, 200,
            "a cache row with an {label} should become a miss: {body}"
        );
        let (exit, stderr) = server.stop();
        assert!(exit.success(), "the {label} server should stop: {stderr}");
        assert_eq!(
            mock.count("/api/chat"),
            round + 2,
            "an envelope with an {label} should be purged and recomputed"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unauthenticated_decision_logs_and_cache_remain_plaintext() {
    assert_plaintext_storage("plaintext-storage", Protection::None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn authentication_alone_keeps_decision_logs_and_cache_plaintext() {
    assert_plaintext_storage("auth-only-storage", Protection::Auth).await;
}

async fn assert_plaintext_storage(name: &str, protection: Protection) {
    let scratch = Scratch::new(name);
    let mock = spawn_ollama(&[QWEN], &[]).await;
    let response_text = storage_sentinel();
    mock.set(|behavior| behavior.reply = common::Reply::Text(response_text.clone()));
    let port = free_port();
    let log_path = scratch.path("decisions.jsonl");
    let cache_path = scratch.path("cache");
    let config = write_config(
        &scratch,
        "config.toml",
        port,
        &mock.url,
        &log_path,
        Some(&cache_path),
        protection,
    );
    let token = if matches!(protection, Protection::Auth) {
        write_keys(&scratch, MASTER_SECRET);
        Some(print_token(&scratch, &config))
    } else {
        None
    };
    let server = start_server(&scratch, &config);
    wait_healthy(port);
    let (status, body) = post_chat(port, token.as_deref(), PROMPT).await;
    assert_eq!(status, 200, "{body}");
    let cache_status = router_status(port, token.as_deref()).await;
    assert_eq!(cache_status["cache"]["on_disk"], true, "{cache_status}");
    let (exit, stderr) = server.stop();
    assert!(exit.success(), "{stderr}");

    assert!(
        std::fs::read_to_string(&log_path)
            .expect("the decision log should exist")
            .contains(PROMPT),
        "without opting into encryption, decision logs retain their current plaintext format"
    );
    assert!(
        cache_contains_response(&cache_path, &response_text),
        "without opting into encryption, disk cache values retain their current plaintext format"
    );
}
