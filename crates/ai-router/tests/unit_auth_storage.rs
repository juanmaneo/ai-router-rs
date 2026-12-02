#![allow(clippy::expect_used)]
//! Authentication and persistent storage through the CLI and public HTTP server APIs.

use crate::support as common;

use ai_router::config::{Config, ServerConfig};
use ai_router::router::App;
use common::process::{Scratch, Server, ai_router, run};
use common::{QWEN, spawn_ollama};

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};
use std::sync::Arc;
use std::time::Duration;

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
    AuthWithoutEncryption,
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
        Protection::AuthWithoutEncryption => {
            format!("auth_secret_env = \"{AUTH_ENV}\"\nencrypt_storage = false\n")
        }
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

#[derive(Debug, thiserror::Error)]
enum AuthServerError {
    #[error(transparent)]
    Environment(#[from] std::env::VarError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Config(#[from] ai_router::config::ConfigError),
    #[error(transparent)]
    App(#[from] ai_router::router::AppError),
    #[error(transparent)]
    Initialize(#[from] tokio::task::JoinError),
}

// A separate process isolates HOME and the cached key file without mutating test-runner globals.
// The listener stays bound from port allocation through serving: there is no free-port race.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "child-process server fixture, launched by start_server"]
async fn auth_storage_server_process() -> Result<(), AuthServerError> {
    let config_path = PathBuf::from(std::env::var("AI_ROUTER_AUTH_STORAGE_TEST_CONFIG")?);
    let ready_path = config_path.with_extension("port");
    let pending_path = config_path.with_extension("port.pending");
    let app = tokio::task::spawn_blocking(move || -> Result<App, AuthServerError> {
        let config = Config::load(&config_path)?;
        Ok(App::new(config)?)
    })
    .await??;
    let shared_app = Arc::new(app);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
    // Publish atomically only after both the socket and shutdown handler are ready.
    tokio::fs::write(&pending_path, address.port().to_string()).await?;
    tokio::fs::rename(&pending_path, &ready_path).await?;
    let serving = axum::serve(
        listener,
        ai_router::server::build_router(Arc::clone(&shared_app)),
    )
    .with_graceful_shutdown(async move {
        interrupt.recv().await;
    })
    .into_future();
    tokio::pin!(serving);
    tokio::select! {
        result = &mut serving => result?,
        () = Arc::clone(&shared_app).run_ollama_background() => serving.await?,
    }
    Ok(())
}

async fn start_server(scratch: &Arc<Scratch>, config: &Path) -> (Server, u16) {
    // Strip the crate name so this works as either a standalone test or an integration module.
    let (_, child_test) = concat!(module_path!(), "::auth_storage_server_process")
        .split_once("::")
        .expect("the fixture name should include its crate");
    let mut command = Command::new(
        std::env::current_exe().expect("the integration test executable should be available"),
    );
    command
        .args([
            "--exact",
            child_test,
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .current_dir(&scratch.0)
        .env("HOME", &scratch.0)
        .env("AI_ROUTER_AUTH_STORAGE_TEST_CONFIG", config)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("AI_ROUTER_CONFIG")
        .env_remove("RUST_LOG")
        .env_remove(AUTH_ENV);
    let server_scratch = Arc::clone(scratch);
    let server = tokio::task::spawn_blocking(move || Server::start(&mut command, &server_scratch))
        .await
        .expect("the server startup task should finish");
    let ready_path = config.with_extension("port");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        match tokio::fs::read_to_string(&ready_path).await {
            Ok(port_text) => {
                let port = port_text.parse().expect("the bound port should be a u16");
                return (server, port);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "the auth-storage server did not publish its bound port; see {}: {error}",
                    scratch.path("stderr.log").display()
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Err(error) => panic!("the bound port should be readable: {error}"),
        }
    }
}

async fn stop_server(server: Server) -> (ExitStatus, String) {
    tokio::task::spawn_blocking(move || server.stop())
        .await
        .expect("the server shutdown task should finish")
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

async fn cache_contains_response(path: &Path, response: &str) -> bool {
    let cache_path = path.to_owned();
    let response_text = response.to_owned();
    tokio::task::spawn_blocking(move || {
        let split = response_text.len() / 2;
        tree_contains(&cache_path, &response_text.as_bytes()[..split])
            && tree_contains(&cache_path, &response_text.as_bytes()[split..])
    })
    .await
    .expect("the cache inspection task should finish")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auth_uses_the_key_file_and_the_printed_derived_token() {
    let (scratch, config, token) = tokio::task::spawn_blocking(|| {
        let scratch = Arc::new(Scratch::new("derived-auth"));
        write_keys(&scratch, MASTER_SECRET);
        let log_path = scratch.path("decisions.jsonl");
        let config = write_config(
            &scratch,
            "config.toml",
            0,
            "http://127.0.0.1:9",
            &log_path,
            None,
            Protection::Auth,
        );
        let token = print_token(&scratch, &config);
        (scratch, config, token)
    })
    .await
    .expect("the auth setup task should finish");
    assert_ne!(
        token, MASTER_SECRET,
        "the master secret must not be the client token"
    );

    let (server, port) = start_server(&scratch, &config).await;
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
    let (status, stderr) = stop_server(server).await;
    assert!(status.success(), "{stderr}");
    tokio::task::spawn_blocking(move || drop(scratch))
        .await
        .expect("the auth cleanup task should finish");
}

#[test]
fn derived_token_is_stable_for_a_known_secret() {
    let scratch = Scratch::new("known-answer-token");
    write_keys(&scratch, MASTER_SECRET);
    let config = write_config(
        &scratch,
        "config.toml",
        0,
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
        0,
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
    let log_path = scratch.path("decisions.jsonl");
    let config = write_config(
        &scratch,
        "config.toml",
        0,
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
    let mock = spawn_ollama(&[QWEN], &[]).await;
    let response_text = storage_sentinel();
    mock.set(|behavior| behavior.reply = common::Reply::Text(response_text.clone()));
    let first_host = mock.url.clone();
    let (scratch, log_path, cache_path, first_config, first_token) =
        tokio::task::spawn_blocking(move || {
            let scratch = Arc::new(Scratch::new("encrypted-storage"));
            let log_path = scratch.path("decisions.jsonl");
            let cache_path = scratch.path("private/cache");
            write_keys(&scratch, MASTER_SECRET);
            let config = write_config(
                &scratch,
                "first.toml",
                0,
                &first_host,
                &log_path,
                Some(&cache_path),
                Protection::AuthAndEncryption,
            );
            let token = print_token(&scratch, &config);
            (scratch, log_path, cache_path, config, token)
        })
        .await
        .expect("the encrypted storage setup task should finish");
    let (first_server, first_port) = start_server(&scratch, &first_config).await;
    let (first_status, first_body) = post_chat(first_port, Some(&first_token), PROMPT).await;
    assert_eq!(first_status, 200, "{first_body}");
    let first_cache = router_status(first_port, Some(&first_token)).await;
    assert_eq!(first_cache["cache"]["on_disk"], true, "{first_cache}");
    let (first_exit, first_stderr) = stop_server(first_server).await;
    assert!(first_exit.success(), "{first_stderr}");

    let encrypted_log = tokio::fs::read_to_string(&log_path)
        .await
        .expect("the decision log should exist");
    assert!(
        !encrypted_log.contains(PROMPT),
        "encrypted decision logs must not contain the user prompt in plaintext"
    );

    assert!(
        !cache_contains_response(&cache_path, &response_text).await,
        "encrypted cache files must not contain model output in plaintext"
    );

    let rotated_scratch = Arc::clone(&scratch);
    let rotated_host = mock.url.clone();
    let (second_config, second_token) = tokio::task::spawn_blocking(move || {
        write_keys(&rotated_scratch, "a-different-master-secret");
        // The first log only authenticates under the first secret, so a rotated secret must not
        // append to it; the second run gets its own log and only shares the cache directory.
        let rotated_config = write_config(
            &rotated_scratch,
            "rotated.toml",
            0,
            &rotated_host,
            &log_path,
            Some(&cache_path),
            Protection::AuthAndEncryption,
        );
        let mut rotated = ai_router(&rotated_scratch);
        rotated
            .arg("--config")
            .arg(rotated_config)
            .env_remove(AUTH_ENV);
        let (rotated_status, _, rotated_stderr) = run(&mut rotated, &rotated_scratch);
        assert!(
            !rotated_status.success() && rotated_stderr.contains("unauthenticated records"),
            "a rotated secret must refuse the log sealed under the previous secret: {rotated_stderr}"
        );

        let config = write_config(
            &rotated_scratch,
            "second.toml",
            0,
            &rotated_host,
            &rotated_scratch.path("second-decisions.jsonl"),
            Some(&cache_path),
            Protection::AuthAndEncryption,
        );
        let token = print_token(&rotated_scratch, &config);
        (config, token)
    })
    .await
    .expect("the rotated secret setup task should finish");
    let (second_server, second_port) = start_server(&scratch, &second_config).await;
    let (second_status, second_body) = post_chat(second_port, Some(&second_token), PROMPT).await;
    assert_eq!(second_status, 200, "{second_body}");
    let (second_exit, second_stderr) = stop_server(second_server).await;
    assert!(second_exit.success(), "{second_stderr}");
    assert_eq!(
        mock.count("/api/chat"),
        2,
        "a cache entry encrypted with another secret must be treated as a miss"
    );
    tokio::task::spawn_blocking(move || drop(scratch))
        .await
        .expect("the encrypted storage cleanup task should finish");
}

#[test]
fn encrypted_decision_log_rejects_existing_plaintext_without_rewriting_it() {
    let scratch = Scratch::new("encrypted-log-existing-plaintext");
    write_keys(&scratch, MASTER_SECRET);
    let log_path = scratch.write("decisions.jsonl", LEGACY_SENTINEL);
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("the rejection test should reserve a listening port");
    let config = write_config(
        &scratch,
        "config.toml",
        listener
            .local_addr()
            .expect("the reserved address should be available")
            .port(),
        "http://127.0.0.1:1",
        &log_path,
        None,
        Protection::AuthAndEncryption,
    );
    let mut command = ai_router(&scratch);
    command.arg("--config").arg(config).env_remove(AUTH_ENV);
    let (status, _, stderr) = run(&mut command, &scratch);
    drop(listener);

    assert!(
        !status.success(),
        "plaintext logs must not be mixed with encrypted records"
    );
    assert!(
        stderr.contains("existing decision log contains plaintext"),
        "startup should explain that the existing plaintext log is incompatible with encryption: {stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(log_path)
            .expect("the original decision log should remain readable"),
        LEGACY_SENTINEL,
        "enabling encryption must preserve an existing plaintext log without rewriting it"
    );
}

#[test]
fn encrypted_decision_log_rejects_forged_envelopes_without_rewriting_them() {
    let scratch = Scratch::new("encrypted-log-forged-envelope");
    write_keys(&scratch, MASTER_SECRET);
    // Well-formed hex with the right prefix and length, but not sealed under the storage key.
    let forged = format!("ai-router-v1:{}\n", "ab".repeat(64));
    let log_path = scratch.write("decisions.jsonl", &forged);
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("the rejection test should reserve a listening port");
    let config = write_config(
        &scratch,
        "config.toml",
        listener
            .local_addr()
            .expect("the reserved address should be available")
            .port(),
        "http://127.0.0.1:1",
        &log_path,
        None,
        Protection::AuthAndEncryption,
    );
    let mut command = ai_router(&scratch);
    command.arg("--config").arg(config).env_remove(AUTH_ENV);
    let (status, _, stderr) = run(&mut command, &scratch);
    drop(listener);

    assert!(
        !status.success(),
        "an unauthenticated encrypted-looking record must stop startup before records are appended"
    );
    assert!(
        stderr.contains("unauthenticated records"),
        "startup should name the unauthenticated record: {stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(log_path)
            .expect("the original decision log should remain readable"),
        forged,
        "a forged record must be left in place, not overwritten or extended"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn encrypted_cache_round_trips_and_purges_invalid_envelopes() {
    let mock = spawn_ollama(&[QWEN], &[]).await;
    let first_host = mock.url.clone();
    let (scratch, first_config, first_token) = tokio::task::spawn_blocking(move || {
        let scratch = Arc::new(Scratch::new("encrypted-cache-round-trip"));
        write_keys(&scratch, MASTER_SECRET);
        let config = write_config(
            &scratch,
            "first.toml",
            0,
            &first_host,
            &scratch.path("decisions.jsonl"),
            Some(&scratch.path("cache")),
            Protection::AuthAndEncryption,
        );
        let token = print_token(&scratch, &config);
        (scratch, config, token)
    })
    .await
    .expect("the encrypted cache setup task should finish");
    let (first_server, first_port) = start_server(&scratch, &first_config).await;
    let (first_status, first_body) = post_chat(first_port, Some(&first_token), PROMPT).await;
    assert_eq!(
        first_status, 200,
        "the first request should populate cache: {first_body}"
    );
    let (first_exit, first_stderr) = stop_server(first_server).await;
    assert!(
        first_exit.success(),
        "the first server should stop: {first_stderr}"
    );

    let second_scratch = Arc::clone(&scratch);
    let second_host = mock.url.clone();
    let (second_config, second_token) = tokio::task::spawn_blocking(move || {
        let config = write_config(
            &second_scratch,
            "second.toml",
            0,
            &second_host,
            &second_scratch.path("decisions.jsonl"),
            Some(&second_scratch.path("cache")),
            Protection::AuthAndEncryption,
        );
        let token = print_token(&second_scratch, &config);
        (config, token)
    })
    .await
    .expect("the cache reopen setup task should finish");
    let (second_server, second_port) = start_server(&scratch, &second_config).await;
    let (second_status, second_body) = post_chat(second_port, Some(&second_token), PROMPT).await;
    assert_eq!(
        second_status, 200,
        "the reopened encrypted cache should serve: {second_body}"
    );
    let (second_exit, second_stderr) = stop_server(second_server).await;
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
    for (round, (label, envelope)) in corruptions.into_iter().enumerate() {
        let corrupt_scratch = Arc::clone(&scratch);
        let host = mock.url.clone();
        let (config, token) = tokio::task::spawn_blocking(move || {
            let cache_path = corrupt_scratch.path("cache");
            let db = crate::unit_cache::store(&cache_path);
            let rows = db
                .scan(&[], None)
                .expect("the encrypted cache rows should be readable");
            assert_eq!(
                rows.len(),
                1,
                "one cached response should be present before the {label} round"
            );
            for (key, _) in rows {
                db.put(&key, &envelope)
                    .expect("the corrupt envelope should be written");
            }
            drop(db);

            let config = write_config(
                &corrupt_scratch,
                &format!("corrupt-{round}.toml"),
                0,
                &host,
                &corrupt_scratch.path("decisions.jsonl"),
                Some(&cache_path),
                Protection::AuthAndEncryption,
            );
            let token = print_token(&corrupt_scratch, &config);
            (config, token)
        })
        .await
        .expect("the corrupt cache setup task should finish");
        let (server, port) = start_server(&scratch, &config).await;
        let (status, body) = post_chat(port, Some(&token), PROMPT).await;
        assert_eq!(
            status, 200,
            "a cache row with an {label} should become a miss: {body}"
        );
        let (exit, stderr) = stop_server(server).await;
        assert!(exit.success(), "the {label} server should stop: {stderr}");
        assert_eq!(
            mock.count("/api/chat"),
            round + 2,
            "an envelope with an {label} should be purged and recomputed"
        );
    }
    tokio::task::spawn_blocking(move || drop(scratch))
        .await
        .expect("the encrypted cache cleanup task should finish");
}

#[test]
fn storage_encryption_is_disabled_in_defaults_and_the_example() {
    assert!(
        !ServerConfig::default().encrypt_storage,
        "storage encryption must be opt-in in the built-in defaults"
    );
    let example = Config::from_toml_str(include_str!("../../../config.example.toml"))
        .expect("the bundled example should validate");
    assert!(
        !example.server.encrypt_storage,
        "the example must not enable storage encryption"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicitly_disabled_storage_encryption_keeps_plaintext() {
    assert_plaintext_storage(
        "explicit-plaintext-storage",
        Protection::AuthWithoutEncryption,
    )
    .await;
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
    let mock = spawn_ollama(&[QWEN], &[]).await;
    let response_text = storage_sentinel();
    mock.set(|behavior| behavior.reply = common::Reply::Text(response_text.clone()));
    let scratch_name = name.to_owned();
    let host = mock.url.clone();
    let (scratch, config, token) = tokio::task::spawn_blocking(move || {
        let scratch = Arc::new(Scratch::new(&scratch_name));
        let config = write_config(
            &scratch,
            "config.toml",
            0,
            &host,
            &scratch.path("decisions.jsonl"),
            Some(&scratch.path("cache")),
            protection,
        );
        let token = if matches!(
            protection,
            Protection::Auth | Protection::AuthWithoutEncryption
        ) {
            write_keys(&scratch, MASTER_SECRET);
            Some(print_token(&scratch, &config))
        } else {
            None
        };
        (scratch, config, token)
    })
    .await
    .expect("the plaintext storage setup task should finish");
    let (server, port) = start_server(&scratch, &config).await;
    if token.is_some() {
        let (status, body) = post_chat(port, None, PROMPT).await;
        assert_eq!(
            status, 401,
            "plaintext storage must not disable auth: {body}"
        );
    }
    let (status, body) = post_chat(port, token.as_deref(), PROMPT).await;
    assert_eq!(status, 200, "{body}");
    let cache_status = router_status(port, token.as_deref()).await;
    assert_eq!(cache_status["cache"]["on_disk"], true, "{cache_status}");
    let (exit, stderr) = stop_server(server).await;
    assert!(exit.success(), "{stderr}");

    assert!(
        tokio::fs::read_to_string(scratch.path("decisions.jsonl"))
            .await
            .expect("the decision log should exist")
            .contains(PROMPT),
        "without opting into encryption, decision logs retain their current plaintext format"
    );
    assert!(
        cache_contains_response(&scratch.path("cache"), &response_text).await,
        "without opting into encryption, disk cache values retain their current plaintext format"
    );
    tokio::task::spawn_blocking(move || drop(scratch))
        .await
        .expect("the plaintext storage cleanup task should finish");
}
