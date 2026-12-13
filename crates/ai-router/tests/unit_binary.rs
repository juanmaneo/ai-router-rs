//! The `ai-router` binary as a process: config discovery, `--check`, startup errors and
//! Ctrl-C shutdown. The serving logic itself is tested in process in `serve.rs`.

use crate::support as common;

use common::process::*;
use std::future::pending;
use std::net::TcpListener;

fn keyed_tier(api_key_line: &str) -> String {
    format!(
        r#"
[router]
log_decisions = ""

[[tiers]]
name = "cloud"
backend = "openai_compat"
base_url = "https://example.invalid/v1"
api_key_env = "AI_ROUTER_TEST_KEY"
{api_key_line}
models = ["model"]
{}
"#,
        common::DISABLED_LEVEL_PROFILES
    )
}

async fn assert_runtime_api_key(
    native: &common::NativeMock,
    key_file: Option<&str>,
    literal_key: Option<&str>,
    env_key: &str,
    expected_key: &str,
    name: &str,
) {
    let scratch = Scratch::new(name);
    if let Some(contents) = key_file {
        scratch.write(".ai-router-rs/apikeys.toml", contents);
    }
    let literal_line = literal_key.map_or_else(String::new, |key| format!("api_key = {key:?}\n"));
    let config = scratch.write(
        "config.toml",
        &format!(
            "[server]\nlisten = \"127.0.0.1:0\"\n\n\
             [router]\nlog_decisions = \"\"\n\n\
             [[tiers]]\nname = \"local\"\nbackend = \"ollama\"\n\
             hosts = [\"http://127.0.0.1:9\"]\nmodels = [\"m\"]\n\n\
             [[tiers]]\nname = \"cloud\"\nbackend = \"anthropic\"\n\
             base_url = \"{}/v1\"\napi_key_env = \"AI_ROUTER_TEST_KEY\"\n\
             {literal_line}models = [\"claude-haiku-5-5\"]\n{}\n{}",
            native.url,
            common::DISABLED_LEVEL_PROFILES,
            common::NO_PRICING
        ),
    );
    let mut command = ai_router(&scratch);
    command
        .arg("--config")
        .arg(&config)
        .env("AI_ROUTER_TEST_KEY", env_key)
        .env("XDG_DATA_HOME", scratch.path("data"));
    let mut server = Server::start(&mut command, &scratch);
    let port = server.wait_healthy();

    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("HTTP client should build");
    let response = client
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": "cloud/claude-haiku-5-5",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .expect("router should answer the chat request");
    assert!(response.status().is_server_error());
    let calls = native.calls("/v1/messages");
    let sent_key = calls.last().and_then(|call| call.headers.get("x-api-key"));
    assert_eq!(sent_key.map(String::as_str), Some(expected_key));
    let (status, err) = server.stop();
    assert!(status.success(), "{err}");
}

/// One local Ollama tier and the given `[server]` settings. The server never calls it.
fn catalog_config(host: &str, catalog: &std::path::Path, refresh_seconds: u64) -> String {
    format!(
        "[server]\nlisten = \"127.0.0.1:0\"\n\n\
         [router]\nlog_decisions = \"\"\nollama_catalog_path = \"{}\"\n\
         ollama_catalog_refresh_seconds = {refresh_seconds}\n\n\
         [[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"{host}\"]\nmodels = [\"startup-model\"]\n{}\n{}",
        catalog.display(),
        common::DISABLED_LEVEL_PROFILES,
        common::NO_PRICING
    )
}

fn serve_toml(listen: &str, server_extra: &str) -> String {
    format!(
        "[server]\nlisten = \"{listen}\"\n{server_extra}\n\
         [router]\nlog_decisions = \"\"\n\n\
         [[tiers]]\nname = \"local\"\nbackend = \"ollama\"\n\
         hosts = [\"http://127.0.0.1:9\"]\nmodels = [\"m\"]\n{}\n{}",
        common::DISABLED_LEVEL_PROFILES,
        common::NO_PRICING
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn runtime_api_key_precedence_is_file_then_environment_then_literal() {
    let native = common::spawn_native().await;
    assert_runtime_api_key(
        &native,
        Some("[keys]\nAI_ROUTER_TEST_KEY = \"  file-key  \"\n"),
        None,
        "env-key",
        "file-key",
        "runtime-key-file",
    )
    .await;
    assert_runtime_api_key(
        &native,
        Some("[keys]\nOTHER = \"unused\"\n"),
        None,
        "  env-key  ",
        "env-key",
        "runtime-key-env",
    )
    .await;
    assert_runtime_api_key(
        &native,
        Some("[keys]\nAI_ROUTER_TEST_KEY = \"file-key\"\n"),
        Some(" literal-key "),
        "env-key",
        "literal-key",
        "runtime-key-literal",
    )
    .await;
}

/// Every section the startup summary can print.
const FULL: &str = r#"
[server]
listen = "127.0.0.1:8787"

[router]
log_decisions = ""

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = ["qwen3.6:35b-a3b"]
num_ctx = 32768

[[tiers]]
name = "remote"
backend = "ollama"
hosts = ["http://192.168.1.20:11434"]
models = ["qwen3.6:35b-a3b"]

[[tiers]]
name = "cloud"
backend = "openai_compat"
dialect = "anthropic"
base_url = "https://api.anthropic.com/v1"
api_key_env = "AI_ROUTER_TEST_ANTHROPIC_KEY"
models = ["claude-haiku-5-5"]

[cloud.openai_fallback]
base_url = "https://api.openai.com/v1"
api_key_env = "AI_ROUTER_TEST_OPENAI_KEY"
models = ["gpt-6-luna"]

[cloud.quota_fallback]
backend = "openai_compat"
dialect = "gemini"
base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
api_key = "literal-key-in-the-file"
models = ["gemini-flash-latest"]

[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

[[profiles.stages]]
name = "draft"
tier = "local"
model = "devstral-small-2:latest"
prompt = "draft"

[[profiles.stages]]
name = "clean"
tier = "local"
model = "lfm3:latest"
prompt = "cleanup"
input = "previous"

[completion]
tier = "local"
model = "JetBrains/Mellum-4b-sft-all:latest"
fallback_tiers = ["remote"]
"#;

/// Keys missing and no local Ollama config: the warnings the summary can print.
const MISSING_KEYS: &str = r#"
[router]
log_decisions = ""

[[tiers]]
name = "remote"
backend = "ollama"
hosts = ["http://192.168.1.20:11434"]
models = ["qwen3.6:35b-a3b"]

[[tiers]]
name = "cloud"
backend = "openai_compat"
base_url = "https://api.anthropic.com/v1"
api_key_env = "AI_ROUTER_TEST_NOT_SET_ANYWHERE"
models = ["claude-haiku-5-5"]

[cloud.openai_fallback]
base_url = "https://api.openai.com/v1"
api_key_env = "AI_ROUTER_TEST_NOT_SET_ANYWHERE"
models = ["gpt-6-luna"]

[cloud.quota_fallback]
backend = "openai_compat"
base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
api_key_env = "AI_ROUTER_TEST_NOT_SET_ANYWHERE"
models = ["gemini-flash-latest"]
"#;

#[test]
fn check_does_not_start_an_async_runtime() {
    let scratch = Scratch::new("check-without-runtime");
    let config = scratch.write("config.toml", &serve_toml("127.0.0.1:0", ""));
    let (status, out, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(config)
            .arg("--check")
            .env("TOKIO_WORKER_THREADS", "not-a-number"),
        &scratch,
    );
    assert!(
        status.success() && out.contains("config OK"),
        "configuration-only startup must not build a Tokio runtime: {out}\n{err}"
    );
}

#[test]
fn check_rejects_a_provider_definition_without_models() {
    let scratch = Scratch::new("check-provider-without-models");
    let config_text = format!(
        "{}\n[[provider.definition]]\nname = \"openai\"\nbackend = \"openai\"\n",
        serve_toml("127.0.0.1:0", "")
    );
    let config = scratch.write("config.toml", &config_text);
    let (status, out, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&config)
            .arg("--check"),
        &scratch,
    );
    assert!(
        !status.success(),
        "--check must reject the invalid provider: {out}\n{err}"
    );
    assert!(
        err.contains("provider `openai`: models must not be empty"),
        "the validation error should identify the provider: {err}"
    );
}

#[test]
fn malformed_log_filter_reports_recovery_and_still_checks_config() {
    let scratch = Scratch::new("invalid-log-filter");
    let config = scratch.write("config.toml", &serve_toml("127.0.0.1:0", ""));
    let (status, out, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(config)
            .arg("--check")
            .env("RUST_LOG", "ai_router=not-a-level"),
        &scratch,
    );
    assert!(
        status.success(),
        "an invalid log filter must not stop validation: {err}"
    );
    assert!(
        out.contains("config OK"),
        "configuration should still be checked: {out}"
    );
    assert!(
        err.contains("invalid RUST_LOG") && err.contains("using ai_router=info"),
        "log recovery must report the invalid filter and the fallback: {err}"
    );
}

#[test]
fn valid_log_filter_is_used_without_a_recovery_message() {
    let scratch = Scratch::new("valid-log-filter");
    let config = scratch.write("config.toml", &serve_toml("127.0.0.1:0", ""));
    let (status, out, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(config)
            .arg("--check")
            .env("RUST_LOG", "ai_router=debug"),
        &scratch,
    );
    assert!(
        status.success() && out.contains("config OK"),
        "a valid log filter must not stop validation: {out}\n{err}"
    );
    assert!(
        !err.contains("RUST_LOG"),
        "a valid log filter must not trigger the recovery message: {err}"
    );
}

#[cfg(unix)]
#[test]
fn non_unicode_log_filter_reports_recovery() {
    use std::os::unix::ffi::OsStringExt;
    let scratch = Scratch::new("non-unicode-log-filter");
    let config = scratch.write("config.toml", &serve_toml("127.0.0.1:0", ""));
    let (status, _, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(config)
            .arg("--check")
            .env("RUST_LOG", std::ffi::OsString::from_vec(vec![0xff])),
        &scratch,
    );
    assert!(
        status.success(),
        "a non-Unicode log filter must recover: {err}"
    );
    assert!(
        err.contains("cannot read RUST_LOG") && err.contains("using ai_router=info"),
        "log recovery must report the unreadable filter and the fallback: {err}"
    );
}

#[test]
fn check_summarizes_every_section_and_says_ok() {
    let scratch = Scratch::new("check-full");
    let config = scratch.write(
        "config.toml",
        &format!("{FULL}{}", common::DISABLED_LEVEL_PROFILES),
    );
    let (status, out, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&config)
            .arg("--check")
            .env("AI_ROUTER_TEST_ANTHROPIC_KEY", "sk-test")
            .env("AI_ROUTER_TEST_OPENAI_KEY", "sk-openai-test"),
        &scratch,
    );
    assert!(status.success(), "{err}");
    assert!(out.contains("config OK: "), "{out}");
    for line in [
        "tier local: ollama [\"http://127.0.0.1:11434\"] models [\"qwen3.6:35b-a3b\"] num_ctx Some(32768)",
        "tier cloud: openai_compat https://api.anthropic.com/v1 models [\"claude-haiku-5-5\"] (API key: set)",
        "openai fallback: https://api.openai.com/v1 models [\"gpt-6-luna\"] (API key: set)",
        "fallback: openai_compat https://generativelanguage.googleapis.com/v1beta/openai models [\"gemini-flash-latest\"] (API key: set)",
        "profile rust: languages [\"rust\"] tasks [Codegen] stages devstral-small-2:latest@local -> lfm3:latest@local",
        "autocomplete: JetBrains/Mellum-4b-sft-all:latest on local (+[Remote])",
    ] {
        assert!(err.contains(line), "missing `{line}` in:\n{err}");
    }
    assert!(!err.contains("MISSING"), "{err}");
    assert!(!err.contains("no `local` tier"), "{err}");
}

#[test]
fn check_warns_about_missing_keys_and_missing_local_ollama_config() {
    let scratch = Scratch::new("check-missing");
    let config = scratch.write(
        "config.toml",
        &format!("{MISSING_KEYS}{}", common::DISABLED_LEVEL_PROFILES),
    );
    let (status, _, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&config)
            .arg("--check"),
        &scratch,
    );
    assert!(status.success(), "{err}");
    assert!(
        err.contains("(API key: MISSING, tier will be skipped)"),
        "{err}"
    );
    assert!(
        err.contains(
            "openai fallback: https://api.openai.com/v1 models [\"gpt-6-luna\"] (API key: MISSING)"
        ),
        "{err}"
    );
    assert!(err.contains("fallback:"), "{err}");
    assert!(err.contains("(API key: MISSING)"), "{err}");
    assert!(
        err.contains("no local Ollama provider or legacy `local` tier configured"),
        "{err}"
    );
}

#[test]
fn check_warns_when_an_ollama_provider_is_configured_but_disabled() {
    let scratch = Scratch::new("check-disabled-ollama-provider");
    let config = scratch.write(
        "config.toml",
        &format!(
            r#"{MISSING_KEYS}
[[provider.definition]]
name = "ollama"
enabled = false
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = [{{ id = "local-model" }}]
{}"#,
            common::DISABLED_LEVEL_PROFILES
        ),
    );
    let (status, _, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&config)
            .arg("--check"),
        &scratch,
    );
    assert!(status.success(), "config check should succeed: {err}");
    assert!(
        err.contains(
            "Ollama provider is configured but disabled; local routing will skip its models"
        ),
        "a configured but disabled Ollama provider should be identified accurately: {err}"
    );
    assert!(
        !err.contains("no local Ollama provider or legacy `local` tier configured"),
        "a configured Ollama provider should not be reported as missing: {err}"
    );
}

#[test]
fn check_does_not_warn_when_an_ollama_provider_is_configured_without_a_tier() {
    let scratch = Scratch::new("check-provider-ollama");
    let config = scratch.write(
        "config.toml",
        &format!(
            r#"
[router]
log_decisions = ""

[[provider.definition]]
name = "ollama"
enabled = true
priority = 10
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = [{{ id = "local-model" }}]
{}"#,
            common::DISABLED_LEVEL_PROFILES
        ),
    );
    let (status, _, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&config)
            .arg("--check"),
        &scratch,
    );
    assert!(status.success(), "{err}");
    assert!(
        !err.contains("no local Ollama provider or legacy `local` tier configured"),
        "{err}"
    );
}

#[test]
fn check_of_a_minimal_config_prints_only_what_is_configured() {
    let scratch = Scratch::new("check-minimal");
    let config = scratch.write("config.toml", &serve_toml("127.0.0.1:8787", ""));
    let (status, out, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&config)
            .arg("--check"),
        &scratch,
    );
    assert!(status.success(), "{err}");
    assert!(out.contains("config OK: "), "{out}");
    assert!(err.contains("tier local: ollama"), "{err}");
    for level in ["standard", "medium", "extra", "max"] {
        assert!(
            err.contains(&format!("profile {level}: ")),
            "the auto effort level profile `{level}` is configured, so it should be printed:\n{err}"
        );
    }
    for absent in ["openai fallback", "fallback", "autocomplete", "no `local`"] {
        assert!(!err.contains(absent), "unexpected `{absent}` in:\n{err}");
    }
}

#[test]
fn config_is_found_through_ai_router_config() {
    let scratch = Scratch::new("discover-env");
    let config = scratch.write("from-env.toml", &serve_toml("127.0.0.1:8787", ""));
    let (status, out, err) = run(
        ai_router(&scratch)
            .arg("--check")
            .env("AI_ROUTER_CONFIG", &config),
        &scratch,
    );
    assert!(status.success(), "{err}");
    assert!(out.contains("from-env.toml"), "{out}");
}

#[test]
fn config_is_found_under_ai_router_home() {
    let scratch = Scratch::new("discover-ai-router-home");
    scratch.write(
        ".ai-router-rs/config.toml",
        &serve_toml("127.0.0.1:8787", ""),
    );
    let (status, out, err) = run(ai_router(&scratch).arg("--check"), &scratch);
    assert!(status.success(), "{err}");
    assert!(out.contains(".ai-router-rs/config.toml"), "{out}");
}

#[test]
fn config_is_found_under_xdg_config_home_then_under_home() {
    let scratch = Scratch::new("discover-xdg");
    scratch.write(
        "xdg/ai-router/config.toml",
        &serve_toml("127.0.0.1:8787", ""),
    );
    let (status, out, err) = run(
        ai_router(&scratch)
            .arg("--check")
            .env("XDG_CONFIG_HOME", scratch.path("xdg")),
        &scratch,
    );
    assert!(status.success(), "{err}");
    assert!(out.contains("xdg/ai-router/config.toml"), "{out}");

    scratch.write(
        ".config/ai-router/config.toml",
        &serve_toml("127.0.0.1:8787", ""),
    );
    let (home_status, home_out, home_err) = run(ai_router(&scratch).arg("--check"), &scratch);
    assert!(home_status.success(), "{home_err}");
    assert!(
        home_out.contains(".config/ai-router/config.toml"),
        "{home_out}"
    );
}

#[test]
fn config_is_found_in_the_working_directory_last() {
    let scratch = Scratch::new("discover-cwd");
    scratch.write("config.toml", &serve_toml("127.0.0.1:8787", ""));
    let (status, out, err) = run(ai_router(&scratch).arg("--check"), &scratch);
    assert!(status.success(), "{err}");
    assert!(out.contains("config OK: config.toml"), "{out}");
}

#[test]
fn a_missing_config_lists_where_it_looked() {
    let scratch = Scratch::new("discover-none");
    let (status, _, err) = run(ai_router(&scratch).arg("--check"), &scratch);
    assert_eq!(status.code(), Some(1), "{err}");
    assert!(err.contains("no config file found (looked in:"), "{err}");
    assert!(
        err.contains("config.toml") && err.contains("--config"),
        "{err}"
    );
}

#[test]
fn unreadable_and_invalid_configs_exit_1_with_the_reason() {
    let scratch = Scratch::new("config-errors");
    let missing = scratch.path("missing.toml");
    let (status, _, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&missing)
            .arg("--check"),
        &scratch,
    );
    assert_eq!(status.code(), Some(1), "{err}");
    assert!(err.contains("loading "), "{err}");
    assert!(err.contains("cannot read config file"), "{err}");

    let broken = scratch.write("broken.toml", "[[tiers\n");
    let (broken_status, _, broken_err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&broken)
            .arg("--check"),
        &scratch,
    );
    assert_eq!(broken_status.code(), Some(1), "{broken_err}");
    assert!(broken_err.contains("invalid TOML"), "{broken_err}");

    let empty = scratch.write("empty.toml", "");
    let (empty_status, _, empty_err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&empty)
            .arg("--check"),
        &scratch,
    );
    assert_eq!(empty_status.code(), Some(1), "{empty_err}");
    assert!(
        empty_err.contains("at least one enabled provider definition or [[tiers]]"),
        "{empty_err}"
    );
}

#[test]
fn the_listen_flag_must_be_a_socket_address() {
    let scratch = Scratch::new("listen-flag");
    let config = scratch.write("config.toml", &serve_toml("127.0.0.1:8787", ""));
    let (status, _, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&config)
            .args(["--listen", "nope", "--check"]),
        &scratch,
    );
    assert_eq!(status.code(), Some(1), "{err}");
    assert!(err.contains("server.listen `nope`"), "{err}");
}

#[test]
fn serves_health_and_stops_cleanly_on_ctrl_c() {
    let scratch = Scratch::new("serve");
    let config = scratch.write("config.toml", &serve_toml("127.0.0.1:0", ""));
    let mut server = Server::start(ai_router(&scratch).arg("--config").arg(&config), &scratch);
    let port = server.wait_healthy();
    let (status, err) = server.stop();
    assert!(status.success(), "{err}");
    assert!(
        err.contains(&format!("listening on http://127.0.0.1:{port}")),
        "{err}"
    );
    assert!(err.contains("shutting down"), "{err}");
}

#[test]
fn the_listen_flag_overrides_the_config_file() {
    let scratch = Scratch::new("listen-override");
    // Held for the whole run, so the configured address is occupied: the server can only
    // start if the `--listen` flag replaces it.
    let held = TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let configured = held.local_addr().expect("test setup failed").port();
    let config = scratch.write(
        "config.toml",
        &serve_toml(&format!("127.0.0.1:{configured}"), ""),
    );
    let mut server = Server::start(
        ai_router(&scratch)
            .arg("--config")
            .arg(&config)
            .args(["--listen", "127.0.0.1:0"]),
        &scratch,
    );
    server.wait_healthy();
    let (status, err) = server.stop();
    drop(held);
    assert!(status.success(), "{err}");
}

#[test]
fn exposed_servers_require_authentication() {
    for (name, auth_setting, has_secret, accepted) in [
        ("exposed-open", "", false, false),
        (
            "exposed-auth",
            "auth_secret_env = \"AI_ROUTER_AUTH_SECRET\"\n",
            true,
            true,
        ),
    ] {
        let scratch = Scratch::new(name);
        if has_secret {
            scratch.write(
                ".ai-router-rs/apikeys.toml",
                "[keys]\nAI_ROUTER_AUTH_SECRET = \"test-master-secret\"\n",
            );
        }
        let config = scratch.write("config.toml", &serve_toml("0.0.0.0:8787", auth_setting));
        let (status, _, err) = run(
            ai_router(&scratch)
                .arg("--config")
                .arg(&config)
                .arg("--check"),
            &scratch,
        );
        assert_eq!(status.success(), accepted, "{name}: {err}");
        if !accepted {
            assert!(err.contains("server.auth_secret_env"), "{name}: {err}");
        }
    }
}

#[test]
fn a_listen_address_that_is_taken_exits_1() {
    let scratch = Scratch::new("busy");
    let busy = TcpListener::bind("127.0.0.1:0").expect("test setup failed");
    let addr = busy.local_addr().expect("test setup failed");
    let config = scratch.write("config.toml", &serve_toml(&addr.to_string(), ""));
    let (status, _, err) = run(ai_router(&scratch).arg("--config").arg(&config), &scratch);
    assert_eq!(status.code(), Some(1), "{err}");
    assert!(err.contains(&format!("cannot bind {addr}")), "{err}");
    drop(busy);
}

#[test]
fn check_labels_provider_profile_stages() {
    let scratch = Scratch::new("provider-stage-label");
    let config_text = format!(
        "{}\n\
         [[provider.definition]]\nname = \"cloud-provider\"\nenabled = true\npriority = 10\n\
         backend = \"openai_compat\"\nbase_url = \"https://example.invalid/v1\"\n\
         api_key = \"key\"\nmodels = [{{ id = \"provider-model\" }}]\n\n\
         [[profiles]]\nname = \"provider-profile\"\nlanguages = [\"rust\"]\n\
         [[profiles.stages]]\nname = \"answer\"\nprovider = \"cloud-provider\"\n\
         model = \"provider-model\"\nprompt = \"passthrough\"\n",
        serve_toml("127.0.0.1:8787", "")
    );
    let config = scratch.write("config.toml", &config_text);
    let (status, _, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&config)
            .arg("--check"),
        &scratch,
    );
    assert!(status.success(), "{err}");
    assert!(
        err.contains("stages provider-model@cloud-provider"),
        "{err}"
    );
}

/// The startup summary labels every stage `model@target`: a stage without a
/// provider or a legacy tier never gets that far because loading rejects it.
#[test]
fn check_rejects_a_profile_stage_without_a_provider_or_tier() {
    let scratch = Scratch::new("bare-stage");
    let config_text = format!(
        "{}\n\
         [[profiles]]\nname = \"bare-profile\"\nlanguages = [\"rust\"]\n\
         [[profiles.stages]]\nname = \"answer\"\nmodel = \"some-model\"\nprompt = \"passthrough\"\n",
        serve_toml("127.0.0.1:8787", "")
    );
    let config = scratch.write("config.toml", &config_text);
    let (status, out, err) = run(
        ai_router(&scratch)
            .arg("--config")
            .arg(&config)
            .arg("--check"),
        &scratch,
    );
    assert!(!status.success(), "{out}{err}");
    assert!(
        err.contains("stage 1 (`answer`): define a provider (or a legacy tier)"),
        "{err}"
    );
    assert!(!err.contains("stages some-model"), "{err}");
}

#[test]
fn key_sources_are_trimmed_and_reported_through_the_startup_summary() {
    let file_scratch = Scratch::new("key-from-file");
    file_scratch.write(
        ".ai-router-rs/apikeys.toml",
        "[keys]\nAI_ROUTER_TEST_KEY = \"  file-key  \"\nBLANK = \"  \"\n",
    );
    let file_config = file_scratch.write("config.toml", &keyed_tier("api_key = \"  \""));
    let (file_status, _, file_err) = run(
        ai_router(&file_scratch)
            .arg("--config")
            .arg(&file_config)
            .arg("--check")
            .env("AI_ROUTER_TEST_KEY", "env-key"),
        &file_scratch,
    );
    assert!(file_status.success(), "{file_err}");
    assert!(file_err.contains("(API key: set)"), "{file_err}");

    let env_scratch = Scratch::new("key-from-env");
    env_scratch.write(".ai-router-rs/apikeys.toml", "[keys]\nOTHER = \"value\"\n");
    let env_config = env_scratch.write("config.toml", &keyed_tier(""));
    let (env_status, _, env_err) = run(
        ai_router(&env_scratch)
            .arg("--config")
            .arg(&env_config)
            .arg("--check")
            .env("AI_ROUTER_TEST_KEY", "  env-key  "),
        &env_scratch,
    );
    assert!(env_status.success(), "{env_err}");
    assert!(env_err.contains("(API key: set)"), "{env_err}");

    let literal_scratch = Scratch::new("key-from-literal");
    let literal_config =
        literal_scratch.write("config.toml", &keyed_tier("api_key = \" literal-key \""));
    let (literal_status, _, literal_err) = run(
        ai_router(&literal_scratch)
            .arg("--config")
            .arg(&literal_config)
            .arg("--check")
            .env("AI_ROUTER_TEST_KEY", "   "),
        &literal_scratch,
    );
    assert!(literal_status.success(), "{literal_err}");
    assert!(literal_err.contains("(API key: set)"), "{literal_err}");

    let blank_scratch = Scratch::new("key-blank");
    blank_scratch.write(
        ".ai-router-rs/apikeys.toml",
        "[keys]\nAI_ROUTER_TEST_KEY = \"   \"\n",
    );
    let blank_config = blank_scratch.write("config.toml", &keyed_tier("api_key = \"  \""));
    let (blank_status, _, blank_err) = run(
        ai_router(&blank_scratch)
            .arg("--config")
            .arg(&blank_config)
            .arg("--check")
            .env("AI_ROUTER_TEST_KEY", "  "),
        &blank_scratch,
    );
    assert!(blank_status.success(), "{blank_err}");
    assert!(blank_err.contains("API key: MISSING"), "{blank_err}");
}

#[test]
fn invalid_and_unreadable_api_key_files_stop_startup() {
    let parse_scratch = Scratch::new("key-file-parse-error");
    let parse_config = parse_scratch.write("config.toml", &serve_toml("127.0.0.1:8787", ""));
    parse_scratch.write(".ai-router-rs/apikeys.toml", "[keys\nK = 1");
    let (parse_status, _, parse_err) = run(
        ai_router(&parse_scratch)
            .arg("--config")
            .arg(&parse_config)
            .arg("--check"),
        &parse_scratch,
    );
    assert_eq!(parse_status.code(), Some(1), "{parse_err}");
    assert!(parse_err.contains("invalid API keys file"), "{parse_err}");

    let read_scratch = Scratch::new("key-file-read-error");
    let read_config = read_scratch.write("config.toml", &serve_toml("127.0.0.1:8787", ""));
    std::fs::create_dir_all(read_scratch.path(".ai-router-rs/apikeys.toml"))
        .expect("test setup failed");
    let (read_status, _, read_err) = run(
        ai_router(&read_scratch)
            .arg("--config")
            .arg(&read_config)
            .arg("--check"),
        &read_scratch,
    );
    assert_eq!(read_status.code(), Some(1), "{read_err}");
    assert!(read_err.contains("cannot read API keys file"), "{read_err}");
}

#[test]
fn default_catalog_path_honors_xdg_data_home_and_falls_back_to_home() {
    let xdg_scratch = Scratch::new("catalog-xdg");
    let xdg_config = xdg_scratch.write("config.toml", &serve_toml("127.0.0.1:0", ""));
    xdg_scratch.write("data/ai-router/ollama-models.json", "not json");
    let mut xdg_server = Server::start(
        ai_router(&xdg_scratch)
            .arg("--config")
            .arg(&xdg_config)
            .env("XDG_DATA_HOME", xdg_scratch.path("data")),
        &xdg_scratch,
    );
    xdg_server.wait_healthy();
    let (xdg_status, xdg_err) = xdg_server.stop();
    assert!(xdg_status.success(), "{xdg_err}");
    assert!(
        xdg_err.contains("ignoring malformed Ollama model catalog"),
        "{xdg_err}"
    );

    let home_scratch = Scratch::new("catalog-home");
    let home_config = home_scratch.write("config.toml", &serve_toml("127.0.0.1:0", ""));
    home_scratch.write(".local/share/ai-router/ollama-models.json", "not json");
    let mut home_server = Server::start(
        ai_router(&home_scratch)
            .arg("--config")
            .arg(&home_config)
            .env_remove("XDG_DATA_HOME"),
        &home_scratch,
    );
    home_server.wait_healthy();
    let (home_status, home_err) = home_server.stop();
    assert!(home_status.success(), "{home_err}");
    assert!(
        home_err.contains("ignoring malformed Ollama model catalog"),
        "{home_err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn one_shot_catalog_refresh_finishes_without_stopping_the_server() {
    let backend = common::spawn_ollama(&["startup-model"], &[]).await;
    let scratch = Scratch::new("one-shot-catalog");
    let config = scratch.write(
        "config.toml",
        &catalog_config(&backend.url, &scratch.path("catalog.json"), 0),
    );
    let mut server = Server::start(ai_router(&scratch).arg("--config").arg(&config), &scratch);
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while backend.count("/api/generate") == 0 {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("one-shot catalog refresh should warm the model");
    server.wait_healthy();
    let (status, err) = server.stop();
    assert!(status.success(), "{err}");
    assert_eq!(
        backend.count("/api/generate"),
        1,
        "one-shot refresh should warm once"
    );
}

#[tokio::test(flavor = "multi_thread")]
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
    let scratch = Scratch::new("shutdown-catalog");
    let config = scratch.write(
        "config.toml",
        &catalog_config(
            &format!("http://{address}"),
            &scratch.path("catalog.json"),
            86_400,
        ),
    );
    let server = Server::start(ai_router(&scratch).arg("--config").arg(&config), &scratch);
    let controller = async {
        requested.notified().await;
        server.stop()
    };
    tokio::select! {
        result = &mut mock_serving => panic!("mock server stopped early: {result:?}"),
        (status, err) = controller => assert!(status.success(), "{err}"),
    }
}

#[test]
fn config_is_found_in_the_working_directory_without_a_home() {
    let scratch = Scratch::new("discover-no-home");
    scratch.write("config.toml", &serve_toml("127.0.0.1:8787", ""));
    let (status, out, err) = run(
        ai_router(&scratch).arg("--check").env_remove("HOME"),
        &scratch,
    );
    assert!(status.success(), "{err}");
    assert!(out.contains("config OK: config.toml"), "{out}");
}
