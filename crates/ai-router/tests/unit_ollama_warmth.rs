//! Ollama warmth failures through the public status and background-startup APIs.

use super::support;

use ai_router::config::Config;
use ai_router::router::App;
use ai_router::server::build_router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use std::io::Write;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

const TAGS: &str = r#"{"models":[{"name":"m:latest","size":1,"digest":"m"},{"name":"other:latest","size":2,"digest":"other"}]}"#;
const COLD: &str = r#"{"models":[]}"#;
const WARM: &str = r#"{"models":[{"name":"m:latest"}]}"#;

struct Probes {
    tags: (StatusCode, String),
    ps: (StatusCode, String),
    preload_response: (StatusCode, String),
    preloads: Vec<Value>,
}

type SharedProbes = Arc<Mutex<Probes>>;

async fn tags(State(state): State<SharedProbes>) -> (StatusCode, String) {
    state.lock().expect("probe state").tags.clone()
}

async fn ps(State(state): State<SharedProbes>) -> (StatusCode, String) {
    state.lock().expect("probe state").ps.clone()
}

async fn preload(
    State(state): State<SharedProbes>,
    Json(body): Json<Value>,
) -> (StatusCode, String) {
    let mut probes = state.lock().expect("probe state");
    probes.preloads.push(body);
    probes.preload_response.clone()
}

struct Fixture {
    app: Arc<App>,
    probes: SharedProbes,
    host: String,
    status_url: String,
    mock_task: tokio::task::JoinHandle<()>,
    router_task: tokio::task::JoinHandle<()>,
    _scratch: tempfile::TempDir,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.mock_task.abort();
        self.router_task.abort();
    }
}

async fn serve(router: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback listener");
    let address = listener.local_addr().expect("listener address");
    let task = tokio::spawn(async move {
        axum::serve(listener, router).await.expect("test server");
    });
    (format!("http://{address}"), task)
}

impl Fixture {
    async fn new(ps_status: StatusCode, ps_body: &str) -> Self {
        Self::configured(ps_status, ps_body, "").await
    }

    async fn configured(ps_status: StatusCode, ps_body: &str, extra: &str) -> Self {
        let probes = Arc::new(Mutex::new(Probes {
            tags: (StatusCode::OK, TAGS.into()),
            ps: (ps_status, ps_body.into()),
            preload_response: (StatusCode::OK, json!({"done": true}).to_string()),
            preloads: Vec::new(),
        }));
        let mock = Router::new()
            .route("/api/tags", get(tags))
            .route("/api/ps", get(ps))
            .route("/api/generate", post(preload))
            .route(
                "/api/chat",
                post(|| async {
                    concat!(
                        "{\"message\":{\"role\":\"assistant\",\"content\":\"the profile answer\"}}\n",
                        "{\"done\":true,\"done_reason\":\"stop\"}\n"
                    )
                }),
            )
            .route(
                "/api/show",
                post(|| async { Json(json!({"capabilities": ["completion"]})) }),
            )
            .with_state(Arc::clone(&probes));
        let (host, mock_task) = serve(mock).await;
        let scratch = tempfile::tempdir().expect("temporary catalog directory");
        let mut cfg = Config::from_toml_str(&format!(
            r#"
[router]
log_decisions = ""
ollama_catalog_refresh_seconds = 0
ollama_startup_keep_alive = "10m"
[router.timeout_estimator]
enabled = false
[[tiers]]
name = "local"
backend = "ollama"
hosts = [{host:?}]
models = ["m", "other", "missing"]
num_ctx = 8192
{}
{extra}
"#,
            support::DISABLED_LEVEL_PROFILES
        ))
        .expect("valid test config");
        cfg.router.ollama_catalog_path = scratch.path().join("catalog.json").display().to_string();
        let app = Arc::new(crate::support::new_app(cfg).expect("application"));
        let (base, router_task) = serve(build_router(Arc::clone(&app))).await;
        Self {
            app,
            probes,
            host,
            status_url: format!("{base}/v1/router/status"),
            mock_task,
            router_task,
            _scratch: scratch,
        }
    }

    async fn status(&self) -> Value {
        let response = reqwest::Client::new()
            .get(&self.status_url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .expect("status response");
        assert_eq!(response.status(), StatusCode::OK);
        response.json().await.expect("status JSON")
    }

    async fn background(&self) {
        tokio::time::timeout(
            Duration::from_secs(5),
            Arc::clone(&self.app).run_ollama_background(),
        )
        .await
        .expect("one-shot background refresh should finish");
    }
}

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .expect("captured logs")
            .extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Captured {
    fn assert_warning(&self, message: &str, host: &str, reason: &str) {
        let text =
            String::from_utf8(self.0.lock().expect("captured logs").clone()).expect("UTF-8 logs");
        assert!(
            text.lines().any(|line| {
                ["WARN", message, host, reason]
                    .iter()
                    .all(|fragment| line.contains(fragment))
            }),
            "the warning must identify the failed operation, host and cause: {text}"
        );
    }
}

impl log::Log for Captured {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() == log::Level::Warn && metadata.target() == "ai_router::log"
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            writeln!(self.clone(), "{} {}", record.level(), record.args())
                .expect("capture the warmup warning");
        }
    }

    fn flush(&self) {}
}

async fn capture_warmup_warnings(test_name: &'static str) -> Option<Captured> {
    const CHILD: &str = "AI_ROUTER_WARMUP_WARNING_MODE";
    let Some(mode) = std::env::var_os(CHILD) else {
        // Each warning has both tracing and log-only consumers. Isolate their global registries.
        tokio::task::spawn_blocking(move || {
            for mode_name in ["tracing", "log"] {
                let output =
                    std::process::Command::new(std::env::current_exe().expect("test executable"))
                        .args(["--exact", test_name, "--nocapture"])
                        .env(CHILD, mode_name)
                        .output()
                        .expect("run isolated warning test");
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("test result: ok. 1 passed;"),
                    "{test_name} must run and pass in {mode_name} mode: {}\n{stdout}\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        })
        .await
        .expect("warning subprocesses should finish");
        return None;
    };
    let captured = Captured::default();
    if mode == "tracing" {
        let writer = captured.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::WARN)
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        tracing::subscriber::set_global_default(subscriber).expect("isolated tracing subscriber");
    } else {
        assert_eq!(
            mode, "log",
            "the child must select a supported logging mode"
        );
        assert!(
            !tracing::dispatcher::has_been_set(),
            "log fallback requires no tracing subscriber"
        );
        static LOGGER: OnceLock<Captured> = OnceLock::new();
        let logger = LOGGER.get_or_init(|| captured.clone());
        log::set_logger(logger).expect("isolated log subscriber");
        log::set_max_level(log::LevelFilter::Warn);
    }
    Some(captured)
}

#[tokio::test]
async fn failed_startup_preload_warns_without_poisoning_catalog_or_health() {
    let Some(captured) = capture_warmup_warnings(
        "unit_ollama_warmth::failed_startup_preload_warns_without_poisoning_catalog_or_health",
    )
    .await
    else {
        return;
    };
    let fixture = Fixture::new(StatusCode::OK, COLD).await;
    fixture.probes.lock().expect("probe state").preload_response = (
        StatusCode::SERVICE_UNAVAILABLE,
        "startup model allocation failed".into(),
    );
    fixture.background().await;
    captured.assert_warning(
        "Ollama preload of m:latest",
        &fixture.host,
        "startup model allocation failed",
    );
    assert_eq!(
        fixture
            .app
            .ollama_catalog
            .cached_names(&fixture.host)
            .as_deref(),
        Some(["m:latest".to_owned(), "other:latest".to_owned()].as_slice()),
        "preload failure must not discard the successfully refreshed catalog"
    );
    assert!(
        fixture.app.health.breakers().is_empty(),
        "best-effort preload failure must not block real requests"
    );
    let status = fixture.status().await;
    assert_eq!(status["ollama"][0]["models"][0]["warm"], false);
    assert!(status["ollama"][0]["error"].is_null());

    fixture.probes.lock().expect("probe state").preload_response =
        (StatusCode::OK, json!({"done": true}).to_string());
    fixture.background().await;
    let state = fixture.probes.lock().expect("probe state");
    assert_eq!(
        state.preloads.len(),
        2,
        "a later startup must retry the cold model"
    );
    for request in &state.preloads {
        assert_eq!(request["model"], "m:latest");
        assert_eq!(request["keep_alive"], "10m");
        assert_eq!(
            request["prompt"], "",
            "startup must issue only a warmup request"
        );
        assert_eq!(
            request["options"]["num_ctx"], 8192,
            "the preload must use the tier's context window so the first chat does not reload the model"
        );
    }
}

#[tokio::test]
async fn failed_completion_reload_warns_without_discarding_the_profile_answer() {
    let Some(captured) = capture_warmup_warnings(
        "unit_ollama_warmth::failed_completion_reload_warns_without_discarding_the_profile_answer",
    )
    .await
    else {
        return;
    };
    let fixture = Fixture::configured(
        StatusCode::OK,
        COLD,
        r#"
[completion]
tier = "local"
model = "m"
keep_alive = "5m"
num_gpu = 3
[[profiles]]
name = "rewarm"
[[profiles.stages]]
name = "answer"
tier = "local"
model = "other"
prompt = "passthrough"
"#,
    )
    .await;
    fixture.probes.lock().expect("probe state").preload_response = (
        StatusCode::SERVICE_UNAVAILABLE,
        "completion model allocation failed".into(),
    );
    for attempt in 0..2 {
        let response = reqwest::Client::new()
            .post(
                fixture
                    .status_url
                    .replace("/router/status", "/chat/completions"),
            )
            .json(&json!({
                "model": "profile/rewarm",
                "messages": [{"role": "user", "content": "answer this request"}],
                "stream": false
            }))
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .expect("profile HTTP response");
        let code = response.status();
        let body: Value = response.json().await.expect("profile JSON response");
        assert_eq!(
            code,
            StatusCode::OK,
            "reload failure must not fail the answer: {body}"
        );
        assert!(
            body["choices"][0]["message"]["content"]
                .as_str()
                .expect("profile answer")
                .contains("the profile answer"),
            "the successful stage output must survive reload failure: {body}"
        );
        {
            let state = fixture.probes.lock().expect("probe state");
            assert_eq!(
                state.preloads.len(),
                attempt + 1,
                "the complete response must await its owned completion reload"
            );
            let request = &state.preloads[attempt];
            assert_eq!(request["model"], "m:latest");
            assert_eq!(request["keep_alive"], "5m");
            assert_eq!(request["options"]["num_gpu"], 3);
            assert_eq!(
                request["options"]["num_ctx"], 8192,
                "the completion reload must use the tier's context window"
            );
            assert_eq!(request["prompt"], "");
        }
        assert!(
            fixture.app.health.breakers().is_empty(),
            "failed completion warmup must not open a generation circuit breaker"
        );
        fixture.probes.lock().expect("probe state").preload_response =
            (StatusCode::OK, json!({"done": true}).to_string());
    }
    captured.assert_warning(
        "autocomplete model m:latest could not be reloaded",
        &fixture.host,
        "completion model allocation failed",
    );
}

#[tokio::test]
async fn successful_ps_distinguishes_warm_cold_and_unpulled_models() {
    let fixture = Fixture::new(StatusCode::OK, WARM).await;
    let status = fixture.status().await;
    let host = &status["ollama"][0];
    assert_eq!(host["reachable"], true);
    assert!(host["error"].is_null());
    assert_eq!(
        host["models"][0],
        json!({"model": "m", "pulled": true, "warm": true})
    );
    assert_eq!(
        host["models"][1],
        json!({"model": "other", "pulled": true, "warm": false})
    );
    assert_eq!(
        host["models"][2],
        json!({"model": "missing", "pulled": false, "warm": false})
    );
    assert!(
        fixture
            .probes
            .lock()
            .expect("probe state")
            .preloads
            .is_empty()
    );
}

#[tokio::test]
async fn failed_ps_is_unknown_with_reason_and_can_recover() {
    for (code, body, reason) in [
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "ps inventory unavailable",
            "ps inventory unavailable",
        ),
        (StatusCode::OK, "not-json", "expected ident"),
    ] {
        let fixture = Fixture::new(code, body).await;
        let status = fixture.status().await;
        let host = &status["ollama"][0];
        assert_eq!(host["reachable"], true);
        assert_eq!(host["models"][0]["pulled"], true);
        assert_eq!(host["models"][2]["pulled"], false);
        for model in host["models"].as_array().expect("models") {
            assert!(model.get("warm").expect("warm field").is_null());
        }
        let error = host["error"].as_str().expect("probe error");
        assert!(
            error.contains("/api/ps") && error.contains(reason),
            "{error}"
        );
        assert!(fixture.app.health.breakers().is_empty());
        assert!(
            fixture
                .probes
                .lock()
                .expect("probe state")
                .preloads
                .is_empty()
        );

        fixture.probes.lock().expect("probe state").ps = (StatusCode::OK, WARM.into());
        let recovered = fixture.status().await;
        assert_eq!(recovered["ollama"][0]["models"][0]["warm"], true);
        assert!(recovered["ollama"][0]["error"].is_null());
    }
}

#[tokio::test]
async fn both_probe_errors_are_retained() {
    let fixture = Fixture::new(StatusCode::SERVICE_UNAVAILABLE, "ps inventory unavailable").await;
    fixture.probes.lock().expect("probe state").tags =
        (StatusCode::BAD_GATEWAY, "tags inventory unavailable".into());
    let status = fixture.status().await;
    let host = &status["ollama"][0];
    assert_eq!(host["reachable"], false);
    assert!(host["models"][0]["pulled"].is_null());
    assert!(host["models"][0]["warm"].is_null());
    let error = host["error"].as_str().expect("both probe errors");
    for reason in [
        "/api/tags",
        "tags inventory unavailable",
        "/api/ps",
        "ps inventory unavailable",
    ] {
        assert!(error.contains(reason), "{error}");
    }
}

#[tokio::test]
async fn tags_failure_does_not_discard_successful_warmth_probe() {
    let fixture = Fixture::new(StatusCode::OK, WARM).await;
    fixture.probes.lock().expect("probe state").tags =
        (StatusCode::BAD_GATEWAY, "tags inventory unavailable".into());
    let status = fixture.status().await;
    let host = &status["ollama"][0];
    assert_eq!(host["reachable"], false);
    assert!(host["models"][0]["pulled"].is_null());
    assert_eq!(host["models"][0]["warm"], true);
    let error = host["error"].as_str().expect("tags error");
    assert!(
        error.contains("/api/tags") && !error.contains("/api/ps"),
        "{error}"
    );
}

#[tokio::test]
async fn startup_unknown_warmth_logs_reason_and_preloads_then_recovers() {
    const CHILD: &str = "AI_ROUTER_WARMTH_LOG_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // The warning callsite is shared by all router logs. A parallel test with
        // no subscriber can register it as disabled for a scoped subscriber.
        // Isolate tracing's process-global interest cache, not the assertions.
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "unit_ollama_warmth::startup_unknown_warmth_logs_reason_and_preloads_then_recovers",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .expect("run isolated warmth logging test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "warmth logging child failed: {}\nstdout:\n{stdout}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("test result: ok. 1 passed;"),
            "the isolated warmth test must actually run:\n{stdout}"
        );
        return;
    }

    let captured = Captured::default();
    let writer = captured.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::set_global_default(subscriber).expect("isolated test subscriber");

    for (code, body, reason) in [
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "ps inventory unavailable",
            "ps inventory unavailable",
        ),
        (StatusCode::OK, "not-json", "expected ident"),
    ] {
        captured.0.lock().expect("captured logs").clear();
        let fixture = Fixture::new(code, body).await;
        fixture.background().await;
        let text = String::from_utf8(captured.0.lock().expect("captured logs").clone())
            .expect("UTF-8 logs");
        for fragment in [
            "warmth unknown",
            "m:latest",
            &fixture.host,
            "/api/ps",
            reason,
            "best-effort preload",
        ] {
            assert!(text.contains(fragment), "missing {fragment}: {text}");
        }
        {
            let state = fixture.probes.lock().expect("probe state");
            assert_eq!(state.preloads.len(), 1);
            assert_eq!(state.preloads[0]["model"], "m:latest");
            assert_eq!(state.preloads[0]["keep_alive"], "10m");
            assert_eq!(state.preloads[0]["prompt"], "");
            assert_eq!(state.preloads[0]["options"]["num_ctx"], 8192);
        }
        assert!(fixture.app.health.breakers().is_empty());
        fixture.probes.lock().expect("probe state").ps = (StatusCode::OK, WARM.into());
        fixture.background().await;
        assert_eq!(
            fixture.probes.lock().expect("probe state").preloads.len(),
            1
        );
    }
}

#[tokio::test]
async fn startup_preloads_known_cold_but_not_known_warm() {
    for (body, expected_preloads) in [(COLD, 1), (WARM, 0)] {
        let fixture = Fixture::new(StatusCode::OK, body).await;
        fixture.background().await;
        assert_eq!(
            fixture.probes.lock().expect("probe state").preloads.len(),
            expected_preloads
        );
    }
}
