#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Sparse, read-only OpenRouter billing snapshots from its Analytics API.

use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Duration;

const MAX_ROWS: usize = 10_000;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Why an OpenRouter Analytics query could not safely provide a billing snapshot.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AnalyticsError {
    /// The API request failed before a response was received.
    #[error("requesting OpenRouter Analytics: {0}")]
    Request(#[source] reqwest::Error),
    /// OpenRouter rejected the query or returned a server error.
    #[error("OpenRouter Analytics returned HTTP {0}")]
    HttpStatus(reqwest::StatusCode),
    /// The successful response was not valid Analytics JSON.
    #[error("decoding OpenRouter Analytics response: {0}")]
    Decode(#[source] serde_json::Error),
    /// The API truncated its result, so its partial totals must not replace local accounting.
    #[error("OpenRouter Analytics response was truncated")]
    Truncated,
    /// OpenRouter could not fully resolve the query filters.
    #[error("OpenRouter Analytics returned filter warnings")]
    FilterWarnings,
    /// A model or spend value was missing or invalid.
    #[error("invalid OpenRouter Analytics row: {0}")]
    InvalidRow(&'static str),
}

#[derive(Debug, Deserialize)]
struct Envelope {
    data: QueryResult,
}

#[derive(Debug, Deserialize)]
struct QueryResult {
    data: Vec<ModelRow>,
    metadata: Metadata,
    #[serde(default)]
    warnings: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Metadata {
    truncated: bool,
}

#[derive(Debug, Deserialize)]
struct ModelRow {
    model: String,
    total_usage: Value,
}

/// Fetches a complete model breakdown for the current UTC month.
///
/// The management key is used only for this direct, read-only Analytics request; management
/// keys cannot invoke inference models. `key_hash` limits the snapshot to the router inference key.
///
/// # Errors
/// Returns an error for transport, HTTP, malformed, or truncated responses. Callers must leave
/// their current ledger untouched for every error.
pub async fn query_month(
    client: &reqwest::Client,
    url: &str,
    management_key: &str,
    key_hash: &str,
    now: u64,
) -> Result<Vec<(String, u128)>, AnalyticsError> {
    let body = json!({
        "metrics": ["total_usage"],
        "dimensions": ["model"],
        "time_range": {
            "start": month_start(now),
            "end": timestamp(now),
        },
        "limit": MAX_ROWS,
        "filters": [{"field": "api_key_id", "operator": "eq", "value": key_hash}],
    });

    let response = client
        .post(url)
        .bearer_auth(management_key)
        .timeout(REQUEST_TIMEOUT)
        .json(&body)
        .send()
        .await
        .map_err(AnalyticsError::Request)?;
    if !response.status().is_success() {
        return Err(AnalyticsError::HttpStatus(response.status()));
    }
    let bytes = response.bytes().await.map_err(AnalyticsError::Request)?;
    let envelope: Envelope = serde_json::from_slice(&bytes).map_err(AnalyticsError::Decode)?;
    if envelope.data.metadata.truncated {
        return Err(AnalyticsError::Truncated);
    }

    if !envelope.data.warnings.is_empty() {
        return Err(AnalyticsError::FilterWarnings);
    }

    let mut models = BTreeMap::<String, u128>::new();
    for row in envelope.data.data {
        if row.model.trim().is_empty() {
            return Err(AnalyticsError::InvalidRow("model must not be empty"));
        }
        let pico = dollars_to_pico(&row.total_usage)?;
        let total = models.entry(row.model).or_default();
        *total = total.saturating_add(pico);
    }
    Ok(models.into_iter().collect())
}

fn dollars_to_pico(value: &Value) -> Result<u128, AnalyticsError> {
    let amount = match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.parse::<f64>().ok(),
        _ => None,
    }
    .filter(|amount| amount.is_finite() && *amount >= 0.0)
    .ok_or(AnalyticsError::InvalidRow(
        "total_usage must be a non-negative USD number",
    ))?;
    crate::pricing::to_pico(&format!("{amount:.12}"), 12)
        .ok_or(AnalyticsError::InvalidRow("total_usage is too large"))
}

fn month_start(unix_secs: u64) -> String {
    let (year, month, _) = crate::health::utc_date(unix_secs);
    format!("{year:04}-{month:02}-01T00:00:00Z")
}

fn timestamp(unix_secs: u64) -> String {
    let (year, month, day) = crate::health::utc_date(unix_secs);
    let seconds = unix_secs % 86_400;
    let hour = seconds / 3_600;
    let minute = seconds % 3_600 / 60;
    let second = seconds % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

const URL: &str = "https://openrouter.ai/api/v1/analytics/query";

pub(crate) async fn run_background(app: &crate::router::App) {
    run_configured(
        &app.cfg.analytics,
        app.cfg.openrouter().is_some(),
        &app.cloud,
        URL,
        &app.spend,
        |name| crate::config::resolve_secret(None, Some(name)),
    )
    .await;
}

async fn run_configured(
    cfg: &crate::config::AnalyticsConfig,
    provider_enabled: bool,
    client: &reqwest::Client,
    url: &str,
    spend: &crate::spend::SpendLedger,
    resolve: impl FnOnce(&str) -> Option<String>,
) {
    if !cfg.enabled || !provider_enabled {
        return;
    }
    let Some(key_hash) = cfg.key_hash.as_deref() else {
        return;
    };
    let Some(key) = resolve(&cfg.management_key_env) else {
        let message = format!(
            "OpenRouter Analytics management key is missing ({}); using local estimates",
            cfg.management_key_env
        );
        tracing::warn!(message);
        return;
    };
    refresh_loop(client, url, &key, key_hash, spend, cfg.refresh_seconds).await;
}

async fn refresh_loop(
    client: &reqwest::Client,
    url: &str,
    key: &str,
    key_hash: &str,
    spend: &crate::spend::SpendLedger,
    refresh_seconds: u32,
) {
    loop {
        if let Err(error) = reconcile(client, url, key, key_hash, spend).await {
            let message =
                format!("OpenRouter Analytics sync failed: {error}; keeping local totals");
            tracing::warn!(message);
        }
        if refresh_seconds == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_secs(u64::from(refresh_seconds))).await;
    }
}

async fn reconcile(
    client: &reqwest::Client,
    url: &str,
    key: &str,
    key_hash: &str,
    spend: &crate::spend::SpendLedger,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use crate::health::now_unix;
    let started = now_unix();
    let before = spend.totals_with_models(started, &["openrouter".into()])?;
    let models = query_month(client, url, key, key_hash, started).await?;
    spend.reconcile_openrouter(&before, models, started, now_unix())?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::pricing::Cost;
    use crate::spend::SpendLedger;
    use axum::http::StatusCode;

    const HASH: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const NOW: u64 = 1_709_210_096; // 2024-02-29T12:34:56Z

    fn report(rows: &Value) -> Value {
        json!({"data": {"data": rows, "metadata": {"truncated": false}}})
    }

    #[tokio::test]
    async fn queries_free_key_scoped_analytics_and_reconciles_spend() {
        let temp = tempfile::tempdir().unwrap();
        let spend = SpendLedger::new(temp.path().join("spend.json"));
        let now = crate::health::now_unix();
        for provider in ["openrouter", "other"] {
            spend
                .record_model(provider, "old-model", &priced(123), now)
                .unwrap();
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{}/api/v1/analytics/query",
            listener.local_addr().unwrap()
        );
        let concurrent_ledger = spend.clone();
        let app = axum::Router::new().route(
            "/api/v1/analytics/query",
            axum::routing::post(
                move |headers: axum::http::HeaderMap, axum::Json(body): axum::Json<Value>| {
                    let concurrent = concurrent_ledger.clone();
                    async move {
                        assert_eq!(headers["authorization"], "Bearer management-key");
                        assert_eq!(
                            body["filters"],
                            json!([{"field":"api_key_id","operator":"eq","value":HASH}])
                        );
                        assert_eq!(body["metrics"], json!(["total_usage"]));
                        assert_eq!(body["dimensions"], json!(["model"]));
                        if body["time_range"]["end"] == "2024-02-29T12:34:56Z" {
                            assert_eq!(body["time_range"]["start"], "2024-02-01T00:00:00Z");
                        } else {
                            concurrent
                                .record_model("openrouter", "model/a", &priced(5), now)
                                .unwrap();
                            let unknown = Cost {
                                unknown: ["model/a".into()].into(),
                                ..Cost::default()
                            };
                            concurrent
                                .record_model("openrouter", "model/a", &unknown, now)
                                .unwrap();
                        }
                        axum::Json(report(&json!([
                            {"model":"model/a", "total_usage":0.00001},
                            {"model":"model/a", "total_usage":"2e-6"},
                            {"model":"model/free", "total_usage":0}
                        ])))
                    }
                },
            ),
        );
        let (stop, server) = serve(listener, app);
        let client = reqwest::Client::new();
        let rows = query_month(&client, &url, "management-key", HASH, NOW)
            .await
            .unwrap();
        assert_eq!(
            rows,
            [("model/a".into(), 12_000_000), ("model/free".into(), 0)]
        );
        for _ in 0..2 {
            refresh_loop(&client, &url, "management-key", HASH, &spend, 0).await;
            let totals = spend
                .totals_with_models(now, &["openrouter".into(), "other".into()])
                .unwrap();
            assert_eq!(totals.providers[0].1.priced_pico, Some(12_000_005));
            assert_eq!(totals.providers[1].1.priced_pico, Some(123));
            assert_eq!(totals.models.len(), 3);
        }
        stop.send(()).unwrap();
        server.await.unwrap();
    }

    fn serve(
        listener: tokio::net::TcpListener,
        app: axum::Router,
    ) -> (
        tokio::sync::oneshot::Sender<()>,
        tokio::task::JoinHandle<()>,
    ) {
        let (stop, shutdown) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    drop(shutdown.await);
                })
                .await
                .unwrap();
        });
        (stop, server)
    }

    #[tokio::test]
    async fn configuration_gates_and_schedules_requests() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("spend.json");
        let spend = SpendLedger::new(&path);
        let client = reqwest::Client::new();
        let mut cfg = crate::config::AnalyticsConfig::default();
        run_configured(&cfg, true, &client, "invalid-url", &spend, |_| None).await;
        cfg.enabled = true;
        run_configured(&cfg, false, &client, "invalid-url", &spend, |_| None).await;
        run_configured(&cfg, true, &client, "invalid-url", &spend, |_| None).await;
        cfg.key_hash = Some(HASH.into());
        run_configured(&cfg, true, &client, "invalid-url", &spend, |_| None).await;
        assert!(!path.exists());
        cfg.refresh_seconds = 1;
        let result = tokio::time::timeout(
            Duration::from_millis(50),
            run_configured(&cfg, true, &client, "invalid-url", &spend, |name| {
                assert_eq!(name, "OPENROUTER_MANAGEMENT_KEY");
                Some("management-key".into())
            }),
        )
        .await;
        assert!(result.is_err());
        assert!(path.exists());
    }

    fn priced(amount: u128) -> Cost {
        Cost {
            priced_pico: Some(amount),
            ..Cost::default()
        }
    }

    #[tokio::test]
    async fn failed_snapshots_leave_totals_untouched() {
        let temp = tempfile::tempdir().unwrap();
        let spend = SpendLedger::new(temp.path().join("spend.json"));
        let now = crate::health::now_unix();
        spend
            .record_model("openrouter", "model/a", &priced(123), now)
            .unwrap();
        let client = reqwest::Client::new();
        for (status, body, message) in [
            (StatusCode::BAD_GATEWAY, String::new(), "HTTP 502"),
            (StatusCode::OK, "not JSON".into(), "decoding"),
            (StatusCode::OK, json!({"data":{"data":[],"metadata":{"truncated":true}}}).to_string(), "truncated"),
            (StatusCode::OK, json!({"data":{"data":[],"metadata":{"truncated":false},"warnings":["unresolved"]}}).to_string(), "filter warnings"),
            (StatusCode::OK, report(&json!([{"model":"", "total_usage":0}])).to_string(), "model must not be empty"),
            (StatusCode::OK, report(&json!([{"model":"model/a", "total_usage":-1}])).to_string(), "non-negative"),
            (StatusCode::OK, report(&json!([{"model":"model/a", "total_usage":null}])).to_string(), "non-negative"),
            (StatusCode::OK, report(&json!([{"model":"model/a", "total_usage":"1e40"}])).to_string(), "too large"),
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let app = axum::Router::new().route("/", axum::routing::post(move || async move { (status, body) }));
            let (stop, server) = serve(listener, app);
            let error = reconcile(&client, &url, "management-key", HASH, &spend).await.unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
            stop.send(()).unwrap();
        server.await.unwrap();
        }
        refresh_loop(&client, "invalid-url", "management-key", HASH, &spend, 0).await;
        assert_eq!(
            spend.totals(now, &["openrouter".into()]).unwrap()[0]
                .1
                .priced_pico,
            Some(123)
        );
    }

    #[tokio::test]
    async fn truncated_http_body_and_unreadable_ledger_are_errors() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0; 2048];
            assert!(stream.read(&mut request).await.unwrap() > 0);
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{}")
                .await
                .unwrap();
            stream.shutdown().await.unwrap();
        });
        let client = reqwest::Client::new();
        assert!(matches!(
            query_month(&client, &url, "management-key", HASH, NOW).await,
            Err(AnalyticsError::Request(_))
        ));
        server.await.unwrap();
        let temp = tempfile::tempdir().unwrap();
        let spend = SpendLedger::new(temp.path());
        assert!(
            reconcile(&client, &url, "management-key", HASH, &spend)
                .await
                .is_err()
        );
        let before = crate::spend::SpendTotals {
            providers: vec![],
            models: vec![],
        };
        assert!(
            spend
                .reconcile_openrouter(&before, vec![], NOW, NOW)
                .is_err()
        );
    }

    #[tokio::test]
    async fn snapshot_reports_ledger_failure_after_query() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("spend.json");
        let spend = SpendLedger::new(&path);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = axum::Router::new().route(
            "/",
            axum::routing::post(move || async move {
                std::fs::write(path, "broken ledger").unwrap();
                axum::Json(report(&json!([])))
            }),
        );
        let (stop, server) = serve(listener, app);
        assert!(
            reconcile(
                &reqwest::Client::new(),
                &url,
                "management-key",
                HASH,
                &spend
            )
            .await
            .is_err()
        );
        stop.send(()).unwrap();
        server.await.unwrap();
    }

    #[test]
    fn old_month_snapshot_cannot_overwrite_current_month() {
        let temp = tempfile::tempdir().unwrap();
        let spend = SpendLedger::new(temp.path().join("spend.json"));
        let later = NOW + 86_400;
        spend
            .record_model("openrouter", "current", &priced(7), later)
            .unwrap();
        let before = crate::spend::SpendTotals {
            providers: vec![],
            models: vec![],
        };
        spend
            .reconcile_openrouter(&before, vec![("stale".into(), 99)], NOW, later)
            .unwrap();
        assert_eq!(
            spend.totals(later, &["openrouter".into()]).unwrap()[0]
                .1
                .priced_pico,
            Some(7)
        );
    }
}
