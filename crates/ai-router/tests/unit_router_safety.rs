//! Regression tests for fallible client construction and absent backend endpoints.

use crate::support as common;

use ai_router::config::{BackendKind, Config};
use ai_router::ir::Conversation;
use ai_router::router::{AppError, CallOpts, Step};
use ai_router_shared::Tier;

fn config() -> Config {
    Config::from_toml_str(&format!(
        r#"
[router]
log_decisions = ""

[[tiers]]
name = "cloud"
backend = "openai"
base_url = "https://api.openai.com/v1"
models = ["test-model"]
{}"#,
        common::DISABLED_LEVEL_PROFILES
    ))
    .expect("a cloud tier with an explicit endpoint should be valid")
}

#[test]
fn app_new_returns_client_error_for_invalid_crypto_provider() {
    use std::error::Error;
    use std::process::Command;

    const CHILD: &str = "AI_ROUTER_TEST_INVALID_CRYPTO_PROVIDER";
    const TEST: &str =
        "unit_router_safety::app_new_returns_client_error_for_invalid_crypto_provider";
    if std::env::var_os(CHILD).is_none() {
        // rustls's process-wide default cannot be reset; isolate it from other tests.
        let output =
            Command::new(std::env::current_exe().expect("test executable should be available"))
                .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .output()
                .expect("isolated test process should start");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "isolated TLS test failed: {stdout}\n{stderr}"
        );
        assert!(
            stdout.contains("running 1 test\n"),
            "child must execute the regression test: {stdout}"
        );
        assert!(
            stdout.contains(&format!("test {TEST} ... ok")),
            "child must pass the named test: {stdout}"
        );
        assert!(
            stdout.contains("1 passed; 0 failed; 0 ignored"),
            "child must not skip the regression test: {stdout}"
        );
        return;
    }

    let mut provider = rustls::crypto::ring::default_provider();
    provider.kx_groups.clear();
    provider
        .install_default()
        .expect("child process should not already have a crypto provider");
    let error = match crate::support::new_app(config()) {
        Err(error) => error,
        Ok(_) => panic!("an invalid crypto provider must prevent HTTP client construction"),
    };
    assert!(
        matches!(&error, AppError::Client(cause) if cause.is_builder()),
        "client construction must return its typed error instead of panicking: {error}"
    );
    let cause = error
        .source()
        .and_then(|source| source.downcast_ref::<reqwest::Error>())
        .expect("AppError should preserve the underlying reqwest error as its source");
    assert!(
        cause.is_builder(),
        "the cause must identify a client-builder failure"
    );
    assert_eq!(
        cause
            .source()
            .expect("builder error should retain its cause")
            .to_string(),
        "invalid TLS versions",
        "the original TLS configuration failure must remain in the cause chain"
    );
}

#[test]
fn app_new_returns_cloud_client_error_after_lan_client_succeeds() {
    use std::error::Error;
    use std::process::Command;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use rustls::crypto::{ActiveKeyExchange, SupportedKxGroup, ring};

    const CHILD: &str = "AI_ROUTER_TEST_INVALID_CLOUD_CRYPTO_PROVIDER";
    const TEST: &str =
        "unit_router_safety::app_new_returns_cloud_client_error_after_lan_client_succeeds";
    if std::env::var_os(CHILD).is_none() {
        // The default provider is process-wide and cannot be reset.
        let output =
            Command::new(std::env::current_exe().expect("test executable should be available"))
                .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .output()
                .expect("isolated cloud-client test process should start");
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.status.success(),
            "isolated cloud-client TLS test failed: {combined}"
        );
        assert!(
            combined.contains("running 1 test\n"),
            "child must execute exactly one regression test: {combined}"
        );
        assert!(
            combined.contains(&format!("test {TEST} ... ok")),
            "child must pass the named cloud-client test: {combined}"
        );
        assert!(
            combined.contains("1 passed; 0 failed; 0 ignored"),
            "child must not skip the cloud-client regression test: {combined}"
        );
        return;
    }

    #[derive(Debug)]
    struct LanOnlyKxGroup {
        validations: AtomicUsize,
    }

    impl SupportedKxGroup for LanOnlyKxGroup {
        fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, rustls::Error> {
            ring::kx_group::X25519.start()
        }

        fn name(&self) -> rustls::NamedGroup {
            // rustls 0.23.46 checks name() once per group in with_protocol_versions;
            // usable_for_version() is only consulted later, during a handshake.
            // With one group, the second call is cloud validation, after LAN built.
            if self.validations.fetch_add(1, Ordering::SeqCst) == 0 {
                ring::kx_group::X25519.name()
            } else {
                // DHE cannot satisfy the ECDHE-only TLS 1.2 suite below.
                rustls::NamedGroup::FFDHE2048
            }
        }
    }

    // CryptoProvider requires a 'static group; this allocation lives only in the child.
    let group: &'static LanOnlyKxGroup = Box::leak(Box::new(LanOnlyKxGroup {
        validations: AtomicUsize::new(0),
    }));
    let mut provider = ring::default_provider();
    provider.cipher_suites = vec![ring::cipher_suite::TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256];
    provider.kx_groups = vec![group];
    provider
        .install_default()
        .expect("child process should not already have a crypto provider");

    let result = crate::support::new_app(config());
    assert_eq!(
        group.validations.load(Ordering::SeqCst),
        2,
        "LAN validation must succeed before cloud validation rejects the key-exchange group"
    );
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("the invalid cloud crypto provider must prevent App construction"),
    };
    assert!(
        matches!(&error, AppError::Client(cause) if cause.is_builder()),
        "cloud client construction must return its typed error instead of panicking: {error}"
    );
    let cause = error
        .source()
        .and_then(|source| source.downcast_ref::<reqwest::Error>())
        .expect("AppError should preserve the cloud reqwest error as its source");
    assert!(
        cause.is_builder(),
        "the cloud cause must identify a client-builder failure"
    );
    assert_eq!(
        cause
            .source()
            .expect("cloud builder error should retain its cause")
            .to_string(),
        "invalid TLS versions",
        "the cloud TLS configuration failure must remain in the cause chain"
    );
}

#[test]
fn app_new_propagates_auth_resolution_and_scorer_errors() {
    let mut missing_auth = config();
    missing_auth.server.auth_secret_env = Some(format!(
        "AI_ROUTER_UNSET_AUTH_{}_{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let auth_result = crate::support::new_app(missing_auth);
    assert!(
        matches!(auth_result, Err(AppError::Config(_))),
        "App construction should preserve auth-resolution errors"
    );

    let scratch = tempfile::tempdir().expect("temporary directory should be created");
    let missing_weights = scratch.path().join("missing-weights.toml");
    let mut invalid_scorer = config();
    invalid_scorer.router.weights = Some(
        missing_weights
            .to_str()
            .expect("temporary path should be UTF-8")
            .to_owned(),
    );
    let scorer_result = crate::support::new_app(invalid_scorer);
    assert!(
        matches!(scorer_result, Err(AppError::Config(_))),
        "App construction should preserve scorer-loading errors"
    );
}

#[tokio::test]
async fn server_returns_app_initialization_errors_before_binding() {
    let mut settings = config();
    settings.server.auth_secret_env = Some(format!(
        "AI_ROUTER_UNSET_SERVER_AUTH_{}_{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let error = ai_router::server::run(settings, std::future::pending())
        .await
        .expect_err("unresolvable auth should prevent the server from starting");
    assert!(
        matches!(error, ai_router::server::ServerError::App(_)),
        "server startup should report app initialization failure: {error}"
    );
}

#[tokio::test]
async fn missing_tier_endpoint_is_skipped_without_backend_failure_or_health_changes() {
    for backend in [
        BackendKind::Openai,
        BackendKind::OpenaiCompat,
        BackendKind::Anthropic,
        BackendKind::Gemini,
        BackendKind::Mistral,
    ] {
        let mut settings = config();
        // Public config fields can be changed after parsing, even after App::new.
        let cloud = settings
            .tiers
            .iter_mut()
            .find(|tier| tier.name == Tier::Cloud)
            .expect("test config should have a cloud tier");
        cloud.backend = backend;
        cloud.base_url = None;
        cloud.api_key = Some("test-key".into());
        let app =
            crate::support::new_app(settings).expect("app should initialize without an endpoint");
        let failure = match app
            .walk(
                vec![Step::Tier {
                    tier: Tier::Cloud,
                    models: None,
                }],
                &Conversation::default(),
                &CallOpts::default(),
            )
            .await
        {
            Err(failure) => failure,
            Ok(_) => panic!("{backend:?}: a missing endpoint must not serve a response"),
        };
        assert_eq!(
            failure.attempts.len(),
            1,
            "{backend:?}: the sole tier should be skipped once: {failure:?}"
        );
        assert!(
            failure.attempts[0].contains("skipped (no endpoint is configured for "),
            "{backend:?}: missing endpoint should be reported as a configuration skip: {failure:?}"
        );
        assert!(
            failure.last_error.is_none(),
            "{backend:?}: a configuration skip is not a backend error: {failure:?}"
        );
        assert!(
            app.health.breakers().is_empty(),
            "{backend:?}: missing endpoint must not record a backend failure"
        );
        assert!(
            app.health.quota_exhausted_for().is_none(),
            "{backend:?}: missing endpoint must not exhaust quota"
        );
    }
}
