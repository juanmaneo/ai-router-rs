//! Unit tests for `ai_router::health`, exercising the public API.

use ai_router::backends::BackendError;
use ai_router::backends::ollama::{ModelDetails, ThinkingDetails};
use ai_router::health::*;

use std::time::Duration;

fn h() -> Health {
    Health::new(
        Duration::from_secs(30),
        Duration::from_secs(10),
        Duration::from_secs(30),
    )
}

#[test]
fn breaker_opens_after_threshold_and_resets_on_success() {
    let h = h();
    let e = BackendError::Unreachable("x".into());
    h.failure("k", &e, 2);
    assert!(h.open_for("k").is_none());
    h.failure("k", &e, 2);
    let open = h.open_for("k").expect("test setup failed");
    assert!(open <= Duration::from_secs(30) && open > Duration::from_secs(25));
    h.success("k");
    assert!(h.open_for("k").is_none());
}

#[test]
fn cooldown_grows() {
    let h = h();
    let e = BackendError::Timeout("x".into());
    h.failure("k", &e, 1);
    h.failure("k", &e, 1);
    assert!(h.open_for("k").expect("test setup failed") > Duration::from_secs(55));
}

#[test]
fn request_errors_do_not_trip_the_breaker() {
    let h = h();
    h.failure(
        "k",
        &BackendError::Rejected {
            status: 400,
            message: "bad".into(),
        },
        1,
    );
    h.failure("k", &BackendError::ModelMissing("m".into()), 1);
    assert!(h.open_for("k").is_none());
    assert_eq!(
        h.breakers()[0].last_error.as_deref(),
        Some("model `m` not found")
    );
}

#[test]
fn model_access_denial_does_not_open_a_provider_breaker_but_bad_credentials_do() {
    let h = h();
    h.failure(
        "provider",
        &BackendError::Auth {
            status: 403,
            message: "model access denied".into(),
        },
        1,
    );
    assert!(h.open_for("provider").is_none());

    h.failure(
        "provider",
        &BackendError::Auth {
            status: 401,
            message: "invalid credentials".into(),
        },
        1,
    );
    assert!(h.open_for("provider").is_some());
}

#[test]
fn quota_window() {
    let h = h();
    assert!(h.quota_exhausted_for().is_none());
    h.mark_quota(Duration::from_secs(60), "429");
    assert_eq!(h.quota_exhausted_for().expect("test setup failed").1, "429");
}

#[test]
fn quota_error_counts_are_per_model_and_reset_on_a_new_utc_day() {
    let health = h();
    assert_eq!(health.record_quota_error("gemini/hydrogen", 10), 1);
    assert_eq!(health.record_quota_error("gemini/hydrogen", 10), 2);
    assert_eq!(health.record_quota_error("gemini/neon", 10), 1);
    assert!(!health.quota_error_marked("gemini/hydrogen", 10, 3));
    assert!(health.quota_error_marked("gemini/hydrogen", 10, 2));
    assert!(!health.quota_error_marked("gemini/hydrogen", 11, 1));
    assert_eq!(health.record_quota_error("gemini/hydrogen", 11), 1);
    assert!(health.quota_error_marked("gemini/hydrogen", 11, 1));
}

#[test]
fn zero_quota_error_threshold_disables_marking() {
    let health = h();
    health.record_quota_error("openai/luna", 10);
    assert!(!health.quota_error_marked("openai/luna", 10, 0));
}

#[test]
fn quota_error_views_only_show_the_current_day_sorted_by_key() {
    let health = h();
    health.record_quota_error("gemini/hydrogen", 10);
    health.record_quota_error("openai/luna", 10);
    health.record_quota_error("openai/luna", 10);
    health.record_quota_error("anthropic/haiku", 9);
    let views = health.quota_error_views(10, 2);
    let keys: Vec<&str> = views.iter().map(|view| view.key.as_str()).collect();
    assert_eq!(keys, ["gemini/hydrogen", "openai/luna"]);
    assert!(!views[0].marked);
    assert!(views[1].marked);
}

#[test]
fn token_budget_resets_monthly() {
    let h = h();
    assert_eq!(h.add_anthropic_tokens(5, 10), 10);
    assert_eq!(h.add_anthropic_tokens(5, 5), 15);
    assert_eq!(h.add_anthropic_tokens(6, 1), 1);
    assert_eq!(h.anthropic_tokens(5), 0);
}

#[test]
fn month_index_handles_the_full_unsigned_timestamp_range_through_the_public_api() {
    let index = ai_router::health::month_index(u64::MAX);
    assert!(
        index < 8_000_000_000_000,
        "the result must remain a month index"
    );
}

#[test]
fn month_index_known_dates() {
    // 2026-11-17 00:00:00 UTC
    assert_eq!(month_index(1_795_305_600), 2026 * 12 + 10);
    // 2000-03-01
    assert_eq!(month_index(951_868_800), 2000 * 12 + 2);
    // 1970-01-01
    assert_eq!(month_index(0), 1970 * 12);
}

fn unreachable() -> BackendError {
    BackendError::Unreachable("down".into())
}

#[test]
fn breakers_are_listed_by_key_with_their_remaining_cooldown() {
    let h = Health::new(
        Duration::from_secs(30),
        Duration::from_secs(10),
        Duration::from_secs(30),
    );
    h.failure("zeta", &unreachable(), 1);
    h.failure("alpha", &unreachable(), 1);
    let views = h.breakers();
    let keys: Vec<&str> = views.iter().map(|b| b.key.as_str()).collect();
    assert_eq!(keys, ["alpha", "zeta"]);
    assert!(views[0].open_for_seconds.is_some_and(|s| s > 0));
}

#[test]
fn a_breaker_whose_cooldown_has_passed_shows_no_remaining_time() {
    let h = Health::new(
        Duration::ZERO,
        Duration::from_secs(10),
        Duration::from_secs(30),
    );
    h.failure("host", &unreachable(), 1);
    let views = h.breakers();
    assert_eq!(views[0].open_for_seconds, None);
}

#[test]
fn cached_answers_expire_with_their_ttl() {
    let h = Health::new(
        Duration::from_secs(30),
        Duration::from_secs(10),
        Duration::from_secs(30),
    );
    h.store_net("host", true);
    assert_eq!(h.cached_net("host"), Some(true));
    assert_eq!(h.cached_net("other"), None);
    h.store_tags("host", Ok(std::sync::Arc::from(["m".into()])));
    let tags = h
        .cached_tags("host")
        .expect("fresh tags are cached")
        .expect("the stored probe succeeded");
    assert_eq!(tags.as_ref(), ["m"]);
    assert!(h.cached_tags("other").is_none());

    let no_cache = Health::new(Duration::from_secs(30), Duration::ZERO, Duration::ZERO);
    no_cache.store_net("host", true);
    assert_eq!(no_cache.cached_net("host"), None);
    no_cache.store_tags("host", Ok(std::sync::Arc::from(["m".into()])));
    assert!(
        no_cache.cached_tags("host").is_none(),
        "a zero TTL should cache no tags"
    );
}

#[test]
fn capability_cache_checks_a_single_capability_and_clears_by_host() {
    let h = h();
    h.store_caps("host", "model", vec!["tools".into(), "thinking".into()]);
    h.store_caps("other", "model", vec!["images".into()]);

    assert_eq!(h.cached_cap("host", "model", "tools"), Some(true));
    assert_eq!(h.cached_cap("host", "model", "images"), Some(false));
    assert_eq!(h.cached_cap("host", "missing", "tools"), None);

    h.clear_caps_for_host("host");
    assert_eq!(h.cached_cap("host", "model", "tools"), None);
    assert_eq!(h.cached_cap("other", "model", "images"), Some(true));
}

#[test]
fn model_details_cache_is_per_host_and_expires_with_health_ttl() {
    let health = h();
    let details = ModelDetails {
        capabilities: vec!["tools".into(), "thinking".into()],
        context_length: Some(262_144),
        thinking: Some(ThinkingDetails {
            values: vec![serde_json::json!(true), serde_json::json!(false)],
            default: Some(serde_json::json!(true)),
        }),
    };
    health.store_model_details("host", "lfm3:latest", details.clone());
    assert_eq!(
        health.cached_model_details("host", "lfm3:latest"),
        Some(details)
    );
    assert!(
        health
            .cached_model_details("other", "lfm3:latest")
            .is_none()
    );

    health.clear_caps_for_host("host");
    assert!(health.cached_model_details("host", "lfm3:latest").is_none());
}

#[test]
fn an_exhausted_quota_reports_how_long_is_left() {
    let h = Health::new(
        Duration::from_secs(30),
        Duration::from_secs(10),
        Duration::from_secs(30),
    );
    assert!(h.quota_exhausted_for().is_none());
    h.mark_quota(Duration::from_secs(60), "usage limit");
    let (left, why) = h.quota_exhausted_for().expect("test setup failed");
    assert!(left.as_secs() > 0);
    assert_eq!(why, "usage limit");
    h.mark_quota(Duration::ZERO, "over");
    assert!(h.quota_exhausted_for().is_none());
}
