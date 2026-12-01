#![allow(clippy::expect_used)]
//! Sticky-target matching of chain steps, through the public API.

use ai_router::config::Config;
use ai_router::router::{App, Step, Target};
use router_shared::Tier;

const EXAMPLE: &str = include_str!("../../../config.example.toml");

fn app() -> App {
    let mut cfg = Config::from_toml_str(EXAMPLE).expect("the example config should parse");
    cfg.cache
        .as_mut()
        .expect("the example has a [cache]")
        .path
        .clear();
    App::new(cfg).expect("the example config should build an app")
}

fn quota_fallback_step(model: &str) -> Step {
    Step::QuotaFallback {
        model: model.to_owned(),
        provider: "generativelanguage.googleapis.com/v1beta".to_owned(),
    }
}

fn compat_target(model: &str) -> Target {
    Target::Compat {
        tier: Tier::Cloud,
        quota_fallback: true,
        provider: "generativelanguage.googleapis.com/v1beta".to_owned(),
        model: model.to_owned(),
    }
}

#[test]
fn a_quota_fallback_step_matches_the_sticky_target_it_served() {
    let app = app();
    assert!(app.step_matches_target(&quota_fallback_step("gemini-x"), &compat_target("gemini-x")));
}

#[test]
fn a_quota_fallback_step_does_not_match_a_different_model() {
    let app = app();
    assert!(!app.step_matches_target(&quota_fallback_step("gemini-x"), &compat_target("gemini-y")));
}

#[test]
fn a_quota_fallback_step_does_not_match_a_local_target() {
    let app = app();
    let local = Target::Ollama {
        tier: Tier::Local,
        host: "http://127.0.0.1:11434".to_owned(),
        model: "gemini-x".to_owned(),
    };
    assert!(!app.step_matches_target(&quota_fallback_step("gemini-x"), &local));
}
