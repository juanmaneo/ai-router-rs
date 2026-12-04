//! Tests for `ai_router_shared::scorer` through its public API.

use regex::Regex;
use ai_router_shared::Tier;
use ai_router_shared::scorer::*;

/// The original first-match rules, kept here as the specification the
/// built-in weights must reproduce.
fn legacy(text: &str, context_tokens: usize) -> Tier {
    let cloud = Regex::new(
            r"(?i)\b(architect(ure)?|system design|threat model|security (audit|review)|formal(ly)? (proof|verif)|prove that|race condition|deadlock|undefined behaviou?r|unsound|lifetime error|borrow checker|migrate (the )?(whole|entire)|across the (whole |entire )?(code ?base|project|repo)|deep(ly)? (analy[sz]e|review)|root cause)\b",
        )
        .expect("test setup failed");
    let remote = Regex::new(
            r"(?i)\b(refactor|optimi[sz]e|performance|benchmark|concurren(t|cy)|async|generic(s)?|trait bounds?|macro|implement|design)\b",
        )
        .expect("test setup failed");
    let chars = text.chars().count();
    if cloud.is_match(text) {
        Tier::Cloud
    } else if context_tokens > 24_000 || chars > 6_000 || (remote.is_match(text) && chars > 1_500) {
        Tier::Remote
    } else {
        Tier::Local
    }
}

#[test]
fn built_in_weights_reproduce_the_original_rules() {
    let scorer = Scorer::new(Weights::default()).expect("test setup failed");
    let mut cases = 0;
    for cloud_kw in [None, Some("why is there a deadlock")] {
        for remote_kw in [None, Some("refactor this")] {
            for len in [10usize, 1_499, 1_501, 5_999, 6_001, 20_000] {
                for ctx in [0, 24_000, 24_001, 90_000] {
                    let mut text = String::new();
                    text.push_str(cloud_kw.unwrap_or(""));
                    text.push(' ');
                    text.push_str(remote_kw.unwrap_or(""));
                    text.push(' ');
                    let pad = len.saturating_sub(text.chars().count());
                    text.push_str(&"z".repeat(pad));
                    let got = scorer.decide(&text, ctx).tier;
                    let case = format!(
                        "cloud={cloud_kw:?} remote={remote_kw:?} len={} ctx={ctx}",
                        text.chars().count()
                    );
                    assert_eq!(got, legacy(&text, ctx), "{case}");
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 2 * 2 * 6 * 4);
}

#[test]
fn the_reason_names_the_features_that_fired() {
    let s = Scorer::new(Weights::default()).expect("test setup failed");
    let cloud = s.decide("why does this deadlock under load?", 100);
    assert_eq!(cloud.tier, Tier::Cloud);
    assert_eq!(
        cloud.reason,
        "scorer: cloud (cloud_keyword `deadlock` +10.0)"
    );
    let local = s.decide("rename this variable", 100);
    assert_eq!(local.reason, "scorer: local (bias +1.5)");
    let long = format!("refactor this module\n{}", "fn a() {}\n".repeat(200));
    let remote = s.decide(&long, 100);
    assert_eq!(remote.tier, Tier::Remote);
    assert_eq!(
        remote.reason,
        "scorer: remote (remote_keyword `refactor` +1.0, substantial_request +1.0)"
    );
}

#[test]
fn files_and_code_size_are_inert_until_weighted() {
    let s = Scorer::new(Weights::default()).expect("test setup failed");
    let big = Measures {
        chars: 100,
        files: 9,
        code_lines: 900,
    };
    assert_eq!(s.decide_with("hi", &big, 0).tier, Tier::Local);

    let mut w = Weights::default();
    w.remote.big_code = 2.0;
    let weighted = Scorer::new(w).expect("weights with a big_code weight should be valid");
    assert_eq!(weighted.decide_with("hi", &big, 0).tier, Tier::Remote);
    assert_eq!(weighted.decide("hi", 0).tier, Tier::Local);
}

#[test]
fn measures_count_files_and_fenced_lines() {
    let m = Measures::of("fix src/a.rs and src/a.rs and b.py\n```rust\nfn a() {}\nfn b() {}\n```");
    assert_eq!((m.files, m.code_lines), (2, 2));
    assert_eq!(Measures::of("héllo").chars, 5);
}

#[test]
fn a_tie_goes_to_the_cheaper_tier() {
    let mut w = Weights::default();
    w.remote.bias = 1.5;
    let s = Scorer::new(w).expect("test setup failed");
    assert_eq!(s.decide("hi", 0).tier, Tier::Local);
}

#[test]
fn weights_roundtrip_through_toml() {
    let w = Weights::default();
    let text = w.to_toml_string();
    assert!(text.starts_with("# ai-router scoring weights"));
    assert_eq!(Weights::from_toml_str(&text).expect("test setup failed"), w);
    assert_eq!(Weights::from_toml_str("").expect("test setup failed"), w);
}

#[test]
fn custom_weights_and_keywords_roundtrip_through_toml() {
    let mut w = Weights::default();
    w.thresholds.big_code_lines = 77;
    w.local.bias = -0.25;
    w.keywords.cloud = vec![
        "say \"hi\"".into(),
        "a\\\\b".into(),
        "tab\there\u{1}".into(),
    ];
    w.keywords.remote = vec!["plain".into()];
    let text = w.to_toml_string();
    assert_eq!(
        Weights::from_toml_str(&text).expect("test setup failed"),
        w,
        "{text}"
    );
}

#[test]
fn a_partial_override_keeps_the_other_defaults() {
    let w =
        Weights::from_toml_str("[thresholds]\nbig_code_lines = 50\n").expect("test setup failed");
    assert_eq!(w.thresholds.big_code_lines, 50);
    assert_eq!(w.thresholds.context_tokens, 24_000);
    assert_eq!(w.keywords, Keywords::default());
}

#[test]
fn bad_weight_files_are_rejected() {
    let err = |t: &str| {
        Scorer::from_toml_str(t)
            .expect_err("test setup failed")
            .to_string()
    };
    assert!(err("[local]\nbias = 3.0\n").contains("missing field"));
    assert!(err("typo = 1\n").contains("unknown field"));
    let mut w = Weights::default();
    w.cloud.bias = f64::NAN;
    assert!(err(&w.to_toml_string()).contains("finite"));
    assert!(err("[keywords]\ncloud = [\"(\"]\n").contains("keywords.cloud"));
    assert!(err("[keywords]\nremote = [\"(\"]\n").contains("keywords.remote"));
    assert!(err("[keywords]\nremote = [\" \"]\n").contains("empty entry"));
}

#[test]
fn infinite_weights_are_written_as_inf_and_rejected_on_load() {
    let mut w = Weights::default();
    w.cloud.bias = f64::NEG_INFINITY;
    let text = w.to_toml_string();
    assert!(
        text.contains("bias = -inf"),
        "infinite weights must be written as TOML `-inf`, got: {text}"
    );
    let err = Scorer::from_toml_str(&text)
        .expect_err("an infinite weight must be rejected")
        .to_string();
    assert!(err.contains("finite"), "{err}");
}

#[test]
fn building_a_scorer_validates_weights_that_did_not_come_from_toml() {
    let mut w = Weights::default();
    w.local.bias = f64::INFINITY;
    assert!(
        Scorer::new(w)
            .expect_err("test setup failed")
            .to_string()
            .contains("finite")
    );
}

#[test]
fn empty_keyword_lists_switch_the_keyword_features_off() {
    let mut w = Weights::default();
    w.keywords.cloud = Vec::new();
    w.keywords.remote = Vec::new();
    let s = Scorer::new(w).expect("test setup failed");
    assert_eq!(s.decide("why is there a deadlock", 0).tier, Tier::Local);
    assert_eq!(
        s.features(
            "why is there a deadlock",
            &Measures::of("why is there a deadlock"),
            0
        )
        .values[..2],
        [0.0, 0.0],
        "empty keyword lists should disable both keyword features"
    );
}

#[test]
fn custom_keywords_and_weights_change_the_decision() {
    let mut w = Weights::default();
    w.keywords.cloud = vec!["kubernetes".into()];
    let s = Scorer::new(w).expect("test setup failed");
    assert_eq!(s.decide("fix my Kubernetes setup", 0).tier, Tier::Cloud);
    assert_eq!(s.decide("why does this deadlock", 0).tier, Tier::Local);
}
