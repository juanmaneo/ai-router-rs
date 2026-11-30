#![allow(clippy::expect_used)]
//! Tests for the shared `Tier` and `DecisionRecord` types.

use router_shared::scorer::Measures;
use router_shared::{DecisionRecord, Tier};

#[test]
fn tier_roundtrip() {
    for t in Tier::ALL {
        assert_eq!(Tier::parse(t.as_str()), Some(t));
    }
    assert_eq!(Tier::parse(" Cloud "), Some(Tier::Cloud));
    assert_eq!(Tier::parse("gemini"), None);
}

#[test]
fn tier_ordering_is_cheapest_first() {
    assert!(Tier::Local < Tier::Remote && Tier::Remote < Tier::Cloud);
}

#[test]
fn record_json_roundtrip() {
    let r = DecisionRecord {
        ts: 1,
        requested_model: "auto".into(),
        backend: Some("ollama@h".into()),
        model: Some("m".into()),
        tier: Some(Tier::Local),
        profile: None,
        reason: "scorer: local (bias +1.5)".into(),
        estimated_tokens: 12,
        has_tools: false,
        min_tier: Some(Tier::Remote),
        stats: Some(Measures {
            chars: 2,
            files: 0,
            code_lines: 0,
        }),
        prompt: "hi".into(),
        ok: true,
    };
    let s = serde_json::to_string(&r).expect("test setup failed");
    assert!(s.contains("\"tier\":\"local\""));
    assert_eq!(
        serde_json::from_str::<DecisionRecord>(&s).expect("test setup failed"),
        r
    );
}

#[test]
fn records_written_before_the_stats_field_still_parse() {
    let old = r#"{"ts":1,"requested_model":"auto","backend":null,"model":null,"tier":"local","profile":null,"reason":"r","estimated_tokens":3,"has_tools":false,"prompt":"p","ok":true}"#;
    let r: DecisionRecord = serde_json::from_str(old).expect("test setup failed");
    assert_eq!(r.tier, Some(Tier::Local));
    assert_eq!(r.min_tier, None);
    assert_eq!(r.stats, None);
}
