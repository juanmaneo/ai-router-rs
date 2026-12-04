//! Labelled examples: reading them from hand-labelled files and decision logs,
//! the labels a log record carries, and the hold-out split.

use ai_router_model::data::*;
use ai_router_shared::{DecisionRecord, Tier};

fn rec(model: &str, ok: bool, prompt: &str) -> DecisionRecord {
    DecisionRecord {
        ts: 1,
        requested_model: model.into(),
        backend: None,
        model: None,
        tier: Some(Tier::Local),
        profile: None,
        reason: String::new(),
        estimated_tokens: 50,
        has_tools: false,
        min_tier: Some(Tier::Local),
        stats: None,
        prompt: prompt.into(),
        ok,
    }
}

#[test]
fn only_tiers_chosen_by_hand_are_labels() {
    assert_eq!(chosen_tier("local/qwen3.6:35b-a3b"), Some(Tier::Local));
    assert_eq!(chosen_tier("remote/x"), Some(Tier::Remote));
    assert_eq!(chosen_tier("anthropic/claude-haiku-5-5"), Some(Tier::Cloud));
    assert_eq!(chosen_tier("gemini/g"), Some(Tier::Cloud));
    assert_eq!(chosen_tier("auto:cloud"), Some(Tier::Cloud));
    assert_eq!(chosen_tier("auto"), None);
    assert_eq!(chosen_tier("auto:local"), None);
    assert_eq!(chosen_tier("profile/rust"), None);
}

#[test]
fn failed_and_pipeline_records_are_not_examples() {
    assert!(from_record(&rec("remote/m", true, "hi")).is_some());
    assert!(from_record(&rec("remote/m", false, "hi")).is_none());
    let mut p = rec("remote/m", true, "hi");
    p.profile = Some("rust".into());
    assert!(from_record(&p).is_none());
    assert!(from_record(&rec("auto", true, "hi")).is_none());
}

#[test]
fn loads_both_line_kinds_and_the_later_label_wins() {
    let dir = std::env::temp_dir().join(format!("router-model-data-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("test setup failed");
    let path = dir.join("mix.jsonl");
    let lines = [
        serde_json::to_string(&rec("anthropic/c", true, "why deadlock"))
            .expect("test setup failed"),
        serde_json::to_string(&rec("auto", true, "ignored")).expect("test setup failed"),
        r#"{"text": "rename x", "label": "local"}"#.to_owned(),
        String::new(),
        r#"{"text": "rename x", "label": "remote"}"#.to_owned(),
    ];
    std::fs::write(&path, lines.join("\n")).expect("test setup failed");
    let (ex, stats) = load(&[&path]).expect("test setup failed");
    assert_eq!(
        stats,
        LoadStats {
            lines: 4,
            labelled: 2,
            unlabelled: 1,
            replaced: 1
        }
    );
    assert_eq!(ex[0].label, Tier::Cloud);
    assert_eq!(ex[0].context_tokens(), 50);
    assert_eq!(
        (ex[1].text.as_str(), ex[1].label),
        ("rename x", Tier::Remote)
    );

    std::fs::write(&path, "{\"text\": \"x\", \"label\": \"gemini\"}\n").expect("test setup failed");
    let e = format!("{:#}", load(&[&path]).expect_err("test setup failed"));
    assert!(e.contains("mix.jsonl:1"), "{e}");
    // Scratch cleanup must not mask the test result.
    // Best-effort cleanup: a leftover temp dir must not fail the test.
    std::fs::remove_dir_all(&dir).ok();
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("router-model-data-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("test setup failed");
    dir
}

#[test]
fn malformed_lines_are_reported_with_file_and_line() {
    let dir = scratch("malformed");
    let path = dir.join("bad.jsonl");
    let error = |content: &str| {
        std::fs::write(&path, content).expect("test setup failed");
        format!("{:#}", load(&[&path]).expect_err("test setup failed"))
    };

    let not_json = error("{\"text\": \"ok\", \"label\": \"local\"}\nnot json\n");
    assert!(not_json.contains("bad.jsonl:2"), "{not_json}");

    let neither = error("{\"hello\": 1}\n");
    assert!(neither.contains("bad.jsonl:1"), "{neither}");
    // Scratch cleanup must not mask the test result.
    // Best-effort cleanup: a leftover temp dir must not fail the test.
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn read_records_reports_unreadable_files_and_bad_lines() {
    let dir = scratch("records");
    let path = dir.join("log.jsonl");

    let missing = format!("{:#}", read_records(&path).expect_err("test setup failed"));
    assert!(missing.contains("cannot read"), "{missing}");

    let good = serde_json::to_string(&rec("local/m", true, "hi")).expect("test setup failed");
    std::fs::write(&path, format!("{good}\n\n{good}\n")).expect("test setup failed");
    assert_eq!(read_records(&path).expect("test setup failed").len(), 2);

    std::fs::write(&path, format!("{good}\n{{\"ts\": \"later\"}}\n")).expect("test setup failed");
    let bad = format!("{:#}", read_records(&path).expect_err("test setup failed"));
    assert!(bad.contains("log.jsonl:2"), "{bad}");
    // Scratch cleanup must not mask the test result.
    // Best-effort cleanup: a leftover temp dir must not fail the test.
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn loading_a_file_that_is_not_there_names_it() {
    let missing = scratch("missing").join("nope.jsonl");
    let error = format!("{:#}", load(&[&missing]).expect_err("test setup failed"));
    assert!(
        error.contains("cannot read") && error.contains("nope.jsonl"),
        "{error}"
    );
}

#[test]
fn the_holdout_split_is_stable_and_about_a_fifth() {
    let ex: Vec<Example> = (0..1000)
        .map(|i| Example {
            text: format!("request number {i}"),
            label: Tier::Local,
            context_tokens: None,
            stats: None,
        })
        .collect();
    let held = ex.iter().filter(|e| is_holdout(e)).count();
    assert!((150..250).contains(&held), "{held}");
    let known_request = Example {
        text: "foobar".into(),
        label: Tier::Local,
        context_tokens: None,
        stats: None,
    };
    assert!(
        !is_holdout(&known_request),
        "the public holdout decision should stay stable for the FNV reference input"
    );
}

#[test]
fn review_lines_use_the_scorer_answer_as_the_label() {
    let mut a = rec("auto", true, "x");
    a.min_tier = Some(Tier::Remote);
    let out = review_lines(&[a, rec("auto", false, "y"), rec("local/m", true, "z")]);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].label, Tier::Remote);
}
