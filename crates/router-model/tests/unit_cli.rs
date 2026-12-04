//! The `router-model` commands, run as the real binary.

use ai_router_model::data::{Example, is_holdout};
use ai_router_shared::scorer::Weights;
use ai_router_shared::{DecisionRecord, Tier};
use serde_json::json;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let dir =
            std::env::temp_dir().join(format!("router-model-cli-{}-{name}", std::process::id()));
        // Remove a previous run's scratch directory; cleanup is best-effort for test setup.
        // Best-effort cleanup: a leftover temp dir must not fail the test.
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).expect("test setup failed");
        Dir(dir)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn arg(&self, name: &str) -> String {
        self.file(name).display().to_string()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        // Scratch cleanup must not panic during unwinding from a failed assertion.
        // Best-effort cleanup: a leftover temp dir must not fail the test.
        std::fs::remove_dir_all(&self.0).ok();
    }
}

fn cmd() -> Command {
    Command::new(env!("CARGO_BIN_EXE_router-model"))
}

fn run(args: &[&str]) -> Output {
    cmd().args(args).output().expect("test setup failed")
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn ok(args: &[&str]) -> String {
    let o = run(args);
    assert!(o.status.success(), "{args:?} failed: {}", err(&o));
    out(&o)
}

fn fails(args: &[&str]) -> String {
    let o = run(args);
    assert!(
        !o.status.success(),
        "{args:?} should have failed: {}",
        out(&o)
    );
    err(&o)
}

fn write_examples(path: &PathBuf, examples: &[Example]) {
    let lines: Vec<String> = examples
        .iter()
        .map(|e| json!({ "text": e.text, "label": e.label.as_str() }).to_string())
        .collect();
    std::fs::write(path, lines.join("\n") + "\n").expect("test setup failed");
}

fn example(text: String, label: Tier) -> Example {
    Example {
        text,
        label,
        context_tokens: None,
        stats: None,
    }
}

fn record(requested: &str, ok: bool, min: Option<Tier>, prompt: &str) -> DecisionRecord {
    DecisionRecord {
        ts: 1,
        requested_model: requested.into(),
        backend: None,
        model: None,
        tier: Some(Tier::Local),
        profile: None,
        reason: String::new(),
        estimated_tokens: 10,
        has_tools: false,
        min_tier: min,
        stats: None,
        prompt: prompt.into(),
        ok,
    }
}

#[test]
fn init_prints_or_writes_the_built_in_weights_and_protects_existing_files() {
    let d = Dir::new("init");
    assert_eq!(
        Weights::from_toml_str(&ok(&["init"])).expect("test setup failed"),
        Weights::default()
    );

    let path = d.arg("weights.toml");
    ok(&["init", "--out", &path]);
    let written = std::fs::read_to_string(d.file("weights.toml")).expect("test setup failed");
    assert_eq!(
        Weights::from_toml_str(&written).expect("test setup failed"),
        Weights::default()
    );

    std::fs::write(d.file("weights.toml"), "# mine\n").expect("test setup failed");
    assert!(fails(&["init", "--out", &path]).contains("exists"));
    assert_eq!(
        std::fs::read_to_string(d.file("weights.toml")).expect("test setup failed"),
        "# mine\n"
    );
    ok(&["init", "--out", &path, "--force"]);
    assert!(
        std::fs::read_to_string(d.file("weights.toml"))
            .expect("test setup failed")
            .contains("[thresholds]")
    );
}

#[test]
fn explain_shows_the_decision_from_an_argument_or_stdin() {
    let shown = ok(&["explain", "why does this deadlock under load?"]);
    assert!(shown.contains("cloud_keyword `deadlock`"), "{shown}");
    assert!(
        shown.contains("scorer: cloud (cloud_keyword `deadlock` +10.0)"),
        "{shown}"
    );

    let mut child = cmd()
        .arg("explain")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("test setup failed");
    child
        .stdin
        .take()
        .expect("test setup failed")
        .write_all(b"rename this variable")
        .expect("test setup failed");
    let o = child.wait_with_output().expect("test setup failed");
    assert!(out(&o).contains("scorer: local (bias +1.5)"), "{}", out(&o));
}

#[test]
fn explain_uses_the_given_weights_and_rejects_bad_ones() {
    let d = Dir::new("explain-weights");
    let mut w = Weights::default();
    w.cloud.cloud_keyword = 0.0;
    std::fs::write(d.file("w.toml"), w.to_toml_string()).expect("test setup failed");
    let shown = ok(&[
        "explain",
        "--weights",
        &d.arg("w.toml"),
        "why does this deadlock",
    ]);
    assert!(shown.contains("scorer: local"), "{shown}");

    std::fs::write(d.file("bad.toml"), "[local]\nbias = 1.0\n").expect("test setup failed");
    let e = fails(&["explain", "--weights", &d.arg("bad.toml"), "x"]);
    assert!(e.contains("bad.toml") && e.contains("missing field"), "{e}");
    assert!(fails(&["explain", "--weights", &d.arg("nope.toml"), "x"]).contains("nope.toml"));
}

#[test]
fn review_labels_the_log_with_the_scorers_choice_and_the_result_can_be_evaluated() {
    let d = Dir::new("review");
    let records = [
        record("auto", true, Some(Tier::Remote), "implement a parser"),
        record("auto", false, Some(Tier::Local), "failed request"),
        record(
            "local/qwen",
            true,
            None,
            "explicit choice has no scorer answer",
        ),
    ];
    let lines: Vec<String> = records
        .iter()
        .map(|r| serde_json::to_string(r).expect("test setup failed"))
        .collect();
    std::fs::write(d.file("decisions.jsonl"), lines.join("\n")).expect("test setup failed");

    let log = d.arg("decisions.jsonl");
    let labels = d.arg("labels.jsonl");
    ok(&["review", "--log", &log, "--out", &labels]);
    let text = std::fs::read_to_string(d.file("labels.jsonl")).expect("test setup failed");
    assert_eq!(text.lines().count(), 1, "{text}");
    let reviewed: Example = serde_json::from_str(text.lines().next().expect("test setup failed"))
        .expect("test setup failed");
    assert_eq!(
        (reviewed.text.as_str(), reviewed.label),
        ("implement a parser", Tier::Remote)
    );

    assert!(fails(&["review", "--log", &log, "--out", &labels]).contains("exists"));

    // The reviewed file is valid input for `eval`, and too small for `fit`.
    let shown = ok(&["eval", "--data", &labels]);
    assert!(
        shown.contains("built-in weights:") && shown.contains("1 examples"),
        "{shown}"
    );
    let e = fails(&["fit", "--data", &labels, "--out", &d.arg("w.toml")]);
    assert!(e.contains("at least 20"), "{e}");
    assert!(!d.file("w.toml").exists());
}

#[test]
fn review_names_a_malformed_log_line_and_writes_no_labels() {
    let d = Dir::new("review-malformed");
    std::fs::write(d.file("decisions.jsonl"), "not json\n").expect("test setup failed");
    let log = d.arg("decisions.jsonl");
    let labels = d.arg("labels.jsonl");
    let e = fails(&["review", "--log", &log, "--out", &labels]);
    assert!(
        e.contains("decisions.jsonl:1"),
        "the failure should name the malformed log line, got: {e}"
    );
    assert!(
        !d.file("labels.jsonl").exists(),
        "no labels file should be written when the log cannot be read"
    );
}

#[test]
fn fit_then_eval_improves_on_the_built_in_weights() {
    let d = Dir::new("fit");
    let examples: Vec<Example> = (0..60)
        .map(|i| {
            if i % 2 == 1 {
                example(
                    format!("update src/a{i}.rs src/b.rs src/c.rs"),
                    Tier::Remote,
                )
            } else {
                example(format!("rename variable {i}"), Tier::Local)
            }
        })
        .collect();
    write_examples(&d.file("labels.jsonl"), &examples);

    let w = d.arg("w.toml");
    let st = d.arg("w.safetensors");
    let shown = ok(&[
        "fit",
        "--data",
        &d.arg("labels.jsonl"),
        "--out",
        &w,
        "--safetensors",
        &st,
    ]);
    assert!(shown.contains("held out, after:"), "{shown}");
    let fitted = Weights::from_toml_str(
        &std::fs::read_to_string(d.file("w.toml")).expect("test setup failed"),
    )
    .expect("test setup failed");
    assert!(
        fitted.remote.many_files > fitted.local.many_files,
        "{fitted:?}"
    );
    let header = std::fs::read(d.file("w.safetensors")).expect("test setup failed");
    assert!(header.len() > 96, "safetensors file is too small");

    let evaluated = ok(&["eval", "--data", &d.arg("labels.jsonl"), "--weights", &w]);
    let (built_in, fitted_part) = evaluated.split_once("w.toml").expect("both reports");
    assert!(built_in.contains("accuracy 50.0%"), "{evaluated}");
    assert!(fitted_part.contains("accuracy 100.0%"), "{evaluated}");

    let e = fails(&["fit", "--data", &d.arg("labels.jsonl"), "--out", &w]);
    assert!(e.contains("exists"), "{e}");
}

#[test]
fn fit_refuses_to_write_weights_that_do_worse_on_the_held_out_examples() {
    let d = Dir::new("holdout");
    // Everything mentions several files. Training examples say that is remote
    // work; the held-out ones say local. A fit on the former must lose on the latter.
    let examples: Vec<Example> = (0..300)
        .map(|i| {
            let text = format!("update src/a.rs src/b.rs src/c.rs, variant {i}");
            let label = if is_holdout(&example(text.clone(), Tier::Local)) {
                Tier::Local
            } else {
                Tier::Remote
            };
            example(text, label)
        })
        .collect();
    assert!(examples.iter().any(|e| e.label == Tier::Local));
    write_examples(&d.file("labels.jsonl"), &examples);

    let (data, w) = (d.arg("labels.jsonl"), d.arg("w.toml"));
    let e = fails(&["fit", "--data", &data, "--out", &w]);
    assert!(e.contains("does worse on the held-out"), "{e}");
    assert!(!d.file("w.toml").exists());

    ok(&["fit", "--data", &data, "--out", &w, "--force"]);
    assert!(d.file("w.toml").exists());
}

#[test]
fn missing_data_files_are_reported_by_name() {
    let e = fails(&["eval", "--data", "/nonexistent/labels.jsonl"]);
    assert!(e.contains("/nonexistent/labels.jsonl"), "{e}");
}

#[test]
fn eval_names_a_weights_file_that_is_not_usable() {
    let d = Dir::new("eval-bad-weights");
    write_examples(
        &d.file("labels.jsonl"),
        &[example("rename variable".to_owned(), Tier::Local)],
    );
    std::fs::write(d.file("bad.toml"), "not = [valid").expect("test setup failed");
    let e = fails(&[
        "eval",
        "--data",
        &d.arg("labels.jsonl"),
        "--weights",
        &d.arg("bad.toml"),
    ]);
    assert!(
        e.contains("bad.toml"),
        "the failure should name the weights file, got: {e}"
    );
}

/// `count` labelled examples, half of which need remote work.
fn many_files_labels(d: &Dir, count: usize) -> String {
    let examples: Vec<Example> = (0..count)
        .map(|i| {
            if i % 2 == 1 {
                example(
                    format!("update src/a{i}.rs src/b.rs src/c.rs"),
                    Tier::Remote,
                )
            } else {
                example(format!("rename variable {i}"), Tier::Local)
            }
        })
        .collect();
    write_examples(&d.file("labels.jsonl"), &examples);
    d.arg("labels.jsonl")
}

#[test]
fn a_tilde_in_the_log_path_means_home() {
    let d = Dir::new("home");
    let record = record("auto", true, Some(Tier::Local), "rename x");
    std::fs::write(
        d.file("decisions.jsonl"),
        serde_json::to_string(&record).expect("test setup failed"),
    )
    .expect("test setup failed");

    let o = cmd()
        .env("HOME", &d.0)
        .args([
            "review",
            "--log",
            "~/decisions.jsonl",
            "--out",
            &d.arg("out.jsonl"),
        ])
        .output()
        .expect("test setup failed");
    assert!(o.status.success(), "{}", err(&o));
    assert_eq!(
        std::fs::read_to_string(d.file("out.jsonl"))
            .expect("test setup failed")
            .lines()
            .count(),
        1
    );
}

#[test]
fn explain_reports_a_stdin_that_is_not_text() {
    let mut child = cmd()
        .arg("explain")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("test setup failed");
    child
        .stdin
        .take()
        .expect("test setup failed")
        .write_all(&[0xff, 0xfe, 0xfd])
        .expect("test setup failed");
    let o = child.wait_with_output().expect("test setup failed");
    assert!(!o.status.success());
    assert!(err(&o).contains("UTF-8"), "{}", err(&o));
}

#[test]
fn outputs_that_cannot_be_written_are_reported() {
    let d = Dir::new("unwritable");
    std::fs::write(d.file("plain"), "x").expect("test setup failed");
    std::fs::create_dir(d.file("dir")).expect("test setup failed");

    // Below a regular file, so even the directory cannot be created.
    assert!(!fails(&["init", "--out", &d.arg("plain/weights.toml")]).is_empty());
    // A directory where the file should go.
    let e = fails(&["init", "--out", &d.arg("dir"), "--force"]);
    assert!(e.contains("cannot write"), "{e}");
}

#[test]
fn unusable_inputs_are_reported_by_name() {
    let d = Dir::new("inputs");
    let labels = many_files_labels(&d, 25);
    let (missing, w) = (d.arg("nope.toml"), d.arg("w.toml"));

    let review = fails(&["review", "--log", &d.arg("nope.jsonl"), "--out", &w]);
    assert!(review.contains("nope.jsonl"), "{review}");

    let eval = fails(&["eval", "--data", &labels, "--weights", &missing]);
    assert!(eval.contains("nope.toml"), "{eval}");

    let fit_weights = fails(&["fit", "--data", &labels, "--weights", &missing, "--out", &w]);
    assert!(fit_weights.contains("nope.toml"), "{fit_weights}");

    let fit_data = fails(&["fit", "--data", &d.arg("nope.jsonl"), "--out", &w]);
    assert!(fit_data.contains("nope.jsonl"), "{fit_data}");
    assert!(!d.file("w.toml").exists());
}

#[test]
fn fit_without_examples_is_an_error_even_when_the_minimum_allows_it() {
    let d = Dir::new("empty");
    std::fs::write(d.file("empty.jsonl"), "").expect("test setup failed");
    let e = fails(&[
        "fit",
        "--data",
        &d.arg("empty.jsonl"),
        "--min-examples",
        "0",
        "--no-holdout",
        "--out",
        &d.arg("w.toml"),
    ]);
    assert!(e.contains("no examples to fit"), "{e}");
}

#[test]
fn fit_refuses_weights_that_are_not_finite_numbers() {
    let d = Dir::new("nan");
    let labels = many_files_labels(&d, 40);
    let e = fails(&[
        "fit",
        "--data",
        &labels,
        "--lr",
        "nan",
        "--out",
        &d.arg("w.toml"),
    ]);
    assert!(e.contains("finite"), "{e}");
    assert!(!d.file("w.toml").exists());
}

#[test]
fn the_safetensors_export_is_protected_like_the_toml() {
    let d = Dir::new("safetensors");
    let labels = many_files_labels(&d, 40);
    let st = d.arg("w.safetensors");
    let fit = |out: &str, extra: &[&str]| {
        let mut args = vec!["fit", "--data", &labels, "--no-holdout", "--out", out];
        args.extend_from_slice(extra);
        run(&args)
    };

    let first = fit(&d.arg("one.toml"), &["--safetensors", &st]);
    assert!(first.status.success(), "{}", err(&first));

    let again = fit(&d.arg("two.toml"), &["--safetensors", &st]);
    assert!(!again.status.success());
    assert!(err(&again).contains("exists"), "{}", err(&again));

    let forced = fit(&d.arg("two.toml"), &["--safetensors", &st, "--force"]);
    assert!(forced.status.success(), "{}", err(&forced));

    let nowhere = d.arg("no/such/dir/w.safetensors");
    let broken = fit(&d.arg("three.toml"), &["--safetensors", &nowhere]);
    assert!(!broken.status.success());
}

/// Runs the command with stdout on a device that rejects every write.
#[cfg(target_os = "linux")]
fn stdout_is_full(args: &[&str]) -> Output {
    let full = std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/full")
        .expect("test setup failed");
    cmd()
        .args(args)
        .stdout(full)
        .output()
        .expect("test setup failed")
}

#[cfg(target_os = "linux")]
#[test]
fn a_stdout_that_cannot_be_written_is_reported_without_a_panic() {
    for args in [&["init"][..], &["explain", "rename this variable"][..]] {
        let o = stdout_is_full(args);
        assert!(
            !o.status.success(),
            "{args:?} should fail when stdout is full"
        );
        let e = err(&o);
        assert!(
            e.contains("cannot write") && e.contains("stdout"),
            "{args:?}: {e}"
        );
        assert!(!e.contains("panicked"), "{args:?} panicked: {e}");
    }
}

#[test]
fn a_bare_file_name_is_written_to_the_working_directory() {
    let d = Dir::new("bare-name");
    let o = cmd()
        .current_dir(&d.0)
        .args(["init", "--out", "weights.toml"])
        .output()
        .expect("test setup failed");
    assert!(o.status.success(), "{}", err(&o));
    assert!(d.file("weights.toml").exists());
}
