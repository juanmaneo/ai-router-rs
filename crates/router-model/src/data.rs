//! Labelled examples for the fit: read from the decision log and from
//! hand-labelled JSONL files.

use anyhow::{Context, Result};
use router_shared::scorer::Measures;
use router_shared::{DecisionRecord, Tier};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// One labelled request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Example {
    pub text: String,
    pub label: Tier,
    /// Size of the whole conversation; defaults to the text's own size.
    #[serde(default)]
    pub context_tokens: Option<usize>,
    /// Sizes of the full message; defaults to measuring `text`.
    #[serde(default)]
    pub stats: Option<Measures>,
}

impl Example {
    pub fn stats(&self) -> Measures {
        self.stats.unwrap_or_else(|| Measures::of(&self.text))
    }

    pub fn context_tokens(&self) -> usize {
        self.context_tokens
            .unwrap_or_else(|| self.text.chars().count().div_ceil(4))
    }
}

/// The tier a user chose by hand, which is the label of a logged request.
/// Requests the router decided itself (`auto`, `auto:local`) carry no label:
/// learning from them would only teach the scorer its own past answers.
pub fn chosen_tier(requested_model: &str) -> Option<Tier> {
    if requested_model == "auto:cloud" {
        return Some(Tier::Cloud);
    }
    let (prefix, _) = requested_model.split_once('/')?;
    match prefix {
        "local" => Some(Tier::Local),
        "remote" => Some(Tier::Remote),
        "anthropic" | "cloud" | "gemini" => Some(Tier::Cloud),
        _ => None,
    }
}

/// A decision-log record as a labelled example, when it is one: answered
/// successfully, not a pipeline, and on a tier the user chose.
pub fn from_record(r: &DecisionRecord) -> Option<Example> {
    if !r.ok || r.profile.is_some() || r.prompt.trim().is_empty() {
        return None;
    }
    Some(Example {
        label: chosen_tier(&r.requested_model)?,
        context_tokens: Some(r.estimated_tokens),
        stats: Some(r.stats.unwrap_or_else(|| Measures::of(&r.prompt))),
        text: r.prompt.clone(),
    })
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LoadStats {
    pub lines: usize,
    pub labelled: usize,
    /// Decision records without a usable label (auto, failed, pipelines).
    pub unlabelled: usize,
    /// Same request seen again; the later line wins.
    pub replaced: usize,
}

/// Reads JSONL files where each line is either a labelled example
/// (`{"text", "label", ...}`) or a decision-log record.
pub fn load(paths: &[impl AsRef<Path>]) -> Result<(Vec<Example>, LoadStats)> {
    let mut stats = LoadStats::default();
    let mut order: Vec<(String, usize)> = Vec::new();
    let mut by_key: HashMap<(String, usize), Example> = HashMap::new();
    for path in paths {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        for (i, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            stats.lines += 1;
            let at = || format!("{}:{}", path.display(), i + 1);
            let v: serde_json::Value = serde_json::from_str(line).with_context(at)?;
            let example = if v.get("label").is_some() {
                Some(serde_json::from_value::<Example>(v).with_context(at)?)
            } else {
                from_record(&serde_json::from_value::<DecisionRecord>(v).with_context(at)?)
            };
            let Some(e) = example else {
                stats.unlabelled += 1;
                continue;
            };
            let key = (e.text.clone(), e.context_tokens());
            if by_key.insert(key.clone(), e).is_some() {
                stats.replaced += 1;
            } else {
                order.push(key);
            }
        }
    }
    let examples: Vec<Example> = order
        .into_iter()
        .filter_map(|k| by_key.remove(&k))
        .collect();
    stats.labelled = examples.len();
    Ok((examples, stats))
}

/// Writes the router's own decisions as editable labelled examples: the
/// `label` is what the scorer chose, and fixing the wrong ones by hand is the
/// cheapest source of good labels.
pub fn review_lines(records: &[DecisionRecord]) -> Vec<Example> {
    records
        .iter()
        .filter(|r| r.ok && r.profile.is_none() && !r.prompt.trim().is_empty())
        .filter_map(|r| {
            Some(Example {
                label: r.min_tier?,
                context_tokens: Some(r.estimated_tokens),
                stats: Some(r.stats.unwrap_or_else(|| Measures::of(&r.prompt))),
                text: r.prompt.clone(),
            })
        })
        .collect()
}

pub fn read_records(path: &Path) -> Result<Vec<DecisionRecord>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            serde_json::from_str(l).with_context(|| format!("{}:{}", path.display(), i + 1))
        })
        .collect()
}

/// FNV-1a, so the split is stable across runs and platforms.
fn fnv1a(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// About one example in five is held out, chosen by a hash of its text.
pub fn is_holdout(e: &Example) -> bool {
    fnv1a(&e.text).is_multiple_of(5)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mix.jsonl");
        let lines = [
            serde_json::to_string(&rec("anthropic/c", true, "why deadlock")).unwrap(),
            serde_json::to_string(&rec("auto", true, "ignored")).unwrap(),
            r#"{"text": "rename x", "label": "local"}"#.to_owned(),
            String::new(),
            r#"{"text": "rename x", "label": "remote"}"#.to_owned(),
        ];
        std::fs::write(&path, lines.join("\n")).unwrap();
        let (ex, stats) = load(&[&path]).unwrap();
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

        std::fs::write(&path, "{\"text\": \"x\", \"label\": \"gemini\"}\n").unwrap();
        let e = format!("{:#}", load(&[&path]).unwrap_err());
        assert!(e.contains("mix.jsonl:1"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("router-model-data-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn malformed_lines_are_reported_with_file_and_line() {
        let dir = scratch("malformed");
        let path = dir.join("bad.jsonl");
        let error = |content: &str| {
            std::fs::write(&path, content).unwrap();
            format!("{:#}", load(&[&path]).unwrap_err())
        };

        let not_json = error("{\"text\": \"ok\", \"label\": \"local\"}\nnot json\n");
        assert!(not_json.contains("bad.jsonl:2"), "{not_json}");

        let neither = error("{\"hello\": 1}\n");
        assert!(neither.contains("bad.jsonl:1"), "{neither}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn read_records_reports_unreadable_files_and_bad_lines() {
        let dir = scratch("records");
        let path = dir.join("log.jsonl");

        let missing = format!("{:#}", read_records(&path).unwrap_err());
        assert!(missing.contains("cannot read"), "{missing}");

        let good = serde_json::to_string(&rec("local/m", true, "hi")).unwrap();
        std::fs::write(&path, format!("{good}\n\n{good}\n")).unwrap();
        assert_eq!(read_records(&path).unwrap().len(), 2);

        std::fs::write(&path, format!("{good}\n{{\"ts\": \"later\"}}\n")).unwrap();
        let bad = format!("{:#}", read_records(&path).unwrap_err());
        assert!(bad.contains("log.jsonl:2"), "{bad}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn loading_a_file_that_is_not_there_names_it() {
        let missing = scratch("missing").join("nope.jsonl");
        let error = format!("{:#}", load(&[&missing]).unwrap_err());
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
        // reference vector from the FNV specification
        assert_eq!(fnv1a("foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn review_lines_use_the_scorer_answer_as_the_label() {
        let mut a = rec("auto", true, "x");
        a.min_tier = Some(Tier::Remote);
        let out = review_lines(&[a, rec("auto", false, "y"), rec("local/m", true, "z")]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].label, Tier::Remote);
    }
}
