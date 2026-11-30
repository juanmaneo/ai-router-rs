#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Labelled examples for the fit: read from the decision log and from
//! hand-labelled JSONL files.

use crate::Error;
use router_shared::scorer::Measures;

type Result<T> = std::result::Result<T, Error>;
use router_shared::{DecisionRecord, Tier};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// One labelled request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Example {
    /// Last user message used as the model input.
    pub text: String,
    /// Expected minimum routing tier.
    pub label: Tier,
    /// Size of the whole conversation; defaults to the text's own size.
    #[serde(default)]
    pub context_tokens: Option<usize>,
    /// Sizes of the full message; defaults to measuring `text`.
    #[serde(default)]
    pub stats: Option<Measures>,
}

impl Example {
    /// Returns provided measurements or measures the example text.
    pub fn stats(&self) -> Measures {
        self.stats.unwrap_or_else(|| Measures::of(&self.text))
    }

    /// Returns the conversation token count, estimating it from text when absent.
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

/// Counts the input lines and examples handled by [`load`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LoadStats {
    /// Non-empty input lines read.
    pub lines: usize,
    /// Usable examples after duplicate replacement.
    pub labelled: usize,
    /// Decision records without a usable label (auto, failed, pipelines).
    pub unlabelled: usize,
    /// Same request seen again; the later line wins.
    pub replaced: usize,
}

/// Reads JSONL files where each line is either a labelled example
/// (`{"text", "label", ...}`) or a decision-log record, retaining the latest duplicate.
///
/// # Errors
///
/// Returns an error when an input file cannot be read or a non-empty line is invalid JSON.
pub fn load(paths: &[impl AsRef<Path>]) -> Result<(Vec<Example>, LoadStats)> {
    let mut stats = LoadStats::default();
    let mut order: Vec<(String, usize)> = Vec::new();
    let mut by_key: HashMap<(String, usize), Example> = HashMap::new();
    for path in paths {
        let input_path = path.as_ref();
        let text = std::fs::read_to_string(input_path).map_err(|source| Error::Io {
            context: "cannot read",
            path: input_path.to_path_buf(),
            source,
        })?;
        for (i, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            stats.lines += 1;
            let location = format!("{}:{}", input_path.display(), i + 1);
            let v: serde_json::Value =
                serde_json::from_str(line).map_err(|source| Error::Json {
                    location: location.clone(),
                    source,
                })?;
            let example = if v.get("label").is_some() {
                Some(
                    serde_json::from_value::<Example>(v)
                        .map_err(|source| Error::Json { location, source })?,
                )
            } else {
                from_record(
                    &serde_json::from_value::<DecisionRecord>(v)
                        .map_err(|source| Error::Json { location, source })?,
                )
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

/// Reads decision records from a JSONL file.
///
/// # Errors
///
/// Returns an error when the file cannot be read or a non-empty line is invalid JSON.
pub fn read_records(path: &Path) -> Result<Vec<DecisionRecord>> {
    let text = std::fs::read_to_string(path).map_err(|source| Error::Io {
        context: "cannot read",
        path: path.to_path_buf(),
        source,
    })?;
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(index, line)| {
            serde_json::from_str(line).map_err(|source| Error::Json {
                location: format!("{}:{}", path.display(), index + 1),
                source,
            })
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
