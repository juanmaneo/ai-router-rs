#![deny(clippy::unwrap_used, clippy::expect_used)]
//! The routing classifier: a transparent linear scorer.
//!
//! A request is turned into a handful of 0/1 features. Each tier has one weight
//! per feature plus a bias, the tier with the highest score is the minimum tier
//! for the request, and a tie goes to the cheaper tier. There is no model call
//! and no I/O, so deciding costs microseconds and can sit in front of every
//! request. The built-in weights reproduce the original first-match rules; a
//! `weights.toml` can override them, and `router-model fit` can learn them from
//! the decision log.

use crate::Tier;
use lazy_regex::regex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use thiserror::Error;

/// Errors raised while parsing or validating scorer weights.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ScorerError {
    /// The weights document is invalid TOML.
    #[error("invalid weights TOML: {0}")]
    Parse(#[from] toml::de::Error),
    /// A tier contains a non-finite weight.
    #[error("[{0}] has a weight that is not a finite number")]
    NonFiniteWeight(Tier),
    /// A keyword pattern list contains an empty entry.
    #[error("keywords.{0} has an empty entry")]
    EmptyKeyword(&'static str),
    /// A keyword pattern is not a valid regular expression.
    #[error("keywords.{what}: {source}")]
    InvalidKeyword {
        /// Keyword feature whose pattern failed.
        what: &'static str,
        /// Regex parser failure.
        source: regex::Error,
    },
}

/// Number of binary request features scored by the model.
pub const N_FEATURES: usize = 7;

/// Feature names, in vector order. The same order is used by `TierWeights`,
/// by `router-model` and by the exported safetensors file.
pub const FEATURES: [&str; N_FEATURES] = [
    "cloud_keyword",
    "remote_keyword",
    "big_context",
    "long_request",
    "substantial_request",
    "many_files",
    "big_code",
];

/// Size measurements of the last user message. They are logged next to each
/// decision, because the log keeps only the first 4000 characters of the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Measures {
    /// Unicode scalar values in the last user message.
    pub chars: usize,
    /// Distinct source or configuration paths in the message.
    pub files: usize,
    /// Lines inside fenced code blocks.
    pub code_lines: usize,
}

impl Measures {
    /// Measures the request text using the scorer's feature definitions.
    #[must_use]
    pub fn of(text: &str) -> Measures {
        Measures {
            chars: text.chars().count(),
            files: count_files(text),
            code_lines: count_code_lines(text),
        }
    }
}

/// Distinct file paths or `@`-mentions with a source or config extension.
fn count_files(text: &str) -> usize {
    regex!(r"[\w.\-/]+\.(rs|py|js|jsx|ts|tsx|go|java|kt|c|h|cc|cpp|hpp|cs|rb|php|swift|sh|sql|md|toml|yaml|yml|json|html|css)\b")
        .find_iter(text)
        .map(|m| m.as_str())
        .collect::<HashSet<_>>()
        .len()
}

/// Lines inside fenced code blocks.
fn count_code_lines(text: &str) -> usize {
    let mut inside = false;
    let mut n = 0;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            inside = !inside;
        } else if inside {
            n += 1;
        }
    }
    n
}

/// Where the 0/1 features switch on.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Thresholds {
    /// `big_context`: the whole conversation is longer than this (tokens).
    pub context_tokens: usize,
    /// `long_request`: the last user message is longer than this (characters).
    pub long_request_chars: usize,
    /// `substantial_request`: longer than this (characters).
    pub substantial_request_chars: usize,
    /// `big_code`: more lines than this inside code fences.
    pub big_code_lines: usize,
    /// `many_files`: at least this many distinct file paths.
    pub many_files: usize,
}

impl Default for Thresholds {
    fn default() -> Self {
        Thresholds {
            context_tokens: 24_000,
            long_request_chars: 6_000,
            substantial_request_chars: 1_500,
            big_code_lines: 200,
            many_files: 3,
        }
    }
}

/// Regex fragments, case-insensitive and word-bounded, one list per keyword
/// feature. Any of them matching switches the feature on.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Keywords {
    /// Regex fragments that activate the cloud feature.
    pub cloud: Vec<String>,
    /// Regex fragments that activate the remote feature.
    pub remote: Vec<String>,
}

impl Default for Keywords {
    fn default() -> Self {
        let own = |l: &[&str]| l.iter().map(|s| (*s).to_owned()).collect();
        Keywords {
            cloud: own(&[
                "architect(ure)?",
                "system design",
                "threat model",
                "security (audit|review)",
                "formal(ly)? (proof|verif)",
                "prove that",
                "race condition",
                "deadlock",
                "undefined behaviou?r",
                "unsound",
                "lifetime error",
                "borrow checker",
                "migrate (the )?(whole|entire)",
                "across the (whole |entire )?(code ?base|project|repo)",
                "deep(ly)? (analy[sz]e|review)",
                "root cause",
            ]),
            remote: own(&[
                "refactor",
                "optimi[sz]e",
                "performance",
                "benchmark",
                "concurren(t|cy)",
                "async",
                "generic(s)?",
                "trait bounds?",
                "macro",
                "implement",
                "design",
            ]),
        }
    }
}

/// One tier's weights. Every field is required when the table is present, so
/// a partial table cannot silently zero the others.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierWeights {
    /// Constant score added regardless of request features.
    pub bias: f64,
    /// Weight for the cloud keyword feature.
    pub cloud_keyword: f64,
    /// Weight for the remote keyword feature.
    pub remote_keyword: f64,
    /// Weight for a conversation above the context threshold.
    pub big_context: f64,
    /// Weight for a message above the long-request threshold.
    pub long_request: f64,
    /// Weight for a message above the substantial-request threshold.
    pub substantial_request: f64,
    /// Weight for a message with enough distinct files.
    pub many_files: f64,
    /// Weight for a message with enough fenced code lines.
    pub big_code: f64,
}

impl TierWeights {
    /// The feature weights in `FEATURES` order (without the bias).
    #[must_use]
    pub fn values(&self) -> [f64; N_FEATURES] {
        [
            self.cloud_keyword,
            self.remote_keyword,
            self.big_context,
            self.long_request,
            self.substantial_request,
            self.many_files,
            self.big_code,
        ]
    }

    /// Builds tier weights from the bias and feature-order values.
    #[must_use]
    pub fn from_values(bias: f64, v: [f64; N_FEATURES]) -> Self {
        TierWeights {
            bias,
            cloud_keyword: v[0],
            remote_keyword: v[1],
            big_context: v[2],
            long_request: v[3],
            substantial_request: v[4],
            many_files: v[5],
            big_code: v[6],
        }
    }
}

/// The whole scorer as data: this is what `weights.toml` holds.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Weights {
    /// Thresholds that activate numeric features.
    pub thresholds: Thresholds,
    /// Regex patterns that activate keyword features.
    pub keywords: Keywords,
    /// Weights for local decisions.
    pub local: TierWeights,
    /// Weights for remote decisions.
    pub remote: TierWeights,
    /// Weights for cloud decisions.
    pub cloud: TierWeights,
}

impl Default for Weights {
    /// Reproduces the original rules: cloud on a hard-problem keyword; remote on
    /// a big context, a long request, or a remote keyword on a substantial
    /// request (two weights of 1.0 against the local bias of 1.5); else local.
    /// `many_files` and `big_code` start at zero: they are there to be learned.
    fn default() -> Self {
        Weights {
            thresholds: Thresholds::default(),
            keywords: Keywords::default(),
            local: TierWeights::from_values(1.5, [0.0; N_FEATURES]),
            remote: TierWeights::from_values(0.0, [0.0, 1.0, 2.0, 2.0, 1.0, 0.0, 0.0]),
            cloud: TierWeights::from_values(0.0, [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        }
    }
}

impl Weights {
    /// Returns the weights for a tier.
    #[must_use]
    pub fn tier(&self, t: Tier) -> &TierWeights {
        match t {
            Tier::Local => &self.local,
            Tier::Remote => &self.remote,
            Tier::Cloud => &self.cloud,
        }
    }

    /// Returns mutable weights for a tier.
    pub fn tier_mut(&mut self, t: Tier) -> &mut TierWeights {
        match t {
            Tier::Local => &mut self.local,
            Tier::Remote => &mut self.remote,
            Tier::Cloud => &mut self.cloud,
        }
    }

    /// Parses and validates a TOML weights document.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid TOML, non-finite weights, or empty keyword entries.
    pub fn from_toml_str(text: &str) -> Result<Weights, ScorerError> {
        let w: Weights = toml::from_str(text)?;
        w.validate()?;
        Ok(w)
    }

    /// Serializes weights as a readable TOML document that `from_toml_str` reads back.
    /// A non-finite weight is written as `nan` or `inf`, which parse and are then rejected.
    #[must_use]
    pub fn to_toml_string(&self) -> String {
        let t = &self.thresholds;
        let mut out = format!(
            "# ai-router scoring weights (see the README, \"How `auto` picks a tier\").\n\
             # score(tier) = bias + sum(weight * feature); the highest score is the minimum\n\
             # tier, and a tie goes to the cheaper tier. Keywords are case-insensitive,\n\
             # word-bounded regex fragments.\n\n\
             [thresholds]\n\
             context_tokens = {}\n\
             long_request_chars = {}\n\
             substantial_request_chars = {}\n\
             big_code_lines = {}\n\
             many_files = {}\n\n\
             [keywords]\n",
            t.context_tokens,
            t.long_request_chars,
            t.substantial_request_chars,
            t.big_code_lines,
            t.many_files,
        );
        push_toml_list(&mut out, "cloud", &self.keywords.cloud);
        push_toml_list(&mut out, "remote", &self.keywords.remote);
        for (name, w) in [
            ("local", &self.local),
            ("remote", &self.remote),
            ("cloud", &self.cloud),
        ] {
            out.push_str(&format!("\n[{name}]\nbias = {}\n", toml_float(w.bias)));
            for (feature, value) in FEATURES.iter().zip(w.values()) {
                out.push_str(&format!("{feature} = {}\n", toml_float(value)));
            }
        }
        out
    }

    fn validate(&self) -> Result<(), ScorerError> {
        for t in Tier::ALL {
            let w = self.tier(t);
            if !w.bias.is_finite() || w.values().iter().any(|v| !v.is_finite()) {
                return Err(ScorerError::NonFiniteWeight(t));
            }
        }
        for (what, list) in [
            ("cloud", &self.keywords.cloud),
            ("remote", &self.keywords.remote),
        ] {
            if list.iter().any(|p| p.trim().is_empty()) {
                return Err(ScorerError::EmptyKeyword(what));
            }
        }
        Ok(())
    }
}

fn push_toml_list(out: &mut String, name: &str, patterns: &[String]) {
    out.push_str(&format!("{name} = [\n"));
    for pattern in patterns {
        out.push_str(&format!("  {},\n", toml_string(pattern)));
    }
    out.push_str("]\n");
}

/// Writes a TOML float. TOML spells the non-finite values lowercase (`nan`, `inf`), so `NaN` would not parse.
fn toml_float(value: f64) -> String {
    if value.is_finite() {
        format!("{value:?}")
    } else if value.is_nan() {
        "nan".to_owned()
    } else {
        value.to_string()
    }
}

/// Writes a TOML basic string. Only quotes, backslashes and control characters need escaping.
fn toml_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            _ if c.is_control() => out.push_str(&format!("\\u{:04X}", u32::from(c))),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A selected tier and the explanation for that decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    /// Minimum tier selected by the scorer.
    pub tier: Tier,
    /// Human-readable score explanation.
    pub reason: String,
}

/// The features of one request, and the keywords that switched on the two
/// keyword features (for the reason text).
#[derive(Debug, Clone, PartialEq)]
pub struct Features {
    /// Binary feature values in [`FEATURES`] order.
    pub values: [f64; N_FEATURES],
    /// Matched cloud keyword, if the feature is active.
    pub cloud_match: Option<String>,
    /// Matched remote keyword, if the feature is active.
    pub remote_match: Option<String>,
}

/// Validated weights and compiled keyword patterns for request scoring.
#[derive(Debug, Clone)]
pub struct Scorer {
    weights: Weights,
    cloud_re: Option<Regex>,
    remote_re: Option<Regex>,
}

fn compile(patterns: &[String], what: &'static str) -> Result<Option<Regex>, ScorerError> {
    if patterns.is_empty() {
        return Ok(None);
    }
    let alt = patterns
        .iter()
        .map(|p| format!("(?:{p})"))
        .collect::<Vec<_>>()
        .join("|");
    Regex::new(&format!(r"(?i)\b(?:{alt})\b"))
        .map(Some)
        .map_err(|source| ScorerError::InvalidKeyword { what, source })
}

impl Scorer {
    /// Validates weights and compiles their keyword patterns.
    ///
    /// # Errors
    ///
    /// Returns an error for non-finite weights, empty keyword entries, or invalid patterns.
    pub fn new(weights: Weights) -> Result<Scorer, ScorerError> {
        weights.validate()?;
        Ok(Scorer {
            cloud_re: compile(&weights.keywords.cloud, "cloud")?,
            remote_re: compile(&weights.keywords.remote, "remote")?,
            weights,
        })
    }

    /// Parses TOML and constructs a scorer from the validated weights.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid TOML, weights, or keyword patterns.
    pub fn from_toml_str(text: &str) -> Result<Scorer, ScorerError> {
        Scorer::new(Weights::from_toml_str(text)?)
    }

    /// Returns the weights used by this scorer.
    #[must_use]
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Extracts binary features from the last message and conversation size.
    #[must_use]
    pub fn features(&self, text: &str, stats: &Measures, context_tokens: usize) -> Features {
        let t = &self.weights.thresholds;
        let find = |re: &Option<Regex>| {
            re.as_ref()
                .and_then(|r| r.find(text))
                .map(|m| m.as_str().to_owned())
        };
        let cloud_match = find(&self.cloud_re);
        let remote_match = find(&self.remote_re);
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        Features {
            values: [
                flag(cloud_match.is_some()),
                flag(remote_match.is_some()),
                flag(context_tokens > t.context_tokens),
                flag(stats.chars > t.long_request_chars),
                flag(stats.chars > t.substantial_request_chars),
                flag(stats.files >= t.many_files),
                flag(stats.code_lines > t.big_code_lines),
            ],
            cloud_match,
            remote_match,
        }
    }

    /// Scores in `Tier::ALL` order.
    #[must_use]
    pub fn scores(&self, f: &Features) -> [f64; 3] {
        Tier::ALL.map(|t| {
            let w = self.weights.tier(t);
            w.bias
                + w.values()
                    .iter()
                    .zip(&f.values)
                    .map(|(weight, x)| weight * x)
                    .sum::<f64>()
        })
    }

    /// Returns the minimum tier for a request using measured message text.
    ///
    /// `context_tokens` is the size of the whole conversation.
    #[must_use]
    pub fn decide(&self, text: &str, context_tokens: usize) -> Decision {
        self.decide_with(text, &Measures::of(text), context_tokens)
    }

    /// Returns a decision using previously measured request statistics.
    #[must_use]
    pub fn decide_with(&self, text: &str, stats: &Measures, context_tokens: usize) -> Decision {
        let f = self.features(text, stats, context_tokens);
        let tier = self.pick(&f);
        Decision {
            tier,
            reason: self.reason(tier, &f),
        }
    }

    /// Returns the highest-scoring tier, breaking ties toward the cheaper tier.
    #[must_use]
    pub fn pick(&self, f: &Features) -> Tier {
        let s = self.scores(f);
        let mut best = 0;
        for i in 1..s.len() {
            if s[i] > s[best] {
                best = i;
            }
        }
        Tier::ALL[best]
    }

    fn reason(&self, tier: Tier, f: &Features) -> String {
        let w = self.weights.tier(tier);
        let mut parts: Vec<(f64, String)> = Vec::new();
        for (i, (wi, xi)) in w.values().iter().zip(&f.values).enumerate() {
            let contribution = wi * xi;
            if contribution == 0.0 {
                continue;
            }
            let matched = match i {
                0 => f.cloud_match.as_deref(),
                1 => f.remote_match.as_deref(),
                _ => None,
            };
            let label = match matched {
                Some(m) => format!("{} `{m}`", FEATURES[i]),
                None => FEATURES[i].to_owned(),
            };
            parts.push((contribution, label));
        }
        if w.bias != 0.0 {
            parts.push((w.bias, "bias".into()));
        }
        parts.sort_by(|a, b| b.0.total_cmp(&a.0));
        let list: Vec<String> = parts
            .iter()
            .map(|(c, label)| format!("{label} {c:+.1}"))
            .collect();
        format!("scorer: {tier} ({})", list.join(", "))
    }
}
