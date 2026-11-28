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
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::OnceLock;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ScorerError {
    #[error("invalid weights TOML: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("cannot serialize weights: {0}")]
    Serialize(#[from] toml::ser::Error),
    #[error("[{0}] has a weight that is not a finite number")]
    NonFiniteWeight(Tier),
    #[error("keywords.{0} has an empty entry")]
    EmptyKeyword(&'static str),
    #[error("keywords.{what}: {source}")]
    InvalidKeyword {
        what: &'static str,
        source: regex::Error,
    },
}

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

// ------------------------------------------------------------- measurements

/// Size measurements of the last user message. They are logged next to each
/// decision, because the log keeps only the first 4000 characters of the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Measures {
    pub chars: usize,
    pub files: usize,
    pub code_lines: usize,
}

impl Measures {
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
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    let Some(re) = RE
        .get_or_init(|| {
            Regex::new(
                r"[\w.\-/]+\.(rs|py|js|jsx|ts|tsx|go|java|kt|c|h|cc|cpp|hpp|cs|rb|php|swift|sh|sql|md|toml|yaml|yml|json|html|css)\b",
            )
            .ok()
        })
        .as_ref()
    else {
        return 0;
    };
    re.find_iter(text)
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

// ------------------------------------------------------------------ weights

/// Where the 0/1 features switch on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Keywords {
    pub cloud: Vec<String>,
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierWeights {
    pub bias: f64,
    pub cloud_keyword: f64,
    pub remote_keyword: f64,
    pub big_context: f64,
    pub long_request: f64,
    pub substantial_request: f64,
    pub many_files: f64,
    pub big_code: f64,
}

impl TierWeights {
    /// The feature weights in `FEATURES` order (without the bias).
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Weights {
    pub thresholds: Thresholds,
    pub keywords: Keywords,
    pub local: TierWeights,
    pub remote: TierWeights,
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
    pub fn tier(&self, t: Tier) -> &TierWeights {
        match t {
            Tier::Local => &self.local,
            Tier::Remote => &self.remote,
            Tier::Cloud => &self.cloud,
        }
    }

    pub fn tier_mut(&mut self, t: Tier) -> &mut TierWeights {
        match t {
            Tier::Local => &mut self.local,
            Tier::Remote => &mut self.remote,
            Tier::Cloud => &mut self.cloud,
        }
    }

    pub fn from_toml_str(text: &str) -> Result<Weights, ScorerError> {
        let w: Weights = toml::from_str(text)?;
        w.validate()?;
        Ok(w)
    }

    pub fn to_toml_string(&self) -> Result<String, ScorerError> {
        Self::to_toml_with(self, &|w| toml::to_string_pretty(w))
    }

    /// `to_toml_string` with the TOML serializer injectable, so a failing one is
    /// testable: `serialize` produces the document body.
    fn to_toml_with(
        weights: &Weights,
        serialize: &dyn Fn(&Weights) -> Result<String, toml::ser::Error>,
    ) -> Result<String, ScorerError> {
        let body = serialize(weights)?;
        Ok(format!(
            "# ai-router scoring weights (see the README, \"How `auto` picks a tier\").\n\
             # score(tier) = bias + sum(weight * feature); the highest score is the minimum\n\
             # tier, and a tie goes to the cheaper tier. Keywords are case-insensitive,\n\
             # word-bounded regex fragments.\n\n{body}"
        ))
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

// ------------------------------------------------------------------- scorer

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub tier: Tier,
    pub reason: String,
}

/// The features of one request, and the keywords that switched on the two
/// keyword features (for the reason text).
#[derive(Debug, Clone, PartialEq)]
pub struct Features {
    pub values: [f64; N_FEATURES],
    pub cloud_match: Option<String>,
    pub remote_match: Option<String>,
}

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
    pub fn new(weights: Weights) -> Result<Scorer, ScorerError> {
        weights.validate()?;
        Ok(Scorer {
            cloud_re: compile(&weights.keywords.cloud, "cloud")?,
            remote_re: compile(&weights.keywords.remote, "remote")?,
            weights,
        })
    }

    pub fn from_toml_str(text: &str) -> Result<Scorer, ScorerError> {
        Scorer::new(Weights::from_toml_str(text)?)
    }

    pub fn weights(&self) -> &Weights {
        &self.weights
    }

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
    pub fn scores(&self, f: &Features) -> [f64; 3] {
        Tier::ALL.map(|t| {
            let w = self.weights.tier(t);
            w.bias
                + w.values()
                    .iter()
                    .zip(&f.values)
                    .map(|(w, x)| w * x)
                    .sum::<f64>()
        })
    }

    /// Minimum tier for a request. `text` is the last user message and
    /// `context_tokens` the size of the whole conversation.
    pub fn decide(&self, text: &str, context_tokens: usize) -> Decision {
        self.decide_with(text, &Measures::of(text), context_tokens)
    }

    /// Like `decide` with the measurements already known (decision-log replay).
    pub fn decide_with(&self, text: &str, stats: &Measures, context_tokens: usize) -> Decision {
        let f = self.features(text, stats, context_tokens);
        let tier = self.pick(&f);
        Decision {
            tier,
            reason: self.reason(tier, &f),
        }
    }

    /// Highest score wins; a tie goes to the cheaper tier.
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

impl Default for Scorer {
    fn default() -> Self {
        let weights = Weights::default();
        let regexes = (
            compile(&weights.keywords.cloud, "cloud"),
            compile(&weights.keywords.remote, "remote"),
        );
        let (cloud_re, remote_re) = match regexes {
            (Ok(cloud), Ok(remote)) => (cloud, remote),
            _ => (None, None),
        };
        Scorer {
            weights,
            cloud_re,
            remote_re,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The original first-match rules, kept here as the specification the
    /// built-in weights must reproduce.
    fn legacy(text: &str, context_tokens: usize) -> Tier {
        let cloud = Regex::new(
            r"(?i)\b(architect(ure)?|system design|threat model|security (audit|review)|formal(ly)? (proof|verif)|prove that|race condition|deadlock|undefined behaviou?r|unsound|lifetime error|borrow checker|migrate (the )?(whole|entire)|across the (whole |entire )?(code ?base|project|repo)|deep(ly)? (analy[sz]e|review)|root cause)\b",
        )
        .unwrap();
        let remote = Regex::new(
            r"(?i)\b(refactor|optimi[sz]e|performance|benchmark|concurren(t|cy)|async|generic(s)?|trait bounds?|macro|implement|design)\b",
        )
        .unwrap();
        let chars = text.chars().count();
        if cloud.is_match(text) {
            Tier::Cloud
        } else if context_tokens > 24_000
            || chars > 6_000
            || (remote.is_match(text) && chars > 1_500)
        {
            Tier::Remote
        } else {
            Tier::Local
        }
    }

    #[test]
    fn built_in_weights_reproduce_the_original_rules() {
        let scorer = Scorer::default();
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
        let s = Scorer::default();
        let d = s.decide("why does this deadlock under load?", 100);
        assert_eq!(d.tier, Tier::Cloud);
        assert_eq!(d.reason, "scorer: cloud (cloud_keyword `deadlock` +10.0)");
        let d = s.decide("rename this variable", 100);
        assert_eq!(d.reason, "scorer: local (bias +1.5)");
        let long = format!("refactor this module\n{}", "fn a() {}\n".repeat(200));
        let d = s.decide(&long, 100);
        assert_eq!(d.tier, Tier::Remote);
        assert_eq!(
            d.reason,
            "scorer: remote (remote_keyword `refactor` +1.0, substantial_request +1.0)"
        );
    }

    #[test]
    fn files_and_code_size_are_inert_until_weighted() {
        let s = Scorer::default();
        let big = Measures {
            chars: 100,
            files: 9,
            code_lines: 900,
        };
        assert_eq!(s.decide_with("hi", &big, 0).tier, Tier::Local);

        let mut w = Weights::default();
        w.remote.big_code = 2.0;
        let s = Scorer::new(w).unwrap();
        assert_eq!(s.decide_with("hi", &big, 0).tier, Tier::Remote);
        assert_eq!(s.decide("hi", 0).tier, Tier::Local);
    }

    #[test]
    fn measures_count_files_and_fenced_lines() {
        let m =
            Measures::of("fix src/a.rs and src/a.rs and b.py\n```rust\nfn a() {}\nfn b() {}\n```");
        assert_eq!((m.files, m.code_lines), (2, 2));
        assert_eq!(Measures::of("héllo").chars, 5);
    }

    #[test]
    fn a_tie_goes_to_the_cheaper_tier() {
        let mut w = Weights::default();
        w.remote.bias = 1.5;
        let s = Scorer::new(w).unwrap();
        assert_eq!(s.decide("hi", 0).tier, Tier::Local);
    }

    #[test]
    fn weights_roundtrip_through_toml() {
        let w = Weights::default();
        let text = w.to_toml_string().unwrap();
        assert!(text.starts_with("# ai-router scoring weights"));
        assert_eq!(Weights::from_toml_str(&text).unwrap(), w);
        assert_eq!(Weights::from_toml_str("").unwrap(), w);
    }

    #[test]
    fn a_partial_override_keeps_the_other_defaults() {
        let w = Weights::from_toml_str("[thresholds]\nbig_code_lines = 50\n").unwrap();
        assert_eq!(w.thresholds.big_code_lines, 50);
        assert_eq!(w.thresholds.context_tokens, 24_000);
        assert_eq!(w.keywords, Keywords::default());
    }

    #[test]
    fn bad_weight_files_are_rejected() {
        let err = |t: &str| Scorer::from_toml_str(t).unwrap_err().to_string();
        assert!(err("[local]\nbias = 3.0\n").contains("missing field"));
        assert!(err("typo = 1\n").contains("unknown field"));
        let mut w = Weights::default();
        w.cloud.bias = f64::NAN;
        assert!(err(&w.to_toml_string().unwrap()).contains("finite"));
        assert!(err("[keywords]\ncloud = [\"(\"]\n").contains("keywords.cloud"));
        assert!(err("[keywords]\nremote = [\"(\"]\n").contains("keywords.remote"));
        assert!(err("[keywords]\nremote = [\" \"]\n").contains("empty entry"));
    }

    #[test]
    fn building_a_scorer_validates_weights_that_did_not_come_from_toml() {
        let mut w = Weights::default();
        w.local.bias = f64::INFINITY;
        assert!(Scorer::new(w).unwrap_err().to_string().contains("finite"));
    }

    #[test]
    fn empty_keyword_lists_switch_the_keyword_features_off() {
        let mut w = Weights::default();
        w.keywords.cloud = Vec::new();
        w.keywords.remote = Vec::new();
        let s = Scorer::new(w).unwrap();
        assert_eq!(s.decide("why is there a deadlock", 0).tier, Tier::Local);
    }

    #[test]
    fn custom_keywords_and_weights_change_the_decision() {
        let mut w = Weights::default();
        w.keywords.cloud = vec!["kubernetes".into()];
        let s = Scorer::new(w).unwrap();
        assert_eq!(s.decide("fix my Kubernetes setup", 0).tier, Tier::Cloud);
        assert_eq!(s.decide("why does this deadlock", 0).tier, Tier::Local);
    }

    #[test]
    fn a_failing_toml_serializer_is_reported() {
        use serde::ser::Error as _;
        let failing = |_: &Weights| Err(toml::ser::Error::custom("serializer on fire"));
        let e = Weights::to_toml_with(&Weights::default(), &failing).unwrap_err();
        assert!(matches!(e, ScorerError::Serialize(_)), "{e:?}");
        assert!(e.to_string().contains("serializer on fire"), "{e}");

        // the real serializer still works through the same helper
        let text =
            Weights::to_toml_with(&Weights::default(), &|w| toml::to_string_pretty(w)).unwrap();
        assert!(text.starts_with("# ai-router scoring weights"));
        assert_eq!(Weights::from_toml_str(&text).unwrap(), Weights::default());
    }
}
