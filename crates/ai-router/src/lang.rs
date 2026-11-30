#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Language names: canonicalisation (aliases) and a tiny detector used to pick
//! a profile. Detection is deliberately conservative: when it
//! is unsure it returns `None` and no profile fires.

use regex::Regex;
use std::sync::OnceLock;

/// Canonical language names a profile may list in `languages`.
pub const KNOWN: &[&str] = &[
    "rust",
    "javascript",
    "typescript",
    "python",
    "go",
    "java",
    "kotlin",
    "c",
    "cpp",
    "csharp",
    "ruby",
    "php",
    "swift",
    "shell",
    "sql",
    "html",
    "css",
    "lua",
    "zig",
];

/// Maps a user-supplied name, alias or file extension to its canonical name.
#[must_use]
pub fn canonical(name: &str) -> Option<&'static str> {
    let n = name.trim().trim_start_matches('.').to_ascii_lowercase();
    let c = match n.as_str() {
        "rust" | "rs" => "rust",
        "javascript" | "js" | "jsx" | "mjs" | "cjs" | "node" | "nodejs" => "javascript",
        "typescript" | "ts" | "tsx" | "mts" | "cts" => "typescript",
        "python" | "py" | "python3" => "python",
        "go" | "golang" => "go",
        "java" => "java",
        "kotlin" | "kt" | "kts" => "kotlin",
        "c" | "h" => "c",
        "cpp" | "c++" | "cc" | "cxx" | "hpp" | "hh" => "cpp",
        "csharp" | "c#" | "cs" => "csharp",
        "ruby" | "rb" => "ruby",
        "php" => "php",
        "swift" => "swift",
        "shell" | "sh" | "bash" | "zsh" => "shell",
        "sql" => "sql",
        "html" | "htm" => "html",
        "css" | "scss" => "css",
        "lua" => "lua",
        "zig" => "zig",
        _ => return None,
    };
    Some(c)
}

fn fence_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^\s*```([A-Za-z0-9_+#.-]+)\s*$").ok())
        .as_ref()
}

fn path_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[\w./-]+\.(rs|jsx?|mjs|cjs|tsx?|mts|cts|py|go|java|kts?|cpp|cc|cxx|hpp|cs|rb|php|swift|sh|sql|html?|scss|css|lua|zig|c|h)\b").ok()
    })
    .as_ref()
}

fn word_re() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(rust|cargo|rustc|javascript|typescript|node\.?js|python|golang|kotlin|swift)\b").ok()
    })
    .as_ref()
}

/// Detects the language a request is about, from (in order of strength) code
/// fences, file paths, then plain keywords. Returns `None` when there is no
/// signal or when strong signals disagree.
#[must_use]
pub fn detect(text: &str) -> Option<&'static str> {
    detect_with_regexes(text, fence_re(), path_re(), word_re())
}

fn detect_with_regexes(
    text: &str,
    fences: Option<&Regex>,
    paths: Option<&Regex>,
    words: Option<&Regex>,
) -> Option<&'static str> {
    let mut counts: Vec<(&'static str, usize)> = Vec::new();
    let mut bump = |lang: &'static str, by: usize| {
        if let Some(e) = counts.iter_mut().find(|(l, _)| *l == lang) {
            e.1 += by;
        } else {
            counts.push((lang, by));
        }
    };
    if let Some(re) = fences {
        for l in re.captures_iter(text).filter_map(|c| canonical(&c[1])) {
            bump(l, 3);
        }
    }
    if let Some(re) = paths {
        for l in re.captures_iter(text).filter_map(|c| canonical(&c[1])) {
            bump(l, 2);
        }
    }
    if let Some(re) = words {
        let found = re
            .captures_iter(text)
            .map(|c| c[1].to_ascii_lowercase())
            .map(|w| match w.as_str() {
                "cargo" | "rustc" => "rust".to_owned(),
                _ => w,
            });
        for l in found.filter_map(|w| canonical(&w)) {
            bump(l, 1);
        }
    }
    counts.sort_by_key(|c| std::cmp::Reverse(c.1));
    match counts.as_slice() {
        [] => None,
        [(l, _)] => Some(l),
        [(l, a), (_, b), ..] if a >= &(b * 2) => Some(l),
        _ => None,
    }
}

#[cfg(test)]
#[path = "../tests/unit_lang.rs"]
mod tests;
