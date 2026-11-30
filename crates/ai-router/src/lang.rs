#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Language names: canonicalisation (aliases) and a tiny detector used to pick
//! a profile. Detection is deliberately conservative: when it
//! is unsure it returns `None` and no profile fires.

use regex::Regex;
use std::sync::LazyLock;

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

// The patterns are literals, so compiling them cannot fail; every test run compiles them.
#[allow(clippy::expect_used)]
static FENCE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^\s*```([A-Za-z0-9_+#.-]+)\s*$").expect("the fence pattern is a valid regex")
});

#[allow(clippy::expect_used)]
static PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[\w./-]+\.(rs|jsx?|mjs|cjs|tsx?|mts|cts|py|go|java|kts?|cpp|cc|cxx|hpp|cs|rb|php|swift|sh|sql|html?|scss|css|lua|zig|c|h)\b")
        .expect("the path pattern is a valid regex")
});

#[allow(clippy::expect_used)]
static WORD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(rust|cargo|rustc|javascript|typescript|node\.?js|python|golang|kotlin|swift)\b",
    )
    .expect("the word pattern is a valid regex")
});

/// Detects the language a request is about, from (in order of strength) code
/// fences, file paths, then plain keywords. Returns `None` when there is no
/// signal or when strong signals disagree.
#[must_use]
pub fn detect(text: &str) -> Option<&'static str> {
    let mut counts: Vec<(&'static str, usize)> = Vec::new();
    let mut bump = |lang: &'static str, by: usize| {
        if let Some(e) = counts.iter_mut().find(|(l, _)| *l == lang) {
            e.1 += by;
        } else {
            counts.push((lang, by));
        }
    };
    for l in FENCE_RE
        .captures_iter(text)
        .filter_map(|c| canonical(&c[1]))
    {
        bump(l, 3);
    }
    for l in PATH_RE.captures_iter(text).filter_map(|c| canonical(&c[1])) {
        bump(l, 2);
    }
    let words = WORD_RE
        .captures_iter(text)
        .map(|c| c[1].to_ascii_lowercase())
        .map(|w| match w.as_str() {
            "cargo" | "rustc" => "rust".to_owned(),
            _ => w,
        });
    for l in words.filter_map(|w| canonical(&w)) {
        bump(l, 1);
    }
    counts.sort_by_key(|c| std::cmp::Reverse(c.1));
    match counts.as_slice() {
        [] => None,
        [(l, _)] => Some(l),
        [(l, a), (_, b), ..] if a >= &(b * 2) => Some(l),
        _ => None,
    }
}
