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
pub fn detect(text: &str) -> Option<&'static str> {
    let mut counts: Vec<(&'static str, usize)> = Vec::new();
    let mut bump = |lang: &'static str, by: usize| {
        if let Some(e) = counts.iter_mut().find(|(l, _)| *l == lang) {
            e.1 += by;
        } else {
            counts.push((lang, by));
        }
    };
    if let Some(re) = fence_re() {
        for l in re.captures_iter(text).filter_map(|c| canonical(&c[1])) {
            bump(l, 3);
        }
    }
    if let Some(re) = path_re() {
        for l in re.captures_iter(text).filter_map(|c| canonical(&c[1])) {
            bump(l, 2);
        }
    }
    if let Some(re) = word_re() {
        let words = re
            .captures_iter(text)
            .map(|c| c[1].to_ascii_lowercase())
            .map(|w| match w.as_str() {
                "cargo" | "rustc" => "rust".to_owned(),
                _ => w,
            });
        for l in words.filter_map(|w| canonical(&w)) {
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
mod tests {
    use super::*;

    #[test]
    fn aliases() {
        assert_eq!(canonical("RS"), Some("rust"));
        assert_eq!(canonical(".tsx"), Some("typescript"));
        assert_eq!(canonical("c++"), Some("cpp"));
        assert_eq!(canonical("klingon"), None);
        assert!(KNOWN.iter().all(|k| canonical(k) == Some(*k)));
    }

    #[test]
    fn detects_from_fence() {
        assert_eq!(
            detect("fix this:\n```rust\nfn main() {}\n```\n"),
            Some("rust")
        );
        assert_eq!(detect("```ts\nconst a = 1\n```"), Some("typescript"));
    }

    #[test]
    fn detects_from_path_and_keyword() {
        assert_eq!(detect("look at src/server.rs please"), Some("rust"));
        assert_eq!(detect("how do I use cargo features"), Some("rust"));
    }

    #[test]
    fn unsure_means_none() {
        assert_eq!(detect("what is the capital of France"), None);
        // two languages with similar weight: no profile should fire
        assert_eq!(detect("compare main.py and main.go"), None);
    }

    #[test]
    fn dominant_signal_wins() {
        let t = "```rust\nfn a() {}\n```\nand a mention of python once";
        assert_eq!(detect(t), Some("rust"));
    }

    #[test]
    fn unknown_fences_paths_and_words_name_no_language() {
        assert_eq!(detect("```brainfuck\n+++\n```"), None);
        assert_eq!(detect("look at docs/guide.zzz and frobnicate"), None);
        assert_eq!(detect("```rust\nfn main() {}\n```"), Some("rust"));
    }

    #[test]
    fn a_keyword_names_its_language_and_a_tie_names_none() {
        assert_eq!(detect("cargo build"), Some("rust"));
        assert_eq!(detect("rust and python"), None);
    }
}
