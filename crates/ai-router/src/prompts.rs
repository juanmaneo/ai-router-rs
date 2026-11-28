//! Default stage prompt templates (overridable through `[prompts]` in the
//! config). Placeholders: `{request}`, `{previous}`, `{language}`.
//!
//! The wording is adapted for a draft -> refine -> cleanup -> optimize chain.

/// Reserved key: no template, the conversation is forwarded as it is.
pub const PASSTHROUGH: &str = "passthrough";

/// Reserved key: the conversation is forwarded as it is, plus a citation of
/// the day as a system message. This is the default stage prompt.
pub const CITATION: &str = "citation";

const CITATIONS_TOML: &str = include_str!("../data/citations.toml");
const HAIKU_TOML: &str = include_str!("../data/haiku.toml");

#[derive(serde::Deserialize)]
struct CitationFile {
    quote: Vec<Citation>,
}

#[derive(serde::Deserialize)]
struct HaikuFile {
    haiku: Vec<Citation>,
}

/// One quotation from `data/citations.toml`, with its attribution.
#[derive(Debug, serde::Deserialize)]
pub struct Citation {
    pub text: String,
    pub source: String,
}

/// The bundled citation pool. The source and license of each entry are
/// documented at the top of `data/citations.toml`.
fn fallback_citation() -> &'static Citation {
    static FALLBACK: std::sync::OnceLock<Citation> = std::sync::OnceLock::new();
    FALLBACK.get_or_init(|| Citation {
        text: String::new(),
        source: String::new(),
    })
}

fn fallback_pool() -> &'static [Citation] {
    std::slice::from_ref(fallback_citation())
}

fn parse_pool<T: serde::de::DeserializeOwned>(
    source: &'static str,
    extract: fn(T) -> Vec<Citation>,
) -> Result<Vec<Citation>, String> {
    let file = toml::from_str::<T>(source).map_err(|error| error.to_string())?;
    let entries = extract(file);
    if entries.is_empty() {
        return Err("the bundled pool is empty".into());
    }
    Ok(entries)
}

fn cached_pool<T: serde::de::DeserializeOwned>(
    pool: &'static std::sync::OnceLock<Result<Vec<Citation>, String>>,
    source: &'static str,
    name: &'static str,
    extract: fn(T) -> Vec<Citation>,
) -> &'static [Citation] {
    match pool.get_or_init(|| {
        let parsed = parse_pool(source, extract);
        if let Err(error) = &parsed {
            crate::warn!("cannot load bundled {name} prompt pool: {error}");
        }
        parsed
    }) {
        Ok(entries) => entries,
        Err(_) => fallback_pool(),
    }
}

/// The bundled citation pool. The source and license of each entry are
/// documented at the top of `data/citations.toml`.
pub fn citations() -> &'static [Citation] {
    static POOL: std::sync::OnceLock<Result<Vec<Citation>, String>> = std::sync::OnceLock::new();
    cached_pool::<CitationFile>(&POOL, CITATIONS_TOML, "citation", |file| file.quote)
}

/// The citation for the UTC day containing `unix_secs`.
pub fn citation_at(unix_secs: u64) -> &'static Citation {
    let pool = citations();
    let index = (unix_secs / 86_400) as usize % pool.len();
    match pool.get(index) {
        Some(citation) => citation,
        None => fallback_citation(),
    }
}

/// The bundled haiku pool, used when the served model is a Claude Haiku.
/// Sources and licenses are documented at the top of `data/haiku.toml`.
pub fn haiku() -> &'static [Citation] {
    static POOL: std::sync::OnceLock<Result<Vec<Citation>, String>> = std::sync::OnceLock::new();
    cached_pool::<HaikuFile>(&POOL, HAIKU_TOML, "haiku", |file| file.haiku)
}

/// Whether `model` names a Claude Haiku model, e.g. `claude-haiku-5-5` or
/// `anthropic/claude-haiku-5.5`.
pub fn is_haiku_model(model: &str) -> bool {
    model.to_ascii_lowercase().contains("haiku")
}

/// The citation shown to the user right now. Haiku models get a haiku; other
/// models get the general pool.
pub fn citation_of_the_day_for(model: &str) -> String {
    let unix_secs = crate::health::now_unix();
    let c = if is_haiku_model(model) {
        let pool = haiku();
        &pool[(unix_secs / 86_400) as usize % pool.len()]
    } else {
        citation_at(unix_secs)
    };
    format!("{} ({})", c.text, c.source)
}

/// The citation shown to the user right now.
pub fn citation_of_the_day() -> String {
    citation_of_the_day_for("")
}

pub fn default_template(key: &str) -> Option<&'static str> {
    Some(match key {
        "draft" => {
            "Write a first implementation for the request below.\n\
             - Language: {language}. Use idiomatic code for it.\n\
             - Return the code in fenced code blocks with a one-paragraph explanation at most.\n\
             - If the request is ambiguous, state your assumption briefly and continue.\n\n\
             Request:\n{request}"
        }
        "refine" => {
            "Review the draft against the request, then return the corrected and completed result.\n\
             - Fix bugs, missing cases and API misuse. Keep what is already right.\n\
             - Return the full code in fenced code blocks, not a diff.\n\n\
             Request:\n{request}\n\nDraft:\n{previous}"
        }
        "cleanup" => {
            "Clean up the code below. Only fix formatting, naming and comments.\n\
             Do NOT change behavior, signatures, logic or structure.\n\
             Return the full code in fenced code blocks and nothing else.\n\n\
             Code:\n{previous}"
        }
        "optimize" => {
            "Optimize the code below.\n\
             - Reduce unnecessary allocations and complexity where it is clearly safe.\n\
             - Improve readability. Use the idioms of {language}.\n\
             - Do NOT change behavior or public signatures.\n\
             Return the full optimized code in fenced code blocks, then at most five bullet \
             points listing what changed.\n\n\
             Code:\n{previous}"
        }
        "plan" => {
            "Create an implementation plan only for the requirements below. Do not implement the plan, edit files, or run commands.\n\
             - Break the solution into steps.\n\
             - Identify dependencies.\n\
             - Suggest an implementation order.\n\
             - Note risks and edge cases.\n\
             Do not assume a programming language that the requirements do not state.\n\n\
             Requirements:\n{request}"
        }
        "docs" => {
            "Add documentation to the code or text below.\n\
             - Doc comments for all public items in the standard format of {language}.\n\
             - Short usage examples where they help.\n\
             - Do not change behavior.\n\n\
             {request}"
        }
        _ => return None,
    })
}

/// Renders a template in a single pass, so text that is substituted in (user
/// code may well contain `{previous}`) is never interpreted again. Unknown
/// placeholders are left untouched.
pub fn render(template: &str, request: &str, previous: &str, language: &str) -> String {
    let mut out = String::with_capacity(template.len() + request.len() + previous.len());
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let tail = &rest[start..];
        let (value, len) = if tail.starts_with("{request}") {
            (Some(request), "{request}".len())
        } else if tail.starts_with("{previous}") {
            (Some(previous), "{previous}".len())
        } else if tail.starts_with("{language}") {
            (Some(language), "{language}".len())
        } else {
            (None, 1)
        };
        match value {
            Some(v) => out.push_str(v),
            None => out.push_str(&tail[..len]),
        }
        rest = &tail[len..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_placeholders() {
        let out = render("{language}: {request} / {previous}", "r", "p", "rust");
        assert_eq!(out, "rust: r / p");
    }

    #[test]
    fn plan_prompt_forbids_implementation_and_execution() {
        let plan = default_template("plan").unwrap();
        assert!(plan.contains("implementation plan only"));
        assert!(plan.contains("Do not implement the plan, edit files, or run commands"));
    }

    #[test]
    fn all_default_keys_exist() {
        for k in ["draft", "refine", "cleanup", "optimize", "plan", "docs"] {
            assert!(default_template(k).is_some(), "{k}");
        }
        assert!(default_template("nope").is_none());
        assert!(default_template(PASSTHROUGH).is_none());
        assert!(default_template(CITATION).is_none());
    }

    #[test]
    fn citation_rotates_by_day_and_stays_in_bounds() {
        assert!(citations().len() > 1);
        for c in citations() {
            assert!(!c.text.is_empty() && !c.source.is_empty());
        }
        for day in [0u64, 1, 7, 8, 365, 20_000] {
            let c = citation_at(day * 86_400);
            assert!(citations().iter().any(|q| std::ptr::eq(q, c)));
        }
        assert!(std::ptr::eq(citation_at(0), citation_at(86_399)));
        assert!(!std::ptr::eq(citation_at(0), citation_at(86_400)));
        assert!(
            citations()
                .iter()
                .any(|c| { citation_of_the_day() == format!("{} ({})", c.text, c.source) })
        );
    }

    #[test]
    fn haiku_models_get_haiku_citations() {
        assert!(haiku().len() > 1);
        for h in haiku() {
            assert!(!h.text.is_empty() && !h.source.contains("Anthropic"));
        }
        assert!(is_haiku_model("claude-haiku-5-5"));
        assert!(is_haiku_model("anthropic/claude-haiku-5.5"));
        assert!(!is_haiku_model("openai/gpt-6-luna"));
        let shown = citation_of_the_day_for("claude-haiku-5-5");
        assert!(
            haiku()
                .iter()
                .any(|h| shown == format!("{} ({})", h.text, h.source))
        );
        let general = citation_of_the_day_for("openai/gpt-6-luna");
        assert!(
            citations()
                .iter()
                .any(|c| general == format!("{} ({})", c.text, c.source))
        );
    }

    #[test]
    fn substituted_text_is_not_reinterpreted() {
        // user code containing a placeholder-looking token must survive as-is
        let out = render("{request}\n{previous}", "use {previous} here", "x", "rust");
        assert_eq!(out, "use {previous} here\nx");
    }

    #[test]
    fn unknown_braces_survive() {
        let out = render("fn f() { {nope} } {language}", "", "", "rust");
        assert_eq!(out, "fn f() { {nope} } rust");
    }
}
