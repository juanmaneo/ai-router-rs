#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Default stage prompt templates (overridable through `[prompts]` in the
//! config). Placeholders: `{request}`, `{previous}`, `{language}`.
//!
//! The wording is adapted for a draft -> refine -> cleanup -> optimize chain.

/// Reserved key: no template, the conversation is forwarded as it is.
pub const PASSTHROUGH: &str = "passthrough";

/// Reserved key: the conversation is forwarded as it is, plus a randomly
/// selected citation as a system message. This is the default stage prompt.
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
    /// Quotation text displayed to the client.
    pub text: String,
    /// Attribution shown alongside the quotation.
    pub source: String,
}

/// Parses a pool that is compiled into the binary.
// Only the two valid embedded TOML constants reach this function; malformed source is
// a build defect, not recoverable runtime input. Public pool tests check this invariant.
#[allow(clippy::expect_used)]
fn parse_pool<T: serde::de::DeserializeOwned>(
    source: &'static str,
    extract: fn(T) -> Vec<Citation>,
) -> Vec<Citation> {
    extract(toml::from_str::<T>(source).expect("bundled citation pools must be valid TOML"))
}

/// The bundled citation pool. The source and license of each entry are
/// documented at the top of `data/citations.toml`.
#[must_use]
pub fn citations() -> &'static [Citation] {
    static POOL: std::sync::OnceLock<Vec<Citation>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| parse_pool::<CitationFile>(CITATIONS_TOML, |file| file.quote))
}

/// The bundled citation pool selected for Claude Haiku models. It contains
/// Bashō haiku and a Zen proverb; sources are documented in `data/haiku.toml`.
#[must_use]
pub fn haiku() -> &'static [Citation] {
    static POOL: std::sync::OnceLock<Vec<Citation>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| parse_pool::<HaikuFile>(HAIKU_TOML, |file| file.haiku))
}

/// Whether `model` names a Claude Haiku model, e.g. `claude-haiku-5-5` or
/// `anthropic/claude-haiku-5.5`.
#[must_use]
pub fn is_haiku_model(model: &str) -> bool {
    model.to_ascii_lowercase().contains("haiku")
}

/// Uniformly chooses a citation for this response. Claude Haiku models get an
/// entry from their dedicated pool; other models use the general citation pool.
#[must_use]
pub fn random_citation_for(model: &str) -> String {
    let pool = if is_haiku_model(model) {
        haiku()
    } else {
        citations()
    };
    random_citation_from(pool)
}

// This private function only receives the fixed, non-empty bundled pools.
#[allow(clippy::expect_used)]
fn random_citation_from(pool: &[Citation]) -> String {
    use rand::seq::IndexedRandom;

    let citation = pool
        .choose(&mut rand::rng())
        .expect("bundled citation pools must not be empty");
    format!("{} ({})", citation.text, citation.source)
}

/// Uniformly chooses a citation from the general pool for this response.
#[must_use]
pub fn random_citation() -> String {
    random_citation_for("")
}

/// Returns the built-in template for a recognized prompt key.
#[must_use]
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
#[must_use]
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
