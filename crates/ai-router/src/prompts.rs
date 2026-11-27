//! Default stage prompt templates (overridable through `[prompts]` in the
//! config). Placeholders: `{request}`, `{previous}`, `{language}`.
//!
//! The wording is adapted for a draft -> refine -> cleanup -> optimize chain.

/// Reserved key: no template, the conversation is forwarded as it is.
pub const PASSTHROUGH: &str = "passthrough";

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
