//! Profiles and pipelines: selection, the code-preserving guard
//! and sequential stage execution.

use crate::backends::{BackendError, EventStream};
use crate::classify;
use crate::config::{
    BackendKind, Config, Guard, InputMode, OnError, ProfileConfig, StageConfig, Task,
    TimeoutEstimatorModel,
};
use crate::ir::{Conversation, Message, Role};
use crate::lang;
use crate::openai::{Event, FinishReason, Params};
use crate::prompts;
use crate::router::{App, CallOpts, Step, Target};
use crate::sync::lock;
use crate::warn;
use futures_util::StreamExt;
use router_shared::Tier;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Why a profile was (not) chosen; shown in `x-ai-router-reason`.
#[derive(Debug)]
pub struct Selection<'a> {
    pub profile: &'a ProfileConfig,
    pub language: Option<&'static str>,
    pub reason: String,
}

fn matches(p: &ProfileConfig, language: Option<&str>, task: Option<Task>) -> bool {
    // Without a language or task filter a profile is explicit-only (`profile/<name>`).
    if p.languages.is_empty() && p.tasks.is_empty() {
        return false;
    }
    let lang_ok = p.languages.is_empty()
        || language.is_some_and(|l| p.languages.iter().any(|pl| lang::canonical(pl) == Some(l)));
    // A coverage goal is only answered by a profile that asks for coverage by name.
    let task_ok = match task {
        Some(Task::Coverage) => p.tasks.contains(&Task::Coverage),
        _ => p.tasks.is_empty() || task.is_some_and(|t| p.tasks.contains(&t)),
    };
    lang_ok && task_ok
}

fn priority(p: &ProfileConfig, task: Option<Task>) -> u32 {
    if task == Some(Task::Docs) && p.tasks.contains(&Task::Docs) {
        return 100; // documentation work goes to the docs profile, whatever the language
    }
    u32::from(!p.languages.is_empty()) * 20 + u32::from(!p.tasks.is_empty()) * 10
}

/// Picks a profile for a request. `Err` only for an explicit unknown
/// `profile/<name>`; `Ok(None)` means "no profile, route normally".
pub fn select<'a>(
    cfg: &'a Config,
    model: &str,
    conv: &Conversation,
) -> Result<Option<Selection<'a>>, String> {
    if let Some(name) = model.strip_prefix("profile/") {
        let p = cfg
            .profiles
            .iter()
            .find(|p| p.name == name)
            .ok_or_else(|| {
                let names: Vec<_> = cfg.profiles.iter().map(|p| p.name.as_str()).collect();
                format!(
                    "unknown profile `{name}` (configured: {})",
                    names.join(", ")
                )
            })?;
        let language = lang::detect(conv.last_user_text());
        return Ok(Some(Selection {
            profile: p,
            language,
            reason: format!("explicit profile/{name}"),
        }));
    }
    if model != "auto" && model != "auto:local" {
        return Ok(None);
    }
    let text = conv.last_user_text();
    let language = lang::detect(text);
    let task_kind = classify::task(conv);
    let task = Some(task_kind);
    let best = cfg
        .profiles
        .iter()
        .filter(|p| matches(p, language, task))
        .fold(None::<&ProfileConfig>, |best, p| match best {
            Some(b) if priority(b, task) >= priority(p, task) => Some(b),
            _ => Some(p),
        });
    Ok(best.map(|p| Selection {
        profile: p,
        language,
        reason: format!(
            "profile {} (language {}, task {:?})",
            p.name,
            language.unwrap_or("?"),
            task_kind
        )
        .to_lowercase(),
    }))
}

/// `true` when the profile's last stage can answer a request that carries
/// tools. Stages before the last never receive tools.
pub async fn tools_ok(app: &App, p: &ProfileConfig, conv: &Conversation) -> bool {
    if conv.tools.is_empty() {
        return true;
    }
    let Some(last) = p.stages.last() else {
        return false;
    };
    if last.provider.is_some() {
        return true;
    }
    let Some(tc) = last.tier.and_then(|tier| app.cfg.tier(tier)) else {
        return false;
    };
    match tc.backend {
        BackendKind::Openai
        | BackendKind::OpenaiCompat
        | BackendKind::Anthropic
        | BackendKind::Gemini
        | BackendKind::Mistral => true,
        BackendKind::Ollama => {
            let model = crate::backends::ollama::normalize_model(&last.model);
            for host in &tc.hosts {
                if app.ollama_supports_tools(Some(tc), host, &model).await {
                    return true;
                }
            }
            false
        }
    }
}

// ------------------------------------------------------------------ guard

fn bracket_counts(s: &str) -> [i64; 3] {
    let mut c = [0i64; 3];
    for ch in s.chars() {
        match ch {
            '(' => c[0] += 1,
            ')' => c[0] -= 1,
            '[' => c[1] += 1,
            ']' => c[1] -= 1,
            '{' => c[2] += 1,
            '}' => c[2] -= 1,
            _ => {}
        }
    }
    c
}

/// Text inside fenced code blocks, or the whole text when there are none.
fn code_of(s: &str) -> String {
    let mut out = String::new();
    let mut in_fence = false;
    let mut any = false;
    for line in s.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            any = true;
            continue;
        }
        if in_fence {
            out.push_str(line);
            out.push('\n');
        }
    }
    if any { out } else { s.to_owned() }
}

/// Sanity check for small cleanup models. Returns the reason
/// for rejection, or `None` when the output looks like the same code.
pub fn guard_rejects(guard: Guard, input: &str, output: &str) -> Option<String> {
    match guard {
        Guard::CodePreserving => {
            if input.contains("```") && !output.contains("```") {
                return Some("code fences disappeared".into());
            }
            let (a, b) = (
                input.chars().count().max(1) as f64,
                output.chars().count() as f64,
            );
            let ratio = b / a;
            if !(0.5..=2.0).contains(&ratio) {
                return Some(format!("output is {ratio:.2}x the input size"));
            }
            let (ci, co) = (
                bracket_counts(&code_of(input)),
                bracket_counts(&code_of(output)),
            );
            if ci == [0, 0, 0] && co != [0, 0, 0] {
                return Some(format!("brackets became unbalanced {co:?}"));
            }
            None
        }
    }
}

// -------------------------------------------------------------- execution

pub(crate) const AUTO_STYLE_PROMPT: &str = concat!(
    "Be concise. Do not explain your reasoning or add extra explanation unless the user explicitly asks for it. ",
    "Never reveal private chain-of-thought; when asked to explain, give only a brief rationale. ",
    "STOP TELLING ME IT IS A BIG TASK. I DO NOT CARE. ",
    "When writing code: ",
    "(1) avoid unsafe unless low-level code truly needs it, and document each unsafe block with a SAFETY comment; ",
    "(2) minimize unwrap() and expect(), propagate errors with ?, use thiserror for libraries and anyhow for binaries, and follow the project's own error conventions; ",
    "(3) apply DRY: no repeated logic or constants; ",
    "(4) apply KISS: choose the simplest solution that meets the requirements.",
);

pub(crate) const CODEGEN_WORKFLOW_PROMPT: &str = concat!(
    "For coding tasks, plan the work before implementation. ",
    "Write or update tests first, then implement against those tests. ",
    "Iterate on the implementation without changing the tests unless a test is genuinely incorrect or the requirements change. ",
    "Continue until the tests pass; do not weaken tests to make broken code appear correct.",
);

pub(crate) const RUST_ERROR_HANDLING_PROMPT: &str = concat!(
    "For Rust code, avoid unwrap() and expect() in production code. ",
    "Handle errors explicitly: propagate them with Result and ?, and use match or if let when choosing how to handle alternatives. ",
    "Use unwrap() or expect() only in rare cases where failure is proven impossible by a clear invariant; unsafe code is not a justification.",
);

pub(crate) fn is_router_style_prompt(text: &str) -> bool {
    matches!(
        text,
        AUTO_STYLE_PROMPT | CODEGEN_WORKFLOW_PROMPT | RUST_ERROR_HANDLING_PROMPT
    )
}

/// Extra system message for GLM Flash, which is prone to long preambles.
pub(crate) const GLM_STYLE_PROMPT: &str = concat!(
    "Answer tersely. No preamble, no restating the request, no closing summary. ",
    "Output the result or code first; add prose only when strictly required.",
);

/// Adds the model-specific system prompt for `model`, if it has one.
pub(crate) fn add_model_style(conv: &mut Conversation, model: &str) {
    if model.contains("glm-flash") {
        conv.messages
            .insert(0, Message::text(Role::System, GLM_STYLE_PROMPT));
    }
}

pub struct Piped {
    pub stream: EventStream,
    /// Set when the last stage started; read after the stream ended.
    pub final_target: Arc<Mutex<Option<Target>>>,
    pub summary: Arc<Mutex<Vec<String>>>,
}

fn stage_conversation(
    cfg: &Config,
    stage: &StageConfig,
    conv: &Conversation,
    previous: &str,
    language: &str,
    is_last: bool,
) -> Conversation {
    if matches!(
        stage.prompt.as_str(),
        prompts::PASSTHROUGH | prompts::CITATION
    ) {
        return conv.clone();
    }
    let template = cfg.prompt_template(&stage.prompt).unwrap_or_default();
    let request = if matches!(stage.input, InputMode::Previous) {
        ""
    } else {
        conv.last_user_text()
    };
    let prev = if stage.input.uses_previous() {
        previous
    } else {
        ""
    };
    let text = prompts::render(&template, request, prev, language);
    let mut messages: Vec<Message> = conv
        .messages
        .iter()
        .filter(|message| message.role == Role::System && is_router_style_prompt(&message.text))
        .cloned()
        .collect();
    messages.push(Message::text(Role::User, text));
    let mut c = Conversation {
        messages,
        tools: vec![],
    };
    if is_last && stage.tools {
        c.tools = conv.tools.clone();
    }
    c
}

/// A stage starts with its configured provider or legacy tier. With
/// `on_error = "fallback"`, it may continue through configured provider alternatives;
/// tier-only stages also try the remaining models and configured tiers.
fn stage_steps(stage: &StageConfig, cfg: &Config) -> Vec<Step> {
    if let Some(provider) = stage.provider {
        let mut steps = vec![Step::ProfileProvider {
            provider,
            model: stage.model.clone(),
        }];
        if stage.on_error == OnError::Fallback {
            if provider == crate::config::ProfileProvider::Openai
                && let Some(fallback) = cfg.cloud.as_ref().and_then(|c| c.quota_fallback.as_ref())
            {
                steps.extend(
                    fallback
                        .models
                        .iter()
                        .cloned()
                        .map(|model| Step::QuotaFallback { model }),
                );
            }
            if provider == crate::config::ProfileProvider::Anthropic
                && let Some(tier) = stage.tier.and_then(|tier| cfg.tier(tier))
            {
                steps.push(Step::Tier {
                    tier: stage.tier.unwrap_or(Tier::Cloud),
                    models: Some(tier.models.clone()),
                });
            }
            if let Some(or) = cfg.openrouter() {
                steps.extend(
                    or.models
                        .iter()
                        .filter(|model| {
                            !or.resolve_model(model)
                                .is_some_and(|resolved| resolved == stage.model)
                        })
                        .cloned()
                        .map(|model| Step::OpenRouter { model }),
                );
            }
        }
        return steps;
    }
    let mut models = vec![stage.model.clone()];
    if stage.on_error == OnError::Fallback
        && let Some(tier) = stage.tier.and_then(|tier| cfg.tier(tier))
    {
        models.extend(
            tier.models
                .iter()
                .filter(|model| *model != &stage.model)
                .cloned(),
        );
    }
    let Some(tier) = stage.tier else {
        return vec![];
    };
    let mut steps = vec![Step::Tier {
        tier,
        models: Some(models),
    }];
    if stage.on_error == OnError::Fallback && tier != Tier::Cloud {
        let fallback_order = if tier == Tier::Local {
            [Tier::Remote, Tier::Cloud]
        } else {
            [Tier::Local, Tier::Cloud]
        };
        for t in fallback_order {
            steps.push(Step::Tier {
                tier: t,
                models: None,
            });
        }
    }
    steps
}

async fn collect_text(mut stream: EventStream, first: Event) -> Result<String, BackendError> {
    let mut text = String::new();
    let mut next = Some(Ok(first));
    while let Some(ev) = next {
        match ev? {
            Event::Text(t) => text.push_str(&t),
            Event::Done(crate::openai::FinishReason::Length) => {
                warn!("stage output was cut off (length)");
            }
            _ => {}
        }
        next = stream.next().await;
    }
    Ok(text)
}

fn fmt_secs(d: Duration) -> String {
    format!("{:.1}s", d.as_secs_f32())
}

/// Resolve the estimator to a configured provider or legacy tier. If its walk still
/// fails, the timeout estimator falls back to the fixed hard cap.
fn timeout_estimator_steps(cfg: &Config) -> Vec<Step> {
    let model = cfg.router.timeout_estimator.model;
    let tier = match model {
        TimeoutEstimatorModel::OpenRouterLuna | TimeoutEstimatorModel::OpenRouterHaiku => {
            return vec![Step::OpenRouter {
                model: model.model_id().into(),
            }];
        }
        TimeoutEstimatorModel::Gpt6Luna => {
            return vec![Step::ProfileProvider {
                provider: crate::config::ProfileProvider::Openai,
                model: model.model_id().into(),
            }];
        }
        TimeoutEstimatorModel::Haiku55 => {
            let has_anthropic_provider = cfg
                .profile_provider_enabled(crate::config::ProfileProvider::Anthropic)
                && (cfg.provider("anthropic").is_some()
                    || cfg
                        .cloud
                        .as_ref()
                        .and_then(|cloud| cloud.quota_fallback.as_ref())
                        .is_some_and(|fallback| {
                            fallback.backend == crate::config::BackendKind::Anthropic
                                || fallback.dialect == crate::config::Dialect::Anthropic
                        }));
            if has_anthropic_provider {
                return vec![Step::ProfileProvider {
                    provider: crate::config::ProfileProvider::Anthropic,
                    model: model.model_id().into(),
                }];
            }
            Tier::Cloud
        }
        TimeoutEstimatorModel::Nemotron35Lightning => Tier::Local,
    };
    vec![Step::Tier {
        tier,
        models: Some(vec![model.model_id().into()]),
    }]
}

fn stage_timeout_cap(stage: &StageConfig, cfg: &Config) -> Duration {
    Duration::from_secs(
        stage
            .timeout_seconds
            .min(cfg.router.timeout_estimator.max_stage_timeout_seconds),
    )
}

fn parse_timeout_estimate(text: &str, min_seconds: u64, max_seconds: u64) -> Option<Duration> {
    let estimate = text.trim().parse::<u64>().ok()?;
    if estimate == 0 || max_seconds == 0 {
        return None;
    }
    Some(Duration::from_secs(
        estimate.clamp(min_seconds.min(max_seconds), max_seconds),
    ))
}

fn estimator_prompt(stage: &StageConfig, conv: &Conversation, cap: Duration) -> String {
    let excerpt = conv
        .messages
        .iter()
        .rev()
        .find(|message| message.role == Role::User)
        .map(|message| message.text.chars().take(1200).collect::<String>())
        .unwrap_or_default();
    format!(
        "Estimate a safe maximum runtime in seconds for one inference call. Return only one positive integer, no prose. The answer will be clamped to the configured minimum and hard maximum.\n\nPipeline stage: {}\nInference model: {}\nApproximate input tokens: {}\nHard maximum: {} seconds\n\nInput excerpt:\n{}",
        stage.name,
        stage.model,
        conv.estimated_tokens(),
        cap.as_secs(),
        excerpt
    )
}

async fn estimated_stage_timeout(app: &App, stage: &StageConfig, conv: &Conversation) -> Duration {
    let config = &app.cfg.router.timeout_estimator;
    let cap = stage_timeout_cap(stage, &app.cfg);
    if !config.enabled {
        return cap;
    }
    let steps = timeout_estimator_steps(&app.cfg);
    let prompt = estimator_prompt(stage, conv, cap);
    let classifier_conv = Conversation {
        messages: vec![Message::text(Role::User, prompt)],
        tools: vec![],
    };
    let opts = CallOpts {
        params: Params {
            max_tokens: Some(16),
            temperature: Some(0.0),
            ..Params::default()
        },
        ..CallOpts::default()
    };
    let estimate = tokio::time::timeout(Duration::from_secs(config.timeout_seconds), async {
        let started = app
            .walk(steps, &classifier_conv, &opts)
            .await
            .map_err(|failure| BackendError::Stream(failure.message()))?;
        collect_text(started.rest, started.first).await
    })
    .await;
    match estimate {
        Ok(Ok(text)) => {
            parse_timeout_estimate(&text, config.min_stage_timeout_seconds, cap.as_secs())
                .unwrap_or(cap)
        }
        Ok(Err(error)) => {
            warn!(
                "timeout estimator unavailable for stage {}: {error}; using the hard cap",
                stage.name
            );
            cap
        }
        Err(_) => {
            warn!(
                "timeout estimator exceeded its {}s hard deadline for stage {}; using the hard cap",
                config.timeout_seconds, stage.name
            );
            cap
        }
    }
}

/// Runs a profile. The returned stream first emits progress as `Reasoning`
/// events, runs the intermediate stages internally, then streams the last
/// stage as normal content.
pub fn run(
    app: Arc<App>,
    profile: ProfileConfig,
    language: Option<&'static str>,
    conv: Conversation,
    params: Params,
) -> Piped {
    let final_target = Arc::new(Mutex::new(None));
    let summary = Arc::new(Mutex::new(Vec::new()));
    let (ft, sm) = (final_target.clone(), summary.clone());
    let stream = async_stream::stream! {
        let n = profile.stages.len();
        let lang_name = language.unwrap_or("the language of the request");
        let mut previous = String::new();
        let mut previous_target = None;
        for (i, stage) in profile.stages.iter().enumerate() {
            let last = i + 1 == n;
            let label = format!("stage {}/{n} {} ({})", i + 1, stage.name, stage.model);
            if n > 1 || !last {
                yield Ok(Event::Progress(format!("▸ {label}\n")));
            }
            let sconv = stage_conversation(&app.cfg, stage, &conv, &previous, lang_name, last);
            let opts = CallOpts {
                params: Params { temperature: stage.temperature.or(params.temperature), ..params.clone() },
                num_ctx: stage.num_ctx,
                keep_alive: stage.keep_alive.clone(),
                effort: stage.effort.clone(),
                with_tools: last && stage.tools,
            };
            let stage_timeout = estimated_stage_timeout(&app, stage, &sconv).await;
            let begun = Instant::now();
            if last {
                let deadline = tokio::time::Instant::now() + stage_timeout;
                let attempt = tokio::time::timeout_at(
                    deadline,
                    app.walk(stage_steps(stage, &app.cfg), &sconv, &opts),
                )
                .await;
                let started = match attempt {
                    Ok(Ok(started)) => Ok(started),
                    Ok(Err(failure)) => Err(BackendError::Stream(failure.message())),
                    Err(_) => Err(BackendError::Timeout(format!(
                        "timed out after {}s",
                        stage_timeout.as_secs()
                    ))),
                };
                match started {
                    Ok(s) => {
                        lock(&sm).push(format!("{label}: {}", s.who()));
                        *lock(&ft) = Some(s.target.clone());
                        yield Ok(s.first);
                        let mut rest = s.rest;
                        loop {
                            match tokio::time::timeout_at(deadline, rest.next()).await {
                                Ok(Some(ev)) => {
                                    let stop = ev.is_err();
                                    yield ev;
                                    if stop { break; }
                                }
                                Ok(None) => break,
                                Err(_) => {
                                    yield Err(BackendError::Timeout(format!(
                                        "{label} timed out after {}s",
                                        stage_timeout.as_secs()
                                    )));
                                    break;
                                }
                            }
                        }
                    }
                    Err(f) if stage.on_error == OnError::Skip && !previous.trim().is_empty() => {
                        lock(&sm).push(format!("{label}: unavailable; returning previous stage output ({f})"));
                        *lock(&ft) = previous_target.clone();
                        yield Ok(Event::Progress("  unavailable; returning previous stage output\n".into()));
                        yield Ok(Event::Text(previous.clone()));
                        yield Ok(Event::Done(FinishReason::Stop));
                    }
                    Err(f) => yield Err(BackendError::Stream(format!("{label} failed: {f}"))),
                }
                break;
            }
            // intermediate stage: run to completion, keep the text
            let attempt = tokio::time::timeout(stage_timeout, async {
                let s = app.walk(stage_steps(stage, &app.cfg), &sconv, &opts).await.map_err(|f| BackendError::Stream(f.message()))?;
                let who = s.who();
                let target = s.target.clone();
                collect_text(s.rest, s.first).await.map(|t| (t, who, target))
            })
            .await;
            let result = match attempt {
                Ok(Ok((text, who, _))) if text.trim().is_empty() => Err(format!("{who} returned no text")),
                Ok(Ok((text, who, target))) => match stage.guard.and_then(|g| guard_rejects(g, &previous, &text)) {
                    Some(why) if i > 0 => Err(format!("guard rejected the output: {why}")),
                    _ => Ok((text, who, target)),
                },
                Ok(Err(e)) => Err(e.to_string()),
                Err(_) => Err(format!("timed out after {}s", stage_timeout.as_secs())),
            };
            match result {
                Ok((text, who, target)) => {
                    let note = format!("{label}: {who}, {}, {} chars", fmt_secs(begun.elapsed()), text.chars().count());
                    lock(&sm).push(note.clone());
                    yield Ok(Event::Progress(format!("  done in {}\n", fmt_secs(begun.elapsed()))));
                    previous = text;
                    previous_target = Some(target);
                }
                Err(why) => {
                    lock(&sm).push(format!("{label}: FAILED {why}"));
                    match stage.on_error {
                        OnError::Skip => {
                            warn!("stage skipped: stage={} why={why}", stage.name);
                            yield Ok(Event::Progress(format!("  skipped: {why}\n")));
                        }
                        _ => {
                            yield Err(BackendError::Stream(format!("{label} failed: {why}")));
                            break;
                        }
                    }
                }
            }
        }
        app.rewarm_completion_model(&profile);
    };
    Piped {
        stream: Box::pin(stream),
        final_target,
        summary,
    }
}

impl App {
    /// A pipeline stage may have evicted the autocomplete model; load it again
    /// in the background.
    pub fn rewarm_completion_model(self: &Arc<Self>, profile: &ProfileConfig) {
        let Some(c) = &self.cfg.completion else {
            return;
        };
        if profile.stages.iter().all(|s| s.model == c.model) {
            return;
        }
        let Some(tc) = self.cfg.tier(c.tier) else {
            return;
        };
        let Some(host) = tc.hosts.first().cloned() else {
            return;
        };
        let ollama = self.ollama(&host);
        let (model, keep, gpu) = (
            crate::backends::ollama::normalize_model(&c.model),
            c.keep_alive.clone(),
            c.num_gpu,
        );
        tokio::spawn(async move { ollama.warm(&model, &keep, Some(gpu)).await });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = include_str!("../../../config.example.toml");

    fn cfg() -> Config {
        let text = format!(
            r#"{EXAMPLE}
[cloud.quota_fallback]
backend = "anthropic"
base_url = "https://api.anthropic.com/v1"
models = ["claude-haiku-5-5"]
[[tiers]]
name = "cloud"
backend = "openai"
base_url = "https://api.openai.com/v1"
models = ["gpt-6-luna"]
[[tiers]]
name = "local"
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = ["nemotron-3.5-lightning:latest", "local-secondary"]
[[tiers]]
name = "remote"
backend = "ollama"
hosts = ["http://127.0.0.1:11434"]
models = ["glm-4.7-flash:latest"]
"#
        );
        let mut config = Config::from_toml_str(&text).unwrap();
        config
            .provider
            .definition
            .iter_mut()
            .find(|provider| provider.name == "openrouter")
            .unwrap()
            .enabled = false;
        config.router.timeout_estimator.model = TimeoutEstimatorModel::Gpt6Luna;
        config
    }

    fn conv(text: &str) -> Conversation {
        let mut c = Conversation::default();
        c.messages.push(Message::text(Role::User, text));
        c
    }

    fn pick(model: &str, text: &str) -> Option<String> {
        let c = cfg();
        select(&c, model, &conv(text))
            .unwrap()
            .map(|s| s.profile.name.clone())
    }

    #[test]
    fn codegen_goes_to_the_code_pipeline() {
        assert_eq!(
            pick("auto", "Write a function in Rust that parses ISO dates").as_deref(),
            Some("code")
        );
        let code = cfg()
            .profiles
            .into_iter()
            .find(|p| p.name == "code")
            .unwrap();
        assert_eq!(
            code.stages
                .iter()
                .map(|stage| stage.model.as_str())
                .collect::<Vec<_>>(),
            ["gpt-6-luna", "claude-haiku-5-5"]
        );
        assert!(
            code.stages
                .iter()
                .all(|stage| stage.on_error == OnError::Skip)
        );
        assert_eq!(
            code.stages[0].provider,
            Some(crate::config::ProfileProvider::Openai)
        );
        assert_eq!(code.stages[1].tier, None);
        assert_eq!(
            code.stages[1].provider,
            Some(crate::config::ProfileProvider::Anthropic)
        );
        assert_eq!(code.stages[1].input, InputMode::RequestAndPrevious);
    }

    #[test]
    fn profiles_without_a_language_or_task_are_explicit_only() {
        let mut config = cfg();
        config.profiles.push(ProfileConfig {
            name: "plan".into(),
            languages: vec![],
            tasks: vec![],
            stages: vec![],
            ..ProfileConfig::default()
        });
        let c = conv("write a small function");
        assert_eq!(
            select(&config, "auto", &c)
                .unwrap()
                .map(|s| s.profile.name.as_str())
                .filter(|n| *n == "plan"),
            None
        );
        assert_eq!(
            select(&config, "profile/plan", &c)
                .unwrap()
                .map(|s| s.profile.name.as_str()),
            Some("plan")
        );
    }

    #[test]
    fn coverage_requests_only_match_explicit_coverage_profiles() {
        let c = conv("Get this Rust code to 100% test coverage");
        let mut config = cfg();
        assert!(select(&config, "auto", &c).unwrap().is_none());
        config.profiles.push(ProfileConfig {
            name: "coverage".into(),
            languages: vec![],
            tasks: vec![Task::Coverage],
            stages: vec![],
            ..ProfileConfig::default()
        });
        assert_eq!(
            select(&config, "auto", &c)
                .unwrap()
                .map(|s| s.profile.name.as_str()),
            Some("coverage")
        );
    }

    #[test]
    fn rust_chat_uses_the_chat_profile_not_the_codegen_pipeline() {
        assert_eq!(
            pick("auto", "what is a lifetime in Rust?").as_deref(),
            Some("chat")
        );
    }

    #[test]
    fn codegen_in_javascript_and_typescript_uses_the_code_profile() {
        assert_eq!(
            pick("auto", "Write a JavaScript function that formats dates").as_deref(),
            Some("code")
        );
        assert_eq!(
            pick("auto", "fix this:\n```ts\nconst a: number = 'x'\n```").as_deref(),
            Some("code")
        );
    }

    #[test]
    fn comments_in_code_are_code() {
        assert_eq!(
            pick(
                "auto",
                "Add doc comments to this Rust struct:\n```rust\nstruct A;\n```"
            )
            .as_deref(),
            Some("code")
        );
        assert_eq!(
            pick("auto", "Add doc comments to this JavaScript function").as_deref(),
            Some("code")
        );
    }

    #[test]
    fn documentation_beats_language() {
        assert_eq!(
            pick("auto", "write the README for this javascript project").as_deref(),
            Some("docs")
        );
    }

    #[test]
    fn language_unknown_chat_uses_the_chat_profile() {
        assert_eq!(
            pick("auto", "what is the capital of France?").as_deref(),
            Some("chat")
        );
    }

    #[test]
    fn explicit_and_restricted_ids() {
        assert_eq!(pick("profile/docs", "anything").as_deref(), Some("docs"));
        assert!(
            select(&cfg(), "profile/nope", &conv("x"))
                .unwrap_err()
                .contains("docs")
        );
        assert_eq!(pick("auto:cloud", "write a rust function"), None);
        assert_eq!(pick("local/x", "write a rust function"), None);
        assert_eq!(
            pick("auto:local", "write a rust function that parses").as_deref(),
            Some("code")
        );
    }

    #[test]
    fn guard_accepts_cosmetic_changes_and_rejects_mangling() {
        let code =
            "```rust\nfn main() {\n    let v = vec![1, 2];\n    println!(\"{:?}\", v);\n}\n```";
        let tidy = "```rust\nfn main() {\n    let v = vec![1, 2]; // numbers\n    println!(\"{:?}\", v);\n}\n```";
        assert_eq!(guard_rejects(Guard::CodePreserving, code, tidy), None);

        assert!(
            guard_rejects(Guard::CodePreserving, code, "fn main() {}")
                .unwrap()
                .contains("fences")
        );
        assert!(
            guard_rejects(Guard::CodePreserving, code, "```rust\nfn\n```")
                .unwrap()
                .contains("size")
        );
        let huge = format!("```rust\n{}\n```", "x".repeat(400));
        assert!(
            guard_rejects(Guard::CodePreserving, code, &huge)
                .unwrap()
                .contains("size")
        );
    }

    #[test]
    fn guard_flags_unbalanced_output_when_input_was_balanced() {
        let input = "```rust\nfn a() { b(); }\nfn c() { d(); }\n```";
        let out = "```rust\nfn a() { b(; }\nfn c() { d(); }\n```";
        // ( and ) counts differ: balanced input vs unbalanced output
        assert!(
            guard_rejects(Guard::CodePreserving, input, out)
                .unwrap()
                .contains("unbalanced")
        );
    }

    #[test]
    fn stage_prompt_rendering_respects_input_mode() {
        let c = cfg();
        let code = c.profiles.iter().find(|p| p.name == "code").unwrap();
        let conversation = conv("make a parser");
        let draft = stage_conversation(&c, &code.stages[0], &conversation, "", "rust", false);
        assert!(draft.messages[0].text.contains("make a parser"));
        assert!(draft.tools.is_empty());
        let refine = stage_conversation(&c, &code.stages[1], &conversation, "PREV", "rust", false);
        assert!(
            refine.messages[0].text.contains("make a parser")
                && refine.messages[0].text.contains("PREV")
        );
        let mut cleanup_stage = code.stages[1].clone();
        cleanup_stage.input = InputMode::Previous;
        cleanup_stage.prompt = "cleanup".into();
        let cleanup = stage_conversation(&c, &cleanup_stage, &conversation, "PREV", "rust", false);
        assert!(
            cleanup.messages[0].text.contains("PREV")
                && !cleanup.messages[0].text.contains("make a parser")
        );
    }

    #[test]
    fn router_style_instructions_survive_profile_prompt_rendering() {
        let c = cfg();
        let code = c.profiles.iter().find(|p| p.name == "code").unwrap();
        let mut conversation = conv("make a parser");
        conversation
            .messages
            .insert(0, Message::text(Role::System, AUTO_STYLE_PROMPT));
        conversation
            .messages
            .insert(1, Message::text(Role::System, CODEGEN_WORKFLOW_PROMPT));
        conversation
            .messages
            .insert(2, Message::text(Role::System, RUST_ERROR_HANDLING_PROMPT));
        let stage = stage_conversation(&c, &code.stages[0], &conversation, "", "rust", false);
        assert_eq!(stage.messages[0].role, Role::System);
        assert_eq!(stage.messages[0].text, AUTO_STYLE_PROMPT);
        assert_eq!(stage.messages[1].role, Role::System);
        assert_eq!(stage.messages[1].text, CODEGEN_WORKFLOW_PROMPT);
        assert_eq!(stage.messages[2].role, Role::System);
        assert_eq!(stage.messages[2].text, RUST_ERROR_HANDLING_PROMPT);
    }

    #[test]
    fn glm_style_prompt_is_added_only_for_glm_flash() {
        let mut glm = conv("hi");
        add_model_style(&mut glm, "~z-ai/glm-flash-latest");
        assert_eq!(glm.messages[0].text, GLM_STYLE_PROMPT);
        let mut other = conv("hi");
        add_model_style(&mut other, "openai/gpt-6-luna");
        assert_eq!(other.messages.len(), 1);
        assert!(!AUTO_STYLE_PROMPT.contains("GLM"));
    }

    #[test]
    fn only_the_last_stage_gets_tools_and_passthrough_keeps_the_conversation() {
        let c = cfg();
        let chat = c.profiles.iter().find(|p| p.name == "chat").unwrap();
        let mut conversation = conv("hi");
        conversation.tools.push(crate::ir::ToolDef {
            name: "t".into(),
            description: None,
            parameters: None,
        });
        let s = stage_conversation(&c, &chat.stages[0], &conversation, "", "unknown", true);
        assert_eq!(s, conversation);
        let code = c.profiles.iter().find(|p| p.name == "code").unwrap();
        let mid = stage_conversation(&c, &code.stages[0], &conversation, "p", "rust", false);
        assert!(mid.tools.is_empty());
        let end = stage_conversation(
            &c,
            code.stages.last().unwrap(),
            &conversation,
            "p",
            "rust",
            true,
        );
        assert_eq!(end.tools.len(), 1);
    }

    #[test]
    fn fallback_tries_other_models_before_higher_tiers() {
        let c = cfg();
        let mut stage = c.profiles[0].stages[0].clone();
        stage.provider = None;
        stage.tier = Some(Tier::Local);
        stage.model = "nemotron-3.5-lightning:latest".into();
        assert_eq!(stage_steps(&stage, &c).len(), 1);
        stage.on_error = OnError::Fallback;
        let steps = stage_steps(&stage, &c);
        assert_eq!(steps.len(), 3);
        assert!(matches!(
            &steps[0],
            Step::Tier { models: Some(models), .. }
                if models[0] == stage.model
                    && models.contains(&"local-secondary".to_owned())
        ));

        stage.tier = Some(Tier::Remote);
        stage.model = "glm-4.7-flash:latest".into();
        stage.provider = None;
        let remote_steps = stage_steps(&stage, &c);
        assert!(matches!(
            remote_steps.as_slice(),
            [
                Step::Tier {
                    tier: Tier::Remote,
                    ..
                },
                Step::Tier {
                    tier: Tier::Local,
                    models: None
                },
                Step::Tier {
                    tier: Tier::Cloud,
                    models: None
                },
            ]
        ));
    }

    #[test]
    fn a_provider_stage_goes_straight_to_that_provider() {
        let c = cfg();
        let code = c.profiles.iter().find(|p| p.name == "code").unwrap();
        assert_eq!(
            stage_steps(&code.stages[0], &c),
            [Step::ProfileProvider {
                provider: crate::config::ProfileProvider::Openai,
                model: "gpt-6-luna".into(),
            }]
        );
    }

    #[test]
    fn provider_stage_fallback_tries_the_configured_quota_fallback() {
        let c = cfg();
        let mut stage = c.profiles[0].stages[0].clone();
        stage.tier = Some(Tier::Cloud);
        stage.provider = Some(crate::config::ProfileProvider::Openai);
        stage.model = "gpt-6-luna".into();
        stage.on_error = OnError::Fallback;
        assert_eq!(
            stage_steps(&stage, &c),
            [
                Step::ProfileProvider {
                    provider: crate::config::ProfileProvider::Openai,
                    model: "gpt-6-luna".into(),
                },
                Step::QuotaFallback {
                    model: c
                        .cloud
                        .as_ref()
                        .unwrap()
                        .quota_fallback
                        .as_ref()
                        .unwrap()
                        .models[0]
                        .clone(),
                },
            ]
        );
    }

    #[test]
    fn mistral_provider_stage_falls_back_to_the_openrouter_models() {
        let c = cfg();
        let mut stage = c.profiles[0].stages[0].clone();
        stage.tier = Some(Tier::Cloud);
        stage.provider = Some(crate::config::ProfileProvider::Mistral);
        stage.model = "mistral-code-latest".into();
        stage.on_error = OnError::Fallback;

        let mut with_or = c.clone();
        let openrouter = with_or
            .provider
            .definition
            .iter_mut()
            .find(|definition| definition.name == "openrouter")
            .expect("the example defines OpenRouter");
        openrouter.enabled = true;
        openrouter.models = vec!["openrouter/free".into(), "~z-ai/glm-flash-latest".into()];
        assert_eq!(
            stage_steps(&stage, &with_or),
            [
                Step::ProfileProvider {
                    provider: crate::config::ProfileProvider::Mistral,
                    model: "mistral-code-latest".into(),
                },
                Step::OpenRouter {
                    model: "openrouter/free".into(),
                },
                Step::OpenRouter {
                    model: "~z-ai/glm-flash-latest".into(),
                },
            ]
        );

        // Without an OpenRouter provider definition there is nothing to fall back to.
        assert_eq!(
            stage_steps(&stage, &c),
            [Step::ProfileProvider {
                provider: crate::config::ProfileProvider::Mistral,
                model: "mistral-code-latest".into(),
            }]
        );
    }

    #[test]
    fn openai_provider_stage_without_a_quota_fallback_has_no_fallback_steps() {
        let mut c = cfg();
        c.cloud.as_mut().unwrap().quota_fallback = None;
        let mut stage = c.profiles[0].stages[0].clone();
        stage.tier = Some(Tier::Cloud);
        stage.provider = Some(crate::config::ProfileProvider::Openai);
        stage.on_error = OnError::Fallback;
        assert_eq!(
            stage_steps(&stage, &c),
            [Step::ProfileProvider {
                provider: crate::config::ProfileProvider::Openai,
                model: stage.model.clone(),
            }]
        );
    }

    #[test]
    fn anthropic_provider_stage_falls_back_to_the_primary_cloud_tier() {
        let c = cfg();
        let mut stage = c.profiles[0].stages[0].clone();
        stage.tier = Some(Tier::Cloud);
        stage.provider = Some(crate::config::ProfileProvider::Anthropic);
        stage.model = "claude-haiku-5-5".into();
        stage.on_error = OnError::Fallback;
        assert_eq!(
            stage_steps(&stage, &c),
            [
                Step::ProfileProvider {
                    provider: crate::config::ProfileProvider::Anthropic,
                    model: "claude-haiku-5-5".into(),
                },
                Step::Tier {
                    tier: Tier::Cloud,
                    models: Some(c.tier(Tier::Cloud).unwrap().models.clone()),
                },
            ]
        );
    }

    #[test]
    fn the_most_specific_matching_profile_wins_whatever_the_order() {
        let stage = "[[profiles.stages]]\nname = \"a\"\ntier = \"local\"\nmodel = \"m\"\n";
        let base = "[[tiers]]\nname = \"local\"\nbackend = \"ollama\"\nhosts = [\"http://127.0.0.1:1\"]\nmodels = [\"m\"]\n";
        let any = format!("[[profiles]]\nname = \"any\"\n{stage}");
        let rust = format!("[[profiles]]\nname = \"rust\"\nlanguages = [\"rust\"]\n{stage}");
        let codegen = format!(
            "[[profiles]]\nname = \"codegen\"\nlanguages = [\"rust\"]\ntasks = [\"codegen\"]\n{stage}"
        );
        let docs = format!("[[profiles]]\nname = \"docs\"\ntasks = [\"docs\"]\n{stage}");
        let ask = |text: &str| {
            let mut conv = Conversation::default();
            conv.messages.push(Message::text(Role::User, text));
            conv
        };
        let rust_codegen = ask("Write a function in Rust that adds two numbers");
        let rust_docs = ask("Write the README for this javascript project");

        for order in [
            [&any, &rust, &codegen, &docs],
            [&codegen, &docs, &any, &rust],
        ] {
            let text = format!(
                "{base}{}",
                order.iter().map(|p| p.as_str()).collect::<String>()
            );
            let cfg = Config::from_toml_str(&text).unwrap();
            let chosen = select(&cfg, "auto", &rust_codegen).unwrap().unwrap();
            assert_eq!(chosen.profile.name, "codegen");
            let docs_chosen = select(&cfg, "auto", &rust_docs).unwrap().unwrap();
            assert_eq!(docs_chosen.profile.name, "docs");
        }
    }

    #[test]
    fn fenced_code_is_the_code_and_plain_text_is_all_code() {
        assert_eq!(code_of("plain text"), "plain text");
        assert_eq!(code_of("intro\n```rust\nfn a() {}\n```\n"), "fn a() {}\n");
    }

    #[test]
    fn timeout_classifier_budgets_are_hard_capped_and_model_selectable() {
        let mut c = cfg();
        let stage = c.profiles[0].stages[0].clone();
        assert_eq!(stage_timeout_cap(&stage, &c), Duration::from_secs(120));
        assert_eq!(
            parse_timeout_estimate("30", 15, 60),
            Some(Duration::from_secs(30))
        );
        assert_eq!(
            parse_timeout_estimate("1", 15, 60),
            Some(Duration::from_secs(15))
        );
        assert_eq!(
            parse_timeout_estimate("900", 15, 60),
            Some(Duration::from_secs(60))
        );
        assert_eq!(parse_timeout_estimate("0", 15, 60), None);
        assert_eq!(parse_timeout_estimate("about 30 seconds", 15, 60), None);

        c.router.timeout_estimator.max_stage_timeout_seconds = 45;
        assert_eq!(stage_timeout_cap(&stage, &c), Duration::from_secs(45));
        let short_stage = StageConfig {
            timeout_seconds: 30,
            ..stage.clone()
        };
        assert_eq!(stage_timeout_cap(&short_stage, &c), Duration::from_secs(30));
        assert!(matches!(
            timeout_estimator_steps(&c).as_slice(),
            [Step::ProfileProvider { model, .. }] if model == "gpt-6-luna"
        ));
        c.router.timeout_estimator.model = TimeoutEstimatorModel::OpenRouterLuna;
        assert_eq!(
            timeout_estimator_steps(&c),
            [Step::OpenRouter {
                model: "openai/gpt-6-luna".into(),
            }]
        );
        c.router.timeout_estimator.model = TimeoutEstimatorModel::Haiku55;
        assert_eq!(
            timeout_estimator_steps(&c),
            [Step::ProfileProvider {
                provider: crate::config::ProfileProvider::Anthropic,
                model: "claude-haiku-5-5".into(),
            }]
        );
        c.router.timeout_estimator.model = TimeoutEstimatorModel::Nemotron35Lightning;
        assert!(matches!(
            timeout_estimator_steps(&c).as_slice(),
            [Step::Tier { tier: Tier::Local, models: Some(models) }]
                if models == &["nemotron-3.5-lightning:latest"]
        ));
    }

    #[test]
    fn timeout_classifier_prompt_only_includes_a_bounded_input_excerpt() {
        let c = cfg();
        let stage = &c.profiles[0].stages[0];
        let conv = conv(&"é".repeat(2000));
        let prompt = estimator_prompt(stage, &conv, Duration::from_secs(60));
        let excerpt = prompt.split("Input excerpt:\n").nth(1).unwrap();
        assert_eq!(excerpt.chars().count(), 1200);
        assert!(prompt.contains("Hard maximum: 60 seconds"));
    }
}
