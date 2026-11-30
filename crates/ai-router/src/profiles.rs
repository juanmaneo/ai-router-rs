#![deny(clippy::unwrap_used, clippy::expect_used)]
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
    ) || crate::code_rules::is_code_rule(text)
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
    conv: &mut Conversation,
    previous: &str,
    language: &str,
    is_last: bool,
) -> Conversation {
    if matches!(
        stage.prompt.as_str(),
        prompts::PASSTHROUGH | prompts::CITATION
    ) {
        return if is_last {
            std::mem::take(conv)
        } else {
            conv.clone()
        };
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
        c.tools = std::mem::take(&mut conv.tools);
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

fn done_line(begun: Instant) -> String {
    format!("  done in {}\n", fmt_secs(begun.elapsed()))
}

fn target_attribution(target: &Target) -> String {
    format!(
        "Provider: {}\nModel: {}\n",
        target.backend_label(),
        target.model()
    )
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
    let (ft, sm) = (Arc::clone(&final_target), Arc::clone(&summary));
    let stream = async_stream::stream! {
        let mut conv = conv;
        let mut params = params;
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
            let sconv = stage_conversation(&app.cfg, stage, &mut conv, &previous, lang_name, last);
            let mut stage_params = if last {
                std::mem::take(&mut params)
            } else {
                params.clone()
            };
            stage_params.temperature = stage.temperature.or(stage_params.temperature);
            let opts = CallOpts {
                params: stage_params,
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
                        let target = s.target;
                        *lock(&ft) = Some(target.clone());
                        yield Ok(s.first);
                        let mut rest = s.rest;
                        let mut finish = None;
                        let failure = loop {
                            match tokio::time::timeout_at(deadline, rest.next()).await {
                                Ok(Some(Ok(Event::Done(reason)))) => finish = Some(reason),
                                Ok(Some(Ok(event))) => yield Ok(event),
                                Ok(Some(Err(error))) => break Some(error),
                                Ok(None) => break None,
                                Err(_) => break Some(BackendError::Timeout(format!(
                                    "{label} timed out after {}s",
                                    stage_timeout.as_secs()
                                ))),
                            }
                        };
                        yield Ok(Event::Progress(done_line(begun)));
                        match failure {
                            Some(error) => yield Err(error),
                            None => {
                                yield Ok(Event::Progress(target_attribution(&target)));
                                yield Ok(Event::Done(finish.unwrap_or(FinishReason::Stop)));
                            }
                        }
                    }
                    Err(f) if stage.on_error == OnError::Skip && !previous.trim().is_empty() => {
                        yield Ok(Event::Progress(done_line(begun)));
                        lock(&sm).push(format!("{label}: unavailable; returning previous stage output ({f})"));
                        let target = previous_target.take();
                        let attribution = target.as_ref().map(target_attribution);
                        *lock(&ft) = target;
                        if let Some(attribution) = attribution {
                            yield Ok(Event::Progress(attribution));
                        }
                        yield Ok(Event::Progress("  unavailable; returning previous stage output\n".into()));
                        yield Ok(Event::Text(std::mem::take(&mut previous)));
                        yield Ok(Event::Done(FinishReason::Stop));
                    }
                    Err(f) => {
                        yield Ok(Event::Progress(done_line(begun)));
                        yield Err(BackendError::Stream(format!("{label} failed: {f}")));
                    }
                }
                break;
            }
            // intermediate stage: run to completion, keep the text
            let attempt = tokio::time::timeout(stage_timeout, async {
                let s = app.walk(stage_steps(stage, &app.cfg), &sconv, &opts).await.map_err(|f| BackendError::Stream(f.message()))?;
                let who = s.who();
                let target = s.target;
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
                    lock(&sm).push(note);
                    yield Ok(Event::Progress(done_line(begun)));
                    yield Ok(Event::Progress(target_attribution(&target)));
                    previous = text;
                    previous_target = Some(target);
                }
                Err(why) => {
                    yield Ok(Event::Progress(done_line(begun)));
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
#[path = "../tests/unit_profiles.rs"]
mod tests;
