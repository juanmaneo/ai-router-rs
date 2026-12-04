#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Autocomplete for Zed edit predictions: `POST /v1/completions`. Zed renders
//! fill-in-the-middle markers into the prompt according
//! to its `prompt_format`; this module parses them back into (prefix, suffix)
//! so Ollama's own template for the model can arrange them.

use crate::backends::ollama::normalize_model;
use crate::backends::{BackendError, llama_cpp};
use crate::cache::Key;
use crate::config::CompletionConfig;
use crate::openai::FinishReason;
use crate::router::{App, strip_scheme};
use ai_router_shared::Tier;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::time::Duration;

/// Prefix and suffix surrounding a fill-in-the-middle hole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fim {
    /// Prompt text preceding the hole.
    pub prefix: String,
    /// Prompt text following the hole.
    pub suffix: String,
}

struct Format {
    prefix: &'static str,
    suffix: &'static str,
    /// Marker that follows the hole (absent for Codestral).
    middle: Option<&'static str>,
    /// Code Llama pads the markers with one space.
    padded: bool,
}

const FORMATS: &[Format] = &[
    // star_coder, and Mellum's training format as written by Zed's star_coder
    Format {
        prefix: "<fim_prefix>",
        suffix: "<fim_suffix>",
        middle: Some("<fim_middle>"),
        padded: false,
    },
    // qwen / code_gemma
    Format {
        prefix: "<|fim_prefix|>",
        suffix: "<|fim_suffix|>",
        middle: Some("<|fim_middle|>"),
        padded: false,
    },
    // code_llama
    Format {
        prefix: "<PRE>",
        suffix: "<SUF>",
        middle: Some("<MID>"),
        padded: true,
    },
    // deepseek_coder
    Format {
        prefix: "<｜fim▁begin｜>",
        suffix: "<｜fim▁hole｜>",
        middle: Some("<｜fim▁end｜>"),
        padded: false,
    },
    // codestral
    Format {
        prefix: "[PREFIX]",
        suffix: "[SUFFIX]",
        middle: None,
        padded: false,
    },
];

/// Splits a rendered FIM prompt into prefix and suffix. Handles both marker
/// orders (prefix-suffix-middle and suffix-prefix-middle). A prompt without
/// markers is all prefix.
#[must_use]
pub fn parse_fim(prompt: &str, suffix_field: Option<&str>) -> Fim {
    if let Some(s) = suffix_field {
        return Fim {
            prefix: prompt.to_owned(),
            suffix: s.to_owned(),
        };
    }
    for f in FORMATS {
        let (Some(p), Some(s)) = (prompt.find(f.prefix), prompt.find(f.suffix)) else {
            continue;
        };
        let mut marks = vec![p, s];
        // the middle marker only delimits the segment before it
        marks.extend(f.middle.and_then(|m| prompt.rfind(m)));
        return Fim {
            prefix: segment(prompt, &marks, p + f.prefix.len(), f.padded),
            suffix: segment(prompt, &marks, s + f.suffix.len(), f.padded),
        };
    }
    Fim {
        prefix: prompt.to_owned(),
        suffix: String::new(),
    }
}

/// The text from `begin` (just past a marker) to the next marker at or after it
/// (or the end of the prompt). `marks` are the byte positions of the markers.
fn segment(prompt: &str, marks: &[usize], begin: usize, padded: bool) -> String {
    let end = marks
        .iter()
        .copied()
        .filter(|e| *e >= begin)
        .min()
        .unwrap_or(prompt.len());
    let mut seg = &prompt[begin..end];
    if padded {
        seg = seg.strip_prefix(' ').unwrap_or(seg);
        seg = seg.strip_suffix(' ').unwrap_or(seg);
    }
    seg.to_owned()
}

/// Request fields accepted by the OpenAI-compatible completions endpoint.
#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    /// Requested model label; an empty value uses the configured completion model.
    #[serde(default)]
    pub model: String,
    /// Prompt text or an array of text fragments.
    #[serde(default)]
    pub prompt: Value,
    /// Explicit text after the fill-in-the-middle hole.
    #[serde(default)]
    pub suffix: Option<String>,
    /// Requested output limit, capped by configuration.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Requested sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Requested nucleus-sampling probability.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// One stop string or an array of stop strings.
    #[serde(default)]
    pub stop: Option<Value>,
    /// Whether the client requested streaming output.
    #[serde(default)]
    pub stream: bool,
}

impl CompletionRequest {
    /// Concatenates string prompt fragments, returning an empty string for other JSON shapes.
    pub fn prompt_text(&self) -> Cow<'_, str> {
        match &self.prompt {
            Value::String(s) => Cow::Borrowed(s),
            Value::Array(a) => Cow::Owned(a.iter().filter_map(Value::as_str).collect::<String>()),
            _ => Cow::Borrowed(""),
        }
    }

    fn stops(&self) -> Vec<&str> {
        match &self.stop {
            Some(Value::String(s)) => vec![s],
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
            _ => vec![],
        }
    }
}

/// Completion text and routing metadata returned by a backend or cache.
pub struct Completed {
    /// Generated completion text.
    pub text: String,
    /// Reason the backend stopped generating.
    pub finish: FinishReason,
    /// Who answered, as in `x-ai-router-backend` (`ollama@host`, `llama_cpp@host`).
    pub backend: String,
    /// `local`, `remote`, ... as in `x-ai-router-tier`.
    pub tier: String,
    /// Parsed prompt prefix and suffix used for generation.
    pub fim: Fim,
    /// Answered from the response cache; `backend` and `tier` are the ones that wrote it.
    pub cached: bool,
}

/// What the cache keeps of a completion.
#[derive(Deserialize, Serialize)]
struct Remembered {
    text: String,
    finish: FinishReason,
    backend: String,
    tier: String,
}

/// The sampling settings of one completion, after the config's defaults and caps.
struct Sampling<'a> {
    num_predict: u32,
    temperature: f32,
    top_p: Option<f32>,
    stops: Vec<&'a str>,
}

/// Why a candidate autocomplete backend could not answer.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum CompletionAttemptError {
    /// A backend call or model probe failed.
    #[error("{backend}: {source}")]
    Backend {
        /// Backend label used by the circuit breaker and response headers.
        backend: String,
        /// Original backend failure, including transport causes.
        source: BackendError,
    },
    /// The candidate's circuit breaker is still open.
    #[error("{backend}: circuit open for {}s", remaining.as_secs())]
    CircuitOpen {
        /// Backend label used by the circuit breaker.
        backend: String,
        /// Time until the backend can be tried again.
        remaining: Duration,
    },
    /// The host does not have the configured completion model.
    #[error("{backend}: {model} is not pulled")]
    ModelNotPulled {
        /// Backend label for the host that was probed.
        backend: String,
        /// Normalized model name.
        model: String,
    },
}

/// Ordered candidate failures. All causes remain available, even though the standard
/// error source chain can expose only the first backend failure.
#[derive(Debug, Clone)]
pub struct CompletionFailures(pub Vec<CompletionAttemptError>);

impl std::fmt::Display for CompletionFailures {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (index, error) in self.0.iter().enumerate() {
            if index != 0 {
                f.write_str("; ")?;
            }
            write!(f, "{error}")?;
        }
        Ok(())
    }
}

impl std::error::Error for CompletionFailures {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.iter().find_map(|error| match error {
            CompletionAttemptError::Backend { .. } => Some(error as &dyn std::error::Error),
            _ => None,
        })
    }
}

/// Why an autocomplete request could not be answered.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum CompletionError {
    /// No `[completion]` section is configured.
    #[error("autocomplete is not configured ([completion] in the config)")]
    NotConfigured,
    /// The completion tier or one of its fallback tiers has no `[tiers]` entry.
    #[error("completion tier `{}` is not configured", .0.as_str())]
    TierNotConfigured(Tier),
    /// Every candidate backend failed; one entry per backend that was tried.
    #[error("no autocomplete backend answered: {0}")]
    NoBackend(#[source] CompletionFailures),
}

impl CompletionError {
    /// HTTP status for the error: 404 when autocomplete is off, 503 otherwise.
    #[must_use]
    pub fn status(&self) -> u16 {
        match self {
            CompletionError::NotConfigured => 404,
            CompletionError::TierNotConfigured(_) | CompletionError::NoBackend(_) => 503,
        }
    }
}

/// The cache first, before any backend is looked at; then the configured tier and its
/// fallback tiers (never cloud), where the first host that answers wins. llama-server and
/// Ollama serve the same model, so they share cached answers. Empty answers are not stored.
///
/// # Errors
/// Returns a [`CompletionError`] when autocomplete is unconfigured, a tier is
/// unavailable, or no backend answers the request.
pub async fn complete(app: &App, req: &CompletionRequest) -> Result<Completed, CompletionError> {
    let Some(c) = &app.cfg.completion else {
        return Err(CompletionError::NotConfigured);
    };
    let fim = parse_fim(&req.prompt_text(), req.suffix.as_deref());
    let sampling = Sampling {
        num_predict: req.max_tokens.map_or(c.max_tokens, |m| m.min(c.max_tokens)),
        temperature: req.temperature.unwrap_or(c.temperature),
        top_p: req.top_p,
        stops: req.stops(),
    };
    let done = call(app, c, fim, &sampling).await?;
    if let Some(cache) = &app.cache
        && !done.cached
        && !done.text.is_empty()
    {
        let key = completion_key(c, &done.fim, &sampling, &done.backend);
        // The blocking task needs owned data; keep the answer available even if it fails.
        let r = Remembered {
            text: done.text.clone(),
            finish: done.finish,
            backend: done.backend.clone(),
            tier: done.tier.clone(),
        };
        cache.put_async(key, r).await;
    }
    Ok(done)
}

fn completion_key(c: &CompletionConfig, fim: &Fim, sampling: &Sampling<'_>, backend: &str) -> Key {
    Key::of(&json!([
        "fim-provider-model-v2",
        backend,
        c.model,
        fim.prefix,
        fim.suffix,
        sampling.num_predict,
        sampling.temperature,
        sampling.top_p,
        sampling.stops
    ]))
}

async fn cached_completion(app: &App, key: Key, fim: &Fim) -> Option<Completed> {
    let cache = app.cache.as_ref()?;
    let remembered = cache.get_async::<Remembered>(key).await?;
    Some(Completed {
        text: remembered.text,
        finish: remembered.finish,
        backend: remembered.backend,
        tier: remembered.tier,
        fim: fim.clone(),
        cached: true,
    })
}

async fn call(
    app: &App,
    c: &CompletionConfig,
    fim: Fim,
    s: &Sampling<'_>,
) -> Result<Completed, CompletionError> {
    let (num_predict, temperature, stops) = (s.num_predict, s.temperature, &s.stops);
    let timeout = Duration::from_secs(c.timeout_seconds);
    let mut options = Map::new();
    options.insert("num_gpu".into(), c.num_gpu.into());
    options.insert("num_predict".into(), num_predict.into());
    options.insert("temperature".into(), temperature.into());
    if let Some(p) = s.top_p {
        options.insert("top_p".into(), p.into());
    }
    if !stops.is_empty() {
        options.insert("stop".into(), json!(stops));
    }
    let mut errors = Vec::new();
    if let Some(url) = &c.llama_cpp_url {
        let backend = format!("llama_cpp@{}", strip_scheme(url));
        if let Some(hit) = cached_completion(app, completion_key(c, &fim, s, &backend), &fim).await
        {
            return Ok(hit);
        }
        if let Some(left) = app.health.open_for(&backend) {
            errors.push(CompletionAttemptError::CircuitOpen {
                backend,
                remaining: left,
            });
        } else {
            let mut llama = Map::new();
            llama.insert("n_predict".into(), num_predict.into());
            llama.insert("temperature".into(), temperature.into());
            if let Some(p) = s.top_p {
                llama.insert("top_p".into(), p.into());
            }
            if !stops.is_empty() {
                llama.insert("stop".into(), json!(stops));
            }
            let prompt = llama_cpp::fim_prompt(&fim.prefix, &fim.suffix);
            match app.llama_cpp(url).complete(&prompt, llama, timeout).await {
                Ok((text, finish)) => {
                    app.health.success(&backend);
                    return Ok(Completed {
                        text,
                        finish,
                        backend,
                        tier: Tier::Local.as_str().to_owned(),
                        fim,
                        cached: false,
                    });
                }
                Err(e) => {
                    app.health
                        .failure(&backend, &e, app.cfg.router.breaker_failures);
                    errors.push(CompletionAttemptError::Backend { backend, source: e });
                }
            }
        }
    }
    let model = normalize_model(&c.model);
    let tiers: Vec<Tier> = std::iter::once(c.tier)
        .chain(c.fallback_tiers.iter().copied())
        .collect();
    for tier in tiers {
        let Some(tc) = app.cfg.tier(tier) else {
            return Err(CompletionError::TierNotConfigured(tier));
        };
        for host in &tc.hosts {
            let key = format!("ollama@{}", strip_scheme(host));
            if let Some(hit) = cached_completion(app, completion_key(c, &fim, s, &key), &fim).await
            {
                return Ok(hit);
            }
            if let Some(left) = app.health.open_for(&key) {
                errors.push(CompletionAttemptError::CircuitOpen {
                    backend: key,
                    remaining: left,
                });
                continue;
            }
            match app.ollama_tags(host).await {
                Ok(tags) if tags.contains(&model) => {}
                Ok(_) => {
                    errors.push(CompletionAttemptError::ModelNotPulled {
                        backend: key,
                        model: model.clone(),
                    });
                    continue;
                }
                Err(e) => {
                    let error = e.into_unreachable();
                    app.health
                        .failure(&key, &error, app.cfg.router.breaker_failures);
                    errors.push(CompletionAttemptError::Backend {
                        backend: key,
                        source: error,
                    });
                    continue;
                }
            }
            let r = app
                .ollama(host)
                .generate_fim(
                    &model,
                    &fim.prefix,
                    &fim.suffix,
                    Value::Object(options.clone()),
                    Some(&c.keep_alive),
                    Duration::from_secs(c.timeout_seconds),
                )
                .await;
            match r {
                Ok((text, finish)) => {
                    app.health.success(&key);
                    return Ok(Completed {
                        text,
                        finish,
                        backend: key,
                        tier: tier.as_str().to_owned(),
                        fim,
                        cached: false,
                    });
                }
                Err(e) => {
                    app.health
                        .failure(&key, &e, app.cfg.router.breaker_failures);
                    errors.push(CompletionAttemptError::Backend {
                        backend: key,
                        source: e,
                    });
                }
            }
        }
    }
    Err(CompletionError::NoBackend(CompletionFailures(errors)))
}

/// Builds the OpenAI-compatible JSON response for a completed prompt.
#[must_use]
pub fn response_json(model: &str, done: &Completed) -> Value {
    let created = crate::health::now_unix();
    json!({
        "id": format!("cmpl-{}", uuid::Uuid::new_v4().simple()),
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "text": done.text, "logprobs": null, "finish_reason": done.finish.as_str()}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    })
}
