//! Autocomplete for Zed edit predictions: `POST /v1/completions`. Zed renders
//! fill-in-the-middle markers into the prompt according
//! to its `prompt_format`; this module parses them back into (prefix, suffix)
//! so Ollama's own template for the model can arrange them.

use crate::backends::BackendError;
use crate::backends::llama_cpp;
use crate::backends::ollama::normalize_model;
use crate::cache::Key;
use crate::config::CompletionConfig;
use crate::openai::FinishReason;
use crate::router::{App, Target, strip_scheme};
use router_shared::Tier;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fim {
    pub prefix: String,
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
        let mut marks = vec![(p, f.prefix.len(), true), (s, f.suffix.len(), false)];
        if let Some(m) = f
            .middle
            .and_then(|m| prompt.rfind(m).map(|i| (i, m.len(), false)))
        {
            // the middle marker only delimits the segment before it
            marks.push((m.0, m.1, false));
        }
        marks.sort_by_key(|m| m.0);
        return Fim {
            prefix: segment(prompt, &marks, p, f.padded),
            suffix: segment(prompt, &marks, s, f.padded),
        };
    }
    Fim {
        prefix: prompt.to_owned(),
        suffix: String::new(),
    }
}

/// The text between `start_pos`'s marker and the next marker (or the end of the
/// prompt). A `start_pos` that is not a marker yields an empty segment.
fn segment(prompt: &str, marks: &[(usize, usize, bool)], start_pos: usize, padded: bool) -> String {
    let Some(&(pos, len, _)) = marks.iter().find(|m| m.0 == start_pos) else {
        return String::new();
    };
    let begin = pos + len;
    let end = marks
        .iter()
        .map(|m| m.0)
        .filter(|e| *e > pos)
        .min()
        .unwrap_or(prompt.len());
    let mut seg = &prompt[begin..end];
    if padded {
        seg = seg.strip_prefix(' ').unwrap_or(seg);
        seg = seg.strip_suffix(' ').unwrap_or(seg);
    }
    seg.to_owned()
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub prompt: Value,
    #[serde(default)]
    pub suffix: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub stream: bool,
}

impl CompletionRequest {
    pub fn prompt_text(&self) -> String {
        match &self.prompt {
            Value::String(s) => s.clone(),
            Value::Array(a) => a
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join(""),
            _ => String::new(),
        }
    }

    fn stops(&self) -> Vec<String> {
        match &self.stop {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(a)) => a
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect(),
            _ => vec![],
        }
    }
}

pub struct Completed {
    pub text: String,
    pub finish: FinishReason,
    /// Who answered, as in `x-ai-router-backend` (`ollama@host`, `llama_cpp@host`).
    pub backend: String,
    /// `local`, `remote`, ... as in `x-ai-router-tier`.
    pub tier: String,
    pub fim: Fim,
    /// Answered from the response cache; `backend` and `tier` are the ones that wrote it.
    pub cached: bool,
}

/// What the cache keeps of a completion.
#[derive(Serialize, Deserialize)]
struct Remembered {
    text: String,
    finish: FinishReason,
    backend: String,
    tier: String,
}

/// The sampling settings of one completion, after the config's defaults and caps.
struct Sampling {
    num_predict: u32,
    temperature: f32,
    top_p: Option<f32>,
    stops: Vec<String>,
}

/// The cache first, before any backend is looked at; then the configured tier and its
/// fallback tiers (never cloud), where the first host that answers wins. llama-server and
/// Ollama serve the same model, so they share cached answers. Empty answers are not stored.
pub async fn complete(app: &App, req: &CompletionRequest) -> Result<Completed, (u16, String)> {
    let Some(c) = &app.cfg.completion else {
        return Err((
            404,
            "autocomplete is not configured ([completion] in the config)".into(),
        ));
    };
    let fim = parse_fim(&req.prompt_text(), req.suffix.as_deref());
    let sampling = Sampling {
        // the request's limit, capped by the configured `max_tokens`
        num_predict: req.max_tokens.map_or(c.max_tokens, |m| m.min(c.max_tokens)),
        temperature: req.temperature.unwrap_or(c.temperature),
        top_p: req.top_p,
        stops: req.stops(),
    };
    let cache = app.cache.as_ref().map(|k| {
        let s = &sampling;
        let material = json!([
            "fim",
            c.model,
            fim.prefix,
            fim.suffix,
            s.num_predict,
            s.temperature,
            s.top_p,
            s.stops
        ]);
        (k, Key::of(&material))
    });
    if let Some(r) = cache.and_then(|(k, key)| k.get::<Remembered>(key)) {
        return Ok(Completed {
            text: r.text,
            finish: r.finish,
            backend: r.backend,
            tier: r.tier,
            fim,
            cached: true,
        });
    }
    let done = call(app, c, fim, &sampling).await?;
    if let Some((k, key)) = cache
        && !done.text.is_empty()
    {
        let r = Remembered {
            text: done.text.clone(),
            finish: done.finish,
            backend: done.backend.clone(),
            tier: done.tier.clone(),
        };
        k.put(key, &r);
    }
    Ok(done)
}

async fn call(
    app: &App,
    c: &CompletionConfig,
    fim: Fim,
    s: &Sampling,
) -> Result<Completed, (u16, String)> {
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
    let mut errors: Vec<String> = Vec::new();
    if let Some(url) = &c.llama_cpp_url {
        let backend = format!("llama_cpp@{}", strip_scheme(url));
        if let Some(left) = app.health.open_for(&backend) {
            errors.push(format!("{backend}: circuit open for {}s", left.as_secs()));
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
                    errors.push(format!("{backend}: {e}"));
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
            return Err((
                503,
                format!("completion tier `{}` is not configured", tier.as_str()),
            ));
        };
        for host in &tc.hosts {
            let target = Target::Ollama {
                tier,
                host: host.clone(),
                model: model.clone(),
            };
            let key = target.breaker_key();
            if let Some(left) = app.health.open_for(&key) {
                errors.push(format!("{key}: circuit open for {}s", left.as_secs()));
                continue;
            }
            match app.ollama_tags(host).await {
                Ok(tags) if tags.contains(&model) => {}
                Ok(_) => {
                    errors.push(format!("{key}: {model} is not pulled"));
                    continue;
                }
                Err(e) => {
                    app.health.failure(
                        &key,
                        &BackendError::Unreachable(e.clone()),
                        app.cfg.router.breaker_failures,
                    );
                    errors.push(format!("{key}: {e}"));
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
                    errors.push(format!("{key}: {e}"));
                }
            }
        }
    }
    Err((
        503,
        format!("no autocomplete backend answered: {}", errors.join("; ")),
    ))
}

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

#[cfg(test)]
mod tests {
    use super::*;

    fn fim(p: &str, s: &str) -> Fim {
        Fim {
            prefix: p.into(),
            suffix: s.into(),
        }
    }

    #[test]
    fn star_coder_format() {
        let p = "<fim_prefix>fn main() {\n    let x = <fim_suffix>;\n}<fim_middle>";
        assert_eq!(parse_fim(p, None), fim("fn main() {\n    let x = ", ";\n}"));
    }

    #[test]
    fn qwen_and_codegemma_format() {
        let p = "<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>";
        assert_eq!(parse_fim(p, None), fim("a", "b"));
    }

    #[test]
    fn mellum_order_suffix_first() {
        let p = "<fim_suffix>tail<fim_prefix>head<fim_middle>";
        assert_eq!(parse_fim(p, None), fim("head", "tail"));
    }

    #[test]
    fn code_llama_padding_is_stripped() {
        assert_eq!(
            parse_fim("<PRE> head <SUF> tail <MID>", None),
            fim("head", "tail")
        );
    }

    #[test]
    fn deepseek_format() {
        let p = "<｜fim▁begin｜>head<｜fim▁hole｜>tail<｜fim▁end｜>";
        assert_eq!(parse_fim(p, None), fim("head", "tail"));
    }

    #[test]
    fn codestral_format_has_suffix_first() {
        assert_eq!(
            parse_fim("[SUFFIX]tail[PREFIX]head", None),
            fim("head", "tail")
        );
    }

    #[test]
    fn no_markers_is_all_prefix_and_suffix_field_wins() {
        assert_eq!(parse_fim("just text", None), fim("just text", ""));
        assert_eq!(parse_fim("pre", Some("post")), fim("pre", "post"));
    }

    #[test]
    fn code_that_mentions_markers_in_the_middle_of_the_prefix_still_splits_once() {
        // a literal marker inside the *prefix text* is indistinguishable; we only
        // promise a deterministic split at the first marker of each kind
        let p = "<fim_prefix>let s = \"x\";<fim_suffix>\n<fim_middle>";
        let f = parse_fim(p, None);
        assert_eq!(f.prefix, "let s = \"x\";");
        assert_eq!(f.suffix, "\n");
    }

    #[test]
    fn request_prompt_can_be_an_array_and_stops_parse() {
        let r: CompletionRequest = serde_json::from_value(
            json!({"model": "autocomplete", "prompt": ["a", "b"], "stop": ["x"], "max_tokens": 5}),
        )
        .unwrap();
        assert_eq!(r.prompt_text(), "ab");
        assert_eq!(r.stops(), ["x"]);
    }

    #[test]
    fn a_segment_start_that_is_not_a_marker_is_empty() {
        // parse_fim only asks for the two marker positions it found, so this
        // branch is defensive; the helper is what makes it reachable.
        assert_eq!(segment("abc", &[], 0, false), "");
        assert_eq!(segment("abc", &[(0, 1, true)], 9, true), "");
        // and the normal path still takes the text up to the next marker
        assert_eq!(
            segment("aXbY", &[(0, 1, true), (2, 1, false)], 0, false),
            "X"
        );
        assert_eq!(
            segment("aXbY", &[(0, 1, true), (2, 1, false)], 2, false),
            "Y"
        );
        assert_eq!(
            segment(" a b ", &[(0, 1, true), (4, 1, false)], 0, true),
            "a b"
        );
    }
}
