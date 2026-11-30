//! `ai-router` binary: parses the command line, loads and validates the config,
//! then serves the OpenAI-compatible router until Ctrl-C.
#![deny(clippy::unwrap_used, clippy::expect_used)]

use ai_router::config::{self, BackendKind, Config};
use ai_router::server;
use ai_router::{info, warn};
use anyhow::{Context, Result};
use clap::Parser;
use router_shared::Tier;
use std::borrow::Cow;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    version,
    about = "OpenAI-compatible AI router with provider-first routing and legacy tier support"
)]
struct Cli {
    /// Path to config.toml. Default: $AI_ROUTER_CONFIG, then
    /// ~/.ai-router-rs/config.toml, $XDG_CONFIG_HOME/ai-router/config.toml,
    /// ~/.config/ai-router/config.toml, ./config.toml
    #[arg(short, long)]
    config: Option<PathBuf>,
    /// Override [server].listen, e.g. 0.0.0.0:8787
    #[arg(short, long)]
    listen: Option<String>,
    /// Validate the config, print a summary and exit.
    #[arg(long)]
    check: bool,
}

fn config_path(config: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(path) = config {
        return Ok(path);
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("AI_ROUTER_CONFIG") {
        candidates.push(p.into());
    }
    if let Some(h) = std::env::var_os("HOME") {
        candidates.push(PathBuf::from(h).join(".ai-router-rs/config.toml"));
    }
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME") {
        candidates.push(PathBuf::from(x).join("ai-router/config.toml"));
    }
    if let Some(h) = std::env::var_os("HOME") {
        candidates.push(PathBuf::from(h).join(".config/ai-router/config.toml"));
    }
    candidates.push(PathBuf::from("config.toml"));
    if let Some(index) = candidates.iter().position(|path| path.is_file()) {
        return Ok(candidates.swap_remove(index));
    }
    Err(anyhow::anyhow!(
        "no config file found (looked in: {}). Copy config.example.toml to one of them or pass --config",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

fn summary(cfg: &Config) {
    for t in &cfg.tiers {
        match t.backend {
            BackendKind::Ollama => {
                info!(
                    "tier {}: ollama {:?} models {:?} num_ctx {:?}",
                    t.name, t.hosts, t.models, t.num_ctx
                )
            }
            BackendKind::Openai
            | BackendKind::OpenaiCompat
            | BackendKind::Anthropic
            | BackendKind::Gemini
            | BackendKind::Mistral => {
                let key = config::resolve_secret(t.api_key.as_deref(), t.api_key_env.as_deref())
                    .is_some();
                info!(
                    "tier {}: {} {} models {:?} (API key: {})",
                    t.name,
                    t.backend.as_str(),
                    t.base_url.as_deref().unwrap_or("?"),
                    t.models,
                    if key {
                        "set"
                    } else {
                        "MISSING, tier will be skipped"
                    }
                );
            }
        }
    }
    if let Some(f) = cfg.cloud.as_ref().and_then(|c| c.openai_fallback.as_ref()) {
        let key = config::resolve_secret(f.api_key.as_deref(), f.api_key_env.as_deref()).is_some();
        info!(
            "openai fallback: {} models {:?} (API key: {})",
            f.base_url,
            f.models,
            if key { "set" } else { "MISSING" }
        );
    }
    if let Some(q) = cfg.cloud.as_ref().and_then(|c| c.quota_fallback.as_ref()) {
        let key = config::resolve_secret(q.api_key.as_deref(), q.api_key_env.as_deref()).is_some();
        info!(
            "fallback: {} {} models {:?} (API key: {})",
            q.backend.as_str(),
            q.base_url,
            q.models,
            if key { "set" } else { "MISSING" }
        );
    }
    for p in &cfg.profiles {
        let chain =
            p.stages
                .iter()
                .map(profile_stage_label)
                .fold(String::new(), |mut chain, label| {
                    if !chain.is_empty() {
                        chain.push_str(" -> ");
                    }
                    chain.push_str(&label);
                    chain
                });
        info!(
            "profile {}: languages {:?} tasks {:?} stages {}",
            p.name, p.languages, p.tasks, chain
        );
    }
    if let Some(c) = &cfg.completion {
        info!(
            "autocomplete: {} on {} (+{:?})",
            c.model, c.tier, c.fallback_tiers
        );
    }
    let local_provider = cfg.provider("ollama").is_some_and(|provider| {
        provider.enabled && provider.backend == BackendKind::Ollama && !provider.hosts.is_empty()
    });
    if cfg.tier(Tier::Local).is_none() && !local_provider {
        warn!("no local Ollama provider or legacy `local` tier configured");
    }
}

/// Ctrl-C stops the server. Open connections are allowed to finish first.
async fn shutdown_signal() {
    report_shutdown(tokio::signal::ctrl_c().await);
}

/// Without a Ctrl-C handler the server cannot wait for the signal, so it stops
/// right away rather than running without a way to shut it down cleanly.
fn report_shutdown(signal: std::io::Result<()>) {
    match signal {
        Ok(()) => info!("shutting down"),
        Err(error) => warn!("cannot listen for Ctrl-C ({error}); shutting down"),
    }
}

fn profile_stage_label(stage: &config::StageConfig) -> Cow<'_, str> {
    match (stage.provider.as_deref(), stage.tier) {
        (Some(provider), _) => Cow::Owned(format!("{}@{provider}", stage.model)),
        (None, Some(tier)) => Cow::Owned(format!("{}@{}", stage.model, tier)),
        (None, None) => Cow::Borrowed(&stage.model),
    }
}

fn validate_api_keys_result(result: std::result::Result<(), config::ConfigError>) -> Result<()> {
    result?;
    Ok(())
}

async fn run(
    cli: Cli,
    validate_api_keys: impl FnOnce() -> std::result::Result<(), config::ConfigError>,
) -> Result<()> {
    let path = config_path(cli.config)?;
    let mut cfg = Config::load(&path).with_context(|| format!("loading {}", path.display()))?;
    validate_api_keys_result(validate_api_keys())?;
    if let Some(listen) = cli.listen {
        cfg.server.listen = listen;
        cfg.validate()?;
    }
    info!("config: {}", path.display());
    summary(&cfg);
    if cli.check {
        println!("config OK: {}", path.display());
        return Ok(());
    }
    server::run(cfg, shutdown_signal()).await?;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            // An unset or malformed RUST_LOG is not fatal: use the documented default.
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "ai_router=info".into()),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    run(cli, config::validate_api_keys_file).await
}

#[cfg(test)]
mod tests {
    // Test setup failures should abort the test with a message, which is what
    // `expect` does.
    #![allow(clippy::expect_used)]

    use super::*;

    #[test]
    fn profile_stage_labels_cover_provider_tier_and_unqualified_stages() {
        let mut stage = config::StageConfig {
            name: "stage".into(),
            tier: None,
            model: "model-x".into(),
            prompt: String::new(),
            input: config::InputMode::default(),
            tools: true,
            effort: None,
            temperature: None,
            num_ctx: None,
            keep_alive: None,
            timeout_seconds: 1,
            provider: None,
            guard: None,
        };
        assert_eq!(profile_stage_label(&stage), "model-x");
        stage.tier = Some(Tier::Local);
        assert_eq!(profile_stage_label(&stage), "model-x@local");
        stage.provider = Some("anthropic".into());
        assert_eq!(profile_stage_label(&stage), "model-x@anthropic");
    }

    #[test]
    fn api_key_validation_errors_propagate() {
        let error = config::ConfigError::Invalid("bad key file".into());
        assert!(validate_api_keys_result(Err(error)).is_err());
        assert!(validate_api_keys_result(Ok(())).is_ok());
    }

    #[tokio::test]
    async fn run_propagates_api_key_validation_errors() {
        let cli = Cli {
            config: Some(
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../config.example.toml"),
            ),
            listen: None,
            check: true,
        };
        let error = run(cli, || Err(config::ConfigError::Invalid("bad key".into()))).await;
        assert!(error.is_err());
    }

    #[test]
    fn shutdown_is_reported_whether_or_not_the_signal_handler_works() {
        report_shutdown(Ok(()));
        report_shutdown(Err(std::io::Error::other("no signal handler")));
    }

    #[test]
    fn summary_formats_profiles_with_languages_tasks_and_stage_chains() {
        let config = config::Config::from_toml_str(include_str!("../../../config.example.toml"))
            .expect("example config is valid");
        summary(&config);
    }
}
