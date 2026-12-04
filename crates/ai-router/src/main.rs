//! `ai-router` binary: parses the command line, loads and validates the config,
//! then serves the OpenAI-compatible router until Ctrl-C.
#![deny(clippy::unwrap_used, clippy::expect_used)]

use ai_router::config::{self, BackendKind, Config};
use ai_router::server;
use ai_router::{info, warn};
use ai_router_shared::Tier;
use anyhow::{Context, Result};
use clap::Parser;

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
    #[arg(long, conflicts_with = "print_token")]
    check: bool,
    /// Print the derived bearer token for the configured auth secret and exit.
    #[arg(long)]
    print_token: bool,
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
    let ollama_provider = cfg.provider("ollama");
    let local_provider = ollama_provider.is_some_and(|provider| {
        provider.enabled && provider.backend == BackendKind::Ollama && !provider.hosts.is_empty()
    });
    if cfg.tier(Tier::Local).is_none() && !local_provider {
        let ollama_is_configured =
            ollama_provider.is_some_and(|provider| provider.backend == BackendKind::Ollama);
        if ollama_is_configured {
            warn!("Ollama provider is configured but disabled; local routing will skip its models");
        } else {
            warn!("no local Ollama provider or legacy `local` tier configured");
        }
    }
}

/// Ctrl-C stops the server. Open connections are allowed to finish first.
///
/// A Ctrl-C handler that cannot be installed stops the server the same way:
/// without one there is no clean way to stop later, so the server stops right
/// away and the handler's error is the logged reason.
async fn shutdown_signal() {
    let signal = tokio::signal::ctrl_c().await;
    let reason = signal
        .as_ref()
        .map_or_else(ToString::to_string, |&()| "Ctrl-C".to_owned());
    info!("shutting down ({reason})");
}

/// `model@provider`, or `model@tier` for a legacy stage. Validation rejects a
/// stage with neither, so the label never falls back to the bare model name.
fn profile_stage_label(stage: &config::StageConfig) -> String {
    let target = stage.provider.as_deref().or(stage.tier.map(Tier::as_str));
    format!("{}@{}", stage.model, target.unwrap_or("?"))
}

fn run(cli: Cli) -> Result<()> {
    let path = config_path(cli.config)?;
    let mut cfg = Config::load(&path).with_context(|| format!("loading {}", path.display()))?;
    config::validate_api_keys_file()?;
    if let Some(listen) = cli.listen {
        cfg.server.listen = listen;
        cfg.validate()?;
    }
    let auth_keys = cfg.resolve_auth_keys()?;
    if cli.print_token {
        match auth_keys.as_ref() {
            Some(keys) => println!("{}", keys.bearer_token()),
            None => anyhow::bail!("--print-token requires [server].auth_secret_env"),
        }
        return Ok(());
    }
    info!("config: {}", path.display());
    summary(&cfg);
    if cli.check {
        println!("config OK: {}", path.display());
        return Ok(());
    }
    // Runtime construction only fails on OS resource exhaustion, which a test cannot provoke.
    tokio::runtime::Runtime::new()
        .context("starting async runtime")
        .and_then(|runtime| {
            runtime
                .block_on(server::run(cfg, shutdown_signal()))
                .map_err(anyhow::Error::from)
        })
}

fn main() -> Result<()> {
    let filter = match std::env::var("RUST_LOG") {
        Ok(directives) => match tracing_subscriber::EnvFilter::try_new(directives) {
            Ok(configured) => configured,
            Err(error) => {
                eprintln!("invalid RUST_LOG ({error}); using ai_router=info");
                "ai_router=info".into()
            }
        },
        Err(std::env::VarError::NotPresent) => "ai_router=info".into(),
        Err(error) => {
            eprintln!("cannot read RUST_LOG ({error}); using ai_router=info");
            "ai_router=info".into()
        }
    };
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    run(cli)
}
