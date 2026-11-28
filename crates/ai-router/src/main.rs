#![deny(clippy::unwrap_used, clippy::expect_used)]

use ai_router::config::{self, BackendKind, Config};
use ai_router::server;
use ai_router::{info, warn};
use anyhow::{Context, Result};
use clap::Parser;
use router_shared::Tier;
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

fn config_path(cli: &Cli) -> Result<PathBuf> {
    if let Some(p) = &cli.config {
        return Ok(p.clone());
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
    candidates
        .iter()
        .find(|p| p.is_file())
        .cloned()
        .with_context(|| {
            format!(
                "no config file found (looked in: {}). Copy config.example.toml to one of them or pass --config",
                candidates.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
            )
        })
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
        let chain: Vec<String> = p
            .stages
            .iter()
            .map(|s| match (s.provider, s.tier) {
                (Some(provider), _) => format!("{}@{}", s.model, provider.as_str()),
                (None, Some(tier)) => format!("{}@{}", s.model, tier),
                (None, None) => s.model.clone(),
            })
            .collect();
        info!(
            "profile {}: languages {:?} tasks {:?} stages {}",
            p.name,
            p.languages,
            p.tasks,
            chain.join(" -> ")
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
    let _ = tokio::signal::ctrl_c().await;
    info!("shutting down");
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "ai_router=info".into()),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let path = config_path(&cli)?;
    let mut cfg = Config::load(&path).with_context(|| format!("loading {}", path.display()))?;
    config::validate_api_keys_file()?;
    if let Some(l) = &cli.listen {
        cfg.server.listen = l.clone();
        cfg.validate()?;
    }
    info!("config: {}", path.display());
    summary(&cfg);
    if cli.check {
        println!("config OK: {}", path.display());
        return Ok(());
    }
    server::run(cfg, shutdown_signal()).await
}
