[![CI](https://github.com/juanmaneo/ai-router-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/juanmaneo/ai-router-rs/actions/workflows/ci.yml)

# ai-router

An OpenAI-compatible API router for Zed and other clients. The example demonstrates provider-first routing, direct-provider profiles, and optional autocomplete.

## Quick start

```bash
cargo build --release
mkdir -p ~/.ai-router-rs
cp config.example.toml ~/.ai-router-rs/config.toml
$EDITOR ~/.ai-router-rs/config.toml
./target/release/ai-router --check
./target/release/ai-router
```

Set upstream keys in the router process environment, or in the host-local file `~/.ai-router-rs/apikeys.toml`:

```toml
[keys]
ANTHROPIC_API_KEY = "your-anthropic-key"
OPENAI_API_KEY = "your-openai-key"
```

Keep keys private. The host-local file overrides environment variables; explicit `api_key` values in the router config take precedence over both. A missing key skips that provider.

## Zed

Start the router, then merge this into your existing `~/.config/zed/settings.json` (use **zed: open settings** from the command palette). Keep a single top-level JSON object and merge existing `language_models` entries.

```json
{
  "language_models": {
    "openai_compatible": {
      "ai-router": {
        "api_url": "http://127.0.0.1:8787/v1",
        "available_models": [
          { "name": "auto", "display_name": "AI Router (auto)", "max_tokens": 200000,
            "capabilities": { "tools": true, "images": true, "parallel_tool_calls": true, "prompt_cache_key": false } },
          { "name": "auto:local", "display_name": "AI Router (LAN only)", "max_tokens": 32768,
            "capabilities": { "tools": true, "images": true, "parallel_tool_calls": true, "prompt_cache_key": false } },
          { "name": "profile/code", "display_name": "Code pipeline", "max_tokens": 32768,
            "capabilities": { "tools": true, "images": true, "parallel_tool_calls": true, "prompt_cache_key": false } },
          { "name": "profile/plan", "display_name": "Plan (Opus 5.5 high, text only)", "max_tokens": 32768,
            "capabilities": { "tools": false, "images": true, "parallel_tool_calls": false, "prompt_cache_key": false } },
          { "name": "profile/sonnet-xhigh", "display_name": "Sonnet 5.5 xhigh (escalation)", "max_tokens": 32768,
            "capabilities": { "tools": true, "images": true, "parallel_tool_calls": true, "prompt_cache_key": false } }
        ]
      }
    }
  }
}
```

Choose **AI Router (auto)** from the model picker for implementation. Choose **Plan** only when you want a plan and no edits. To make `auto` the default for new agent threads, merge this optional setting too:

```json
"agent": { "default_model": { "provider": "ai-router", "model": "auto" } }
```

To keep Zed's Thinking blocks expanded, add this under `agent` in `settings.json`:

```json
"thinking_display": "always_expanded"
```

This controls how Zed displays reasoning that a model returns; it does not make a model generate reasoning. Other display modes include `"auto"`, `"preview"`, and `"always_collapsed"`.

If Zed asks for a provider key, it is a credential for the router—not an upstream API key. When `[server].auth_token` is unset, a placeholder is sufficient; otherwise enter the configured token. Keep upstream keys in the router, not Zed settings.

For edit predictions, Zed can use the router's `/v1/completions` endpoint with model `autocomplete`. Enable a local FIM model under `[completion]` in the config first.

## Models and profiles

| Model ID | Use |
|---|---|
| `auto` | Score the request and try configured candidates from its minimum route tier. |
| `cycle` | Round-robin across providers; models are tried in order within each provider before moving on. Unreachable providers are skipped. |
| `auto:local` | Restrict routing to LAN candidates (Ollama providers and legacy LAN tiers). |
| `auto:cloud` | Start with configured cloud candidates. |
| `profile/<name>` | Run a configured profile. |
| `local/<model>`, `remote/<model>` | Pin an Ollama model through a legacy tier. |
| `<provider>.<model-or-alias>` | Pin a configured provider explicitly, e.g. `openai.luna`, `openrouter.luna`, or `anthropic.haiku`. |

Declare aliases and optional model allowlists inside each `[[provider.definition]]`; the provider prefix disambiguates identical aliases. Enabled providers' qualified aliases and configured models are listed by `/v1/models`. `[global].cycling_models_order` accepts `<provider>.<model-or-alias>` selectors; bare model IDs remain OpenRouter shorthand. The selector order determines provider and model fallback order, while duplicate selectors weight which provider starts successive requests. All configured models for a provider stay together in the fallback chain; a provider outage skips its remaining models. For image requests, cloud providers use their `image_models` allowlist, while Ollama vision support is discovered per model.

Profiles in `config.example.toml`:

- **Code:** OpenAI GPT-6 Luna followed by an Anthropic Haiku review for code-generation requests.
- **Chat / Docs:** Anthropic Haiku for requests classified as chat or documentation.
- **Plan:** select `profile/plan` explicitly. Anthropic Opus 5.5 at high effort produces a plan only and receives no tools; `auto` does not select it.
- **Audit:** `profile/audit` is an explicit Mistral profile. Enable Mistral and configure `MISTRAL_API_KEY` before using it; its fallback uses the configured OpenRouter models.
- **Sonnet escalation:** `profile/sonnet-xhigh` is an explicit Anthropic Sonnet 5.5 profile at xhigh effort, not an automatic fallback.

`config.example.toml` enables OpenRouter, which needs `OPENROUTER_API_KEY`, and disables Ollama by default; `config.cycle.example.toml` enables Ollama as a cycle provider. Enable Ollama in the main example for LAN routing. When its `models` list is omitted, installed models are ranked by local size; the persistent catalog refreshes at `router.ollama_catalog_refresh_seconds` (daily by default), and the first eligible model is preloaded using `router.ollama_startup_keep_alive` (`30m` by default). A slow Ollama model times out after its provider's `first_event_timeout_seconds` (30s by default, capped by `router.first_event_timeout_seconds`); in cycle mode, the remaining Ollama models are skipped after a timeout.

Single-stage profiles put `provider`, `model`, and other stage settings directly on `[[profiles]]`; multi-stage pipelines use `[[profiles.stages]]` and run in order, passing successful output forward. Only the final stage streams to the client. Anthropic stages can set `effort`; use `tools = false` for stages that must not call tools. `tier` remains accepted for legacy profile configs.

## Routing behavior

- The built-in scorer chooses a minimum route tier without an extra model call. Candidates are ordered by provider priority; OpenRouter models follow the order in that provider definition's `models` list, and failures advance to the next configured candidate. Legacy tier configs still try their listed models in order.
- Tool calls stay on the backend that created them for follow-up turns. If a backend fails mid-tool exchange, the router converts the pending exchange to text before switching.
- `/v1/router/status` reports configured models, health, circuit breakers, and recent routing decisions. Non-streaming responses include final `x-ai-router-*` route headers. Streaming responses send headers immediately, so the initial backend and tier are `routing` and `pending`.

## Configuration and privacy

`config.example.toml` shows provider definitions before profiles; profile stages select a provider and model directly, without legacy routing tiers or `[cloud]` fallback sections. Each `[[provider.definition]]` owns its enablement, priority, backend, endpoint, credentials, and optional model/image allowlists. First-party OpenAI (`backend = "openai"`) and OpenAI-compatible endpoints (`backend = "openai_compat"`) use separate adapters. Legacy `[[tiers]]` and `[cloud]` settings remain supported; `[completion]` still selects a tier. `[global]` holds the global `deny_models` list. The router listens on `127.0.0.1:8787` by default; set `[server].auth_token` before exposing it on another interface.

The decision log stores the last user message in clear text; set `log_decisions = ""` to disable it. The optional disk response cache stores answers in clear text; set its `path = ""` to keep the cache in memory only.

## Development

```bash
cargo fmt --check
cargo test -p ai-router --test e2e
cargo clippy --workspace --all-targets
```

The `router-model` crate provides `init`, `explain`, `review`, `fit`, and `eval` commands for the routing scorer. The `xtask` crate provides workspace CI and coverage commands.

## License

MIT; see [LICENSE](LICENSE).
