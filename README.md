[![CI](https://github.com/juanmaneo/ai-router-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/juanmaneo/ai-router-rs/actions/workflows/ci.yml)

# ai-router

An OpenAI-compatible API router for Zed and other clients. The example config uses GPT-6 Luna as its primary cloud model, with Claude Haiku 5.5 as fallback. It also includes task profiles, an explicit Plan model, and optional autocomplete.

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

If Zed asks for a provider key, it is a credential for the router—not an upstream API key. When `[server].auth_token` is unset, a placeholder is sufficient; otherwise enter the configured token. Keep upstream keys in the router, not Zed settings.

For edit predictions, Zed can use the router's `/v1/completions` endpoint with model `autocomplete`. Enable a local FIM model under `[completion]` in the config first.

## Models and profiles

| Model ID | Use |
|---|---|
| `auto` | Score the request and route through configured tiers; the example uses GPT-6 Luna, then Claude Haiku 5.5 if needed. |
| `auto:local` | Restrict routing to LAN tiers. |
| `auto:cloud` | Start at the cloud tier. |
| `profile/<name>` | Run a configured profile. |
| `local/<model>`, `remote/<model>` | Pin an Ollama model. |
| `<provider>.<model-or-alias>` | Pin a configured provider explicitly, e.g. `openai.luna`, `openrouter.luna`, or `anthropic.haiku`. |

Provider aliases are declared inside their `[[provider.definition]]` entry. The provider prefix is required, so the same alias can safely resolve to different model IDs on different providers. A provider's `models` list restricts its models; aliases must point to an allowed model. For example, `openai.luna` and `openrouter.luna` can both be selected explicitly without confusing the provider. For cloud providers, list exact capable model IDs under `image_models`; other models are skipped for image requests. Ollama image support is discovered per model from its `vision` capability.

Profiles in `config.example.toml`:

- **Code:** GPT-6 Luna followed by a Claude Haiku review for code-generation requests across languages.
- **Chat / Docs:** Claude Haiku for requests classified as chat or documentation.
- **Plan:** select `profile/plan` explicitly. Claude Opus 5.5 at high effort produces a plan only; this stage receives no tools. It is not selected by `auto`. After planning, switch back to `auto` to implement.
- **Audit:** `profile/audit` is an explicit Mistral (`mistral-code-latest`) profile for tests and security audits. It needs `MISTRAL_API_KEY`; on failure it moves to the configured OpenRouter models.
- **OpenRouter:** its `[[provider.definition]]` entry can be enabled with an ordered model list: `openrouter/free`, `~z-ai/glm-flash-latest`, `openai/gpt-6-luna`, `anthropic/claude-haiku-5.5`, `google/gemini-4-hydrogen`. Any failure advances to the next model; after the list, `auto` continues with other enabled providers. It needs `OPENROUTER_API_KEY`.
- **Ollama:** configure its host under `[[provider.definition]]`. If its `models` list is omitted, installed models are ranked smallest-first by their local Ollama size; a provider model list can narrow and explicitly order that set. The catalog snapshot and ranking persist under `~/.local/share/ai-router/ollama-models.json` (or `$XDG_DATA_HOME/ai-router/ollama-models.json`) and are refreshed at startup plus every `router.ollama_catalog_refresh_seconds` (default daily; `3600` is hourly, `0` is startup-only). A changed model name, digest, or size rebuilds the ranking. Startup refresh and preloading run in the background; only the first eligible model is warmed, using `router.ollama_startup_keep_alive` (default `30m`). `config.example.toml` includes an optional `local` tier snippet for offline/LAN requests; it inherits hosts from the provider definition.
- **Sonnet escalation:** `profile/sonnet-xhigh` is an explicit, one-stage Claude Sonnet 5.5 profile at xhigh effort. Use it only for a narrowly scoped part still unfinished after GPT-6 Luna and Haiku 5.5; then switch back to `auto` (GPT-6 Luna) for the remaining work and review. It is not an automatic fallback.

A single-stage profile puts `tier`, `model`, and other stage settings directly on `[[profiles]]`. Use `[[profiles.stages]]` only for multi-stage pipelines; those stages run in order, passing each successful result to the next, and only the final stage streams to the client. Profiles may use templates such as `draft`, `refine`, `plan`, or `docs`. Anthropic stages can set `effort`; set `tools = false` for stages that must not call tools.

## Routing behavior

- The built-in scorer chooses a minimum tier without an extra model call. Configured tiers and provider fallbacks are tried in order. A tier tries its models in listed order and advances after any failure; configured provider fallbacks are also attempted after any primary failure, including request rejections. The OpenRouter list advances after any failure.
- Tool calls stay on the backend that created them for follow-up turns. If a backend fails mid-tool exchange, the router converts the pending exchange to text before switching.
- `/v1/router/status` reports configured models, health, circuit breakers, and recent routing decisions. Responses include `x-ai-router-*` headers describing the route.

## Configuration and privacy

`config.example.toml` documents tiers, fallbacks, profiles, timeouts, caching, and decision logging. Every provider uses the same `[[provider.definition]]` format for its `name`, `enabled` flag, positive `priority`, backend, endpoint, credentials and optional model allowlist. `image_models` is an optional per-provider allowlist of models that accept images. Cloud endpoints default to text-only when the requested model is not listed. First-party OpenAI (`backend = "openai"`) and generic OpenAI-compatible endpoints (`backend = "openai_compat"`) are separate adapters. `[global]` holds the global `deny_models` list. The router listens on `127.0.0.1:8787` by default; set `[server].auth_token` before exposing it on another interface.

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
