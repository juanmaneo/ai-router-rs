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
GEMINI_API_KEY = "your-gemini-key"
OPENROUTER_API_KEY = "your-openrouter-key"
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
          { "name": "cycle", "display_name": "AI Router (cycle)", "max_tokens": 200000,
            "capabilities": { "tools": true, "images": true, "parallel_tool_calls": true, "prompt_cache_key": false } },
          { "name": "profile/code", "display_name": "AI Router (code pipeline)", "max_tokens": 200000,
            "capabilities": { "tools": true, "images": true, "parallel_tool_calls": true, "prompt_cache_key": false } }
        ]
      }
    }
  }
}
```

Choose **AI Router (auto)** from the model picker for implementation, **AI Router (cycle)** to rotate through `[global].cycling_models_order` one model per request, or **Code pipeline** to run the three-stage `code` profile.

To keep Zed's Thinking blocks expanded (if you want to see citation without click interraction), add this under `agent` in `settings.json`:

```json
"thinking_display": "always_expanded"
```

This controls how Zed displays reasoning that a model returns; it does not make a model generate reasoning. Other display modes include `"auto"`, `"preview"`, and `"always_collapsed"`.

If Zed asks for a provider key, it is a credential for the router—not an upstream API key. Use a placeholder when auth is unset; otherwise use the derived token from `ai-router --print-token`. Keep upstream keys in the router, not Zed settings.

For edit predictions, Zed can use the router's `/v1/completions` endpoint with model `autocomplete`. Enable a local FIM model under `[completion]` in the config first.

## Models and profiles

| Model ID | Use |
|---|---|
| `auto` | Try candidates in the active effort profile by provider priority; repeated identical tool-call batches can escalate effort. |
| `cycle` | Treat `[global].cycling_models_order` as a ring: each request, including tool-result follow-ups, starts after the model that served the previous request and wraps at the end. Models on disabled providers are skipped; a failing model is shown as a progress line and the next one is tried. An empty order uses the active effort profile. |
| `auto:local` | Restrict routing to LAN candidates, such as Ollama. |
| `auto:cloud` | Start with configured cloud candidates. |
| `profile/<name>` | Run a configured profile. |
| `local/<model>`, `remote/<model>` | Force routing through the local or remote route. |
| `<provider>.<model-or-alias>` | Pin a configured provider explicitly, e.g. `openai.luna`, `openrouter.luna`, or `anthropic.haiku`. |

Declare optional model allowlists inside each `[[provider.definition]]` using inline tables:

```toml
models = [
    { id = "gpt-6-luna", alias = "luna", support_image = true },
    { id = "text-only-model" },
]
```

Each entry requires `id`; `alias` is optional and `support_image` defaults to `false`. The provider prefix disambiguates identical aliases. A profile stage names its `provider`, so its `model` may be that provider's alias (`model = "sol"`).

Profiles in `config.example.toml`:

- **Auto effort:** `standard` runs Gemini Hydrogen, Luna, Haiku; `medium` runs Neon, Terra, Sonnet; `extra` runs Argon, Sol, Terra; `max` runs Carbon, Sol. Each stage sets its provider thinking effort explicitly.
- **Code:** a three-stage `codegen` pipeline runs Gemini Hydrogen, then Luna, then Haiku.

Pipeline stages run in order. Failed intermediate stages are skipped; only a failed final stage triggers fallback to `auto`, then `cycle`. Only the final stage streams. A stage's `alternate_providers` list runs the same model on those providers, in order, when the primary is disabled or fails.

Auto effort is separate from model thinking effort. When `[router.timeout_estimator]` is enabled (off by default), its models (`model`, then each of `alternate_models` in order) pick the starting level for `auto` and `cycle`; otherwise they start at `standard`. Each repeat of an identical tool-call batch raises the level by one, up to `max`.

In any mode, code-producing requests receive the generic and detected-language rules from `crates/ai-router/rules/` as system messages.

## Routing behavior

- `auto` tries candidates by provider priority; failures and truncations advance to the next.
- `cycle` gives each prompt one ring slot: a new prompt advances the ring once, and its tool follow-ups reuse that model. A failing model falls forward to the next candidate; the ring wraps at the end of the list.
- `/v1/router/status` reports model health and routing decisions.
- Every answer ends with a `Time:` line, then a `Cost:` estimate of every model call, estimators included. Prices come from the OpenAI, Anthropic and Gemini pricing pages and the OpenRouter model list, fetched at startup and every `[pricing].refresh_seconds` (daily; `0` = startup only). An empty `[pricing].*_url` disables that source; its models then show as `unknown`. Local models cost `$0`.

## Configuration and privacy

- Non-loopback listeners require `[server].auth_secret_env`; `/health` remains public. Use TLS or a trusted proxy for remote access.
- Put the master secret under `keys.AI_ROUTER_AUTH_SECRET` in `~/.ai-router-rs/apikeys.toml` and set `[server].auth_secret_env = "AI_ROUTER_AUTH_SECRET"`. Generate it with `openssl rand -hex 32`.
- Run `ai-router --config ~/.ai-router-rs/config.toml --print-token` for the client bearer token. It is a secret credential, not an asymmetric public key.
- Storage encryption is disabled by default; set `[server].encrypt_storage = true` (with `auth_secret_env`) to encrypt decision logs and disk-cache values. An existing log with plaintext records, or records sealed under another secret, is left untouched and startup refuses to append to it. Set `log_decisions = ""` to disable logging and `[cache].path = ""` for memory-only caching.
- Response-cache entries are isolated by provider, endpoint, model, and request settings; fallback answers stay with the backend that produced them.
- `[server].reasoning_field` selects `citation`, `reasoning`, or `none`.

## Development

Run the same checks used by CI:

```bash
cargo xtask ci
cargo xtask security
```

To run these checks automatically before pushing, enable the repository hook once per clone:

```bash
git config core.hooksPath .githooks
```

The `router-model` crate provides `init`, `explain`, `review`, `fit`, and `eval` commands for the routing scorer.

`cargo test -p ai-router --test integration unit_router_safety::` checks error handling through the public API: HTTP client construction returns typed errors with their original cause, and a tier without an endpoint is skipped without penalizing backend health. The TLS failure test uses the real rustls provider in an isolated process, not a production test hook.

Test coverage must stay at 100% for every source file, for lines, regions, and functions. Run `cargo xtask coverage` to check; a change that lowers coverage must add tests before it is merged.

If you want to contribute, I recommend using `ai-router-rs` to work on its own codebase.

## License

MIT; see [LICENSE](LICENSE).
