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
          { "name": "auto:local", "display_name": "AI Router (LAN only)", "max_tokens": 32768,
            "capabilities": { "tools": true, "images": true, "parallel_tool_calls": true, "prompt_cache_key": false } },
          { "name": "auto:cloud", "display_name": "AI Router (cloud first)", "max_tokens": 200000,
            "capabilities": { "tools": true, "images": true, "parallel_tool_calls": true, "prompt_cache_key": false } },
          { "name": "profile/code", "display_name": "Code pipeline", "max_tokens": 32768,
            "capabilities": { "tools": true, "images": true, "parallel_tool_calls": true, "prompt_cache_key": false } }
        ]
      }
    }
  }
}
```

Choose **AI Router (auto)** from the model picker for implementation, **AI Router (cycle)** to rotate through `[global].cycling_models_order` one model per request, or **Code pipeline** to run the seven-stage `code` profile. To make `auto` the default for new agent threads, merge this optional setting too:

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
| `cycle` | Rotate the active auto-effort profile's model candidates. Each request starts at the next configured candidate and tries the remaining candidates once if needed; it stops only after a full circle fails. Disabled or unreachable providers are skipped for that request. |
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

Each entry requires `id`; `alias` is optional and `support_image` defaults to `false`. The provider prefix disambiguates identical aliases.

**Breaking migration:** replace each string in a provider's `models` list with an inline table, move its provider-level `aliases` mapping into `alias`, and set `support_image = true` for IDs previously in `image_models`. Remove the provider-level `aliases` and `image_models` fields: both fields and string model entries are rejected, with no backward compatibility. Existing tier and fallback schemas are unchanged.

Enabled providers' qualified aliases and configured models are listed by `/v1/models`. `[global].cycling_models_order` accepts `<provider>.<model-or-alias>` selectors; bare model IDs select OpenRouter models. It orders only the candidates in the active auto-effort profile; it does not add models excluded by that profile or by provider settings. Unlisted profile candidates follow profile stage order. Duplicate selectors weight which model starts successive requests without causing duplicate attempts in one request. A cycle request attempts each candidate at most once, wraps around, and stops only after a full circle fails. Disabled or unreachable providers are skipped for that request; model errors and timeouts advance to the next candidate. Failed models are eligible again when their turn returns, even before a circuit-breaker cooldown expires. Exhaustion reports that a full circle was completed and no candidate could serve the request. These rules are built in; no skip/fallback configuration flag is needed. For image requests, cloud providers use each model's `support_image` flag, while Ollama vision support is discovered per model.

Profiles in `config.example.toml`:

- **Auto effort:** `standard` uses Luna and Haiku; `extra` uses Opus and GPT-6 Sol; `max` uses Fable 5.1 and GPT-6 Astra. Each stage sets its provider thinking effort explicitly.
- **Code:** a seven-stage `codegen` pipeline combining local Ollama (`nemotron-3.5-lightning:latest`, `granite4.2:latest`, `lfm3:latest`, `gemma4:26b`) and cloud (`gemini-4-hydrogen`, `gpt-6-luna`, `claude-haiku-5-5`) stages.

`config.example.toml` enables Ollama, OpenRouter (`OPENROUTER_API_KEY`), OpenAI (`OPENAI_API_KEY`), Anthropic (`ANTHROPIC_API_KEY`), and Gemini (`GEMINI_API_KEY`), and configures cycle start order for the auto-effort profile candidates. When Ollama's `models` list is omitted, installed models are ranked by local size; the persistent catalog refreshes at `router.ollama_catalog_refresh_seconds` (daily by default), and the first eligible model is preloaded using `router.ollama_startup_keep_alive` (`30m` by default). A slow Ollama model times out after its provider's `first_event_timeout_seconds`; in cycle mode, a model timeout advances to the next candidate without suppressing other models on that provider.

Single-stage profiles put `provider`, `model`, and stage settings directly on `[[profiles]]`; multi-stage pipelines use `[[profiles.stages]]` and run in order, passing successful output forward. A stage's `provider` can name any `[[provider.definition]]`, including a custom provider or Ollama definition. Ollama stages use that definition's hosts, aliases, and settings, falling back to the local Ollama tier's hosts only when its provider hosts are omitted. A failed intermediate stage is reported and skipped; the next stage receives the last successful output. Only a failed final stage triggers fallback to auto, then cycle if auto fails. Every attempted stage reports `done in X.Ys`, including failures. Pipeline progress identifies each stage's model without duplicate provider/model footers. Only the final stage streams to the client. Anthropic stages can set `effort`; use `tools = false` when a stage must not call tools.

Auto effort is separate from a model's thinking effort. Auto and cycle requests use the `standard` profile first; repeated identical tool-call batches raise effort to `extra`, then `max`. A changed batch resets effort to `standard`. The profiles use, respectively, Luna and Haiku, Opus and GPT-6 Sol, then Fable 5.1 and GPT-6 Astra. Set each stage's provider thinking/reasoning level with its `effort` setting in `config.example.toml`; those values are taken from configuration in auto, cycle, and explicit profile runs. The profiles can also be selected explicitly with `profile/standard`, `profile/extra`, or `profile/max`.

In every mode (`auto`, `cycle`, profiles, pinned models), a request that produces code gets the coding rules embedded from `crates/ai-router/rules/` as system messages: the generic rules first, then the rules for the detected language. A request produces code when its last user message asks for code or coverage, or when the current turn already called a file-writing tool (`edit_file`, `write`, `apply_patch`, `str_replace`, ...). The language comes from the user message, then from the paths those tool calls touched.

## Routing behavior

- The built-in scorer chooses a minimum route tier without an extra model call. Candidates are ordered by provider priority; OpenRouter models follow the order in that provider definition's `models` list, and failures or output-limit truncations advance to the next configured candidate.
- Tool calls normally stay on the backend that created them for follow-up turns. Cycle mode instead advances on every request, including tool follow-ups and repeated tool loops, converting the pending exchange to text for the next model. Other modes also textualize the exchange when a backend failure forces a switch.
- `/v1/router/status` reports configured models, health, circuit breakers, and recent routing decisions. Non-streaming responses include final `x-ai-router-*` route headers. Streaming responses send headers immediately, so the initial backend and tier are `routing` and `pending`.

## Configuration and privacy

Start with `config.example.toml`, which demonstrates provider definitions, auto-effort profiles, cycle ordering, and a multi-stage profile. Provider definitions configure backends, credentials, model allowlists, and aliases. Profiles select a provider and model; `[global].deny_models` controls model eligibility and `[global].cycling_models_order` controls the cycle order of active auto-effort candidates.

- The router listens on `127.0.0.1:8787` by default. Set `[server].auth_token` before binding to a non-local interface; without it, requests are unauthenticated.
- Keep upstream keys out of shared config. Keys resolve in this order: `api_key` in config, `keys.<ENV_NAME>` in `~/.ai-router-rs/apikeys.toml`, then the environment variable.
- `[router].log_decisions` writes the last user message in clear text. Set it to `""` to disable logging.
- The optional disk cache stores responses in clear text. Set `[cache].path = ""` to use memory only.
- `[server].reasoning_field` is `"citation"` (a random citation per response), `"reasoning"` (backend reasoning), or `"none"` (hide both). Citation and reasoning output includes provider/model attribution when available.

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

`cargo test -p ai-router --test unit_router_safety` checks error handling through the public API: HTTP client construction returns typed errors with their original cause, and a tier without an endpoint is skipped without penalizing backend health. The TLS failure test uses the real rustls provider in an isolated process, not a production test hook.

Test coverage must stay at 100% for every source file, for lines, regions, and functions. Run `cargo xtask coverage` to check; a change that lowers coverage must add tests before it is merged.

If you want to contribute, we recommend using `ai-router-rs` to work on its own codebase.

## License

MIT; see [LICENSE](LICENSE).
