[![CI](https://github.com/juanmaneo/ai-router-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/juanmaneo/ai-router-rs/actions/workflows/ci.yml)

# ai-router

An OpenAI-compatible API router for Zed and other clients, with configurable routing across local and cloud models.

## Install

Prebuilt binaries are attached to each GitHub release from v0.1.2 onward (`v*` tag) for Linux (x86_64, aarch64), macOS (universal, Intel and Apple Silicon) and Windows (x86_64). With [`cargo-binstall`](https://github.com/cargo-bins/cargo-binstall), install them without compiling:

```bash
cargo binstall ai-router-rs
```

Or build from crates.io:

```bash
cargo install --locked ai-router-rs
```

Both install the `ai-router` executable. Make sure `~/.cargo/bin` is on your `PATH`.

### Universal executable

`ai-router-rs-universal.com` is a single file that runs on Linux (x86_64, aarch64), FreeBSD (x86_64, aarch64), macOS (universal, Intel and Apple Silicon) and Windows 11+ (x86_64, arm64/aarch64). It is built with [unibin](https://github.com/juanmaneo/unibin).

On Linux, FreeBSD and macOS, run it through `sh`:

```sh
sh ai-router-rs-universal.com
```

On Windows, run it like any executable.

The `.com` file is also a zip archive containing all platform binaries. To inspect or extract them, copy it to a `.zip` name:

```sh
cp ai-router-rs-universal.com ai-router-rs-universal.zip
unzip ai-router-rs-universal.zip
```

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
            "capabilities": { "tools": true, "images": true, "parallel_tool_calls": true, "prompt_cache_key": false } }
        ]
      }
    }
  }
}
```

Choose **AI Router (auto)** for automatic routing: coding requests can be handled by the five-stage `code` workflow, then subsequent non-coding requests return to normal auto routing. The code workflow is selected automatically and is not listed as a separate Zed model. Choose **AI Router (cycle)** to rotate through `[global].cycling_models_order`.

To keep Zed's Thinking blocks expanded (if you want to see citation without click interraction), add this under `agent` in `settings.json`:

```json
"thinking_display": "always_expanded"
```

This controls how Zed displays reasoning that a model returns; it does not make a model generate reasoning. Other display modes include `"auto"`, `"preview"`, and `"always_collapsed"`.

If Zed asks for a provider key, it is a credential for the router—not an upstream API key. Use a placeholder when auth is unset; otherwise use the derived token from `ai-router --print-token`. Keep upstream keys in the router, not Zed settings.

### Autocomplete (edit predictions)

Autocomplete is optional. To enable it, uncomment the `[[tiers]]` and `[completion]` blocks in `config.example.toml` and set `model` to a fill-in-the-middle (FIM) Ollama model pulled on the configured host. Autocomplete requires a legacy tier; the Ollama provider definition alone is not sufficient. Optional fallback tiers must not be `cloud`. A configured `llama_cpp_url` is tried before the Ollama tiers.

Merge the following into Zed's settings, choosing a `prompt_format` compatible with your FIM model:

```json
{
  "edit_predictions": {
    "provider": "open_ai_compatible_api",
    "open_ai_compatible_api": {
      "api_url": "http://127.0.0.1:8787/v1/completions",
      "model": "autocomplete",
      "prompt_format": "qwen",
      "max_output_tokens": 128
    }
  }
}
```

The router parses `star_coder`, `qwen`, `code_gemma`, `code_llama`, `deepseek_coder`, and `codestral` FIM formats. The configured `[completion].model`, not the request's model label, selects the backend model. Without `[completion]`, the endpoint returns 404; if no backend answers, it returns 503.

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

Each `[[provider.definition]]` must declare one or more routable models. The router never treats an omitted or empty model list as “any model”; this catches provider configurations that cannot serve requests during startup and `--check`. Declare models using inline tables:

```toml
models = [
    { id = "gpt-6-luna", alias = "luna", support_image = true },
    { id = "text-only-model" },
]
```

Each entry requires `id`; `alias` is optional and `support_image` defaults to `false`. The provider prefix disambiguates identical aliases. A profile stage names its `provider`, so its `model` may be that provider's alias (`model = "sol"`). A provider definition without any model entries is a hard configuration error, even when that provider is disabled.

### OpenAI cost optimization

For a provider definition with `backend = "openai"`, set `service_tier = "flex"` to opt into OpenAI Flex processing. Flex is lower cost but slower and can occasionally be unavailable, so it is intentionally not enabled by default. The provider's optional `max_tokens` sets a default output limit (`max_completion_tokens` on OpenAI requests); an explicit request-level limit takes precedence. Keep model selection and task difficulty in the configured routing profiles rather than forcing one smaller model for every request.
sources: https://developers.openai.com/api/docs/guides/cost-optimization

### Anthropic cost optimization

Anthropic provider definitions enable prompt caching with a 5-minute lifetime by default, caching the stable request prefix across turns. Set `prompt_cache = "off"` to disable it, or `prompt_cache = "1h"` when conversation pauses commonly exceed five minutes but are usually under an hour. The 1-hour cache has a higher write price, so keep the 5-minute default for closely spaced turns. Cache benefits depend on prompts meeting Anthropic's minimum cacheable size and on reuse between requests.
sources: https://platform.claude.com/docs/en/about-claude/models/optimizing-for-cost-and-intelligence

### OpenRouter cost routing

Requests sent to OpenRouter default to `provider.sort = "price"` (equivalent to OpenRouter's `:floor`), selecting the lowest-priced upstream for the model ai-router chose. Configure additional compatible upstream constraints on the OpenRouter provider definition:

```toml
openrouter = {
    sort = "price", # or "throughput" / "latency"
    max_price = { prompt = 1.0, completion = 2.0, request = 0.1, image = 0.05 },
    ignore = ["provider-slug"],
    quantizations = ["fp16", "bf16"],
    preferred_min_throughput = { p90 = 50.0 }, # tokens/second
}
```

All options except the default price sort are optional. `max_price.prompt` and `.completion` are USD per million tokens; `.request` and `.image` are per-request and per-image limits. The ceiling is hard: if no upstream qualifies, OpenRouter rejects the request rather than exceeding it. `ignore` and `quantizations` filter upstreams. `preferred_min_throughput` (for example `{ p90 = 50.0 }`) is a soft preference: OpenRouter prioritizes matching upstreams but may fall back below the threshold. `sort = "throughput"` or `"latency"` prioritizes those metrics within the remaining candidates. Existing explicit request-level `provider` fields are retained. Price sorting disables OpenRouter's default reliability-aware load balancing, so the cheapest endpoint may be less reliable.

OpenRouter's `sort: { by: "price", partition: "none" }` can compare a `models` array globally. ai-router sends one selected model per request, so that mode is not applicable: sending a model array would bypass ai-router's local candidate ordering and make model-level usage attribution unreliable.
sources: https://openrouter.ai/blog/tutorials/how-to-get-the-lowest-cost-llm-inference-on-openrouter

### OpenRouter Analytics sync

Enable `[analytics]` in `config.example.toml` to reconcile month-to-date OpenRouter spend by model at startup and once a day by default. Set `key_hash` to the hash of a dedicated router inference key (from OpenRouter’s `GET /api/v1/keys`), and provide a separate read-only management key as `OPENROUTER_MANAGEMENT_KEY`. A custom management key must be organization-scoped and have both `analytics:read` and `api_keys:read`. Traffic from other apps using the same inference key will also be counted.

The sync is a free, read-only API call. It sends no prompts and runs no model. A successful sync replaces the OpenRouter monthly snapshot with OpenRouter’s reported credit plus BYOK spend; other providers are untouched. Chat requests continue to record local estimates between syncs. OpenRouter’s reporting can lag, especially for batches, so a snapshot may temporarily report less than the local estimate. A failed, truncated, or unresolved query keeps the local totals. Set `refresh_seconds = 0` to sync only at startup.

Source: [OpenRouter Analytics cost-control cookbook](https://openrouter.ai/docs/cookbook/administration/analytics-cost-control).

### Asynchronous Batch APIs

Batch processing is an explicit per-provider opt-in: set `batch = true` on a provider definition whose backend is `openai`, `anthropic`, `gemini`, or `mistral`, or on the OpenRouter definition (`name = "openrouter"`, `backend = "openai_compat"`). It defaults to `false`; other OpenAI-compatible gateways and local providers are rejected if batch mode is enabled. For example:

```toml
[[provider.definition]]
name = "openai"
backend = "openai"
batch = true
models = [{ id = "gpt-6-luna", alias = "luna" }]
```

With batch enabled, a normal chat request is submitted as a one-request batch and the router polls until it can return the result. It is not streamed token-by-token; the client waits, with progress updates, and provider batch APIs may take up to 24 hours. Keep it off for interactive conversations. Batch prices are commonly around 50% below synchronous token prices, but discounts and eligible models vary (especially on OpenRouter), so check the selected provider/model's current pricing. Submitted batch inference may still incur charges if the client disconnects or the router reaches its wait limit; check each provider's cancellation and billing rules.

A subagent launcher can opt in for just one `POST /v1/chat/completions` request with `X-AI-Router-Batch: true` and `"stream": false`. The launcher must set the header explicitly; the router does not infer subagent calls. Normal routing still selects the model. An eligible provider uses Batch even when `batch = false`; unsupported routes and OpenAI routes with an explicit `service_tier` use their normal transport. The client and any proxy must allow the connection to stay open until the result is ready.

Batch requests are not equivalent to normal requests for privacy or feature availability. In particular, Anthropic documents that Message Batches are not eligible for Zero Data Retention and data may be retained for up to 29 days. Review each provider's batch limitations before enabling it for sensitive prompts. OpenAI batches support both Chat Completions and Responses requests; native provider adapters retain tool-call and usage results.
sources: https://platform.openai.com/docs/guides/batch; https://platform.claude.com/docs/en/build-with-claude/batch-processing; https://ai.google.dev/api/batch-api/batch-generate-content; https://docs.mistral.ai/inference/batch-processing; https://openrouter.ai/docs/guides/features/batch-api

### Generic cost optimization

Profiles in `config.example.toml`:

- **Auto effort:** `standard` runs Gemini Hydrogen, Luna, Haiku; `medium` runs Neon, Terra, Sonnet; `extra` runs Carbon, Sol, Terra; `max` runs Carbon, Sol. Each stage sets its provider thinking effort explicitly.
- **Code:** the `code` profile explicitly sets `workflow = "code"` and `tasks = ["codegen"]`. Its five stages route through auto-effort pools rather than fixed models:

  | Stage | Prompt key | `auto_effort` pool | Purpose |
  |---|---|---|---|
  | Plan | `code-plan` | `max` | Inspect with read-only tools and plan before making changes. |
  | Tests | `code-tests` | `extra` | Write tests first, without production changes or weakening correct tests. |
  | Implement | `code-implement` | `medium` | Implement against the tests; change tests only if genuinely wrong or requirements change. |
  | Docs | `code-docs` | `standard` | Document the solution without behavior changes. |
  | Review | `code-review` | `extra` | Review all artifacts and validate the integrated result. |

`workflow = "code"` is an explicit opt-in, not behavior inferred from a profile's name or task. Existing custom static profiles without the marker keep their existing pipeline behavior. A code workflow can customize stage count and order, but every stage must specify `auto_effort`.

Each code workflow stage preserves the full original conversation, including tool history, and appends its rendered stage instruction. Templates support `{request}`, `{previous}` and `{language}`; `{previous}` contains all completed, labeled stage artifacts, not only the last stage's output. Override the dedicated prompt keys under `[prompts]` without changing the existing `draft`, `refine`, `cleanup`, `optimize`, `plan` or `docs` templates.

Request tools are available at every default code stage. **The client executes tools**, not the router: a tool call is returned to the client, and its tool-result follow-up resumes the same stage. The workflow advances only after that stage completes with text. Resumption state is held in memory across calls with a TTL; it is not durable across restarts and can expire. Planning tools are for read-only inspection, not editing.

The final review uses available tools to validate changes and must not claim tests passed without actual results. Text-only requests receive a complete integrated solution, including code, tests and documentation. Tool-based tasks receive a concise change summary and actual validation results or explicit limitations, not internal deliberations or chain-of-thought.

Static pipeline stages run in order. Failed intermediate stages are skipped; only a failed final stage triggers fallback to `auto`, then `cycle`. Only the final stage streams. A static stage's `alternate_providers` list runs the same model on those providers, in order, when the primary is disabled or fails.

Auto effort selects a routing pool (`standard`, `medium`, `extra`, `max`); provider `effort` controls a model's thinking/reasoning setting. A stage's `auto_effort` is mutually exclusive with static `model`, `provider`, `tier`, `alternate_providers` and `effort`; provider effort comes from the selected pool's candidates. Effort-level profiles themselves contain static candidates and cannot recursively reference `auto_effort`.

Ordinary `auto` uses the local, transparent scorer by default; it adds no classifier request, cost, or network hop. A `local` or `remote` score starts with the matching configured LAN candidates (including Ollama), then falls through to its nearest configured effort pool if needed. A `cloud` score starts at `extra`, or the nearest configured pool if that level is absent. Profile-failure fallback uses the scored effort pool without re-entering the LAN chain, so a failed profile model is not immediately retried through a second route. The selected scorer features and effort pool are included in the route reason. Tune the scorer with `[router].weights` or `router-model fit` using reviewed decision-log labels. Set `[router.auto].strategy = "estimator"` and enable `[router.timeout_estimator]` to opt into an LLM-based effort estimate; it selects an effort pool, and failures fall back to the local scorer. The timeout estimator also configures profile-stage deadlines. `[global].random_estimator = true` remains an explicit legacy override that chooses a random enabled model from `[global].cycling_models_order`; if no random candidate is available, auto falls back to the scorer. `auto:local` continues to restrict routing to LAN candidates, while `auto:cloud` uses the effort pools. Cycle mode retains its ordered behavior and can still use the estimator to choose its starting effort when enabled. Chitchat bypasses the coding stages and starts at `standard`; code workflows continue to use their configured stage pools. Repeated identical tool-call batches skip the LAN chain once stuck and escalate the effort pool one level per repeat beyond the first, up to `max`, including within code workflows. A different batch resets escalation to the scorer-selected base level.

In any mode, code-producing requests receive the generic and detected-language rules from `crates/ai-router/rules/` as system messages.

## Ollama

Ollama serves local models from its API (by default, `http://127.0.0.1:11434`). Loading a model for the first time can add noticeable latency. The router best-effort warms the first configured, installed Ollama model on each host at startup; `[router].ollama_startup_keep_alive` controls how long it stays loaded (default `30m`, or `-1` for indefinitely). The warm-up uses the same resolved `num_ctx` as chat: tier override, Ollama provider override, the model's Modelfile/architecture metadata, then 4096 (Zed's fallback). It sends this even if `/api/ps` lists the model as loaded, because that endpoint does not report the runner context and a mismatch can cause a reload on the first real request. Avoid setting a blanket provider `num_ctx` unless every model on that provider should use it; per-model metadata is used when no override is configured. To route a custom model, add it to the Ollama provider's `models` list and select its alias/provider in a profile or `cycling_models_order`. To keep several models ready across router restarts, you can preload them with a systemd oneshot service.

First, pull the models on the Ollama host. Save the following as `/etc/systemd/system/ollama-preload.service` (adjust the model IDs to match your setup):

```ini
[Unit]
Description=Preload Ollama models into memory at boot
After=ollama.service
Requires=ollama.service

[Service]
Type=oneshot
# These run in order. keep_alive=-1 keeps each model loaded until Ollama stops.
ExecStart=/usr/bin/curl -sf --retry 30 --retry-connrefused --retry-delay 2 http://127.0.0.1:11434/api/generate -d '{"model":"lfm3:latest","prompt":"","stream":false,"keep_alive":-1}' -o /dev/null
ExecStart=/usr/bin/curl -sf --retry 30 --retry-connrefused --retry-delay 2 http://127.0.0.1:11434/api/generate -d '{"model":"granite4.2:latest","prompt":"","stream":false,"keep_alive":-1}' -o /dev/null
ExecStart=/usr/bin/curl -sf --retry 30 --retry-connrefused --retry-delay 2 http://127.0.0.1:11434/api/generate -d '{"model":"gemma4:26b","prompt":"","stream":false,"keep_alive":-1}' -o /dev/null
TimeoutStartSec=900

[Install]
WantedBy=multi-user.target
```

Enable and run it, then check which models are loaded with `ollama ps`:

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now ollama-preload.service
ollama ps
```

Keeping multiple models loaded uses RAM/VRAM, so preload only models that fit your machine. The `keep_alive` value in the API request sets their residency; setting the `OLLAMA_KEEP_ALIVE` environment variable is an alternative default, but is not required for this service.

## Routing behavior

- `auto` uses the local scorer to choose LAN candidates for `local`/`remote` requests and an effort pool for `cloud` requests; when a LAN candidate chain is selected, its failures fall through to the scorer-selected effort pool without retrying the same LAN route. Candidate stages are tried by ascending priority of their primary provider (smaller is better); equal-priority stages are shuffled. Once routing history exists, pool candidates with a recent successful answer are tried cheapest first (their learned average priced cost per successful answer, weighted with a 14-day half-life), and candidates without history keep the priority order after them; local models count as free, and unpriced models keep the priority order. A stage's explicitly configured alternate providers remain ordered fallbacks. Failures and truncations advance to the next candidate.
- `cycle` gives each prompt one ring slot: a new prompt advances the ring once, and its tool follow-ups reuse that model. The explicitly configured ring order is preserved regardless of provider priority. A failing model falls forward to the next candidate; the ring wraps at the end of the list.
- `/v1/router/status` reports model health and routing decisions.
- Every answer ends with a footer, estimators included in the costs. Set `[global].citation_before_time = true` to repeat the response citation immediately before `Time:`:

  ```
  Machines take me by surprise with great frequency. (Alan Turing, as listed in Awesome IT Quotes (CC0))
  Time: 3.6s
  Request cost estimation: ~$0.0071
  Monthly cost estimation: ~$1.0088
  Usage stats: 66% (openai) 34% (anthropic)
  ```

  - `Request cost estimation` covers every model call of this request. Prices come from the OpenAI, Anthropic and Gemini pricing pages and the OpenRouter model list, fetched at startup and every `[pricing].refresh_seconds` (daily; `0` = startup only). An empty `[pricing].*_url` disables that source; its models then show as `unknown`. Local models cost `$0`, and a response-cache hit costs nothing and is not added to the month.
  - `Monthly cost estimation` is the sum of the request estimates of the current UTC month, over the enabled providers only. Disabled providers are left out, and their past spend is kept in the ledger. It resets at the first midnight UTC of each month, and the previous month's totals are discarded, not archived.
  - `Usage stats` depends on how many providers are enabled. With exactly one enabled provider it lists each of its currently configured models by alias (or by ID when it has none), e.g. `Usage stats for openrouter: 1% (ergo) 5% (haiku) 74% (glm)`; models removed from the configuration are left out, and idle configured models show `0%`. With several enabled providers it shows provider shares only, e.g. `Usage stats: 66% (openai) 34% (anthropic)`. Whole-percent shares always add up to exactly 100%. A model with priced spend is shown once with its priced share, even if some of its calls were unpriced. Unknown spend is never counted as `$0`: when nothing is priced the monthly line reads `unknown (model, ...)`, and a model/provider whose only spend is unpriced shows `unknown` instead of a share.
  - The totals live in `ollama-models.spend.json`, next to the Ollama model catalog (`[router].ollama_catalog_path`, default `~/.local/share/ai-router/`). It is plain JSON and ignores `encrypt_storage`. If it cannot be read or written, the answer ends with `[ai-router error: monthly spend ledger: ...]` instead of the totals. Run one router per ledger file: two processes sharing it can overwrite each other's updates. The routing history that orders `auto` pool candidates cheapest-first lives beside it in `ollama-models.stats.json`; a file that cannot be read or written only costs the learning signal, and routing falls back to priority order.

## Configuration and privacy

- Non-loopback listeners require `[server].auth_secret_env`; `/health` remains public. Use TLS or a trusted proxy for remote access.
- Put the master secret under `keys.AI_ROUTER_AUTH_SECRET` in `~/.ai-router-rs/apikeys.toml` and set `[server].auth_secret_env = "AI_ROUTER_AUTH_SECRET"`. Generate it with `openssl rand -hex 32`.
- Run `ai-router --config ~/.ai-router-rs/config.toml --print-token` for the client bearer token. It is a secret credential, not an asymmetric public key.
- Storage encryption is disabled by default; set `[server].encrypt_storage = true` (with `auth_secret_env`) to encrypt decision logs and disk-cache values. An existing log with plaintext records, or records sealed under another secret, is left untouched and startup refuses to append to it. Set `log_decisions = ""` to disable logging and `[cache].path = ""` for memory-only caching.
- Response-cache entries are isolated by provider, endpoint, model, and request settings; fallback answers stay with the backend that produced them.
- `[server].reasoning_field` selects `citation`, `reasoning`, or `none`.
- `[global].citation_before_time` is `false` by default. When enabled, the footer repeats the same citation shown in the reasoning field when `reasoning_field = "citation"`; otherwise, it selects a separate citation.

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

The `ai-router-model` crate provides the `router-model` command, with `init`, `explain`, `review`, `fit`, and `eval` subcommands for the routing scorer.

`cargo test -p ai-router --test integration unit_router_safety::` checks error handling through the public API: HTTP client construction returns typed errors with their original cause, and a tier without an endpoint is skipped without penalizing backend health. The TLS failure test uses the real rustls provider in an isolated process, not a production test hook.

Test coverage must stay at 100% for every source file, for lines, regions, and functions. Run `cargo xtask coverage` to check; a change that lowers coverage must add tests before it is merged.

If you want to contribute, I recommend using `ai-router-rs` to work on its own codebase.

## License

MIT; see [LICENSE](LICENSE).

## Related project

For a more complete, production-ready LLM gateway, see [llmtrack](https://github.com/rustrak/llmtrack).
