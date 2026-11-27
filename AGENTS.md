# Model workflow

Use the following conditional workflow for coding tasks, based on available credentials:

- For an implementation plan request, use `profile/plan`. It runs Claude Opus 5.5 at high effort with tools disabled. Return the plan only: do not edit files, run commands, or execute the plan. If the user then asks to implement it, follow the implementation workflow below.
- When `MISTRAL_API_KEY` is available, try Mistral `mistral-code-latest` to help write tests and perform a security audit. `mistralai/mistral-large-4-0` is an alternative when routing through OpenRouter; do not assume that model ID is available from the direct Mistral API.
- In `auto` mode, if Ollama is installed and the machine has an NVIDIA GPU, first draft the job locally with `qwen3.6:35b-a3b` before using any cloud model. If that model is not installed, or the local attempt fails, continue with the cloud workflow below.
- When `OPENROUTER_API_KEY` is available, use the OpenRouter models in this order for drafting/refining implementation work: `openrouter/free`, `~z-ai/glm-flash-latest`, `openai/gpt-6-luna`, `anthropic/claude-haiku-5.5`, then `google/gemini-4-hydrogen`.
- When `OPENROUTER_API_KEY` is absent, use `auto` (GPT-6 Luna with Claude Haiku 5.5 as the configured fallback) for implementation and ordinary code work.
- Automatically advance to the next candidate in the applicable workflow when a provider/API call fails or is too slow, including timeouts, overloaded services, rate limits, exhausted quota/credits, outages, and transport or other provider errors. Do not wait for confirmation or retry a failing candidate indefinitely. If a model is unavailable, skip it and continue. If Mistral is being used for tests or a security audit and fails, continue with the OpenRouter workflow when its key is available; report when all candidates are exhausted. This rule applies to provider failures, not failures in local builds or tests.
- Only if code is still unfinished after the applicable implementation workflow, use `profile/sonnet-xhigh` for the smallest remaining part. Then return to the applicable primary workflow for all remaining implementation and review. Sonnet is a deliberate escalation, not an automatic fallback.

Do not add Opus or Sonnet to automatic fallback model lists. These profiles are explicit-only. Never print or log API-key values. If the editor's active model cannot be switched, state that limitation rather than claiming a model was used.
