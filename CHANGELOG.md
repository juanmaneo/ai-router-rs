# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.8] - 2026-12-14

- Reconcile OpenRouter spend with sparse Analytics snapshots
- Allow chat requests to opt into provider Batch
- Add opt-in asynchronous batch APIs
- feat: configure OpenRouter routing constraints
- chore(github): remove legacy issue template
- feat(config): require explicit provider models
- Fix shadowed closure binding in native test
- Document provider cost optimization guidance
- Add opt-in OpenAI Flex cost controls
- Enable Anthropic prompt caching on provider routes
- Default OpenRouter routing to lowest price
- Cover routing stats fallback branches
- Learn the cheapest auto pool candidate from routing history

## [0.1.7] - 2026-12-13

- Avoid duplicating issue form prompts
- Add community-profile issue template
- Add GitHub community health files
- Show configured model aliases in single-provider usage stats
- Show model-level usage stats

## [0.1.6] - 2026-12-11

- Restore 100 percent source coverage
- Finish auto routing and model usage footer
- fix ollama startup context alignment
- docs: explain Ollama model preloading
- Warm Ollama with the chat num_ctx and log done-line timings
- Add optional citation before footer time

## [0.1.5] - 2026-12-09

- Cover cycle-mode estimator fallbacks
- Fall back to random cycle model when auto estimator fails
- Update yanked serde dependencies

## [0.1.4] - 2026-12-07

- deps: bump serde_json to 1.0.157
- docs: document universal executable usage
- ci: bump checkout and artifact actions to v5

## [0.1.3] - 2026-12-05

### Added

- Add a `unibin` universal executable for Linux, FreeBSD, macOS, and Windows 11+ on x86_64 and arm64/aarch64.
- Add standalone FreeBSD x86_64 and aarch64, and Windows ARM64 release archives.

## [0.1.2] - 2026-12-05

- [xtask] Gate release on the merged coverage report
- [xtask] Clean artifacts before release coverage
- [profiles] Make the final Done and refusal checks branch-free
- [tests] Cover the timeout estimator deadline message
- xtask coverage: start from cargo clean
- Update lumen-flashkv to 0.2.1 (Windows support)
- Make `xtask` release and publish commands friendlier for binary releases

## [0.1.1] - 2026-12-04

### Added

- GitHub release workflow that builds `ai-router` binaries for Linux x86_64 and aarch64, Windows x86_64, and macOS (universal, Intel and Apple Silicon) and attaches them to each `v*` release.
- `cargo-binstall` metadata, so `cargo binstall ai-router-rs` installs the prebuilt binaries without compiling.

## [0.1.0] - 2026-12-04

### Added

- OpenAI-compatible HTTP API with a `/v1` endpoint for Zed and other clients.
- Provider backends: Ollama (native API), llama.cpp, OpenAI, OpenAI-compatible endpoints (including OpenRouter), Anthropic, Gemini, and Mistral.
- Automatic routing (`auto`) that scores candidates by provider priority and effort profile, with sticky endpoints for tool loops.
- Cycle routing (`cycle`) that rotates through `[global].cycling_models_order`, including recovery after failures and output limits.
- Staged profiles (for example the five-stage `code` workflow) selected by task or explicit `profile/<name>`.
- Loop detection for repeated tool-call batches, with escalation to a higher effort level.
- Optional autocomplete through a fill-in-the-middle Ollama model or a llama.cpp server.
- Persistent Ollama model catalog with periodic refresh and startup preloading.
- Request cost estimation, monthly spend totals, and per-provider usage stats in response footers.
- On-disk response cache backed by lumen-flashkv, with optional encryption (`encrypt_storage`).
- Decision log in JSONL format for routing decisions.
- Embedded coding rules injected into codegen requests.
- `--check` option to validate the configuration and print a summary.
- Client bearer-token authentication, with `--print-token` to show the derived token.

### Security

- Upgraded `url` to 2.5.9 to fix RUSTSEC-2026-0592.
- Scheduled daily `cargo audit` and `cargo deny` checks in CI.
- API keys are read from the environment or a host-local `apikeys.toml`, never from the repository.

[Unreleased]: https://github.com/juanmaneo/ai-router-rs/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/juanmaneo/ai-router-rs/releases/tag/v0.1.0
