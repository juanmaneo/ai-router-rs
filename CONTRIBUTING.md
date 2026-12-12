# Contributing

Thanks for considering a contribution to `ai-router-rs`!

## Before you start

- For bugs and feature ideas, open an issue first so we can discuss the scope and approach.
- For substantial changes, please discuss the design before investing in implementation.
- Keep changes focused, and avoid including credentials, personal data, or unrelated formatting changes.

## Development setup

You will need a Rust toolchain compatible with the version in the workspace `Cargo.toml`.

```sh
cargo build
cargo test -p ai-router-rs
cargo clippy -p ai-router-rs --all-targets -- -D warnings
cargo fmt --all -- --check
```

The package disables automatic test discovery. Most unit tests are modules of `crates/ai-router/tests/integration.rs`, so `cargo test -p ai-router-rs` runs them along with the declared standalone test targets.

If your change affects configuration, update `config.example.toml` and add or adjust validation tests. If it changes user-visible behavior, update the relevant README documentation. Avoid tests that require real provider credentials or paid API calls; use the existing mock/test helpers instead.

## Pull requests

- Explain the problem and the behavior of the change.
- Include tests for bug fixes and new behavior.
- Run the checks above and report any checks you could not run.
- Keep secrets out of commits, logs, test fixtures, and screenshots.
- Be open to review feedback and follow the project Code of Conduct.

By contributing, you agree that your contributions are provided under the repository's [MIT License](LICENSE).
