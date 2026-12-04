# ai-router-shared

Types and the routing scorer shared by the [`ai-router-rs`](https://crates.io/crates/ai-router-rs) server and the [`ai-router-model`](https://crates.io/crates/ai-router-model) tool.

Both binaries call the same scorer, so the weights that `ai-router-model` fits and evaluates are exactly the ones that serve requests.

This crate is a library. It is published so the two binaries can depend on it; most users do not need to add it directly.

## What it provides

- `Tier`: the routing tiers (`Local`, `Remote`, `Cloud`), in increasing cost order. Gemini is deliberately not a tier; it is only a fallback for the cloud tier.
- `DecisionRecord`: one line of the decision log written by the server. The log is also the data `ai-router-model fit` learns from.
- `scorer`: the scoring features, weights, and request decisions.

## Usage

```toml
[dependencies]
ai-router-shared = "0.1"
```

```rust
use ai_router_shared::Tier;

assert_eq!(Tier::parse("Cloud"), Some(Tier::Cloud));
```

## License

MIT; see [LICENSE](https://github.com/juanmaneo/ai-router-rs/blob/main/LICENSE).
