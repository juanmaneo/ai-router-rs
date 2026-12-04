# ai-router-model

Fits, evaluates and explains the scoring weights of [`ai-router-rs`](https://crates.io/crates/ai-router-rs).

It installs the `router-model` command. Fitting runs on the CPU and needs no GPU or ML framework.

## Install

```sh
cargo install ai-router-model
```

## Commands

| Command | What it does |
| --- | --- |
| `init` | Writes the built-in weights as TOML to edit (`-o/--out`, `--force`). |
| `explain` | Shows the features, scores and decision for one request (`-w/--weights`, `--context-tokens`). Reads stdin when no text is given. |
| `review` | Turns the decision log into labelled examples to correct by hand (`--log`, `-o/--out`, `--force`). |
| `eval` | Reports the accuracy of a weights file against the built-in weights (`-d/--data`, `-w/--weights`). |
| `fit` | Fits the tier weights to labelled examples (`-d/--data`, `-o/--out`, `-w/--weights`, `--safetensors`). |

Run `router-model <command> --help` for every option.

## Typical workflow

```sh
# 1. Start from the built-in weights.
router-model init -o weights.toml

# 2. Turn recent decisions into labelled examples, then fix the wrong labels.
router-model review -o labels.jsonl

# 3. Check how the current weights do on those examples.
router-model eval -d labels.jsonl -w weights.toml

# 4. Fit new weights and compare them.
router-model fit -d labels.jsonl -w weights.toml -o fitted.toml
router-model eval -d labels.jsonl -w fitted.toml

# 5. Inspect one decision.
router-model explain -w fitted.toml "refactor this function to use iterators"
```

`fit` holds out one example in five to check the result. It refuses to write weights that do worse on those examples unless you pass `--force`.

## Privacy

The decision log stores the last user message in clear. Review the labelled files before sharing them. See [Configuration and privacy](https://github.com/juanmaneo/ai-router-rs#configuration-and-privacy) in the root README.

## License

MIT; see [LICENSE](https://github.com/juanmaneo/ai-router-rs/blob/main/LICENSE).
