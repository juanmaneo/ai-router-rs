#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use router_model::data::{self, Example};
use router_model::eval::Metrics;
use router_model::fit::{self, FitOptions};
use router_shared::Tier;
use router_shared::scorer::{FEATURES, Measures, Scorer, Weights};
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    version,
    about = "Fits, evaluates and explains the ai-router scoring weights"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Write the built-in weights as a TOML file to edit.
    Init {
        /// Output file; stdout when omitted.
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        force: bool,
    },
    /// Show the features, scores and decision for one request.
    Explain {
        /// Weights file; the built-in weights when omitted.
        #[arg(short, long)]
        weights: Option<PathBuf>,
        /// Size of the whole conversation; defaults to the request's own size.
        #[arg(long)]
        context_tokens: Option<usize>,
        /// The request; read from stdin when omitted.
        text: Option<String>,
    },
    /// Turn the decision log into labelled examples to correct by hand. Each
    /// line's label is the tier the scorer chose; fix the wrong ones.
    Review {
        #[arg(long, default_value = "~/.local/share/ai-router/decisions.jsonl")]
        log: String,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long)]
        force: bool,
    },
    /// Accuracy of a weights file against the built-in weights.
    Eval {
        /// Labelled JSONL files and/or decision logs.
        #[arg(short, long, required = true, num_args = 1..)]
        data: Vec<PathBuf>,
        #[arg(short, long)]
        weights: Option<PathBuf>,
    },
    /// Fit the tier weights to labelled examples (Candle, CPU).
    Fit {
        /// Labelled JSONL files and/or decision logs.
        #[arg(short, long, required = true, num_args = 1..)]
        data: Vec<PathBuf>,
        /// Starting weights (thresholds and keywords are kept as they are).
        #[arg(short, long)]
        weights: Option<PathBuf>,
        /// Where to write the fitted weights (TOML).
        #[arg(short, long)]
        out: PathBuf,
        /// Also write the weights as a PyTorch-compatible linear layer.
        #[arg(long)]
        safetensors: Option<PathBuf>,
        #[arg(long, default_value_t = FitOptions::default().steps)]
        steps: usize,
        #[arg(long, default_value_t = FitOptions::default().learning_rate)]
        lr: f64,
        /// Pull towards the starting weights; higher = more conservative.
        #[arg(long, default_value_t = FitOptions::default().prior)]
        prior: f64,
        #[arg(long, default_value_t = 20)]
        min_examples: usize,
        /// Fit on every example instead of holding one in five out.
        #[arg(long)]
        no_holdout: bool,
        /// Write the result even when it does worse on the held-out examples,
        /// and overwrite existing files.
        #[arg(long)]
        force: bool,
    },
}

fn expand_home(path: &str) -> PathBuf {
    match (path.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(path),
    }
}

fn load_scorer(path: Option<&Path>) -> Result<Scorer> {
    match path {
        None => Ok(Scorer::default()),
        Some(p) => {
            let text = std::fs::read_to_string(p)
                .with_context(|| format!("cannot read {}", p.display()))?;
            Scorer::from_toml_str(&text).map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))
        }
    }
}

fn write_new(path: &Path, text: &str, force: bool) -> Result<()> {
    if path.exists() && !force {
        bail!("{} exists (use --force to overwrite)", path.display());
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, text).with_context(|| format!("cannot write {}", path.display()))
}

fn explain(scorer: &Scorer, text: &str, context_tokens: Option<usize>) {
    let stats = Measures::of(text);
    let ctx = context_tokens.unwrap_or_else(|| text.chars().count().div_ceil(4));
    let f = scorer.features(text, &stats, ctx);
    println!(
        "chars {}  files {}  code_lines {}  context_tokens {ctx}",
        stats.chars, stats.files, stats.code_lines
    );
    println!(
        "{:<34} {:>5} {:>8} {:>8} {:>8}",
        "feature", "value", "local", "remote", "cloud"
    );
    let w = scorer.weights();
    println!(
        "{:<34} {:>5} {:>8.2} {:>8.2} {:>8.2}",
        "bias", 1, w.local.bias, w.remote.bias, w.cloud.bias
    );
    let cols = Tier::ALL.map(|t| w.tier(t).values());
    for (i, name) in FEATURES.iter().enumerate() {
        let shown = match i {
            0 => f.cloud_match.as_deref(),
            1 => f.remote_match.as_deref(),
            _ => None,
        };
        let label = match shown {
            Some(m) => format!("{name} `{m}`"),
            None => (*name).to_owned(),
        };
        println!(
            "{label:<34} {:>5} {:>8.2} {:>8.2} {:>8.2}",
            f.values[i], cols[0][i], cols[1][i], cols[2][i]
        );
    }
    let s = scorer.scores(&f);
    println!(
        "{:<34} {:>5} {:>8.2} {:>8.2} {:>8.2}",
        "score", "", s[0], s[1], s[2]
    );
    println!("{}", scorer.decide_with(text, &stats, ctx).reason);
}

fn load_examples(paths: &[PathBuf]) -> Result<Vec<Example>> {
    let (examples, stats) = data::load(paths)?;
    eprintln!(
        "{} lines: {} labelled examples, {} without a label, {} repeated (later wins)",
        stats.lines, stats.labelled, stats.unlabelled, stats.replaced
    );
    Ok(examples)
}

/// `weights.to_toml_string()`, as an `anyhow` error.
fn weights_toml(weights: &Weights) -> Result<String> {
    weights.to_toml_string().map_err(anyhow::Error::msg)
}

/// The `init` command, with the TOML serializer injectable so a failing one is
/// testable: the real serializer cannot fail on valid weights.
fn init_cmd(out: Option<PathBuf>, force: bool) -> Result<()> {
    init_cmd_with(out, force, &weights_toml)
}

fn init_cmd_with(
    out: Option<PathBuf>,
    force: bool,
    serialize: &dyn Fn(&Weights) -> Result<String>,
) -> Result<()> {
    let text = serialize(&Weights::default())?;
    match out {
        None => print!("{text}"),
        Some(p) => {
            write_new(&p, &text, force)?;
            eprintln!("wrote {}", p.display());
        }
    }
    Ok(())
}

/// Writes the fitted weights as TOML, with the serializer injectable as in `init_cmd`.
fn write_fitted(
    out: &Path,
    fitted: &Weights,
    force: bool,
    serialize: &dyn Fn(&Weights) -> Result<String>,
) -> Result<()> {
    write_new(out, &serialize(fitted)?, force)
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Init { out, force } => init_cmd(out, force)?,
        Cmd::Explain {
            weights,
            context_tokens,
            text,
        } => {
            let scorer = load_scorer(weights.as_deref())?;
            let text = match text {
                Some(t) => t,
                None => {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s)?;
                    s
                }
            };
            explain(&scorer, &text, context_tokens);
        }
        Cmd::Review { log, out, force } => {
            let records = data::read_records(&expand_home(&log))?;
            let lines = data::review_lines(&records);
            let mut text = String::new();
            for e in &lines {
                text.push_str(&serde_json::to_string(e)?);
                text.push('\n');
            }
            write_new(&out, &text, force)?;
            eprintln!(
                "wrote {} of {} records to {}; correct the labels, then: router-model fit --data {}",
                lines.len(),
                records.len(),
                out.display(),
                out.display()
            );
        }
        Cmd::Eval { data, weights } => {
            let examples = load_examples(&data)?;
            let refs: Vec<&Example> = examples.iter().collect();
            println!(
                "built-in weights:\n{}",
                Metrics::of(&Scorer::default(), &refs)
            );
            if let Some(p) = weights {
                let scorer = load_scorer(Some(&p))?;
                println!("{}:\n{}", p.display(), Metrics::of(&scorer, &refs));
            }
        }
        Cmd::Fit {
            data,
            weights,
            out,
            safetensors,
            steps,
            lr,
            prior,
            min_examples,
            no_holdout,
            force,
        } => {
            let start = load_scorer(weights.as_deref())?;
            let examples = load_examples(&data)?;
            if examples.len() < min_examples {
                bail!(
                    "{} labelled examples, at least {min_examples} needed (--min-examples). \
                     Label more with `router-model review`, or pick tiers by hand in Zed \
                     (local/..., remote/..., anthropic/...).",
                    examples.len()
                );
            }
            let (train, holdout): (Vec<&Example>, Vec<&Example>) = if no_holdout {
                (examples.iter().collect(), Vec::new())
            } else {
                examples.iter().partition(|e| !data::is_holdout(e))
            };
            eprintln!(
                "fitting on {} examples, {} held out",
                train.len(),
                holdout.len()
            );
            let opts = FitOptions {
                steps,
                learning_rate: lr,
                prior,
            };
            let (fitted, report) = fit::fit(&start, &train, &opts)?;
            let fitted_scorer = Scorer::new(fitted.clone()).map_err(anyhow::Error::msg)?;
            println!("loss {:.4} -> {:.4}", report.loss_before, report.loss_after);
            println!("training set, before:\n{}", Metrics::of(&start, &train));
            println!(
                "training set, after:\n{}",
                Metrics::of(&fitted_scorer, &train)
            );
            if !holdout.is_empty() {
                let before = Metrics::of(&start, &holdout);
                let after = Metrics::of(&fitted_scorer, &holdout);
                println!("held out, before:\n{before}");
                println!("held out, after:\n{after}");
                if after.accuracy() < before.accuracy() && !force {
                    bail!(
                        "the fit does worse on the held-out examples; nothing written (--force to write anyway)"
                    );
                }
            }
            write_fitted(&out, &fitted, force, &weights_toml)?;
            eprintln!("wrote {}", out.display());
            if let Some(p) = safetensors {
                if p.exists() && !force {
                    bail!("{} exists (use --force to overwrite)", p.display());
                }
                fit::save_safetensors(&fitted, &p)?;
                eprintln!("wrote {}", p.display());
            }
            eprintln!(
                "use it: set `weights = \"{}\"` in [router] and restart ai-router",
                out.display()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The TOML serializer cannot fail on valid weights, so the error paths of
    /// `init` and `fit` are driven with a controlled failing one.
    #[test]
    fn a_failing_weights_serializer_is_reported_by_init_and_fit() {
        let failing = |_: &Weights| Err(anyhow::anyhow!("serializer on fire"));

        let e = init_cmd_with(None, false, &failing).unwrap_err();
        assert!(e.to_string().contains("serializer on fire"), "{e}");

        let dir = std::env::temp_dir().join(format!("router-model-main-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("w.toml");
        let e = write_fitted(&out, &Weights::default(), false, &failing).unwrap_err();
        assert!(e.to_string().contains("serializer on fire"), "{e}");
        assert!(!out.exists(), "nothing is written when serialization fails");

        // the real serializer still works through both helpers
        init_cmd_with(None, false, &weights_toml).unwrap();
        write_fitted(&out, &Weights::default(), false, &weights_toml).unwrap();
        assert!(Weights::from_toml_str(&std::fs::read_to_string(&out).unwrap()).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }
}
