//! `router-model`: the command line that fits, evaluates and explains the
//! ai-router scoring weights. Errors become text here, and only here.

#![deny(clippy::unwrap_used, clippy::expect_used)]

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use ai_router_model::command::{init_cmd, write_fitted, write_new, write_safetensors};
use ai_router_model::data::{self, Example};
use ai_router_model::eval::Metrics;
use ai_router_model::fit::{self, FitOptions};
use ai_router_shared::Tier;
use ai_router_shared::scorer::{FEATURES, Measures, Scorer, Weights};
use serde_json::{Map, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

macro_rules! stdoutln {
    ($($argument:tt)*) => {
        writeln!(std::io::stdout().lock(), $($argument)*)
            .context("cannot write to stdout")?;
    };
}

macro_rules! stderrln {
    ($($argument:tt)*) => {
        writeln!(std::io::stderr().lock(), $($argument)*)
            .context("cannot write to stderr")?;
    };
}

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
        steps: u32,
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
        None => Scorer::new(Weights::default()).context("built-in weights are invalid"),
        Some(p) => {
            let text = std::fs::read_to_string(p)
                .with_context(|| format!("cannot read {}", p.display()))?;
            Scorer::from_toml_str(&text).with_context(|| p.display().to_string())
        }
    }
}

fn explain(scorer: &Scorer, text: &str, context_tokens: Option<usize>) -> Result<()> {
    let stats = Measures::of(text);
    let ctx = context_tokens.unwrap_or_else(|| text.chars().count().div_ceil(4));
    let f = scorer.features(text, &stats, ctx);
    stdoutln!(
        "chars {}  files {}  code_lines {}  context_tokens {ctx}",
        stats.chars,
        stats.files,
        stats.code_lines
    );
    stdoutln!(
        "{:<34} {:>5} {:>8} {:>8} {:>8}",
        "feature",
        "value",
        "local",
        "remote",
        "cloud"
    );
    let w = scorer.weights();
    stdoutln!(
        "{:<34} {:>5} {:>8.2} {:>8.2} {:>8.2}",
        "bias",
        1,
        w.local.bias,
        w.remote.bias,
        w.cloud.bias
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
        stdoutln!(
            "{label:<34} {:>5} {:>8.2} {:>8.2} {:>8.2}",
            f.values[i],
            cols[0][i],
            cols[1][i],
            cols[2][i]
        );
    }
    let s = scorer.scores(&f);
    stdoutln!(
        "{:<34} {:>5} {:>8.2} {:>8.2} {:>8.2}",
        "score",
        "",
        s[0],
        s[1],
        s[2]
    );
    stdoutln!("{}", scorer.decide_with(text, &stats, ctx).reason);
    Ok(())
}

fn eval_report(refs: &[&Example], path: Option<&Path>) -> Result<String> {
    let scorer = load_scorer(path)?;
    let label = path.map_or_else(
        || "built-in weights".to_owned(),
        |p| p.display().to_string(),
    );
    Ok(format!("{label}:\n{}", Metrics::of(&scorer, refs)))
}

fn load_examples(paths: &[PathBuf]) -> Result<Vec<Example>> {
    let (examples, stats) = data::load(paths)?;
    stderrln!(
        "{} lines: {} labelled examples, {} without a label, {} repeated (later wins)",
        stats.lines,
        stats.labelled,
        stats.unlabelled,
        stats.replaced
    );
    Ok(examples)
}

fn review_record(example: &Example) -> Value {
    let stats = example.stats.map(|s| {
        Value::Object(Map::from_iter([
            ("chars".to_owned(), Value::from(s.chars)),
            ("files".to_owned(), Value::from(s.files)),
            ("code_lines".to_owned(), Value::from(s.code_lines)),
        ]))
    });
    Value::Object(Map::from_iter([
        ("text".to_owned(), Value::from(example.text.as_str())),
        ("label".to_owned(), Value::from(example.label.as_str())),
        (
            "context_tokens".to_owned(),
            Value::from(example.context_tokens),
        ),
        ("stats".to_owned(), Value::from(stats)),
    ]))
}

fn review_jsonl(lines: &[Example]) -> String {
    lines
        .iter()
        .map(|line| format!("{}\n", review_record(line)))
        .collect()
}

fn review_output(lines: &[Example], record_count: usize, out: &Path, force: bool) -> Result<()> {
    let text = review_jsonl(lines);
    write_new(out, &text, force)?;
    stderrln!(
        "wrote {} of {} records to {}; correct the labels, then: router-model fit --data {}",
        lines.len(),
        record_count,
        out.display(),
        out.display()
    );
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Init { out, force } => init_cmd(out.as_deref(), force)?,
        Cmd::Explain {
            weights,
            context_tokens,
            text: argument,
        } => {
            let scorer = load_scorer(weights.as_deref())?;
            let text = match argument {
                Some(t) => t,
                None => {
                    let mut s = String::new();
                    std::io::stdin()
                        .read_to_string(&mut s)
                        .context("cannot read the request from stdin")?;
                    s
                }
            };
            explain(&scorer, &text, context_tokens)?;
        }
        Cmd::Review { log, out, force } => {
            let records = data::read_records(&expand_home(&log))?;
            let lines = data::review_lines(&records);
            return review_output(&lines, records.len(), &out, force);
        }
        Cmd::Eval {
            data: data_files,
            weights,
        } => {
            let examples = load_examples(&data_files)?;
            let refs: Vec<&Example> = examples.iter().collect();
            for target in std::iter::once(None).chain(weights.as_deref().map(Some)) {
                stdoutln!("{}", eval_report(&refs, target)?);
            }
        }
        Cmd::Fit {
            data: data_files,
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
            let examples = load_examples(&data_files)?;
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
            stderrln!(
                "fitting on {} examples, {} held out",
                train.len(),
                holdout.len()
            );
            let opts = FitOptions {
                steps,
                learning_rate: lr,
                prior,
            };
            let (fitted_weights, report) = fit::fit(&start, &train, &opts)?;
            let fitted_scorer =
                Scorer::new(fitted_weights).context("the fitted weights are unusable")?;
            let fitted = fitted_scorer.weights();
            stdoutln!("loss {:.4} -> {:.4}", report.loss_before, report.loss_after);
            stdoutln!("training set, before:\n{}", Metrics::of(&start, &train));
            stdoutln!(
                "training set, after:\n{}",
                Metrics::of(&fitted_scorer, &train)
            );
            if !holdout.is_empty() {
                let before = Metrics::of(&start, &holdout);
                let after = Metrics::of(&fitted_scorer, &holdout);
                stdoutln!("held out, before:\n{before}");
                stdoutln!("held out, after:\n{after}");
                if after.accuracy() < before.accuracy() && !force {
                    bail!(
                        "the fit does worse on the held-out examples; nothing written (--force to write anyway)"
                    );
                }
            }
            write_fitted(&out, fitted, force)?;
            stderrln!("wrote {}", out.display());
            if let Some(p) = safetensors {
                write_safetensors(&p, fitted, force)?;
                stderrln!("wrote {}", p.display());
            }
            stderrln!(
                "use it: set `weights = \"{}\"` in [router] and restart ai-router",
                out.display()
            );
        }
    }
    Ok(())
}
