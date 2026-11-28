//! Fits the per-tier weights on CPU: multinomial logistic
//! regression over the scorer's 0/1 features, pulled towards the starting
//! weights so that a few examples nudge the scorer instead of replacing it
//! Thresholds and keywords are not fitted; edit them by hand.

use crate::data::Example;
use anyhow::Result;
use router_shared::Tier;
use router_shared::scorer::{N_FEATURES, Scorer, TierWeights, Weights};
use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
use std::path::Path;

/// Bias plus the features.
const COLS: usize = N_FEATURES + 1;

#[derive(Debug, Clone)]
pub struct FitOptions {
    pub steps: usize,
    pub learning_rate: f64,
    /// Strength of the pull towards the starting weights.
    pub prior: f64,
}

impl Default for FitOptions {
    fn default() -> Self {
        FitOptions {
            steps: 600,
            learning_rate: 0.05,
            prior: 0.02,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitReport {
    pub loss_before: f32,
    pub loss_after: f32,
}

/// Rows of `[1, features...]` for the examples, under `scorer`'s thresholds
/// and keywords.
fn design(scorer: &Scorer, examples: &[&Example]) -> Vec<f32> {
    let mut x = Vec::with_capacity(examples.len() * COLS);
    for e in examples {
        let f = scorer.features(&e.text, &e.stats(), e.context_tokens());
        x.push(1.0);
        x.extend(f.values.iter().map(|v| *v as f32));
    }
    x
}

/// The weights as a `[COLS, 3]` matrix: one column per tier, bias first.
fn to_matrix(w: &Weights) -> Vec<f32> {
    let mut m = vec![0f32; COLS * 3];
    for (j, t) in Tier::ALL.into_iter().enumerate() {
        let tw = w.tier(t);
        m[j] = tw.bias as f32;
        for (i, v) in tw.values().iter().enumerate() {
            m[(i + 1) * 3 + j] = *v as f32;
        }
    }
    m
}

/// Rounded to three decimals so the TOML stays readable.
fn from_matrix(start: &Weights, m: &[f32]) -> Weights {
    let round = |v: f32| (f64::from(v) * 1000.0).round() / 1000.0;
    let mut w = start.clone();
    for (j, t) in Tier::ALL.into_iter().enumerate() {
        let mut v = [0.0; N_FEATURES];
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = round(m[(i + 1) * 3 + j]);
        }
        *w.tier_mut(t) = TierWeights::from_values(round(m[j]), v);
    }
    w
}

fn loss_and_gradient(
    x: &[f32],
    labels: &[u32],
    weights: &[f32],
    initial: &[f32],
    prior: f64,
) -> (f32, Vec<f32>) {
    let mut loss = 0.0f64;
    let mut gradient = vec![0.0f64; COLS * 3];
    for (row, label) in x.as_chunks::<COLS>().0.iter().zip(labels) {
        let mut logits = [0.0f64; 3];
        for (col, feature) in row.iter().enumerate() {
            for (tier, logit) in logits.iter_mut().enumerate() {
                *logit += f64::from(*feature) * f64::from(weights[col * 3 + tier]);
            }
        }
        let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut probabilities = logits.map(|value| (value - max_logit).exp());
        let normalizer: f64 = probabilities.iter().sum();
        for probability in &mut probabilities {
            *probability /= normalizer;
        }
        loss += (max_logit + normalizer.ln()) - logits[*label as usize];
        for (col, feature) in row.iter().enumerate() {
            for (tier, probability) in probabilities.iter().enumerate() {
                let error = probability - f64::from(*label as usize == tier);
                gradient[col * 3 + tier] += f64::from(*feature) * error / labels.len() as f64;
            }
        }
    }
    loss /= labels.len() as f64;
    for (index, (weight, start)) in weights.iter().zip(initial).enumerate() {
        let drift = f64::from(*weight - *start);
        loss += prior * drift * drift;
        gradient[index] += 2.0 * prior * drift;
    }
    (
        loss as f32,
        gradient.into_iter().map(|g| g as f32).collect(),
    )
}

pub fn fit(
    start: &Scorer,
    examples: &[&Example],
    opts: &FitOptions,
) -> Result<(Weights, FitReport)> {
    anyhow::ensure!(!examples.is_empty(), "no examples to fit");
    let x = design(start, examples);
    let labels: Vec<u32> = examples.iter().map(|e| e.label as u32).collect();
    let initial = to_matrix(start.weights());
    let mut weights = initial.clone();
    let mut first_moment = vec![0.0f32; weights.len()];
    let mut second_moment = vec![0.0f32; weights.len()];
    let (loss_before, _) = loss_and_gradient(&x, &labels, &weights, &initial, opts.prior);

    for step in 1..=opts.steps {
        let (_, gradient) = loss_and_gradient(&x, &labels, &weights, &initial, opts.prior);
        let correction1 = 1.0 - 0.9f64.powf(step as f64);
        let correction2 = 1.0 - 0.999f64.powf(step as f64);
        for index in 0..weights.len() {
            first_moment[index] = 0.9 * first_moment[index] + 0.1 * gradient[index];
            second_moment[index] =
                0.999 * second_moment[index] + 0.001 * gradient[index] * gradient[index];
            let mean = f64::from(first_moment[index]) / correction1;
            let variance = f64::from(second_moment[index]) / correction2;
            weights[index] -= (opts.learning_rate * mean / (variance.sqrt() + 1e-8)) as f32;
        }
    }
    let (loss_after, _) = loss_and_gradient(&x, &labels, &weights, &initial, opts.prior);
    Ok((
        from_matrix(start.weights(), &weights),
        FitReport {
            loss_before,
            loss_after,
        },
    ))
}

/// The tier weights as a PyTorch-style `nn.Linear(7, 3)`: `weight` is
/// `[3, 7]` (tiers by features, in `scorer::FEATURES` order) and `bias` is
/// `[3]`, both f32. Thresholds and keywords stay in the TOML file.
pub fn save_safetensors(w: &Weights, path: &Path) -> Result<()> {
    let mut weights = Vec::with_capacity(3 * N_FEATURES);
    let mut bias = Vec::with_capacity(3);
    for tier in Tier::ALL {
        let tier_weights = w.tier(tier);
        weights.extend(tier_weights.values().iter().map(|v| *v as f32));
        bias.push(tier_weights.bias as f32);
    }
    let weight_bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bias_bytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tensors = [
        (
            "weight",
            TensorView::new(Dtype::F32, vec![3, N_FEATURES], &weight_bytes)?,
        ),
        ("bias", TensorView::new(Dtype::F32, vec![3], &bias_bytes)?),
    ];
    serialize_to_file(tensors, None, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Metrics;

    fn ex(text: String, label: Tier, files: usize) -> Example {
        Example {
            stats: Some(router_shared::scorer::Measures {
                chars: text.chars().count(),
                files,
                code_lines: 0,
            }),
            text,
            label,
            context_tokens: Some(10),
        }
    }

    /// Requests that touch many files were remote work, which the built-in
    /// weights (many_files = 0) send to local.
    fn many_files_need_remote() -> Vec<Example> {
        (0..40)
            .map(|i| {
                if i % 2 == 0 {
                    ex(
                        format!("change the parser across files, take {i}"),
                        Tier::Remote,
                        4,
                    )
                } else {
                    ex(format!("rename variable number {i}"), Tier::Local, 0)
                }
            })
            .collect()
    }

    #[test]
    fn the_matrix_layout_roundtrips() {
        let w = Weights::default();
        assert_eq!(from_matrix(&w, &to_matrix(&w)), w);
    }

    #[test]
    fn the_fit_learns_a_missing_signal() {
        let data = many_files_need_remote();
        let refs: Vec<&Example> = data.iter().collect();
        let start = Scorer::default();
        assert!((Metrics::of(&start, &refs).accuracy() - 0.5).abs() < 1e-9);

        let (w, report) = fit(&start, &refs, &FitOptions::default()).unwrap();
        assert!(report.loss_after < report.loss_before, "{report:?}");
        let fitted = Scorer::new(w.clone()).unwrap();
        assert_eq!(Metrics::of(&fitted, &refs).accuracy(), 1.0);
        assert!(w.remote.many_files > w.local.many_files, "{w:?}");
        // the untouched hard-problem rule survives
        assert_eq!(
            fitted.decide("why does this deadlock", 10).tier,
            Tier::Cloud
        );
    }

    #[test]
    fn the_prior_bounds_the_drift() {
        let data = many_files_need_remote();
        let refs: Vec<&Example> = data.iter().collect();
        let start = Scorer::default();
        let drift = |prior: f64| {
            let opts = FitOptions {
                prior,
                ..Default::default()
            };
            let (w, _) = fit(&start, &refs, &opts).unwrap();
            to_matrix(&w)
                .iter()
                .zip(to_matrix(start.weights()))
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        };
        let (weak, strong) = (drift(0.02), drift(50.0));
        assert!(strong < 0.05, "{strong}");
        assert!(weak > 10.0 * strong, "{weak} vs {strong}");
    }

    #[test]
    fn fitting_nothing_is_an_error() {
        let err = fit(&Scorer::default(), &[], &FitOptions::default()).unwrap_err();
        assert!(err.to_string().contains("no examples"), "{err}");
    }

    #[test]
    fn an_unwritable_export_path_is_an_error() {
        let nowhere = std::env::temp_dir()
            .join(format!("router-model-missing-{}", std::process::id()))
            .join("weights.safetensors");
        assert!(save_safetensors(&Weights::default(), &nowhere).is_err());
    }

    #[test]
    fn safetensors_export_has_linear_layer_shapes() {
        let dir = std::env::temp_dir().join(format!("router-model-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.safetensors");
        save_safetensors(&Weights::default(), &path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let weight = tensors.tensor("weight").unwrap();
        assert_eq!(weight.shape(), [3, N_FEATURES]);
        assert_eq!(weight.dtype(), Dtype::F32);
        let values: Vec<f32> = weight
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        assert_eq!(values[2 * N_FEATURES], 10.0); // cloud row, cloud_keyword column
        let bias = tensors.tensor("bias").unwrap();
        let values: Vec<f32> = bias
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        assert_eq!(values, [1.5, 0.0, 0.0]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
