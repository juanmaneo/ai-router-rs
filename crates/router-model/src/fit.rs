#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Fits the per-tier weights on CPU: multinomial logistic
//! regression over the scorer's 0/1 features, pulled towards the starting
//! weights so that a few examples nudge the scorer instead of replacing it
//! Thresholds and keywords are not fitted; edit them by hand.

use crate::Error;
use crate::data::Example;
use router_shared::Tier;

type Result<T> = std::result::Result<T, Error>;
use router_shared::scorer::{N_FEATURES, Scorer, TierWeights, Weights};
use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
use std::path::Path;

/// Bias plus the features.
const COLS: usize = N_FEATURES + 1;

/// Optimizer settings for fitting scorer weights.
#[derive(Debug, Clone)]
pub struct FitOptions {
    /// Number of Adam update steps.
    pub steps: usize,
    /// Size of each optimizer update.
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

/// Training loss before and after optimization.
#[derive(Debug, Clone, PartialEq)]
pub struct FitReport {
    /// Initial average cross-entropy with regularization.
    pub loss_before: f32,
    /// Final average cross-entropy with regularization.
    pub loss_after: f32,
}

/// Rows of `[1, features...]` for the examples, under `scorer`'s thresholds
/// and keywords.
fn design(scorer: &Scorer, examples: &[&Example]) -> Vec<f32> {
    let mut x = Vec::with_capacity(examples.len() * COLS);
    for e in examples {
        let f = scorer.features(&e.text, &e.stats(), e.context_tokens());
        x.push(1.0);
        // Feature values are exactly 0.0 or 1.0, so the optimizer's f32 matrix preserves them.
        x.extend(f.values.iter().map(|v| *v as f32));
    }
    x
}

/// The weights as a `[COLS, 3]` matrix: one column per tier, bias first.
fn to_matrix(w: &Weights) -> Vec<f32> {
    let mut m = vec![0f32; COLS * 3];
    for (j, t) in Tier::ALL.into_iter().enumerate() {
        let tw = w.tier(t);
        // Model weights are intentionally narrowed to f32 for the optimizer matrix.
        m[j] = tw.bias as f32;
        for (i, v) in tw.values().iter().enumerate() {
            // Model weights are intentionally narrowed to f32 for the optimizer matrix.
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
    labels: &[usize],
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
        loss += (max_logit + normalizer.ln()) - logits[*label];
        for (col, feature) in row.iter().enumerate() {
            for (tier, probability) in probabilities.iter().enumerate() {
                let error = probability - f64::from(*label == tier);
                // The floating-point divisor intentionally represents the batch size for gradient averaging.
                gradient[col * 3 + tier] += f64::from(*feature) * error / labels.len() as f64;
            }
        }
    }
    // Loss averaging intentionally uses the batch size as a floating-point divisor.
    loss /= labels.len() as f64;
    for (index, (weight, start)) in weights.iter().zip(initial).enumerate() {
        let drift = f64::from(*weight - *start);
        loss += prior * drift * drift;
        gradient[index] += 2.0 * prior * drift;
    }
    // The reported loss and optimizer gradient use f32 to match the model matrix.
    (
        loss as f32,
        gradient.into_iter().map(|g| g as f32).collect(),
    )
}

/// Fits a scorer's tier weights to labelled examples while regularizing toward `start`.
///
/// # Errors
///
/// Returns [`Error::NoExamples`] when `examples` is empty.
pub fn fit(
    start: &Scorer,
    examples: &[&Example],
    opts: &FitOptions,
) -> Result<(Weights, FitReport)> {
    if examples.is_empty() {
        return Err(Error::NoExamples);
    }

    let x = design(start, examples);
    let labels: Vec<usize> = examples
        .iter()
        .map(|example| match example.label {
            Tier::Local => 0,
            Tier::Remote => 1,
            Tier::Cloud => 2,
        })
        .collect();
    let initial = to_matrix(start.weights());
    let mut weights = initial.clone();
    let mut first_moment = vec![0.0f32; weights.len()];
    let mut second_moment = vec![0.0f32; weights.len()];
    let (loss_before, _) = loss_and_gradient(&x, &labels, &weights, &initial, opts.prior);

    for optimizer_step in 1..=opts.steps {
        let (_, gradient) = loss_and_gradient(&x, &labels, &weights, &initial, opts.prior);
        // Adam's bias correction uses a floating-point exponent; preserve its existing f64 calculation.
        let exponent = optimizer_step as f64;
        let correction1 = 1.0 - 0.9f64.powf(exponent);
        let correction2 = 1.0 - 0.999f64.powf(exponent);
        for index in 0..weights.len() {
            first_moment[index] = 0.9 * first_moment[index] + 0.1 * gradient[index];
            second_moment[index] =
                0.999 * second_moment[index] + 0.001 * gradient[index] * gradient[index];
            let mean = f64::from(first_moment[index]) / correction1;
            let variance = f64::from(second_moment[index]) / correction2;
            // The update is narrowed to f32 to keep the optimizer state and model matrix aligned.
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
// WHY: the shapes are fixed and the bytes are produced by `save_safetensors` with exactly one
// f32 per element, so `TensorView::new` cannot reject them.
#[allow(clippy::expect_used)]
fn tensor_view(shape: Vec<usize>, bytes: &[u8]) -> TensorView<'_> {
    TensorView::new(Dtype::F32, shape, bytes).expect("tensor bytes match their shape")
}

fn tensor_views<'a>(weight_bytes: &'a [u8], bias_bytes: &'a [u8]) -> [TensorView<'a>; 2] {
    [
        tensor_view(vec![3, N_FEATURES], weight_bytes),
        tensor_view(vec![3], bias_bytes),
    ]
}

/// Writes tier weights as a PyTorch-compatible safetensors linear layer.
///
/// # Errors
///
/// Returns a tensor error if the data cannot be encoded, or a path-qualified error if the
/// destination cannot be written.
pub fn save_safetensors(w: &Weights, path: &Path) -> Result<()> {
    let mut weights = Vec::with_capacity(3 * N_FEATURES);
    let mut bias = Vec::with_capacity(3);
    for tier in Tier::ALL {
        let tier_weights = w.tier(tier);
        // Exported model tensors intentionally store weights as f32.
        weights.extend(tier_weights.values().iter().map(|v| *v as f32));
        bias.push(tier_weights.bias as f32);
    }
    let weight_bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bias_bytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
    serialize_safetensors(&weight_bytes, &bias_bytes, path)
}

fn serialize_safetensors(weight_bytes: &[u8], bias_bytes: &[u8], path: &Path) -> Result<()> {
    let [weight, bias] = tensor_views(weight_bytes, bias_bytes);
    let tensors = [("weight", weight), ("bias", bias)];
    serialize_to_file(tensors, None, path).map_err(|source| Error::TensorFile {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}
