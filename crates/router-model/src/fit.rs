#![deny(clippy::unwrap_used, clippy::expect_used)]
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
#[doc(hidden)]
pub fn to_matrix(w: &Weights) -> Vec<f32> {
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
#[doc(hidden)]
pub fn from_matrix(start: &Weights, m: &[f32]) -> Weights {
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
fn tensor_view(shape: Vec<usize>, bytes: &[u8]) -> Result<TensorView<'_>> {
    TensorView::new(Dtype::F32, shape, bytes).map_err(anyhow::Error::from)
}

fn tensor_views<'a>(weight_bytes: &'a [u8], bias_bytes: &'a [u8]) -> Result<[TensorView<'a>; 2]> {
    Ok([
        tensor_view(vec![3, N_FEATURES], weight_bytes)?,
        tensor_view(vec![3], bias_bytes)?,
    ])
}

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
    serialize_safetensors(&weight_bytes, &bias_bytes, path)
}

fn serialize_safetensors(weight_bytes: &[u8], bias_bytes: &[u8], path: &Path) -> Result<()> {
    let [weight, bias] = tensor_views(weight_bytes, bias_bytes)?;
    let tensors = [("weight", weight), ("bias", bias)];
    serialize_to_file(tensors, None, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_tensor_data_returns_a_safe_error() {
        assert!(tensor_view(vec![3], &[0; 3]).is_err());
        assert!(tensor_views(&[0; 3], &[0; 3]).is_err());
        assert!(tensor_views(&[0; 3 * N_FEATURES * 4], &[0; 3]).is_err());
        assert!(serialize_safetensors(&[0; 3], &[0; 3], std::env::temp_dir().as_path()).is_err());
    }

    #[test]
    fn safetensors_export_writes_weight_and_bias_tensors() {
        let path =
            std::env::temp_dir().join(format!("ai-router-fit-{}.safetensors", std::process::id()));
        assert!(save_safetensors(&Weights::default(), &path).is_ok());
        assert!(std::fs::metadata(&path).is_ok_and(|metadata| metadata.len() > 0));
        assert!(std::fs::remove_file(path).is_ok());

        assert!(save_safetensors(&Weights::default(), &std::env::temp_dir()).is_err());
    }
}
