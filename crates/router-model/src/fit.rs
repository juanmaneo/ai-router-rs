//! Fits the per-tier weights on CPU: multinomial logistic
//! regression over the scorer's 0/1 features, pulled towards the starting
//! weights so that a few examples nudge the scorer instead of replacing it
//! Thresholds and keywords are not fitted; edit them by hand.

use crate::data::Example;
use crate::eval::tier_index;
use crate::{Error, count_as_f64};
use ai_router_shared::Tier;

type Result<T> = std::result::Result<T, Error>;
use ai_router_shared::scorer::{N_FEATURES, Scorer, TierWeights, Weights};
use safetensors::tensor::{Dtype, View, serialize_to_file};
use std::borrow::Cow;
use std::path::Path;

/// Bias plus the features.
const COLS: usize = N_FEATURES + 1;

/// Optimizer settings for fitting scorer weights.
#[derive(Debug, Clone)]
pub struct FitOptions {
    /// Number of Adam update steps.
    pub steps: u32,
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
    pub loss_before: f64,
    /// Final average cross-entropy with regularization.
    pub loss_after: f64,
}

/// Rows of `[1, features...]` for the examples, under `scorer`'s thresholds
/// and keywords.
fn design(scorer: &Scorer, examples: &[&Example]) -> Vec<f64> {
    let mut x = Vec::with_capacity(examples.len() * COLS);
    for e in examples {
        let f = scorer.features(&e.text, &e.stats(), e.context_tokens());
        x.push(1.0);
        x.extend(f.values);
    }
    x
}

/// The weights as a `[COLS, 3]` matrix: one column per tier, bias first.
fn to_matrix(w: &Weights) -> Vec<f64> {
    let mut m = vec![0.0; COLS * 3];
    for (j, t) in Tier::ALL.into_iter().enumerate() {
        let tw = w.tier(t);
        m[j] = tw.bias;
        for (i, v) in tw.values().iter().enumerate() {
            m[(i + 1) * 3 + j] = *v;
        }
    }
    m
}

/// Rounded to three decimals so the TOML stays readable.
fn from_matrix(start: &Weights, m: &[f64]) -> Weights {
    let round = |v: f64| (v * 1000.0).round() / 1000.0;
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
    x: &[f64],
    labels: &[usize],
    weights: &[f64],
    initial: &[f64],
    prior: f64,
) -> (f64, Vec<f64>) {
    let batch = count_as_f64(labels.len());
    let mut loss = 0.0f64;
    let mut gradient = vec![0.0f64; COLS * 3];
    for (row, label) in x.as_chunks::<COLS>().0.iter().zip(labels) {
        let mut logits = [0.0f64; 3];
        for (col, feature) in row.iter().enumerate() {
            for (tier, logit) in logits.iter_mut().enumerate() {
                *logit += feature * weights[col * 3 + tier];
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
                gradient[col * 3 + tier] += feature * error / batch;
            }
        }
    }
    loss /= batch;
    for (index, (weight, start)) in weights.iter().zip(initial).enumerate() {
        let drift = weight - start;
        loss += prior * drift * drift;
        gradient[index] += 2.0 * prior * drift;
    }
    (loss, gradient)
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
        .map(|example| tier_index(example.label))
        .collect();
    let initial = to_matrix(start.weights());
    let mut weights = initial.clone();
    let mut first_moment = vec![0.0f64; weights.len()];
    let mut second_moment = vec![0.0f64; weights.len()];
    let (loss_before, _) = loss_and_gradient(&x, &labels, &weights, &initial, opts.prior);

    for optimizer_step in 1..=opts.steps {
        let (_, gradient) = loss_and_gradient(&x, &labels, &weights, &initial, opts.prior);
        let exponent = f64::from(optimizer_step);
        let correction1 = 1.0 - 0.9f64.powf(exponent);
        let correction2 = 1.0 - 0.999f64.powf(exponent);
        for index in 0..weights.len() {
            first_moment[index] = 0.9 * first_moment[index] + 0.1 * gradient[index];
            second_moment[index] =
                0.999 * second_moment[index] + 0.001 * gradient[index] * gradient[index];
            let mean = first_moment[index] / correction1;
            let variance = second_moment[index] / correction2;
            weights[index] -= opts.learning_rate * mean / (variance.sqrt() + 1e-8);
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

/// A little-endian f32 tensor whose bytes are built from its values, so its
/// shape and data length agree by construction (unlike `TensorView::new`,
/// which would have to re-validate them and return an error that cannot occur).
struct F32Tensor {
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl F32Tensor {
    // WHY: the safetensors export is an f32 `nn.Linear` by format; the weights
    // are rounded to three decimals, so narrowing from f64 loses nothing they carry.
    #[allow(clippy::cast_possible_truncation)]
    fn new(shape: Vec<usize>, values: impl IntoIterator<Item = f64>) -> F32Tensor {
        let bytes = values
            .into_iter()
            .flat_map(|v| (v as f32).to_le_bytes())
            .collect();
        F32Tensor { shape, bytes }
    }
}

impl View for F32Tensor {
    fn dtype(&self) -> Dtype {
        Dtype::F32
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.bytes)
    }

    fn data_len(&self) -> usize {
        self.bytes.len()
    }
}

/// Writes tier weights as a PyTorch-compatible safetensors linear layer:
/// an `nn.Linear(7, 3)` whose `weight` is `[3, 7]` (tiers by features, in
/// `scorer::FEATURES` order) and `bias` is `[3]`, both f32. Thresholds and
/// keywords stay in the TOML file. An existing file is replaced.
///
/// # Errors
///
/// Returns [`Error::TensorFile`] if the data cannot be encoded or the destination cannot be
/// written.
pub fn save_safetensors(w: &Weights, path: &Path) -> Result<()> {
    let weight = F32Tensor::new(
        vec![3, N_FEATURES],
        Tier::ALL.into_iter().flat_map(|tier| w.tier(tier).values()),
    );
    let bias = F32Tensor::new(vec![3], Tier::ALL.map(|tier| w.tier(tier).bias));
    serialize_to_file([("weight", weight), ("bias", bias)], None, path).map_err(|source| {
        Error::TensorFile {
            path: path.to_path_buf(),
            source,
        }
    })
}
