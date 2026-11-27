//! Fits the per-tier weights with Candle (CPU): multinomial logistic
//! regression over the scorer's 0/1 features, pulled towards the starting
//! weights so that a few examples nudge the scorer instead of replacing it
//! Thresholds and keywords are not fitted; edit them by hand.

use crate::data::Example;
use anyhow::Result;
use candle_core::{Device, Tensor, Var};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use router_shared::Tier;
use router_shared::scorer::{N_FEATURES, Scorer, TierWeights, Weights};
use std::collections::HashMap;
use std::path::Path;

/// Bias plus the features.
const COLS: usize = N_FEATURES + 1;

/// Every tensor in this module is built on the CPU with a shape fixed by construction (the
/// examples are non-empty, labels are tier indices below 3). Candle can only reject one of
/// them through a bug in this file, not through any input, so such failures panic instead of
/// travelling up as errors that no input can produce.
const SHAPES: &str = "candle rejected a tensor whose shape is fixed by construction";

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

pub fn fit(
    start: &Scorer,
    examples: &[&Example],
    opts: &FitOptions,
) -> Result<(Weights, FitReport)> {
    anyhow::ensure!(!examples.is_empty(), "no examples to fit");
    let dev = Device::Cpu;
    let n = examples.len();
    let x = Tensor::from_vec(design(start, examples), (n, COLS), &dev).expect(SHAPES);
    let labels: Vec<u32> = examples.iter().map(|e| e.label as u32).collect();
    let y = Tensor::from_vec(labels, n, &dev).expect(SHAPES);
    let w0 = Tensor::from_vec(to_matrix(start.weights()), (COLS, 3), &dev).expect(SHAPES);
    let w = Var::from_tensor(&w0).expect(SHAPES);

    let loss_of = |w: &Tensor| -> Tensor {
        let ce = candle_nn::loss::cross_entropy(&x.matmul(w).expect(SHAPES), &y).expect(SHAPES);
        let prior = (w - &w0)
            .and_then(|drift| drift.sqr())
            .and_then(|squares| squares.sum_all())
            .and_then(|sum| sum.affine(opts.prior, 0.0))
            .expect(SHAPES);
        (ce + prior).expect(SHAPES)
    };
    let scalar = |loss: Tensor| loss.to_scalar::<f32>().expect(SHAPES);

    let loss_before = scalar(loss_of(w.as_tensor()));
    let mut opt = AdamW::new(
        vec![w.clone()],
        ParamsAdamW {
            lr: opts.learning_rate,
            weight_decay: 0.0,
            ..Default::default()
        },
    )
    .expect(SHAPES);
    for _ in 0..opts.steps {
        opt.backward_step(&loss_of(w.as_tensor())).expect(SHAPES);
    }
    let loss_after = scalar(loss_of(w.as_tensor()));
    let fitted = w
        .as_tensor()
        .flatten_all()
        .and_then(|flat| flat.to_vec1::<f32>())
        .expect(SHAPES);
    Ok((
        from_matrix(start.weights(), &fitted),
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
    let dev = Device::Cpu;
    let mut weight = Vec::with_capacity(3 * N_FEATURES);
    let mut bias = Vec::with_capacity(3);
    for t in Tier::ALL {
        let tw = w.tier(t);
        weight.extend(tw.values().iter().map(|v| *v as f32));
        bias.push(tw.bias as f32);
    }
    let tensors = HashMap::from([
        (
            "weight".to_owned(),
            Tensor::from_vec(weight, (3, N_FEATURES), &dev).expect(SHAPES),
        ),
        (
            "bias".to_owned(),
            Tensor::from_vec(bias, 3, &dev).expect(SHAPES),
        ),
    ]);
    // The one operation here that can fail for a reason outside this module: the path.
    candle_core::safetensors::save(&tensors, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Metrics;
    use candle_core::DType;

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
        let t = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
        let weight = &t["weight"];
        assert_eq!(weight.dims(), [3, N_FEATURES]);
        assert_eq!(weight.dtype(), DType::F32);
        let rows = weight.to_vec2::<f32>().unwrap();
        assert_eq!(rows[2][0], 10.0); // cloud row, cloud_keyword column
        assert_eq!(t["bias"].to_vec1::<f32>().unwrap(), [1.5, 0.0, 0.0]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
