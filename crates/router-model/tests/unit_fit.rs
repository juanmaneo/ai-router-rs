//! Fitting the tier weights and exporting them as a safetensors linear layer.

use ai_router_model::data::Example;
use ai_router_model::eval::Metrics;
use ai_router_model::fit::*;
use ai_router_shared::Tier;
use ai_router_shared::scorer::{N_FEATURES, Scorer, Weights};
use safetensors::tensor::Dtype;

fn weights_values(weights: &Weights) -> impl Iterator<Item = f64> + '_ {
    Tier::ALL.into_iter().flat_map(move |tier| {
        let tier_weights = weights.tier(tier);
        std::iter::once(tier_weights.bias).chain(tier_weights.values())
    })
}

fn ex(text: String, label: Tier, files: usize) -> Example {
    Example {
        stats: Some(ai_router_shared::scorer::Measures {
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
fn the_fit_learns_a_missing_signal() {
    let data = many_files_need_remote();
    let refs: Vec<&Example> = data.iter().collect();
    let start = Scorer::new(Weights::default()).expect("test setup failed");
    assert!((Metrics::of(&start, &refs).accuracy() - 0.5).abs() < 1e-9);

    let (w, report) = fit(&start, &refs, &FitOptions::default()).expect("test setup failed");
    assert!(report.loss_after < report.loss_before, "{report:?}");
    let fitted = Scorer::new(w.clone()).expect("test setup failed");
    assert_eq!(Metrics::of(&fitted, &refs).accuracy(), 1.0);
    assert!(w.remote.many_files > w.local.many_files, "{w:?}");
    // the untouched hard-problem rule survives
    assert_eq!(
        fitted.decide("why does this deadlock", 10).tier,
        Tier::Cloud
    );
}

#[test]
fn the_fit_learns_cloud_labeled_examples() {
    let example = ex("ordinary request".to_owned(), Tier::Cloud, 0);
    let examples = [&example];
    let start = Scorer::new(Weights::default()).expect("test setup failed");

    let (weights, report) = fit(&start, &examples, &FitOptions::default())
        .expect("a cloud-labelled example should fit successfully");
    let fitted = Scorer::new(weights.clone()).expect("fitted weights should be valid");

    assert!(
        report.loss_after < report.loss_before,
        "loss should decrease: {report:?}"
    );
    assert!(
        weights.cloud.bias > start.weights().cloud.bias,
        "cloud training should increase the cloud bias: {weights:?}"
    );
    assert_eq!(
        fitted.decide(&example.text, example.context_tokens()).tier,
        Tier::Cloud,
        "the trained scorer should route the cloud-labelled example to cloud"
    );
}

#[test]
fn the_prior_bounds_the_drift() {
    let data = many_files_need_remote();
    let refs: Vec<&Example> = data.iter().collect();
    let start = Scorer::new(Weights::default()).expect("test setup failed");
    let drift = |prior: f64| {
        let opts = FitOptions {
            prior,
            ..Default::default()
        };
        let (w, _) = fit(&start, &refs, &opts).expect("test setup failed");
        let starting_values: Vec<f64> = weights_values(start.weights()).collect();
        weights_values(&w)
            .zip(starting_values)
            .map(|(fitted, starting)| (fitted - starting).abs())
            .fold(0.0, f64::max)
    };
    let (weak, strong) = (drift(0.02), drift(50.0));
    assert!(strong < 0.05, "{strong}");
    assert!(weak > 10.0 * strong, "{weak} vs {strong}");
}

#[test]
fn fitting_nothing_is_an_error() {
    let start = Scorer::new(Weights::default()).expect("test setup failed");
    let err = fit(&start, &[], &FitOptions::default()).expect_err("test setup failed");
    assert!(err.to_string().contains("no examples"), "{err}");
}

#[test]
fn an_unwritable_export_path_is_an_error() {
    let nowhere = std::env::temp_dir()
        .join(format!("router-model-missing-{}", std::process::id()))
        .join("weights.safetensors");
    let err = save_safetensors(&Weights::default(), &nowhere)
        .expect_err("exporting into a missing directory should fail");
    assert!(
        err.to_string().contains("cannot write safetensors file"),
        "the failure should name the export it could not write, got: {err}"
    );
}

#[test]
fn safetensors_export_has_linear_layer_shapes() {
    let dir = std::env::temp_dir().join(format!("router-model-st-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("test setup failed");
    let path = dir.join("weights.safetensors");
    save_safetensors(&Weights::default(), &path).expect("test setup failed");
    let bytes = std::fs::read(&path).expect("test setup failed");
    let tensors = safetensors::SafeTensors::deserialize(&bytes).expect("test setup failed");
    let weight = tensors.tensor("weight").expect("test setup failed");
    assert_eq!(weight.shape(), [3, N_FEATURES]);
    assert_eq!(weight.dtype(), Dtype::F32);
    let weight_values: Vec<f32> = weight
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(weight_values[2 * N_FEATURES], 10.0); // cloud row, cloud_keyword column
    let bias = tensors.tensor("bias").expect("test setup failed");
    let bias_values: Vec<f32> = bias
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(bias_values, [1.5, 0.0, 0.0]);
    // Scratch cleanup must not mask the test result.
    // Best-effort cleanup: a leftover temp dir must not fail the test.
    std::fs::remove_dir_all(&dir).ok();
}
