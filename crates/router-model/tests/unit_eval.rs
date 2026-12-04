//! Routing metrics of a scorer: rates from a confusion matrix and the report text.

use ai_router_model::data::Example;
use ai_router_model::eval::Metrics;
use ai_router_shared::Tier;
use ai_router_shared::scorer::{Scorer, Weights};

#[test]
fn rates_from_a_known_confusion_matrix() {
    let m = Metrics {
        confusion: [[5, 1, 0], [2, 3, 1], [0, 1, 7]],
    };
    assert_eq!(m.total(), 20);
    assert!((m.accuracy() - 0.75).abs() < 1e-9);
    // below the diagonal: remote->local 2, cloud->remote 1
    assert!((m.under_routed() - 0.15).abs() < 1e-9);
    // above: local->remote 1, remote->cloud 1
    assert!((m.over_routed() - 0.10).abs() < 1e-9);
    assert!((m.precision(Tier::Remote) - 0.6).abs() < 1e-9);
    assert!((m.recall(Tier::Cloud) - 0.875).abs() < 1e-9);
    assert_eq!(Metrics::default().accuracy(), 0.0);
}

#[test]
fn measures_the_real_scorer() {
    let ex = |text: &str, label| Example {
        text: text.into(),
        label,
        context_tokens: None,
        stats: None,
    };
    let data = [
        ex("why does this deadlock", Tier::Cloud),
        ex("rename x", Tier::Local),
        ex("rename y", Tier::Remote),
    ];
    let refs: Vec<&Example> = data.iter().collect();
    let m = Metrics::of(
        &Scorer::new(Weights::default()).expect("test setup failed"),
        &refs,
    );
    assert_eq!(m.confusion, [[1, 0, 0], [1, 0, 0], [0, 0, 1]]);
    assert!(m.to_string().contains("3 examples, accuracy 66.7%"));
}
