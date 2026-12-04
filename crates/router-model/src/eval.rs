//! Metrics of a scorer on labelled examples.

use crate::count_as_f64;
use crate::data::Example;
use ai_router_shared::Tier;
use ai_router_shared::scorer::Scorer;
use std::fmt;

/// Position of a tier in [`Tier::ALL`] order, shared by the confusion matrix
/// and the fitted weight columns.
pub(crate) fn tier_index(t: Tier) -> usize {
    match t {
        Tier::Local => 0,
        Tier::Remote => 1,
        Tier::Cloud => 2,
    }
}

/// Aggregate classification results for a set of labelled examples.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Metrics {
    /// `confusion[label][predicted]`, in `Tier::ALL` order.
    pub confusion: [[usize; 3]; 3],
}

impl Metrics {
    /// Evaluates predictions and builds a label-by-prediction confusion matrix.
    #[must_use]
    pub fn of(scorer: &Scorer, examples: &[&Example]) -> Metrics {
        let mut m = Metrics::default();
        for e in examples {
            let got = scorer
                .decide_with(&e.text, &e.stats(), e.context_tokens())
                .tier;
            m.confusion[tier_index(e.label)][tier_index(got)] += 1;
        }
        m
    }

    /// Returns the number of evaluated examples.
    #[must_use]
    pub fn total(&self) -> usize {
        self.confusion.iter().flatten().sum()
    }

    fn ratio(n: usize, d: usize) -> f64 {
        if d == 0 {
            0.0
        } else {
            count_as_f64(n) / count_as_f64(d)
        }
    }

    /// Returns the fraction of examples assigned the expected tier.
    #[must_use]
    pub fn accuracy(&self) -> f64 {
        Self::ratio((0..3).map(|i| self.confusion[i][i]).sum(), self.total())
    }

    /// Sent to a cheaper tier than needed: risks a poor answer.
    #[must_use]
    pub fn under_routed(&self) -> f64 {
        let n = (0..3)
            .flat_map(|l| (0..l).map(move |p| (l, p)))
            .map(|(l, p)| self.confusion[l][p])
            .sum();
        Self::ratio(n, self.total())
    }

    /// Sent to a dearer tier than needed: costs time or money.
    #[must_use]
    pub fn over_routed(&self) -> f64 {
        let n = (0..3)
            .flat_map(|l| (l + 1..3).map(move |p| (l, p)))
            .map(|(l, p)| self.confusion[l][p])
            .sum();
        Self::ratio(n, self.total())
    }

    /// Returns the fraction of predictions for `t` whose label was `t`.
    #[must_use]
    pub fn precision(&self, t: Tier) -> f64 {
        let i = tier_index(t);
        Self::ratio(
            self.confusion[i][i],
            (0..3).map(|l| self.confusion[l][i]).sum(),
        )
    }

    /// Returns the fraction of examples labelled `t` that were predicted as `t`.
    #[must_use]
    pub fn recall(&self, t: Tier) -> f64 {
        let i = tier_index(t);
        Self::ratio(self.confusion[i][i], self.confusion[i].iter().sum())
    }
}

impl fmt::Display for Metrics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Built as one string: a `?` per line would be an error path no formatter ever takes.
        let mut text = format!(
            "  {} examples, accuracy {:.1}%, under-routed {:.1}%, over-routed {:.1}%\n",
            self.total(),
            100.0 * self.accuracy(),
            100.0 * self.under_routed(),
            100.0 * self.over_routed()
        );
        text.push_str("  label \\ predicted   local  remote   cloud   precision  recall\n");
        for t in Tier::ALL {
            let row = self.confusion[tier_index(t)];
            text.push_str(&format!(
                "  {:<18} {:>6} {:>7} {:>7}   {:>8.1}% {:>6.1}%\n",
                t.as_str(),
                row[0],
                row[1],
                row[2],
                100.0 * self.precision(t),
                100.0 * self.recall(t)
            ));
        }
        f.write_str(&text)
    }
}
