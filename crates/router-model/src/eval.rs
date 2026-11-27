//! Metrics of a scorer on labelled examples.

use crate::data::Example;
use router_shared::Tier;
use router_shared::scorer::Scorer;
use std::fmt;

fn idx(t: Tier) -> usize {
    t as usize
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Metrics {
    /// `confusion[label][predicted]`, in `Tier::ALL` order.
    pub confusion: [[usize; 3]; 3],
}

impl Metrics {
    pub fn of(scorer: &Scorer, examples: &[&Example]) -> Metrics {
        let mut m = Metrics::default();
        for e in examples {
            let got = scorer
                .decide_with(&e.text, &e.stats(), e.context_tokens())
                .tier;
            m.confusion[idx(e.label)][idx(got)] += 1;
        }
        m
    }

    pub fn total(&self) -> usize {
        self.confusion.iter().flatten().sum()
    }

    fn ratio(n: usize, d: usize) -> f64 {
        if d == 0 { 0.0 } else { n as f64 / d as f64 }
    }

    pub fn accuracy(&self) -> f64 {
        Self::ratio((0..3).map(|i| self.confusion[i][i]).sum(), self.total())
    }

    /// Sent to a cheaper tier than needed: risks a poor answer.
    pub fn under_routed(&self) -> f64 {
        let n = (0..3)
            .flat_map(|l| (0..l).map(move |p| (l, p)))
            .map(|(l, p)| self.confusion[l][p])
            .sum();
        Self::ratio(n, self.total())
    }

    /// Sent to a dearer tier than needed: costs time or money.
    pub fn over_routed(&self) -> f64 {
        let n = (0..3)
            .flat_map(|l| (l + 1..3).map(move |p| (l, p)))
            .map(|(l, p)| self.confusion[l][p])
            .sum();
        Self::ratio(n, self.total())
    }

    pub fn precision(&self, t: Tier) -> f64 {
        let i = idx(t);
        Self::ratio(
            self.confusion[i][i],
            (0..3).map(|l| self.confusion[l][i]).sum(),
        )
    }

    pub fn recall(&self, t: Tier) -> f64 {
        let i = idx(t);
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
            let row = self.confusion[idx(t)];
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

#[cfg(test)]
mod tests {
    use super::*;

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
        let m = Metrics::of(&Scorer::default(), &refs);
        assert_eq!(m.confusion, [[1, 0, 0], [1, 0, 0], [0, 0, 1]]);
        assert!(m.to_string().contains("3 examples, accuracy 66.7%"));
    }
}
