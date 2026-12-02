//! Auto-effort level selection. Provider thinking settings belong to each profile stage's config.

use serde::Deserialize;

/// One auto-effort level, cheapest first. Each level is a profile of the same name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffortLevel {
    /// Cheap, fast models for simple requests.
    Standard,
    /// Mid-range models for ordinary multi-step work.
    Medium,
    /// Stronger models for hard problems.
    Extra,
    /// Strongest models for the hardest problems.
    Max,
}

impl EffortLevel {
    /// Every level, cheapest first.
    pub const ALL: [Self; 4] = [Self::Standard, Self::Medium, Self::Extra, Self::Max];

    /// Name of the profile whose stages hold this level's models.
    #[must_use]
    pub const fn profile_name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Medium => "medium",
            Self::Extra => "extra",
            Self::Max => "max",
        }
    }

    /// The level whose profile is named `name`, if any.
    #[must_use]
    pub fn from_profile_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|level| level.profile_name() == name)
    }

    /// Whether a trailing tool-call batch repeated `repeats` times in a row means the
    /// model is stuck. One repeat is normal; a different batch resets the count.
    #[must_use]
    pub const fn is_stuck(repeats: usize) -> bool {
        repeats > 1
    }

    /// This level raised one step per repeat beyond the first, capped at [`Self::Max`],
    /// so a stuck conversation escalates and a new batch drops back to this level.
    #[must_use]
    pub fn escalated(self, repeats: usize) -> Self {
        (1..repeats)
            .take(Self::ALL.len())
            .fold(self, |level, _| level.next())
    }

    const fn next(self) -> Self {
        match self {
            Self::Standard => Self::Medium,
            Self::Medium => Self::Extra,
            Self::Extra | Self::Max => Self::Max,
        }
    }
}
