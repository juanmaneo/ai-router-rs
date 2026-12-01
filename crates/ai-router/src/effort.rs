//! Auto effort: the level profile a request runs on, and the thinking effort
//! each level asks its models for. Distinct from a model's own thinking setting.

/// One auto-effort level, cheapest first. Each level is a profile of the same name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EffortLevel {
    /// Cheap, fast models; the default for every request.
    Standard,
    /// Stronger models, used once `Standard` is stuck.
    Extra,
    /// Strongest models, used once `Extra` is stuck too.
    Max,
}

impl EffortLevel {
    /// Every level, cheapest first.
    pub const ALL: [Self; 3] = [Self::Standard, Self::Extra, Self::Max];

    /// Name of the profile whose stages hold this level's models.
    #[must_use]
    pub const fn profile_name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Extra => "extra",
            Self::Max => "max",
        }
    }

    /// The level a profile name stands for, if it is one of the level profiles.
    #[must_use]
    pub fn from_profile_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|level| level.profile_name() == name)
    }

    /// Thinking effort requested from this level's models. It falls as the level
    /// rises: the cheaper the model, the harder it is asked to think.
    #[must_use]
    pub const fn thinking(self) -> &'static str {
        match self {
            Self::Standard => "xhigh",
            Self::Extra => "high",
            Self::Max => "medium",
        }
    }

    /// The level for a conversation whose trailing tool-call batch has repeated
    /// `repeats` times in a row. One repeat is normal; two means `Standard` is
    /// stuck; three means `Extra` was tried and is stuck too. A different batch
    /// resets the count, so the level drops back to `Standard` by itself.
    #[must_use]
    pub const fn for_stuck(repeats: usize) -> Self {
        match repeats {
            0..=1 => Self::Standard,
            2 => Self::Extra,
            _ => Self::Max,
        }
    }
}
