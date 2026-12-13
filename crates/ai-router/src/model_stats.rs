//! Persistent per-model routing history: the stats `auto` learns the cheapest
//! effort-pool candidate from. Each successful answer decays the model's older
//! entries by a half-life, so the cheapest estimate follows how the user
//! actually works instead of preserving the whole past.

use crate::sync::lock;
use crate::warn;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Successes older than this half-life count for half as much per elapsed
/// period, so a model that stops being used fades back to priority order.
pub const HALF_LIFE_SECS: u64 = 14 * 24 * 60 * 60;

/// Gives every write its own temp file, so two stores on one path never rename
/// each other's temp file (the same pattern as the monthly spend ledger).
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Default, Serialize, Deserialize)]
struct StoredStats {
    models: BTreeMap<String, BTreeMap<String, StoredEntry>>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct StoredEntry {
    /// Decayed count of successful answers.
    ok_calls: f64,
    /// Decayed sum of priced spend in pico-USD. Local models contribute zero.
    priced_pico: f64,
    /// Unix seconds of the last recorded answer.
    updated: u64,
}

/// Halves the entry's weight once per elapsed half-life.
fn decay(entry: &mut StoredEntry, now: u64) {
    let elapsed = now.saturating_sub(entry.updated);
    if elapsed == 0 {
        return;
    }
    // WHY: second-scale ages fit f64 exactly up to 2^53, far beyond any uptime.
    #[allow(clippy::cast_precision_loss)]
    let factor = 0.5f64.powf(elapsed as f64 / HALF_LIFE_SECS as f64);
    entry.ok_calls *= factor;
    entry.priced_pico *= factor;
}

/// Persistent per-model success and spend history, stored beside the monthly
/// spend ledger. A file that cannot be read or written only costs the learning
/// signal: routing falls back to configured priority order.
#[derive(Debug, Clone)]
pub struct ModelStats {
    path: PathBuf,
    write_lock: Arc<Mutex<()>>,
}

impl ModelStats {
    /// Names the stats file. Nothing is read or created until a stat is recorded or requested.
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_owned(),
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Records one successful answer. Local (free) models pass `0`; unpriced
    /// models are not recorded at all, because they carry no cost signal.
    pub fn record_ok(&self, provider: &str, model: &str, priced_pico: u128, now: u64) {
        let _guard = lock(&self.write_lock);
        let mut stored = self.load();
        let entry = stored
            .models
            .entry(provider.to_owned())
            .or_default()
            .entry(model.to_owned())
            .or_insert(StoredEntry {
                ok_calls: 0.0,
                priced_pico: 0.0,
                updated: now,
            });
        decay(entry, now);
        entry.ok_calls += 1.0;
        // WHY: pico-USD sums stay exact in f64 up to ~9e15, and the estimate is
        // a routing heuristic, so sub-pico rounding cannot change its meaning.
        #[allow(clippy::cast_precision_loss)]
        let spend = priced_pico as f64;
        entry.priced_pico += spend;
        entry.updated = now;
        if let Err(error) = persist(&self.path, &stored) {
            warn!(
                "cannot write routing stats {}: {error}",
                self.path.display()
            );
        }
    }

    /// The learned average priced cost per successful answer, in pico-USD, for
    /// each model with at least one success within the recent half-life window.
    #[must_use]
    pub fn estimates(&self, now: u64) -> HashMap<(String, String), f64> {
        let _guard = lock(&self.write_lock);
        let stored = self.load();
        let mut estimates = HashMap::new();
        for (provider, models) in &stored.models {
            for (model, entry) in models {
                let mut decayed = *entry;
                decay(&mut decayed, now);
                if decayed.ok_calls >= 1.0 {
                    estimates.insert(
                        (provider.clone(), model.clone()),
                        decayed.priced_pico / decayed.ok_calls,
                    );
                }
            }
        }
        estimates
    }

    fn load(&self) -> StoredStats {
        match fs::read(&self.path) {
            Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_else(|error| {
                warn!(
                    "cannot decode routing stats {}: {error}; starting fresh",
                    self.path.display()
                );
                StoredStats::default()
            }),
            Err(error) if error.kind() == io::ErrorKind::NotFound => StoredStats::default(),
            Err(error) => {
                warn!(
                    "cannot read routing stats {}: {error}; using priority order",
                    self.path.display()
                );
                StoredStats::default()
            }
        }
    }
}

/// Replaces the store through a per-write temp file and a rename, so a crash
/// never leaves a half-written file (the same pattern as the spend ledger).
fn persist(path: &Path, stored: &StoredStats) -> io::Result<()> {
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let temp = path.with_extension(format!("{}.{sequence}.tmp", std::process::id()));
    let encoded = serde_json::to_vec(stored).map_err(io::Error::from);
    fs::create_dir_all(path.parent().unwrap_or(Path::new("")))
        .and(encoded)
        .and_then(|bytes| fs::write(&temp, bytes))
        .and_then(|()| fs::File::open(&temp))
        .and_then(|file| file.sync_all())
        .and_then(|()| fs::rename(&temp, path))
        .inspect_err(|_| {
            fs::remove_file(&temp).ok();
        })
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::ModelStats;

    #[test]
    fn corrupt_stats_file_falls_back_to_empty_history() {
        let directory = tempfile::tempdir().expect("stats directory should be created");
        let path = directory.path().join("stats.json");
        std::fs::write(&path, b"{not json").expect("corrupt stats should be written");

        assert!(
            ModelStats::new(path).estimates(1_735_689_600).is_empty(),
            "corrupt learning history should fall back to priority order"
        );
    }

    #[test]
    fn unreadable_and_unwritable_stats_path_falls_back_to_priority_order() {
        let directory = tempfile::tempdir().expect("stats directory should be created");
        let path = directory.path().join("stats.json");
        std::fs::create_dir(&path).expect("a directory should block the stats file");
        let stats = ModelStats::new(&path);

        assert!(
            stats.estimates(1_735_689_600).is_empty(),
            "a directory at the stats path should be treated as unreadable history"
        );
        stats.record_ok("openai", "model", 100, 1_735_689_600);
        assert!(
            stats.estimates(1_735_689_600).is_empty(),
            "failed persistence should not expose a partially learned estimate"
        );
    }
}
