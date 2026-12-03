#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Persistent provider cost totals for the current UTC month.
use crate::health::month_index;
use crate::pricing::Cost;
use crate::sync::lock;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Gives every write its own temp file, so two ledgers on one path never rename each other's.
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Why the persistent monthly spend ledger could not be read or written.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LedgerError {
    /// The ledger file could not be read.
    #[error("reading monthly spend ledger {path}: {source}")]
    Read {
        /// Ledger file path.
        path: PathBuf,
        /// Filesystem error.
        #[source]
        source: io::Error,
    },
    /// The ledger file contains invalid JSON.
    #[error("decoding monthly spend ledger {path}: {source}")]
    Decode {
        /// Ledger file path.
        path: PathBuf,
        /// JSON decoding error.
        #[source]
        source: serde_json::Error,
    },
    /// The ledger file could not be persisted.
    #[error("writing monthly spend ledger {path}: {source}")]
    Write {
        /// Ledger file path.
        path: PathBuf,
        /// Filesystem or encoding error.
        #[source]
        source: io::Error,
    },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct StoredLedger {
    month: u64,
    providers: BTreeMap<String, StoredCost>,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct StoredCost {
    priced_pico: u128,
    unknown: BTreeSet<String>,
}

/// Persistent monthly spend ledger. The file is read on every call, so a ledger that
/// cannot be read reports its error with the request that needed it instead of stopping startup.
#[derive(Debug, Clone)]
pub struct SpendLedger {
    path: PathBuf,
    write_lock: Arc<Mutex<()>>,
}

impl SpendLedger {
    /// Names the ledger file. Nothing is read or created until a total is recorded or requested.
    pub fn new(ledger_path: impl AsRef<Path>) -> Self {
        Self {
            path: ledger_path.as_ref().to_owned(),
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Adds a settled request bill to its actual provider's monthly total.
    ///
    /// # Errors
    /// Returns an error if the ledger cannot be read, decoded or persisted.
    pub fn record(&self, provider: &str, cost: &Cost, now: u64) -> Result<(), LedgerError> {
        let _guard = lock(&self.write_lock);
        let mut stored = self.load(now)?;
        let entry = stored.providers.entry(provider.to_owned()).or_default();
        entry.priced_pico = entry
            .priced_pico
            .saturating_add(cost.priced_pico.unwrap_or(0));
        entry.unknown.extend(cost.unknown.iter().cloned());
        persist(&self.path, &stored)
    }

    /// Returns the month's totals for each enabled provider. A provider with unknown
    /// models and no priced spend reports only those models, never a zero amount.
    ///
    /// # Errors
    /// Returns an error if the ledger cannot be read, decoded or persisted.
    pub fn totals(&self, now: u64, enabled: &[String]) -> Result<Vec<(String, Cost)>, LedgerError> {
        let _guard = lock(&self.write_lock);
        let month = self.load(now)?;
        Ok(enabled
            .iter()
            .map(|provider| {
                let spent = month.providers.get(provider).cloned().unwrap_or_default();
                let priced_pico = (spent.priced_pico > 0 || spent.unknown.is_empty())
                    .then_some(spent.priced_pico);
                let cost = Cost {
                    priced_pico,
                    unknown: spent.unknown,
                    ..Cost::default()
                };
                (provider.clone(), cost)
            })
            .collect())
    }

    /// Reads the ledger for `now`'s UTC month. A ledger from an earlier month is reset and
    /// persisted, so totals never carry over a month boundary.
    fn load(&self, now: u64) -> Result<StoredLedger, LedgerError> {
        let month = month_index(now);
        let stored = match fs::read(&self.path) {
            Ok(bytes) => serde_json::from_slice::<StoredLedger>(&bytes).map_err(|source| {
                LedgerError::Decode {
                    path: self.path.clone(),
                    source,
                }
            })?,
            Err(source) if source.kind() == io::ErrorKind::NotFound => StoredLedger::default(),
            Err(source) => {
                return Err(LedgerError::Read {
                    path: self.path.clone(),
                    source,
                });
            }
        };
        if stored.month == month {
            return Ok(stored);
        }
        let fresh = StoredLedger {
            month,
            providers: BTreeMap::new(),
        };
        persist(&self.path, &fresh)?;
        Ok(fresh)
    }
}

/// Replaces the ledger through a per-write temp file and a rename, so a crash never leaves a
/// half-written file. The write lock only serializes writers that share one ledger object.
fn persist(path: &Path, stored: &StoredLedger) -> Result<(), LedgerError> {
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let temp = path.with_extension(format!("{}.{sequence}.tmp", std::process::id()));
    let encoded = serde_json::to_vec(stored).map_err(io::Error::from);
    // Each step runs only if the previous one succeeded; `sync_all` through a read handle
    // flushes the written data before the rename publishes it.
    fs::create_dir_all(path.parent().unwrap_or(Path::new("")))
        .and(encoded)
        .and_then(|bytes| fs::write(&temp, bytes))
        .and_then(|()| fs::File::open(&temp))
        .and_then(|file| file.sync_all())
        .and_then(|()| fs::rename(&temp, path))
        .inspect_err(|_| {
            // The write already failed; a leftover temp file is only clutter, so its removal
            // error is ignored in favour of the original one.
            fs::remove_file(&temp).ok();
        })
        .map_err(|source| LedgerError::Write {
            path: path.to_owned(),
            source,
        })
}
