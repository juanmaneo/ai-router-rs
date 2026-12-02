#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Persistent Ollama model snapshots and their smallest-first startup order.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Installed Ollama model metadata used to detect catalog changes.
pub struct OllamaModelInfo {
    /// Model name reported by the Ollama host.
    pub name: String,
    #[serde(default)]
    /// Model content digest reported by the host, or empty when unavailable.
    pub digest: String,
    #[serde(default)]
    /// Model size in bytes, or zero when the host does not report it.
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct HostCatalog {
    snapshot: Vec<OllamaModelInfo>,
    #[serde(
        serialize_with = "serialize_arc_slice",
        deserialize_with = "deserialize_arc_slice"
    )]
    ranked: Arc<[String]>,
}

fn serialize_arc_slice<S>(values: &Arc<[String]>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    values.as_ref().serialize(serializer)
}

fn deserialize_arc_slice<'de, D>(deserializer: D) -> Result<Arc<[String]>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Vec::<String>::deserialize(deserializer).map(Arc::from)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct CatalogFile {
    version: u32,
    hosts: HashMap<String, HostCatalog>,
}

/// Persistent per-host Ollama model snapshots and ranked names.
pub struct OllamaCatalog {
    state: Arc<CatalogState>,
}

struct CatalogState {
    path: PathBuf,
    file: Mutex<CatalogFile>,
    /// Serializes the entire blocking write, including when the awaiting caller is cancelled.
    writer: Mutex<()>,
}

impl OllamaCatalog {
    /// The catalog file under the user's data directory, honoring `XDG_DATA_HOME`.
    pub fn default_path() -> PathBuf {
        let data_dir = std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::config::expand_home("~/.local/share"));
        data_dir.join("ai-router/ollama-models.json")
    }

    /// Loads the catalog, starting empty when the file is missing, unreadable,
    /// malformed, or from another version; the next refresh rewrites it.
    /// Must be called outside async tasks or on the blocking pool.
    pub(crate) fn open(path: PathBuf) -> Self {
        let file = read_catalog(&path)
            .filter(|file| {
                if file.version == 1 {
                    return true;
                }
                tracing::warn!(
                    "ignoring unsupported Ollama model catalog version {} at {}; starting empty",
                    file.version,
                    path.display()
                );
                false
            })
            .unwrap_or_else(|| CatalogFile {
                version: 1,
                hosts: HashMap::new(),
            });
        Self {
            state: Arc::new(CatalogState {
                path,
                file: Mutex::new(file),
                writer: Mutex::new(()),
            }),
        }
    }

    /// Returns the saved model order for a host, if present.
    #[must_use]
    pub fn cached_names(&self, host: &str) -> Option<Arc<[String]>> {
        crate::sync::lock(&self.state.file)
            .hosts
            .get(host)
            .map(|catalog| Arc::clone(&catalog.ranked))
    }

    /// Reuses the saved order while the installed model snapshot is unchanged.
    /// A changed name, digest, or size produces a new size-ascending ranking.
    pub async fn update(&self, host: &str, models: Vec<OllamaModelInfo>) -> (Arc<[String]>, bool) {
        let (ranked, changed) = self.record(host, models);
        if changed {
            let state = Arc::clone(&self.state);
            // The worker holds the writer lock until rename completes, even if this future is dropped.
            // Report I/O errors here too so cancellation cannot hide a failed write.
            let write = tokio::task::spawn_blocking(move || {
                if let Err(error) = state.persist() {
                    tracing::warn!(
                        "could not persist Ollama model catalog {}: {error}",
                        state.path.display()
                    );
                }
            });
            if let Err(error) = write.await {
                tracing::warn!(
                    "Ollama model catalog writer failed for {}: {error}",
                    self.state.path.display()
                );
            }
        }
        (ranked, changed)
    }

    /// Stores the snapshot in memory and returns its ranking and whether it changed.
    fn record(&self, host: &str, models: Vec<OllamaModelInfo>) -> (Arc<[String]>, bool) {
        let mut snapshot = models;
        snapshot.sort_by(|a, b| a.name.cmp(&b.name));

        let mut file = crate::sync::lock(&self.state.file);
        if let Some(cached) = file.hosts.get(host)
            && cached.snapshot == snapshot
        {
            return (Arc::clone(&cached.ranked), false);
        }

        let mut by_size: Vec<&OllamaModelInfo> = snapshot.iter().collect();
        by_size.sort_by(|a, b| {
            let a_unknown = a.size == 0;
            let b_unknown = b.size == 0;
            a_unknown
                .cmp(&b_unknown)
                .then_with(|| a.size.cmp(&b.size))
                .then_with(|| a.name.cmp(&b.name))
        });
        let ranked: Arc<[String]> = by_size
            .into_iter()
            .map(|model| model.name.clone())
            .collect();
        file.hosts.insert(
            host.to_owned(),
            HostCatalog {
                snapshot,
                ranked: Arc::clone(&ranked),
            },
        );
        (ranked, true)
    }
}

impl CatalogState {
    /// Atomically rewrites the file with the current in-memory catalog.
    fn persist(&self) -> std::io::Result<()> {
        let Some(parent) = self.path.parent() else {
            return Ok(());
        };
        // Snapshot under the writer lock so the last write is newest; release the catalog lock
        // before disk I/O so cached reads and updates do not wait on the filesystem.
        let _writer = crate::sync::lock(&self.writer);
        let snapshot = crate::sync::lock(&self.file).clone();
        std::fs::create_dir_all(parent)?;
        let temporary = self.path.with_extension("json.tmp");
        let mut writer = BufWriter::new(std::fs::File::create(&temporary)?);
        serde_json::to_writer_pretty(&mut writer, &snapshot)?;
        // Buffered write failures must be reported before replacing the last good catalog.
        writer.flush()?;
        std::fs::rename(&temporary, &self.path)
    }
}

fn read_catalog(path: &Path) -> Option<CatalogFile> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(
                    "cannot read Ollama model catalog {} ({error}); starting empty",
                    path.display()
                );
            }
            return None;
        }
    };
    match serde_json::from_slice(&bytes) {
        Ok(file) => Some(file),
        Err(error) => {
            tracing::warn!(
                "ignoring malformed Ollama model catalog {} ({error}); starting empty",
                path.display()
            );
            None
        }
    }
}
