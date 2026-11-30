#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Persistent Ollama model snapshots and their smallest-first startup order.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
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

#[derive(Debug, Default, Serialize, Deserialize)]
struct CatalogFile {
    version: u32,
    hosts: HashMap<String, HostCatalog>,
}

/// Persistent per-host Ollama model snapshots and ranked names.
pub struct OllamaCatalog {
    path: PathBuf,
    file: Mutex<CatalogFile>,
    /// Serializes disk writes so the last writer always saves the newest snapshot.
    writer: tokio::sync::Mutex<()>,
}

impl OllamaCatalog {
    /// Opens the catalog at its user data-directory location.
    #[must_use]
    pub fn open_default() -> Self {
        Self::open(Self::default_path())
    }

    /// The catalog file under the user's data directory, honoring `XDG_DATA_HOME`.
    pub fn default_path() -> PathBuf {
        let data_dir = std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::config::expand_home("~/.local/share"));
        data_dir.join("ai-router/ollama-models.json")
    }

    /// Loads the catalog, starting empty when the file is missing, unreadable,
    /// malformed, or from another version; the next refresh rewrites it.
    /// Blocking I/O is fine here: it runs once at startup, before requests are served.
    pub(crate) fn open(path: PathBuf) -> Self {
        let file = read_catalog(&path)
            .filter(|file| file.version == 1)
            .unwrap_or_else(|| CatalogFile {
                version: 1,
                hosts: HashMap::new(),
            });
        Self {
            path,
            file: Mutex::new(file),
            writer: tokio::sync::Mutex::new(()),
        }
    }

    /// Returns the saved model order for a host, if present.
    pub fn cached_names(&self, host: &str) -> Option<Arc<[String]>> {
        crate::sync::lock(&self.file)
            .hosts
            .get(host)
            .map(|catalog| Arc::clone(&catalog.ranked))
    }

    /// Reuses the saved order while the installed model snapshot is unchanged.
    /// A changed name, digest, or size produces a new size-ascending ranking.
    pub async fn update(&self, host: &str, models: Vec<OllamaModelInfo>) -> (Arc<[String]>, bool) {
        let (ranked, changed) = self.record(host, models);
        if changed && let Err(error) = self.persist().await {
            tracing::warn!(
                "could not persist Ollama model catalog {}: {error}",
                self.path.display()
            );
        }
        (ranked, changed)
    }

    /// Stores the snapshot in memory and returns its ranking and whether it changed.
    fn record(&self, host: &str, models: Vec<OllamaModelInfo>) -> (Arc<[String]>, bool) {
        let mut snapshot = models;
        snapshot.sort_by(|a, b| a.name.cmp(&b.name));

        let mut file = crate::sync::lock(&self.file);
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

    /// Atomically rewrites the file with the current in-memory catalog.
    async fn persist(&self) -> std::io::Result<()> {
        self.persist_from(&self.file).await
    }

    /// Atomically rewrites the file with the contents of `file`. Generic over the
    /// contents so a test can feed one that fails to serialize.
    async fn persist_from<T: Serialize>(&self, file: &Mutex<T>) -> std::io::Result<()> {
        let Some(parent) = self.path.parent() else {
            return Ok(());
        };
        // Serializing after taking the writer lock means the last write holds the newest state.
        let _writer = self.writer.lock().await;
        let bytes = serialize_catalog(&*crate::sync::lock(file))?;
        tokio::fs::create_dir_all(parent).await?;
        let temporary = self.path.with_extension("json.tmp");
        tokio::fs::write(&temporary, bytes).await?;
        tokio::fs::rename(&temporary, &self.path).await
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

fn serialize_catalog<T: Serialize>(file: &T) -> std::io::Result<Vec<u8>> {
    serde_json::to_vec_pretty(file).map_err(std::io::Error::from)
}

#[cfg(test)]
#[path = "../tests/unit_ollama_catalog.rs"]
mod tests;
