//! Persistent Ollama model snapshots and their smallest-first startup order.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaModelInfo {
    pub name: String,
    #[serde(default)]
    pub digest: String,
    #[serde(default)]
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct HostCatalog {
    snapshot: Vec<OllamaModelInfo>,
    ranked: Vec<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct CatalogFile {
    version: u32,
    hosts: HashMap<String, HostCatalog>,
}

pub struct OllamaCatalog {
    path: PathBuf,
    file: Mutex<CatalogFile>,
}

impl OllamaCatalog {
    pub fn open_default() -> Self {
        let data_dir = std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::config::expand_home("~/.local/share"));
        Self::open(data_dir.join("ai-router/ollama-models.json"))
    }

    fn open(path: PathBuf) -> Self {
        let file = std::fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .filter(|file: &CatalogFile| file.version == 1)
            .unwrap_or_else(|| CatalogFile {
                version: 1,
                hosts: HashMap::new(),
            });
        Self {
            path,
            file: Mutex::new(file),
        }
    }

    pub fn cached_names(&self, host: &str) -> Option<Vec<String>> {
        crate::sync::lock(&self.file)
            .hosts
            .get(host)
            .map(|catalog| catalog.ranked.clone())
    }

    /// Reuses the saved order while the installed model snapshot is unchanged.
    /// A changed name, digest, or size produces a new size-ascending ranking.
    pub fn update(&self, host: &str, models: Vec<OllamaModelInfo>) -> (Vec<String>, bool) {
        let mut snapshot = models;
        snapshot.sort_by(|a, b| a.name.cmp(&b.name));

        let mut file = crate::sync::lock(&self.file);
        if let Some(cached) = file.hosts.get(host)
            && cached.snapshot == snapshot
        {
            return (cached.ranked.clone(), false);
        }

        let mut ranked = snapshot.clone();
        ranked.sort_by(|a, b| {
            let a_unknown = a.size == 0;
            let b_unknown = b.size == 0;
            a_unknown
                .cmp(&b_unknown)
                .then_with(|| a.size.cmp(&b.size))
                .then_with(|| a.name.cmp(&b.name))
        });
        let ranked: Vec<String> = ranked.into_iter().map(|model| model.name).collect();
        file.hosts.insert(
            host.to_owned(),
            HostCatalog {
                snapshot,
                ranked: ranked.clone(),
            },
        );
        if let Err(error) = self.persist(&file) {
            tracing::warn!(
                "could not persist Ollama model catalog {}: {error}",
                self.path.display()
            );
        }
        (ranked, true)
    }

    fn persist(&self, file: &CatalogFile) -> std::io::Result<()> {
        let Some(parent) = self.path.parent() else {
            return Ok(());
        };
        std::fs::create_dir_all(parent)?;
        let temporary = self.path.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(file).map_err(std::io::Error::other)?;
        std::fs::write(&temporary, bytes)?;
        std::fs::rename(temporary, &self.path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(name: &str, digest: &str, size: u64) -> OllamaModelInfo {
        OllamaModelInfo {
            name: name.into(),
            digest: digest.into(),
            size,
        }
    }

    fn temp_path() -> PathBuf {
        std::env::temp_dir().join(format!(
            "ai-router-model-catalog-{}.json",
            uuid::Uuid::new_v4()
        ))
    }

    #[test]
    fn persists_smallest_first_ranking_until_model_snapshot_changes() {
        let path = temp_path();
        let cache = OllamaCatalog::open(path.clone());
        let (ranked, changed) = cache.update(
            "http://ollama",
            vec![
                model("large:latest", "large-digest", 20),
                model("small:latest", "small-digest", 5),
            ],
        );
        assert_eq!(ranked, ["small:latest", "large:latest"]);
        assert!(changed);

        drop(cache);
        let cache = OllamaCatalog::open(path.clone());
        assert_eq!(cache.cached_names("http://ollama"), Some(ranked.clone()));
        let (same_order, changed) = cache.update(
            "http://ollama",
            vec![
                model("small:latest", "small-digest", 5),
                model("large:latest", "large-digest", 20),
            ],
        );
        assert_eq!(same_order, ranked);
        assert!(!changed);

        let (updated, changed) = cache.update(
            "http://ollama",
            vec![
                model("small:latest", "small-digest", 5),
                model("large:latest", "large-digest", 20),
                model("medium:latest", "medium-digest", 10),
            ],
        );
        assert_eq!(updated, ["small:latest", "medium:latest", "large:latest"]);
        assert!(changed);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn digest_and_size_changes_invalidate_the_saved_order() {
        let path = temp_path();
        let cache = OllamaCatalog::open(path.clone());
        cache.update("host", vec![model("m:latest", "digest-1", 5)]);
        let (_, changed) = cache.update("host", vec![model("m:latest", "digest-2", 5)]);
        assert!(changed);
        let (_, changed) = cache.update("host", vec![model("m:latest", "digest-2", 6)]);
        assert!(changed);
        let _ = std::fs::remove_file(path);
    }
}
