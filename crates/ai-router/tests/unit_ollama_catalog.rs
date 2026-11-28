//! Unit tests for `ai_router::ollama_catalog`, exercising the public API.

use super::*;

use std::path::PathBuf;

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
