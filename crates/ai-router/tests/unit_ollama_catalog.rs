#![allow(clippy::expect_used)]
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
fn catalog_serialization_errors_are_returned() {
    struct FailsSerialization;
    impl serde::Serialize for FailsSerialization {
        fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            Err(serde::ser::Error::custom("intentional test failure"))
        }
    }
    assert!(serialize_catalog(&FailsSerialization).is_err());
    assert!(
        persist_serialized(
            std::path::Path::new("unused.json.tmp"),
            std::path::Path::new("unused.json"),
            &FailsSerialization,
        )
        .is_err()
    );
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
    assert_eq!(ranked.as_ref(), ["small:latest", "large:latest"]);
    assert!(changed);

    drop(cache);
    let cache = OllamaCatalog::open(path.clone());
    assert_eq!(
        cache.cached_names("http://ollama"),
        Some(Arc::clone(&ranked))
    );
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
    assert_eq!(
        updated.as_ref(),
        ["small:latest", "medium:latest", "large:latest"]
    );
    assert!(changed);
    let _ = std::fs::remove_file(path);
}

#[test]
fn the_default_catalog_lives_under_the_data_directory() -> std::io::Result<()> {
    let path = OllamaCatalog::default_path();
    assert!(
        path.ends_with("ai-router/ollama-models.json"),
        "{}",
        path.display()
    );
    let _catalog = OllamaCatalog::open_default();
    Ok(())
}

#[test]
fn a_catalog_that_cannot_be_written_still_ranks_in_memory() -> std::io::Result<()> {
    let dir = std::env::temp_dir().join(format!(
        "ai-router-catalog-blocked-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir)?;
    let blocker = dir.join("not-a-directory");
    std::fs::write(&blocker, b"file")?;
    let cache = OllamaCatalog::open(blocker.join("models.json"));
    let (ranked, changed) = cache.update("host", vec![model("a:latest", "d", 1)]);
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
    assert_eq!(
        cache.cached_names("host"),
        Some(Arc::from(["a:latest".to_owned()]))
    );
    std::fs::remove_dir_all(&dir)
}

#[test]
fn a_catalog_whose_temporary_file_cannot_be_written_still_ranks_in_memory() -> std::io::Result<()> {
    let dir = std::env::temp_dir().join(format!(
        "ai-router-catalog-tmp-blocked-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("models.json");
    std::fs::create_dir_all(path.with_extension("json.tmp"))?;
    let cache = OllamaCatalog::open(path.clone());
    let (ranked, changed) = cache.update("host", vec![model("a:latest", "d", 1)]);
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
    assert!(!path.exists());
    std::fs::remove_dir_all(&dir)
}

#[test]
fn a_catalog_path_without_a_parent_is_kept_in_memory() {
    let cache = OllamaCatalog::open(PathBuf::new());
    let (ranked, changed) = cache.update("host", vec![model("a:latest", "d", 1)]);
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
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
