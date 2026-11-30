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

#[tokio::test]
async fn catalog_serialization_errors_are_returned() -> std::io::Result<()> {
    struct FailsSerialization;
    impl serde::Serialize for FailsSerialization {
        fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            Err(serde::ser::Error::custom("intentional test failure"))
        }
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("models.json");
    let catalog = OllamaCatalog::open(path.clone());
    let error = catalog
        .persist_from(&Mutex::new(FailsSerialization))
        .await
        .expect_err("contents that cannot be serialized must not be persisted");
    assert!(
        error.to_string().contains("intentional test failure"),
        "the serialization error should be returned, got: {error}"
    );
    assert!(
        !path.exists(),
        "nothing should be written when serialization fails"
    );
    Ok(())
}

#[tokio::test]
async fn persists_smallest_first_ranking_until_model_snapshot_changes() -> std::io::Result<()> {
    let path = temp_path();
    let cache = OllamaCatalog::open(path.clone());
    let (ranked, changed) = cache
        .update(
            "http://ollama",
            vec![
                model("large:latest", "large-digest", 20),
                model("small:latest", "small-digest", 5),
            ],
        )
        .await;
    assert_eq!(ranked.as_ref(), ["small:latest", "large:latest"]);
    assert!(changed);

    drop(cache);
    let reopened = OllamaCatalog::open(path.clone());
    assert_eq!(
        reopened.cached_names("http://ollama"),
        Some(Arc::clone(&ranked))
    );
    let (same_order, unchanged) = reopened
        .update(
            "http://ollama",
            vec![
                model("small:latest", "small-digest", 5),
                model("large:latest", "large-digest", 20),
            ],
        )
        .await;
    assert_eq!(same_order, ranked);
    assert!(!unchanged);

    let (updated, grown) = reopened
        .update(
            "http://ollama",
            vec![
                model("small:latest", "small-digest", 5),
                model("large:latest", "large-digest", 20),
                model("medium:latest", "medium-digest", 10),
            ],
        )
        .await;
    assert_eq!(
        updated.as_ref(),
        ["small:latest", "medium:latest", "large:latest"]
    );
    assert!(grown);
    std::fs::remove_file(path)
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
fn an_unreadable_catalog_starts_empty() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    // Reading a directory fails with an error other than NotFound.
    let cache = OllamaCatalog::open(dir.path().to_path_buf());
    assert_eq!(cache.cached_names("host"), None);
    Ok(())
}

#[test]
fn a_malformed_catalog_starts_empty() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("models.json");
    std::fs::write(&path, b"{ not json")?;
    let cache = OllamaCatalog::open(path);
    assert_eq!(cache.cached_names("host"), None);
    Ok(())
}

#[test]
fn a_catalog_from_another_version_starts_empty() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("models.json");
    std::fs::write(
        &path,
        br#"{"version":2,"hosts":{"host":{"snapshot":[],"ranked":["a"]}}}"#,
    )?;
    let cache = OllamaCatalog::open(path);
    assert_eq!(cache.cached_names("host"), None);
    Ok(())
}

#[tokio::test]
async fn a_catalog_that_cannot_be_written_still_ranks_in_memory() -> std::io::Result<()> {
    let dir = std::env::temp_dir().join(format!(
        "ai-router-catalog-blocked-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir)?;
    let blocker = dir.join("not-a-directory");
    std::fs::write(&blocker, b"file")?;
    let cache = OllamaCatalog::open(blocker.join("models.json"));
    let (ranked, changed) = cache.update("host", vec![model("a:latest", "d", 1)]).await;
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
    assert_eq!(
        cache.cached_names("host"),
        Some(Arc::from(["a:latest".to_owned()]))
    );
    std::fs::remove_dir_all(&dir)
}

#[tokio::test]
async fn a_catalog_whose_temporary_file_cannot_be_written_still_ranks_in_memory()
-> std::io::Result<()> {
    let dir = std::env::temp_dir().join(format!(
        "ai-router-catalog-tmp-blocked-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("models.json");
    std::fs::create_dir_all(path.with_extension("json.tmp"))?;
    let cache = OllamaCatalog::open(path.clone());
    let (ranked, changed) = cache.update("host", vec![model("a:latest", "d", 1)]).await;
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
    assert!(!path.exists());
    std::fs::remove_dir_all(&dir)
}

#[tokio::test]
async fn a_catalog_that_cannot_be_renamed_into_place_still_ranks_in_memory() -> std::io::Result<()>
{
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("models.json");
    // A non-empty directory at the target path makes the final rename fail.
    std::fs::create_dir_all(path.join("occupied"))?;
    let blocked = OllamaCatalog::open(path);
    let (ranked, changed) = blocked
        .update("host", vec![model("a:latest", "d", 1)])
        .await;
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
    Ok(())
}

#[tokio::test]
async fn a_catalog_path_without_a_parent_is_kept_in_memory() {
    let cache = OllamaCatalog::open(PathBuf::new());
    let (ranked, changed) = cache.update("host", vec![model("a:latest", "d", 1)]).await;
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
}

#[tokio::test]
async fn digest_and_size_changes_invalidate_the_saved_order() -> std::io::Result<()> {
    let path = temp_path();
    let cache = OllamaCatalog::open(path.clone());
    let (_, first) = cache
        .update("host", vec![model("m:latest", "digest-1", 5)])
        .await;
    assert!(first);
    let (_, new_digest) = cache
        .update("host", vec![model("m:latest", "digest-2", 5)])
        .await;
    assert!(new_digest);
    let (_, new_size) = cache
        .update("host", vec![model("m:latest", "digest-2", 6)])
        .await;
    assert!(new_size);
    std::fs::remove_file(path)
}
