#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::ollama_catalog`, exercising the public API.
//!
//! The catalog is opened the way production opens it: `App::new` reads the
//! file named by `router.ollama_catalog_path`. A subscriber installed once per
//! process captures the warnings about catalogs that cannot be read or written.
//! A subprocess also checks their `log` fallback before any subscriber is installed.

use ai_router::config::Config;
use ai_router::ollama_catalog::*;
use ai_router::router::App;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Everything the subscriber has written so far.
#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Captured {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().expect("the captured log lock")).into_owned()
    }

    /// Whether a warning about `path` containing `fragment` was logged.
    fn warned(&self, fragment: &str, path: &Path) -> bool {
        let path_text = path.display().to_string();
        self.text().lines().any(|line| {
            line.contains("WARN") && line.contains(fragment) && line.contains(&path_text)
        })
    }
}

impl Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .expect("the captured log lock")
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl log::Log for Captured {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() == log::Level::Warn && metadata.target() == "ai_router::ollama_catalog"
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            let mut writer = self.clone();
            writeln!(
                writer,
                "{} {}: {}",
                record.level(),
                record.target(),
                record.args()
            )
            .expect("the catalog warning should be captured");
        }
    }

    fn flush(&self) {}
}

/// Installs the warning-level subscriber once for this process and returns what it writes.
fn install() -> Captured {
    static LOG: OnceLock<Captured> = OnceLock::new();
    LOG.get_or_init(|| {
        let log = Captured::default();
        let writer = log.clone();
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::WARN)
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .init();
        log
    })
    .clone()
}

fn model(name: &str, digest: &str, size: u64) -> OllamaModelInfo {
    OllamaModelInfo {
        name: name.into(),
        digest: digest.into(),
        size,
    }
}

/// Opens the catalog stored at `path` through application startup.
fn open(path: &Path) -> OllamaCatalog {
    let mut cfg = Config::from_toml_str(
        r#"
[router]
log_decisions = ""

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["http://127.0.0.1:9"]
models = ["m"]

[[provider.definition]]
name = "unused"
enabled = false
backend = "openai"

[[profiles]]
name = "standard"

  [[profiles.stages]]
  name = "standard-disabled"
  provider = "unused"
  model = "gpt-6-luna"

[[profiles]]
name = "extra"

  [[profiles.stages]]
  name = "extra-disabled"
  provider = "unused"
  model = "gpt-6-luna"

[[profiles]]
name = "max"

  [[profiles.stages]]
  name = "max-disabled"
  provider = "unused"
  model = "gpt-6-luna"
"#,
    )
    .expect("the minimal configuration should be valid");
    cfg.router.ollama_catalog_path = path
        .to_str()
        .expect("temporary paths should be UTF-8")
        .to_owned();
    App::new(cfg)
        .expect("the application should start")
        .ollama_catalog
}

fn temp_path() -> PathBuf {
    std::env::temp_dir().join(format!(
        "ai-router-model-catalog-{}.json",
        uuid::Uuid::new_v4()
    ))
}

#[tokio::test]
async fn persists_smallest_first_ranking_until_model_snapshot_changes() -> std::io::Result<()> {
    let path = temp_path();
    let cache = open(&path);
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
    let reopened = open(&path);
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
fn the_default_catalog_lives_under_the_data_directory() {
    let path = OllamaCatalog::default_path();
    assert!(
        path.ends_with("ai-router/ollama-models.json"),
        "{}",
        path.display()
    );
}

#[test]
fn an_unreadable_catalog_starts_empty() -> std::io::Result<()> {
    let log = install();
    let dir = tempfile::tempdir()?;
    // Reading a directory fails with an error other than NotFound.
    let cache = open(dir.path());
    assert_eq!(cache.cached_names("host"), None);
    assert!(
        log.warned("cannot read Ollama model catalog", dir.path()),
        "{}",
        log.text()
    );
    Ok(())
}

#[test]
fn a_missing_catalog_starts_empty_without_a_warning() -> std::io::Result<()> {
    let log = install();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("models.json");
    let cache = open(&path);
    assert_eq!(cache.cached_names("host"), None);
    assert!(
        !log.text().contains(&path.display().to_string()),
        "{}",
        log.text()
    );
    Ok(())
}

#[test]
fn a_malformed_catalog_starts_empty() -> std::io::Result<()> {
    let log = install();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("models.json");
    std::fs::write(&path, b"{ not json")?;
    let cache = open(&path);
    assert_eq!(cache.cached_names("host"), None);
    assert!(
        log.warned("ignoring malformed Ollama model catalog", &path),
        "{}",
        log.text()
    );
    Ok(())
}

#[test]
fn catalog_warnings_reach_log_without_a_subscriber() -> std::io::Result<()> {
    // Tracing's log fallback requires that no subscriber has ever been installed.
    // A fresh process isolates it from the other tests' global subscriber.
    const CHILD: &str = "AI_ROUTER_CATALOG_LOG_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                stringify!(catalog_warnings_reach_log_without_a_subscriber),
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "catalog warning child failed: {}\nstdout:\n{stdout}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("test result: ok. 1 passed;"),
            "the catalog warning child test should actually run:\n{stdout}"
        );
        return Ok(());
    }

    assert!(
        !tracing::dispatcher::has_been_set(),
        "the log fallback requires a process without a tracing subscriber"
    );
    static LOGGER: OnceLock<Captured> = OnceLock::new();
    let log = LOGGER.get_or_init(Captured::default);
    log::set_logger(log).expect("the child should have no logger installed");
    log::set_max_level(log::LevelFilter::Warn);

    let dir = tempfile::tempdir()?;
    let unreadable = open(dir.path());
    assert_eq!(unreadable.cached_names("host"), None);
    assert!(
        log.warned("cannot read Ollama model catalog", dir.path()),
        "the unreadable catalog should warn through log: {}",
        log.text()
    );

    let malformed_path = dir.path().join("malformed.json");
    std::fs::write(&malformed_path, b"{ not json")?;
    let malformed = open(&malformed_path);
    assert_eq!(malformed.cached_names("host"), None);
    assert!(
        log.warned("ignoring malformed Ollama model catalog", &malformed_path),
        "the malformed catalog should warn through log: {}",
        log.text()
    );

    let unwritable_path = malformed_path.join("models.json");
    let unwritable = open(&unwritable_path);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let (ranked, changed) =
        runtime.block_on(unwritable.update("host", vec![model("a:latest", "d", 1)]));
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
    assert!(
        log.warned("could not persist Ollama model catalog", &unwritable_path),
        "the unwritable catalog should warn through log: {}",
        log.text()
    );
    assert!(
        !tracing::dispatcher::has_been_set(),
        "catalog startup should not install a tracing subscriber"
    );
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
    let cache = open(&path);
    assert_eq!(cache.cached_names("host"), None);
    Ok(())
}

#[tokio::test]
async fn a_catalog_that_cannot_be_written_still_ranks_in_memory() -> std::io::Result<()> {
    let log = install();
    let dir = tempfile::tempdir()?;
    let blocker = dir.path().join("not-a-directory");
    std::fs::write(&blocker, b"file")?;
    let path = blocker.join("models.json");
    let cache = open(&path);
    let (ranked, changed) = cache.update("host", vec![model("a:latest", "d", 1)]).await;
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
    assert_eq!(
        cache.cached_names("host"),
        Some(Arc::from(["a:latest".to_owned()]))
    );
    assert!(
        log.warned("could not persist Ollama model catalog", &path),
        "{}",
        log.text()
    );
    Ok(())
}

#[tokio::test]
async fn a_catalog_whose_temporary_file_cannot_be_written_still_ranks_in_memory()
-> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("models.json");
    std::fs::create_dir_all(path.with_extension("json.tmp"))?;
    let cache = open(&path);
    let (ranked, changed) = cache.update("host", vec![model("a:latest", "d", 1)]).await;
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
    assert!(!path.exists());
    Ok(())
}

#[tokio::test]
async fn a_catalog_that_cannot_be_renamed_into_place_still_ranks_in_memory() -> std::io::Result<()>
{
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("models.json");
    // A non-empty directory at the target path makes the final rename fail.
    std::fs::create_dir_all(path.join("occupied"))?;
    let blocked = open(&path);
    let (ranked, changed) = blocked
        .update("host", vec![model("a:latest", "d", 1)])
        .await;
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
    assert!(path.is_dir(), "the blocking directory should be untouched");
    Ok(())
}

#[tokio::test]
async fn a_catalog_path_without_a_parent_is_kept_in_memory() {
    // The filesystem root has no parent, so nothing is persisted.
    let cache = open(Path::new("/"));
    let (ranked, changed) = cache.update("host", vec![model("a:latest", "d", 1)]).await;
    assert_eq!(ranked.as_ref(), ["a:latest"]);
    assert!(changed);
}

#[tokio::test]
async fn digest_and_size_changes_invalidate_the_saved_order() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let cache = open(&dir.path().join("models.json"));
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
    Ok(())
}
