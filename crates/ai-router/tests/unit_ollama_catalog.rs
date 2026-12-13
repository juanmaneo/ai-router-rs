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

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Captured {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().expect("the captured log lock")).into_owned()
    }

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
models = [{ id = "gpt-6-luna" }]

[[profiles]]
name = "standard"

  [[profiles.stages]]
  name = "standard-disabled"
  provider = "unused"
  alternate_providers = ["anthropic"]
  model = "gpt-6-luna"

[[profiles]]
name = "medium"

  [[profiles.stages]]
  name = "medium-disabled"
  provider = "unused"
  alternate_providers = ["anthropic"]
  model = "gpt-6-luna"

[[profiles]]
name = "extra"

  [[profiles.stages]]
  name = "extra-disabled"
  provider = "unused"
  alternate_providers = ["anthropic"]
  model = "gpt-6-luna"

[[profiles]]
name = "max"

  [[profiles.stages]]
  name = "max-disabled"
  provider = "unused"
  alternate_providers = ["anthropic"]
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

    let unsupported_path = dir.path().join("unsupported.json");
    std::fs::write(
        &unsupported_path,
        br#"{"version":2,"hosts":{"host":{"snapshot":[],"ranked":["stale"]}}}"#,
    )?;
    let unsupported = open(&unsupported_path);
    assert_eq!(
        unsupported.cached_names("host"),
        None,
        "an unsupported version must not reuse its saved rankings"
    );
    assert!(
        log.warned(
            "ignoring unsupported Ollama model catalog version 2",
            &unsupported_path
        ),
        "the unsupported version and path should reach log: {}",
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
    let shutdown_path = dir.path().join("shutdown.json");
    assert_writer_shutdown_preserves_ranking(&shutdown_path, log)?;
    assert!(
        !tracing::dispatcher::has_been_set(),
        "catalog startup should not install a tracing subscriber"
    );
    Ok(())
}

#[test]
fn a_catalog_from_another_version_starts_empty() -> std::io::Result<()> {
    let log = install();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("models.json");
    std::fs::write(
        &path,
        br#"{"version":2,"hosts":{"host":{"snapshot":[],"ranked":["a"]}}}"#,
    )?;
    let cache = open(&path);
    assert_eq!(cache.cached_names("host"), None);
    assert!(
        log.warned("ignoring unsupported Ollama model catalog version 2", &path),
        "version recovery should explain why the saved catalog was ignored: {}",
        log.text()
    );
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_writers_persist_the_latest_snapshot_of_every_host() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("models.json");
    let cache = open(&path);
    let updates = (0..64).map(|index| {
        let catalog = &cache;
        async move {
            catalog
                .update(
                    &format!("host-{}", index % 8),
                    vec![model(&format!("model-{index}"), "digest", index + 1)],
                )
                .await
        }
    });
    let results = futures_util::future::join_all(updates).await;
    assert!(
        results.iter().all(|(_, changed)| *changed),
        "each distinct snapshot should be recorded"
    );
    let reopened = open(&path);
    for index in 0..8 {
        let host = format!("host-{index}");
        assert_eq!(
            reopened.cached_names(&host),
            cache.cached_names(&host),
            "the last serialized write must contain the latest in-memory snapshot for {host}"
        );
    }
    Ok(())
}

#[test]
fn cancelling_an_update_does_not_cancel_its_owned_disk_write() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("models.json");
    let cache = open(&path);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()?;
    runtime.block_on(async {
        let (release, released) = std::sync::mpsc::channel();
        let (started, waiting) = tokio::sync::oneshot::channel();
        let blocker = tokio::task::spawn_blocking(move || {
            started.send(()).expect("the test should await the blocker");
            released
                .recv()
                .expect("the test should release the blocker");
        });
        waiting.await.expect("the blocking pool should be occupied");
        let mut update = Box::pin(cache.update("host", vec![model("saved", "digest", 1)]));
        assert!(
            futures_util::poll!(&mut update).is_pending(),
            "persistence should wait for the occupied blocking pool"
        );
        drop(update);
        release
            .send(())
            .expect("the blocker should still be waiting");
        blocker.await.expect("the blocker should exit normally");
    });
    // Runtime shutdown joins blocking work, including the write whose awaiter was cancelled.
    drop(runtime);
    assert_eq!(
        open(&path).cached_names("host").as_deref(),
        Some(["saved".to_owned()].as_slice()),
        "cancelling the caller must not abandon the queued atomic write"
    );
    Ok(())
}

fn assert_writer_shutdown_preserves_ranking(path: &Path, log: &Captured) -> std::io::Result<()> {
    let cache = open(path);
    let runtime = tokio::runtime::Builder::new_current_thread().build()?;
    let handle = runtime.handle().clone();
    drop(runtime);

    // A retained handle can poll a future after shutdown, but cannot start its disk worker.
    let (ranked, changed) = handle.block_on(cache.update("host", vec![model("saved", "d", 1)]));
    assert!(changed, "the update must still record the new snapshot");
    assert_eq!(
        ranked.as_ref(),
        ["saved"],
        "ranking does not require disk I/O"
    );
    assert_eq!(
        cache.cached_names("host"),
        Some(ranked),
        "a cancelled writer must leave the in-memory catalog usable"
    );
    assert!(!path.exists(), "shutdown must prevent the queued write");
    assert!(
        log.warned("Ollama model catalog writer failed", path),
        "a worker that cannot run must report the failure and catalog path: {}",
        log.text()
    );
    Ok(())
}

#[test]
fn a_shutdown_writer_warns_and_preserves_the_in_memory_snapshot() -> std::io::Result<()> {
    let log = install();
    let dir = tempfile::tempdir()?;
    assert_writer_shutdown_preserves_ranking(&dir.path().join("models.json"), &log)
}

#[cfg(target_os = "linux")]
#[test]
fn disk_full_during_serialization_or_flush_preserves_the_last_saved_catalog() -> std::io::Result<()>
{
    let log = install();
    let runtime = tokio::runtime::Builder::new_current_thread().build()?;
    // The short document fails during flush; the long one exhausts the buffer while serializing.
    for name in ["new".to_owned(), "long".repeat(8192)] {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("models.json");
        let cache = open(&path);
        runtime.block_on(cache.update("host", vec![model("saved", "old", 1)]));
        let saved = std::fs::read(&path)?;
        std::os::unix::fs::symlink("/dev/full", path.with_extension("json.tmp"))?;

        let (ranked, changed) =
            runtime.block_on(cache.update("host", vec![model(&name, "new", 2)]));
        assert!(
            changed,
            "disk failure must not discard the new in-memory snapshot"
        );
        assert_eq!(
            ranked.as_ref(),
            [name],
            "the new ranking should remain usable"
        );
        assert_eq!(cache.cached_names("host"), Some(ranked));
        assert_eq!(
            std::fs::read(&path)?,
            saved,
            "an incomplete write must never replace the last complete catalog"
        );
        assert_eq!(
            open(&path).cached_names("host").as_deref(),
            Some(["saved".to_owned()].as_slice()),
            "a new process should still recover the last successfully saved ranking"
        );
        assert!(
            log.warned("could not persist Ollama model catalog", &path),
            "disk exhaustion must report the catalog path: {}",
            log.text()
        );
    }
    Ok(())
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
