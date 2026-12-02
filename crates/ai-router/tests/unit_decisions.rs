#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::decisions`, exercising the public API.

use ai_router::config::{Config, CryptoError};
use ai_router::decisions::*;
use ai_router::router::{App, AppError};

use router_shared::{DecisionRecord, Tier};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

fn rec(i: u64) -> DecisionRecord {
    DecisionRecord {
        ts: i,
        requested_model: "auto".into(),
        backend: None,
        model: None,
        tier: Some(Tier::Local),
        profile: None,
        reason: "r".into(),
        estimated_tokens: 1,
        has_tools: false,
        min_tier: Some(Tier::Local),
        stats: None,
        prompt: format!("p{i}"),
        ok: true,
    }
}

#[test]
fn writes_jsonl_with_private_permissions() {
    let dir = tempfile::tempdir().expect("a temp dir should be created");
    let path = dir.path().join("sub/decisions.jsonl");
    let log = DecisionLog::new(Some(path.clone()));
    assert_eq!(
        log.path(),
        Some(path.as_path()),
        "the log should report its path"
    );
    log.record(rec(1));
    log.record(rec(2));
    assert_eq!(log.recent().len(), 2);
    // Dropping the log flushes the writer thread.
    drop(log);
    let text = std::fs::read_to_string(&path).expect("the log file should exist");
    let lines: Vec<DecisionRecord> = text
        .lines()
        .map(|l| serde_json::from_str(l).expect("every line should be one record"))
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[1].prompt, "p2");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&path)
                .expect("the log file should exist")
                .permissions()
                .mode()
                & 0o777,
            0o600,
            "the log should be readable by its owner only"
        );
    }
}

#[test]
fn a_log_that_cannot_be_written_is_reported_and_requests_go_on() {
    let dir = tempfile::tempdir().expect("a temp dir should be created");
    // A directory cannot be created below a regular file.
    let blocker = dir.path().join("blocker");
    std::fs::write(&blocker, "not a directory").expect("the blocker file should be written");
    // An empty path has no parent directory to create and cannot be opened.
    for path in [blocker.join("sub/decisions.jsonl"), PathBuf::new()] {
        let log = DecisionLog::new(Some(path));
        log.record(rec(7));
        assert_eq!(log.recent().len(), 1, "the record should still be kept");
    }
}

#[cfg(unix)]
#[test]
fn an_existing_log_with_wider_permissions_is_tightened() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().expect("a temp dir should be created");
    let path = dir.path().join("decisions.jsonl");
    std::fs::write(&path, "").expect("the log file should be created");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644))
        .expect("the log file mode should be set");
    DecisionLog::new(Some(path.clone())).record(rec(1));
    assert_eq!(
        std::fs::metadata(&path)
            .expect("the log file should exist")
            .permissions()
            .mode()
            & 0o777,
        0o600,
        "the existing log should be tightened to its owner"
    );
}

#[cfg(unix)]
#[test]
fn a_log_whose_permissions_cannot_be_tightened_is_still_written() {
    use std::os::unix::fs::MetadataExt;
    // A character device reports a wider mode, and only its owner (root) may change it.
    let device = Path::new("/dev/null");
    let probe = tempfile::NamedTempFile::new().expect("a temp file should be created");
    let own_uid = probe
        .as_file()
        .metadata()
        .expect("the temp file should have metadata")
        .uid();
    let device_meta = std::fs::metadata(device).expect("/dev/null should exist");
    // Never run as the device owner: the tightening would then succeed on /dev/null.
    if device_meta.uid() == own_uid {
        return;
    }
    let log = DecisionLog::new(Some(device.to_path_buf()));
    log.record(rec(4));
    drop(log);
    assert_eq!(
        std::fs::metadata(device)
            .expect("/dev/null should still exist")
            .uid(),
        device_meta.uid(),
        "the device should be left as it was"
    );
}

#[test]
fn io_decision_log_errors_preserve_the_kind_and_os_code() {
    let source = std::io::Error::from_raw_os_error(28);
    let error = DecisionLogError::from(source);
    assert_eq!(
        error.kind(),
        Some(std::io::ErrorKind::StorageFull),
        "filesystem errors should retain their I/O kind"
    );
    assert_eq!(
        error.raw_os_error(),
        Some(28),
        "filesystem errors should retain their operating-system code"
    );
}

#[test]
fn crypto_decision_log_errors_have_no_io_kind_or_os_code() {
    let error = DecisionLogError::from(CryptoError::Format);
    assert_eq!(error.kind(), None, "crypto failures are not I/O errors");
    assert_eq!(
        error.raw_os_error(),
        None,
        "crypto failures have no operating-system error code"
    );
}

const LOG_SECRET_ENV: &str = "AI_ROUTER_DECISION_LOG_TEST_SECRET";

fn run_with_log_secret(test: &str) -> bool {
    const CHILD: &str = "AI_ROUTER_DECISION_LOG_TEST";
    if std::env::var_os(CHILD).as_deref() == Some(std::ffi::OsStr::new(test)) {
        return false;
    }
    let output = std::process::Command::new(
        std::env::current_exe().expect("the test executable should be available"),
    )
    .args(["--exact", test, "--nocapture"])
    .env(CHILD, test)
    .env(LOG_SECRET_ENV, "decision-log-validation-fixture")
    .output()
    .expect("the encrypted-log test process should start");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{test}: {stdout}\n{stderr}");
    assert!(
        stdout.contains("1 passed; 0 failed; 0 ignored"),
        "the child must run the requested test: {stdout}\n{stderr}"
    );
    true
}

fn encrypted_config(dir: &Path, path: &Path) -> Config {
    let mut cfg = Config::from_toml_str(include_str!("../../../config.example.toml"))
        .expect("the example configuration should parse");
    cfg.server.auth_secret_env = Some(LOG_SECRET_ENV.into());
    cfg.server.encrypt_storage = true;
    cfg.router.log_decisions = path.display().to_string();
    cfg.router.ollama_catalog_path = dir.join("catalog.json").display().to_string();
    cfg.cache = None;
    cfg
}

fn rejected_log(cfg: Config) -> DecisionLogError {
    match App::new(cfg) {
        Err(AppError::DecisionLog(error)) => error,
        Err(error) => panic!("startup must fail specifically for the decision log: {error}"),
        Ok(_) => panic!("the invalid decision log must prevent startup"),
    }
}

#[test]
fn encrypted_log_validation_preserves_typed_causes_and_existing_bytes() {
    use std::error::Error;

    if run_with_log_secret("encrypted_log_validation_preserves_typed_causes_and_existing_bytes") {
        return;
    }
    let dir = tempfile::tempdir().expect("the encrypted-log directory should be created");
    let path = dir.path().join("decisions.jsonl");
    let cfg = encrypted_config(dir.path(), &path);
    let app = App::new(cfg.clone()).expect("a missing encrypted log should be accepted");
    app.log.record(rec(1));
    drop(app);
    let original = std::fs::read_to_string(&path).expect("the encrypted log should be flushed");
    let encoded = original
        .strip_prefix("ai-router-v1:")
        .expect("records should carry the encrypted prefix");
    let uppercase = format!("ai-router-v1:{}", encoded.to_ascii_uppercase());
    std::fs::write(&path, &uppercase).expect("the uppercase envelope should be written");
    let reopened = App::new(cfg.clone()).expect("uppercase hex should authenticate");
    reopened.log.record(rec(2));
    drop(reopened);
    let appended = std::fs::read_to_string(&path).expect("the appended log should be readable");
    assert!(
        appended.starts_with(&uppercase),
        "existing bytes must be preserved"
    );
    assert_eq!(
        appended.lines().count(),
        2,
        "one encrypted record should be appended"
    );
    drop(App::new(cfg.clone()).expect("every appended record should authenticate"));

    for (record, authentication_failure) in [
        ("plaintext sentinel\n".to_owned(), false),
        ("ai-router-v1:01\n".to_owned(), false),
        (format!("ai-router-v1:{}\n", "0".repeat(59)), false),
        (format!("ai-router-v1:g{}\n", "0".repeat(57)), false),
        (format!("ai-router-v1:0g{}\n", "0".repeat(56)), false),
        (format!("ai-router-v1:{}\n", "00".repeat(29)), false),
        (format!("ai-router-v1:01{}", "00".repeat(28)), true),
    ] {
        let contents = format!("{original}{record}");
        std::fs::write(&path, &contents).expect("the malformed record should be written");
        let error = rejected_log(cfg.clone());
        assert_eq!(error.kind(), Some(std::io::ErrorKind::InvalidData));
        assert_eq!(error.raw_os_error(), None);
        assert!(
            error
                .to_string()
                .contains("refusing to append encrypted records")
        );
        assert!(!error.to_string().contains("plaintext sentinel"));
        let source = error
            .source()
            .expect("the validation error should retain its cause")
            .downcast_ref::<CryptoError>()
            .expect("the cause should remain a typed crypto error");
        if authentication_failure {
            assert!(matches!(source, CryptoError::Open(_)), "{source:?}");
        } else {
            assert!(matches!(source, CryptoError::Format), "{source:?}");
        }
        assert_eq!(
            std::fs::read_to_string(&path).expect("rejected bytes should remain readable"),
            contents,
            "rejection must not rewrite or append to any existing record"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn encrypted_log_open_and_read_errors_preserve_filesystem_details() {
    if run_with_log_secret("encrypted_log_open_and_read_errors_preserve_filesystem_details") {
        return;
    }
    let dir = tempfile::tempdir().expect("the encrypted-log directory should be created");
    let blocker = dir.path().join("blocker");
    std::fs::write(&blocker, "not a directory").expect("the path blocker should be written");
    for (path, kind) in [
        (
            blocker.join("decisions.jsonl"),
            std::io::ErrorKind::NotADirectory,
        ),
        (dir.path().to_path_buf(), std::io::ErrorKind::IsADirectory),
    ] {
        let error = rejected_log(encrypted_config(dir.path(), &path));
        assert_eq!(error.kind(), Some(kind));
        assert!(
            error.raw_os_error().is_some(),
            "filesystem errors retain their OS code"
        );
        assert!(matches!(error, DecisionLogError::Io(_)));
    }
    assert_eq!(
        std::fs::read_to_string(blocker).expect("the blocker should remain readable"),
        "not a directory",
        "failed log opens must not modify other files"
    );
}

#[test]
fn decision_records_round_trip_boundary_values_and_escaped_text() {
    let dir = tempfile::tempdir().expect("the log directory should be created");
    let path = dir.path().join("decisions.jsonl");
    let mut record = rec(u64::MAX);
    record.estimated_tokens = usize::MAX;
    record.stats = Some(router_shared::scorer::Measures {
        chars: usize::MAX,
        files: usize::MAX,
        code_lines: usize::MAX,
    });
    record.backend = Some("backend\n\"quoted\"".into());
    record.model = Some("model\\with\ttabs".into());
    record.profile = Some("unicode: \u{1f980}".into());
    record.prompt = "\0\n\r\t\"\\\u{1f980}".into();
    let log = DecisionLog::new(Some(path.clone()));
    log.record(record.clone());
    drop(log);
    let contents = std::fs::read_to_string(path).expect("the log should be flushed");
    assert_eq!(
        contents.lines().count(),
        1,
        "embedded newlines must be escaped"
    );
    assert_eq!(
        serde_json::from_str::<DecisionRecord>(&contents)
            .expect("the full record should deserialize"),
        record,
        "serialization must preserve every boundary value"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn a_full_device_does_not_lose_recent_decisions() {
    let log = DecisionLog::new(Some(PathBuf::from("/dev/full")));
    log.record(rec(8));
    assert_eq!(
        log.recent().len(),
        1,
        "a decision stays available in memory when disk writes fail"
    );
    drop(log);
}

#[test]
fn ring_buffer_is_bounded_and_disabled_log_still_tracks_recent() {
    let log = DecisionLog::new(None);
    assert_eq!(log.path(), None, "a disabled log has no path");
    for i in 0..55 {
        log.record(rec(i));
    }
    let r = log.recent();
    assert_eq!(
        r.len(),
        50,
        "only the 50 most recent decisions should be kept"
    );
    assert_eq!(r[0].ts, 5, "the oldest decisions should be dropped first");
}

/// Marks the log path of the test whose writer thread must fail.
const DOOMED: &str = "doomed-decision-log";

/// Log lines written through the global subscriber of this test binary.
static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// A log sink that keeps every line, and panics on the writer thread's report about the
/// doomed log: that stands in for a writer thread that dies.
struct Tripwire;

impl std::io::Write for Tripwire {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let line = String::from_utf8_lossy(buf).into_owned();
        let doomed = line.contains(DOOMED) && line.contains("cannot write decision log");
        LOGGED.lock().expect("the log lock").push(line);
        assert!(!doomed, "the writer thread of the doomed log dies here");
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn logged(fragment: &str) -> bool {
    LOGGED
        .lock()
        .expect("the log lock")
        .iter()
        .any(|line| line.contains(fragment))
}

#[test]
fn a_dead_writer_thread_is_reported_and_recent_decisions_are_still_kept() {
    let subscriber = tracing_subscriber::fmt()
        .with_writer(|| Tripwire)
        .with_ansi(false)
        .finish();
    tracing::subscriber::set_global_default(subscriber)
        .expect("only this test installs a global subscriber");
    let dir = tempfile::tempdir().expect("a temp dir should be created");
    let blocker = dir.path().join("blocker");
    std::fs::write(&blocker, "not a directory").expect("the blocker file should be written");
    let log = DecisionLog::new(Some(blocker.join(DOOMED).join("decisions.jsonl")));
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut sent = 0;
    while !logged("decision log writer has stopped") {
        assert!(
            Instant::now() < deadline,
            "a record sent after the writer died should be reported"
        );
        log.record(rec(sent));
        sent += 1;
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        !log.recent().is_empty(),
        "recent decisions should still be kept"
    );
    drop(log);
    assert!(
        logged("decision log writer stopped after a panic"),
        "dropping the log should report the writer's panic"
    );
}
