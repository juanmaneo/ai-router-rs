#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::decisions`, exercising the public API.

use super::*;

use router_shared::Tier;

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
    let dir =
        std::env::temp_dir().join(format!("ai-router-test-{}", uuid::Uuid::new_v4().simple()));
    let path = dir.join("sub/decisions.jsonl");
    let log = DecisionLog::new(Some(path.clone()));
    log.record(rec(1));
    log.record(rec(2));
    assert_eq!(log.recent().len(), 2);
    // Dropping the log flushes the writer thread.
    drop(log);
    let text = std::fs::read_to_string(&path).expect("test setup failed");
    let lines: Vec<DecisionRecord> = text
        .lines()
        .map(|l| serde_json::from_str(l).expect("test setup failed"))
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[1].prompt, "p2");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&path)
                .expect("test setup failed")
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }
    std::fs::remove_dir_all(dir).expect("removing the test dir");
}

#[test]
fn a_log_that_cannot_be_written_is_reported_and_requests_go_on() {
    let dir =
        std::env::temp_dir().join(format!("ai-router-test-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).expect("test setup failed");
    // A directory cannot be created below a regular file.
    let blocker = dir.join("blocker");
    std::fs::write(&blocker, "not a directory").expect("test setup failed");
    for path in [blocker.join("sub/decisions.jsonl"), PathBuf::new()] {
        let log = DecisionLog::new(Some(path));
        log.record(rec(7));
        assert_eq!(log.recent().len(), 1);
    }
    std::fs::remove_dir_all(dir).expect("removing the test dir");
}

#[cfg(unix)]
#[test]
fn an_existing_log_with_wider_permissions_is_tightened() {
    use std::os::unix::fs::PermissionsExt;
    let dir =
        std::env::temp_dir().join(format!("ai-router-test-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).expect("test setup failed");
    let path = dir.join("decisions.jsonl");
    std::fs::write(&path, "").expect("test setup failed");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644))
        .expect("test setup failed");
    DecisionLog::new(Some(path.clone())).record(rec(1));
    assert_eq!(
        std::fs::metadata(&path)
            .expect("test setup failed")
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    std::fs::remove_dir_all(dir).expect("removing the test dir");
}

#[test]
fn write_line_reports_serialization_failures() {
    struct FailsSerialization;
    impl serde::Serialize for FailsSerialization {
        fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            Err(serde::ser::Error::custom("intentional test failure"))
        }
    }
    let path = std::env::temp_dir().join(format!(
        "ai-router-decision-serialize-{}.jsonl",
        std::process::id()
    ));
    let mut file = std::fs::File::create(&path).expect("test setup failed");
    assert!(write_line(&mut file, &FailsSerialization).is_err());
    drop(file);
    std::fs::remove_file(path).expect("test cleanup failed");
}

#[test]
fn a_stopped_writer_is_reported_and_recent_decisions_are_still_kept() {
    let (sender, receiver) = std::sync::mpsc::channel();
    drop(receiver);
    let log = DecisionLog {
        path: None,
        recent: Mutex::new(VecDeque::new()),
        sender: Some(sender),
        writer: Some(std::thread::spawn(|| {
            std::panic::panic_any("intentional writer failure");
        })),
    };
    log.record(rec(3));
    assert_eq!(log.recent().len(), 1);
    drop(log);
}

#[cfg(unix)]
#[test]
fn a_log_whose_permissions_cannot_be_tightened_is_still_written() {
    use std::os::unix::fs::MetadataExt;
    // A character device reports a wider mode, and only its owner (root) may change it.
    let device = Path::new("/dev/null");
    let probe = std::env::temp_dir().join(format!(
        "ai-router-decision-owner-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::write(&probe, "").expect("test setup failed");
    let own_uid = std::fs::metadata(&probe).expect("test setup failed").uid();
    std::fs::remove_file(&probe).expect("test cleanup failed");
    let Ok(device_meta) = std::fs::metadata(device) else {
        return;
    };
    // Never run as the device owner: the tightening would then succeed on /dev/null.
    if device_meta.uid() == own_uid {
        return;
    }
    let mut file = None;
    let written = append(&mut file, device, &rec(4));
    assert!(written.is_ok(), "{written:?}");
    assert!(file.is_some());
}

#[test]
fn ring_buffer_is_bounded_and_disabled_log_still_tracks_recent() {
    let log = DecisionLog::new(None);
    let total = u64::try_from(RECENT).expect("RECENT fits in u64") + 5;
    for i in 0..total {
        log.record(rec(i));
    }
    let r = log.recent();
    assert_eq!(r.len(), 50);
    assert_eq!(r[0].ts, 5);
}
