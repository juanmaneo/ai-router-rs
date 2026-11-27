//! Decision log: an append-only JSONL file (mode 0600) plus a small in-memory
//! ring buffer for `/v1/router/status`. The file doubles as training data for
//! the routing weights (`router-model fit`).

use crate::sync::lock;
use crate::warn;
use router_shared::DecisionRecord;
use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const RECENT: usize = 50;

pub struct DecisionLog {
    path: Option<PathBuf>,
    recent: Mutex<VecDeque<DecisionRecord>>,
    file: Mutex<Option<std::fs::File>>,
}

impl DecisionLog {
    pub fn new(path: Option<PathBuf>) -> Self {
        DecisionLog {
            path,
            recent: Mutex::new(VecDeque::new()),
            file: Mutex::new(None),
        }
    }

    pub fn path(&self) -> Option<&PathBuf> {
        self.path.as_ref()
    }

    pub fn recent(&self) -> Vec<DecisionRecord> {
        lock(&self.recent).iter().cloned().collect()
    }

    /// Records a decision. File I/O errors are logged, never propagated: the
    /// log must not be able to break a request.
    pub fn record(&self, rec: DecisionRecord) {
        if let Some(path) = &self.path
            && let Err(e) = self.append(path, &rec)
        {
            warn!("cannot write decision log {}: {e}", path.display());
        }
        let mut r = lock(&self.recent);
        if r.len() == RECENT {
            r.pop_front();
        }
        r.push_back(rec);
    }

    fn append(&self, path: &Path, rec: &DecisionRecord) -> std::io::Result<()> {
        let mut guard = lock(&self.file);
        if guard.is_none() {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            *guard = Some(open_private(path)?);
        }
        let f = guard.as_mut().expect("opened above");
        // A record is plain data; serializing it cannot fail.
        let mut line = serde_json::to_vec(rec).expect("decision records always serialize");
        line.push(b'\n');
        f.write_all(&line)
    }
}

/// Opens the log for appending, readable by its owner only. A file that already exists with
/// wider permissions is tightened too. That is best effort: a file another user owns stays as
/// it is, and logging goes on.
fn open_private(path: &Path) -> std::io::Result<std::fs::File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        opts.mode(0o600);
        let f = opts.open(path)?;
        if f.metadata()
            .is_ok_and(|m| m.permissions().mode() & 0o077 != 0)
        {
            let _ = f.set_permissions(std::fs::Permissions::from_mode(0o600));
        }
        Ok(f)
    }
    #[cfg(not(unix))]
    {
        opts.open(path)
    }
}

#[cfg(test)]
mod tests {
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
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<DecisionRecord> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1].prompt, "p2");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn a_log_that_cannot_be_written_is_reported_and_requests_go_on() {
        let dir =
            std::env::temp_dir().join(format!("ai-router-test-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        // A directory cannot be created below a regular file.
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, "not a directory").unwrap();
        for path in [blocker.join("sub/decisions.jsonl"), PathBuf::new()] {
            let log = DecisionLog::new(Some(path));
            log.record(rec(7));
            assert_eq!(log.recent().len(), 1);
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn an_existing_log_with_wider_permissions_is_tightened() {
        use std::os::unix::fs::PermissionsExt;
        let dir =
            std::env::temp_dir().join(format!("ai-router-test-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("decisions.jsonl");
        std::fs::write(&path, "").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        DecisionLog::new(Some(path.clone())).record(rec(1));
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn ring_buffer_is_bounded_and_disabled_log_still_tracks_recent() {
        let log = DecisionLog::new(None);
        for i in 0..(RECENT as u64 + 5) {
            log.record(rec(i));
        }
        let r = log.recent();
        assert_eq!(r.len(), RECENT);
        assert_eq!(r[0].ts, 5);
    }
}
