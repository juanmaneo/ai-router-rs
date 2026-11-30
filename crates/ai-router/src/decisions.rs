#![deny(clippy::unwrap_used, clippy::expect_used)]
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

/// Append-only decision log with a bounded in-memory recent-record buffer.
pub struct DecisionLog {
    path: Option<PathBuf>,
    recent: Mutex<VecDeque<DecisionRecord>>,
    file: Mutex<Option<std::fs::File>>,
}

impl DecisionLog {
    /// Creates a decision log that optionally appends records to a JSONL path.
    pub fn new(path: Option<PathBuf>) -> Self {
        DecisionLog {
            path,
            recent: Mutex::new(VecDeque::new()),
            file: Mutex::new(None),
        }
    }

    /// Returns the configured JSONL path, if file logging is enabled.
    pub fn path(&self) -> Option<&PathBuf> {
        self.path.as_ref()
    }

    /// Returns the recent decisions in oldest-to-newest order.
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
        append_record(guard.as_mut(), rec)
    }
}

fn append_record<T: serde::Serialize>(
    file: Option<&mut std::fs::File>,
    rec: &T,
) -> std::io::Result<()> {
    let Some(file) = file else {
        return Err(std::io::Error::other("decision log is not open"));
    };
    let mut line = serialize_record(rec)?;
    line.push(b'\n');
    file.write_all(&line)
}

fn serialize_record<T: serde::Serialize>(record: &T) -> std::io::Result<Vec<u8>> {
    serde_json::to_vec(record).map_err(std::io::Error::other)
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
#[path = "../tests/unit_decisions.rs"]
mod tests;
