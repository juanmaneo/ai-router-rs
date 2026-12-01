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
use std::sync::mpsc;
use std::thread::JoinHandle;

const RECENT: usize = 50;

/// Append-only decision log with a bounded in-memory recent-record buffer.
///
/// Records are written to the file by a dedicated thread, so request tasks never block
/// on disk I/O. Dropping the log flushes the queued records and joins that thread.
pub struct DecisionLog {
    path: Option<PathBuf>,
    recent: Mutex<VecDeque<DecisionRecord>>,
    sender: Option<mpsc::Sender<DecisionRecord>>,
    writer: Option<JoinHandle<()>>,
}

impl DecisionLog {
    /// Creates a decision log that optionally appends records to a JSONL path.
    ///
    /// With a path, this starts the writer thread.
    ///
    /// # Panics
    /// Panics if the operating system cannot create the writer thread.
    #[must_use]
    pub fn new(path: Option<PathBuf>) -> Self {
        let (sender, writer) = match &path {
            Some(file_path) => {
                let (sender, receiver) = mpsc::channel();
                let owned_path = file_path.clone();
                let writer = std::thread::spawn(move || write_records(&owned_path, &receiver));
                (Some(sender), Some(writer))
            }
            None => (None, None),
        };
        DecisionLog {
            path,
            recent: Mutex::new(VecDeque::new()),
            sender,
            writer,
        }
    }

    /// Returns the configured JSONL path, if file logging is enabled.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Returns the recent decisions in oldest-to-newest order.
    #[must_use]
    pub fn recent(&self) -> Vec<DecisionRecord> {
        lock(&self.recent).iter().cloned().collect()
    }

    /// Records a decision. File I/O errors are logged, never propagated: the
    /// log must not be able to break a request.
    pub fn record(&self, rec: DecisionRecord) {
        if let Some(sender) = &self.sender
            && let Err(error) = sender.send(rec.clone())
        {
            warn!("decision log writer has stopped; record not written: {error}");
        }
        let mut r = lock(&self.recent);
        if r.len() == RECENT {
            r.pop_front();
        }
        r.push_back(rec);
    }
}

impl Drop for DecisionLog {
    fn drop(&mut self) {
        // Closing the channel ends the writer loop once the queued records are written.
        drop(self.sender.take());
        if let Some(writer) = self.writer.take()
            && writer.join().is_err()
        {
            warn!("decision log writer stopped after a panic; some records may be missing");
        }
    }
}

/// The writer thread: appends every received record until the channel closes.
fn write_records(path: &Path, records: &mpsc::Receiver<DecisionRecord>) {
    let mut file = None;
    for rec in records {
        if let Err(e) = append(&mut file, path, &rec) {
            warn!("cannot write decision log {}: {e}", path.display());
        }
    }
}

/// Appends one record, opening the file on first use. A failed open is retried with the
/// next record.
fn append(
    file: &mut Option<std::fs::File>,
    path: &Path,
    rec: &DecisionRecord,
) -> std::io::Result<()> {
    let opened = match file.take() {
        Some(open) => open,
        None => {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            open_private(path)?
        }
    };
    write_line(file.insert(opened), rec)
}

/// Writes the record as one JSON line in a single `write_all`, so a line is never split.
/// A `DecisionRecord` is plain data, so its serialization error only travels along as an
/// `io::Error` with the write's.
fn write_line(file: &mut std::fs::File, record: &DecisionRecord) -> std::io::Result<()> {
    serde_json::to_vec(record)
        .map_err(std::io::Error::from)
        .and_then(|mut line| {
            line.push(b'\n');
            file.write_all(&line)
        })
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
        // Best effort (see above): an unreadable mode is left alone, a failed tightening
        // is reported and logging goes on.
        if f.metadata()
            .is_ok_and(|m| m.permissions().mode() & 0o077 != 0)
            && let Err(error) = f.set_permissions(std::fs::Permissions::from_mode(0o600))
        {
            warn!(
                "cannot restrict decision log {} to its owner: {error}",
                path.display()
            );
        }
        Ok(f)
    }
    #[cfg(not(unix))]
    {
        opts.open(path)
    }
}
