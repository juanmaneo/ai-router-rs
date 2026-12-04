#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Decision log: an append-only JSONL file (mode 0600) plus a small in-memory
//! ring buffer for `/v1/router/status`. The file doubles as training data for
//! the routing weights (`router-model fit`).

use crate::config::CryptoError;
use crate::crypto::{self, StorageKey};
use crate::sync::lock;
use crate::warn;
use ai_router_shared::DecisionRecord;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

const RECENT: usize = 50;
const LOG_ASSOCIATED_DATA: &[u8] = b"ai-router decision log v1";
const ENCRYPTED_PREFIX: &[u8] = b"ai-router-v1:";
const MIN_ENVELOPE_HEX_LEN: usize = 2 * (1 + 12 + 16);

/// An error preparing or writing the decision log.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DecisionLogError {
    /// The decision log could not be read or written.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// A decision record could not be encrypted.
    #[error(transparent)]
    Crypto(#[from] CryptoError),
    /// An existing record failed validation; encrypted appends are refused.
    #[error(
        "existing decision log contains plaintext or unauthenticated records; refusing to append encrypted records: {0}"
    )]
    InvalidRecord(#[source] CryptoError),
}

impl DecisionLogError {
    /// Returns the filesystem error kind, or `InvalidData` for an invalid existing record.
    #[must_use]
    pub fn kind(&self) -> Option<std::io::ErrorKind> {
        match self {
            Self::Io(error) => Some(error.kind()),
            Self::InvalidRecord(_) => Some(std::io::ErrorKind::InvalidData),
            Self::Crypto(_) => None,
        }
    }

    /// Returns the underlying operating-system error code when available.
    #[must_use]
    pub fn raw_os_error(&self) -> Option<i32> {
        match self {
            Self::Io(error) => error.raw_os_error(),
            Self::Crypto(_) | Self::InvalidRecord(_) => None,
        }
    }
}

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
        Self::start(path, None)
    }

    pub(crate) fn with_storage_key(
        path: Option<PathBuf>,
        storage_key: Option<Arc<StorageKey>>,
    ) -> Result<Self, DecisionLogError> {
        if let Some(key) = &storage_key
            && let Some(file_path) = &path
        {
            validate_encrypted_log(file_path, key)?;
        }
        Ok(Self::start(path, storage_key))
    }

    fn start(path: Option<PathBuf>, storage_key: Option<Arc<StorageKey>>) -> Self {
        let (sender, writer) = match &path {
            Some(file_path) => {
                let (sender, receiver) = mpsc::channel();
                let owned_path = file_path.clone();
                let writer = std::thread::spawn(move || {
                    write_records(&owned_path, &receiver, storage_key.as_deref());
                });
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
fn write_records(
    path: &Path,
    records: &mpsc::Receiver<DecisionRecord>,
    storage_key: Option<&StorageKey>,
) {
    let mut file = None;
    for rec in records {
        if let Err(e) = append(&mut file, path, &rec, storage_key) {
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
    storage_key: Option<&StorageKey>,
) -> Result<(), DecisionLogError> {
    let opened = match file.take() {
        Some(open) => open,
        None => {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            open_private(path)?
        }
    };
    write_line(file.insert(opened), rec, storage_key)
}

/// Writes one serialized record in a single `write_all`, so a line is never split.
fn write_line(
    file: &mut std::fs::File,
    record: &DecisionRecord,
    storage_key: Option<&StorageKey>,
) -> Result<(), DecisionLogError> {
    // DecisionRecord is plain JSON scalars/strings and AES-GCM sealing only fails on an OS RNG
    // fault; combinators propagate both errors without dead `?` branches.
    serde_json::to_vec(record)
        .map_err(std::io::Error::from)
        .map_err(DecisionLogError::Io)
        .and_then(|serialized| match storage_key {
            Some(key) => crypto::seal(key, LOG_ASSOCIATED_DATA, &serialized)
                .map_err(DecisionLogError::Crypto)
                .map(|encrypted| {
                    let mut line =
                        Vec::with_capacity(ENCRYPTED_PREFIX.len() + encrypted.len() * 2 + 1);
                    line.extend_from_slice(ENCRYPTED_PREFIX);
                    line.extend_from_slice(crypto::hex(&encrypted).as_bytes());
                    line.push(b'\n');
                    line
                }),
            None => {
                let mut line = serialized;
                line.push(b'\n');
                Ok(line)
            }
        })
        .and_then(|line| file.write_all(&line).map_err(DecisionLogError::Io))
}

/// Refuses to mix plaintext or malformed records with encrypted decision-log entries.
/// Refuses to append encrypted records after any record that does not authenticate under
/// `storage_key`. Plaintext, truncated and forged envelopes all stop startup, so the log never
/// mixes trusted and untrusted records.
fn validate_encrypted_log(path: &Path, storage_key: &StorageKey) -> Result<(), DecisionLogError> {
    let source = match std::fs::File::open(path) {
        Ok(source) => source,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let mut reader = BufReader::new(source);
    let mut line = Vec::new();
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            return Ok(());
        }
        authenticate_record(&line, storage_key).map_err(DecisionLogError::InvalidRecord)?;
    }
}

fn authenticate_record(line: &[u8], storage_key: &StorageKey) -> Result<(), CryptoError> {
    let record = line.strip_suffix(b"\n").unwrap_or(line);
    let encoded = record
        .strip_prefix(ENCRYPTED_PREFIX)
        .ok_or(CryptoError::Format)?;
    if encoded.len() < MIN_ENVELOPE_HEX_LEN {
        return Err(CryptoError::Format);
    }
    let envelope = crypto::unhex(encoded)?;
    crypto::open(storage_key, LOG_ASSOCIATED_DATA, &envelope)?;
    Ok(())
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
