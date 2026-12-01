#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Decision log: an append-only JSONL file (mode 0600) plus a small in-memory
//! ring buffer for `/v1/router/status`. The file doubles as training data for
//! the routing weights (`router-model fit`).

use crate::config::CryptoError;
use crate::crypto::{self, StorageKey};
use crate::sync::lock;
use crate::warn;
use router_shared::DecisionRecord;
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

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
}

impl DecisionLogError {
    /// Returns the underlying I/O error kind when the error came from the filesystem.
    #[must_use]
    pub fn kind(&self) -> Option<std::io::ErrorKind> {
        match self {
            Self::Io(error) => Some(error.kind()),
            Self::Crypto(_) => None,
        }
    }

    /// Returns the underlying operating-system error code when available.
    #[must_use]
    pub fn raw_os_error(&self) -> Option<i32> {
        match self {
            Self::Io(error) => error.raw_os_error(),
            Self::Crypto(_) => None,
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
        if let (Some(file_path), Some(key)) = (&path, storage_key.as_deref()) {
            encrypt_existing_log(file_path, key)?;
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
    let serialized = serde_json::to_vec(record).map_err(std::io::Error::from)?;
    let line = match storage_key {
        Some(key) => {
            let encrypted = crypto::seal(key, LOG_ASSOCIATED_DATA, &serialized)?;
            let mut line = Vec::with_capacity(ENCRYPTED_PREFIX.len() + encrypted.len() * 2 + 1);
            line.extend_from_slice(ENCRYPTED_PREFIX);
            line.extend_from_slice(crypto::hex(&encrypted).as_bytes());
            line.push(b'\n');
            line
        }
        None => {
            let mut line = serialized;
            line.push(b'\n');
            line
        }
    };
    file.write_all(&line)?;
    Ok(())
}

/// Rewrites existing plaintext records before authenticated logging starts.
fn encrypt_existing_log(path: &Path, storage_key: &StorageKey) -> Result<(), DecisionLogError> {
    let source = match File::open(path) {
        Ok(source) => source,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let (temp_path, opened_temp) = create_migration_file(path)?;
    let mut cleanup = MigrationTempCleanup {
        path: temp_path.clone(),
        committed: false,
    };
    let mut temp_file = opened_temp;
    let mut reader = BufReader::new(source);
    let mut line = Vec::new();
    let mut changed = false;
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        if is_encrypted_line(&line) {
            temp_file.write_all(&line)?;
            continue;
        }
        changed = true;
        let encrypted = crypto::seal(storage_key, LOG_ASSOCIATED_DATA, &line)?;
        temp_file.write_all(ENCRYPTED_PREFIX)?;
        temp_file.write_all(crypto::hex(&encrypted).as_bytes())?;
        temp_file.write_all(b"\n")?;
    }
    if !changed {
        return Ok(());
    }
    temp_file.sync_all()?;
    drop(temp_file);
    std::fs::rename(&temp_path, path)?;
    cleanup.committed = true;
    Ok(())
}

fn is_encrypted_line(line: &[u8]) -> bool {
    let record = match line.strip_suffix(b"\n") {
        Some(record) => record,
        None => line,
    };
    let Some(encoded) = record.strip_prefix(ENCRYPTED_PREFIX) else {
        return false;
    };
    encoded.len() >= MIN_ENVELOPE_HEX_LEN
        && encoded.len() % 2 == 0
        && encoded.iter().all(u8::is_ascii_hexdigit)
}

fn create_migration_file(path: &Path) -> Result<(PathBuf, File), DecisionLogError> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let file_name = path.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "decision log path must name a file",
        )
    })?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("system clock is before the Unix epoch: {error}"),
            )
        })?
        .as_nanos();
    for attempt in 0..16 {
        let temp_path = parent.join(format!(
            ".{}.ai-router-{}-{stamp}-{attempt}.tmp",
            file_name.to_string_lossy(),
            std::process::id()
        ));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&temp_path) {
            Ok(file) => return Ok((temp_path, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not allocate a temporary decision-log file",
    )
    .into())
}

struct MigrationTempCleanup {
    path: PathBuf,
    committed: bool,
}

impl Drop for MigrationTempCleanup {
    fn drop(&mut self) {
        if !self.committed
            && let Err(error) = std::fs::remove_file(&self.path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            // Cleanup must not replace the migration error already being returned.
            warn!(
                "cannot remove temporary decision-log file {}: {error}",
                self.path.display()
            );
        }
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
