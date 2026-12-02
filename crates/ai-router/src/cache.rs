#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Prompt/response cache. The router puts it in front of every model call, like a caching
//! proxy in front of its upstreams: a call identical to an earlier one (same model, same
//! messages, same sampling) gets the stored answer instead of reaching the model.
//!
//! Memory: a set-associative cache of 8-way sets. Recency inside a set is the reference
//! matrix of Hacker's Delight (2nd ed., section 7-9 "An LRU Algorithm"): an 8x8 bit matrix
//! packed in one `u64`, row `i` in byte `i`. Referencing way `i` sets row `i` and clears
//! column `i`, so bit `(r, c)` is set exactly when way `r` was used after way `c`. The least
//! recently used way is the row that is all zeros, found with the zero-byte test of
//! section 6-1. Every operation is a few word instructions, with no list and no allocation.
//! LRU is exact within a set, as in a CPU cache.
//!
//! Disk: with `path` set, a lumen-flashkv store mirrors the memory contents (writes on
//! store, deletes on eviction or expiry), and is read back at startup, so a restart keeps
//! the cache. Disk failures never fail a request: the cache carries on in memory only.

use crate::config::{CacheConfig, expand_home};
use crate::crypto::{self, StorageKey};
use crate::health::now_unix;
use crate::sync::lock;
use crate::warn;
use lumen_flashkv::env::{Env, LockGuard, OsEnv, RandomAccessFile, WritableFile};
use lumen_flashkv::{Db, DbOptions, WriteBatch};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::hash::{DefaultHasher, Hasher};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

const WAYS: usize = 8;
/// Bit 0 of every byte: column 0 of the matrix.
const COLUMN_0: u64 = 0x0101_0101_0101_0101;
/// The low 7 bits of every byte.
const LOW_7: u64 = 0x7F7F_7F7F_7F7F_7F7F;

/// Way `i` becomes the most recently used: row `i` all ones, then column `i` all zeros.
fn touch(matrix: u64, i: usize) -> u64 {
    (matrix | 0xFF << (8 * i)) & !(COLUMN_0 << i)
}

/// The least recently used way: the lowest row that is all zeros. A way never touched has
/// a zero row, and so does the oldest touched way, so one always exists.
fn least_recent(matrix: u64) -> usize {
    // 0x80 in each zero byte, 0 elsewhere (Hacker's Delight 6-1, no carries between bytes)
    let high = !(((matrix & LOW_7) + LOW_7) | matrix | LOW_7);
    // The zero row is one of eight rows, so this quotient is always in 0..8.
    (high.trailing_zeros() / 8) as usize
}

/// A 128-bit fingerprint of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key(pub u128);

impl Key {
    /// The fingerprint of `material`'s JSON text. Two SipHash passes with different seeds
    /// make 128 bits, so a false hit needs a collision of both. The hasher is the
    /// standard library's, stable within a build: a new toolchain only causes misses.
    #[must_use]
    pub fn of(material: &Value) -> Key {
        let text = material.to_string();
        let half = |seed: u64| {
            let mut h = DefaultHasher::new();
            h.write_u64(seed);
            h.write(text.as_bytes());
            h.finish()
        };
        Key(u128::from(half(0x9E37_79B9_7F4A_7C15)) << 64 | u128::from(half(0xC2B2_AE3D_27D4_EB4F)))
    }

    fn to_bytes(self) -> [u8; 16] {
        self.0.to_be_bytes()
    }

    fn from_bytes(b: &[u8]) -> Option<Key> {
        // A disk key of the wrong length is a corrupt row, not an error: `load` deletes it.
        <[u8; 16]>::try_from(b)
            .ok()
            .map(|a| Key(u128::from_be_bytes(a)))
    }
}

struct Set<V> {
    matrix: u64,
    ways: [Option<(Key, V)>; WAYS],
}

impl<V> Set<V> {
    fn find(&self, k: Key) -> Option<usize> {
        self.ways
            .iter()
            .position(|w| w.as_ref().is_some_and(|(wk, _)| *wk == k))
    }
}

/// Set-associative LRU map with one lock per set.
pub struct Lru<V> {
    sets: Box<[Mutex<Set<V>>]>,
}

impl<V: Clone> Lru<V> {
    /// Room for at least `entries` values: a power of two of 8-way sets.
    #[must_use]
    pub fn new(entries: usize) -> Lru<V> {
        let sets = entries.div_ceil(WAYS).max(1).next_power_of_two();
        Lru {
            sets: (0..sets)
                .map(|_| {
                    Mutex::new(Set {
                        matrix: 0,
                        ways: std::array::from_fn(|_| None),
                    })
                })
                .collect(),
        }
    }

    /// Maximum number of values, rounded up to a power-of-two count of full sets.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.sets.len() * WAYS
    }

    /// Number of values currently stored across all sets.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sets
            .iter()
            .map(|s| lock(s).ways.iter().flatten().count())
            .sum()
    }

    /// Whether the map contains no values.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn set(&self, k: Key) -> MutexGuard<'_, Set<V>> {
        // The set count is a power of two, so only low bits matter; narrowing u128
        // to usize preserves those low bits even when usize is narrower.
        lock(&self.sets[k.0 as usize & (self.sets.len() - 1)])
    }

    /// The value for `k`, which becomes the most recently used of its set.
    #[must_use]
    pub fn get(&self, k: Key) -> Option<V> {
        let mut s = self.set(k);
        let i = s.find(k)?;
        s.matrix = touch(s.matrix, i);
        s.ways[i].clone().map(|(_, v)| v)
    }

    /// Stores `v` under `k` as the most recently used of its set. Returns the key it
    /// evicted: the set's least recently used one, when the set was full.
    pub fn insert(&self, k: Key, v: V) -> Option<Key> {
        let mut s = self.set(k);
        let free = s
            .find(k)
            .or_else(|| s.ways.iter().position(Option::is_none));
        let (i, evicted) = match free {
            Some(i) => (i, None),
            None => {
                let i = least_recent(s.matrix);
                (i, s.ways[i].as_ref().map(|(old, _)| *old))
            }
        };
        s.ways[i] = Some((k, v));
        s.matrix = touch(s.matrix, i);
        evicted
    }

    /// Drops `k`. Its way is free, so the next insert into the set reuses it first.
    #[must_use]
    pub fn remove(&self, k: Key) -> bool {
        let mut s = self.set(k);
        match s.find(k) {
            Some(i) => {
                s.ways[i] = None;
                true
            }
            None => false,
        }
    }
}

/// One cached answer as kept in memory and on disk.
#[derive(Debug, Clone, PartialEq)]
struct Stored {
    /// Unix time after which it is stale.
    expires: u64,
    /// Store order, so a restart rebuilds the same recency.
    stamp: u64,
    /// The answer as JSON.
    body: Arc<str>,
}

impl Stored {
    /// `expires` and `stamp` big-endian, then the JSON.
    fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(16 + self.body.len());
        b.extend_from_slice(&self.expires.to_be_bytes());
        b.extend_from_slice(&self.stamp.to_be_bytes());
        b.extend_from_slice(self.body.as_bytes());
        b
    }

    /// A row too short for its header, or whose body is not UTF-8, is corrupt, not an
    /// error: `load` deletes it.
    fn decode(b: &[u8]) -> Option<Stored> {
        let (expires, rest) = b.split_first_chunk::<8>()?;
        let (stamp, raw_body) = rest.split_first_chunk::<8>()?;
        let body = std::str::from_utf8(raw_body).ok()?;
        Some(Stored {
            expires: u64::from_be_bytes(*expires),
            stamp: u64::from_be_bytes(*stamp),
            body: body.into(),
        })
    }

    fn encode_for_disk(
        &self,
        row_key: Key,
        storage_key: Option<&StorageKey>,
    ) -> Result<Vec<u8>, crypto::CryptoError> {
        let plaintext = self.encode();
        match storage_key {
            Some(key) => crypto::seal(key, &row_key.to_bytes(), &plaintext),
            None => Ok(plaintext),
        }
    }
}

#[derive(Default)]
struct Counters {
    hits: AtomicU64,
    misses: AtomicU64,
    stores: AtomicU64,
    evictions: AtomicU64,
}

#[derive(Debug, thiserror::Error)]
enum DiskError {
    #[error("cannot encrypt row: {0}")]
    Encrypt(crypto::CryptoError),
    #[error("{0}")]
    Write(lumen_flashkv::Error),
}

struct CacheEnv;

struct CacheLock(File);

impl Drop for CacheLock {
    fn drop(&mut self) {
        // Closing alone leaves the flock held by a concurrently spawned child's
        // inherited descriptor until exec. Flashkv drops this guard after joining its worker.
        // Best effort: a Drop cannot report failure, and the OS releases the lock when the
        // last descriptor closes anyway.
        drop(self.0.unlock());
    }
}

impl Env for CacheEnv {
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        OsEnv.create(path)
    }

    fn open(&self, path: &Path) -> io::Result<Arc<dyn RandomAccessFile>> {
        OsEnv.open(path)
    }

    fn read_all(&self, path: &Path) -> io::Result<Vec<u8>> {
        OsEnv.read_all(path)
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        OsEnv.rename(from, to)
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        OsEnv.remove(path)
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        OsEnv.list(dir)
    }

    fn create_dir_all(&self, dir: &Path) -> io::Result<()> {
        OsEnv.create_dir_all(dir)
    }

    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        OsEnv.sync_dir(dir)
    }

    fn lock(&self, path: &Path) -> io::Result<LockGuard> {
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        file.try_lock().map_err(io::Error::from)?;
        Ok(Box::new(CacheLock(file)))
    }
}

/// Response cache with an in-memory LRU and an optional disk mirror.
pub struct ResponseCache {
    /// Cache limits and persistence settings used by this instance.
    pub cfg: CacheConfig,
    lru: Lru<Stored>,
    disk: Option<Db>,
    /// Set after a disk write failed; flashkv refuses writes after that until reopened.
    disk_failed: AtomicBool,
    storage_key: Option<Arc<StorageKey>>,
    next_stamp: AtomicU64,
    counters: Counters,
}

impl ResponseCache {
    /// Opens the cache, reading the on-disk copy back when `path` is set. Never fails: a
    /// store that cannot be opened (another router holds it, say) means memory only.
    #[must_use]
    pub fn open(cfg: CacheConfig) -> ResponseCache {
        ResponseCache::open_with_storage_key(cfg, None)
    }

    pub(crate) fn open_with_storage_key(
        cfg: CacheConfig,
        storage_key: Option<Arc<StorageKey>>,
    ) -> ResponseCache {
        let disk = (!cfg.path.trim().is_empty())
            .then(|| expand_home(&cfg.path))
            .and_then(|dir| {
                let opts = DbOptions {
                    env: Arc::new(CacheEnv),
                    // a cache can lose its last writes in a power cut; no fsync per answer
                    sync: false,
                    ..DbOptions::default()
                };
                // The disk tier is optional: an unopenable store degrades to memory, and the warning records why.
                Db::open(&dir, opts)
                    .map_err(|e| {
                        warn!(
                            "cache: cannot open {}: {e}; keeping it in memory only",
                            dir.display()
                        )
                    })
                    .ok()
            });
        let cache = ResponseCache {
            lru: Lru::new(cfg.entries),
            cfg,
            disk,
            disk_failed: AtomicBool::new(false),
            storage_key,
            next_stamp: AtomicU64::new(0),
            counters: Counters::default(),
        };
        cache.load(now_unix());
        cache
    }

    /// Fills memory from disk, oldest first, and deletes what is stale, unreadable or
    /// beyond the capacity. A read error ends the load with what was read so far.
    fn load(&self, now: u64) {
        let Some(db) = &self.disk else {
            return;
        };
        let mut live = Vec::new();
        let mut gone = WriteBatch::new();
        for row in db.iter(&[], None) {
            let (k, v) = match row {
                Ok(entry) => entry,
                Err(e) => {
                    warn!("cache: disk read failed: {e}; loading only what was read so far");
                    break;
                }
            };
            let (row_key, stored) = match Key::from_bytes(&k) {
                Some(row_key) => {
                    let stored = match &self.storage_key {
                        Some(storage_key) => {
                            match crypto::open(storage_key, &row_key.to_bytes(), &v) {
                                Ok(plaintext) => Stored::decode(&plaintext),
                                // A bad tag can mean key rotation or a damaged row; either way,
                                // this cache entry is unusable and is deliberately purged.
                                Err(error) => {
                                    warn!(
                                        "cache: cannot decrypt row: {error}; purging unusable entry"
                                    );
                                    None
                                }
                            }
                        }
                        None => Stored::decode(&v),
                    };
                    (Some(row_key), stored)
                }
                None => (None, None),
            };
            match (row_key, stored) {
                (Some(key), Some(s)) if s.expires > now => live.push((key, s)),
                _ => {
                    gone.delete(&k);
                }
            }
        }
        live.sort_by_key(|(_, s)| s.stamp);
        let next = live.last().map_or(0, |(_, s)| s.stamp + 1);
        self.next_stamp.store(next, Relaxed);
        for (key, s) in live {
            if let Some(old) = self.lru.insert(key, s) {
                gone.delete(&old.to_bytes());
            }
        }
        self.persist(Ok(gone));
    }

    // A batch that could not even be built (its row failed to encrypt) shares the failure path of a rejected write: the mirror is dropped, memory stays.
    fn persist(&self, batch: Result<WriteBatch, crypto::CryptoError>) {
        if let Some(db) = &self.disk
            && !self.disk_failed.load(Relaxed)
            && let Err(e) = batch
                .map_err(DiskError::Encrypt)
                .and_then(|rows| db.write(&rows).map_err(DiskError::Write))
        {
            self.disk_failed.store(true, Relaxed);
            warn!("cache: disk write failed: {e}; keeping it in memory only from now on");
        }
    }

    // Even a lookup can delete a stale or incompatible disk row. Keep the entire
    // operation off async workers, and join it rather than queueing detached writes.
    pub(crate) async fn get_async<T>(self: &Arc<Self>, key: Key) -> Option<T>
    where
        T: DeserializeOwned + Send + 'static,
    {
        let cache = Arc::clone(self);
        match tokio::task::spawn_blocking(move || cache.get(key)).await {
            Ok(value) => value,
            Err(error) => {
                warn!("cache: lookup task failed: {error}; treating it as a miss");
                None
            }
        }
    }

    pub(crate) async fn put_async<T>(self: &Arc<Self>, key: Key, value: T)
    where
        T: Serialize + Send + 'static,
    {
        let cache = Arc::clone(self);
        if let Err(error) = tokio::task::spawn_blocking(move || cache.put(key, &value)).await {
            warn!("cache: store task failed: {error}; serving the answer anyway");
        }
    }

    /// Returns a live cached value that can be deserialized as `T`.
    /// May synchronously delete an expired or incompatible row from disk.
    pub fn get<T: DeserializeOwned>(&self, key: Key) -> Option<T> {
        let now = now_unix();
        let found = self.lru.get(key);
        let value = found
            .as_ref()
            .filter(|s| s.expires > now)
            // An answer that no longer parses as `T` is a miss, handled just below.
            .and_then(|s| serde_json::from_str(&s.body).ok());
        match value {
            Some(v) => {
                self.counters.hits.fetch_add(1, Relaxed);
                Some(v)
            }
            None => {
                // Only the remover deletes the disk copy; a concurrent caller may have won.
                if found.is_some() && self.lru.remove(key) {
                    let mut b = WriteBatch::new();
                    b.delete(&key.to_bytes());
                    self.persist(Ok(b));
                }
                self.counters.misses.fetch_add(1, Relaxed);
                None
            }
        }
    }

    /// Stores a serialized value unless it exceeds the configured size limit.
    /// Synchronously updates the disk mirror when configured; disk failures are best-effort.
    pub fn put<T: Serialize>(&self, key: Key, value: &T) {
        let now = now_unix();
        let body = match serde_json::to_string(value) {
            Ok(body) => body,
            Err(e) => {
                warn!("cache: cannot serialize the answer: {e}; not caching it");
                return;
            }
        };
        if body.len() > self.cfg.max_value_bytes {
            return;
        }
        let s = Stored {
            expires: now.saturating_add(self.cfg.ttl_seconds),
            stamp: self.next_stamp.fetch_add(1, Relaxed),
            body: body.into(),
        };
        let disk_row = self
            .disk
            .is_some()
            .then(|| s.encode_for_disk(key, self.storage_key.as_deref()))
            .transpose();
        let mut b = WriteBatch::new();
        if let Some(old) = self.lru.insert(key, s) {
            self.counters.evictions.fetch_add(1, Relaxed);
            b.delete(&old.to_bytes());
        }
        self.counters.stores.fetch_add(1, Relaxed);
        self.persist(disk_row.map(|row| {
            if let Some(bytes) = row {
                b.put(&key.to_bytes(), &bytes);
            }
            b
        }));
    }

    /// For `/v1/router/status`.
    pub fn stats(&self) -> Value {
        let c = &self.counters;
        json!({
            "entries": self.lru.len(),
            "capacity": self.lru.capacity(),
            "hits": c.hits.load(Relaxed),
            "misses": c.misses.load(Relaxed),
            "stores": c.stores.load(Relaxed),
            "evictions": c.evictions.load(Relaxed),
            "on_disk": self.disk.is_some() && !self.disk_failed.load(Relaxed),
        })
    }
}
