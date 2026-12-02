#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::cache`, exercising the public API. The disk copy is a real
//! lumen-flashkv store in a temporary directory; tests that need rows the cache would never
//! write open that store directly, as a corrupted or foreign store would look.

use ai_router::cache::*;
use ai_router::config::CacheConfig;

use lumen_flashkv::env::{Env, LockGuard, OsEnv, RandomAccessFile, WritableFile};
use lumen_flashkv::{Db, DbOptions};
use serde::Serialize;
use serde_json::json;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;

/// xorshift64: a fixed pseudo-random sequence, so failures reproduce.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

fn k(n: u128) -> Key {
    Key(n)
}

/// One 8-way set driven by random reads and writes must evict exactly the least recently
/// used key every time, which checks the recency matrix against a model of last uses.
#[test]
fn the_matrix_tracks_recency_exactly_and_evicts_the_least_recent_key() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let lru = Lru::new(8);
    // (key, last use) of every resident key, in no particular order
    let mut resident: Vec<(u128, u64)> = Vec::new();
    let mut next_key = 0u128;
    for step in 0..20_000u64 {
        let reuse = !resident.is_empty() && rng.below(3) > 0;
        if reuse {
            let len = u64::try_from(resident.len()).expect("at most eight keys");
            let at = usize::try_from(rng.below(len)).expect("the index fits usize");
            let (key, _) = resident[at];
            assert_eq!(
                lru.get(k(key)),
                Some(key),
                "step {step}: key {key} resident"
            );
            resident[at].1 = step;
            continue;
        }
        let key = next_key;
        next_key += 1;
        let expected = (resident.len() == 8).then(|| {
            let (oldest, _) = resident
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, used))| *used)
                .expect("the set is full");
            resident.swap_remove(oldest).0
        });
        assert_eq!(
            lru.insert(k(key), key),
            expected.map(k),
            "step {step}: the least recently used key is evicted"
        );
        resident.push((key, step));
    }
    assert_eq!(lru.len(), 8);
}

#[test]
fn a_way_used_after_all_others_is_never_the_victim() {
    let lru = Lru::new(8);
    for n in 0..8 {
        assert_eq!(lru.insert(k(n), n), None);
    }
    // Touch the ways from last to first: way 7 becomes the least recent, and the rows of
    // all other ways hold set bits, including the high bit of each byte.
    for n in (0..7).rev() {
        assert_eq!(lru.get(k(n)), Some(n));
    }
    assert_eq!(lru.insert(k(8), 8), Some(k(7)));
}

#[test]
fn capacity_is_a_power_of_two_of_full_sets() {
    assert_eq!(Lru::<u8>::new(0).capacity(), 8);
    assert_eq!(Lru::<u8>::new(1).capacity(), 8);
    assert_eq!(Lru::<u8>::new(9).capacity(), 16);
    assert_eq!(Lru::<u8>::new(17).capacity(), 32);
    assert_eq!(Lru::<u8>::new(1024).capacity(), 1024);
}

#[test]
fn a_full_set_evicts_its_least_recently_used_key() {
    let lru = Lru::new(8);
    assert!(lru.is_empty());
    for n in 0..8 {
        assert_eq!(lru.insert(k(n), n), None);
    }
    assert_eq!(lru.len(), 8);
    assert_eq!(lru.get(k(0)), Some(0), "0 becomes the most recent");
    assert_eq!(lru.insert(k(8), 8), Some(k(1)));
    assert_eq!(lru.get(k(1)), None);
    assert_eq!(lru.insert(k(9), 9), Some(k(2)));

    assert_eq!(lru.insert(k(3), 33), None);
    assert_eq!(lru.get(k(3)), Some(33));
    assert_eq!(lru.len(), 8);

    assert!(lru.remove(k(4)));
    assert!(!lru.remove(k(4)));
    assert_eq!(lru.insert(k(10), 10), None);
    assert_eq!(lru.len(), 8);
    assert_eq!(lru.insert(k(11), 11), Some(k(5)));
}

#[test]
fn high_key_bits_do_not_change_the_low_bit_set_selection() {
    let lru = Lru::new(16);
    for n in 0..9u128 {
        lru.insert(Key((n << 64) | 1), n);
    }
    assert_eq!(
        lru.get(Key(1)),
        None,
        "keys with matching low set bits must share one eviction set"
    );
}

#[test]
fn keys_spread_over_sets_by_their_low_bits() {
    let lru = Lru::new(16);
    for n in 0..8 {
        lru.insert(k(n * 2), n);
    }
    // the odd set is still empty, so nothing is evicted
    for n in 0..8 {
        assert_eq!(lru.insert(k(n * 2 + 1), n), None);
    }
    assert_eq!(lru.len(), 16);
}

#[test]
fn key_fingerprints_are_stable_and_sensitive() {
    let a = Key::of(&json!(["completion", "fn a() {", "}"]));
    assert_eq!(a, Key::of(&json!(["completion", "fn a() {", "}"])));
    assert_ne!(a, Key::of(&json!(["completion", "fn a() {", "};"])));
    assert_ne!(
        a.0 >> 64,
        a.0 & u128::from(u64::MAX),
        "two different halves"
    );
}

fn memory(entries: usize, ttl_seconds: u64) -> ResponseCache {
    ResponseCache::open(CacheConfig {
        entries,
        ttl_seconds,
        max_value_bytes: 32,
        path: String::new(),
    })
}

#[test]
fn answers_are_served_while_live_and_counted() {
    let c = memory(8, 3600);
    let key = Key::of(&json!("q"));
    assert_eq!(c.get::<String>(key), None);
    c.put(key, &"answer");
    assert_eq!(c.get::<String>(key).as_deref(), Some("answer"));
    let s = c.stats();
    assert_eq!(
        [&s["hits"], &s["misses"], &s["stores"], &s["entries"]],
        [&json!(1), &json!(1), &json!(1), &json!(1)]
    );
    assert_eq!(s["capacity"], 8);
    assert_eq!(s["on_disk"], false);
}

#[test]
fn an_answer_without_lifetime_is_stale_at_once_and_dropped() {
    let c = memory(8, 0);
    let key = Key::of(&json!("q"));
    c.put(key, &"answer");
    assert_eq!(c.stats()["entries"], 1);
    assert_eq!(c.get::<String>(key), None, "stale at expiry");
    assert_eq!(c.stats()["entries"], 0, "a stale answer is dropped");
    assert_eq!(c.stats()["misses"], 1);
}

#[test]
fn an_answer_of_another_shape_is_a_miss_and_is_dropped() {
    let c = memory(8, 3600);
    let key = Key::of(&json!("q"));
    c.put(key, &"text");
    assert_eq!(c.get::<u32>(key), None);
    assert_eq!(c.stats()["entries"], 0);
}

#[test]
fn oversized_answers_are_not_kept() {
    let c = memory(8, 3600);
    let key = Key::of(&json!("q"));
    c.put(key, &"x".repeat(40));
    assert_eq!(c.stats()["entries"], 0);
    assert_eq!(c.stats()["stores"], 0);
}

#[test]
fn evictions_are_counted() {
    let c = memory(8, 3600);
    for n in 0..9u128 {
        c.put(k(n << 8), &n.to_string());
    }
    assert_eq!(c.stats()["evictions"], 1);
    assert_eq!(c.get::<String>(k(0)), None, "the oldest went");
}

struct Unserializable;

impl Serialize for Unserializable {
    fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        Err(serde::ser::Error::custom("no JSON for this answer"))
    }
}

#[test]
fn an_answer_that_cannot_be_serialized_is_not_stored() {
    let c = memory(8, 3600);
    let key = Key::of(&json!("q"));
    c.put(key, &Unserializable);
    assert_eq!(c.stats()["entries"], 0);
    assert_eq!(c.stats()["stores"], 0);
}

#[test]
fn a_blank_path_means_memory_only() {
    let without_disk = ResponseCache::open(CacheConfig {
        path: " ".into(),
        ..CacheConfig::default()
    });
    assert_eq!(without_disk.stats()["on_disk"], false);
}

fn on_disk(dir: &Path, entries: usize, ttl_seconds: u64) -> ResponseCache {
    ResponseCache::open(CacheConfig {
        entries,
        ttl_seconds,
        path: dir.to_str().expect("temporary paths are UTF-8").to_owned(),
        ..CacheConfig::default()
    })
}

struct FixtureEnv;

struct FixtureLock(File);

impl Drop for FixtureLock {
    fn drop(&mut self) {
        self.0
            .unlock()
            .expect("the fixture should release its lock");
    }
}

impl Env for FixtureEnv {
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
        Ok(Box::new(FixtureLock(file)))
    }
}

pub(super) fn store(dir: &Path) -> Db {
    Db::open(
        dir,
        DbOptions {
            env: Arc::new(FixtureEnv),
            ..DbOptions::default()
        },
    )
    .expect("the cache store should open")
}

fn disk_keys(dir: &Path) -> Vec<Vec<u8>> {
    store(dir)
        .scan(&[], None)
        .expect("the cache store should be readable")
        .into_iter()
        .map(|(key, _)| key)
        .collect()
}

fn key_bytes(key: Key) -> [u8; 16] {
    key.0.to_be_bytes()
}

#[test]
fn a_restart_keeps_the_answers_and_their_order() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let c = on_disk(dir.path(), 8, 3600);
    assert_eq!(c.stats()["on_disk"], true);
    for n in 0..8u128 {
        c.put(k(n << 8), &n.to_string());
    }
    drop(c);

    let reopened = on_disk(dir.path(), 8, 3600);
    assert_eq!(reopened.stats()["entries"], 8);
    assert_eq!(reopened.get::<String>(k(3 << 8)).as_deref(), Some("3"));
    // the order survived: 0 is the oldest, so it goes first
    reopened.put(k(8 << 8), &"8");
    assert_eq!(reopened.get::<String>(k(0)), None);
    drop(reopened);
    assert_eq!(
        disk_keys(dir.path()).len(),
        8,
        "the eviction reached the disk"
    );
    Ok(())
}

#[test]
fn immediate_reopens_survive_concurrent_process_spawns() {
    let start = std::sync::Barrier::new(6);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                start.wait();
                for _ in 0..512 {
                    assert!(
                        std::process::Command::new("true")
                            .status()
                            .expect("the concurrent child should run")
                            .success(),
                        "the concurrent child should exit successfully"
                    );
                }
            });
        }
        for worker in 0..4 {
            let dir = tempfile::tempdir().expect("each cache should have its own directory");
            let ready = &start;
            scope.spawn(move || {
                ready.wait();
                for round in 0..64 {
                    let cache = on_disk(dir.path(), 8, 3600);
                    assert_eq!(
                        cache.stats()["on_disk"],
                        true,
                        "worker {worker}, round {round}: opening must retain disk persistence"
                    );
                    for n in 0..8 {
                        cache.put(k(n), &(round, n));
                    }
                    drop(cache);
                    let reopened = on_disk(dir.path(), 8, 3600);
                    assert_eq!(
                        reopened.stats()["on_disk"],
                        true,
                        "worker {worker}, round {round}: drop must release the disk lock"
                    );
                    assert_eq!(reopened.stats()["entries"], 8);
                    for n in 0..8 {
                        assert_eq!(
                            reopened.get::<(i32, u128)>(k(n)),
                            Some((round, n)),
                            "worker {worker}, round {round}: every answer must survive"
                        );
                    }
                    drop(reopened);
                    assert_eq!(disk_keys(dir.path()).len(), 8);
                }
            });
        }
    });
}

#[test]
fn a_stale_answer_is_deleted_from_disk_when_read() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let c = on_disk(dir.path(), 8, 0);
    c.put(k(1), &"one");
    assert_eq!(c.get::<String>(k(1)), None);
    drop(c);
    assert!(disk_keys(dir.path()).is_empty(), "the stale row is deleted");
    Ok(())
}

#[test]
fn stale_unreadable_and_surplus_rows_are_deleted_at_startup() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    // Answers stored without lifetime are stale by the next startup.
    let stale = on_disk(dir.path(), 16, 0);
    for n in 100..103u128 {
        stale.put(k(n), &n.to_string());
    }
    drop(stale);
    // two sets; consecutive keys alternate between them, so none of the 12 is evicted
    let c = on_disk(dir.path(), 16, 3600);
    for n in 0..12u128 {
        c.put(k(n), &n.to_string());
    }
    assert_eq!(c.stats()["entries"], 12);
    drop(c);
    {
        let db = store(dir.path());
        db.put(b"not a key", b"").expect("a foreign row is written");
        db.put(&key_bytes(k(99 << 8)), b"short")
            .expect("a row without an expiry word is written");
        db.put(&key_bytes(k(98 << 8)), b"twelve bytes")
            .expect("a row without a stamp word is written");
        let mut not_utf8 = vec![0xFF; 16];
        not_utf8.push(0xFF);
        db.put(&key_bytes(k(97 << 8)), &not_utf8)
            .expect("a row whose body is not UTF-8 is written");
    }
    // Twelve live answers are left for one set of eight, so the four oldest go too.
    let restarted = on_disk(dir.path(), 8, 3600);
    assert_eq!(restarted.stats()["entries"], 8);
    let all: Vec<Option<String>> = (0..12u128).map(|n| restarted.get(k(n))).collect();
    let kept: Vec<&str> = all.iter().flatten().map(String::as_str).collect();
    assert_eq!(kept, ["4", "5", "6", "7", "8", "9", "10", "11"]);
    drop(restarted);
    assert_eq!(
        disk_keys(dir.path()).len(),
        8,
        "stale, unreadable and surplus rows deleted"
    );
    Ok(())
}

#[test]
fn a_store_another_router_holds_means_memory_only() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let first = on_disk(dir.path(), 8, 3600);
    let second = on_disk(dir.path(), 8, 3600);
    assert_eq!(first.stats()["on_disk"], true);
    assert_eq!(second.stats()["on_disk"], false);
    second.put(k(1), &"still cached");
    assert_eq!(second.get::<String>(k(1)).as_deref(), Some("still cached"));
    Ok(())
}

#[test]
fn an_unopenable_lock_file_means_memory_only() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::create_dir(dir.path().join("LOCK"))?;
    let cache = on_disk(dir.path(), 8, 3600);
    assert_eq!(cache.stats()["on_disk"], false);
    cache.put(k(1), &"still cached");
    assert_eq!(cache.get::<String>(k(1)).as_deref(), Some("still cached"));
    Ok(())
}

#[test]
fn a_failing_disk_is_given_up_and_memory_carries_on() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let c = ResponseCache::open(CacheConfig {
        entries: 8,
        ttl_seconds: 3600,
        max_value_bytes: 8 << 20,
        path: dir.path().to_str().expect("UTF-8 path").to_owned(),
    });
    // A read-only directory lets the open log take writes but not the next log file:
    // an answer larger than the store's write buffer forces that switch, which fails
    // and makes the store refuse every later write.
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o555))?;
    c.put(k(1), &"x".repeat(5 << 20));
    assert_eq!(c.stats()["on_disk"], true, "the large write itself landed");
    c.put(k(2), &"two");
    assert_eq!(c.stats()["on_disk"], false, "the refused write is noticed");
    c.put(k(3), &"three");
    assert_eq!(c.get::<String>(k(2)).as_deref(), Some("two"));
    assert_eq!(c.get::<String>(k(3)).as_deref(), Some("three"));
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755))
}

#[test]
fn a_disk_read_failure_at_startup_keeps_what_was_read_so_far() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let c = on_disk(dir.path(), 8, 3600);
    for n in 0..8u128 {
        c.put(k(n << 8), &n.to_string());
    }
    drop(c);
    // Move the answers into a table file, then break its first data block's checksum.
    store(dir.path()).flush().expect("the store flushes");
    let table = std::fs::read_dir(dir.path())?
        .map(|entry| entry.map(|file| file.path()))
        .collect::<std::io::Result<Vec<_>>>()?
        .into_iter()
        .find(|path| path.extension().is_some_and(|ext| ext == "sst"))
        .expect("the flush wrote a table");
    let mut bytes = std::fs::read(&table)?;
    bytes[0] ^= 0xFF;
    std::fs::write(&table, bytes)?;

    let reopened = on_disk(dir.path(), 8, 3600);
    assert_eq!(reopened.stats()["on_disk"], true);
    assert_eq!(reopened.stats()["entries"], 0, "nothing could be read");
    for n in 0..8u128 {
        assert_eq!(
            reopened.get::<String>(k(n << 8)),
            None,
            "a failed startup must never serve a wrong answer"
        );
    }
    Ok(())
}
