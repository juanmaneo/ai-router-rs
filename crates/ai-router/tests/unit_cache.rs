#![allow(clippy::expect_used)]
use super::*;

use lumen_flashkv::memenv::MemEnv;
use std::path::Path;

/// xorshift64: a fixed pseudo-random sequence, so failures reproduce.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[test]
fn the_matrix_tracks_recency_exactly_and_finds_the_least_recent_way() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut matrix = 0u64;
    // last use of each way; None = never used, older than any use
    let mut last: [Option<u64>; WAYS] = [None; WAYS];
    for step in 0..20_000u64 {
        // the expected victim: never used ways first (lowest index), then the oldest use
        let oldest = (0..WAYS)
            .min_by_key(|&i| (last[i].is_some(), last[i], i))
            .expect("test setup failed");
        assert_eq!(
            least_recent(matrix),
            oldest,
            "step {step} matrix {matrix:#018x}"
        );
        for r in 0..WAYS {
            for c in 0..WAYS {
                let bit = matrix >> (8 * r + c) & 1 == 1;
                assert_eq!(bit, last[r] > last[c], "step {step}: bit ({r}, {c})");
            }
        }
        let i = usize::try_from(rng.next() % u64::try_from(WAYS).expect("test setup failed"))
            .expect("the remainder fits usize");
        matrix = touch(matrix, i);
        last[i] = Some(step);
    }
}

#[test]
fn the_zero_byte_test_names_the_lowest_zero_row() {
    assert_eq!(least_recent(0), 0);
    assert_eq!(least_recent(0xFFFF_FFFF_FFFF_00FF), 1);
    assert_eq!(least_recent(0x00FF_FFFF_FFFF_FFFF), 7);
    // a byte of 0x80 is not zero: the high bit is checked too
    assert_eq!(least_recent(0x0080_8080_8080_8080), 7);
}

fn k(n: u128) -> Key {
    Key(n)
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

    // replacing a key keeps its way and evicts nothing
    assert_eq!(lru.insert(k(3), 33), None);
    assert_eq!(lru.get(k(3)), Some(33));
    assert_eq!(lru.len(), 8);

    // a removed key frees its way for the next insert
    assert!(lru.remove(k(4)));
    assert!(!lru.remove(k(4)));
    assert_eq!(lru.insert(k(10), 10), None);
    assert_eq!(lru.len(), 8);
    assert_eq!(lru.insert(k(11), 11), Some(k(5)));
}

#[test]
fn high_key_bits_do_not_change_the_low_bit_set_selection_through_the_public_api() {
    let lru = ai_router::cache::Lru::new(16);
    for n in 0..9u128 {
        lru.insert(ai_router::cache::Key((n << 64) | 1), n);
    }
    assert_eq!(
        lru.get(ai_router::cache::Key(1)),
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
    assert_eq!(Key::from_bytes(&a.to_bytes()), Some(a));
    assert_eq!(Key::from_bytes(b"short"), None);
}

#[test]
fn stored_answers_round_trip_and_bad_bytes_are_refused() {
    let s = Stored {
        expires: 7,
        stamp: 9,
        body: "\"hi\"".into(),
    };
    assert_eq!(Stored::decode(&s.encode()), Some(s));
    assert_eq!(Stored::decode(&[0; 15]), None);
    let mut bad = vec![0; 16];
    bad.push(0xFF);
    assert_eq!(Stored::decode(&bad), None);
}

#[test]
fn a_short_header_is_refused_word_by_word() {
    let full = [0x11; 16];
    assert_eq!(
        Stored::decode_parts(&full, "\"hi\""),
        Some(Stored {
            expires: 0x1111_1111_1111_1111,
            stamp: 0x1111_1111_1111_1111,
            body: "\"hi\"".into(),
        })
    );
    // no first word: the header is shorter than 8 bytes
    assert_eq!(Stored::decode_parts(&full[..7], "\"hi\""), None);
    // a first word but no second: the header is shorter than 16 bytes
    assert_eq!(Stored::decode_parts(&full[..8], "\"hi\""), None);
    assert_eq!(Stored::decode_parts(&[], ""), None);
}

fn memory(entries: usize, ttl: u64) -> ResponseCache {
    let cfg = CacheConfig {
        entries,
        ttl_seconds: ttl,
        max_value_bytes: 32,
        path: String::new(),
    };
    ResponseCache::open_in(cfg, Arc::new(MemEnv::new()), 0)
}

#[test]
fn answers_are_served_until_they_expire() {
    let c = memory(8, 10);
    let key = Key::of(&json!("q"));
    assert_eq!(c.get_at::<String>(key, 100), None);
    c.put_at(key, &"answer", 100);
    assert_eq!(c.get_at::<String>(key, 109).as_deref(), Some("answer"));
    assert_eq!(c.get_at::<String>(key, 110), None, "stale at expiry");
    assert_eq!(c.lru.len(), 0, "a stale answer is dropped");
    let s = c.stats();
    assert_eq!(
        [&s["hits"], &s["misses"], &s["stores"]],
        [&json!(1), &json!(2), &json!(1)]
    );
    assert_eq!(s["on_disk"], false);
}

#[test]
fn an_answer_of_another_shape_is_a_miss_and_is_dropped() {
    let c = memory(8, 10);
    let key = Key::of(&json!("q"));
    c.put_at(key, &"text", 0);
    assert_eq!(c.get_at::<u32>(key, 0), None);
    assert_eq!(c.lru.len(), 0);
}

#[test]
fn oversized_answers_are_not_kept() {
    let c = memory(8, 10);
    let key = Key::of(&json!("q"));
    c.put_at(key, &"x".repeat(40), 0);
    assert_eq!(c.lru.len(), 0);
    assert_eq!(c.stats()["stores"], 0);
}

#[test]
fn evictions_are_counted() {
    let c = memory(8, 10);
    for n in 0..9u128 {
        c.put_at(k(n << 8), &n.to_string(), 0);
    }
    assert_eq!(c.stats()["evictions"], 1);
    assert_eq!(c.get_at::<String>(k(0), 0), None, "the oldest went");
}

fn on_disk(env: &MemEnv, entries: usize, now: u64) -> ResponseCache {
    let cfg = CacheConfig {
        entries,
        ttl_seconds: 100,
        path: "/cache".into(),
        ..CacheConfig::default()
    };
    ResponseCache::open_in(cfg, Arc::new(env.clone()), now)
}

fn disk_keys(env: &MemEnv) -> Vec<Vec<u8>> {
    let opts = DbOptions {
        env: Arc::new(env.clone()),
        ..DbOptions::default()
    };
    let db = Db::open(Path::new("/cache"), opts).expect("test setup failed");
    db.scan(&[], None)
        .expect("test setup failed")
        .into_iter()
        .map(|(k, _)| k)
        .collect()
}

#[test]
fn a_restart_keeps_the_answers_and_their_order() {
    let env = MemEnv::new();
    let c = on_disk(&env, 8, 0);
    assert_eq!(c.stats()["on_disk"], true);
    for n in 0..8u128 {
        c.put_at(k(n << 8), &n.to_string(), 0);
    }
    drop(c);

    let reopened = on_disk(&env, 8, 50);
    assert_eq!(reopened.lru.len(), 8);
    assert_eq!(
        reopened.get_at::<String>(k(3 << 8), 50).as_deref(),
        Some("3")
    );
    // the order survived: 0 is the oldest, so it goes first
    reopened.put_at(k(8 << 8), &"8", 50);
    assert_eq!(reopened.get_at::<String>(k(0), 50), None);
    drop(reopened);
    assert_eq!(disk_keys(&env).len(), 8, "the eviction reached the disk");
}

#[test]
fn stale_unreadable_and_surplus_rows_are_deleted_at_startup() {
    let env = MemEnv::new();
    // two sets; consecutive keys alternate between them, so none of the 12 is evicted
    let c = on_disk(&env, 16, 0);
    for n in 0..12u128 {
        c.put_at(
            k(n),
            &n.to_string(),
            u64::try_from(n).expect("test values fit u64") * 10,
        );
    }
    assert_eq!(c.lru.len(), 12);
    drop(c);
    {
        let opts = DbOptions {
            env: Arc::new(env.clone()),
            ..DbOptions::default()
        };
        let db = Db::open(Path::new("/cache"), opts).expect("test setup failed");
        db.put(b"not a key", b"").expect("test setup failed");
        db.put(&k(99 << 8).to_bytes(), b"short")
            .expect("test setup failed");
    }
    // At 125 with a ttl of 100, the answers stored at 0, 10 and 20 are stale. Nine are
    // left for one set of eight, so the oldest of them, 3, goes too.
    let restarted = on_disk(&env, 8, 125);
    assert_eq!(restarted.lru.len(), 8);
    let all: Vec<Option<String>> = (0..12u128).map(|n| restarted.get_at(k(n), 125)).collect();
    let kept: Vec<&str> = all.iter().flatten().map(String::as_str).collect();
    assert_eq!(kept, ["4", "5", "6", "7", "8", "9", "10", "11"]);
    drop(restarted);
    assert_eq!(
        disk_keys(&env).len(),
        8,
        "stale, unreadable and surplus rows deleted"
    );
}

#[test]
fn a_store_another_router_holds_means_memory_only() {
    let env = MemEnv::new();
    let first = on_disk(&env, 8, 0);
    let second = on_disk(&env, 8, 0);
    assert_eq!(first.stats()["on_disk"], true);
    assert_eq!(second.stats()["on_disk"], false);
    second.put_at(k(1), &"still cached", 0);
    assert_eq!(
        second.get_at::<String>(k(1), 0).as_deref(),
        Some("still cached")
    );
}

#[test]
fn a_failing_disk_is_given_up_and_memory_carries_on() {
    let env = MemEnv::new();
    let c = on_disk(&env, 8, 0);
    env.fail_after(0);
    c.put_at(k(1), &"one", 0);
    assert!(env.injected() > 0, "the write was tried");
    assert_eq!(c.stats()["on_disk"], false);
    let tried = env.ops();
    c.put_at(k(2), &"two", 0);
    assert_eq!(env.ops(), tried, "no more disk writes after the failure");
    assert_eq!(c.get_at::<String>(k(1), 0).as_deref(), Some("one"));
}

/// A fresh in-memory store holding eight flushed answers, so its table blocks are read
/// from the environment when the cache loads.
fn flushed_store() -> MemEnv {
    let env = MemEnv::new();
    let stored = on_disk(&env, 8, 0);
    for n in 0..8u128 {
        stored.put_at(k(n << 8), &n.to_string(), 0);
    }
    stored
        .disk
        .as_ref()
        .expect("the store opened")
        .flush()
        .expect("test setup failed");
    drop(stored);
    env
}

#[test]
fn a_disk_read_failure_at_startup_keeps_what_was_read_so_far() {
    let clean_env = flushed_store();
    let before = clean_env.ops();
    drop(on_disk(&clean_env, 8, 0));
    let clean_open = clean_env.ops() - before;
    // Failing each operation of a clean open in turn, each time on an identical fresh
    // store, reaches every failure point, including the table block reads of the load.
    let mut cut_short_loads = 0;
    for allowed in 0..clean_open {
        let env = flushed_store();
        env.fail_after(allowed);
        let reopened = on_disk(&env, 8, 0);
        env.heal();
        if reopened.disk.is_some() && reopened.lru.len() < 8 {
            cut_short_loads += 1;
        }
        for n in 0..8u128 {
            let answer = reopened.get_at::<String>(k(n << 8), 0);
            assert!(
                answer.is_none() || answer == Some(n.to_string()),
                "a failed startup must never serve a wrong answer"
            );
        }
    }
    assert!(
        cut_short_loads > 0,
        "some injected fault should hit the load after the store opened"
    );
}

struct Unserializable;

impl Serialize for Unserializable {
    fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        Err(serde::ser::Error::custom("no JSON for this answer"))
    }
}

#[test]
fn an_answer_that_cannot_be_serialized_is_not_stored() {
    let c = memory(8, 10);
    let key = Key::of(&json!("q"));
    c.put_at(key, &Unserializable, 0);
    assert_eq!(c.lru.len(), 0);
    assert_eq!(c.stats()["stores"], 0);
}

#[test]
fn the_real_filesystem_store_works_through_the_public_api() {
    let dir = std::env::temp_dir().join(format!("ai-router-cache-{}", std::process::id()));
    if let Err(error) = std::fs::remove_dir_all(&dir) {
        assert_eq!(
            error.kind(),
            std::io::ErrorKind::NotFound,
            "a cache dir left by an earlier run should be removable: {error}"
        );
    }
    let cfg = CacheConfig {
        path: dir.display().to_string(),
        ..CacheConfig::default()
    };
    let key = Key::of(&json!("q"));
    let c = ResponseCache::open(cfg.clone());
    c.put(key, &"answer");
    drop(c);
    let reopened = ResponseCache::open(cfg);
    assert_eq!(reopened.get::<String>(key).as_deref(), Some("answer"));
    drop(reopened);
    std::fs::remove_dir_all(&dir).expect("test setup failed");

    let without_disk = ResponseCache::open(CacheConfig {
        path: " ".into(),
        ..CacheConfig::default()
    });
    assert_eq!(without_disk.stats()["on_disk"], false);
}
