#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::sync`.

use super::*;

#[test]
fn a_poisoned_lock_is_still_usable() {
    let m = Mutex::new(1);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _held = m.lock().expect("test setup failed");
        panic!("poison the lock");
    }));
    assert!(m.is_poisoned());
    assert_eq!(*lock(&m), 1);
}
