#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Mutex access that survives poisoning. A panic while a lock is held (in a request task, say)
//! must not take the whole router down, so every lock in the crate goes through here.

use std::sync::{Mutex, MutexGuard};

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

#[cfg(test)]
#[path = "../tests/unit_sync.rs"]
mod tests;
