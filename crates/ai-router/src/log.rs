#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Log lines: `info!`, `warn!` and `debug!`, with `format!`-style arguments.
//!
//! Each macro forwards to one function per level. A `tracing` event expands to an enabled
//! branch and a disabled branch at every call site, and a process only takes one of them,
//! so the branches would be left uncovered in most places. Here they exist once per level,
//! and the test suite takes both: most tests run without a subscriber, `tests/logging.rs`
//! runs with one at debug level.

use std::fmt::Arguments;

/// Emits one informational tracing event carrying `args`.
pub fn info(args: Arguments<'_>) {
    tracing::info!("{args}");
}

/// Emits one warning tracing event carrying `args`.
pub fn warn(args: Arguments<'_>) {
    tracing::warn!("{args}");
}

/// Emits one debug tracing event carrying `args`.
pub fn debug(args: Arguments<'_>) {
    tracing::debug!("{args}");
}

/// Emits an informational tracing event using format-style arguments.
#[macro_export]
macro_rules! info {
    ($($arg:tt)*) => { $crate::log::info(format_args!($($arg)*)) };
}

/// Emits a warning tracing event using format-style arguments.
#[macro_export]
macro_rules! warn {
    ($($arg:tt)*) => { $crate::log::warn(format_args!($($arg)*)) };
}

/// Emits a debug tracing event using format-style arguments.
#[macro_export]
macro_rules! debug {
    ($($arg:tt)*) => { $crate::log::debug(format_args!($($arg)*)) };
}
