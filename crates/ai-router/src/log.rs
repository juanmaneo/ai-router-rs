#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Log lines: `info!`, `warn!` and `debug!`, with `format!`-style arguments.
//!
//! Each macro forwards to one function per level. A `tracing` event expands to an enabled
//! branch and a disabled branch at every call site, and a process only takes one of them,
//! so the branches would be left uncovered in most places. Here they exist once per level,
//! and the test suite takes both: most tests run without a subscriber, `tests/logging.rs`
//! runs with one at debug level.

use std::fmt::Arguments;

/// Internal target for the exported informational logging macro.
#[doc(hidden)]
pub fn __info(args: Arguments<'_>) {
    tracing::info!("{args}");
}

/// Internal target for the exported warning logging macro.
#[doc(hidden)]
pub fn __warn(args: Arguments<'_>) {
    tracing::warn!("{args}");
}

/// Internal target for the exported debug logging macro.
#[doc(hidden)]
pub fn __debug(args: Arguments<'_>) {
    tracing::debug!("{args}");
}

/// Emits an informational tracing event using format-style arguments.
#[macro_export]
macro_rules! info {
    ($($arg:tt)*) => { $crate::log::__info(format_args!($($arg)*)) };
}

/// Emits a warning tracing event using format-style arguments.
#[macro_export]
macro_rules! warn {
    ($($arg:tt)*) => { $crate::log::__warn(format_args!($($arg)*)) };
}

/// Emits a debug tracing event using format-style arguments.
#[macro_export]
macro_rules! debug {
    ($($arg:tt)*) => { $crate::log::__debug(format_args!($($arg)*)) };
}

#[cfg(test)]
#[path = "../tests/unit_log.rs"]
mod tests;
