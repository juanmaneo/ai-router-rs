#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Log lines: `info!`, `warn!` and `debug!`, with `format!`-style arguments.
//!
//! Each macro forwards to one function per level. A `tracing` event expands to an enabled
//! branch and a disabled branch at every call site, and a process only takes one of them,
//! so the branches would be left uncovered in most places. Here they exist once per level,
//! and the test suite takes both: most tests run without a subscriber, `tests/logging.rs`
//! runs with one at debug level.

use std::fmt::Arguments;

#[doc(hidden)]
pub fn __info(args: Arguments<'_>) {
    tracing::info!("{args}");
}

#[doc(hidden)]
pub fn __warn(args: Arguments<'_>) {
    tracing::warn!("{args}");
}

#[doc(hidden)]
pub fn __debug(args: Arguments<'_>) {
    tracing::debug!("{args}");
}

#[macro_export]
macro_rules! info {
    ($($arg:tt)*) => { $crate::log::__info(format_args!($($arg)*)) };
}

#[macro_export]
macro_rules! warn {
    ($($arg:tt)*) => { $crate::log::__warn(format_args!($($arg)*)) };
}

#[macro_export]
macro_rules! debug {
    ($($arg:tt)*) => { $crate::log::__debug(format_args!($($arg)*)) };
}

#[cfg(test)]
#[path = "../tests/unit_log.rs"]
mod tests;
