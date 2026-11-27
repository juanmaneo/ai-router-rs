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
mod tests {
    use super::*;
    use std::sync::Mutex;

    static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

    struct Lines;

    impl log::Log for Lines {
        fn enabled(&self, _: &log::Metadata) -> bool {
            true
        }

        fn log(&self, record: &log::Record) {
            LINES.lock().unwrap().push(record.args().to_string());
        }

        fn flush(&self) {}
    }

    /// Without a tracing subscriber, `tracing` passes each line to the `log` crate instead.
    /// That path is the only one that formats these arguments, so it has to run here.
    #[test]
    fn without_a_subscriber_the_lines_reach_the_log_crate() {
        static LOGGER: Lines = Lines;
        let _ = log::set_logger(&LOGGER);
        log::set_max_level(log::LevelFilter::Trace);
        __info(format_args!("info {}", 1));
        __warn(format_args!("warn {}", 2));
        __debug(format_args!("debug {}", 3));
        log::logger().flush();
        let lines = LINES.lock().unwrap().clone();
        for want in ["info 1", "warn 2", "debug 3"] {
            assert!(lines.iter().any(|l| l == want));
        }
    }
}
