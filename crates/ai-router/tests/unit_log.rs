#![allow(clippy::expect_used)]
//! Unit tests for `ai_router::log`, exercising the public API.

use super::*;

use std::sync::Mutex;

static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Lines;

impl log::Log for Lines {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }

    fn log(&self, record: &log::Record) {
        LINES
            .lock()
            .expect("test setup failed")
            .push(record.args().to_string());
    }

    fn flush(&self) {}
}

/// Without a tracing subscriber, `tracing` passes each line to the `log` crate instead.
/// That path is the only one that formats these arguments, so it has to run here.
#[test]
fn without_a_subscriber_the_lines_reach_the_log_crate() {
    static LOGGER: Lines = Lines;
    log::set_logger(&LOGGER).expect("no other test in this binary installs a logger");
    log::set_max_level(log::LevelFilter::Trace);
    __info(format_args!("info {}", 1));
    __warn(format_args!("warn {}", 2));
    __debug(format_args!("debug {}", 3));
    log::logger().flush();
    let lines = LINES.lock().expect("test setup failed").clone();
    for want in ["info 1", "warn 2", "debug 3"] {
        assert!(lines.iter().any(|l| l == want));
    }
}
