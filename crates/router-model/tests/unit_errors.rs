#![allow(clippy::expect_used)]
//! The typed `router_model::Error`: the I/O kinds and OS codes it reports, and the
//! public calls that produce each failure.

use router_model::Error;
use router_model::command::{init_cmd, write_new};
use router_model::data::{load, read_records};
use router_model::fit::{FitOptions, fit, save_safetensors};
use router_shared::scorer::{Scorer, Weights};
use std::io;
use std::path::PathBuf;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let dir =
            std::env::temp_dir().join(format!("router-model-errors-{}-{name}", std::process::id()));
        // Remove a previous run's scratch directory; cleanup is best-effort for test setup.
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).expect("test setup failed");
        Dir(dir)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        // Scratch cleanup must not panic during unwinding from a failed assertion.
        std::fs::remove_dir_all(&self.0).ok();
    }
}

#[test]
fn a_missing_file_has_the_not_found_kind() {
    let d = Dir::new("kind");
    let err = read_records(&d.file("nope.jsonl")).expect_err("reading a missing log should fail");
    assert_eq!(
        err.kind(),
        Some(io::ErrorKind::NotFound),
        "a missing file should report the NotFound kind, got: {err}"
    );
}

#[test]
fn a_missing_file_reports_the_os_error_code_of_the_failed_read() {
    let d = Dir::new("os-code");
    let missing = d.file("nope.jsonl");
    let expected = std::fs::read(&missing)
        .expect_err("test setup failed")
        .raw_os_error();
    assert!(
        expected.is_some(),
        "test setup: a missing file should carry an OS error code"
    );
    let err = read_records(&missing).expect_err("reading a missing log should fail");
    assert_eq!(
        err.raw_os_error(),
        expected,
        "the OS code of the failed read should be reported, got: {err}"
    );
}

#[test]
fn an_io_kind_below_a_tensor_error_is_reported() {
    let d = Dir::new("tensor-kind");
    let path = d.file("no-such-dir/weights.safetensors");
    let err = save_safetensors(&Weights::default(), &path)
        .expect_err("writing into a missing directory should fail");
    assert_eq!(
        err.kind(),
        Some(io::ErrorKind::NotFound),
        "the I/O kind under a safetensors error should be reported, got: {err}"
    );
}

#[test]
fn a_parse_error_has_no_io_kind() {
    let d = Dir::new("parse-kind");
    let path = d.file("bad.jsonl");
    std::fs::write(&path, "not json\n").expect("test setup failed");
    let err = load(&[&path]).expect_err("a malformed line should fail to load");
    assert_eq!(
        err.kind(),
        None,
        "a JSON parse error has no I/O cause, so it should have no kind, got: {err}"
    );
}

#[test]
fn a_parse_error_has_no_os_error_code() {
    let d = Dir::new("parse-os-code");
    let path = d.file("bad.jsonl");
    std::fs::write(&path, "not json\n").expect("test setup failed");
    let err = load(&[&path]).expect_err("a malformed line should fail to load");
    assert_eq!(
        err.raw_os_error(),
        None,
        "a JSON parse error has no OS error code, got: {err}"
    );
}

#[test]
fn an_error_without_a_cause_has_no_os_error_code() {
    let err = fit(&Scorer::default(), &[], &FitOptions::default())
        .expect_err("fitting no examples should fail");
    assert!(
        matches!(err, Error::NoExamples),
        "fitting no examples should report NoExamples, got: {err}"
    );
    assert_eq!(
        err.raw_os_error(),
        None,
        "NoExamples has no OS error code, got: {err}"
    );
}

#[cfg(unix)]
#[test]
fn a_parent_directory_that_cannot_be_created_is_reported() {
    let d = Dir::new("uncreatable-dir");
    let link = d.file("link");
    std::os::unix::fs::symlink(d.file("missing-target"), &link).expect("test setup failed");
    let err = init_cmd(Some(link.join("weights.toml")), false)
        .expect_err("a directory that cannot be created should fail");
    assert!(
        err.to_string().contains("cannot create directory for"),
        "the failure should name the directory it could not create, got: {err}"
    );
    assert_eq!(
        err.kind(),
        Some(io::ErrorKind::AlreadyExists),
        "a dangling link in the way should report AlreadyExists, got: {err}"
    );
}

#[test]
fn a_destination_below_a_regular_file_cannot_be_inspected() {
    let d = Dir::new("inspect");
    std::fs::write(d.file("plain"), "x").expect("test setup failed");
    let err = write_new(&d.file("plain/weights.toml"), "x", false)
        .expect_err("a destination below a regular file should fail");
    assert!(
        err.to_string().contains("cannot inspect"),
        "the failure should say the destination could not be inspected, got: {err}"
    );
    assert!(
        err.kind().is_some(),
        "the failure should carry the I/O error kind, got: {err}"
    );
}
