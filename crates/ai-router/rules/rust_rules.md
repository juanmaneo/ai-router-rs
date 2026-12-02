# Rust rules

Adds to `generic_rules.md`; wins over it for Rust. Baseline: edition 2024, stable toolchain.

## 1. Done means verified
1. Minimum: `cargo check` (all targets touched). A proposal that does not pass it is not done.
2. Full: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, and the project
   gate (e.g. `cargo xtask dev-check`) when it exists.
3. Clippy warnings are errors. Never silence one with `#[allow(...)]` without a comment saying WHY.
4. NEVER `#[allow(dead_code)]`, anywhere, tests included. Dead code is deleted, not silenced.

## 2. Errors
1. Propagate with `?`. Library code NEVER calls `unwrap()`, `expect()` or `panic!` on a `Result` or an
   `Option` that can be empty. No `todo!()` / `unimplemented!()` in delivered code.
2. Tests are the exception: `expect("what should have happened")` IS the assertion.
3. NEVER swallow: no `let _ = fallible()`, no `.ok()`, `.unwrap_or_default()`, `.is_ok()` or
   `if let Ok(..)` that drops the `Err`. Only best-effort cleanup may, with a comment saying WHY.
4. Typed all the way up: one `thiserror` enum per crate (or per module boundary), `#[from]` / `#[source]`
   to keep the cause chain, `kind()` and `raw_os_error()`. No `String`, `bool`, `Option` or
   `Box<dyn Error>` as an error mid-stack. `anyhow` only in a binary's `main` or a test, never in a library.
5. `to_string()` on an error only at the edges (HTTP body, log line, UI).
6. A function that must return `io::Error` adds context with
   `io::Error::new(err.kind(), format!("{context}: {err}"))`, NEVER `io::Error::other(text)`.
7. Every `?` is an error path and a coverage region: each one gets a test.

## 3. Ownership and allocation
1. Borrow before cloning. `clone()` only when ownership is really needed, never to calm the borrow checker.
2. Parameters take the most general borrowed form: `&str` not `&String`, `&[T]` not `&Vec<T>`,
   `impl AsRef<Path>` for paths, `impl IntoIterator` when only iteration is needed.
3. Return owned values; let the caller decide what to borrow.
4. `Rc` / `Arc` only for real shared ownership; `RefCell` / `Mutex` only for real shared mutation.
   Keep lock scopes short; never hold a lock across `.await`.
5. Iterators over index loops; `collect()` only when a collection is really needed.

## 4. Types and naming
1. NEVER shadow a variable (`let x = ...; let x = ...;` is forbidden, also in inner scopes).
2. Make invalid states unrepresentable: enums instead of bool flags, newtypes for units and ids,
   validated constructors returning `Result`.
3. No lossy `as` casts between numeric types: `From` / `TryFrom` (`u32::try_from(x)?`). `as` only where
   the conversion is lossless and obvious, or for float math with a comment.
4. `#[must_use]` on functions whose result must not be ignored; `#[non_exhaustive]` on public enums that
   may grow.
5. Derive `Debug` on public types; derive `Clone`, `PartialEq`, `Eq`, `Hash`, `Default` only when meaningful.
6. Naming follows the Rust API guidelines: `as_` (cheap borrow), `to_` (costly conversion), `into_`
   (consuming), `try_` (fallible), `new` / `with_` / `from_` constructors.
7. Keep `pub` minimal: `pub(crate)` by default, `pub` only for the real API.

## 5. `unsafe`
1. Prefer safe Rust; `unsafe` is justified only when a low-level requirement cannot be met safely.
   An agent must not introduce `unsafe` autonomously. Explain why safe alternatives do not apply and
   obtain explicit human approval before adding it.
2. Crates without `unsafe` set `[lints.rust] unsafe_code = "forbid"`. Do not relax this lint without
   explicit human approval. If approved unsafe code is needed, scope the lint exception to the
   smallest module rather than allowing it crate-wide.
3. Safe wrapper first: `std`, then a dependency already used (`rustix`, `memmap2`), raw `libc` last.
4. Where it must exist (FFI to a C SDK, hardware registers): one module per SDK / window / syscall,
   `#![allow(unsafe_code)]` on that module only, a `// SAFETY:` comment on every block stating the
   invariant, the invariant checked in safe code first, thin wrappers returning typed errors.
5. `std::env::set_var` / `remove_var` are FORBIDDEN everywhere, tests included: use `Command::env` or
   pass the lookup to the sole entry point.
6. A change adding `unsafe` says so in its summary, with the safe alternatives tried.

## 6. Tests
1. Integration tests in `tests/`, through the public API only. No tests of private functions, no
   `#[cfg(test)] mod tests` inside source files.
2. No public test hooks: no `foo_with_clock` twin, no `#[doc(hidden)]` helper, no `testing` feature that
   only tests use. Fake below the API (simulators, mock servers, `Command::env`, files).
3. Shared test helpers live under `tests/` (one helper crate or module), never in production code.
4. Coverage never drops; if the project has a coverage gate, it stays at its threshold.

## 7. Concurrency and async
1. Prefer message passing (channels) over shared state.
2. No blocking call (file, network, `std::thread::sleep`, heavy compute) inside an async task:
   use the runtime's async APIs or `spawn_blocking`.
3. Every spawned thread or task is joined or owned by something that joins it; its errors are propagated.

## 8. Comments and docs
1. `///` on every public item: contract, errors (`# Errors`), panics if any (`# Panics`), examples when
   useful (they are doctests: they must compile).
2. `//` comments explain WHY only.

## 9. Dependencies
1. A new crate needs a reason the standard library and the existing dependencies cannot cover.
2. Prefer small, maintained, widely used crates with a permissive license.
3. Enable only the features used (`default-features = false` when it matters).
