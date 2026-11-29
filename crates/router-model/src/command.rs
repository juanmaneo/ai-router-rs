#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Shared command helpers used by the CLI and its integration tests.

use anyhow::{Result, bail};
use router_shared::scorer::Weights;
use std::path::{Path, PathBuf};

#[doc(hidden)]
pub fn write_new(path: &Path, text: &str, force: bool) -> Result<()> {
    if path.exists() && !force {
        bail!("{} exists (use --force to overwrite)", path.display());
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, text).with_context(|| format!("cannot write {}", path.display()))
}

use anyhow::Context;

/// Converts weights serialization errors to the CLI's error type.
#[doc(hidden)]
pub fn weights_toml(weights: &Weights) -> Result<String> {
    weights.to_toml_string().map_err(anyhow::Error::msg)
}

/// Initializes weights, allowing the serializer to be injected for error-path testing.
#[doc(hidden)]
pub fn init_cmd_with(
    out: Option<PathBuf>,
    force: bool,
    serialize: &dyn Fn(&Weights) -> Result<String>,
) -> Result<()> {
    let text = serialize(&Weights::default())?;
    match out {
        None => print!("{text}"),
        Some(path) => {
            write_new(&path, &text, force)?;
            eprintln!("wrote {}", path.display());
        }
    }
    Ok(())
}

/// Writes fitted weights, allowing the serializer to be injected for error-path testing.
#[doc(hidden)]
pub fn write_fitted(
    out: &Path,
    fitted: &Weights,
    force: bool,
    serialize: &dyn Fn(&Weights) -> Result<String>,
) -> Result<()> {
    write_new(out, &serialize(fitted)?, force)
}
