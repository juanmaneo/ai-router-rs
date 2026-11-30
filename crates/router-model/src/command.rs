#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Command operations used by the `router-model` CLI.

use crate::Error;
use router_shared::scorer::Weights;
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Error>;

/// Writes text to a new file, unless `force` permits replacing an existing file.
///
/// # Errors
///
/// Returns an error if the destination exists without `force`, its parent cannot be created,
/// or the file cannot be written.
pub fn write_new(path: &Path, text: &str, force: bool) -> Result<()> {
    if path.try_exists().map_err(|source| Error::Io {
        context: "cannot inspect",
        path: path.to_path_buf(),
        source,
    })? && !force
    {
        return Err(Error::ExistingOutput(path.to_path_buf()));
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|source| Error::Io {
            context: "cannot create directory for",
            path: dir.to_path_buf(),
            source,
        })?;
    }
    std::fs::write(path, text).map_err(|source| Error::Io {
        context: "cannot write",
        path: path.to_path_buf(),
        source,
    })
}

/// Serializes weights as the editable TOML document used by the CLI.
pub fn weights_toml(weights: &Weights) -> String {
    weights.to_toml_string()
}

/// Writes built-in weights to the selected output or prints them to stdout.
///
/// # Errors
///
/// Returns an error if serialization or file output fails.
pub fn init_cmd(out: Option<PathBuf>, force: bool) -> Result<()> {
    let text = weights_toml(&Weights::default());
    match out {
        None => print!("{text}"),
        Some(path) => {
            write_new(&path, &text, force)?;
            eprintln!("wrote {}", path.display());
        }
    }
    Ok(())
}

/// Writes fitted weights as TOML.
///
/// # Errors
///
/// Returns an error if serialization or file output fails.
pub fn write_fitted(out: &Path, fitted: &Weights, force: bool) -> Result<()> {
    write_new(out, &weights_toml(fitted), force)
}
