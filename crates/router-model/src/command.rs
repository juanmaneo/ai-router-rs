//! Command operations used by the `router-model` CLI.

use crate::Error;
use crate::fit::save_safetensors;
use ai_router_shared::scorer::Weights;
use std::io::{self, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Error>;

/// Fails with [`Error::ExistingOutput`] when `path` exists and `force` is not set.
fn refuse_existing(path: &Path, force: bool) -> Result<()> {
    let exists = path.try_exists().map_err(|source| Error::Io {
        context: "cannot inspect",
        path: path.to_path_buf(),
        source,
    })?;
    if exists && !force {
        return Err(Error::ExistingOutput(path.to_path_buf()));
    }
    Ok(())
}

/// Writes text to a new file, unless `force` permits replacing an existing file.
///
/// # Errors
///
/// Returns an error if the destination exists without `force`, its parent cannot be created,
/// or the file cannot be written.
pub fn write_new(path: &Path, text: &str, force: bool) -> Result<()> {
    refuse_existing(path, force)?;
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
#[must_use]
pub fn weights_toml(weights: &Weights) -> String {
    weights.to_toml_string()
}

/// Writes built-in weights to the selected output or prints them to stdout.
///
/// # Errors
///
/// Returns an error if stdout or file output fails.
pub fn init_cmd(out: Option<&Path>, force: bool) -> Result<()> {
    let text = weights_toml(&Weights::default());
    match out {
        None => {
            io::stdout().lock().write_all(text.as_bytes())?;
        }
        Some(path) => {
            write_new(path, &text, force)?;
            eprintln!("wrote {}", path.display());
        }
    }
    Ok(())
}

/// Writes fitted weights as TOML.
///
/// # Errors
///
/// Returns an error if file output fails.
pub fn write_fitted(out: &Path, fitted: &Weights, force: bool) -> Result<()> {
    write_new(out, &weights_toml(fitted), force)
}

/// Writes fitted weights as a safetensors linear layer (see [`save_safetensors`]),
/// unless the destination exists and `force` is not set.
///
/// # Errors
///
/// Returns [`Error::ExistingOutput`] if the destination exists without `force`,
/// [`Error::Io`] if it cannot be inspected, or [`Error::TensorFile`] if it cannot be written.
pub fn write_safetensors(out: &Path, fitted: &Weights, force: bool) -> Result<()> {
    refuse_existing(out, force)?;
    save_safetensors(fitted, out)
}
