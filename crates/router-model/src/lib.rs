//! Fits, evaluates and exports the ai-router scoring weights.

#![deny(clippy::unwrap_used, clippy::expect_used)]

pub mod command;
pub mod data;
pub mod eval;
pub mod fit;

use std::io;
use std::path::PathBuf;

/// Errors returned by the ai-router-model library.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Writing command output to stdout failed.
    #[error("cannot write stdout: {0}")]
    Output(#[from] io::Error),
    /// A filesystem operation failed at the given path.
    #[error("{context} {path}: {source}")]
    Io {
        /// Operation description used in the displayed error.
        context: &'static str,
        /// Path involved in the failed operation.
        path: PathBuf,
        /// Original filesystem error.
        #[source]
        source: io::Error,
    },
    /// JSON input could not be parsed at the given location.
    #[error("cannot parse {location}: {source}")]
    Json {
        /// File and line, or another input location description.
        location: String,
        /// Original JSON parser error.
        #[source]
        source: serde_json::Error,
    },
    /// The destination exists and overwrite was not enabled.
    #[error("{0} exists (use --force to overwrite)")]
    ExistingOutput(PathBuf),
    /// Fitting was requested with no examples.
    #[error("no examples to fit")]
    NoExamples,

    /// Safetensors serialization failed at the given output path.
    #[error("cannot write safetensors file {path}: {source}")]
    TensorFile {
        /// Output path involved in serialization.
        path: PathBuf,
        /// Original safetensors serialization error.
        #[source]
        source: safetensors::tensor::SafeTensorError,
    },
}

impl Error {
    /// Returns the I/O error kind in the cause chain, if this error came from I/O.
    #[must_use]
    pub fn kind(&self) -> Option<io::ErrorKind> {
        self.io_source().map(io::Error::kind)
    }

    /// Returns the raw operating-system error in the cause chain, if available.
    #[must_use]
    pub fn raw_os_error(&self) -> Option<i32> {
        self.io_source().and_then(io::Error::raw_os_error)
    }

    fn io_source(&self) -> Option<&io::Error> {
        let mut source = std::error::Error::source(self);
        while let Some(error) = source {
            if let Some(io_error) = error.downcast_ref::<io::Error>() {
                return Some(io_error);
            }
            source = error.source();
        }
        None
    }
}

/// A count as a float, for averages and ratios.
// WHY: f64 is exact up to 2^53; no example set or confusion matrix held in
// memory comes near that, and above it the ratio is still the right magnitude.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn count_as_f64(n: usize) -> f64 {
    n as f64
}
