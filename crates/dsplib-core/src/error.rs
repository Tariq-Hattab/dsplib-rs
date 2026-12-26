// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The error type of this crate.

/// Describes why a signal processing operation failed.
///
/// A failed call returns only its error.
#[derive(Debug, thiserror::Error)]
pub enum DspError {
    /// The data shape, resource request or filter definition is invalid.
    #[error("invalid signal-processing request: {0}")]
    Invalid(String),
    /// The caller set the cancellation flag. Methods check it before each block and
    /// between passes.
    #[error("signal processing cancelled")]
    Cancelled,
    /// A NaN or infinite input, or a numerical overflow. The method leaves the input unchanged.
    #[error("non-finite sample or filter state during {0}")]
    NonFinite(&'static str),
    /// A [`SampleSource`](crate::SampleSource) failed to read a window.
    #[error("sample source failed: {0}")]
    Source(Box<dyn std::error::Error + Send + Sync>),
    /// Scratch storage creation or access failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// A numerical dependency rejected an operation.
    #[error("numerical kernel failed: {0}")]
    Kernel(String),
    /// Resampling failed.
    #[error("resampling failed: {0}")]
    Resample(String),
    /// A scoped worker failed before returning a result.
    #[error("signal-processing worker panicked")]
    WorkerPanicked,
}

pub(crate) type Result<T> = std::result::Result<T, DspError>;

/// Returns a [`DspError::Invalid`] that carries `message`.
#[doc(hidden)]
pub fn invalid(message: impl Into<String>) -> DspError {
    DspError::Invalid(message.into())
}
