// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The interface of a wavelet for the continuous transform.

use num_complex::Complex;

use super::TimeFrequencyLimits;
use crate::Result;

/// A wavelet for the continuous wavelet transform. Implement it to add a wavelet.
///
/// The response multiplies the spectrum of the signal, so it includes the conjugation. The
/// plan does the dilation, the normalization and the Fourier transforms.
pub trait CwtWavelet {
    /// An identifier of the wavelet.
    fn name(&self) -> &'static str;
    /// Whether the response is zero at every negative frequency.
    fn is_analytic(&self) -> bool;
    /// Returns the positive angular frequency where the unscaled wavelet peaks.
    ///
    /// # Errors
    ///
    /// Returns an error when the parameters give no positive, finite peak.
    /// In that case, [`WaveletFamily`](super::WaveletFamily) returns
    /// [`DspError::Invalid`](crate::DspError::Invalid).
    fn peak_angular_frequency(&self) -> Result<f64>;
    /// Checks the parameters against `limits` before any buffer is built.
    ///
    /// # Errors
    ///
    /// Returns an error when a parameter is invalid or exceeds `limits`.
    /// [`WaveletFamily`](super::WaveletFamily) returns
    /// [`DspError::Invalid`](crate::DspError::Invalid) when a shape parameter
    /// is not positive and finite, when a compact support
    /// reaches zero frequency or cannot be represented in `f64`, when an order is
    /// zero or above `max_wavelet_order`, when the B-spline workspace exceeds
    /// `max_buffer_bytes`, or when the peak is not positive and finite.
    fn validate(&self, limits: &TimeFrequencyLimits) -> Result<()>;
    /// Writes the analysis response at each of `angular_frequencies` into
    /// `response`.
    ///
    /// # Errors
    ///
    /// Returns an error when the lengths differ or a value cannot be
    /// computed. [`WaveletFamily`](super::WaveletFamily) returns
    /// [`DspError::Invalid`](crate::DspError::Invalid) when the lengths
    /// differ, when the peak is invalid, when a B-spline order is zero or its
    /// workspace size overflows, or when a frequency is not finite. It returns
    /// [`DspError::NonFinite`](crate::DspError::NonFinite) when a
    /// response value is not finite.
    fn fill_analysis_response(
        &self,
        angular_frequencies: &[f64],
        response: &mut [Complex<f64>],
    ) -> Result<()>;
}
