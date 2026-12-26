// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Detrending, tapering and fast Fourier transform (FFT) of one frame, and the
//! scaling of a spectral estimate. Welch's method and the short-time Fourier
//! transform (STFT) share them.

use realfft::RealToComplex;
use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::{Detrend, DspError, Result};
use dsplib_core::invalid;
use dsplib_filter::detrend::fit_single;

/// The unit of a spectral estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Scaling {
    /// Power per hertz, the usual power spectral density (PSD) and the default.
    /// Integrating over frequency estimates mean square, or variance after centering.
    /// A narrow peak can change height when the segment length changes.
    #[default]
    Density,
    /// Power per bin. An isolated sinusoid of amplitude `A` centered on a positive bin
    /// below Nyquist gives `A^2 / 2` in a one-sided spectrum when the taper keeps
    /// its positive and negative frequency components separate.
    Spectrum,
}

/// Detrends one frame, multiplies it by `taper` and writes its one-sided FFT
/// to `spectrum`. `buffer` holds the windowed frame, zero-padded to its length.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `taper` is not as long as `samples` or
/// `buffer` is shorter, and [`DspError::Kernel`] when the FFT fails.
pub fn transform_frame(
    samples: &[f64],
    taper: &[f64],
    detrend: Detrend,
    forward: &dyn RealToComplex<f64>,
    buffer: &mut [f64],
    spectrum: &mut [Complex<f64>],
    scratch: &mut [Complex<f64>],
) -> Result<()> {
    // A short taper or buffer would leave the previous frame's samples in the transform.
    if taper.len() != samples.len() || buffer.len() < samples.len() {
        return Err(invalid(format!(
            "a {}-sample frame needs a taper of its length and a buffer at least as long, not {} and {}",
            samples.len(),
            taper.len(),
            buffer.len()
        )));
    }
    buffer[samples.len()..].fill(0.0);
    let trend = fit_single(detrend, samples)?;
    if trend.is_identity() {
        for ((value, sample), weight) in buffer.iter_mut().zip(samples).zip(taper) {
            *value = sample * weight;
        }
    } else {
        for (index, ((value, sample), weight)) in
            buffer.iter_mut().zip(samples).zip(taper).enumerate()
        {
            *value = (sample - trend.at(index)) * weight;
        }
    }
    forward
        .process_with_scratch(buffer, spectrum, scratch)
        .map_err(|error| DspError::Kernel(format!("frame FFT failed: {error}")))
}
