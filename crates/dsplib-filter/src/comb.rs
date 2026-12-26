// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Comb filters, which remove or keep a frequency and its harmonics.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::notch::notch;
use crate::primitives::design::representation::{Zpk, sos};
use dsplib_core::invalid;

/// Designs a cascade of notches on `fundamental_hz` and its harmonics. [`iircomb`]
/// designs one filter for all harmonics up to Nyquist.
///
/// `harmonics` counts the fundamental. Three at 60 Hz remove 60, 120 and 180 Hz.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
/// `harmonics` is zero, and the errors of [`notch`] for any harmonic. That
/// includes a harmonic at or above Nyquist.
pub fn comb(
    fundamental_hz: f64,
    quality: f64,
    sample_rate_hz: f64,
    harmonics: usize,
) -> Result<Vec<[f64; 6]>> {
    if harmonics == 0 {
        return Err(invalid("a comb needs at least the fundamental"));
    }
    (1..=harmonics)
        .map(|index| notch(fundamental_hz * index as f64, quality, sample_rate_hz))
        .collect()
}

/// Whether an [`iircomb`] removes its bands or keeps only them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CombKind {
    /// Removes the bands.
    #[default]
    Notch,
    /// Keeps the bands and removes the rest.
    Peak,
}

/// Designs one comb filter as second-order sections, with bands `frequency_hz` apart
/// up to Nyquist. Matches SciPy's `iircomb`.
///
/// `quality` is `frequency_hz` divided by the -3 dB width of a band.
///
/// # Zero frequency
///
/// `pass_zero` sets whether the filter passes zero frequency. SciPy's default is
/// `false`. A filter that passes it removes bands at odd multiples of
/// `frequency_hz / 2`, or keeps bands at zero, `frequency_hz` and its harmonics. A
/// filter that does not pass it removes or keeps the other set.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
///
/// * `sample_rate_hz` or `quality` is not positive and finite.
/// * `frequency_hz` is not strictly between zero and Nyquist.
/// * The sampling rate is not a whole multiple of `frequency_hz`. The tolerance
///   is 1e-14 of the sampling rate.
/// * The quality factor puts the poles on or outside the unit circle.
pub fn iircomb(
    frequency_hz: f64,
    quality: f64,
    sample_rate_hz: f64,
    kind: CombKind,
    pass_zero: bool,
) -> Result<Vec<[f64; 6]>> {
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("the sampling rate must be positive and finite"));
    }
    if !(quality.is_finite() && quality > 0.0) {
        return Err(invalid("the quality factor must be positive and finite"));
    }
    if !(frequency_hz > 0.0 && frequency_hz < sample_rate_hz / 2.0) {
        return Err(invalid(
            "the comb frequency must be between zero and the Nyquist frequency",
        ));
    }
    let order = (sample_rate_hz / frequency_hz).round();
    if ((frequency_hz - sample_rate_hz / order) / sample_rate_hz).abs() > 1e-14 {
        return Err(invalid(
            "the sampling rate must be a whole multiple of the comb frequency",
        ));
    }
    let width = 2.0 * std::f64::consts::PI * frequency_hz / sample_rate_hz / quality;
    let beta = (order * width / 4.0).tan();
    let (g0, g) = match kind {
        CombKind::Notch => (1.0, 0.0),
        CombKind::Peak => (0.0, 1.0),
    };
    let ax = (1.0 - beta) / (1.0 + beta);
    let bx = (g0 + g * beta) / (1.0 + beta);
    let cx = (g0 - g * beta) / (1.0 + beta);
    if !(ax.abs() < 1.0 && bx.is_finite() && bx != 0.0 && cx.is_finite()) {
        return Err(invalid(
            "the quality factor puts the comb's poles on or outside the unit circle",
        ));
    }
    let sign = match (kind, pass_zero) {
        (CombKind::Peak, true) | (CombKind::Notch, false) => -1.0,
        _ => 1.0,
    };
    // `1 + q z^-N` has the roots of `z^N = -q`.
    let n = order as usize;
    let roots = |q: f64| -> Vec<num_complex::Complex64> {
        let radius = q.abs().powf(1.0 / order);
        let start = if -q < 0.0 { std::f64::consts::PI } else { 0.0 };
        (0..n)
            .map(|k| {
                let angle = (start + 2.0 * std::f64::consts::PI * k as f64) / order;
                num_complex::Complex64::from_polar(radius, angle)
            })
            .collect()
    };
    sos::from_zpk(&Zpk {
        zeros: roots(sign * cx / bx),
        poles: roots(sign * ax),
        gain: bx,
    })
}
