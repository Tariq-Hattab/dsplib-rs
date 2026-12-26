// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A notch filter, which removes one frequency.

use crate::Result;
use dsplib_core::invalid;

/// Designs a second-order notch, which removes one frequency.
///
/// `quality` is the center frequency divided by the -3 dB width, so a larger
/// value is a narrower notch. Matches SciPy's `iirnotch`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
///
/// * `sample_rate_hz` or `quality` is not positive and finite.
/// * `frequency_hz` is not finite or not strictly between zero and Nyquist.
/// * A coefficient is not finite.
/// * The poles are on or outside the unit circle.
pub fn notch(frequency_hz: f64, quality: f64, sample_rate_hz: f64) -> Result<[f64; 6]> {
    resonator(frequency_hz, quality, sample_rate_hz, true)
}

pub(crate) fn resonator(
    frequency_hz: f64,
    quality: f64,
    sample_rate_hz: f64,
    reject: bool,
) -> Result<[f64; 6]> {
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("sampling rate must be a positive frequency"));
    }
    if !(quality.is_finite() && quality > 0.0) {
        return Err(invalid("quality factor must be positive"));
    }
    let nyquist = sample_rate_hz / 2.0;
    if !(frequency_hz.is_finite() && frequency_hz > 0.0 && frequency_hz < nyquist) {
        return Err(invalid(
            "notch frequency must lie strictly between zero and the Nyquist frequency",
        ));
    }
    let center = std::f64::consts::PI * frequency_hz / nyquist;
    let width = center / quality;
    // Half-power design: the response is -3.01 dB at the two edges of `width`.
    let beta = (width / 2.0).tan();
    let scale = 1.0 / (1.0 + beta);
    let section = if reject {
        [
            scale,
            -2.0 * center.cos() * scale,
            scale,
            1.0,
            -2.0 * center.cos() * scale,
            2.0 * scale - 1.0,
        ]
    } else {
        [
            1.0 - scale,
            0.0,
            -(1.0 - scale),
            1.0,
            -2.0 * center.cos() * scale,
            2.0 * scale - 1.0,
        ]
    };
    if !section.iter().all(|value| value.is_finite()) {
        return Err(invalid("resonator coefficients are not finite"));
    }
    if section[5].abs() >= 1.0
        || 1.0 + section[4] + section[5] <= 0.0
        || 1.0 - section[4] + section[5] <= 0.0
    {
        return Err(invalid(
            "the requested quality factor puts the resonator on or outside the unit circle",
        ));
    }
    Ok(section)
}
