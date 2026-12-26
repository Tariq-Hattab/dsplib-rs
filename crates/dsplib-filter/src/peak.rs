// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A peak filter passes a band around one frequency.

use crate::Result;
use crate::notch::resonator;

/// Designs a second-order filter centered on `frequency_hz`.
///
/// The quality factor is the center frequency divided by the half-power bandwidth.
/// The filter complements [`notch`](crate::notch::notch) and matches SciPy's `iirpeak`.
///
/// # Errors
///
/// Returns the errors of [`notch`](crate::notch::notch), for the same conditions.
pub fn peak(frequency_hz: f64, quality: f64, sample_rate_hz: f64) -> Result<[f64; 6]> {
    resonator(frequency_hz, quality, sample_rate_hz, false)
}
