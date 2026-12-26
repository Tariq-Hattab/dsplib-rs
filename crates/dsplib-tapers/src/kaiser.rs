// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The Kaiser window and the Kaiser-Bessel derived window.

use crate::{Result, Sampling, Window};
use dsplib_core::invalid;

/// Modified Bessel function of the first kind, order zero. It defines the
/// Kaiser window.
fn bessel_i0(x: f64) -> f64 {
    puruspe::In(0, x)
}

/// Returns the Kaiser weight at `position`, measured in samples from 0 to `span`.
pub(crate) fn kaiser(beta: f64, position: f64, span: f64) -> f64 {
    let ratio = 2.0 * position / span - 1.0;
    let inner = 1.0 - ratio * ratio;
    bessel_i0(beta * inner.max(0.0).sqrt()) / bessel_i0(beta)
}

/// Builds a Kaiser-Bessel derived window of even length `m`.
/// Its first half is the square root of the normalized cumulative Kaiser weights.
/// The second half mirrors the first.
pub(crate) fn kaiser_bessel_derived(m: usize, beta: f64) -> Result<Vec<f64>> {
    let kaiser = Window::Kaiser { beta }.values(m / 2 + 1, Sampling::Symmetric)?;
    let sums: Vec<f64> = kaiser
        .iter()
        .scan(0.0, |total, value| {
            *total += value;
            Some(*total)
        })
        .collect();
    let total = sums[sums.len() - 1];
    let rising: Vec<f64> = sums[..sums.len() - 1]
        .iter()
        .map(|sum| (sum / total).sqrt())
        .collect();
    Ok(rising.iter().chain(rising.iter().rev()).copied().collect())
}

/// Estimates the Kaiser shape parameter for a target attenuation in decibels.
/// Kaiser's empirical rule gives zero for targets up to 21 dB.
pub(crate) fn kaiser_beta(attenuation_db: f64) -> Result<f64> {
    if !attenuation_db.is_finite() || attenuation_db <= 0.0 {
        return Err(invalid("the attenuation must be positive decibels"));
    }
    let beta = if attenuation_db > 50.0 {
        0.1102 * (attenuation_db - 8.7)
    } else if attenuation_db > 21.0 {
        0.5842 * (attenuation_db - 21.0).powf(0.4) + 0.07886 * (attenuation_db - 21.0)
    } else {
        0.0
    };
    Ok(beta)
}
