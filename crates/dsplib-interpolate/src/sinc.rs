// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Band-limited interpolation of evenly spaced samples.

use std::f64::consts::PI;

use crate::DspError;
use crate::Result;
use dsplib_core::invalid;

/// Interpolates `y`, sampled at 0, 1, 2 and so on, at the points `x_new` with the
/// Whittaker-Shannon formula.
///
/// # Method
///
/// The result is the only signal of finite energy that has no content above the Nyquist
/// frequency, passes through every sample and is zero at every whole position outside them.
/// Each sample contributes one sinc function:
///
/// ```text
/// f(x) = sum_n y_n sinc(x - n),   sinc(u) = sin(pi u) / (pi u)
/// ```
///
/// where:
///
/// * `x` is a position, in samples from the first one.
/// * `n` is the index of a sample, from 0 to `N - 1` for `N` samples.
/// * `y_n` is sample `n`, in the unit of `y`.
/// * `f(x)` is the interpolated value, in the unit of `y`.
///
/// # Special cases
///
/// * `sinc(0) = 1`, so a point on a sample gives that sample exactly.
/// * The samples before the first and after the last count as zero. A signal that does not fade
///   to zero at its ends therefore jumps there, and the result oscillates around it. The error
///   falls slowly with the distance from the ends. A constant signal shows it too.
/// * Content above the Nyquist frequency before sampling stays aliased.
///
/// # Reference
///
/// Shannon (1949), "Communication in the Presence of Noise", Proceedings of the IRE 37(1),
/// pp. 10-21, Theorem 1.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `y` is empty or when a point lies outside
/// `0..=y.len() - 1`. Returns [`DspError::NonFinite`] when a sample is not finite.
///
/// # Examples
///
/// ```
/// use dsplib_interpolate::sinc;
///
/// let values = sinc(&[0.0, 1.0, 0.0], &[1.0, 1.5])?;
/// assert_eq!(values[0], 1.0);
/// assert!((values[1] - 2.0 / std::f64::consts::PI).abs() < 1e-15);
/// # Ok::<(), dsplib_interpolate::DspError>(())
/// ```
pub fn sinc(y: &[f64], x_new: &[f64]) -> Result<Vec<f64>> {
    if y.is_empty() {
        return Err(invalid("sinc interpolation needs at least one sample"));
    }
    if y.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("sinc interpolation input"));
    }
    let last = (y.len() - 1) as f64;
    if x_new.iter().any(|x| !(*x >= 0.0 && *x <= last)) {
        return Err(invalid("an interpolation point lies outside the samples"));
    }
    Ok(x_new
        .iter()
        .map(|&x| {
            let nearest = x.round();
            let offset = x - nearest;
            if offset == 0.0 {
                return y[nearest as usize];
            }
            // sin(pi (x - n)) is sin(pi offset) with a sign that alternates with n.
            let sum: f64 = y
                .iter()
                .enumerate()
                .map(|(n, value)| {
                    let term = value / (nearest - n as f64 + offset);
                    if (n + nearest as usize).is_multiple_of(2) {
                        term
                    } else {
                        -term
                    }
                })
                .sum();
            sum * (PI * offset).sin() / PI
        })
        .collect())
}
