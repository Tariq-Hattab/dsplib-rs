// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The Gaussian, general Gaussian and exponential tapers.

use crate::shapes::each;

/// Returns a window that falls exponentially on both sides of `center`.
/// The distance `tau` is in samples. With `None`, the peak lies at the midpoint.
pub(crate) fn exponential(m: usize, tau: f64, center: Option<f64>) -> Vec<f64> {
    let size = m as f64;
    let middle = (size - 1.0) / 2.0;
    let center = center.unwrap_or(middle);
    each(m, &|k| (-(k - center).abs() / tau).exp())
}

/// Returns a Gaussian window with `standard_deviation` in samples.
pub(crate) fn gaussian(m: usize, standard_deviation: f64) -> Vec<f64> {
    let size = m as f64;
    let middle = (size - 1.0) / 2.0;
    let twice_variance = 2.0 * standard_deviation * standard_deviation;
    each(m, &|k| (-(k - middle).powi(2) / twice_variance).exp())
}

/// Returns a generalized Gaussian window with width `sigma` in samples.
/// A `power` of 1 gives the ordinary Gaussian.
pub(crate) fn general_gaussian(m: usize, power: f64, sigma: f64) -> Vec<f64> {
    let size = m as f64;
    let middle = (size - 1.0) / 2.0;
    each(m, &|k| {
        (-0.5 * ((k - middle) / sigma).abs().powf(2.0 * power)).exp()
    })
}
