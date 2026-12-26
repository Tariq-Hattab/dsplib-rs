// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The rectangular, triangular, Bartlett, Bartlett-Hann, Parzen, Bohman, cosine, Tukey and
//! Lanczos tapers.

use std::f64::consts::PI;

/// The values of `f` at 0 to `m - 1`.
pub(crate) fn each(m: usize, f: &dyn Fn(f64) -> f64) -> Vec<f64> {
    (0..m).map(|k| f(k as f64)).collect()
}

/// Triangular, reaching zero at both ends: the value at `position` of `span`.
pub(crate) fn bartlett(position: f64, span: f64) -> f64 {
    1.0 - (2.0 * position / span - 1.0).abs()
}

/// A rectangle with cosine-tapered ends covering `alpha` of `span`: the value at `position`.
pub(crate) fn tukey(alpha: f64, position: f64, span: f64) -> f64 {
    if alpha <= 0.0 {
        return 1.0;
    }
    let taper = alpha * span / 2.0;
    if position < taper {
        0.5 * (1.0 + (PI * (position / taper - 1.0)).cos())
    } else if position > span - taper {
        0.5 * (1.0 + (PI * ((span - position) / taper - 1.0)).cos())
    } else {
        1.0
    }
}

/// Triangular without zero end points.
pub(crate) fn triangular(m: usize) -> Vec<f64> {
    let size = m as f64;
    let half = m.div_ceil(2);
    let rising: Vec<f64> = (1..=half)
        .map(|n| {
            let n = n as f64;
            if m.is_multiple_of(2) {
                (2.0 * n - 1.0) / size
            } else {
                2.0 * n / (size + 1.0)
            }
        })
        .collect();
    let falling = rising.iter().rev().skip(m % 2);
    rising.iter().chain(falling).copied().collect()
}

/// Parzen's piecewise cubic.
pub(crate) fn parzen(m: usize) -> Vec<f64> {
    let size = m as f64;
    let middle = (size - 1.0) / 2.0;
    each(m, &|k| {
        let n = (-middle + k).abs();
        let ratio = n / (size / 2.0);
        if n <= middle / 2.0 {
            1.0 - 6.0 * ratio.powi(2) + 6.0 * ratio.powi(3)
        } else {
            2.0 * (1.0 - ratio).powi(3)
        }
    })
}

/// Bohman's window: a triangle convolved with a half-cycle cosine.
pub(crate) fn bohman(m: usize) -> Vec<f64> {
    let size = m as f64;
    let step = 2.0 / (size - 1.0);
    let mut values = each(m, &|k| {
        let fac = (k * step - 1.0).abs();
        (1.0 - fac) * (PI * fac).cos() + 1.0 / PI * (PI * fac).sin()
    });
    values[0] = 0.0;
    values[m - 1] = 0.0;
    values
}

/// The modified Bartlett-Hann window.
pub(crate) fn bartlett_hann(m: usize) -> Vec<f64> {
    let size = m as f64;
    each(m, &|k| {
        let fac = (k / (size - 1.0) - 0.5).abs();
        0.62 - 0.48 * fac + 0.38 * (2.0 * PI * fac).cos()
    })
}

/// A half cycle of sine.
pub(crate) fn cosine(m: usize) -> Vec<f64> {
    let size = m as f64;
    each(m, &|k| (PI / size * (k + 0.5)).sin())
}

/// The central lobe of a sinc.
pub(crate) fn lanczos(m: usize) -> Vec<f64> {
    let size = m as f64;
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            (PI * x).sin() / (PI * x)
        }
    };
    let right: Vec<f64> = (m.div_ceil(2)..m)
        .map(|n| sinc(2.0 * n as f64 / (size - 1.0) - 1.0))
        .collect();
    let center = (m % 2 == 1).then_some(1.0);
    right
        .iter()
        .rev()
        .copied()
        .chain(center)
        .chain(right.iter().copied())
        .collect()
}
