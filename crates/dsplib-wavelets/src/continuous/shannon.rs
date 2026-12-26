// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shannon wavelets with a rectangular response. They follow PyWavelets.

use std::f64::consts::PI;

use num_complex::Complex;

/// Returns the rectangular response at `omega`: 1 inside, 0 outside and one half at a cutoff.
/// A frequency within eight rounding errors of a cutoff counts as on it: six from the dilation
/// and two from the subtraction and comparison. Without this, rounding would pick the side.
pub(crate) fn box_response(omega: f64, center: f64, width: f64) -> f64 {
    let distance = (omega - center).abs();
    if distance == 0.0 {
        return 1.0;
    }
    let half_width = width / 2.0;
    let roundoff = 8.0
        * (omega.abs() * f64::EPSILON + center.abs() * f64::EPSILON + half_width * f64::EPSILON);
    if (distance - half_width).abs() <= roundoff {
        0.5
    } else if distance < half_width {
        1.0
    } else {
        0.0
    }
}

/// `sin(pi v) / (pi v)`.
pub(crate) fn sinc(v: f64) -> f64 {
    if v == 0.0 {
        1.0
    } else {
        (PI * v).sin() / (PI * v)
    }
}

/// The Shannon wavelet at `x`.
pub(crate) fn value(x: f64, bandwidth: f64, center: f64) -> Complex<f64> {
    Complex::from_polar(1.0, 2.0 * PI * center * x) * (bandwidth.sqrt() * sinc(bandwidth * x))
}
