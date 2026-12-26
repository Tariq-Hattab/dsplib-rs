// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Frequency B-spline wavelets. They follow PyWavelets.

use std::f64::consts::PI;

use num_complex::Complex;

use super::shannon::{box_response, sinc};

/// Evaluates a cardinal B-spline of `order` at `x`. The Cox-de Boor recurrence avoids the
/// cancellation of a sum of alternating powers.
pub(crate) fn cardinal_spline(order: usize, x: f64, work: &mut [f64]) -> f64 {
    if x <= 0.0 || x >= order as f64 {
        return 0.0;
    }
    for (k, slot) in work[..order].iter_mut().enumerate() {
        *slot = if (0.0..1.0).contains(&(x - k as f64)) {
            1.0
        } else {
            0.0
        };
    }
    for degree in 2..=order {
        for k in 0..=order - degree {
            let local = x - k as f64;
            work[k] =
                (local * work[k] + (degree as f64 - local) * work[k + 1]) / (degree - 1) as f64;
        }
    }
    work[0]
}

/// The response at `omega`, divided by the spline's `peak`.
pub(crate) fn response(
    omega: f64,
    (order, omega0, bandwidth): (usize, f64, f64),
    peak: f64,
    work: &mut [f64],
) -> f64 {
    let x = order as f64 * ((omega - omega0) / bandwidth + 0.5);
    if order == 1 {
        box_response(omega, omega0, bandwidth)
    } else {
        cardinal_spline(order, x, work) / peak
    }
}

/// The frequency B-spline wavelet at `x`.
pub(crate) fn value(x: f64, order: u32, bandwidth: f64, center: f64) -> Complex<f64> {
    let m = f64::from(order);
    Complex::from_polar(1.0, 2.0 * PI * center * x)
        * (bandwidth.sqrt() * sinc(bandwidth * x / m).powf(m))
}
