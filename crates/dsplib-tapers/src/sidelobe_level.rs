// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The windows designed for a sidelobe level: Dolph-Chebyshev and Taylor.

use crate::Result;
use dsplib_core::invalid;

/// The Dolph-Chebyshev window of length `m`: a Chebyshev polynomial sampled on
/// the unit circle, transformed and scaled to a peak of one.
pub(super) fn chebyshev(m: usize, attenuation_db: f64) -> Result<Vec<f64>> {
    use std::f64::consts::PI;

    use rustfft::num_complex::Complex;
    let size = m as f64;
    let order = size - 1.0;
    let beta = (10f64.powf(attenuation_db / 20.0).acosh() / order).cosh();
    let odd = m % 2 == 1;
    let mut spectrum: Vec<Complex<f64>> = (0..m)
        .map(|k| {
            let x = beta * (PI * k as f64 / size).cos();
            let p = if x > 1.0 {
                (order * x.acosh()).cosh()
            } else if x < -1.0 {
                let sign = if odd { 1.0 } else { -1.0 };
                sign * (order * (-x).acosh()).cosh()
            } else {
                (order * x.acos()).cos()
            };
            if odd {
                Complex::new(p, 0.0)
            } else {
                Complex::new(p, 0.0) * Complex::from_polar(1.0, PI / size * k as f64)
            }
        })
        .collect();
    rustfft::FftPlanner::new()
        .plan_fft_forward(m)
        .process(&mut spectrum);
    let real: Vec<f64> = spectrum.iter().map(|value| value.re).collect();
    let values: Vec<f64> = if odd {
        let half = m.div_ceil(2);
        real[1..half]
            .iter()
            .rev()
            .chain(&real[..half])
            .copied()
            .collect()
    } else {
        let half = m / 2 + 1;
        real[1..half]
            .iter()
            .rev()
            .chain(&real[1..half])
            .copied()
            .collect()
    };
    let peak = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !(peak.is_finite() && peak > 0.0) {
        return Err(invalid("the Chebyshev window has no positive peak"));
    }
    Ok(values.iter().map(|value| value / peak).collect())
}

/// The Taylor window of length `m`.
pub(super) fn taylor(m: usize, sidelobes: usize, sidelobe_db: f64, normalize: bool) -> Vec<f64> {
    use std::f64::consts::PI;
    let size = m as f64;
    let a = 10f64.powf(sidelobe_db / 20.0).acosh() / PI;
    let a2 = a * a;
    let nbar = sidelobes as f64;
    let s2 = nbar * nbar / (a2 + (nbar - 0.5).powi(2));
    let orders: Vec<f64> = (1..sidelobes).map(|order| order as f64).collect();
    let squares: Vec<f64> = orders.iter().map(|order| order * order).collect();
    let coefficients: Vec<f64> = (0..orders.len())
        .map(|index| {
            let square = squares[index];
            let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
            let numerator = sign
                * orders
                    .iter()
                    .map(|order| 1.0 - square / s2 / (a2 + (order - 0.5).powi(2)))
                    .product::<f64>();
            let below: f64 = squares[..index].iter().map(|s| 1.0 - square / s).product();
            let above: f64 = squares[index + 1..]
                .iter()
                .map(|s| 1.0 - square / s)
                .product();
            numerator / (2.0 * below * above)
        })
        .collect();
    let at = |n: f64| {
        1.0 + 2.0
            * coefficients
                .iter()
                .zip(&orders)
                .map(|(c, order)| c * (2.0 * PI * order * (n - size / 2.0 + 0.5) / size).cos())
                .sum::<f64>()
    };
    let values = (0..m).map(|k| at(k as f64));
    if normalize {
        let scale = 1.0 / at((size - 1.0) / 2.0);
        values.map(|value| value * scale).collect()
    } else {
        values.collect()
    }
}
