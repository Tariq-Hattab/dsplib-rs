// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Derivatives of a Gaussian, among them the Mexican hat of order 2. The frequency responses
//! follow Torrence and Compo (1998). The values in time follow PyWavelets.

use std::f64::consts::PI;

use num_complex::Complex;

use super::morse::morse_shape;

type C = Complex<f64>;

/// The response at `ratio` times the peak frequency.
pub(crate) fn response(ratio: f64, order: f64) -> f64 {
    morse_shape(ratio, order, 2.0)
}

/// The phase of the response of the two-sided wavelet at `omega`.
pub(crate) fn phase(omega: f64, order: usize) -> C {
    -Complex::new(0.0, omega.signum()).powu((order % 4) as u32)
}

/// The Mexican hat at `x`.
pub(crate) fn mexican_hat(x: f64) -> f64 {
    (1.0 - x * x) * (-x * x / 2.0).exp() * 2.0 / (3.0_f64.sqrt() * PI.sqrt().sqrt())
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2006-2012 Filip Wasilewski
// SPDX-SnippetCopyrightText: 2012- The PyWavelets Developers
// SPDX-SnippetCopyrightText: 2016 Holger Nahrstaedt
// SPDX-License-Identifier: AGPL-3.0-or-later AND MIT
/// One Gaussian derivative, from PyWavelets' `gausN`: the leading factor, the polynomial as
/// `(coefficient, power)` in its order of summation, and the norm under the root.
type DerivativeRow = (f64, &'static [(f64, f64)], f64);
const GAUSSIAN_DERIVATIVE_ROWS: [DerivativeRow; 8] = [
    (-2.0, &[(1.0, 1.0)], 1.0),
    (-2.0, &[(2.0, 2.0), (-1.0, 0.0)], 3.0),
    (-4.0, &[(-2.0, 3.0), (3.0, 1.0)], 15.0),
    (4.0, &[(-12.0, 2.0), (4.0, 4.0), (3.0, 0.0)], 105.0),
    (8.0, &[(-4.0, 5.0), (20.0, 3.0), (-15.0, 1.0)], 945.0),
    (
        -8.0,
        &[(8.0, 6.0), (-60.0, 4.0), (90.0, 2.0), (-15.0, 0.0)],
        10_395.0,
    ),
    (
        -16.0,
        &[(-8.0, 7.0), (84.0, 5.0), (-210.0, 3.0), (105.0, 1.0)],
        135_135.0,
    ),
    (
        16.0,
        &[
            (16.0, 8.0),
            (-224.0, 6.0),
            (840.0, 4.0),
            (-840.0, 2.0),
            (105.0, 0.0),
        ],
        2_027_025.0,
    ),
];

/// The complex Gaussian derivatives, from PyWavelets' `cgauN`: the coefficients from the power
/// `N` down to 0, on the cosine and the sine in turn, and the norm under the root.
const COMPLEX_GAUSSIAN_DERIVATIVE_ROWS: [(&[f64], f64); 8] = [
    (&[-2.0, -1.0], 2.0),
    (&[4.0, 4.0, -3.0], 10.0),
    (&[-8.0, -12.0, 18.0, 7.0], 76.0),
    (&[16.0, 32.0, -72.0, -56.0, 25.0], 764.0),
    (&[-32.0, -80.0, 240.0, 280.0, -250.0, -81.0], 9496.0),
    (
        &[64.0, 192.0, -720.0, -1120.0, 1500.0, 972.0, -331.0],
        140_152.0,
    ),
    (
        &[
            -128.0, -448.0, 2016.0, 3920.0, -7000.0, -6804.0, 4634.0, 1303.0,
        ],
        2_390_480.0,
    ),
    (
        &[
            256.0, 1024.0, -5376.0, -12544.0, 28000.0, 36288.0, -37072.0, -20848.0, 5937.0,
        ],
        46_206_736.0,
    ),
];

/// Returns `coefficient * x^power`, written as in the C code of PyWavelets.
fn monomial(coefficient: f64, x: f64, power: f64) -> f64 {
    if power == 0.0 {
        coefficient
    } else if power == 1.0 {
        coefficient * x
    } else {
        coefficient * x.powf(power)
    }
}

/// The derivative of order `order` of a Gaussian at `x`.
pub(crate) fn gaussian_derivative(x: f64, order: u32) -> f64 {
    let (lead, terms, norm) = GAUSSIAN_DERIVATIVE_ROWS[order as usize - 1];
    let polynomial = terms
        .iter()
        .skip(1)
        .fold(monomial(terms[0].0, x, terms[0].1), |sum, (c, p)| {
            sum + monomial(*c, x, *p)
        });
    lead * polynomial * (-x.powf(2.0)).exp() / (norm * (PI / 2.0).sqrt()).sqrt()
}

/// The derivative of order `order` of a complex Gaussian at `x`.
pub(crate) fn complex_gaussian_derivative(x: f64, order: u32) -> C {
    let (coefficients, norm) = COMPLEX_GAUSSIAN_DERIVATIVE_ROWS[order as usize - 1];
    let (sin, cos) = x.sin_cos();
    let (mut re, mut im) = (0.0, 0.0);
    for (index, coefficient) in coefficients.iter().enumerate() {
        let power = f64::from(order) - index as f64;
        let (first, second) = if index.is_multiple_of(2) {
            // A cosine term of the real part is minus a sine term of the imaginary part.
            (
                monomial(*coefficient, x, power) * cos,
                monomial(-*coefficient, x, power) * sin,
            )
        } else {
            (
                monomial(*coefficient, x, power) * sin,
                monomial(*coefficient, x, power) * cos,
            )
        };
        if index == 0 {
            (re, im) = (first, second);
        } else {
            re += first;
            im += second;
        }
    }
    let envelope = (-x.powf(2.0)).exp();
    let root = (norm * (PI / 2.0).sqrt()).sqrt();
    Complex::new(re * envelope / root, im * envelope / root)
}
// SPDX-SnippetEnd
