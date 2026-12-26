// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Complex and polynomial arithmetic with the rounding of NumPy 1.26.4 on Windows.
//!
//! Elementwise array products use fused multiply-adds. Scalar products and
//! one-dimensional product reductions use separate operations.

use num_complex::Complex64;

/// Divides two complex numbers by Smith's method, scaled by a reciprocal.
pub(crate) fn div(a: Complex64, b: Complex64) -> Complex64 {
    let (re_abs, im_abs) = (b.re.abs(), b.im.abs());
    if re_abs >= im_abs {
        if re_abs == 0.0 && im_abs == 0.0 {
            return Complex64::new(a.re / re_abs, a.im / re_abs);
        }
        let ratio = b.im / b.re;
        let scale = 1.0 / (b.re + b.im * ratio);
        Complex64::new((a.re + a.im * ratio) * scale, (a.im - a.re * ratio) * scale)
    } else {
        let ratio = b.re / b.im;
        let scale = 1.0 / (b.im + b.re * ratio);
        Complex64::new((a.re * ratio + a.im) * scale, (a.im * ratio - a.re) * scale)
    }
}

/// Multiplies two complex numbers with fused multiply-adds, the product of
/// array elements.
pub(crate) fn mul(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(
        a.re.mul_add(b.re, -(a.im * b.im)),
        a.re.mul_add(b.im, a.im * b.re),
    )
}

/// Multiplies all values from the first on, with separate multiplies and adds.
/// An empty input gives one.
pub(crate) fn prod(values: impl IntoIterator<Item = Complex64>) -> Complex64 {
    let mut values = values.into_iter();
    let first = values.next().unwrap_or(Complex64::new(1.0, 0.0));
    values.fold(first, |product, value| product * value)
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2007, 2011 David Schultz <das@FreeBSD.ORG>
// SPDX-SnippetCopyrightText: 2012 Stephen Montgomery-Smith <stephen@FreeBSD.ORG>
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-2-Clause
/// Computes the complex square root by algorithm 312 of the Communications of
/// the ACM, with scaling near overflow.
pub(crate) fn sqrt(z: Complex64) -> Complex64 {
    // Below `f64::MAX / (1 + sqrt(2))`, adding `hypot(a, b)` to `a` cannot overflow.
    const THRESHOLD: f64 = 7.446288774449766e307;
    let (mut a, mut b) = (z.re, z.im);
    if a == 0.0 && b == 0.0 {
        return Complex64::new(0.0, b);
    }
    if b.is_infinite() {
        return Complex64::new(f64::INFINITY, b);
    }
    if a.is_nan() {
        return Complex64::new(a, f64::NAN);
    }
    if a.is_infinite() {
        // An infinite real part leaves zero, or NaN when `b` is NaN.
        let rest = if b.is_nan() { f64::NAN } else { 0.0 };
        return if a.is_sign_negative() {
            Complex64::new(rest, f64::INFINITY.copysign(b))
        } else {
            Complex64::new(a, rest.copysign(b))
        };
    }
    let scaled = a.abs() >= THRESHOLD || b.abs() >= THRESHOLD;
    if scaled {
        a *= 0.25;
        b *= 0.25;
    }
    let root = if a >= 0.0 {
        let t = ((a + a.hypot(b)) * 0.5).sqrt();
        Complex64::new(t, b / (2.0 * t))
    } else {
        let t = ((-a + a.hypot(b)) * 0.5).sqrt();
        Complex64::new(b.abs() / (2.0 * t), t.copysign(b))
    };
    if scaled { root * 2.0 } else { root }
}
// SPDX-SnippetEnd

/// Computes the magnitude: the larger part times `sqrt(1 + r^2)`, where `r` is
/// the smaller part over the larger.
pub(crate) fn abs(z: Complex64) -> f64 {
    let (x, y) = (z.re.abs(), z.im.abs());
    if x.is_infinite() || y.is_infinite() {
        return f64::INFINITY;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let (larger, smaller) = if x >= y { (x, y) } else { (y, x) };
    if larger == 0.0 {
        return 0.0;
    }
    let ratio = smaller / larger;
    larger * ratio.mul_add(ratio, 1.0).sqrt()
}

/// Computes the full linear convolution of two arrays. Each output sums from
/// the lowest index of the longer array up.
pub(crate) fn convolve(a: &[f64], v: &[f64]) -> Vec<f64> {
    if a.is_empty() || v.is_empty() {
        return Vec::new();
    }
    let (long, short) = if v.len() > a.len() { (v, a) } else { (a, v) };
    (0..long.len() + short.len() - 1)
        .map(|output| {
            let first = output.saturating_sub(short.len() - 1);
            let last = output.min(long.len() - 1);
            (first..=last).fold(0.0, |sum, index| sum + long[index] * short[output - index])
        })
        .collect()
}

/// Returns `count` evenly spaced values from `start` to `stop`. The last value
/// is `stop` only when `endpoint` is set.
pub(crate) fn linspace(start: f64, stop: f64, count: usize, endpoint: bool) -> Vec<f64> {
    let divisions = if endpoint {
        count.saturating_sub(1)
    } else {
        count
    };
    let delta = stop - start;
    let mut values: Vec<f64> = if divisions > 0 {
        let step = delta / divisions as f64;
        (0..count)
            .map(|index| {
                if step == 0.0 {
                    index as f64 / divisions as f64 * delta + start
                } else {
                    index as f64 * step + start
                }
            })
            .collect()
    } else {
        (0..count)
            .map(|index| index as f64 * delta + start)
            .collect()
    };
    if endpoint && count > 1 {
        values[count - 1] = stop;
    }
    values
}

/// Sums eight values pairwise.
pub(crate) fn sum8(values: [f64; 8]) -> f64 {
    ((values[0] + values[1]) + (values[2] + values[3]))
        + ((values[4] + values[5]) + (values[6] + values[7]))
}

/// Evaluates a polynomial with coefficients in ascending powers by Horner's
/// rule, with the products of [`mul`].
pub(crate) fn polyval_ascending(coefficients: &[f64], x: Complex64) -> Complex64 {
    let Some((&last, rest)) = coefficients.split_last() else {
        return Complex64::new(0.0, 0.0);
    };
    rest.iter()
        .rev()
        .fold(Complex64::new(last, 0.0), |acc, coefficient| {
            let product = mul(acc, x);
            Complex64::new(coefficient + product.re, product.im)
        })
}

/// Evaluates a polynomial with coefficients in descending powers by Horner's
/// rule from zero, with the products of [`mul`].
pub(crate) fn polyval_descending(coefficients: &[f64], x: Complex64) -> Complex64 {
    coefficients
        .iter()
        .fold(Complex64::new(0.0, 0.0), |acc, coefficient| {
            let product = mul(acc, x);
            Complex64::new(product.re + coefficient, product.im)
        })
}

/// Evaluates a monic polynomial from its roots: the product of `x - root`, with
/// the products of [`mul`].
pub(crate) fn polyval_from_roots(roots: &[Complex64], x: Complex64) -> Complex64 {
    let mut factors = roots.iter().map(|root| x - root);
    let first = factors.next().unwrap_or(Complex64::new(1.0, 0.0));
    factors.fold(first, mul)
}
