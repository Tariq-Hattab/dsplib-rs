// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Numerical integration of sampled values.

use crate::sum::blocked_pairwise_sum;

/// Integrates `y`, sampled every `dx`, by Simpson's rule.
///
/// Matches SciPy 1.11+ `simpson`. One sample gives zero. Two use the trapezoid rule.
/// Larger even counts use Cartwright's correction on the last interval.
///
/// # Panics
///
/// Panics when `y` is empty.
#[must_use]
pub fn simpson(y: &[f64], dx: f64) -> f64 {
    let n = y.len();
    assert!(n > 0, "Simpson's rule needs at least one value");
    if n % 2 == 1 {
        return basic_simpson(y, dx);
    }
    if n == 2 {
        return 0.5 * dx * (y[1] + y[0]);
    }
    let result = basic_simpson(&y[..n - 1], dx);
    let (h0, h1) = (dx, dx);
    let alpha = (2.0 * h1 * h1 + 3.0 * h0 * h1) / (6.0 * (h1 + h0));
    let beta = (h1 * h1 + 3.0 * h0 * h1) / (6.0 * h0);
    let eta = (h1 * h1 * h1) / (6.0 * h0 * (h0 + h1));
    result + (alpha * y[n - 1] + beta * y[n - 2] - eta * y[n - 3])
}

/// Applies Simpson's rule over every pair of intervals in `y`, whose length is odd.
fn basic_simpson(y: &[f64], dx: f64) -> f64 {
    let terms: Vec<f64> = y
        .windows(3)
        .step_by(2)
        .map(|w| w[0] + 4.0 * w[1] + w[2])
        .collect();
    blocked_pairwise_sum(&terms) * (dx / 3.0)
}

#[cfg(test)]
mod tests {
    use super::simpson;

    #[test]
    fn simpson_matches_reference() {
        // SciPy 1.17.1 `simpson(y, dx=0.25)`.
        let cases: [(&[f64], f64); 5] = [
            (&[3.0], 0.0),
            (&[1.0, 2.0], 0.375),
            (&[1.0, 4.0, 2.0], 1.583_333_333_333_333_3),
            (&[1.0, 4.0, 2.0, 7.5], 2.614_583_333_333_333),
            (&[0.5, 1.25, 3.0, 2.0, 0.75, 4.0], 2.1875),
        ];
        for (y, expected) in cases {
            assert_eq!(simpson(y, 0.25).to_bits(), expected.to_bits(), "{y:?}");
        }
    }
}
