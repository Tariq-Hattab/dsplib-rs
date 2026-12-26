// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Straight lines between samples.

/// The value at `x` on the line between the two samples around it.
pub(crate) fn linear(y: &[f64], x: f64) -> f64 {
    let low = x.floor() as usize;
    let fraction = x - low as f64;
    if fraction == 0.0 {
        return y[low];
    }
    let slope = y[low + 1] - y[low];
    if slope.is_finite() {
        y[low] + fraction * slope
    } else {
        // Opposite signs can make the difference overflow even at a finite midpoint.
        (1.0 - fraction) * y[low] + fraction * y[low + 1]
    }
}
