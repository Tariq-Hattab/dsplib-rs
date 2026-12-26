// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Fits splines of orders 0 to 3 through evenly spaced samples.

use dsplib_core::DspError;

use crate::Result;

/// Evaluates the spline of order `k` through `y` at each point in `x_new`.
pub(crate) fn spline(y: &[f64], x_new: &[f64], k: usize) -> Result<Vec<f64>> {
    let n = y.len();
    let (t, c) = interp_spline(y, k)?;
    let mut h = vec![0.0; k + 1];
    Ok(x_new
        .iter()
        .map(|&x| {
            let span = find_span(&t, k, n, x);
            basis_functions(&t, k, span, x, &mut h);
            h.iter()
                .enumerate()
                .map(|(offset, weight)| c[span - k + offset] * weight)
                .sum()
        })
        .collect())
}

/// Returns the knots and coefficients of the spline of order `k` through every sample.
fn interp_spline(y: &[f64], k: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = y.len();
    let last = (n - 1) as f64;
    if k == 0 {
        let mut t: Vec<f64> = (0..n).map(|i| i as f64).collect();
        t.push(last);
        return Ok((t, y.to_vec()));
    }
    if k == 1 {
        let mut t = vec![0.0];
        t.extend((0..n).map(|i| i as f64));
        t.push(last);
        return Ok((t, y.to_vec()));
    }
    // The inner knots are samples for an odd order and midpoints for an even one.
    let half = k.div_ceil(2);
    let inner: Vec<f64> = if k % 2 == 1 {
        (0..n).map(|i| i as f64).collect()
    } else {
        (0..n - 1).map(|i| i as f64 + 0.5).collect()
    };
    let mut t = vec![0.0; k + 1];
    t.extend_from_slice(&inner[half..inner.len() - half]);
    t.extend(std::iter::repeat_n(last, k + 1));
    // Each sample depends on at most `k + 1` coefficients. Store only the band within
    // `k` columns of the diagonal. The collocation matrix is totally positive,
    // so elimination needs no row swaps.
    let width = 2 * k + 1;
    let mut band = vec![0.0; n * width];
    let mut basis = vec![0.0; k + 1];
    for row in 0..n {
        let span = find_span(&t, k, n, row as f64);
        basis_functions(&t, k, span, row as f64, &mut basis);
        for (offset, value) in basis.iter().enumerate() {
            let col = span - k + offset;
            if col + k >= row && col <= row + k {
                band[row * width + col + k - row] = *value;
            }
        }
    }
    let mut c = y.to_vec();
    for step in 0..n {
        let pivot = band[step * width + k];
        if pivot == 0.0 {
            return Err(DspError::Kernel(
                "the interpolating spline system is singular".into(),
            ));
        }
        for row in step + 1..(step + k + 1).min(n) {
            let factor = band[row * width + step + k - row] / pivot;
            if factor == 0.0 {
                continue;
            }
            for col in step..(step + k + 1).min(n) {
                band[row * width + col + k - row] -= factor * band[step * width + col + k - step];
            }
            c[row] -= factor * c[step];
        }
    }
    for step in (0..n).rev() {
        let mut sum = c[step];
        for col in step + 1..(step + k + 1).min(n) {
            sum -= band[step * width + col + k - step] * c[col];
        }
        c[step] = sum / band[step * width + k];
    }
    Ok((t, c))
}

/// Returns the index `span` in `k..n` with `t[span] <= x < t[span + 1]`.
/// The last interval also includes its right endpoint.
fn find_span(t: &[f64], k: usize, n: usize, x: f64) -> usize {
    k + t[k + 1..n].partition_point(|knot| *knot <= x)
}

/// Evaluates the `k + 1` B-splines that can contribute on this interval.
/// De Boor's recursion builds them from splines of lower order.
fn basis_functions(t: &[f64], k: usize, span: usize, x: f64, h: &mut [f64]) {
    let mut previous = vec![0.0; k + 1];
    h[0] = 1.0;
    for j in 1..=k {
        previous[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for index in 1..=j {
            let (xb, xa) = (t[span + index], t[span + index - j]);
            if xb == xa {
                h[index] = 0.0;
                continue;
            }
            let w = previous[index - 1] / (xb - xa);
            h[index - 1] += w * (xb - x);
            h[index] = w * (x - xa);
        }
    }
}
