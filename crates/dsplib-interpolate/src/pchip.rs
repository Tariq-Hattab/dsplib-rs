// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shape-preserving piecewise cubic interpolation.

use crate::DspError;
use crate::Result;
use dsplib_core::invalid;

/// Interpolates the samples `y` at the positions `x` with a piecewise cubic curve that keeps
/// their shape, and returns its value at each of `x_new`. Matches SciPy's `PchipInterpolator`.
///
/// # Method
///
/// Between two samples the curve is the cubic that has the values and slopes below at both ends
/// (piecewise cubic Hermite interpolating polynomial, PCHIP):
///
/// ```text
/// p(x) = y_i + d_i s + (3 m_i - 2 d_i - d_j) s^2 / h_i + (d_i + d_j - 2 m_i) s^3 / h_i^2
/// ```
///
/// where:
///
/// * `x` is a position from `x_i` to the next one `x_j`, with `j = i + 1`, in the unit of `x`.
/// * `y_i` is the sample at `x_i`, in the unit of `y`.
/// * `s = x - x_i` is the distance from the sample, in the unit of `x`.
/// * `h_i = x_j - x_i` is the length of the interval, in the unit of `x`.
/// * `m_i = (y_j - y_i) / h_i` is the slope of the line between the samples, in the unit of `y`
///   per unit of `x`.
/// * `d_i` is the slope of the curve at `x_i`, in the unit of `m_i`.
///
/// The slope at an inner sample is a weighted harmonic mean of the slopes on both sides, which
/// stays near the flatter one:
///
/// ```text
/// (w1 + w2) / d_i = w1 / m_g + w2 / m_i,   w1 = 2 h_i + h_g,   w2 = h_i + 2 h_g
/// ```
///
/// where:
///
/// * `g = i - 1` is the interval before the sample.
/// * `w1` and `w2` are the weights, in the unit of `x`.
///
/// So the curve rises only where the samples rise and has no extremum between samples. Its
/// second derivative can jump at a sample.
///
/// # Special cases
///
/// * `d_i` is zero where `m_g` and `m_i` differ in sign or one of them is zero.
/// * At the first sample, `d_0 = ((2 h_0 + h_1) m_0 - h_0 m_1) / (h_0 + h_1)`. It is set to zero
///   when its sign differs from `m_0`, and to `3 m_0` when `m_0` and `m_1` differ in sign and its
///   magnitude exceeds `3 |m_0|`. The last sample is its mirror image.
/// * Two samples give a straight line.
/// * A position outside the samples is an error. SciPy extends the end cubics there, which do
///   not keep the shape.
///
/// # Reference
///
/// Fritsch and Butland (1984), "A Method for Constructing Local Monotone Piecewise Cubic
/// Interpolants", SIAM Journal on Scientific and Statistical Computing 5(2), pp. 300-304. The
/// end slopes are those of Moler (2004), "Numerical Computing with MATLAB", chapter 3.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when there are fewer than two samples, when `x` and `y` differ
/// in length, when `x` does not strictly rise, or when a position of `x_new` lies outside `x`.
/// Returns [`DspError::NonFinite`] when a value of `x` or `y` is not finite.
///
/// # Examples
///
/// ```
/// use dsplib_interpolate::pchip;
///
/// let values = pchip(&[0.0, 1.0, 3.0], &[0.0, 2.0, 2.0], &[0.5, 2.0])?;
/// // The curve stays flat where the samples are flat.
/// assert_eq!(values[1], 2.0);
/// assert!(values[0] > 0.0 && values[0] < 2.0);
/// # Ok::<(), dsplib_interpolate::DspError>(())
/// ```
pub fn pchip(x: &[f64], y: &[f64], x_new: &[f64]) -> Result<Vec<f64>> {
    let n = x.len();
    if n < 2 || y.len() != n {
        return Err(invalid(
            "PCHIP interpolation needs two samples or more and one position each",
        ));
    }
    if x.iter().chain(y).any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("PCHIP interpolation input"));
    }
    if x.windows(2).any(|pair| pair[1] <= pair[0]) {
        return Err(invalid("the positions of the samples must strictly rise"));
    }
    if x_new.iter().any(|at| !(*at >= x[0] && *at <= x[n - 1])) {
        return Err(invalid("an interpolation point lies outside the samples"));
    }
    let h: Vec<f64> = x.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let m: Vec<f64> = y
        .windows(2)
        .zip(&h)
        .map(|(pair, h)| (pair[1] - pair[0]) / h)
        .collect();
    let d = slopes(&h, &m);
    Ok(x_new
        .iter()
        .map(|&at| {
            // The last sample belongs to the interval before it.
            let i = (x.partition_point(|value| *value <= at) - 1).min(n - 2);
            let s = at - x[i];
            let cubic = (d[i] + d[i + 1] - 2.0 * m[i]) / h[i];
            let square = (m[i] - d[i]) / h[i] - cubic;
            y[i] + s * (d[i] + s * (square + s * (cubic / h[i])))
        })
        .collect())
}

/// The slope of the curve at each sample, from the interval lengths `h` and slopes `m`.
fn slopes(h: &[f64], m: &[f64]) -> Vec<f64> {
    let last = h.len() - 1;
    if last == 0 {
        return vec![m[0]; 2];
    }
    let mut d = vec![end_slope(h[0], h[1], m[0], m[1])];
    d.extend(h.windows(2).zip(m.windows(2)).map(|(h, m)| {
        if m[0] == 0.0 || m[1] == 0.0 || (m[0] > 0.0) != (m[1] > 0.0) {
            return 0.0;
        }
        let (w1, w2) = (2.0 * h[1] + h[0], h[1] + 2.0 * h[0]);
        1.0 / ((w1 / m[0] + w2 / m[1]) / (w1 + w2))
    }));
    d.push(end_slope(h[last], h[last - 1], m[last], m[last - 1]));
    d
}

/// The slope at an end sample. `h0` and `m0` belong to the end interval, and `h1` and `m1` to
/// the one next to it.
fn end_slope(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    let d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if m0 == 0.0 || (d > 0.0) != (m0 > 0.0) {
        0.0
    } else if (m0 > 0.0) != (m1 > 0.0) && d.abs() > 3.0 * m0.abs() {
        3.0 * m0
    } else {
        d
    }
}
