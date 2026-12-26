// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Partial correlations, from the precision matrix.

use crate::Result;
use crate::covariance::{from_rows, to_rows};
use dsplib_core::invalid;
use faer::{Mat, Side};

/// Returns the partial correlation of every two channels, from their precision matrix.
///
/// # Method
///
/// The partial correlation is the correlation of two channels after the linear effect of all other
/// channels is removed from both:
///
/// ```text
/// r(i, j) = -P(i, j) / sqrt(P(i, i) P(j, j)),   i != j
/// ```
///
/// where:
///
/// * `P` is the precision matrix, the inverse of the covariance matrix, in one over the unit of the
///   data squared.
/// * `r(i, j)` is the partial correlation of the channels `i` and `j`, from -1 to 1 and without a
///   unit.
///
/// # Special cases
///
/// * The diagonal is 1.
/// * With two channels there is nothing to remove, and the result is their correlation.
/// * The scale of the channels has no effect. The precision of a correlation matrix gives the same
///   result as that of the covariance matrix.
///
/// # Reference
///
/// Whittaker (1990), "Graphical Models in Applied Multivariate Statistics", Wiley.
///
/// # Arguments
///
/// * `precision`: `size` by `size` and row-major, such as from
///   [`precision_matrix`](crate::precision_matrix) or
///   [`graphical_lasso`](crate::graphical_lasso).
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the matrix is not `size` by `size`,
/// finite, symmetric and positive definite.
///
/// # Examples
///
/// ```
/// use dsplib_stats::{partial_correlation, precision_matrix};
///
/// // Channels 0 and 2 correlate only through channel 1.
/// let correlation = [1.0, 0.5, 0.25, 0.5, 1.0, 0.5, 0.25, 0.5, 1.0];
/// let partial = partial_correlation(&precision_matrix(&correlation, 3)?, 3)?;
/// assert!(partial[2].abs() < 1e-15);
/// assert!(partial[1] > 0.4);
/// # Ok::<(), dsplib_stats::DspError>(())
/// ```
pub fn partial_correlation(precision: &[f64], size: usize) -> Result<Vec<f64>> {
    let precision = from_rows(precision, size)?;
    if precision.llt(Side::Lower).is_err() {
        return Err(invalid("the precision matrix must be positive definite"));
    }
    let scales: Vec<f64> = (0..size).map(|k| precision[(k, k)].sqrt()).collect();
    Ok(to_rows(&Mat::from_fn(size, size, |r, c| {
        if r == c {
            1.0
        } else {
            -precision[(r, c)] / (scales[r] * scales[c])
        }
    })))
}
