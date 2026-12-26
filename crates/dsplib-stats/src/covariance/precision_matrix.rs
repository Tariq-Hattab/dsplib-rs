// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The precision matrix, the inverse of a covariance matrix.

use faer::linalg::solvers::DenseSolveCore;
use faer::{Mat, Side};

use super::{from_rows, to_rows};
use crate::Result;
use dsplib_core::invalid;

/// The share of the variance of a channel that the channels before it leave unexplained. At this
/// share or below, the matrix counts as singular.
const UNEXPLAINED: f64 = 1e-12;

/// Returns the precision matrix, the inverse of a covariance matrix, by the Cholesky
/// factorization.
///
/// # Method
///
/// The covariance describes how two channels vary together. The precision describes how they vary
/// together when all other channels are held fixed:
///
/// ```text
/// P = C^(-1),   C = L L'
/// ```
///
/// where:
///
/// * `C` is the covariance matrix, in the unit of the data squared.
/// * `L` is its lower triangular Cholesky factor, in the unit of the data. `L'` is its transpose.
/// * `P` is the precision matrix, in one over the unit of the data squared.
///
/// # Special cases
///
/// * `P(i, j)` is zero when channels `i` and `j` are uncorrelated given all others.
///   [`partial_correlation`](crate::partial_correlation) scales it.
/// * For diagonal `C`, each diagonal entry of `P` is the reciprocal of its variance.
///   Off-diagonal entries stay zero.
/// * A matrix is singular when one channel is a linear combination of others, as after an average
///   reference or with fewer samples than channels. A channel counts as such a combination when
///   the channels before it leave `1e-12` of its variance or less unexplained. A shrinkage estimate
///   or [`graphical_lasso`](crate::covariance::graphical_lasso) can give an invertible estimate.
///
/// # Reference
///
/// Golub and Van Loan (2013), "Matrix Computations", 4th edition, section 4.2.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the matrix is not `size` by
/// `size`, finite and symmetric, or when it is singular or not positive definite.
///
/// # Examples
///
/// ```
/// use dsplib_stats::covariance::precision_matrix;
///
/// let precision = precision_matrix(&[2.0, 1.0, 1.0, 2.0], 2)?;
/// for (value, expected) in precision.iter().zip([2.0, -1.0, -1.0, 2.0]) {
///     assert!((value - expected / 3.0).abs() < 1e-15);
/// }
/// # Ok::<(), dsplib_stats::DspError>(())
/// ```
pub fn precision_matrix(covariance: &[f64], size: usize) -> Result<Vec<f64>> {
    Ok(to_rows(&inverse(&from_rows(covariance, size)?)?))
}

/// The inverse of a symmetric `matrix`. An error when it is singular or not positive definite.
pub(super) fn inverse(matrix: &Mat<f64>) -> Result<Mat<f64>> {
    let factor = matrix
        .llt(Side::Lower)
        .map_err(|_| invalid("the covariance matrix is not positive definite"))?;
    let lower = factor.L();
    let singular =
        (0..matrix.nrows()).any(|k| lower[(k, k)] * lower[(k, k)] <= UNEXPLAINED * matrix[(k, k)]);
    if singular {
        return Err(invalid("the covariance matrix is singular"));
    }
    Ok(factor.inverse())
}
