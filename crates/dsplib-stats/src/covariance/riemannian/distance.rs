// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The affine-invariant distance between two covariance matrices.

use super::spectral::{definite, require_definite};
use crate::Result;
use crate::covariance::from_rows;
use crate::covariance::symmetric_eigen;

/// Returns the affine-invariant Riemannian distance between two symmetric positive definite
/// matrices. Matches pyriemann's `distance_riemann`.
///
/// # Method
///
/// The distance is the length of the shortest path between the matrices. It measures by which
/// factors the variances of `B` differ from those of `A`, along the directions in which both
/// are uncorrelated:
///
/// ```text
/// d(A, B) = || log(A^(-1/2) B A^(-1/2)) || = sqrt(sum_k ln(l_k)^2)
/// ```
///
/// where:
///
/// * `A` and `B` are the matrices, in the unit of the data squared.
/// * `log` is the matrix logarithm and `|| ||` the Frobenius norm, the root of the sum of the
///   squared entries.
/// * `l_k` is eigenvalue `k` of `A^(-1) B`, a variance ratio without a unit.
/// * `d` is the distance, without a unit.
///
/// # Special cases
///
/// * The distance of a matrix to itself is zero, up to rounding.
/// * It does not change when both matrices become `W A W'` and `W B W'` with an invertible `W`,
///   such as other units or another reference of the channels.
/// * For 1 by 1 matrices it is `|ln(b / a)|`.
///
/// # Reference
///
/// Moakher (2005), "A differential geometric approach to the geometric mean of symmetric
/// positive-definite matrices", SIAM Journal on Matrix Analysis and Applications 26(3),
/// pp. 735-747.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when a matrix is not `size` by
/// `size`, symmetric and positive definite. Returns
/// [`DspError::Kernel`](crate::DspError::Kernel) when an eigendecomposition fails.
///
/// # Examples
///
/// ```
/// use dsplib_stats::covariance::distance_riemann;
///
/// // One variance grows by the factor e.
/// let distance = distance_riemann(&[1.0, 0.0, 0.0, 2.0], &[1.0_f64.exp(), 0.0, 0.0, 2.0], 2)?;
/// assert!((distance - 1.0).abs() < 1e-14);
/// # Ok::<(), dsplib_stats::DspError>(())
/// ```
pub fn distance_riemann(a: &[f64], b: &[f64], size: usize) -> Result<f64> {
    let inverse_root = definite(&from_rows(a, size)?, |v| 1.0 / v.sqrt())?;
    let (ratios, _) = symmetric_eigen(&(&inverse_root * from_rows(b, size)? * &inverse_root))?;
    require_definite(&ratios)?;
    Ok(ratios.iter().map(|v| v.ln().powi(2)).sum::<f64>().sqrt())
}
