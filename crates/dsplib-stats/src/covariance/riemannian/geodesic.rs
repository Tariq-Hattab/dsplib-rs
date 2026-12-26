// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The affine-invariant geodesic between two covariance matrices.

use super::spectral::definite;
use crate::Result;
use crate::covariance::{from_rows, to_rows};
use dsplib_core::invalid;

/// Returns the matrix at the position `alpha` of the affine-invariant geodesic from `a` to `b`.
/// Matches pyriemann's `geodesic_riemann`.
///
/// # Method
///
/// The geodesic is the shortest path between two symmetric positive definite matrices. All
/// matrices on it are positive definite:
///
/// ```text
/// G(alpha) = A^(1/2) (A^(-1/2) B A^(-1/2))^alpha A^(1/2)
/// ```
///
/// where:
///
/// * `A` and `B` are the ends, in the unit of the data squared.
/// * `alpha` is the position, without a unit.
/// * `G(alpha)` is the matrix there, in the unit of `A` and `B`. Its distance to `A` is
///   `|alpha|` times the distance from `A` to `B`.
///
/// # Special cases
///
/// * `alpha = 0` gives `A`, and `alpha = 1` gives `B`.
/// * `alpha = 0.5` gives the Riemannian mean of the two.
/// * A position below 0 or above 1 continues the path past its ends.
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
/// `size`, symmetric and positive definite, when `alpha` is not finite, or when the result
/// overflows. Returns
/// [`DspError::Kernel`](crate::DspError::Kernel) when an eigendecomposition fails.
///
/// # Examples
///
/// ```
/// use dsplib_stats::covariance::geodesic_riemann;
///
/// let middle = geodesic_riemann(&[1.0, 0.0, 0.0, 9.0], &[4.0, 0.0, 0.0, 1.0], 2, 0.5)?;
/// for (value, expected) in middle.iter().zip([2.0, 0.0, 0.0, 3.0]) {
///     assert!((value - expected).abs() < 1e-14);
/// }
/// # Ok::<(), dsplib_stats::DspError>(())
/// ```
pub fn geodesic_riemann(a: &[f64], b: &[f64], size: usize, alpha: f64) -> Result<Vec<f64>> {
    if !alpha.is_finite() {
        return Err(invalid("the position on a geodesic must be finite"));
    }
    let a = from_rows(a, size)?;
    let root = definite(&a, f64::sqrt)?;
    let inverse_root = definite(&a, |v| 1.0 / v.sqrt())?;
    let whitened = &inverse_root * from_rows(b, size)? * &inverse_root;
    let moved = definite(&whitened, |v| v.powf(alpha))?;
    let matrix = to_rows(&(&root * moved * &root));
    if matrix.iter().all(|value| value.is_finite()) {
        Ok(matrix)
    } else {
        Err(invalid(
            "the matrix at this position of the geodesic overflows",
        ))
    }
}
