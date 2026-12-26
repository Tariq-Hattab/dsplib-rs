// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The Riemannian mean of covariance matrices, from pyriemann 0.12 (`mean_riemann`,
//! BSD-3-Clause, ported).

use faer::Mat;

use super::spectral::{definite, spectral};
use crate::Result;
use crate::covariance::{from_rows, to_rows};
use dsplib_core::invalid;
use dsplib_core::map_parallel;

/// Returns the mean of symmetric positive definite matrices under the affine-invariant
/// Riemannian metric. Matches pyriemann's `mean_riemann`.
///
/// # Method
///
/// The mean is the matrix with the least weighted sum of squared distances to all the matrices.
/// Under this metric, the distance between two matrices does not change when the channels are
/// mixed by any invertible matrix:
///
/// ```text
/// M = argmin_X sum_i w_i d(X, C_i)^2,   d(X, C) = || log(X^(-1/2) C X^(-1/2)) ||
/// ```
///
/// where:
///
/// * `C_i` is matrix `i`, in the unit of the data squared.
/// * `w_i` is its weight, without a unit. The weights are divided by their sum.
/// * `d` is the distance, without a unit.
/// * `log` is the matrix logarithm and `|| ||` the Frobenius norm, the root of the sum of the
///   squared entries.
/// * `M` is the mean, in the unit of `C_i`.
///
/// Gradient descent from the weighted arithmetic mean finds it. Each step moves `M` to
///
/// ```text
/// M^(1/2) exp(s G) M^(1/2),   G = sum_i w_i log(M^(-1/2) C_i M^(-1/2))
/// ```
///
/// where:
///
/// * `G` is the gradient, without a unit.
/// * `s` is the step size, without a unit. It starts at 1 and shrinks at every step.
/// * `exp` is the matrix exponential.
///
/// # Special cases
///
/// * One matrix is its own mean.
/// * For matrices that commute, such as diagonal ones, the mean is `exp(sum_i w_i log(C_i))`.
///   For 1 by 1 matrices that is the geometric mean.
/// * The descent stops when the norm of `G` or the step size reaches `tolerance`, or after
///   `max_iterations`. The last step is the result in every case.
///
/// # Reference
///
/// Moakher (2005), "A differential geometric approach to the geometric mean of symmetric
/// positive-definite matrices", SIAM Journal on Matrix Analysis and Applications 26(3),
/// pp. 735-747.
///
/// # Arguments
///
/// * `matrices`: each `size` by `size`, row-major.
/// * `weights`: one per matrix. `None` weights them equally.
/// * `tolerance`: pyriemann's default is `1e-8`.
/// * `max_iterations`: pyriemann's default is 50.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) in these cases:
///
/// - There is no matrix, or `max_iterations` is zero.
/// - A matrix is not `size` by `size`, symmetric and positive definite.
/// - The weights do not match the matrices or have no finite, nonzero sum.
///
/// Returns [`DspError::Kernel`](crate::DspError::Kernel) when an eigendecomposition fails.
///
/// # Examples
///
/// ```
/// use dsplib_stats::covariance::mean_riemann;
///
/// // The geometric mean of 1 and 4, and of 9 and 1.
/// let matrices = [vec![1.0, 0.0, 0.0, 9.0], vec![4.0, 0.0, 0.0, 1.0]];
/// let mean = mean_riemann(&matrices, 2, None, 1e-8, 50)?;
/// for (value, expected) in mean.iter().zip([2.0, 0.0, 0.0, 3.0]) {
///     assert!((value - expected).abs() < 1e-12);
/// }
/// # Ok::<(), dsplib_stats::DspError>(())
/// ```
pub fn mean_riemann(
    matrices: &[Vec<f64>],
    size: usize,
    weights: Option<&[f64]>,
    tolerance: f64,
    max_iterations: usize,
) -> Result<Vec<f64>> {
    if matrices.is_empty() || max_iterations == 0 {
        return Err(invalid("a Riemannian mean needs a matrix and an iteration"));
    }
    let count = matrices.len();
    let weights: Vec<f64> = match weights {
        Some(given) if given.len() == count => {
            let total: f64 = given.iter().sum();
            given.iter().map(|w| w / total).collect()
        }
        Some(_) => return Err(invalid("a Riemannian mean needs one weight per matrix")),
        None => vec![1.0 / count as f64; count],
    };
    if !weights.iter().all(|w| w.is_finite()) {
        return Err(invalid(
            "the weights of a Riemannian mean need a finite sum other than zero",
        ));
    }
    let matrices: Vec<Mat<f64>> = matrices
        .iter()
        .map(|values| from_rows(values, size))
        .collect::<Result<_>>()?;
    let weighted_sum = |terms: &[Mat<f64>]| {
        let mut sum = Mat::<f64>::zeros(size, size);
        for (term, &weight) in terms.iter().zip(&weights) {
            for r in 0..size {
                for c in 0..size {
                    sum[(r, c)] += weight * term[(r, c)];
                }
            }
        }
        sum
    };
    let mut center = weighted_sum(&matrices);
    let (mut step, mut least) = (1.0_f64, f64::MAX);
    for _ in 0..max_iterations {
        let root = definite(&center, f64::sqrt)?;
        let inverse_root = definite(&center, |v| 1.0 / v.sqrt())?;
        let logs = map_parallel(&matrices, |matrix| {
            definite(&(&inverse_root * matrix * &inverse_root), f64::ln)
        })?;
        let gradient = weighted_sum(&logs);
        let moved = spectral(&gradient, |v| (step * v).exp())?;
        center = &root * moved * &root;
        let norm = (0..size)
            .flat_map(|r| (0..size).map(move |c| (r, c)))
            .map(|at| gradient[at] * gradient[at])
            .sum::<f64>()
            .sqrt();
        let progress = step * norm;
        if progress < least {
            step *= 0.95;
            least = progress;
        } else {
            step *= 0.5;
        }
        if norm <= tolerance || step <= tolerance {
            break;
        }
    }
    Ok(to_rows(&center))
}
