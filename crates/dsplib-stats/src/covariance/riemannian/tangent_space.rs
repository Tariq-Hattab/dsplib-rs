// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Covariance matrices as vectors in the tangent space of a reference matrix, and back.

use std::f64::consts::SQRT_2;

use faer::Mat;

use super::spectral::{definite, spectral};
use crate::Result;
use crate::covariance::{from_rows, to_rows};
use dsplib_core::invalid;
use dsplib_core::map_parallel;

/// Projects symmetric positive definite matrices to the tangent space at `reference`, under the
/// affine-invariant metric. Matches pyriemann's `tangent_space` with the metric `riemann`.
///
/// # Method
///
/// Near a reference, the curved space of these matrices is close to a flat one. Each matrix
/// becomes a vector there, for methods that need ordinary vectors:
///
/// ```text
/// S = log(R^(-1/2) C R^(-1/2)),   v = (S_00, sqrt(2) S_01, ..., S_11, sqrt(2) S_12, ...)
/// ```
///
/// where:
///
/// * `C` is a matrix of `n` channels, in the unit of the data squared.
/// * `R` is `reference`, in the same unit. The Riemannian mean of the matrices is usual.
/// * `log` is the matrix logarithm.
/// * `S` is the symmetric tangent matrix, without a unit.
/// * `v` holds the `n (n + 1) / 2` entries of the upper triangle of `S`, row by row. The factor
///   `sqrt(2)` stands for the mirrored entry.
///
/// # Special cases
///
/// * The length of `v` is the Riemannian distance from `R` to `C`.
/// * Distances between vectors approximate distances between matrices near the reference.
/// * The reference itself becomes the zero vector, up to rounding.
///
/// # Reference
///
/// Barachant, Bonnet, Congedo and Jutten (2012), "Multiclass Brain-Computer Interface
/// Classification by Riemannian Geometry", IEEE Transactions on Biomedical Engineering 59(4),
/// pp. 920-928.
///
/// # Arguments
///
/// * `matrices`: each `size` by `size`, row-major. An empty list gives an empty result.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when a matrix or the reference is
/// not `size` by `size`, symmetric and positive definite. Returns
/// [`DspError::Kernel`](crate::DspError::Kernel) when an eigendecomposition fails.
///
/// # Examples
///
/// ```
/// use dsplib_stats::covariance::{tangent_space, untangent_space};
///
/// let reference = [1.0, 0.0, 0.0, 1.0];
/// let matrices = [vec![2.0, 1.0, 1.0, 2.0]];
/// let vectors = tangent_space(&matrices, &reference, 2)?;
/// // The logarithm of the matrix has ln(3) / 2 in every entry.
/// let half = 3.0_f64.ln() / 2.0;
/// for (value, expected) in vectors[0].iter().zip([half, half * 2.0_f64.sqrt(), half]) {
///     assert!((value - expected).abs() < 1e-14);
/// }
/// let back = untangent_space(&vectors, &reference, 2)?;
/// assert!(back[0].iter().zip(&matrices[0]).all(|(a, b)| (a - b).abs() < 1e-14));
/// # Ok::<(), dsplib_stats::DspError>(())
/// ```
pub fn tangent_space(
    matrices: &[Vec<f64>],
    reference: &[f64],
    size: usize,
) -> Result<Vec<Vec<f64>>> {
    let inverse_root = definite(&from_rows(reference, size)?, |v| 1.0 / v.sqrt())?;
    map_parallel(matrices, |matrix| {
        let whitened = &inverse_root * from_rows(matrix, size)? * &inverse_root;
        let tangent = definite(&whitened, f64::ln)?;
        Ok((0..size)
            .flat_map(|r| (r..size).map(move |c| (r, c)))
            .map(|(r, c)| if r == c { 1.0 } else { SQRT_2 } * tangent[(r, c)])
            .collect())
    })
}

/// Returns the matrices whose [`tangent_space`] vectors at `reference` are `vectors`. Matches
/// pyriemann's `untangent_space` with the metric `riemann`.
///
/// # Method
///
/// The inverse of the projection:
///
/// ```text
/// C = R^(1/2) exp(S) R^(1/2)
/// ```
///
/// where:
///
/// * `S` is the symmetric tangent matrix that the vector holds, without a unit.
/// * `R` is `reference`, in the unit of the data squared.
/// * `exp` is the matrix exponential.
/// * `C` is the matrix, row-major and in the unit of `R`. It is positive definite for every `S`.
///
/// # Special cases
///
/// * The zero vector gives the reference.
///
/// # Reference
///
/// Barachant, Bonnet, Congedo and Jutten (2012), as for [`tangent_space`].
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the reference is not `size` by
/// `size`, symmetric and positive definite, when a vector does not hold `size (size + 1) / 2`
/// finite values, or when a result overflows. Returns
/// [`DspError::Kernel`](crate::DspError::Kernel) when an eigendecomposition fails.
pub fn untangent_space(
    vectors: &[Vec<f64>],
    reference: &[f64],
    size: usize,
) -> Result<Vec<Vec<f64>>> {
    let root = definite(&from_rows(reference, size)?, f64::sqrt)?;
    map_parallel(vectors, |vector| {
        if vector.len() != size * (size + 1) / 2 || vector.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "a tangent vector needs size (size + 1) / 2 finite values",
            ));
        }
        let mut tangent = Mat::<f64>::zeros(size, size);
        let mut values = vector.iter();
        for r in 0..size {
            for (c, value) in (r..size).zip(&mut values) {
                let entry = if r == c { *value } else { value / SQRT_2 };
                tangent[(r, c)] = entry;
                tangent[(c, r)] = entry;
            }
        }
        let matrix = to_rows(&(&root * spectral(&tangent, f64::exp)? * &root));
        if matrix.iter().all(|value| value.is_finite()) {
            Ok(matrix)
        } else {
            Err(invalid(
                "a tangent vector is too long: its matrix overflows",
            ))
        }
    })
}
