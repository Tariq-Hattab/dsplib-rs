// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Symmetric matrices from and to row-major values, and their eigendecomposition.

use faer::{Mat, Side};

use crate::{DspError, Result};
use dsplib_core::invalid;

/// The largest difference between two mirrored entries that counts as rounding, relative to the
/// largest absolute entry.
const ASYMMETRY: f64 = 1e-10;

/// Reads a nonempty square matrix of `size` rows from row-major `values`.
/// Returns an error for the wrong shape, nonfinite entries or asymmetry beyond rounding.
pub(crate) fn from_rows(values: &[f64], size: usize) -> Result<Mat<f64>> {
    if size == 0 || size.checked_mul(size) != Some(values.len()) {
        return Err(invalid("a symmetric matrix needs size x size values"));
    }
    let matrix = Mat::from_fn(size, size, |r, c| values[r * size + c]);
    let limit = ASYMMETRY * values.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    // A value that is not finite fails the comparison too.
    if (0..size).all(|r| (0..=r).all(|c| (matrix[(r, c)] - matrix[(c, r)]).abs() <= limit)) {
        Ok(matrix)
    } else {
        Err(invalid("the matrix must be finite and symmetric"))
    }
}

/// The entries of `matrix`, row-major.
pub(crate) fn to_rows(matrix: &Mat<f64>) -> Vec<f64> {
    let size = matrix.nrows();
    (0..size * size)
        .map(|i| matrix[(i / size, i % size)])
        .collect()
}

/// The ascending eigenvalues of a symmetric matrix and its eigenvectors, one per column.
pub(crate) fn symmetric_eigen(matrix: &Mat<f64>) -> Result<(Vec<f64>, Mat<f64>)> {
    let decomposition = matrix
        .self_adjoint_eigen(Side::Lower)
        .map_err(|error| DspError::Kernel(format!("eigendecomposition failed: {error:?}")))?;
    Ok((
        decomposition.S().column_vector().iter().copied().collect(),
        decomposition.U().to_owned(),
    ))
}
