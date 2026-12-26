// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Functions of the eigenvalues of a symmetric matrix.

use faer::Mat;

use crate::Result;
use crate::covariance::symmetric_eigen;
use dsplib_core::invalid;

/// `V f(D) V'` for the eigenvalues `D` and eigenvectors `V` of a symmetric matrix.
pub(super) fn spectral(matrix: &Mat<f64>, f: impl Fn(f64) -> f64) -> Result<Mat<f64>> {
    let (values, vectors) = symmetric_eigen(matrix)?;
    Ok(compose(&values, &vectors, f))
}

/// Applies [`spectral`] after checking that every eigenvalue is positive.
pub(super) fn definite(matrix: &Mat<f64>, f: impl Fn(f64) -> f64) -> Result<Mat<f64>> {
    let (values, vectors) = symmetric_eigen(matrix)?;
    require_definite(&values)?;
    Ok(compose(&values, &vectors, f))
}

pub(super) fn require_definite(eigenvalues: &[f64]) -> Result<()> {
    if eigenvalues.iter().all(|value| *value > 0.0) {
        Ok(())
    } else {
        Err(invalid("a Riemannian matrix must be positive definite"))
    }
}

fn compose(values: &[f64], vectors: &Mat<f64>, f: impl Fn(f64) -> f64) -> Mat<f64> {
    let size = values.len();
    let mapped: Vec<f64> = values.iter().map(|&v| f(v)).collect();
    Mat::from_fn(size, size, |r, c| {
        (0..size)
            .map(|k| vectors[(r, k)] * mapped[k] * vectors[(c, k)])
            .sum()
    })
}
