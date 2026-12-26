// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Symmetric decorrelation, its eigendecomposition and the starting rotation.

use faer::{Mat, Side};

use super::IcaStart;
use crate::{DspError, Result};
use dsplib_utils::random::SeededRng;

pub(super) fn all_finite(matrix: &Mat<f64>) -> bool {
    (0..matrix.ncols()).all(|c| (0..matrix.nrows()).all(|r| matrix[(r, c)].is_finite()))
}

pub(super) fn eigen(matrix: &Mat<f64>) -> Result<(Vec<f64>, Mat<f64>)> {
    if !all_finite(matrix) {
        return Err(DspError::NonFinite("ICA eigendecomposition input"));
    }
    let decomposition = matrix
        .self_adjoint_eigen(Side::Lower)
        .map_err(|error| DspError::Kernel(format!("ICA eigendecomposition failed: {error:?}")))?;
    let values: Vec<f64> = decomposition.S().column_vector().iter().copied().collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(DspError::NonFinite("ICA eigenvalues"));
    }
    Ok((values, decomposition.U().to_owned()))
}

/// Returns `(W Wᵀ)^{-1/2} W`.
pub(super) fn symmetric_decorrelation(w: &Mat<f64>) -> Result<Mat<f64>> {
    let k = w.nrows();
    let (values, vectors) = eigen(&(w * w.transpose()))?;
    let inverse_root = Mat::from_fn(k, k, |r, c| {
        (0..k)
            .map(|j| vectors[(r, j)] * vectors[(c, j)] / values[j].max(f64::MIN_POSITIVE).sqrt())
            .sum::<f64>()
    });
    Ok(&inverse_root * w)
}

/// Returns the initial matrix. It can be a Gaussian matrix after symmetric decorrelation, the
/// identity or the weights in [`IcaStart::Unmixing`].
pub(super) fn random_rotation(k: usize, start: &IcaStart, rng: &mut SeededRng) -> Result<Mat<f64>> {
    match start {
        IcaStart::Identity => Ok(Mat::<f64>::identity(k, k)),
        IcaStart::Random => symmetric_decorrelation(&Mat::from_fn(k, k, |_, _| rng.gaussian())),
        IcaStart::Unmixing(start) => Ok(Mat::from_fn(k, k, |r, c| start[r * k + c])),
    }
}
