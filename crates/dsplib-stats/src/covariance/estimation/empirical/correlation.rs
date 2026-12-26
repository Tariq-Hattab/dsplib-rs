// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The correlation matrix.

use faer::Mat;

/// NumPy's `corrcoef` from the covariance: each value over the two standard
/// deviations, held in [-1, 1].
pub(in crate::covariance::estimation) fn correlation(covariance: &Mat<f64>) -> Mat<f64> {
    let size = covariance.nrows();
    let deviations: Vec<f64> = (0..size).map(|i| covariance[(i, i)].sqrt()).collect();
    Mat::from_fn(size, size, |r, c| {
        let value = covariance[(r, c)] / deviations[r] / deviations[c];
        // Keep NaN values unchanged, as NumPy's `clip` does.
        if value.is_nan() {
            value
        } else {
            value.clamp(-1.0, 1.0)
        }
    })
}
