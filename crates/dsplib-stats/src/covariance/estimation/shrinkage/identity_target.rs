// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shrinkage to a multiple of the identity.

use faer::Mat;

/// `(1 - shrinkage) * covariance + shrinkage * mu * I`.
pub(super) fn shrunk(covariance: &Mat<f64>, shrinkage: f64, mu: f64) -> Mat<f64> {
    let size = covariance.nrows();
    Mat::from_fn(size, size, |r, c| {
        let value = (1.0 - shrinkage) * covariance[(r, c)];
        if r == c {
            value + shrinkage * mu
        } else {
            value
        }
    })
}
