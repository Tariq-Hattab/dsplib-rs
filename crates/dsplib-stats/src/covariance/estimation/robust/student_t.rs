// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The Student-t M-estimator.

use faer::Mat;

use super::m_estimator::m_estimator;
use crate::Result;
use crate::covariance::estimation::CovarianceEstimatorOptions;

/// The Student-t M-estimator on `rows`, with `student_freedom` degrees of freedom.
pub(in crate::covariance::estimation) fn student_t(
    rows: &[Vec<f64>],
    options: &CovarianceEstimatorOptions,
) -> Result<Mat<f64>> {
    let (channels, freedom) = (rows.len() as f64, options.student_freedom);
    let weight = |distance: f64| (2.0 * channels + freedom) / (freedom + 2.0 * distance);
    m_estimator(rows, weight, options)
}
