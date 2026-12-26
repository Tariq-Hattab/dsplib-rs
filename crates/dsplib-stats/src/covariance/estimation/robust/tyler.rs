// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Tyler's M-estimator.

use faer::Mat;
use serde::{Deserialize, Serialize};

use super::m_estimator::m_estimator;
use crate::Result;
use crate::covariance::estimation::CovarianceEstimatorOptions;
use crate::covariance::estimation::matrix::{determinant, trace};

/// The scale of Tyler's M-estimator, which determines a covariance only up to a factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TylerNorm {
    /// Scale the matrix so its diagonal sums to the number of channels. This is the default.
    #[default]
    Trace,
    /// Scale the matrix so its determinant is one.
    Determinant,
}

/// Computes Tyler's M-estimator on `rows` and scales it according to `tyler_norm`.
pub(in crate::covariance::estimation) fn tyler(
    rows: &[Vec<f64>],
    options: &CovarianceEstimatorOptions,
) -> Result<Mat<f64>> {
    let channels = rows.len() as f64;
    let covariance = m_estimator(rows, |distance| channels / distance, options)?;
    let (scale, back) = match options.tyler_norm {
        TylerNorm::Trace => (trace(&covariance), channels),
        TylerNorm::Determinant => (determinant(&covariance).0.abs().powf(1.0 / channels), 1.0),
    };
    Ok(Mat::from_fn(rows.len(), rows.len(), |r, c| {
        covariance[(r, c)] / scale * back
    }))
}
