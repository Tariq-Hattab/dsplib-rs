// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The choice of a covariance estimator and its settings.

use serde::{Deserialize, Serialize};

use super::TylerNorm;
use crate::Result;
use dsplib_core::invalid;

/// Selects the method for [`covariances`](crate::covariances). The serialized names match
/// pyriemann.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CovarianceEstimator {
    /// The correlation coefficients.
    Corr,
    /// Divide by the number of samples minus one. This is the default covariance estimator.
    #[default]
    Cov,
    /// Huber's M-estimator.
    Hub,
    /// Ledoit-Wolf shrinkage to a multiple of the identity.
    Lwf,
    /// The minimum covariance determinant, without a consistency correction or reweighting.
    Mcd,
    /// Oracle approximating shrinkage to a multiple of the identity.
    Oas,
    /// Schaefer-Strimmer shrinkage to the diagonal.
    Sch,
    /// Compute the covariance by dividing by the number of samples.
    Scm,
    /// The Student-t M-estimator.
    Stu,
    /// Tyler's M-estimator.
    Tyl,
}

/// Settings for [`covariances`](crate::covariances). All estimators check `tolerance` for NaN.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
pub struct CovarianceEstimatorOptions {
    /// Set to `true` to skip subtracting channel means. The default is `false`.
    /// Applies to `Hub`, `Lwf`, `Oas`, `Scm`, `Stu` and `Tyl`.
    pub assume_centered: bool,
    /// An M-estimator stops when the relative change reaches this value or less.
    /// The default is 0.01.
    pub tolerance: f64,
    /// Maximum number of steps for an M-estimator. The default is 50.
    /// Zero keeps the starting covariance before any scaling.
    pub max_iterations: usize,
    /// The share of samples that Huber's M-estimator takes as clean, in (0, 1] (0.9).
    pub huber_fraction: f64,
    /// The degrees of freedom of the Student-t M-estimator, above zero (5).
    pub student_freedom: f64,
    /// The scale of Tyler's M-estimator (the trace).
    pub tyler_norm: TylerNorm,
    /// The share of samples in the support of `Mcd`, in (0, 1]. `None` takes
    /// `(samples + channels + 1) / 2` samples, rounded up and capped at the sample count.
    /// A supplied fraction times the sample count rounds down.
    pub support_fraction: Option<f64>,
    /// The seed of the random subsets of `Mcd` (0).
    pub seed: u32,
}

impl Default for CovarianceEstimatorOptions {
    fn default() -> Self {
        Self {
            assume_centered: false,
            tolerance: 0.01,
            max_iterations: 50,
            huber_fraction: 0.9,
            student_freedom: 5.0,
            tyler_norm: TylerNorm::Trace,
            support_fraction: None,
            seed: 0,
        }
    }
}

impl CovarianceEstimatorOptions {
    /// Checks the settings for `estimator` and rejects a NaN tolerance for any method.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the Huber or support fraction
    /// falls outside (0, 1], the degrees of freedom are not positive and finite, or the
    /// tolerance is NaN.
    pub fn check(&self, estimator: CovarianceEstimator) -> Result<()> {
        let valid = match estimator {
            CovarianceEstimator::Hub => self.huber_fraction > 0.0 && self.huber_fraction <= 1.0,
            CovarianceEstimator::Stu => {
                self.student_freedom.is_finite() && self.student_freedom > 0.0
            }
            CovarianceEstimator::Mcd => self
                .support_fraction
                .is_none_or(|fraction| fraction > 0.0 && fraction <= 1.0),
            _ => true,
        };
        if valid && !self.tolerance.is_nan() {
            Ok(())
        } else {
            Err(invalid(
                "a covariance estimator needs a Huber fraction and a support fraction in (0, 1], degrees of freedom above zero and a tolerance that is a number",
            ))
        }
    }
}
