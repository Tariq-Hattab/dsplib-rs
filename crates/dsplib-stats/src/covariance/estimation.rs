// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Covariance estimators, from pyriemann 0.12 (`covariances`, BSD-3-Clause, ported).
//!
//! The Ledoit-Wolf, oracle approximating and minimum covariance determinant estimators are
//! `ledoit_wolf`, `oas` and `fast_mcd` of scikit-learn 1.9.1 (BSD-3-Clause, ported).

mod covariances;
mod empirical;
mod matrix;
mod options;
mod robust;
mod shrinkage;
pub(super) mod sparse;

pub use covariances::covariances;
pub use options::{CovarianceEstimator, CovarianceEstimatorOptions};
pub use robust::tyler::TylerNorm;
