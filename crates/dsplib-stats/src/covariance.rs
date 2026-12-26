// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Covariance matrices: estimators, the precision matrix and the affine-invariant metric.
//!
//! [`covariances`] runs the estimator that [`CovarianceEstimator`] selects. Every matrix is a
//! row-major list of `size * size` values.

mod estimation;
mod precision_matrix;
mod riemannian;
mod symmetric;

pub use estimation::sparse::{GraphicalLasso, GraphicalLassoOptions, graphical_lasso};
pub use estimation::{CovarianceEstimator, CovarianceEstimatorOptions, TylerNorm, covariances};
pub use precision_matrix::precision_matrix;
pub use riemannian::distance::distance_riemann;
pub use riemannian::geodesic::geodesic_riemann;
pub use riemannian::mean::mean_riemann;
pub use riemannian::tangent_space::{tangent_space, untangent_space};
pub(crate) use symmetric::{from_rows, symmetric_eigen, to_rows};
