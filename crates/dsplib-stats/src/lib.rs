// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Descriptive statistics, distributions, correlation, covariance and regression.
//!
//! Use [`standardize`] for a baseline, [`correlation`] for pairs of rows and
//! [`covariances`] for the full channel matrix.
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

pub mod correlation;
pub mod covariance;
pub mod descriptive;
pub mod distributions;
pub mod least_squares;
pub mod regression;

pub use correlation::BlockCorrelation;
pub use correlation::CpuCorrelation;
pub use correlation::{CorrelationMethod, CorrelationRows, UnitRows};
#[cfg(feature = "cuda")]
pub use correlation::{
    CudaCorrelation, CudaCorrelationOptions, CudaCorrelationReport, CudaDesignMatrix,
    SourceTargetRows,
};
pub use correlation::{EdgeMask, EdgeRule, SparseRows};
pub use correlation::{Fisher, Projection, Term, Transform};
pub use correlation::{RowCut, RowLists, RowStatistics, RowSummary};

pub use correlation::PRODUCT_COLUMNS;
pub use correlation::partial_correlation;
pub use covariance::{
    CovarianceEstimator, CovarianceEstimatorOptions, GraphicalLasso, GraphicalLassoOptions,
    TylerNorm, covariances, distance_riemann, geodesic_riemann, graphical_lasso, mean_riemann,
    precision_matrix, tangent_space, untangent_space,
};
pub use descriptive::{
    RunningStandardizationReport, RunningStandardizer, StandardizationReport, StandardizationScale,
    mean, sliding_range, standardize,
};
pub use dsplib_core::{DspError, Planar, PlanarBuf};
pub use dsplib_utils::SignalBlockLimits;
pub use regression::{
    PolynomialTrendModel, RegressionCentering, RegressionModel, RegressionSolver,
    fit_polynomial_trend, fit_regression_denoise, fit_regression_denoise_with,
};

type Result<T> = std::result::Result<T, DspError>;
