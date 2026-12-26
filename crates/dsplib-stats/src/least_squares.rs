// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Nonlinear least squares with trust region and Levenberg-Marquardt solvers.
//!
//! The trust region solvers in `trf` and `dogbox` and their supporting routines
//! adapt SciPy 1.17.1 `optimize._lsq` (BSD-3-Clause).

#![doc = include_str!("../docs/least-squares.md")]

mod bounds;
mod dense;
mod dogbox;
mod fit;
mod jacobian;
mod lm;
mod loss;
mod lsmr;
mod matrix;
mod options;
mod scale;
mod trf;
mod trust_region;

pub use fit::{least_squares, least_squares_with_jacobian, least_squares_with_loss};
pub use jacobian::{JacobianScheme, JacobianSource, JacobianSparsity};
pub use loss::RobustLoss;
pub use options::{
    LeastSquaresFit, LeastSquaresMethod, LeastSquaresOptions, LsmrOptions, TrustRegionSolver,
};
pub use scale::VariableScale;
