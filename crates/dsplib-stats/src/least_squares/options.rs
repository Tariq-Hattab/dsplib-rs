// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The settings of a least-squares fit and its result.
//! Adapted from SciPy 1.17.1 `optimize._lsq` (BSD-3-Clause).

use serde::{Deserialize, Serialize};

#[cfg(doc)]
use super::fit::least_squares;
use super::jacobian::JacobianScheme;
use super::loss::RobustLoss;
use super::scale::VariableScale;

/// The minimization algorithm.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LeastSquaresMethod {
    /// Trust Region Reflective, the default.
    #[default]
    Trf,
    /// The dogleg step in a rectangular trust region.
    Dogbox,
    /// MINPACK's Levenberg-Marquardt method requires unbounded variables, linear loss
    /// and at least as many residuals as variables.
    Lm,
}

/// How `trf` and `dogbox` solve each step's subproblem.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TrustRegionSolver {
    /// Use LSMR for a sparse Jacobian and a dense decomposition otherwise.
    /// Cap the LSMR tolerances at the smallest fit tolerance. Tighten that cap
    /// in proportion to any increase in residual norm from loss weighting.
    #[default]
    Auto,
    /// Factor a dense Jacobian. Incompatible with a sparsity pattern.
    Exact,
    /// The LSMR iteration. `trf` then steps in the plane of the gradient and
    /// the LSMR solution.
    Lsmr,
}

/// The settings of [`TrustRegionSolver::Lsmr`].
///
/// They are the settings of SciPy's `lsmr`, and `regularize` of its `trf` method.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct LsmrOptions {
    /// Damping for the LSMR system. Zero disables damping by default.
    pub damp: f64,
    /// Relative error tolerance for the Jacobian. Defaults to `1e-6`.
    pub atol: f64,
    /// Relative error tolerance for the residuals. Defaults to `1e-6`.
    pub btol: f64,
    /// Stop when the estimated condition number reaches this limit. The default is `1e8`.
    /// Zero disables this limit.
    pub conlim: f64,
    /// Positive iteration limit. The default `None` takes the smaller of the row
    /// and column counts.
    pub maxiter: Option<usize>,
    /// Set to `false` to disable the regularization term that `trf` adds by default.
    /// `dogbox` ignores this setting.
    pub regularize: bool,
}

impl Default for LsmrOptions {
    fn default() -> Self {
        Self {
            damp: 0.0,
            atol: 1e-6,
            btol: 1e-6,
            conlim: 1e8,
            maxiter: None,
            regularize: true,
        }
    }
}

/// The settings of [`least_squares`].
///
/// The names and defaults follow SciPy's `least_squares`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct LeastSquaresOptions {
    /// The algorithm.
    #[serde(default)]
    pub method: LeastSquaresMethod,
    /// The subproblem solver of `trf` and `dogbox`.
    #[serde(default)]
    pub tr_solver: TrustRegionSolver,
    /// The settings of the LSMR subproblem solver.
    #[serde(default)]
    pub tr_options: LsmrOptions,
    /// Relative cost tolerance. Must be positive and finite. Defaults to `1e-8`.
    pub ftol: f64,
    /// Relative step tolerance. Must be positive and finite. Defaults to `1e-8`.
    pub xtol: f64,
    /// Tolerance for the scaled gradient norm. Must be positive and finite. Defaults to `1e-8`.
    pub gtol: f64,
    /// Maximum number of residual evaluations, excluding finite differences. The default
    /// `None` allows 100 per variable.
    pub max_nfev: Option<usize>,
    /// Loss function for the residuals. The default is linear.
    pub loss: RobustLoss,
    /// Positive, finite residual scale for the nonlinear losses. The default is one.
    pub f_scale: f64,
    /// The size of each variable.
    pub x_scale: VariableScale,
    /// Finite-difference scheme for the Jacobian. The default uses two points.
    pub jacobian: JacobianScheme,
    /// The finite-difference step as a fraction of each variable. With `None` the step is
    /// `max(1, |x|)` times the square root of machine epsilon, or the cube root of
    /// machine epsilon for [`JacobianScheme::ThreePoint`].
    pub diff_step: Option<f64>,
}

impl LeastSquaresOptions {
    pub(super) fn lsmr_options(&self, residuals: &[f64], weighted: &[f64]) -> LsmrOptions {
        let mut inner = self.tr_options;
        if self.tr_solver == TrustRegionSolver::Auto {
            // LSMR normalizes its stopping tests by the residual norm. Near
            // zero curvature, robust weighting can inflate it by 1/sqrt(eps).
            let mut tolerance = self.ftol.min(self.xtol).min(self.gtol);
            let original = super::dense::norm(residuals);
            let scaled = super::dense::norm(weighted);
            if scaled > original {
                tolerance *= original / scaled;
            }
            inner.atol = inner.atol.min(tolerance);
            inner.btol = inner.btol.min(tolerance);
        }
        inner
    }
}

impl Default for LeastSquaresOptions {
    fn default() -> Self {
        Self {
            method: LeastSquaresMethod::Trf,
            tr_solver: TrustRegionSolver::Auto,
            tr_options: LsmrOptions::default(),
            ftol: 1e-8,
            xtol: 1e-8,
            gtol: 1e-8,
            max_nfev: None,
            loss: RobustLoss::Linear,
            f_scale: 1.0,
            x_scale: VariableScale::MethodDefault,
            jacobian: JacobianScheme::TwoPoint,
            diff_step: None,
        }
    }
}

/// What [`least_squares`] found.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LeastSquaresFit {
    /// Values of the variables at the end of the search.
    pub x: Vec<f64>,
    /// Half the sum of the loss over the residuals.
    pub cost: f64,
    /// The residuals at `x`, before the loss.
    pub residuals: Vec<f64>,
    /// The largest scaled gradient component.
    pub optimality: f64,
    /// Residual evaluations, finite differences excluded.
    pub evaluations: usize,
    /// Why the search stopped: 0 at the evaluation cap, 1 for `gtol`, 2 for `ftol`,
    /// 3 for `xtol`, 4 for `ftol` and `xtol` together.
    pub status: u8,
}
