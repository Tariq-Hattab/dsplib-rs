// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The least-squares functions, which check the input and run the selected method.
//! Adapted from SciPy 1.17.1 `optimize._lsq` (BSD-3-Clause).

use super::bounds::in_bounds;
use super::jacobian::{JacobianSource, Problem};
use super::loss::{Loss, RobustLoss};
use super::options::{LeastSquaresFit, LeastSquaresMethod, LeastSquaresOptions, TrustRegionSolver};
use super::scale::VariableScale;
use super::trf::trf;
use super::{dogbox, lm};
use crate::DspError;
use dsplib_core::invalid;

/// Minimizes half the sum of residual losses within `lower..=upper`.
///
/// # Fit settings
///
/// Start at `x0` and use infinite bounds for free variables. The function
/// `fun` writes `residuals` values. Each count must be positive.
///
/// Use [`least_squares_with_jacobian`] for analytic derivatives or a
/// [sparsity pattern](super::JacobianSparsity). Use [`least_squares_with_loss`]
/// to supply a loss and its derivatives.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] for inconsistent dimensions, invalid bounds,
/// an infeasible starting point or nonfinite initial residuals. Tolerances,
/// `f_scale`, `diff_step` and variable sizes must be positive and finite.
/// A nonlinear loss also requires a positive finite `f_scale` squared.
///
/// LSMR requires finite, nonnegative settings and a positive iteration limit.
/// [`LeastSquaresMethod::Lm`] requires unbounded variables, linear loss,
/// at least as many residuals as variables and tolerances at or above machine epsilon.
///
/// Returns [`DspError::Kernel`] for a nonfinite cost, gradient or derivative,
/// a failed decomposition or a failed step.
pub fn least_squares<F>(
    fun: F,
    residuals: usize,
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    options: &LeastSquaresOptions,
) -> crate::Result<LeastSquaresFit>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let source = JacobianSource::FiniteDifference;
    least_squares_with_jacobian(fun, source, residuals, x0, (lower, upper), options)
}

/// Runs [`least_squares`] with the derivatives supplied by `jacobian`.
///
/// `bounds` holds the lower and the upper bounds.
///
/// # Errors
///
/// Returns the errors of [`least_squares`]. A sparsity pattern must match the
/// Jacobian dimensions and requires `trf` or `dogbox` with [`TrustRegionSolver::Auto`]
/// or [`TrustRegionSolver::Lsmr`].
pub fn least_squares_with_jacobian<F>(
    fun: F,
    jacobian: JacobianSource<'_>,
    residuals: usize,
    x0: &[f64],
    (lower, upper): (&[f64], &[f64]),
    options: &LeastSquaresOptions,
) -> crate::Result<LeastSquaresFit>
where
    F: FnMut(&[f64], &mut [f64]),
{
    fit(fun, jacobian, residuals, x0, (lower, upper), options, None)
}

/// Fits a model with a custom loss for each residual.
///
/// # Loss function
///
/// For residual `r` at zero-based index `i`, the solver calls `loss(i, z)`
/// with `z = (r / f_scale)^2`. Return the loss and its first two derivatives
/// with respect to `z`, in that order. The cost is half the sum of the
/// losses times `f_scale^2`. Leave `options.loss` at [`RobustLoss::Linear`].
///
/// # Errors
///
/// Returns the errors of [`least_squares_with_jacobian`]. Returns
/// [`DspError::Invalid`] for Levenberg-Marquardt, a second loss in `options`,
/// a nonfinite loss or derivative, or a squared loss scale outside the positive finite range.
///
/// # Examples
///
/// The second observation carries three times the weight of the first.
///
/// ```
/// use dsplib_stats::least_squares::{JacobianSource, least_squares_with_loss};
///
/// let fit = least_squares_with_loss(
///     |x, r| r.copy_from_slice(&[x[0], x[0] - 4.0]),
///     JacobianSource::FiniteDifference,
///     |i, z| {
///         let weight = [1.0, 3.0][i];
///         [weight * z, weight, 0.0]
///     },
///     2, &[0.0], (&[-10.0], &[10.0]), &Default::default(),
/// )?;
/// assert!((fit.x[0] - 3.0).abs() < 1e-8);
/// # Ok::<(), dsplib_stats::DspError>(())
/// ```
pub fn least_squares_with_loss<F, L>(
    fun: F,
    jacobian: JacobianSource<'_>,
    loss: L,
    residuals: usize,
    x0: &[f64],
    bounds: (&[f64], &[f64]),
    options: &LeastSquaresOptions,
) -> crate::Result<LeastSquaresFit>
where
    F: FnMut(&[f64], &mut [f64]),
    L: Fn(usize, f64) -> [f64; 3],
{
    if options.method == LeastSquaresMethod::Lm || options.loss != RobustLoss::Linear {
        return Err(invalid(
            "a custom loss requires trf or dogbox and no other loss",
        ));
    }
    fit(fun, jacobian, residuals, x0, bounds, options, Some(&loss))
}

fn fit<F>(
    fun: F,
    jacobian: JacobianSource<'_>,
    residuals: usize,
    x0: &[f64],
    (lower, upper): (&[f64], &[f64]),
    options: &LeastSquaresOptions,
    custom: Option<&dyn Fn(usize, f64) -> [f64; 3]>,
) -> crate::Result<LeastSquaresFit>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let n = x0.len();
    if lower.len() != n
        || upper.len() != n
        || lower.iter().zip(upper).any(|(low, high)| low >= high)
    {
        return Err(invalid("each lower bound must be under its upper bound"));
    }
    if !dsplib_core::all_finite(x0) || !in_bounds(x0, lower, upper) {
        return Err(invalid("the starting point is outside the bounds"));
    }
    let sparse = matches!(jacobian, JacobianSource::SparseFiniteDifference(_));
    if let JacobianSource::SparseFiniteDifference(pattern) = &jacobian {
        if options.method == LeastSquaresMethod::Lm || !pattern.matches(residuals, n) {
            return Err(invalid(
                "Jacobian sparsity requires trf or dogbox and a matching matrix shape",
            ));
        }
        if options.tr_solver == TrustRegionSolver::Exact {
            return Err(invalid(
                "a sparse Jacobian requires the auto or lsmr solver",
            ));
        }
    }
    let limit = isize::MAX as usize / size_of::<f64>();
    let bounded_trf = options.method == LeastSquaresMethod::Trf
        && lower.iter().chain(upper).any(|b| b.is_finite());
    let rows = if bounded_trf {
        residuals.saturating_add(n)
    } else {
        residuals
    };
    let dense_rows = if options.tr_solver == TrustRegionSolver::Lsmr {
        residuals
    } else {
        rows
    };
    if rows > limit || (!sparse && dense_rows.saturating_mul(n) > limit) {
        return Err(invalid("the Jacobian exceeds the address limit"));
    }
    let positive = |value: f64| value.is_finite() && value > 0.0;
    let sizes_fit = match &options.x_scale {
        VariableScale::Given(sizes) => {
            sizes.len() == x0.len() && sizes.iter().all(|size| positive(*size))
        }
        _ => true,
    };
    if ![options.ftol, options.xtol, options.gtol, options.f_scale]
        .into_iter()
        .chain(options.diff_step)
        .all(positive)
        || !sizes_fit
        || options.max_nfev == Some(0)
        || residuals == 0
        || x0.is_empty()
    {
        return Err(invalid(
            "the tolerances, scales and step must be positive and finite, one size per variable",
        ));
    }
    let lsmr = &options.tr_options;
    if options.method != LeastSquaresMethod::Lm
        && (sparse || options.tr_solver == TrustRegionSolver::Lsmr)
        && lsmr.maxiter == Some(0)
    {
        return Err(invalid("the LSMR iteration limit must be positive"));
    }
    if ![lsmr.damp, lsmr.atol, lsmr.btol, lsmr.conlim]
        .into_iter()
        .all(|value| value.is_finite() && value >= 0.0)
    {
        return Err(invalid("the LSMR settings must be finite and nonnegative"));
    }
    if options.method == LeastSquaresMethod::Lm {
        let free = lower.iter().all(|low| *low == f64::NEG_INFINITY)
            && upper.iter().all(|high| *high == f64::INFINITY);
        if !free || options.loss != RobustLoss::Linear || residuals < x0.len() {
            return Err(invalid(
                "the lm method takes no bounds, the linear loss only, and no fewer residuals than variables",
            ));
        }
        if [options.ftol, options.xtol, options.gtol]
            .into_iter()
            .any(|tolerance| tolerance < f64::EPSILON)
        {
            return Err(invalid(
                "the lm method needs every tolerance at machine epsilon or above",
            ));
        }
    }
    let scaled = custom.is_some() || options.loss != RobustLoss::Linear;
    if scaled && !positive(options.f_scale.powi(2)) {
        return Err(invalid(
            "the squared loss scale must be positive and finite",
        ));
    }
    let loss = scaled.then_some(Loss {
        kind: options.loss,
        custom,
        f_scale: options.f_scale,
    });
    let mut problem = Problem {
        fun,
        source: jacobian,
        m: residuals,
        lb: lower,
        ub: upper,
        scheme: options.jacobian,
        diff_step: options.diff_step,
    };
    match options.method {
        LeastSquaresMethod::Trf => trf(&mut problem, loss.as_ref(), x0, options),
        LeastSquaresMethod::Dogbox => dogbox::run(&mut problem, loss.as_ref(), x0, options),
        LeastSquaresMethod::Lm => lm::run(&mut problem, x0, options),
    }
    .map_err(|reason| {
        if reason.contains("bound")
            || reason.contains("start")
            || reason == super::loss::INVALID_LOSS
        {
            invalid(reason)
        } else {
            DspError::Kernel(reason.into())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::least_squares::dense::dot;

    /// SciPy's `least_squares` documentation example: Rosenbrock residuals from
    /// `[2, 2]` with `x[1] >= 1.5`. SciPy 1.17.1 with `jac='2-point'` ends at
    /// `[1.2243707490044007, 1.5]`, cost `0.025213093946805685`.
    #[test]
    fn the_bounded_rosenbrock_example_matches_reference() {
        let rosenbrock = |x: &[f64], out: &mut [f64]| {
            out[0] = 10.0 * (x[1] - x[0] * x[0]);
            out[1] = 1.0 - x[0];
        };
        let fit = least_squares(
            rosenbrock,
            2,
            &[2.0, 2.0],
            &[f64::NEG_INFINITY, 1.5],
            &[f64::INFINITY, f64::INFINITY],
            &LeastSquaresOptions {
                max_nfev: Some(200),
                ..LeastSquaresOptions::default()
            },
        )
        .unwrap();
        let x = fit.x;
        let mut residuals = [0.0; 2];
        rosenbrock(&x, &mut residuals);
        let cost = 0.5 * dot(&residuals, &residuals);
        assert!((x[0] - 1.224_370_749_004_400_7).abs() < 1e-7, "{x:?}");
        assert!((x[1] - 1.5).abs() < 1e-9, "{x:?}");
        assert!((cost - 0.025_213_093_946_805_685).abs() < 1e-12, "{cost}");
    }

    #[test]
    fn a_start_outside_the_bounds_is_rejected() {
        let error = least_squares(
            |x: &[f64], out: &mut [f64]| out[0] = x[0],
            1,
            &[3.0],
            &[0.0],
            &[1.0],
            &LeastSquaresOptions {
                max_nfev: Some(10),
                ..LeastSquaresOptions::default()
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("outside"), "{error}");
    }
}
