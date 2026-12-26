// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The graphical lasso, a covariance estimate with a sparse inverse. It follows
//! `graphical_lasso` of scikit-learn 1.8.0 (BSD-3-Clause).

use faer::{Mat, Side};
use serde::{Deserialize, Serialize};

use crate::Result;
use crate::covariance::precision_matrix::inverse;
use crate::covariance::{from_rows, to_rows};
use dsplib_core::invalid;

/// The settings of [`graphical_lasso`]. The defaults are those of scikit-learn.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
pub struct GraphicalLassoOptions {
    /// The sweeps stop when the absolute dual gap falls below this positive threshold.
    /// The default is `1e-4`.
    pub tolerance: f64,
    /// The tolerance of the lasso regression of each channel (1e-4).
    pub lasso_tolerance: f64,
    /// The maximum number of sweeps over the channels (100).
    pub max_iterations: usize,
}

impl Default for GraphicalLassoOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-4,
            lasso_tolerance: 1e-4,
            max_iterations: 100,
        }
    }
}

/// The result of [`graphical_lasso`]. Both matrices are row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphicalLasso {
    /// The covariance estimate, in the unit of the input.
    pub covariance: Vec<f64>,
    /// Its inverse, with zeros where two channels are independent given all others.
    pub precision: Vec<f64>,
    /// The number of sweeps.
    pub iterations: usize,
    /// The dual gap after the last sweep. The sweeps ran into `max_iterations` when its magnitude
    /// is not below `tolerance`.
    pub dual_gap: f64,
}

/// Estimates a covariance matrix whose inverse is sparse, from an empirical covariance matrix.
/// Matches scikit-learn's `graphical_lasso` with coordinate descent.
///
/// # Method
///
/// The estimate is the most likely precision matrix of Gaussian data, less a penalty on the size
/// of its entries. The penalty sets the entries that the data support weakly to zero:
///
/// ```text
/// P = argmin_X trace(S X) - log det X + alpha sum_(i != j) |X(i, j)|
/// ```
///
/// where:
///
/// * `S` is the empirical covariance matrix, in the unit of the data squared.
/// * `X` is a positive definite matrix, and `P` the estimate of the precision matrix, both in one
///   over the unit of `S`.
/// * `alpha` is the penalty, in the unit of `S`.
/// * `det` is the determinant. The diagonal of `X` has no penalty.
///
/// The sweeps solve one channel at a time. The regression of that channel on the others is a lasso
/// problem:
///
/// ```text
/// b = argmin_w w' W w / 2 - s' w + alpha sum_k |w_k|
/// ```
///
/// where:
///
/// * `W` is the present covariance estimate of the other channels, in the unit of `S`.
/// * `s` holds the empirical covariances of the channel with the others, in the unit of `S`.
/// * `w` holds regression coefficients, and `b` the solution, both without a unit when all
///   channels have the same unit.
///
/// Coordinate descent solves it one coefficient after another. `W b` is then the new covariance of
/// the channel with the others. The dual gap bounds how far the objective is from its minimum:
///
/// ```text
/// gap = trace(S P) - n + alpha sum_(i != j) |P(i, j)|
/// ```
///
/// where:
///
/// * `n` is the number of channels.
/// * `gap` has no unit.
///
/// # Special cases
///
/// * `alpha = 0` returns the input and its [`precision_matrix`](crate::precision_matrix), which
///   needs an invertible input.
/// * An `alpha` at least as large as every absolute off-diagonal covariance gives
///   diagonal matrices.
/// * With `alpha > 0` the input can be singular, as with fewer samples than channels.
/// * `alpha` compares with covariances, so channels of different scale need standardizing first.
/// * The covariance and the precision are inverses of each other only up to `tolerance`.
///
/// # Reference
///
/// Friedman, Hastie and Tibshirani (2008), "Sparse inverse covariance estimation with the graphical
/// lasso", Biostatistics 9(3), pp. 432-441.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) in these cases:
///
/// - The matrix is not `size` by `size`, finite and symmetric.
/// - It is not a covariance matrix, such as one with a variance of zero.
/// - `alpha` is negative or not finite, a tolerance is not positive, or `max_iterations` is zero.
/// - The estimate is not positive definite, as for an ill-conditioned input with a small `alpha`.
///
/// # Examples
///
/// ```
/// use dsplib_stats::covariance::{GraphicalLassoOptions, graphical_lasso};
///
/// // The third channel has only weak covariances.
/// let covariance = [1.0, 0.6, 0.05, 0.6, 1.0, 0.02, 0.05, 0.02, 1.0];
/// let options = GraphicalLassoOptions::default();
/// let estimate = graphical_lasso(&covariance, 3, 0.1, &options)?;
/// assert_eq!(estimate.precision[2], 0.0);
/// // The penalty lowers the first covariance by alpha.
/// assert!((estimate.covariance[1] - 0.5).abs() < 1e-3);
/// # Ok::<(), dsplib_stats::DspError>(())
/// ```
pub fn graphical_lasso(
    covariance: &[f64],
    size: usize,
    alpha: f64,
    options: &GraphicalLassoOptions,
) -> Result<GraphicalLasso> {
    if !(alpha >= 0.0 && alpha.is_finite()) {
        return Err(invalid(
            "the graphical lasso needs a penalty of zero or more",
        ));
    }
    if !(options.tolerance > 0.0 && options.lasso_tolerance > 0.0) || options.max_iterations == 0 {
        return Err(invalid(
            "the graphical lasso needs positive tolerances and an iteration",
        ));
    }
    let empirical = from_rows(covariance, size)?;
    if alpha == 0.0 {
        let precision = inverse(&empirical)?;
        return Ok(GraphicalLasso {
            covariance: covariance.to_vec(),
            dual_gap: dual_gap(&empirical, &precision, alpha),
            precision: to_rows(&precision),
            iterations: 0,
        });
    }
    // Shrink off-diagonal entries by 5% to obtain an invertible starting estimate.
    let mut estimate = Mat::from_fn(size, size, |r, c| {
        let shrink = if r == c { 1.0 } else { 0.95 };
        shrink * empirical[(r, c)]
    });
    let mut precision = inverse(&estimate)?;
    let (mut iterations, mut gap) = (0, f64::INFINITY);
    while iterations < options.max_iterations && gap.abs() >= options.tolerance {
        for channel in 0..size {
            let others: Vec<usize> = (0..size).filter(|&k| k != channel).collect();
            let among = Mat::from_fn(others.len(), others.len(), |r, c| {
                estimate[(others[r], others[c])]
            });
            let with: Vec<f64> = others.iter().map(|&k| empirical[(channel, k)]).collect();
            let scale = precision[(channel, channel)] + 1000.0 * f64::EPSILON;
            let start = others
                .iter()
                .map(|&k| -precision[(k, channel)] / scale)
                .collect();
            let (coefficients, fitted) = lasso(&among, &with, alpha, start, options);
            let explained: f64 = others
                .iter()
                .zip(&coefficients)
                .map(|(&k, b)| estimate[(k, channel)] * b)
                .sum();
            let own = 1.0 / (estimate[(channel, channel)] - explained);
            precision[(channel, channel)] = own;
            for ((&k, b), value) in others.iter().zip(&coefficients).zip(fitted) {
                precision[(k, channel)] = -own * b;
                precision[(channel, k)] = -own * b;
                estimate[(k, channel)] = value;
                estimate[(channel, k)] = value;
            }
        }
        iterations += 1;
        gap = dual_gap(&empirical, &precision, alpha);
        if !gap.is_finite() {
            break;
        }
    }
    if gap.is_finite() && precision.llt(Side::Lower).is_ok() {
        Ok(GraphicalLasso {
            covariance: to_rows(&estimate),
            precision: to_rows(&precision),
            iterations,
            dual_gap: gap,
        })
    } else {
        Err(invalid(
            "the covariance matrix is too ill-conditioned for this penalty of the graphical lasso",
        ))
    }
}

fn dual_gap(empirical: &Mat<f64>, precision: &Mat<f64>, alpha: f64) -> f64 {
    let size = empirical.nrows();
    let (mut trace, mut penalty) = (0.0, 0.0);
    for c in 0..size {
        for r in 0..size {
            trace += empirical[(r, c)] * precision[(r, c)];
            if r != c {
                penalty += precision[(r, c)].abs();
            }
        }
    }
    trace - size as f64 + alpha * penalty
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The lasso regression of [`graphical_lasso`] by coordinate descent from `b`, for the matrix
/// `among` and the vector `with`. Returns the coefficients `b` and `among b`.
fn lasso(
    among: &Mat<f64>,
    with: &[f64],
    alpha: f64,
    mut b: Vec<f64>,
    options: &GraphicalLassoOptions,
) -> (Vec<f64>, Vec<f64>) {
    let row = |k: usize| among.col_as_slice(k);
    let mut fitted: Vec<f64> = (0..b.len()).map(|k| dot(row(k), &b)).collect();
    let energy = dot(with, with);
    let limit = options.lasso_tolerance * energy;
    let first = lasso_gap(with, alpha, &b, &fitted, energy);
    // A singular matrix can give a negative gap at the start.
    if (0.0..=limit).contains(&first) {
        return (b, fitted);
    }
    for _ in 0..options.max_iterations.max(20) {
        let (mut largest, mut change) = (0.0_f64, 0.0_f64);
        for k in 0..b.len() {
            let own = among[(k, k)];
            let before = b[k];
            let target = with[k] - fitted[k] + before * own;
            b[k] = target.signum() * (target.abs() - alpha).max(0.0) / own;
            let step = b[k] - before;
            if step != 0.0 {
                for (value, entry) in fitted.iter_mut().zip(row(k)) {
                    *value += step * entry;
                }
            }
            change = change.max(step.abs());
            largest = largest.max(b[k].abs());
        }
        let settled = largest == 0.0 || change / largest <= options.lasso_tolerance;
        if settled && lasso_gap(with, alpha, &b, &fitted, energy) <= limit {
            break;
        }
    }
    let fitted = (0..b.len()).map(|k| dot(row(k), &b)).collect();
    (b, fitted)
}

/// The duality gap of the lasso regression, with `energy` the squared length of `with`.
fn lasso_gap(with: &[f64], alpha: f64, b: &[f64], fitted: &[f64], energy: f64) -> f64 {
    let largest = with
        .iter()
        .zip(fitted)
        .fold(0.0_f64, |most, (s, f)| most.max((s - f).abs()));
    let explained = dot(b, with);
    let residual = energy + dot(b, fitted) - 2.0 * explained;
    let scale = if largest > alpha {
        alpha / largest
    } else {
        1.0
    };
    let size: f64 = b.iter().map(|value| value.abs()).sum();
    0.5 * residual * (1.0 + scale * scale) + alpha * size - scale * (energy - explained)
}
