// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Non-negative matrix factorization (NMF) by coordinate descent or multiplicative
//! updates, with L1 and L2 penalties. The behavior follows scikit-learn's `NMF`.

mod sparse;

pub use sparse::NmfCsr;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};
use serde::{Deserialize, Serialize};

use crate::pca::PowerIterationNormalizer;
use crate::pca::solvers::{RandomizedSvd, randomized_triplets, triplets_with_products};
use crate::{DspError, Result};
use dsplib_core::invalid;
use dsplib_utils::random::MersenneTwister;

/// The lower bound of divisors: the machine epsilon of 32-bit floats.
const EPSILON: f64 = f32::EPSILON as f64;

/// How the factors start.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NmfInit {
    /// Uses [`Self::Nndsvda`] when the component count fits both dimensions of the data matrix.
    /// Otherwise it uses [`Self::Random`].
    #[default]
    Auto,
    /// Absolute Gaussian draws scaled by `sqrt(mean(X) / n_components)`.
    Random,
    /// Nonnegative double singular value decomposition (Boutsidis and Gallopoulos 2008).
    Nndsvd,
    /// [`Self::Nndsvd`] with its zeros set to the mean of the data.
    Nndsvda,
    /// [`Self::Nndsvd`] with its zeros set to small absolute Gaussian draws.
    Nndsvdar,
    /// The factors that the caller supplies.
    Custom {
        /// Row-major `W` with `n_components` values per sample.
        w: Vec<f64>,
        /// Row-major `H` with `n_features` values per component.
        h: Vec<f64>,
    },
}

/// The algorithm that updates the factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NmfSolver {
    /// Cyclic coordinate descent (Cichocki and Phan 2009). It takes only the Frobenius loss.
    #[default]
    CoordinateDescent,
    /// Multiplicative updates (Lee and Seung 2001, Fevotte and Idier 2011).
    MultiplicativeUpdate,
}

/// The beta divergence between the data and `W H`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BetaLoss {
    /// Beta 2: half the squared Frobenius norm.
    #[default]
    Frobenius,
    /// Beta 1: the generalized Kullback-Leibler divergence.
    KullbackLeibler,
    /// Beta 0: the Itakura-Saito divergence.
    ItakuraSaito,
    /// Any other beta.
    Beta(f64),
}

impl BetaLoss {
    /// The beta of this loss.
    #[must_use]
    pub fn beta(self) -> f64 {
        match self {
            Self::Frobenius => 2.0,
            Self::KullbackLeibler => 1.0,
            Self::ItakuraSaito => 0.0,
            Self::Beta(beta) => beta,
        }
    }
}

/// Settings of a factorization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NmfOptions {
    /// The component count. `None` takes the row count of a custom `H`, else the
    /// feature count.
    #[serde(default)]
    pub n_components: Option<usize>,
    /// How the factors start.
    #[serde(default)]
    pub init: NmfInit,
    /// The solver.
    #[serde(default)]
    pub solver: NmfSolver,
    /// The loss. Coordinate descent takes only the Frobenius loss.
    #[serde(default)]
    pub beta_loss: BetaLoss,
    /// The stopping tolerance. The default is `1e-4`.
    #[serde(default = "default_tol")]
    pub tol: f64,
    /// The iteration limit. The default is 200.
    #[serde(default = "default_max_iter")]
    pub max_iter: usize,
    /// The [`MersenneTwister`] seed for the random starts and the shuffled order.
    #[serde(default)]
    pub random_state: u32,
    /// The penalty weight of `W`.
    #[serde(default)]
    pub alpha_w: f64,
    /// The penalty weight of `H`. `None` uses `alpha_w`.
    #[serde(default)]
    pub alpha_h: Option<f64>,
    /// The L1 share of the penalties, from 0 to 1.
    #[serde(default)]
    pub l1_ratio: f64,
    /// Whether coordinate descent visits the components in a random order.
    #[serde(default)]
    pub shuffle: bool,
}

fn default_tol() -> f64 {
    1e-4
}

fn default_max_iter() -> usize {
    200
}

impl Default for NmfOptions {
    fn default() -> Self {
        Self {
            n_components: None,
            init: NmfInit::Auto,
            solver: NmfSolver::CoordinateDescent,
            beta_loss: BetaLoss::Frobenius,
            tol: default_tol(),
            max_iter: default_max_iter(),
            random_state: 0,
            alpha_w: 0.0,
            alpha_h: None,
            l1_ratio: 0.0,
            shuffle: false,
        }
    }
}

/// A fitted non-negative matrix factorization. Matches scikit-learn's `NMF`.
#[derive(Debug, Clone, PartialEq)]
pub struct Nmf {
    /// The number of features.
    pub n_features: usize,
    /// The number of components.
    pub n_components: usize,
    /// The components `H`, row-major with `n_features` values per component.
    pub components: Vec<f64>,
    /// The square root of twice the beta divergence between the data and `W H`.
    pub reconstruction_err: f64,
    /// The number of iterations run.
    pub n_iter: usize,
    /// Whether the fit met `tol`. It is false when `max_iter` stopped the fit first.
    pub converged: bool,
    /// The settings of the fit. [`Nmf::transform`] solves with them.
    pub options: NmfOptions,
}

/// The result of [`Nmf::transform`].
#[derive(Debug, Clone, PartialEq)]
pub struct NmfTransform {
    /// `W`, row-major with `n_components` values per sample.
    pub w: Vec<f64>,
    /// The number of iterations run.
    pub n_iter: usize,
    /// Whether the solution met `tol`. It is false when `max_iter` stopped the solver first.
    pub converged: bool,
}

/// The L1 and L2 penalty weights, scaled by the data size.
#[derive(Debug, Clone, Copy)]
struct Penalties {
    l1_w: f64,
    l1_h: f64,
    l2_w: f64,
    l2_h: f64,
}

/// A row-major matrix view.
fn view(values: &[f64], rows: usize, cols: usize) -> MatRef<'_, f64> {
    MatRef::from_row_major_slice(values, rows, cols)
}

/// `left * right` as a row-major matrix, on the calling thread.
fn product(left: MatRef<'_, f64>, right: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Mat::<f64>::zeros(left.nrows(), right.ncols());
    matmul(out.as_mut(), Accum::Replace, left, right, 1.0, Par::Seq);
    let (rows, cols) = (out.nrows(), out.ncols());
    let mut values = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            values.push(out[(row, col)]);
        }
    }
    values
}

fn transpose(values: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; values.len()];
    for row in 0..rows {
        for col in 0..cols {
            out[col * rows + row] = values[row * cols + col];
        }
    }
    out
}

/// `x` raised to `exponent`, with exact cases for -1, 0, 0.5, 1 and 2.
fn power_with_exact_cases(x: f64, exponent: f64) -> f64 {
    if exponent == 2.0 {
        x * x
    } else if exponent == -1.0 {
        1.0 / x
    } else if exponent == 0.5 {
        x.sqrt()
    } else if exponent == 1.0 {
        x
    } else if exponent == 0.0 {
        1.0
    } else {
        x.powf(exponent)
    }
}

#[derive(Debug, Clone, Copy)]
enum Input<'a> {
    Dense(&'a [f64]),
    Sparse(NmfCsr<'a>),
}

impl Input<'_> {
    fn values(&self) -> &[f64] {
        match self {
            Self::Dense(values) => values,
            Self::Sparse(matrix) => matrix.values,
        }
    }

    fn mean(self) -> f64 {
        let values = self.values();
        let count = match self {
            Self::Dense(_) => values.len(),
            Self::Sparse(matrix) => matrix.n_samples * matrix.n_features,
        };
        values.iter().sum::<f64>() / count as f64
    }

    fn has_zero(self) -> bool {
        matches!(self, Self::Sparse(m) if m.values.len() < m.n_samples * m.n_features)
            || self.values().contains(&0.0)
    }
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// Returns the starting `W` and `H` for every start except [`NmfInit::Custom`].
fn initialize(
    x: Input<'_>,
    n_samples: usize,
    n_features: usize,
    k: usize,
    init: &NmfInit,
    random_state: u32,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let fits = k <= n_samples.min(n_features);
    let init = match init {
        NmfInit::Auto if fits => &NmfInit::Nndsvda,
        NmfInit::Auto => &NmfInit::Random,
        other => other,
    };
    if !fits && *init != NmfInit::Random {
        return Err(invalid(
            "the nndsvd starts need n_components at most min(n_samples, n_features)",
        ));
    }
    if *init == NmfInit::Random {
        let average = (x.mean() / k as f64).sqrt();
        let mut state = MersenneTwister::new(random_state);
        let h: Vec<f64> = (0..k * n_features)
            .map(|_| (average * state.standard_normal()).abs())
            .collect();
        let w: Vec<f64> = (0..n_samples * k)
            .map(|_| (average * state.standard_normal()).abs())
            .collect();
        return Ok((w, h));
    }
    let settings = RandomizedSvd {
        n_oversamples: 10,
        iterated_power: None,
        normalizer: PowerIterationNormalizer::Auto,
        random_state,
    };
    let (u, s, vt) = match x {
        Input::Dense(values) => randomized_triplets(values, n_samples, n_features, k, settings)?,
        Input::Sparse(matrix) => {
            check_array(n_samples.max(n_features), k + settings.n_oversamples)?;
            triplets_with_products(
                n_samples,
                n_features,
                k,
                settings,
                |transpose, right, cols| {
                    matrix.times(transpose, view(right, right.len() / cols, cols))
                },
            )?
        }
    };
    let mut w = vec![0.0; n_samples * k];
    let mut h = vec![0.0; k * n_features];
    for component in 0..k {
        let column: Vec<f64> = (0..n_samples).map(|row| u[row * k + component]).collect();
        let row = &vt[component * n_features..(component + 1) * n_features];
        let (left, right, scale) = if component == 0 {
            // The leading pair is non-negative up to its sign.
            let left: Vec<f64> = column.iter().map(|value| value.abs()).collect();
            let right: Vec<f64> = row.iter().map(|value| value.abs()).collect();
            (left, right, s[0].sqrt())
        } else {
            let positive = |values: &[f64]| -> Vec<f64> {
                values.iter().map(|value| value.max(0.0)).collect()
            };
            let negative = |values: &[f64]| -> Vec<f64> {
                values.iter().map(|value| value.min(0.0).abs()).collect()
            };
            let (x_p, y_p) = (positive(&column), positive(row));
            let (x_n, y_n) = (negative(&column), negative(row));
            let (x_p_norm, y_p_norm) = (norm(&x_p), norm(&y_p));
            let (x_n_norm, y_n_norm) = (norm(&x_n), norm(&y_n));
            let (m_p, m_n) = (x_p_norm * y_p_norm, x_n_norm * y_n_norm);
            if m_p == 0.0 && m_n == 0.0 {
                // A null direction has no nonnegative pair to normalize.
                continue;
            }
            let (left, right, sigma) = if m_p > m_n {
                let left = x_p.iter().map(|value| value / x_p_norm).collect();
                let right = y_p.iter().map(|value| value / y_p_norm).collect();
                (left, right, m_p)
            } else {
                let left = x_n.iter().map(|value| value / x_n_norm).collect();
                let right = y_n.iter().map(|value| value / y_n_norm).collect();
                (left, right, m_n)
            };
            (left, right, (s[component] * sigma).sqrt())
        };
        for (row_index, value) in left.iter().enumerate() {
            w[row_index * k + component] = scale * value;
        }
        for (col, value) in right.iter().enumerate() {
            h[component * n_features + col] = scale * value;
        }
    }
    const TRUNCATE: f64 = 1e-6;
    for value in w.iter_mut().chain(h.iter_mut()) {
        if *value < TRUNCATE {
            *value = 0.0;
        }
    }
    match init {
        NmfInit::Nndsvda => {
            let average = x.mean();
            for value in w.iter_mut().chain(h.iter_mut()) {
                if *value == 0.0 {
                    *value = average;
                }
            }
        }
        NmfInit::Nndsvdar => {
            let average = x.mean();
            let mut state = MersenneTwister::new(random_state);
            // Replace zeros with random draws in row order, first in W and then in H.
            for value in w.iter_mut().chain(h.iter_mut()) {
                if *value == 0.0 {
                    *value = (average * state.standard_normal() / 100.0).abs();
                }
            }
        }
        _ => {}
    }
    Ok((w, h))
}

/// Runs one pass of coordinate descent over `w`. Returns the projected gradient size.
fn update_coordinate_descent(
    mut xht: Vec<f64>,
    w: &mut [f64],
    ht: MatRef<'_, f64>,
    l1: f64,
    l2: f64,
    order: Option<&mut MersenneTwister>,
) -> f64 {
    let k = ht.ncols();
    let rows = w.len() / k;
    let mut hht = product(ht.transpose(), ht);
    if l2 != 0.0 {
        for component in 0..k {
            hht[component * k + component] += l2;
        }
    }
    if l1 != 0.0 {
        xht.iter_mut().for_each(|value| *value -= l1);
    }
    let permutation = match order {
        Some(state) => state.permutation(k),
        None => (0..k).collect(),
    };
    let mut violation = 0.0;
    for &t in &permutation {
        for i in 0..rows {
            let mut grad = -xht[i * k + t];
            for r in 0..k {
                grad += hht[t * k + r] * w[i * k + r];
            }
            let projected = if w[i * k + t] == 0.0 {
                grad.min(0.0)
            } else {
                grad
            };
            violation += projected.abs();
            let hess = hht[t * k + t];
            if hess != 0.0 {
                w[i * k + t] = (w[i * k + t] - grad / hess).max(0.0);
            }
        }
    }
    violation
}

/// The data matrix and the component count of one fit.
#[derive(Debug, Clone, Copy)]
struct Problem<'a> {
    x: Input<'a>,
    n_samples: usize,
    n_features: usize,
    k: usize,
}

impl Problem<'_> {
    fn times(&self, transpose: bool, right: MatRef<'_, f64>) -> Vec<f64> {
        match self.x {
            Input::Dense(values) => {
                let x = view(values, self.n_samples, self.n_features);
                product(if transpose { x.transpose() } else { x }, right)
            }
            Input::Sparse(matrix) => matrix.times(transpose, right),
        }
    }

    fn w<'w>(&self, w: &'w [f64]) -> MatRef<'w, f64> {
        view(w, self.n_samples, self.k)
    }

    fn h<'h>(&self, h: &'h [f64]) -> MatRef<'h, f64> {
        view(h, self.k, self.n_features)
    }
}

/// Runs coordinate descent until it converges or reaches `max_iter`. Returns the
/// iteration count and whether it converged.
fn fit_coordinate_descent(
    problem: Problem<'_>,
    w: &mut [f64],
    h: &mut Vec<f64>,
    options: &NmfOptions,
    penalties: Penalties,
    update_h: bool,
) -> (usize, bool) {
    let (n_features, k) = (problem.n_features, problem.k);
    let mut ht = transpose(h, k, n_features);
    let mut state = MersenneTwister::new(options.random_state);
    let mut violation_init = 0.0;
    let (mut n_iter, mut converged) = (0, false);
    for iteration in 1..=options.max_iter {
        n_iter = iteration;
        let order = options.shuffle.then_some(&mut state);
        let right = view(&ht, n_features, k);
        let mut violation = update_coordinate_descent(
            problem.times(false, right),
            w,
            right,
            penalties.l1_w,
            penalties.l2_w,
            order,
        );
        if update_h {
            let order = options.shuffle.then_some(&mut state);
            violation += update_coordinate_descent(
                problem.times(true, problem.w(w)),
                &mut ht,
                problem.w(w),
                penalties.l1_h,
                penalties.l2_h,
                order,
            );
        }
        if iteration == 1 {
            violation_init = violation;
        }
        if violation_init == 0.0 || violation / violation_init <= options.tol {
            converged = true;
            break;
        }
    }
    *h = transpose(&ht, n_features, k);
    (n_iter, converged)
}

/// Projects the weighted data and fit onto the other factor. At beta one
/// the caller computes the denominator from factor sums.
fn bounded_products(
    problem: Problem<'_>,
    w: &[f64],
    h: &[f64],
    beta: f64,
    update_h: bool,
) -> (Vec<f64>, Vec<f64>) {
    if let Input::Sparse(matrix) = problem.x {
        return matrix.products(w, h, beta, update_h);
    }
    let wh = product(problem.w(w), problem.h(h));
    let mut weighted = wh.clone();
    let mut raised = wh;
    if beta - 1.0 < 0.0 {
        raised
            .iter_mut()
            .for_each(|value| *value = value.max(EPSILON));
    }
    if beta - 2.0 < 0.0 {
        weighted
            .iter_mut()
            .for_each(|value| *value = value.max(EPSILON));
    }
    for (value, x) in weighted.iter_mut().zip(problem.x.values()) {
        *value = if beta == 1.0 {
            x / *value
        } else if beta == 0.0 {
            let reciprocal = 1.0 / *value;
            reciprocal * reciprocal * x
        } else {
            power_with_exact_cases(*value, beta - 2.0) * x
        };
    }
    if beta != 1.0 {
        raised
            .iter_mut()
            .for_each(|value| *value = power_with_exact_cases(*value, beta - 1.0));
    }
    let project = |values: &[f64]| {
        let matrix = view(values, problem.n_samples, problem.n_features);
        if update_h {
            product(problem.w(w).transpose(), matrix)
        } else {
            product(matrix, problem.h(h).transpose())
        }
    };
    (
        project(&weighted),
        if beta == 1.0 {
            Vec::new()
        } else {
            project(&raised)
        },
    )
}

/// Adds the penalties, guards zeros and multiplies `factor` by the ratio.
fn multiply(
    factor: &mut [f64],
    numerator: &[f64],
    mut denominator: Vec<f64>,
    l1: f64,
    l2: f64,
    gamma: f64,
) {
    for ((slot, value), current) in denominator.iter_mut().zip(numerator).zip(factor.iter_mut()) {
        if l1 > 0.0 {
            *slot += l1;
        }
        if l2 > 0.0 {
            *slot += l2 * *current;
        }
        if *slot == 0.0 {
            *slot = EPSILON;
        }
        let mut delta = value / *slot;
        if gamma != 1.0 {
            delta = power_with_exact_cases(delta, gamma);
        }
        *current *= delta;
    }
}

/// Products of a fixed `H` that are kept between updates of `W`.
#[derive(Default)]
struct Kept {
    /// `X Hᵀ` under the Frobenius loss.
    xht: Option<Vec<f64>>,
    /// `H Hᵀ` under the Frobenius loss.
    hht: Option<Vec<f64>>,
    /// The row sums of `H` under the Kullback-Leibler loss.
    h_sums: Option<Vec<f64>>,
}

/// Updates `W` using cached products of fixed `H`. Under the Kullback-Leibler loss,
/// every iteration adds the L1 penalty to the cached sums again, as in scikit-learn.
fn update_w(
    problem: Problem<'_>,
    w: &mut [f64],
    h: &[f64],
    kept: &mut Kept,
    beta: f64,
    penalties: Penalties,
    gamma: f64,
) {
    let (n_samples, k) = (problem.n_samples, problem.k);
    let ht = problem.h(h).transpose();
    if beta == 2.0 {
        let xht = kept.xht.take().unwrap_or_else(|| problem.times(false, ht));
        let hht = kept.hht.take().unwrap_or_else(|| product(problem.h(h), ht));
        let denominator = product(problem.w(w), view(&hht, k, k));
        multiply(w, &xht, denominator, penalties.l1_w, penalties.l2_w, gamma);
        kept.xht = Some(xht);
        kept.hht = Some(hht);
        return;
    }
    let (numerator, denominator) = bounded_products(problem, w, h, beta, false);
    if beta != 1.0 {
        multiply(
            w,
            &numerator,
            denominator,
            penalties.l1_w,
            penalties.l2_w,
            gamma,
        );
        return;
    }
    let mut sums = kept.h_sums.take().unwrap_or_else(|| {
        h.chunks_exact(problem.n_features)
            .map(|row| row.iter().sum())
            .collect()
    });
    if penalties.l1_w > 0.0 {
        sums.iter_mut().for_each(|sum| *sum += penalties.l1_w);
    }
    if penalties.l2_w <= 0.0 {
        // Without an L2 penalty the cached sums are the denominators. Replace zeros in the cache.
        sums.iter_mut()
            .filter(|sum| **sum == 0.0)
            .for_each(|sum| *sum = EPSILON);
    }
    let denominator = (0..n_samples).flat_map(|_| sums.iter().copied()).collect();
    multiply(w, &numerator, denominator, 0.0, penalties.l2_w, gamma);
    kept.h_sums = Some(sums);
}

/// Runs one multiplicative update of `H`.
fn update_h(
    problem: Problem<'_>,
    w: &[f64],
    h: &mut [f64],
    beta: f64,
    penalties: Penalties,
    gamma: f64,
) {
    let (n_features, k) = (problem.n_features, problem.k);
    let wt = problem.w(w).transpose();
    let (numerator, denominator) = if beta == 2.0 {
        let wtw = product(wt, problem.w(w));
        (
            match problem.x {
                Input::Dense(values) => product(wt, view(values, problem.n_samples, n_features)),
                Input::Sparse(matrix) => {
                    transpose(&matrix.times(true, problem.w(w)), n_features, k)
                }
            },
            product(view(&wtw, k, k), problem.h(h)),
        )
    } else {
        let (numerator, raised) = bounded_products(problem, w, h, beta, true);
        let denominator = if beta == 1.0 {
            let mut sums = vec![0.0; k];
            for row in w.chunks_exact(k) {
                for (sum, value) in sums.iter_mut().zip(row) {
                    *sum += value;
                }
            }
            sums.iter()
                .flat_map(|&sum| {
                    let sum = if sum == 0.0 { 1.0 } else { sum };
                    std::iter::repeat_n(sum, n_features)
                })
                .collect()
        } else {
            raised
        };
        (numerator, denominator)
    };
    multiply(
        h,
        &numerator,
        denominator,
        penalties.l1_h,
        penalties.l2_h,
        gamma,
    );
}

/// The beta divergence between the data and `W H`. With `square_root`, it is the square
/// root of twice the divergence.
fn beta_divergence(
    problem: Problem<'_>,
    w: &[f64],
    h: &[f64],
    beta: f64,
    square_root: bool,
) -> f64 {
    let wh = match problem.x {
        Input::Dense(_) => product(problem.w(w), problem.h(h)),
        Input::Sparse(matrix) => {
            if beta == 2.0 {
                let error = matrix.frobenius_error(w, h);
                return if square_root {
                    error
                } else {
                    error * error / 2.0
                };
            }
            matrix.fitted_values(w, h)
        }
    };
    if beta == 2.0 {
        let half: f64 = problem
            .x
            .values()
            .iter()
            .zip(&wh)
            .map(|(x, fit)| (x - fit) * (x - fit))
            .sum::<f64>()
            / 2.0;
        return if square_root {
            (half * 2.0).sqrt()
        } else {
            half
        };
    }
    let pairs: Vec<(f64, f64)> = problem
        .x
        .values()
        .iter()
        .zip(&wh)
        .filter(|(x, _)| **x > EPSILON)
        .map(|(&x, &fit)| (x, fit.max(EPSILON)))
        .collect();
    let mut result = if beta == 1.0 {
        let mut w_sums = vec![0.0; problem.k];
        for row in w.chunks_exact(problem.k) {
            for (sum, value) in w_sums.iter_mut().zip(row) {
                *sum += value;
            }
        }
        let sum_wh: f64 = h
            .chunks_exact(problem.n_features)
            .zip(&w_sums)
            .map(|(row, w_sum)| w_sum * row.iter().sum::<f64>())
            .sum();
        let log_ratio: f64 = pairs.iter().map(|(x, fit)| x * (x / fit).ln()).sum();
        let x_sum: f64 = pairs.iter().map(|(x, _)| x).sum();
        log_ratio + (sum_wh - x_sum)
    } else if beta == 0.0 {
        let ratio: f64 = pairs.iter().map(|(x, fit)| x / fit).sum();
        let logs: f64 = pairs.iter().map(|(x, fit)| (x / fit).ln()).sum();
        ratio - (problem.n_samples * problem.n_features) as f64 - logs
    } else {
        let sum_wh_beta: f64 = match problem.x {
            Input::Dense(_) => wh
                .iter()
                .map(|value| power_with_exact_cases(*value, beta))
                .sum(),
            Input::Sparse(matrix) => matrix.sum_powers(w, h, beta),
        };
        let sum_x_wh: f64 = pairs
            .iter()
            .map(|(x, fit)| x * power_with_exact_cases(*fit, beta - 1.0))
            .sum();
        let x_beta: f64 = pairs
            .iter()
            .map(|(x, _)| power_with_exact_cases(*x, beta))
            .sum();
        let mut result = x_beta - beta * sum_x_wh;
        result += sum_wh_beta * (beta - 1.0);
        result / (beta * (beta - 1.0))
    };
    if square_root {
        result = result.max(0.0);
        (2.0 * result).sqrt()
    } else {
        result
    }
}

/// Runs multiplicative updates until they converge or reach `max_iter`. Returns the
/// iteration count and whether they converged.
fn fit_multiplicative_update(
    problem: Problem<'_>,
    w: &mut [f64],
    h: &mut [f64],
    options: &NmfOptions,
    penalties: Penalties,
    update: bool,
) -> (usize, bool) {
    let beta = options.beta_loss.beta();
    let gamma = if beta < 1.0 {
        1.0 / (2.0 - beta)
    } else if beta > 2.0 {
        1.0 / (beta - 1.0)
    } else {
        1.0
    };
    let error_at_init = beta_divergence(problem, w, h, beta, true);
    let mut previous_error = error_at_init;
    let (mut n_iter, mut converged) = (0, false);
    let mut kept = Kept::default();
    for iteration in 1..=options.max_iter {
        n_iter = iteration;
        update_w(problem, w, h, &mut kept, beta, penalties, gamma);
        if beta < 1.0 {
            w.iter_mut()
                .filter(|value| **value < f64::EPSILON)
                .for_each(|value| *value = 0.0);
        }
        if update {
            kept = Kept::default();
            update_h(problem, w, h, beta, penalties, gamma);
            if beta <= 1.0 {
                h.iter_mut()
                    .filter(|value| **value < f64::EPSILON)
                    .for_each(|value| *value = 0.0);
            }
        }
        if options.tol > 0.0 && iteration % 10 == 0 {
            let error = beta_divergence(problem, w, h, beta, true);
            if (previous_error - error) / error_at_init < options.tol {
                converged = true;
                break;
            }
            previous_error = error;
        }
    }
    (n_iter, converged)
}

fn check_data(x: &[f64], n_samples: usize, n_features: usize) -> Result<()> {
    if n_samples == 0 || n_features == 0 || n_samples.checked_mul(n_features) != Some(x.len()) {
        return Err(invalid(
            "the data must hold n_samples rows of n_features values",
        ));
    }
    check_values(x)
}

fn check_values(x: &[f64]) -> Result<()> {
    if x.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("NMF input"));
    }
    if x.iter().any(|value| *value < 0.0) {
        return Err(invalid("NMF takes non-negative data"));
    }
    Ok(())
}

fn check_options(options: &NmfOptions, x: Input<'_>) -> Result<()> {
    let alpha_h = options.alpha_h.unwrap_or(options.alpha_w);
    let beta = options.beta_loss.beta();
    if !(options.tol >= 0.0 && options.tol.is_finite()) || options.max_iter == 0 {
        return Err(invalid(
            "NMF needs a finite tol of at least 0 and max_iter of at least 1",
        ));
    }
    if !(options.alpha_w >= 0.0
        && alpha_h >= 0.0
        && options.alpha_w.is_finite()
        && alpha_h.is_finite())
    {
        return Err(invalid(
            "the NMF penalty weights must be finite and at least 0",
        ));
    }
    if !(0.0..=1.0).contains(&options.l1_ratio) {
        return Err(invalid("l1_ratio must lie from 0 to 1"));
    }
    if !beta.is_finite() {
        return Err(invalid("beta_loss must be finite"));
    }
    if options.solver == NmfSolver::CoordinateDescent && beta != 2.0 {
        return Err(invalid("coordinate descent takes only the Frobenius loss"));
    }
    if beta <= 0.0 && x.has_zero() {
        return Err(invalid(
            "a beta_loss at or below 0 needs data without zeros",
        ));
    }
    Ok(())
}

fn penalties(options: &NmfOptions, n_samples: usize, n_features: usize) -> Penalties {
    let alpha_w = options.alpha_w;
    let alpha_h = options.alpha_h.unwrap_or(alpha_w);
    let (samples, features) = (n_samples as f64, n_features as f64);
    Penalties {
        l1_w: features * alpha_w * options.l1_ratio,
        l1_h: samples * alpha_h * options.l1_ratio,
        l2_w: features * alpha_w * (1.0 - options.l1_ratio),
        l2_h: samples * alpha_h * (1.0 - options.l1_ratio),
    }
}

fn solve(
    problem: Problem<'_>,
    w: &mut [f64],
    h: &mut Vec<f64>,
    options: &NmfOptions,
    update: bool,
) -> (usize, bool) {
    let penalties = penalties(options, problem.n_samples, problem.n_features);
    match options.solver {
        NmfSolver::CoordinateDescent => {
            fit_coordinate_descent(problem, w, h, options, penalties, update)
        }
        NmfSolver::MultiplicativeUpdate => {
            fit_multiplicative_update(problem, w, h, options, penalties, update)
        }
    }
}

fn check_array(rows: usize, cols: usize) -> Result<()> {
    if rows
        .checked_mul(cols)
        .is_none_or(|len| len > isize::MAX as usize / size_of::<f64>())
    {
        return Err(invalid("the NMF work array is too large"));
    }
    Ok(())
}

fn check_start(values: &[f64], length: usize, which: &str) -> Result<()> {
    if values.len() != length {
        return Err(invalid(format!("the custom {which} has the wrong shape")));
    }
    if values
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(invalid(format!(
            "the custom {which} must be finite and non-negative"
        )));
    }
    if values.iter().all(|value| *value == 0.0) {
        return Err(invalid(format!("the custom {which} is all zeros")));
    }
    Ok(())
}

impl Nmf {
    /// Fits the factors of row-major data with `n_features` values per sample. Returns
    /// the model and `W`, row-major with `n_components` values per sample. Check
    /// [`Nmf::converged`] before using them.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] in these cases:
    ///
    /// - the data or a custom start has the wrong shape or a negative value
    /// - a custom start holds a non-finite value or only zeros
    /// - `n_components` is zero, or too large for a start by singular value decomposition
    /// - `tol`, `max_iter`, `l1_ratio`, a penalty weight or beta is out of range
    /// - coordinate descent has a loss other than Frobenius
    /// - beta is at or below 0 and the data hold a zero
    ///
    /// Returns [`DspError::NonFinite`] for non-finite data.
    /// Returns [`DspError::Kernel`] when the decomposition of a start fails.
    ///
    /// # Examples
    ///
    /// Three observations have the same ratio of power in two bands. A single component
    /// describes their common shape. Each observation gets one weight.
    ///
    /// ```
    /// use dsplib_decomposition::{Nmf, NmfInit, NmfOptions};
    ///
    /// let power = [1.0, 2.0, 2.0, 4.0, 3.0, 6.0];
    /// let options = NmfOptions {
    ///     n_components: Some(1),
    ///     init: NmfInit::Random,
    ///     ..NmfOptions::default()
    /// };
    /// let (model, weights) = Nmf::fit_transform(&power, 3, 2, &options)?;
    /// assert!(model.converged);
    /// assert_eq!(model.components.len(), 2);
    /// assert_eq!(weights.len(), 3);
    /// let restored = model.inverse_transform(&weights)?;
    /// assert!(restored.iter().zip(power).all(|(x, y)| (x - y).abs() < 1e-8));
    /// # Ok::<(), dsplib_decomposition::DspError>(())
    /// ```
    pub fn fit_transform(
        x: &[f64],
        n_samples: usize,
        n_features: usize,
        options: &NmfOptions,
    ) -> Result<(Self, Vec<f64>)> {
        check_data(x, n_samples, n_features)?;
        Self::fit_input(Input::Dense(x), n_samples, n_features, options)
    }

    /// Fits compressed sparse rows. Missing entries are zeros. Both factors
    /// are dense, so set `n_components` to limit their size.
    ///
    /// # Method
    ///
    /// Frobenius and Kullback-Leibler updates visit stored entries. Other beta
    /// losses also evaluate the fit at implicit zeros, one entry at a time.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::fit_transform`]. A beta at or below zero
    /// rejects implicit zeros as well as stored zeros.
    pub fn fit_transform_csr(x: NmfCsr<'_>, options: &NmfOptions) -> Result<(Self, Vec<f64>)> {
        Self::fit_input(Input::Sparse(x), x.n_samples, x.n_features, options)
    }

    fn fit_input(
        x: Input<'_>,
        n_samples: usize,
        n_features: usize,
        options: &NmfOptions,
    ) -> Result<(Self, Vec<f64>)> {
        check_options(options, x)?;
        let k = options.n_components.unwrap_or_else(|| match &options.init {
            NmfInit::Custom { h, .. } => h.len() / n_features,
            _ => n_features,
        });
        if k == 0 {
            return Err(invalid("n_components must be at least 1"));
        }
        check_array(n_samples.max(n_features).max(k), k)?;
        let (mut w, mut h) = match &options.init {
            NmfInit::Custom { w, h } => {
                if h.len() % n_features != 0 {
                    return Err(invalid("the custom H has the wrong shape"));
                }
                check_start(h, k * n_features, "H")?;
                check_start(w, n_samples * k, "W")?;
                (w.clone(), h.clone())
            }
            init => initialize(x, n_samples, n_features, k, init, options.random_state)?,
        };
        let problem = Problem {
            x,
            n_samples,
            n_features,
            k,
        };
        let (n_iter, converged) = solve(problem, &mut w, &mut h, options, true);
        let reconstruction_err = beta_divergence(problem, &w, &h, options.beta_loss.beta(), true);
        let model = Self {
            n_features,
            n_components: k,
            components: h,
            reconstruction_err,
            n_iter,
            converged,
            options: options.clone(),
        };
        Ok((model, w))
    }

    /// Solves for `W` with the fitted components held fixed. The data are row-major.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] for a wrong shape, negative data or zeros
    /// under a beta at or below 0, and [`DspError::NonFinite`] for non-finite data.
    pub fn transform(&self, x: &[f64]) -> Result<NmfTransform> {
        let n_samples = x.len().checked_div(self.n_features).unwrap_or(0);
        check_data(x, n_samples, self.n_features)?;
        self.transform_input(Input::Dense(x), n_samples)
    }

    /// Solves for dense row-major weights with the fitted components held fixed.
    /// The original fit can use dense or sparse input.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::transform`], including a feature count
    /// that differs from the fitted model.
    pub fn transform_csr(&self, x: NmfCsr<'_>) -> Result<NmfTransform> {
        if x.n_features != self.n_features {
            return Err(invalid("the sparse input has a different feature count"));
        }
        self.transform_input(Input::Sparse(x), x.n_samples)
    }

    fn transform_input(&self, x: Input<'_>, n_samples: usize) -> Result<NmfTransform> {
        check_options(&self.options, x)?;
        let k = self.n_components;
        if k == 0 || k.checked_mul(self.n_features) != Some(self.components.len()) {
            return Err(invalid("the NMF components have the wrong shape"));
        }
        check_array(n_samples.max(k), k)?;
        let start = match self.options.solver {
            NmfSolver::CoordinateDescent => 0.0,
            NmfSolver::MultiplicativeUpdate => (x.mean() / k as f64).sqrt(),
        };
        let mut w = vec![start; n_samples * k];
        let mut h = self.components.clone();
        let problem = Problem {
            x,
            n_samples,
            n_features: self.n_features,
            k,
        };
        let (n_iter, converged) = solve(problem, &mut w, &mut h, &self.options, false);
        Ok(NmfTransform {
            w,
            n_iter,
            converged,
        })
    }

    /// Returns `W H`, row-major with `n_features` values per sample.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `w` is not whole rows of `n_components` values.
    pub fn inverse_transform(&self, w: &[f64]) -> Result<Vec<f64>> {
        let k = self.n_components;
        if w.is_empty() || !w.len().is_multiple_of(k) {
            return Err(invalid("W must hold rows of n_components values"));
        }
        Ok(product(
            view(w, w.len() / k, k),
            view(&self.components, k, self.n_features),
        ))
    }
}
