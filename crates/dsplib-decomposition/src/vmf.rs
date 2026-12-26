// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Fits soft and hard von Mises-Fisher mixtures on the unit sphere by expectation
//! maximization (Banerjee et al., 2005). The behavior follows spherecluster 0.1.7.

use std::cmp::Ordering;

use crate::{DspError, Result};
use dsplib_core::invalid;

/// The estimate of a concentration from a mean resultant length `r` in dimension `d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VmfConcentration {
    /// The closed form `r (d - r^2) / (1 - r^2)` of Banerjee et al. (2005). It is
    /// [`VMF_MAX_CONCENTRATION`] when `r` is within `1e-10` of one.
    #[default]
    Banerjee,
    /// The maximum likelihood estimate: the root of `A_d(kappa) = r`, with `A_d` from
    /// [`vmf_mean_resultant`]. It is infinite when `r >= 1`.
    Exact,
}

/// How the expectation step assigns samples to clusters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VmfPosterior {
    /// Posterior probabilities.
    #[default]
    Soft,
    /// One for the most probable cluster and zero elsewhere. The cluster weights enter the
    /// probability.
    Hard,
}

/// Settings of [`fit_vmf_mixture`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VmfMixtureOptions {
    /// Soft or hard assignment.
    pub posterior: VmfPosterior,
    /// The concentration estimate.
    pub concentration: VmfConcentration,
    /// Maximum number of iterations. The default is 300.
    pub max_iterations: usize,
    /// The fit stops when the squared change of the mean directions is at most this value.
    /// The default is `1e-6`.
    pub tolerance: f64,
    /// The concentration of every cluster in the first expectation step.
    /// The default is 1.
    pub initial_concentration: f64,
}

impl Default for VmfMixtureOptions {
    fn default() -> Self {
        Self {
            posterior: VmfPosterior::Soft,
            concentration: VmfConcentration::Banerjee,
            max_iterations: 300,
            tolerance: 1e-6,
            initial_concentration: 1.0,
        }
    }
}

/// A fitted mixture from [`fit_vmf_mixture`].
#[derive(Debug, Clone, PartialEq)]
pub struct VmfMixture {
    dimension: usize,
    means: Vec<f64>,
    concentrations: Vec<f64>,
    weights: Vec<f64>,
    posterior: Vec<f64>,
    iterations: usize,
    converged: bool,
}

impl VmfMixture {
    /// The number of values per sample.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// One unit-length mean direction per cluster, row-major.
    #[must_use]
    pub fn means(&self) -> &[f64] {
        &self.means
    }

    /// The concentration of each cluster.
    #[must_use]
    pub fn concentrations(&self) -> &[f64] {
        &self.concentrations
    }

    /// The mixing weight of each cluster. The weights sum to one.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The posteriors of the last expectation step, one row per sample.
    #[must_use]
    pub fn posterior(&self) -> &[f64] {
        &self.posterior
    }

    /// The most probable cluster of each sample. Ties go to the lower cluster.
    #[must_use]
    pub fn labels(&self) -> Vec<usize> {
        let k = self.weights.len();
        self.posterior.chunks_exact(k).map(first_max).collect()
    }

    /// The number of iterations run.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether the mean directions met the tolerance.
    #[must_use]
    pub fn converged(&self) -> bool {
        self.converged
    }
}

fn first_max(row: &[f64]) -> usize {
    let mut best = 0;
    for (c, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = c;
        }
    }
    best
}

/// The order from which the backward recurrence starts.
const DEBYE_ORDER: f64 = 200.0;

/// The largest concentration of the closed form. [`vmf_concentration`] returns it when the
/// mean resultant length is one.
pub const VMF_MAX_CONCENTRATION: f64 = 1e10;

/// The logarithm of `I_v(v z)` from the uniform asymptotic expansion with five terms.
fn debye_log_i(v: f64, x: f64) -> f64 {
    let z = x / v;
    let s = z.mul_add(z, 1.0).sqrt();
    let eta = s + (z / (1.0 + s)).ln();
    v * eta - 0.5 * (std::f64::consts::TAU * v).ln() - 0.5 * s.ln() + debye_series(v, x).ln()
}

/// The sum of the first five terms `u_k(p) / v^k` of the expansion.
fn debye_series(v: f64, x: f64) -> f64 {
    let z = x / v;
    let p = 1.0 / z.mul_add(z, 1.0).sqrt();
    let q = p * p;
    let u1 = p * (3.0 - 5.0 * q) / 24.0;
    let u2 = q * (81.0 + q * (-462.0 + q * 385.0)) / 1152.0;
    let u3 = p * q * (30375.0 + q * (-369_603.0 + q * (765_765.0 - q * 425_425.0))) / 414_720.0;
    let u4 = q
        * q
        * (4_465_125.0
            + q * (-94_121_676.0 + q * (349_922_430.0 + q * (-446_185_740.0 + q * 185_910_725.0))))
        / 39_813_120.0;
    1.0 + (u1 + (u2 + (u3 + u4 / v) / v) / v) / v
}

/// `ln I_{v+1}(x) - ln I_v(x)` from the expansion, with the large terms canceled analytically.
fn debye_log_ratio(v: f64, x: f64) -> f64 {
    let s0 = v.hypot(x);
    let s1 = (v + 1.0).hypot(x);
    // s1 - s0 without cancellation.
    let ds = (2.0 * v + 1.0) / (s0 + s1);
    let main = ds + (x / (v + 1.0 + s1)).ln() + v * (-(1.0 + ds) / (v + 1.0 + s1)).ln_1p();
    // The terms in ln v cancel. The terms in ln(1 + z^2) leave this one.
    let scale = -0.5 * (ds / s0).ln_1p();
    main + scale + (debye_series(v + 1.0, x) / debye_series(v, x)).ln()
}

/// Returns `ln I_v(x)` and `I_{v+1}(x) / I_v(x)`.
fn log_bessel_and_ratio(v: f64, x: f64) -> (f64, f64) {
    if !(v >= 0.0 && x >= 0.0 && v.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    if x.is_infinite() {
        return (f64::INFINITY, 1.0);
    }
    if x * x < 4.0 * (v + 1.0) * 1e-17 {
        // The first term of the power series (DLMF 10.25.2). The second is below rounding.
        let log = if x == 0.0 {
            if v == 0.0 { 0.0 } else { f64::NEG_INFINITY }
        } else {
            v * (0.5 * x).ln() - statrs::function::gamma::ln_gamma(v + 1.0)
        };
        return (log, 0.5 * x / (v + 1.0));
    }
    let steps = if v < DEBYE_ORDER {
        (DEBYE_ORDER - v).ceil()
    } else {
        0.0
    };
    let top = v + steps;
    let log_top = debye_log_i(top, x);
    // `below` is I_k / I_{k+1} for the current order k.
    let mut below = (-debye_log_ratio(top, x)).exp();
    let mut log = log_top;
    let mut k = top;
    // The count is a small whole number below DEBYE_ORDER + 1.
    for _ in 0..steps as usize {
        below = 1.0 / below + 2.0 * k / x;
        k -= 1.0;
        log += below.ln();
    }
    (log, 1.0 / below)
}

/// The natural logarithm of the modified Bessel function of the first kind, `ln I_v(x)`.
///
/// Computes the logarithm directly for finite `v >= 0` and `x >= 0`. A negative input, a NaN or
/// an infinite order gives NaN. Infinite `x` with a valid order gives infinity.
#[must_use]
pub fn log_bessel_i(order: f64, x: f64) -> f64 {
    log_bessel_and_ratio(order, x).0
}

/// The ratio `I_{v+1}(x) / I_v(x)` of modified Bessel functions of the first kind.
///
/// A negative input, a NaN or an infinite order gives NaN. Infinite `x` with a valid order gives
/// 1.
#[must_use]
pub fn bessel_i_ratio(order: f64, x: f64) -> f64 {
    log_bessel_and_ratio(order, x).1
}

/// The mean resultant length `A_d(kappa) = I_{d/2}(kappa) / I_{d/2-1}(kappa)` of a
/// von Mises-Fisher distribution on the unit sphere in `dimension` coordinates.
///
/// Returns NaN for a dimension below 2 or a negative concentration.
#[must_use]
pub fn vmf_mean_resultant(dimension: usize, concentration: f64) -> f64 {
    if dimension < 2 || concentration.is_nan() || concentration < 0.0 {
        return f64::NAN;
    }
    bessel_i_ratio(dimension as f64 / 2.0 - 1.0, concentration)
}

/// Returns the log normalizer of a von Mises-Fisher density. At zero concentration
/// it equals minus the log area of the unit sphere. Dimensions below 2 or negative
/// concentrations give NaN.
#[must_use]
pub fn vmf_log_normalizer(dimension: usize, concentration: f64) -> f64 {
    if dimension < 2 || concentration.is_nan() || concentration < 0.0 {
        return f64::NAN;
    }
    let half = dimension as f64 / 2.0;
    if concentration == 0.0 {
        return statrs::function::gamma::ln_gamma(half)
            - std::f64::consts::LN_2
            - half * std::f64::consts::PI.ln();
    }
    (half - 1.0) * concentration.ln()
        - half * std::f64::consts::TAU.ln()
        - log_bessel_i(half - 1.0, concentration)
}

/// Estimates the concentration from the mean resultant length `r`.
///
/// Returns NaN when `dimension` is below 2 or `r` is NaN, and zero when `r <= 0`.
/// [`VmfConcentration`] describes the limit of each estimate near one.
#[must_use]
pub fn vmf_concentration(dimension: usize, r: f64, estimate: VmfConcentration) -> f64 {
    if dimension < 2 || r.is_nan() {
        return f64::NAN;
    }
    if r <= 0.0 {
        return 0.0;
    }
    let d = dimension as f64;
    let closed = r * (d - r * r) / (1.0 - r * r);
    match estimate {
        VmfConcentration::Banerjee => {
            if (r - 1.0).abs() < 1e-10 {
                VMF_MAX_CONCENTRATION
            } else {
                closed
            }
        }
        VmfConcentration::Exact => {
            if r >= 1.0 {
                return f64::INFINITY;
            }
            exact_concentration(dimension, r, closed)
        }
    }
}

/// Solves `A_d(kappa) = r` by Newton steps kept inside a shrinking bracket.
fn exact_concentration(dimension: usize, r: f64, start: f64) -> f64 {
    let d = dimension as f64;
    let mut low = 0.0;
    let mut high = f64::INFINITY;
    let mut kappa = start;
    for _ in 0..200 {
        let a = vmf_mean_resultant(dimension, kappa);
        let f = a - r;
        if f == 0.0 {
            return kappa;
        }
        if f > 0.0 {
            high = kappa;
        } else {
            low = kappa;
        }
        // A'(kappa) = 1 - A^2 - (d - 1) A / kappa.
        let slope = 1.0 - a * a - (d - 1.0) * a / kappa;
        let mut next = kappa - f / slope;
        if !(next > low && next < high && next.is_finite()) {
            next = if high.is_finite() {
                0.5 * (low + high)
            } else {
                2.0 * kappa
            };
        }
        if (next - kappa).abs() <= 4.0 * f64::EPSILON * kappa {
            return next;
        }
        kappa = next;
    }
    kappa
}

fn check_rows(samples: &[f64], dimension: usize, what: &str) -> Result<Vec<f64>> {
    if dimension < 2 || samples.is_empty() || !samples.len().is_multiple_of(dimension) {
        return Err(invalid(format!(
            "{what} must hold whole rows of at least 2 values"
        )));
    }
    let mut rows = samples.to_vec();
    for row in rows.chunks_exact_mut(dimension) {
        let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !norm.is_finite() {
            return Err(DspError::NonFinite("von Mises-Fisher mixture input"));
        }
        if norm == 0.0 {
            return Err(invalid(format!("{what} has a zero row")));
        }
        row.iter_mut().for_each(|v| *v /= norm);
    }
    Ok(rows)
}

/// Fits a von Mises-Fisher mixture by expectation maximization.
///
/// Each row of `samples` and `initial_means` has `dimension` values and is scaled to unit length.
/// Each initial mean starts one cluster. The clusters start with equal weights.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] for an empty input, a dimension below 2, a partial or zero
/// row, a nonpositive initial concentration or a negative tolerance.
/// Returns [`DspError::NonFinite`] for a NaN or infinite input, when a cluster loses all
/// of its weight or when an exact concentration is infinite.
pub fn fit_vmf_mixture(
    samples: &[f64],
    dimension: usize,
    initial_means: &[f64],
    options: &VmfMixtureOptions,
) -> Result<VmfMixture> {
    let x = check_rows(samples, dimension, "the samples")?;
    let mut means = check_rows(initial_means, dimension, "the initial means")?;
    let tolerance_valid = options
        .tolerance
        .partial_cmp(&0.0)
        .is_some_and(Ordering::is_ge);
    if !(options.initial_concentration > 0.0
        && options.initial_concentration.is_finite()
        && tolerance_valid)
    {
        return Err(invalid(
            "the initial concentration must be positive and the tolerance nonnegative",
        ));
    }
    let n = x.len() / dimension;
    let k = means.len() / dimension;
    let mut weights = vec![1.0 / k as f64; k];
    let mut concentrations = vec![options.initial_concentration; k];
    let mut posterior = vec![0.0; n * k];
    let mut iterations = 0;
    let mut converged = false;
    while iterations < options.max_iterations {
        iterations += 1;
        expectation(
            &x,
            dimension,
            &means,
            &weights,
            &concentrations,
            options.posterior,
            &mut posterior,
        );
        let previous = means.clone();
        for c in 0..k {
            let total: f64 = posterior.iter().skip(c).step_by(k).sum();
            weights[c] = total / n as f64;
            let mean = &mut means[c * dimension..(c + 1) * dimension];
            mean.fill(0.0);
            for (row, p) in x
                .chunks_exact(dimension)
                .zip(posterior.iter().skip(c).step_by(k))
            {
                for (m, v) in mean.iter_mut().zip(row) {
                    *m += p * v;
                }
            }
            let norm = mean.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 1e-8 {
                mean.iter_mut().for_each(|v| *v /= norm);
            }
            let r = norm / (n as f64 * weights[c]);
            concentrations[c] = vmf_concentration(dimension, r, options.concentration);
            if !concentrations[c].is_finite() {
                return Err(DspError::NonFinite("von Mises-Fisher concentration"));
            }
        }
        let change: f64 = previous
            .iter()
            .zip(&means)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        if change <= options.tolerance {
            converged = true;
            break;
        }
    }
    Ok(VmfMixture {
        dimension,
        means,
        concentrations,
        weights,
        posterior,
        iterations,
        converged,
    })
}

fn expectation(
    x: &[f64],
    dimension: usize,
    means: &[f64],
    weights: &[f64],
    concentrations: &[f64],
    kind: VmfPosterior,
    posterior: &mut [f64],
) {
    let k = weights.len();
    let normalizers: Vec<f64> = concentrations
        .iter()
        .map(|&kappa| vmf_log_normalizer(dimension, kappa))
        .collect();
    for (row, out) in x.chunks_exact(dimension).zip(posterior.chunks_exact_mut(k)) {
        for (c, slot) in out.iter_mut().enumerate() {
            let dot: f64 = row
                .iter()
                .zip(&means[c * dimension..(c + 1) * dimension])
                .map(|(a, b)| a * b)
                .sum();
            *slot = weights[c].ln() + normalizers[c] + concentrations[c] * dot;
        }
        match kind {
            VmfPosterior::Soft => {
                let top = out.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = out.iter().map(|v| (v - top).exp()).sum();
                let log_total = top + total.ln();
                out.iter_mut().for_each(|v| *v = (*v - log_total).exp());
            }
            VmfPosterior::Hard => {
                let best = first_max(out);
                out.fill(0.0);
                out[best] = 1.0;
            }
        }
    }
}
