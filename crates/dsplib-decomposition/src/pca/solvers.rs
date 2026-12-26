// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Principal component analysis (PCA) with exact, randomized and ARPACK solvers,
//! incremental fitting and a probabilistic noise model.
//! The behavior follows scikit-learn's `PCA` and `IncrementalPCA`.

use faer::{Mat, Side};
use serde::{Deserialize, Serialize};

#[cfg(feature = "arpack")]
use super::arpack;
use crate::{DspError, Result};
use dsplib_core::invalid;
use dsplib_utils::linalg::{cholesky, cholesky_solve};
use dsplib_utils::random::MersenneTwister;

/// How many components to keep.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PcaComponents {
    /// Keep `min(n_samples, n_features)` components. The ARPACK solver keeps one fewer.
    #[default]
    All,
    /// Keep this many.
    Count(usize),
    /// Keep the fewest components whose combined share of variance exceeds this fraction. The
    /// fraction must lie strictly between 0 and 1. Requires the full or covariance solver.
    VarianceFraction(f64),
    /// Keep the number that Minka's maximum likelihood estimate gives (Minka 2000).
    /// It needs the full or covariance solver.
    Mle,
}

/// The decomposition that finds the components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PcaSolver {
    /// [`Self::CovarianceEigh`] for up to 1000 features and at least 10 samples per feature.
    /// Else [`Self::Randomized`] when the larger side exceeds 500 and a set component count is
    /// below 0.8 of the smaller side. Else [`Self::Full`].
    #[default]
    Auto,
    /// The singular value decomposition of the centered data.
    Full,
    /// The eigendecomposition of the covariance matrix.
    CovarianceEigh,
    /// The truncated singular value decomposition of ARPACK. Requires the `arpack` feature.
    /// The component count must be less than `min(n_samples, n_features)`.
    Arpack,
    /// The randomized singular value decomposition of Halko et al. (2011).
    Randomized,
}

/// How the power iterations of the randomized solver are normalized.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PowerIterationNormalizer {
    /// [`Self::None`] up to two power iterations, [`Self::Lu`] above.
    #[default]
    Auto,
    /// A QR factorization after each product.
    #[serde(rename = "QR")]
    Qr,
    /// A row-pivoted LU factorization after each product.
    #[serde(rename = "LU")]
    Lu,
    /// No normalization.
    None,
}

/// Settings of [`FittedPca::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PcaOptions {
    /// How many components to keep.
    #[serde(default)]
    pub n_components: PcaComponents,
    /// Whether to scale the scores to unit variance. The default is false.
    #[serde(default)]
    pub whiten: bool,
    /// The decomposition used.
    #[serde(default)]
    pub svd_solver: PcaSolver,
    /// Number of power iterations. `None` uses 7 when the component count is below 10% of the
    /// smaller matrix dimension and 4 otherwise.
    #[serde(default)]
    pub iterated_power: Option<usize>,
    /// The extra random vectors of the randomized solver. The default is 10.
    #[serde(default = "ten")]
    pub n_oversamples: usize,
    /// How the power iterations of the randomized solver are normalized.
    #[serde(default)]
    pub power_iteration_normalizer: PowerIterationNormalizer,
    /// The seed for the randomized solver and the ARPACK starting vector.
    #[serde(default)]
    pub random_state: u32,
}

fn ten() -> usize {
    10
}

impl Default for PcaOptions {
    fn default() -> Self {
        Self {
            n_components: PcaComponents::All,
            whiten: false,
            svd_solver: PcaSolver::Auto,
            iterated_power: None,
            n_oversamples: ten(),
            power_iteration_normalizer: PowerIterationNormalizer::Auto,
            random_state: 0,
        }
    }
}

/// A fitted principal component model of sample rows with its probabilistic noise model.
///
/// Matches scikit-learn's `PCA`. For planar blocks with size limits, use
/// [`PcaModel`](crate::pca::model::PcaModel).
#[derive(Debug, Clone, PartialEq)]
pub struct FittedPca {
    /// The number of samples fitted. An incremental fit counts every batch.
    pub n_samples: usize,
    /// The number of features.
    pub n_features: usize,
    /// The number of components.
    pub n_components: usize,
    /// The mean of each feature.
    pub mean: Vec<f64>,
    /// The components, one after another with `n_features` values each.
    pub components: Vec<f64>,
    /// The variance of each component.
    pub explained_variance: Vec<f64>,
    /// The share of the total variance in each component.
    pub explained_variance_ratio: Vec<f64>,
    /// The singular value of each component.
    pub singular_values: Vec<f64>,
    /// The noise variance: the mean variance of the components left out. It is zero
    /// when none are left out.
    pub noise_variance: f64,
    /// Whether the transforms whiten.
    pub whiten: bool,
}

pub(super) fn kernel(error: impl std::fmt::Debug) -> DspError {
    DspError::Kernel(format!("PCA decomposition failed: {error:?}"))
}

fn check_matrix(x: &[f64], n_samples: usize, n_features: usize) -> Result<()> {
    if n_samples == 0 || n_features == 0 || x.len() != n_samples * n_features {
        return Err(invalid(
            "the data must hold n_samples rows of n_features values",
        ));
    }
    if x.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("PCA input"));
    }
    Ok(())
}

/// Flips each row of `Vt` so that its entry of largest magnitude is positive.
pub(super) fn flip_rows(vt: &mut [f64], n_features: usize) {
    for row in vt.chunks_exact_mut(n_features) {
        let mut peak = 0.0_f64;
        for value in row.iter() {
            if value.abs() > peak.abs() {
                peak = *value;
            }
        }
        if peak < 0.0 {
            row.iter_mut().for_each(|value| *value = -*value);
        }
    }
}

/// The singular values and the rows of `Vt` of a row-major matrix.
fn thin_svd(matrix: &[f64], rows: usize, cols: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let svd = Mat::from_fn(rows, cols, |row, col| matrix[row * cols + col])
        .thin_svd()
        .map_err(kernel)?;
    let s: Vec<f64> = svd.S().column_vector().iter().copied().collect();
    let v = svd.V();
    let mut vt = vec![0.0; s.len() * cols];
    for (component, row) in vt.chunks_exact_mut(cols).enumerate() {
        for (feature, value) in row.iter_mut().enumerate() {
            *value = v[(feature, component)];
        }
    }
    flip_rows(&mut vt, cols);
    Ok((s, vt))
}

/// A row-major matrix with its row and column counts.
struct Dense {
    values: Vec<f64>,
    rows: usize,
    cols: usize,
}

impl Dense {
    fn transpose(&self) -> Self {
        let mut values = vec![0.0; self.values.len()];
        for row in 0..self.rows {
            for col in 0..self.cols {
                values[col * self.rows + row] = self.values[row * self.cols + col];
            }
        }
        Self {
            values,
            rows: self.cols,
            cols: self.rows,
        }
    }

    fn times(&self, other: &Self) -> Self {
        Self {
            values: self.times_rows(&other.values, other.cols),
            rows: self.rows,
            cols: other.cols,
        }
    }

    fn times_rows(&self, right: &[f64], cols: usize) -> Vec<f64> {
        let mut values = vec![0.0; self.rows * cols];
        for (left, out) in self
            .values
            .chunks_exact(self.cols)
            .zip(values.chunks_exact_mut(cols))
        {
            for (weight, right) in left.iter().zip(right.chunks_exact(cols)) {
                for (slot, value) in out.iter_mut().zip(right) {
                    *slot += weight * value;
                }
            }
        }
        values
    }

    fn faer(&self) -> Mat<f64> {
        Mat::from_fn(self.rows, self.cols, |row, col| {
            self.values[row * self.cols + col]
        })
    }

    fn from_faer(matrix: faer::MatRef<'_, f64>) -> Self {
        let (rows, cols) = (matrix.nrows(), matrix.ncols());
        let mut values = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            for col in 0..cols {
                values.push(matrix[(row, col)]);
            }
        }
        Self { values, rows, cols }
    }

    /// Returns the orthonormal basis of a thin QR factorization, up to the sign of
    /// each column.
    fn thin_q(&self) -> Self {
        Self::from_faer(self.faer().qr().compute_thin_Q().as_ref())
    }

    /// Returns the row-permuted unit lower factor of an LU factorization with partial
    /// pivoting.
    fn permuted_l(&self) -> Self {
        let (rows, cols) = (self.rows, self.cols);
        let kept = rows.min(cols);
        let mut work = self.values.clone();
        let mut order: Vec<usize> = (0..rows).collect();
        for step in 0..kept {
            let mut pivot = step;
            for row in step + 1..rows {
                if work[row * cols + step].abs() > work[pivot * cols + step].abs() {
                    pivot = row;
                }
            }
            if pivot != step {
                order.swap(step, pivot);
                for col in 0..cols {
                    work.swap(step * cols + col, pivot * cols + col);
                }
            }
            let diagonal = work[step * cols + step];
            if diagonal == 0.0 {
                continue;
            }
            let reciprocal = 1.0 / diagonal;
            let (head, tail) = work.split_at_mut((step + 1) * cols);
            let pivot_row = &head[step * cols..];
            for row in tail.chunks_exact_mut(cols) {
                row[step] *= reciprocal;
                let factor = row[step];
                for col in step + 1..cols {
                    row[col] -= factor * pivot_row[col];
                }
            }
        }
        let mut values = vec![0.0; rows * kept];
        for (position, original) in order.iter().enumerate() {
            let out = &mut values[original * kept..(original + 1) * kept];
            for (col, slot) in out.iter_mut().enumerate() {
                *slot = match col.cmp(&position) {
                    std::cmp::Ordering::Less => work[position * cols + col],
                    std::cmp::Ordering::Equal => 1.0,
                    std::cmp::Ordering::Greater => 0.0,
                };
            }
        }
        Self {
            values,
            rows,
            cols: kept,
        }
    }
}

/// Settings of the randomized decomposition.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RandomizedSvd {
    /// Extra random vectors.
    pub(crate) n_oversamples: usize,
    /// The power iterations. `None` works as in [`PcaOptions::iterated_power`].
    pub(crate) iterated_power: Option<usize>,
    /// How the power iterations are normalized.
    pub(crate) normalizer: PowerIterationNormalizer,
    /// The [`MersenneTwister`] seed that draws the start.
    pub(crate) random_state: u32,
}

/// Returns the row-major `U`, the leading singular values and the row-major `Vt` of a
/// randomized decomposition. The signs are not flipped.
fn triplets(
    matrix: Dense,
    n_components: usize,
    settings: RandomizedSvd,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let transpose = matrix.transpose();
    triplets_with_products(
        matrix.rows,
        matrix.cols,
        n_components,
        settings,
        |transposed, right, cols| {
            let left = if transposed { &transpose } else { &matrix };
            left.times_rows(right, cols)
        },
    )
}

/// The same decomposition given products of the input or its transpose
/// with a row-major matrix. Only the projections need dense storage.
pub(crate) fn triplets_with_products(
    rows: usize,
    cols: usize,
    n_components: usize,
    settings: RandomizedSvd,
    times: impl Fn(bool, &[f64], usize) -> Vec<f64>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let smallest = rows.min(cols);
    let n_random = n_components + settings.n_oversamples;
    let few = (n_components as f64) < 0.1 * smallest as f64;
    let n_iter = settings.iterated_power.unwrap_or(if few { 7 } else { 4 });
    let transposed = rows < cols;
    let apply = |transpose: bool, q: &Dense| Dense {
        values: times(transpose, &q.values, q.cols),
        rows: if transpose { cols } else { rows },
        cols: q.cols,
    };
    let mut state = MersenneTwister::new(settings.random_state);
    let mut q = Dense {
        values: (0..smallest * n_random)
            .map(|_| state.standard_normal())
            .collect(),
        rows: smallest,
        cols: n_random,
    };
    let normalizer = match settings.normalizer {
        PowerIterationNormalizer::Auto if n_iter <= 2 => PowerIterationNormalizer::None,
        PowerIterationNormalizer::Auto => PowerIterationNormalizer::Lu,
        chosen => chosen,
    };
    let normalize = |product: Dense| match normalizer {
        PowerIterationNormalizer::Qr => product.thin_q(),
        PowerIterationNormalizer::Lu => product.permuted_l(),
        _ => product,
    };
    for _ in 0..n_iter {
        q = normalize(apply(transposed, &q));
        q = normalize(apply(!transposed, &q));
    }
    let q = apply(transposed, &q).thin_q();
    let b = apply(!transposed, &q).transpose();
    let svd = b.faer().thin_svd().map_err(kernel)?;
    let s: Vec<f64> = svd.S().column_vector().iter().copied().collect();
    if s.len() < n_components || s.iter().any(|value| !value.is_finite()) {
        return Err(DspError::Kernel(
            "the randomized decomposition did not give the components".into(),
        ));
    }
    // `Q Uhat` and `V` are the singular vectors of `m`. A transposed `m` swaps them.
    let left = q.times(&Dense::from_faer(svd.U()));
    let right = svd.V();
    let mut u = vec![0.0; rows * n_components];
    let mut vt = vec![0.0; n_components * cols];
    for component in 0..n_components {
        for row in 0..rows {
            u[row * n_components + component] = if transposed {
                right[(row, component)]
            } else {
                left.values[row * left.cols + component]
            };
        }
        for col in 0..cols {
            vt[component * cols + col] = if transposed {
                left.values[col * left.cols + component]
            } else {
                right[(col, component)]
            };
        }
    }
    Ok((u, s[..n_components].to_vec(), vt))
}

/// Decomposes a row-major matrix by the randomized method. Returns the row-major `U`,
/// the leading singular values and the row-major `Vt`. The signs are not flipped, so
/// each pair of singular vectors keeps one sign.
///
/// # Errors
///
/// Returns [`DspError::Kernel`] when the decomposition fails.
pub(crate) fn randomized_triplets(
    matrix: &[f64],
    rows: usize,
    cols: usize,
    n_components: usize,
    settings: RandomizedSvd,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let matrix = Dense {
        values: matrix.to_vec(),
        rows,
        cols,
    };
    triplets(matrix, n_components, settings)
}

/// Returns the leading singular values and the rows of `Vt` of the centered data, from
/// the randomized decomposition. Each row's entry of largest magnitude is positive.
fn randomized_svd(
    centered: Dense,
    n_components: usize,
    options: &PcaOptions,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let width = centered.cols;
    let settings = RandomizedSvd {
        n_oversamples: options.n_oversamples,
        iterated_power: options.iterated_power,
        normalizer: options.power_iteration_normalizer,
        random_state: options.random_state,
    };
    let (_, s, mut vt) = triplets(centered, n_components, settings)?;
    flip_rows(&mut vt, width);
    Ok((s, vt))
}

/// Returns the log marginal likelihood of a component count `rank` (Minka 2000).
fn assess_dimension(spectrum: &[f64], rank: usize, n_samples: usize) -> f64 {
    use std::f64::consts::PI;

    use statrs::function::gamma::ln_gamma;
    let n_features = spectrum.len();
    let (n, p, r) = (n_samples as f64, n_features as f64, rank as f64);
    let eps = 1e-15;
    if spectrum[rank - 1] < eps {
        return f64::NEG_INFINITY;
    }
    let mut pu = -r * 2.0_f64.ln();
    for i in 1..=rank {
        let half = (n_features - i + 1) as f64 / 2.0;
        pu += ln_gamma(half) - PI.ln() * half;
    }
    let pl = -spectrum[..rank].iter().map(|v| v.ln()).sum::<f64>() * n / 2.0;
    let v = eps.max(spectrum[rank..].iter().sum::<f64>() / (p - r));
    let pv = -v.ln() * n * (p - r) / 2.0;
    let m = p * r - r * (r + 1.0) / 2.0;
    let pp = (2.0 * PI).ln() * (m + r) / 2.0;
    let mut pa = 0.0;
    let adjusted = |index: usize| if index < rank { spectrum[index] } else { v };
    for i in 0..rank {
        for j in i + 1..n_features {
            pa += ((spectrum[i] - spectrum[j]) * (1.0 / adjusted(j) - 1.0 / adjusted(i))).ln()
                + n.ln();
        }
    }
    pu + pl + pv + pp - pa / 2.0 - r * n.ln() / 2.0
}

/// Returns the component count with the largest log marginal likelihood.
fn infer_dimension(spectrum: &[f64], n_samples: usize) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for rank in 1..spectrum.len() {
        let likelihood = assess_dimension(spectrum, rank, n_samples);
        if likelihood > best.1 {
            best = (rank, likelihood);
        }
    }
    best.0
}

impl FittedPca {
    /// Fits the model on `n_samples` rows of `n_features` values.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when:
    ///
    /// - the data layout is wrong
    /// - a component count is above `min(n_samples, n_features)`, or equal to it with ARPACK
    /// - a variance fraction is outside 0 to 1
    /// - [`PcaComponents::Mle`] has fewer samples than features
    /// - the ARPACK or randomized solver gets a component count of zero, a variance
    ///   fraction or [`PcaComponents::Mle`]
    /// - ARPACK is requested without the `arpack` feature
    ///
    /// Returns [`DspError::NonFinite`] on NaN or infinite input and
    /// [`DspError::Kernel`] when the decomposition fails.
    pub fn fit(
        x: &[f64],
        n_samples: usize,
        n_features: usize,
        options: &PcaOptions,
    ) -> Result<Self> {
        check_matrix(x, n_samples, n_features)?;
        let smallest = n_samples.min(n_features);
        match options.n_components {
            PcaComponents::Count(count) if count > smallest => {
                return Err(invalid(format!(
                    "n_components {count} must not exceed {smallest}, the smaller of n_samples \
                     and n_features"
                )));
            }
            PcaComponents::VarianceFraction(fraction) if !(fraction > 0.0 && fraction < 1.0) => {
                return Err(invalid("a variance fraction must lie inside 0 to 1"));
            }
            PcaComponents::Mle if n_samples < n_features => {
                return Err(invalid(
                    "the maximum likelihood component count needs at least as many samples as \
                     features",
                ));
            }
            _ => {}
        }
        let solver = match (options.svd_solver, options.n_components) {
            (PcaSolver::Auto, _) if n_features <= 1000 && n_samples >= 10 * n_features => {
                PcaSolver::CovarianceEigh
            }
            (PcaSolver::Auto, PcaComponents::Count(count))
                if n_samples.max(n_features) > 500
                    && count >= 1
                    && (count as f64) < 0.8 * smallest as f64 =>
            {
                PcaSolver::Randomized
            }
            (PcaSolver::Auto, _) => PcaSolver::Full,
            (chosen, _) => chosen,
        };
        if matches!(solver, PcaSolver::Arpack | PcaSolver::Randomized) {
            return Self::fit_truncated(x, n_samples, n_features, options, solver);
        }
        let mean: Vec<f64> = (0..n_features)
            .map(|feature| {
                x.iter().skip(feature).step_by(n_features).sum::<f64>() / n_samples as f64
            })
            .collect();
        let scale = (n_samples as f64 - 1.0).max(0.0);
        let (singular_values, components, explained_variance) = if solver == PcaSolver::Full {
            let centered: Vec<f64> = x
                .chunks_exact(n_features)
                .flat_map(|row| row.iter().zip(&mean).map(|(value, mean)| value - mean))
                .collect();
            let (s, vt) = thin_svd(&centered, n_samples, n_features)?;
            let variance = s.iter().map(|value| value * value / scale).collect();
            (s, vt, variance)
        } else {
            let covariance = Mat::from_fn(n_features, n_features, |a, b| {
                let mut sum = 0.0;
                for row in x.chunks_exact(n_features) {
                    sum += row[a] * row[b];
                }
                (sum - n_samples as f64 * mean[a] * mean[b]) / scale
            });
            let eigen = covariance.self_adjoint_eigen(Side::Lower).map_err(kernel)?;
            let values: Vec<f64> = eigen.S().column_vector().iter().copied().collect();
            let vectors = eigen.U();
            let variance: Vec<f64> = values.iter().rev().map(|value| value.max(0.0)).collect();
            let mut vt = vec![0.0; n_features * n_features];
            for (component, row) in vt.chunks_exact_mut(n_features).enumerate() {
                for (feature, value) in row.iter_mut().enumerate() {
                    *value = vectors[(feature, n_features - 1 - component)];
                }
            }
            flip_rows(&mut vt, n_features);
            let s = variance
                .iter()
                .map(|value| (value * scale).sqrt())
                .collect();
            (s, vt, variance)
        };
        let total: f64 = explained_variance.iter().sum();
        let ratio: Vec<f64> = explained_variance.iter().map(|v| v / total).collect();
        let available = explained_variance.len();
        let n_components = match options.n_components {
            PcaComponents::All => smallest,
            PcaComponents::Count(count) => count,
            PcaComponents::Mle => infer_dimension(&explained_variance, n_samples),
            PcaComponents::VarianceFraction(fraction) => {
                let mut running = 0.0;
                let mut count = 0;
                for value in &ratio {
                    running += value;
                    if running > fraction {
                        break;
                    }
                    count += 1;
                }
                count + 1
            }
        }
        .min(available);
        let noise_variance = if n_components < smallest {
            let rest = &explained_variance[n_components..];
            rest.iter().sum::<f64>() / rest.len() as f64
        } else {
            0.0
        };
        Ok(Self {
            n_samples,
            n_features,
            n_components,
            mean,
            components: components[..n_components * n_features].to_vec(),
            explained_variance: explained_variance[..n_components].to_vec(),
            explained_variance_ratio: ratio[..n_components].to_vec(),
            singular_values: singular_values[..n_components].to_vec(),
            noise_variance,
            whiten: options.whiten,
        })
    }

    /// Fits the model with the ARPACK or the randomized solver.
    fn fit_truncated(
        x: &[f64],
        n_samples: usize,
        n_features: usize,
        options: &PcaOptions,
        solver: PcaSolver,
    ) -> Result<Self> {
        let smallest = n_samples.min(n_features);
        let arpack = solver == PcaSolver::Arpack;
        let name = if arpack { "arpack" } else { "randomized" };
        let n_components = match options.n_components {
            PcaComponents::All if arpack => smallest - 1,
            PcaComponents::All => smallest,
            PcaComponents::Count(count) => count,
            PcaComponents::Mle => {
                return Err(invalid(format!(
                    "the {name} solver cannot estimate the component count by maximum likelihood"
                )));
            }
            PcaComponents::VarianceFraction(_) => 0,
        };
        if !(1..=smallest).contains(&n_components) {
            return Err(invalid(format!(
                "the {name} solver needs a component count between 1 and {smallest}, the smaller \
                 of n_samples and n_features"
            )));
        }
        if arpack && n_components == smallest {
            return Err(invalid(format!(
                "n_components {n_components} must be below {smallest}, the smaller of n_samples \
                 and n_features, with the arpack solver"
            )));
        }
        let mean: Vec<f64> = (0..n_features)
            .map(|feature| {
                x.iter().skip(feature).step_by(n_features).sum::<f64>() / n_samples as f64
            })
            .collect();
        let centered: Vec<f64> = x
            .chunks_exact(n_features)
            .flat_map(|row| row.iter().zip(&mean).map(|(value, mean)| value - mean))
            .collect();
        let scale = n_samples as f64 - 1.0;
        let total_var = centered.iter().map(|value| value * value).sum::<f64>() / scale;
        let (singular_values, components) = if arpack {
            #[cfg(feature = "arpack")]
            {
                arpack::truncated_svd(
                    &centered,
                    n_samples,
                    n_features,
                    n_components,
                    options.random_state,
                )?
            }
            #[cfg(not(feature = "arpack"))]
            return Err(invalid("ARPACK requires the `arpack` Cargo feature"));
        } else {
            let centered = Dense {
                values: centered,
                rows: n_samples,
                cols: n_features,
            };
            randomized_svd(centered, n_components, options)?
        };
        let explained_variance: Vec<f64> = singular_values
            .iter()
            .map(|value| value * value / scale)
            .collect();
        let noise_variance = if n_components < smallest {
            (total_var - explained_variance.iter().sum::<f64>()) / (smallest - n_components) as f64
        } else {
            0.0
        };
        Ok(Self {
            n_samples,
            n_features,
            n_components,
            mean,
            components,
            explained_variance_ratio: explained_variance
                .iter()
                .map(|value| value / total_var)
                .collect(),
            explained_variance,
            singular_values,
            noise_variance,
            whiten: options.whiten,
        })
    }

    fn rows<'a>(&self, x: &'a [f64], width: usize) -> Result<std::slice::ChunksExact<'a, f64>> {
        if width == 0 || !x.len().is_multiple_of(width) {
            return Err(invalid(format!("each row must hold {width} values")));
        }
        Ok(x.chunks_exact(width))
    }

    /// Returns the scores of each row of `x`, `n_components` per row.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when a row does not hold `n_features` values.
    pub fn transform(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(x.len() / self.n_features.max(1) * self.n_components);
        for row in self.rows(x, self.n_features)? {
            for (component, variance) in self
                .components
                .chunks_exact(self.n_features)
                .zip(&self.explained_variance)
            {
                let mut score = 0.0;
                for ((value, mean), weight) in row.iter().zip(&self.mean).zip(component) {
                    score += (value - mean) * weight;
                }
                if self.whiten {
                    score /= variance.sqrt().max(f64::EPSILON);
                }
                out.push(score);
            }
        }
        Ok(out)
    }

    /// Maps scores back to `n_features` values per row.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when a row does not hold `n_components` values or
    /// the model has no components.
    pub fn inverse_transform(&self, scores: &[f64]) -> Result<Vec<f64>> {
        if self.n_components == 0 {
            return Err(invalid("a model without components has no inverse"));
        }
        let mut out = Vec::with_capacity(scores.len() / self.n_components * self.n_features);
        for row in self.rows(scores, self.n_components)? {
            let start = out.len();
            out.extend_from_slice(&self.mean);
            for ((score, component), variance) in row
                .iter()
                .zip(self.components.chunks_exact(self.n_features))
                .zip(&self.explained_variance)
            {
                let gain = if self.whiten {
                    score * variance.sqrt()
                } else {
                    *score
                };
                for (slot, weight) in out[start..].iter_mut().zip(component) {
                    *slot += gain * weight;
                }
            }
        }
        Ok(out)
    }

    /// Returns the components used to compute covariance and precision. For a whitened model,
    /// multiply each component by its standard deviation.
    fn model_components(&self) -> Vec<f64> {
        let mut components = self.components.clone();
        if self.whiten {
            for (row, variance) in components
                .chunks_exact_mut(self.n_features)
                .zip(&self.explained_variance)
            {
                row.iter_mut().for_each(|value| *value *= variance.sqrt());
            }
        }
        components
    }

    fn variance_above_noise(&self) -> Vec<f64> {
        self.explained_variance
            .iter()
            .map(|variance| {
                if *variance > self.noise_variance {
                    variance - self.noise_variance
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Returns the model covariance, `n_features` square and row-major.
    #[must_use]
    pub fn get_covariance(&self) -> Vec<f64> {
        let p = self.n_features;
        let components = self.model_components();
        let above = self.variance_above_noise();
        let mut covariance = vec![0.0; p * p];
        for (row, gain) in components.chunks_exact(p).zip(&above) {
            for a in 0..p {
                for b in 0..p {
                    covariance[a * p + b] += row[a] * gain * row[b];
                }
            }
        }
        for a in 0..p {
            covariance[a * p + a] += self.noise_variance;
        }
        covariance
    }

    /// Returns the inverse of the model covariance, by the matrix inversion lemma.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the covariance is not positive definite.
    pub fn get_precision(&self) -> Result<Vec<f64>> {
        let (p, k) = (self.n_features, self.n_components);
        if k == 0 {
            let mut precision = vec![0.0; p * p];
            for a in 0..p {
                precision[a * p + a] = 1.0 / self.noise_variance;
            }
            return Ok(precision);
        }
        if self.noise_variance == 0.0 {
            return inverse(&self.get_covariance(), p);
        }
        let components = self.model_components();
        let above = self.variance_above_noise();
        let mut inner = vec![0.0; k * k];
        for a in 0..k {
            for b in 0..k {
                let dot: f64 = components[a * p..(a + 1) * p]
                    .iter()
                    .zip(&components[b * p..(b + 1) * p])
                    .map(|(x, y)| x * y)
                    .sum();
                inner[a * k + b] = dot / self.noise_variance;
            }
            inner[a * k + a] += 1.0 / above[a];
        }
        let inner = inverse(&inner, k)?;
        let mut precision = vec![0.0; p * p];
        for a in 0..k {
            for b in 0..k {
                let weight = inner[a * k + b];
                for i in 0..p {
                    let left = components[a * p + i] * weight;
                    for j in 0..p {
                        precision[i * p + j] += left * components[b * p + j];
                    }
                }
            }
        }
        let scale = -(self.noise_variance * self.noise_variance);
        precision.iter_mut().for_each(|value| *value /= scale);
        for a in 0..p {
            precision[a * p + a] += 1.0 / self.noise_variance;
        }
        Ok(precision)
    }

    /// Returns the log-likelihood of each row under the model.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`FittedPca::get_precision`], and
    /// [`DspError::Invalid`] when a row does not hold `n_features` values.
    pub fn score_samples(&self, x: &[f64]) -> Result<Vec<f64>> {
        let p = self.n_features;
        let precision = self.get_precision()?;
        let mut factor = vec![0.0; p * p];
        cholesky(&precision, &mut factor, p)?;
        let log_det: f64 = 2.0 * (0..p).map(|a| factor[a * p + a].ln()).sum::<f64>();
        let offset = 0.5 * (p as f64 * (2.0 * std::f64::consts::PI).ln() - log_det);
        let mut centered = vec![0.0; p];
        Ok(self
            .rows(x, p)?
            .map(|row| {
                for ((slot, value), mean) in centered.iter_mut().zip(row).zip(&self.mean) {
                    *slot = value - mean;
                }
                let mut form = 0.0;
                for a in 0..p {
                    let mut dot = 0.0;
                    for b in 0..p {
                        dot += centered[b] * precision[b * p + a];
                    }
                    form += centered[a] * dot;
                }
                -0.5 * form - offset
            })
            .collect())
    }

    /// Returns the mean of [`FittedPca::score_samples`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`FittedPca::score_samples`].
    pub fn score(&self, x: &[f64]) -> Result<f64> {
        let samples = self.score_samples(x)?;
        Ok(samples.iter().sum::<f64>() / samples.len() as f64)
    }
}

/// The inverse of a symmetric positive definite matrix.
fn inverse(matrix: &[f64], n: usize) -> Result<Vec<f64>> {
    let mut factor = vec![0.0; n * n];
    cholesky(matrix, &mut factor, n)?;
    let mut out = vec![0.0; n * n];
    let mut column = vec![0.0; n];
    for a in 0..n {
        column.fill(0.0);
        column[a] = 1.0;
        cholesky_solve(&factor, &mut column, n);
        for b in 0..n {
            out[b * n + a] = column[b];
        }
    }
    Ok(out)
}

/// A principal component model fitted batch by batch. Matches scikit-learn's
/// `IncrementalPCA`.
#[derive(Debug, Clone, PartialEq)]
pub struct IncrementalPca {
    n_components: Option<usize>,
    whiten: bool,
    batch_size: Option<usize>,
    var: Vec<f64>,
    model: Option<FittedPca>,
}

impl IncrementalPca {
    /// Creates a model without data. `whiten` scales the scores to unit variance.
    ///
    /// Without `n_components`, the model keeps `min(n_samples, n_features)` of the first batch.
    /// Without `batch_size`, [`Self::fit`] takes batches of five times the feature count.
    #[must_use]
    pub fn new(n_components: Option<usize>, whiten: bool, batch_size: Option<usize>) -> Self {
        Self {
            n_components,
            whiten,
            batch_size,
            var: Vec::new(),
            model: None,
        }
    }

    /// The fitted model so far. `None` before the first batch.
    #[must_use]
    pub fn model(&self) -> Option<&FittedPca> {
        self.model.as_ref()
    }

    /// The variance of each feature over the samples seen.
    #[must_use]
    pub fn var(&self) -> &[f64] {
        &self.var
    }

    /// Resets the model, then fits `x` batch by batch. A remainder of fewer than
    /// `n_components` samples joins the last batch.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`IncrementalPca::partial_fit`].
    pub fn fit(&mut self, x: &[f64], n_samples: usize, n_features: usize) -> Result<()> {
        check_matrix(x, n_samples, n_features)?;
        self.model = None;
        self.var.clear();
        let batch = self.batch_size.unwrap_or(5 * n_features).max(1);
        let least = self.n_components.unwrap_or(0);
        let mut start = 0;
        for _ in 0..n_samples / batch {
            let end = start + batch;
            if end + least > n_samples {
                continue;
            }
            self.partial_fit(&x[start * n_features..end * n_features], batch, n_features)?;
            start = end;
        }
        if start < n_samples {
            self.partial_fit(&x[start * n_features..], n_samples - start, n_features)?;
        }
        Ok(())
    }

    /// Updates the model with one batch.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the layout is wrong, when the
    /// feature count changes, or when the component count is zero or above the
    /// feature count or the first batch's sample count. Returns
    /// [`DspError::NonFinite`] on NaN or infinite input and [`DspError::Kernel`]
    /// when the decomposition fails.
    ///
    /// # Examples
    ///
    /// Fit two batches with the same two features. Project a new sample onto the final axis.
    /// A sample at the fitted mean has a score of zero.
    ///
    /// ```
    /// use dsplib_decomposition::IncrementalPca;
    ///
    /// let mut batches = IncrementalPca::new(Some(1), false, None);
    /// batches.partial_fit(&[1.0, 2.0, 2.0, 4.0], 2, 2)?;
    /// batches.partial_fit(&[3.0, 6.0, 4.0, 8.0], 2, 2)?;
    /// let fit = batches.model().unwrap();
    /// assert_eq!(fit.n_samples, 4);
    /// let scores = fit.transform(&[2.5, 5.0])?;
    /// assert!(scores[0].abs() < 1e-12);
    /// # Ok::<(), dsplib_decomposition::DspError>(())
    /// ```
    pub fn partial_fit(&mut self, x: &[f64], n_samples: usize, n_features: usize) -> Result<()> {
        check_matrix(x, n_samples, n_features)?;
        let n_components = match (&self.model, self.n_components) {
            (Some(model), _) => {
                if model.n_features != n_features {
                    return Err(invalid("the feature count changed between batches"));
                }
                model.n_components
            }
            (None, None) => n_samples.min(n_features),
            (None, Some(count)) => {
                if count < 1 || count > n_features {
                    return Err(invalid(format!(
                        "n_components {count} must be between 1 and the {n_features} features"
                    )));
                }
                if count > n_samples {
                    return Err(invalid(format!(
                        "the first batch has {n_samples} samples, fewer than the {count} components"
                    )));
                }
                count
            }
        };
        let seen = self.model.as_ref().map_or(0, |model| model.n_samples);
        let (last, new, total) = (seen as f64, n_samples as f64, (seen + n_samples) as f64);
        let column = |feature: usize| x.iter().skip(feature).step_by(n_features);
        let mut col_mean = vec![0.0; n_features];
        let mut col_var = vec![0.0; n_features];
        let mut batch_mean = vec![0.0; n_features];
        for feature in 0..n_features {
            let (last_mean, last_var) = match &self.model {
                Some(model) => (model.mean[feature], self.var[feature]),
                None => (0.0, 0.0),
            };
            let last_sum = last_mean * last;
            let new_sum: f64 = column(feature).sum();
            col_mean[feature] = (last_sum + new_sum) / total;
            let center = new_sum / new;
            let correction: f64 = column(feature).map(|value| value - center).sum();
            let mut unnormalized: f64 = column(feature).map(|value| (value - center).powi(2)).sum();
            unnormalized -= correction * correction / new;
            let updated = if seen == 0 {
                unnormalized
            } else {
                let last_over_new = last / new;
                last_var * last
                    + unnormalized
                    + last_over_new / total * (last_sum / last_over_new - new_sum).powi(2)
            };
            col_var[feature] = updated / total;
            batch_mean[feature] = column(feature).sum::<f64>() / new;
        }
        let stacked: Vec<f64> = match &self.model {
            None => x
                .chunks_exact(n_features)
                .flat_map(|row| row.iter().zip(&col_mean).map(|(value, mean)| value - mean))
                .collect(),
            Some(model) => {
                let mut rows = Vec::with_capacity((n_components + n_samples + 1) * n_features);
                for (component, s) in model
                    .components
                    .chunks_exact(n_features)
                    .zip(&model.singular_values)
                {
                    rows.extend(component.iter().map(|value| s * value));
                }
                for row in x.chunks_exact(n_features) {
                    rows.extend(
                        row.iter()
                            .zip(&batch_mean)
                            .map(|(value, mean)| value - mean),
                    );
                }
                let gain = ((last / total) * new).sqrt();
                rows.extend(
                    model
                        .mean
                        .iter()
                        .zip(&batch_mean)
                        .map(|(mean, batch)| gain * (mean - batch)),
                );
                rows
            }
        };
        let (s, vt) = thin_svd(&stacked, stacked.len() / n_features, n_features)?;
        let variance: Vec<f64> = s
            .iter()
            .map(|value| value * value / (total - 1.0))
            .collect();
        let energy: f64 = col_var.iter().map(|value| value * total).sum();
        let kept = n_components.min(s.len());
        let noise_variance = if n_components != n_samples && n_components != n_features {
            let rest = &variance[kept..];
            rest.iter().sum::<f64>() / rest.len() as f64
        } else {
            0.0
        };
        self.model = Some(FittedPca {
            n_samples: seen + n_samples,
            n_features,
            n_components,
            mean: col_mean,
            components: vt[..kept * n_features].to_vec(),
            explained_variance: variance[..kept].to_vec(),
            explained_variance_ratio: s[..kept].iter().map(|v| v * v / energy).collect(),
            singular_values: s[..kept].to_vec(),
            noise_variance,
            whiten: self.whiten,
        });
        self.var = col_var;
        Ok(())
    }
}
