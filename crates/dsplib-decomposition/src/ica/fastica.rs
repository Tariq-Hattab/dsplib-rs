// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! FastICA, parallel or by deflation, with its three contrasts.
//! The behavior follows scikit-learn's `FastICA`.

use faer::Mat;

use super::orthogonalization::{random_rotation, symmetric_decorrelation};
use super::whitening::{pca_whitening, sphering};
use super::{
    FastIcaApproach, FastIcaContrast, FastIcaWhitening, IcaOptions, IcaStart, WhiteningSign,
};
use crate::Result;
use crate::products::{centered_rows, column_gram, left_product, row_means};
use dsplib_core::execution::workers::{job_frames, split_reduce};
use dsplib_core::invalid;
use dsplib_utils::random::SeededRng;
use dsplib_utils::tanh_in_place;

/// Replaces each `u` of `values` by `g(u)` and writes `g'(u)` to the same
/// place of `derivatives`. `alpha` scales the log-cosh.
fn contrast(kind: FastIcaContrast, alpha: f64, values: &mut [f64], derivatives: &mut [f64]) {
    match kind {
        FastIcaContrast::LogCosh => {
            values.iter_mut().for_each(|u| *u *= alpha);
            tanh_in_place(values);
            for (g, derivative) in values.iter().zip(derivatives) {
                *derivative = alpha * (1.0 - g * g);
            }
        }
        FastIcaContrast::Gaussian => {
            for (u, derivative) in values.iter_mut().zip(derivatives) {
                let e = (-0.5 * *u * *u).exp();
                *derivative = (1.0 - *u * *u) * e;
                *u *= e;
            }
        }
        FastIcaContrast::Cube => {
            for (u, derivative) in values.iter_mut().zip(derivatives) {
                *derivative = 3.0 * *u * *u;
                *u = *u * *u * *u;
            }
        }
    }
}

/// Sums the two terms of the FastICA update for each row. The caller divides
/// by the sample count and decorrelates the rows. See Hyvärinen and Oja
/// (2000), section 6.1, step 2.
///
/// ```text
/// w_new = mean[x g(wᵀ x)] - mean[g'(wᵀ x)] w
/// ```
///
/// where:
///
/// - `x` is one whitened sample, with unit variance in each component.
/// - `w` is one row of weights written as a column. The weights have no units.
/// - `g` is the score function and `g'` its derivative, both dimensionless.
/// - `mean` averages over samples. `w_new` is the row before decorrelation.
pub(super) fn parallel_update(
    w: &Mat<f64>,
    x: &Mat<f64>,
    score: impl Fn(&mut [f64], &mut [f64]) + Sync,
) -> Result<(Mat<f64>, Vec<f64>)> {
    let k = w.nrows();
    split_reduce(
        0..x.ncols(),
        job_frames(3 * k),
        |range| {
            let part = x.subcols(range.start, range.len());
            let mut u = w * part;
            let mut derivatives = vec![0.0; k];
            let mut column_derivatives = vec![0.0; k];
            for column in 0..u.ncols() {
                score(u.col_as_slice_mut(column), &mut column_derivatives);
                for (sum, derivative) in derivatives.iter_mut().zip(&column_derivatives) {
                    *sum += derivative;
                }
            }
            (&u * part.transpose(), derivatives)
        },
        |(mut update, mut derivatives), (other, more)| {
            update += &other;
            derivatives.iter_mut().zip(&more).for_each(|(a, b)| *a += b);
            (update, derivatives)
        },
    )
}

/// Runs FastICA on the data that `mode` whitens. Returns weights on the PCA data, the
/// iteration count and whether the fit converged. Deflation counts the iterations of
/// its slowest component.
pub(super) fn fastica(
    data: &Mat<f64>,
    projection: &Mat<f64>,
    kind: FastIcaContrast,
    approach: FastIcaApproach,
    mode: FastIcaWhitening,
    options: &IcaOptions,
    rng: &mut SeededRng,
) -> Result<(Mat<f64>, usize, bool)> {
    let (k, length) = (data.nrows(), data.ncols());
    let max_iterations = options.max_iterations.unwrap_or(200);
    let tolerance = options.tolerance.unwrap_or(1e-4);
    let alpha = options.fastica.alpha;
    // The range of `alpha` applies to every contrast.
    if !(1.0..=2.0).contains(&alpha) {
        return Err(invalid("the FastICA alpha must be from 1 to 2"));
    }
    let sign = options
        .whitening_sign
        .unwrap_or(WhiteningSign::FirstChannel);
    let pca = || pca_whitening(data, projection, sign, true, options.fastica.whiten_solver);
    let (whitening, unit_variance) = match mode {
        FastIcaWhitening::Pca => (pca()?, true),
        FastIcaWhitening::ArbitraryVariance => (pca()?, false),
        FastIcaWhitening::Symmetric => (sphering(data, 1.0)?, false),
        FastIcaWhitening::Prewhitened => (Mat::<f64>::identity(k, k), false),
    };
    let (x, scatter) = if mode == FastIcaWhitening::Prewhitened {
        (data.clone(), None)
    } else {
        let means = row_means(data.as_ref())?;
        let centered = centered_rows(data.as_ref(), &means)?;
        let x = left_product(whitening.as_ref(), centered.as_ref())?;
        let scatter = if unit_variance {
            Some(column_gram(centered.as_ref())?)
        } else {
            None
        };
        (x, scatter)
    };
    let n = length as f64;
    let mut iterations = 0;
    let mut converged = false;
    let w = match approach {
        FastIcaApproach::Parallel => {
            // The start is decorrelated before the first iteration.
            let mut w = match &options.start {
                IcaStart::Unmixing(_) => {
                    symmetric_decorrelation(&random_rotation(k, &options.start, rng)?)?
                }
                start => random_rotation(k, start, rng)?,
            };
            for _ in 0..max_iterations {
                iterations += 1;
                let (update, mean_derivative) = parallel_update(&w, &x, |values, derivatives| {
                    contrast(kind, alpha, values, derivatives);
                })?;
                let update = update * faer::Scale(1.0 / n);
                let update = Mat::from_fn(k, k, |r, c| {
                    update[(r, c)] - mean_derivative[r] / n * w[(r, c)]
                });
                let next = symmetric_decorrelation(&update)?;
                let limit = (0..k)
                    .map(|r| {
                        ((0..k).map(|c| next[(r, c)] * w[(r, c)]).sum::<f64>().abs() - 1.0).abs()
                    })
                    .fold(0.0, f64::max);
                w = next;
                if limit < tolerance {
                    converged = true;
                    break;
                }
            }
            w
        }
        FastIcaApproach::Deflation => {
            let mut w = Mat::<f64>::zeros(k, k);
            converged = true;
            // The start has one normalized row per component. It is not
            // decorrelated before the first update.
            let start = match &options.start {
                IcaStart::Random => Mat::from_fn(k, k, |_, _| rng.gaussian()),
                start => random_rotation(k, start, rng)?,
            };
            for component in 0..k {
                let mut v: Vec<f64> = (0..k).map(|c| start[(component, c)]).collect();
                let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
                v.iter_mut().for_each(|a| *a /= norm);
                let mut taken = 0;
                let project = |v: &mut Vec<f64>, w: &Mat<f64>| {
                    for previous in 0..component {
                        let dot: f64 = (0..k).map(|c| v[c] * w[(previous, c)]).sum();
                        for c in 0..k {
                            v[c] -= dot * w[(previous, c)];
                        }
                    }
                    let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
                    v.iter_mut().for_each(|a| *a /= norm);
                };
                let mut done = false;
                for _ in 0..max_iterations {
                    taken += 1;
                    let (mut next, mean_derivative) = split_reduce(
                        0..length,
                        job_frames(k),
                        |range| {
                            let mut next = vec![0.0; k];
                            let mut mean_derivative = 0.0;
                            let mut values: Vec<f64> = range
                                .clone()
                                .map(|t| (0..k).map(|c| v[c] * x[(c, t)]).sum())
                                .collect();
                            let mut derivatives = vec![0.0; values.len()];
                            contrast(kind, alpha, &mut values, &mut derivatives);
                            for ((t, value), derivative) in range.zip(&values).zip(&derivatives) {
                                for (c, slot) in next.iter_mut().enumerate() {
                                    *slot += x[(c, t)] * value / n;
                                }
                                mean_derivative += derivative / n;
                            }
                            (next, mean_derivative)
                        },
                        |(mut next, sum): (Vec<f64>, f64), (other, more)| {
                            next.iter_mut().zip(&other).for_each(|(a, b)| *a += b);
                            (next, sum + more)
                        },
                    )?;
                    for c in 0..k {
                        next[c] -= mean_derivative * v[c];
                    }
                    project(&mut next, &w);
                    let similarity: f64 = next.iter().zip(&v).map(|(a, b)| a * b).sum();
                    v = next;
                    if (1.0 - similarity.abs()) < tolerance {
                        done = true;
                        break;
                    }
                }
                converged &= done;
                iterations = iterations.max(taken);
                for c in 0..k {
                    w[(component, c)] = v[c];
                }
            }
            w
        }
    };
    let mut weights = &w * &whitening;
    if mode == FastIcaWhitening::ArbitraryVariance {
        // The whitening carries a factor `√T`. Unscaled components leave it out.
        weights *= faer::Scale(1.0 / n.sqrt());
    }
    if let Some(scatter) = scatter {
        // The standard deviation of each source divides its row. It comes from
        // `w C wᵀ / n`, with the scatter `C` of the centered data.
        let spread = &weights * &scatter;
        for r in 0..k {
            let power: f64 = (0..k).map(|c| spread[(r, c)] * weights[(r, c)]).sum();
            let deviation = (power / n).sqrt();
            for c in 0..k {
                weights[(r, c)] /= deviation;
            }
        }
    }
    Ok((weights, iterations, converged))
}
