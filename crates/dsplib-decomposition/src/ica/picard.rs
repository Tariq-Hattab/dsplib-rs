// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2016 Picard
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Picard, ported from python-picard 0.8.2. It maximizes the Infomax likelihood with
//! preconditioned steps of the limited-memory Broyden-Fletcher-Goldfarb-Shanno
//! (L-BFGS) method.

use faer::Mat;

use super::fastica::parallel_update;
use super::fit::Trained;
use super::orthogonalization::{all_finite, random_rotation, symmetric_decorrelation};
use super::{IcaOptions, PicardDensity, PicardSourceDensity};
use crate::products::{centered_rows, column_product, each_column_part, left_product, row_means};
use crate::{DspError, Result};
use dsplib_core::execution::workers::{job_frames, split_reduce};
use dsplib_core::invalid;
use dsplib_utils::random::SeededRng;
use dsplib_utils::{map_in_place, tanh_in_place};

/// Returns an error when a value is infinite or NaN.
fn check_finite(values: &Mat<f64>) -> Result<()> {
    if all_finite(values) {
        Ok(())
    } else {
        Err(DspError::NonFinite("Picard iteration"))
    }
}

/// The density shared by the line search and both score updates.
#[derive(Clone, Copy)]
pub(super) enum Density<'a> {
    Tanh(f64),
    Exp(f64),
    Cube,
    Custom(&'a dyn PicardSourceDensity),
}

impl Density<'_> {
    pub(super) fn new(kind: PicardDensity, alpha: Option<f64>) -> Result<Self> {
        let alpha = match (kind, alpha) {
            (PicardDensity::Cube, Some(_)) => {
                return Err(invalid("the cube density has no alpha"));
            }
            (PicardDensity::Exp, None) => 0.1,
            (_, alpha) => alpha.unwrap_or(1.0),
        };
        if !(alpha.is_finite() && alpha > 0.0) {
            return Err(invalid(
                "the Picard density alpha must be finite and positive",
            ));
        }
        Ok(match kind {
            PicardDensity::Tanh => Self::Tanh(alpha),
            PicardDensity::Exp => Self::Exp(alpha),
            PicardDensity::Cube => Self::Cube,
        })
    }

    /// Replaces each `y` of `values` by its negative log-density, up to a constant. The
    /// tanh density computes `ln(1 + e)` for four values at a time. That differs from
    /// `ln_1p(e)` by rounding.
    fn log_likelihoods(self, values: &mut [f64]) {
        match self {
            Self::Custom(density) => {
                for value in values {
                    *value = density.negative_log_density(*value);
                }
            }
            Self::Tanh(alpha) => map_in_place(values, |y| {
                let a = y.abs();
                a + ((a * (-2.0 * alpha)).exp() + 1.0).ln() / alpha
            }),
            Self::Exp(alpha) => values
                .iter_mut()
                .for_each(|y| *y = -(-alpha * *y * *y / 2.0).exp() / alpha),
            Self::Cube => values.iter_mut().for_each(|y| *y = y.powi(4) / 4.0),
        }
    }

    /// Replaces each `y` of `values` by the score and writes its derivative to
    /// the same place of `derivatives`.
    fn score(self, values: &mut [f64], derivatives: &mut [f64]) {
        match self {
            Self::Custom(density) => {
                for (value, derivative) in values.iter_mut().zip(derivatives) {
                    (*value, *derivative) = density.score(*value);
                }
            }
            Self::Tanh(alpha) => {
                values.iter_mut().for_each(|y| *y *= alpha);
                tanh_in_place(values);
                for (s, derivative) in values.iter().zip(derivatives) {
                    *derivative = alpha - alpha * (s * s);
                }
            }
            Self::Exp(alpha) => {
                for (y, derivative) in values.iter_mut().zip(derivatives) {
                    let k = (-alpha / 2.0 * *y * *y).exp();
                    *derivative = (1.0 - alpha * *y * *y) * k;
                    *y *= k;
                }
            }
            Self::Cube => {
                for (y, derivative) in values.iter_mut().zip(derivatives) {
                    *derivative = 3.0 * *y * *y;
                    *y = *y * *y * *y;
                }
            }
        }
    }
}

/// Returns `exp(A)` by scaling and squaring a Taylor series of `terms` terms. `A` is
/// halved until its largest absolute row sum is at most `bound`. An antisymmetric `A`
/// gives a rotation.
fn matrix_exponential(a: &Mat<f64>, bound: f64, terms: usize) -> Result<Mat<f64>> {
    let k = a.nrows();
    let norm = (0..k)
        .map(|r| (0..k).map(|c| a[(r, c)].abs()).sum::<f64>())
        .fold(0.0, f64::max);
    // An infinite ratio would saturate the integer conversion and run billions of steps.
    if !(norm / bound).is_finite() {
        return Err(DspError::NonFinite("Picard rotation scale"));
    }
    let squarings = if norm > bound {
        (norm / bound).log2().ceil() as i32
    } else {
        0
    };
    let scaled = a * faer::Scale(0.5_f64.powi(squarings));
    let mut result = Mat::<f64>::identity(k, k);
    let mut term = Mat::<f64>::identity(k, k);
    for n in 1..=terms {
        term = (&term * &scaled) * faer::Scale(1.0 / n as f64);
        result = &result + &term;
    }
    for _ in 0..squarings {
        result = &result * &result;
    }
    Ok(result)
}

/// A line-search outcome: whether the loss fell, the new sources and
/// weights, their loss and the step taken.
type Step = (bool, Mat<f64>, Mat<f64>, f64, Mat<f64>);

struct PicardState<'a> {
    density: Density<'a>,
    signs: &'a [f64],
    ortho: bool,
    extended: bool,
}

impl PicardState<'_> {
    /// Returns the negative log-likelihood of the sources `y` under the weights `w`.
    fn loss(&self, y: &Mat<f64>, w: &Mat<f64>) -> Result<f64> {
        let (k, length) = (y.nrows(), y.ncols());
        let mut total = if self.ortho {
            0.0
        } else {
            let lu = w.partial_piv_lu();
            let determinant: f64 = (0..k).map(|i| lu.U()[(i, i)].abs().ln()).sum();
            -determinant
        };
        let (sums, squares) = split_reduce(
            0..length,
            job_frames(k),
            |range| {
                let mut sums = vec![0.0; k];
                let mut squares = vec![0.0; k];
                let mut column = vec![0.0; k];
                for t in range {
                    for (r, value) in column.iter_mut().enumerate() {
                        *value = y[(r, t)];
                        squares[r] += *value * *value;
                    }
                    self.density.log_likelihoods(&mut column);
                    sums.iter_mut()
                        .zip(&column)
                        .for_each(|(sum, value)| *sum += value);
                }
                (sums, squares)
            },
            |(mut sums, mut squares): (Vec<f64>, Vec<f64>), (other, more)| {
                sums.iter_mut().zip(&other).for_each(|(a, b)| *a += b);
                squares.iter_mut().zip(&more).for_each(|(a, b)| *a += b);
                (sums, squares)
            },
        )?;
        if matches!(self.density, Density::Custom(_)) && sums.iter().any(|s| !s.is_finite()) {
            return Err(DspError::NonFinite("Picard negative log-density"));
        }
        for r in 0..k {
            total += self.signs[r] * sums[r] / length as f64;
            if self.extended && !self.ortho {
                total += 0.5 * squares[r] / length as f64;
            }
        }
        Ok(total)
    }
}

/// Runs Picard on the whitened data. `whitening` is `None` for data that are taken as
/// white. Returns weights on the PCA data with the whitening and the start folded in.
pub(super) fn picard(
    data: &Mat<f64>,
    whitening: Option<&Mat<f64>>,
    density: Density<'_>,
    ortho: bool,
    extended: bool,
    options: &IcaOptions,
    rng: &mut SeededRng,
) -> Result<Trained> {
    let settings = &options.picard;
    let memory = settings.memory;
    let lambda_min = settings.lambda_min;
    let (expm_norm, expm_terms) = (settings.expm_norm, settings.expm_terms);
    if settings.line_search_tries == 0
        || settings.fallback_line_search_tries == 0
        || !lambda_min.is_finite()
        || !(expm_norm.is_finite() && expm_norm > 0.0)
        || expm_terms == 0
    {
        return Err(invalid(
            "Picard needs at least one line-search try, a finite lambda_min, a positive \
             expm_norm and an expm_terms of at least 1",
        ));
    }
    let (k, length) = (data.nrows(), data.ncols());
    let n = length as f64;
    let max_iterations = options.max_iterations.unwrap_or(500);
    let tolerance = options.tolerance.unwrap_or(1e-7);
    let mut start = random_rotation(k, &options.start, rng)?;
    let centered = if settings.centering {
        let means = row_means(data.as_ref())?;
        centered_rows(data.as_ref(), &means)?
    } else {
        data.clone()
    };
    let whitened = whitening.is_some();
    let whitening = match whitening {
        Some(whitening) => whitening.clone(),
        None => Mat::<f64>::identity(k, k),
    };
    let mut y = match settings.fastica_iterations {
        None => left_product((&start * &whitening).as_ref(), centered.as_ref())?,
        Some(count) => {
            // Plain FastICA steps with the density's score, from the decorrelated
            // start.
            let x = left_product(whitening.as_ref(), centered.as_ref())?;
            start = symmetric_decorrelation(&start)?;
            for _ in 0..count {
                let (update, derivatives) = parallel_update(&start, &x, |values, derivatives| {
                    density.score(values, derivatives);
                })?;
                let next = Mat::from_fn(k, k, |r, c| {
                    update[(r, c)] / n - derivatives[r] / n * start[(r, c)]
                });
                if matches!(density, Density::Custom(_)) {
                    check_finite(&next)?;
                }
                start = symmetric_decorrelation(&next)?;
            }
            left_product(start.as_ref(), x.as_ref())?
        }
    };
    drop(centered);
    // The covariance is the identity after whitening. Without whitening it holds
    // the second moments of the input.
    let covariance = if extended && !whitened {
        Some(column_product(y.as_ref(), y.as_ref())? * faer::Scale(1.0 / n))
    } else {
        None
    };
    let mut w = Mat::<f64>::identity(k, k);
    let mut signs = vec![1.0; k];
    let mut old_signs = signs.clone();
    let mut s_list: Vec<Mat<f64>> = Vec::new();
    let mut y_list: Vec<Mat<f64>> = Vec::new();
    let mut r_list: Vec<f64> = Vec::new();
    let mut current_loss = Some(
        PicardState {
            density,
            signs: &signs,
            ortho,
            extended,
        }
        .loss(&y, &w)?,
    );
    let mut covariance_c = match &covariance {
        Some(covariance) => covariance.clone(),
        None => Mat::<f64>::identity(k, k),
    };
    let mut direction = Mat::<f64>::zeros(k, k);
    let mut previous_gradient: Option<Mat<f64>> = None;
    let mut converged = false;
    let mut iterations = 0;
    for iteration in 0..max_iterations {
        iterations = iteration;
        // The score over the first `k` rows, its derivative over the rest.
        let mut scores = Mat::<f64>::zeros(2 * k, length);
        each_column_part(scores.as_mut(), job_frames(3 * k), |first, mut part| {
            let (mut values, mut derivatives) = (vec![0.0; k], vec![0.0; k]);
            for column in 0..part.ncols() {
                for (r, value) in values.iter_mut().enumerate() {
                    *value = y[(r, first + column)];
                }
                density.score(&mut values, &mut derivatives);
                for r in 0..k {
                    part[(r, column)] = values[r];
                    part[(k + r, column)] = derivatives[r];
                }
            }
        })?;
        if matches!(density, Density::Custom(_)) {
            check_finite(&scores)?;
        }
        let mut gradient = column_product(scores.subrows(0, k), y.as_ref())? * faer::Scale(1.0 / n);
        let mut sign_change = false;
        if extended {
            let derivative_means = row_means(scores.subrows(k, k))?;
            for r in 0..k {
                let mean_derivative = derivative_means[r];
                let kappa = mean_derivative * covariance_c[(r, r)] - gradient[(r, r)];
                signs[r] = if kappa > 0.0 {
                    1.0
                } else if kappa < 0.0 {
                    -1.0
                } else {
                    0.0
                };
            }
            // Keep python-picard's first step for built-in densities. For
            // custom densities both losses must use the same signs, even
            // on the first step, so an additive constant cancels.
            if iteration > 0 || matches!(density, Density::Custom(_)) {
                sign_change = signs != old_signs;
            }
            old_signs.clone_from(&signs);
            for r in 0..k {
                for c in 0..k {
                    gradient[(r, c)] *= signs[r];
                }
            }
            if !ortho {
                gradient = &gradient + &covariance_c;
            }
            let shift = if ortho { 0.0 } else { 1.0 };
            each_column_part(scores.as_mut(), job_frames(2 * k), |_, mut part| {
                for column in 0..part.ncols() {
                    for r in 0..k {
                        part[(k + r, column)] = part[(k + r, column)] * signs[r] + shift;
                    }
                }
            })?;
        }
        let h_off: Vec<f64> = if ortho {
            (0..k).map(|r| gradient[(r, r)]).collect()
        } else {
            vec![1.0; k]
        };
        let hessian = if ortho {
            let mean = row_means(scores.subrows(k, k))?;
            Mat::from_fn(k, k, |r, c| {
                // A NaN stays in place.
                let value = 0.5 * (mean[r] + mean[c] - h_off[r] - h_off[c]);
                if value < lambda_min {
                    lambda_min
                } else {
                    value
                }
            })
        } else {
            let mut squares = Mat::<f64>::zeros(k, length);
            each_column_part(squares.as_mut(), job_frames(2 * k), |first, mut part| {
                for column in 0..part.ncols() {
                    for r in 0..k {
                        let value = y[(r, first + column)];
                        part[(r, column)] = value * value;
                    }
                }
            })?;
            let mut h =
                column_product(scores.subrows(k, k), squares.as_ref())? * faer::Scale(1.0 / n);
            // Shift the 2x2 blocks' small eigenvalues up to lambda_min.
            let raw = h.clone();
            for r in 0..k {
                for c in 0..k {
                    if r == c {
                        continue;
                    }
                    let discriminant =
                        ((raw[(r, c)] - raw[(c, r)]).powi(2) + 4.0 * h_off[r] * h_off[c]).sqrt();
                    let eigenvalue = 0.5 * (raw[(r, c)] + raw[(c, r)] - discriminant);
                    if eigenvalue < lambda_min {
                        h[(r, c)] += lambda_min - eigenvalue;
                    }
                }
            }
            h
        };
        check_finite(&gradient)?;
        check_finite(&hessian)?;
        if ortho {
            gradient = Mat::from_fn(k, k, |r, c| 0.5 * (gradient[(r, c)] - gradient[(c, r)]));
        } else {
            for r in 0..k {
                gradient[(r, r)] -= 1.0;
            }
        }
        let gradient_norm = (0..k)
            .flat_map(|r| (0..k).map(move |c| (r, c)))
            .map(|(r, c)| gradient[(r, c)].abs())
            .fold(0.0, f64::max);
        if gradient_norm < tolerance {
            converged = true;
            break;
        }
        if let Some(old) = &previous_gradient {
            let change = &gradient - old;
            let inner: f64 = (0..k)
                .flat_map(|r| (0..k).map(move |c| (r, c)))
                .map(|(r, c)| direction[(r, c)] * change[(r, c)])
                .sum();
            s_list.push(direction.clone());
            y_list.push(change);
            r_list.push(1.0 / inner);
            if s_list.len() > memory {
                s_list.remove(0);
                y_list.remove(0);
                r_list.remove(0);
            }
        }
        previous_gradient = Some(gradient.clone());
        if extended && sign_change {
            current_loss = None;
            s_list.clear();
            y_list.clear();
            r_list.clear();
        }
        // L-BFGS two-loop recursion with the block-diagonal Hessian.
        let inner = |a: &Mat<f64>, b: &Mat<f64>| -> f64 {
            (0..k)
                .flat_map(|r| (0..k).map(move |c| (r, c)))
                .map(|(r, c)| a[(r, c)] * b[(r, c)])
                .sum()
        };
        let mut q = gradient.clone();
        let mut alphas = Vec::with_capacity(s_list.len());
        for ((s, yv), rho) in s_list.iter().zip(&y_list).zip(&r_list).rev() {
            let alpha = rho * inner(s, &q);
            alphas.push(alpha);
            q = &q - yv * faer::Scale(alpha);
        }
        let mut z = if ortho {
            let z = Mat::from_fn(k, k, |r, c| q[(r, c)] / hessian[(r, c)]);
            Mat::from_fn(k, k, |r, c| 0.5 * (z[(r, c)] - z[(c, r)]))
        } else {
            Mat::from_fn(k, k, |r, c| {
                let determinant = hessian[(r, c)] * hessian[(c, r)] - h_off[r] * h_off[c];
                (hessian[(c, r)] * q[(r, c)] - h_off[r] * q[(c, r)]) / determinant
            })
        };
        for (((s, yv), rho), alpha) in s_list
            .iter()
            .zip(&y_list)
            .zip(&r_list)
            .zip(alphas.iter().rev())
        {
            let beta = rho * inner(yv, &z);
            z = &z + s * faer::Scale(alpha - beta);
        }
        let mut proposal = z * faer::Scale(-1.0);
        let state = PicardState {
            density,
            signs: &signs,
            ortho,
            extended,
        };
        let reference = match current_loss {
            Some(loss) => loss,
            None => state.loss(&y, &w)?,
        };
        let search = |step_direction: &Mat<f64>, tries: usize| -> Result<Step> {
            let mut alpha = 1.0;
            let mut last = None;
            for _ in 0..tries {
                let scaled = step_direction * faer::Scale(alpha);
                let transform = if ortho {
                    matrix_exponential(&scaled, expm_norm, expm_terms)?
                } else {
                    Mat::<f64>::identity(k, k) + &scaled
                };
                let y_new = left_product(transform.as_ref(), y.as_ref())?;
                check_finite(&y_new)?;
                let w_new = &transform * &w;
                let loss = state.loss(&y_new, &w_new)?;
                if loss.is_finite() && loss < reference {
                    return Ok((true, y_new, w_new, loss, scaled));
                }
                last = Some((y_new, w_new, loss, scaled));
                alpha /= 2.0;
            }
            let (y_new, w_new, loss, scaled) =
                last.ok_or_else(|| invalid("the line search needs at least one try"))?;
            // After the last failed trial, return its sources and weights with half its step.
            Ok((false, y_new, w_new, loss, scaled * faer::Scale(0.5)))
        };
        let (found, mut y_new, mut w_new, mut loss, mut taken) =
            search(&proposal, settings.line_search_tries)?;
        if !found {
            proposal = gradient * faer::Scale(-1.0);
            s_list.clear();
            y_list.clear();
            r_list.clear();
            (_, y_new, w_new, loss, taken) =
                search(&proposal, settings.fallback_line_search_tries)?;
        }
        y = y_new;
        w = w_new;
        direction = taken;
        if extended {
            covariance_c = match &covariance {
                Some(covariance) => &w * covariance * w.transpose(),
                None => &w * w.transpose(),
            };
        }
        current_loss = Some(loss);
    }
    let weights = &w * (&start * &whitening);
    Ok((weights, iterations, converged, extended.then_some(signs)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_overflowing_rotation_scale_returns_an_error() {
        let a = Mat::from_fn(2, 2, |r, c| (r as f64 - c as f64) * f64::MAX);
        assert!(matches!(
            matrix_exponential(&a, 0.5, 20),
            Err(DspError::NonFinite(_))
        ));
    }

    #[test]
    fn the_matrix_exponential_of_an_antisymmetric_matrix_is_a_rotation() {
        let a = Mat::from_fn(3, 3, |r, c| {
            [[0.0, 1.3, -0.4], [-1.3, 0.0, 2.1], [0.4, -2.1, 0.0]][r][c]
        });
        let e = matrix_exponential(&a, 0.5, 20).unwrap();
        let product = &e * e.transpose();
        for r in 0..3 {
            for c in 0..3 {
                assert!((product[(r, c)] - f64::from(u8::from(r == c))).abs() < 1e-13);
            }
        }
    }
}
