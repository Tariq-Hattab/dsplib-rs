// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Kalman regression with a random walk for each coefficient.

use crate::{DspError, Result};
use dsplib_utils::linalg::{cholesky, cholesky_solve, symmetrize};

/// The regression's noise model.
#[derive(Debug, Clone, Copy)]
pub struct RegressionConfig<'a> {
    /// Per-sample variance added to each weight.
    pub process_variances: &'a [f64],
    /// Variance of the measurement.
    pub measurement_variance: f64,
    /// Initial variance of each weight. The initial mean is zero.
    pub initial_variances: &'a [f64],
    /// Whether to return the smoothed weights, which use later samples too.
    /// `false` returns the filtered ones.
    pub smooth: bool,
}

/// Fits `measurement[t] ≈ regressors[t] · w[t]` to each measurement with random-walk weights.
///
/// `regressors` is shared and row-major, one row per sample. Weights return in the same layout.
/// The gains are computed once. A common scale on the variances of `config` cancels.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when there is no measurement, sample or
/// weight, when the measurements differ in length, or when `regressors` or
/// the variances do not match them, or when a work array is too large.
/// Variances must be finite and nonnegative.
/// Returns [`DspError::Kernel`] for a nonpositive innovation variance or
/// a singular smoother prediction. Returns [`DspError::NonFinite`] when
/// a weight or innovation variance is not finite.
///
/// # Examples
///
/// The first sample observes only the first weight and the next sample only the second.
/// Each series has its own estimates. Read weight `j` at sample `t` from index `t * 2 + j`.
///
/// ```
/// use dsplib_state_space::kalman_regression::{RegressionConfig, track_weights_shared};
///
/// let config = RegressionConfig {
///     process_variances: &[0.0, 0.0],
///     measurement_variance: 1.0,
///     initial_variances: &[1.0, 1.0],
///     smooth: false,
/// };
/// let design = [1.0, 0.0, 0.0, 1.0];
/// let series: &[&[f64]] = &[&[2.0, 4.0], &[4.0, 6.0]];
/// let weights = track_weights_shared(series, &design, &config)?;
/// assert_eq!(weights[0], [1.0, 0.0, 1.0, 2.0]);
/// assert_eq!(weights[1], [2.0, 0.0, 2.0, 3.0]);
/// # Ok::<(), dsplib_state_space::DspError>(())
/// ```
pub fn track_weights_shared(
    measurements: &[&[f64]],
    regressors: &[f64],
    config: &RegressionConfig,
) -> Result<Vec<Vec<f64>>> {
    let n = config.process_variances.len();
    let count = measurements.first().map_or(0, |m| m.len());
    if n == 0
        || count == 0
        || measurements.iter().any(|m| m.len() != count)
        || count.checked_mul(n) != Some(regressors.len())
        || config.initial_variances.len() != n
    {
        return Err(DspError::Invalid(
            "the regression needs measurements of one length, one row of regressors per sample and one variance per weight"
                .into(),
        ));
    }
    let r = config.measurement_variance;
    if config
        .process_variances
        .iter()
        .chain(config.initial_variances)
        .chain([&r])
        .any(|&variance| variance < 0.0 || !variance.is_finite())
    {
        return Err(DspError::Invalid(
            "regression variances must be finite and nonnegative".into(),
        ));
    }
    let square = n.saturating_mul(n);
    dsplib_core::execution::bytes(square, size_of::<f64>())?;
    let smoother_len = if config.smooth {
        (count - 1).saturating_mul(square)
    } else {
        0
    };
    dsplib_core::execution::bytes(smoother_len, size_of::<f64>())?;
    let mut p = vec![0.0; square];
    for (index, variance) in config.initial_variances.iter().enumerate() {
        p[index * n + index] = *variance;
    }
    let mut pm = vec![0.0; square];
    let mut w = vec![0.0; n];
    let mut a = vec![0.0; square];
    let mut u = vec![0.0; n];
    let mut gains = vec![0.0; count * n];
    // Smoother gains J_t = P_t (P_t + Q)^-1, row-major per sample.
    let mut smoother = vec![0.0; smoother_len];
    let mut factor = vec![0.0; square];
    let mut column = vec![0.0; n];
    for time in 0..count {
        let h = &regressors[time * n..(time + 1) * n];
        pm.copy_from_slice(&p);
        for (index, variance) in config.process_variances.iter().enumerate() {
            pm[index * n + index] += variance;
        }
        for (wv, prow) in w.iter_mut().zip(pm.chunks_exact(n)) {
            *wv = prow.iter().zip(h).map(|(a, b)| a * b).sum();
        }
        let s = h.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>() + r;
        if !s.is_finite() {
            return Err(DspError::NonFinite("Kalman innovation variance"));
        }
        if s <= 0.0 {
            return Err(DspError::Kernel(
                "the innovation variance must be positive".into(),
            ));
        }
        let k = &mut gains[time * n..(time + 1) * n];
        for (kv, wv) in k.iter_mut().zip(&w) {
            *kv = wv / s;
        }
        // The Joseph update is (I - k hᵀ) Pm (I - k hᵀ)ᵀ + r k kᵀ. Here Pm is the predicted
        // covariance, k the gain, h the regressor and r the measurement variance. Symmetry gives
        // hᵀ Pm = wᵀ.
        for ((arow, prow), kr) in a.chunks_exact_mut(n).zip(pm.chunks_exact(n)).zip(k.iter()) {
            for ((slot, pv), wv) in arow.iter_mut().zip(prow).zip(&w) {
                *slot = pv - kr * wv;
            }
        }
        for (uv, arow) in u.iter_mut().zip(a.chunks_exact(n)) {
            *uv = arow.iter().zip(h).map(|(x, y)| x * y).sum();
        }
        for (((prow, arow), uv), kr) in p
            .chunks_exact_mut(n)
            .zip(a.chunks_exact(n))
            .zip(&u)
            .zip(k.iter())
        {
            for ((slot, av), kc) in prow.iter_mut().zip(arow).zip(k.iter()) {
                *slot = av - uv * kc + r * kr * kc;
            }
        }
        symmetrize(&mut p, n);
        if config.smooth && time + 1 < count {
            // J = P M^-1 with M = P + Q symmetric, so Jᵀ = M^-1 P, column by
            // column.
            pm.copy_from_slice(&p);
            for (index, variance) in config.process_variances.iter().enumerate() {
                pm[index * n + index] += variance;
            }
            cholesky(&pm, &mut factor, n)?;
            let target = &mut smoother[time * n * n..(time + 1) * n * n];
            for col in 0..n {
                // P is symmetric: its column is its row.
                column.copy_from_slice(&p[col * n..(col + 1) * n]);
                cholesky_solve(&factor, &mut column, n);
                for row in 0..n {
                    target[col * n + row] = column[row];
                }
            }
        }
    }

    // All measurements step through time together, so each sample's gains are
    // read once. Each result has the same bits as a separate pass.
    let mut results: Vec<Vec<f64>> = vec![vec![0.0; count * n]; measurements.len()];
    let mut states: Vec<Vec<f64>> = vec![vec![0.0; n]; measurements.len()];
    for time in 0..count {
        let h = &regressors[time * n..(time + 1) * n];
        let k = &gains[time * n..(time + 1) * n];
        for ((x, measurement), weights) in
            states.iter_mut().zip(measurements).zip(results.iter_mut())
        {
            let innovation =
                measurement[time] - h.iter().zip(x.iter()).map(|(a, b)| a * b).sum::<f64>();
            for (state, gain) in x.iter_mut().zip(k) {
                *state += gain * innovation;
            }
            weights[time * n..(time + 1) * n].copy_from_slice(x);
        }
    }
    if config.smooth {
        // Rauch-Tung-Striebel with an identity transition. The prediction of
        // sample t + 1 is the filtered state of t, which is still in place
        // when sample t is smoothed.
        let mut difference = vec![0.0; n];
        for time in (0..count.saturating_sub(1)).rev() {
            let gain = &smoother[time * n * n..(time + 1) * n * n];
            for weights in results.iter_mut() {
                let (here, next) = weights[time * n..(time + 2) * n].split_at_mut(n);
                for ((slot, s), f) in difference.iter_mut().zip(next.iter()).zip(here.iter()) {
                    *slot = s - f;
                }
                for (value, row) in here.iter_mut().zip(gain.chunks_exact(n)) {
                    let correction: f64 = row.iter().zip(&difference).map(|(g, x)| g * x).sum();
                    *value += correction;
                }
            }
        }
    }
    if !results
        .iter()
        .all(|weights| weights.iter().all(|value| value.is_finite()))
    {
        return Err(DspError::NonFinite("Kalman regression"));
    }
    Ok(results)
}
