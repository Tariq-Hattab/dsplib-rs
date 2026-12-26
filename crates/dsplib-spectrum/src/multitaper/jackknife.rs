// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Adaptive taper weights and the jackknife variance of the log spectrum, after
//! Thomson and Chave (1991). Both take one full transform per taper. Follows
//! nitime.

use num_complex::Complex64;

use crate::Result;
use dsplib_core::invalid;
use dsplib_time_frequency::Sides;
use dsplib_utils::blocked_pairwise_sum;

/// Adaptive taper weights and their degrees of freedom.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveTaperWeights {
    /// One row of weights per taper, each over the kept bins.
    pub weights: Vec<f64>,
    /// The degrees of freedom at each kept bin.
    pub nu: Vec<f64>,
    /// Whether the weights converged within `max_iter` passes.
    pub converged: bool,
}

/// Bins with a power below `10^(-FLOOR_DB / 20)` of the largest stay out of the
/// adaptive passes.
const FLOOR_DB: f64 = 150.0;

/// The passes stop once the 95th percentile of the squared cost is below this.
const CONVERGED: f64 = 1e-12;

fn shape(yk: &[Complex64], tapers: usize) -> Result<usize> {
    if tapers == 0 || yk.is_empty() || !yk.len().is_multiple_of(tapers) {
        return Err(invalid(
            "tapered transforms need one row of the same length per eigenvalue",
        ));
    }
    Ok(yk.len() / tapers)
}

fn kept_bins(bins: usize, sides: Sides) -> usize {
    match sides {
        Sides::OneSided => bins / 2 + 1,
        Sides::TwoSided => bins,
    }
}

/// The squared magnitude, from the rounded magnitude.
fn power(value: Complex64) -> f64 {
    let size = value.re.hypot(value.im);
    size * size
}

/// The weighted mean power over tapers at each kept bin. `weight(k, f)` is the
/// weight of taper `k` at bin `f`.
fn auto_spectrum(
    rows: &[&[Complex64]],
    weight: impl Fn(usize, usize) -> f64,
    sides: Sides,
) -> Vec<f64> {
    let bins = rows[0].len();
    let mut spectrum: Vec<f64> = (0..kept_bins(bins, sides))
        .map(|bin| {
            let (mut total, mut norm) = (0.0, 0.0);
            for (taper, row) in rows.iter().enumerate() {
                let w = weight(taper, bin);
                let (re, im) = (w * row[bin].re, w * row[bin].im);
                total += re * re + im * im;
                norm += w.abs() * w.abs();
            }
            total / norm
        })
        .collect();
    if sides == Sides::OneSided {
        // Double the power between zero and Nyquist to include the negative frequencies.
        for value in &mut spectrum[1..bins.div_ceil(2)] {
            *value *= 2.0;
        }
    }
    spectrum
}

/// The 95th percentile, interpolated linearly between sorted values.
fn percentile_95(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let place = 0.95 * (values.len() - 1) as f64;
    let low = place.floor() as usize;
    let high = (low + 1).min(values.len() - 1);
    let (a, b, t) = (values[low], values[high], place - low as f64);
    if t >= 0.5 {
        b - (b - a) * (1.0 - t)
    } else {
        a + (b - a) * t
    }
}

fn adaptive_rows(
    rows: &[&[Complex64]],
    eigvals: &[f64],
    sides: Sides,
    max_iter: usize,
) -> AdaptiveTaperWeights {
    let tapers = eigvals.len();
    let bins = rows[0].len();
    let kept = kept_bins(bins, sides);
    if tapers < 3 {
        return AdaptiveTaperWeights {
            weights: eigvals
                .iter()
                .flat_map(|eig| std::iter::repeat_n(eig.sqrt(), kept))
                .collect(),
            nu: vec![2.0 * tapers as f64; kept],
            converged: true,
        };
    }
    let root: Vec<f64> = eigvals.iter().map(|eig| eig.sqrt()).collect();
    let fixed = auto_spectrum(rows, |taper, _| eigvals[taper], sides);
    let variance = blocked_pairwise_sum(&fixed) / bins as f64;
    let bias: Vec<f64> = eigvals.iter().map(|eig| (1.0 - eig) * variance).collect();
    // Start from the first two tapers.
    let start = auto_spectrum(&rows[..2], |taper, _| eigvals[taper], sides);
    let floor =
        start.iter().copied().fold(f64::NEG_INFINITY, f64::max) * 10.0_f64.powf(-FLOOR_DB / 20.0);
    let weight =
        |taper: usize, level: f64| root[taper] * level / (eigvals[taper] * level + bias[taper]);
    let adaptive: Vec<usize> = (0..kept).filter(|&bin| start[bin] >= floor).collect();
    let fold = if kept < bins { 2.0 } else { 1.0 };
    let mut level: Vec<f64> = adaptive.iter().map(|&bin| start[bin]).collect();
    let mut passed: Vec<f64> = level.clone();
    let mut converged = adaptive.is_empty();
    let mut cost = vec![0.0; adaptive.len()];
    for _ in 0..max_iter {
        if adaptive.is_empty() {
            break;
        }
        passed.copy_from_slice(&level);
        for (at, &bin) in adaptive.iter().enumerate() {
            let (mut total, mut norm) = (0.0, 0.0);
            for (taper, row) in rows.iter().enumerate() {
                let d = weight(taper, passed[at]);
                total += d * d * (power(row[bin]) * fold);
                norm += d * d;
            }
            level[at] = total / norm;
            let mut sum = 0.0;
            for (taper, row) in rows.iter().enumerate() {
                let below = eigvals[taper] * level[at] + bias[taper];
                sum += eigvals[taper] * (level[at] - power(row[bin]) * fold) / (below * below);
            }
            cost[at] = sum * sum;
        }
        if percentile_95(&mut cost) < CONVERGED {
            converged = true;
            break;
        }
    }
    let mut weights = vec![0.0; tapers * kept];
    for taper in 0..tapers {
        for bin in 0..kept {
            weights[taper * kept + bin] = weight(taper, start[bin]);
        }
        // Return the weights the last pass started from.
        for (at, &bin) in adaptive.iter().enumerate() {
            weights[taper * kept + bin] = weight(taper, passed[at]);
        }
    }
    let nu = (0..kept)
        .map(|bin| {
            2.0 * (0..tapers)
                .map(|taper| weights[taper * kept + bin].powi(2))
                .sum::<f64>()
        })
        .collect();
    AdaptiveTaperWeights {
        weights,
        nu,
        converged,
    }
}

fn checked<'a>(yk: &'a [Complex64], eigvals: &[f64]) -> Result<Vec<&'a [Complex64]>> {
    let bins = shape(yk, eigvals.len())?;
    if !eigvals.iter().all(|eig| eig.is_finite() && *eig > 0.0) {
        return Err(invalid("taper eigenvalues must be positive and finite"));
    }
    Ok(yk.chunks_exact(bins).collect())
}

/// Computes Thomson's adaptive weight of each taper at each bin.
///
/// `yk` holds one transform per eigenvalue (a taper's concentration), row after row. Fewer than
/// three give fixed weights. Matches nitime's `adaptive_weights`, whose default `max_iter` is 150.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `yk` does not
/// hold one row per eigenvalue or an eigenvalue is not positive and finite.
pub fn adaptive_taper_weights(
    yk: &[Complex64],
    eigvals: &[f64],
    sides: Sides,
    max_iter: usize,
) -> Result<AdaptiveTaperWeights> {
    Ok(adaptive_rows(
        &checked(yk, eigvals)?,
        eigvals,
        sides,
        max_iter,
    ))
}

/// Computes the variance of the log spectrum at each kept bin by leaving out one taper at a time.
///
/// `adaptive` weights each estimate by [`adaptive_taper_weights`] in at most 150 passes.
/// Matches nitime's `jackknifed_sdf_variance`, whose `adaptive` is true by default.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `yk` does not
/// hold one row per eigenvalue, fewer than two tapers are given, or an
/// eigenvalue is not positive and finite.
pub fn jackknife_log_variance(
    yk: &[Complex64],
    eigvals: &[f64],
    sides: Sides,
    adaptive: bool,
) -> Result<Vec<f64>> {
    let rows = checked(yk, eigvals)?;
    let tapers = eigvals.len();
    if tapers < 2 {
        return Err(invalid("a jackknife needs two or more tapers"));
    }
    let kept = kept_bins(rows[0].len(), sides);
    let mut logs: Vec<Vec<f64>> = Vec::with_capacity(tapers);
    for left_out in 0..tapers {
        let others: Vec<&[Complex64]> = (0..tapers)
            .filter(|&taper| taper != left_out)
            .map(|taper| rows[taper])
            .collect();
        let eigs: Vec<f64> = (0..tapers)
            .filter(|&taper| taper != left_out)
            .map(|taper| eigvals[taper])
            .collect();
        let spectrum = if adaptive {
            let weights = adaptive_rows(&others, &eigs, sides, 150).weights;
            auto_spectrum(&others, |taper, bin| weights[taper * kept + bin], sides)
        } else {
            auto_spectrum(&others, |taper, _| eigs[taper], sides)
        };
        logs.push(spectrum.into_iter().map(f64::ln).collect());
    }
    let count = tapers as f64;
    let factor = (count - 1.0).powi(2) / count / (count - 0.5);
    Ok((0..kept)
        .map(|bin| {
            let mean = logs.iter().map(|row| row[bin]).sum::<f64>() / count;
            let spread: f64 = logs.iter().map(|row| (row[bin] - mean).powi(2)).sum();
            spread * factor
        })
        .collect())
}
