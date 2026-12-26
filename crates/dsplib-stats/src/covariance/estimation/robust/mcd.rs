// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2007-2026 The scikit-learn developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The minimum covariance determinant (MCD), by the FAST-MCD search.

use faer::Mat;

use crate::Result;
use crate::covariance::estimation::matrix::{determinant, gram, is_finite};
use crate::covariance::symmetric_eigen;
use dsplib_core::invalid;
use dsplib_utils::MersenneTwister;

/// scikit-learn's `fast_logdet`: the logarithm of a positive determinant,
/// and minus infinity for any other.
fn log_determinant(matrix: &Mat<f64>) -> f64 {
    let (product, log) = determinant(matrix);
    if product > 0.0 {
        log
    } else {
        f64::NEG_INFINITY
    }
}

/// SciPy's `pinvh` with its default cutoff: eigenvalues at or below
/// `size * eps` times the largest absolute eigenvalue count as zero.
fn symmetric_pseudo_inverse(matrix: &Mat<f64>) -> Result<Mat<f64>> {
    let size = matrix.nrows();
    if !is_finite(matrix) {
        return Err(invalid(
            "a covariance of the minimum covariance determinant isn't finite",
        ));
    }
    let (values, vectors) = symmetric_eigen(matrix)?;
    let largest = values.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    let cutoff = size as f64 * f64::EPSILON * largest;
    let kept: Vec<usize> = (0..size).filter(|&k| values[k].abs() > cutoff).collect();
    Ok(Mat::from_fn(size, size, |r, c| {
        kept.iter()
            .map(|&k| vectors[(r, k)] * (1.0 / values[k]) * vectors[(c, k)])
            .sum()
    }))
}

/// One candidate of the minimum covariance determinant.
#[derive(Debug, Clone)]
struct McdCandidate {
    location: Vec<f64>,
    covariance: Mat<f64>,
    log_determinant: f64,
}

/// The mean and NumPy's `cov(bias=1)` of the `support` samples of `rows`.
fn support_moments(rows: &[Vec<f64>], support: &[usize]) -> (Vec<f64>, Mat<f64>) {
    let count = support.len() as f64;
    let location: Vec<f64> = rows
        .iter()
        .map(|row| support.iter().map(|&t| row[t]).sum::<f64>() / count)
        .collect();
    let picked: Vec<Vec<f64>> = rows
        .iter()
        .zip(&location)
        .map(|(row, mean)| support.iter().map(|&t| row[t] - mean).collect())
        .collect();
    (location, gram(&picked, 1.0 / count))
}

/// The `count` samples nearest to `location` under `precision`, in sample
/// order: NumPy's `argpartition` of the squared Mahalanobis distances.
fn nearest(rows: &[Vec<f64>], location: &[f64], precision: &Mat<f64>, count: usize) -> Vec<usize> {
    let size = rows.len();
    let frames = rows[0].len();
    let distances: Vec<f64> = (0..frames)
        .map(|t| {
            (0..size)
                .map(|c| {
                    let projected: f64 = (0..size)
                        .map(|r| (rows[r][t] - location[r]) * precision[(r, c)])
                        .sum();
                    projected * (rows[c][t] - location[c])
                })
                .sum()
        })
        .collect();
    smallest(&distances, count)
}

/// The indices of the `count` smallest `values`, ascending by index. A value
/// that isn't a number sorts last.
fn smallest(values: &[f64], count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    order.truncate(count);
    order.sort_unstable();
    order
}

/// Where a concentration run starts.
enum McdStart<'a> {
    /// Start with a random subset of samples.
    Support(&'a [usize]),
    /// Start with the samples closest to this candidate.
    Candidate(&'a McdCandidate),
}

/// NumPy's `isclose` with its default tolerances.
fn is_close(a: f64, b: f64) -> bool {
    if a.is_finite() && b.is_finite() {
        (a - b).abs() <= 1e-8 + 1e-5 * b.abs()
    } else {
        a == b
    }
}

/// scikit-learn's `_c_step`: move the support to the samples nearest to its
/// own mean and covariance, while the determinant falls, for `iterations`
/// steps at most.
fn concentrate(
    rows: &[Vec<f64>],
    support_size: usize,
    start: &McdStart<'_>,
    iterations: usize,
) -> Result<McdCandidate> {
    let support = match start {
        McdStart::Support(drawn) => {
            let mut drawn = drawn.to_vec();
            drawn.sort_unstable();
            drawn
        }
        McdStart::Candidate(candidate) => nearest(
            rows,
            &candidate.location,
            &symmetric_pseudo_inverse(&candidate.covariance)?,
            support_size,
        ),
    };
    let (location, covariance) = support_moments(rows, &support);
    let mut current = McdCandidate {
        location,
        log_determinant: log_determinant(&covariance),
        covariance,
    };
    let mut previous: Option<McdCandidate> = None;
    let mut previous_log = f64::INFINITY;
    let mut remaining = iterations;
    while current.log_determinant < previous_log
        && remaining > 0
        && !current.log_determinant.is_infinite()
    {
        let precision = symmetric_pseudo_inverse(&current.covariance)?;
        let support = nearest(rows, &current.location, &precision, support_size);
        let (location, covariance) = support_moments(rows, &support);
        previous_log = current.log_determinant;
        previous = Some(std::mem::replace(
            &mut current,
            McdCandidate {
                location,
                log_determinant: log_determinant(&covariance),
                covariance,
            },
        ));
        remaining -= 1;
    }
    let log = current.log_determinant;
    // scikit-learn's order of checks: the last one that holds decides.
    let mut keep_current = log.is_infinite().then_some(true);
    if is_close(log, previous_log) {
        keep_current = Some(true);
    } else if log > previous_log {
        keep_current = Some(false);
    }
    if remaining == 0 {
        keep_current = Some(true);
    }
    match (keep_current, previous) {
        (Some(true), _) => Ok(current),
        (Some(false), Some(previous)) => Ok(previous),
        _ => Err(invalid(
            "the minimum covariance determinant has no finite determinant to compare",
        )),
    }
}

/// The `count` candidates of least determinant, least first.
fn best(mut candidates: Vec<McdCandidate>, count: usize) -> Vec<McdCandidate> {
    candidates.sort_by(|a, b| a.log_determinant.total_cmp(&b.log_determinant));
    candidates.truncate(count);
    candidates
}

/// scikit-learn's `select_candidates` from `trials` drawn supports.
fn candidates_from_draws(
    rows: &[Vec<f64>],
    support_size: usize,
    trials: usize,
    count: usize,
    generator: &mut MersenneTwister,
) -> Result<Vec<McdCandidate>> {
    let frames = rows[0].len();
    let found = (0..trials)
        .map(|_| {
            let order = generator.permutation(frames);
            concentrate(
                rows,
                support_size,
                &McdStart::Support(&order[..support_size]),
                2,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(best(found, count))
}

/// scikit-learn's `select_candidates` from given candidates, each run for 30
/// steps at most.
fn candidates_from_estimates(
    rows: &[Vec<f64>],
    support_size: usize,
    starts: &[McdCandidate],
    count: usize,
) -> Result<Vec<McdCandidate>> {
    let found = starts
        .iter()
        .map(|start| concentrate(rows, support_size, &McdStart::Candidate(start), 30))
        .collect::<Result<Vec<_>>>()?;
    Ok(best(found, count))
}

/// The `picked` samples of `rows`, in that order.
fn take(rows: &[Vec<f64>], picked: &[usize]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row| picked.iter().map(|&t| row[t]).collect())
        .collect()
}

/// scikit-learn's `fast_mcd` for one channel: the mean and variance of the
/// samples nearest to the middle of the shortest half.
fn shortest_half_variance(row: &[f64], support_size: usize) -> Mat<f64> {
    let frames = row.len();
    let variance = |values: &[f64]| -> f64 {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64
    };
    if support_size >= frames {
        return Mat::from_fn(1, 1, |_, _| variance(row));
    }
    let mut sorted = row.to_vec();
    sorted.sort_by(f64::total_cmp);
    let widths: Vec<f64> = (0..frames - support_size)
        .map(|i| sorted[support_size + i] - sorted[i])
        .collect();
    let least = widths.iter().copied().fold(f64::INFINITY, f64::min);
    let middles: Vec<f64> = widths
        .iter()
        .enumerate()
        .filter(|(_, width)| **width == least)
        .map(|(i, _)| sorted[support_size + i] + sorted[i])
        .collect();
    let location = 0.5 * (middles.iter().sum::<f64>() / middles.len() as f64);
    let offsets: Vec<f64> = row.iter().map(|v| (v - location).abs()).collect();
    let support: Vec<f64> = smallest(&offsets, support_size)
        .iter()
        .map(|&t| row[t])
        .collect();
    Mat::from_fn(1, 1, |_, _| variance(&support))
}

/// scikit-learn's `fast_mcd`: the covariance of the `support_fraction` of the
/// samples whose covariance has the least determinant, found from supports
/// that `generator` draws.
pub(in crate::covariance::estimation) fn fast_mcd(
    rows: &[Vec<f64>],
    support_fraction: Option<f64>,
    generator: &mut MersenneTwister,
) -> Result<Mat<f64>> {
    let (features, frames) = (rows.len(), rows[0].len());
    let support_size = match support_fraction {
        None => (0.5 * (frames + features + 1) as f64).ceil() as usize,
        Some(fraction) => (fraction * frames as f64) as usize,
    }
    .min(frames);
    if support_size == 0 {
        return Err(invalid(
            "the support of the minimum covariance determinant holds no sample",
        ));
    }
    if features == 1 {
        return Ok(shortest_half_variance(&rows[0], support_size));
    }
    let share = support_size as f64 / frames as f64;
    if frames <= 500 {
        let starts = candidates_from_draws(rows, support_size, 30, 10, generator)?;
        let found = candidates_from_estimates(rows, support_size, &starts, 1)?;
        return Ok(found[0].covariance.clone());
    }
    // Divide 500 draws between subsets of roughly 300 samples. Round down to whole draws
    // and take at least 10 per subset.
    let subsets = frames / 300;
    let subset_frames = frames / subsets;
    let shuffled = generator.permutation(frames);
    let subset_support = (subset_frames as f64 * share).ceil() as usize;
    let trials = (500 / subsets).max(10);
    let mut pooled = Vec::with_capacity(subsets * 10);
    for subset in 0..subsets {
        let low = subset * subset_frames;
        let part = take(rows, &shuffled[low..low + subset_frames]);
        pooled.extend(candidates_from_draws(
            &part,
            subset_support,
            trials,
            10,
            generator,
        )?);
    }
    // The candidates run on a merged set of 1500 samples at most.
    let merged_frames = frames.min(1500);
    let merged_support = (merged_frames as f64 * share).ceil() as usize;
    let selection = generator.permutation(frames);
    let merged = take(rows, &selection[..merged_frames]);
    let merged_count = if frames > 1500 { 10 } else { 1 };
    let found = candidates_from_estimates(&merged, merged_support, &pooled, merged_count)?;
    if frames < 1500 {
        return Ok(found[0].covariance.clone());
    }
    let last = candidates_from_estimates(rows, support_size, &found, 1)?;
    Ok(last[0].covariance.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_positive_determinant_has_a_logarithm() {
        let negative = Mat::from_fn(2, 2, |r, c| [[0.0, 1.0], [1.0, 0.0]][r][c]);
        assert_eq!(log_determinant(&negative), f64::NEG_INFINITY);
        assert_eq!(log_determinant(&Mat::zeros(2, 2)), f64::NEG_INFINITY);
    }
}
