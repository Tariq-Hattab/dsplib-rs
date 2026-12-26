// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2013 Christian Kothe
// SPDX-FileCopyrightText: 2019 nbara
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: GPL-3.0-or-later AND BSD-3-Clause

//! Estimates the mean and standard deviation of a truncated generalized Gaussian.
//!
//! Selects the fit that minimizes the Kullback-Leibler divergence from the sample histogram.
//! Ported from `fit_eeg_distribution` of meegkit 0.2.0, which follows Kothe's `clean_rawdata`.

use serde::{Deserialize, Serialize};

use crate::{DspError, Result};

/// Settings for [`fit_clean_distribution`]. Defaults match meegkit and `clean_rawdata`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CleanDistributionOptions {
    /// Minimum fraction of samples assumed to be clean. The default is 0.25.
    pub min_clean_fraction: f64,
    /// Maximum fraction of samples below the clean range. The default is 0.1.
    pub max_dropout_fraction: f64,
    /// Lower and upper quantiles of the clean distribution used for fitting.
    /// Both must lie strictly between zero and one, in increasing order. Defaults to (0.022, 0.6).
    pub fit_quantiles: (f64, f64),
    /// Positive increments for the start and width of each candidate interval.
    /// Both are fractions of the sample count and default to 0.01.
    pub step_sizes: (f64, f64),
    /// Positive, finite shape parameters to try. The default grid has 13 values
    /// evenly spaced from 1.7 to 3.5.
    pub shapes: Vec<f64>,
    /// Minimum sample count. The default is 10. Zero sets the minimum to one.
    #[serde(default = "default_min_values")]
    pub min_values: usize,
}

fn default_min_values() -> usize {
    10
}

impl Default for CleanDistributionOptions {
    fn default() -> Self {
        Self {
            min_clean_fraction: 0.25,
            max_dropout_fraction: 0.1,
            fit_quantiles: (0.022, 0.6),
            step_sizes: (0.01, 0.01),
            // 13 evenly spaced shapes. The last is exactly 3.5.
            shapes: (0..13)
                .map(|k| {
                    if k == 12 {
                        3.5
                    } else {
                        f64::from(k) * ((3.5 - 1.7) / 12.0) + 1.7
                    }
                })
                .collect(),
            min_values: default_min_values(),
        }
    }
}

/// The fitted clean distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CleanDistribution {
    /// The mean.
    pub mean: f64,
    /// The standard deviation.
    pub deviation: f64,
    /// The generalized Gaussian's scale.
    pub scale: f64,
    /// The generalized Gaussian's shape.
    pub shape: f64,
}

/// Returns evenly spaced values from `start` up to but excluding `stop`.
/// Value `i` is `start + i * ((start + step) - start)`, as in NumPy's `arange`.
#[must_use]
fn stepped_range(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let count = ((stop - start) / step).ceil().max(0.0) as usize;
    let delta = (start + step) - start;
    (0..count).map(|i| start + i as f64 * delta).collect()
}

/// Fits the clean distribution of `values`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when there are fewer than `min_values` values, a value
/// is not finite, an option is out of range, or no candidate fits.
pub fn fit_clean_distribution(
    values: &[f64],
    options: &CleanDistributionOptions,
) -> Result<CleanDistribution> {
    let invalid = |message: &str| DspError::Invalid(message.to_string());
    if values.len() < options.min_values.max(1) || !values.iter().all(|v| v.is_finite()) {
        return Err(DspError::Invalid(format!(
            "a clean distribution fit needs {} or more finite values",
            options.min_values.max(1)
        )));
    }
    let (low_quantile, high_quantile) = options.fit_quantiles;
    if !(0.0 < low_quantile && low_quantile < high_quantile && high_quantile < 1.0)
        || options.shapes.is_empty()
        || options.shapes.iter().any(|b| !(b.is_finite() && *b > 0.0))
        || !(options.step_sizes.0 > 0.0 && options.step_sizes.1 > 0.0)
        || !(options.min_clean_fraction >= 0.0 && options.max_dropout_fraction >= 0.0)
    {
        return Err(invalid(
            "the fit needs ordered quantiles in (0, 1), positive shapes and positive steps",
        ));
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let count = n as f64;
    // The truncation bounds and density scale of each shape.
    let bounds: Vec<(f64, f64)> = options
        .shapes
        .iter()
        .map(|&shape| {
            let bound = |q: f64| {
                let sign = (q - 0.5).signum();
                let inverse = puruspe::invgammp(sign * (2.0 * q - 1.0), 1.0 / shape);
                sign * inverse.powf(1.0 / shape)
            };
            (bound(low_quantile), bound(high_quantile))
        })
        .collect();
    let rescale: Vec<f64> = options
        .shapes
        .iter()
        .map(|&shape| shape / (2.0 * puruspe::gamma(1.0 / shape)))
        .collect();
    let max_width = high_quantile - low_quantile;
    let min_width = options.min_clean_fraction * max_width;
    let starts: Vec<usize> = stepped_range(
        low_quantile,
        low_quantile + options.max_dropout_fraction + options.step_sizes.0 * 1e-9,
        options.step_sizes.0,
    )
    .into_iter()
    .map(|fraction| (count * fraction).round_ties_even() as usize)
    .collect();
    let rows = (count * max_width).round_ties_even() as usize;
    if starts.is_empty() || rows < 2 || starts.iter().any(|&s| s + rows > n) {
        return Err(invalid("an interval of the fit extends past the values"));
    }
    // Each candidate interval's values less its first value, one column per start.
    let bases: Vec<f64> = starts.iter().map(|&s| sorted[s]).collect();
    let shifted: Vec<Vec<f64>> = starts
        .iter()
        .zip(&bases)
        .map(|(&s, &base)| sorted[s..s + rows].iter().map(|v| v - base).collect())
        .collect();
    let widths: Vec<usize> = stepped_range(
        max_width,
        min_width - options.step_sizes.1 * 1e-9,
        -options.step_sizes.1,
    )
    .into_iter()
    .map(|fraction| (count * fraction).round_ties_even() as usize)
    .collect();
    let mut best: Option<(f64, usize, f64, f64)> = None;
    for &m in &widths {
        if m > rows {
            continue;
        }
        if m == 0 {
            // A zero width wins over every other candidate. Take the first shape at
            // the first start, over all rows. This matches meegkit.
            if best.is_none_or(|(value, ..)| value > f64::NEG_INFINITY) {
                best = Some((f64::NEG_INFINITY, 0, bases[0], shifted[0][rows - 1]));
            }
            continue;
        }
        let bins = (3.0 * (1.0 + m as f64 / 2.0).log2()).round_ties_even() as usize;
        // The log of each column's histogram over bins 0 to `bins - 1`, the
        // last bin open above.
        let log_counts: Vec<Vec<f64>> = shifted
            .iter()
            .map(|column| {
                let factor = bins as f64 / column[m - 1];
                let mut counts = vec![0.0_f64; bins];
                for value in &column[..m] {
                    let h = value * factor;
                    if h.is_finite() {
                        counts[(h as usize).min(bins - 1)] += 1.0;
                    }
                }
                counts.iter().map(|c| (c + 0.01).ln()).collect()
            })
            .collect();
        for (k, &shape) in options.shapes.iter().enumerate() {
            let (lower, upper) = bounds[k];
            let mut p: Vec<f64> = (0..bins)
                .map(|bin| {
                    let x = lower + (bin as f64 + 0.5) / bins as f64 * (upper - lower);
                    (-x.abs().powf(shape)).exp() * rescale[k]
                })
                .collect();
            let total: f64 = p.iter().sum();
            for value in &mut p {
                *value /= total;
            }
            let (column, divergence) = log_counts
                .iter()
                .map(|log_q| {
                    p.iter()
                        .zip(log_q)
                        .map(|(pi, lq)| pi * (pi.ln() - lq))
                        .sum::<f64>()
                        + (m as f64).ln()
                })
                .enumerate()
                .fold(
                    (0, f64::INFINITY),
                    |(bi, bv), (i, v)| {
                        if v < bv { (i, v) } else { (bi, bv) }
                    },
                );
            if best.is_none_or(|(value, ..)| divergence < value) {
                best = Some((divergence, k, bases[column], shifted[column][m - 1]));
            }
        }
    }
    let Some((_, k, lower_value, span)) = best else {
        return Err(invalid("no candidate interval fits the values"));
    };
    let (lower, upper) = bounds[k];
    let shape = options.shapes[k];
    let scale = span / (upper - lower);
    let mean = lower_value - lower * scale;
    let deviation =
        (scale * scale * puruspe::gamma(3.0 / shape) / puruspe::gamma(1.0 / shape)).sqrt();
    Ok(CleanDistribution {
        mean,
        deviation,
        scale,
        shape,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsplib_utils::SeededRng;

    #[test]
    fn the_fewest_values_is_a_setting() {
        let values: Vec<f64> = (0..12).map(|k| f64::from(k).sin()).collect();
        let default = CleanDistributionOptions::default();
        assert!(fit_clean_distribution(&values[..9], &default).is_err());
        let strict = CleanDistributionOptions {
            min_values: 13,
            ..default.clone()
        };
        assert!(fit_clean_distribution(&values, &strict).is_err());
        let loose = CleanDistributionOptions {
            min_values: 9,
            ..default.clone()
        };
        assert_eq!(
            fit_clean_distribution(&values, &loose).ok(),
            fit_clean_distribution(&values, &default).ok()
        );
        let json = serde_json::json!({
            "min_clean_fraction": 0.25, "max_dropout_fraction": 0.1,
            "fit_quantiles": [0.022, 0.6], "step_sizes": [0.01, 0.01], "shapes": [2.0]
        });
        let read: CleanDistributionOptions = serde_json::from_value(json).unwrap();
        assert_eq!(read.min_values, 10);
    }

    #[test]
    fn a_gaussian_with_large_outliers_keeps_its_mean_and_deviation() {
        let mut rng = SeededRng::new(3);
        let mut values: Vec<f64> = (0..4000).map(|_| 10.0 + 2.0 * rng.gaussian()).collect();
        for value in values.iter_mut().take(800) {
            *value = 60.0 + 20.0 * rng.gaussian().abs();
        }
        let fit = fit_clean_distribution(&values, &CleanDistributionOptions::default()).unwrap();
        assert!((fit.mean - 10.0).abs() < 0.3, "{fit:?}");
        assert!((fit.deviation - 2.0).abs() < 0.3, "{fit:?}");
    }

    #[test]
    fn a_width_rounding_to_zero_takes_the_first_shape() {
        // meegkit 0.2.0, `fit_quantiles=[0.1, 0.6]`: the width grid reaches
        // zero only when nothing of the clean fraction is required.
        let values: Vec<f64> = (0..300)
            .map(|i| (i as f64 * 0.7).sin() * 3.0 + i as f64 * 0.01)
            .collect();
        for (fraction, expected) in [
            (
                0.0,
                [
                    1.651968333793256,
                    2.546410844237154,
                    3.2652332140411624,
                    1.7,
                ],
            ),
            (
                0.25,
                [
                    0.11813649297621809,
                    1.1610214539106476,
                    1.95930788686345,
                    3.5,
                ],
            ),
        ] {
            let options = CleanDistributionOptions {
                min_clean_fraction: fraction,
                fit_quantiles: (0.1, 0.6),
                ..CleanDistributionOptions::default()
            };
            let fit = fit_clean_distribution(&values, &options).unwrap();
            let got = [fit.mean, fit.deviation, fit.scale, fit.shape];
            for (g, e) in got.iter().zip(expected) {
                // The truncation bounds come from an inverse incomplete gamma,
                // which agrees with SciPy's to about 1e-11.
                assert!((g - e).abs() <= 1e-10 * e.abs(), "{fraction}: {got:?}");
            }
        }
    }

    #[test]
    fn stepped_range_keeps_its_rounded_step() {
        assert_eq!(stepped_range(0.0, 1.0, 0.25), vec![0.0, 0.25, 0.5, 0.75]);
        assert_eq!(stepped_range(0.578, 0.1445 - 1e-11, -0.01).len(), 44);
    }
}
