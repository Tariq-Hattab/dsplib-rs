// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2019 nbara
// SPDX-FileCopyrightText: Alain de Cheveigné
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Robust polynomial detrending by iterative masking (de Cheveigné and Arzounian 2018).
//! [`robust_detrend`] estimates the residual deviation per channel. [`detrend`] also takes
//! weights, other regressors and a deviation pooled over the channels.

use std::sync::atomic::AtomicBool;

use faer::{Mat, Side};
use serde::{Deserialize, Serialize};

use crate::{DspError, Planar, PlanarBuf, Result};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;
use dsplib_utils::transform::{SignalBlockLimits, finite};

/// The settings of [`robust_detrend`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RobustDetrend {
    /// The polynomial degree of the trend.
    pub order: usize,
    /// A sample whose masked residual exceeds this many residual standard
    /// deviations is left out of later fits. The authors use 3.
    pub threshold: f64,
    /// The number of fits. meegkit uses 4 and NoiseTools uses 3.
    pub iterations: usize,
    /// Each fit leaves out the directions of the centered polynomial basis whose eigenvalue is at
    /// most this share of the largest. The default 1e-7 is that of meegkit's `regress`. Zero
    /// keeps every direction with a positive eigenvalue.
    #[serde(default = "default_rank_threshold")]
    pub rank_threshold: f64,
}

fn default_rank_threshold() -> f64 {
    1e-7
}

/// The output of [`robust_detrend`].
#[derive(Debug, Clone, PartialEq)]
pub struct RobustlyDetrended {
    /// The samples with the last fitted trend removed.
    pub samples: PlanarBuf,
    /// Whether each sample survived every outlier test, channel after channel.
    pub inliers: Vec<bool>,
}

/// The regressors of [`detrend`]. This is meegkit's `basis`.
#[derive(Debug, Clone, PartialEq)]
pub enum DetrendBasis {
    /// The powers `t^1..t^order`, with time from -1 to 1 over the input.
    Polynomials,
    /// `order` pairs `sin(pi k t)` and `cos(pi k t)`, with the same time.
    Sinusoids,
    /// The caller's regressors, one row each, as long as the input. `order` is
    /// not read.
    Custom(PlanarBuf),
}

/// Which residuals share one standard deviation in the outlier test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DetrendDeviation {
    /// Each channel has its own, as NoiseTools' `nt_detrend` does.
    PerChannel,
    /// All channels share one, as meegkit's `detrend` does.
    Pooled,
}

/// The settings of [`detrend`].
#[derive(Debug, Clone, PartialEq)]
pub struct DetrendOptions {
    /// The polynomial degree, or the number of sine and cosine pairs.
    pub order: usize,
    /// A sample whose weighted residual exceeds this many standard deviations
    /// gets weight zero in later fits. [`Self::new`] sets 3.
    pub threshold: f64,
    /// The number of fits. [`Self::new`] sets 4. This is meegkit's `n_iter`.
    pub iterations: usize,
    /// Each fit leaves out the basis directions whose eigenvalue is at most this
    /// share of the largest. [`Self::new`] sets 1e-7, the default of meegkit's `regress`.
    pub rank_threshold: f64,
    /// The regressors.
    pub basis: DetrendBasis,
    /// The scope of the outlier test's standard deviation.
    pub deviation: DetrendDeviation,
}

impl DetrendOptions {
    /// Creates the settings for a polynomial of degree `order`. The other settings are
    /// the defaults of meegkit's `detrend(x, order)`.
    #[must_use]
    pub fn new(order: usize) -> Self {
        Self {
            order,
            threshold: 3.0,
            iterations: 4,
            rank_threshold: default_rank_threshold(),
            basis: DetrendBasis::Polynomials,
            deviation: DetrendDeviation::Pooled,
        }
    }
}

/// The result of [`detrend`]. It holds what meegkit's `detrend` returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Detrended {
    /// The samples with the last fitted trend removed. This is meegkit's `y`.
    pub samples: PlanarBuf,
    /// The updated weight of each sample, zero where it failed an outlier test. This is
    /// meegkit's `w`.
    pub weights: PlanarBuf,
    /// The regressors, one vector each. After a weighted fit, their weighted means under
    /// the last channel's weights are subtracted, as in meegkit's `r`.
    pub basis: Vec<Vec<f64>>,
}

/// Fits a channel to `basis` by weighted least squares, as meegkit's weighted `regress` does.
/// Leaves out the eigenvectors of the centered basis whose eigenvalue is at or below
/// `rank_threshold` times the largest. Returns the fit and the weighted regressor means.
fn fit(
    row: &[f64],
    weights: &[f64],
    basis: &[Vec<f64>],
    rank_threshold: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let order = basis.len();
    let kept: Vec<usize> = (0..row.len())
        .filter(|&index| weights[index] != 0.0)
        .collect();
    if kept.len() <= order {
        return Err(invalid("too few samples remain to fit the trend"));
    }
    let count = kept.iter().map(|&index| weights[index]).sum::<f64>();
    // A rounded mean of a constant row can leave identical nonzero residuals.
    // Their deviation is zero, so the next fit would lose every sample.
    let first = row[kept[0]];
    let mean = if kept.iter().all(|&index| row[index] == first) {
        first
    } else {
        kept.iter()
            .map(|&index| row[index] * weights[index])
            .sum::<f64>()
            / count
    };
    if !mean.is_finite() {
        return Err(DspError::NonFinite("detrending mean"));
    }
    if order == 0 {
        return Ok((vec![mean; row.len()], Vec::new()));
    }
    let basis_means: Vec<f64> = basis
        .iter()
        .map(|column| {
            kept.iter()
                .map(|&index| column[index] * weights[index])
                .sum::<f64>()
                / count
        })
        .collect();
    let centered = |index: usize, column: usize| basis[column][index] - basis_means[column];
    let weighted = Mat::from_fn(kept.len(), order, |sample, column| {
        centered(kept[sample], column) * weights[kept[sample]]
    });
    let covariance = weighted.transpose() * &weighted;
    if !(0..order).all(|i| covariance[(i, i)].is_finite()) {
        return Err(DspError::NonFinite("detrending covariance"));
    }
    let eigen = covariance
        .self_adjoint_eigen(Side::Lower)
        .map_err(|error| {
            DspError::Kernel(format!(
                "robust detrending eigendecomposition failed: {error:?}"
            ))
        })?;
    let values: Vec<f64> = eigen.S().column_vector().iter().copied().collect();
    let vectors = eigen.U();
    let largest = values.iter().copied().fold(0.0_f64, f64::max);
    // The projection of the centered channel on each kept direction, divided by the
    // direction's power. The eigenvectors are orthogonal, so each fit is separate.
    let directions: Vec<(usize, f64)> = (0..order)
        .filter(|&direction| values[direction] > rank_threshold * largest)
        .map(|direction| {
            let projected = |sample: usize| {
                (0..order)
                    .map(|column| weighted[(sample, column)] * vectors[(column, direction)])
                    .sum::<f64>()
            };
            let (cross, power) = (0..kept.len()).fold((0.0, 0.0), |(cross, power), sample| {
                let value = projected(sample);
                let index = kept[sample];
                (
                    cross + value * ((row[index] - mean) * weights[index]),
                    power + value * value,
                )
            });
            (direction, cross / power)
        })
        .collect();
    let trend = (0..row.len())
        .map(|index| {
            mean + directions
                .iter()
                .map(|&(direction, weight)| {
                    weight
                        * (0..order)
                            .map(|column| centered(index, column) * vectors[(column, direction)])
                            .sum::<f64>()
                })
                .sum::<f64>()
        })
        .collect();
    Ok((trend, basis_means))
}

/// Returns the regressors of `basis` over `frames` samples, one vector each.
fn regressors(basis: &DetrendBasis, order: usize, frames: usize) -> Vec<Vec<f64>> {
    let times = || (0..frames).map(|index| -1.0 + 2.0 * index as f64 / (frames - 1) as f64);
    match basis {
        DetrendBasis::Polynomials => (1..=order)
            .map(|power| times().map(|t| t.powi(power as i32)).collect())
            .collect(),
        DetrendBasis::Sinusoids => (1..=order)
            .flat_map(|harmonic| {
                let angle = move |t: f64| 2.0 * std::f64::consts::PI * harmonic as f64 * t / 2.0;
                [
                    times().map(|t| angle(t).sin()).collect(),
                    times().map(|t| angle(t).cos()).collect(),
                ]
            })
            .collect(),
        DetrendBasis::Custom(given) => given.rows().map(<[f64]>::to_vec).collect(),
    }
}

/// Removes a trend from each channel by repeated weighted least-squares fits to a basis.
///
/// Outlying samples get weight zero before the next fit. `weights` is one row per channel or one
/// shared row, from 0 to 1.
///
/// # Correspondence with meegkit
///
/// The function follows meegkit's `detrend(x, order, w, basis, threshold, n_iter)`. Weights that
/// are all zero count as no weights, as in meegkit.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
/// Returns [`DspError::Invalid`] when the block exceeds `limits`, when `order`
/// exceeds `max_order` for a generated basis, when the regressors leave too few samples, when
/// `iterations` is zero, when `threshold` is not finite and positive, when
/// `rank_threshold` is negative or not finite, when the weights or a custom
/// basis have another shape, or when a weight is outside 0 to 1.
/// Returns [`DspError::NonFinite`] for a nonfinite input, custom basis, mean,
/// covariance or output sample.
/// Returns [`DspError::Kernel`] when the eigendecomposition of a fit fails.
pub fn detrend(
    input: Planar<'_>,
    weights: Option<Planar<'_>>,
    options: &DetrendOptions,
    limits: &SignalBlockLimits,
    max_order: usize,
    cancel: &AtomicBool,
) -> Result<Detrended> {
    limits.validate(input, cancel)?;
    let DetrendOptions {
        order,
        threshold,
        iterations,
        rank_threshold,
        ref basis,
        deviation,
    } = *options;
    let (channels, frames) = (input.channels(), input.frames());
    if frames < 2
        || (!matches!(basis, DetrendBasis::Custom(_)) && order > max_order)
        || iterations == 0
        || !threshold.is_finite()
        || threshold <= 0.0
        || !(rank_threshold.is_finite() && rank_threshold >= 0.0)
    {
        return Err(invalid(
            "invalid robust detrending order, iteration count, threshold or rank threshold",
        ));
    }
    let columns = match basis {
        DetrendBasis::Polynomials => {
            if order > i32::MAX as usize {
                return Err(invalid("the detrending polynomial exponent exceeds i32"));
            }
            order
        }
        DetrendBasis::Sinusoids => order.saturating_mul(2),
        DetrendBasis::Custom(given) => {
            if given.frames() != frames {
                return Err(invalid(
                    "a detrending basis needs one value per input sample",
                ));
            }
            finite(given.samples())?;
            given.channels()
        }
    };
    if frames <= columns {
        return Err(invalid("the detrending basis leaves too few samples"));
    }
    check_array_bytes(
        frames.saturating_mul(columns + 3),
        8,
        limits.max_block_bytes,
        "robust detrending fit",
    )?;
    let mut basis = regressors(basis, order, frames);
    let mut weight: Vec<f64> = match weights {
        None => vec![1.0; channels * frames],
        Some(given) => {
            if given.frames() != frames || (given.channels() != channels && given.channels() != 1) {
                return Err(invalid(
                    "detrending weights need one value per sample, for one or for every channel",
                ));
            }
            if given.samples().iter().any(|w| !(0.0..=1.0).contains(w)) {
                return Err(invalid("detrending weights must be between 0 and 1"));
            }
            if given.samples().iter().all(|w| *w == 0.0) {
                vec![1.0; channels * frames]
            } else {
                (0..channels)
                    .flat_map(|channel| given.channel(channel % given.channels()).iter().copied())
                    .collect()
            }
        }
    };
    let mut trend = vec![0.0; channels * frames];
    let mut residual = vec![0.0; channels * frames];
    let mut last_means = Vec::new();
    let unweighted = weight.iter().all(|w| *w == 1.0);
    for _ in 0..iterations {
        for (channel, row) in input.rows().enumerate() {
            cancelled(cancel)?;
            let span = channel * frames..(channel + 1) * frames;
            let (fitted, means) = fit(row, &weight[span.clone()], &basis, rank_threshold)?;
            for (((slot, x), t), w) in residual[span.clone()]
                .iter_mut()
                .zip(row)
                .zip(&fitted)
                .zip(&weight[span.clone()])
            {
                // A zero weight leaves exactly zero.
                *slot = if *w == 0.0 { 0.0 } else { (x - t) * w };
            }
            trend[span].copy_from_slice(&fitted);
            last_means = means;
        }
        let scope = match deviation {
            DetrendDeviation::PerChannel => frames,
            DetrendDeviation::Pooled => channels * frames,
        };
        for (part, weights) in residual.chunks(scope).zip(weight.chunks_mut(scope)) {
            let mean = part.iter().sum::<f64>() / scope as f64;
            let variance = part.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / scope as f64;
            // Squaring finite residuals can overflow or round them to zero.
            // In that case compare the residuals and deviation in units of their peak.
            let (scale, deviation) = if variance.is_normal() {
                (1.0, variance.sqrt())
            } else {
                finite(part)?;
                let peak = part.iter().fold(0.0_f64, |v, r| v.max(r.abs()));
                if peak == 0.0 {
                    continue;
                }
                let mean = part.iter().map(|r| r / peak).sum::<f64>() / scope as f64;
                let squares = part.iter().map(|r| (r / peak - mean).powi(2)).sum::<f64>();
                (peak, (squares / scope as f64).sqrt())
            };
            for (w, value) in weights.iter_mut().zip(part) {
                if value.abs() / scale > threshold * deviation {
                    *w = 0.0;
                }
            }
        }
    }
    let output: Vec<f64> = input
        .samples()
        .iter()
        .zip(&trend)
        .map(|(x, t)| x - t)
        .collect();
    finite(&output)?;
    cancelled(cancel)?;
    // As in meegkit's weighted `regress`, subtract the weighted means from the returned basis.
    // Leave the basis unchanged for a single fit with all weights equal to one.
    if iterations > 1 || !unweighted {
        for (column, mean) in basis.iter_mut().zip(&last_means) {
            column.iter_mut().for_each(|value| *value -= mean);
        }
    }
    Ok(Detrended {
        samples: PlanarBuf::new(output, channels)?,
        weights: PlanarBuf::new(weight, channels)?,
        basis,
    })
}

/// The result of [`detrend_trials`].
#[derive(Debug, Clone, PartialEq)]
pub struct DetrendedTrials {
    /// The detrended trials.
    pub samples: Vec<PlanarBuf>,
    /// The updated weights of each trial.
    pub weights: Vec<PlanarBuf>,
    /// The regressors over the joined time, one vector each.
    pub basis: Vec<Vec<f64>>,
}

/// Detrends trials of one shape with [`detrend`], joined in time as meegkit joins them.
///
/// `weights` holds one block per trial. Each trial is returned as its own block.
/// meegkit 0.2 returns the joined result uncut.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when there is no trial or the trials or weights
/// differ in shape, and every error of [`detrend`].
pub fn detrend_trials(
    trials: &[Planar<'_>],
    weights: Option<&[Planar<'_>]>,
    options: &DetrendOptions,
    limits: &SignalBlockLimits,
    max_order: usize,
    cancel: &AtomicBool,
) -> Result<DetrendedTrials> {
    /// Joins the blocks in time, channel by channel.
    fn join(blocks: &[Planar<'_>], limits: &SignalBlockLimits) -> Result<PlanarBuf> {
        let Some(head) = blocks.first() else {
            return Err(invalid("detrending trials needs at least one trial"));
        };
        let (channels, frames) = (head.channels(), head.frames());
        if blocks
            .iter()
            .any(|block| (block.channels(), block.frames()) != (channels, frames))
        {
            return Err(invalid("detrending trials needs blocks of one shape"));
        }
        let joined_frames = frames
            .checked_mul(blocks.len())
            .ok_or_else(|| invalid("the joined trial length overflows"))?;
        if channels > limits.max_channels || joined_frames > limits.max_frames {
            return Err(invalid(
                "the joined trials exceed the channel or frame limit",
            ));
        }
        let count = channels.saturating_mul(joined_frames);
        check_array_bytes(count, 8, limits.max_block_bytes, "joined trials")?;
        let mut samples = Vec::with_capacity(count);
        for channel in 0..channels {
            for block in blocks {
                samples.extend_from_slice(block.channel(channel));
            }
        }
        PlanarBuf::new(samples, channels)
    }
    /// Cuts the joined block back into `count` trials.
    fn split(joined: &PlanarBuf, count: usize) -> Result<Vec<PlanarBuf>> {
        let frames = joined.frames() / count;
        (0..count)
            .map(|trial| {
                PlanarBuf::from_rows(
                    joined
                        .rows()
                        .map(|row| &row[trial * frames..(trial + 1) * frames]),
                )
            })
            .collect()
    }
    cancelled(cancel)?;
    if weights.is_some_and(|blocks| blocks.len() != trials.len()) {
        return Err(invalid("detrending weights need one block per trial"));
    }
    let joined = join(trials, limits)?;
    let joined_weights = weights.map(|blocks| join(blocks, limits)).transpose()?;
    let fit = detrend(
        joined.view(),
        joined_weights.as_ref().map(PlanarBuf::view),
        options,
        limits,
        max_order,
        cancel,
    )?;
    Ok(DetrendedTrials {
        samples: split(&fit.samples, trials.len())?,
        weights: split(&fit.weights, trials.len())?,
        basis: fit.basis,
    })
}

/// Removes a polynomial trend from each channel while ignoring outlying samples.
///
/// Each later fit leaves out samples beyond `threshold` residual deviations.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
/// Returns [`DspError::Invalid`] when the block exceeds `limits`, when `order`
/// exceeds `max_order` or leaves fewer samples than coefficients, when
/// `iterations` is zero, when `threshold` is not finite and positive, or when
/// `rank_threshold` is negative or not finite.
/// Returns [`DspError::NonFinite`] when an input or output sample is NaN or
/// infinite.
/// Returns [`DspError::Kernel`] when the eigendecomposition of a fit fails.
pub fn robust_detrend(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    settings: &RobustDetrend,
    max_order: usize,
    cancel: &AtomicBool,
) -> Result<RobustlyDetrended> {
    let options = DetrendOptions {
        order: settings.order,
        threshold: settings.threshold,
        iterations: settings.iterations,
        rank_threshold: settings.rank_threshold,
        basis: DetrendBasis::Polynomials,
        deviation: DetrendDeviation::PerChannel,
    };
    let fit = detrend(input, None, &options, limits, max_order, cancel)?;
    Ok(RobustlyDetrended {
        samples: fit.samples,
        inliers: fit.weights.samples().iter().map(|w| *w != 0.0).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_rows_keep_all_weights_even_when_the_sum_rounds() {
        let input = Planar::new(&[0.1; 10], 1).unwrap();
        let limits = SignalBlockLimits {
            max_channels: 1,
            max_frames: 10,
            max_block_bytes: 1024,
        };
        let cancel = AtomicBool::new(false);
        for order in [0, 1] {
            let fit = detrend(
                input,
                None,
                &DetrendOptions::new(order),
                &limits,
                1,
                &cancel,
            )
            .unwrap();
            assert_eq!(fit.samples.samples(), &[0.0; 10]);
            assert_eq!(fit.weights.samples(), &[1.0; 10]);
        }
    }

    #[test]
    fn residual_mask_survives_overflow_and_underflow_of_squared_samples() {
        let limits = SignalBlockLimits {
            max_channels: 1,
            max_frames: 20,
            max_block_bytes: 1024,
        };
        for amplitude in [1., 1e160, 1e-200] {
            let mut samples = [0.; 20];
            samples[0] = amplitude;
            let fit = detrend(
                Planar::new(&samples, 1).unwrap(),
                None,
                &DetrendOptions::new(0),
                &limits,
                0,
                &AtomicBool::new(false),
            )
            .unwrap();
            // The spike lies sqrt(19) deviations from the mean. The others lie 1/sqrt(19) away.
            assert_eq!(fit.weights.samples()[0], 0.);
            assert_eq!(&fit.weights.samples()[1..], &[1.; 19]);
            assert_eq!(fit.samples.samples(), &samples);
        }
    }

    #[test]
    fn custom_basis_uses_its_rows_and_requires_finite_values() {
        let input = Planar::new(&[1.0; 10], 1).unwrap();
        let limits = SignalBlockLimits {
            max_channels: 1,
            max_frames: 10,
            max_block_bytes: 1024,
        };
        let mut options = DetrendOptions::new(usize::MAX);
        let cancel = AtomicBool::new(false);
        for value in [1.0, f64::NAN] {
            let basis = PlanarBuf::new(vec![value; 10], 1).unwrap();
            options.basis = DetrendBasis::Custom(basis);
            let result = detrend(input, None, &options, &limits, 1, &cancel);
            if value.is_finite() {
                assert_eq!(result.unwrap().basis.len(), 1);
            } else {
                assert!(matches!(result, Err(DspError::NonFinite(_))));
            }
        }
    }

    #[test]
    fn matching_total_lengths_do_not_replace_matching_trial_boundaries() {
        let input = Planar::new(&[1.0; 5], 1).unwrap();
        let weights = Planar::new(&[1.0; 10], 1).unwrap();
        let limits = SignalBlockLimits {
            max_channels: 1,
            max_frames: 10,
            max_block_bytes: 1024,
        };
        let result = detrend_trials(
            &[input, input],
            Some(&[weights]),
            &DetrendOptions::new(1),
            &limits,
            1,
            &AtomicBool::new(false),
        );
        assert!(matches!(result, Err(DspError::Invalid(_))));
    }

    #[test]
    fn a_large_glitch_does_not_bend_the_trend() {
        let frames = 500;
        let mut values: Vec<f64> = (0..frames)
            .map(|index| 0.02 * index as f64 + (index as f64 * 0.9).sin())
            .collect();
        for value in &mut values[200..220] {
            *value += 200.0;
        }
        let limits = SignalBlockLimits {
            max_channels: 1,
            max_frames: frames,
            max_block_bytes: 1 << 20,
        };
        let settings = RobustDetrend {
            order: 1,
            threshold: 3.0,
            iterations: 4,
            rank_threshold: 1e-7,
        };
        let result = robust_detrend(
            Planar::new(&values, 1).unwrap(),
            &limits,
            &settings,
            10,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(result.inliers[..200].iter().all(|kept| *kept));
        assert!(!result.inliers[200..220].iter().any(|kept| *kept));
        // Away from the glitch only the sine is left.
        for (index, value) in result.samples.samples().iter().enumerate().take(200) {
            let sine = (index as f64 * 0.9).sin();
            assert!((value - sine).abs() < 0.05, "{index}: {value}");
        }
    }

    /// The Legendre polynomial of degree 11 at `t`.
    fn legendre_11(t: f64) -> f64 {
        let (mut previous, mut current) = (1.0, t);
        for degree in 1..11 {
            let next = ((2 * degree + 1) as f64 * t * current - degree as f64 * previous)
                / (degree + 1) as f64;
            (previous, current) = (current, next);
        }
        current
    }

    #[test]
    fn weak_basis_directions_are_left_out() {
        // meegkit 0.2.0 `detrend(x, 11, threshold=3, n_iter=1)` on P11(t) + 0.3 t over 1000 samples
        // of t in [-1, 1]. Its `regress` drops the centered-basis direction below 1e-7 of the
        // largest, so part of P11 stays. A full least-squares fit would leave only rounding.
        let frames = 1000;
        let values: Vec<f64> = (0..frames)
            .map(|index| {
                let t = -1.0 + 2.0 * index as f64 / (frames - 1) as f64;
                legendre_11(t) + 0.3 * t
            })
            .collect();
        let limits = SignalBlockLimits {
            max_channels: 1,
            max_frames: frames,
            max_block_bytes: 1 << 20,
        };
        let settings = RobustDetrend {
            order: 11,
            threshold: 3.0,
            iterations: 1,
            rank_threshold: 1e-7,
        };
        let result = robust_detrend(
            Planar::new(&values, 1).unwrap(),
            &limits,
            &settings,
            11,
            &AtomicBool::new(false),
        )
        .unwrap();
        let samples = result.samples.samples();
        for (index, expected) in [
            (0, -0.797_861_264_016_627),
            (1, -0.687_726_569_550_509_6),
            (250, -0.107_030_598_538_775_58),
            (499, 0.003_042_318_421_376_548),
            (500, -0.003_042_318_426_076_389),
            (777, -0.089_499_400_663_049_82),
            (998, 0.687_726_569_562_435_5),
            (999, 0.797_861_264_030_107_5),
        ] {
            assert!(
                (samples[index] - expected).abs() < 1e-9,
                "{index}: {} expected {expected}",
                samples[index]
            );
        }
    }
}
