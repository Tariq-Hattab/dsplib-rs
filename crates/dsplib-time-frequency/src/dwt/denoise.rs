// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Threshold rules and the denoising of channels by shrinking detail coefficients.

use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use super::{DwtMode, DwtWavelet, WaveletCoefficients, wavedec, waverec};
use crate::{Planar, PlanarBuf, Result};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;
use dsplib_stats::descriptive::{NORMAL_QUARTILE, median};
use dsplib_utils::transform::{SignalBlockLimits, finite};

/// How each detail level's threshold is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum WaveletThreshold {
    /// One threshold for every level, `sigma * sqrt(2 ln N)` for `N` samples
    /// (Donoho and Johnstone's VisuShrink).
    Universal,
    /// The universal threshold with `N` the number of wavelet coefficients.
    /// Symmetric extension makes it larger than the sample count.
    UniversalOverCoefficients,
    /// A threshold per level, `sigma^2 / sqrt(max(mean(d^2) - sigma^2, eps))`
    /// (Chang, Yu and Vetterli's BayesShrink).
    Bayes,
}

/// How a threshold changes a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Shrinkage {
    /// Replace values whose magnitude falls below the threshold with the substitute.
    /// Move the others toward zero by the threshold.
    Soft,
    /// Use the substitute only for values whose magnitude falls below the threshold.
    Hard,
    /// Replace values whose magnitude falls below the threshold. Scale the others by
    /// `1 - threshold^2 / value^2` (the non-negative garrote).
    Garrote,
    /// Replace signed values below the threshold. Keep all others.
    Greater,
    /// Replace signed values above the threshold. Keep all others.
    Less,
}

/// The settings of [`wavelet_denoise`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WaveletDenoise {
    /// The wavelet of the transform.
    pub wavelet: DwtWavelet,
    /// The number of levels. `None` takes three fewer than the maximum, and at
    /// least one.
    pub levels: Option<usize>,
    /// How each level's threshold is chosen.
    pub threshold: WaveletThreshold,
    /// How coefficients are changed by the threshold.
    pub shrinkage: Shrinkage,
    /// The standard deviation of the noise. `None` estimates it from the finest detail level.
    #[serde(default)]
    pub sigma: Option<f64>,
    /// The extension mode of the transform. The default is
    /// [`DwtMode::Symmetric`].
    #[serde(default)]
    pub mode: DwtMode,
    /// The value written for a removed coefficient. Zero by default.
    #[serde(default)]
    pub substitute: f64,
}

/// Applies a threshold to each value in place, and writes `substitute` for the
/// values it removes.
///
/// A zero value with a zero threshold stays zero under [`Shrinkage::Garrote`].
pub fn threshold(values: &mut [f64], threshold: f64, shrinkage: Shrinkage, substitute: f64) {
    for value in values {
        let magnitude = value.abs();
        *value = match shrinkage {
            Shrinkage::Soft | Shrinkage::Hard | Shrinkage::Garrote if magnitude < threshold => {
                substitute
            }
            Shrinkage::Soft => value.signum() * (magnitude - threshold),
            Shrinkage::Garrote if magnitude == 0.0 => *value,
            // The ratio stays in [0, 1] even when squaring either input would
            // overflow or round to zero.
            Shrinkage::Garrote => *value * (1.0 - (threshold / magnitude).powi(2)),
            Shrinkage::Greater if *value < threshold => substitute,
            Shrinkage::Less if *value > threshold => substitute,
            Shrinkage::Hard | Shrinkage::Greater | Shrinkage::Less => *value,
        };
    }
}

/// The noise deviation: the median absolute value of the finest detail level
/// over the normal 0.75 quantile. Exact zeros are skipped except under
/// [`WaveletThreshold::UniversalOverCoefficients`].
fn estimated_sigma(coefficients: &WaveletCoefficients, rule: WaveletThreshold) -> f64 {
    let keep_zeros = rule == WaveletThreshold::UniversalOverCoefficients;
    let finest = coefficients.details.last().map_or(&[][..], Vec::as_slice);
    let mut magnitudes: Vec<f64> = finest
        .iter()
        .filter(|value| keep_zeros || **value != 0.0)
        .map(|value| value.abs())
        .collect();
    if magnitudes.is_empty() {
        0.0
    } else {
        median(&mut magnitudes) / NORMAL_QUARTILE
    }
}

/// Removes noise from each channel by thresholding its detail coefficients.
///
/// [`WaveletThreshold::UniversalOverCoefficients`] follows MATLAB's `wdenoise`. The other
/// rules and the defaults follow scikit-image's `denoise_wavelet`.
///
/// # Errors
///
/// Returns [`crate::DspError::Cancelled`] when `cancel` is set.
/// Returns [`crate::DspError::Invalid`] when the block exceeds `limits`, when
/// the wavelet order is outside its family's range, when the level count is
/// zero or deeper than the signal allows, or when `sigma` is negative or not
/// finite.
/// Returns [`crate::DspError::NonFinite`] when an input or output sample is NaN
/// or infinite.
pub fn wavelet_denoise(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    settings: &WaveletDenoise,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    limits.validate(input, cancel)?;
    if settings
        .sigma
        .is_some_and(|sigma| !(sigma.is_finite() && sigma >= 0.0))
    {
        return Err(invalid(
            "the noise deviation must be finite and not negative",
        ));
    }
    let frames = input.frames();
    let deepest = settings.wavelet.max_level(frames)?;
    let levels = settings
        .levels
        .unwrap_or_else(|| deepest.saturating_sub(3).max(1));
    if levels == 0 || levels > deepest {
        return Err(invalid(
            "the wavelet level must be at least one and at most the signal's maximum",
        ));
    }
    let filter = settings.wavelet.decomposition_low()?.len();
    check_array_bytes(
        2 * (frames + filter),
        8,
        limits.max_block_bytes,
        "wavelet coefficients",
    )?;
    let mut output = Vec::with_capacity(input.samples().len());
    for row in input.rows() {
        cancelled(cancel)?;
        let mut coefficients = wavedec(row, settings.wavelet, Some(levels), settings.mode)?;
        let sigma = match settings.sigma {
            Some(sigma) => sigma,
            None => estimated_sigma(&coefficients, settings.threshold),
        };
        let variance = sigma * sigma;
        let count = coefficients.approximation.len()
            + coefficients.details.iter().map(Vec::len).sum::<usize>();
        for detail in &mut coefficients.details {
            let level_threshold = match settings.threshold {
                WaveletThreshold::Universal => sigma * (2.0 * (frames as f64).ln()).sqrt(),
                WaveletThreshold::UniversalOverCoefficients => {
                    sigma * (2.0 * (count as f64).ln()).sqrt()
                }
                WaveletThreshold::Bayes => {
                    let power =
                        detail.iter().map(|value| value * value).sum::<f64>() / detail.len() as f64;
                    variance / (power - variance).max(f64::EPSILON).sqrt()
                }
            };
            threshold(
                detail,
                level_threshold,
                settings.shrinkage,
                settings.substitute,
            );
        }
        let mut denoised = waverec(&coefficients, settings.wavelet, settings.mode)?;
        denoised.truncate(frames);
        output.extend_from_slice(&denoised);
    }
    finite(&output)?;
    cancelled(cancel)?;
    PlanarBuf::new(output, input.channels())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_given_sigma_replaces_the_estimate() {
        let signal: Vec<f64> = (0..256)
            .map(|index| (index as f64 * 0.11).sin() + 0.2 * (index as f64 * 2.7).cos())
            .collect();
        let input = Planar::new(&signal, 1).unwrap();
        let limits = SignalBlockLimits {
            max_channels: 1,
            max_frames: 256,
            max_block_bytes: 1 << 20,
        };
        let cancel = AtomicBool::new(false);
        let estimated = WaveletDenoise {
            wavelet: DwtWavelet::Symlet(4),
            levels: Some(3),
            threshold: WaveletThreshold::Universal,
            shrinkage: Shrinkage::Soft,
            sigma: None,
            mode: DwtMode::Symmetric,
            substitute: 0.0,
        };
        let coefficients = wavedec(&signal, estimated.wavelet, Some(3), estimated.mode).unwrap();
        let sigma = estimated_sigma(&coefficients, estimated.threshold);
        let given = WaveletDenoise {
            sigma: Some(sigma),
            ..estimated
        };
        let from_estimate = wavelet_denoise(input, &limits, &estimated, &cancel).unwrap();
        let from_given = wavelet_denoise(input, &limits, &given, &cancel).unwrap();
        assert_eq!(from_estimate.samples(), from_given.samples());
        // Every detail is below the estimated threshold. A smaller `sigma` keeps
        // some details.
        let smaller = WaveletDenoise {
            sigma: Some(sigma / 8.0),
            ..estimated
        };
        let from_smaller = wavelet_denoise(input, &limits, &smaller, &cancel).unwrap();
        assert_ne!(from_estimate.samples(), from_smaller.samples());
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let refused = WaveletDenoise {
                sigma: Some(bad),
                ..estimated
            };
            assert!(wavelet_denoise(input, &limits, &refused, &cancel).is_err());
        }
    }
}
