// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Standardization of whole segments to z-scores.

use std::ops::Range;
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use super::{fit_range, mean};
use crate::Result;
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::{Planar, PlanarBuf, invalid};
use dsplib_utils::Sum;
use dsplib_utils::transform::{SignalBlockLimits, channel_buf, finite};

/// Chooses the divisor for the sum of squared deviations when computing the variance.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StandardizationScale {
    /// Divide by the observation count `n`.
    Population,
    /// Divide by `n - 1`. Needs at least two observations.
    Sample,
}

/// Means and standard deviations fitted separately to each channel.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct StandardizationReport {
    /// Mean of each channel over the fit range, in channel order.
    pub means: Vec<f64>,
    /// Standard deviation of each channel over the fit range, in channel order.
    pub scales: Vec<f64>,
    /// Range of frames used to fit the parameters, relative to the segment start.
    pub fit_range: Range<usize>,
}

impl StandardizationReport {
    /// Subtracts each channel's mean and divides by its scale over a complete block.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`](crate::DspError::Cancelled) when `cancel` is set.
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the block fails the checks of
    /// [`rectify`](dsplib_utils::rectify), when `means` or `scales` does not hold one value per
    /// channel, or when a scale is not finite and positive.
    /// Returns [`DspError::NonFinite`](crate::DspError::NonFinite) when a mean or an input or
    /// output sample is NaN or infinite.
    pub fn apply(
        &self,
        input: Planar<'_>,
        limits: &SignalBlockLimits,
        cancel: &AtomicBool,
    ) -> Result<PlanarBuf> {
        apply_standardization_parameters(input, limits, &self.means, &self.scales, cancel)
    }
}

pub(crate) fn apply_standardization_parameters(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    means: &[f64],
    scales: &[f64],
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    limits.validate(input, cancel)?;
    if means.len() != input.channels()
        || scales.len() != input.channels()
        || scales.iter().any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(invalid(
            "standardization parameter dimensions or scales differ",
        ));
    }
    finite(means)?;
    let mut output = Vec::with_capacity(input.samples().len());
    for (i, row) in input.rows().enumerate() {
        cancelled(cancel)?;
        output.extend(row.iter().map(|v| (v - means[i]) / scales[i]));
    }
    finite(&output)?;
    cancelled(cancel)?;
    channel_buf(output, input)
}

/// Fits the mean and scale of each channel over `fit_range`, then transforms the complete segment.
///
/// A zero scale returns an error. Sample scaling divides by `n - 1`, as FieldTrip does.
/// Population scaling divides by `n`.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`](crate::DspError::Cancelled) when `cancel` is set.
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
///
/// - the block fails the checks of [`rectify`](dsplib_utils::rectify),
/// - `fit_range` is empty or ends after `frames`,
/// - `fit_range` holds one frame and `scale` is [`StandardizationScale::Sample`],
/// - the parameter arrays exceed `max_block_bytes`,
/// - a channel's fitted mean or scale is not finite, or its scale is zero.
///
/// Returns [`DspError::NonFinite`](crate::DspError::NonFinite) when an input or output sample
/// is NaN or infinite.
///
/// # Examples
///
/// Fit on the first two frames. The third frame lies three baseline standard deviations
/// above the mean. A later block uses the same baseline.
///
/// ```
/// use dsplib_stats::{Planar, SignalBlockLimits, StandardizationScale, standardize};
/// use std::sync::atomic::AtomicBool;
///
/// let limits = SignalBlockLimits { max_channels: 1, max_frames: 3, max_block_bytes: 24 };
/// let cancel = AtomicBool::new(false);
/// let input = Planar::new(&[1.0, 3.0, 5.0], 1)?;
/// let scale = StandardizationScale::Population;
/// let (scores, fit) = standardize(input, &limits, 0..2, scale, &cancel)?;
/// assert_eq!(scores.samples(), &[-1.0, 1.0, 3.0]);
/// let later = Planar::new(&[4.0, 2.0], 1)?;
/// assert_eq!(fit.apply(later, &limits, &cancel)?.samples(), &[2.0, 0.0]);
/// # Ok::<(), dsplib_stats::DspError>(())
/// ```
pub fn standardize(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    fit_range: Range<usize>,
    scale: StandardizationScale,
    cancel: &AtomicBool,
) -> Result<(PlanarBuf, StandardizationReport)> {
    limits.validate(input, cancel)?;
    self::fit_range(&fit_range, input.frames())?;
    let ddof = usize::from(matches!(scale, StandardizationScale::Sample));
    if fit_range.len() <= ddof {
        return Err(invalid("too few fit samples for standardization"));
    }
    check_array_bytes(
        input.channels(),
        8,
        limits.max_block_bytes,
        "standardization parameters",
    )?;
    let mut report = StandardizationReport {
        means: Vec::with_capacity(input.channels()),
        scales: Vec::with_capacity(input.channels()),
        fit_range,
    };
    for row in input.rows() {
        cancelled(cancel)?;
        let fit = &row[report.fit_range.clone()];
        let center = mean(fit);
        let mut sum = Sum::default();
        for &value in fit {
            sum.add((value - center).powi(2));
        }
        let deviation = (sum.value() / (fit.len() - ddof) as f64).sqrt();
        if !center.is_finite() || !deviation.is_finite() || deviation <= 0.0 {
            return Err(invalid("standardization fit has zero or non-finite scale"));
        }
        report.means.push(center);
        report.scales.push(deviation);
    }
    let output = report.apply(input, limits, cancel)?;
    Ok((output, report))
}
