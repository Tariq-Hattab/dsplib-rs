// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Running mean and variance for standardization, computed by the `average` crate.
use std::ops::Range;
use std::sync::atomic::AtomicBool;

use average::{Estimate, Merge, Variance};

use super::fit_range as check_fit_range;
use crate::descriptive::standardize::apply_standardization_parameters;
use crate::{Result, StandardizationScale};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::{Planar, PlanarBuf, invalid};
use dsplib_utils::SignalBlockLimits;

/// Per-channel running mean and variance, fitted block by block.
#[derive(Debug, Clone)]
pub struct RunningStandardizer {
    moments: Vec<Variance>,
    max_observations: u64,
}
/// The per-channel parameters of a [`RunningStandardizer`] at one point.
#[derive(Debug, Clone)]
pub struct RunningStandardizationReport {
    /// Number of observations per channel used to estimate the means and scales.
    pub observations: u64,
    /// Running mean of each channel, in channel order.
    pub means: Vec<f64>,
    /// Running standard deviation of each channel, in channel order.
    pub scales: Vec<f64>,
}
impl RunningStandardizationReport {
    /// Subtracts each channel's mean and divides by its scale over a complete block.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`StandardizationReport::apply`](crate::StandardizationReport::apply).
    pub fn apply(
        &self,
        input: Planar<'_>,
        limits: &SignalBlockLimits,
        cancel: &AtomicBool,
    ) -> Result<PlanarBuf> {
        apply_standardization_parameters(input, limits, &self.means, &self.scales, cancel)
    }
}
impl RunningStandardizer {
    /// Creates an empty standardizer for `channels` channels.
    ///
    /// Each channel needs the same memory for any number of observations. The estimator
    /// counts in `f64`, which is exact up to 2^53 observations.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// `channels` is zero or exceeds `max_channels`, when `max_observations` is
    /// zero or exceeds 2^53, or when the state exceeds `max_state_bytes`.
    pub fn new(
        channels: usize,
        max_channels: usize,
        max_observations: u64,
        max_state_bytes: u64,
    ) -> Result<Self> {
        if channels == 0
            || channels > max_channels
            || max_observations == 0
            || max_observations > (1_u64 << 53)
        {
            return Err(invalid(
                "running standardization needs bounded channels and observation count",
            ));
        }
        check_array_bytes(
            channels,
            std::mem::size_of::<Variance>(),
            max_state_bytes,
            "running moments",
        )?;
        Ok(Self {
            moments: vec![Variance::new(); channels],
            max_observations,
        })
    }
    /// Returns the number of observations per channel added so far.
    pub fn observations(&self) -> u64 {
        self.moments[0].len()
    }
    fn check_count(&self, added: u64) -> Result<()> {
        if self
            .observations()
            .checked_add(added)
            .is_none_or(|n| n > self.max_observations)
        {
            return Err(invalid("running observation limit exceeded"));
        }
        Ok(())
    }
    /// Adds the frames in `fit_range` of every channel to the running moments.
    ///
    /// The state stays unchanged when the call fails.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`](crate::DspError::Cancelled) when `cancel` is set.
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
    ///
    /// - the block fails the checks of [`rectify`](dsplib_utils::rectify),
    /// - `fit_range` is empty or ends after `frames`,
    /// - `channels` differs from the standardizer's channel count,
    /// - the new total would exceed the observation limit,
    /// - the candidate state exceeds `max_block_bytes`,
    /// - a mean or variance is nonfinite, or a variance is negative.
    ///
    /// Returns [`DspError::NonFinite`](crate::DspError::NonFinite) when
    /// an input sample is NaN or infinite.
    pub fn update(
        &mut self,
        input: Planar<'_>,
        limits: &SignalBlockLimits,
        fit_range: Range<usize>,
        cancel: &AtomicBool,
    ) -> Result<()> {
        limits.validate(input, cancel)?;
        check_fit_range(&fit_range, input.frames())?;
        if input.channels() != self.moments.len() {
            return Err(invalid("the block has a different channel count"));
        }
        self.check_count(
            u64::try_from(fit_range.len()).map_err(|_| invalid("observation count overflows"))?,
        )?;
        check_array_bytes(
            self.moments.len(),
            std::mem::size_of::<Variance>(),
            limits.max_block_bytes,
            "candidate running moments",
        )?;
        let mut candidate = self.moments.clone();
        for (moment, row) in candidate.iter_mut().zip(input.rows()) {
            cancelled(cancel)?;
            for &v in &row[fit_range.clone()] {
                moment.add(v);
            }
        }
        validate_moments(&candidate)?;
        cancelled(cancel)?;
        self.moments = candidate;
        Ok(())
    }
    /// Merges the observations of `other` into this standardizer.
    ///
    /// The state stays unchanged when the merge fails.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`](crate::DspError::Cancelled) when `cancel` is set.
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the
    /// channel counts differ, when the combined count would exceed this
    /// standardizer's observation limit, when a merged mean or variance is nonfinite,
    /// or when a merged variance is negative.
    pub fn merge(&mut self, other: &Self, cancel: &AtomicBool) -> Result<()> {
        cancelled(cancel)?;
        if self.moments.len() != other.moments.len() {
            return Err(invalid("the standardizers have different channel counts"));
        }
        self.check_count(other.observations())?;
        if other.observations() == 0 {
            return Ok(());
        }
        let mut candidate = self.moments.clone();
        for (moment, incoming) in candidate.iter_mut().zip(&other.moments) {
            moment.merge(incoming);
        }
        validate_moments(&candidate)?;
        cancelled(cancel)?;
        self.moments = candidate;
        Ok(())
    }
    /// Returns the current mean and standard deviation of each channel.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when there
    /// are no observations, or one observation and `scale` is
    /// [`StandardizationScale::Sample`], or when a channel's standard deviation
    /// is zero or not finite.
    ///
    /// # Examples
    ///
    /// Each fit range starts at the beginning of its own block. The combined sample
    /// variance uses all four observations, so its divisor is three.
    ///
    /// ```
    /// use dsplib_stats::{Planar, RunningStandardizer, SignalBlockLimits, StandardizationScale};
    /// use std::sync::atomic::AtomicBool;
    ///
    /// let mut running = RunningStandardizer::new(1, 1, 4, 1024)?;
    /// let limits = SignalBlockLimits { max_channels: 1, max_frames: 2, max_block_bytes: 1024 };
    /// let cancel = AtomicBool::new(false);
    /// for block in [[1.0, 2.0], [3.0, 4.0]] {
    ///     running.update(Planar::new(&block, 1)?, &limits, 0..2, &cancel)?;
    /// }
    /// let fit = running.report(StandardizationScale::Sample)?;
    /// assert_eq!(fit.observations, 4);
    /// assert_eq!(fit.means, [2.5]);
    /// assert!((fit.scales[0].powi(2) - 5.0 / 3.0).abs() < 1e-12);
    /// # Ok::<(), dsplib_stats::DspError>(())
    /// ```
    pub fn report(&self, scale: StandardizationScale) -> Result<RunningStandardizationReport> {
        let minimum = if matches!(scale, StandardizationScale::Sample) {
            2
        } else {
            1
        };
        if self.observations() < minimum {
            return Err(invalid("too few observations for running standardization"));
        }
        let mut means = Vec::with_capacity(self.moments.len());
        let mut scales = Vec::with_capacity(self.moments.len());
        for moment in &self.moments {
            let variance = match scale {
                StandardizationScale::Population => moment.population_variance(),
                StandardizationScale::Sample => moment.sample_variance(),
            };
            let deviation = variance.sqrt();
            if !deviation.is_finite() || deviation <= 0.0 {
                return Err(invalid("running standardization has zero or invalid scale"));
            }
            means.push(moment.mean());
            scales.push(deviation);
        }
        Ok(RunningStandardizationReport {
            observations: self.observations(),
            means,
            scales,
        })
    }
}
fn validate_moments(moments: &[Variance]) -> Result<()> {
    if moments.iter().any(|m| {
        !m.mean().is_finite()
            || !m.population_variance().is_finite()
            || m.population_variance() < 0.0
    }) {
        return Err(invalid("running estimator produced invalid moments"));
    }
    Ok(())
}
