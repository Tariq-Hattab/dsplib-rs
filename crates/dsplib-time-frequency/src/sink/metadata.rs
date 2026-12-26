// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The axes, interior ranges and size of a time-frequency output.

use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::Result;
use dsplib_core::invalid;

/// A regular time axis in sample positions. [`TimeFrequencyAxis::at`] gives the time in
/// seconds with the same rounding as a dense result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TimeFrequencyAxis {
    /// Number of time points on the axis.
    pub count: usize,
    /// Sample position of the first time point.
    pub first_sample: f64,
    /// Samples between two adjacent time points.
    pub hop_samples: usize,
    /// Sampling rate in hertz.
    pub sample_rate_hz: f64,
}

impl TimeFrequencyAxis {
    /// Returns the time of `index` in seconds, or `None` when `index` is not below
    /// `count`.
    pub fn at(&self, index: usize) -> Option<f64> {
        (index < self.count).then(|| {
            (index as f64 * self.hop_samples as f64 + self.first_sample) / self.sample_rate_hz
        })
    }
}

/// The axes and interior ranges of an output, without its coefficients.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TimeFrequencyMetadata {
    /// Number of channels.
    pub channels: usize,
    /// Frequency of each row in hertz, strictly increasing.
    pub frequencies_hz: Vec<f64>,
    /// The time axis.
    pub times: TimeFrequencyAxis,
    /// One half-open time-index range per frequency, as in
    /// [`crate::TimeFrequencyResult::interior_times`].
    pub interior_times: Vec<Range<usize>>,
    /// Original samples that no complete frame covers, as in
    /// [`crate::TimeFrequencyResult::uncovered_tail_samples`].
    pub uncovered_tail_samples: usize,
}

impl TimeFrequencyMetadata {
    /// Checks that the metadata describes a usable output.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when `channels`, the frequency count,
    /// `times.count` or `times.hop_samples` is zero, when the sampling rate is
    /// not positive and finite, when `first_sample` or the last time is not
    /// finite, when a frequency is negative or not finite, when a frequency is
    /// not above the one before it, when `interior_times` has a length other than the frequency
    /// count, when a range in it is reversed or ends past `times.count`, or
    /// when the value count overflows.
    pub fn validate(&self) -> Result<()> {
        if self.channels == 0
            || self.frequencies_hz.is_empty()
            || self.times.count == 0
            || self.times.hop_samples == 0
            || !(self.times.sample_rate_hz.is_finite() && self.times.sample_rate_hz > 0.0)
            || !self.times.first_sample.is_finite()
            || !self
                .times
                .at(self.times.count - 1)
                .is_some_and(f64::is_finite)
            || self
                .frequencies_hz
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
            || self.frequencies_hz.windows(2).any(|p| p[0] >= p[1])
            || self.interior_times.len() != self.frequencies_hz.len()
            || self
                .interior_times
                .iter()
                .any(|r| r.start > r.end || r.end > self.times.count)
        {
            return Err(invalid("invalid time-frequency output metadata"));
        }
        self.values()?;
        Ok(())
    }

    /// Returns the number of coefficients: the product of the channel, frequency and time counts.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when the product overflows `usize`.
    pub fn values(&self) -> Result<usize> {
        self.channels
            .checked_mul(self.frequencies_hz.len())
            .and_then(|n| n.checked_mul(self.times.count))
            .ok_or_else(|| invalid("time-frequency output geometry overflows"))
    }
}
