// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Fits a mean or least-squares line in blocks and subtracts it from a segment. Breakpoints allow
//! a separate line fit on each piece.

use serde::{Deserialize, Serialize};

use crate::{DspError, Result};
use dsplib_utils::Sum;

/// The trend to remove from a segment before further processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Detrend {
    /// Leave the samples unchanged. This is the default.
    #[default]
    None,
    /// Subtract the segment's mean.
    Constant,
    /// Subtract the least-squares straight line through the segment.
    Linear,
}

/// One channel's fitted trend, as an offset and a slope about the segment center.
///
/// The offset is exactly the segment mean. The slope is independent of where the
/// segment starts.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Trend {
    offset: f64,
    slope: f64,
    center: f64,
}

impl Trend {
    /// The trend that removes nothing.
    pub const IDENTITY: Self = Self {
        offset: 0.0,
        slope: 0.0,
        center: 0.0,
    };

    /// Returns whether the trend removes nothing.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.offset == 0.0 && self.slope == 0.0
    }

    /// Returns the value this trend predicts at segment index `index`.
    #[inline]
    #[must_use]
    pub fn at(&self, index: usize) -> f64 {
        self.offset + self.slope * (index as f64 - self.center)
    }
}

/// Accumulates the sums a fit needs, one accumulator per lane, block by block.
#[derive(Debug)]
pub struct Fit {
    mode: Detrend,
    lanes: usize,
    center: f64,
    values: Vec<Sum>,
    weighted: Vec<Sum>,
    seen: usize,
}

fn finish_lane(mode: Detrend, count: f64, center: f64, value: Sum, weighted: Sum) -> Result<Trend> {
    let spread = count * (count * count - 1.0) / 12.0;
    let offset = value.value() / count;
    let slope = if mode == Detrend::Linear {
        if spread <= 0.0 {
            return Err(DspError::Invalid(
                "a linear trend needs at least two samples".into(),
            ));
        }
        weighted.value() / spread
    } else {
        0.0
    };
    if !offset.is_finite() || !slope.is_finite() {
        return Err(DspError::NonFinite("trend fit"));
    }
    Ok(Trend {
        offset,
        slope,
        center,
    })
}

/// Fits the trend of a complete single-channel frame. The sums are compensated as in
/// [`Fit`], with accumulators on the stack.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] for a linear fit of fewer than two samples,
/// and [`DspError::NonFinite`] when the fit is not finite.
pub fn fit_single(mode: Detrend, samples: &[f64]) -> Result<Trend> {
    if mode == Detrend::None {
        return Ok(Trend::IDENTITY);
    }
    let center = (samples.len() as f64 - 1.0) / 2.0;
    let mut value = Sum::default();
    let mut weighted = Sum::default();
    for (index, sample) in samples.iter().enumerate() {
        value.add(*sample);
        if mode == Detrend::Linear {
            weighted.add((index as f64 - center) * sample);
        }
    }
    finish_lane(mode, samples.len() as f64, center, value, weighted)
}

impl Fit {
    /// Starts a fit of `lanes` interleaved channels over `sample_count` samples.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `lanes` is zero, or for a linear fit
    /// of fewer than two samples.
    pub fn new(mode: Detrend, lanes: usize, sample_count: usize) -> Result<Self> {
        if lanes == 0 {
            return Err(DspError::Invalid("a fit needs at least one lane".into()));
        }
        if mode == Detrend::Linear && sample_count < 2 {
            return Err(DspError::Invalid(
                "a linear trend needs at least two samples".into(),
            ));
        }
        Ok(Self {
            mode,
            lanes,
            center: (sample_count as f64 - 1.0) / 2.0,
            values: vec![Sum::default(); lanes],
            weighted: vec![Sum::default(); lanes],
            seen: 0,
        })
    }

    /// Adds one interleaved block whose first position is segment index `start`.
    pub fn observe(&mut self, block: &[f64], start: usize) {
        if self.mode == Detrend::None {
            return;
        }
        for (offset, position) in block.chunks_exact(self.lanes).enumerate() {
            let time = (start + offset) as f64 - self.center;
            for (lane, value) in position.iter().enumerate() {
                self.values[lane].add(*value);
                if self.mode == Detrend::Linear {
                    self.weighted[lane].add(time * *value);
                }
            }
            self.seen += 1;
        }
    }

    /// Returns the fitted trend of each lane.
    ///
    /// For `n` equally spaced samples, the squared distances from the center sum to `n (n^2 - 1)
    /// / 12`. This sum is the denominator of the fitted slope.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the fit did not observe exactly
    /// `sample_count` positions, and [`DspError::NonFinite`] when a trend is
    /// not finite.
    pub fn finish(self, sample_count: usize) -> Result<Vec<Trend>> {
        if self.mode == Detrend::None {
            return Ok(vec![Trend::IDENTITY; self.lanes]);
        }
        if self.seen != sample_count {
            return Err(DspError::Invalid(
                "the trend fit did not observe the whole segment".into(),
            ));
        }
        let count = sample_count as f64;
        (0..self.lanes)
            .map(|lane| {
                finish_lane(
                    self.mode,
                    count,
                    self.center,
                    self.values[lane],
                    self.weighted[lane],
                )
            })
            .collect()
    }
}

/// Subtracts each lane's trend from an interleaved block starting at segment
/// index `start`.
pub fn remove(block: &mut [f64], lanes: usize, trends: &[Trend], start: usize) {
    if trends.iter().all(Trend::is_identity) {
        return;
    }
    for (offset, position) in block.chunks_exact_mut(lanes).enumerate() {
        for (value, trend) in position.iter_mut().zip(trends) {
            *value -= trend.at(start + offset);
        }
    }
}

/// Subtracts a least-squares line from each piece between breakpoints.
///
/// Zero and the data length also bound the pieces. The breakpoints may come in any
/// order and may repeat. Matches SciPy's `signal.detrend` with `bp`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when a breakpoint exceeds the length.
pub fn detrend_pieces(data: &mut [f64], breakpoints: &[usize]) -> Result<()> {
    if breakpoints.iter().any(|at| *at > data.len()) {
        return Err(DspError::Invalid(
            "a breakpoint exceeds the data length".into(),
        ));
    }
    let mut edges = vec![0, data.len()];
    edges.extend_from_slice(breakpoints);
    edges.sort_unstable();
    edges.dedup();
    for pair in edges.windows(2) {
        let piece = &mut data[pair[0]..pair[1]];
        let count = piece.len() as f64;
        if piece.len() == 1 {
            // The minimum-norm fit of one sample is the sample.
            piece[0] = 0.0;
            continue;
        }
        let center = (count + 1.0) / 2.0;
        let mean = piece.iter().sum::<f64>() / count;
        let moment: f64 = piece
            .iter()
            .enumerate()
            .map(|(index, value)| ((index + 1) as f64 - center) * (value - mean))
            .sum();
        let slope = moment / (count * (count * count - 1.0) / 12.0);
        for (index, value) in piece.iter_mut().enumerate() {
            *value -= mean + slope * ((index + 1) as f64 - center);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit_one(mode: Detrend, values: &[f64]) -> Trend {
        let mut fit = Fit::new(mode, 1, values.len()).unwrap();
        for (index, chunk) in values.chunks(7).enumerate() {
            fit.observe(chunk, index * 7);
        }
        fit.finish(values.len()).unwrap()[0]
    }

    #[test]
    fn a_constant_trend_is_the_mean_and_leaves_a_zero_mean_signal() {
        let values: Vec<f64> = (0..1000).map(|i| 5.0 + (i as f64 * 0.01).sin()).collect();
        let trend = fit_one(Detrend::Constant, &values);
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        assert!((trend.offset - mean).abs() < 1e-12);
        assert_eq!(trend.slope, 0.0);
        let mut detrended = values.clone();
        remove(&mut detrended, 1, &[trend], 0);
        let residual = detrended.iter().sum::<f64>() / detrended.len() as f64;
        assert!(residual.abs() < 1e-12, "residual mean was {residual}");
    }

    #[test]
    fn a_linear_trend_recovers_an_exact_ramp_and_removes_it_completely() {
        let count = 4096;
        let values: Vec<f64> = (0..count).map(|i| 3.25 + 0.125 * i as f64).collect();
        let trend = fit_one(Detrend::Linear, &values);
        assert!(
            (trend.slope - 0.125).abs() < 1e-12,
            "slope was {}",
            trend.slope
        );
        let mut detrended = values.clone();
        remove(&mut detrended, 1, &[trend], 0);
        for (index, value) in detrended.iter().enumerate() {
            assert!(value.abs() < 1e-9, "sample {index} left {value} behind");
        }
    }

    #[test]
    fn a_linear_fit_leaves_a_residual_orthogonal_to_both_fitted_terms() {
        // The residual of a least-squares line fit is orthogonal to the constant
        // and to the ramp, up to rounding.
        let count = 2048;
        let mixed: Vec<f64> = (0..count)
            .map(|i| -10.0 + 0.03 * i as f64 + 7.0 * (i as f64 * 0.05).sin())
            .collect();
        let trend = fit_one(Detrend::Linear, &mixed);
        let mut residual = mixed.clone();
        remove(&mut residual, 1, &[trend], 0);
        let center = (count as f64 - 1.0) / 2.0;
        let scale = mixed.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let sum: f64 = residual.iter().sum();
        let tilt: f64 = residual
            .iter()
            .enumerate()
            .map(|(index, value)| (index as f64 - center) * value)
            .sum();
        assert!(
            sum.abs() < 1e-9 * scale * count as f64,
            "residual mean was not zero: {sum}"
        );
        assert!(
            tilt.abs() < 1e-9 * scale * (count as f64).powi(2),
            "residual still correlates with the index: {tilt}"
        );
        // Removing the trend a second time changes nothing further.
        let again = fit_one(Detrend::Linear, &residual);
        assert!(again.offset.abs() < 1e-9 * scale);
        assert!(again.slope.abs() < 1e-9 * scale);
    }

    #[test]
    fn lanes_are_fitted_independently() {
        let count = 512;
        let mut interleaved = Vec::with_capacity(count * 2);
        for index in 0..count {
            interleaved.push(1.0 + 0.5 * index as f64);
            interleaved.push(-4.0 - 0.25 * index as f64);
        }
        let mut fit = Fit::new(Detrend::Linear, 2, count).unwrap();
        fit.observe(&interleaved, 0);
        let trends = fit.finish(count).unwrap();
        assert!((trends[0].slope - 0.5).abs() < 1e-12);
        assert!((trends[1].slope + 0.25).abs() < 1e-12);
        remove(&mut interleaved, 2, &trends, 0);
        assert!(interleaved.iter().all(|value| value.abs() < 1e-9));
    }

    #[test]
    fn compensated_summation_beats_the_naive_sum_on_a_long_ramp() {
        // A ramp of two million samples with a large offset. The naive sum of the
        // weighted products loses bits that the slope depends on.
        let count = 2_000_000_usize;
        let mut fit = Fit::new(Detrend::Linear, 1, count).unwrap();
        let mut block = vec![0.0; 8192];
        let mut start = 0;
        while start < count {
            let take = block.len().min(count - start);
            for (offset, slot) in block[..take].iter_mut().enumerate() {
                *slot = 1.0e6 + 1.0e-3 * (start + offset) as f64;
            }
            fit.observe(&block[..take], start);
            start += take;
        }
        let trend = fit.finish(count).unwrap()[0];
        assert!(
            (trend.slope - 1.0e-3).abs() < 1e-15,
            "slope was {}",
            trend.slope
        );
    }
}
