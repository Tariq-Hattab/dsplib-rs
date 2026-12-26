// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Canonical correlation analysis (CCA) between a signal and its lagged copy separates
//! sources by decreasing autocorrelation (De Clercq et al., 2006).

use std::sync::atomic::AtomicBool;

use faer::Mat;

use crate::{DspError, Planar, PlanarBuf, Result};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;
use dsplib_stats::mean;
use dsplib_utils::transform::{SignalBlockLimits, finite};

/// A fitted separation from [`cca_separation`].
#[derive(Debug, Clone, PartialEq)]
pub struct CcaSeparation {
    channels: usize,
    center: Vec<f64>,
    unmixing: Vec<f64>,
    mixing: Vec<f64>,
    correlations: Vec<f64>,
}

impl CcaSeparation {
    /// The canonical correlations between the signal and its lagged copy, one per source,
    /// highest first.
    #[must_use]
    pub fn correlations(&self) -> &[f64] {
        &self.correlations
    }

    /// Each row gives one source's weights on the centered channels, in source order.
    ///
    /// Each row's largest-magnitude weight is positive.
    #[must_use]
    pub fn unmixing(&self) -> &[f64] {
        &self.unmixing
    }

    /// The inverse of the unmixing matrix. Each row gives one channel's weights on the sources.
    #[must_use]
    pub fn mixing(&self) -> &[f64] {
        &self.mixing
    }

    /// The mean of each channel, which is subtracted before the unmixing.
    #[must_use]
    pub fn center(&self) -> &[f64] {
        &self.center
    }

    fn check(
        &self,
        input: Planar<'_>,
        limits: &SignalBlockLimits,
        cancel: &AtomicBool,
    ) -> Result<()> {
        limits.validate(input, cancel)?;
        if input.channels() != self.channels {
            return Err(invalid(
                "the block's channel count differs from the separation's",
            ));
        }
        Ok(())
    }

    /// Returns the sources of `input`, one row each.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set,
    /// [`DspError::Invalid`] when the block exceeds `limits` or its channel
    /// count differs from the fit's, and [`DspError::NonFinite`] when an input
    /// or output sample is NaN or infinite.
    pub fn sources(
        &self,
        input: Planar<'_>,
        limits: &SignalBlockLimits,
        cancel: &AtomicBool,
    ) -> Result<PlanarBuf> {
        self.check(input, limits, cancel)?;
        let mut output = vec![0.0; input.samples().len()];
        for (source, out) in output.chunks_exact_mut(input.frames()).enumerate() {
            cancelled(cancel)?;
            let weights = &self.unmixing[source * self.channels..(source + 1) * self.channels];
            for ((row, center), weight) in input.rows().zip(&self.center).zip(weights) {
                for (value, sample) in out.iter_mut().zip(row) {
                    *value += weight * (sample - center);
                }
            }
        }
        finite(&output)?;
        PlanarBuf::new(output, self.channels)
    }

    /// Returns `input` with the listed sources projected out.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`sources`](Self::sources), and
    /// [`DspError::Invalid`] when a listed source does not exist.
    pub fn remove(
        &self,
        input: Planar<'_>,
        removed: &[usize],
        limits: &SignalBlockLimits,
        cancel: &AtomicBool,
    ) -> Result<PlanarBuf> {
        if removed.iter().any(|&source| source >= self.channels) {
            return Err(invalid("a removed CCA source does not exist"));
        }
        let sources = self.sources(input, limits, cancel)?;
        let mut output = input.to_buf();
        for (channel, row) in output.rows_mut().enumerate() {
            cancelled(cancel)?;
            for &source in removed {
                let weight = self.mixing[channel * self.channels + source];
                for (value, activity) in row.iter_mut().zip(sources.channel(source)) {
                    *value -= weight * activity;
                }
            }
        }
        finite(output.samples())?;
        Ok(output)
    }
}

/// The centered span `[start, start + rows)` of every channel, one column each.
fn span(input: Planar<'_>, start: usize, rows: usize) -> Mat<f64> {
    let means: Vec<f64> = input
        .rows()
        .map(|row| mean(&row[start..start + rows]))
        .collect();
    Mat::from_fn(rows, input.channels(), |t, channel| {
        input.channel(channel)[start + t] - means[channel]
    })
}

/// Fits the separation to the whole block with a lag of one sample.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
/// Returns [`DspError::Invalid`] when the block exceeds `limits`, when it has
/// fewer than two frames more than channels, or when the channels are linearly
/// dependent.
/// Returns [`DspError::NonFinite`] when an input sample or a fitted weight is
/// NaN or infinite.
/// Returns [`DspError::Kernel`] when a decomposition fails.
pub fn cca_separation(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    cancel: &AtomicBool,
) -> Result<CcaSeparation> {
    cca_separation_with_lag(input, 1, limits, cancel)
}

/// Fits the separation between the block and itself `lag` samples later.
/// A lag of 1 is the usual blind source separation by autocorrelation.
///
/// # Errors
///
/// Returns the errors of [`cca_separation`]. Returns [`DspError::Invalid`] when `lag`
/// is zero, or when the frames after the lag do not outnumber the channels.
pub fn cca_separation_with_lag(
    input: Planar<'_>,
    lag: usize,
    limits: &SignalBlockLimits,
    cancel: &AtomicBool,
) -> Result<CcaSeparation> {
    limits.validate(input, cancel)?;
    if lag == 0 {
        return Err(invalid("a CCA lag must be at least one sample"));
    }
    let channels = input.channels();
    let rows = input.frames().saturating_sub(lag);
    if rows < channels + 1 {
        return Err(invalid(
            "CCA needs more frames than channels after the lag is removed",
        ));
    }
    check_array_bytes(4 * rows * channels, 8, limits.max_block_bytes, "CCA spans")?;
    let earlier = span(input, 0, rows);
    let later = span(input, lag, rows);
    cancelled(cancel)?;
    let first = earlier.qr();
    let second = later.qr();
    let triangle = first.thin_R();
    let largest = (0..channels)
        .map(|i| triangle[(i, i)].abs())
        .fold(0.0, f64::max);
    let tolerance = f64::EPSILON * rows as f64 * largest;
    let rank_ok = |r: faer::MatRef<'_, f64>| (0..channels).all(|i| r[(i, i)].abs() > tolerance);
    if !rank_ok(triangle) || !rank_ok(second.thin_R()) {
        return Err(invalid("CCA channels are linearly dependent"));
    }
    let cross = first.compute_thin_Q().transpose() * second.compute_thin_Q();
    let svd = cross
        .svd()
        .map_err(|error| DspError::Kernel(format!("CCA SVD failed: {error:?}")))?;
    let correlations: Vec<f64> = svd
        .S()
        .column_vector()
        .iter()
        .map(|value| value.min(1.0))
        .collect();
    cancelled(cancel)?;
    // Solve R A = L sqrt(rows - 1) by back substitution. R is the triangular factor of the first
    // block and L holds the left singular vectors of the cross product.
    let scale = ((rows - 1) as f64).sqrt();
    let left = svd.U();
    let mut unmixing = vec![0.0; channels * channels];
    for source in 0..channels {
        let row = &mut unmixing[source * channels..(source + 1) * channels];
        for i in (0..channels).rev() {
            let known: f64 = (i + 1..channels).map(|j| triangle[(i, j)] * row[j]).sum();
            row[i] = (left[(i, source)] * scale - known) / triangle[(i, i)];
        }
        let peak = row.iter().fold(
            0.0_f64,
            |peak, w| if w.abs() > peak.abs() { *w } else { peak },
        );
        if peak < 0.0 {
            row.iter_mut().for_each(|w| *w = -*w);
        }
    }
    finite(&unmixing)?;
    let mixing = Mat::from_fn(channels, channels, |s, c| unmixing[s * channels + c])
        .thin_svd()
        .map_err(|error| DspError::Kernel(format!("CCA mixing SVD failed: {error:?}")))?
        .pseudoinverse();
    let mixing: Vec<f64> = (0..channels)
        .flat_map(|channel| (0..channels).map(move |source| (channel, source)))
        .map(|(channel, source)| mixing[(channel, source)])
        .collect();
    finite(&mixing)?;
    Ok(CcaSeparation {
        channels,
        center: input.rows().map(mean).collect(),
        unmixing,
        mixing,
        correlations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slow_source_comes_first_and_removing_nothing_changes_nothing() {
        let frames = 2000;
        let mut state = 7_u64;
        let mut noise = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let slow: Vec<f64> = (0..frames).map(|t| (t as f64 * 0.01).sin()).collect();
        let white: Vec<f64> = (0..frames).map(|_| noise()).collect();
        let mut samples = Vec::new();
        for (a, b) in [(1.0, 0.5), (0.3, 1.0)] {
            samples.extend(
                slow.iter()
                    .zip(&white)
                    .map(|(s, w)| a * s + b * w + 0.01 * noise()),
            );
        }
        let input = Planar::new(&samples, 2).unwrap();
        let limits = SignalBlockLimits {
            max_channels: 2,
            max_frames: frames,
            max_block_bytes: 1 << 24,
        };
        let cancel = AtomicBool::new(false);
        let fit = cca_separation(input, &limits, &cancel).unwrap();
        assert!(fit.correlations()[0] > 0.99 && fit.correlations()[1] < 0.2);
        let kept = fit.remove(input, &[], &limits, &cancel).unwrap();
        assert_eq!(kept.samples(), input.samples());
        let cleaned = fit.remove(input, &[1], &limits, &cancel).unwrap();
        for (row, weight) in cleaned.rows().zip([1.0, 0.3]) {
            let worst = row
                .iter()
                .zip(&slow)
                .skip(10)
                .map(|(x, s)| (x - weight * s).abs())
                .fold(0.0, f64::max);
            assert!(worst < 0.1, "{worst}");
        }
    }
}
