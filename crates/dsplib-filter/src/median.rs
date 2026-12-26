// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The running median and the running rank. The rank filter matches `scipy.signal`.

use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use crate::{Planar, PlanarBuf, Result};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;
use dsplib_stats::descriptive::{mean, median};
use dsplib_utils::transform::{SignalBlockLimits, channel_buf, finite};

/// How a running median fills a window that reaches past a segment edge.
///
/// # Equivalent names
///
/// [`Self::Constant`], [`Self::Reflect`], [`Self::Mirror`] and [`Self::Wrap`]
/// have the names of the modes of SciPy's `ndimage.median_filter`. [`Self::Edge`] is its
/// `nearest`. A constant of zero is the default of MATLAB's `medfilt1` and the rule of
/// SciPy's `medfilt`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MedianBoundary {
    /// Take the median of the samples inside the segment only.
    Shrink,
    /// Pad the window with the first or last sample of the segment.
    Edge,
    /// Pad the window with the mean of the samples at that segment edge.
    LocalMean,
    /// Pad the window with one value.
    Constant {
        /// Sets the padding value. It must be finite.
        value: f64,
    },
    /// Reflect about the edge, repeating the edge sample.
    Reflect,
    /// Reflect about the edge sample without repeating it.
    Mirror,
    /// Continue from the other end of the segment.
    Wrap,
}

/// The value a running median takes from a window of even length.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MedianMiddle {
    /// The mean of the two middle values, the rule of MATLAB's `medfilt1`.
    #[default]
    Mean,
    /// The upper of the two middle values, the rule of SciPy's
    /// `ndimage.median_filter`.
    Upper,
}

impl MedianMiddle {
    /// Returns the middle value and may rearrange the samples in `window`.
    fn of(self, window: &mut [f64]) -> f64 {
        match self {
            Self::Mean => median(window),
            Self::Upper => {
                let middle = window.len() / 2;
                *window.select_nth_unstable_by(middle, f64::total_cmp).1
            }
        }
    }
}

impl MedianBoundary {
    /// Maps an index outside a segment of `length` samples back into it by reflection or
    /// wrapping.
    fn fold(self, position: isize, length: usize) -> usize {
        let length = length as isize;
        let folded = match self {
            MedianBoundary::Reflect => {
                let at = position.rem_euclid(2 * length);
                if at >= length {
                    2 * length - 1 - at
                } else {
                    at
                }
            }
            MedianBoundary::Mirror if length > 1 => {
                let at = position.rem_euclid(2 * length - 2);
                if at >= length {
                    2 * length - 2 - at
                } else {
                    at
                }
            }
            MedianBoundary::Wrap => position.rem_euclid(length),
            _ => position.clamp(0, length - 1),
        };
        folded as usize
    }
}

/// Takes a running median of `width` samples on each channel. With the matching settings, it
/// matches MATLAB's `medfilt1` or SciPy's `ndimage.median_filter`.
///
/// # Window and padding
///
/// An even window holds `width / 2` samples before and `width / 2 - 1` after, and
/// `middle` sets its value. [`MedianBoundary::LocalMean`] pads with the mean of
/// `min(ceil(width / 2), floor(frames / 2))` samples.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`](crate::DspError::Cancelled) when `cancel` is set.
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the block fails the checks of
/// [`rectify`](dsplib_utils::rectify), when `width` is zero or exceeds `max_frames`, when
/// `boundary` is [`MedianBoundary::LocalMean`] and `frames` is less than two, when a
/// [`MedianBoundary::Constant`] value is not finite, or when the window
/// exceeds `max_block_bytes`.
/// Returns [`DspError::NonFinite`](crate::DspError::NonFinite) when an input or output
/// sample is NaN or infinite.
pub fn median_filter(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    width: usize,
    boundary: MedianBoundary,
    middle: MedianMiddle,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    median_filter_at(input, limits, width, 0, boundary, middle, cancel)
}

/// Runs [`median_filter`] with the window moved `origin` samples toward earlier
/// ones. This is the `origin` of SciPy's `ndimage.median_filter`.
///
/// # Errors
///
/// Returns the errors of [`median_filter`]. An `origin` below `-(width / 2)` or above
/// `(width - 1) / 2` gives [`DspError::Invalid`](crate::DspError::Invalid).
pub fn median_filter_at(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    width: usize,
    origin: isize,
    boundary: MedianBoundary,
    middle: MedianMiddle,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    limits.validate(input, cancel)?;
    if width > 0 && (origin < -((width / 2) as isize) || origin > ((width - 1) / 2) as isize) {
        return Err(invalid("the median origin lies outside the window"));
    }
    if width == 0
        || width > limits.max_frames
        || (matches!(boundary, MedianBoundary::LocalMean) && input.frames() < 2)
        || matches!(boundary, MedianBoundary::Constant { value } if !value.is_finite())
    {
        return Err(invalid("invalid median width or local-mean segment"));
    }
    check_array_bytes(width, 8, limits.max_block_bytes, "median window")?;
    let left = (width / 2) as isize + origin;
    let folds = matches!(
        boundary,
        MedianBoundary::Reflect | MedianBoundary::Mirror | MedianBoundary::Wrap
    );
    let shrinks = matches!(boundary, MedianBoundary::Shrink);
    let mut window = Vec::with_capacity(width);
    let mut output = Vec::with_capacity(input.samples().len());
    for row in input.rows() {
        let pad = width.div_ceil(2).min(row.len() / 2);
        let (first, last) = match boundary {
            MedianBoundary::LocalMean => (mean(&row[..pad]), mean(&row[row.len() - pad..])),
            MedianBoundary::Constant { value } => (value, value),
            _ => (row[0], row[row.len() - 1]),
        };
        let length = row.len() as isize;
        for index in 0..length {
            cancelled(cancel)?;
            window.clear();
            let start = index - left;
            let end = start + width as isize;
            if folds {
                window.extend((start..end).map(|at| row[boundary.fold(at, row.len())]));
            } else {
                let inside = start.clamp(0, length) as usize..end.clamp(0, length) as usize;
                if !shrinks {
                    window.resize((-start).max(0) as usize, first);
                }
                window.extend_from_slice(&row[inside]);
                if !shrinks {
                    window.resize(width, last);
                }
            }
            output.push(middle.of(&mut window));
        }
    }
    finite(&output)?;
    cancelled(cancel)?;
    channel_buf(output, input)
}

/// Replaces each sample of one channel with the value of rank `rank` among the
/// samples that `domain` marks around it.
///
/// Rank zero is the smallest value. Samples past either end count as zero.
///
/// # Difference from SciPy
///
/// SciPy's `order_filter` also uses the unmarked samples of the domain, except at the
/// smallest and largest rank.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `domain` has an even length, when
/// `rank` is not below the count of marked samples, or when a sample is NaN.
pub fn order_filter(signal: &[f64], domain: &[bool], rank: usize) -> Result<Vec<f64>> {
    if domain.len().is_multiple_of(2) {
        return Err(invalid(
            "the order filter domain needs an odd number of elements",
        ));
    }
    let offsets: Vec<isize> = (0..domain.len())
        .filter(|at| domain[*at])
        .map(|at| at as isize - (domain.len() / 2) as isize)
        .collect();
    if rank >= offsets.len() {
        return Err(invalid(
            "the rank must be below the count of marked samples in the domain",
        ));
    }
    if signal.iter().any(|value| value.is_nan()) {
        return Err(invalid("the order filter takes no NaN"));
    }
    let length = signal.len() as isize;
    let mut window = vec![0.0; offsets.len()];
    Ok((0..length)
        .map(|index| {
            for (slot, offset) in window.iter_mut().zip(&offsets) {
                let at = index + offset;
                *slot = if (0..length).contains(&at) {
                    signal[at as usize]
                } else {
                    0.0
                };
            }
            *window.select_nth_unstable_by(rank, f64::total_cmp).1
        })
        .collect())
}
