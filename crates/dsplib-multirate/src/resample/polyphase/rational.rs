// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Polyphase resampling by two whole factors. It matches SciPy's `resample_poly`.

use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use super::plan::{HALF_LENGTH, resample_poly_taps};
use crate::upfirdn::{UpfirdnPadding, check_factors, check_length, upfirdn_row};
use crate::{Planar, PlanarBuf, Result, Window};
use dsplib_core::execution::cancelled;
use dsplib_core::invalid;
use dsplib_filter::DEFAULT_FIR_TAP_LIMIT;
use dsplib_stats::descriptive::median;

/// The anti-alias filter of [`resample_poly`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PolyphaseFilter<'a> {
    /// A windowed-sinc low-pass of `20 max(up, down) + 1` taps with this taper,
    /// cut at `1 / max(up, down)` of Nyquist. SciPy's default is a Kaiser window
    /// with `beta` 5.
    Window(Window),
    /// [`Self::Window`] with `2 half_length max(up, down) + 1` taps.
    /// [`Self::Window`] uses a `half_length` of ten and builds at most
    /// [`DEFAULT_FIR_TAP_LIMIT`] taps.
    WindowOfHalfLength {
        /// The taper.
        window: Window,
        /// Taps on each side of the center, per unit of the larger factor.
        half_length: usize,
        /// The largest tap count the design builds.
        max_taps: usize,
    },
    /// These taps, at the upsampled rate.
    Taps(&'a [f64]),
}

/// How [`resample_poly`] treats the channel ends.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PolyphasePadding {
    /// A fixed value, zero by default.
    Constant(f64),
    /// [`UpfirdnPadding::Wrap`].
    Wrap,
    /// [`UpfirdnPadding::Edge`].
    Edge,
    /// [`UpfirdnPadding::Smooth`].
    Smooth,
    /// [`UpfirdnPadding::Symmetric`].
    Symmetric,
    /// [`UpfirdnPadding::Reflect`].
    Reflect,
    /// [`UpfirdnPadding::Antisymmetric`].
    Antisymmetric,
    /// [`UpfirdnPadding::Antireflect`].
    Antireflect,
    /// [`UpfirdnPadding::Line`].
    Line,
    /// Zeros after subtracting each channel's mean, which is added back.
    Mean,
    /// Zeros after subtracting each channel's median, which is added back.
    Median,
    /// Zeros after subtracting each channel's minimum, which is added back.
    Minimum,
    /// Zeros after subtracting each channel's maximum, which is added back.
    Maximum,
}

impl Default for PolyphasePadding {
    fn default() -> Self {
        Self::Constant(0.0)
    }
}

impl PolyphasePadding {
    /// The edge mode of [`upfirdn`].
    fn mode(self) -> UpfirdnPadding {
        match self {
            Self::Constant(value) => UpfirdnPadding::Constant(value),
            Self::Wrap => UpfirdnPadding::Wrap,
            Self::Edge => UpfirdnPadding::Edge,
            Self::Smooth => UpfirdnPadding::Smooth,
            Self::Symmetric => UpfirdnPadding::Symmetric,
            Self::Reflect => UpfirdnPadding::Reflect,
            Self::Antisymmetric => UpfirdnPadding::Antisymmetric,
            Self::Antireflect => UpfirdnPadding::Antireflect,
            Self::Line => UpfirdnPadding::Line,
            Self::Mean | Self::Median | Self::Minimum | Self::Maximum => UpfirdnPadding::default(),
        }
    }

    /// The value subtracted from `row` before filtering and added back after.
    fn background(self, row: &[f64]) -> Option<f64> {
        let values = row.iter().copied();
        match self {
            Self::Mean => Some(values.sum::<f64>() / row.len() as f64),
            Self::Median => Some(median(&mut row.to_vec())),
            Self::Minimum => Some(values.fold(f64::INFINITY, f64::min)),
            Self::Maximum => Some(values.fold(f64::NEG_INFINITY, f64::max)),
            _ => None,
        }
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Resamples each channel by `up / down`, in lowest terms, with a polyphase FIR filter.
///
/// Each output channel has `ceil(frames up / down)` samples. Matches SciPy's `resample_poly`.
/// [`resample_segment`](crate::resample_segment) takes sampling rates and derives the factors.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) for the cases of
/// [`upfirdn`](fn@crate::upfirdn), when given taps are empty, and the errors of the filter
/// design. Equal positive factors copy the input without checking the filter or padding.
/// Returns [`DspError::Cancelled`](crate::DspError::Cancelled) when `cancel` is set.
pub fn resample_poly(
    input: Planar<'_>,
    up: usize,
    down: usize,
    filter: PolyphaseFilter<'_>,
    padding: PolyphasePadding,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    let frames = input.frames();
    check_factors(up, down, frames)?;
    cancelled(cancel)?;
    let common = gcd(up, down);
    let (up, down) = (up / common, down / common);
    if up == 1 && down == 1 {
        return PlanarBuf::new(input.samples().to_vec(), input.channels());
    }
    let mode = padding.mode();
    check_length(frames, mode)?;
    let length_error = || invalid("the upsampled length overflows");
    let output_frames = frames
        .checked_mul(up)
        .ok_or_else(length_error)?
        .div_ceil(down);
    let mut taps = match filter {
        PolyphaseFilter::Taps(taps) => {
            if taps.is_empty() {
                return Err(invalid("the polyphase filter needs at least one tap"));
            }
            taps.to_vec()
        }
        PolyphaseFilter::Window(window) => {
            resample_poly_taps(up, down, window, HALF_LENGTH, DEFAULT_FIR_TAP_LIMIT)?
        }
        PolyphaseFilter::WindowOfHalfLength {
            window,
            half_length,
            max_taps,
        } => resample_poly_taps(up, down, window, half_length, max_taps)?,
    };
    // The first retained sample is at the filter center. Starting there skips the
    // leading zeros and discarded output of SciPy's padded filter.
    let offset = (taps.len() - 1) / 2;
    ((output_frames - 1) * down)
        .checked_add(offset)
        .ok_or_else(length_error)?;
    for tap in &mut taps {
        *tap *= up as f64;
    }
    let mut output = PlanarBuf::zeros(input.channels(), output_frames)?;
    for (row, out) in input.rows().zip(output.rows_mut()) {
        cancelled(cancel)?;
        match padding.background(row) {
            Some(background) => {
                let shifted: Vec<f64> = row.iter().map(|value| value - background).collect();
                upfirdn_row(&taps, &shifted, up, down, mode, offset, out);
                for slot in out {
                    *slot += background;
                }
            }
            None => upfirdn_row(&taps, row, up, down, mode, offset, out),
        }
    }
    Ok(output)
}
