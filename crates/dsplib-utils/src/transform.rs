// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Whole-segment transforms of planar, finite `f64` samples.

use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use crate::{DspError, Planar, PlanarBuf, Result};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;

/// The maximum channel count, frame count and array size a block method accepts.
/// A method checks them before it allocates. Allocator and kernel metadata are
/// excluded.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SignalBlockLimits {
    /// Maximum channel count.
    pub max_channels: usize,
    /// Maximum frame count per channel. Median and sliding-range widths are also capped by it.
    pub max_frames: usize,
    /// Maximum bytes in the input block, and separately in each work array.
    pub max_block_bytes: u64,
}

impl SignalBlockLimits {
    /// Checks `input` against these limits before a method allocates.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set,
    /// [`DspError::Invalid`] when `input` exceeds a limit, and
    /// [`DspError::NonFinite`] when it holds a NaN or infinite value.
    pub fn validate(&self, input: Planar<'_>, cancel: &AtomicBool) -> Result<()> {
        cancelled(cancel)?;
        if input.channels() > self.max_channels || input.frames() > self.max_frames {
            return Err(invalid("the signal exceeds the channel or frame limit"));
        }
        finite_input(input.samples())?;
        check_array_bytes(
            input.samples().len(),
            8,
            self.max_block_bytes,
            "signal block",
        )
    }
}

pub(crate) fn finite_input(values: &[f64]) -> Result<()> {
    if dsplib_core::all_finite(values) {
        Ok(())
    } else {
        Err(DspError::NonFinite("signal block input"))
    }
}

/// Checks that every value is finite.
///
/// # Errors
///
/// Returns [`DspError::NonFinite`] when a value is NaN or infinite.
pub fn finite(values: &[f64]) -> Result<()> {
    if dsplib_core::all_finite(values) {
        Ok(())
    } else {
        Err(DspError::NonFinite("signal transform output"))
    }
}

/// Returns the absolute value of every sample, in a block of the same shape.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
/// Returns [`DspError::Invalid`] when the channel or frame count exceeds
/// its maximum, or when the input block exceeds `max_block_bytes`.
/// Returns [`DspError::NonFinite`] when an input sample is NaN or infinite.
pub fn rectify(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    limits.validate(input, cancel)?;
    let mut output = Vec::with_capacity(input.samples().len());
    for channel in input.rows() {
        cancelled(cancel)?;
        output.extend(channel.iter().map(|v| v.abs()));
    }
    cancelled(cancel)?;
    PlanarBuf::new(output, input.channels())
}

/// Takes centered differences `order` times, with one-sided differences at both endpoints.
///
/// Each pass divides by `sample_interval_seconds` and matches MATLAB's `gradient`.
/// An order of zero returns a copy of the input.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
/// Returns [`DspError::Invalid`] when:
///
/// - the block fails the checks of [`rectify`],
/// - `order` exceeds `max_order`, or `order` is positive and `frames` is less than two,
/// - `sample_interval_seconds` is not finite and positive,
/// - one row exceeds `max_block_bytes`.
///
/// Returns [`DspError::NonFinite`] when an input sample or a derivative is
/// NaN or infinite.
pub fn derivative(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    order: usize,
    max_order: usize,
    sample_interval_seconds: f64,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    limits.validate(input, cancel)?;
    let frames = input.frames();
    if order > max_order
        || (order > 0 && frames < 2)
        || !sample_interval_seconds.is_finite()
        || sample_interval_seconds <= 0.0
    {
        return Err(invalid(
            "invalid derivative order, sample interval or segment length",
        ));
    }
    let mut output = input.to_buf();
    check_array_bytes(frames, 8, limits.max_block_bytes, "derivative row")?;
    let mut scratch = vec![0.0; frames];
    for row in output.rows_mut() {
        for _ in 0..order {
            cancelled(cancel)?;
            scratch[0] = (row[1] - row[0]) / sample_interval_seconds;
            for index in 1..row.len() - 1 {
                scratch[index] =
                    ((row[index + 1] - row[index - 1]) / 2.0) / sample_interval_seconds;
            }
            let last = row.len() - 1;
            scratch[last] = (row[last] - row[last - 1]) / sample_interval_seconds;
            finite(&scratch)?;
            row.copy_from_slice(&scratch);
        }
    }
    cancelled(cancel)?;
    Ok(output)
}

#[doc(hidden)]
pub fn channel_buf(output: Vec<f64>, input: Planar<'_>) -> Result<PlanarBuf> {
    PlanarBuf::new(output, input.channels())
}
