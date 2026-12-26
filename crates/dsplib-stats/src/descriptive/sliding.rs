// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The range of each channel in a centered window.

use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;

use crate::{DspError, Planar, PlanarBuf, Result, SignalBlockLimits};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;
use dsplib_utils::transform::{channel_buf, finite};

/// Returns the maximum minus the minimum in a centered window of odd `width` around each sample.
///
/// Windows shrink at the segment edges. `normalize` divides by the square root of `width`, also at
/// the edges. The work is linear in the number of samples.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
/// Returns [`DspError::Invalid`] when the block fails the checks of
/// [`SignalBlockLimits::validate`], when `width` is zero, even or exceeds
/// `max_frames`, or when a queue exceeds `max_block_bytes`.
/// Returns [`DspError::NonFinite`] when an input or output sample is NaN or infinite.
pub fn sliding_range(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    width: usize,
    normalize: bool,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    limits.validate(input, cancel)?;
    if width == 0 || width.is_multiple_of(2) || width > limits.max_frames {
        return Err(invalid("sliding range needs a bounded positive odd width"));
    }
    let queue = width.min(input.frames());
    check_array_bytes(
        queue,
        std::mem::size_of::<usize>(),
        limits.max_block_bytes,
        "sliding extrema queue",
    )?;
    let mut output = Vec::with_capacity(input.samples().len());
    let mut minima: VecDeque<usize> = VecDeque::with_capacity(queue);
    let mut maxima: VecDeque<usize> = VecDeque::with_capacity(queue);
    let factor = if normalize {
        (width as f64).sqrt().recip()
    } else {
        1.0
    };
    for row in input.rows() {
        minima.clear();
        maxima.clear();
        let mut next = 0;
        for index in 0..row.len() {
            cancelled(cancel)?;
            let start = index.saturating_sub(width / 2);
            let end = index
                .saturating_add(width / 2)
                .saturating_add(1)
                .min(row.len());
            while minima.front().is_some_and(|&value| value < start) {
                minima.pop_front();
            }
            while maxima.front().is_some_and(|&value| value < start) {
                maxima.pop_front();
            }
            while next < end {
                while minima.back().is_some_and(|&value| row[value] >= row[next]) {
                    minima.pop_back();
                }
                while maxima.back().is_some_and(|&value| row[value] <= row[next]) {
                    maxima.pop_back();
                }
                minima.push_back(next);
                maxima.push_back(next);
                next += 1;
            }
            // Each window contains its center, so each queue holds an extremum.
            let (Some(&high), Some(&low)) = (maxima.front(), minima.front()) else {
                return Err(DspError::Kernel(
                    "the sliding range lost its extrema".into(),
                ));
            };
            output.push((row[high] - row[low]) * factor);
        }
    }
    finite(&output)?;
    cancelled(cancel)?;
    channel_buf(output, input)
}
