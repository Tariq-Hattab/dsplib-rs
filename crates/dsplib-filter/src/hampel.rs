// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Hampel despiking: samples far from the median of their window are replaced by it.
//!
//! The median absolute deviation is divided by the normal 0.75 quantile, and windows
//! shrink at the segment edges. Matches MATLAB's `hampel`.

use std::sync::atomic::AtomicBool;

use crate::{Planar, PlanarBuf, Result};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;
use dsplib_stats::descriptive::{NORMAL_QUARTILE, mad, median};
use dsplib_utils::transform::{SignalBlockLimits, finite};

/// The output of [`hampel`].
#[derive(Debug, Clone, PartialEq)]
pub struct Despiked {
    /// The samples with each outlier replaced by its window median.
    pub samples: PlanarBuf,
    /// Whether each sample was replaced, channel after channel.
    pub outliers: Vec<bool>,
}

/// Replaces outliers with the median of `2 * half_width + 1` samples, as in MATLAB's `hampel`.
///
/// A sample is an outlier if it differs from the median by more than `threshold` scaled
/// median absolute deviations.
///
/// # Errors
///
/// Returns [`crate::DspError::Cancelled`] when `cancel` is set.
/// Returns [`crate::DspError::Invalid`] when the block exceeds `limits`, `half_width` is zero,
/// the window exceeds `max_frames` or `max_block_bytes`, or `threshold` is negative or nonfinite.
/// Returns [`crate::DspError::NonFinite`] when an input or output sample is NaN
/// or infinite.
pub fn hampel(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    half_width: usize,
    threshold: f64,
    cancel: &AtomicBool,
) -> Result<Despiked> {
    limits.validate(input, cancel)?;
    let width = half_width
        .checked_mul(2)
        .and_then(|span| span.checked_add(1))
        .filter(|width| half_width > 0 && *width <= limits.max_frames)
        .ok_or_else(|| invalid("invalid Hampel window"))?;
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(invalid(
            "the Hampel threshold must be finite and not negative",
        ));
    }
    check_array_bytes(width, 8, limits.max_block_bytes, "Hampel window")?;
    let mut window = Vec::with_capacity(width);
    let mut output = Vec::with_capacity(input.samples().len());
    let mut outliers = Vec::with_capacity(input.samples().len());
    for row in input.rows() {
        for (index, &value) in row.iter().enumerate() {
            cancelled(cancel)?;
            let span =
                &row[index.saturating_sub(half_width)..(index + half_width + 1).min(row.len())];
            window.clear();
            window.extend_from_slice(span);
            let center = median(&mut window);
            let deviation = mad(span) / NORMAL_QUARTILE;
            let outlier = (value - center).abs() > threshold * deviation;
            output.push(if outlier { center } else { value });
            outliers.push(outlier);
        }
    }
    finite(&output)?;
    cancelled(cancel)?;
    Ok(Despiked {
        samples: PlanarBuf::new(output, input.channels())?,
        outliers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spike_is_replaced_and_a_step_is_kept() {
        let mut values = vec![0.0; 40];
        values[10] = 50.0;
        for (index, value) in values.iter_mut().enumerate().skip(25) {
            *value = 10.0 + 0.1 * (index % 3) as f64;
        }
        for (index, value) in values.iter_mut().enumerate().take(25) {
            *value += 0.1 * (index % 2) as f64;
        }
        values[10] = 50.0;
        let limits = SignalBlockLimits {
            max_channels: 1,
            max_frames: 40,
            max_block_bytes: 1 << 20,
        };
        let result = hampel(
            Planar::new(&values, 1).unwrap(),
            &limits,
            3,
            3.0,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(result.outliers[10]);
        assert!(result.samples.samples()[10] < 1.0);
        assert!(!result.outliers[25..].iter().any(|outlier| *outlier));
    }
}
