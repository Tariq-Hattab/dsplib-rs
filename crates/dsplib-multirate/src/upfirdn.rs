// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Upsampling, finite impulse response (FIR) filtering and downsampling, with a
//! choice of edge extensions.

use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use crate::{Planar, PlanarBuf, Result};
use dsplib_core::execution::cancelled;
use dsplib_core::invalid;

/// How [`upfirdn`] extends each channel past its ends.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum UpfirdnPadding {
    /// A fixed value, zero by default.
    Constant(f64),
    /// The channel repeated.
    Wrap,
    /// The end sample repeated.
    Edge,
    /// The line through the two samples at each end.
    Smooth,
    /// A mirror that repeats the end sample.
    Symmetric,
    /// A mirror about the end sample.
    Reflect,
    /// A mirror that repeats the end sample, with the sign flipped in every
    /// other copy.
    Antisymmetric,
    /// A point reflection about the end sample.
    Antireflect,
    /// The line through the first and last samples.
    Line,
}

impl Default for UpfirdnPadding {
    fn default() -> Self {
        Self::Constant(0.0)
    }
}

impl UpfirdnPadding {
    /// Sample `index` of `x` extended past its ends. `x` is not empty, and
    /// has two samples or more for the modes that need two.
    fn extended(self, x: &[f64], index: isize) -> f64 {
        let n = x.len() as isize;
        if (0..n).contains(&index) {
            return x[index as usize];
        }
        let last = x[x.len() - 1];
        match self {
            Self::Constant(value) => value,
            Self::Wrap => x[index.rem_euclid(n) as usize],
            Self::Edge => {
                if index < 0 {
                    x[0]
                } else {
                    last
                }
            }
            Self::Smooth => {
                if index < 0 {
                    x[0] + index as f64 * (x[1] - x[0])
                } else {
                    last + (index - n + 1) as f64 * (last - x[x.len() - 2])
                }
            }
            Self::Line => {
                let slope = (last - x[0]) / (n - 1) as f64;
                if index < 0 {
                    x[0] + index as f64 * slope
                } else {
                    last + (index - n + 1) as f64 * slope
                }
            }
            Self::Symmetric | Self::Antisymmetric => {
                let m = index.rem_euclid(2 * n);
                if m < n {
                    x[m as usize]
                } else if self == Self::Symmetric {
                    x[(2 * n - 1 - m) as usize]
                } else {
                    -x[(2 * n - 1 - m) as usize]
                }
            }
            Self::Reflect => {
                let m = index.rem_euclid(2 * n - 2);
                x[if m < n { m } else { 2 * n - 2 - m } as usize]
            }
            Self::Antireflect => {
                // Point-symmetric about every multiple of `n - 1`, so each
                // whole period of `2 (n - 1)` adds twice the rise across `x`.
                let period = 2 * n - 2;
                let m = index.rem_euclid(period);
                let periods = index.div_euclid(period) as f64;
                let base = if m < n {
                    x[m as usize]
                } else {
                    2.0 * last - x[(period - m) as usize]
                };
                base + 2.0 * periods * (last - x[0])
            }
        }
    }

    fn needs_two_samples(self) -> bool {
        matches!(
            self,
            Self::Smooth | Self::Line | Self::Reflect | Self::Antireflect
        )
    }
}

/// Filters one channel. The first output is at `offset` on the upsampled grid.
/// Polyphase resampling starts at `(taps.len() - 1) / 2` to compensate for the filter delay.
pub(crate) fn upfirdn_row(
    taps: &[f64],
    x: &[f64],
    up: usize,
    down: usize,
    padding: UpfirdnPadding,
    offset: usize,
    output: &mut [f64],
) {
    for (n, out) in output.iter_mut().enumerate() {
        let position = offset + n * down;
        let base = (position / up) as isize;
        // A short filter may have no taps at this phase. Its contribution is zero.
        *out = taps[(position % up).min(taps.len())..]
            .iter()
            .step_by(up)
            .enumerate()
            .map(|(m, tap)| tap * padding.extended(x, base - m as isize))
            .sum();
    }
}

pub(crate) fn check_factors(up: usize, down: usize, frames: usize) -> Result<()> {
    if up == 0 || down == 0 {
        return Err(invalid("the up and down factors must be one or more"));
    }
    if frames == 0 {
        return Err(invalid("every channel needs at least one sample"));
    }
    Ok(())
}

pub(crate) fn check_length(frames: usize, padding: UpfirdnPadding) -> Result<()> {
    if frames < 2 && padding.needs_two_samples() {
        return Err(invalid(
            "this edge mode needs at least two samples per channel",
        ));
    }
    Ok(())
}

/// Upsamples each channel by `up`, filters it with `taps`, and keeps one sample in `down`.
///
/// `padding` extends each channel past its ends. Each output channel has
/// `((frames - 1) up + taps.len() - 1) / down + 1` samples. Matches SciPy's `upfirdn`.
///
/// # Examples
///
/// Insert a zero between samples. Two unit taps then repeat each input
/// twice, including the last sample in the filter tail.
///
/// ```
/// use dsplib_multirate::{Planar, UpfirdnPadding, upfirdn};
/// use std::sync::atomic::AtomicBool;
///
/// let input = Planar::new(&[1.0, 3.0, 5.0], 1)?;
/// let repeated = upfirdn(
///     &[1.0, 1.0], input, 2, 1, UpfirdnPadding::Constant(0.0),
///     &AtomicBool::new(false),
/// )?;
/// assert_eq!(repeated.channel(0), &[1.0, 1.0, 3.0, 3.0, 5.0, 5.0]);
/// # Ok::<(), dsplib_multirate::DspError>(())
/// ```
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `taps` is
/// empty, when `up` or `down` is zero, when a channel is empty, or when a
/// channel has one sample and `padding` is `Smooth`, `Line`, `Reflect` or
/// `Antireflect`, which read a second sample. An overflow in the output length or
/// the upsampled positions also gives an error. Returns
/// [`DspError::Cancelled`](crate::DspError::Cancelled) when `cancel` is set.
pub fn upfirdn(
    taps: &[f64],
    input: Planar<'_>,
    up: usize,
    down: usize,
    padding: UpfirdnPadding,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    if taps.is_empty() {
        return Err(invalid("upfirdn needs at least one tap"));
    }
    check_factors(up, down, input.frames())?;
    check_length(input.frames(), padding)?;
    let length = (input.frames() - 1)
        .checked_mul(up)
        .and_then(|last| last.checked_add(taps.len()))
        .ok_or_else(|| invalid("the upsampled length overflows"))?
        .div_ceil(down);
    let mut output = PlanarBuf::zeros(input.channels(), length)?;
    for (row, out) in input.rows().zip(output.rows_mut()) {
        cancelled(cancel)?;
        upfirdn_row(taps, row, up, down, padding, 0, out);
    }
    Ok(output)
}
