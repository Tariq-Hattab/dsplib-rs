// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Downsampling by a whole factor.

use crate::Result;
use crate::{Planar, PlanarBuf};
use dsplib_core::invalid;

/// Keeps every `factor`-th sample of each channel, starting at index `phase`.
/// This divides the sample rate by `factor` and matches MATLAB's `downsample`.
///
/// # Method
///
/// ```text
/// y(m) = x(m M + q),   m = 0, 1, ... while m M + q < N
/// ```
///
/// where:
///
/// * `x` is one channel of `N` samples, and `y` the output in the same unit. It has
///   `(N - q) / M` samples, rounded up.
/// * `M` is `factor`, without a unit.
/// * `q` is `phase`, in input samples.
///
/// # Special cases
///
/// * There is no filter. Content above the new Nyquist frequency folds onto lower frequencies.
///   [`decimate`](fn@crate::decimate) filters first.
/// * A factor of 1 copies the input.
/// * A phase at or past the end of the channels keeps nothing, which is an error. MATLAB returns
///   an empty array.
///
/// # Reference
///
/// MATLAB Signal Processing Toolbox R2026a, `downsample`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `factor` is zero, or when
/// `phase` is at least `factor` or at least the channel length.
///
/// # Examples
///
/// ```
/// use dsplib_multirate::{Planar, downsample};
///
/// let input = [0.0, 1.0, 2.0, 3.0, 4.0];
/// let kept = downsample(Planar::new(&input, 1)?, 2, 1)?;
/// assert_eq!(kept.samples(), [1.0, 3.0]);
/// # Ok::<(), dsplib_multirate::DspError>(())
/// ```
pub fn downsample(input: Planar<'_>, factor: usize, phase: usize) -> Result<PlanarBuf> {
    if phase >= factor || phase >= input.frames() {
        return Err(invalid(
            "downsampling needs a factor of one or more, and a phase below it and below the channel length",
        ));
    }
    let samples = input
        .rows()
        .flat_map(|row| row[phase..].iter().step_by(factor).copied())
        .collect();
    PlanarBuf::new(samples, input.channels())
}
