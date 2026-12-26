// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Upsampling by a whole factor.

use crate::Result;
use crate::{Planar, PlanarBuf};
use dsplib_core::invalid;

/// Multiplies the sample rate of each channel by `factor`. The first input sample goes
/// at index `phase`. The function fills the gaps with zeros, as in MATLAB's `upsample`.
///
/// # Method
///
/// Sample `m` of the input moves to position `m L + q`, and every other position is zero:
///
/// ```text
/// y(m L + q) = x(m),   m = 0, ..., N - 1
/// ```
///
/// where:
///
/// * `x` is one channel of `N` samples, and `y` the output of `N L` samples in the same unit.
/// * `L` is `factor`, without a unit.
/// * `q` is `phase`, in output samples.
///
/// # Special cases
///
/// * There is no filter. The spectrum of the input repeats `L` times below the new Nyquist
///   frequency. [`resample_poly`](crate::resample_poly) removes the copies.
/// * A factor of 1 copies the input.
///
/// # Reference
///
/// MATLAB Signal Processing Toolbox R2026a, `upsample`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `factor` is zero, when `phase`
/// is not below `factor`, or when the output size overflows.
///
/// # Examples
///
/// ```
/// use dsplib_multirate::{Planar, upsample};
///
/// let raised = upsample(Planar::new(&[1.0, 2.0], 1)?, 3, 1)?;
/// assert_eq!(raised.samples(), [0.0, 1.0, 0.0, 0.0, 2.0, 0.0]);
/// # Ok::<(), dsplib_multirate::DspError>(())
/// ```
pub fn upsample(input: Planar<'_>, factor: usize, phase: usize) -> Result<PlanarBuf> {
    if phase >= factor {
        return Err(invalid(
            "upsampling needs a factor of one or more and a phase below it",
        ));
    }
    let frames = input
        .frames()
        .checked_mul(factor)
        .ok_or_else(|| invalid("the upsampled length overflows"))?;
    let mut output = PlanarBuf::zeros(input.channels(), frames)?;
    for (row, out) in input.rows().zip(output.rows_mut()) {
        for (slot, value) in out[phase..].iter_mut().step_by(factor).zip(row) {
            *slot = *value;
        }
    }
    Ok(output)
}
