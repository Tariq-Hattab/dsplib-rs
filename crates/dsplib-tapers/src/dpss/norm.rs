// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tapers scaled to unit energy or to a peak of one.

use realfft::RealFftPlanner;

use super::sequences::{dpss, dpss_sampled};
use crate::{DspError, Result, Sampling};
use dsplib_core::invalid;

/// How [`Window::Dpss`](crate::Window::Dpss) scales its taper.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DpssNorm {
    /// Unit energy.
    UnitEnergy,
    /// Peak one, with an even length `M` also scaled by `M^2 / (M^2 + NW)`,
    /// where `NW` is the time-half-bandwidth product. The default.
    #[default]
    Approximate,
    /// Peak one, with an even length scaled so that the taper sampled half a
    /// sample later has a peak of one.
    Subsample,
}

/// Computes the `count` most concentrated Slepian tapers of `length` samples,
/// one after another, scaled by `norm`.
///
/// Matches SciPy's `dpss` with `Kmax` and `norm`.
///
/// # Scale
///
/// Peak norms divide every taper by the largest value of the set. At even
/// length they also apply the correction of [`DpssNorm`]. The correction is
/// computed from the first taper and applied to all of them.
///
/// # Errors
///
/// The errors of [`dpss_sampled`], and [`DspError::Kernel`] when the FFT fails.
///
/// # Examples
///
/// Split the flat output into one row per taper. With peak scaling, the
/// whole set shares a scale factor. An odd length needs no correction.
///
/// ```
/// use dsplib_tapers::{DpssNorm, Sampling, dpss_windows};
///
/// let values = dpss_windows(65, 2.5, 4, Sampling::Symmetric, DpssNorm::Approximate)?;
/// assert_eq!(values.chunks_exact(65).len(), 4);
/// let peak = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
/// assert_eq!(peak, 1.0);
/// # Ok::<(), dsplib_tapers::DspError>(())
/// ```
pub fn dpss_windows(
    length: usize,
    time_bandwidth: f64,
    count: usize,
    sampling: Sampling,
    norm: DpssNorm,
) -> Result<Vec<f64>> {
    // The periodic form scales the symmetric set one sample longer, then drops
    // the last sample.
    let m = length
        .checked_add(usize::from(sampling == Sampling::Periodic))
        .ok_or_else(|| invalid("the periodic taper length overflows"))?;
    let set = dpss_sampled(m, time_bandwidth, count, Sampling::Symmetric)?;
    let mut values = set.values;
    if norm != DpssNorm::UnitEnergy {
        let peak = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        values.iter_mut().for_each(|value| *value /= peak);
        if m.is_multiple_of(2) {
            let size = m as f64;
            let correction = if norm == DpssNorm::Approximate {
                size * size / (size * size + time_bandwidth)
            } else {
                let mut input = values[..m].to_vec();
                let forward = RealFftPlanner::<f64>::new().plan_fft_forward(m);
                let mut spectrum = forward.make_output_vec();
                forward
                    .process(&mut input, &mut spectrum)
                    .map_err(|error| DspError::Kernel(error.to_string()))?;
                let turn = std::f64::consts::PI * (1.0 - 1.0 / size);
                let shifted: f64 = spectrum[1..]
                    .iter()
                    .enumerate()
                    .map(|(index, value)| {
                        let rotation = rustfft::num_complex::Complex::from_polar(
                            1.0,
                            turn * (index + 1) as f64,
                        );
                        2.0 * (value * rotation).re
                    })
                    .sum();
                size / (spectrum[0].re + shifted)
            };
            values.iter_mut().for_each(|value| *value *= correction);
        }
    }
    if m == length {
        return Ok(values);
    }
    Ok(values
        .chunks_exact(m)
        .flat_map(|taper| taper[..length].iter().copied())
        .collect())
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-SnippetCopyrightText: 2003 SciPy Developers
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
/// The first Slepian taper of length `m`, scaled by `norm`.
/// Adapted from SciPy 1.17.1 `scipy.signal.windows.dpss`.
pub(crate) fn slepian(m: usize, time_bandwidth: f64, norm: DpssNorm) -> Result<Vec<f64>> {
    use std::f64::consts::PI;
    let set = dpss(m, time_bandwidth, 1)?;
    let mut values = set
        .taper(0)
        .ok_or_else(|| invalid("the DPSS set is empty"))?
        .to_vec();
    if norm == DpssNorm::UnitEnergy {
        return Ok(values);
    }
    let peak = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    values.iter_mut().for_each(|value| *value /= peak);
    if m.is_multiple_of(2) {
        let size = m as f64;
        let correction = if norm == DpssNorm::Approximate {
            size * size / (size * size + time_bandwidth)
        } else {
            let mut input = values.clone();
            let forward = realfft::RealFftPlanner::<f64>::new().plan_fft_forward(m);
            let mut spectrum = forward.make_output_vec();
            forward
                .process(&mut input, &mut spectrum)
                .map_err(|error| crate::DspError::Kernel(error.to_string()))?;
            let shifted: f64 = spectrum[1..]
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    let turn = PI * (1.0 - 1.0 / size) * (index + 1) as f64;
                    2.0 * (value * rustfft::num_complex::Complex::from_polar(1.0, turn)).re
                })
                .sum();
            size / (spectrum[0].re + shifted)
        };
        values.iter_mut().for_each(|value| *value *= correction);
    }
    Ok(values)
}
// SPDX-SnippetEnd
