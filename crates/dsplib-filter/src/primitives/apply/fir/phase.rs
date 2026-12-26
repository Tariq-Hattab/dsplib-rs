// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Phase modes of finite impulse response (FIR) filtering, which control delay, causality and
//! magnitude. [`apply_fir`] pads with zeros. [`fir_segment`] and [`crate::fir_stream`] take
//! [`FirPadding`].

use std::sync::atomic::AtomicBool;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::primitives::apply::fir::stream::{FirPadding, fir_segment};
use crate::{DspError, Planar, Result};
use dsplib_core::invalid;

/// Where the filter's output sits in time relative to its input. [`Self::Forward`] is `linear`
/// in the `phase` argument of MNE's `filter_data`, and the other variants have its names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum PhaseMode {
    /// Linear phase with the delay removed. Non-causal, and the usual choice offline.
    /// It needs a symmetric filter with an odd tap count, so that the delay is a whole
    /// number of samples.
    #[default]
    Zero,
    /// Forward, then backward. The phase is zero and the magnitude response is squared,
    /// so the attenuation in decibels doubles. Any tap count and shape works.
    ZeroDouble,
    /// Causal with minimum phase. The magnitude response stays the same, the energy
    /// comes as early as possible, and the phase is not linear.
    Minimum,
    /// Minimum phase from a design of `2n - 1` taps, giving `n` taps with the
    /// square root of its magnitude response, as [`minimum_phase_half`].
    MinimumHalf,
    /// One causal pass. The output is delayed.
    Forward,
}

/// The default of [`FirApplyOptions::symmetry_tolerance`](crate::FirApplyOptions).
pub(crate) const SYMMETRY_TOLERANCE: f64 = 1e-9;

/// Whether a coefficient set is symmetric to within rounding.
pub(crate) fn symmetric(taps: &[f64]) -> bool {
    symmetric_within(taps, SYMMETRY_TOLERANCE)
}

/// Whether mirrored taps differ by at most `tolerance` of the largest tap.
pub(crate) fn symmetric_within(taps: &[f64], tolerance: f64) -> bool {
    let scale = taps
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    if scale == 0.0 {
        return true;
    }
    taps.iter()
        .zip(taps.iter().rev())
        .all(|(front, back)| (front - back).abs() <= tolerance * scale)
}

/// Returns the delay of the filter in samples, or `None` when it varies with frequency.
///
/// Zero for the zero-phase modes, the group delay of a symmetric filter for
/// [`PhaseMode::Forward`], and `None` for the minimum-phase modes.
#[must_use]
pub fn fir_delay_samples(taps: &[f64], mode: PhaseMode) -> Option<f64> {
    if taps.is_empty() {
        return None;
    }
    match mode {
        PhaseMode::Zero | PhaseMode::ZeroDouble => Some(0.0),
        PhaseMode::Forward => Some((taps.len() as f64 - 1.0) / 2.0),
        PhaseMode::Minimum | PhaseMode::MinimumHalf => None,
    }
}

/// The default transform length: enough that the filter occupies about one percent of
/// the grid.
fn cepstral_length(taps: usize) -> usize {
    let wanted = 2.0 * (taps as f64 - 1.0) / 0.01;
    let mut length = 1_usize;
    while (length as f64) < wanted {
        length <<= 1;
    }
    length
}

/// How [`minimum_phase_with`] finds the minimum-phase filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MinimumPhaseMethod {
    /// The cepstrum of the magnitude, with its anticausal half folded over. Only this
    /// method can keep the full length.
    #[default]
    Homomorphic,
    /// The discrete Hilbert transform of the log magnitude, after the
    /// linear-phase response is shifted and scaled to be non-negative. Best
    /// for equiripple filters. Always half length.
    Hilbert,
}

/// Converts `taps` to minimum phase by the homomorphic (cepstral) method.
///
/// The result has the same length and magnitude response as the input. Matches SciPy's
/// `minimum_phase` with `half=False`.
///
/// # Errors
///
/// Returns the errors of [`minimum_phase_with`].
pub fn minimum_phase(taps: &[f64]) -> Result<Vec<f64>> {
    minimum_phase_with(taps, MinimumPhaseMethod::Homomorphic, None, false)
}

/// Converts `taps` to a minimum-phase filter of half the length, with the square root of
/// the magnitude response. Matches SciPy's `minimum_phase` with its defaults.
///
/// # Errors
///
/// Returns the errors of [`minimum_phase_with`].
pub fn minimum_phase_half(taps: &[f64]) -> Result<Vec<f64>> {
    minimum_phase_with(taps, MinimumPhaseMethod::Homomorphic, None, true)
}

/// Converts `taps` to minimum phase by `method`. Matches SciPy's `minimum_phase`.
///
/// The transform length `n_fft` defaults to the smallest power of two not below `200 * (n - 1)`
/// for `n` taps. `half` keeps `ceil(n / 2)` taps with the square root of the magnitude.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `taps` has fewer than three values, when
/// `n_fft` is below the tap count, when [`MinimumPhaseMethod::Hilbert`] comes
/// with `half` false, or when every bin of the spectrum is zero. Returns
/// [`DspError::NonFinite`] when a tap or a converted value is NaN or infinite.
pub fn minimum_phase_with(
    taps: &[f64],
    method: MinimumPhaseMethod,
    n_fft: Option<usize>,
    half: bool,
) -> Result<Vec<f64>> {
    // The conversion needs three taps or more.
    if taps.len() <= 2 {
        return Err(invalid("a filter needs at least three taps to convert"));
    }
    if !taps.iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("minimum-phase input"));
    }
    if method == MinimumPhaseMethod::Hilbert && !half {
        return Err(invalid(
            "the Hilbert method only gives the half-length filter",
        ));
    }
    let length = n_fft.unwrap_or_else(|| cepstral_length(taps.len()));
    if length < taps.len() {
        return Err(invalid("n_fft must be at least the tap count"));
    }
    let mut planner = FftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(length);
    let inverse = planner.plan_fft_inverse(length);
    let scale = 1.0 / length as f64;

    let mut buffer: Vec<Complex<f64>> = taps
        .iter()
        .map(|value| Complex::new(*value, 0.0))
        .chain(std::iter::repeat_n(
            Complex::new(0.0, 0.0),
            length - taps.len(),
        ))
        .collect();
    forward.process(&mut buffer);
    match method {
        MinimumPhaseMethod::Homomorphic => {
            homomorphic(&mut buffer, half, scale, &*forward, &*inverse)?;
        }
        MinimumPhaseMethod::Hilbert => {
            hilbert(&mut buffer, taps.len() / 2, scale, &*forward, &*inverse);
        }
    }

    let kept = if half {
        taps.len().div_ceil(2)
    } else {
        taps.len()
    };
    let result: Vec<f64> = buffer[..kept]
        .iter()
        .map(|value| value.re * scale)
        .collect();
    if !result.iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("minimum-phase conversion"));
    }
    Ok(result)
}

/// The homomorphic conversion of a spectrum, in place. The result is the
/// unscaled inverse transform of the minimum-phase spectrum.
fn homomorphic(
    buffer: &mut [Complex<f64>],
    half: bool,
    scale: f64,
    forward: &dyn rustfft::Fft<f64>,
    inverse: &dyn rustfft::Fft<f64>,
) -> Result<()> {
    // An exact spectral zero has no finite logarithm. Scale the floor by the smallest nonzero
    // magnitude so that it follows the filter gain.
    let mut smallest = f64::INFINITY;
    for value in buffer.iter() {
        let magnitude = value.norm();
        if magnitude > 0.0 && magnitude < smallest {
            smallest = magnitude;
        }
    }
    if !smallest.is_finite() {
        return Err(invalid("that filter has no response to preserve"));
    }
    let floor = 1e-7 * smallest;
    // The half variant takes the square root of the magnitude.
    let power = if half { 0.5 } else { 1.0 };
    for value in buffer.iter_mut() {
        *value = Complex::new(power * (value.norm() + floor).ln(), 0.0);
    }

    // The inverse transform gives the cepstrum. There, reflecting the zeros inside
    // the unit circle discards the anticausal half and doubles the rest.
    inverse.process(buffer);
    let length = buffer.len();
    let middle = length / 2;
    // Keep bin zero, double the bins below the middle, keep the middle bin once for an
    // odd length, and set the rest to zero.
    for (index, value) in buffer.iter_mut().enumerate() {
        let weight = match index {
            0 => 1.0,
            index if index < middle => 2.0,
            index if index == middle && !length.is_multiple_of(2) => 1.0,
            _ => 0.0,
        };
        *value = Complex::new(value.re * scale * weight, 0.0);
    }

    // Back in the spectrum, the exponential undoes the logarithm taken above.
    forward.process(buffer);
    for value in buffer.iter_mut() {
        *value = value.exp();
    }
    inverse.process(buffer);
    Ok(())
}

/// The Hilbert conversion of a spectrum, in place. The linear-phase response becomes
/// real-valued and non-negative, and its modified discrete Hilbert transform follows.
/// The result is the unscaled inverse transform.
fn hilbert(
    buffer: &mut [Complex<f64>],
    half_taps: usize,
    scale: f64,
    forward: &dyn rustfft::Fft<f64>,
    inverse: &dyn rustfft::Fft<f64>,
) {
    let length = buffer.len();
    let step = 2.0 * std::f64::consts::PI / length as f64 * half_taps as f64;
    // Remove the linear phase: the real part of `H e^{j w}`.
    let mut response: Vec<f64> = buffer
        .iter()
        .enumerate()
        .map(|(index, value)| (value * Complex::from_polar(1.0, index as f64 * step)).re)
        .collect();
    let largest = response.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let smallest = response.iter().copied().fold(f64::INFINITY, f64::min);
    let pass = largest - 1.0;
    let stop = 0.0 - smallest;
    let gain = 4.0 / ((1.0 + pass + stop).sqrt() + (1.0 - pass + stop).sqrt()).powi(2);
    for value in &mut response {
        *value += stop;
        *value *= gain;
        *value = value.sqrt();
        // Guards against the log of zero.
        *value += 1e-10;
    }
    // The discrete Hilbert transform of the log magnitude gives the minimum phase.
    for (slot, magnitude) in buffer.iter_mut().zip(&response) {
        *slot = Complex::new(magnitude.ln(), 0.0);
    }
    inverse.process(buffer);
    let middle = length / 2;
    for (index, value) in buffer.iter_mut().enumerate() {
        let sign = match index {
            index if (1..middle).contains(&index) => 1.0,
            index if index > middle => -1.0,
            _ => 0.0,
        };
        *value *= sign * scale;
    }
    forward.process(buffer);
    for (value, magnitude) in buffer.iter_mut().zip(&response) {
        *value = value.exp() * magnitude;
    }
    inverse.process(buffer);
}

/// Applies an FIR filter to one channel, with zeros past both ends.
///
/// This is [`fir_segment`] with [`FirPadding::Zeros`]. `taps` are the coefficients as
/// designed.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `signal` or `taps` is empty, when
/// [`PhaseMode::Zero`] gets an even tap count or an asymmetric filter, or when
/// a minimum-phase mode gets a filter that [`minimum_phase`] cannot convert.
/// Returns [`DspError::NonFinite`] when a sample or a tap is NaN or infinite.
/// Returns [`DspError::Kernel`] when an FFT fails.
pub fn apply_fir(signal: &[f64], taps: &[f64], mode: PhaseMode) -> Result<Vec<f64>> {
    if signal.is_empty() {
        return Err(invalid("nothing to filter"));
    }
    if taps.is_empty() {
        return Err(invalid("a filter needs at least one coefficient"));
    }
    if !signal.iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("filter input"));
    }
    if !taps.iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("filter coefficients"));
    }

    let filtered = fir_segment(
        Planar::new(signal, 1)?,
        taps,
        mode,
        FirPadding::Zeros,
        &AtomicBool::new(false),
    )?;
    Ok(filtered.into_samples())
}

/// Zero-phase application needs an odd, symmetric filter: its delay is then
/// a whole number of samples and the same at every frequency.
pub(crate) fn require_symmetric_odd(taps: &[f64]) -> Result<()> {
    require_symmetric_odd_within(taps, SYMMETRY_TOLERANCE)
}

/// [`require_symmetric_odd`] with the symmetry tolerance stated.
pub(crate) fn require_symmetric_odd_within(taps: &[f64], tolerance: f64) -> Result<()> {
    if taps.len().is_multiple_of(2) {
        return Err(invalid(format!(
            "zero-phase application needs an odd tap count. The delay of {} taps is not a \
             whole number of samples, so a shift cannot remove it",
            taps.len()
        )));
    }
    if !symmetric_within(taps, tolerance) {
        return Err(invalid(
            "zero-phase application needs a symmetric filter: an asymmetric filter has \
             no constant delay to remove",
        ));
    }
    Ok(())
}
