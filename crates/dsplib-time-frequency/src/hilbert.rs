// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The analytic signal of a whole segment, with its envelope, phase and frequency.
//! Periodic wraparound distorts the edges. Pad the signal before the transform
//! or discard edge samples afterward.

use std::sync::atomic::AtomicBool;

use realfft::RealFftPlanner;
use rustfft::num_complex::Complex;

use crate::{DspError, Planar, PlanarBuf, Result};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;
use dsplib_stats::mean;
use dsplib_utils::SignalBlockLimits;
use dsplib_utils::transform::finite;

/// Returns the analytic signal of a real-valued segment, as (real part, imaginary part).
///
/// The real part is the input, up to floating-point round trip. The imaginary part
/// is its Hilbert transform. Each part is a separate contiguous vector.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `signal` is empty,
/// [`DspError::NonFinite`] when it holds a NaN or infinite value, and
/// [`DspError::Kernel`] when the forward FFT fails.
pub fn analytic(signal: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    analytic_with_length(signal, signal.len())
}

/// Returns the analytic signal of `signal`, zero-padded or cut to `length`.
///
/// The result has `length` values. After padding to a fast transform length, keep the first
/// `signal.len()` values, as MNE's `apply_hilbert` does. Matches SciPy's `hilbert`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `signal` is empty or `length` is zero,
/// [`DspError::NonFinite`] when the signal holds a NaN or infinite value, and
/// [`DspError::Kernel`] when the forward FFT fails.
pub fn analytic_with_length(signal: &[f64], length: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if signal.is_empty() || length == 0 {
        return Err(invalid(
            "`signal` must not be empty and `length` must not be zero",
        ));
    }
    if !signal.iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("analytic input"));
    }
    let mut planner = RealFftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(length);
    let mut input = forward.make_input_vec();
    let kept = signal.len().min(length);
    input[..kept].copy_from_slice(&signal[..kept]);
    let mut spectrum = forward.make_output_vec();
    forward
        .process(&mut input, &mut spectrum)
        .map_err(|error| DspError::Kernel(format!("forward FFT failed: {error}")))?;

    // The real-input FFT stores only non-negative frequencies. Keep DC, keep the
    // Nyquist bin of an even length, and double every other bin.
    let has_nyquist = length.is_multiple_of(2);
    let last = spectrum.len() - 1;
    for (index, bin) in spectrum.iter_mut().enumerate() {
        if index == 0 || (has_nyquist && index == last) {
            continue;
        }
        *bin *= 2.0;
    }

    // The inverse is complex-to-complex: the result has an imaginary part.
    let mut full = vec![Complex::new(0.0, 0.0); length];
    full[..spectrum.len()].copy_from_slice(&spectrum);
    let inverse = rustfft::FftPlanner::<f64>::new().plan_fft_inverse(length);
    inverse.process(&mut full);

    let scale = 1.0 / length as f64;
    let mut real = Vec::with_capacity(length);
    let mut imaginary = Vec::with_capacity(length);
    for value in &full {
        real.push(value.re * scale);
        imaginary.push(value.im * scale);
    }
    Ok((real, imaginary))
}

/// Returns the envelope, the magnitude of the analytic signal.
///
/// For a band-limited segment the envelope gives the band's instantaneous
/// amplitude in the same units as the input.
///
/// # Errors
///
/// Returns the errors of [`analytic`].
pub fn envelope(signal: &[f64]) -> Result<Vec<f64>> {
    let (real, imaginary) = analytic(signal)?;
    Ok(real
        .iter()
        .zip(&imaginary)
        .map(|(re, im)| re.hypot(*im))
        .collect())
}

/// Returns the instantaneous phase in radians, from `-pi` to `pi` as given by `atan2`.
///
/// To measure the phase of one oscillation, band-pass filter the signal first.
/// In a broadband signal, all components contribute to the measured phase.
///
/// # Errors
///
/// Returns the errors of [`analytic`].
pub fn instantaneous_phase(signal: &[f64]) -> Result<Vec<f64>> {
    let (real, imaginary) = analytic(signal)?;
    Ok(real
        .iter()
        .zip(&imaginary)
        .map(|(re, im)| im.atan2(*re))
        .collect())
}

/// Returns the instantaneous frequency in hertz, from the unwrapped phase derivative.
///
/// The result has `samples - 1` values, one per pair of consecutive samples.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `sample_rate_hz` is not positive and
/// finite or when `signal` has fewer than two samples, and otherwise the
/// errors of [`analytic`].
pub fn instantaneous_frequency(signal: &[f64], sample_rate_hz: f64) -> Result<Vec<f64>> {
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("sampling rate must be a positive frequency"));
    }
    let phase = instantaneous_phase(signal)?;
    if phase.len() < 2 {
        return Err(invalid(
            "instantaneous frequency needs at least two samples",
        ));
    }
    let scale = sample_rate_hz / (2.0 * std::f64::consts::PI);
    Ok(phase
        .windows(2)
        .map(|pair| {
            let mut step = pair[1] - pair[0];
            // Unwrap one branch crossing. A step larger than pi between
            // consecutive samples counts as a wrap. The result is meaningful
            // only below half the sampling rate.
            if step > std::f64::consts::PI {
                step -= 2.0 * std::f64::consts::PI;
            } else if step < -std::f64::consts::PI {
                step += 2.0 * std::f64::consts::PI;
            }
            step * scale
        })
        .collect())
}

/// Appends the Hilbert transform of each centered reference after the centered references.
/// Process the full segment to preserve phase across block boundaries.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
///
/// Returns [`DspError::Invalid`] when:
/// - the channel or frame count of `references` exceeds its maximum, or the
///   block exceeds `limits.max_block_bytes`.
/// - twice the reference count overflows or exceeds `limits.max_channels`.
/// - the output bank (8 bytes per value) or the complex work array (16 bytes
///   per frame) exceeds `limits.max_block_bytes`.
///
/// Returns [`DspError::NonFinite`] when a reference sample or an output
/// value is NaN or infinite.
///
/// Returns [`DspError::Kernel`] when the FFT of the Hilbert transform fails.
pub fn hilbert_reference_bank(
    references: Planar<'_>,
    limits: &SignalBlockLimits,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    limits.validate(references, cancel)?;
    let (channels, frames) = (references.channels(), references.frames());
    let rows = channels
        .checked_mul(2)
        .ok_or_else(|| invalid("Hilbert reference count overflows"))?;
    if rows > limits.max_channels {
        return Err(invalid("augmented references exceed channel limit"));
    }
    let count = references
        .samples()
        .len()
        .checked_mul(2)
        .ok_or_else(|| invalid("Hilbert bank overflows"))?;
    check_array_bytes(count, 8, limits.max_block_bytes, "Hilbert reference bank")?;
    check_array_bytes(
        frames,
        16,
        limits.max_block_bytes,
        "Hilbert complex workspace",
    )?;
    let mut bank = PlanarBuf::zeros(rows, frames)?;
    for (i, row) in references.rows().enumerate() {
        cancelled(cancel)?;
        let center = mean(row);
        let centered: Vec<f64> = row.iter().map(|v| v - center).collect();
        let (real, imaginary) = analytic(&centered)?;
        bank.channel_mut(i).copy_from_slice(&real);
        bank.channel_mut(channels + i).copy_from_slice(&imaginary);
    }
    finite(bank.samples())?;
    cancelled(cancel)?;
    Ok(bank)
}
