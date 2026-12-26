// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Resampling by the Fourier method, which treats the signal as one period and
//! cuts or zero-pads its spectrum to the new length.

use std::sync::atomic::AtomicBool;

use num_complex::Complex64;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};

use crate::{Planar, PlanarBuf, Result, Sampling, Window};
use dsplib_core::execution::workers::{StageLimited, in_worker_pool};
use dsplib_core::execution::{bytes, cancelled};
use dsplib_core::invalid;
use dsplib_utils::transform::finite;

/// The spectral window of [`fourier_resample`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpectrumWindow<'a> {
    /// The periodic window of the input length, shifted so that its center sits
    /// at zero frequency.
    Shape(Window),
    /// One weight per frequency bin of the input, in the order of the fast
    /// Fourier transform (FFT). For a window that is a function of frequency,
    /// give its values at the bin frequencies in cycles per sample.
    Values(&'a [f64]),
}

/// What the input of [`fourier_resample_complex`] holds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FourierDomain {
    /// Samples in time.
    #[default]
    Time,
    /// The two-sided spectrum of the samples, in FFT order.
    Frequency,
}

/// The weight of each input frequency bin, in FFT order, or `None` when there
/// is no window.
fn bin_weights(window: Option<SpectrumWindow<'_>>, frames: usize) -> Result<Option<Vec<f64>>> {
    match window {
        None => Ok(None),
        Some(SpectrumWindow::Values(values)) => {
            if values.len() != frames {
                return Err(invalid(
                    "the spectral window needs one weight per frequency bin",
                ));
            }
            finite(values)?;
            Ok(Some(values.to_vec()))
        }
        Some(SpectrumWindow::Shape(shape)) => {
            let mut values = shape.values(frames, Sampling::Periodic)?;
            // Move the center of the window to zero frequency.
            values.rotate_right(frames / 2);
            Ok(Some(values))
        }
    }
}

fn check_lengths(frames: usize, num: usize) -> Result<()> {
    if frames == 0 || num == 0 {
        return Err(invalid(
            "Fourier resampling needs at least one sample in and out",
        ));
    }
    Ok(())
}

/// Resamples each real-valued channel to `num` samples by the Fourier method.
///
/// Each channel counts as one period. Its spectrum is weighted by `window`, then cut or
/// zero-padded. [`fourier_resample_times`] gives the new times. Matches SciPy's `resample`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the input has
/// no frames, the output size overflows, `num` is zero or a window has the
/// wrong length. Also returns the errors of [`Window::values`].
/// Returns [`crate::DspError::NonFinite`] for a nonfinite input, window or output
/// and [`crate::DspError::Cancelled`] when `cancel` is set.
pub fn fourier_resample(
    input: Planar<'_>,
    num: usize,
    window: Option<SpectrumWindow<'_>>,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    let frames = input.frames();
    check_lengths(frames, num)?;
    cancelled(cancel)?;
    if !dsplib_core::all_finite(input.samples()) {
        return Err(crate::DspError::NonFinite("Fourier resampling input"));
    }
    let count = input.channels().saturating_mul(num);
    bytes(count, size_of::<f64>())?;
    bytes(num / 2 + 1, size_of::<Complex64>())?;
    let bins = frames / 2 + 1;
    // Average the two weights of each positive frequency: `(W[l] + W[-l]) / 2`.
    let weights = bin_weights(window, frames)?.map(|values| {
        (0..bins)
            .map(|bin| {
                if bin == 0 {
                    values[0]
                } else {
                    (values[bin] + values[frames - bin]) / 2.0
                }
            })
            .collect::<Vec<f64>>()
    });
    let shorter = num.min(frames);
    let kept = shorter / 2 + 1;
    let unpaired = (shorter.is_multiple_of(2) && num != frames)
        .then_some((shorter / 2, if num < frames { 2.0 } else { 0.5 }));
    // The length ratio, then the inverse transform's `1 / num`.
    let scale = 1.0 / (frames as f64 / num as f64) / num as f64;
    let mut planner = RealFftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(frames);
    let inverse = planner.plan_fft_inverse(num);
    let mut output = vec![0.0; count];
    let rows: Vec<&[f64]> = input.rows().collect();
    let work = || {
        (
            forward.make_input_vec(),
            forward.make_output_vec(),
            forward.make_scratch_vec(),
            inverse.make_input_vec(),
            inverse.make_scratch_vec(),
        )
    };
    in_worker_pool(|| {
        output
            .par_chunks_mut(num)
            .with_max_len(1)
            .zip(rows.par_iter())
            .limited_try_for_each_init(work, |buffers, (target, row)| -> Result<()> {
                let (signal, spectrum, forward_scratch, shared, inverse_scratch) = buffers;
                cancelled(cancel)?;
                signal.copy_from_slice(row);
                forward
                    .process_with_scratch(signal, spectrum, forward_scratch)
                    .map_err(|error| invalid(format!("forward FFT failed: {error}")))?;
                if let Some(weights) = &weights {
                    for (value, weight) in spectrum.iter_mut().zip(weights) {
                        *value *= *weight;
                    }
                }
                if let Some((bin, gain)) = unpaired {
                    spectrum[bin] *= gain;
                }
                shared.fill(Complex64::new(0.0, 0.0));
                for (out, value) in shared.iter_mut().zip(&spectrum[..kept]) {
                    *out = value * scale;
                }
                // The inverse reads only the real part at DC and at an even
                // length's Nyquist bin.
                shared[0].im = 0.0;
                if num.is_multiple_of(2) {
                    shared[num / 2].im = 0.0;
                }
                inverse
                    .process_with_scratch(shared, target, inverse_scratch)
                    .map_err(|error| invalid(format!("inverse FFT failed: {error}")))?;
                Ok(())
            })
    })??;
    finite(&output)?;
    PlanarBuf::new(output, input.channels())
}

/// Resamples a complex signal, or its two-sided spectrum, to `num` samples in time.
///
/// Each bin takes its own weight from `window`. The spectrum is cut or zero-padded to `num` bins.
/// Matches SciPy's `resample` of a complex input, or of any input with `domain="freq"`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] for a nonfinite input, an empty
/// signal, zero or overflowing output length or a window of the wrong length.
/// Returns [`crate::DspError::NonFinite`] for a nonfinite window or output.
/// Also returns the errors of [`Window::values`].
pub fn fourier_resample_complex(
    signal: &[Complex64],
    num: usize,
    window: Option<SpectrumWindow<'_>>,
    domain: FourierDomain,
) -> Result<Vec<Complex64>> {
    let frames = signal.len();
    check_lengths(frames, num)?;
    bytes(num, size_of::<Complex64>())?;
    if !signal
        .iter()
        .all(|value| value.re.is_finite() && value.im.is_finite())
    {
        return Err(invalid("a sample is not finite"));
    }
    let mut planner = FftPlanner::<f64>::new();
    let mut spectrum = signal.to_vec();
    if domain == FourierDomain::Time {
        planner.plan_fft_forward(frames).process(&mut spectrum);
    }
    if let Some(weights) = bin_weights(window, frames)? {
        for (value, weight) in spectrum.iter_mut().zip(&weights) {
            *value *= *weight;
        }
    }
    let shorter = num.min(frames);
    let kept = shorter / 2 + 1;
    let mut resampled = vec![Complex64::new(0.0, 0.0); num];
    resampled[..kept].copy_from_slice(&spectrum[..kept]);
    if kept < shorter {
        let negative = shorter - kept;
        resampled[num - negative..].copy_from_slice(&spectrum[frames - negative..]);
    }
    if shorter.is_multiple_of(2) {
        let half = shorter / 2;
        if num < frames {
            resampled[num - half] += spectrum[frames - half];
        } else if frames < num {
            resampled[half] /= 2.0;
            resampled[num - half] = resampled[half];
        }
    }
    let scale = 1.0 / (frames as f64 / num as f64) / num as f64;
    for value in &mut resampled {
        *value *= scale;
    }
    planner.plan_fft_inverse(num).process(&mut resampled);
    if resampled
        .iter()
        .any(|x| !x.re.is_finite() || !x.im.is_finite())
    {
        return Err(crate::DspError::NonFinite("complex Fourier resampling"));
    }
    Ok(resampled)
}

/// Returns the sample times of a [`fourier_resample`] result.
///
/// New sample `k` of `num` is at `first + step * frames / num * k`, where `first`
/// and `step` are the first input time and the input spacing.
#[must_use]
pub fn fourier_resample_times(first: f64, step: f64, frames: usize, num: usize) -> Vec<f64> {
    let spacing = step * (frames as f64 / num as f64);
    (0..num).map(|k| first + spacing * k as f64).collect()
}
