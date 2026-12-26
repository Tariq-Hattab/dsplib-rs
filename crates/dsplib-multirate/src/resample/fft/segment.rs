// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Resampling by the fast Fourier transform (FFT), with edge padding and a
//! windowed spectrum that is cut or zero-padded.

use std::sync::atomic::AtomicBool;

use rayon::prelude::*;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

use crate::resample::FftPadding;
use crate::{Planar, Result, Window};
use dsplib_core::execution::workers::{StageLimited, in_worker_pool};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;
use dsplib_filter::primitives::transients::padding::{PadMode, pad_into};
use dsplib_tapers::Sampling;
use dsplib_utils::transform::SignalBlockLimits;

/// Frequency weights for [`crate::resample_segment_fft`].
///
/// The FFT method averages the weights at opposite frequencies.
/// The DC weight stands alone.
#[derive(Clone, Copy)]
pub enum FftWindow<'a> {
    /// A periodic taper shifted to put its center at zero frequency.
    Shape(Window),
    /// One finite weight per bin in FFT order, starting at zero frequency.
    /// [`FftPadding::padded_len`] gives the required length.
    Values(&'a [f64]),
    /// A finite weight for each signed frequency in cycles per input sample.
    /// The function runs once per padded bin, in FFT order, for all channels.
    /// For an even length the Nyquist frequency is `-0.5`.
    Function(&'a dyn Fn(f64) -> f64),
}

/// Edge padding and spectral window for [`crate::resample_segment_fft`].
#[derive(Clone, Copy)]
pub struct FftOptions<'a> {
    /// The pad lengths.
    pub padding: FftPadding,
    /// The frequency weights.
    pub window: FftWindow<'a>,
    /// The values in the pads.
    pub pad: PadMode,
}

impl FftPadding {
    /// Returns the number of FFT bins for a segment of `frames` samples per channel.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] for fewer than two samples, invalid
    /// rates or a padded length that overflows.
    pub fn padded_len(
        self,
        frames: usize,
        input_rate_hz: f64,
        output_rate_hz: f64,
    ) -> Result<usize> {
        if frames < 2 {
            return Err(invalid("resampling needs at least two frames per channel"));
        }
        let (_, down) = crate::rate_factors(input_rate_hz, output_rate_hz)?;
        let (left, right) = fft_padding(frames, down, self)?;
        Ok(frames + left + right)
    }
}

/// The left and right FFT pads, each at least `least`. The left pad and the
/// padded length are whole multiples of `down`.
fn fft_padding(frames: usize, down: usize, padding: FftPadding) -> Result<(usize, usize)> {
    let (least, fast) = match padding {
        FftPadding::Auto => ((frames / 8).min(100), true),
        FftPadding::AtLeast(pad) => (pad, false),
    };
    let overflow = || invalid("the padded resampling length overflows usize");
    let left = least.checked_next_multiple_of(down).ok_or_else(overflow)?;
    let needed = frames
        .checked_add(left)
        .and_then(|value| value.checked_add(least))
        .ok_or_else(overflow)?;
    let mut periods = needed.div_ceil(down);
    if fast {
        periods = next_fast_length(periods);
    }
    let spare = periods.checked_mul(down).ok_or_else(overflow)? - frames;
    // Use half of the spare length as the left pad when that is larger, rounded
    // down to a multiple of `down`. The segment then sits near the center.
    let left = left.max(spare / 2 / down * down);
    Ok((left, spare - left))
}

/// The smallest length at least `minimum` with no prime factor above 7.
fn next_fast_length(minimum: usize) -> usize {
    (minimum.max(1)..)
        .find(|&candidate| {
            let mut rest = candidate;
            for prime in [2, 3, 5, 7] {
                while rest % prime == 0 {
                    rest /= prime;
                }
            }
            rest == 1
        })
        .unwrap_or(minimum)
}

/// The weight of each bin of the one-sided spectrum.
///
/// The periodic window of the padded length is centered on zero frequency, scaled by
/// `1 / padded_len` and folded. A rectangular window needs no array and gives `None`.
fn spectrum_weights(
    window: FftWindow<'_>,
    padded_len: usize,
    new_len: usize,
    limits: &SignalBlockLimits,
) -> Result<Option<Vec<f64>>> {
    if matches!(window, FftWindow::Shape(Window::Rectangular)) {
        return Ok(None);
    }
    check_array_bytes(padded_len, 8, limits.max_block_bytes, "resampling window")?;
    let mut weights = match window {
        FftWindow::Shape(shape) => {
            let mut values = shape.values(padded_len, Sampling::Periodic)?;
            values.rotate_left(padded_len / 2);
            values
        }
        FftWindow::Values(values) => {
            if values.len() != padded_len {
                return Err(invalid("the window needs one weight per padded FFT bin"));
            }
            values.to_vec()
        }
        FftWindow::Function(weight) => {
            let spacing = 1.0 / padded_len as f64;
            (0..padded_len)
                .map(|bin| {
                    let signed = if bin < padded_len.div_ceil(2) {
                        bin as f64
                    } else {
                        -((padded_len - bin) as f64)
                    };
                    weight(signed * spacing)
                })
                .collect()
        }
    };
    if !dsplib_core::all_finite(&weights) {
        return Err(crate::DspError::NonFinite("resampling window"));
    }
    let scale = new_len as f64 / padded_len as f64;
    for weight in &mut weights {
        *weight *= scale;
    }
    let bins = padded_len / 2 + 1;
    let inverse = new_len as f64;
    Ok(Some(
        (0..bins)
            .map(|bin| {
                let folded = if bin == 0 {
                    weights[0]
                } else {
                    (weights[bin] + weights[padded_len - bin]) / 2.0
                };
                folded / inverse
            })
            .collect(),
    ))
}

/// Pads each channel, keeps the band that the two spectra share, and inverts.
pub(crate) fn fft_resample(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    (up, down): (usize, usize),
    output_frames: usize,
    options: FftOptions<'_>,
    cancel: &AtomicBool,
) -> Result<Vec<f64>> {
    let frames = input.frames();
    let (left, right) = fft_padding(frames, down, options.padding)?;
    let padded_len = frames + left + right;
    let new_len = (padded_len / down)
        .checked_mul(up)
        .ok_or_else(|| invalid("the resampled FFT length overflows"))?;
    // The left pad fits in the padded length and both are multiples of `down`.
    let remove_left = left / down * up;
    let remove_right = new_len
        .checked_sub(remove_left)
        .and_then(|remaining| remaining.checked_sub(output_frames))
        .ok_or_else(|| invalid("the padding is too short for this sampling rate ratio"))?;
    for count in [padded_len, new_len] {
        check_array_bytes(count, 8, limits.max_block_bytes, "resampling work array")?;
    }
    // The window, with the inverse transform's normalization. A rectangular
    // window weighs every bin the same.
    let weights = spectrum_weights(options.window, padded_len, new_len, limits)?;
    cancelled(cancel)?;
    let mut planner = RealFftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(padded_len);
    let inverse = planner.plan_fft_inverse(new_len);
    let flat = new_len as f64 / padded_len as f64 / new_len as f64;
    let (nyquist_bin, nyquist_gain) = {
        let shorter = new_len < padded_len;
        let used = new_len.min(padded_len);
        (
            used.is_multiple_of(2).then_some(used / 2),
            if shorter { 2.0 } else { 0.5 },
        )
    };
    let mut output = vec![0.0; input.channels() * output_frames];
    if output.is_empty() {
        return Ok(output);
    }
    let rows: Vec<&[f64]> = input.rows().collect();
    // One set of work buffers per worker: each channel's transforms are independent.
    let work = || {
        (
            Vec::with_capacity(padded_len),
            forward.make_output_vec(),
            forward.make_scratch_vec(),
            inverse.make_input_vec(),
            inverse.make_output_vec(),
            inverse.make_scratch_vec(),
        )
    };
    in_worker_pool(|| {
        output
            .par_chunks_mut(output_frames)
            .with_max_len(1)
            .zip(rows.par_iter())
            .limited_try_for_each_init(work, |buffers, (target, row)| -> Result<()> {
                let (padded, spectrum, forward_scratch, shared, resampled, inverse_scratch) =
                    buffers;
                cancelled(cancel)?;
                pad_into(row, left, right, options.pad, padded);
                forward
                    .process_with_scratch(padded, spectrum, forward_scratch)
                    .map_err(|error| invalid(format!("forward FFT failed: {error}")))?;
                if let Some(bin) = nyquist_bin {
                    spectrum[bin] *= nyquist_gain;
                }
                shared.fill(Complex::new(0.0, 0.0));
                match &weights {
                    Some(weights) => {
                        for ((out, value), weight) in
                            shared.iter_mut().zip(spectrum.iter()).zip(weights)
                        {
                            *out = value * *weight;
                        }
                    }
                    None => {
                        for (out, value) in shared.iter_mut().zip(spectrum.iter()) {
                            *out = value * flat;
                        }
                    }
                }
                // The inverse reads only the real part at DC and at an even length's Nyquist bin.
                shared[0].im = 0.0;
                if new_len.is_multiple_of(2) {
                    shared[new_len / 2].im = 0.0;
                }
                inverse
                    .process_with_scratch(shared, resampled, inverse_scratch)
                    .map_err(|error| invalid(format!("inverse FFT failed: {error}")))?;
                target.copy_from_slice(&resampled[remove_left..new_len - remove_right]);
                Ok(())
            })
    })??;
    Ok(output)
}
