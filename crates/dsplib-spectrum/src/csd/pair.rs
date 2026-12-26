// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The cross spectral density and the coherence of two real-valued signals.
//! The functions match those of SciPy.

use rustfft::num_complex::Complex;

use crate::Result;
use dsplib_core::invalid;
use dsplib_stats::descriptive::median;
use dsplib_time_frequency::stft::frame::Scaling;
use dsplib_time_frequency::{
    Average, CrossSpectrumOptions, FftMode, ShortTimeFft, Sides, StftPadding, StftRange, StftScale,
};

type C = Complex<f64>;

/// The bias of the median of `n` periodograms.
fn median_bias(n: usize) -> f64 {
    let mut sum = 0.0;
    for index in 1..=(n - 1) / 2 {
        let twice = 2.0 * index as f64;
        sum += 1.0 / (twice + 1.0) - 1.0 / twice;
    }
    1.0 + sum
}

/// Computes the frequencies and the cross spectral density `conj(X) Y`, averaged over segments.
///
/// `y` of `None` gives the Welch estimate of `x`. A shorter signal is
/// zero-padded to the longer one.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when a signal is empty, when the window is
/// longer than the signals, or when the overlap or transform length does not
/// fit the window. Returns [`crate::DspError::NonFinite`] when a signal holds a NaN
/// or an infinity.
pub fn csd(
    x: &[f64],
    y: Option<&[f64]>,
    options: &CrossSpectrumOptions,
) -> Result<(Vec<f64>, Vec<C>)> {
    if x.is_empty() || y.is_some_and(<[f64]>::is_empty) {
        return Err(invalid("a signal needs at least one sample"));
    }
    let (nperseg, noverlap, nfft) = options.geometry(options.window.len() / 2)?;
    let n = x.len().max(y.map_or(0, <[f64]>::len));
    if n < nperseg {
        return Err(invalid("the window is longer than the signal"));
    }
    let padded = |signal: &[f64]| {
        let mut out = signal.to_vec();
        out.resize(n, 0.0);
        out
    };
    let onesided = options.sides == Sides::OneSided;
    let mut sft = ShortTimeFft::new(&options.window, nperseg - noverlap, options.fs)?
        .with_fft_mode(if onesided {
            FftMode::Onesided
        } else {
            FftMode::Twosided
        })
        .with_mfft(nfft)?
        .with_phase_shift(None)?;
    sft.scale_to(match options.scaling {
        Scaling::Spectrum => StftScale::Magnitude,
        Scaling::Density => StftScale::Psd,
    });
    let range = StftRange {
        p0: Some(0),
        p1: Some(((n - noverlap) / sft.hop()) as isize),
        k_offset: (nperseg / 2) as isize,
        padding: StftPadding::Zeros,
    };
    let x_full = padded(x);
    let matrix = match y {
        None => sft.spectrogram(&x_full, None, options.detrend, &range)?,
        Some(y) => sft.spectrogram(&padded(y), Some(&x_full), options.detrend, &range)?,
    };
    let (rows, slices) = (matrix.f_pts, matrix.slices);
    let mut out = Vec::with_capacity(rows);
    let bias = median_bias(slices);
    let mut parts = vec![0.0; slices];
    for (row, values) in matrix.values.chunks_exact(slices).enumerate() {
        let doubled = onesided && row > 0 && !(nfft.is_multiple_of(2) && row == rows - 1);
        let gain = if doubled { 2.0 } else { 1.0 };
        let value = if slices == 1 {
            values[0] * gain
        } else {
            match options.average {
                Average::Mean => values.iter().map(|value| value * gain).sum::<C>() / slices as f64,
                Average::Median => {
                    for (slot, value) in parts.iter_mut().zip(values) {
                        *slot = value.re * gain;
                    }
                    let re = median(&mut parts);
                    for (slot, value) in parts.iter_mut().zip(values) {
                        *slot = value.im * gain;
                    }
                    let im = median(&mut parts);
                    Complex::new(re / bias, im / bias)
                }
            }
        };
        out.push(if y.is_none() {
            Complex::new(value.re, 0.0)
        } else {
            value
        });
    }
    Ok((sft.f(), out))
}

/// Returns frequencies and one-sided coherence `|P_xy|^2 / (P_xx P_yy)` from mean Welch estimates.
///
/// It ignores `sides`, `scaling` and `average`. A zero denominator makes the ratio undefined.
/// Use several segments. One segment gives unit coherence wherever both signals have power.
///
/// # Examples
///
/// A sign change reverses phase but leaves magnitude-squared coherence at one.
///
/// ```
/// use dsplib_spectrum::{CrossSpectrumOptions, coherence};
///
/// let x = [1.0, 0.0, -1.0, 0.0, 2.0, 0.0, -2.0, 0.0];
/// let y = x.map(|v| -v);
/// let mut options = CrossSpectrumOptions::new(4.0, vec![1.0; 4]);
/// options.noverlap = Some(0);
/// let (hz, values) = coherence(&x, &y, &options)?;
/// assert_eq!(hz[1], 1.0);
/// assert!((values[1] - 1.0).abs() < 1e-12);
/// # Ok::<(), dsplib_spectrum::DspError>(())
/// ```
///
/// # Errors
///
/// The errors of [`csd`].
pub fn coherence(
    x: &[f64],
    y: &[f64],
    options: &CrossSpectrumOptions,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let options = CrossSpectrumOptions {
        sides: Sides::OneSided,
        scaling: Scaling::Density,
        average: Average::Mean,
        ..options.clone()
    };
    let (freqs, pxx) = csd(x, None, &options)?;
    let (_, pyy) = csd(y, None, &options)?;
    let (_, pxy) = csd(x, Some(y), &options)?;
    let cxy = pxy
        .iter()
        .zip(&pxx)
        .zip(&pyy)
        .map(|((xy, xx), yy)| {
            let magnitude = xy.re.hypot(xy.im);
            magnitude * magnitude / xx.re / yy.re
        })
        .collect();
    Ok((freqs, cxy))
}
