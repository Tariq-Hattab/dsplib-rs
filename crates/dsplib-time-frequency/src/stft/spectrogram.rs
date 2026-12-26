// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Spectrograms of real-valued signals. They match SciPy's `spectrogram`.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::stft::frame::Scaling;
use crate::stft::spectrum_options::{CrossSpectrumOptions, Sides};
use crate::{DspError, Result};
use dsplib_core::invalid;
use dsplib_filter::detrend::{fit_single, remove};

type C = Complex<f64>;

/// What [`spectrogram`] returns for each bin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum SpectrogramMode {
    /// Power spectral density or power spectrum, by the scaling. The default.
    #[default]
    Psd,
    /// The complex short-time transform.
    Complex,
    /// Its magnitude.
    Magnitude,
    /// Its phase angle in radians.
    Angle,
    /// Its phase angle in radians, unwrapped along frequency.
    Phase,
}

/// The result of [`spectrogram`].
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrogram {
    /// The frequencies in hertz.
    pub freqs: Vec<f64>,
    /// The center time of each segment in seconds.
    pub times: Vec<f64>,
    /// `freqs.len()` rows of `times.len()` values. Every mode but
    /// [`SpectrogramMode::Complex`] leaves the imaginary part zero.
    pub values: Vec<C>,
}

/// Computes one spectrum for each segment. `options.average` is not used.
///
/// # Examples
///
/// A 1 Hz tone doubles in amplitude between two one-second windows.
/// Its power density rises by a factor of four. The row for frequency
/// index `k` begins at `k * times.len()`.
///
/// ```
/// use dsplib_time_frequency::{CrossSpectrumOptions, SpectrogramMode, spectrogram};
///
/// let x = [1.0, 0.0, -1.0, 0.0, 2.0, 0.0, -2.0, 0.0];
/// let mut options = CrossSpectrumOptions::new(4.0, vec![1.0; 4]);
/// options.noverlap = Some(0);
/// let result = spectrogram(&x, &options, SpectrogramMode::Psd)?;
/// assert_eq!(result.freqs, [0.0, 1.0, 2.0]);
/// assert_eq!(result.times, [0.5, 1.5]);
/// let row = result.times.len();
/// assert_eq!(result.values[row].re, 0.5);
/// assert_eq!(result.values[row + 1].re, 2.0);
/// # Ok::<(), dsplib_time_frequency::DspError>(())
/// ```
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the window is longer than the signal or
/// the overlap or transform length does not fit the window. Returns
/// [`DspError::NonFinite`] when the signal holds a NaN or an infinity.
pub fn spectrogram(
    x: &[f64],
    options: &CrossSpectrumOptions,
    mode: SpectrogramMode,
) -> Result<Spectrogram> {
    let (nperseg, noverlap, nfft) = options.geometry(options.window.len() / 8)?;
    let n = x.len();
    if n < nperseg {
        return Err(invalid("the window is longer than the signal"));
    }
    if x.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("spectrogram input"));
    }
    let win = &options.window;
    let nstep = nperseg - noverlap;
    let slices = (n - noverlap) / nstep;
    let mut scale = match options.scaling {
        Scaling::Density => 1.0 / (options.fs * win.iter().map(|w| w * w).sum::<f64>()),
        Scaling::Spectrum => 1.0 / win.iter().sum::<f64>().powi(2),
    };
    if mode != SpectrogramMode::Psd {
        scale = scale.sqrt();
    }
    let onesided = options.sides == Sides::OneSided;
    let rows = if onesided { nfft / 2 + 1 } else { nfft };
    let fft = FftPlanner::<f64>::new().plan_fft_forward(nfft);
    let mut values = vec![Complex::new(0.0, 0.0); rows * slices];
    let mut segment = vec![0.0; nperseg];
    let mut buffer = vec![Complex::new(0.0, 0.0); nfft];
    for slice in 0..slices {
        segment.copy_from_slice(&x[slice * nstep..slice * nstep + nperseg]);
        let trend = fit_single(options.detrend, &segment)?;
        remove(&mut segment, 1, &[trend], 0);
        buffer.fill(Complex::new(0.0, 0.0));
        for ((slot, value), weight) in buffer.iter_mut().zip(&segment).zip(win) {
            slot.re = value * weight;
        }
        fft.process(&mut buffer);
        for (row, value) in buffer[..rows].iter().enumerate() {
            let doubled = onesided && row > 0 && !(nfft.is_multiple_of(2) && row == rows - 1);
            values[row * slices + slice] = match mode {
                SpectrogramMode::Psd => {
                    let power = (value.re * value.re + value.im * value.im) * scale;
                    Complex::new(if doubled { power * 2.0 } else { power }, 0.0)
                }
                SpectrogramMode::Complex => value * scale,
                SpectrogramMode::Magnitude => {
                    let scaled = value * scale;
                    Complex::new(scaled.re.hypot(scaled.im), 0.0)
                }
                SpectrogramMode::Angle | SpectrogramMode::Phase => {
                    let scaled = value * scale;
                    Complex::new(scaled.im.atan2(scaled.re), 0.0)
                }
            };
        }
    }
    if mode == SpectrogramMode::Phase {
        // Unwrap along frequency, one segment at a time.
        let mut column = vec![Complex::new(0.0, 0.0); rows];
        for slice in 0..slices {
            for (row, slot) in column.iter_mut().enumerate() {
                *slot = values[row * slices + slice];
            }
            unwrap(&mut column);
            for (row, value) in column.iter().enumerate() {
                values[row * slices + slice] = *value;
            }
        }
    }
    let bin = 1.0 / (nfft as f64 * (1.0 / options.fs));
    let freqs = (0..rows)
        .map(|index| {
            if onesided || index < nfft.div_ceil(2) {
                index as f64 * bin
            } else {
                (index as f64 - nfft as f64) * bin
            }
        })
        .collect();
    let times = (0..slices)
        .map(|slice| (nperseg as f64 / 2.0 + (slice * nstep) as f64) / options.fs)
        .collect();
    Ok(Spectrogram {
        freqs,
        times,
        values,
    })
}

/// Adds whole turns to the real parts, so that no step between neighbors exceeds
/// half a turn.
fn unwrap(row: &mut [C]) {
    use std::f64::consts::PI;
    let mut correction = 0.0;
    let mut previous = match row.first() {
        Some(value) => value.re,
        None => return,
    };
    for value in &mut row[1..] {
        let dd = value.re - previous;
        previous = value.re;
        let mut ddmod = (dd + PI).rem_euclid(2.0 * PI) - PI;
        if ddmod == -PI && dd > 0.0 {
            ddmod = PI;
        }
        if dd.abs() >= PI {
            correction += ddmod - dd;
        }
        value.re += correction;
    }
}
