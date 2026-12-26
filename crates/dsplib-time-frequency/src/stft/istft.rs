// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The inverse short-time Fourier transform and the overlap checks of its window.
//! The functions match SciPy's `istft`, `check_COLA` and `check_NOLA`.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::Result;
use crate::stft::frame::Scaling;
use dsplib_core::invalid;
use dsplib_stats::descriptive::median;

type C = Complex<f64>;

/// The settings of [`istft`].
///
/// SciPy's defaults are one-sided input, an extended boundary and the spectrum
/// scaling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IstftOptions {
    /// Sampling rate in hertz.
    pub fs: f64,
    /// The window samples. Their count is the segment length.
    pub window: Vec<f64>,
    /// Samples shared by neighboring segments. `None` takes half the window.
    #[serde(default)]
    pub noverlap: Option<usize>,
    /// Transform length. `None` takes the row count of two-sided input. For
    /// one-sided input of `rows` rows it takes `2 * (rows - 1)`, or one more
    /// when the window has that length.
    #[serde(default)]
    pub nfft: Option<usize>,
    /// Whether the rows hold non-negative frequencies only.
    pub input_onesided: bool,
    /// Whether the forward transform extended the ends.
    pub boundary: bool,
    /// The forward transform's scaling.
    pub scaling: Scaling,
}

/// The result of [`istft`].
#[derive(Debug, Clone, PartialEq)]
pub struct Istft {
    /// Sample times in seconds.
    pub times: Vec<f64>,
    /// The signal. One-sided input leaves the imaginary part zero.
    pub values: Vec<C>,
    /// Whether every sample had a sum of squared windows above 1e-10. Samples at
    /// or below it are not divided by that sum, so they are not reconstructed.
    pub nola: bool,
}

/// Computes the signal of a short-time Fourier transform.
///
/// `zxx` holds `rows` frequencies by `zxx.len() / rows` segments, row-major.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the layout, the overlap or the
/// transform length is inconsistent.
pub fn istft(zxx: &[C], rows: usize, options: &IstftOptions) -> Result<Istft> {
    if rows == 0 || zxx.is_empty() || !zxx.len().is_multiple_of(rows) {
        return Err(invalid(
            "the transform needs a positive row count that divides its length",
        ));
    }
    let nseg = zxx.len() / rows;
    let nperseg = options.window.len();
    if nperseg < 1 {
        return Err(invalid("the window needs at least one sample"));
    }
    let n_default = if options.input_onesided {
        2 * (rows - 1)
    } else {
        rows
    };
    let nfft = match options.nfft {
        None if options.input_onesided && nperseg == n_default + 1 => nperseg,
        None => n_default,
        Some(nfft) if nfft < nperseg => {
            return Err(invalid("the transform length is shorter than the window"));
        }
        Some(nfft) => nfft,
    };
    if nfft < nperseg {
        return Err(invalid(format!(
            "the window is longer than the transform length {nfft}"
        )));
    }
    let noverlap = options.noverlap.unwrap_or(nperseg / 2);
    if noverlap >= nperseg {
        return Err(invalid("the overlap must be shorter than the window"));
    }
    let nstep = nperseg - noverlap;
    let win = &options.window;
    let gain = match options.scaling {
        Scaling::Spectrum => win.iter().sum::<f64>(),
        Scaling::Density => (options.fs * win.iter().map(|w| w * w).sum::<f64>()).sqrt(),
    };
    let length = nperseg + (nseg - 1) * nstep;
    let mut x = vec![Complex::new(0.0, 0.0); length];
    let mut norm = vec![0.0; length];
    let inverse = FftPlanner::<f64>::new().plan_fft_inverse(nfft);
    let mut buffer = vec![Complex::new(0.0, 0.0); nfft];
    for segment in 0..nseg {
        buffer.fill(Complex::new(0.0, 0.0));
        let at = |row: usize| zxx[row * nseg + segment];
        if options.input_onesided {
            let last = nfft / 2;
            for row in 0..=last.min(rows - 1) {
                let edge = row == 0 || (nfft.is_multiple_of(2) && row == last);
                if edge {
                    buffer[row] = Complex::new(at(row).re, 0.0);
                } else {
                    buffer[row] = at(row);
                    buffer[nfft - row] = at(row).conj();
                }
            }
        } else {
            for (row, slot) in buffer.iter_mut().enumerate().take(rows) {
                *slot = at(row);
            }
        }
        inverse.process(&mut buffer);
        for index in 0..nperseg {
            let mut value = buffer[index] / nfft as f64 * gain * win[index];
            if options.input_onesided {
                value.im = 0.0;
            }
            x[segment * nstep + index] += value;
            norm[segment * nstep + index] += win[index] * win[index];
        }
    }
    let (start, end) = if options.boundary {
        (nperseg / 2, length.saturating_sub(nperseg / 2))
    } else {
        (0, length)
    };
    let (start, end) = (start.min(end), end);
    let nola = norm[start..end].iter().all(|value| *value > 1e-10);
    let values: Vec<C> = x[start..end]
        .iter()
        .zip(&norm[start..end])
        .map(|(value, weight)| {
            if *weight > 1e-10 {
                value / *weight
            } else {
                *value
            }
        })
        .collect();
    Ok(Istft {
        times: (0..values.len())
            .map(|index| index as f64 / options.fs)
            .collect(),
        values,
        nola,
    })
}

fn overlap_sums(window: &[f64], noverlap: usize, square: bool) -> Result<Vec<f64>> {
    let nperseg = window.len();
    if nperseg < 1 {
        return Err(invalid("the window needs at least one sample"));
    }
    if noverlap >= nperseg {
        return Err(invalid("the overlap must be shorter than the window"));
    }
    let step = nperseg - noverlap;
    let weight = |value: f64| if square { value * value } else { value };
    let mut sums = vec![0.0; step];
    for block in window.chunks_exact(step) {
        for (sum, value) in sums.iter_mut().zip(block) {
            *sum += weight(*value);
        }
    }
    // The leftover tail adds to the first sums.
    let rest = nperseg % step;
    for (sum, value) in sums.iter_mut().zip(&window[nperseg - rest..]) {
        *sum += weight(*value);
    }
    Ok(sums)
}

/// Checks whether the overlapped windows add to a constant within `tol`.
///
/// Matches SciPy's `check_COLA`, whose `tol` is 1e-10 by default.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the window is empty or `noverlap` is
/// not below its length.
pub fn check_cola(window: &[f64], noverlap: usize, tol: f64) -> Result<bool> {
    let sums = overlap_sums(window, noverlap, false)?;
    let center = median(&mut sums.clone());
    let worst = sums
        .iter()
        .map(|sum| (sum - center).abs())
        .fold(0.0, f64::max);
    Ok(worst < tol)
}

/// Checks whether the sum of the overlapped squared windows stays above `tol`.
///
/// Matches SciPy's `check_NOLA`, whose `tol` is 1e-10 by default.
///
/// # Examples
///
/// Without overlap, the zero in this periodic Hann window leaves one
/// sample per frame uncovered. Half overlap fills those positions.
/// Check the ends of a finite signal separately when choosing padding.
///
/// ```
/// use dsplib_time_frequency::check_nola;
///
/// let window = [0.0, 0.5, 1.0, 0.5];
/// assert!(!check_nola(&window, 0, 1e-10)?);
/// assert!(check_nola(&window, 2, 1e-10)?);
/// # Ok::<(), dsplib_time_frequency::DspError>(())
/// ```
///
/// # Errors
///
/// The errors of [`check_cola`].
pub fn check_nola(window: &[f64], noverlap: usize, tol: f64) -> Result<bool> {
    let sums = overlap_sums(window, noverlap, true)?;
    Ok(sums.iter().copied().fold(f64::INFINITY, f64::min) > tol)
}
