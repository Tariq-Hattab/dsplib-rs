// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Designs an infinite impulse response (IIR) filter from its magnitude response by the modified
//! Yule-Walker method. The steps and grid follow MATLAB's `yulewalk`.

use std::f64::consts::PI;

use faer::Mat;
use faer::prelude::SolveLstsq;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex64;

use super::rational_fit::RationalFit;
use crate::Result;
use crate::{DspError, lfilter};
use dsplib_core::invalid;

/// Steps of the frequency grid from 0 to Nyquist.
const GRID: usize = 512;

/// Designs a filter `B(z) / A(z)` whose magnitude response follows straight lines between
/// given points. Matches MATLAB's `yulewalk(order, frequencies, gains)`.
///
/// # Method
///
/// Each autocorrelation of the wanted filter past lag `N` is a fixed combination of the `N`
/// before it. The denominator is the least-squares solution of these equations:
///
/// ```text
/// r(k) + a1 r(k - 1) + ... + aN r(k - N) = 0,   k = N + 1, ..., 4N - 1
/// ```
///
/// where:
///
/// * `N` is `order`, without a unit.
/// * `k` is a lag, in samples.
/// * `r(k)` is the autocorrelation, in the square of the unit of `gains`. It is the inverse
///   discrete Fourier transform of the squared wanted gain on 1024 frequencies, times the
///   window `0.54 + 0.46 cos(pi k / (4N - 1))`.
/// * `a1` to `aN` are the denominator coefficients after the leading 1, without a unit.
///
/// Poles outside the unit circle are reflected to its inside, so the filter is stable. The
/// numerator is the least-squares fit to the first `4N` samples of the impulse response of the
/// minimum-phase filter with the wanted power response.
///
/// # Special cases
///
/// * A frequency given twice makes a step in the response, drawn as a ramp over 20 of the 512
///   grid steps. A ramp that reaches past 0 or 1 is cut there. MATLAB rejects it.
/// * The fit is approximate. A high order can make the equations ill-conditioned.
/// * The same gain at every frequency leaves the equations without a single solution, which is an
///   error. MATLAB returns that gain.
///
/// # Reference
///
/// Friedlander and Porat (1984), "The Modified Yule-Walker Method of ARMA Spectral Estimation",
/// IEEE Transactions on Aerospace and Electronic Systems, AES-20(2), pp. 158-173.
///
/// # Arguments
///
/// * `order`: the order of the numerator and of the denominator, from 1 to 256.
/// * `frequencies`: ascending fractions of the Nyquist frequency, from 0 to 1.
/// * `gains`: the wanted magnitude at each frequency.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `order` is outside 1 to 256, when `frequencies` does not
/// rise from 0 to 1, or when there is not one finite gain per frequency. Returns
/// [`DspError::NonFinite`] when a coefficient is not finite, as for equal gains, and
/// [`DspError::Kernel`] when the root solver fails.
///
/// # Examples
///
/// ```
/// use dsplib_filter::yulewalk;
///
/// // A low-pass filter with its edge at half the Nyquist frequency.
/// let filter = yulewalk(8, &[0.0, 0.5, 0.5, 1.0], &[1.0, 1.0, 0.0, 0.0])?;
/// let numerator = filter.numerator.iter().sum::<f64>();
/// let gain_at_zero = numerator / filter.denominator.iter().sum::<f64>();
/// assert!((gain_at_zero - 1.0).abs() < 0.1);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn yulewalk(order: usize, frequencies: &[f64], gains: &[f64]) -> Result<RationalFit> {
    if !(1..=GRID / 2).contains(&order) {
        return Err(invalid(format!(
            "yulewalk needs an order from 1 to {}, not {order}",
            GRID / 2
        )));
    }
    let valid = frequencies.len() == gains.len()
        && frequencies.first() == Some(&0.0)
        && frequencies.last() == Some(&1.0)
        && frequencies.windows(2).all(|pair| pair[1] >= pair[0])
        && gains.iter().all(|gain| gain.is_finite());
    if !valid {
        return Err(invalid(
            "yulewalk needs ascending frequencies from 0 to 1 and one finite gain each",
        ));
    }
    let response = grid_response(frequencies, gains);
    let n = response.len();
    let lags = 4 * order;
    let mut correlation: Vec<Complex64> = response
        .iter()
        .map(|gain| Complex64::new(gain * gain, 0.0))
        .collect();
    inverse_fft(&mut correlation);
    let autocorrelation: Vec<f64> = correlation[..lags]
        .iter()
        .enumerate()
        .map(|(k, value)| value.re * (0.54 + 0.46 * (PI * k as f64 / (lags - 1) as f64).cos()))
        .collect();
    let denominator = stabilized(&unstable_denominator(&autocorrelation, order)?)?;

    // The power response splits into two mirrored parts, each with half of lag zero.
    let mut half = autocorrelation;
    half[0] /= 2.0;
    let mut top = to_complex(&fitted_numerator(&half, &denominator, order)?, n);
    forward_fft(&mut top);
    let mut bottom = to_complex(&denominator, n);
    forward_fft(&mut bottom);
    // The part of the cepstrum at positive times gives the minimum-phase response.
    let mut cepstrum: Vec<Complex64> = top
        .iter()
        .zip(&bottom)
        .map(|(b, a)| Complex64::new(2.0 * (b / a).re, 0.0).ln())
        .collect();
    inverse_fft(&mut cepstrum);
    cepstrum[0] *= 0.5;
    cepstrum[n / 2..].fill(Complex64::new(0.0, 0.0));
    forward_fft(&mut cepstrum);
    let mut impulse: Vec<Complex64> = cepstrum.iter().map(|value| value.exp()).collect();
    inverse_fft(&mut impulse);
    let target: Vec<f64> = impulse[..lags].iter().map(|value| value.re).collect();
    Ok(RationalFit {
        numerator: fitted_numerator(&target, &denominator, order)?,
        denominator,
    })
}

/// The wanted magnitude on `GRID + 1` points from 0 to Nyquist, mirrored to a full period of
/// `2 * GRID` points.
fn grid_response(frequencies: &[f64], gains: &[f64]) -> Vec<f64> {
    let ramp = (GRID / 25) as i64;
    let points = GRID + 1;
    let mut half = vec![0.0; points];
    half[0] = gains[0];
    // Grid positions count from 1.
    let mut start: i64 = 1;
    for (frequency, gain) in frequencies.windows(2).zip(gains.windows(2)) {
        let end = if frequency[1] == frequency[0] {
            start -= ramp / 2;
            start + ramp
        } else {
            (frequency[1] * points as f64).trunc() as i64
        };
        for position in start.max(1)..=end.min(points as i64) {
            let rise = if end == start {
                0.0
            } else {
                (position - start) as f64 / (end - start) as f64
            };
            half[(position - 1) as usize] = rise * gain[1] + (1.0 - rise) * gain[0];
        }
        start = end + 1;
    }
    let mirrored: Vec<f64> = half[1..GRID].iter().rev().copied().collect();
    half.extend(mirrored);
    half
}

/// The least-squares denominator for the autocorrelation `r`, with a leading 1. Its roots can
/// lie outside the unit circle.
fn unstable_denominator(r: &[f64], order: usize) -> Result<Vec<f64>> {
    let rows = r.len() - 1 - order;
    let system = Mat::from_fn(rows, order, |i, j| r[order + i - j]);
    let target = Mat::from_fn(rows, 1, |i, _| -r[order + 1 + i]);
    let solution = system.qr().solve_lstsq(&target);
    finite(std::iter::once(1.0).chain((0..order).map(|k| solution[(k, 0)])))
}

/// The polynomial `a`, whose first coefficient is 1, with every root outside the unit circle
/// reflected to its inside.
fn stabilized(a: &[f64]) -> Result<Vec<f64>> {
    let degree = a.len() - 1;
    let companion = Mat::from_fn(degree, degree, |row, column| {
        if row == 0 {
            -a[column + 1]
        } else {
            f64::from(row == column + 1)
        }
    });
    let roots = companion
        .eigenvalues()
        .map_err(|error| DspError::Kernel(format!("yulewalk root solver failed: {error:?}")))?;
    let mut polynomial = vec![Complex64::new(1.0, 0.0)];
    for root in roots {
        let root = Complex64::new(root.re, root.im);
        let root = if root.norm() > 1.0 {
            1.0 / root.conj()
        } else {
            root
        };
        polynomial.push(Complex64::new(0.0, 0.0));
        for k in (1..polynomial.len()).rev() {
            let previous = polynomial[k - 1];
            polynomial[k] -= root * previous;
        }
    }
    Ok(polynomial.iter().map(|value| value.re).collect())
}

/// The numerator that, over the denominator `a`, fits the impulse response `h` in least squares.
fn fitted_numerator(h: &[f64], a: &[f64], order: usize) -> Result<Vec<f64>> {
    let mut impulse = vec![0.0; h.len()];
    impulse[0] = 1.0;
    let response = lfilter(&[1.0], a, &impulse, None)?.output;
    let system = Mat::from_fn(h.len(), order + 1, |i, j| {
        if i >= j { response[i - j] } else { 0.0 }
    });
    let target = Mat::from_fn(h.len(), 1, |i, _| h[i]);
    let solution = system.qr().solve_lstsq(&target);
    finite((0..=order).map(|k| solution[(k, 0)]))
}

fn finite(coefficients: impl Iterator<Item = f64>) -> Result<Vec<f64>> {
    let coefficients: Vec<f64> = coefficients.collect();
    if coefficients.iter().all(|value| value.is_finite()) {
        Ok(coefficients)
    } else {
        Err(DspError::NonFinite("yulewalk design"))
    }
}

fn to_complex(values: &[f64], length: usize) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0.0, 0.0); length];
    for (slot, value) in out.iter_mut().zip(values) {
        slot.re = *value;
    }
    out
}

fn forward_fft(values: &mut [Complex64]) {
    FftPlanner::new()
        .plan_fft_forward(values.len())
        .process(values);
}

/// The inverse transform, divided by the length.
fn inverse_fft(values: &mut [Complex64]) {
    let scale = 1.0 / values.len() as f64;
    FftPlanner::new()
        .plan_fft_inverse(values.len())
        .process(values);
    for value in values {
        *value *= scale;
    }
}
