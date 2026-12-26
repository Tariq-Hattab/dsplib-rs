// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The amplitude, phase and F statistic of a sinusoid at a given frequency.

use rustfft::num_complex::Complex64 as Complex;

use super::harmonic_f::{even_taper_energy, harmonic_f};
use crate::Result;
use crate::{Detrend, Dpss, DspError};
use dsplib_core::invalid;
use dsplib_filter::detrend::{Fit, remove};
use dsplib_tapers::dpss;

/// Samples between exact values of the recurrence in [`fill_rotors`]. Each step can add one
/// rounding error.
const RESEED: usize = 64;

/// A sinusoid that [`thomson_sinusoid_fit`] fitted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SinusoidFit {
    /// Its frequency, in hertz.
    pub frequency_hz: f64,
    /// Its peak amplitude, in the unit of the signal.
    pub amplitude: f64,
    /// Its phase at the first sample, in radians from `-pi` to `pi`.
    pub phase: f64,
    /// Thomson's F statistic, without a unit.
    pub f_statistic: f64,
}

/// Fits a sinusoid to `signal` at each of `frequencies` by Thomson's multitaper regression.
///
/// # Method
///
/// The mean of the signal is removed, and `K = 2 NW - 1` Slepian tapers cover the whole signal.
/// A sinusoid appears in the transform of each tapered copy in proportion to the sum of that
/// taper. The complex amplitude `mu` is the least-squares fit of that proportion, and the
/// statistic compares the power it explains with the power it leaves:
///
/// ```text
/// mu(f) = sum_k U_k Y_k(f) / sum_k U_k^2
/// F(f)  = (K - 1) |mu(f)|^2 sum_k U_k^2 / sum_k |Y_k(f) - mu(f) U_k|^2
/// ```
///
/// where:
///
/// * `f` is the frequency, in hertz. It can lie between the frequencies of the discrete Fourier
///   transform.
/// * `k` counts the `K` tapers from 0.
/// * `NW` is `time_bandwidth`, without a unit. `K` is rounded down and at least 1.
/// * `Y_k(f)` is the Fourier transform of the signal times taper `k`, in the unit of the signal.
/// * `U_k` is the sum of the samples of taper `k`, without a unit. It is zero for odd `k`.
/// * `mu(f)` is the complex amplitude, in the unit of the signal.
/// * `F(f)` is the statistic, without a unit.
///
/// The fitted sinusoid is `amplitude * cos(2 pi f n / rate + phase)` at sample `n`, with
/// `amplitude = 2 |mu|` and `phase = arg(mu)`.
///
/// # Special cases
///
/// * Without a sinusoid in white Gaussian noise, `F` follows the F distribution with 2 and
///   `2K - 2` degrees of freedom. [`harmonic_f_threshold`](crate::harmonic_f_threshold) gives
///   its quantiles.
/// * Each frequency is fitted alone. A second sinusoid less than the taper half-bandwidth
///   `NW * rate / samples` away changes the fit.
/// * An empty frequency list gives an empty result after the sampling rate check.
///
/// # Reference
///
/// Thomson (1982), "Spectrum estimation and harmonic analysis", Proceedings of the IEEE 70(9),
/// pp. 1055-1096, section XIII.
///
/// # Arguments
///
/// * `signal`: the samples.
/// * `rate`: the sampling rate, in hertz.
/// * `time_bandwidth`: the time-bandwidth product `NW`.
/// * `frequencies`: in hertz, each strictly between zero and half of `rate`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `rate` is not positive and finite, when a frequency is
/// out of range, when `time_bandwidth` is not positive and finite, when the tapers cannot be
/// built for this length or number fewer than two, or when they all sum to zero. Returns
/// [`DspError::NonFinite`] when a sample or a fitted value is not finite.
///
/// # Examples
///
/// ```
/// use dsplib_spectrum::thomson_sinusoid_fit;
///
/// let rate = 500.0;
/// let signal: Vec<f64> = (0..5000)
///     .map(|n| {
///         let tone = 2.0 * (std::f64::consts::TAU * 50.0 * n as f64 / rate + 0.3).cos();
///         let noise = ((n * 7919) % 101) as f64 / 101.0 - 0.5;
///         tone + noise
///     })
///     .collect();
/// let fit = thomson_sinusoid_fit(&signal, rate, 4.0, &[50.0])?;
/// assert!((fit[0].amplitude - 2.0).abs() < 0.05);
/// assert!((fit[0].phase - 0.3).abs() < 0.05);
/// # Ok::<(), dsplib_spectrum::DspError>(())
/// ```
pub fn thomson_sinusoid_fit(
    signal: &[f64],
    rate: f64,
    time_bandwidth: f64,
    frequencies: &[f64],
) -> Result<Vec<SinusoidFit>> {
    if !(rate.is_finite() && rate > 0.0) {
        return Err(invalid(format!(
            "a sampling rate must be positive and finite, not {rate}"
        )));
    }
    if frequencies.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(frequency) = frequencies
        .iter()
        .find(|f| !(f.is_finite() && **f > 0.0 && **f < rate / 2.0))
    {
        return Err(invalid(format!(
            "{frequency} Hz is not between zero and the Nyquist frequency"
        )));
    }
    if !signal.iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("sinusoid fit input"));
    }
    if !(time_bandwidth.is_finite() && time_bandwidth > 0.0) {
        return Err(invalid(format!(
            "a time-bandwidth product must be positive and finite, not {time_bandwidth}"
        )));
    }
    let count = ((2.0 * time_bandwidth).floor() as usize)
        .saturating_sub(1)
        .max(1);
    let tapers = dpss(signal.len(), time_bandwidth, count.min(signal.len()))?;
    if tapers.count() < 2 {
        return Err(invalid("an F test needs at least two tapers"));
    }
    let gains: Vec<f64> = tapers.tapers().map(|taper| taper.iter().sum()).collect();
    let energy = even_taper_energy(&gains);
    if energy <= 0.0 {
        return Err(invalid(
            "every taper sums to zero, so no sinusoid can be fitted against them",
        ));
    }
    let mut centered = signal.to_vec();
    let mut mean = Fit::new(Detrend::Constant, 1, signal.len())?;
    mean.observe(&centered, 0);
    remove(&mut centered, 1, &mean.finish(signal.len())?, 0);
    let mut rotors = Vec::new();
    frequencies
        .iter()
        .map(|&frequency_hz| {
            fill_rotors(
                2.0 * std::f64::consts::PI * frequency_hz / rate,
                centered.len(),
                &mut rotors,
            );
            let values = transform_at(&centered, &tapers, &rotors);
            let (f_statistic, mu) = harmonic_f(&values, &gains, energy);
            let amplitude = 2.0 * mu.norm();
            if !(f_statistic.is_finite() && amplitude.is_finite()) {
                return Err(DspError::NonFinite("sinusoid fit"));
            }
            Ok(SinusoidFit {
                frequency_hz,
                amplitude,
                phase: mu.arg(),
                f_statistic,
            })
        })
        .collect()
}

/// `exp(-i angular n)` for `n` in `0..length`, into `rotors`, by one complex multiplication per
/// sample from an exact value every [`RESEED`] samples.
fn fill_rotors(angular: f64, length: usize, rotors: &mut Vec<Complex>) {
    rotors.clear();
    rotors.resize(length, Complex::new(0.0, 0.0));
    let (sine, cosine) = angular.sin_cos();
    let step = Complex::new(cosine, -sine);
    for (block, chunk) in rotors.chunks_mut(RESEED).enumerate() {
        let (sine, cosine) = (angular * (block * RESEED) as f64).sin_cos();
        let mut rotor = Complex::new(cosine, -sine);
        for slot in chunk {
            *slot = rotor;
            rotor *= step;
        }
    }
}

/// The Fourier transform of `signal` times each taper, at the frequency of `rotors`.
fn transform_at(signal: &[f64], tapers: &Dpss, rotors: &[Complex]) -> Vec<Complex> {
    tapers
        .tapers()
        .map(|taper| {
            let mut sum = Complex::new(0.0, 0.0);
            for ((sample, weight), rotor) in signal.iter().zip(taper).zip(rotors) {
                sum += rotor * (sample * weight);
            }
            sum
        })
        .collect()
}
