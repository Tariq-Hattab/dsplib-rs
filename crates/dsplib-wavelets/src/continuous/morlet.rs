// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Morlet wavelets, analytic in frequency or sampled in time, and the wavelets of
//! MNE-Python's `morlet`.

use std::f64::consts::PI;

use num_complex::Complex;

use dsplib_core::invalid;

use super::family::positive;
use crate::Result;

type C = Complex<f64>;

/// The peak angular frequency of the analytic Morlet wavelet.
pub(crate) fn analytic_peak(omega0: f64) -> Result<f64> {
    positive(omega0, "Morlet omega0")?;
    // The correction at zero frequency shifts the peak. Solve for the
    // zero of the derivative to find it.
    let mut left = omega0;
    let mut right = omega0 + 1.0;
    if !right.is_finite() {
        return Err(invalid("Morlet peak bracket overflows"));
    }
    for _ in 0..f64::MANTISSA_DIGITS + 8 {
        let middle = left + (right - left) / 2.0;
        if middle == left || middle == right {
            break;
        }
        let derivative = omega0 / -(-omega0 * middle).exp_m1() - middle;
        if derivative > 0.0 {
            left = middle;
        } else {
            right = middle;
        }
    }
    Ok(left + (right - left) / 2.0)
}

/// The analytic Morlet response at `omega`, divided by its value at `peak`.
pub(crate) fn analytic_response(omega: f64, omega0: f64, peak: f64) -> f64 {
    // Use `exp_m1` to keep precision where the two Gaussians nearly cancel.
    let value = (-0.5 * (omega - omega0).powi(2)).exp() * -(-omega * omega0).exp_m1();
    let at_peak = (-0.5 * (peak - omega0).powi(2)).exp() * -(-peak * omega0).exp_m1();
    value / at_peak
}

/// `exp(-x^2 / 2) cos(5 x)`.
pub(crate) fn real_value(x: f64) -> f64 {
    (5.0 * x).cos() * (-x * x / 2.0).exp()
}

/// The complex Morlet wavelet at `x`.
pub(crate) fn complex_value(x: f64, bandwidth: f64, center: f64) -> C {
    let envelope = (-x * x / bandwidth).exp() / (PI * bandwidth).sqrt();
    Complex::from_polar(1.0, 2.0 * PI * center * x) * envelope
}

/// Counts multiples of `step` starting at zero and ending before `stop`.
#[doc(hidden)]
pub fn arange_len(stop: f64, step: f64) -> usize {
    let count = (stop / step).ceil();
    if count > 0.0 { count as usize } else { 0 }
}

/// Returns the number of cycles for each frequency.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) if a frequency or cycle count
/// is nonpositive or nonfinite. Supply one cycle count for all frequencies or one per frequency.
#[doc(hidden)]
pub fn cycles_for(n_cycles: &[f64], freqs: &[f64]) -> Result<Vec<f64>> {
    for &frequency in freqs {
        positive(frequency, "frequency")?;
    }
    for &cycles in n_cycles {
        positive(cycles, "cycle count")?;
    }
    if n_cycles.len() != 1 && n_cycles.len() != freqs.len() {
        return Err(invalid("`n_cycles` needs one value or one per frequency"));
    }
    Ok((0..freqs.len())
        .map(|k| n_cycles[if n_cycles.len() == 1 { 0 } else { k }])
        .collect())
}

/// Scales a wavelet to an energy of 2.
#[doc(hidden)]
pub fn normalize(wavelet: &mut [C]) {
    let norm = wavelet.iter().map(Complex::norm_sqr).sum::<f64>().sqrt();
    let scale = 0.5_f64.sqrt() * norm;
    for value in wavelet {
        *value = Complex::new(value.re / scale, value.im / scale);
    }
}

/// Returns one complex Morlet wavelet per frequency.
///
/// Its Gaussian has a standard deviation of `n_cycles / (2 pi sigma)` seconds. `sigma` is
/// in hertz, and `None` takes each wavelet's own frequency. Matches MNE's `morlet`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) for nonpositive or nonfinite
/// parameters, an invalid cycle count array, or a wavelet that cannot fit in memory or
/// be normalized. Supply one cycle count for all frequencies or one per frequency.
pub fn morlet(
    sample_rate_hz: f64,
    freqs: &[f64],
    n_cycles: &[f64],
    sigma: Option<f64>,
    zero_mean: bool,
) -> Result<WaveletBank> {
    positive(sample_rate_hz, "sampling rate")?;
    if let Some(value) = sigma {
        positive(value, "Morlet sigma")?;
    }
    let cycles = cycles_for(n_cycles, freqs)?;
    let step = 1.0 / sample_rate_hz;
    positive(step, "sample interval")?;
    freqs
        .iter()
        .zip(&cycles)
        .map(|(&f, &this_n_cycles)| {
            let sigma_t = this_n_cycles / (2.0 * PI * sigma.unwrap_or(f));
            positive(sigma_t, "Morlet duration")?;
            let half = arange_len(5.0 * sigma_t, step).max(1);
            let end = half
                .checked_mul(2)
                .ok_or_else(|| invalid("Morlet wavelet length overflows"))?;
            let offset = (-2.0 * (PI * f * sigma_t).powi(2)).exp();
            let mut wavelet = Vec::new();
            wavelet
                .try_reserve_exact(end - 1)
                .map_err(|_| invalid("cannot allocate Morlet wavelet"))?;
            for index in 1..end {
                let position = index as isize - half as isize;
                let t = position.unsigned_abs() as f64 * step;
                let t = if position < 0 { -t } else { t };
                let mut oscillation = Complex::from_polar(1.0, 2.0 * PI * f * t);
                if zero_mean {
                    oscillation.re -= offset;
                }
                wavelet.push(oscillation * (-(t * t) / (2.0 * sigma_t * sigma_t)).exp());
            }
            normalize(&mut wavelet);
            if wavelet.iter().any(|value| !value.is_finite()) {
                return Err(invalid("cannot normalize Morlet wavelet"));
            }
            Ok(wavelet)
        })
        .collect()
}

/// One wavelet per frequency.
pub type WaveletBank = Vec<Vec<Complex<f64>>>;
