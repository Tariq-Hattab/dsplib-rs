// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Frequency response and group delay of digital and analog filters.
//!
//! The functions match SciPy's `freqz`, `sosfreqz`, `freqz_zpk`, `freqs`,
//! `freqs_zpk` and `group_delay`.

use std::f64::consts::{PI, TAU};

use num_complex::Complex64;

use crate::Result;
use crate::primitives::design::arithmetic::{
    abs, convolve, div, linspace, mul, polyval_ascending, polyval_descending, polyval_from_roots,
};
use crate::primitives::design::representation::Zpk;
use dsplib_core::invalid;
use dsplib_utils::polyroots;

/// Returns the response magnitude for real-valued coefficients at frequency `normalized`.
/// A value of one means Nyquist.
fn response_at(coefficients: &[f64], normalized: f64) -> f64 {
    let omega = std::f64::consts::PI * normalized;
    let (mut real, mut imaginary) = (0.0_f64, 0.0_f64);
    for (index, value) in coefficients.iter().enumerate() {
        let phase = omega * index as f64;
        real += value * phase.cos();
        imaginary -= value * phase.sin();
    }
    real.hypot(imaginary)
}

/// Computes the magnitude of an FIR coefficient set at each requested frequency, in
/// decibels.
///
/// The least value is -400 dB, so an exact null stays finite.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
/// `coefficients` is empty, when `sample_rate_hz` is not positive and finite, or
/// when a frequency is not finite or lies outside zero to Nyquist.
pub fn fir_magnitude_db(
    coefficients: &[f64],
    frequencies_hz: &[f64],
    sample_rate_hz: f64,
) -> Result<Vec<f64>> {
    if coefficients.is_empty() {
        return Err(invalid("a filter needs at least one coefficient"));
    }
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("sampling rate must be a positive frequency"));
    }
    let nyquist = sample_rate_hz / 2.0;
    frequencies_hz
        .iter()
        .map(|frequency| {
            if !(frequency.is_finite() && *frequency >= 0.0 && *frequency <= nyquist) {
                return Err(invalid(
                    "every evaluated frequency must lie between zero and the Nyquist frequency inclusive",
                ));
            }
            let magnitude = response_at(coefficients, frequency / nyquist);
            Ok(if magnitude <= 0.0 {
                -400.0
            } else {
                (20.0 * magnitude.log10()).max(-400.0)
            })
        })
        .collect()
}

/// The frequencies at which a response is evaluated.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum FrequencyGrid<'a> {
    /// This many frequencies, evenly spaced for a digital response. For an analog
    /// one they are logarithmic and span the zeros and poles.
    Count(usize),
    /// These frequencies, in the units of `fs` for a digital response and in
    /// radians per second for an analog one.
    Frequencies(&'a [f64]),
}

/// A complex frequency response at the frequencies it was evaluated at.
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyResponse {
    /// The frequencies.
    pub frequencies: Vec<f64>,
    /// The complex response at each frequency.
    pub response: Vec<Complex64>,
}

/// A group delay in samples at the frequencies it was evaluated at.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupDelay {
    /// The frequencies in the units of `fs`.
    pub frequencies: Vec<f64>,
    /// The group delay in samples at each frequency.
    pub delay: Vec<f64>,
}

fn check_rate(fs: f64) -> Result<()> {
    if !(fs.is_finite() && fs > 0.0) {
        return Err(invalid("the sampling rate must be positive and finite"));
    }
    Ok(())
}

/// Returns the digital grid in radians per sample. A count spans `[0, pi)` or
/// `[0, 2 pi)`, and given frequencies are scaled by `2 pi / fs`.
fn digital_grid(grid: FrequencyGrid<'_>, whole: bool, endpoint: bool, fs: f64) -> Vec<f64> {
    match grid {
        FrequencyGrid::Count(count) => {
            let last = if whole { TAU } else { PI };
            linspace(0.0, last, count, endpoint && !whole)
        }
        FrequencyGrid::Frequencies(frequencies) => frequencies
            .iter()
            .map(|frequency| 2.0 * PI * frequency / fs)
            .collect(),
    }
}

fn to_frequencies(omegas: &[f64], fs: f64) -> Vec<f64> {
    omegas
        .iter()
        .map(|omega| omega * (fs / (2.0 * PI)))
        .collect()
}

/// Computes the frequency response of a digital filter from its numerator and
/// denominator in powers of `z^-1`.
///
/// Horner's rule gives every value, so SciPy's `freqz` can differ in the last bits.
///
/// # Frequencies
///
/// `whole` spans the full circle, and `include_nyquist` ends a half circle at
/// Nyquist. Set `fs` to `2 pi`, SciPy's default, for frequencies in radians per
/// sample.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when either
/// polynomial is empty or `fs` is not positive and finite.
pub fn freqz(
    numerator: &[f64],
    denominator: &[f64],
    grid: FrequencyGrid<'_>,
    whole: bool,
    include_nyquist: bool,
    fs: f64,
) -> Result<FrequencyResponse> {
    check_rate(fs)?;
    if numerator.is_empty() || denominator.is_empty() {
        return Err(invalid(
            "a transfer function needs a numerator and a denominator",
        ));
    }
    let omegas = digital_grid(grid, whole, include_nyquist, fs);
    let response = omegas
        .iter()
        .map(|omega| {
            let point = Complex64::new(0.0, -omega).exp();
            div(
                polyval_ascending(numerator, point),
                polyval_ascending(denominator, point),
            )
        })
        .collect();
    Ok(FrequencyResponse {
        frequencies: to_frequencies(&omegas, fs),
        response,
    })
}

/// Computes the frequency response of a cascade of second-order sections: the
/// product of each section's [`freqz`].
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when there are no
/// sections, when a section's `a0` is not one, or when `fs` is not positive
/// and finite.
pub fn sosfreqz(
    sections: &[[f64; 6]],
    grid: FrequencyGrid<'_>,
    whole: bool,
    fs: f64,
) -> Result<FrequencyResponse> {
    if sections.is_empty() {
        return Err(invalid("a cascade needs at least one section"));
    }
    if sections.iter().any(|section| section[3] != 1.0) {
        return Err(invalid("sections must be normalized with a0 = 1"));
    }
    let mut total: Option<FrequencyResponse> = None;
    for section in sections {
        let part = freqz(&section[..3], &section[3..], grid, whole, false, fs)?;
        total = Some(match total {
            None => part,
            Some(mut total) => {
                for (value, factor) in total.response.iter_mut().zip(&part.response) {
                    *value = mul(*value, *factor);
                }
                total
            }
        });
    }
    total.ok_or_else(|| invalid("a cascade needs at least one section"))
}

/// Computes the frequency response of a digital filter from its zeros, poles
/// and gain.
///
/// A count spans `[0, pi)`, or `[0, 2 pi)` with `whole`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `fs` is not
/// positive and finite.
pub fn freqz_zpk(
    zpk: &Zpk,
    grid: FrequencyGrid<'_>,
    whole: bool,
    fs: f64,
) -> Result<FrequencyResponse> {
    check_rate(fs)?;
    let omegas = digital_grid(grid, whole, false, fs);
    let gain = Complex64::new(zpk.gain, 0.0);
    let response = omegas
        .iter()
        .map(|omega| {
            let point = Complex64::new(0.0, *omega).exp();
            div(
                mul(gain, polyval_from_roots(&zpk.zeros, point)),
                polyval_from_roots(&zpk.poles, point),
            )
        })
        .collect();
    Ok(FrequencyResponse {
        frequencies: to_frequencies(&omegas, fs),
        response,
    })
}

/// Returns a logarithmic grid that spans the roots of an analog filter.
fn findfreqs(zeros: &[Complex64], poles: &[Complex64], count: usize) -> Vec<f64> {
    let default = [Complex64::new(-1000.0, 0.0)];
    let poles = if poles.is_empty() {
        &default[..]
    } else {
        poles
    };
    let roots: Vec<Complex64> = poles
        .iter()
        .filter(|pole| pole.im >= 0.0)
        .chain(
            zeros
                .iter()
                .filter(|zero| abs(**zero) < 1e5 && zero.im >= 0.0),
        )
        .copied()
        .collect();
    let integrator = |root: &Complex64| if abs(*root) < 1e-10 { 1.0 } else { 0.0 };
    let high = roots
        .iter()
        .map(|root| 3.0 * (root.re + integrator(root)).abs() + 1.5 * root.im)
        .fold(f64::NEG_INFINITY, f64::max);
    let low = roots
        .iter()
        .map(|root| (root.re + integrator(root)).abs() + 2.0 * root.im)
        .fold(f64::INFINITY, f64::min);
    let high = (high.log10() + 0.5).round_ties_even();
    let low = ((0.1 * low).log10() - 0.5).round_ties_even();
    // Platform pow functions can round the same grid point in opposite directions.
    linspace(low, high, count, true)
        .into_iter()
        .map(pxfm::f_exp10)
        .collect()
}

/// Computes the frequency response of an analog filter from its numerator and
/// denominator in descending powers of `s`.
///
/// Frequencies are in radians per second.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when either
/// polynomial is empty. Returns [`DspError::Kernel`](crate::DspError::Kernel)
/// when the root solve for the grid fails.
pub fn freqs(
    numerator: &[f64],
    denominator: &[f64],
    grid: FrequencyGrid<'_>,
) -> Result<FrequencyResponse> {
    if numerator.is_empty() || denominator.is_empty() {
        return Err(invalid(
            "a transfer function needs a numerator and a denominator",
        ));
    }
    let frequencies = match grid {
        FrequencyGrid::Count(count) => {
            findfreqs(&polyroots(numerator)?, &polyroots(denominator)?, count)
        }
        FrequencyGrid::Frequencies(frequencies) => frequencies.to_vec(),
    };
    let response = frequencies
        .iter()
        .map(|omega| {
            let point = mul(Complex64::new(0.0, 1.0), Complex64::new(*omega, 0.0));
            div(
                polyval_descending(numerator, point),
                polyval_descending(denominator, point),
            )
        })
        .collect();
    Ok(FrequencyResponse {
        frequencies,
        response,
    })
}

/// Computes the frequency response of an analog filter from its zeros, poles
/// and gain. Frequencies are in radians per second.
pub fn freqs_zpk(zpk: &Zpk, grid: FrequencyGrid<'_>) -> FrequencyResponse {
    let frequencies = match grid {
        FrequencyGrid::Count(count) => findfreqs(&zpk.zeros, &zpk.poles, count),
        FrequencyGrid::Frequencies(frequencies) => frequencies.to_vec(),
    };
    let gain = Complex64::new(zpk.gain, 0.0);
    let response = frequencies
        .iter()
        .map(|omega| {
            let point = mul(Complex64::new(0.0, 1.0), Complex64::new(*omega, 0.0));
            div(
                mul(gain, polyval_from_roots(&zpk.zeros, point)),
                polyval_from_roots(&zpk.poles, point),
            )
        })
        .collect();
    FrequencyResponse {
        frequencies,
        response,
    }
}

/// Computes the group delay in samples of a digital filter from its numerator and
/// denominator in powers of `z^-1`.
///
/// A delay that is not finite, as at a zero on the unit circle, is set to zero.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when either
/// polynomial is empty or `fs` is not positive and finite.
pub fn group_delay(
    numerator: &[f64],
    denominator: &[f64],
    grid: FrequencyGrid<'_>,
    whole: bool,
    fs: f64,
) -> Result<GroupDelay> {
    check_rate(fs)?;
    if numerator.is_empty() || denominator.is_empty() {
        return Err(invalid(
            "a transfer function needs a numerator and a denominator",
        ));
    }
    let omegas = digital_grid(grid, whole, false, fs);
    let reversed: Vec<f64> = denominator.iter().rev().copied().collect();
    let product = convolve(numerator, &reversed);
    let ramp: Vec<f64> = product
        .iter()
        .enumerate()
        .rev()
        .map(|(index, value)| value * index as f64)
        .collect();
    let product: Vec<f64> = product.into_iter().rev().collect();
    let delay = omegas
        .iter()
        .map(|omega| {
            let point = Complex64::new(0.0, -omega).exp();
            let ratio = div(
                polyval_descending(&ramp, point),
                polyval_descending(&product, point),
            );
            let delay = ratio.re - denominator.len() as f64 + 1.0;
            if delay.is_finite() { delay } else { 0.0 }
        })
        .collect();
    Ok(GroupDelay {
        frequencies: to_frequencies(&omegas, fs),
        delay,
    })
}

fn validate(sections: &[[f64; 6]], frequencies_hz: &[f64], sample_rate_hz: f64) -> Result<()> {
    if sections.is_empty() {
        return Err(invalid("a cascade needs at least one section"));
    }
    for section in sections {
        if !section.iter().all(|value| value.is_finite()) {
            return Err(invalid("a section coefficient is not finite"));
        }
        if section[3] != 1.0 {
            return Err(invalid("sections must be normalized with a0 = 1"));
        }
    }
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("sampling rate must be a positive frequency"));
    }
    let nyquist = sample_rate_hz / 2.0;
    if frequencies_hz
        .iter()
        .any(|frequency| !(frequency.is_finite() && *frequency >= 0.0 && *frequency <= nyquist))
    {
        return Err(invalid(
            "every evaluated frequency must lie between zero and the Nyquist frequency inclusive",
        ));
    }
    Ok(())
}

/// Computes the magnitude of the response of a cascade at each frequency.
///
/// It is the magnitude of [`sosfreqz`] for one pass. A forward and a backward
/// pass square it.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
///
/// * `sections` is empty, or a coefficient is not finite.
/// * A section's `a0` is not one.
/// * `sample_rate_hz` is not positive and finite.
/// * A frequency is not finite or lies outside zero to Nyquist.
pub fn magnitude_response(
    sections: &[[f64; 6]],
    frequencies_hz: &[f64],
    sample_rate_hz: f64,
) -> Result<Vec<f64>> {
    validate(sections, frequencies_hz, sample_rate_hz)?;
    let response = sosfreqz(
        sections,
        FrequencyGrid::Frequencies(frequencies_hz),
        false,
        sample_rate_hz,
    )?;
    Ok(response.response.iter().map(|value| value.norm()).collect())
}

/// Computes [`magnitude_response`] in decibels.
///
/// The lowest value is -400 dB, which also stands for a magnitude of zero.
///
/// # Errors
///
/// Returns the errors of [`magnitude_response`].
pub fn magnitude_db(
    sections: &[[f64; 6]],
    frequencies_hz: &[f64],
    sample_rate_hz: f64,
) -> Result<Vec<f64>> {
    Ok(
        magnitude_response(sections, frequencies_hz, sample_rate_hz)?
            .into_iter()
            .map(|magnitude| {
                if magnitude <= 0.0 {
                    -400.0
                } else {
                    (20.0 * magnitude.log10()).max(-400.0)
                }
            })
            .collect(),
    )
}

/// Computes the group delay of a cascade in samples: the sum of each section's
/// [`group_delay`].
///
/// It is the delay of one pass. Forward-backward filtering has zero group delay.
///
/// # Errors
///
/// Returns the errors of [`magnitude_response`].
pub fn group_delay_samples(
    sections: &[[f64; 6]],
    frequencies_hz: &[f64],
    sample_rate_hz: f64,
) -> Result<Vec<f64>> {
    validate(sections, frequencies_hz, sample_rate_hz)?;
    let mut total = vec![0.0; frequencies_hz.len()];
    for section in sections {
        let part = group_delay(
            &section[..3],
            &section[3..],
            FrequencyGrid::Frequencies(frequencies_hz),
            false,
            sample_rate_hz,
        )?;
        for (sum, value) in total.iter_mut().zip(part.delay) {
            *sum += value;
        }
    }
    Ok(total)
}
