// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Gammatone filters model the frequency response of the cochlea.
//!
//! The finite impulse response (FIR) filter and Slaney's (1993) eighth-order infinite
//! impulse response (IIR) filter follow the order of operations in SciPy's `gammatone`.

use num_complex::Complex64;

use crate::Result;
use dsplib_core::invalid;

/// The largest order of the FIR form.
const MAX_FIR_ORDER: usize = 24;

/// Returns the equivalent rectangular bandwidth in hertz at `frequency_hz`, using Glasberg and
/// Moore's formula.
fn equivalent_rectangular_bandwidth(frequency_hz: f64) -> f64 {
    frequency_hz / 9.26449 + 24.7
}

fn check_frequency(frequency_hz: f64, sample_rate_hz: f64) -> Result<()> {
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("the sampling rate must be positive and finite"));
    }
    if !(frequency_hz > 0.0 && frequency_hz < sample_rate_hz / 2.0) {
        return Err(invalid(format!(
            "the frequency must lie strictly between zero and the Nyquist frequency ({} Hz), not {frequency_hz}",
            sample_rate_hz / 2.0
        )));
    }
    Ok(())
}

/// Computes the taps of an FIR gammatone filter centered on `frequency_hz`.
///
/// SciPy's `gammatone` of type `fir` uses order 4 by default. With `taps` set to `None`, the
/// length is 15 ms rounded down to a whole number of samples, with a minimum of 15 samples.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the sampling
/// rate is not positive and finite, when the frequency is not between zero and
/// Nyquist, or when `order` is zero or above 24.
pub fn gammatone_fir(
    frequency_hz: f64,
    sample_rate_hz: f64,
    order: usize,
    taps: Option<usize>,
) -> Result<Vec<f64>> {
    check_frequency(frequency_hz, sample_rate_hz)?;
    if order == 0 || order > MAX_FIR_ORDER {
        return Err(invalid("the gammatone order must lie between 1 and 24"));
    }
    let taps = taps.unwrap_or(((sample_rate_hz * 0.015) as usize).max(15));
    let bandwidth = 1.019 * equivalent_rectangular_bandwidth(frequency_hz);
    let two_pi = 2.0 * std::f64::consts::PI;
    let factorial: f64 = (1..order).map(|k| k as f64).product();
    let scale = 2.0 * (two_pi * bandwidth).powf(order as f64) / factorial / sample_rate_hz;
    Ok((0..taps)
        .map(|index| {
            let time = index as f64 / sample_rate_hz;
            // The powers zero, one and two need no `powf`.
            let rise = match order - 1 {
                0 => 1.0,
                1 => time,
                2 => time * time,
                power => time.powf(power as f64),
            };
            let envelope = rise * (-two_pi * bandwidth * time).exp();
            envelope * (two_pi * frequency_hz * time).cos() * scale
        })
        .collect())
}

/// Complex division scaled by the larger part of the divisor, for the same rounding
/// as SciPy.
fn scaled_div(a: Complex64, b: Complex64) -> Complex64 {
    if b.re.abs() >= b.im.abs() {
        let ratio = b.im / b.re;
        let denominator = b.re + b.im * ratio;
        Complex64::new(
            (a.re + a.im * ratio) / denominator,
            (a.im - a.re * ratio) / denominator,
        )
    } else {
        let ratio = b.re / b.im;
        let denominator = b.re * ratio + b.im;
        Complex64::new(
            (a.re * ratio + a.im) / denominator,
            (a.im * ratio - a.re) / denominator,
        )
    }
}

/// Complex product without fused multiply-adds, for the same rounding as SciPy.
fn plain_mul(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// Computes the five numerator and nine denominator coefficients of the eighth-order
/// IIR gammatone filter, with a gain of one at `frequency_hz`.
///
/// Matches SciPy's `gammatone` of type `iir`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the sampling
/// rate is not positive and finite or the frequency is not between zero and
/// Nyquist.
pub fn gammatone_iir(frequency_hz: f64, sample_rate_hz: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    check_frequency(frequency_hz, sample_rate_hz)?;
    let pi = std::f64::consts::PI;
    let period = 1.0 / sample_rate_hz;
    let bandwidth = 2.0 * pi * 1.019 * equivalent_rectangular_bandwidth(frequency_hz);
    let angle = 2.0 * frequency_hz * pi * period;
    let decay = bandwidth * period;

    let turn = Complex64::new((2.0 * angle).cos(), (2.0 * angle).sin());
    let g1 = Complex64::new(-2.0 * turn.re * period, -2.0 * turn.im * period);
    let shrink = (-decay).exp();
    let g2 = Complex64::new(
        2.0 * (shrink * angle.cos()) * period,
        2.0 * (shrink * angle.sin()) * period,
    );
    let root = 2.0_f64.powf(1.5);
    let g3 = (3.0 + root).sqrt() * angle.sin();
    let g4 = (3.0 - root).sqrt() * angle.sin();
    let term = |offset: f64| {
        let factor = angle.cos() + offset;
        Complex64::new(g1.re + g2.re * factor, g1.im + g2.im * factor)
    };
    let mut gain = term(-g4);
    for offset in [g4, -g3, g3] {
        gain = plain_mul(gain, term(offset));
    }
    let lead = -2.0 / (2.0 * decay).exp();
    let base = Complex64::new(
        lead - 2.0 * turn.re + 2.0 * (1.0 + turn.re) / decay.exp(),
        0.0 - 2.0 * turn.im + 2.0 * turn.im / decay.exp(),
    );
    let square = plain_mul(base, base);
    let fourth = plain_mul(square, square);
    let gain = scaled_div(gain, fourth);
    let gain = gain.re.hypot(gain.im);

    let fourth_power = period.powf(4.0);
    let cosine = |multiple: f64| (multiple * angle).cos();
    let fall = |multiple: f64| (multiple * bandwidth * period).exp();
    let numerator = vec![
        fourth_power / gain,
        -4.0 * fourth_power * angle.cos() / fall(1.0) / gain,
        6.0 * fourth_power * cosine(2.0) / fall(2.0) / gain,
        -4.0 * fourth_power * cosine(3.0) / fall(3.0) / gain,
        fourth_power * cosine(4.0) / fall(4.0) / gain,
    ];
    let denominator = vec![
        1.0,
        -8.0 * angle.cos() / fall(1.0),
        4.0 * (4.0 + 3.0 * cosine(2.0)) / fall(2.0),
        -8.0 * (6.0 * angle.cos() + cosine(3.0)) / fall(3.0),
        2.0 * (18.0 + 16.0 * cosine(2.0) + cosine(4.0)) / fall(4.0),
        -8.0 * (6.0 * angle.cos() + cosine(3.0)) / fall(5.0),
        4.0 * (4.0 + 3.0 * cosine(2.0)) / fall(6.0),
        -8.0 * angle.cos() / fall(7.0),
        (-8.0 * bandwidth * period).exp(),
    ];
    Ok((numerator, denominator))
}
