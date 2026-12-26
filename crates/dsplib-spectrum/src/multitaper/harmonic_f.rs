// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thomson's harmonic F test for a sinusoid at one frequency. The sum of each symmetric taper is
//! its gain, and odd-order tapers sum to zero. With `K` tapers the statistic compares explained
//! and residual power on 2 and `2K - 2` degrees of freedom.

use realfft::RealToComplex;
use rustfft::num_complex::Complex64 as Complex;
use statrs::distribution::{ContinuousCDF, FisherSnedecor};

use crate::{DspError, Result};
use dsplib_core::invalid;

/// Tapers `segment` into the start of `input`, zeroes the rest, and transforms it into `output`.
///
/// # Errors
///
/// Returns [`DspError::Kernel`] when the fast Fourier transform (FFT) rejects
/// the buffers.
pub fn tapered_transform(
    forward: &dyn RealToComplex<f64>,
    segment: &[f64],
    taper: &[f64],
    input: &mut [f64],
    output: &mut [Complex],
) -> Result<()> {
    for (slot, (value, weight)) in input.iter_mut().zip(segment.iter().zip(taper)) {
        *slot = value * weight;
    }
    input[segment.len().min(taper.len())..].fill(0.0);
    thread_local! {
        static WORK: std::cell::RefCell<Vec<Complex>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    WORK.with_borrow_mut(|work| {
        let needed = forward.get_scratch_len();
        if work.len() < needed {
            work.resize(needed, Complex::default());
        }
        forward
            .process_with_scratch(input, output, &mut work[..needed])
            .map_err(|error| DspError::Kernel(format!("forward FFT failed: {error}")))
    })
}

/// Returns the sum of the squared even-order taper gains. `gains` holds each
/// taper's sum, in taper order.
#[must_use]
pub fn even_taper_energy(gains: &[f64]) -> f64 {
    gains.iter().step_by(2).map(|gain| gain * gain).sum()
}

/// Returns the least-squares amplitude of a sinusoid from the even-order tapers.
///
/// `values` holds one tapered transform per taper at one frequency. `gains`
/// holds each taper's sum, and `even_energy` is the result of [`even_taper_energy`].
#[must_use]
pub fn harmonic_amplitude(values: &[Complex], gains: &[f64], even_energy: f64) -> Complex {
    values
        .iter()
        .zip(gains)
        .step_by(2)
        .map(|(value, gain)| value * gain)
        .sum::<Complex>()
        / even_energy
}

/// Returns Thomson's F statistic on 2 and `2K - 2` degrees of freedom, and the
/// amplitude of [`harmonic_amplitude`].
///
/// A zero residual gives infinity with a nonzero amplitude and zero without one.
#[must_use]
pub fn harmonic_f(values: &[Complex], gains: &[f64], even_energy: f64) -> (f64, Complex) {
    let amplitude = harmonic_amplitude(values, gains, even_energy);
    let residual: f64 = values
        .iter()
        .enumerate()
        .map(|(order, value)| {
            if order.is_multiple_of(2) {
                (value - amplitude * gains[order]).norm_sqr()
            } else {
                value.norm_sqr()
            }
        })
        .sum();
    let explained = (values.len() as f64 - 1.0) * amplitude.norm_sqr() * even_energy;
    let statistic = if residual > 0.0 {
        explained / residual
    } else if explained > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    (statistic, amplitude)
}

/// Returns the F statistic exceeded with probability `p_value` when no sinusoid is present.
///
/// It is the `1 - p_value` quantile of the F distribution on 2 and `2K - 2`
/// degrees of freedom, where `K` is `taper_count`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the distribution is not defined, such as
/// for fewer than two tapers.
pub fn harmonic_f_threshold(taper_count: usize, p_value: f64) -> Result<f64> {
    let distribution = FisherSnedecor::new(2.0, 2.0 * taper_count as f64 - 2.0)
        .map_err(|error| invalid(format!("the F distribution is not defined: {error:?}")))?;
    Ok(distribution.inverse_cdf(1.0 - p_value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zero_residual_is_infinite_only_when_something_was_fitted() {
        let gains = [2.0, 0.0];
        let silent = [Complex::new(0.0, 0.0); 2];
        assert_eq!(harmonic_f(&silent, &gains, 4.0).0, 0.0);
        let exact = [Complex::new(2.0, 0.0), Complex::new(0.0, 0.0)];
        let (statistic, amplitude) = harmonic_f(&exact, &gains, 4.0);
        assert_eq!(statistic, f64::INFINITY);
        assert_eq!(amplitude, Complex::new(1.0, 0.0));
    }

    #[test]
    fn the_even_taper_energy_skips_the_odd_tapers() {
        assert_eq!(even_taper_energy(&[2.0, 5.0, 3.0]), 13.0);
    }
}
