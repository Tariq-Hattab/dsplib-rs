// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Discrete prolate spheroidal sequence (DPSS) tapers stretched from a shorter length.
//! They match nitime's `dpss_windows`.

use realfft::RealFftPlanner;

use super::concentration::concentrations;
use super::sequences::dpss_sampled;
use super::tapers::Dpss;
use crate::{DspError, Result, Sampling};
use dsplib_core::invalid;
use dsplib_interpolate::{Interp1dKind, interp1d};

/// Computes the Slepian tapers of `interp_from` samples and stretches them to
/// `length` by linear interpolation, with unit energy.
///
/// Matches nitime's `dpss_windows` with `interp_from`. `dpss_interpolated_with` takes other kinds.
///
/// # Signs and concentrations
///
/// A taper of even order has a positive sum. One of odd order has a positive
/// sum before the largest magnitude of its first half. The concentrations are
/// those of the stretched tapers.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `interp_from` exceeds `length` or the array size overflows.
/// Also returns the errors of [`dpss_sampled`] for `interp_from` samples.
pub fn dpss_interpolated(
    length: usize,
    time_bandwidth: f64,
    count: usize,
    interp_from: usize,
) -> Result<Dpss> {
    if interp_from > length {
        return Err(invalid(format!(
            "interp_from ({interp_from}) must not exceed the taper length ({length})"
        )));
    }
    let base = dpss_sampled(interp_from, time_bandwidth, count, Sampling::Symmetric)?;
    let step = (interp_from as f64 - 1.0) / length as f64;
    let mut values = Vec::with_capacity(super::checked_samples(length, count)?);
    for (order, taper) in base.tapers().enumerate() {
        let mut stretched: Vec<f64> = (0..length)
            .map(|index| {
                let position = index as f64 * step;
                let low = (position.floor() as usize).min(interp_from - 2);
                let slope = taper[low + 1] - taper[low];
                slope * (position - low as f64) + taper[low]
            })
            .collect();
        let norm = stretched
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        stretched.iter_mut().for_each(|value| *value /= norm);
        // Even orders sum positive. Odd orders sum positive before the largest
        // magnitude of their first half.
        let negative = if order.is_multiple_of(2) {
            stretched.iter().sum::<f64>() < 0.0
        } else {
            let mut peak = 0;
            for (index, value) in stretched[..length / 2].iter().enumerate() {
                if value.abs() > stretched[peak].abs() {
                    peak = index;
                }
            }
            stretched[..peak].iter().sum::<f64>() < 0.0
        };
        if negative {
            stretched.iter_mut().for_each(|value| *value = -*value);
        }
        values.extend(stretched);
    }
    let half_bandwidth = time_bandwidth / length as f64;
    let concentrations = concentrations(&values, length, half_bandwidth)?;
    Ok(Dpss {
        length,
        time_bandwidth,
        half_bandwidth,
        sampling: Sampling::Symmetric,
        concentrations,
        values,
    })
}

/// The tapers and concentrations of [`dpss_interpolated_with`].
#[derive(Debug, Clone, PartialEq)]
pub struct InterpolatedTapers {
    /// Samples per taper.
    pub length: usize,
    /// `count * length` values, taper after taper, each of unit energy.
    pub tapers: Vec<f64>,
    /// The fraction of each taper's energy inside the band.
    pub concentrations: Vec<f64>,
}

/// Stretches the Slepian tapers of `interp_from` samples to `length` by interpolation of `kind`.
///
/// Tapers have unit energy and the signs of [`dpss_interpolated`](crate::dpss_interpolated).
/// Matches nitime's `dpss_windows` with `interp_from` and `interp_kind`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `interp_from` exceeds `length` or the array size overflows.
/// Also returns the errors of [`dpss_sampled`] for `interp_from` samples and of [`interp1d`].
/// An FFT failure gives [`DspError::Kernel`].
pub fn dpss_interpolated_with(
    length: usize,
    time_bandwidth: f64,
    count: usize,
    interp_from: usize,
    kind: Interp1dKind,
) -> Result<InterpolatedTapers> {
    if interp_from > length {
        return Err(invalid(format!(
            "interp_from ({interp_from}) must not exceed the taper length ({length})"
        )));
    }
    let base = dpss_sampled(interp_from, time_bandwidth, count, Sampling::Symmetric)?;
    let samples = super::checked_samples(length, count)?;
    // The grid starts at zero and stops one step before the last sample.
    let step = (interp_from as f64 - 1.0) / length as f64;
    let positions: Vec<f64> = (0..length).map(|index| index as f64 * step).collect();
    let mut tapers = Vec::with_capacity(samples);
    for (order, taper) in base.tapers().enumerate() {
        let mut stretched = interp1d(taper, &positions, kind)?;
        let norm = stretched
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        stretched.iter_mut().for_each(|value| *value /= norm);
        // Even orders sum positive. Odd orders sum positive before the largest
        // magnitude of their first half.
        let negative = if order.is_multiple_of(2) {
            stretched.iter().sum::<f64>() < 0.0
        } else {
            let mut peak = 0;
            for (index, value) in stretched[..length / 2].iter().enumerate() {
                if value.abs() > stretched[peak].abs() {
                    peak = index;
                }
            }
            stretched[..peak].iter().sum::<f64>() < 0.0
        };
        if negative {
            stretched.iter_mut().for_each(|value| *value = -*value);
        }
        tapers.extend(stretched);
    }
    let concentrations = interp_concentrations(&tapers, length, time_bandwidth / length as f64)?;
    Ok(InterpolatedTapers {
        length,
        tapers,
        concentrations,
    })
}

/// The fraction of each taper's energy inside the band: its autocorrelation
/// against the sinc kernel of the band (Percival and Walden 1993, page 390).
fn interp_concentrations(tapers: &[f64], length: usize, half_bandwidth: f64) -> Result<Vec<f64>> {
    let padded = (2 * length - 1).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(padded);
    let inverse = planner.plan_fft_inverse(padded);
    let mut buffer = forward.make_input_vec();
    let mut spectrum = forward.make_output_vec();
    let failed = |error: realfft::FftError| DspError::Kernel(error.to_string());
    let kernel: Vec<f64> = (0..length)
        .map(|lag| {
            if lag == 0 {
                2.0 * half_bandwidth
            } else {
                let argument = std::f64::consts::PI * 2.0 * half_bandwidth * lag as f64;
                4.0 * half_bandwidth * argument.sin() / argument
            }
        })
        .collect();
    tapers
        .chunks_exact(length)
        .map(|taper| {
            buffer[..length].copy_from_slice(taper);
            buffer[length..].fill(0.0);
            forward
                .process(&mut buffer, &mut spectrum)
                .map_err(failed)?;
            for bin in &mut spectrum {
                *bin = num_complex::Complex::new(bin.norm_sqr(), 0.0);
            }
            inverse
                .process(&mut spectrum, &mut buffer)
                .map_err(failed)?;
            Ok(buffer[..length]
                .iter()
                .zip(&kernel)
                .map(|(correlation, weight)| correlation / padded as f64 * weight)
                .sum())
        })
        .collect()
}
