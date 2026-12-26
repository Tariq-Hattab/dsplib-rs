// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The share of a taper's energy inside its band.

use realfft::RealFftPlanner;

use crate::{DspError, Result};

/// The fraction of each taper's energy inside the band.
///
/// It is the quadratic form of the sinc kernel, computed over lags as the dot
/// product of the taper's autocorrelation and the kernel's first row.
pub(super) fn concentrations(
    values: &[f64],
    length: usize,
    half_bandwidth: f64,
) -> Result<Vec<f64>> {
    let padded = (2 * length - 1).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(padded);
    let inverse = planner.plan_fft_inverse(padded);
    let mut buffer = forward.make_input_vec();
    let mut spectrum = forward.make_output_vec();
    let mut forward_work = forward.make_scratch_vec();
    let mut inverse_work = inverse.make_scratch_vec();

    // The kernel's first row, with W the half-bandwidth: 2W at lag zero and 4W
    // times a sinc at every other lag. A nonzero lag stands for a pair of samples.
    let kernel: Vec<f64> = (0..length)
        .map(|lag| {
            if lag == 0 {
                2.0 * half_bandwidth
            } else {
                let argument = 2.0 * half_bandwidth * lag as f64;
                4.0 * half_bandwidth * (std::f64::consts::PI * argument).sin()
                    / (std::f64::consts::PI * argument)
            }
        })
        .collect();

    let scale = 1.0 / padded as f64;
    values
        .chunks_exact(length)
        .map(|taper| {
            buffer[..length].copy_from_slice(taper);
            buffer[length..].fill(0.0);
            forward
                .process_with_scratch(&mut buffer, &mut spectrum, &mut forward_work)
                .map_err(|error| DspError::Kernel(format!("forward FFT failed: {error}")))?;
            for bin in &mut spectrum {
                *bin = rustfft::num_complex::Complex::new(bin.norm_sqr(), 0.0);
            }
            inverse
                .process_with_scratch(&mut spectrum, &mut buffer, &mut inverse_work)
                .map_err(|error| DspError::Kernel(format!("inverse FFT failed: {error}")))?;
            let concentration: f64 = buffer[..length]
                .iter()
                .zip(&kernel)
                .map(|(correlation, weight)| correlation * scale * weight)
                .sum();
            if !concentration.is_finite() {
                return Err(DspError::NonFinite("Slepian concentration"));
            }
            Ok(concentration)
        })
        .collect()
}
