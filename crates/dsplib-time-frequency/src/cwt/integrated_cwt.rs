// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Continuous wavelet transform by convolution with the integrated, resampled wavelet.
//! Follows PyWavelets' `cwt`.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::{DspError, Result};
use dsplib_core::invalid;
use dsplib_wavelets::SampledWavelet;

type C = Complex<f64>;

/// How [`integrated_cwt`] convolves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CwtConvolution {
    /// Direct convolution, the default.
    #[default]
    Direct,
    /// Convolution through the fast Fourier transform (FFT). Equal up to rounding.
    Fft,
}

/// The coefficients and frequencies of [`integrated_cwt`].
#[derive(Debug, Clone, PartialEq)]
pub struct IntegratedCwt {
    /// One row per scale, each as long as the data.
    pub coefficients: Vec<C>,
    /// The frequency of each scale, in cycles per unit of `sampling_period`.
    pub frequencies: Vec<f64>,
}

/// Computes the continuous wavelet transform of `data` at each scale, by convolution with
/// the integrated, resampled wavelet.
///
/// Matches PyWavelets' `cwt`, whose default `precision` is 12 and `sampling_period` is 1.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `data` is empty, when a scale is not
/// positive or is too small for the wavelet and `precision`, or on the errors of
/// [`SampledWavelet::sampled_values`]. Returns [`DspError::NonFinite`] when `data` holds a
/// NaN or infinite value.
pub fn integrated_cwt(
    data: &[f64],
    scales: &[f64],
    wavelet: SampledWavelet,
    sampling_period: f64,
    method: CwtConvolution,
    precision: u32,
) -> Result<IntegratedCwt> {
    if data.is_empty() {
        return Err(invalid("a signal needs at least one sample"));
    }
    if data.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("wavelet transform input"));
    }
    if scales.iter().any(|scale| scale.is_nan() || *scale <= 0.0) {
        return Err(invalid("every scale must be positive"));
    }
    let (psi, x) = wavelet.sampled_values(precision)?;
    let step = x[1] - x[0];
    let mut running = Complex::new(0.0, 0.0);
    let int_psi: Vec<C> = psi
        .iter()
        .map(|value| {
            running += *value;
            (running * step).conj()
        })
        .collect();
    let n = data.len();
    let span = x[x.len() - 1] - x[0];
    let mut coefficients = Vec::with_capacity(scales.len() * n);
    let mut planner = FftPlanner::<f64>::new();
    for &scale in scales {
        let count = (scale * span + 1.0).ceil() as usize;
        let mut kernel: Vec<C> = (0..count)
            .map(|index| (index as f64 / (scale * step)) as usize)
            .filter(|j| *j < int_psi.len())
            .map(|j| int_psi[j])
            .collect();
        kernel.reverse();
        let full = n + kernel.len() - 1;
        if full < n + 1 {
            return Err(invalid(format!(
                "scale {scale} is too small for this wavelet and precision"
            )));
        }
        let conv: Vec<C> = match method {
            CwtConvolution::Direct => (0..full)
                .map(|k| {
                    let low = (k + 1).saturating_sub(kernel.len());
                    let high = k.min(n - 1);
                    let mut sum = Complex::new(0.0, 0.0);
                    for j in low..=high {
                        sum += kernel[k - j] * data[j];
                    }
                    sum
                })
                .collect(),
            CwtConvolution::Fft => {
                let size = full.next_power_of_two();
                let forward = planner.plan_fft_forward(size);
                let inverse = planner.plan_fft_inverse(size);
                let mut a = vec![Complex::new(0.0, 0.0); size];
                let mut b = vec![Complex::new(0.0, 0.0); size];
                for (slot, value) in a.iter_mut().zip(data) {
                    slot.re = *value;
                }
                b[..kernel.len()].copy_from_slice(&kernel);
                forward.process(&mut a);
                forward.process(&mut b);
                for (slot, other) in a.iter_mut().zip(&b) {
                    *slot *= *other;
                }
                inverse.process(&mut a);
                a.truncate(full);
                a.iter_mut().for_each(|value| *value /= size as f64);
                a
            }
        };
        // The difference has `full - 1` values. Trim it to the length of the data.
        let trim = (full - 1 - n) as f64 / 2.0;
        let start = trim.floor() as usize;
        let gain = -scale.sqrt();
        coefficients.extend((start..start + n).map(|index| {
            let difference = conv[index + 1] - conv[index];
            if wavelet.is_complex() {
                difference * gain
            } else {
                Complex::new(difference.re * gain, 0.0)
            }
        }));
    }
    let central = wavelet.central_frequency(precision)?;
    Ok(IntegratedCwt {
        coefficients,
        frequencies: scales
            .iter()
            .map(|scale| central / scale / sampling_period)
            .collect(),
    })
}
