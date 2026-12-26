// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The wavelets given by their values in time, as PyWavelets samples them.

use num_complex::Complex;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};

use dsplib_core::invalid;

use super::{b_spline, gaussian_derivative, morlet, shannon};
use crate::Result;

type C = Complex<f64>;

/// A continuous wavelet given by its values in time. The description of each variant starts with
/// its PyWavelets name.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "wavelet", rename_all = "snake_case", deny_unknown_fields)]
pub enum SampledWavelet {
    /// `morl`: `exp(-x^2 / 2) cos(5 x)` on `[-8, 8]`. Its imaginary part is zero.
    Morlet,
    /// `mexh`: the Mexican hat on `[-8, 8]`. Its imaginary part is zero.
    MexicanHat,
    /// `cmorB-C`: the complex Morlet wavelet on `[-8, 8]`.
    ComplexMorlet {
        /// Bandwidth `B`.
        bandwidth: f64,
        /// Center frequency `C`.
        center: f64,
    },
    /// `shanB-C`: the Shannon wavelet on `[-20, 20]`.
    Shannon {
        /// Bandwidth `B`.
        bandwidth: f64,
        /// Center frequency `C`.
        center: f64,
    },
    /// `fbspM-B-C`: the frequency B-spline wavelet on `[-20, 20]`.
    FrequencyBSpline {
        /// Spline order `M`, at least 1.
        order: u32,
        /// Bandwidth `B`.
        bandwidth: f64,
        /// Center frequency `C`.
        center: f64,
    },
    /// `gausN`: the derivative of order `N` of a Gaussian on `[-5, 5]`. Its
    /// imaginary part is zero.
    GaussianDerivative {
        /// Derivative order `N`, from 1 to 8.
        order: u32,
    },
    /// `cgauN`: the derivative of order `N` of a complex Gaussian on `[-5, 5]`.
    ComplexGaussianDerivative {
        /// Derivative order `N`, from 1 to 8.
        order: u32,
    },
}

impl SampledWavelet {
    /// Returns whether the wavelet is complex.
    #[must_use]
    pub fn is_complex(self) -> bool {
        !matches!(
            self,
            Self::Morlet | Self::MexicanHat | Self::GaussianDerivative { .. }
        )
    }

    fn bounds(self) -> (f64, f64) {
        match self {
            Self::Morlet | Self::MexicanHat | Self::ComplexMorlet { .. } => (-8.0, 8.0),
            Self::Shannon { .. } | Self::FrequencyBSpline { .. } => (-20.0, 20.0),
            Self::GaussianDerivative { .. } | Self::ComplexGaussianDerivative { .. } => (-5.0, 5.0),
        }
    }

    /// Round the parameters to single precision to match how PyWavelets stores them.
    fn stored(self) -> Self {
        let single = |value: f64| f64::from(value as f32);
        match self {
            Self::Morlet
            | Self::MexicanHat
            | Self::GaussianDerivative { .. }
            | Self::ComplexGaussianDerivative { .. } => self,
            Self::ComplexMorlet { bandwidth, center } => Self::ComplexMorlet {
                bandwidth: single(bandwidth),
                center: single(center),
            },
            Self::Shannon { bandwidth, center } => Self::Shannon {
                bandwidth: single(bandwidth),
                center: single(center),
            },
            Self::FrequencyBSpline {
                order,
                bandwidth,
                center,
            } => Self::FrequencyBSpline {
                order,
                bandwidth: single(bandwidth),
                center: single(center),
            },
        }
    }

    fn value(self, x: f64) -> C {
        match self {
            Self::Morlet => Complex::new(morlet::real_value(x), 0.0),
            Self::MexicanHat => Complex::new(gaussian_derivative::mexican_hat(x), 0.0),
            Self::ComplexMorlet { bandwidth, center } => {
                morlet::complex_value(x, bandwidth, center)
            }
            Self::Shannon { bandwidth, center } => shannon::value(x, bandwidth, center),
            Self::FrequencyBSpline {
                order,
                bandwidth,
                center,
            } => b_spline::value(x, order, bandwidth, center),
            Self::GaussianDerivative { order } => {
                Complex::new(gaussian_derivative::gaussian_derivative(x, order), 0.0)
            }
            Self::ComplexGaussianDerivative { order } => {
                gaussian_derivative::complex_gaussian_derivative(x, order)
            }
        }
    }

    /// Samples the wavelet on `2^precision` points and returns the values and the grid.
    /// Matches PyWavelets' `wavefun`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when a parameter is not positive and
    /// finite, when a Gaussian order is outside 1 to 8, or when `precision`
    /// is below 1 or above 24.
    pub fn sampled_values(self, precision: u32) -> Result<(Vec<C>, Vec<f64>)> {
        let parameters_ok = match self {
            Self::Morlet | Self::MexicanHat => true,
            Self::GaussianDerivative { order } | Self::ComplexGaussianDerivative { order } => {
                (1..=8).contains(&order)
            }
            Self::ComplexMorlet { bandwidth, center } | Self::Shannon { bandwidth, center } => {
                bandwidth.is_finite() && bandwidth > 0.0 && center.is_finite() && center > 0.0
            }
            Self::FrequencyBSpline {
                order,
                bandwidth,
                center,
            } => {
                order >= 1
                    && bandwidth.is_finite()
                    && bandwidth > 0.0
                    && center.is_finite()
                    && center > 0.0
            }
        };
        if !parameters_ok {
            return Err(invalid(
                "a wavelet's bandwidth and center frequency must be positive and finite, and a \
                 Gaussian order from 1 to 8",
            ));
        }
        if !(1..=24).contains(&precision) {
            return Err(invalid("a wavelet precision must be from 1 to 24"));
        }
        let (low, high) = self.bounds();
        let count = 1_usize << precision;
        let step = (high - low) / (count - 1) as f64;
        let x: Vec<f64> = (0..count)
            .map(|index| {
                if index == count - 1 {
                    high
                } else {
                    low + index as f64 * step
                }
            })
            .collect();
        let stored = self.stored();
        Ok((x.iter().map(|x| stored.value(*x)).collect(), x))
    }

    /// Returns the frequency of the largest spectral magnitude of the sampled wavelet, in
    /// cycles per unit of its grid. Matches PyWavelets' `central_frequency`.
    ///
    /// # Errors
    ///
    /// The errors of [`SampledWavelet::sampled_values`].
    pub fn central_frequency(self, precision: u32) -> Result<f64> {
        let (mut psi, x) = self.sampled_values(precision)?;
        let count = psi.len();
        let domain = x[count - 1] - x[0];
        FftPlanner::<f64>::new()
            .plan_fft_forward(count)
            .process(&mut psi);
        let mut best = 1;
        for index in 2..count {
            if psi[index].norm() > psi[best].norm() {
                best = index;
            }
        }
        let mut index = best + 1;
        if index as f64 > count as f64 / 2.0 {
            index = count - index + 2;
        }
        Ok(1.0 / (domain / (index - 1) as f64))
    }
}
