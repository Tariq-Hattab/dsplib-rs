// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The wavelets given by their frequency response.

use num_complex::Complex;
use serde::{Deserialize, Serialize};

use dsplib_core::execution::{bytes, check_array_bytes};
use dsplib_core::invalid;

use super::{
    CwtWavelet, TimeFrequencyLimits, b_spline, bump, gaussian_derivative, morlet, morse, paul,
    shannon,
};
use crate::{DspError, Result};

/// The built-in wavelet families. Each takes all its parameters from the caller.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "family", rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum WaveletFamily {
    /// One-sided Morlet, corrected to an exactly zero response at zero frequency.
    AnalyticMorlet {
        /// The carrier angular frequency of the unscaled wavelet must be positive and finite.
        omega0: f64,
    },
    /// The first (`k = 0`) generalized Morse wavelet.
    GeneralizedMorse {
        /// The Morse shape parameter `beta` must be positive and finite.
        beta: f64,
        /// The Morse shape parameter `gamma` must be positive and finite.
        gamma: f64,
    },
    /// The generalized Morse wavelet with `beta = order` and `gamma = 1`.
    Paul {
        /// The Paul order, in `1..=max_wavelet_order`.
        order: usize,
    },
    /// Two-sided derivative of `exp(-t²/2)`. The response has the phase
    /// `-(i sign(omega))^order`.
    GaussianDerivative {
        /// The derivative order, in `1..=max_wavelet_order`.
        order: usize,
    },
    /// The response magnitude of the Gaussian derivative, at positive frequencies only.
    AnalyticGaussianDerivative {
        /// The derivative order, in `1..=max_wavelet_order`.
        order: usize,
    },
    /// The Gaussian derivative of order 2.
    MexicanHat,
    /// Compact smooth response from `omega0 - bandwidth` to `omega0 + bandwidth`.
    Bump {
        /// Center angular frequency of the mother wavelet. Positive and above
        /// `bandwidth`.
        omega0: f64,
        /// Half-width of the support in angular frequency. Positive.
        bandwidth: f64,
    },
    /// Flat one-sided response of total angular-frequency width `bandwidth`.
    /// The gain is one half at each cutoff and within the rounding error of the dilation around it.
    Shannon {
        /// Center angular frequency of the mother wavelet. Positive and above
        /// `bandwidth / 2`.
        omega0: f64,
        /// Total width of the response in angular frequency. Positive.
        bandwidth: f64,
    },
    /// Centered cardinal B-spline response of total width `bandwidth`.
    FrequencyBSpline {
        /// The B-spline order, in `1..=max_wavelet_order`.
        order: usize,
        /// Center angular frequency of the mother wavelet. Positive and above
        /// `bandwidth / 2`.
        omega0: f64,
        /// Total width of the support in angular frequency. Positive.
        bandwidth: f64,
    },
}

/// Checks that `value` is positive and finite.
pub(crate) fn positive(value: f64, name: &str) -> Result<()> {
    if !(value.is_finite() && value > 0.0) {
        return Err(invalid(format!("{name} must be positive and finite")));
    }
    Ok(())
}

impl CwtWavelet for WaveletFamily {
    fn name(&self) -> &'static str {
        match self {
            Self::AnalyticMorlet { .. } => "analytic_morlet",
            Self::GeneralizedMorse { .. } => "generalized_morse",
            Self::Paul { .. } => "paul",
            Self::GaussianDerivative { .. } => "gaussian_derivative",
            Self::AnalyticGaussianDerivative { .. } => "analytic_gaussian_derivative",
            Self::MexicanHat => "mexican_hat",
            Self::Bump { .. } => "bump",
            Self::Shannon { .. } => "shannon",
            Self::FrequencyBSpline { .. } => "frequency_b_spline",
        }
    }

    fn is_analytic(&self) -> bool {
        !matches!(self, Self::GaussianDerivative { .. } | Self::MexicanHat)
    }

    fn validate(&self, limits: &TimeFrequencyLimits) -> Result<()> {
        match *self {
            Self::AnalyticMorlet { omega0 } => positive(omega0, "Morlet omega0")?,
            Self::GeneralizedMorse { beta, gamma } => {
                positive(beta, "Morse beta")?;
                positive(gamma, "Morse gamma")?;
            }
            Self::Bump { omega0, bandwidth }
            | Self::Shannon { omega0, bandwidth }
            | Self::FrequencyBSpline {
                omega0, bandwidth, ..
            } => {
                positive(omega0, "wavelet omega0")?;
                positive(bandwidth, "wavelet bandwidth")?;
                let half_width = if matches!(self, Self::Bump { .. }) {
                    bandwidth
                } else {
                    bandwidth / 2.0
                };
                if omega0 <= half_width {
                    return Err(invalid(
                        "a compact wavelet response must stay above zero frequency",
                    ));
                }
                if !(omega0 + half_width).is_finite()
                    || omega0 + half_width == omega0
                    || omega0 - half_width == omega0
                {
                    return Err(invalid(
                        "compact wavelet support is not representable in float64",
                    ));
                }
            }
            _ => {}
        }
        let order = match *self {
            Self::Paul { order }
            | Self::GaussianDerivative { order }
            | Self::AnalyticGaussianDerivative { order }
            | Self::FrequencyBSpline { order, .. } => Some(order),
            Self::MexicanHat => Some(2),
            _ => None,
        };
        if order.is_some_and(|n| n == 0 || n > limits.max_wavelet_order) {
            return Err(invalid(
                "wavelet order exceeds the caller's positive order limit",
            ));
        }
        if let Self::FrequencyBSpline { order, .. } = self {
            check_array_bytes(
                *order,
                8,
                limits.max_buffer_bytes,
                "frequency B-spline workspace",
            )?;
        }
        positive(
            self.peak_angular_frequency()?,
            "wavelet peak angular frequency",
        )
    }

    fn peak_angular_frequency(&self) -> Result<f64> {
        let peak = match *self {
            Self::AnalyticMorlet { omega0 } => morlet::analytic_peak(omega0)?,
            Self::GeneralizedMorse { beta, gamma } => morse::peak(beta, gamma),
            Self::Paul { order } => order as f64,
            Self::GaussianDerivative { order } | Self::AnalyticGaussianDerivative { order } => {
                (order as f64).sqrt()
            }
            Self::MexicanHat => 2.0_f64.sqrt(),
            Self::Bump { omega0, .. }
            | Self::Shannon { omega0, .. }
            | Self::FrequencyBSpline { omega0, .. } => omega0,
        };
        positive(peak, "wavelet peak angular frequency")?;
        Ok(peak)
    }

    fn fill_analysis_response(&self, omegas: &[f64], response: &mut [Complex<f64>]) -> Result<()> {
        if response.len() != omegas.len() {
            return Err(invalid(
                "wavelet response and angular-frequency lengths differ",
            ));
        }
        let peak = self.peak_angular_frequency()?;
        if matches!(self, Self::FrequencyBSpline { order: 0, .. }) {
            return Err(invalid("frequency B-spline order must be positive"));
        }
        let mut spline_work = match self {
            Self::FrequencyBSpline { order, .. } => {
                bytes(*order, 8)?;
                vec![0.0; *order]
            }
            _ => Vec::new(),
        };
        let spline_peak = match self {
            Self::FrequencyBSpline { order, .. } => {
                b_spline::cardinal_spline(*order, *order as f64 / 2.0, &mut spline_work)
            }
            _ => 1.0,
        };
        for (slot, &omega) in response.iter_mut().zip(omegas) {
            if !omega.is_finite() {
                return Err(invalid("scaled wavelet frequency is non-finite"));
            }
            if omega == 0.0 || (self.is_analytic() && omega < 0.0) {
                *slot = Complex::new(0.0, 0.0);
                continue;
            }
            let ratio = omega.abs() / peak;
            let (magnitude, phase) = match *self {
                Self::AnalyticMorlet { omega0 } => (
                    morlet::analytic_response(omega, omega0, peak),
                    Complex::new(1.0, 0.0),
                ),
                Self::GeneralizedMorse { beta, gamma } => (
                    morse::morse_shape(ratio, beta, gamma),
                    Complex::new(1.0, 0.0),
                ),
                Self::Paul { order } => (paul::response(ratio, order), Complex::new(1.0, 0.0)),
                Self::AnalyticGaussianDerivative { order } => (
                    gaussian_derivative::response(ratio, order as f64),
                    Complex::new(1.0, 0.0),
                ),
                Self::GaussianDerivative { order } => (
                    gaussian_derivative::response(ratio, order as f64),
                    gaussian_derivative::phase(omega, order),
                ),
                Self::MexicanHat => (
                    gaussian_derivative::response(ratio, 2.0),
                    Complex::new(1.0, 0.0),
                ),
                Self::Bump { omega0, bandwidth } => (
                    bump::response(omega, omega0, bandwidth),
                    Complex::new(1.0, 0.0),
                ),
                Self::Shannon { omega0, bandwidth } => (
                    shannon::box_response(omega, omega0, bandwidth),
                    Complex::new(1.0, 0.0),
                ),
                Self::FrequencyBSpline {
                    order,
                    omega0,
                    bandwidth,
                } => {
                    let spline = (order, omega0, bandwidth);
                    let magnitude =
                        b_spline::response(omega, spline, spline_peak, &mut spline_work);
                    (magnitude, Complex::new(1.0, 0.0))
                }
            };
            *slot = phase * magnitude;
            if !(slot.re.is_finite() && slot.im.is_finite()) {
                return Err(DspError::NonFinite("wavelet response"));
            }
        }
        Ok(())
    }
}
