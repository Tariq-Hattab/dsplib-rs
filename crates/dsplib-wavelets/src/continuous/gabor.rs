// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The Gabor wavelet.

use num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::Result;
use crate::{CwtWavelet, DspError, TimeFrequencyLimits};
use dsplib_core::invalid;

/// The Gabor wavelet: a complex sinusoid under a Gaussian. It is the Morlet wavelet without the
/// correction that makes its mean exactly zero.
///
/// # Definition
///
/// ```text
/// psi(t) = pi^(-1/4) exp(i w0 t) exp(-t^2 / 2)
/// ```
///
/// where:
///
/// * `t` is the time in units of the scale, without a unit.
/// * `w0` is [`omega0`](Self::omega0), the angular frequency of the sinusoid, in radians per
///   unit of `t`.
/// * `psi` is the wavelet. Its energy, the integral of `|psi|^2`, is 1.
///
/// The response of [`CwtWavelet`] is its Fourier transform over the peak, a Gaussian around `w0`:
///
/// ```text
/// R(w) = exp(-(w - w0)^2 / 2)
/// ```
///
/// where:
///
/// * `w` is the angular frequency, in radians per unit of `t`.
/// * `R` is the response, without a unit.
///
/// # The mean is not zero
///
/// The response at zero frequency is `exp(-w0^2 / 2)`: `3.7e-6` at `w0 = 5` and `1.5e-8` at
/// `w0 = 6`. So slow drifts leak into the coefficients, and the inverse transform
/// through the admissibility constant does not exist. The leak grows fast below `w0 = 5`.
/// [`WaveletFamily::AnalyticMorlet`](crate::WaveletFamily::AnalyticMorlet) has the correction.
///
/// # Special cases
///
/// * At exactly zero frequency this type writes a response of zero, which
///   the continuous wavelet transform plan requires. This removes the mean from the
///   padded signal. All other low frequencies keep the response above.
/// * The response extends to negative frequencies, especially at small `w0`, so
///   [`is_analytic`](CwtWavelet::is_analytic) is false. With
///   the normalization `PeakAmplitude` the peak gain
///   is then 1. At the peak, a real-valued sinusoid gives half its amplitude
///   when the negative-frequency response is negligible.
///
/// # Reference
///
/// Mallat (2009), "A Wavelet Tour of Signal Processing", 3rd edition, section 4.3.2, with a
/// Gaussian of unit variance.
///
/// # Examples
///
/// ```
/// use dsplib_wavelets::{CwtWavelet, Gabor};
///
/// assert_eq!(Gabor { omega0: 6.0 }.peak_angular_frequency()?, 6.0);
/// # Ok::<(), dsplib_wavelets::DspError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Gabor {
    /// Use a positive, finite angular frequency in radians per unit of wavelet time.
    pub omega0: f64,
}

impl CwtWavelet for Gabor {
    fn name(&self) -> &'static str {
        "gabor"
    }

    fn is_analytic(&self) -> bool {
        false
    }

    fn peak_angular_frequency(&self) -> Result<f64> {
        if self.omega0.is_finite() && self.omega0 > 0.0 {
            Ok(self.omega0)
        } else {
            Err(invalid("Gabor omega0 must be positive and finite"))
        }
    }

    fn validate(&self, _limits: &TimeFrequencyLimits) -> Result<()> {
        self.peak_angular_frequency().map(|_| ())
    }

    fn fill_analysis_response(
        &self,
        angular_frequencies: &[f64],
        response: &mut [Complex<f64>],
    ) -> Result<()> {
        let peak = self.peak_angular_frequency()?;
        if response.len() != angular_frequencies.len() {
            return Err(invalid(
                "wavelet response and angular-frequency lengths differ",
            ));
        }
        for (slot, &omega) in response.iter_mut().zip(angular_frequencies) {
            if !omega.is_finite() {
                return Err(DspError::NonFinite("scaled wavelet frequency"));
            }
            let magnitude = if omega == 0.0 {
                0.0
            } else {
                (-0.5 * (omega - peak).powi(2)).exp()
            };
            *slot = Complex::new(magnitude, 0.0);
        }
        Ok(())
    }
}
