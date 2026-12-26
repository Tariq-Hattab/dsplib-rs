// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2017 Voytek Lab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND Apache-2.0

//! The background and the Gaussian peaks as functions of frequency.
//! Follows Donoghue et al. (2020), Nature Neuroscience 23, 1655. Ported to Rust
//! and modified from FOOOF 1.1.1, Copyright 2017 Voytek Lab (Apache-2.0).

use crate::Result;
use crate::fooof::options::AperiodicMode;
use dsplib_core::invalid;

/// Returns the value of one Gaussian at `frequency`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when `std`
/// is not positive and finite.
pub fn gaussian(frequency: f64, center: f64, height: f64, std: f64) -> Result<f64> {
    if !(std.is_finite() && std > 0.0) {
        return Err(invalid(
            "a Gaussian's standard deviation must be positive and finite",
        ));
    }
    Ok(gaussian_at(frequency, center, height, std))
}

/// [`gaussian`] for a fit's own peaks, whose bounds keep `std` positive.
pub(crate) fn gaussian_at(frequency: f64, center: f64, height: f64, std: f64) -> f64 {
    let offset = frequency - center;
    height * (-(offset * offset) / (2.0 * std * std)).exp()
}

pub(crate) fn gaussians_at(frequency: f64, params: &[f64]) -> f64 {
    params
        .as_chunks::<3>()
        .0
        .iter()
        .map(|peak| gaussian_at(frequency, peak[0], peak[1], peak[2]))
        .sum()
}

/// Returns the aperiodic background at `frequency`, in `log10` power.
///
/// `params` is `[offset, exponent]` or, for [`AperiodicMode::Knee`],
/// `[offset, knee, exponent]`, as [`crate::SpectralParamFit::aperiodic`] holds them.
///
/// # Method
///
/// The knee bends the low-frequency end of the spectrum (Donoghue et al., 2020, Eq. 3).
///
/// ```text
/// L(f) = b - log10(k + f^x)
/// ```
///
/// where:
///
/// - `f` is the frequency in hertz.
/// - `L` and the offset `b` use the base-10 logarithm of the input power.
/// - `x` is the dimensionless exponent.
/// - `k` has the units of `f^x`. Fixed mode sets it to zero.
///
/// In fixed mode, use positive frequencies. In knee mode, the logarithm needs
/// a positive argument. Outside this domain the result can be infinite or NaN.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when
/// `params` has the wrong length for `mode`.
pub fn aperiodic_value(frequency: f64, params: &[f64], mode: AperiodicMode) -> Result<f64> {
    let expected = match mode {
        AperiodicMode::Fixed => 2,
        AperiodicMode::Knee => 3,
    };
    if params.len() != expected {
        return Err(invalid(format!(
            "the {mode:?} aperiodic model takes {expected} parameters, not {}",
            params.len()
        )));
    }
    Ok(aperiodic_at(frequency, params, mode))
}

/// [`aperiodic_value`] for parameters that already have the length `mode` needs.
pub(crate) fn aperiodic_at(frequency: f64, params: &[f64], mode: AperiodicMode) -> f64 {
    match mode {
        AperiodicMode::Fixed => params[0] - params[1] * frequency.log10(),
        AperiodicMode::Knee => params[0] - (params[1] + frequency.powf(params[2])).log10(),
    }
}
