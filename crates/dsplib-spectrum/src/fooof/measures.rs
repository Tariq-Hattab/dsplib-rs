// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2017 Voytek Lab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND Apache-2.0

//! Peak lookup, model error, knee frequency and peak widths. Ported to Rust
//! and modified from FOOOF 1.1.1, Copyright 2017 Voytek Lab (Apache-2.0).

use crate::Result;
use crate::fooof::results::PeakParams;
use dsplib_core::invalid;

/// The peak parameter that a threshold of [`peaks_in_band`] applies to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PeakThreshold {
    /// Keep peaks whose height is above the value, in `log10` power.
    Power(f64),
    /// Keep peaks whose bandwidth is above the value, in hertz.
    Bandwidth(f64),
}

/// Returns the highest peak, the first one on a tie. Matches FOOOF's
/// `get_highest_peak`.
#[must_use]
pub fn highest_peak(peaks: &[PeakParams]) -> Option<PeakParams> {
    let mut best: Option<PeakParams> = None;
    for peak in peaks {
        if best.is_none_or(|held| peak.height > held.height) {
            best = Some(*peak);
        }
    }
    best
}

/// Returns the peaks whose center lies in `band`, both ends included.
///
/// With `select_highest`, only the highest of several peaks remains. A threshold of zero is not
/// applied. Matches FOOOF's `get_band_peak`, which returns NaN where this result is empty.
#[must_use]
pub fn peaks_in_band(
    peaks: &[PeakParams],
    band: (f64, f64),
    select_highest: bool,
    threshold: Option<PeakThreshold>,
) -> Vec<PeakParams> {
    let mut in_band: Vec<PeakParams> = peaks
        .iter()
        .filter(|peak| peak.center_hz >= band.0 && peak.center_hz <= band.1)
        .copied()
        .collect();
    let found = in_band.len();
    match threshold {
        Some(PeakThreshold::Power(level)) if level != 0.0 => {
            in_band.retain(|peak| peak.height > level);
        }
        Some(PeakThreshold::Bandwidth(level)) if level != 0.0 => {
            in_band.retain(|peak| peak.bandwidth_hz > level);
        }
        _ => {}
    }
    if found > 1 && select_highest {
        in_band = highest_peak(&in_band).into_iter().collect();
    }
    in_band
}

/// Returns the absolute difference at each frequency. Matches FOOOF's
/// `compute_pointwise_error`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the lengths differ.
pub fn pointwise_error(model: &[f64], data: &[f64]) -> Result<Vec<f64>> {
    if model.len() != data.len() {
        return Err(invalid("the model and the data differ in length"));
    }
    Ok(model.iter().zip(data).map(|(a, b)| (a - b).abs()).collect())
}

/// Returns the knee frequency, `knee^(1 / exponent)`. Matches FOOOF's
/// `compute_knee_frequency`.
#[must_use]
pub fn knee_frequency(knee: f64, exponent: f64) -> f64 {
    knee.powf(1.0 / exponent)
}

/// Returns the time constant `1 / (2 pi knee)` of the knee frequency `knee`.
/// Matches FOOOF's `compute_time_constant`.
#[must_use]
pub fn time_constant_from_knee(knee: f64) -> f64 {
    1.0 / (2.0 * std::f64::consts::PI * knee)
}

/// Returns the full width at half maximum of a Gaussian with standard deviation
/// `std`. Matches FOOOF's `compute_fwhm`.
#[must_use]
pub fn gaussian_fwhm_from_std(std: f64) -> f64 {
    2.0 * (2.0 * 2.0_f64.ln()).sqrt() * std
}

/// Returns the standard deviation of a Gaussian with full width at half maximum
/// `fwhm`. Matches FOOOF's `compute_gauss_std`.
#[must_use]
pub fn gaussian_std_from_fwhm(fwhm: f64) -> f64 {
    fwhm / (2.0 * (2.0 * 2.0_f64.ln()).sqrt())
}
