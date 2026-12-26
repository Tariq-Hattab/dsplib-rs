// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Band power from a power spectrum by Simpson's rule. Based on YASA (BSD).

use serde::{Deserialize, Serialize};

use crate::Result;
use dsplib_core::invalid;
use dsplib_utils::integrate::simpson;

/// A frequency band includes both of its edges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FrequencyBand {
    /// The band's name, for example `"Alpha"`.
    pub name: String,
    /// The lowest frequency in hertz.
    pub low_hz: f64,
    /// The highest frequency in hertz.
    pub high_hz: f64,
}

impl FrequencyBand {
    /// Returns six sleep electroencephalogram (EEG) bands: delta 0.5-4, theta
    /// 4-8, alpha 8-12, sigma 12-16, beta 16-30 and gamma 30-40 Hz.
    ///
    /// They are YASA's default bands.
    #[must_use]
    pub fn sleep_eeg_bands() -> Vec<Self> {
        [
            ("Delta", 0.5, 4.0),
            ("Theta", 4.0, 8.0),
            ("Alpha", 8.0, 12.0),
            ("Sigma", 12.0, 16.0),
            ("Beta", 16.0, 30.0),
            ("Gamma", 30.0, 40.0),
        ]
        .into_iter()
        .map(|(name, low_hz, high_hz)| Self {
            name: name.to_owned(),
            low_hz,
            high_hz,
        })
        .collect()
    }
}

/// What [`band_power`] returns for one spectrum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BandPower {
    /// Values follow the input band order. Each value gives the absolute power
    /// or its fraction of [`BandPower::total`].
    pub bands: Vec<f64>,
    /// The power from the lowest to the highest band edge.
    pub total: f64,
    /// The spacing of the spectrum's bins in hertz.
    pub resolution_hz: f64,
}

/// Integrates a one-sided spectrum by Simpson's rule. Use evenly spaced, ascending bins.
///
/// With `relative`, YASA's `bandpower_from_psd` rule divides each band by [`BandPower::total`].
/// The total includes gaps between bands. A zero total can yield nonfinite values.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] for missing bands, reversed or nonfinite edges,
/// mismatched lengths, or bins outside a finite, ascending, evenly spaced grid.
/// Each band needs a bin and the full range needs at least two bins.
pub fn band_power(
    frequencies: &[f64],
    power: &[f64],
    bands: &[FrequencyBand],
    relative: bool,
) -> Result<BandPower> {
    if bands.is_empty() || frequencies.len() != power.len() {
        return Err(invalid(
            "band power needs at least one band and one power value per frequency",
        ));
    }
    if bands.iter().any(|band| {
        !(band.low_hz.is_finite() && band.high_hz.is_finite() && band.low_hz <= band.high_hz)
    }) {
        return Err(invalid("band edges must be finite and in order"));
    }
    let edges = bands.iter().flat_map(|band| [band.low_hz, band.high_hz]);
    let low = edges.clone().fold(f64::INFINITY, f64::min);
    let high = edges.fold(f64::NEG_INFINITY, f64::max);
    let (kept_frequencies, kept_power): (Vec<f64>, Vec<f64>) = frequencies
        .iter()
        .zip(power)
        .filter(|&(&f, _)| f >= low && f <= high)
        .unzip();
    if kept_frequencies.len() < 2 {
        return Err(invalid(
            "band power needs at least two frequencies within the bands",
        ));
    }
    crate::grid::check_frequency_grid(frequencies)?;
    let resolution_hz = kept_frequencies[1] - kept_frequencies[0];
    let total = simpson(&kept_power, resolution_hz);
    let mut values = Vec::with_capacity(bands.len());
    for band in bands {
        let inside: Vec<f64> = kept_frequencies
            .iter()
            .zip(&kept_power)
            .filter(|&(&f, _)| f >= band.low_hz && f <= band.high_hz)
            .map(|(_, &p)| p)
            .collect();
        if inside.is_empty() {
            return Err(invalid(format!(
                "the band {} holds no frequency of the spectrum",
                band.name
            )));
        }
        let absolute = simpson(&inside, resolution_hz);
        values.push(if relative { absolute / total } else { absolute });
    }
    Ok(BandPower {
        bands: values,
        total,
        resolution_hz,
    })
}
