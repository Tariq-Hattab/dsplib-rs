// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2017 Voytek Lab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND Apache-2.0

//! Results of a spectral fit.
//! Follows Donoghue et al. (2020), Nature Neuroscience 23, 1655. Ported to Rust
//! and modified from FOOOF 1.1.1, Copyright 2017 Voytek Lab (Apache-2.0).

use serde::{Deserialize, Serialize};

/// One fitted Gaussian, as the fit defines it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Gaussian {
    /// Center in hertz.
    pub center_hz: f64,
    /// Height in `log10` power.
    pub height: f64,
    /// One-sided standard deviation in hertz.
    pub std_hz: f64,
}

/// A peak measured on the full model.
///
/// Measure the model above the background at the frequency bin nearest the fitted center.
/// Overlapping Gaussians contribute to this height. The width is two-sided.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PeakParams {
    /// Center frequency in hertz.
    pub center_hz: f64,
    /// Height above the background at the bin nearest the center, in `log10` power.
    pub height: f64,
    /// Two-sided bandwidth in hertz, twice the Gaussian's standard deviation.
    pub bandwidth_hz: f64,
}

/// The result of a fit.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralParamFit {
    /// Frequencies fitted, after trimming, in hertz.
    pub frequencies: Vec<f64>,
    /// The `log10` power that was fitted.
    pub log_power: Vec<f64>,
    /// `[offset, exponent]`, or `[offset, knee, exponent]` with a knee.
    pub aperiodic: Vec<f64>,
    /// The Gaussians, lowest center first.
    pub gaussians: Vec<Gaussian>,
    /// The peaks measured on the full model, one for each Gaussian.
    pub peaks: Vec<PeakParams>,
    /// The background at every frequency.
    pub aperiodic_fit: Vec<f64>,
    /// The sum of the Gaussians at every frequency.
    pub peak_fit: Vec<f64>,
    /// Background plus Gaussians.
    pub model: Vec<f64>,
    /// Squared Pearson correlation of the model with the data.
    pub r_squared: f64,
    /// Mean absolute error of the model.
    pub mean_absolute_error: f64,
    /// The error under [`crate::SpectralParamOptions::error_metric`].
    pub error: f64,
}
