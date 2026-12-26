// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2017 Voytek Lab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND Apache-2.0

//! Settings of a spectral fit.
//! Follows Donoghue et al. (2020), Nature Neuroscience 23, 1655. Ported to Rust
//! and modified from FOOOF 1.1.1, Copyright 2017 Voytek Lab (Apache-2.0).

use serde::{Deserialize, Serialize};

/// Shape of the aperiodic background.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AperiodicMode {
    /// `offset - exponent * log10(f)`.
    Fixed,
    /// `offset - log10(knee + f^exponent)`.
    Knee,
}

/// Settings of [`fit_spectrum`](crate::fit_spectrum).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpectralParamOptions {
    /// Smallest and largest two-sided peak bandwidth, in hertz. The Gaussian
    /// standard deviation is half the bandwidth.
    pub peak_width_limits: (f64, f64),
    /// At most this many peaks. `None` is no limit.
    pub max_peaks: Option<usize>,
    /// Peaks must rise more than this far above the background, in `log10` power.
    pub min_peak_height: f64,
    /// Each candidate peak must exceed this multiple of the standard deviation
    /// of the remaining flattened spectrum.
    pub peak_threshold: f64,
    /// Background shape.
    pub aperiodic_mode: AperiodicMode,
    /// The percentile of the flattened spectrum, in percent. Points at or under
    /// it enter the second background fit.
    #[serde(default = "default_aperiodic_percentile")]
    pub aperiodic_percentile: f64,
    /// Starting values for offset, knee and exponent. `None` or zero derives
    /// offset and exponent from the spectrum. `None` starts the knee at zero.
    #[serde(default = "default_aperiodic_start")]
    pub aperiodic_start: [Option<f64>; 3],
    /// Lower bounds for offset, knee and exponent. `None` is unbounded.
    #[serde(default)]
    pub aperiodic_lower_bounds: [Option<f64>; 3],
    /// Upper bounds for offset, knee and exponent. `None` is unbounded. With any
    /// bound, a bounded trust-region solver replaces Levenberg-Marquardt.
    #[serde(default)]
    pub aperiodic_upper_bounds: [Option<f64>; 3],
    /// A center may move in either direction by twice this value times the guessed
    /// standard deviation, up to the edge of the fitted frequency band.
    #[serde(default = "default_center_bound_std")]
    pub center_bound_std: f64,
    /// Guesses within this many standard deviations of a band edge are dropped.
    #[serde(default = "default_edge_distance_std")]
    pub edge_distance_std: f64,
    /// Each guess spans this many standard deviations to either side. Two
    /// neighbors overlap when their spans do.
    #[serde(default = "default_overlap_distance_std")]
    pub overlap_distance_std: f64,
    /// The cap on function evaluations in every fit.
    #[serde(default = "default_max_evaluations")]
    pub max_evaluations: usize,
    /// The metric reported in [`crate::SpectralParamFit::error`].
    #[serde(default)]
    pub error_metric: SpectralParamErrorMetric,
}

fn default_aperiodic_percentile() -> f64 {
    0.025
}

fn default_aperiodic_start() -> [Option<f64>; 3] {
    [None, Some(0.0), None]
}

fn default_center_bound_std() -> f64 {
    1.5
}

fn default_edge_distance_std() -> f64 {
    1.0
}

fn default_overlap_distance_std() -> f64 {
    0.75
}

fn default_max_evaluations() -> usize {
    5000
}

/// The error metric between the model and the `log10` power.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "UPPERCASE")]
pub enum SpectralParamErrorMetric {
    /// Mean absolute error. The default.
    #[default]
    Mae,
    /// Mean squared error.
    Mse,
    /// Root mean squared error.
    Rmse,
}

impl SpectralParamOptions {
    /// Returns the default settings.
    ///
    /// The width limits are 0.5 to 12 Hz, and the number of peaks has no cap. Peaks have no
    /// minimum height and a threshold of two standard deviations. The background has no knee.
    #[must_use]
    pub fn new() -> Self {
        Self {
            peak_width_limits: (0.5, 12.0),
            max_peaks: None,
            min_peak_height: 0.0,
            peak_threshold: 2.0,
            aperiodic_mode: AperiodicMode::Fixed,
            aperiodic_percentile: default_aperiodic_percentile(),
            aperiodic_start: default_aperiodic_start(),
            aperiodic_lower_bounds: [None; 3],
            aperiodic_upper_bounds: [None; 3],
            center_bound_std: default_center_bound_std(),
            edge_distance_std: default_edge_distance_std(),
            overlap_distance_std: default_overlap_distance_std(),
            max_evaluations: default_max_evaluations(),
            error_metric: SpectralParamErrorMetric::Mae,
        }
    }
}

impl Default for SpectralParamOptions {
    fn default() -> Self {
        Self::new()
    }
}
