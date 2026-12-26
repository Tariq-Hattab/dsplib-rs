// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2017 Voytek Lab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND Apache-2.0

//! Fits a power-law background and Gaussian peaks to `log10` power spectra.
//! Follows Donoghue et al. (2020), Nature Neuroscience 23, 1655. Ported to Rust
//! and modified from FOOOF 1.1.1, Copyright 2017 Voytek Lab (Apache-2.0).

pub(crate) mod aperiodic_solver;
pub(crate) mod fit;
pub(crate) mod measures;
pub(crate) mod model;
pub(crate) mod options;
pub(crate) mod preparation;
pub(crate) mod results;

pub use fit::{fit_spectra, fit_spectrum};
pub use measures::{
    PeakThreshold, gaussian_fwhm_from_std, gaussian_std_from_fwhm, highest_peak, knee_frequency,
    peaks_in_band, pointwise_error, time_constant_from_knee,
};
pub use model::{aperiodic_value, gaussian};
pub use options::{AperiodicMode, SpectralParamErrorMetric, SpectralParamOptions};
pub use preparation::{interpolate_spectrum, trim_spectrum};
pub use results::{Gaussian, PeakParams, SpectralParamFit};
