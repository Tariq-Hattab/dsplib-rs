// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Power spectra, cross spectra, peak detection and spectral models.
//!
#![doc = include_str!("../docs/welch.md")]
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

pub(crate) mod band_power;
pub(crate) mod csd;
pub(crate) mod fooof;
mod grid;
pub(crate) mod lombscargle;
pub(crate) mod multitaper;
pub(crate) mod peaks;
pub(crate) mod real_power;
pub(crate) mod welch;

pub use band_power::{BandPower, FrequencyBand, band_power};
pub use csd::{
    CrossSpectralMatrix, CrossSpectralMatrixMorletOptions, CrossSpectralMatrixMultitaperOptions,
    CrossSpectralMatrixOptions, coherence, cross_spectral_matrix_fourier,
    cross_spectral_matrix_morlet, cross_spectral_matrix_multitaper,
    cross_spectral_matrix_multitaper_with, csd,
};
pub use dsplib_core::{DspError, Planar, PlanarBuf};
pub use dsplib_filter::Detrend;
pub use dsplib_interpolate::{Interp1dKind, interp1d};
pub use dsplib_tapers::{Dpss, InterpolatedTapers, Sampling, Window, dpss_interpolated_with};
pub use dsplib_time_frequency::{
    Average, CrossSpectrumOptions, Istft, IstftOptions, Scaling, Sides, Spectrogram,
    SpectrogramMode, TimeSlice, WaveletBank, check_cola, check_nola, istft, spectrogram,
};
pub use fooof::{
    AperiodicMode, Gaussian, PeakParams, PeakThreshold, SpectralParamErrorMetric, SpectralParamFit,
    SpectralParamOptions, aperiodic_value, fit_spectra, fit_spectrum, gaussian,
    gaussian_fwhm_from_std, gaussian_std_from_fwhm, highest_peak, interpolate_spectrum,
    knee_frequency, peaks_in_band, pointwise_error, time_constant_from_knee, trim_spectrum,
};
pub use lombscargle::{LombScargleNormalize, LombScargleOptions, lombscargle};
pub use multitaper::{AdaptiveTaperWeights, adaptive_taper_weights, jackknife_log_variance};
pub use multitaper::{
    DetectedSinusoid, SinusoidFit, ThomsonFTest, ThomsonFTestFreedom, ThomsonFTestOptions,
    ThomsonFTestTapers, thomson_f_test, thomson_sinusoid_fit,
};
pub use multitaper::{
    MultitaperNormalization, MultitaperOptions, MultitaperPlan, TaperedSpectra, even_taper_energy,
    harmonic_amplitude, harmonic_f, harmonic_f_threshold, multitaper, multitaper_with,
    tapered_transform,
};
pub use peaks::{
    FindPeaksOptions, PeakBound, PeakInterval, PeakProminences, PeakWidths, Peaks, find_peaks_with,
    peak_prominences, peak_widths, peaks_with_prominence,
};
pub use real_power::{RealPowerBuffers, RealPowerPlan};
pub use welch::{
    AdaptiveOutcome, SegmentSpectra, Spectrum, SpectrumOptions, WelchPlan, WelchStream,
    periodogram, welch, welch_channels,
};

type Result<T> = std::result::Result<T, DspError>;
