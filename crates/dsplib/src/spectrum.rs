// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Power spectra, cross spectra, peak detection and spectral models.
//!
#![doc = include_str!("../docs/spectrum.md")]

#[doc(inline)]
pub use dsplib_interpolate::{Interp1dKind, interp1d};
#[doc(inline)]
pub use dsplib_spectrum::{
    AdaptiveOutcome, AdaptiveTaperWeights, AperiodicMode, BandPower, CrossSpectralMatrix,
    CrossSpectralMatrixMorletOptions, CrossSpectralMatrixMultitaperOptions,
    CrossSpectralMatrixOptions, DetectedSinusoid, FindPeaksOptions, FrequencyBand, Gaussian,
    LombScargleNormalize, LombScargleOptions, MultitaperNormalization, MultitaperOptions,
    MultitaperPlan, PeakBound, PeakInterval, PeakParams, PeakProminences, PeakThreshold,
    PeakWidths, Peaks, RealPowerBuffers, RealPowerPlan, SegmentSpectra, SinusoidFit,
    SpectralParamErrorMetric, SpectralParamFit, SpectralParamOptions, Spectrum, SpectrumOptions,
    TaperedSpectra, ThomsonFTest, ThomsonFTestFreedom, ThomsonFTestOptions, ThomsonFTestTapers,
    WelchPlan, WelchStream, adaptive_taper_weights, aperiodic_value, band_power, coherence,
    cross_spectral_matrix_fourier, cross_spectral_matrix_morlet, cross_spectral_matrix_multitaper,
    cross_spectral_matrix_multitaper_with, csd, even_taper_energy, find_peaks_with, fit_spectra,
    fit_spectrum, gaussian, gaussian_fwhm_from_std, gaussian_std_from_fwhm, harmonic_amplitude,
    harmonic_f, harmonic_f_threshold, highest_peak, interpolate_spectrum, jackknife_log_variance,
    knee_frequency, lombscargle, multitaper, multitaper_with, peak_prominences, peak_widths,
    peaks_in_band, peaks_with_prominence, periodogram, pointwise_error, tapered_transform,
    thomson_f_test, thomson_sinusoid_fit, time_constant_from_knee, trim_spectrum, welch,
    welch_channels,
};
#[doc(inline)]
pub use dsplib_tapers::{InterpolatedTapers, dpss_interpolated_with};
#[doc(inline)]
pub use dsplib_time_frequency::{
    Average, CrossSpectrumOptions, Istft, IstftOptions, Sides, Spectrogram, SpectrogramMode,
    check_cola, check_nola, istft, spectrogram,
};
