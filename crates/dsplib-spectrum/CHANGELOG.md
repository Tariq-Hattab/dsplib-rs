# dsplib-spectrum changelog

## 0.6.0

### Added

- `WelchPlan::segments` returns the power spectrum of each segment before
  averaging. `WelchPlan::segment_transforms` returns the complex coefficients.
- `SpectrumOptions` lets callers select a two-sided spectrum, use a symmetric
  window and restrict the output to a frequency range in hertz.

### Fixed

- `fit_spectrum` returns an error if the aperiodic fit fails to converge.

## Before separate crate versions

### 2026-12-24 (dsplib 0.8.0)

#### Added

- `thomson_f_test` detects sinusoids. `thomson_sinusoid_fit` estimates their amplitudes and
  phases.

### 2026-11-17 (dsplib 0.6.0)

#### Breaking changes

- `multitaper` defaults to power per sample and periodic tapers. Use
  `MultitaperNormalization::Full` for power per hertz and `Sampling::Symmetric` for
  symmetric tapers.

#### Added

- `band_power` integrates power over a frequency band.
- `welch_channels` estimates channel spectra across gaps in a recording.
- `csd` and `coherence` measure cross spectra and coherence between two signals.
- `cross_spectral_matrix_fourier`, `cross_spectral_matrix_multitaper` and
  `cross_spectral_matrix_morlet` compute cross spectra for all channel pairs.
- `lombscargle` estimates spectra from unevenly spaced samples.
- `find_peaks_with`, `peak_prominences` and `peak_widths` select and measure peaks.
- `fit_spectra` fits the aperiodic background and peaks across multiple spectra.

### 2026-11-07 (dsplib 0.5.0)

#### Added

- `WelchStream` computes Welch spectra from successive blocks.

### 2026-10-30 (dsplib 0.4.0)

#### Added

- `harmonic_f` tests for a sinusoid at one frequency.

### 2026-10-08 (dsplib 0.3.0)

#### Added

- `fit_spectrum` fits spectral peaks and the aperiodic background.

### 2026-09-20 (dsplib 0.2.0)

#### Added

- `welch`, `multitaper` and `periodogram` estimate power spectra.
