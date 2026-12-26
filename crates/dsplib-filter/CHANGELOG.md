# dsplib-filter changelog

## 0.8.0

- The crate groups FIR and IIR filter design, filtering, smoothing and detrending.
- `freqs` and `freqs_zpk` use the same base-ten exponential on all platforms
  to construct logarithmic frequency grids.

## Before separate crate versions

### 2026-12-24 (dsplib 0.8.0)

#### Breaking changes

- `fir_passes` takes a detrending argument. Pass `Detrend::None` for the previous behavior
  or `Detrend::Constant` to subtract the mean before filtering.

#### Added

- `yulewalk` fits a recursive filter to a specified magnitude response.

#### Fixed

- Moving averages reject short output buffers and oversized periods.
- `wiener` counts padded zeros without visiting each one.
- Filter chains check empty output ranges and guard against overflow in FFT and impulse
  response lengths.
- The Butterworth order search checks the order just below the analytical estimate.
- Order estimation rejects nonfinite results and Butterworth orders too large to compute.
- Recursive filters that buffer on disk open each channel file once.

### 2026-12-20 (dsplib 0.7.0)

#### Breaking changes

- `BandRequest`, `IirDesign` and `Specification` no longer store the sampling rate. Pass it
  to the design function, such as `BandRequest::resolve` or `IirDesign::sections`.

#### Added

- The filter catalog lists methods, settings and defaults.
- `BandFilter` provides a common request type for filter design.
- `max_taps` limits the length of an FIR filter.

### 2026-11-17 (dsplib 0.6.0)

#### Breaking changes

- For even window widths, pass `MedianMiddle::Mean` to `median_filter` for the mean of the
  two middle values or `MedianMiddle::Upper` for the upper one.

#### Added

- `butter`, `cheby1`, `cheby2`, `ellip` and `bessel` design analog and digital filters.
- `iirdesign` and `estimate_order` use passband ripple and stopband attenuation to select a
  design and order.
- `tf2zpk`, `zpk2sos` and `sos2tf` convert between coefficients, poles and zeros, and
  second-order sections.
- `lp2hp`, `lp2bp` and `lp2bs` convert low-pass filters to other bands. `bilinear` converts
  analog filters to digital filters.
- `freqz`, `sosfreqz` and `freqs` compute frequency responses. `group_delay` computes delay
  as a function of frequency.
- `lfilter` and `filtfilt` apply numerator and denominator coefficients in one direction or
  forward and backward.
- `iircomb` designs comb filters with notches or peaks.
- `BandRequest` supports multiple stop bands.
- `kaiserord` estimates the length and shape of a Kaiser window. `savgol_coeffs` computes
  Savitzky-Golay weights.
- `minimum_phase_with` supports two methods for minimum-phase conversion.
- Equiripple designs include differentiators and Hilbert transformers.
- Seven additional padding modes extend the signal before filtering.
- `gammatone_fir` and `gammatone_iir` design gammatone filters.
- `prony` and `steiglitz_mcbride` fit recursive filters to an impulse response.
- `ringing_suppression` reduces filter ringing after an event.
- `order_filter` selects a local rank and `wiener` suppresses noise.
- `detrend_pieces` fits separate trends between breakpoints. `detrend` and `detrend_trials`
  support weights and repeated trials.

#### Fixed

- Elliptic filter design retains precision across wide transition bands.
- Butterworth, Chebyshev, elliptic and Bessel designs support higher orders.
- `kaiser_length` rejects attenuation magnitudes below 8 dB.

### 2026-11-07 (dsplib 0.5.0)

#### Added

- `IirStream` filters a recording in blocks with the same result as filtering it in one
  piece.
- `FirChain` runs several FIR filters in one pass over a recording.

### 2026-10-30 (dsplib 0.4.0)

#### Added

- `robust_detrend` limits the influence of outliers and `hampel` replaces them.
- `savitzky_golay`, `median_filter` and `centered_moving_average` smooth signals.
- `LeastSquaresFir` designs least-squares filters. `brickwall_filter` removes selected
  Fourier components.
- `filter_report` reports cutoff frequencies, ripple, attenuation, delay and ringing.

#### Fixed

- Rounding long FIR filters up to an odd length avoids integer overflow.

### 2026-10-08 (dsplib 0.3.0)

#### Added

- `sosfilt_zi` computes initial conditions for second-order sections to reduce startup
  transients.

### 2026-09-20 (dsplib 0.2.0)

#### Added

- `IirDesign` supports Butterworth, Chebyshev, elliptic, Bessel, notch and comb filters.
- `FirDesign`, `BandRequest` and `EquirippleDesign` support FIR design by windowing,
  frequency sampling and equiripple optimization.

### 2026-09-08 (dsplib 0.1.0)

#### Added

- Low-pass, high-pass, band-pass and notch filters support single-pass and zero-phase
  filtering.
