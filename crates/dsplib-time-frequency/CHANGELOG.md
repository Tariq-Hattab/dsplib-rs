# dsplib-time-frequency changelog

## 0.5.0

- The crate groups short-time Fourier, wavelet and Hilbert transforms.

### Fixed

- The continuous wavelet transform accepts finite Gabor coefficients on Apple silicon.
- OpenCL buffer allocation uses a named array to avoid GCC warnings about
  temporary objects.

## Before separate crate versions

### 2026-12-20 (dsplib 0.7.0)

#### Added

- Short-time Fourier transforms support padding at both ends of the signal.

### 2026-11-17 (dsplib 0.6.0)

#### Added

- `istft` inverts a short-time Fourier transform. `ShortTimeFft` controls window placement
  and scaling.
- `epoch_transform_morlet`, `epoch_transform_multitaper` and `epoch_transform_stockwell`
  compute transforms across trials.
- `dwt` and `idwt` handle one level of a discrete wavelet transform. Stationary transforms
  and wavelet packets extend the decomposition options.
- `dwt2`, `dwtn`, `wavedec2` and `wavedecn` transform images and higher-dimensional arrays.

#### Fixed

- Short-time Fourier frame times refer to the center of the window.

### 2026-10-30 (dsplib 0.4.0)

#### Added

- `wavedec` and `waverec` decompose and reconstruct signals with discrete wavelets.
  `wavelet_denoise` reduces noise by thresholding coefficients.

### 2026-10-08 (dsplib 0.3.0)

#### Added

- `spectrogram` computes spectra over successive windows.
- Continuous wavelet transforms run on CPUs, NVIDIA GPUs and OpenCL devices.
- Short-time Fourier transforms compute a spectrum for each window of the signal.
- Transforms can stream results to Arrow files during computation.

### 2026-09-20 (dsplib 0.2.0)

#### Added

- `analytic` and `instantaneous_phase` provide the analytic signal and its phase. The
  envelope and phase derivative give instantaneous amplitude and frequency.
