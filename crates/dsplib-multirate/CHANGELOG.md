# dsplib-multirate changelog

## 0.7.0

- The crate groups resampling, decimation and polyphase filtering.

### Added

- Fourier resampling accepts a separate window weight for each frequency bin.

### Fixed

- Fourier resampling checks output sizes before allocation and reports
  nonfinite results.

## Before separate crate versions

### 2026-12-24 (dsplib 0.8.0)

#### Added

- `upsample` inserts zeros and `downsample` selects samples at a fixed interval. Neither
  applies a filter.

#### Fixed

- `upfirdn` returns zero for phases without filter taps.

### 2026-12-20 (dsplib 0.7.0)

#### Added

- Fourier resampling accepts a window and padding.

### 2026-11-17 (dsplib 0.6.0)

#### Added

- `resample_poly` and `upfirdn` resample by a rational factor. `decimate` reduces the
  sampling rate and `fourier_resample` resamples in the frequency domain.

### 2026-11-07 (dsplib 0.5.0)

#### Added

- `polyphase_windows` resamples long recordings in blocks.

### 2026-10-30 (dsplib 0.4.0)

#### Added

- `resample_segment` resamples a signal on an exact time grid.

### 2026-09-20 (dsplib 0.2.0)

#### Added

- `decimate_segment` checks the antialiasing filter before decimation.

### 2026-09-08 (dsplib 0.1.0)

#### Added

- Added signal resampling.
