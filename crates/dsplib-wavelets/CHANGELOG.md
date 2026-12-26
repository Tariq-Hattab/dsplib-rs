# dsplib-wavelets changelog

## 0.2.0

### Added

- `DwtWavelet::filter_bank` returns the low-pass and high-pass filters for
  both decomposition and reconstruction.
- `DwtWavelet::ReverseBiorthogonal` swaps the decomposition and reconstruction
  filters of `Biorthogonal` with the same pair of orders.
- `SampledWavelet` supports Gaussian derivatives of orders 1 through 8 for
  both the `gaus` and `cgau` families in PyWavelets.

## Before separate crate versions

### 2026-12-24 (dsplib 0.8.0)

#### Added

- `Gabor` adds a complex wavelet for continuous transforms.
- `wavelet_properties` lists the properties of each wavelet in the catalog.

#### Fixed

- Morlet wavelets check widths and cycle counts before allocation.

### 2026-11-17 (dsplib 0.6.0)

#### Added

- Discrete transforms support biorthogonal and discrete Meyer wavelets.
