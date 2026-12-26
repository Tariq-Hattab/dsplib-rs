# dsplib-interpolate changelog

## 0.2.0

### Added

- `interp1d` accepts `Previous` and `Next` to select the sample before or after
  a point between samples.
- At a midpoint, `Interp1dKind::Nearest` selects the earlier sample and
  `Interp1dKind::NearestUp` selects the later one.

## Before separate crate versions

### 2026-12-24 (dsplib 0.8.0)

#### Added

- `pchip` uses cubic interpolation without overshooting the sample values.
- `sinc` interpolates band-limited signals.

#### Fixed

- Linear interpolation preserves values at sample points. Nearest-neighbor interpolation
  handles ties at the midpoint.

### 2026-11-17 (dsplib 0.6.0)

#### Added

- `interp1d` supports nearest-neighbor, linear and spline interpolation.
