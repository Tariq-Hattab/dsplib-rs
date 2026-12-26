# dsplib-tapers changelog

## 0.4.0

### Added

- `dpss_interpolated` extends shorter Slepian tapers by linear interpolation
  and normalizes each taper to unit energy.
- `dpss_sampled_with` accepts `DpssIterations` to limit the bisection steps
  per eigenvalue and the inverse iterations per taper.

## Before separate crate versions

### 2026-12-24 (dsplib 0.8.0)

#### Fixed

- Windows and Slepian tapers reject array sizes that overflow.

### 2026-12-20 (dsplib 0.7.0)

#### Breaking changes

- JSON now represents a `Window` by its name, such as `"hamming"`, or by a name and
  settings, such as `{"kaiser": {"beta": 5.0}}`. Remove the old `window` key.

### 2026-11-17 (dsplib 0.6.0)

#### Added

- `dpss_windows` computes a bank of Slepian tapers.

### 2026-09-20 (dsplib 0.2.0)

#### Added

- Window functions and Slepian tapers (`dpss`) support spectral analysis.
