# dsplib

[![crates.io](https://img.shields.io/crates/v/dsplib.svg)](https://crates.io/crates/dsplib)
[![docs.rs](https://docs.rs/dsplib/badge.svg)](https://docs.rs/dsplib/latest/dsplib/)

A Rust library containing digital signal processing (DSP) primitives.

[Get started with dsplib](docs/getting-started.md)

## Table of contents

`dsplib` includes several crates, listed in the table below.

| Crate | Content | Examples | API |
| --- | --- | --- | --- |
| [dsplib-filter](../dsplib-filter) | Filter design, filtering, smoothing, removal of outliers and trends | [Smooth an impulse](docs/filter.md), [Remove a piecewise trend](docs/detrend.md) | [docs.rs](https://docs.rs/dsplib-filter/latest/dsplib_filter/) |
| [dsplib-multirate](../dsplib-multirate) | Resampling and decimation | [Plan a rate change](docs/resample.md) | [docs.rs](https://docs.rs/dsplib-multirate/latest/dsplib_multirate/) |
| [dsplib-spectrum](../dsplib-spectrum) | Power spectra, coherence, band power, spectral peaks and models | [Read frequency bins](docs/spectrum.md) | [docs.rs](https://docs.rs/dsplib-spectrum/latest/dsplib_spectrum/) |
| [dsplib-time-frequency](../dsplib-time-frequency) | Short-time Fourier, wavelet, multitaper and Hilbert transforms | [Measure amplitude](docs/time-frequency.md), [Keep the coarse signal](docs/dwt.md) | [docs.rs](https://docs.rs/dsplib-time-frequency/latest/dsplib_time_frequency/) |
| [dsplib-decomposition](../dsplib-decomposition) | PCA, ICA, CCA, denoising source separation and NMF | [Compare channels](docs/decomposition.md) | [docs.rs](https://docs.rs/dsplib-decomposition/latest/dsplib_decomposition/) |
| [dsplib-state-space](../dsplib-state-space) | Kalman filters and smoothers | [Update a state estimate](docs/state-space.md) | [docs.rs](https://docs.rs/dsplib-state-space/latest/dsplib_state_space/) |
| [dsplib-graph-cluster](../dsplib-graph-cluster) | Leiden clustering, a block model and optional Infomap | [Find communities](docs/graph-cluster.md) | [docs.rs](https://docs.rs/dsplib-graph-cluster/latest/dsplib_graph_cluster/) |
| [dsplib-stats](../dsplib-stats) | Robust statistics, covariance, correlation, regression and nonlinear least squares | [Select correlated pairs](docs/correlation.md) | [docs.rs](https://docs.rs/dsplib-stats/latest/dsplib_stats/) |
| [dsplib-wavelets](../dsplib-wavelets) | Wavelets with properties | [Inspect a wavelet](docs/wavelets.md) | [docs.rs](https://docs.rs/dsplib-wavelets/latest/dsplib_wavelets/) |
| [dsplib-tapers](../dsplib-tapers) | Windows and Slepian tapers | [Choose the window endpoints](docs/tapers.md) | [docs.rs](https://docs.rs/dsplib-tapers/latest/dsplib_tapers/) |
| [dsplib-interpolate](../dsplib-interpolate) | Interpolation between samples | [Interpolate between samples](docs/interpolate.md) | [docs.rs](https://docs.rs/dsplib-interpolate/latest/dsplib_interpolate/) |
| [dsplib-utils](../dsplib-utils) | Linear algebra, integration and random numbers | [Integrate a signal](docs/utils.md) | [docs.rs](https://docs.rs/dsplib-utils/latest/dsplib_utils/) |
| [dsplib-core](../dsplib-core) | Sample layouts, windowed reads, worker and memory limits | [Read a channel window](docs/stream.md), [Limit parallel work](docs/execution.md) | [docs.rs](https://docs.rs/dsplib-core/latest/dsplib_core/) |

## Features

The default build runs on the CPU. It uses Rust for Leiden clustering and
Levenberg-Marquardt fitting.

| Optional feature | What it enables |
| --- | --- |
| `infomap` | Two-level community detection with Infomap |
| `libleidenalg` | Leiden clustering with libleidenalg and igraph |
| `arpack` | PCA with the ARPACK solver |
| `minpack` | Levenberg-Marquardt fitting with MINPACK |
| `cuda` | Correlations and continuous wavelet transforms on NVIDIA GPUs |
| `opencl` | Continuous wavelet transforms on CPUs and GPUs with OpenCL support |
| `arrow` | Storage of time-frequency coefficients in Apache Arrow files |
| `schemars` | JSON Schema support for option types |

See the [build guide](../../docs/building.md) for default features and build requirements.

## Documentation

- [Methods and their references](../../docs/methods.md)
- [Numerical validation](../../docs/validation.md)
- [Differences from the reference packages](../../docs/differences.md)
- [Changelog](CHANGELOG.md)
- [Building](../../docs/building.md) and [testing](../../docs/testing.md)
- [Contributing](../../CONTRIBUTING.md)

## License

[AGPL-3.0-or-later](LICENSES/AGPL-3.0-or-later.txt).
See the [third-party notices](NOTICES/THIRD-PARTY-NOTICES.txt) for upstream licenses and credits.
