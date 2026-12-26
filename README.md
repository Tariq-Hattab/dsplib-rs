# dsplib

[![CI](https://github.com/Tariq-Hattab/dsplib-rs/actions/workflows/validate.yml/badge.svg?branch=main)](https://github.com/Tariq-Hattab/dsplib-rs/actions/workflows/validate.yml)
[![crates.io](https://img.shields.io/crates/v/dsplib.svg)](https://crates.io/crates/dsplib)
[![docs.rs](https://docs.rs/dsplib/badge.svg)](https://docs.rs/dsplib/latest/dsplib/)
[![Rust 1.95+](https://img.shields.io/badge/Rust-1.95%2B-b7410e)](Cargo.toml)
[![License](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue)](#license)

A Rust library containing digital signal processing (DSP) primitives.

[Get started with dsplib](crates/dsplib/docs/getting-started.md)

## Table of contents

`dsplib` includes several crates, listed in the table below.

| Crate | Content | Examples | API |
| --- | --- | --- | --- |
| [dsplib-filter](crates/dsplib-filter) | Filter design, filtering, smoothing, removal of outliers and trends | [Smooth an impulse](crates/dsplib/docs/filter.md), [Remove a piecewise trend](crates/dsplib/docs/detrend.md) | [docs.rs](https://docs.rs/dsplib-filter/latest/dsplib_filter/) |
| [dsplib-multirate](crates/dsplib-multirate) | Resampling and decimation | [Plan a rate change](crates/dsplib/docs/resample.md) | [docs.rs](https://docs.rs/dsplib-multirate/latest/dsplib_multirate/) |
| [dsplib-spectrum](crates/dsplib-spectrum) | Power spectra, coherence, band power, spectral peaks and models | [Read frequency bins](crates/dsplib/docs/spectrum.md) | [docs.rs](https://docs.rs/dsplib-spectrum/latest/dsplib_spectrum/) |
| [dsplib-time-frequency](crates/dsplib-time-frequency) | Short-time Fourier, wavelet, multitaper and Hilbert transforms | [Measure amplitude](crates/dsplib/docs/time-frequency.md), [Keep the coarse signal](crates/dsplib/docs/dwt.md) | [docs.rs](https://docs.rs/dsplib-time-frequency/latest/dsplib_time_frequency/) |
| [dsplib-decomposition](crates/dsplib-decomposition) | PCA, ICA, CCA, denoising source separation and NMF | [Compare channels](crates/dsplib/docs/decomposition.md) | [docs.rs](https://docs.rs/dsplib-decomposition/latest/dsplib_decomposition/) |
| [dsplib-state-space](crates/dsplib-state-space) | Kalman filters and smoothers | [Update a state estimate](crates/dsplib/docs/state-space.md) | [docs.rs](https://docs.rs/dsplib-state-space/latest/dsplib_state_space/) |
| [dsplib-graph-cluster](crates/dsplib-graph-cluster) | Leiden clustering, a block model and optional Infomap | [Find communities](crates/dsplib/docs/graph-cluster.md) | [docs.rs](https://docs.rs/dsplib-graph-cluster/latest/dsplib_graph_cluster/) |
| [dsplib-stats](crates/dsplib-stats) | Robust statistics, covariance, correlation, regression and nonlinear least squares | [Select correlated pairs](crates/dsplib/docs/correlation.md) | [docs.rs](https://docs.rs/dsplib-stats/latest/dsplib_stats/) |
| [dsplib-wavelets](crates/dsplib-wavelets) | Wavelets with properties | [Inspect a wavelet](crates/dsplib/docs/wavelets.md) | [docs.rs](https://docs.rs/dsplib-wavelets/latest/dsplib_wavelets/) |
| [dsplib-tapers](crates/dsplib-tapers) | Windows and Slepian tapers | [Choose the window endpoints](crates/dsplib/docs/tapers.md) | [docs.rs](https://docs.rs/dsplib-tapers/latest/dsplib_tapers/) |
| [dsplib-interpolate](crates/dsplib-interpolate) | Interpolation between samples | [Interpolate between samples](crates/dsplib/docs/interpolate.md) | [docs.rs](https://docs.rs/dsplib-interpolate/latest/dsplib_interpolate/) |
| [dsplib-utils](crates/dsplib-utils) | Linear algebra, integration and random numbers | [Integrate a signal](crates/dsplib/docs/utils.md) | [docs.rs](https://docs.rs/dsplib-utils/latest/dsplib_utils/) |
| [dsplib-core](crates/dsplib-core) | Sample layouts, windowed reads, worker and memory limits | [Read a channel window](crates/dsplib/docs/stream.md), [Limit parallel work](crates/dsplib/docs/execution.md) | [docs.rs](https://docs.rs/dsplib-core/latest/dsplib_core/) |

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

See the [build guide](docs/building.md) for default features and build requirements.

## Documentation

- [Methods and their references](docs/methods.md)
- [Numerical validation](docs/validation.md)
- [Differences from the reference packages](docs/differences.md)
- [Changelog](CHANGELOG.md)
- [Building](docs/building.md) and [testing](docs/testing.md)
- [Contributing](CONTRIBUTING.md)

## License

[AGPL-3.0-or-later](LICENSES/AGPL-3.0-or-later.txt).
See the [third-party notices](NOTICES/THIRD-PARTY-NOTICES.txt) for upstream licenses and credits.
