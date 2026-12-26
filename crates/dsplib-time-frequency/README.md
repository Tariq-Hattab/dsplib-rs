# dsplib-time-frequency

[![crates.io](https://img.shields.io/crates/v/dsplib-time-frequency.svg)](https://crates.io/crates/dsplib-time-frequency)
[![docs.rs](https://docs.rs/dsplib-time-frequency/badge.svg)](https://docs.rs/dsplib-time-frequency/latest/dsplib_time_frequency/)

Time-frequency analysis, wavelet transforms and analytic signals.

[Get started with dsplib-time-frequency](docs/getting-started.md)

## Table of contents

| Topic | Content | Examples |
| --- | --- | --- |
| Analytic signals | Phase and instantaneous frequency | [Track a frequency](docs/getting-started.md) |
| Amplitude | Hilbert transform and signal envelope | [Measure the envelope](docs/envelope.md) |
| Time and frequency | Short-time Fourier, multitaper, Stockwell and continuous wavelet transforms | [Track a change in frequency](docs/getting-started.md#track-a-change-in-frequency) |
| Discrete wavelets | Decomposition, reconstruction and denoising | [Reconstruct a signal](docs/dwt.md) |

## Features

| Optional feature | What it enables |
| --- | --- |
| `arrow` | Storage of time-frequency coefficients in Apache Arrow files |
| `cuda` | Continuous wavelet transforms on NVIDIA GPUs |
| `opencl` | Continuous wavelet transforms on CPUs and GPUs with OpenCL support |
| `schemars` | JSON Schema support for option types |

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
