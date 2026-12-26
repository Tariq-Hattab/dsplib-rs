# dsplib-decomposition

[![crates.io](https://img.shields.io/crates/v/dsplib-decomposition.svg)](https://crates.io/crates/dsplib-decomposition)
[![docs.rs](https://docs.rs/dsplib-decomposition/badge.svg)](https://docs.rs/dsplib-decomposition/latest/dsplib_decomposition/)

Dimension reduction, whitening and source separation for multichannel signals.

[Get started with dsplib-decomposition](docs/getting-started.md)

## Table of contents

| Topic | Content | Examples |
| --- | --- | --- |
| Whitening | Zero-phase component analysis | [Remove channel correlations](docs/getting-started.md) |
| Components | Principal component analysis and incremental fits | [Extract a common signal](docs/pca.md) |
| Sources | Independent components, lagged correlations and denoising | [Find a repeated signal](docs/getting-started.md#find-a-signal-that-repeats-across-trials) |
| Factorization | Nonnegative factors and sample weights | [Factor nonnegative measurements](docs/getting-started.md#factor-nonnegative-measurements) |

## Features

| Optional feature | What it enables |
| --- | --- |
| `arpack` | PCA with the ARPACK solver |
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
