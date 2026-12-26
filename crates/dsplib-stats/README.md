# dsplib-stats

[![crates.io](https://img.shields.io/crates/v/dsplib-stats.svg)](https://crates.io/crates/dsplib-stats)
[![docs.rs](https://docs.rs/dsplib-stats/badge.svg)](https://docs.rs/dsplib-stats/latest/dsplib_stats/)

Descriptive statistics, probability distributions, covariance, correlation and regression.

[Get started with dsplib-stats](docs/getting-started.md)

## Table of contents

| Topic | Content | Examples |
| --- | --- | --- |
| Sample summaries | Mean, median, quantiles and robust measures of spread | [Measure a level with an outlier](docs/getting-started.md) |
| Moving windows | Range within each channel | [Measure local variation](docs/getting-started.md#measure-local-variation) |
| Relationships | Covariance, precision and correlation matrices | [Find correlated pairs](docs/correlation.md) |
| Regression | Reference signals, polynomial trends and nonlinear least squares | [Fit a decay curve](docs/least-squares.md) |

## Features

| Optional feature | What it enables |
| --- | --- |
| `minpack` | Levenberg-Marquardt fitting with MINPACK |
| `cuda` | Correlations on NVIDIA GPUs |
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
