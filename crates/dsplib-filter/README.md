# dsplib-filter

[![crates.io](https://img.shields.io/crates/v/dsplib-filter.svg)](https://crates.io/crates/dsplib-filter)
[![docs.rs](https://docs.rs/dsplib-filter/badge.svg)](https://docs.rs/dsplib-filter/latest/dsplib_filter/)

Digital filter design, filtering, smoothing and trend removal.

[Get started with dsplib-filter](docs/getting-started.md)

## Table of contents

| Topic | Content | Examples |
| --- | --- | --- |
| Design | Passbands, stopbands and notch filters | [Remove a fast oscillation](docs/getting-started.md) |
| Filtering | Single passes, forward-backward filters and streams | [Carry filter state across blocks](docs/apply.md#carry-filter-state-across-blocks) |
| Trends | Piecewise and robust detrending | [Remove a trend across a jump](docs/detrend.md) |

## Features

| Optional feature | What it enables |
| --- | --- |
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
