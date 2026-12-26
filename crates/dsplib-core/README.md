# dsplib-core

[![crates.io](https://img.shields.io/crates/v/dsplib-core.svg)](https://crates.io/crates/dsplib-core)
[![docs.rs](https://docs.rs/dsplib-core/badge.svg)](https://docs.rs/dsplib-core/latest/dsplib_core/)

Sample layouts, windowed reads and limits on parallel work.

[Get started with dsplib-core](docs/getting-started.md)

## Table of contents

| Topic | Content | Examples |
| --- | --- | --- |
| Channels | Planar and interleaved samples | [Read a recording](docs/getting-started.md) |
| Windows | Channel selection and reusable sample buffers | [Read a window](docs/samples.md) |
| Execution | Worker pools, job sizes and memory limits | [Limit parallel work](docs/worker-limits.md) |

## Features

| Optional feature | What it enables |
| --- | --- |
| `cuda` | NVIDIA driver support for GPU operations |
| `schemars` | JSON Schema support for sample layouts |

## Documentation

- [Methods and their references](../../docs/methods.md)
- [Numerical validation](../../docs/validation.md)
- [Differences from the reference packages](../../docs/differences.md)
- [Changelog](CHANGELOG.md)
- [Building](../../docs/building.md) and [testing](../../docs/testing.md)
- [Contributing](../../CONTRIBUTING.md)

## License

[AGPL-3.0-or-later](LICENSES/AGPL-3.0-or-later.txt).
