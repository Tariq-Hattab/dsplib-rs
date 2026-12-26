# dsplib-graph-cluster

[![crates.io](https://img.shields.io/crates/v/dsplib-graph-cluster.svg)](https://crates.io/crates/dsplib-graph-cluster)
[![docs.rs](https://docs.rs/dsplib-graph-cluster/badge.svg)](https://docs.rs/dsplib-graph-cluster/latest/dsplib_graph_cluster/)

Community detection and block models for undirected graphs.

[Get started with dsplib-graph-cluster](docs/getting-started.md)

## Table of contents

| Topic | Content | Examples |
| --- | --- | --- |
| Communities | Leiden clustering by modularity | [Split a graph into two groups](docs/getting-started.md) |
| Partitions | Degree-corrected block models and optional Infomap | [Cluster a weighted graph](docs/leiden.md) |

## Features

| Optional feature | What it enables |
| --- | --- |
| `infomap` | Two-level community detection with Infomap |
| `libleidenalg` | Leiden clustering with libleidenalg and igraph |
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
