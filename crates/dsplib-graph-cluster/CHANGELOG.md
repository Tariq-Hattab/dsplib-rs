# dsplib-graph-cluster changelog

## 0.2.0

- `UndirectedGraph` supplies a common input for Leiden, Infomap and block models.
- Infomap uses the same seeded node order across C++ standard libraries.
- Infomap rounds products before addition to keep trial codelengths
  consistent across CPUs.

## Before separate crate versions

### 2026-12-24 (dsplib 0.8.0)

#### Breaking changes

- `leiden` and `degree_corrected_sbm` can give different partitions for the same seed.

#### Fixed

- `leiden` follows the seeded moves of libleidenalg.
- `degree_corrected_sbm` explores additional splits before accepting a partition.
- Merging repeated edges returns an error if the total weight overflows.

### 2026-12-20 (dsplib 0.7.0)

#### Added

- `leiden`, `infomap` and `degree_corrected_sbm` detect communities in undirected graphs.
