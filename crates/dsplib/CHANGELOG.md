# dsplib changelog

## 0.8.0

- The `dsplib` crate re-exports the public APIs of the individual crates.

### Changed

- The default build includes graph clustering. The `libleidenalg` feature
  selects libleidenalg and igraph for Leiden. The `infomap` feature
  enables two-level clustering with Infomap.
- The Cargo features `schema`, `time-frequency-arrow`, `time-frequency-cuda`
  and `time-frequency-opencl` are now `schemars`, `arrow`, `cuda` and `opencl`.
