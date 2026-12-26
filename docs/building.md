# Building

Use Rust 1.95 or newer. From the [workspace root](../Cargo.toml), build
the default CPU library and open its API documentation.

```sh
cargo build --locked --release
cargo doc --locked --no-deps --open
```

Cargo selects `dsplib` by default. Add `--workspace` to build every crate.

## Default features

Replace `-` with `_` in module names. For example, the `time-frequency`
feature enables `dsplib::time_frequency`.

| Default feature | What it enables |
| --- | --- |
| `filter` | Filter design, filtering and smoothing |
| `resample` | Sampling rate changes. Also enables `filter`. |
| `time-frequency` | Short-time Fourier, continuous wavelet and Hilbert transforms |
| `spectrum` | Spectra and peak detection. Also enables `time-frequency`. |
| `decomposition` | Component analysis and source separation |
| `state-space` | Kalman filters and smoothers |
| `graph-cluster` | Leiden clustering and the degree-corrected block model |

With `--no-default-features`, `dsplib` exposes `stream`, `execution`,
`detrend`, `dwt`, `wavelets`, `interpolate`, `stats`, `correlation` and `utils`.
To build the filter documentation, enable `filter`. The
[getting-started example](../crates/dsplib/docs/getting-started.md)
also needs `spectrum`.

```sh
cargo doc --locked --no-deps --no-default-features --features filter
cargo test --locked --doc --no-default-features --features filter,spectrum
```

## Native solvers

On `dsplib`, either `infomap` or `libleidenalg` enables `graph-cluster`,
and `arpack` enables `decomposition`. Each solver feature also works
directly on its crate.

| Feature | Implementation | Build tools | Offline input |
| --- | --- | --- | --- |
| `infomap` | [Infomap 2.16.1](../crates/dsplib-graph-cluster/src/infomap/CMakeLists.txt) | CMake 3.20 or newer and C++17 | `DSPLIB_INFOMAP_ARCHIVE` points to `infomap-2.16.1.tar.gz` |
| `libleidenalg` | [libleidenalg 0.13.0 and igraph 1.0.0](../crates/dsplib-graph-cluster/src/leiden/CMakeLists.txt) | CMake 3.23 or newer, C and C++17 | `DSPLIB_LEIDEN_ARCHIVE` points to the 0.13.0 tag archive and `DSPLIB_IGRAPH_ARCHIVE` to `igraph-1.0.0.tar.gz` |
| `arpack` | [ARPACK-NG from igraph 1.0.0](../crates/dsplib-decomposition/src/pca/arpack/CMakeLists.txt) for PCA, GPL code | CMake 3.23 or newer, C and C++17 | `DSPLIB_IGRAPH_ARCHIVE` points to the same igraph archive |
| `minpack` | [SciPy 1.17.1 MINPACK](../crates/dsplib-stats/src/least_squares/lm/build.rs) for Levenberg-Marquardt | C compiler and curl for downloads | `DSPLIB_MINPACK_SOURCE` points to `scipy/optimize/__minpack.c` |

For an offline build, cache the Cargo dependencies and set the variables
for each selected solver to absolute paths. Cargo's `--offline` flag
doesn't prevent CMake or curl from downloading missing sources. The linked
build files give the source URLs and SHA-256 digests.

Cargo combines feature requests for the same build of a crate.
If a dependency enables `libleidenalg`, every call to `leiden` uses
libleidenalg and igraph. With `minpack`, all Levenberg-Marquardt fits
use SciPy's version of MINPACK.
The default least-squares solver uses the trust region reflective method.
For principal component analysis, enable `arpack` and select `PcaSolver::Arpack`.

ARPACK and libleidenalg both use parts of igraph. Run the
[linkage test](../crates/dsplib-graph-cluster/tests/native_linkage.rs) to check
that both solvers work in one executable.

```sh
cargo test --locked -p dsplib-graph-cluster -p dsplib-decomposition --features dsplib-graph-cluster/libleidenalg,dsplib-decomposition/arpack --test native_linkage -- --ignored
```

## GPU and storage

- `cuda` enables blocked correlations. The backend loads the NVIDIA driver,
  cuBLAS and NVRTC at runtime. With `time-frequency`, the CUDA wavelet
  backend uses the driver, cuFFT and NVRTC.
- `opencl` builds the C++17 wavelet adapter. Set `DSPLIB_VKFFT_SDK` to
  the absolute path of the VkFFT 1.3.4 directory containing `LICENSE`
  and `vkFFT/vkFFT.h`. The [build script](../crates/dsplib-time-frequency/build.rs)
  checks the file count and digest of the license and headers.
- For OpenCL, supply headers and a linkable OpenCL library. Set
  `DSPLIB_OPENCL_INCLUDE` to the directory containing `CL/cl.h` and
  `CL/cl_ext.h` and `DSPLIB_OPENCL_LIB_DIR` to the library directory if
  the toolchain needs search paths. If `CUDA_PATH` is set, the build can also
  find headers in `CUDA_PATH/include` and Windows libraries in `CUDA_PATH/lib/x64`.
  `dsplib::opencl_devices` lists the CPUs and GPUs that OpenCL reports.
  Each device must support double precision and the `cl_khr_device_uuid` extension.
- `arrow` with `time-frequency` enables Arrow IPC coefficient storage.
  `schemars` enables JSON schemas for supported types.

With defaults off, enable `time-frequency` to expose the wavelet backend
through `dsplib`.

```sh
cargo build --locked --no-default-features --features time-frequency,opencl
```
