# Numerical validation

For comparisons that need a recording,
see the [test dataset](testing.md#test-dataset) and [GPU tests](testing.md#gpu-tests).

## Repeat a comparison

From the workspace root, verify the bundled files against the
[data lock](../crates/dsplib/tests/data/data-lock.json) and run the
35 Fourier resampling cases.

```sh
cargo test --locked -p dsplib --test data_lock
cargo test --locked -p dsplib-multirate --test resample_fourier_vs_scipy -- --nocapture
```

The `MEASURED` lines give the largest absolute errors for `f64` samples,
complex samples and sample times. The test divides each complex error
by the input frame count before taking the maximum.

On x86-64 Linux with Rust 1.95.0, the largest errors across the 35 cases
were `3.11e-15` for `f64` samples and `1.00e-16` for complex samples
after scaling. The sample times matched exactly.

For other comparisons, use `cargo test --locked -p <crate> --test <file-stem>`.
For Simpson's rule, run `cargo test --locked -p dsplib-utils --lib integrate`.

Compare the Rust Leiden solver with NetworkX or test [libleidenalg and Infomap](building.md#native-solvers).

```sh
cargo test --locked -p dsplib-graph-cluster --test leiden_vs_networkx
cargo test --locked -p dsplib-graph-cluster --features infomap,libleidenalg --test leiden_vs_networkx --test infomap_trials
```

## Reference tests and tolerances

`M` is the largest absolute value in the reference array. The Kalman
test computes its reference with a second Rust implementation. Graph
tests compare group membership regardless of label numbering.

| Test | Reference | Required agreement |
| --- | --- | --- |
| [Savitzky-Golay filtering](../crates/dsplib-filter/tests/savgol_vs_scipy.rs) | SciPy 1.17.1 | Absolute error below `1e-10 * max(M, 1e-300)` per output or coefficient array. An all-zero reference signal requires exact zeros. |
| [Fourier resampling](../crates/dsplib-multirate/tests/resample_fourier_vs_scipy.rs) | SciPy 1.17.1 | Absolute error at most `1e-12` for `f64` samples, `1e-12` times the input frame count for complex samples and `1e-15` for sample times. |
| [Array and function windows](../crates/dsplib-multirate/tests/resample_fft_vs_mne.rs) | MNE 1.11.0 | The largest absolute sample error after Fourier resampling stays below `1e-12` for both windows. |
| [Welch segments](../crates/dsplib-spectrum/tests/welch_segments_vs_scipy_mne.rs) | SciPy 1.17.1 and MNE 1.11.0 | Each power and each `re` or `im` component of the transform agrees within `1e-12 * M`. The test also checks which channels give NaN spectra. |
| [Band power](../crates/dsplib-spectrum/tests/band_power_vs_yasa.rs) | YASA 0.6.5 and SciPy 1.17.1 | Exact absolute and relative powers, including bands with gaps. |
| [Discrete wavelets](../crates/dsplib-time-frequency/tests/dwt_modes_vs_pywt.rs) | PyWavelets 1.8.0 | For each reference coefficient or reconstructed sample `r`, the absolute error is at most `1e-12 * max(1, abs(r))`. The boundary tests also check 20 inputs that PyWavelets rejects. |
| [Custom Picard densities](../crates/dsplib-decomposition/tests/ica_custom_density.rs) | python-picard 0.8.2 | Each unmixing coefficient differs by less than `5e-12`. |
| [Sparse nonnegative matrix factorization](../crates/dsplib-decomposition/tests/nmf_csr_vs_sklearn.rs) | scikit-learn 1.9.1 | Absolute error below `1e-9` for all 90 factor entries, five reconstruction errors and 20 transformed values. |
| [Nonnegative matrix factorization](../crates/dsplib-decomposition/tests/nmf_vs_sklearn.rs) | scikit-learn 1.9.1 | Absolute error below `1e-9 * M` for each factor and transform, or below `1e-9` when `M` is zero. Exact iteration counts. |
| [Partial correlations](../crates/dsplib-stats/tests/precision_matrix_vs_numpy.rs) | NumPy 1.26.4 | Each partial correlation differs by less than `1e-12` in absolute value on four covariance matrices. |
| [Kalman filtering and smoothing](../crates/dsplib-state-space/tests/kalman.rs) | kalmanfilt 0.3.0 | For time-varying transitions, absolute errors must be below `1e-10` for filtered means and covariances and below `1e-9` for smoothed means. |
| [Sample layout](../crates/dsplib-core/tests/mem_layout.rs) | Known channel and frame order | Conversion from interleaved to planar samples and back preserves every value. Window reads reject a source that reverses the channel order. |
| [Interpolation](../crates/dsplib-interpolate/tests/pchip_and_sinc.rs) | SciPy PCHIP | In each of eight cases the largest absolute error is below `1e-14` times the largest absolute input value. |
| [Windows](../crates/dsplib-tapers/tests/windows_vs_scipy.rs) | SciPy | Exact length and absolute error below `1e-12` for every value. |
| [Wavelet catalog](../crates/dsplib-wavelets/tests/catalog.rs) | PyWavelets | Discrete wavelets match the reference filter length, orthogonality, linear phase and vanishing moments. |
| [Simpson's rule](../crates/dsplib-utils/src/integrate.rs) | SciPy 1.17.1 | All five integrals match bit for bit at a sample spacing of 0.25. |
| [Nonlinear least squares](../crates/dsplib-stats/tests/least_squares_vs_scipy.rs) | SciPy 1.17.1 | In `every_setting_matches_reference`, the largest parameter error is at most `1e-6 * max(1, M)`. Cost error is at most `1e-9 * max(1e-6, abs(reference cost))`. |
| [Custom loss and grouped differences](../crates/dsplib-stats/tests/least_squares_vs_scipy.rs) | SciPy 1.17.1 | For the weighted Cauchy loss, absolute parameter errors stay below `1e-6` and relative cost errors below `1e-9`. With the same LSMR settings, grouped and ungrouped fits agree exactly. |
| [Sparse Jacobians](../crates/dsplib-stats/tests/sparse_jacobian_vs_scipy.rs) | SciPy 1.17.1 | For bounded, scaled and rank-deficient problems, absolute error in identifiable parameters or sums is at most `1e-6`. Relative cost error is at most `2e-8`. |
| [Leiden](../crates/dsplib-graph-cluster/tests/leiden_vs_networkx.rs) | Exhaustive partitions of NetworkX karate club subgraphs | At least one of 64 seeds per graph reaches an optimal partition. The reported modularity differs from the recomputed value by less than `1e-12`. |
| [Two-block model](../crates/dsplib-graph-cluster/tests/leiden_vs_networkx.rs) | Exhaustive two-block partitions | Each of 64 seeds reaches an optimum on these subgraphs. The recomputed log likelihood differs from the reference by less than `1e-12`. |
| [Two-level Infomap](../crates/dsplib-graph-cluster/tests/infomap_trials.rs) | Infomap 2.16.1 | On the standard cases the groups and trial codelengths match exactly. The returned partition's codelength differs by at most `1e-14` times the reference. |
