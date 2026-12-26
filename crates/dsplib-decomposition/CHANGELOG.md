# dsplib-decomposition changelog

## 0.6.0

- The crate groups PCA, ICA, canonical correlation analysis and matrix factorization.

### Added

- Nonnegative matrix factorization accepts compressed sparse rows.
- Picard accepts a custom source density.

## Before separate crate versions

### 2026-12-24 (dsplib 0.8.0)

#### Breaking changes

- `Nmf::transform` returns an `NmfTransform` with the weights, iteration count and
  convergence status. Read the weights from `w`.

#### Added

- `Nmf::converged` reports whether the fit converged.
- `zca` whitens data while keeping the output close to the original channels.

### 2026-12-20 (dsplib 0.7.0)

#### Added

- `Nmf` factors a nonnegative matrix into weights and components.
- `fit_vmf_mixture` clusters directions with a mixture of von Mises-Fisher distributions.
- `log_bessel_i` computes the logarithm of the modified Bessel function of the first kind.

### 2026-11-17 (dsplib 0.6.0)

#### Breaking changes

- FastICA whitens with principal components of unit variance. Select
  `FastIcaWhitening::Symmetric` for the earlier behavior.

#### Added

- `IncrementalPca` fits principal components in batches.
- Randomized and ARPACK solvers compute a subset of principal components.
- `ica` accepts a starting matrix and settings for each method.
- `dss_from_covariances` and `dss_from_trials` perform denoising source separation.

#### Performance

- FastICA, Picard and extended Infomax evaluate `tanh` four values at a time.

### 2026-10-30 (dsplib 0.4.0)

#### Added

- `cca_separation` performs canonical correlation analysis. Denoising source separation
  extracts reproducible components.

### 2026-10-08 (dsplib 0.3.0)

#### Added

- `ica` supports Infomax, FastICA and Picard for independent component analysis.

### 2026-09-20 (dsplib 0.2.0)

#### Added

- Principal component analysis (PCA) reduces the number of dimensions in a dataset.
