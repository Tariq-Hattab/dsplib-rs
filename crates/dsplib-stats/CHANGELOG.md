# dsplib-stats changelog

## 0.6.0

- The crate groups descriptive statistics, distributions, covariance and regression.

### Added

- Nonlinear least squares accepts custom losses and sparse Jacobian patterns.
  Independent columns share residual evaluations. Both trust region methods
  store only the listed derivatives.

### Changed

- Import nonlinear least squares from `dsplib_stats::least_squares`.
  The default `Auto` solver selects LSMR for sparse Jacobians and an
  exact decomposition for dense ones.

### Fixed

- Dogbox continues optimizing free variables when a Newton step lands
  exactly on a bound. Residuals and cost now refer to the same point.
- Trust region reflective fits handle one variable with sparse derivatives.
- Dense and sparse least-squares fits use fused multiply-add operations
  to reduce rounding in dot products.

## Before separate crate versions

### 2026-12-24 (dsplib 0.8.0)

#### Added

- `covariances` offers ten covariance and correlation estimators.
- `precision_matrix` computes inverse covariance. `graphical_lasso` estimates a sparse
  inverse and `partial_correlation` measures conditional associations.
- `mean_riemann`, `distance_riemann` and `geodesic_riemann` compute means, distances and
  geodesics of covariance matrices. `tangent_space` and `untangent_space` map between
  matrices and tangent vectors.
- Spearman rank correlation runs on CPUs and NVIDIA GPUs.

#### Fixed

- `iqr` accepts percentiles in either order.
- Huber covariance gives each sample the same weight when the clean fraction is one.
- Fisher transforms stay finite when the correlation limit rounds to one in single
  precision.
- `pearson` returns NaN for empty inputs, unequal lengths or nonfinite values.

### 2026-12-20 (dsplib 0.7.0)

#### Added

- Blocked Pearson correlation computes correlations between matrix rows on CPUs and NVIDIA
  GPUs.

### 2026-11-17 (dsplib 0.6.0)

#### Added

- `iqr` and `median_abs_deviation` measure spread.
- `least_squares` fits nonlinear models with bounds and robust losses.

### 2026-11-07 (dsplib 0.5.0)

#### Added

- `OrderSearch` and `MedianDeviationSearch` compute exact quantiles and median deviations
  across blocks.
- `fit_clean_distribution` estimates the distribution of the clean part of a contaminated
  signal.

### 2026-10-30 (dsplib 0.4.0)

#### Added

- Quantile estimates support NumPy and MATLAB definitions.

### 2026-10-08 (dsplib 0.3.0)

#### Added

- `RunningStandardizer` standardizes data as it arrives.
- Regression removes polynomial trends and contributions from reference signals.
