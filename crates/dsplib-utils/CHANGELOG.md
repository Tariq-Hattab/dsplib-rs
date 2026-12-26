# dsplib-utils changelog

## 0.2.0

### Added

- `blocked_pairwise_sum_mapped` applies a function to samples in parallel
  and adds the block sums in input order.
- `derivative` uses centered differences inside each channel and one-sided
  differences at the endpoints. `rectify` takes the absolute value of each sample.

## Before separate crate versions

### 2026-11-17 (dsplib 0.6.0)

#### Added

- `simpson` integrates samples with Simpson's rule.

### 2026-10-30 (dsplib 0.4.0)

#### Fixed

- `cholesky` rejects incorrect matrix dimensions before writing to the output.
