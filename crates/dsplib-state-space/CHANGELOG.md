# dsplib-state-space changelog

## 0.3.0

- The crate groups Kalman filters, smoothing and regression.

### Fixed

- Kalman regression rejects invalid noise variances and skips the unused
  smoothing step after the final observation.

## Before separate crate versions

### 2026-12-24 (dsplib 0.8.0)

#### Fixed

- Kalman updates reject nonfinite states before storing them.

### 2026-10-08 (dsplib 0.3.0)

#### Added

- `iterated_update` handles nonlinear observations in a Kalman filter.

### 2026-09-20 (dsplib 0.2.0)

#### Added

- `LinearKalmanFilter` estimates states from linear observations. `rts_smooth` applies
  Rauch-Tung-Striebel smoothing.
