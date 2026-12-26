// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Least-squares design of finite impulse response (FIR) filters, as SciPy's `firls`. Cholesky
//! factorization solves the Toeplitz-plus-Hankel system. A singular or ill-conditioned system
//! takes the minimum-norm solution from an eigendecomposition.

use serde::{Deserialize, Serialize};

use crate::Result;
use dsplib_core::invalid;
use dsplib_utils::linalg::{cholesky, cholesky_solve};

/// A band list and the filter that minimizes integrated weighted squared error over those bands.
///
/// Gain is linear within each band. Like SciPy's `firls`, the design takes the minimum-norm
/// solution of its linear system when several filters fit equally well.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LeastSquaresFir {
    /// Number of taps, odd.
    pub taps: usize,
    /// Each band's start and end in hertz. The bands rise without overlap, each
    /// wider than zero and within zero to Nyquist.
    pub bands_hz: Vec<[f64; 2]>,
    /// The gain wanted at each band's start and end, zero or more.
    pub gains: Vec<[f64; 2]>,
    /// Sets a nonnegative weight for each band's error. An empty list gives every band weight
    /// one.
    pub weights: Vec<f64>,
    /// Sampling rate in hertz. Nyquist is half of it.
    pub sample_rate_hz: f64,
    /// The largest `taps` this design builds. A stored design without it
    /// takes [`crate::DEFAULT_FIR_TAP_LIMIT`].
    #[serde(default = "crate::primitives::design::fir::window::default_fir_tap_limit")]
    pub max_taps: usize,
}

/// The reciprocal 1-norm condition number of the symmetric positive definite
/// `matrix`, from its Cholesky `factor`, by Hager's estimate of the norm of the
/// inverse.
fn reciprocal_condition(matrix: &[f64], factor: &[f64], size: usize) -> f64 {
    let norm = (0..size)
        .map(|column| {
            (0..size)
                .map(|row| matrix[row * size + column].abs())
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    let solve = |vector: &[f64]| {
        let mut solved = vector.to_vec();
        cholesky_solve(factor, &mut solved, size);
        solved
    };
    let one_norm = |vector: &[f64]| vector.iter().map(|value| value.abs()).sum::<f64>();
    let mut x = vec![1.0 / size as f64; size];
    let mut estimate = 0.0;
    for _ in 0..5 {
        let y = solve(&x);
        let next = one_norm(&y);
        if next <= estimate {
            break;
        }
        estimate = next;
        let signs: Vec<f64> = y.iter().map(|value| value.signum()).collect();
        // The inverse is symmetric: its transpose solve is the same solve.
        let z = solve(&signs);
        let (index, largest) = z
            .iter()
            .enumerate()
            .fold((0, 0.0_f64), |best, (index, value)| {
                if value.abs() > best.1 {
                    (index, value.abs())
                } else {
                    best
                }
            });
        let along: f64 = z.iter().zip(&x).map(|(a, b)| a * b).sum();
        if largest <= along {
            break;
        }
        x = vec![0.0; size];
        x[index] = 1.0;
    }
    // Hager's alternating test vector, which catches what the iteration misses.
    let alternating: Vec<f64> = (0..size)
        .map(|index| {
            let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
            sign * (1.0 + index as f64 / (size.max(2) - 1) as f64)
        })
        .collect();
    let estimate = estimate.max(2.0 * one_norm(&solve(&alternating)) / (3.0 * size as f64));
    if !(estimate.is_finite() && norm > 0.0) {
        return 0.0;
    }
    1.0 / (norm * estimate)
}

/// Solves `matrix x = right` by least squares, choosing the solution with the shortest length.
/// Keep eigenvalues above machine epsilon times the largest eigenvalue.
fn least_norm_solution(matrix: &[f64], right: &[f64], size: usize) -> Result<Vec<f64>> {
    let decomposition = faer::Mat::from_fn(size, size, |row, column| matrix[row * size + column])
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|error| {
            crate::DspError::Kernel(format!(
                "the least-squares eigendecomposition failed: {error:?}"
            ))
        })?;
    let values: Vec<f64> = decomposition.S().column_vector().iter().copied().collect();
    let vectors = decomposition.U();
    let largest = values
        .iter()
        .fold(0.0_f64, |most, value| most.max(value.abs()));
    let mut solution = vec![0.0; size];
    for (direction, value) in values.iter().enumerate() {
        if value.abs() <= f64::EPSILON * largest {
            continue;
        }
        let projection: f64 = (0..size)
            .map(|row| vectors[(row, direction)] * right[row])
            .sum();
        for (row, slot) in solution.iter_mut().enumerate() {
            *slot += vectors[(row, direction)] * projection / value;
        }
    }
    Ok(solution)
}

/// `sin(pi x) / (pi x)`, one at zero.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let scaled = std::f64::consts::PI * x;
        scaled.sin() / scaled
    }
}

impl LeastSquaresFir {
    fn validate(&self) -> Result<()> {
        if !(self.sample_rate_hz.is_finite() && self.sample_rate_hz > 0.0) {
            return Err(invalid("sampling rate must be a positive frequency"));
        }
        if self.taps.is_multiple_of(2) || self.taps > self.max_taps {
            return Err(invalid(format!(
                "a least-squares design needs an odd tap count up to its max_taps of {}, not {}",
                self.max_taps, self.taps
            )));
        }
        if self.bands_hz.is_empty() || self.gains.len() != self.bands_hz.len() {
            return Err(invalid(
                "give at least one band, and one gain pair per band",
            ));
        }
        if !self.weights.is_empty() && self.weights.len() != self.bands_hz.len() {
            return Err(invalid("give one weight per band, or none"));
        }
        let nyquist = self.sample_rate_hz / 2.0;
        for (index, [start, end]) in self.bands_hz.iter().enumerate() {
            if !(start.is_finite() && end.is_finite() && *start >= 0.0 && *end <= nyquist) {
                return Err(invalid(format!(
                    "every band must lie between zero and the Nyquist frequency ({nyquist} Hz)"
                )));
            }
            if end <= start {
                return Err(invalid(format!("band {index} has no width")));
            }
            if index > 0 && self.bands_hz[index - 1][1] > *start {
                return Err(invalid("the bands must be in order and must not overlap"));
            }
        }
        if self
            .gains
            .iter()
            .flatten()
            .chain(&self.weights)
            .any(|value| !(value.is_finite() && *value >= 0.0))
        {
            return Err(invalid("gains and weights must be finite and not negative"));
        }
        Ok(())
    }

    /// Computes the filter's coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the
    /// sampling rate is not positive and finite, when `taps` is even or above
    /// `max_taps`, when the matrix size overflows, when there is no band or the gain or
    /// weight lists differ in length from the bands, when a band exceeds Nyquist, starts below
    /// zero, has no width, or
    /// overlaps the one before it, or when a gain or weight is negative or not
    /// finite. Returns [`DspError::Kernel`](crate::DspError::Kernel) when the
    /// eigendecomposition of a system without a unique solution fails, and
    /// [`DspError::NonFinite`](crate::DspError::NonFinite) when a coefficient is NaN or infinite.
    pub fn coefficients(&self) -> Result<Vec<f64>> {
        self.validate()?;
        let half = (self.taps - 1) / 2;
        let size = half + 1;
        dsplib_core::execution::bytes(size.saturating_mul(size), size_of::<f64>())?;
        let nyquist = self.sample_rate_hz / 2.0;
        let bands: Vec<[f64; 2]> = self
            .bands_hz
            .iter()
            .map(|[start, end]| [start / nyquist, end / nyquist])
            .collect();
        let weight = |band: usize| self.weights.get(band).copied().unwrap_or(1.0);

        // q(n): the weight integrated against cos(pi n f), for n up to taps - 1.
        let q: Vec<f64> = (0..self.taps)
            .map(|n| {
                let n = n as f64;
                bands
                    .iter()
                    .enumerate()
                    .map(|(band, [start, end])| {
                        (sinc(end * n) * end - sinc(start * n) * start) * weight(band)
                    })
                    .sum()
            })
            .collect();
        let mut matrix = vec![0.0; size * size];
        for row in 0..size {
            for column in 0..size {
                matrix[row * size + column] = q[row.abs_diff(column)] + q[row + column];
            }
        }

        // b(n): the wanted response, a line through each band, against cos(pi n f).
        let mut right: Vec<f64> = (0..size)
            .map(|n| {
                bands
                    .iter()
                    .zip(&self.gains)
                    .enumerate()
                    .map(|(band, ([start, end], [first, last]))| {
                        let slope = (last - first) / (end - start);
                        let offset = first - start * slope;
                        let at = |f: f64| {
                            let mut value = f * (slope * f + offset) * sinc(f * n as f64);
                            if n == 0 {
                                value -= slope * f * f / 2.0;
                            } else {
                                let angle = std::f64::consts::PI * n as f64;
                                value += slope * (angle * f).cos() / (angle * angle);
                            }
                            value
                        };
                        (at(*end) - at(*start)) * weight(band)
                    })
                    .sum()
            })
            .collect();

        // Solve by Cholesky factorization. Take the least-norm solution when it fails or
        // when the reciprocal condition is below machine epsilon. SciPy uses LAPACK's
        // `gelsy` there.
        let mut factor = vec![0.0; size * size];
        if cholesky(&matrix, &mut factor, size).is_ok()
            && reciprocal_condition(&matrix, &factor, size) >= f64::EPSILON
        {
            cholesky_solve(&factor, &mut right, size);
        } else {
            right = least_norm_solution(&matrix, &right, size)?;
        }
        let mut taps = Vec::with_capacity(self.taps);
        taps.extend(right[1..].iter().rev());
        taps.push(2.0 * right[0]);
        taps.extend(&right[1..]);
        if !taps.iter().all(|value| value.is_finite()) {
            return Err(crate::DspError::NonFinite("least-squares design"));
        }
        Ok(taps)
    }

    /// The filter's constant group delay, in samples.
    #[must_use]
    pub fn group_delay_samples(&self) -> f64 {
        (self.taps as f64 - 1.0) / 2.0
    }
}
