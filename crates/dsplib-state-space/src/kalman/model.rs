// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The matrices of a linear state-space model.

use serde::{Deserialize, Serialize};

use super::DenseMatrix;
use crate::{DspError, Result};
use dsplib_core::invalid;

/// A discrete, linear, time-invariant state-space model.
///
/// ```text
/// x[k+1] = F x[k] + w[k]
/// y[k]   = H x[k] + v[k]
/// ```
/// where:
/// - `k` counts time steps.
/// - `x` is the hidden state and `y` is the measurement, each in its own physical units.
/// - `F` predicts the next state. `H` maps the state to measurement units.
/// - `w` is process noise in state units, with covariance `Q`.
/// - `v` is measurement noise in measurement units, with covariance `R`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LinearStateSpaceModel {
    /// State transition matrix `F`.
    pub transition: DenseMatrix,
    /// Process-noise covariance `Q`.
    pub process_noise: DenseMatrix,
    /// Observation matrix `H`.
    pub observation: DenseMatrix,
    /// Measurement-noise covariance `R`.
    pub measurement_noise: DenseMatrix,
    /// Initial state mean.
    pub initial_state: Vec<f64>,
    /// Initial state covariance.
    pub initial_covariance: DenseMatrix,
}

impl LinearStateSpaceModel {
    /// Validates and constructs a model.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the state or observation
    /// dimension is zero, `transition` is not square, a covariance or
    /// `observation` has a shape that does not match the state or observation
    /// dimension, `initial_state` has a length other than the state dimension,
    /// or corresponding entries `a` and `b` across a covariance diagonal
    /// differ by more than `1e-12 * max(1, abs(a), abs(b))`.
    ///
    /// Returns [`DspError::NonFinite`] when `initial_state` holds a NaN or
    /// an infinity.
    ///
    /// # Panics
    ///
    /// Panics when a covariance holds fewer values than `rows * cols`. Only a
    /// deserialized matrix that skipped [`DenseMatrix::validate`] can.
    pub fn new(
        transition: DenseMatrix,
        process_noise: DenseMatrix,
        observation: DenseMatrix,
        measurement_noise: DenseMatrix,
        initial_state: Vec<f64>,
        initial_covariance: DenseMatrix,
    ) -> Result<Self> {
        let state = transition.rows();
        let observations = observation.rows();
        if state == 0 || observations == 0 {
            return Err(invalid(
                "state-space models need at least one state and observation",
            ));
        }
        if transition.cols() != state {
            return Err(invalid("state transition matrix must be square"));
        }
        if process_noise.rows() != state || process_noise.cols() != state {
            return Err(invalid(
                "process-noise covariance shape does not match the state",
            ));
        }
        if observation.cols() != state {
            return Err(invalid("observation matrix width does not match the state"));
        }
        if measurement_noise.rows() != observations || measurement_noise.cols() != observations {
            return Err(invalid(
                "measurement-noise covariance shape does not match the observations",
            ));
        }
        if initial_state.len() != state {
            return Err(invalid(
                "initial state length does not match the transition matrix",
            ));
        }
        if !initial_state.iter().all(|value| value.is_finite()) {
            return Err(DspError::NonFinite("initial state"));
        }
        if initial_covariance.rows() != state || initial_covariance.cols() != state {
            return Err(invalid("initial covariance shape does not match the state"));
        }
        validate_symmetric(&process_noise, "process-noise covariance")?;
        validate_symmetric(&measurement_noise, "measurement-noise covariance")?;
        validate_symmetric(&initial_covariance, "initial covariance")?;
        Ok(Self {
            transition,
            process_noise,
            observation,
            measurement_noise,
            initial_state,
            initial_covariance,
        })
    }

    /// Returns the number of latent state variables.
    #[must_use]
    pub const fn state_dimension(&self) -> usize {
        self.transition.rows
    }

    /// Returns the number of measured variables.
    #[must_use]
    pub const fn observation_dimension(&self) -> usize {
        self.observation.rows
    }
}

fn validate_symmetric(matrix: &DenseMatrix, name: &'static str) -> Result<()> {
    if matrix.rows() != matrix.cols() {
        return Err(invalid(format!("{name} must be square")));
    }
    for row in 0..matrix.rows() {
        for col in 0..row {
            let left = matrix.get(row, col);
            let right = matrix.get(col, row);
            let scale = left.abs().max(right.abs()).max(1.0);
            if (left - right).abs() > 1e-12 * scale {
                return Err(invalid(format!("{name} must be symmetric")));
            }
        }
    }
    Ok(())
}
