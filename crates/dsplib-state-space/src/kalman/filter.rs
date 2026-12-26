// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The linear Kalman filter. Each step uses constant memory.

use faer::prelude::Solve;
use faer::{Mat, Side};

use super::matrix::{
    add_in_place, column, ensure_finite, ensure_finite_values, symmetrize, vector,
};
use super::{DenseMatrix, LinearStateSpaceModel};
use crate::{DspError, Result};
use dsplib_core::invalid;

/// One filtered sample and the quantities needed for diagnostics or smoothing.
#[derive(Debug, Clone, PartialEq)]
pub struct KalmanStep {
    /// Predicted state before seeing this observation.
    pub predicted_state: Vec<f64>,
    /// Predicted covariance before seeing this observation.
    pub predicted_covariance: DenseMatrix,
    /// Observation minus its predicted value.
    pub innovation: Vec<f64>,
    /// Innovation covariance.
    pub innovation_covariance: DenseMatrix,
    /// Kalman gain used for the update.
    pub gain: DenseMatrix,
    /// Posterior state estimate.
    pub state: Vec<f64>,
    /// Posterior covariance.
    pub covariance: DenseMatrix,
}

/// A linear Kalman filter.
pub struct LinearKalmanFilter {
    model: LinearStateSpaceModel,
    transition: Mat<f64>,
    process_noise: Mat<f64>,
    observation: Mat<f64>,
    measurement_noise: Mat<f64>,
    state: Vec<f64>,
    covariance: Mat<f64>,
}

impl LinearKalmanFilter {
    /// Starts a filter at the model's initial state.
    ///
    /// # Panics
    ///
    /// Panics when a model matrix holds fewer values than `rows * cols`. Only
    /// a deserialized model that skipped [`LinearStateSpaceModel::new`] can.
    pub fn new(model: LinearStateSpaceModel) -> Self {
        let state = model.initial_state.clone();
        let transition = model.transition.as_faer();
        let process_noise = model.process_noise.as_faer();
        let observation = model.observation.as_faer();
        let measurement_noise = model.measurement_noise.as_faer();
        let covariance = model.initial_covariance.as_faer();
        Self {
            model,
            transition,
            process_noise,
            observation,
            measurement_noise,
            state,
            covariance,
        }
    }

    /// Returns the model used by this filter.
    #[must_use]
    pub const fn model(&self) -> &LinearStateSpaceModel {
        &self.model
    }

    /// Returns the current posterior state.
    #[must_use]
    pub fn state(&self) -> &[f64] {
        &self.state
    }

    /// Returns the current posterior covariance.
    #[must_use]
    pub fn covariance(&self) -> DenseMatrix {
        DenseMatrix::from_faer(&self.covariance)
    }

    /// Replaces the posterior mean and keeps the posterior covariance.
    ///
    /// Use it to apply a state constraint between updates.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `state` has a length other than
    /// the current state, and [`DspError::NonFinite`] when it holds a NaN
    /// or an infinity.
    pub fn replace_posterior_mean(&mut self, state: &[f64]) -> Result<()> {
        if state.len() != self.state.len() {
            return Err(invalid(
                "replacement posterior mean shape does not match the state",
            ));
        }
        ensure_finite_values(state, "replacement posterior mean")?;
        self.state.copy_from_slice(state);
        Ok(())
    }

    /// Runs one predict and update step with the model matrices.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `observation` has a length other
    /// than the observation dimension, or when a model matrix does not match
    /// the state.
    ///
    /// Returns [`DspError::NonFinite`] when the observation, state, innovation,
    /// gain or a covariance contains a NaN or an infinity. A failed step leaves
    /// the filter state and covariance unchanged.
    ///
    /// Returns [`DspError::Kernel`] when the innovation covariance has no
    /// Cholesky factor.
    pub fn step(&mut self, observation: &[f64]) -> Result<KalmanStep> {
        step_with_state(
            &mut self.state,
            &mut self.covariance,
            observation,
            (&self.transition, None),
            &self.process_noise,
            &self.observation,
            &self.measurement_noise,
        )
    }

    /// Runs one step with matrices that may change at each time point.
    ///
    /// Use it for time-varying autoregressive models. The caller can update
    /// the observation or transition matrix and keep the filter state.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `transition` or `process_noise`
    /// is not square with the state length, `observation_matrix` is not
    /// `observation.len()` by the state length, or `measurement_noise` is not
    /// square with `observation.len()`.
    ///
    /// Returns [`DspError::NonFinite`] and [`DspError::Kernel`] under
    /// the conditions of [`LinearKalmanFilter::step`].
    pub fn step_with_matrices(
        &mut self,
        observation: &[f64],
        transition: &Mat<f64>,
        process_noise: &Mat<f64>,
        observation_matrix: &Mat<f64>,
        measurement_noise: &Mat<f64>,
    ) -> Result<KalmanStep> {
        step_with_state(
            &mut self.state,
            &mut self.covariance,
            observation,
            (transition, None),
            process_noise,
            observation_matrix,
            measurement_noise,
        )
    }

    /// Runs [`LinearKalmanFilter::step_with_matrices`] with [`DenseMatrix`]
    /// arguments.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`LinearKalmanFilter::step_with_matrices`].
    ///
    /// # Panics
    ///
    /// Panics when a matrix holds fewer values than `rows * cols`. Only a
    /// deserialized matrix that skipped [`DenseMatrix::validate`] can.
    pub fn step_with_dense_matrices(
        &mut self,
        observation: &[f64],
        transition: &DenseMatrix,
        process_noise: &DenseMatrix,
        observation_matrix: &DenseMatrix,
        measurement_noise: &DenseMatrix,
    ) -> Result<KalmanStep> {
        let transition = transition.as_faer();
        let process_noise = process_noise.as_faer();
        let observation_matrix = observation_matrix.as_faer();
        let measurement_noise = measurement_noise.as_faer();
        self.step_with_matrices(
            observation,
            &transition,
            &process_noise,
            &observation_matrix,
            &measurement_noise,
        )
    }

    /// Runs one step from `predicted_state`, the result of a nonlinear state transition.
    ///
    /// `transition_jacobian` propagates only covariance. Pass the Jacobians as `transitions` to
    /// [`rts_smooth_time_varying`](crate::rts_smooth_time_varying).
    ///
    /// # Errors
    ///
    /// Returns the errors of [`LinearKalmanFilter::step_with_matrices`], where
    /// `transition_jacobian` takes the role of `transition`. Also returns
    /// [`DspError::Invalid`] when `predicted_state` has a length other
    /// than the state, and [`DspError::NonFinite`] when it holds a NaN or
    /// an infinity.
    pub fn step_with_transition_prediction(
        &mut self,
        observation: &[f64],
        predicted_state: &[f64],
        transition_jacobian: &Mat<f64>,
        process_noise: &Mat<f64>,
        observation_matrix: &Mat<f64>,
        measurement_noise: &Mat<f64>,
    ) -> Result<KalmanStep> {
        step_with_state(
            &mut self.state,
            &mut self.covariance,
            observation,
            (transition_jacobian, Some(predicted_state)),
            process_noise,
            observation_matrix,
            measurement_noise,
        )
    }

    /// Filters a history of observations and returns every step.
    ///
    /// # Errors
    ///
    /// Returns the first error of [`LinearKalmanFilter::step`]. The filter
    /// keeps the state of the steps before that error.
    pub fn filter(&mut self, observations: &[Vec<f64>]) -> Result<Vec<KalmanStep>> {
        observations
            .iter()
            .map(|observation| self.step(observation))
            .collect()
    }
}

fn step_with_state(
    state: &mut Vec<f64>,
    covariance: &mut Mat<f64>,
    observation: &[f64],
    transition_prediction: (&Mat<f64>, Option<&[f64]>),
    process_noise: &Mat<f64>,
    observation_matrix: &Mat<f64>,
    measurement_noise: &Mat<f64>,
) -> Result<KalmanStep> {
    let (transition, supplied_prediction) = transition_prediction;
    let state_dimension = state.len();
    let observation_dimension = observation.len();
    if transition.nrows() != state_dimension || transition.ncols() != state_dimension {
        return Err(invalid(
            "time-varying transition shape does not match the state",
        ));
    }
    if process_noise.nrows() != state_dimension || process_noise.ncols() != state_dimension {
        return Err(invalid(
            "time-varying process covariance shape does not match the state",
        ));
    }
    if observation_matrix.nrows() != observation_dimension
        || observation_matrix.ncols() != state_dimension
    {
        return Err(invalid(
            "time-varying observation matrix shape does not match the observation",
        ));
    }
    if measurement_noise.nrows() != observation_dimension
        || measurement_noise.ncols() != observation_dimension
    {
        return Err(invalid(
            "time-varying measurement covariance shape does not match the observation",
        ));
    }
    ensure_finite_values(observation, "Kalman observation")?;
    let predicted_state_matrix = if let Some(prediction) = supplied_prediction {
        if prediction.len() != state_dimension {
            return Err(invalid(
                "transition prediction shape does not match the state",
            ));
        }
        column(prediction)
    } else {
        transition * column(state)
    };
    let predicted_state = vector(&predicted_state_matrix);
    ensure_finite_values(&predicted_state, "Kalman transition prediction")?;
    let transition_covariance = transition * &*covariance;
    let mut predicted_covariance = &transition_covariance * transition.transpose();
    add_in_place(&mut predicted_covariance, process_noise);
    let predicted_covariance = symmetrize(&predicted_covariance);
    ensure_finite(&predicted_covariance, "Kalman predicted covariance")?;

    let predicted_observation = observation_matrix * column(&predicted_state);
    let innovation = observation
        .iter()
        .enumerate()
        .map(|(index, value)| value - predicted_observation[(index, 0)])
        .collect::<Vec<_>>();
    ensure_finite_values(&innovation, "Kalman innovation")?;
    let observation_covariance = observation_matrix * &predicted_covariance;
    let mut innovation_covariance = &observation_covariance * observation_matrix.transpose();
    add_in_place(&mut innovation_covariance, measurement_noise);
    let innovation_covariance = symmetrize(&innovation_covariance);
    ensure_finite(&innovation_covariance, "Kalman innovation covariance")?;
    let rhs = &predicted_covariance * observation_matrix.transpose();
    let factor = innovation_covariance
        .llt(Side::Lower)
        .map_err(|error| DspError::Kernel(format!("Kalman innovation solve failed: {error:?}")))?;
    let gain = factor.solve(rhs.transpose()).transpose().to_owned();
    ensure_finite(&gain, "Kalman gain")?;

    let posterior_state_matrix = predicted_state_matrix + &gain * column(&innovation);
    let posterior_state = vector(&posterior_state_matrix);
    ensure_finite_values(&posterior_state, "Kalman posterior state")?;
    // The Joseph update adds the covariance of the remaining prediction error to that of
    // the measurement noise after weighting by the gain. The first term needs I - K H,
    // where K is the gain and H maps the state to observations.
    let mut residual_projection = &gain * observation_matrix;
    for row in 0..state_dimension {
        for col in 0..state_dimension {
            let identity = if row == col { 1.0 } else { 0.0 };
            residual_projection[(row, col)] = identity - residual_projection[(row, col)];
        }
    }
    let joseph_left = &residual_projection * &predicted_covariance;
    let mut posterior_covariance = &joseph_left * residual_projection.transpose();
    let gain_measurement = &gain * measurement_noise;
    let joseph_noise = &gain_measurement * gain.transpose();
    add_in_place(&mut posterior_covariance, &joseph_noise);
    let posterior_covariance = symmetrize(&posterior_covariance);
    ensure_finite(&posterior_covariance, "Kalman posterior covariance")?;

    state.clone_from(&posterior_state);
    let step = KalmanStep {
        predicted_state,
        predicted_covariance: DenseMatrix::from_faer(&predicted_covariance),
        innovation,
        innovation_covariance: DenseMatrix::from_faer(&innovation_covariance),
        gain: DenseMatrix::from_faer(&gain),
        state: posterior_state,
        covariance: DenseMatrix::from_faer(&posterior_covariance),
    };
    *covariance = posterior_covariance;
    Ok(step)
}
