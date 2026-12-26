// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Iterated extended Kalman measurement update with diagonal measurement noise.
//!
//! Each iteration linearizes the observation model at the current estimate.
//! The caller supplies the predicted state and covariance.

use faer::prelude::Solve;
use faer::{Mat, Side};

use super::matrix::{ensure_finite, ensure_finite_values, symmetrize};
use crate::kalman::DenseMatrix;
use crate::{DspError, Result};
use dsplib_core::invalid;

/// A nonlinear observation function and its Jacobian.
pub trait NonlinearObservation {
    /// Returns the length of the observation vector.
    fn observation_dimension(&self) -> usize;

    /// Evaluates the function at `state`.
    ///
    /// `predicted` receives `h(state)`. `jacobian` receives `∂h/∂x`, row-major
    /// with `observation_dimension` rows and `state.len()` columns.
    ///
    /// # Errors
    ///
    /// Returns the error of the implementation when it cannot evaluate the
    /// function at `state`. [`iterated_update`] passes that error on.
    fn evaluate(&self, state: &[f64], predicted: &mut [f64], jacobian: &mut [f64]) -> Result<()>;
}

/// The posterior after one iterated update.
#[derive(Debug, Clone, PartialEq)]
pub struct IteratedUpdate {
    /// Posterior state.
    pub state: Vec<f64>,
    /// Posterior covariance from the last linearization, which precedes the last
    /// update of the state.
    pub covariance: DenseMatrix,
    /// Observation minus the function at the posterior state.
    pub residual: Vec<f64>,
    /// How many linearizations were used.
    pub iterations: usize,
}

/// Updates a Gaussian prior with one observation of a nonlinear function.
///
/// `noise_variance` is the diagonal of the measurement-noise covariance. With
/// `iterations == 1` this is the ordinary extended update.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `prior_state` is empty, the model
/// has no outputs, `iterations` is zero, `prior_covariance` is not square with
/// the state length, `observation` or `noise_variance` has a length other than
/// [`NonlinearObservation::observation_dimension`], or a value of
/// `noise_variance` is not positive and finite.
///
/// Returns [`DspError::NonFinite`] when `prior_state` or `observation`
/// holds a NaN or an infinity, or when the model returns one in its prediction
/// or Jacobian, or when a computed state, information matrix, covariance or
/// residual contains one.
///
/// Returns [`DspError::Kernel`] when the prior covariance or the posterior
/// information matrix has no Cholesky factor.
///
/// Returns the error of [`NonlinearObservation::evaluate`] when the model
/// fails.
///
/// # Panics
///
/// Panics when `prior_covariance` holds fewer values than `rows * cols`. Only
/// a deserialized matrix that skipped [`DenseMatrix::validate`] can.
///
/// # Examples
///
/// A sensor measures the square of a positive state. At the prior value of one,
/// the measurement function has slope two. The residual uses the updated state.
///
/// ```
/// use dsplib_state_space::{DenseMatrix, DspError, NonlinearObservation, iterated_update};
///
/// struct Square;
/// impl NonlinearObservation for Square {
///     fn observation_dimension(&self) -> usize { 1 }
///
///     fn evaluate(
///         &self, state: &[f64], predicted: &mut [f64], jacobian: &mut [f64],
///     ) -> Result<(), DspError> {
///         predicted[0] = state[0] * state[0];
///         jacobian[0] = 2.0 * state[0];
///         Ok(())
///     }
/// }
///
/// let prior = DenseMatrix::identity(1);
/// let update = iterated_update(&[1.0], &prior, &[3.0], &[1.0], &Square, 1)?;
/// assert!((update.state[0] - 1.8).abs() < 1e-12);
/// assert!((update.residual[0] + 0.24).abs() < 1e-12);
/// # Ok::<(), DspError>(())
/// ```
pub fn iterated_update(
    prior_state: &[f64],
    prior_covariance: &DenseMatrix,
    observation: &[f64],
    noise_variance: &[f64],
    model: &impl NonlinearObservation,
    iterations: usize,
) -> Result<IteratedUpdate> {
    let states = prior_state.len();
    let observed = model.observation_dimension();
    if states == 0 || observed == 0 || iterations == 0 {
        return Err(invalid(
            "an update needs a state, an observation and at least one iteration",
        ));
    }
    if prior_covariance.rows() != states || prior_covariance.cols() != states {
        return Err(invalid(format!(
            "the prior covariance is {}x{} for a state of {states}",
            prior_covariance.rows(),
            prior_covariance.cols()
        )));
    }
    if observation.len() != observed || noise_variance.len() != observed {
        return Err(invalid(format!(
            "the observation model has {observed} outputs, but {} values and {} variances were given",
            observation.len(),
            noise_variance.len()
        )));
    }
    if noise_variance
        .iter()
        .any(|variance| !(variance.is_finite() && *variance > 0.0))
    {
        return Err(invalid(
            "every measurement variance must be positive and finite",
        ));
    }
    if !(prior_state.iter().all(|value| value.is_finite())
        && observation.iter().all(|value| value.is_finite()))
    {
        return Err(DspError::NonFinite("extended update input"));
    }

    let kernel = |what: &str| DspError::Kernel(format!("{what} failed in the extended update"));
    let prior = prior_covariance.as_faer();
    let prior_factor = prior
        .llt(Side::Lower)
        .map_err(|_| kernel("factoring the prior covariance"))?;
    let precision = prior_factor.solve(Mat::<f64>::identity(states, states));

    let mut state = prior_state.to_vec();
    let mut predicted = vec![0.0; observed];
    let mut jacobian = vec![0.0; observed * states];
    let mut posterior = Mat::<f64>::zeros(states, states);
    let evaluate = |state: &[f64], predicted: &mut [f64], jacobian: &mut [f64]| {
        model.evaluate(state, predicted, jacobian)?;
        ensure_finite_values(predicted, "extended update model")?;
        ensure_finite_values(jacobian, "extended update model")
    };
    for _ in 0..iterations {
        evaluate(&state, &mut predicted, &mut jacobian)?;
        let h = Mat::from_fn(observed, states, |row, col| jacobian[row * states + col]);
        // R⁻¹ H: each row of the Jacobian divided by its measurement variance.
        let weighted = Mat::from_fn(observed, states, |row, col| {
            h[(row, col)] / noise_variance[row]
        });
        let information = &precision + h.transpose() * &weighted;
        let information = symmetrize(&information);
        ensure_finite(&information, "extended update information")?;
        // Linearize the observation at x_i and evaluate it at the prior mean x⁻. The residual r =
        // y - h(x_i) - H (x⁻ - x_i) gives the right-hand side Hᵀ R⁻¹ r.
        let residual = Mat::from_fn(observed, 1, |row, _| {
            let shift: f64 = (0..states)
                .map(|col| jacobian[row * states + col] * (prior_state[col] - state[col]))
                .sum();
            observation[row] - predicted[row] - shift
        });
        let right_hand_side = weighted.transpose() * &residual;
        let factor = information
            .llt(Side::Lower)
            .map_err(|_| kernel("factoring the posterior information"))?;
        let step = factor.solve(&right_hand_side);
        for (index, value) in state.iter_mut().enumerate() {
            *value = prior_state[index] + step[(index, 0)];
        }
        ensure_finite_values(&state, "extended update state")?;
        posterior = factor.solve(Mat::<f64>::identity(states, states));
    }

    evaluate(&state, &mut predicted, &mut jacobian)?;
    let residual = observation
        .iter()
        .zip(&predicted)
        .map(|(seen, expected)| seen - expected)
        .collect::<Vec<_>>();
    ensure_finite_values(&residual, "extended update residual")?;
    let covariance = DenseMatrix::new(
        states,
        states,
        (0..states)
            .flat_map(|row| (0..states).map(move |col| (row, col)))
            .map(|(row, col)| posterior[(row, col)].midpoint(posterior[(col, row)]))
            .collect(),
    )?;
    Ok(IteratedUpdate {
        state,
        covariance,
        residual,
        iterations,
    })
}
