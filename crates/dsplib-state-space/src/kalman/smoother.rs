// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Rauch-Tung-Striebel (RTS) smoothing over the full history of a filter.

use faer::Side;
use faer::prelude::Solve;

use super::matrix::{column, ensure_finite, ensure_finite_values, symmetrize, vector};
use super::{DenseMatrix, KalmanStep};
use crate::{DspError, Result};
use dsplib_core::invalid;

/// Posterior state returned by an offline RTS smoother.
#[derive(Debug, Clone, PartialEq)]
pub struct SmoothedState {
    /// Smoothed state mean.
    pub state: Vec<f64>,
    /// Smoothed state covariance.
    pub covariance: DenseMatrix,
}

/// Works backward through filtered steps. Each state estimate incorporates all later
/// observations, so the last estimate stays the same.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `transition` does not match the
/// filtered state, and [`DspError::Kernel`] or
/// [`DspError::NonFinite`] when a predicted covariance is not positive
/// definite or a smoothed state or covariance is not finite.
///
/// # Panics
///
/// Panics when the states and covariances in `filtered` do not all have the
/// size of the first state, or when a matrix holds fewer values than
/// `rows * cols`. Steps from one [`LinearKalmanFilter`](crate::LinearKalmanFilter) always match.
pub fn rts_smooth(filtered: &[KalmanStep], transition: &DenseMatrix) -> Result<Vec<SmoothedState>> {
    smooth(filtered, |_| transition, |_| Ok(()))
}

/// Runs an offline RTS smoother with a transition per step.
///
/// `transitions[index]` predicts `filtered[index]`, so the first one maps the
/// initial state to the first observation.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `filtered` is not empty and
/// `transitions` has a different length, or when a transition does not match
/// the filtered state. Otherwise returns the errors of [`rts_smooth`].
///
/// # Panics
///
/// Panics under the conditions of [`rts_smooth`].
pub fn rts_smooth_time_varying(
    filtered: &[KalmanStep],
    transitions: &[DenseMatrix],
) -> Result<Vec<SmoothedState>> {
    rts_smooth_time_varying_with_state_projection(filtered, transitions, |_| Ok(()))
}

/// Runs [`rts_smooth_time_varying`] and applies `project` to each smoothed mean
/// before the preceding step uses it. The covariances do not change.
///
/// # Errors
///
/// Returns the errors of [`rts_smooth_time_varying`], and any error of
/// `project`. A nonfinite projected mean returns [`DspError::NonFinite`].
///
/// # Panics
///
/// Panics under the conditions of [`rts_smooth`].
pub fn rts_smooth_time_varying_with_state_projection(
    filtered: &[KalmanStep],
    transitions: &[DenseMatrix],
    project: impl FnMut(&mut [f64]) -> Result<()>,
) -> Result<Vec<SmoothedState>> {
    if !filtered.is_empty() && transitions.len() != filtered.len() {
        return Err(invalid(
            "smoother transition history must match the filtered history",
        ));
    }
    smooth(filtered, |index| &transitions[index], project)
}

/// Runs the RTS pass. `transition_at(index)` predicts `filtered[index]`.
fn smooth<'a>(
    filtered: &[KalmanStep],
    transition_at: impl Fn(usize) -> &'a DenseMatrix,
    mut project: impl FnMut(&mut [f64]) -> Result<()>,
) -> Result<Vec<SmoothedState>> {
    if filtered.is_empty() {
        return Ok(Vec::new());
    }
    let state_dimension = filtered[0].state.len();
    if (0..filtered.len()).map(&transition_at).any(|transition| {
        transition.rows() != state_dimension || transition.cols() != state_dimension
    }) {
        return Err(invalid(
            "smoother transition shape does not match the filtered state",
        ));
    }
    let mut smoothed = filtered
        .iter()
        .map(|step| SmoothedState {
            state: step.state.clone(),
            covariance: step.covariance.clone(),
        })
        .collect::<Vec<_>>();
    let mut project_checked = |state: &mut [f64]| {
        ensure_finite_values(state, "Kalman smoothed state")?;
        project(state)?;
        ensure_finite_values(state, "Kalman projected state")
    };
    project_checked(&mut smoothed[filtered.len() - 1].state)?;
    for index in (0..filtered.len() - 1).rev() {
        let transition = transition_at(index + 1).as_faer();
        let covariance = filtered[index].covariance.as_faer();
        let predicted_next = filtered[index + 1].predicted_covariance.as_faer();
        let cross = &covariance * transition.transpose();
        let factor = predicted_next.llt(Side::Lower).map_err(|error| {
            DspError::Kernel(format!("Kalman smoother solve failed: {error:?}"))
        })?;
        // Solve for the gain that maps the next state's correction back to this step.
        let smoother_gain = factor.solve(cross.transpose()).transpose().to_owned();
        let next_state_delta = smoothed[index + 1]
            .state
            .iter()
            .zip(filtered[index + 1].predicted_state.iter())
            .map(|(smoothed, predicted)| smoothed - predicted)
            .collect::<Vec<_>>();
        let mut state =
            vector(&(column(&filtered[index].state) + &smoother_gain * column(&next_state_delta)));
        project_checked(&mut state)?;
        let next_covariance = smoothed[index + 1].covariance.as_faer();
        let predicted_covariance = filtered[index + 1].predicted_covariance.as_faer();
        let covariance_delta = &next_covariance - &predicted_covariance;
        let covariance =
            &covariance + &smoother_gain * covariance_delta * smoother_gain.transpose();
        let covariance = symmetrize(&covariance);
        ensure_finite(&covariance, "Kalman smoothed covariance")?;
        smoothed[index] = SmoothedState {
            state,
            covariance: DenseMatrix::from_faer(&covariance),
        };
    }
    Ok(smoothed)
}
