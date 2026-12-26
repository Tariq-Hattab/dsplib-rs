// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Linear Kalman filtering and Rauch-Tung-Striebel (RTS) smoothing with model
//! matrices from the caller. [`LinearKalmanFilter::step`] uses constant memory.
//! [`rts_smooth`] uses the full history.

pub mod extended;
mod filter;
mod matrix;
mod model;
pub mod regression;
mod smoother;

pub use filter::{KalmanStep, LinearKalmanFilter};
pub use matrix::DenseMatrix;
pub use model::LinearStateSpaceModel;
pub use smoother::{
    SmoothedState, rts_smooth, rts_smooth_time_varying,
    rts_smooth_time_varying_with_state_projection,
};
