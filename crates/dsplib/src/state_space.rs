// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Linear and extended Kalman filtering, Rauch-Tung-Striebel (RTS) smoothing
//! and Kalman regression.
//!
#![doc = include_str!("../docs/state-space.md")]

#[doc(inline)]
pub use dsplib_state_space::kalman::extended::{
    IteratedUpdate, NonlinearObservation, iterated_update,
};
#[doc(inline)]
pub use dsplib_state_space::kalman::{
    DenseMatrix, KalmanStep, LinearKalmanFilter, LinearStateSpaceModel, SmoothedState, rts_smooth,
    rts_smooth_time_varying,
};
#[doc(inline)]
pub use dsplib_state_space::{kalman, kalman_regression};
