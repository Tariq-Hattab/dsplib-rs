// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Linear and extended Kalman filtering, Rauch-Tung-Striebel (RTS) smoothing
//! and Kalman regression.
//!
#![doc = include_str!("../docs/kalman.md")]
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

pub mod kalman;

pub use dsplib_core::DspError;
pub use kalman::extended::{IteratedUpdate, NonlinearObservation, iterated_update};
pub use kalman::regression as kalman_regression;
pub use kalman::{
    DenseMatrix, KalmanStep, LinearKalmanFilter, LinearStateSpaceModel, SmoothedState, rts_smooth,
    rts_smooth_time_varying,
};

type Result<T> = std::result::Result<T, DspError>;
