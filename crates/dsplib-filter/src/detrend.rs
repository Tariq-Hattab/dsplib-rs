// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Removes a constant, a linear trend or a robust polynomial fit.
//! Filter detrending uses the unpadded segment and leaves the trend removed.
//!
#![doc = include_str!("../docs/detrend.md")]

mod mean_and_line;
mod robust;

pub use mean_and_line::{Detrend, Fit, Trend, detrend_pieces, fit_single, remove};
pub use robust::{
    DetrendBasis, DetrendDeviation, DetrendOptions, Detrended, DetrendedTrials, RobustDetrend,
    RobustlyDetrended, detrend, detrend_trials, robust_detrend,
};
