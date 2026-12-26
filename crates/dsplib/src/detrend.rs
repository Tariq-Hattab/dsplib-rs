// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Removes a constant, a linear trend or a robust polynomial fit.
//! Filter detrending uses the unpadded segment and leaves the trend removed.
//!
#![doc = include_str!("../docs/detrend.md")]

#[doc(inline)]
pub use dsplib_filter::detrend::{Fit, Trend, fit_single, remove};
#[doc(inline)]
pub use dsplib_filter::{Detrend, detrend_pieces};
#[doc(inline)]
pub use dsplib_utils::Sum;
