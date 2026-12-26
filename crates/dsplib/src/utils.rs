// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Numerical utilities for signal processing, statistics and optimization.
//!
#![doc = include_str!("../docs/utils.md")]

pub mod stats;
pub mod tapers;
pub mod transform;

#[doc(hidden)]
pub use dsplib_interpolate::{Interp1dKind, interp1d};
#[doc(inline)]
pub use dsplib_stats::distributions::clean_distribution;
#[doc(inline)]
pub use dsplib_stats::least_squares;
#[doc(inline)]
pub use dsplib_utils::{integrate, linalg, random};
#[doc(hidden)]
pub use dsplib_utils::{map_in_place, tanh_in_place};
