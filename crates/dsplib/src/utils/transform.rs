// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Whole-segment transforms of planar, finite `f64` samples.
//!
//! The ends of a window are positions in the segment that the caller gives.
//!
//! The crates `dsplib-utils` and `dsplib-stats` hold the code.

#[doc(inline)]
pub use dsplib_stats::{StandardizationReport, StandardizationScale, sliding_range, standardize};
#[doc(inline)]
pub use dsplib_utils::transform::{SignalBlockLimits, derivative, finite, rectify};
