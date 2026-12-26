// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Filter application: convolution, difference equations and forward-backward passes.
//!
//! [`iir`] and [`fir`] hold the engines for long and streamed segments.

pub mod convolve;
pub mod filtfilt;
pub mod fir;
pub mod iir;
pub(crate) mod lanes;
pub mod lfilter;
pub(crate) mod row_stream;
pub mod sosfilt;

pub use row_stream::IncrementalWindows;
#[doc(hidden)]
pub use row_stream::{RowKernel, run_rows};
