// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Worker threads, memory limits and cancellation.
//!
#![doc = include_str!("../docs/execution.md")]

#[doc(hidden)]
pub use dsplib_core::execution::bytes;
#[doc(hidden)]
pub use dsplib_core::execution::storage;
#[doc(inline)]
pub use dsplib_core::execution::{cancelled, check_array_bytes};
#[doc(inline)]
pub use dsplib_core::execution::{memory, placement, spares, workers};
#[cfg(feature = "filter")]
#[doc(inline)]
pub use dsplib_filter::IncrementalWindows;
