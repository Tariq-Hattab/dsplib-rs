// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Worker threads, memory limits and cancellation.
//!
#![doc = include_str!("../docs/worker-limits.md")]

mod checks;
pub mod memory;
pub mod placement;
pub mod spares;
#[doc(hidden)]
pub mod storage;
pub mod workers;

#[doc(hidden)]
pub use checks::bytes;
pub use checks::{cancelled, check_array_bytes};
