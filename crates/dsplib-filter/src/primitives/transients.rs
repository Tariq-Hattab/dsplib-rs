// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Edge effects: padding, the states to start from, and how long a filter rings.

pub mod initial_conditions;
pub mod padding;
pub(crate) mod ringing_length;
pub mod ringing_suppression;

pub use ringing_length::{estimate_ringing_samples, estimate_ringing_samples_with_limit};
