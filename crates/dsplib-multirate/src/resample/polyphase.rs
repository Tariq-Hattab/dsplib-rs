// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Polyphase resampling accepts a pair of integer factors or the input and output sampling rates.

pub(crate) mod plan;
pub(crate) mod rational;

pub use plan::{polyphase_as_filter, polyphase_as_filter_with};
pub use rational::{PolyphaseFilter, PolyphasePadding, resample_poly};
