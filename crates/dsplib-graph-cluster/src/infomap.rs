// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Two-level Infomap on weighted undirected graphs.
//!
//! Infomap searches for the partition with the shortest description of a random
//! walk, by the map equation of Rosvall and Bergstrom (2008).

mod search;
mod two_level;

pub use search::{InfomapOptions, InfomapPartition, infomap};
pub use two_level::infomap_two_level;
