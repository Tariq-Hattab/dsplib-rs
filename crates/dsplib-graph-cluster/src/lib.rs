// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Community detection on weighted undirected graphs.
//!
#![doc = include_str!("../docs/leiden.md")]
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

mod graph;
#[cfg(feature = "infomap")]
mod infomap;
mod leiden;
mod sbm;

pub use dsplib_core::DspError;
pub use graph::UndirectedGraph;
#[cfg(feature = "infomap")]
pub use infomap::{InfomapOptions, InfomapPartition, infomap, infomap_two_level};
pub use leiden::{LeidenPartition, leiden};
pub use sbm::degree_corrected_sbm;

type Result<T> = std::result::Result<T, DspError>;
