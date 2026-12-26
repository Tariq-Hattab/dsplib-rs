// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! How the samples of several channels lie in memory.
//!
//! [`Planar`] holds all samples of one channel before the next. [`Interleaved`] holds the first
//! sample of every channel, then the second. The methods take [`Planar`] samples.

mod interleaved;
mod planar;

pub use interleaved::Interleaved;
pub use planar::{Planar, PlanarBuf};
