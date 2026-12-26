// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Numerical routines for processing sampled signals.
//!
//! Use [`linalg`] for positive definite systems.
//! [`random`] supplies seeded draws and [`transform`] works on [`Planar`] samples.
//!
#![doc = include_str!("../docs/integration.md")]
#![doc = include_str!("../docs/transforms.md")]
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

pub mod integrate;
pub mod linalg;
mod polynomial;
pub mod random;
mod sum;
pub mod transform;
mod vector_math;

pub use dsplib_core::{DspError, Planar, PlanarBuf};
#[doc(hidden)]
pub use polynomial::polyroots;
pub use random::{MersenneTwister, SeededRng};
pub use sum::{Sum, blocked_pairwise_sum, blocked_pairwise_sum_mapped};
pub use transform::{SignalBlockLimits, derivative, rectify};
#[doc(hidden)]
pub use vector_math::{map_in_place, tanh_in_place};

type Result<T> = std::result::Result<T, DspError>;
