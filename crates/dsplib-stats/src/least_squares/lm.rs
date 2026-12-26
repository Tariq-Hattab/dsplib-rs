// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Levenberg-Marquardt in Rust, or in MINPACK with the `minpack` feature.
//!
//! The Rust routines adapt SciPy 1.17.1 `__minpack.c` (BSD-3-Clause and Minpack)
//! and its `call_minpack` wrapper (BSD-3-Clause).

#[cfg(not(feature = "minpack"))]
mod iteration;
#[cfg(feature = "minpack")]
mod minpack;
#[cfg(not(feature = "minpack"))]
mod qr;

#[cfg(not(feature = "minpack"))]
pub(super) use iteration::run;
#[cfg(feature = "minpack")]
pub(super) use minpack::run;
