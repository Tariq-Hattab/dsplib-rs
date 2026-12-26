// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The normal distribution and the fit of a truncated generalized Gaussian.

pub mod clean_distribution;
mod normal;

pub use normal::{normal_cdf, normal_pdf};
