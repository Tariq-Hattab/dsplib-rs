// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! [`Window`] supplies symmetric tapers for finite impulse response (FIR)
//! designs and periodic tapers for spectral estimates. A periodic taper takes
//! the first `N` samples of a symmetric taper of length `N + 1`.
//!
#![doc = include_str!("../docs/windows.md")]
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

mod cosine_sums;
mod dpss;
mod gaussian;
mod kaiser;
mod shapes;
mod sidelobe_level;
mod window;

pub use cosine_sums::CosineTerms;
pub use dpss::{
    Dpss, DpssIterations, DpssNorm, InterpolatedTapers, dpss, dpss_interpolated,
    dpss_interpolated_with, dpss_sampled, dpss_sampled_with, dpss_windows,
};
pub use dsplib_core::DspError;
pub use dsplib_interpolate::Interp1dKind;
pub use window::{Sampling, Window};

type Result<T> = std::result::Result<T, DspError>;
