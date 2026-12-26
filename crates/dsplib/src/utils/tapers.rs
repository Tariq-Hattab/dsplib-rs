// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! [`Window`] supplies symmetric tapers for finite impulse response (FIR)
//! designs and periodic tapers for spectral estimates.
//!
//! A periodic taper takes the first `N` samples of a symmetric taper of length `N + 1`.
//!
#![doc = include_str!("../../docs/tapers.md")]

#[doc(inline)]
pub use dsplib_tapers::{
    CosineTerms, Dpss, DpssIterations, DpssNorm, Sampling, Window, dpss, dpss_interpolated,
    dpss_sampled, dpss_sampled_with, dpss_windows,
};
