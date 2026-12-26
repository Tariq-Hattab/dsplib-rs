// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Wavelets for the discrete and the continuous wavelet transform.
//!
//! [`discrete`] wavelets have fixed filter coefficients. [`continuous`] wavelets are given by
//! formulas. The [`catalog`] lists every wavelet with its properties.
//!
#![doc = include_str!("../docs/wavelets.md")]
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

pub mod catalog;
pub mod continuous;
pub mod discrete;

pub use catalog::{
    CenterFrequency, ContinuousForm, Orthogonality, WaveletParameter, WaveletProperties,
    WaveletSymmetry, WaveletType, wavelet_catalog, wavelet_properties,
};
pub use continuous::{
    CwtWavelet, Gabor, SampledWavelet, TimeFrequencyLimits, WaveletBank, WaveletFamily, morlet,
};
pub use discrete::DwtWavelet;
pub use dsplib_core::DspError;

type Result<T> = std::result::Result<T, DspError>;
