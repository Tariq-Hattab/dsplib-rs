// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Continuous wavelets given by a formula.
//!
//! [`WaveletFamily`] gives wavelets by their frequency response. [`SampledWavelet`] gives them
//! by their values in time.

mod b_spline;
mod bump;
mod cwt_wavelet;
mod family;
mod gabor;
mod gaussian_derivative;
mod limits;
pub mod morlet;
mod morse;
mod paul;
mod sampled;
mod shannon;

pub use cwt_wavelet::CwtWavelet;
pub use family::WaveletFamily;
pub use gabor::Gabor;
pub use limits::TimeFrequencyLimits;
pub use morlet::{WaveletBank, morlet};
pub use sampled::SampledWavelet;
