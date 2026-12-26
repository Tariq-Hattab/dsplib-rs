// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Resampling by the fast Fourier transform (FFT) or a polyphase filter.
//!
//! For two rates, the factors come from the rates and the lower Nyquist frequency sets the
//! cutoff. [`resample_stream`] reproduces the whole-segment polyphase result bit for bit.

mod downsample;
pub mod fft;
pub mod polyphase;
mod rates;
mod settings;
mod stream;
mod upsample;
mod whole;

pub use downsample::downsample;
pub use fft::{
    FftOptions, FftWindow, FourierDomain, SpectrumWindow, fourier_resample,
    fourier_resample_complex, fourier_resample_times,
};
pub use polyphase::{
    PolyphaseFilter, PolyphasePadding, polyphase_as_filter, polyphase_as_filter_with, resample_poly,
};
pub use rates::{rate_factors, rate_factors_within, resampled_frames};
pub use settings::{FftPadding, SegmentResampleMethod, StreamResample};
pub use stream::{polyphase_windows, resample_stream};
pub use upsample::upsample;
pub use whole::{resample_segment, resample_segment_fft};
