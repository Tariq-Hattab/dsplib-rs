// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Changes the sampling rate. [`resample_segment`] and [`resample_stream`] take two rates.
//!
//! [`fourier_resample`], [`resample_poly`] and [`upfirdn()`] take lengths or factors.
//! [`decimate()`] and [`decimate_segment`] keep one sample in every `factor`.
//!
#![doc = include_str!("../docs/resample.md")]

#[doc(inline)]
pub use dsplib_multirate::decimate::{
    DecimatedSegment, DecimationFilter, DecimationRequest, decimate, decimate_segment,
    verify_antialias, verify_antialias_on,
};
#[doc(inline)]
pub use dsplib_multirate::polyphase_windows;
#[doc(inline)]
pub use dsplib_multirate::upfirdn::{UpfirdnPadding, upfirdn};
#[doc(inline)]
pub use dsplib_multirate::{
    FftOptions, FftPadding, FftWindow, FourierDomain, PolyphaseFilter, PolyphasePadding,
    SegmentResampleMethod, SpectrumWindow, StreamResample, downsample, fourier_resample,
    fourier_resample_complex, fourier_resample_times, polyphase_as_filter,
    polyphase_as_filter_with, rate_factors, rate_factors_within, resample_poly, resample_segment,
    resample_segment_fft, resample_stream, resampled_frames, upsample,
};
