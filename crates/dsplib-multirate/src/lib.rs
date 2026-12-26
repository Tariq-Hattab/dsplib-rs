// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Changes the sampling rate. [`resample_segment`] and [`resample_stream`] take two rates.
//! [`fourier_resample`], [`resample_poly`] and [`upfirdn()`] take lengths or factors.
//! [`decimate()`] filters before it drops samples. [`upsample`] and [`downsample`] do not filter.
//!
#![doc = include_str!("../docs/resample.md")]
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

pub mod decimate;
pub mod resample;
pub mod upfirdn;

pub use decimate::{
    DecimatedSegment, DecimationFilter, DecimationRequest, decimate, decimate_segment,
    verify_antialias, verify_antialias_on,
};
pub use dsplib_core::{DspError, Planar, PlanarBuf, SampleBlock, SampleSource, SampleWindow};
pub use dsplib_filter::{
    ContinuousSegment, Detrend, Direction, ExecutionOptions, FilterPlan, FilterSpec,
    FilteredSegment, IncrementalWindows, InitialConditions, PadMode, Padding, StoragePolicy,
};
pub use dsplib_tapers::{Sampling, Window};
pub use dsplib_utils::SignalBlockLimits;
pub use resample::{
    FftOptions, FftPadding, FftWindow, FourierDomain, PolyphaseFilter, PolyphasePadding,
    SegmentResampleMethod, SpectrumWindow, StreamResample, downsample, fourier_resample,
    fourier_resample_complex, fourier_resample_times, polyphase_as_filter,
    polyphase_as_filter_with, polyphase_windows, rate_factors, rate_factors_within, resample_poly,
    resample_segment, resample_segment_fft, resample_stream, resampled_frames, upsample,
};
pub use upfirdn::{UpfirdnPadding, upfirdn};

type Result<T> = std::result::Result<T, DspError>;
