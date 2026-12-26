// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Digital filters and detrending.
//!
//! [`primitives`] designs a filter, applies it and treats the edges. Each ready-made filter
//! has its own module. The [`catalog`] lists methods and settings.
//!
#![doc = include_str!("../docs/apply.md")]
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

pub mod bessel;
pub mod brickwall;
pub mod butterworth;
pub mod catalog;
pub mod chebyshev;
pub mod comb;
pub mod detrend;
pub mod elliptic;
pub mod gammatone;
pub mod hampel;
pub mod median;
pub mod moving_average;
pub mod notch;
pub mod peak;
pub mod primitives;
mod report;
pub mod savitzky_golay;
mod smoothers;
pub mod wiener;

pub use dsplib_core::{DspError, Planar, PlanarBuf, SampleBlock, SampleSource, SampleWindow};
pub use dsplib_tapers::{Sampling, Window};
pub use dsplib_utils::SignalBlockLimits;

// Whole-segment filtering with second-order sections.
pub use primitives::apply::filtfilt::{FiltfiltMethod, FiltfiltPadding, filtfilt};
pub use primitives::apply::iir::{
    BatchOptions, BatchPlan, FilteredBatch, filter_segments, iir_segment,
};
pub use primitives::apply::iir::{
    ContinuousSegment, Direction, ExecutionOptions, FilterPlan, FilterSpec, InitialConditions,
    Padding, StoragePolicy, sosfiltfilt_pad_samples, validate_sections,
};
pub use primitives::apply::iir::{FilteredSegment, filter_segment};
pub use primitives::apply::iir::{IirBlocks, IirInput, IirStream};
pub use primitives::apply::lfilter::{TransferFilterOutput, lfilter};
pub use primitives::apply::sosfilt::{CascadeFilterOutput, sosfilt};
pub use primitives::transients::initial_conditions::lfiltic;
pub use primitives::transients::initial_conditions::{lfilter_zi, sosfilt_zi};
pub use primitives::transients::{estimate_ringing_samples, estimate_ringing_samples_with_limit};

// FIR design and application.
pub use primitives::apply::convolve::{convolve, convolve_direct, convolve_fft, convolve_into};
pub use primitives::apply::fir::fir_passes;
pub use primitives::apply::fir::{
    BandRecipe, BandRequest, FilterLength, FirDesignMethod, LengthTarget, ResolvedStopBand,
    StopAttenuation, StopBand, fir_filter_length, length_factor,
};
pub use primitives::apply::fir::{ChainFilter, FirChain, FirChainLayout, FirMerge};
pub use primitives::apply::fir::{FirApplyOptions, FirFftLength, fir_segment_with, next_fast_len};
pub use primitives::apply::fir::{FirPadding, StreamFir, fir_segment, fir_stream};
pub use primitives::apply::fir::{
    MinimumPhaseMethod, PhaseMode, apply_fir, fir_delay_samples, minimum_phase, minimum_phase_half,
    minimum_phase_with,
};
pub use primitives::design::fir::FrequencySamplingDesign;
pub use primitives::design::fir::LeastSquaresFir;
pub use primitives::design::fir::MultibandWindowedSinc;
pub use primitives::design::fir::cosine_squared_fir;
pub use primitives::design::fir::equiripple_length_at_least;
pub use primitives::design::fir::{
    CutoffScaledSincRecipe, CutoffScaledSincRequest, WindowedSincRecipe, WindowedSincRequest,
    WindowedSincTaper,
};
pub use primitives::design::fir::{DEFAULT_FIR_TAP_LIMIT, kaiser_length_at_least};
pub use primitives::design::fir::{
    EquirippleDesign, EquirippleKind, RippleBand, equiripple_length, weights_for,
};
pub use primitives::design::fir::{
    FirBand, FirDesign, MultiEdgeFirDesign, kaiser_atten, kaiser_length, kaiserord,
};
pub use primitives::design::response::fir_magnitude_db;

// Brickwall FFT filtering and the filter report.
pub use brickwall::brickwall_filter;
pub use report::{
    BandMeasurement, BandRole, Delay, FilterReport, ReportBand, ReportedFilter, filter_report,
};

// Smoothing.
pub use median::{MedianBoundary, MedianMiddle, median_filter, median_filter_at, order_filter};
pub use savitzky_golay::{
    CoefficientOrder, SavitzkyGolay, SavitzkyGolayBoundary, savgol_coeffs, savitzky_golay,
};
pub use wiener::wiener;
// Gammatone designs.
pub use gammatone::{gammatone_fir, gammatone_iir};
pub use hampel::{Despiked, hampel};
pub use moving_average::{centered_moving_average, centered_moving_average_into};
pub use primitives::design::iir::{
    RationalFit, SteiglitzMcBrideOptions, SteiglitzMcBrideStart, prony, steiglitz_mcbride, yulewalk,
};
pub use primitives::transients::ringing_suppression::{RingingSuppression, ringing_suppression};
pub use smoothers::{super_smoother, ultimate_smoother};

// Padding and the output of streamed filters.
pub use primitives::apply::IncrementalWindows;
pub use primitives::apply::lanes::lane_width as resolved_lane_width;
#[doc(hidden)]
pub use primitives::transients::padding::linear_ramp;
pub use primitives::transients::padding::{PadMode, pad_into, reflect_limited_into};

// Trends.
pub use detrend::{
    Detrend, DetrendBasis, DetrendDeviation, DetrendOptions, Detrended, DetrendedTrials,
    RobustDetrend, RobustlyDetrended, detrend, detrend_pieces, detrend_trials, robust_detrend,
};

type Result<T> = std::result::Result<T, DspError>;

/// Kernel items for the benchmarks of this crate. They are not part of the API.
#[doc(hidden)]
pub mod bench_internals {
    pub use crate::primitives::apply::iir::kernel::{Cascade, Start};
    pub use crate::primitives::apply::lanes::{extract_lane, insert_lane, lane_width};
}
