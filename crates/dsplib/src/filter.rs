// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Digital filters, smoothing, Hampel despiking, rational fits and ringing suppression.
//!
//! See [`iir`] for infinite impulse response cascades, [`fir`] for finite impulse response
//! designs and convolution, and [`catalog`] for methods and settings.
//!
#![doc = include_str!("../docs/filter.md")]

pub mod iir;

#[doc(inline)]
pub use dsplib_filter::brickwall::brickwall_filter;
#[doc(inline)]
pub use dsplib_filter::catalog;
#[doc(inline)]
pub use dsplib_filter::gammatone::{gammatone_fir, gammatone_iir};
#[doc(inline)]
pub use dsplib_filter::hampel::{Despiked, hampel};
#[doc(inline)]
pub use dsplib_filter::median::{
    MedianBoundary, MedianMiddle, median_filter, median_filter_at, order_filter,
};
#[doc(inline)]
pub use dsplib_filter::moving_average::{centered_moving_average, centered_moving_average_into};
#[doc(inline)]
pub use dsplib_filter::primitives::apply::convolve::{
    convolve, convolve_direct, convolve_fft, convolve_into,
};
#[doc(inline)]
pub use dsplib_filter::primitives::apply::filtfilt::{FiltfiltMethod, FiltfiltPadding, filtfilt};
#[doc(inline)]
pub use dsplib_filter::primitives::apply::lfilter::{TransferFilterOutput, lfilter};
#[doc(inline)]
pub use dsplib_filter::primitives::apply::sosfilt::{CascadeFilterOutput, sosfilt};
#[doc(inline)]
pub use dsplib_filter::primitives::design::fir;
#[doc(inline)]
pub use dsplib_filter::primitives::design::response::fir_magnitude_db;
#[doc(inline)]
pub use dsplib_filter::primitives::transients::initial_conditions::{
    lfilter_zi, lfiltic, sosfilt_zi,
};
#[doc(inline)]
pub use dsplib_filter::savitzky_golay::{
    CoefficientOrder, SavitzkyGolay, SavitzkyGolayBoundary, savgol_coeffs, savitzky_golay,
};
#[doc(inline)]
pub use dsplib_filter::wiener::wiener;
#[doc(inline)]
pub use dsplib_filter::{
    BandMeasurement, BandRecipe, BandRequest, BandRole, BatchOptions, BatchPlan, ChainFilter,
    ContinuousSegment, CutoffScaledSincRecipe, CutoffScaledSincRequest, DEFAULT_FIR_TAP_LIMIT,
    Delay, Direction, EquirippleDesign, EquirippleKind, ExecutionOptions, FilterLength, FilterPlan,
    FilterReport, FilterSpec, FilteredBatch, FilteredSegment, FirApplyOptions, FirBand, FirChain,
    FirChainLayout, FirDesign, FirDesignMethod, FirFftLength, FirMerge, FirPadding,
    FrequencySamplingDesign, IirBlocks, IirInput, IirStream, InitialConditions, LeastSquaresFir,
    LengthTarget, MinimumPhaseMethod, MultiEdgeFirDesign, MultibandWindowedSinc, Padding,
    PhaseMode, RationalFit, ReportBand, ReportedFilter, ResolvedStopBand, RingingSuppression,
    RippleBand, SteiglitzMcBrideOptions, SteiglitzMcBrideStart, StopAttenuation, StopBand,
    StoragePolicy, StreamFir, WindowedSincRecipe, WindowedSincRequest, WindowedSincTaper,
    apply_fir, cosine_squared_fir, equiripple_length, equiripple_length_at_least,
    estimate_ringing_samples, estimate_ringing_samples_with_limit, filter_report, filter_segment,
    filter_segments, fir_delay_samples, fir_filter_length, fir_passes, fir_segment,
    fir_segment_with, fir_stream, iir_segment, kaiser_atten, kaiser_length, kaiser_length_at_least,
    kaiserord, length_factor, minimum_phase, minimum_phase_half, minimum_phase_with, next_fast_len,
    prony, ringing_suppression, sosfiltfilt_pad_samples, steiglitz_mcbride, super_smoother,
    ultimate_smoother, validate_sections, weights_for, yulewalk,
};
