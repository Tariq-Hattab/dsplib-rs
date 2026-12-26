// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Digital signal processing and graph clustering.
//!
//! Start with [channel layout and windowed reads](mod@stream). Pass one
//! continuous segment at a time and keep the sampling rate in hertz.
//!
#![doc = "* [Remove trends](mod@detrend), [reconstruct wavelet coefficients](mod@dwt) or [find correlated pairs](mod@correlation)."]
#![doc = "* Choose a [window](Window), use [numerical utilities](mod@utils) or [limit parallel work](mod@execution)."]
#![doc = "* [Interpolate samples](mod@interpolate), [compare wavelets](mod@wavelets) or [estimate covariance](mod@stats)."]
#![cfg_attr(
    feature = "filter",
    doc = "* [`filter`] provides [infinite impulse response (IIR) design](filter::iir::design), [cascade filtering](filter::iir), [finite impulse response (FIR) design and convolution](filter::fir), smoothing and the [method catalog](filter::catalog)."
)]
#![cfg_attr(
    feature = "resample",
    doc = "* [`resample`](mod@resample) provides fast Fourier transform (FFT) and polyphase resampling, streaming and decimation."
)]
#![cfg_attr(
    feature = "spectrum",
    doc = "* [`spectrum`] computes Welch and multitaper spectra and fits spectral models."
)]
#![cfg_attr(
    feature = "time-frequency",
    doc = "* [`time_frequency`] provides the short-time Fourier transform (STFT), the continuous wavelet transform (CWT), the analytic signal and coefficient sinks."
)]
#![cfg_attr(
    feature = "decomposition",
    doc = "* [`decomposition`] provides principal component analysis (PCA), whitening, independent component analysis (ICA) and nonnegative matrix factorization (NMF)."
)]
#![cfg_attr(
    feature = "state-space",
    doc = "* [`state_space`] provides Kalman filtering, smoothing and regression."
)]
#![cfg_attr(
    feature = "graph-cluster",
    doc = "* [`graph_cluster`] groups nodes in undirected graphs with Leiden, a block model or optional Infomap."
)]
#![cfg_attr(
    feature = "filter",
    doc = "\nFor IIR filters, [`ExecutionOptions::max_lanes`] limits the number of channels that one processor instruction handles. [`BatchOptions::workers`] requests a worker count. [`BatchPlan`] reports the plan."
)]
#![cfg_attr(
    feature = "time-frequency",
    doc = "\nUse [`TimeFrequencyExecution::workers`] to request workers for time-frequency transforms."
)]
#![cfg_attr(
    feature = "filter",
    doc = "\n# Filtering\n\nFilter each continuous segment with its own endpoint padding. Internal block boundaries preserve filter state."
)]
#![cfg_attr(
    all(feature = "filter", feature = "spectrum"),
    doc = include_str!("../docs/getting-started.md")
)]
#![doc = include_str!("../docs/interpolate.md")]
#![doc = include_str!("../docs/wavelets.md")]

pub mod correlation;
#[cfg(feature = "decomposition")]
pub mod decomposition;
pub mod detrend;
pub mod dwt;
pub mod execution;
#[cfg(feature = "filter")]
pub mod filter;
#[cfg(feature = "graph-cluster")]
pub mod graph_cluster;
#[cfg(feature = "resample")]
pub mod resample;
#[cfg(feature = "spectrum")]
pub mod spectrum;
#[cfg(feature = "state-space")]
pub mod state_space;
pub mod stream;
#[cfg(feature = "time-frequency")]
pub mod time_frequency;
pub mod utils;

#[doc(inline)]
pub use dsplib_core::DspError;
#[doc(inline)]
pub use dsplib_core::{Interleaved, Planar, PlanarBuf};
/// Interpolation between samples.
#[doc(inline)]
pub use dsplib_interpolate as interpolate;
#[doc(inline)]
pub use dsplib_interpolate::{pchip, sinc};
/// Descriptive statistics, distributions, correlation, covariance and regression.
#[doc(inline)]
pub use dsplib_stats as stats;
#[doc(inline)]
pub use dsplib_stats::covariance::{
    CovarianceEstimator, CovarianceEstimatorOptions, GraphicalLasso, GraphicalLassoOptions,
    TylerNorm, covariances, distance_riemann, geodesic_riemann, graphical_lasso, mean_riemann,
    precision_matrix, tangent_space, untangent_space,
};
/// Discrete and continuous wavelets.
#[doc(inline)]
pub use dsplib_wavelets as wavelets;
#[doc(inline)]
pub use dsplib_wavelets::catalog::{
    CenterFrequency, ContinuousForm, Orthogonality, WaveletParameter, WaveletProperties,
    WaveletSymmetry, WaveletType, wavelet_catalog, wavelet_properties,
};

// Every domain's public items, also at the crate root.
pub use correlation::*;
#[cfg(feature = "decomposition")]
pub use decomposition::*;
pub use detrend::{Detrend, detrend_pieces};
#[doc(inline)]
pub use dsplib_filter::detrend::{
    DetrendBasis, DetrendDeviation, DetrendOptions, Detrended, DetrendedTrials, RobustDetrend,
    RobustlyDetrended, detrend, detrend_trials, robust_detrend,
};
#[cfg(feature = "filter")]
#[doc(inline)]
pub use dsplib_filter::{IncrementalWindows, resolved_lane_width};
#[doc(inline)]
pub use dsplib_stats::regression::{
    PolynomialTrendModel, RegressionCentering, RegressionModel, RegressionSolver,
    fit_polynomial_trend, fit_regression_denoise, fit_regression_denoise_with,
};
pub use dwt::wavelet_packet_reconstruct_nd;
pub use dwt::{Detail2, MultilevelBands, NdArray, NdBands, SeparableCoefficients, Wavedec2};
pub use dwt::{
    DwtMode, DwtWavelet, Shrinkage, WaveletCoefficients, WaveletDenoise, WaveletThreshold, dwt,
    idwt, threshold, wavedec, wavelet_denoise, waverec,
};
pub use dwt::{
    MraTransform, PacketOrder, SwtLevel, SwtOptions, WaveletPacketNode, imra, iswt, mra, swt,
    swt_max_level, wavelet_packet_level, wavelet_packet_paths, wavelet_packet_reconstruct,
};
pub use dwt::{MraTransformNd, Swt2Level, WaveletPacketNodeNd, imra2, imran, mra2, mran};
pub use dwt::{array_to_coeffs, coeffs_to_array, ravel_coeffs, unravel_coeffs};
pub use dwt::{dwt2, dwtn, dwtn_max_level, idwt2, idwtn, wavedec2, wavedecn, waverec2, waverecn};
pub use dwt::{fswavedecn, fswaverecn, iswt2, iswtn, swt2, swtn, wavedecn_shapes, wavedecn_size};
pub use dwt::{wavelet_packet_level_2d, wavelet_packet_level_nd, wavelet_packet_paths_2d};
pub use dwt::{wavelet_packet_paths_nd, wavelet_packet_reconstruct_2d};
pub use execution::placement::Placement;
pub use execution::workers::{
    EnteredPool, StageLimit, WorkerPool, all_finite, each_item, each_row, for_each_mut,
    in_worker_pool, job_bytes, job_frames, machine_workers, map_parallel, resolved_workers,
    set_job_bytes, set_worker_ceiling, split_reduce, with_stage_limit,
};
#[cfg(feature = "filter")]
pub use filter::*;
#[cfg(feature = "graph-cluster")]
pub use graph_cluster::*;
#[cfg(feature = "resample")]
pub use resample::*;
#[cfg(feature = "spectrum")]
pub use spectrum::*;
#[cfg(feature = "state-space")]
pub use state_space::*;
pub use stream::{
    SampleBlock, SampleSource, SampleWindow, each_span, read_window_aligned,
    read_window_aligned_into,
};

#[cfg(feature = "filter")]
#[doc(hidden)]
pub use dsplib_filter::bench_internals;
#[doc(inline)]
pub use dsplib_filter::{PadMode, pad_into, reflect_limited_into};
#[doc(inline)]
pub use dsplib_stats::{RunningStandardizationReport, RunningStandardizer};
#[cfg(feature = "time-frequency")]
#[doc(inline)]
pub use dsplib_time_frequency::hilbert::hilbert_reference_bank;
#[cfg(feature = "time-frequency")]
pub use time_frequency::*;
pub use utils::random::{MersenneTwister, SeededRng};
pub use utils::tapers::{
    CosineTerms, Dpss, DpssIterations, DpssNorm, Sampling, Window, dpss, dpss_interpolated,
    dpss_sampled, dpss_sampled_with, dpss_windows,
};
pub use utils::transform::{
    SignalBlockLimits, StandardizationReport, StandardizationScale, derivative, rectify,
    sliding_range, standardize,
};
