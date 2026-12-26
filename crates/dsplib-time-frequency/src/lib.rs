// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Short-time Fourier and wavelet transforms, analytic signals and coefficient storage.
//!
#![doc = include_str!("../docs/envelope.md")]
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

pub mod coefficients;
pub mod cwt;
pub mod dwt;
pub mod hilbert;
mod pool;
mod sink;
pub mod stft;

pub use coefficients::{TimeFrequencyExecution, TimeFrequencyLimits, TimeFrequencyResult};
#[doc(hidden)]
pub use cwt::epoch_transform::Convolver;
pub use cwt::epoch_transform::{
    DpssWavelets, EpochTransform, EpochTransformOptions, EpochTransformOutput, StockwellOptions,
    StockwellTransform, TimeSlice, dpss_wavelets, epoch_transform_morlet,
    epoch_transform_multitaper, epoch_transform_stockwell,
};
#[cfg(any(feature = "cuda", feature = "opencl"))]
pub use cwt::gpu::*;
pub use cwt::integrated_cwt::{CwtConvolution, IntegratedCwt, integrated_cwt};
pub use cwt::{
    ClassicalCoi, CwtBoundary, CwtExecutor, CwtNormalization, CwtOptions,
    CwtParallelStreamExecutor, CwtPlan, CwtResponseStorage, CwtStreamExecutor,
};
pub use dsplib_core::{DspError, Planar, PlanarBuf, SampleSource, StageLimit, WorkerPool};
pub use dsplib_filter::Detrend;
pub use dsplib_tapers::{Sampling, Window};
pub use dsplib_utils::SignalBlockLimits;
pub use dsplib_wavelets::{
    CwtWavelet, DwtWavelet, SampledWavelet, WaveletBank, WaveletFamily, morlet,
};
pub use hilbert::{
    analytic, analytic_with_length, envelope, instantaneous_frequency, instantaneous_phase,
};
#[cfg(feature = "arrow")]
pub use sink::arrow_file::{
    ArrowTimeFrequencySink, ArrowTimeFrequencyStore, CoefficientCacheOptions, ScratchCompression,
    ScratchOptions, ScratchReceipt, time_frequency_cache_key,
};
pub use sink::async_write::{PipelinedTimeFrequencySink, TimeFrequencyPipelineLimits};
pub use sink::{
    MemoryTimeFrequencySink, TimeFrequencyAxis, TimeFrequencyMetadata, TimeFrequencySink,
};
pub use stft::frame::{self, Scaling};
pub use stft::istft::{Istft, IstftOptions, check_cola, check_nola, istft};
pub use stft::short_time_fft::{
    FftMode, ShortTimeFft, StftMatrix, StftPadding, StftRange, StftScale,
};
pub use stft::spectrogram::{Spectrogram, SpectrogramMode, spectrogram};
pub use stft::spectrum_options::{Average, CrossSpectrumOptions, Sides};
pub use stft::{
    StftBoundary, StftExecutor, StftFrameTime, StftOptions, StftPlan, StftStreamExecutor,
};

type Result<T> = std::result::Result<T, DspError>;
