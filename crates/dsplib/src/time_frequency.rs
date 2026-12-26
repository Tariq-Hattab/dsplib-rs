// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Short-time Fourier and continuous wavelet transforms, analytic signals and coefficient storage.
//!
#![doc = include_str!("../docs/time-frequency.md")]

#[doc(inline)]
pub use dsplib_time_frequency::coefficients::{TimeFrequencyExecution, TimeFrequencyResult};
#[doc(inline)]
pub use dsplib_time_frequency::hilbert::{
    analytic, analytic_with_length, envelope, instantaneous_frequency, instantaneous_phase,
};
#[doc(inline)]
pub use dsplib_time_frequency::stft::frame::Scaling;
#[cfg(feature = "arrow")]
#[doc(inline)]
pub use dsplib_time_frequency::{
    ArrowTimeFrequencySink, ArrowTimeFrequencyStore, CoefficientCacheOptions, ScratchCompression,
    ScratchOptions, ScratchReceipt, time_frequency_cache_key,
};
#[doc(inline)]
pub use dsplib_time_frequency::{
    Average, ClassicalCoi, CrossSpectrumOptions, CwtBoundary, CwtConvolution, CwtExecutor,
    CwtNormalization, CwtOptions, CwtParallelStreamExecutor, CwtPlan, CwtResponseStorage,
    CwtStreamExecutor, DpssWavelets, EpochTransform, EpochTransformOptions, EpochTransformOutput,
    FftMode, IntegratedCwt, Istft, IstftOptions, MemoryTimeFrequencySink,
    PipelinedTimeFrequencySink, ShortTimeFft, Sides, Spectrogram, SpectrogramMode, StftBoundary,
    StftExecutor, StftFrameTime, StftMatrix, StftOptions, StftPadding, StftPlan, StftRange,
    StftScale, StftStreamExecutor, StockwellOptions, StockwellTransform, TimeFrequencyAxis,
    TimeFrequencyMetadata, TimeFrequencyPipelineLimits, TimeFrequencySink, TimeSlice, check_cola,
    check_nola, dpss_wavelets, epoch_transform_morlet, epoch_transform_multitaper,
    epoch_transform_stockwell, integrated_cwt, istft, spectrogram,
};
#[cfg(feature = "cuda")]
#[doc(inline)]
pub use dsplib_time_frequency::{CudaCwtExecutor, CudaCwtInfo, CudaCwtOptions};
#[cfg(any(feature = "cuda", feature = "opencl"))]
#[doc(inline)]
pub use dsplib_time_frequency::{GpuCwtPipelineOptions, GpuCwtStatistics};
#[cfg(feature = "opencl")]
#[doc(inline)]
pub use dsplib_time_frequency::{
    OpenClCwtExecutor, OpenClCwtInfo, OpenClCwtOptions, OpenClDeviceInfo, opencl_devices,
};
#[doc(inline)]
pub use dsplib_time_frequency::{coefficients, frame};
#[doc(inline)]
pub use dsplib_wavelets::continuous::morlet::{WaveletBank, morlet};
#[doc(inline)]
pub use dsplib_wavelets::{CwtWavelet, Gabor, SampledWavelet, TimeFrequencyLimits, WaveletFamily};
