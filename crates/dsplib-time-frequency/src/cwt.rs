// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The continuous wavelet transform (CWT) by circular FFT convolution over the
//! whole segment, for built-in and caller-supplied wavelets.

pub(crate) mod epoch_transform;
pub(crate) mod executor;
#[cfg(any(feature = "cuda", feature = "opencl"))]
pub(crate) mod gpu;
pub(crate) mod integrated_cwt;
pub(crate) mod plan;
pub(crate) mod stream;

pub use epoch_transform::{
    DpssWavelets, EpochTransform, EpochTransformOptions, EpochTransformOutput, StockwellOptions,
    StockwellTransform, TimeSlice, dpss_wavelets, epoch_transform_morlet,
    epoch_transform_multitaper, epoch_transform_stockwell,
};
pub use executor::{CwtExecutor, CwtStreamExecutor};
pub use integrated_cwt::{CwtConvolution, IntegratedCwt, integrated_cwt};
pub use plan::{
    ClassicalCoi, CwtBoundary, CwtNormalization, CwtOptions, CwtPlan, CwtResponseStorage,
};
pub use stream::CwtParallelStreamExecutor;
