// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The continuous wavelet transform (CWT) on a GPU through CUDA or OpenCL, with the batch
//! scheduling and host code that both share.

#[cfg(feature = "cuda")]
pub(crate) mod cuda;
pub(crate) mod geometry;
pub(crate) mod host_data;
#[cfg(feature = "opencl")]
pub(crate) mod opencl;
pub(crate) mod schedule;
pub(crate) mod statistics;

#[cfg(feature = "cuda")]
pub use cuda::{CudaCwtExecutor, CudaCwtInfo, CudaCwtOptions};
pub use geometry::GpuCwtPipelineOptions;
pub(crate) use geometry::{GpuBatch, GpuGeometry};
pub(crate) use host_data::{GpuHostScratch, emit_batch};
#[cfg(feature = "opencl")]
pub use opencl::{
    OpenClCwtExecutor, OpenClCwtInfo, OpenClCwtOptions, OpenClDeviceInfo, opencl_devices,
};
pub(crate) use schedule::{GpuDriver, GpuInput, run};
pub use statistics::GpuCwtStatistics;
pub(crate) use statistics::GpuOverlap;
