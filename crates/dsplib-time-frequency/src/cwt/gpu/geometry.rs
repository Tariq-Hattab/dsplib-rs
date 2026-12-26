// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The batch settings of a GPU transform and the buffer sizes that follow from them.

use crate::{CwtBoundary, CwtPlan, Result};
use dsplib_core::invalid;

/// Batch sizes and queue depth of a GPU CWT executor. Every field must be
/// positive.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GpuCwtPipelineOptions {
    /// Maximum data channels in one FFT batch on the device.
    pub channel_batch: usize,
    /// Number of output buffers, which is the most batches in flight at one time.
    /// When every buffer is in use, the executor waits for the oldest batch.
    pub in_flight_batches: usize,
    /// Maximum number of wavelet responses on the device at once. If all frequencies
    /// fit, the executor uploads each response once. A smaller limit saves device memory.
    pub resident_response_scales: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GpuBatch {
    pub channel: usize,
    pub channels: usize,
    pub frequency: usize,
    pub frequencies: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GpuGeometry {
    pub n: usize,
    pub samples: usize,
    pub channels: usize,
    pub scales: usize,
    pub resident: usize,
    pub slots: usize,
    pub spectrum_values: usize,
    pub response_values: usize,
    pub product_values: usize,
    pub output_values: usize,
    pub scratch_bytes: u64,
    pub pad: usize,
}
impl GpuGeometry {
    pub fn new(plan: &CwtPlan, scales: usize, options: GpuCwtPipelineOptions) -> Result<Self> {
        if scales == 0
            || options.channel_batch == 0
            || options.in_flight_batches == 0
            || options.resident_response_scales == 0
        {
            return Err(invalid(
                "the GPU batch sizes, response count and queue depth must be positive",
            ));
        }
        let n = plan.options.fft_samples;
        let channels = options.channel_batch.min(plan.channels);
        let scales = scales.min(plan.options.frequencies_hz.len());
        let resident = options
            .resident_response_scales
            .min(plan.options.frequencies_hz.len());
        if resident < scales {
            return Err(invalid(
                "`resident_response_scales` must cover one scale batch",
            ));
        }
        let mul = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| invalid("GPU geometry overflows"))
        };
        let pad = match plan.options.boundary {
            CwtBoundary::Periodic => 0,
            CwtBoundary::Zero { pad_samples } | CwtBoundary::OddReflect { pad_samples } => {
                pad_samples
            }
        };
        let reflected = if matches!(plan.options.boundary, CwtBoundary::OddReflect { .. }) {
            plan.samples
                .checked_add(mul(pad, 2)?)
                .ok_or_else(|| invalid("reflection geometry overflows"))?
        } else {
            0
        };
        let source_bytes = (mul(channels, plan.samples)? as u64)
            .checked_mul(8)
            .ok_or_else(|| invalid("GPU source staging overflows"))?;
        let descriptor_bytes = (options.in_flight_batches as u64)
            .checked_mul(
                (std::mem::size_of::<GpuBatch>() + std::mem::size_of::<(f64, f64)>()) as u64,
            )
            .ok_or_else(|| invalid("GPU descriptor budget overflows"))?;
        let scratch_bytes = (n as u64)
            .checked_mul(24)
            .and_then(|v| v.checked_add(reflected as u64 * 8))
            .and_then(|v| v.checked_add(source_bytes))
            .and_then(|v| v.checked_add(descriptor_bytes))
            .ok_or_else(|| invalid("GPU host scratch overflows"))?;
        let rows = mul(channels, scales)?;
        Ok(Self {
            n,
            samples: plan.samples,
            channels,
            scales,
            resident,
            slots: options.in_flight_batches,
            spectrum_values: mul(channels, n)?,
            response_values: mul(resident, n)?,
            product_values: mul(rows, n)?,
            output_values: mul(rows, plan.samples)?,
            scratch_bytes,
            pad,
        })
    }
    pub fn host_bytes(&self) -> Result<u64> {
        self.spectrum_values
            .checked_add(self.response_values)
            .and_then(|v| v.checked_add(self.output_values.checked_mul(self.slots)?))
            .and_then(|v| (v as u64).checked_mul(16))
            .and_then(|v| v.checked_add(self.scratch_bytes))
            .ok_or_else(|| invalid("GPU pinned host budget overflows"))
    }
    pub fn device_values(&self) -> Result<usize> {
        self.spectrum_values
            .checked_add(self.response_values)
            .and_then(|v| {
                v.checked_add(
                    self.product_values
                        .checked_add(self.output_values)?
                        .checked_mul(self.slots)?,
                )
            })
            .ok_or_else(|| invalid("GPU device budget overflows"))
    }
}
