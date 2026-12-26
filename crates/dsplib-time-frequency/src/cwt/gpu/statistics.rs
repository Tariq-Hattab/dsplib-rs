// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Counters and timings of a GPU transform.

use std::collections::VecDeque;

use crate::Result;
use dsplib_core::invalid;

/// Counters and timings of the last GPU CWT transform. Each transform starts
/// them from zero.
#[derive(Debug, Clone, Default, serde::Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct GpuCwtStatistics {
    /// Channel batches processed.
    pub channel_batches: usize,
    /// Channel-by-scale FFT batches queued.
    pub fft_batches: usize,
    /// Largest number of batches in flight at one time.
    pub peak_in_flight_batches: usize,
    /// Bytes of padded input uploaded to the device.
    pub input_upload_bytes: u64,
    /// Bytes of wavelet responses uploaded to the device.
    pub response_upload_bytes: u64,
    /// Bytes of coefficients downloaded from the device.
    pub coefficient_download_bytes: u64,
    /// Summed device time of the product, the inverse FFT and the crop, in
    /// milliseconds. It leaves out the forward FFT, the input upload and the host
    /// work, so it does not measure throughput.
    pub compute_ms: f64,
    /// Summed device event durations of the coefficient downloads, in
    /// milliseconds.
    pub download_ms: f64,
    /// Time in milliseconds that the product, inverse FFT and crop overlap the
    /// downloads of earlier batches, from the event timestamps. Device busy time
    /// is a different measure.
    pub compute_download_overlap_ms: f64,
}

pub(crate) struct GpuOverlap {
    downloads: VecDeque<(f64, f64)>,
    capacity: usize,
}
impl GpuOverlap {
    pub fn new(capacity: usize) -> Self {
        Self {
            downloads: VecDeque::with_capacity(capacity),
            capacity,
        }
    }
    pub fn clear(&mut self) {
        self.downloads.clear();
    }
    pub fn record(&mut self, intervals: [f64; 4]) -> Result<f64> {
        let [start, end, copy_start, copy_end] = intervals;
        if intervals.iter().any(|v| !v.is_finite()) || end < start || copy_end < copy_start {
            return Err(invalid("GPU profiling timestamps are invalid"));
        }
        let overlap = self
            .downloads
            .iter()
            .map(|&(a, b)| (end.min(b) - start.max(a)).max(0.0))
            .sum();
        if self.downloads.len() == self.capacity {
            self.downloads.pop_front();
        }
        self.downloads.push_back((copy_start, copy_end));
        Ok(overlap)
    }
}
