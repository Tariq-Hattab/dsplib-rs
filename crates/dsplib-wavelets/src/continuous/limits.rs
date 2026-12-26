// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The size limits of a time-frequency plan and its wavelet.

use serde::{Deserialize, Serialize};

/// Size limits, checked before a plan allocates its numerical buffers.
///
/// Each byte limit applies to one array at a time. The input, the stack and the memory of
/// the allocator, the FFT planner and the thread pool do not count.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TimeFrequencyLimits {
    /// Largest number of samples per channel.
    pub max_samples: usize,
    /// Largest number of channels.
    pub max_channels: usize,
    /// Largest number of frequencies.
    pub max_frequencies: usize,
    /// Largest number of output times.
    pub max_times: usize,
    /// Largest FFT length.
    pub max_fft_samples: usize,
    /// Maximum order for wavelets with an order parameter.
    pub max_wavelet_order: usize,
    /// Largest size in bytes of each dense result array.
    pub max_output_bytes: u64,
    /// Largest size in bytes of each plan array and FFT scratch vector.
    pub max_buffer_bytes: u64,
}
