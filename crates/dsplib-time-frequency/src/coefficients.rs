// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Dense complex results, size limits and worker settings of the time-frequency
//! transforms.

use std::ops::Range;

use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::{DspError, Planar, Result};
use dsplib_core::execution::{bytes, check_array_bytes};
use dsplib_core::invalid;

pub use dsplib_wavelets::TimeFrequencyLimits;

/// The number of channels that a time-frequency executor transforms at a time.
///
/// [`set_worker_ceiling`](dsplib_core::set_worker_ceiling) can only lower `workers`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TimeFrequencyExecution {
    /// Request at least one worker to process channels.
    pub workers: usize,
    /// Stack size of each worker thread in bytes. Must be positive when more
    /// than one worker runs.
    pub worker_stack_bytes: usize,
}

impl TimeFrequencyExecution {
    /// One worker on the calling thread.
    pub const fn serial() -> Self {
        Self {
            workers: 1,
            worker_stack_bytes: 0,
        }
    }

    pub(crate) fn resolve(&self, channels: usize) -> Result<usize> {
        if self.workers == 0 {
            return Err(invalid("time-frequency workers must be positive"));
        }
        let workers = dsplib_core::resolved_workers(self.workers, channels);
        if workers > 1 && self.worker_stack_bytes == 0 {
            return Err(invalid(
                "parallel time-frequency execution needs a positive worker stack size",
            ));
        }
        Ok(workers)
    }
}

/// Dense complex coefficients of every channel.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeFrequencyResult {
    /// Number of channels.
    pub channels: usize,
    /// Frequency of each row in hertz.
    pub frequencies_hz: Vec<f64>,
    /// Time of each column in seconds.
    pub times_seconds: Vec<f64>,
    /// Layout: `(channel * frequencies + frequency) * times + time`.
    pub coefficients: Vec<Complex<f64>>,
    /// One half-open time-index range per frequency, relative to the original segment.
    /// A wavelet transform takes it from the impulse energy near the edges. It does not
    /// bound the coefficient error and differs from the classical cone of influence.
    pub interior_times: Vec<Range<usize>>,
    /// Original samples that no complete frame of a short-time Fourier transform
    /// covers. Zero for a wavelet transform.
    pub uncovered_tail_samples: usize,
}

impl TimeFrequencyResult {
    /// Returns the time course of one channel and frequency, or `None` for an
    /// invalid index.
    pub fn row(&self, channel: usize, frequency: usize) -> Option<&[Complex<f64>]> {
        if channel >= self.channels || frequency >= self.frequencies_hz.len() {
            return None;
        }
        let count = self.times_seconds.len();
        let start = channel
            .checked_mul(self.frequencies_hz.len())?
            .checked_add(frequency)?
            .checked_mul(count)?;
        self.coefficients.get(start..start.checked_add(count)?)
    }
}

pub(crate) fn dimensions(
    samples: usize,
    channels: usize,
    frequencies: usize,
    times: usize,
    fft_samples: usize,
    limits: &TimeFrequencyLimits,
) -> Result<usize> {
    let values = stream_dimensions(samples, channels, frequencies, times, fft_samples, limits)?;
    dense_dimensions(values, frequencies, times, limits.max_output_bytes)?;
    Ok(values)
}

pub(crate) fn stream_dimensions(
    samples: usize,
    channels: usize,
    frequencies: usize,
    times: usize,
    fft_samples: usize,
    limits: &TimeFrequencyLimits,
) -> Result<usize> {
    for (value, maximum, name) in [
        (samples, limits.max_samples, "samples"),
        (channels, limits.max_channels, "channels"),
        (frequencies, limits.max_frequencies, "frequencies"),
        (times, limits.max_times, "times"),
        (fft_samples, limits.max_fft_samples, "FFT samples"),
    ] {
        if value == 0 || value > maximum {
            return Err(invalid(format!(
                "{name} must be in 1..={maximum}, got {value}"
            )));
        }
    }
    let values = channels
        .checked_mul(frequencies)
        .and_then(|n| n.checked_mul(times))
        .ok_or_else(|| invalid("time-frequency result dimensions overflow"))?;
    bytes(values, 16)?;
    Ok(values)
}

pub(crate) fn dense_dimensions(
    values: usize,
    frequencies: usize,
    times: usize,
    limit: u64,
) -> Result<()> {
    for (count, width, name) in [
        (values, 16, "time-frequency coefficients"),
        (frequencies, 8, "time-frequency result frequencies"),
        (times, 8, "time-frequency result times"),
        (
            frequencies,
            std::mem::size_of::<Range<usize>>(),
            "time-frequency result interior ranges",
        ),
    ] {
        check_array_bytes(count, width, limit, name)?;
    }
    Ok(())
}

/// Checks a block against a plan's shape and returns its samples.
pub(crate) fn validate_block<'a>(
    input: Planar<'a>,
    channels: usize,
    samples: usize,
) -> Result<&'a [f64]> {
    if input.channels() != channels {
        return Err(invalid(format!(
            "expected {channels} channels, got {}",
            input.channels()
        )));
    }
    validate_input(input.samples(), channels, samples)?;
    Ok(input.samples())
}

pub(crate) fn validate_input(input: &[f64], channels: usize, samples: usize) -> Result<()> {
    let expected = channels
        .checked_mul(samples)
        .ok_or_else(|| invalid("input dimensions overflow"))?;
    if input.len() != expected {
        return Err(invalid(format!(
            "expected {expected} planar samples, got {}",
            input.len()
        )));
    }
    if !input.iter().all(|v| v.is_finite()) {
        return Err(DspError::NonFinite("time-frequency input"));
    }
    Ok(())
}
