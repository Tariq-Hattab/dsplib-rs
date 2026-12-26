// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The trait of a coefficient sink and the checks of row order and completeness.

use rustfft::num_complex::Complex;

use crate::sink::memory::MemoryTimeFrequencySink;
use crate::sink::metadata::TimeFrequencyMetadata;
use crate::{DspError, Result};
use dsplib_core::invalid;

/// Receives the coefficients of a transform. A row is the time course of one channel and frequency.
///
/// The parts of a row arrive in time order, without gaps or duplicates. Rows may interleave.
/// Only successful writes lead to `finish`. An error can leave partial output.
pub trait TimeFrequencySink {
    /// Returns the in-memory output, for executors that fill whole channels directly.
    /// The default returns `None`, so wrappers and disk sinks receive rows through `write_row`.
    fn memory_sink(&mut self) -> Option<&mut MemoryTimeFrequencySink> {
        None
    }
    /// Returns the number of time points per tile of a short-time Fourier transform. Must
    /// be positive. A wavelet transform can write a full row, which a disk sink may split.
    fn tile_times(&self) -> usize;
    /// Prepares the sink for an output with `metadata`. Runs once, before any
    /// write.
    ///
    /// # Errors
    ///
    /// Returns an error when the sink cannot hold the output or has already
    /// begun. [`MemoryTimeFrequencySink`] returns [`DspError::Invalid`]
    /// when it has begun, when [`TimeFrequencyMetadata::validate`] fails, or
    /// when the coefficients or row cursors exceed its byte limit.
    fn begin(&mut self, metadata: &TimeFrequencyMetadata) -> Result<()>;
    /// Writes `values` to the row of `channel` and `frequency`, from `start_time` on.
    /// Copy any values the sink needs after this call.
    ///
    /// # Errors
    ///
    /// Returns an error when the sink rejects the write.
    /// [`MemoryTimeFrequencySink`] returns [`DspError::Invalid`] when it
    /// has not begun or is finished, when `channel`, `frequency` or the time
    /// range is out of range, when `values` is empty, or when `start_time` is
    /// not the next time of the row. It returns [`DspError::NonFinite`]
    /// when a value is not finite.
    fn write_row(
        &mut self,
        channel: usize,
        frequency: usize,
        start_time: usize,
        values: &[Complex<f64>],
    ) -> Result<()>;
    /// Writes a tile of consecutive frequencies, each with `times` values from `start_time`
    /// on. A sink may store it as one batch. The default calls
    /// [`TimeFrequencySink::write_row`] for each frequency.
    ///
    /// # Errors
    ///
    /// The default returns [`DspError::Invalid`] when `times` is zero,
    /// when `values` is empty or its length is not a multiple of `times`, or
    /// when a frequency index overflows. It also returns the errors of
    /// [`TimeFrequencySink::write_row`].
    fn write_tile(
        &mut self,
        channel: usize,
        first_frequency: usize,
        start_time: usize,
        times: usize,
        values: &[Complex<f64>],
    ) -> Result<()> {
        if times == 0 || values.is_empty() || !values.len().is_multiple_of(times) {
            return Err(invalid(
                "a coefficient tile needs whole rows of `times` values",
            ));
        }
        for (offset, row) in values.chunks_exact(times).enumerate() {
            self.write_row(
                channel,
                first_frequency
                    .checked_add(offset)
                    .ok_or_else(|| invalid("tile frequency overflows"))?,
                start_time,
                row,
            )?;
        }
        Ok(())
    }
    /// Marks the output complete after every row is written.
    ///
    /// # Errors
    ///
    /// Returns an error when the output is incomplete or cannot be completed.
    /// [`MemoryTimeFrequencySink`] returns [`DspError::Invalid`] when it
    /// has not begun, when a row is incomplete, or when it is already
    /// finished.
    fn finish(&mut self) -> Result<()>;
}

pub(crate) fn validate_row(
    m: &TimeFrequencyMetadata,
    next: &[usize],
    complete: bool,
    channel: usize,
    frequency: usize,
    start: usize,
    values: &[Complex<f64>],
) -> Result<usize> {
    if complete
        || channel >= m.channels
        || frequency >= m.frequencies_hz.len()
        || values.is_empty()
        || start
            .checked_add(values.len())
            .is_none_or(|end| end > m.times.count)
    {
        return Err(invalid(
            "a coefficient row is empty or out of range, or the sink is closed",
        ));
    }
    let row = channel * m.frequencies_hz.len() + frequency;
    if next[row] != start {
        return Err(invalid("coefficient row has a gap or duplicate"));
    }
    if values
        .iter()
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(DspError::NonFinite("coefficient sink"));
    }
    Ok(row)
}

pub(crate) fn validate_complete(
    m: &TimeFrequencyMetadata,
    next: &[usize],
    complete: bool,
) -> Result<()> {
    if complete || next.iter().any(|&t| t != m.times.count) {
        return Err(invalid(
            "coefficient sink is incomplete or already finished",
        ));
    }
    Ok(())
}
