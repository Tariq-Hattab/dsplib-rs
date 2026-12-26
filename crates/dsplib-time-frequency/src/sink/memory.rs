// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A sink that keeps the coefficients in memory.

use std::mem::MaybeUninit;

use rustfft::num_complex::Complex;

use crate::sink::coefficient_sink::{TimeFrequencySink, validate_complete, validate_row};
use crate::sink::metadata::TimeFrequencyMetadata;
use crate::{Result, TimeFrequencyResult};
use dsplib_core::execution::check_array_bytes;
use dsplib_core::invalid;

/// A sink that holds the coefficients in memory. Each accepted write initializes its
/// range once. [`MemoryTimeFrequencySink::into_result`] returns the result only after
/// every row is complete.
pub struct MemoryTimeFrequencySink {
    limit: u64,
    tile_times: usize,
    metadata: Option<TimeFrequencyMetadata>,
    next_times: Vec<usize>,
    coefficients: Box<[MaybeUninit<Complex<f64>>]>,
    complete: bool,
}

impl MemoryTimeFrequencySink {
    /// Builds an empty sink that holds at most `max_bytes` per array and reports
    /// `tile_times` time points per tile.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when `tile_times` is zero.
    pub fn new(max_bytes: u64, tile_times: usize) -> Result<Self> {
        if tile_times == 0 {
            return Err(invalid("tile_times must be positive"));
        }
        Ok(Self {
            limit: max_bytes,
            tile_times,
            metadata: None,
            next_times: Vec::new(),
            coefficients: Box::new([]),
            complete: false,
        })
    }

    /// Returns the dense result of a finished sink.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when
    /// [`TimeFrequencySink::finish`] has not succeeded.
    pub fn into_result(self) -> Result<TimeFrequencyResult> {
        if !self.complete {
            return Err(invalid("time-frequency sink is incomplete"));
        }
        let m = self
            .metadata
            .ok_or_else(|| invalid("missing output metadata"))?;
        Ok(TimeFrequencyResult {
            channels: m.channels,
            frequencies_hz: m.frequencies_hz,
            times_seconds: (0..m.times.count).filter_map(|t| m.times.at(t)).collect(),
            // SAFETY: complete is set only after every row cursor is full, and a
            // cursor covers only ranges that write_row or a CWT channel commit filled.
            coefficients: unsafe { self.coefficients.assume_init() }.into_vec(),
            interior_times: m.interior_times,
            uncovered_tail_samples: m.uncovered_tail_samples,
        })
    }

    pub(crate) fn channel_output(
        &mut self,
        first: usize,
        count: usize,
        metadata: &TimeFrequencyMetadata,
    ) -> Result<MemoryChannelOutput<'_>> {
        let m = self
            .metadata
            .as_ref()
            .ok_or_else(|| invalid("sink has not begun"))?;
        let end = first
            .checked_add(count)
            .ok_or_else(|| invalid("channel range overflows"))?;
        if m != metadata || self.complete || count == 0 || end > m.channels {
            return Err(invalid("the channel range does not fit the open output"));
        }
        let rows = first * m.frequencies_hz.len()..end * m.frequencies_hz.len();
        if self.next_times[rows.clone()].iter().any(|&next| next != 0) {
            return Err(invalid("the channels have already been written"));
        }
        Ok(MemoryChannelOutput {
            values: &mut self.coefficients[rows.start * m.times.count..rows.end * m.times.count],
            cursors: &mut self.next_times[rows],
            times: m.times.count,
        })
    }
}

pub(crate) struct MemoryChannelOutput<'a> {
    pub values: &'a mut [MaybeUninit<Complex<f64>>],
    cursors: &'a mut [usize],
    times: usize,
}
impl MemoryChannelOutput<'_> {
    /// Marks the rows of these channels as complete.
    ///
    /// # Safety
    ///
    /// Every element of `values` must be initialized and finite. Only the
    /// parallel CWT executor calls this.
    pub unsafe fn commit(self) {
        self.cursors.fill(self.times);
    }
}

pub(crate) fn initialize_coefficients(
    destination: &mut [MaybeUninit<Complex<f64>>],
    values: &[Complex<f64>],
) -> Result<()> {
    if destination.len() != values.len() {
        return Err(invalid("coefficient initialization lengths differ"));
    }
    for (destination, &value) in destination.iter_mut().zip(values) {
        destination.write(value);
    }
    Ok(())
}

impl TimeFrequencySink for MemoryTimeFrequencySink {
    fn memory_sink(&mut self) -> Option<&mut MemoryTimeFrequencySink> {
        Some(self)
    }
    fn tile_times(&self) -> usize {
        self.tile_times
    }
    fn begin(&mut self, metadata: &TimeFrequencyMetadata) -> Result<()> {
        if self.metadata.is_some() {
            return Err(invalid("sink has already begun"));
        }
        metadata.validate()?;
        let values = metadata.values()?;
        let rows = metadata.channels * metadata.frequencies_hz.len();
        check_array_bytes(values, 16, self.limit, "coefficients in memory")?;
        check_array_bytes(
            rows,
            std::mem::size_of::<usize>(),
            self.limit,
            "output cursors",
        )?;
        self.next_times = vec![0; rows];
        self.coefficients = Box::<[Complex<f64>]>::new_uninit_slice(values);
        self.metadata = Some(metadata.clone());
        Ok(())
    }
    fn write_row(
        &mut self,
        channel: usize,
        frequency: usize,
        start_time: usize,
        values: &[Complex<f64>],
    ) -> Result<()> {
        let m = self
            .metadata
            .as_ref()
            .ok_or_else(|| invalid("sink has not begun"))?;
        let row = validate_row(
            m,
            &self.next_times,
            self.complete,
            channel,
            frequency,
            start_time,
            values,
        )?;
        let offset = row * m.times.count + start_time;
        initialize_coefficients(
            &mut self.coefficients[offset..offset + values.len()],
            values,
        )?;
        self.next_times[row] += values.len();
        Ok(())
    }
    fn finish(&mut self) -> Result<()> {
        let m = self
            .metadata
            .as_ref()
            .ok_or_else(|| invalid("sink has not begun"))?;
        validate_complete(m, &self.next_times, self.complete)?;
        self.complete = true;
        Ok(())
    }
}
