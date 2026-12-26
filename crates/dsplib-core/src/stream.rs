// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Windowed sample access through [`SampleSource`].
//! [`Planar`] and [`PlanarBuf`] read from memory.
//!
#![doc = include_str!("../docs/samples.md")]

use std::ops::Range;
use std::sync::mpsc::{channel, sync_channel};

use crate::execution::placement::Placement;
use crate::execution::workers::carry_limit;
use crate::{Planar, PlanarBuf, Result, invalid};

/// A request for the same range of samples from one or more channels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleWindow {
    /// 0-based source channel indices in any order. The block keeps this order.
    pub channels: Vec<usize>,
    /// Index of the first sample, counting from zero.
    pub start_sample: usize,
    /// Samples per channel.
    pub sample_count: usize,
}

/// The samples that a [`SampleWindow`] requests. All samples of one channel
/// come before those of the next.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleBlock {
    /// The window's channel list.
    pub channels: Vec<usize>,
    /// The window's first sample.
    pub start_sample: usize,
    /// Samples per channel.
    pub sample_count: usize,
    /// Samples grouped by channel in the order given by `channels`.
    pub samples: Vec<f64>,
}

impl SampleBlock {
    /// Creates a block over `samples`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `samples`
    /// does not hold exactly `channels.len() * sample_count` values.
    pub fn new(
        channels: Vec<usize>,
        start_sample: usize,
        sample_count: usize,
        samples: Vec<f64>,
    ) -> Result<Self> {
        let expected = channels
            .len()
            .checked_mul(sample_count)
            .ok_or_else(|| invalid("sample block dimensions overflow usize"))?;
        if samples.len() != expected {
            return Err(invalid(format!(
                "sample block has {} values, expected {expected} ({} channels x {sample_count} samples)",
                samples.len(),
                channels.len(),
            )));
        }
        Ok(Self {
            channels,
            start_sample,
            sample_count,
            samples,
        })
    }
}

/// A bounded-memory reader of samples, one window per call.
pub trait SampleSource {
    /// Reads one window of samples.
    ///
    /// # Errors
    ///
    /// Returns an error when the window is out of range or the read fails.
    fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock>;

    /// Reads one window's samples into `samples` and replaces its contents.
    /// The default changes `samples` only on success. Sources that read straight into this
    /// buffer can leave partial data on error.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`SampleSource::read_window`].
    fn read_window_into(&mut self, window: &SampleWindow, samples: &mut Vec<f64>) -> Result<()> {
        *samples = read_exact_window(self, window)?.samples;
        Ok(())
    }

    /// Returns every sample of `channel` when the source holds them in memory
    /// or in a mapped file, else `None`.
    ///
    /// Streamed methods read such samples in place, without a copy.
    fn channel_in_memory(&self, _channel: usize) -> Option<&[f64]> {
        None
    }

    /// Returns the number of channels.
    fn channel_count(&self) -> usize;

    /// Returns the sample count of the longest channel.
    fn sample_count(&self) -> usize;

    /// Returns the sample count of one channel. Sources with channels of
    /// different lengths override this.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `channel`
    /// is out of range.
    fn channel_sample_count(&self, channel: usize) -> Result<usize> {
        if channel >= self.channel_count() {
            return Err(invalid(format!("channel {channel} is out of range")));
        }
        Ok(self.sample_count())
    }

    /// Returns the alignment in samples. Both `start_sample` and `sample_count` must be
    /// multiples of this value.
    ///
    /// The default of 1 permits every range. A source of records returns the record length.
    fn window_alignment(&self) -> usize {
        1
    }
}

fn read_exact_window<S: SampleSource + ?Sized>(
    source: &mut S,
    window: &SampleWindow,
) -> Result<SampleBlock> {
    let block = source.read_window(window)?;
    if block.channels != window.channels
        || block.start_sample != window.start_sample
        || block.sample_count != window.sample_count
        || block.sample_count.checked_mul(block.channels.len()) != Some(block.samples.len())
    {
        return Err(invalid("the source returned a different window"));
    }
    Ok(block)
}

/// Reads `window` from a source that has a [`SampleSource::window_alignment`].
///
/// The read covers whole records. The block holds only the samples of `window`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the window
/// range overflows or the aligned read returns inconsistent metadata or too few samples.
/// Also returns any error from the source.
pub fn read_window_aligned<S: SampleSource + ?Sized>(
    source: &mut S,
    window: &SampleWindow,
) -> Result<SampleBlock> {
    // An alignment of 0 counts as 1 (no constraint).
    let alignment = source.window_alignment().max(1);
    if alignment == 1 {
        return read_exact_window(source, window);
    }
    let end = window
        .start_sample
        .checked_add(window.sample_count)
        .ok_or_else(|| invalid("window sample range overflows usize"))?;
    // Round the start down and the end up to record boundaries, then clamp the
    // end to the source length.
    let aligned_start = (window.start_sample / alignment) * alignment;
    let aligned_end = end
        .div_ceil(alignment)
        .checked_mul(alignment)
        .ok_or_else(|| invalid("aligned window end overflows usize"))?
        .min(source.sample_count());
    if aligned_end <= aligned_start {
        return read_exact_window(source, window);
    }
    let block = source.read_window(&SampleWindow {
        channels: window.channels.clone(),
        start_sample: aligned_start,
        sample_count: aligned_end - aligned_start,
    })?;
    // Check the length of each row before trimming. A short row can run into the next channel.
    if block.sample_count < end - aligned_start
        || block.channels != window.channels
        || block.start_sample != aligned_start
        || block.sample_count.checked_mul(block.channels.len()) != Some(block.samples.len())
    {
        return Err(invalid("aligned read does not cover the requested window"));
    }
    if aligned_start == window.start_sample && block.sample_count == window.sample_count {
        return Ok(block);
    }
    let lead = window.start_sample - aligned_start;
    let mut samples = Vec::with_capacity(window.channels.len() * window.sample_count);
    for channel in 0..window.channels.len() {
        let from = channel * block.sample_count + lead;
        let Some(slice) = block.samples.get(from..from + window.sample_count) else {
            return Err(invalid(format!(
                "aligned read returned {} values, too few to trim channel {channel}",
                block.samples.len()
            )));
        };
        samples.extend_from_slice(slice);
    }
    SampleBlock::new(
        window.channels.clone(),
        window.start_sample,
        window.sample_count,
        samples,
    )
}

/// Reads `window` into `samples` as [`read_window_aligned`] does. A source
/// without an alignment can read straight into the buffer.
///
/// # Errors
///
/// Returns the errors of [`read_window_aligned`] or an error if the source
/// returns the wrong number of samples. On failure the buffer may have changed.
pub fn read_window_aligned_into<S: SampleSource + ?Sized>(
    source: &mut S,
    window: &SampleWindow,
    samples: &mut Vec<f64>,
) -> Result<()> {
    if source.window_alignment() <= 1 {
        source.read_window_into(window, samples)?;
        if window.channels.len().checked_mul(window.sample_count) != Some(samples.len()) {
            return Err(invalid("the source returned a different window size"));
        }
        return Ok(());
    }
    *samples = read_window_aligned(source, window)?.samples;
    Ok(())
}

/// Reads `spans` of `channels` on a reader thread and runs `job` on each on the calling thread.
///
/// Spans run in order. At most `read_ahead` of them wait, where zero counts as one. `job` takes the
/// position in `spans` and the samples, and returns a buffer for a later read.
///
/// # Errors
///
/// Returns the first error of the source or of `job`, and
/// [`DspError::Kernel`](crate::DspError::Kernel) when the thread does not start.
pub fn each_span<S, F, E>(
    source: &mut S,
    channels: &[usize],
    spans: &[Range<usize>],
    read_ahead: usize,
    mut job: F,
) -> std::result::Result<(), E>
where
    S: SampleSource + Send + ?Sized,
    F: FnMut(usize, PlanarBuf) -> std::result::Result<Vec<f64>, E>,
    E: From<crate::DspError>,
{
    let (sender, windows) = sync_channel(read_ahead.max(1).min(spans.len()));
    let (give_back, spare) = channel::<Vec<f64>>();
    std::thread::scope(|scope| {
        // An early return drops the receiver. That closes the queue and ends the
        // reader.
        let windows = windows;
        std::thread::Builder::new()
            .name("dsplib-span-reader".into())
            .spawn_scoped(
                scope,
                carry_limit(move || {
                    Placement::current().pin_current_thread(0);
                    for span in spans {
                        let mut samples = spare.try_recv().unwrap_or_default();
                        let window = read_window_aligned_into(
                            source,
                            &SampleWindow {
                                channels: channels.to_vec(),
                                start_sample: span.start,
                                sample_count: span.len(),
                            },
                            &mut samples,
                        )
                        .and_then(|()| PlanarBuf::new(samples, channels.len()));
                        let failed = window.is_err();
                        // A closed queue means the job stopped, and it holds the error.
                        if sender.send(window).is_err() || failed {
                            return;
                        }
                    }
                }),
            )
            .map_err(|error| crate::DspError::Kernel(format!("reader thread failed: {error}")))?;
        for (index, window) in windows.iter().enumerate() {
            let buffer = job(index, window?)?;
            // The reader has ended when this fails, so the buffer has no use.
            let _ = give_back.send(buffer);
        }
        Ok(())
    })
}

impl SampleSource for Planar<'_> {
    fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock> {
        let mut samples = Vec::new();
        self.read_window_into(window, &mut samples)?;
        SampleBlock::new(
            window.channels.clone(),
            window.start_sample,
            window.sample_count,
            samples,
        )
    }

    fn read_window_into(&mut self, window: &SampleWindow, samples: &mut Vec<f64>) -> Result<()> {
        let end = window
            .start_sample
            .checked_add(window.sample_count)
            .filter(|end| *end <= self.frames())
            .ok_or_else(|| {
                invalid(format!(
                    "window {}..+{} exceeds the {} samples",
                    window.start_sample,
                    window.sample_count,
                    self.frames()
                ))
            })?;
        if let Some(channel) = window.channels.iter().find(|&&c| c >= self.channels()) {
            return Err(invalid(format!("channel {channel} is out of range")));
        }
        let rows: Vec<&[f64]> = window
            .channels
            .iter()
            .map(|&channel| &self.channel(channel)[window.start_sample..end])
            .collect();
        crate::execution::workers::copy_rows_into(&rows, window.sample_count, samples)
    }

    fn channel_in_memory(&self, channel: usize) -> Option<&[f64]> {
        (channel < self.channels()).then(|| self.channel(channel))
    }

    fn channel_count(&self) -> usize {
        self.channels()
    }

    fn sample_count(&self) -> usize {
        self.frames()
    }
}

impl SampleSource for PlanarBuf {
    fn channel_in_memory(&self, channel: usize) -> Option<&[f64]> {
        (channel < self.channels()).then(|| self.channel(channel))
    }

    fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock> {
        self.view().read_window(window)
    }

    fn read_window_into(&mut self, window: &SampleWindow, samples: &mut Vec<f64>) -> Result<()> {
        self.view().read_window_into(window, samples)
    }

    fn channel_count(&self) -> usize {
        self.channels()
    }

    fn sample_count(&self) -> usize {
        self.frames()
    }
}
