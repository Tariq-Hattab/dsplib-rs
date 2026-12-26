// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Streamed methods that compute the output of each channel window by window.
//!
//! Workers read samples in place when the source holds them in memory. Otherwise a
//! reader thread fills a bounded queue. [`IncrementalWindows`] takes input in pieces.

use std::ops::Range;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use rayon::prelude::*;

use crate::{DspError, Planar, PlanarBuf, Result};
use dsplib_core::execution::spares::SpareShare;
use dsplib_core::execution::workers::{
    StageLimited, carry_limit, in_worker_pool, sized_for_writes,
};
use dsplib_core::execution::{bytes, cancelled, spares};
use dsplib_core::invalid;
use dsplib_core::stream::{SampleSource, SampleWindow, read_window_aligned_into};
use dsplib_utils::transform::finite;

/// A computation on one channel whose outputs `start..end` read the input indices
/// `lo..hi`. The indices can lie past either end of the channel.
#[doc(hidden)]
pub trait RowKernel: Sync {
    /// Returns the samples per input channel.
    fn input_frames(&self) -> usize;
    /// Returns the samples per output channel.
    fn output_frames(&self) -> usize;
    /// Returns the input indices `lo..hi` that outputs `start..end` read.
    fn input_span(&self, start: usize, end: usize) -> (isize, isize);
    /// Returns the source samples `first..past` that indices `lo..hi` read.
    fn source_range(&self, lo: isize, hi: isize) -> (usize, usize);
    /// Returns the values at input indices `lo..hi`. `row` holds the source samples
    /// from sample `first` on.
    fn extended(&self, row: &[f64], first: usize, lo: isize, hi: isize) -> Vec<f64>;
    /// Computes outputs `start..start + out.len()`. `input` holds the input values
    /// from the first index that output `start` reads.
    fn compute(&self, input: &[f64], start: usize, out: &mut [f64]) -> Result<()>;
}

/// One window's output range, input index range, and the input samples.
struct ReadWindow {
    start: usize,
    end: usize,
    lo: isize,
    hi: isize,
    first: usize,
    past: usize,
    samples: Vec<f64>,
}

/// Runs `kernel` over `channels` of `source` and passes each window to `sink` in order.
///
/// A reader thread reads up to `read_ahead` windows ahead, unless the source holds the samples in
/// memory.
#[doc(hidden)]
pub fn run_rows<S: SampleSource + Send + ?Sized, K: RowKernel>(
    source: &mut S,
    channels: &[usize],
    kernel: &K,
    (window_frames, read_ahead): (usize, usize),
    cancel: &AtomicBool,
    sink: &mut dyn FnMut(usize, Planar<'_>) -> Result<()>,
) -> Result<()> {
    if window_frames == 0 || read_ahead == 0 {
        return Err(invalid("the window and read-ahead must be positive"));
    }
    let in_memory: Option<Vec<&[f64]>> = channels
        .iter()
        .map(|&channel| source.channel_in_memory(channel))
        .collect();
    if let Some(rows) = in_memory {
        if rows.iter().any(|row| row.len() != kernel.input_frames()) {
            return Err(invalid("the source returned a different channel length"));
        }
        return run_in_place(&rows, kernel, window_frames, cancel, sink);
    }
    let read_ahead = read_ahead.min(kernel.output_frames().div_ceil(window_frames));
    // A queue slot holds the message and its sequence number.
    bytes(read_ahead, size_of::<(Result<ReadWindow>, usize)>())?;
    bytes(read_ahead + 1, size_of::<(Vec<f64>, usize)>())?;
    std::thread::scope(|scope| {
        // Drop the receiver before joining the reader, even if the sink stops early.
        let (sender, windows) = sync_channel(read_ahead);
        let (recycle, recycled) = sync_channel(read_ahead + 1);
        std::thread::Builder::new()
            .name("dsplib-reader".into())
            .spawn_scoped(
                scope,
                carry_limit(move || {
                    read_windows(
                        source,
                        channels,
                        kernel,
                        window_frames,
                        cancel,
                        (&sender, &recycled),
                    );
                }),
            )
            .map_err(|error| DspError::Kernel(format!("reader thread failed: {error}")))?;
        run_read_windows((&windows, &recycle), channels.len(), kernel, cancel, sink)
    })
}

/// Sends the inputs of every window of `window_frames` outputs to `windows`, in order.
///
/// The function takes its buffers from `recycled`. It stops when the receiver is gone
/// and after the first error, which it sends.
fn read_windows<S: SampleSource + ?Sized, K: RowKernel>(
    source: &mut S,
    channels: &[usize],
    kernel: &K,
    window_frames: usize,
    cancel: &AtomicBool,
    (windows, recycled): (&SyncSender<Result<ReadWindow>>, &Receiver<Vec<f64>>),
) {
    let mut start = 0;
    while start < kernel.output_frames() {
        let end = start
            .saturating_add(window_frames)
            .min(kernel.output_frames());
        let (lo, hi) = kernel.input_span(start, end);
        let (first, past) = kernel.source_range(lo, hi);
        let window = cancelled(cancel).and_then(|()| {
            let mut samples = recycled.try_recv().unwrap_or_default();
            read_window_aligned_into(
                source,
                &SampleWindow {
                    channels: channels.to_vec(),
                    start_sample: first,
                    sample_count: past - first,
                },
                &mut samples,
            )?;
            if past <= first || channels.len().checked_mul(past - first) != Some(samples.len()) {
                return Err(invalid("the source returned a different window shape"));
            }
            Ok(ReadWindow {
                start,
                end,
                lo,
                hi,
                first,
                past,
                samples,
            })
        });
        let failed = window.is_err();
        if windows.send(window).is_err() || failed {
            return;
        }
        start = end;
    }
}

/// Computes outputs `start..end` of every row into `samples`, one row after the other.
///
/// Each row holds the source samples from `first` on. The outputs read indices
/// `lo..hi`.
fn run_window<K: RowKernel + ?Sized>(
    kernel: &K,
    (rows, first): (&[&[f64]], usize),
    (start, end, lo, hi): (usize, usize, isize, isize),
    samples: &mut Vec<f64>,
) -> Result<()> {
    let count = rows
        .len()
        .checked_mul(end - start)
        .ok_or_else(|| invalid("the window size overflows"))?;
    bytes(count, size_of::<f64>())?;
    sized_for_writes(samples, count);
    let inside = lo >= 0 && hi <= kernel.input_frames() as isize;
    in_worker_pool(|| {
        samples
            .par_chunks_mut(end - start)
            .zip(rows.par_iter())
            .limited_try_for_each(|(out, row)| {
                if inside {
                    kernel.compute(&row[lo as usize - first..], start, out)?;
                } else {
                    kernel.compute(&kernel.extended(row, first, lo, hi), start, out)?;
                }
                finite(out)
            })
    })?
}

/// Runs `kernel` over channels that the source holds in memory. It reads them in place.
fn run_in_place<K: RowKernel>(
    rows: &[&[f64]],
    kernel: &K,
    window_frames: usize,
    cancel: &AtomicBool,
    sink: &mut dyn FnMut(usize, Planar<'_>) -> Result<()>,
) -> Result<()> {
    let mut samples = Vec::new();
    let mut start = 0;
    while start < kernel.output_frames() {
        cancelled(cancel)?;
        let end = start
            .saturating_add(window_frames)
            .min(kernel.output_frames());
        let (lo, hi) = kernel.input_span(start, end);
        run_window(kernel, (rows, 0), (start, end, lo, hi), &mut samples)?;
        sink(start, Planar::new(&samples, rows.len())?)?;
        start = end;
    }
    Ok(())
}

/// Runs `kernel` on each window from `windows`, passes the outputs to `sink` and
/// returns the input buffer through `recycle`.
fn run_read_windows<K: RowKernel>(
    (windows, recycle): (&Receiver<Result<ReadWindow>>, &SyncSender<Vec<f64>>),
    channel_count: usize,
    kernel: &K,
    cancel: &AtomicBool,
    sink: &mut dyn FnMut(usize, Planar<'_>) -> Result<()>,
) -> Result<()> {
    let mut samples = Vec::new();
    for window in windows {
        let ReadWindow {
            start,
            end,
            lo,
            hi,
            first,
            past,
            samples: input,
        } = window?;
        cancelled(cancel)?;
        let rows: Vec<&[f64]> = input.chunks(past - first).collect();
        run_window(kernel, (&rows, first), (start, end, lo, hi), &mut samples)?;
        // A full queue or a finished reader leaves the buffer to be freed.
        recycle.try_send(input).ok();
        sink(start, Planar::new(&samples, channel_count)?)?;
    }
    Ok(())
}

/// Computes a streamed method from successive input blocks.
///
/// For a finite impulse response (FIR) filter, the windows match
/// [`fir_stream`](crate::fir_stream). For resampling, they match `resample_stream`.
pub struct IncrementalWindows {
    /// The method. `None` passes the input through.
    kernel: Option<Box<dyn RowKernel + Send>>,
    channels: usize,
    input_frames: usize,
    output_frames: usize,
    window: usize,
    /// Held input samples per channel, from source sample `held_first`.
    held: Vec<Vec<f64>>,
    held_first: usize,
    received: usize,
    /// The first output of the next window.
    next: usize,
    /// For each window that needs padding, stores its first output index and the earliest input
    /// sample needed by this or any later padded window.
    edges: Vec<(usize, usize)>,
    _share: SpareShare,
}

impl Drop for IncrementalWindows {
    fn drop(&mut self) {
        for row in self.held.drain(..) {
            spares::give(row);
        }
    }
}

impl std::fmt::Debug for IncrementalWindows {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("IncrementalWindows")
            .field("channels", &self.channels)
            .field("input_frames", &self.input_frames)
            .field("output_frames", &self.output_frames)
            .field("window", &self.window)
            .field("received", &self.received)
            .field("next", &self.next)
            .finish_non_exhaustive()
    }
}

impl IncrementalWindows {
    /// Prepares `kernel` for `channels` channels of `input_frames` samples, in windows
    /// of `window` outputs. `None` passes the input through.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `channels`, `input_frames` or `window` is zero.
    #[doc(hidden)]
    pub fn from_kernel(
        kernel: Option<Box<dyn RowKernel + Send>>,
        channels: usize,
        input_frames: usize,
        window: usize,
    ) -> Result<Self> {
        if channels == 0 || input_frames == 0 || window == 0 {
            return Err(invalid(
                "a streamed method needs channels, samples and a window of at least one",
            ));
        }
        let output_frames = kernel
            .as_ref()
            .map_or(input_frames, |kernel| kernel.output_frames());
        bytes(channels, size_of::<Vec<f64>>())?;
        let edges = kernel.as_deref().map_or_else(Vec::new, |kernel| {
            edge_windows(kernel, window, output_frames)
        });
        Ok(Self {
            kernel,
            channels,
            input_frames,
            output_frames,
            window,
            held: vec![Vec::new(); channels],
            held_first: 0,
            received: 0,
            next: 0,
            edges,
            _share: SpareShare::new(channels),
        })
    }

    /// Returns the output samples per channel after all input.
    #[must_use]
    pub fn output_frames(&self) -> usize {
        self.output_frames
    }

    /// Returns `outputs` widened to whole windows, the unit that the method computes.
    ///
    /// Each output then comes from the same window as in a sequential run and has the
    /// same bits.
    #[must_use]
    pub fn whole_windows(&self, outputs: Range<usize>) -> Range<usize> {
        let first = outputs.start / self.window * self.window;
        let past = outputs
            .end
            .div_ceil(self.window)
            .saturating_mul(self.window)
            .min(self.output_frames);
        first..past
    }

    /// Returns the input samples that `outputs` read. Padding past an end of the
    /// segment can widen the range.
    #[must_use]
    pub fn source_samples(&self, outputs: Range<usize>) -> Range<usize> {
        let Some(kernel) = self.kernel.as_deref() else {
            return outputs;
        };
        let (lo, hi) = kernel.input_span(outputs.start, outputs.end);
        let (first, past) = kernel.source_range(lo, hi);
        first..past
    }

    /// Computes `outputs` with the same bits as a sequential run.
    ///
    /// `input` holds the samples from `first_sample` on. It must contain the
    /// [`source_samples`](Self::source_samples) of `outputs`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set.
    /// Returns [`DspError::Invalid`] when `outputs` is empty, ends past the
    /// output, or is not whole windows, or when `input` has another channel
    /// count or does not hold the samples.
    /// Returns [`DspError::NonFinite`] when an output sample is NaN or
    /// infinite, and the errors of the method's kernel.
    pub fn compute_range(
        &self,
        outputs: Range<usize>,
        input: Planar<'_>,
        first_sample: usize,
        cancel: &AtomicBool,
    ) -> Result<PlanarBuf> {
        cancelled(cancel)?;
        if outputs.is_empty()
            || outputs.end > self.output_frames
            || self.whole_windows(outputs.clone()) != outputs
        {
            return Err(invalid("the outputs are not whole windows of the method"));
        }
        let needed = self.source_samples(outputs.clone());
        if input.channels() != self.channels
            || needed.start < first_sample
            || needed.end > first_sample + input.frames()
        {
            return Err(invalid(
                "the input does not hold the samples the outputs read",
            ));
        }
        let Some(kernel) = self.kernel.as_deref() else {
            let rows: Vec<&[f64]> = input
                .rows()
                .map(|row| &row[outputs.start - first_sample..outputs.end - first_sample])
                .collect();
            finite(input.samples())?;
            return PlanarBuf::from_rows(rows);
        };
        let (lo, hi) = kernel.input_span(outputs.start, outputs.end);
        let rows: Vec<&[f64]> = input.rows().collect();
        let mut samples = Vec::new();
        run_window(
            kernel,
            (&rows, first_sample),
            (outputs.start, outputs.end, lo, hi),
            &mut samples,
        )?;
        PlanarBuf::new(samples, self.channels)
    }

    /// Takes the next samples of every channel. Returns the completed outputs or `None` if no
    /// window is complete.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set.
    /// Returns [`DspError::Invalid`] when `input` has another channel count,
    /// or more samples than the method has left to take.
    /// Returns [`DspError::NonFinite`] when an output sample is NaN or
    /// infinite, and the errors of the method's kernel.
    pub fn push(&mut self, input: Planar<'_>, cancel: &AtomicBool) -> Result<Option<PlanarBuf>> {
        self.push_into(input, cancel, Vec::new())
    }

    /// Works as [`push`](Self::push) and writes into the memory of `spare` for the first
    /// output window.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`IncrementalWindows::push`].
    pub fn push_into(
        &mut self,
        input: Planar<'_>,
        cancel: &AtomicBool,
        spare: Vec<f64>,
    ) -> Result<Option<PlanarBuf>> {
        cancelled(cancel)?;
        if input.channels() != self.channels {
            return Err(invalid(format!(
                "the streamed method takes {} channels, not {}",
                self.channels,
                input.channels()
            )));
        }
        if input.frames() > self.input_frames - self.received {
            return Err(invalid("more samples than the segment holds"));
        }
        self.received += input.frames();
        let Some(kernel) = self.kernel.as_deref() else {
            finite(input.samples())?;
            self.next = self.received;
            return Ok(Some(input.to_buf()));
        };
        let incoming: Vec<&[f64]> = input.rows().collect();
        in_worker_pool(|| {
            self.held
                .par_iter_mut()
                .zip(incoming.par_iter())
                .limited_for_each(|(row, values)| {
                    if row.capacity() == 0 {
                        *row = spares::take(values.len());
                        row.clear();
                    }
                    row.extend_from_slice(values);
                });
        })?;
        let mut windows: Vec<Vec<f64>> = Vec::new();
        let mut spare = Some(spare);
        while self.next < self.output_frames {
            cancelled(cancel)?;
            let end = (self.next + self.window).min(self.output_frames);
            let (lo, hi) = kernel.input_span(self.next, end);
            let (first, past) = kernel.source_range(lo, hi);
            if past > self.received {
                break;
            }
            if first < self.held_first {
                return Err(DspError::Kernel(
                    "a window reads input samples already released".into(),
                ));
            }
            let rows: Vec<&[f64]> = self.held.iter().map(Vec::as_slice).collect();
            let mut samples = spare.take().unwrap_or_default();
            run_window(
                kernel,
                (&rows, self.held_first),
                (self.next, end, lo, hi),
                &mut samples,
            )?;
            windows.push(samples);
            self.next = end;
        }
        let keep = if self.next < self.output_frames {
            least_read(
                kernel,
                &self.edges,
                self.window,
                self.output_frames,
                self.next,
            )
        } else {
            self.received
        };
        if keep > self.held_first {
            let release = (keep - self.held_first).min(self.held[0].len());
            in_worker_pool(|| {
                self.held.par_iter_mut().limited_for_each(|row| {
                    row.drain(..release);
                });
            })?;
            self.held_first += release;
        }
        // A single window needs no copy.
        match windows.len() {
            0 => Ok(None),
            1 => PlanarBuf::new(windows.swap_remove(0), self.channels).map(Some),
            _ => {
                let mut rows = vec![Vec::new(); self.channels];
                for window in &windows {
                    let frames = window.len() / self.channels;
                    for (row, values) in rows.iter_mut().zip(window.chunks_exact(frames)) {
                        row.extend_from_slice(values);
                    }
                }
                PlanarBuf::from_rows(rows).map(Some)
            }
        }
    }
}

/// Returns the first output of each window that reads past either end of the input.
///
/// Each comes with the least source sample that this or a later such window reads.
/// `window` is the number of outputs per window.
pub(crate) fn edge_windows(
    kernel: &dyn RowKernel,
    window: usize,
    output_frames: usize,
) -> Vec<(usize, usize)> {
    let frames = kernel.input_frames() as isize;
    let span = |start: usize| kernel.input_span(start, (start + window).min(output_frames));
    let last = (output_frames - 1) / window * window;
    let mut starts = Vec::new();
    let mut start = 0;
    while start <= last && span(start).0 < 0 {
        starts.push(start);
        start += window;
    }
    let mut start = last;
    while span(start).1 > frames {
        starts.push(start);
        if start == 0 {
            break;
        }
        start -= window;
    }
    starts.sort_unstable();
    starts.dedup();
    let mut edges: Vec<(usize, usize)> = starts
        .into_iter()
        .map(|start| {
            let (lo, hi) = span(start);
            (start, kernel.source_range(lo, hi).0)
        })
        .collect();
    for index in (0..edges.len().saturating_sub(1)).rev() {
        edges[index].1 = edges[index].1.min(edges[index + 1].1);
    }
    edges
}

/// Returns the least source sample that the window at output `next` or a later window reads.
///
/// Windows inside the input read ascending samples. The next window and the edge windows therefore
/// bound every later one.
pub(crate) fn least_read(
    kernel: &dyn RowKernel,
    edges: &[(usize, usize)],
    window: usize,
    output_frames: usize,
    next: usize,
) -> usize {
    let (lo, hi) = kernel.input_span(next, (next + window).min(output_frames));
    let least = kernel.source_range(lo, hi).0;
    let later = edges.partition_point(|&(start, _)| start < next);
    edges.get(later).map_or(least, |&(_, edge)| least.min(edge))
}

/// Passes `input` through `push` in pieces of `piece` samples and joins the outputs,
/// one channel after the other.
#[cfg(test)]
pub(crate) fn fed_in_pieces(
    mut push: impl FnMut(Planar<'_>) -> Result<Option<PlanarBuf>>,
    input: Planar<'_>,
    piece: usize,
) -> Vec<f64> {
    let mut rows = vec![Vec::new(); input.channels()];
    let mut start = 0;
    while start < input.frames() {
        let end = (start + piece).min(input.frames());
        let part: Vec<f64> = input
            .rows()
            .flat_map(|row| row[start..end].iter().copied())
            .collect();
        let pushed = push(Planar::new(&part, input.channels()).unwrap()).unwrap();
        if let Some(output) = pushed {
            for (row, values) in rows.iter_mut().zip(output.rows()) {
                row.extend_from_slice(values);
            }
        }
        start = end;
    }
    rows.concat()
}
