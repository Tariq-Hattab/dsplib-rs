// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Filters a long segment in blocks, with the same result as in memory.
//!
//! [`IirStream`] keeps the filter state at each block boundary, so several workers can
//! filter blocks of one channel at once. It can read samples more than once.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[cfg(any(doc, test))]
use crate::DspError;
use crate::detrend::{Detrend, Trend};
use crate::primitives::apply::iir::filter::{PaddedInput, Reader, blocks};
use crate::primitives::apply::iir::kernel::{Cascade, Start};
use crate::primitives::apply::lanes::{
    deinterleave, extract_lane, insert_lane, interleave, lane_width,
};
use crate::{
    ContinuousSegment, Direction, ExecutionOptions, FilterPlan, FilterSpec, InitialConditions,
    Padding, Planar, PlanarBuf, Result, StoragePolicy,
};
use dsplib_core::execution::spares::SpareShare;
use dsplib_core::execution::workers::{StageLimited, in_worker_pool, sized_for_writes};
use dsplib_core::execution::{cancelled, spares};
use dsplib_core::invalid;
use dsplib_core::stream::{SampleBlock, SampleSource, SampleWindow};

/// Positions per cascade call over the padding.
const PADDING_BLOCK: usize = 1 << 12;
/// Positions per cascade call over the samples, 256 KiB for eight lanes. The
/// `cache_fit` benchmark compares block sizes.
const KERNEL_BLOCK: usize = 1 << 12;
/// Values per page of 4096 bytes when the workers touch new memory. A larger
/// page is touched more than once.
const PAGE_VALUES: usize = 512;
/// Most samples per channel in one read of a forward pass whose output is not
/// kept. One short buffer used again takes fewer page faults than a long one.
const PASSING_READ_FRAMES: usize = 1 << 16;
/// Bytes per sample.
const SAMPLE_BYTES: usize = 8;

/// How [`IirStream`] splits a segment into blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IirBlocks {
    /// Sets the number of samples per channel in a block. Each range covers whole blocks and
    /// starts at a multiple of this count.
    pub block_frames: usize,
    /// Sets the target bytes per read. Each read takes at least one whole block, even above the
    /// limit. If the segment fits, both passes share one read. The limit never splits a range
    /// requested by [`IirStream::compute_range`].
    pub memory_limit_bytes: usize,
}

impl Default for IirBlocks {
    /// Uses 16,384 samples per block and a 4 GiB read limit by default.
    fn default() -> Self {
        Self {
            block_frames: 1 << 14,
            memory_limit_bytes: 1 << 32,
        }
    }
}

/// Supplies the samples in `range` for every channel. The callback replaces the buffer contents
/// with one row per channel.
///
/// Write into this buffer to avoid new allocations.
pub type IirInput<'a> = dyn FnMut(Range<usize>, &mut Vec<f64>) -> Result<()> + 'a;

/// A source that holds the samples from `first` on of a segment of `count`
/// samples, one row per channel. Reads outside the held samples fail.
struct Held<'a> {
    first: usize,
    count: usize,
    rows: &'a [Vec<f64>],
}

impl SampleSource for Held<'_> {
    fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock> {
        let start = window
            .start_sample
            .checked_sub(self.first)
            .ok_or_else(|| invalid("the filter read a sample it no longer holds"))?;
        let mut samples = Vec::with_capacity(window.channels.len() * window.sample_count);
        for &channel in &window.channels {
            let values = self
                .rows
                .get(channel)
                .and_then(|row| row.get(start..start + window.sample_count))
                .ok_or_else(|| invalid("the filter read a sample it does not hold"))?;
            samples.extend_from_slice(values);
        }
        SampleBlock::new(
            window.channels.clone(),
            window.start_sample,
            window.sample_count,
            samples,
        )
    }

    fn channel_count(&self) -> usize {
        self.rows.len()
    }

    fn sample_count(&self) -> usize {
        self.count
    }
}

/// The padding of a segment, as [`PaddedInput`] builds it.
#[derive(Clone, Copy)]
struct Geometry {
    padding: Padding,
    pad: usize,
    count: usize,
    reach: usize,
}

/// Channels that share one cascade, one channel per lane.
struct Bundle {
    channels: Range<usize>,
    cascade: Cascade,
    /// The interleaved samples the bundle is working on.
    block: Vec<f64>,
    /// The checkpoints of the last run: the block, and this bundle's states.
    captured: Vec<(usize, Vec<f64>)>,
}

impl Bundle {
    fn lanes(&self) -> usize {
        self.channels.len()
    }

    /// Builds the padded input of this bundle's channels.
    ///
    /// `held` is the first held sample and the held rows. `ends` are the samples
    /// to reflect about.
    fn padded_input(
        &self,
        held: (usize, &[Vec<f64>]),
        ends: (usize, usize),
        geometry: Geometry,
    ) -> PaddedInput {
        let rows = &held.1[self.channels.clone()];
        let endpoint =
            |offset: usize| -> Vec<f64> { rows.iter().map(|row| row[offset - held.0]).collect() };
        PaddedInput {
            reader: Reader::new((0..self.lanes()).collect(), 0),
            trends: vec![Trend::IDENTITY; self.lanes()],
            first: endpoint(ends.0),
            last: endpoint(ends.1),
            padding: geometry.padding,
            pad: geometry.pad,
            count: geometry.count,
            reach: geometry.reach,
            levels: Vec::new(),
        }
    }

    /// Begins a pass from a checkpoint of every channel, or from `start` when
    /// there is none.
    fn begin(
        &mut self,
        checkpoint: Option<&[f64]>,
        start: Start<'static>,
        states_per_channel: usize,
    ) -> Result<()> {
        match checkpoint {
            Some(states) => {
                let part = self.channels.start * states_per_channel
                    ..self.channels.end * states_per_channel;
                self.cascade.begin(Start::States(&states[part]))
            }
            None => self.cascade.begin(start),
        }
    }

    /// Filters `rows` of this bundle forward in place, in blocks from `first`
    /// on. The state after each block is the checkpoint of the next.
    fn forward_with_checkpoints(
        &mut self,
        rows: &mut [f64],
        first: usize,
        block_frames: usize,
    ) -> Result<()> {
        let frames = rows.len() / self.lanes();
        let mut rows: Vec<&mut [f64]> = rows.chunks_exact_mut(frames).collect();
        let mut scratch = Vec::new();
        for (offset, from) in (0..frames).step_by(block_frames).enumerate() {
            let to = (from + block_frames).min(frames);
            run_rows(&mut self.cascade, &mut rows, from..to, false, &mut scratch)?;
            self.captured
                .push((first + offset + 1, self.cascade.states()));
        }
        Ok(())
    }

    /// Filters `rows` of this bundle backward in place, from block `past - 1`
    /// down to `first`. The state after each block is the checkpoint of the
    /// block before it.
    fn backward_with_checkpoints(
        &mut self,
        rows: &mut [f64],
        first: usize,
        past: usize,
        block_frames: usize,
    ) -> Result<()> {
        let frames = rows.len() / self.lanes();
        let mut rows: Vec<&mut [f64]> = rows.chunks_exact_mut(frames).collect();
        let mut scratch = Vec::new();
        for index in (first..past).rev() {
            let from = (index - first) * block_frames;
            let to = (from + block_frames).min(frames);
            run_rows(&mut self.cascade, &mut rows, from..to, true, &mut scratch)?;
            if index > 0 {
                self.captured.push((index - 1, self.cascade.states()));
            }
        }
        Ok(())
    }

    /// Returns the start of a pass: this bundle's part of `checkpoint`, or
    /// `start` when there is none.
    fn start_states<'a>(
        &self,
        checkpoint: Option<&'a [f64]>,
        start: Start<'static>,
        states_per_channel: usize,
    ) -> Start<'a> {
        checkpoint.map_or(start, |states| {
            Start::States(
                &states[self.channels.start * states_per_channel
                    ..self.channels.end * states_per_channel],
            )
        })
    }
}

/// Runs `cascade` over positions `range` of `rows`, in place, in blocks of
/// [`KERNEL_BLOCK`] positions.
///
/// The block size does not change the result. `scratch` keeps its allocation.
fn run_rows(
    cascade: &mut Cascade,
    rows: &mut [&mut [f64]],
    range: Range<usize>,
    reverse: bool,
    scratch: &mut Vec<f64>,
) -> Result<()> {
    let lanes = rows.len();
    if lanes > 1 {
        scratch.resize(KERNEL_BLOCK * lanes, 0.0);
    }
    for part in blocks(&[range.start, range.end], KERNEL_BLOCK, reverse) {
        if lanes == 1 {
            cascade.process(&mut rows[0][part], reverse)?;
            continue;
        }
        let block = &mut scratch[..part.len() * lanes];
        interleave(rows, part.start, block);
        cascade.process(block, reverse)?;
        deinterleave(rows, part.start, block);
    }
    Ok(())
}

/// One block of one bundle, ready for a worker.
struct BlockJob<'a> {
    bundle: usize,
    block: usize,
    rows: Vec<&'a mut [f64]>,
}

/// Splits `samples`, planar from block `first`, into one job per block
/// and bundle.
fn block_jobs<'a>(
    bundles: &[Bundle],
    samples: &'a mut [f64],
    frames: usize,
    first: usize,
    block_frames: usize,
) -> Vec<BlockJob<'a>> {
    let mut jobs = Vec::new();
    let mut rest = samples;
    for (bundle, members) in bundles.iter().enumerate() {
        let (held, tail) = rest.split_at_mut(members.lanes() * frames);
        rest = tail;
        let first_job = jobs.len();
        for row in held.chunks_exact_mut(frames) {
            for (offset, part) in row.chunks_mut(block_frames).enumerate() {
                match jobs.get_mut(first_job + offset) {
                    Some(job) => {
                        let job: &mut BlockJob<'a> = job;
                        job.rows.push(part);
                    }
                    None => jobs.push(BlockJob {
                        bundle,
                        block: first + offset,
                        rows: vec![part],
                    }),
                }
            }
        }
    }
    jobs
}

/// Runs `job` on every bundle, in parallel.
fn each_bundle<F>(bundles: &mut [Bundle], cancel: &AtomicBool, job: F) -> Result<()>
where
    F: Fn(&mut Bundle) -> Result<()> + Sync,
{
    in_worker_pool(|| {
        bundles.par_iter_mut().limited_try_for_each(|bundle| {
            cancelled(cancel)?;
            bundle.captured.clear();
            job(bundle)
        })
    })?
}

/// Runs `job` on every bundle and its part of `samples`, in parallel. `samples`
/// is a planar block of `frames` samples per channel.
fn each_bundle_with_rows<F>(
    bundles: &mut [Bundle],
    samples: &mut [f64],
    frames: usize,
    cancel: &AtomicBool,
    job: F,
) -> Result<()>
where
    F: Fn(&mut Bundle, &mut [f64]) -> Result<()> + Sync,
{
    let mut rest = samples;
    let mut pairs = Vec::with_capacity(bundles.len());
    for bundle in bundles {
        let (rows, tail) = rest.split_at_mut(bundle.lanes() * frames);
        rest = tail;
        pairs.push((bundle, rows));
    }
    in_worker_pool(|| {
        pairs.par_iter_mut().limited_try_for_each(|(bundle, rows)| {
            cancelled(cancel)?;
            bundle.captured.clear();
            job(bundle, rows)
        })
    })?
}

/// Moves the checkpoints the bundles captured into `table`.
fn commit_checkpoints(
    table: &mut [Option<Vec<f64>>],
    bundles: &mut [Bundle],
    states_per_channel: usize,
    channels: usize,
) {
    for bundle in bundles {
        let part =
            bundle.channels.start * states_per_channel..bundle.channels.end * states_per_channel;
        for (block, states) in bundle.captured.drain(..) {
            table[block].get_or_insert_with(|| vec![0.0; channels * states_per_channel])
                [part.clone()]
            .copy_from_slice(&states);
        }
    }
}

/// A forward or forward-backward infinite impulse response (IIR) filter that runs over
/// one segment in blocks. It keeps one filter state for each block and pass.
///
/// The output equals that of [`iir_segment`](crate::iir_segment) bit for bit.
pub struct IirStream {
    channels: usize,
    geometry: Geometry,
    blocks: IirBlocks,
    two_pass: bool,
    start: Start<'static>,
    states_per_channel: usize,
    bundles: Vec<Bundle>,
    /// Samples taken by [`IirStream::push`].
    received: usize,
    /// The first samples of each channel, kept until the leading padding runs.
    head: Option<Vec<Vec<f64>>>,
    /// The outputs of the last window of the backward pass, and their range.
    completed: Option<(Range<usize>, PlanarBuf)>,
    /// The forward state at the start of each block, and at the end of the last
    /// one. The first is empty when the filter has no padding.
    forward: Vec<Option<Vec<f64>>>,
    /// Blocks whose forward state at the start is known.
    forward_ready: usize,
    /// Whether the leading padding has run.
    leading_done: bool,
    /// The state where the backward pass enters each block. The last is empty
    /// when the filter has no padding.
    backward: Vec<Option<Vec<f64>>>,
    /// Whether the trailing padding has run.
    trailing_done: bool,
    /// Blocks the backward pass has not reached, counted from the first.
    backward_remaining: usize,
    _share: SpareShare,
}

impl Drop for IirStream {
    fn drop(&mut self) {
        if let Some((_, block)) = self.completed.take() {
            spares::give(block.into_samples());
        }
    }
}

impl std::fmt::Debug for IirStream {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("IirStream")
            .field("channels", &self.channels)
            .field("count", &self.geometry.count)
            .field("blocks", &self.blocks)
            .field("two_pass", &self.two_pass)
            .field("forward_ready", &self.forward_ready)
            .field("backward_remaining", &self.backward_remaining)
            .finish_non_exhaustive()
    }
}

impl IirStream {
    /// Builds a filter for one segment of `frames` samples on each of
    /// `channels` channels, in `blocks`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when:
    ///
    /// * `channels` or `block_frames` is zero.
    /// * The direction is not [`Direction::Forward`] or
    ///   [`Direction::ForwardBackward`].
    /// * `spec` removes a trend or starts from Gustafsson's states.
    /// * `spec` pads from the whole segment ([`Padding::reads_whole_segment`]).
    ///
    /// Returns the errors of [`FilterPlan::new`] for the segment length, the
    /// padding and the coefficients. Returns [`DspError::NonFinite`] when the
    /// steady state of the sections is NaN or infinite.
    pub fn new(
        spec: &FilterSpec,
        channels: usize,
        frames: usize,
        blocks: IirBlocks,
    ) -> Result<Self> {
        if channels == 0 {
            return Err(invalid("a filter needs at least one channel"));
        }
        if blocks.block_frames == 0 {
            return Err(invalid("blocks need at least one sample"));
        }
        let two_pass = match spec.direction {
            Direction::Forward => false,
            Direction::ForwardBackward => true,
            _ => {
                return Err(invalid(
                    "a block IIR filter runs forward, or forward then backward",
                ));
            }
        };
        if spec.detrend != Detrend::None {
            return Err(invalid(
                "a block IIR filter cannot remove a trend: the fit needs the whole segment",
            ));
        }
        if spec.pad_samples > 0 && spec.padding.reads_whole_segment() {
            return Err(invalid(
                "a block IIR filter cannot pad from the whole segment: filter the segment in memory",
            ));
        }
        let start = match spec.initial_conditions {
            InitialConditions::SteadyState => Start::SteadyState,
            InitialConditions::Rest => Start::Rest,
            _ => {
                return Err(invalid(
                    "Gustafsson's states need the whole segment: filter from the steady state or from rest",
                ));
            }
        };
        let empty = [Vec::new()];
        FilterPlan::new(
            &Held {
                first: 0,
                count: frames,
                rows: &empty,
            },
            ContinuousSegment {
                channel: 0,
                start_sample: 0,
                sample_count: frames,
            },
            spec,
            &ExecutionOptions {
                storage: StoragePolicy::Memory,
                block_samples: 1,
                max_sections: spec.sections.len().max(1),
                max_block_bytes: u64::MAX,
                scratch_directory: PathBuf::new(),
                max_lanes: None,
            },
        )?;
        let mut bundles = Vec::new();
        let mut first = 0;
        while first < channels {
            let lanes = lane_width(channels - first, None);
            let mut cascade = Cascade::new(&spec.sections, lanes)?;
            cascade.begin(start)?;
            bundles.push(Bundle {
                channels: first..first + lanes,
                cascade,
                block: Vec::new(),
                captured: Vec::new(),
            });
            first += lanes;
        }
        let pad = spec.pad_samples;
        let reach = match spec.padding {
            Padding::ReflectLimited => pad.min(frames - 1),
            _ => pad,
        };
        let block_count = frames.div_ceil(blocks.block_frames);
        Ok(Self {
            channels,
            geometry: Geometry {
                padding: spec.padding,
                pad,
                count: frames,
                reach,
            },
            blocks,
            two_pass,
            start,
            states_per_channel: 2 * spec.sections.len(),
            bundles,
            received: 0,
            // With no padding the first window goes straight to the cascades.
            head: (pad > 0).then(|| vec![Vec::new(); channels]),
            completed: None,
            forward: vec![None; block_count + 1],
            forward_ready: 0,
            leading_done: pad == 0,
            backward: vec![None; block_count],
            trailing_done: pad == 0,
            backward_remaining: block_count,
            _share: SpareShare::new(usize::from(two_pass)),
        })
    }

    /// Returns whether the filter reads its input more than once, as a
    /// forward-backward filter does. [`IirStream::push`] rejects such a filter.
    #[must_use]
    pub fn reads_input_again(&self) -> bool {
        self.two_pass
    }

    /// Returns the whole blocks that hold `range`.
    #[must_use]
    pub fn whole_blocks(&self, range: Range<usize>) -> Range<usize> {
        let block = self.blocks.block_frames;
        range.start / block * block..(range.end.div_ceil(block) * block).min(self.geometry.count)
    }

    /// Takes the next `input.frames()` samples of every channel of a forward filter.
    ///
    /// Returns the filtered samples now complete, or `None` when there are none. After a
    /// push, [`IirStream::compute_range`] returns an error.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set.
    /// Returns [`DspError::Invalid`] when the filter runs backward too or has
    /// computed a range. It returns the same error when `input` has another
    /// channel count or more samples than the segment has left.
    /// Returns [`DspError::NonFinite`] when an input sample, the filter state
    /// or an output sample is NaN or infinite.
    pub fn push(&mut self, input: Planar<'_>, cancel: &AtomicBool) -> Result<Option<PlanarBuf>> {
        self.push_into(input, cancel, Vec::new())
    }

    /// Runs [`IirStream::push`] and writes into the memory of `spare`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`IirStream::push`].
    pub fn push_into(
        &mut self,
        input: Planar<'_>,
        cancel: &AtomicBool,
        spare: Vec<f64>,
    ) -> Result<Option<PlanarBuf>> {
        cancelled(cancel)?;
        if self.two_pass || self.forward_ready > 0 || self.forward[0].is_some() {
            return Err(invalid(
                "a filter takes pieces only forward, and only before any range",
            ));
        }
        if input.channels() != self.channels {
            return Err(invalid(format!(
                "the filter takes {} channels, not {}",
                self.channels,
                input.channels()
            )));
        }
        if input.frames() > self.geometry.count - self.received {
            return Err(invalid("more samples than the segment holds"));
        }
        self.received += input.frames();
        let Some(mut head) = self.head.take() else {
            return self.push_forward(input, cancel, spare);
        };
        for (row, values) in head.iter_mut().zip(input.rows()) {
            row.extend_from_slice(values);
        }
        let Geometry {
            pad, reach, count, ..
        } = self.geometry;
        if head[0].len() < (reach + 1).min(count) {
            self.head = Some(head);
            return Ok(None);
        }
        self.run_padding(
            &[0, pad - reach, pad],
            (0, &head),
            (0, 0),
            None,
            false,
            cancel,
        )?;
        let held = PlanarBuf::from_rows(&head)?;
        self.push_forward(held.view(), cancel, spare)
    }

    /// Runs the next samples of a forward filter through every cascade.
    fn push_forward(
        &mut self,
        input: Planar<'_>,
        cancel: &AtomicBool,
        mut samples: Vec<f64>,
    ) -> Result<Option<PlanarBuf>> {
        let frames = input.frames();
        if frames == 0 {
            return Ok(None);
        }
        sized_for_writes(&mut samples, input.samples().len());
        each_bundle_with_rows(
            &mut self.bundles,
            &mut samples,
            frames,
            cancel,
            |bundle, rows| {
                let lanes = bundle.lanes();
                let channels = bundle.channels.clone();
                let Bundle { cascade, block, .. } = &mut *bundle;
                block.resize(KERNEL_BLOCK * lanes, 0.0);
                for part in blocks(&[0, frames], KERNEL_BLOCK, false) {
                    let work = &mut block[..part.len() * lanes];
                    for (lane, channel) in channels.clone().enumerate() {
                        insert_lane(work, lanes, lane, &input.channel(channel)[part.clone()]);
                    }
                    cascade.process(work, false)?;
                    for (lane, row) in rows.chunks_exact_mut(frames).enumerate() {
                        extract_lane(work, lanes, lane, &mut row[part.clone()]);
                    }
                }
                Ok(())
            },
        )?;
        PlanarBuf::new(samples, self.channels).map(Some)
    }

    /// Returns the count of whole blocks that fit the memory limit, at least one.
    fn window_blocks(&self) -> usize {
        (self.blocks.memory_limit_bytes / (SAMPLE_BYTES * self.channels) / self.blocks.block_frames)
            .max(1)
    }

    /// Returns the samples per channel that fit the memory limit, in whole blocks.
    ///
    /// The backward pass keeps the outputs of its last window, which is at most this
    /// long. A range inside them needs no new read.
    #[must_use]
    pub fn window_frames(&self) -> usize {
        self.window_blocks() * self.blocks.block_frames
    }

    /// Takes the finished outputs that the backward pass kept, and their range.
    /// The caller then decides how long they stay in memory.
    pub fn take_completed(&mut self) -> Option<(Range<usize>, PlanarBuf)> {
        self.completed.take()
    }

    /// Computes the filtered samples `outputs`, which must be whole blocks from
    /// [`IirStream::whole_blocks`].
    ///
    /// `input` gives samples of the segment. It can be called again for the same samples.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`IirStream::compute_range_into`].
    pub fn compute_range(
        &mut self,
        outputs: Range<usize>,
        input: &mut IirInput<'_>,
        cancel: &AtomicBool,
    ) -> Result<PlanarBuf> {
        self.compute_range_into(outputs, input, cancel, Vec::new())
    }

    /// Runs [`IirStream::compute_range`] and writes into the memory of `spare`, such
    /// as the samples of the block before.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `outputs` is empty, is not whole
    /// blocks or lies past the end. Returns the same error when the filter has
    /// taken pieces through [`IirStream::push`], or when `input` gives another
    /// shape. Returns [`DspError::Cancelled`] when `cancel` is set. After an
    /// error or a cancellation, the next call continues from the last finished
    /// block. Returns [`DspError::NonFinite`] when an input sample, the filter
    /// state or an output sample is NaN or infinite. Returns the errors of
    /// `input`.
    pub fn compute_range_into(
        &mut self,
        outputs: Range<usize>,
        input: &mut IirInput<'_>,
        cancel: &AtomicBool,
        mut spare: Vec<f64>,
    ) -> Result<PlanarBuf> {
        if outputs.is_empty()
            || outputs.end > self.geometry.count
            || self.whole_blocks(outputs.clone()) != outputs
        {
            return Err(invalid(format!(
                "{outputs:?} is not whole blocks of {} samples in {}",
                self.blocks.block_frames, self.geometry.count
            )));
        }
        if self.received > 0 {
            return Err(invalid("the filter has taken pieces"));
        }
        let block_frames = self.blocks.block_frames;
        let first = outputs.start / block_frames;
        let past = outputs.end.div_ceil(block_frames);
        if self.two_pass {
            if self.backward_remaining > 0 {
                // The backward pass can then use this memory for its window.
                let wanted = spare.capacity();
                spares::give(std::mem::take(&mut spare));
                self.run_backward_pass(input, cancel)?;
                spare = spares::take(wanted);
            }
            if let Some(samples) = self.copy_completed(&outputs, &mut spare) {
                spares::give(spare);
                return samples;
            }
        } else {
            self.run_forward_pass(first, input, cancel, &mut Vec::new())?;
        }
        read_into(input, outputs.clone(), self.channels, &mut spare)?;
        let frames = outputs.len();
        if !self.two_pass && past > self.forward_ready {
            let states_per_channel = self.states_per_channel;
            let start = self.start;
            let forward = &self.forward;
            each_bundle_with_rows(
                &mut self.bundles,
                &mut spare,
                frames,
                cancel,
                |bundle, rows| {
                    bundle.begin(forward[first].as_deref(), start, states_per_channel)?;
                    bundle.forward_with_checkpoints(rows, first, block_frames)
                },
            )?;
            self.commit_forward();
            self.forward_ready = past;
        } else {
            self.run_blocks(
                &mut spare,
                frames,
                first,
                &[Pass::Forward, Pass::Backward][..if self.two_pass { 2 } else { 1 }],
                cancel,
            )?;
        }
        PlanarBuf::new(spare, self.channels)
    }

    /// Returns the samples in `outputs` if the completed window covers all of `outputs`. Otherwise
    /// returns `None`.
    fn copy_completed(
        &mut self,
        outputs: &Range<usize>,
        spare: &mut Vec<f64>,
    ) -> Option<Result<PlanarBuf>> {
        let (held, block) = self.completed.as_ref()?;
        if outputs.start < held.start || outputs.end > held.end {
            return None;
        }
        if outputs == held {
            return self.completed.take().map(|(_, block)| Ok(block));
        }
        let values = block.channels() * outputs.len();
        sized_for_writes(spare, values);
        let from = outputs.start - held.start..outputs.end - held.start;
        let copied = in_worker_pool(|| {
            spare
                .par_chunks_exact_mut(outputs.len())
                .enumerate()
                .limited_for_each(|(channel, row)| {
                    row.copy_from_slice(&block.channel(channel)[from.clone()]);
                });
        });
        if let Err(error) = copied {
            return Some(Err(error));
        }
        let result = PlanarBuf::new(std::mem::take(spare), self.channels);
        if outputs.end == held.end
            && let Some((_, block)) = self.completed.take()
        {
            spares::give(block.into_samples());
        }
        Some(result)
    }

    /// Runs `passes` on each block of `samples`, from block `first`, on any
    /// worker. The checkpoints of the blocks must exist.
    fn run_blocks(
        &self,
        samples: &mut [f64],
        frames: usize,
        first: usize,
        passes: &[Pass],
        cancel: &AtomicBool,
    ) -> Result<()> {
        let bundles = &self.bundles;
        let (start, states_per_channel) = (self.start, self.states_per_channel);
        let mut jobs = block_jobs(bundles, samples, frames, first, self.blocks.block_frames);
        in_worker_pool(|| {
            jobs.par_iter_mut().limited_try_for_each_init(
                || None,
                |workspace: &mut Option<(usize, Cascade, Vec<f64>)>, job| {
                    cancelled(cancel)?;
                    let bundle = &bundles[job.bundle];
                    // A worker keeps its cascade until the lane width changes.
                    let (lanes, cascade, scratch) = match workspace {
                        Some(held) if held.0 == bundle.lanes() => held,
                        _ => workspace.insert((bundle.lanes(), bundle.cascade.clone(), Vec::new())),
                    };
                    debug_assert_eq!(*lanes, job.rows.len());
                    let positions = job.rows[0].len();
                    for pass in passes {
                        let (table, reverse) = match pass {
                            Pass::Forward => (&self.forward, false),
                            Pass::Backward => (&self.backward, true),
                        };
                        cascade.begin(bundle.start_states(
                            table[job.block].as_deref(),
                            start,
                            states_per_channel,
                        ))?;
                        run_rows(cascade, &mut job.rows, 0..positions, reverse, scratch)?;
                    }
                    Ok(())
                },
            )
        })?
    }

    /// Runs the padding in `boundaries` through every cascade, from `checkpoint`.
    ///
    /// `ends` gives the samples it reflects about. `keep` leaves the outputs in
    /// each bundle's `block`.
    fn run_padding(
        &mut self,
        boundaries: &[usize],
        held: (usize, &[Vec<f64>]),
        ends: (usize, usize),
        checkpoint: Option<&[f64]>,
        keep: bool,
        cancel: &AtomicBool,
    ) -> Result<()> {
        let ranges = blocks(boundaries, PADDING_BLOCK, false);
        if ranges.is_empty() {
            return Ok(());
        }
        let geometry = self.geometry;
        let (start, states_per_channel) = (self.start, self.states_per_channel);
        each_bundle(&mut self.bundles, cancel, |bundle| {
            let lanes = bundle.lanes();
            bundle.begin(checkpoint, start, states_per_channel)?;
            let mut input = bundle.padded_input(held, ends, geometry);
            let mut source = Held {
                first: held.0,
                count: geometry.count,
                rows: &held.1[bundle.channels.clone()],
            };
            bundle.block.clear();
            let mut block = Vec::new();
            for range in &ranges {
                cancelled(cancel)?;
                block.resize(range.len() * lanes, 0.0);
                input.fill(&mut source, range.start, &mut block)?;
                bundle.cascade.process(&mut block, false)?;
                if keep {
                    bundle.block.extend_from_slice(&block);
                }
            }
            Ok(())
        })
    }

    /// Runs the forward pass up to the start of block `to_block`.
    ///
    /// `window` keeps the forward output of the last window. The result is the
    /// first block of that window, or `None` when this call ran none.
    fn run_forward_pass(
        &mut self,
        to_block: usize,
        input: &mut IirInput<'_>,
        cancel: &AtomicBool,
        window: &mut Vec<f64>,
    ) -> Result<Option<usize>> {
        let Geometry {
            pad, reach, count, ..
        } = self.geometry;
        if !self.leading_done {
            let head = read_rows(input, 0..(reach + 1).min(count), self.channels)?;
            self.run_padding(
                &[0, pad - reach, pad],
                (0, &head),
                (0, 0),
                None,
                false,
                cancel,
            )?;
            for bundle in &mut self.bundles {
                bundle.captured.clear();
                bundle.captured.push((0, bundle.cascade.states()));
            }
            self.commit_forward();
            self.leading_done = true;
        }
        let block = self.blocks.block_frames;
        let per_read = if self.two_pass {
            self.window_blocks()
        } else {
            self.window_blocks()
                .min((PASSING_READ_FRAMES / block).max(1))
        };
        let mut last_first = None;
        while self.forward_ready < to_block {
            let first = self.forward_ready;
            let past = (first + per_read).min(to_block);
            let range = first * block..(past * block).min(count);
            let frames = range.len();
            read_into(input, range, self.channels, window)?;
            let states_per_channel = self.states_per_channel;
            let start = self.start;
            let forward = &self.forward;
            each_bundle_with_rows(&mut self.bundles, window, frames, cancel, |bundle, rows| {
                bundle.begin(forward[first].as_deref(), start, states_per_channel)?;
                bundle.forward_with_checkpoints(rows, first, block)
            })?;
            self.commit_forward();
            self.forward_ready = past;
            last_first = Some(first);
        }
        Ok(last_first)
    }

    fn commit_forward(&mut self) {
        commit_checkpoints(
            &mut self.forward,
            &mut self.bundles,
            self.states_per_channel,
            self.channels,
        );
    }

    fn commit_backward(&mut self) {
        commit_checkpoints(
            &mut self.backward,
            &mut self.bundles,
            self.states_per_channel,
            self.channels,
        );
    }

    /// Runs the forward pass over the segment, then the backward pass.
    ///
    /// The backward pass starts on the window that the forward pass kept. It
    /// leaves the outputs of its last window in `completed`.
    fn run_backward_pass(&mut self, input: &mut IirInput<'_>, cancel: &AtomicBool) -> Result<()> {
        if self.backward_remaining == 0 {
            return Ok(());
        }
        let block_count = self.backward.len();
        let mut window =
            spares::take(self.window_frames().min(self.geometry.count) * self.channels);
        let mut kept = self.run_forward_pass(block_count, input, cancel, &mut window)?;
        let Geometry {
            pad, reach, count, ..
        } = self.geometry;
        let states_per_channel = self.states_per_channel;
        let start = self.start;
        if !self.trailing_done {
            let keep = (reach + 1).min(count);
            let tail = read_rows(input, count - keep..count, self.channels)?;
            let data_end = pad + count;
            let boundary = self.forward[block_count].take();
            let ran = self.run_padding(
                &[data_end, data_end + reach, data_end + pad],
                (count - keep, &tail),
                (count - 1, count - 1),
                boundary.as_deref(),
                true,
                cancel,
            );
            self.forward[block_count] = boundary;
            ran?;
            each_bundle(&mut self.bundles, cancel, |bundle| {
                bundle.begin(None, start, states_per_channel)?;
                let Bundle { cascade, block, .. } = &mut *bundle;
                cascade.process(block, true)?;
                bundle
                    .captured
                    .push((block_count - 1, bundle.cascade.states()));
                Ok(())
            })?;
            self.commit_backward();
            self.trailing_done = true;
        }
        let block = self.blocks.block_frames;
        let per_read = self.window_blocks();
        while self.backward_remaining > 0 {
            let past = self.backward_remaining;
            let first = match kept.take() {
                Some(first) => first,
                None => {
                    let first = past.saturating_sub(per_read);
                    let range = first * block..(past * block).min(count);
                    let frames = range.len();
                    read_into(input, range, self.channels, &mut window)?;
                    self.run_blocks(&mut window, frames, first, &[Pass::Forward], cancel)?;
                    first
                }
            };
            let frames = (past * block).min(count) - first * block;
            let backward = &self.backward;
            each_bundle_with_rows(
                &mut self.bundles,
                &mut window,
                frames,
                cancel,
                |bundle, rows| {
                    bundle.begin(backward[past - 1].as_deref(), start, states_per_channel)?;
                    bundle.backward_with_checkpoints(rows, first, past, block)
                },
            )?;
            self.commit_backward();
            self.backward_remaining = first;
            if first == 0 {
                let finished = PlanarBuf::new(std::mem::take(&mut window), self.channels)?;
                self.completed = Some((0..frames, finished));
            }
        }
        Ok(())
    }
}

/// Which pass [`IirStream::run_blocks`] runs on a block.
#[derive(Clone, Copy)]
enum Pass {
    Forward,
    Backward,
}

/// Gives `samples` room for `values`, with the new pages touched by the workers.
///
/// The workers share the cost of the page faults. The system places a page near
/// the worker that touches it first.
fn touch_pages(samples: &mut Vec<f64>, values: usize) -> Result<()> {
    samples.clear();
    let fresh = values.saturating_sub(samples.capacity());
    samples.reserve_exact(values);
    if fresh > 0 {
        in_worker_pool(|| {
            samples
                .spare_capacity_mut()
                .par_chunks_mut(PAGE_VALUES)
                .limited_for_each(|page| {
                    page[0].write(0.0);
                });
        })?;
    }
    Ok(())
}

/// Replaces `samples` with the samples `range` of `input` and checks their count.
fn read_into(
    input: &mut IirInput<'_>,
    range: Range<usize>,
    channels: usize,
    samples: &mut Vec<f64>,
) -> Result<()> {
    let expected = range.len() * channels;
    touch_pages(samples, expected)?;
    input(range, samples)?;
    if samples.len() != expected {
        return Err(invalid("the filter's input gave a different window shape"));
    }
    Ok(())
}

/// Returns the samples `range` of `input`, one row per channel.
fn read_rows(
    input: &mut IirInput<'_>,
    range: Range<usize>,
    channels: usize,
) -> Result<Vec<Vec<f64>>> {
    let frames = range.len();
    let mut samples = Vec::new();
    read_into(input, range, channels, &mut samples)?;
    Ok(samples.chunks_exact(frames).map(<[f64]>::to_vec).collect())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;
    use crate::iir_segment;
    use crate::notch::notch;
    use crate::primitives::apply::row_stream::fed_in_pieces;
    use crate::primitives::design::iir::iir_design::{Band, Family, IirDesign};
    use dsplib_core::execution::workers::map_parallel;

    /// The largest relative difference the tests accept.
    const BOUND: f64 = 1e-12;

    /// A slow drift, a tone and deterministic noise on an offset, per channel.
    fn signal(channels: usize, frames: usize) -> Vec<f64> {
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        let mut values = Vec::with_capacity(channels * frames);
        for channel in 0..channels {
            for index in 0..frames {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let noise = (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
                let time = index as f64 / 500.0;
                values.push(
                    40.0 + 7.0 * channel as f64
                        + 20.0 * (2.0 * std::f64::consts::PI * 0.3 * time).sin()
                        + 10.0 * (2.0 * std::f64::consts::PI * 11.0 * time).sin()
                        + 5.0 * noise,
                );
            }
        }
        values
    }

    fn design(band: Band, order: usize) -> IirDesign {
        IirDesign {
            family: Family::Butterworth,
            band,
            order,
        }
    }

    fn spec(band: Band, padding: Padding, pad: usize, direction: Direction) -> FilterSpec {
        let mut spec = design(band, 4).spec(500.0, padding, pad).unwrap();
        spec.direction = direction;
        spec
    }

    fn relative_difference(streamed: &[f64], whole: &[f64]) -> f64 {
        assert_eq!(streamed.len(), whole.len());
        let scale = whole
            .iter()
            .fold(0.0_f64, |most, value| most.max(value.abs()));
        let worst = streamed
            .iter()
            .zip(whole)
            .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));
        worst / scale
    }

    fn bits_equal(streamed: &[f64], whole: &[f64]) -> bool {
        streamed.len() == whole.len()
            && streamed
                .iter()
                .zip(whole)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    /// Returns `block` as the input of a filter. `given` counts the samples per
    /// channel it gives.
    fn reader<'a>(
        block: Planar<'a>,
        given: &'a mut usize,
    ) -> impl FnMut(Range<usize>, &mut Vec<f64>) -> Result<()> + 'a {
        move |range, samples| {
            *given += range.len();
            samples.clear();
            for row in block.rows() {
                samples.extend_from_slice(&row[range.clone()]);
            }
            Ok(())
        }
    }

    /// Filters the whole input in `blocks`, in order. The result is planar.
    fn run_in_order(spec: &FilterSpec, block: Planar<'_>, blocks: IirBlocks) -> Vec<f64> {
        let cancel = AtomicBool::new(false);
        let frames = block.frames();
        let mut stream = IirStream::new(spec, block.channels(), frames, blocks).unwrap();
        let mut given = 0;
        let mut read = reader(block, &mut given);
        let mut rows = vec![Vec::new(); block.channels()];
        let mut start = 0;
        while start < frames {
            let outputs = stream.whole_blocks(start..start + 1);
            let part = stream
                .compute_range(outputs.clone(), &mut read, &cancel)
                .unwrap();
            for (row, values) in rows.iter_mut().zip(part.rows()) {
                row.extend_from_slice(values);
            }
            start = outputs.end;
        }
        rows.concat()
    }

    fn blocks_of(block_frames: usize) -> IirBlocks {
        IirBlocks {
            block_frames,
            memory_limit_bytes: 1 << 32,
        }
    }

    /// Segment length, padding, pad length and whether the filter starts from
    /// rest. One padding is longer than its segment.
    const SETTINGS: [(usize, Padding, usize, bool); 9] = [
        (1000, Padding::Odd, 15, false),
        (1000, Padding::Even, 30, false),
        (1000, Padding::Constant, 30, true),
        (1000, Padding::Symmetric, 30, false),
        (1000, Padding::Zeros, 30, true),
        (1000, Padding::LinearRamp, 30, false),
        (300, Padding::ReflectLimited, 600, false),
        (1000, Padding::Odd, 0, true),
        (1000, Padding::Odd, 0, false),
    ];

    /// A forward filter fed in pieces equals the whole segment bit for bit.
    #[test]
    fn a_forward_filter_fed_in_pieces_equals_the_whole_segment() {
        let cancel = AtomicBool::new(false);
        let lowpass = Band::Lowpass { cutoff_hz: 40.0 };
        for (frames, padding, pad, rest) in SETTINGS {
            let mut spec = spec(lowpass, padding, pad, Direction::Forward);
            if rest {
                spec.initial_conditions = InitialConditions::Rest;
            }
            let input = signal(11, frames);
            let block = Planar::new(&input, 11).unwrap();
            let whole = iir_segment(block, &spec, &cancel).unwrap();
            for piece in [1, 7, 64, frames] {
                let mut stream = IirStream::new(&spec, 11, frames, IirBlocks::default()).unwrap();
                let fed = fed_in_pieces(|piece| stream.push(piece, &cancel), block, piece);
                assert!(
                    bits_equal(&fed, whole.samples()),
                    "{padding:?} {pad} in pieces of {piece}"
                );
            }
        }
    }

    #[test]
    fn row_blocks_match_one_interleaved_pass_in_both_directions() {
        let sections = design(Band::Highpass { cutoff_hz: 1.0 }, 4)
            .sections(500.0)
            .unwrap();
        let frames = KERNEL_BLOCK + 13;
        let range = 3..frames - 2;
        let mut scratch = Vec::new();
        for lanes in [8, 4, 2, 1] {
            for reverse in [false, true] {
                let mut samples = signal(lanes, frames);
                let mut expected = samples.clone();
                let mut packed = vec![0.0; range.len() * lanes];
                for (lane, row) in expected.chunks_exact(frames).enumerate() {
                    insert_lane(&mut packed, lanes, lane, &row[range.clone()]);
                }
                let mut whole = Cascade::new(&sections, lanes).unwrap();
                whole.begin(Start::SteadyState).unwrap();
                let mut split = whole.clone();
                whole.process(&mut packed, reverse).unwrap();
                for (lane, row) in expected.chunks_exact_mut(frames).enumerate() {
                    extract_lane(&packed, lanes, lane, &mut row[range.clone()]);
                }
                let mut rows: Vec<_> = samples.chunks_exact_mut(frames).collect();
                run_rows(&mut split, &mut rows, range.clone(), reverse, &mut scratch).unwrap();
                assert!(
                    bits_equal(&samples, &expected),
                    "{lanes} lanes, reverse {reverse}"
                );
                assert!(bits_equal(&split.states(), &whole.states()));
            }
        }
    }

    /// Both directions in blocks equal the whole segment bit for bit, for every
    /// padding, both starts, and blocks shorter and longer than the padding.
    #[test]
    fn blocks_equal_the_whole_segment_bit_for_bit() {
        let cancel = AtomicBool::new(false);
        let highpass = Band::Highpass { cutoff_hz: 1.0 };
        for direction in [Direction::Forward, Direction::ForwardBackward] {
            for (frames, padding, pad, rest) in SETTINGS {
                let mut spec = spec(highpass, padding, pad, direction);
                if rest {
                    spec.initial_conditions = InitialConditions::Rest;
                }
                let input = signal(11, frames);
                let block = Planar::new(&input, 11).unwrap();
                let whole = iir_segment(block, &spec, &cancel).unwrap();
                for block_frames in [1, 7, 64, frames, 5000] {
                    assert!(
                        bits_equal(
                            &run_in_order(&spec, block, blocks_of(block_frames)),
                            whole.samples()
                        ),
                        "{direction:?} {padding:?} {pad} in blocks of {block_frames}"
                    );
                }
            }
        }
    }

    /// Ranges read in any order are bit-identical to the whole segment. After the
    /// first range, a range reads only the input of its own blocks.
    #[test]
    fn a_later_range_reads_only_its_own_blocks() {
        let cancel = AtomicBool::new(false);
        let frames = 200_000;
        let input = signal(3, frames);
        let block = Planar::new(&input, 3).unwrap();
        let highpass = Band::Highpass { cutoff_hz: 1.0 };
        for direction in [Direction::Forward, Direction::ForwardBackward] {
            let spec = spec(highpass, Padding::Odd, 30, direction);
            let whole = iir_segment(block, &spec, &cancel).unwrap();
            let mut stream = IirStream::new(&spec, 3, frames, blocks_of(1024)).unwrap();
            let mut given = 0;
            let mut read = reader(block, &mut given);
            for range in [150_000..151_000, 0..10, 199_990..200_000, 70_000..90_000] {
                let outputs = stream.whole_blocks(range);
                let part = stream
                    .compute_range(outputs.clone(), &mut read, &cancel)
                    .unwrap();
                for channel in 0..3 {
                    assert!(
                        bits_equal(
                            part.channel(channel),
                            &whole.channel(channel)[outputs.clone()]
                        ),
                        "{direction:?} {outputs:?}"
                    );
                }
            }
            drop(read);
            let settled = given;
            let mut read = reader(block, &mut given);
            let outputs = stream.whole_blocks(30_000..30_001);
            stream
                .compute_range(outputs.clone(), &mut read, &cancel)
                .unwrap();
            drop(read);
            assert_eq!(given - settled, outputs.len(), "{direction:?}");
        }
    }

    /// A segment that fits the limit is read once. With one byte less, a window
    /// holds one block fewer and the output stays bit-identical.
    #[test]
    fn the_memory_limit_does_not_change_the_output() {
        let cancel = AtomicBool::new(false);
        let (channels, block_frames, blocks) = (3, 512, 8);
        let frames = blocks * block_frames;
        let input = signal(channels, frames);
        let block = Planar::new(&input, channels).unwrap();
        let spec = spec(
            Band::Highpass { cutoff_hz: 1.0 },
            Padding::Odd,
            0,
            Direction::ForwardBackward,
        );
        let whole = iir_segment(block, &spec, &cancel).unwrap();
        let exactly = frames * channels * 8;
        for (limit, expected_reads) in [
            (exactly, frames),
            // Seven blocks fit. The forward pass reads all eight and keeps the
            // last. The backward pass reads the other seven again. The last
            // block is read once more for its output.
            (exactly - 1, frames + 7 * block_frames + block_frames),
        ] {
            let mut stream = IirStream::new(
                &spec,
                channels,
                frames,
                IirBlocks {
                    block_frames,
                    memory_limit_bytes: limit,
                },
            )
            .unwrap();
            let mut given = 0;
            let mut read = reader(block, &mut given);
            let mut rows = vec![Vec::new(); channels];
            let mut start = 0;
            while start < frames {
                let outputs =
                    stream.whole_blocks(start..(start + stream.window_frames()).min(frames));
                start = outputs.end;
                let part = stream.compute_range(outputs, &mut read, &cancel).unwrap();
                for (row, values) in rows.iter_mut().zip(part.rows()) {
                    row.extend_from_slice(values);
                }
            }
            drop(read);
            assert!(bits_equal(&rows.concat(), whole.samples()), "limit {limit}");
            assert_eq!(given, expected_reads, "limit {limit}");
        }
    }

    /// Every limit, from less than a block to more than the segment, gives the
    /// bits of the whole segment. This holds for each padding and any order of
    /// ranges.
    #[test]
    fn every_memory_limit_equals_the_whole_segment_bit_for_bit() {
        let cancel = AtomicBool::new(false);
        let highpass = Band::Highpass { cutoff_hz: 1.0 };
        for (frames, padding, pad, rest) in SETTINGS {
            let mut spec = spec(highpass, padding, pad, Direction::ForwardBackward);
            if rest {
                spec.initial_conditions = InitialConditions::Rest;
            }
            let input = signal(5, frames);
            let block = Planar::new(&input, 5).unwrap();
            let whole = iir_segment(block, &spec, &cancel).unwrap();
            for limit in [0, 64 * 5 * 8, 160 * 5 * 8, frames * 5 * 8, usize::MAX] {
                let mut stream = IirStream::new(
                    &spec,
                    5,
                    frames,
                    IirBlocks {
                        block_frames: 64,
                        memory_limit_bytes: limit,
                    },
                )
                .unwrap();
                let mut given = 0;
                let mut read = reader(block, &mut given);
                for range in [frames - 1..frames, 0..frames / 2, frames / 4..frames] {
                    let outputs = stream.whole_blocks(range);
                    let part = stream
                        .compute_range(outputs.clone(), &mut read, &cancel)
                        .unwrap();
                    for channel in 0..5 {
                        assert!(
                            bits_equal(
                                part.channel(channel),
                                &whole.channel(channel)[outputs.clone()]
                            ),
                            "{padding:?} {pad} limit {limit} {outputs:?}"
                        );
                    }
                }
            }
        }
    }

    /// A few channels over many blocks are bit-identical to the whole segment.
    #[test]
    fn few_channels_over_many_blocks_equal_the_whole_segment() {
        let cancel = AtomicBool::new(false);
        let frames = 100_000;
        for channels in [1, 2, 3, 4] {
            let input = signal(channels, frames);
            let block = Planar::new(&input, channels).unwrap();
            for direction in [Direction::Forward, Direction::ForwardBackward] {
                let spec = spec(
                    Band::Highpass { cutoff_hz: 1.0 },
                    Padding::Odd,
                    30,
                    direction,
                );
                let whole = iir_segment(block, &spec, &cancel).unwrap();
                let mut stream = IirStream::new(
                    &spec,
                    channels,
                    frames,
                    IirBlocks {
                        block_frames: 256,
                        memory_limit_bytes: 2048 * channels * 8,
                    },
                )
                .unwrap();
                let mut given = 0;
                let mut read = reader(block, &mut given);
                // The second run has every checkpoint.
                for _ in 0..2 {
                    let part = stream.compute_range(0..frames, &mut read, &cancel).unwrap();
                    assert!(
                        bits_equal(part.samples(), whole.samples()),
                        "{channels} channels {direction:?}"
                    );
                }
            }
        }
    }

    /// After a cancellation the next call continues, with bit-identical output.
    #[test]
    fn a_range_continues_after_a_cancellation() {
        let frames = 5000;
        let input = signal(3, frames);
        let block = Planar::new(&input, 3).unwrap();
        let cancel = AtomicBool::new(false);
        let spec = spec(
            Band::Highpass { cutoff_hz: 1.0 },
            Padding::Odd,
            30,
            Direction::ForwardBackward,
        );
        let whole = iir_segment(block, &spec, &cancel).unwrap();
        // The limit holds two blocks, so the backward pass reads again.
        let two_blocks = IirBlocks {
            block_frames: 512,
            memory_limit_bytes: 2 * 512 * 3 * 8,
        };
        let mut stream = IirStream::new(&spec, 3, frames, two_blocks).unwrap();
        let mut given = 0;
        let mut read = reader(block, &mut given);
        let mut reads = 0;
        // This reader sets `cancel` on its fourth read.
        let mut cancelling = |range: Range<usize>, samples: &mut Vec<f64>| {
            reads += 1;
            if reads == 4 {
                cancel.store(true, Ordering::Release);
            }
            read(range, samples)
        };
        let outputs = stream.whole_blocks(2000..2001);
        assert!(matches!(
            stream.compute_range(outputs.clone(), &mut cancelling, &cancel),
            Err(DspError::Cancelled)
        ));
        cancel.store(false, Ordering::Release);
        let part = stream
            .compute_range(outputs.clone(), &mut read, &cancel)
            .unwrap();
        assert!(bits_equal(
            part.channel(1),
            &whole.channel(1)[outputs.clone()]
        ));
    }

    /// A second-order high-pass at 0.5 Hz, sampled at 2048 Hz, runs in default
    /// blocks over a million samples. The result stays within [`BOUND`].
    #[test]
    fn backward_blocks_on_a_low_high_pass_stay_within_the_bound() {
        let cancel = AtomicBool::new(false);
        let frames = 1_000_000;
        let input = signal(2, frames);
        let block = Planar::new(&input, 2).unwrap();
        let mut spec = design(Band::Highpass { cutoff_hz: 0.5 }, 2)
            .spec(2048.0, Padding::Odd, 0)
            .unwrap();
        spec.direction = Direction::ForwardBackward;
        let whole = iir_segment(block, &spec, &cancel).unwrap();
        let fed = run_in_order(&spec, block, IirBlocks::default());
        let difference = relative_difference(&fed, whole.samples());
        eprintln!("0.5 Hz order 2 at 2048 Hz in backward blocks: {difference:e}");
        assert!(difference <= BOUND, "{difference:e}");
    }

    /// Every filter stays within [`BOUND`] for each block size, on a million
    /// samples per channel.
    #[test]
    fn every_filter_stays_within_the_bound_on_a_million_samples() {
        let frames = 1_000_000;
        let input = signal(2, frames);
        let block = Planar::new(&input, 2).unwrap();
        let mut cases = Vec::new();
        for rate in [500.0, 2048.0] {
            for cutoff_hz in [0.1, 0.5, 1.0] {
                for order in [2, 4, 8] {
                    let band = Band::Highpass { cutoff_hz };
                    let sections = design(band, order).sections(rate).unwrap();
                    cases.push((
                        rate,
                        format!("high-pass {cutoff_hz} Hz, order {order}"),
                        sections,
                    ));
                }
            }
            let low = Band::Lowpass { cutoff_hz: 40.0 };
            let pass = Band::Bandpass {
                low_hz: 0.5,
                high_hz: 45.0,
            };
            cases.push((
                rate,
                "low-pass 40 Hz".to_string(),
                design(low, 4).sections(rate).unwrap(),
            ));
            cases.push((
                rate,
                "band-pass 0.5 to 45 Hz".to_string(),
                design(pass, 4).sections(rate).unwrap(),
            ));
            cases.push((
                rate,
                "notch 60 Hz".to_string(),
                vec![notch(60.0, 30.0, rate).unwrap()],
            ));
        }
        let worsts: Vec<f64> = map_parallel(&cases, |(rate, name, sections)| {
            let mut worst = 0.0_f64;
            for (direction, pad) in [(Direction::Forward, 0), (Direction::ForwardBackward, 6144)] {
                let spec = FilterSpec {
                    sections: sections.clone(),
                    padding: Padding::Odd,
                    pad_samples: pad,
                    detrend: Detrend::None,
                    initial_conditions: InitialConditions::SteadyState,
                    direction,
                };
                let whole = iir_segment(block, &spec, &AtomicBool::new(false))?;
                let mut differences = Vec::new();
                for block_frames in [256, 4096, 16_384, 65_536, 1 << 20] {
                    let run = run_in_order(&spec, block, blocks_of(block_frames));
                    differences.push(relative_difference(&run, whole.samples()));
                }
                let largest = differences.iter().copied().fold(0.0_f64, f64::max);
                eprintln!(
                    "{rate} Hz, {name}, {direction:?}: blocks of 256, 4096, 16384, 65536, 1048576: \
                     {differences:?}"
                );
                worst = worst.max(largest);
            }
            Ok::<f64, DspError>(worst)
        })
        .unwrap();
        let worst = worsts.iter().copied().fold(0.0_f64, f64::max);
        eprintln!("worst over {} filters: {worst:e}", cases.len());
        assert!(worst <= BOUND, "{worst:e}");
    }

    /// A forward or backward checkpoint wrong by one part in 1e9 moves the
    /// result past [`BOUND`]. The bound therefore detects a wrong start state.
    #[test]
    fn a_wrong_start_state_fails_the_bound() {
        let cancel = AtomicBool::new(false);
        let frames = 200_000;
        let input = signal(2, frames);
        let block = Planar::new(&input, 2).unwrap();
        let mut spec = design(Band::Highpass { cutoff_hz: 0.5 }, 2)
            .spec(2048.0, Padding::Odd, 30)
            .unwrap();
        spec.direction = Direction::ForwardBackward;
        let whole = iir_segment(block, &spec, &cancel).unwrap();
        let mut stream = IirStream::new(&spec, 2, frames, blocks_of(4096)).unwrap();
        let mut given = 0;
        let mut read = reader(block, &mut given);
        let outputs = 8192..12_288;
        let right = stream
            .compute_range(outputs.clone(), &mut read, &cancel)
            .unwrap();
        // Drop the finished outputs, so the next range uses the checkpoints.
        stream.take_completed();
        let expected = &whole.channel(0)[outputs.clone()];
        assert_eq!(relative_difference(right.channel(0), expected), 0.0);
        for wrong_forward in [true, false] {
            let table = if wrong_forward {
                &mut stream.forward
            } else {
                &mut stream.backward
            };
            let state = table[2].clone().unwrap();
            let mut wrong = state.clone();
            for value in &mut wrong {
                *value *= 1.0 + 1e-9;
            }
            table[2] = Some(wrong);
            let part = stream
                .compute_range(outputs.clone(), &mut read, &cancel)
                .unwrap();
            let difference = relative_difference(part.channel(0), expected);
            eprintln!("wrong start state, forward {wrong_forward}: {difference:e}");
            assert!(difference > BOUND, "{difference:e}");
            let table = if wrong_forward {
                &mut stream.forward
            } else {
                &mut stream.backward
            };
            table[2] = Some(state);
        }
    }

    /// Carrying the state by linear superposition exceeds [`BOUND`]. The stream
    /// therefore keeps each block's state from the recurrence.
    #[test]
    fn a_superposition_carry_exceeds_the_bound() {
        let cancel = AtomicBool::new(false);
        let frames = 1_000_000;
        let input = signal(1, frames);
        for (cutoff_hz, order) in [(0.5, 2), (0.1, 8)] {
            let mut spec = design(Band::Highpass { cutoff_hz }, order)
                .spec(2048.0, Padding::Odd, 0)
                .unwrap();
            spec.direction = Direction::Forward;
            let block = Planar::new(&input, 1).unwrap();
            let whole = iir_segment(block, &spec, &cancel).unwrap();
            for block_frames in [4096_usize, 65_536] {
                let carried = superposition_carry(&spec.sections, &input, block_frames);
                let difference = relative_difference(&carried, whole.samples());
                eprintln!(
                    "superposition carry, {cutoff_hz} Hz order {order}, blocks of {block_frames}: \
                     {difference:e}"
                );
                assert!(difference > BOUND, "{difference:e}");
            }
        }
    }

    /// Filters one channel in blocks of `L` samples, with start states from superposition.
    ///
    /// The next state is `A^L x + f`, where `f` is the final state of the block filtered
    /// from rest. Zeros filtered from each unit state give `A^L`.
    fn superposition_carry(sections: &[[f64; 6]], input: &[f64], block_frames: usize) -> Vec<f64> {
        let size = 2 * sections.len();
        let mut cascade = Cascade::new(sections, 1).unwrap();
        let mut transition = vec![0.0; size * size];
        for column in 0..size {
            let mut basis = vec![0.0; size];
            basis[column] = 1.0;
            cascade.begin(Start::States(&basis)).unwrap();
            cascade
                .process(&mut vec![0.0; block_frames], false)
                .unwrap();
            for (row, value) in cascade.states().into_iter().enumerate() {
                transition[row * size + column] = value;
            }
        }
        let mut output = input.to_vec();
        let mut state: Option<Vec<f64>> = None;
        for part in output.chunks_mut(block_frames) {
            let mut zero_state = part.to_vec();
            match &state {
                Some(values) => cascade.begin(Start::States(values)).unwrap(),
                None => cascade.begin(Start::SteadyState).unwrap(),
            }
            cascade.process(part, false).unwrap();
            state = Some(match &state {
                None => cascade.states(),
                Some(values) => {
                    cascade.begin(Start::Rest).unwrap();
                    cascade.process(&mut zero_state, false).unwrap();
                    let free = cascade.states();
                    (0..size)
                        .map(|row| {
                            free[row]
                                + (0..size)
                                    .map(|column| transition[row * size + column] * values[column])
                                    .sum::<f64>()
                        })
                        .collect()
                }
            });
        }
        output
    }

    #[test]
    fn unsupported_settings_and_calls_are_rejected() {
        let lowpass = Band::Lowpass { cutoff_hz: 40.0 };
        let blocks = blocks_of(64);
        let mut forward = spec(lowpass, Padding::Odd, 15, Direction::Reverse);
        assert!(IirStream::new(&forward, 1, 100, blocks).is_err());
        forward.direction = Direction::Forward;
        forward.detrend = Detrend::Linear;
        assert!(IirStream::new(&forward, 1, 100, blocks).is_err());
        let mut gustafsson = spec(lowpass, Padding::Odd, 0, Direction::ForwardBackward);
        gustafsson.initial_conditions = InitialConditions::Gustafsson {
            impulse_samples: None,
        };
        assert!(IirStream::new(&gustafsson, 1, 100, blocks).is_err());
        let short = spec(lowpass, Padding::Odd, 15, Direction::Forward);
        assert!(IirStream::new(&short, 1, 10, blocks).is_err());
        assert!(IirStream::new(&short, 1, 100, blocks_of(0)).is_err());
        let mut stream = IirStream::new(&short, 2, 100, blocks).unwrap();
        let cancel = AtomicBool::new(false);
        let three = vec![0.0; 3 * 10];
        assert!(
            stream
                .push(Planar::new(&three, 3).unwrap(), &cancel)
                .is_err()
        );
        let two_pass = spec(lowpass, Padding::Odd, 15, Direction::ForwardBackward);
        let mut stream = IirStream::new(&two_pass, 1, 100, blocks).unwrap();
        assert!(stream.reads_input_again());
        let one = vec![0.0; 10];
        assert!(stream.push(Planar::new(&one, 1).unwrap(), &cancel).is_err());
        let mut read =
            |_: Range<usize>, _: &mut Vec<f64>| -> Result<()> { Err(invalid("not read")) };
        assert!(stream.compute_range(10..20, &mut read, &cancel).is_err());
        assert!(stream.compute_range(0..64, &mut read, &cancel).is_err());
    }
}
