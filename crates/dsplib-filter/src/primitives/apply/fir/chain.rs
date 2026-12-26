// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Runs several finite impulse response (FIR) filters over one segment in one pass, and
//! optionally keeps only every n-th output sample. Each worker takes one channel through the
//! whole chain.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use serde::{Deserialize, Serialize};

use crate::primitives::apply::fir::phase::PhaseMode;
use crate::primitives::apply::fir::stream::{
    FFT_SCRATCH, FftScratch, FirPadding, FirPlan, grown, remove_level,
};
use crate::primitives::apply::row_stream::{RowKernel, edge_windows, least_read};
use crate::{DspError, Planar, PlanarBuf, Result};
use dsplib_core::execution::spares::SpareShare;
use dsplib_core::execution::workers::{StageLimited, in_worker_pool, job_bytes, sized_for_writes};
use dsplib_core::execution::{cancelled, spares};
use dsplib_core::invalid;
use dsplib_utils::transform::finite;

/// The longest transform of a merged filter, unless the taps need a longer one. Its
/// samples and spectrum fit in the bytes that [`job_bytes`] gives one worker.
fn merged_transform_limit() -> usize {
    job_bytes() / (2 * size_of::<f64>())
}
/// The fewest blocks for which the filters are merged.
const FEWEST_MERGED_BLOCKS: usize = 2;

/// Chooses whether to combine filters and sample selection in one operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FirMerge {
    /// One transform pair per filter per block. The output equals the filters run
    /// in turn bit for bit.
    Exact,
    /// One transform pair per block. The output differs from the filters run
    /// in turn by rounding only. The two ends of a segment and a short segment
    /// run the filters in turn.
    #[default]
    Merged,
}

/// One filter of a [`FirChain`].
#[derive(Debug, Clone, PartialEq)]
pub struct ChainFilter {
    /// The coefficients as designed.
    pub taps: Vec<f64>,
    /// Controls the timing of the output relative to the input.
    pub phase: PhaseMode,
    /// The extension past each end of the segment. A padding that reads the whole
    /// channel is rejected.
    pub padding: FirPadding,
}

/// The first multiple of `factor` at or after `value`.
fn multiple_at_or_after(value: usize, factor: usize) -> usize {
    value.div_ceil(factor) * factor
}

/// How many multiples of `keep` lie in `range`.
fn kept_in(range: &Range<usize>, keep: usize) -> usize {
    range.end.div_ceil(keep) - range.start.div_ceil(keep)
}

/// The transform length of a merged filter that reads `reach` samples before each
/// output, keeping one output in `keep`: a power of two times `keep`, at least
/// twice `reach`.
fn merged_length(reach: usize, keep: usize) -> usize {
    let cost = |size: usize| {
        let block = (size - reach) / keep * keep;
        let (long, short) = ((size as f64).log2(), ((size / keep) as f64).log2());
        size as f64 / block as f64 * (long + short / keep as f64)
    };
    let smallest = (2 * reach.max(1)).div_ceil(keep).max(2).next_power_of_two() * keep;
    std::iter::successors(Some(smallest), |size| Some(size * 2))
        .take_while(|&size| size <= merged_transform_limit())
        .min_by(|left, right| cost(*left).total_cmp(&cost(*right)))
        .unwrap_or(smallest)
}

/// The filters of a chain as one filter.
struct MergedPlan {
    /// Samples each block reads before the first output it gives.
    reach: usize,
    /// Output samples per block, a multiple of `keep`.
    block: usize,
    keep: usize,
    size: usize,
    spectrum: Vec<Complex<f64>>,
    /// The sum of the taps: the output of a constant input of one.
    gain: f64,
    forward: Arc<dyn RealToComplex<f64>>,
    /// The inverse transform of `size / keep` points.
    inverse: Arc<dyn ComplexToReal<f64>>,
}

impl MergedPlan {
    fn new(taps: &[f64], gain: f64, keep: usize) -> Result<Self> {
        // The first output of a block sits at a multiple of `keep` in the transform.
        let reach = multiple_at_or_after(taps.len() - 1, keep);
        let size = merged_length(reach, keep);
        let mut planner = RealFftPlanner::<f64>::new();
        let forward = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size / keep);
        let mut padded = forward.make_input_vec();
        padded[..taps.len()].copy_from_slice(taps);
        let mut spectrum = forward.make_output_vec();
        forward
            .process(&mut padded, &mut spectrum)
            .map_err(|error| DspError::Kernel(format!("FFT of the filters failed: {error}")))?;
        // realfft normalizes neither direction.
        let scale = 1.0 / size as f64;
        spectrum.iter_mut().for_each(|value| *value *= scale);
        Ok(Self {
            reach,
            block: (size - reach) / keep * keep,
            keep,
            size,
            spectrum,
            gain,
            forward,
            inverse,
        })
    }

    /// The kept outputs of one block from `values`, `reach + block` input samples.
    fn filter_block<'a>(&self, values: &[f64], scratch: &'a mut FftScratch) -> Result<&'a [f64]> {
        let size = self.size;
        let small = size / self.keep;
        let bins = self.spectrum.len();
        grown(&mut scratch.buffer, size);
        grown(&mut scratch.spectrum, bins);
        grown(&mut scratch.folded, small / 2 + 1);
        grown(&mut scratch.result, small);
        grown(
            &mut scratch.work,
            self.forward
                .get_scratch_len()
                .max(self.inverse.get_scratch_len()),
        );
        let buffer = &mut scratch.buffer[..size];
        let level = remove_level(values, buffer);
        let product = &mut scratch.spectrum[..bins];
        let forward_work = self.forward.get_scratch_len();
        self.forward
            .process_with_scratch(buffer, product, &mut scratch.work[..forward_work])
            .map_err(|error| DspError::Kernel(format!("forward FFT failed: {error}")))?;
        product
            .iter_mut()
            .zip(&self.spectrum)
            .for_each(|(value, kernel)| *value *= kernel);
        let inverse_work = self.inverse.get_scratch_len();
        let transformed = if self.keep == 1 {
            self.inverse.process_with_scratch(
                product,
                &mut scratch.result[..small],
                &mut scratch.work[..inverse_work],
            )
        } else {
            // Keeping every `keep`-th output folds the spectrum onto the bins of
            // the shorter transform. The bins past half are conjugates.
            let folded = &mut scratch.folded[..small / 2 + 1];
            for (bin, slot) in folded.iter_mut().enumerate() {
                let mut sum = Complex::new(0.0, 0.0);
                for fold in 0..self.keep {
                    let index = bin + fold * small;
                    sum += if index <= size / 2 {
                        product[index]
                    } else {
                        product[size - index].conj()
                    };
                }
                *slot = sum;
            }
            folded[0].im = 0.0;
            folded[small / 2].im = 0.0;
            self.inverse.process_with_scratch(
                folded,
                &mut scratch.result[..small],
                &mut scratch.work[..inverse_work],
            )
        };
        transformed.map_err(|error| DspError::Kernel(format!("inverse FFT failed: {error}")))?;
        let first = self.reach / self.keep;
        let result = &mut scratch.result[first..first + self.block / self.keep];
        result
            .iter_mut()
            .for_each(|value| *value += level * self.gain);
        Ok(result)
    }
}

/// How a cursor computes its blocks.
enum Kernel {
    /// One filter, on its own blocks, with the windows that read past an end.
    Exact {
        plan: Arc<FirPlan>,
        edges: Vec<(usize, usize)>,
    },
    /// Every filter at once.
    Merged {
        plan: Arc<MergedPlan>,
        /// Samples between the first input a block reads and its first output.
        look_back: usize,
    },
}

/// One filter's position in a run, shared by every channel.
struct Cursor {
    kernel: Kernel,
    /// The first output of the next block.
    next: usize,
    /// The block ends just before this output index.
    stop: usize,
    /// The input samples the filter reads, up to `stop`.
    source: Range<usize>,
    /// The first held input sample.
    held_first: usize,
    /// The first input index after the samples held in memory.
    received: usize,
}

impl Cursor {
    fn new(kernel: Kernel, outputs: Range<usize>, source: Range<usize>) -> Self {
        Self {
            kernel,
            next: outputs.start,
            stop: outputs.end,
            held_first: source.start,
            received: source.start,
            source,
        }
    }

    /// Past the last output of the block that starts at `start`.
    fn block_end(&self, start: usize) -> usize {
        match &self.kernel {
            Kernel::Exact { plan, .. } => (start + plan.block).min(plan.frames),
            Kernel::Merged { plan, .. } => start + plan.block,
        }
    }

    /// The input samples the block `start..end` reads.
    fn block_source(&self, start: usize, end: usize) -> Range<usize> {
        match &self.kernel {
            Kernel::Exact { plan, .. } => {
                let (lo, hi) = plan.input_span(start, end);
                let (first, past) = plan.source_range(lo, hi);
                first..past
            }
            Kernel::Merged { plan, look_back } => {
                let first = start - look_back;
                first..first + plan.reach + plan.block
            }
        }
    }

    /// The first input sample this cursor or a later block reads.
    fn least_read(&self) -> usize {
        match &self.kernel {
            Kernel::Exact { plan, edges } => {
                least_read(plan.as_ref(), edges, plan.block, plan.frames, self.next)
            }
            Kernel::Merged { look_back, .. } => self.next - look_back,
        }
    }

    /// Takes `incoming`, the next samples of the input, and advances over the blocks
    /// they complete when `advance` is set.
    fn step(&mut self, incoming: Range<usize>, advance: bool) -> Result<CursorStep> {
        let first = incoming.start.max(self.source.start);
        let past = incoming.end.min(self.source.end);
        let (skip, take) = if first < past {
            self.received = self.received.max(past);
            (first - incoming.start, past - first)
        } else {
            (0, 0)
        };
        let start = self.next;
        let mut end = start;
        while advance && end < self.stop {
            let block_end = self.block_end(end);
            let reads = self.block_source(end, block_end);
            if reads.end > self.received {
                break;
            }
            if reads.start < self.held_first {
                return Err(DspError::Kernel(
                    "a block reads input samples already released".into(),
                ));
            }
            end = block_end;
        }
        self.next = end;
        let held_first = self.held_first;
        let keep = if end < self.stop {
            self.least_read().min(self.received)
        } else {
            self.received
        };
        let release = keep.saturating_sub(held_first);
        self.held_first += release;
        Ok(CursorStep {
            skip,
            take,
            held_first,
            blocks: start..end,
            release,
        })
    }
}

/// Lists the operations each channel performs when the next input block arrives.
#[derive(Debug, Clone)]
struct CursorStep {
    /// Samples of the incoming output to pass over.
    skip: usize,
    /// Samples of the incoming output to hold.
    take: usize,
    /// The first held sample while the blocks run.
    held_first: usize,
    /// The outputs to compute.
    blocks: Range<usize>,
    /// Held samples to release after the blocks.
    release: usize,
}

/// A range of the chain's output, from filters in turn or from the merged filter.
struct Run {
    cursors: Vec<Cursor>,
    /// The final outputs this run gives.
    wanted: Range<usize>,
}

impl Run {
    /// Plans `filters` in turn for the outputs `wanted`.
    fn exact(filters: &[Arc<FirPlan>], wanted: Range<usize>) -> Self {
        let mut cursors = Vec::with_capacity(filters.len());
        let mut needed = wanted.clone();
        for plan in filters.iter().rev().cloned() {
            let outputs = needed.start / plan.block * plan.block
                ..(needed.end.div_ceil(plan.block) * plan.block).min(plan.frames);
            let (lo, hi) = plan.input_span(outputs.start, outputs.end);
            let (first, past) = plan.source_range(lo, hi);
            let edges = edge_windows(plan.as_ref(), plan.block, plan.frames);
            needed = first..past;
            cursors.push(Cursor::new(
                Kernel::Exact { plan, edges },
                outputs,
                first..past,
            ));
        }
        cursors.reverse();
        Self { cursors, wanted }
    }

    fn finished(&self) -> bool {
        self.cursors
            .last()
            .is_none_or(|cursor| cursor.next >= cursor.stop)
    }

    /// Takes the next input samples `raw`, advances when `advance` is set, and
    /// returns what each channel does and how many samples this run gives.
    fn step(
        &mut self,
        raw: &Range<usize>,
        advance: bool,
        keep: usize,
    ) -> Result<(Vec<CursorStep>, usize)> {
        let mut steps = Vec::with_capacity(self.cursors.len());
        let mut incoming = raw.clone();
        for cursor in &mut self.cursors {
            let step = cursor.step(incoming, advance)?;
            incoming = step.blocks.clone();
            steps.push(step);
        }
        let given = incoming.start.max(self.wanted.start)..incoming.end.min(self.wanted.end);
        let count = if given.is_empty() {
            0
        } else {
            kept_in(&given, keep)
        };
        Ok((steps, count))
    }
}

/// One channel's held samples: per run, per cursor.
type ChannelRows = Vec<Vec<Vec<f64>>>;

/// Consecutive FIR filters over one segment, fed in pieces, optionally keeping
/// one output in `keep`.
pub struct FirChain {
    channels: usize,
    frames: usize,
    keep: usize,
    output_frames: usize,
    received: usize,
    runs: Vec<Run>,
    rows: Vec<ChannelRows>,
    _share: SpareShare,
}

impl Drop for FirChain {
    fn drop(&mut self) {
        for row in self.rows.drain(..).flatten().flatten() {
            spares::give(row);
        }
    }
}

impl std::fmt::Debug for FirChain {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FirChain")
            .field("channels", &self.channels)
            .field("frames", &self.frames)
            .field("keep", &self.keep)
            .field("received", &self.received)
            .field("runs", &self.runs.len())
            .finish_non_exhaustive()
    }
}

impl FirChain {
    /// Plans a chain of `filters` for `channels` channels of `frames` samples each. It keeps
    /// every `keep`-th output sample, starting at index zero.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `channels`, `frames` or `keep` is zero,
    /// or when `filters` is empty. Returns the errors of
    /// [`fir_stream`](crate::fir_stream) for the taps, phases and paddings.
    pub fn new(
        channels: usize,
        frames: usize,
        filters: &[ChainFilter],
        keep: usize,
        merge: FirMerge,
    ) -> Result<Self> {
        if channels == 0 {
            return Err(invalid("a filter chain needs channels"));
        }
        let layout = FirChainLayout::new(frames, filters, keep, merge)?;
        Ok(Self::over(channels, &layout, 0..frames, 0))
    }

    /// Plans a chain that gives only the first `kept` output samples of the segment. It
    /// still reads the whole segment.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`FirChain::new`], and [`DspError::Invalid`] when `kept` is
    /// zero or more than the kept samples of the segment.
    pub fn with_kept_samples(
        channels: usize,
        frames: usize,
        filters: &[ChainFilter],
        (keep, kept): (usize, usize),
        merge: FirMerge,
    ) -> Result<Self> {
        if channels == 0 {
            return Err(invalid("a filter chain needs channels"));
        }
        let layout = FirChainLayout::new(frames, filters, keep, merge)?;
        let wanted = layout.raw(&(0..kept)).ok_or_else(|| {
            invalid("the output count must lie between one and the kept samples of the segment")
        })?;
        let mut chain = Self::over(channels, &layout, wanted, 0);
        chain.output_frames = kept;
        Ok(chain)
    }

    /// A chain that gives the raw outputs `wanted` from input that starts at `received`.
    fn over(
        channels: usize,
        layout: &FirChainLayout,
        wanted: Range<usize>,
        received: usize,
    ) -> Self {
        let runs = layout.runs(&wanted);
        let rows = (0..channels)
            .map(|_| {
                runs.iter()
                    .map(|run| vec![Vec::new(); run.cursors.len()])
                    .collect()
            })
            .collect();
        let cursors: usize = runs.iter().map(|run| run.cursors.len()).sum();
        Self {
            channels,
            frames: layout.frames,
            keep: layout.keep,
            output_frames: layout.frames.div_ceil(layout.keep),
            received,
            runs,
            rows,
            _share: SpareShare::new(channels * cursors),
        }
    }

    /// Output samples per channel once every input is in.
    #[must_use]
    pub fn output_frames(&self) -> usize {
        self.output_frames
    }

    /// Whether the middle of the segment runs as one merged filter.
    #[must_use]
    pub fn is_merged(&self) -> bool {
        self.runs
            .iter()
            .any(|run| matches!(run.cursors[0].kernel, Kernel::Merged { .. }))
    }

    /// Takes `input.frames()` samples per channel and writes each channel's completed samples
    /// together in `output`. Returns the number of output samples per channel.
    ///
    /// The next call can use the same allocation for `output`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set.
    /// Returns [`DspError::Invalid`] when `input` has another channel count, or
    /// more samples than the segment has left.
    /// Returns [`DspError::NonFinite`] when an output sample is NaN or infinite.
    /// Returns [`DspError::Kernel`] when an FFT fails.
    pub fn push_into(
        &mut self,
        input: Planar<'_>,
        output: &mut Vec<f64>,
        cancel: &AtomicBool,
    ) -> Result<usize> {
        cancelled(cancel)?;
        if input.channels() != self.channels {
            return Err(invalid(format!(
                "the filter chain takes {} channels, not {}",
                self.channels,
                input.channels()
            )));
        }
        if input.frames() > self.frames - self.received {
            return Err(invalid("more samples than the segment holds"));
        }
        let raw = self.received..self.received + input.frames();
        self.received = raw.end;
        let mut steps = Vec::with_capacity(self.runs.len());
        let mut advance = true;
        let mut count = 0;
        let keep = self.keep;
        for run in &mut self.runs {
            let (step, given) = run.step(&raw, advance, keep)?;
            steps.push(step);
            count += given;
            advance = advance && run.finished();
        }
        sized_for_writes(output, self.channels * count);
        let runs = &self.runs;
        let steps = &steps;
        let mut out: Vec<&mut [f64]> = if count == 0 {
            (0..self.channels).map(|_| Default::default()).collect()
        } else {
            output.chunks_exact_mut(count).collect()
        };
        in_worker_pool(|| {
            self.rows
                .par_iter_mut()
                .zip(out.par_iter_mut())
                .enumerate()
                .with_max_len(1)
                .limited_try_for_each(|(channel, (rows, out))| {
                    cancelled(cancel)?;
                    FFT_SCRATCH.with_borrow_mut(|scratch| {
                        run_channel(
                            (runs, steps),
                            rows,
                            input.channel(channel),
                            (keep, &mut **out),
                            scratch,
                        )
                    })?;
                    finite(out)
                })
        })??;
        Ok(count)
    }
}

/// The middle of a segment as one merged filter.
struct MergedSpan {
    plan: Arc<MergedPlan>,
    /// Samples between the first input a block reads and its first output.
    read_back: usize,
    look_ahead: usize,
    /// The merged outputs, whole blocks.
    outputs: Range<usize>,
}

/// The merged filter for a segment of `frames` samples, or `None` when the segment
/// is too short for merging to save time.
fn merged_span(frames: usize, filters: &[Arc<FirPlan>], keep: usize) -> Result<Option<MergedSpan>> {
    let look_back: usize = filters
        .iter()
        .map(|plan| plan.applied.len() - 1 - plan.center)
        .sum();
    let look_ahead: usize = filters.iter().map(|plan| plan.center).sum();
    let tap_count = look_back + look_ahead + 1;
    if frames < 2 * tap_count {
        return Ok(None);
    }
    let mut taps = filters[0].applied.clone();
    for plan in &filters[1..] {
        taps = crate::convolve_direct(&taps, &plan.applied)?;
    }
    // The product of the filters' gains is more accurate than the sum of the merged
    // taps, which is near zero for a high-pass filter.
    let gain = filters.iter().map(|plan| plan.gain).product();
    let plan = MergedPlan::new(&taps, gain, keep)?;
    // A merged block reads `reach` samples ahead of its outputs. The merged filter
    // needs only the last `tap_count - 1` of them.
    let read_back = look_back + plan.reach - (tap_count - 1);
    let start = multiple_at_or_after(read_back, keep);
    let limit = frames - look_ahead;
    if limit <= start {
        return Ok(None);
    }
    let blocks = (limit - start) / plan.block;
    if blocks < FEWEST_MERGED_BLOCKS {
        return Ok(None);
    }
    let end = start + blocks * plan.block;
    Ok(Some(MergedSpan {
        plan: Arc::new(plan),
        read_back,
        look_ahead,
        outputs: start..end,
    }))
}

/// How consecutive FIR filters run over one segment, and which blocks give a range
/// of its output. Any range is bit-identical to the same range of the whole-segment run.
pub struct FirChainLayout {
    frames: usize,
    keep: usize,
    plans: Vec<Arc<FirPlan>>,
    merged: Option<MergedSpan>,
}

impl std::fmt::Debug for FirChainLayout {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FirChainLayout")
            .field("frames", &self.frames)
            .field("keep", &self.keep)
            .field("filters", &self.plans.len())
            .field("merged", &self.merged.is_some())
            .finish()
    }
}

impl FirChainLayout {
    /// Plans `filters` over one segment of `frames` samples, keeping one output in `keep`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `frames` or `keep` is zero, or when `filters`
    /// is empty. Returns the errors of [`fir_stream`](crate::fir_stream) for the taps,
    /// phases and paddings.
    pub fn new(
        frames: usize,
        filters: &[ChainFilter],
        keep: usize,
        merge: FirMerge,
    ) -> Result<Self> {
        if frames == 0 || keep == 0 || filters.is_empty() {
            return Err(invalid(
                "a filter chain needs samples, a kept-sample factor and a filter",
            ));
        }
        let plans = filters
            .iter()
            .map(|filter| {
                FirPlan::new(frames, &filter.taps, filter.phase, filter.padding).map(Arc::new)
            })
            .collect::<Result<Vec<_>>>()?;
        let merged = if merge == FirMerge::Merged && (filters.len() > 1 || keep > 1) {
            merged_span(frames, &plans, keep)?
        } else {
            None
        };
        Ok(Self {
            frames,
            keep,
            plans,
            merged,
        })
    }

    /// Returns the number of output samples per channel for the whole segment.
    #[must_use]
    pub fn output_frames(&self) -> usize {
        self.frames.div_ceil(self.keep)
    }

    /// Maps a nonempty range of retained outputs to the original sample grid.
    fn raw(&self, outputs: &Range<usize>) -> Option<Range<usize>> {
        if outputs.is_empty() || outputs.end > self.output_frames() {
            return None;
        }
        Some(outputs.start * self.keep..(outputs.end - 1) * self.keep + 1)
    }

    /// The runs that give the raw outputs `wanted`.
    fn runs(&self, wanted: &Range<usize>) -> Vec<Run> {
        let Some(merged) = &self.merged else {
            return vec![Run::exact(&self.plans, wanted.clone())];
        };
        let span = &merged.outputs;
        let mut runs = Vec::with_capacity(3);
        let head = wanted.start..wanted.end.min(span.start);
        if !head.is_empty() {
            runs.push(Run::exact(&self.plans, head));
        }
        let middle = wanted.start.max(span.start)..wanted.end.min(span.end);
        if !middle.is_empty() {
            let block = merged.plan.block;
            let first = span.start + (middle.start - span.start) / block * block;
            let past = span.start + (middle.end - span.start).div_ceil(block) * block;
            runs.push(Run {
                cursors: vec![Cursor::new(
                    Kernel::Merged {
                        plan: Arc::clone(&merged.plan),
                        look_back: merged.read_back,
                    },
                    first..past,
                    first - merged.read_back..past + merged.look_ahead,
                )],
                wanted: middle,
            });
        }
        let tail = wanted.start.max(span.end)..wanted.end;
        if !tail.is_empty() {
            runs.push(Run::exact(&self.plans, tail));
        }
        runs
    }

    /// Expands `outputs` to the complete processing blocks it overlaps. The returned range counts
    /// retained samples, so callers can save these blocks for later requests.
    /// An empty or out-of-bounds range gives `0..0`.
    #[must_use]
    pub fn whole_outputs(&self, outputs: Range<usize>) -> Range<usize> {
        let Some(raw) = self.raw(&outputs) else {
            return 0..0;
        };
        let snapped = match &self.merged {
            None => {
                let block = self.plans.last().map_or(1, |plan| plan.block);
                raw.start / block * block..(raw.end.div_ceil(block) * block).min(self.frames)
            }
            Some(merged) => {
                let span = &merged.outputs;
                let block = merged.plan.block;
                let first = if raw.start < span.start {
                    0
                } else if raw.start >= span.end {
                    span.end
                } else {
                    span.start + (raw.start - span.start) / block * block
                };
                let past = if raw.end <= span.start {
                    span.start
                } else if raw.end > span.end {
                    self.frames
                } else {
                    span.start + (raw.end - span.start).div_ceil(block) * block
                };
                first..past
            }
        };
        snapped.start.div_ceil(self.keep)..snapped.end.div_ceil(self.keep)
    }

    /// Returns the input range needed to compute the retained samples in `outputs`.
    /// An empty or out-of-bounds range gives `0..0`.
    #[must_use]
    pub fn source_samples(&self, outputs: Range<usize>) -> Range<usize> {
        let Some(raw) = self.raw(&outputs) else {
            return 0..0;
        };
        let runs = self.runs(&raw);
        let first = runs.iter().map(|run| run.cursors[0].source.start).min();
        let past = runs.iter().map(|run| run.cursors[0].source.end).max();
        first.unwrap_or(0)..past.unwrap_or(0)
    }

    /// Computes the retained samples in `outputs`. The first input index is `input_start`. The
    /// input must cover the range returned by [`source_samples`](Self::source_samples).
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] if the range is empty or extends past the last output.
    /// Also returns the errors of [`FirChain::push_into`].
    pub fn compute_range(
        &self,
        outputs: Range<usize>,
        input: Planar<'_>,
        input_start: usize,
        cancel: &AtomicBool,
    ) -> Result<PlanarBuf> {
        let channels = input.channels();
        let raw = self
            .raw(&outputs)
            .ok_or_else(|| invalid("a filter chain needs a nonempty range within its output"))?;
        let mut chain = FirChain::over(channels, self, raw, input_start);
        let mut samples = Vec::new();
        let given = chain.push_into(input, &mut samples, cancel)?;
        if given != outputs.len() {
            return Err(DspError::Kernel(format!(
                "a filter chain gave {given} samples of the {} wanted",
                outputs.len()
            )));
        }
        PlanarBuf::new(samples, channels)
    }
}

/// One channel's part of one push.
fn run_channel(
    (runs, steps): (&[Run], &[Vec<CursorStep>]),
    rows: &mut ChannelRows,
    input: &[f64],
    (keep, out): (usize, &mut [f64]),
    scratch: &mut FftScratch,
) -> Result<()> {
    let mut extended = std::mem::take(&mut scratch.extended);
    let mut staged = std::mem::take(&mut scratch.staged);
    let mut written = 0;
    for ((run, run_steps), run_rows) in runs.iter().zip(steps).zip(rows) {
        let last = run.cursors.len() - 1;
        if staged.len() < run.cursors.len() {
            staged.resize_with(run.cursors.len(), Vec::new);
        }
        for (index, ((cursor, step), held)) in
            run.cursors.iter().zip(run_steps).zip(run_rows).enumerate()
        {
            let (before, after) = staged.split_at_mut(index);
            let incoming: &[f64] = before.last().map_or(input, |values| values.as_slice());
            if step.take > 0 {
                if held.capacity() == 0 {
                    *held = spares::take(step.take);
                    held.clear();
                }
                held.extend_from_slice(&incoming[step.skip..step.skip + step.take]);
            }
            let target = &mut after[0];
            target.clear();
            let mut start = step.blocks.start;
            while start < step.blocks.end {
                let end = cursor.block_end(start);
                match &cursor.kernel {
                    Kernel::Exact { plan, .. } => {
                        let values =
                            plan.block_input(held, step.held_first, start, end, &mut extended);
                        let filtered = plan.filter_block(values, scratch)?;
                        if index == last {
                            written +=
                                write_kept(filtered, start, &run.wanted, keep, &mut out[written..]);
                        } else {
                            target.extend_from_slice(filtered);
                        }
                    }
                    Kernel::Merged { plan, look_back } => {
                        let first = start - look_back - step.held_first;
                        let values = &held[first..first + plan.reach + plan.block];
                        let filtered = plan.filter_block(values, scratch)?;
                        let kept = start / keep;
                        let from = run.wanted.start.div_ceil(keep).max(kept) - kept;
                        let to = (run.wanted.end.div_ceil(keep) - kept).min(filtered.len());
                        out[written..written + to - from].copy_from_slice(&filtered[from..to]);
                        written += to - from;
                    }
                }
                start = end;
            }
            if step.release > 0 {
                let release = step.release.min(held.len());
                held.drain(..release);
            }
        }
    }
    scratch.extended = extended;
    scratch.staged = staged;
    Ok(())
}

/// Writes the outputs of `values`, from `start`, that lie in `wanted` and at a
/// multiple of `keep`, and returns how many.
fn write_kept(
    values: &[f64],
    start: usize,
    wanted: &Range<usize>,
    keep: usize,
    out: &mut [f64],
) -> usize {
    let from = start.max(wanted.start);
    let to = (start + values.len()).min(wanted.end);
    if from >= to {
        return 0;
    }
    if keep == 1 {
        let written = to - from;
        out[..written].copy_from_slice(&values[from - start..to - start]);
        return written;
    }
    let first = multiple_at_or_after(from, keep);
    if first >= to {
        return 0;
    }
    let mut written = 0;
    for (slot, value) in out
        .iter_mut()
        .zip(values[first - start..to - start].iter().step_by(keep))
    {
        *slot = *value;
        written += 1;
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::apply::fir::stream::fir_segment;

    fn signal(frames: usize, seed: usize, offset: f64) -> Vec<f64> {
        (0..frames)
            .map(|index| {
                let time = index as f64;
                offset
                    + (time * 0.013 + seed as f64).sin() * 40.0
                    + ((index * 7919 + seed * 104_729) % 1013) as f64 / 101.0
            })
            .collect()
    }

    fn taps(band: crate::FirBand, count: usize) -> Vec<f64> {
        crate::FirDesign {
            taps: count,
            band,
            window: dsplib_tapers::Window::Hamming,
            sample_rate_hz: 500.0,
            max_taps: crate::DEFAULT_FIR_TAP_LIMIT,
        }
        .coefficients()
        .unwrap()
    }

    fn filter(
        band: crate::FirBand,
        count: usize,
        phase: PhaseMode,
        padding: FirPadding,
    ) -> ChainFilter {
        ChainFilter {
            taps: taps(band, count),
            phase,
            padding,
        }
    }

    fn pushed(chain: &mut FirChain, input: &Planar<'_>, piece: usize) -> Vec<Vec<f64>> {
        let cancel = AtomicBool::new(false);
        let mut rows = vec![Vec::new(); input.channels()];
        let mut output = Vec::new();
        let mut start = 0;
        while start < input.frames() {
            let end = (start + piece).min(input.frames());
            let part: Vec<f64> = input
                .rows()
                .flat_map(|row| row[start..end].iter().copied())
                .collect();
            let part = Planar::new(&part, input.channels()).unwrap();
            let count = chain.push_into(part, &mut output, &cancel).unwrap();
            if count > 0 {
                for (row, values) in rows.iter_mut().zip(output.chunks_exact(count)) {
                    row.extend_from_slice(values);
                }
            }
            start = end;
        }
        rows
    }

    fn in_turn(input: Planar<'_>, filters: &[ChainFilter], keep: usize) -> Vec<Vec<f64>> {
        let cancel = AtomicBool::new(false);
        let mut current = input.to_buf();
        for filter in filters {
            current = fir_segment(
                current.view(),
                &filter.taps,
                filter.phase,
                filter.padding,
                &cancel,
            )
            .unwrap();
        }
        current
            .rows()
            .map(|row| row.iter().step_by(keep).copied().collect())
            .collect()
    }

    fn cases() -> Vec<(Vec<ChainFilter>, &'static str)> {
        let high = crate::FirBand::Highpass { cutoff_hz: 3.0 };
        let low = crate::FirBand::Lowpass { cutoff_hz: 40.0 };
        let zero = PhaseMode::Zero;
        let reflect = FirPadding::ReflectLimited;
        vec![
            (vec![filter(high, 301, zero, reflect)], "one filter"),
            (
                vec![
                    filter(high, 301, zero, reflect),
                    filter(low, 51, zero, reflect),
                ],
                "two, zero phase",
            ),
            (
                vec![
                    filter(low, 51, zero, reflect),
                    filter(high, 301, zero, FirPadding::Edge),
                    filter(low, 25, PhaseMode::Forward, FirPadding::Zeros),
                ],
                "three, mixed",
            ),
            (
                vec![
                    filter(high, 301, PhaseMode::ZeroDouble, reflect),
                    filter(low, 51, PhaseMode::Minimum, FirPadding::EdgeUnlimited),
                ],
                "double and minimum",
            ),
        ]
    }

    /// An exact chain fed in pieces of any size equals the filters run in turn over
    /// the whole segment, bit for bit.
    #[test]
    fn the_exact_chain_equals_the_filters_in_turn_bit_for_bit() {
        for frames in [40, 900, 5000] {
            let samples: Vec<f64> = (0..3).flat_map(|seed| signal(frames, seed, 30.0)).collect();
            let input = Planar::new(&samples, 3).unwrap();
            for (filters, name) in cases() {
                for keep in [1, 3, 4] {
                    let expected = in_turn(input, &filters, keep);
                    for piece in [1, 7, 512, 5000] {
                        let mut chain =
                            FirChain::new(3, frames, &filters, keep, FirMerge::Exact).unwrap();
                        assert!(!chain.is_merged());
                        let got = pushed(&mut chain, &input, piece);
                        assert_eq!(got.len(), expected.len());
                        for (left, right) in got.iter().zip(&expected) {
                            assert_eq!(left.len(), chain.output_frames(), "{name} {frames}");
                            let same = left
                                .iter()
                                .zip(right)
                                .all(|(a, b)| a.to_bits() == b.to_bits());
                            assert!(same, "{name}, {frames} samples, keep {keep}, piece {piece}");
                        }
                    }
                }
            }
        }
    }

    /// The merged filter stays within the rounding bound at every position, for any
    /// piece size and selection. This includes the joins between exact and merged runs.
    #[test]
    fn the_merged_chain_stays_within_the_bound_of_the_filters_in_turn() {
        for frames in [40, 900, 5000, 40_000] {
            let samples: Vec<f64> = (0..3).flat_map(|seed| signal(frames, seed, 30.0)).collect();
            let input = Planar::new(&samples, 3).unwrap();
            for (filters, name) in cases() {
                for keep in [1, 3, 4, 6, 16] {
                    let expected = in_turn(input, &filters, keep);
                    let scale = expected
                        .iter()
                        .flatten()
                        .fold(0.0_f64, |most, value| most.max(value.abs()));
                    for piece in [1, 7, 512, 40_000] {
                        if frames == 40_000 && piece < 512 {
                            continue;
                        }
                        let mut chain =
                            FirChain::new(3, frames, &filters, keep, FirMerge::Merged).unwrap();
                        let got = pushed(&mut chain, &input, piece);
                        let mut worst = 0.0_f64;
                        for (left, right) in got.iter().zip(&expected) {
                            assert_eq!(left.len(), right.len(), "{name} {frames} {keep}");
                            for (a, b) in left.iter().zip(right) {
                                worst = worst.max((a - b).abs());
                            }
                        }
                        assert!(
                            worst <= 1e-12 * scale,
                            "{name}, {frames} samples, keep {keep}, piece {piece}: {:e}",
                            worst / scale
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn empty_and_out_of_bounds_ranges_need_no_input() {
        let filters = cases().remove(0).0;
        let layout = FirChainLayout::new(40_000, &filters, 4, FirMerge::Exact).unwrap();
        let input = Planar::new(&[1.0], 1).unwrap();
        let cancel = AtomicBool::new(false);
        for range in [0..0, 3..3, 0..usize::MAX] {
            assert_eq!(layout.whole_outputs(range.clone()), 0..0);
            assert_eq!(layout.source_samples(range.clone()), 0..0);
            assert!(layout.compute_range(range, input, 0, &cancel).is_err());
        }
    }

    /// Any range of a chain is bit-identical to the same range of the whole-segment run.
    #[test]
    fn a_range_of_the_chain_equals_the_whole_chain_bit_for_bit() {
        let frames = 40_000;
        let samples: Vec<f64> = (0..3).flat_map(|seed| signal(frames, seed, 30.0)).collect();
        let input = Planar::new(&samples, 3).unwrap();
        let cancel = AtomicBool::new(false);
        for (filters, name) in cases() {
            for keep in [1, 4, 6] {
                for merge in [FirMerge::Exact, FirMerge::Merged] {
                    let mut chain = FirChain::new(3, frames, &filters, keep, merge).unwrap();
                    let whole = pushed(&mut chain, &input, frames);
                    let layout = FirChainLayout::new(frames, &filters, keep, merge).unwrap();
                    let kept = layout.output_frames();
                    for wanted in [
                        0..1,
                        0..kept,
                        kept - 1..kept,
                        kept / 2..kept / 2 + 1,
                        kept / 3..2 * kept / 3,
                        kept / 7..kept / 7 + 300,
                    ] {
                        for outputs in [wanted.clone(), layout.whole_outputs(wanted.clone())] {
                            assert!(
                                outputs.start <= wanted.start && wanted.end <= outputs.end,
                                "{name} {keep} {merge:?} {wanted:?} {outputs:?}"
                            );
                            let reads = layout.source_samples(outputs.clone());
                            let piece: Vec<f64> = (0..3)
                                .flat_map(|channel| {
                                    input.channel(channel)[reads.clone()].iter().copied()
                                })
                                .collect();
                            let piece = Planar::new(&piece, 3).unwrap();
                            let got = layout
                                .compute_range(outputs.clone(), piece, reads.start, &cancel)
                                .unwrap();
                            for (channel, row) in whole.iter().enumerate() {
                                assert!(
                                    got.channel(channel)
                                        .iter()
                                        .zip(&row[outputs.clone()])
                                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                                    "{name} {keep} {merge:?} {outputs:?} {channel}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The merged chain stays within the bound: `input` less the constant, filtered,
    /// plus the constant times the gain. The filters run in turn agree with it, except
    /// a low-pass followed by a zero-gain high-pass.
    #[test]
    fn a_large_constant_leaves_the_merged_chain_within_the_bound() {
        let frames = 40_000;
        for offset in [0.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e9] {
            let samples: Vec<f64> = (0..3)
                .flat_map(|seed| signal(frames, seed, offset))
                .collect();
            let less: Vec<f64> = samples.iter().map(|value| value - offset).collect();
            let input = Planar::new(&samples, 3).unwrap();
            let lowered = Planar::new(&less, 3).unwrap();
            // A high-pass filter of zero gain, on either side of a low-pass filter.
            let zero_gain = {
                let mut high = filter(
                    crate::FirBand::Highpass { cutoff_hz: 3.0 },
                    301,
                    PhaseMode::Zero,
                    FirPadding::ReflectLimited,
                );
                let mean = high.taps.iter().sum::<f64>() / high.taps.len() as f64;
                high.taps.iter_mut().for_each(|tap| *tap -= mean);
                high
            };
            let low = filter(
                crate::FirBand::Lowpass { cutoff_hz: 40.0 },
                51,
                PhaseMode::Zero,
                FirPadding::ReflectLimited,
            );
            let mut all = cases();
            all.push((vec![zero_gain.clone(), low.clone()], "zero gain, then low"));
            all.push((vec![low, zero_gain], "low, then zero gain"));
            for (filters, name) in all {
                let gain: f64 = filters
                    .iter()
                    .map(|filter| {
                        FirPlan::new(frames, &filter.taps, filter.phase, filter.padding)
                            .unwrap()
                            .gain
                    })
                    .product();
                for keep in [1, 4] {
                    let turn = in_turn(input, &filters, keep);
                    let truth: Vec<Vec<f64>> = in_turn(lowered, &filters, keep)
                        .into_iter()
                        .map(|row| row.iter().map(|value| value + offset * gain).collect())
                        .collect();
                    let mut chain =
                        FirChain::new(3, frames, &filters, keep, FirMerge::Merged).unwrap();
                    let merged = pushed(&mut chain, &input, frames);
                    let edge = frames / 8 / keep;
                    let worst = |left: &[Vec<f64>], right: &[Vec<f64>]| {
                        left.iter()
                            .zip(right)
                            .flat_map(|(a, b)| {
                                a[edge..a.len() - edge].iter().zip(&b[edge..b.len() - edge])
                            })
                            .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
                    };
                    let scale = truth
                        .iter()
                        .flat_map(|row| &row[edge..row.len() - edge])
                        .fold(0.0_f64, |most, value| most.max(value.abs()));
                    let merged_error = worst(&merged, &truth);
                    let whole_scale = turn
                        .iter()
                        .flatten()
                        .fold(0.0_f64, |most, value| most.max(value.abs()));
                    let whole_difference = merged
                        .iter()
                        .zip(&turn)
                        .flat_map(|(a, b)| a.iter().zip(b))
                        .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));
                    assert!(
                        merged_error <= 1e-12 * scale,
                        "offset {offset:e}, {name}, keep {keep}: {:e}",
                        merged_error / scale
                    );
                    assert!(
                        name == "low, then zero gain" || whole_difference <= 1e-12 * whole_scale,
                        "offset {offset:e}, {name}, keep {keep}: {:e}",
                        whole_difference / whole_scale
                    );
                }
            }
        }
    }

    #[test]
    fn a_long_chain_merges_and_a_short_one_runs_in_turn() {
        let cases = cases();
        let filters = &cases[1].0;
        let chain = FirChain::new(1, 40_000, filters, 1, FirMerge::Merged).unwrap();
        assert!(chain.is_merged());
        let chain = FirChain::new(1, 400, filters, 1, FirMerge::Merged).unwrap();
        assert!(!chain.is_merged());
        // One filter that keeps every sample has nothing to merge.
        let chain = FirChain::new(1, 40_000, &cases[0].0, 1, FirMerge::Merged).unwrap();
        assert!(!chain.is_merged());
        let chain = FirChain::new(1, 40_000, &cases[0].0, 4, FirMerge::Merged).unwrap();
        assert!(chain.is_merged());
    }

    /// A NaN spreads through every transform, so a block that reads one fails.
    #[test]
    fn a_nan_in_the_input_is_an_error() {
        let mut samples = signal(5000, 0, 0.0);
        samples[2500] = f64::NAN;
        let cases = cases();
        for merge in [FirMerge::Merged, FirMerge::Exact] {
            let mut chain = FirChain::new(1, 5000, &cases[1].0, 4, merge).unwrap();
            let mut output = Vec::new();
            let result = chain.push_into(
                Planar::new(&samples, 1).unwrap(),
                &mut output,
                &AtomicBool::new(false),
            );
            assert!(result.is_err(), "{merge:?}");
        }
    }

    #[test]
    fn no_more_samples_than_the_segment_holds() {
        let samples = signal(50, 0, 0.0);
        let cases = cases();
        let mut chain = FirChain::new(1, 40, &cases[0].0, 1, FirMerge::Exact).unwrap();
        let result = chain.push_into(
            Planar::new(&samples, 1).unwrap(),
            &mut Vec::new(),
            &AtomicBool::new(false),
        );
        assert!(matches!(result, Err(DspError::Invalid(_))));
    }
}
