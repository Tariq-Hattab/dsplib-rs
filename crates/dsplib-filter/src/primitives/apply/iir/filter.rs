// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Filters whole segments with a cascade of second-order sections (SOS).
//!
//! One to eight segments with the same start, length and storage form a bundle and run
//! in one cascade, one segment per lane. Each result excludes its padding.

use std::ops::Range;
use std::sync::atomic::AtomicBool;

use crate::detrend::{Detrend, Fit, Trend};
use crate::primitives::apply::iir::gustafsson;
use crate::primitives::apply::iir::kernel::{Cascade, Start};
use crate::primitives::apply::iir::plan::checked_block_values;
use crate::primitives::apply::iir::storage::{LaneStore, StoredSamples, export_le};
use crate::primitives::apply::lanes::{MAX_LANES, interleave, lane_width};
use crate::primitives::transients::padding::linear_ramp;
use crate::{
    ContinuousSegment, Direction, DspError, ExecutionOptions, FilterPlan, FilterSpec,
    InitialConditions, Padding, Result, StoragePolicy, detrend,
};
use dsplib_core::execution::cancelled as checkpoint;
use dsplib_core::stream::{SampleSource, SampleWindow, read_window_aligned_into};
use dsplib_stats::descriptive::median;

/// One filtered segment, with the plan and the filter that produced it.
///
/// Sample zero is the segment's first sample, at `plan.segment.start_sample` of
/// the channel. Dropping the value releases its memory or its temporary file.
#[derive(Debug)]
pub struct FilteredSegment {
    output: StoredSamples,
    /// The validated plan the segment was filtered with.
    pub plan: FilterPlan,
    /// The filter specification that was applied.
    pub filter: FilterSpec,
    #[doc(hidden)]
    pub max_block_bytes: u64,
}

impl FilteredSegment {
    /// Opens the filtered samples as a [`SampleSource`] with one channel.
    ///
    /// Several readers may be open at once, and none blocks another. Opening a
    /// result held in memory copies no samples.
    pub fn open_source(&self) -> Box<dyn SampleSource + '_> {
        self.output.open_source(self.max_block_bytes)
    }

    /// Writes the samples as little-endian `f64`, in blocks of `block_samples`.
    ///
    /// The caller flushes the writer. One block holds at most the
    /// `max_block_bytes` the segment was filtered with.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `block_samples` is zero, or when
    /// one export block is larger than the `max_block_bytes` the segment was
    /// filtered with. Returns [`DspError::Io`] when reading a disk result or
    /// writing to `writer` fails.
    pub fn write_f64_le<W: std::io::Write>(
        &self,
        writer: &mut W,
        block_samples: usize,
    ) -> Result<()> {
        if block_samples == 0 {
            return Err(DspError::Invalid(
                "export block size must be positive".into(),
            ));
        }
        export_le(&self.output, writer, block_samples, self.max_block_bytes)
    }

    /// Fills the buffer `into` with filtered samples beginning at `start`.
    pub(crate) fn read_into(&self, start: usize, into: &mut [f64]) -> Result<()> {
        self.output.read_into(start, into, &mut Vec::new())
    }
}

/// One request and read buffer for all blocks, so the block loop allocates nothing.
pub(super) struct Reader {
    window: SampleWindow,
    start_sample: usize,
    samples: Vec<f64>,
}

impl Reader {
    pub(super) fn new(channels: Vec<usize>, start_sample: usize) -> Self {
        Self {
            window: SampleWindow {
                channels,
                start_sample,
                sample_count: 0,
            },
            start_sample,
            samples: Vec::new(),
        }
    }

    fn lanes(&self) -> usize {
        self.window.channels.len()
    }

    /// Reads `count` samples from segment offset `offset` and interleaves them.
    fn read<S: SampleSource + ?Sized>(
        &mut self,
        source: &mut S,
        offset: usize,
        count: usize,
        target: &mut [f64],
    ) -> Result<()> {
        let lanes = self.lanes();
        let target = &mut target[..count * lanes];
        let start = self.start_sample + offset;
        // Channels held in memory are interleaved straight from the source.
        let mut rows: [&[f64]; MAX_LANES] = [&[]; MAX_LANES];
        for (&channel, row) in self.window.channels.iter().zip(&mut rows) {
            let Some(values) = source
                .channel_in_memory(channel)
                .and_then(|all| all.get(start..start + count))
            else {
                return self.read_window(source, start, count, target);
            };
            *row = values;
        }
        interleave(&rows[..lanes], 0, target);
        Ok(())
    }

    fn read_window<S: SampleSource + ?Sized>(
        &mut self,
        source: &mut S,
        start: usize,
        count: usize,
        target: &mut [f64],
    ) -> Result<()> {
        let lanes = self.lanes();
        self.window.start_sample = start;
        self.window.sample_count = count;
        read_window_aligned_into(source, &self.window, &mut self.samples)?;
        if self.samples.len() != count * lanes {
            return Err(DspError::Invalid(
                "source returned a different window shape".into(),
            ));
        }
        // Convert the separate channel rows to one interleaved block.
        let mut rows: [&[f64]; MAX_LANES] = [&[]; MAX_LANES];
        for (row, values) in rows.iter_mut().zip(self.samples.chunks_exact(count)) {
            *row = values;
        }
        interleave(&rows[..lanes], 0, target);
        Ok(())
    }
}

/// Reverses time without changing the order of channels within each sample.
fn reverse_positions(block: &mut [f64], lanes: usize) {
    let positions = block.len() / lanes;
    for index in 0..positions / 2 {
        let (head, tail) = block.split_at_mut((positions - 1 - index) * lanes);
        head[index * lanes..index * lanes + lanes].swap_with_slice(&mut tail[..lanes]);
    }
}

/// Returns blocks of at most `block` positions between the first and the last
/// boundary, in pass order. No block crosses a boundary.
pub(super) fn blocks(boundaries: &[usize], block: usize, reverse: bool) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    if reverse {
        for pair in boundaries.windows(2).rev() {
            let mut end = pair[1];
            while end > pair[0] {
                let start = end.saturating_sub(block).max(pair[0]);
                ranges.push(start..end);
                end = start;
            }
        }
    } else {
        for pair in boundaries.windows(2) {
            let mut start = pair[0];
            while start < pair[1] {
                let end = (start + block).min(pair[1]);
                ranges.push(start..end);
                start = end;
            }
        }
    }
    ranges
}

/// The padded, detrended input of one bundle, produced one block at a time.
pub(super) struct PaddedInput {
    pub(super) reader: Reader,
    pub(super) trends: Vec<Trend>,
    pub(super) first: Vec<f64>,
    pub(super) last: Vec<f64>,
    pub(super) padding: Padding,
    pub(super) pad: usize,
    pub(super) count: usize,
    /// Samples of reflection or repetition at each end. Zeros fill the rest.
    pub(super) reach: usize,
    /// Each lane's mean, median, minimum or maximum, for those paddings.
    pub(super) levels: Vec<f64>,
}

impl PaddedInput {
    /// Returns the ends of the regions: leading zeros, head extension, data,
    /// tail extension and trailing zeros.
    pub(super) fn boundaries(&self) -> [usize; 6] {
        let data_end = self.pad + self.count;
        [
            0,
            self.pad - self.reach,
            self.pad,
            data_end,
            data_end + self.reach,
            data_end + self.pad,
        ]
    }

    /// Fills `block` with the padded positions from `position` on, all in one
    /// region.
    pub(super) fn fill<S: SampleSource + ?Sized>(
        &mut self,
        source: &mut S,
        position: usize,
        block: &mut [f64],
    ) -> Result<()> {
        let lanes = self.first.len();
        let take = block.len() / lanes;
        let data_end = self.pad + self.count;
        let head = position < self.pad;
        let tail = position >= data_end;
        let zeros = position < self.pad - self.reach || position >= data_end + self.reach;
        if zeros {
            block.fill(0.0);
            return Ok(());
        }
        if !head && !tail {
            let offset = position - self.pad;
            self.reader.read(source, offset, take, block)?;
            detrend::remove(block, lanes, &self.trends, offset);
            return Ok(());
        }
        let endpoint = if head { &self.first } else { &self.last };
        match self.padding {
            Padding::Constant
            | Padding::Mean
            | Padding::Median
            | Padding::Minimum
            | Padding::Maximum => {
                let level = if matches!(self.padding, Padding::Constant) {
                    endpoint
                } else {
                    &self.levels
                };
                for slot in block.chunks_exact_mut(lanes) {
                    slot.copy_from_slice(level);
                }
                return Ok(());
            }
            Padding::Zeros => {
                block.fill(0.0);
                return Ok(());
            }
            Padding::LinearRamp => {
                for (index, slot) in block.chunks_exact_mut(lanes).enumerate() {
                    let at = position + index;
                    // The ramp is counted from the far end of the pad.
                    let from_far_end = if head {
                        at
                    } else {
                        data_end + self.pad - 1 - at
                    };
                    for (value, anchor) in slot.iter_mut().zip(endpoint) {
                        *value = linear_ramp(*anchor, self.pad, from_far_end);
                    }
                }
                return Ok(());
            }
            Padding::Wrap => {
                let offset = if head {
                    self.count - self.pad + position
                } else {
                    position - data_end
                };
                self.reader.read(source, offset, take, block)?;
                detrend::remove(block, lanes, &self.trends, offset);
                return Ok(());
            }
            Padding::Odd | Padding::Even | Padding::ReflectLimited | Padding::Symmetric => {}
        }
        // Position `i` of the head mirrors data sample `pad - i`, and position
        // `data_end + j` mirrors `count - 2 - j`. The run from `offset` is read
        // forward and reversed. Symmetric reflection starts one sample nearer.
        let nearer = usize::from(matches!(self.padding, Padding::Symmetric));
        let offset = if head {
            self.pad - position - take + 1 - nearer
        } else {
            self.count - 1 - (position - data_end) - take + nearer
        };
        self.reader.read(source, offset, take, block)?;
        detrend::remove(block, lanes, &self.trends, offset);
        reverse_positions(block, lanes);
        if matches!(self.padding, Padding::Odd | Padding::ReflectLimited) {
            for slot in block.chunks_exact_mut(lanes) {
                for (value, anchor) in slot.iter_mut().zip(endpoint) {
                    *value = 2.0 * *anchor - *value;
                }
            }
        }
        Ok(())
    }
}

/// What the passes of one bundle share.
struct Bundle<'a> {
    input: PaddedInput,
    cascade: Cascade,
    scratch: Vec<f64>,
    block: usize,
    cancel: &'a AtomicBool,
}

impl Bundle<'_> {
    /// Filters the padded input into `store`: one pass, or two in opposite
    /// directions. A pass skips the padding that cannot reach the samples.
    fn run<S: SampleSource + ?Sized>(
        &mut self,
        source: &mut S,
        store: &mut LaneStore,
        reverse_first: bool,
        two_pass: bool,
        start: Start<'_>,
    ) -> Result<()> {
        let lanes = self.cascade.lanes();
        let pad = self.input.pad;
        let data_end = pad + self.input.count;
        let extended = data_end + pad;
        let mut boundaries = self.input.boundaries();
        if !two_pass {
            // One pass reads only the padding on its starting side.
            if reverse_first {
                boundaries[..3].fill(pad);
            } else {
                boundaries[3..].fill(data_end);
            }
        }
        self.cascade.begin(start)?;
        for range in blocks(&boundaries, self.block, reverse_first) {
            checkpoint(self.cancel)?;
            let block = &mut self.scratch[..range.len() * lanes];
            self.input.fill(source, range.start, block)?;
            self.cascade.process(block, reverse_first)?;
            store.scatter(range.start, block)?;
        }
        if !two_pass {
            return Ok(());
        }
        // The second pass ends at the samples: the padding past them is unused.
        let span = if reverse_first {
            [0, data_end]
        } else {
            [pad, extended]
        };
        self.cascade.begin(start)?;
        for range in blocks(&span, self.block, !reverse_first) {
            checkpoint(self.cancel)?;
            let block = &mut self.scratch[..range.len() * lanes];
            store.gather(range.start, block)?;
            self.cascade.process(block, !reverse_first)?;
            store.scatter(range.start, block)?;
        }
        Ok(())
    }
}

/// Replaces each lane's samples in `store` with the mean of the two results.
fn average_into(
    store: &mut LaneStore,
    other: &mut LaneStore,
    lanes: usize,
    samples: Range<usize>,
    block: usize,
    cancel: &AtomicBool,
) -> Result<()> {
    let mut mine = vec![0.0; block.min(samples.len())];
    let mut theirs = vec![0.0; mine.len()];
    for lane in 0..lanes {
        for range in blocks(&[samples.start, samples.end], block, false) {
            checkpoint(cancel)?;
            let take = range.len();
            store.read(lane, range.start, &mut mine[..take])?;
            other.read(lane, range.start, &mut theirs[..take])?;
            for (value, other) in mine[..take].iter_mut().zip(&theirs[..take]) {
                *value = (*value + *other) / 2.0;
            }
            store.write(lane, range.start, &mine[..take])?;
        }
    }
    Ok(())
}

/// Computes each lane's mean, median, minimum or maximum over the detrended
/// segment, in the same order of arithmetic as [`pad_into`](crate::pad_into).
fn segment_levels<S: SampleSource + ?Sized>(
    reader: &mut Reader,
    source: &mut S,
    trends: &[Trend],
    padding: Padding,
    (lanes, count, block): (usize, usize, usize),
    cancel: &AtomicBool,
) -> Result<Vec<f64>> {
    let mut window = vec![0.0; block.min(count) * lanes];
    let mut kept: Vec<Vec<f64>> = vec![Vec::new(); lanes];
    let mut levels = match padding {
        Padding::Minimum => vec![f64::INFINITY; lanes],
        Padding::Maximum => vec![f64::NEG_INFINITY; lanes],
        _ => vec![0.0; lanes],
    };
    let mut start = 0;
    while start < count {
        checkpoint(cancel)?;
        let take = (window.len() / lanes).min(count - start);
        let values = &mut window[..take * lanes];
        reader.read(source, start, take, values)?;
        detrend::remove(values, lanes, trends, start);
        for slot in values.chunks_exact(lanes) {
            for (lane, &value) in slot.iter().enumerate() {
                match padding {
                    Padding::Median => kept[lane].push(value),
                    Padding::Minimum => levels[lane] = levels[lane].min(value),
                    Padding::Maximum => levels[lane] = levels[lane].max(value),
                    _ => levels[lane] += value,
                }
            }
        }
        start += take;
    }
    Ok(match padding {
        Padding::Median => kept.iter_mut().map(|values| median(values)).collect(),
        Padding::Mean => levels.iter().map(|sum| sum / count as f64).collect(),
        _ => levels,
    })
}

/// Filters one continuous segment with second-order sections.
///
/// `spec` sets the sections, the padding, the initial conditions and the
/// direction. Scratch files are removed on error or cancellation.
///
/// # Errors
///
/// Returns the errors of [`FilterPlan::new`]. Also returns:
///
/// * [`DspError::Invalid`] when the source returns a window of another shape,
///   when a linear detrend gets fewer than two samples, or when a
///   storage length overflows.
/// * The error of `source` when it rejects a read.
/// * [`DspError::Io`] when a scratch file cannot be created, read or written.
/// * [`DspError::Kernel`] when the Gustafsson least-squares solve fails.
/// * [`DspError::NonFinite`] when the steady state, a sample, the filter
///   state, the output, the trend fit or the Gustafsson states are NaN or
///   infinite.
/// * [`DspError::Cancelled`] when `cancel` is set at a checkpoint.
pub fn filter_segment<S: SampleSource + ?Sized>(
    source: &mut S,
    segment: ContinuousSegment,
    spec: &FilterSpec,
    options: &ExecutionOptions,
    cancel: &AtomicBool,
) -> Result<FilteredSegment> {
    let plan = FilterPlan::new(source, segment, spec, options)?;
    let mut results = filter_bundle(source, std::slice::from_ref(&plan), spec, options, cancel)?;
    results
        .pop()
        .ok_or_else(|| DspError::Invalid("bundle produced no result".into()))
}

/// Filters a bundle of one to eight segments that share geometry and storage.
///
/// Members share `start_sample`, `sample_count`, block size and storage policy.
/// [`crate::BatchPlan`] groups them. A mismatch returns [`DspError::Invalid`].
pub(crate) fn filter_bundle<S: SampleSource + ?Sized>(
    source: &mut S,
    plans: &[FilterPlan],
    spec: &FilterSpec,
    options: &ExecutionOptions,
    cancel: &AtomicBool,
) -> Result<Vec<FilteredSegment>> {
    let lead = plans
        .first()
        .ok_or_else(|| DspError::Invalid("empty bundle".into()))?;
    let lanes = plans.len();
    if lanes > MAX_LANES || !lanes.is_power_of_two() {
        return Err(DspError::Invalid(
            "bundle width must be a power of two within the supported lane count".into(),
        ));
    }
    if plans.iter().any(|plan| {
        plan.segment.start_sample != lead.segment.start_sample
            || plan.segment.sample_count != lead.segment.sample_count
            || plan.storage != lead.storage
            || plan.extended_samples != lead.extended_samples
            || plan.block_samples != lead.block_samples
    }) {
        return Err(DspError::Invalid(
            "a bundle must share geometry and storage across its segments".into(),
        ));
    }

    lead.validate_blocks(lanes, spec, options)?;
    checkpoint(cancel)?;
    let segment = lead.segment;
    let count = segment.sample_count;
    let pad = spec.pad_samples;
    let extended = lead.extended_samples;
    let block_positions = lead.block_samples;
    let block_values = checked_block_values(
        block_positions,
        lanes,
        options.max_block_bytes,
        "processing block",
    )?;
    let channels: Vec<usize> = plans.iter().map(|plan| plan.segment.channel).collect();

    let cascade = Cascade::new(&spec.sections, lanes)?;
    let mut reader = Reader::new(channels, segment.start_sample);

    // Fit the trend over the unpadded segment first, so the extension uses
    // detrended samples. This reads the segment once more.
    let trends = if spec.detrend == Detrend::None {
        vec![Trend::IDENTITY; lanes]
    } else {
        let mut fit = Fit::new(spec.detrend, lanes, count)?;
        let mut window = vec![0.0; block_positions.min(count) * lanes];
        let mut start = 0;
        while start < count {
            checkpoint(cancel)?;
            let take = (window.len() / lanes).min(count - start);
            reader.read(source, start, take, &mut window[..take * lanes])?;
            fit.observe(&window[..take * lanes], start);
            start += take;
        }
        fit.finish(count)?
    };

    // The endpoints that the odd, limited, constant and ramp extensions use.
    let mut first = vec![0.0; lanes];
    let mut last = vec![0.0; lanes];
    reader.read(source, 0, 1, &mut first)?;
    reader.read(source, count - 1, 1, &mut last)?;
    detrend::remove(&mut first, lanes, &trends, 0);
    detrend::remove(&mut last, lanes, &trends, count - 1);

    let reach = match spec.padding {
        Padding::ReflectLimited => pad.min(count - 1),
        _ => pad,
    };
    let levels = if pad > 0
        && matches!(
            spec.padding,
            Padding::Mean | Padding::Median | Padding::Minimum | Padding::Maximum
        ) {
        segment_levels(
            &mut reader,
            source,
            &trends,
            spec.padding,
            (lanes, count, block_positions),
            cancel,
        )?
    } else {
        Vec::new()
    };
    let mut bundle = Bundle {
        input: PaddedInput {
            reader,
            trends,
            first,
            last,
            padding: spec.padding,
            pad,
            count,
            reach,
            levels,
        },
        cascade,
        scratch: vec![0.0; block_values],
        block: block_positions,
        cancel,
    };
    let resident = lead.storage == StoragePolicy::Memory;
    let new_store = || LaneStore::new(lanes, extended, resident, &options.scratch_directory);
    let start = match spec.initial_conditions {
        InitialConditions::SteadyState => Start::SteadyState,
        _ => Start::Rest,
    };
    let mut store = new_store()?;
    match spec.direction {
        Direction::Forward => bundle.run(source, &mut store, false, false, start)?,
        Direction::Reverse => bundle.run(source, &mut store, true, false, start)?,
        Direction::BackwardForward => bundle.run(source, &mut store, true, true, start)?,
        Direction::ForwardBackward => bundle.run(source, &mut store, false, true, start)?,
        Direction::AverageOfBothOrders => {
            bundle.run(source, &mut store, false, true, start)?;
            let mut other = new_store()?;
            bundle.run(source, &mut other, true, true, start)?;
            average_into(
                &mut store,
                &mut other,
                lanes,
                pad..pad + count,
                block_positions,
                cancel,
            )?;
        }
    }
    if let InitialConditions::Gustafsson { impulse_samples } = spec.initial_conditions {
        // `store` holds forward-backward from rest. The method also needs
        // backward-forward from rest, and then corrects `store`.
        let mut other = new_store()?;
        bundle.run(source, &mut other, true, true, Start::Rest)?;
        gustafsson::correct(
            &spec.sections,
            &mut store,
            &mut other,
            lanes,
            count,
            impulse_samples,
            cancel,
        )?;
    }

    checkpoint(cancel)?;
    // Release the cascade workspace before the results are finished.
    drop(bundle);
    store
        .finish(pad, count)?
        .into_iter()
        .zip(plans)
        .map(|(output, plan)| {
            Ok(FilteredSegment {
                output,
                plan: plan.clone(),
                filter: spec.clone(),
                max_block_bytes: options.max_block_bytes,
            })
        })
        .collect()
}

/// Splits segment indices into bundles that share geometry and storage.
///
/// Bundle sizes are powers of two, and every lane holds a segment. Members keep
/// request order, and bundles are ordered by their first member.
pub(crate) fn plan_bundles(plans: &[FilterPlan], max_lanes: Option<usize>) -> Vec<Vec<usize>> {
    let mut groups: Vec<(Key, Vec<usize>)> = Vec::new();
    for (index, plan) in plans.iter().enumerate() {
        let key = Key::of(plan);
        match groups.iter_mut().find(|(existing, _)| *existing == key) {
            Some((_, members)) => members.push(index),
            None => groups.push((key, vec![index])),
        }
    }
    let mut bundles: Vec<Vec<usize>> = Vec::new();
    for (_, members) in groups {
        let mut rest = members.as_slice();
        while !rest.is_empty() {
            let width = lane_width(rest.len(), max_lanes);
            let (head, tail) = rest.split_at(width);
            bundles.push(head.to_vec());
            rest = tail;
        }
    }
    bundles.sort_by_key(|bundle| bundle[0]);
    bundles
}

#[derive(PartialEq, Eq)]
struct Key {
    start_sample: usize,
    sample_count: usize,
    extended_samples: usize,
    block_samples: usize,
    storage: StoragePolicy,
}

impl Key {
    fn of(plan: &FilterPlan) -> Self {
        Self {
            start_sample: plan.segment.start_sample,
            sample_count: plan.segment.sample_count,
            extended_samples: plan.extended_samples,
            block_samples: plan.block_samples,
            storage: plan.storage,
        }
    }
}

#[cfg(test)]
mod tests {
    //! Tests of the padding and of the bundles. The test
    //! `crates/dsplib/tests/recording_filter_vs_scipy.rs` compares the filtered output
    //! with SciPy on a recording.

    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::primitives::design::iir::iir_design::{Band, Family, IirDesign};
    use crate::{PlanarBuf, StoragePolicy};

    const RATE: f64 = 500.0;
    const SAMPLES: usize = 3000;

    /// A drifting, oscillating planar block.
    fn channels(count: usize) -> Vec<f64> {
        let mut data = Vec::with_capacity(count * SAMPLES);
        for channel in 0..count {
            let drift = 0.004 * (channel as f64 + 1.0);
            let offset = 15.0 - 4.0 * channel as f64;
            for index in 0..SAMPLES {
                let time = index as f64;
                data.push(
                    offset
                        + drift * time
                        + 30.0 * (time * 0.07 + channel as f64).sin()
                        + 4.0 * (time * 0.9).cos(),
                );
            }
        }
        data
    }

    fn source(count: usize, data: Vec<f64>) -> PlanarBuf {
        PlanarBuf::new(data, count).unwrap()
    }

    fn bandpass() -> Vec<[f64; 6]> {
        IirDesign {
            family: Family::Butterworth,
            band: Band::Bandpass {
                low_hz: 1.0,
                high_hz: 40.0,
            },
            order: 4,
        }
        .sections(RATE)
        .unwrap()
    }

    fn options(block_samples: usize) -> ExecutionOptions {
        ExecutionOptions {
            storage: StoragePolicy::Memory,
            block_samples,
            max_sections: 32,
            max_block_bytes: 64 << 20,
            scratch_directory: std::env::temp_dir(),
            max_lanes: None,
        }
    }

    /// Filtering with each padding is bit-identical to padding with `pad_into`
    /// and then filtering without padding.
    #[test]
    fn every_padding_equals_padding_the_samples_then_filtering() {
        let cancel = AtomicBool::new(false);
        let modes = [
            (Padding::Odd, crate::PadMode::Reflect),
            (Padding::Even, crate::PadMode::ReflectEven),
            (Padding::Constant, crate::PadMode::Edge),
            (Padding::ReflectLimited, crate::PadMode::ReflectLimited),
            (Padding::Symmetric, crate::PadMode::Symmetric),
            (Padding::Zeros, crate::PadMode::Zeros),
            (Padding::LinearRamp, crate::PadMode::LinearRamp),
            (Padding::Wrap, crate::PadMode::Wrap),
            (Padding::Mean, crate::PadMode::Mean),
            (Padding::Median, crate::PadMode::Median),
            (Padding::Minimum, crate::PadMode::Minimum),
            (Padding::Maximum, crate::PadMode::Maximum),
        ];
        let data = channels(3);
        for (frames, pad) in [(SAMPLES, 40), (41, 40), (SAMPLES, 0)] {
            let rows: Vec<&[f64]> = data
                .as_chunks::<SAMPLES>()
                .0
                .iter()
                .map(|row| &row[..frames])
                .collect();
            let input: Vec<f64> = rows.concat();
            for (padding, mode) in modes {
                let spec = |padding, pad_samples| FilterSpec {
                    sections: bandpass(),
                    padding,
                    pad_samples,
                    detrend: crate::Detrend::None,
                    initial_conditions: crate::InitialConditions::SteadyState,
                    direction: crate::Direction::ForwardBackward,
                };
                let filtered = crate::iir_segment(
                    crate::Planar::new(&input, 3).unwrap(),
                    &spec(padding, pad),
                    &cancel,
                )
                .unwrap();
                let mut padded = Vec::new();
                let mut extended = Vec::new();
                for row in &rows {
                    crate::pad_into(row, pad, pad, mode, &mut padded);
                    extended.extend_from_slice(&padded);
                }
                let expected = crate::iir_segment(
                    crate::Planar::new(&extended, 3).unwrap(),
                    &spec(Padding::Odd, 0),
                    &cancel,
                )
                .unwrap();
                for channel in 0..3 {
                    let want = &expected.channel(channel)[pad..pad + frames];
                    assert!(
                        filtered.channel(channel) == want,
                        "{padding:?} over {frames} samples, pad {pad}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_bundle_with_mismatched_members_is_rejected() {
        let spec = FilterSpec {
            sections: bandpass(),
            padding: Padding::Odd,
            pad_samples: 10,
            detrend: crate::Detrend::None,
            initial_conditions: crate::InitialConditions::SteadyState,
            direction: crate::Direction::ForwardBackward,
        };
        let mut origin = source(2, channels(2));
        let execution = options(64);
        let first = FilterPlan::new(
            &origin,
            ContinuousSegment {
                channel: 0,
                start_sample: 0,
                sample_count: SAMPLES,
            },
            &spec,
            &execution,
        )
        .unwrap();
        let second = FilterPlan::new(
            &origin,
            ContinuousSegment {
                channel: 1,
                start_sample: 0,
                sample_count: SAMPLES - 1,
            },
            &spec,
            &execution,
        )
        .unwrap();
        assert!(matches!(
            filter_bundle(
                &mut origin,
                &[first.clone(), second],
                &spec,
                &execution,
                &AtomicBool::new(false)
            ),
            Err(DspError::Invalid(_))
        ));
        assert!(matches!(
            filter_bundle(
                &mut origin,
                &[first.clone(), first.clone(), first],
                &spec,
                &execution,
                &AtomicBool::new(false)
            ),
            Err(DspError::Invalid(_))
        ));
        assert!(matches!(
            filter_bundle(&mut origin, &[], &spec, &execution, &AtomicBool::new(false)),
            Err(DspError::Invalid(_))
        ));
    }

    #[test]
    fn bundles_split_by_geometry_and_by_storage() {
        let spec = FilterSpec {
            sections: bandpass(),
            padding: Padding::Odd,
            pad_samples: 10,
            detrend: crate::Detrend::None,
            initial_conditions: crate::InitialConditions::SteadyState,
            direction: crate::Direction::ForwardBackward,
        };
        let origin = source(6, channels(6));
        let execution = options(64);
        let plan = |channel: usize, count: usize| {
            FilterPlan::new(
                &origin,
                ContinuousSegment {
                    channel,
                    start_sample: 0,
                    sample_count: count,
                },
                &spec,
                &execution,
            )
            .unwrap()
        };
        let mut plans: Vec<FilterPlan> = (0..6).map(|channel| plan(channel, SAMPLES)).collect();
        // The widest bundle depends on the instruction set, so the expected
        // bundles follow the resolved lane width.
        let widest = crate::primitives::apply::lanes::lane_width(6, Some(8));
        let expected: Vec<Vec<usize>> = if widest >= 4 {
            vec![vec![0, 1, 2, 3], vec![4, 5]]
        } else if widest == 2 {
            vec![vec![0, 1], vec![2, 3], vec![4, 5]]
        } else {
            (0..6).map(|index| vec![index]).collect()
        };
        assert_eq!(plan_bundles(&plans, Some(8)), expected);
        // A cap below the processor's lane width applies. A larger one has no effect.
        for cap in [1_usize, 2, 4, 8] {
            for bundle in plan_bundles(&plans, Some(cap)) {
                assert!(
                    bundle.len() <= cap && bundle.len() <= widest,
                    "a cap of {cap} produced a bundle of {}",
                    bundle.len()
                );
            }
        }
        assert_eq!(
            plan_bundles(&plans, Some(1)),
            vec![vec![0], vec![1], vec![2], vec![3], vec![4], vec![5]]
        );
        // Segment 2 has another length and gets its own bundle. The others
        // bundle across it, ordered by their first member.
        plans[2] = plan(2, SAMPLES - 1);
        let split = plan_bundles(&plans, Some(8));
        assert!(
            split.iter().any(|bundle| bundle.as_slice() == [2]),
            "the segment of another length must have its own bundle: {split:?}"
        );
        assert_eq!(
            split.iter().map(Vec::len).sum::<usize>(),
            6,
            "every segment must appear exactly once: {split:?}"
        );
        if widest >= 4 {
            assert_eq!(split, vec![vec![0, 1, 3, 4], vec![2], vec![5]]);
        }
        // A segment stored on disk cannot share a bundle with one in memory.
        plans[2] = plan(2, SAMPLES);
        assert!(
            plans
                .iter()
                .all(|plan| plan.storage == StoragePolicy::Memory)
        );
        plans[1].storage = StoragePolicy::Disk;
        let bundles = plan_bundles(&plans, Some(8));
        assert!(
            bundles
                .iter()
                .all(|bundle| !bundle.contains(&1) || bundle.len() == 1),
            "a segment stored on disk was bundled with segments in memory: {bundles:?}"
        );
    }
}
