// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Infinite impulse response (IIR) filtering of many segments on several
//! worker threads, and of one block in memory.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::primitives::apply::iir::filter::{filter_bundle, plan_bundles};
use crate::{
    ContinuousSegment, DspError, ExecutionOptions, FilterPlan, FilterSpec, FilteredSegment, Planar,
    PlanarBuf, Result, StoragePolicy,
};
use dsplib_core::execution::workers::{StageLimited, in_worker_pool, resolved_workers};
use dsplib_core::invalid;
use dsplib_core::stream::SampleSource;

/// Samples per block of [`iir_segment`].
const SEGMENT_BLOCK_SAMPLES: usize = 1_024;
/// Stack size of each [`iir_segment`] worker, in bytes. It is the standard
/// library's default.
const SEGMENT_STACK_BYTES: usize = 2 << 20;

/// The worker and segment limits of a batch. The byte limit is in
/// [`ExecutionOptions`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BatchOptions {
    /// Stack size of each worker thread, in bytes. A batch with one worker
    /// runs on the calling thread.
    pub worker_stack_bytes: usize,
    /// Sets the maximum number of workers. It must be at least one. The segment count and
    /// [`set_worker_ceiling`](dsplib_core::set_worker_ceiling) can lower this limit.
    pub workers: usize,
    /// The most segments one batch may hold.
    pub max_segments: usize,
}

/// The worker count, the validated segments and their grouping.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct BatchPlan {
    /// The worker count after every ceiling, at least one.
    pub workers: usize,
    /// The number of segments in the request.
    pub segments: usize,
    /// One validated plan per segment, in request order.
    pub segment_plans: Vec<FilterPlan>,
    /// Groups segment indices by start sample, duration, block size and storage. One cascade
    /// processes each group.
    pub bundles: Vec<Vec<usize>>,
}

/// The filtered segments of one [`filter_segments`] call, with the plan that ran.
///
/// [`StoragePolicy`] sets whether the results are in memory or in temporary files.
#[derive(Debug)]
pub struct FilteredBatch {
    /// The plan the batch was filtered with.
    pub plan: BatchPlan,
    /// One result per requested segment, in request order.
    pub segments: Vec<FilteredSegment>,
}

impl BatchPlan {
    /// Validates every segment against `source`, before any worker or scratch file exists.
    ///
    /// Every source that a worker opens later must give the same recording, geometry and
    /// alignment.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `workers` or `worker_stack_bytes`
    /// is zero, or when `segments` is empty or longer than `max_segments`.
    /// Returns the same error when a bundle's blocks are larger than
    /// `max_block_bytes` or their sizes overflow. Returns the errors of
    /// [`FilterPlan::new`] for each segment.
    pub fn new<S: SampleSource + ?Sized>(
        source: &S,
        segments: &[ContinuousSegment],
        spec: &FilterSpec,
        execution: &ExecutionOptions,
        batch: &BatchOptions,
    ) -> Result<Self> {
        if batch.workers == 0
            || batch.worker_stack_bytes == 0
            || segments.is_empty()
            || segments.len() > batch.max_segments
        {
            return Err(invalid(
                "workers and worker_stack_bytes must be positive, and the segment count must be \
                 within max_segments",
            ));
        }
        let workers = resolved_workers(batch.workers, segments.len());
        let mut segment_plans = Vec::with_capacity(segments.len());
        for &segment in segments {
            segment_plans.push(FilterPlan::new(source, segment, spec, execution)?);
        }
        let bundles = plan_bundles(&segment_plans, execution.max_lanes);
        for members in &bundles {
            segment_plans[members[0]].validate_blocks(members.len(), spec, execution)?;
        }
        Ok(Self {
            workers,
            segments: segments.len(),
            segment_plans,
            bundles,
        })
    }
}

/// Filters a list of segments on several threads, each with its own source.
///
/// Each worker opens the recording once. Segments that share geometry and
/// storage run together. Results keep request order. Every block checks `cancel`.
///
/// # Errors
///
/// Returns an error when any worker fails. The call waits for the other workers
/// and drops every temporary output. The errors are:
///
/// * [`DspError::Cancelled`] when `cancel` is set before the start or at a
///   block checkpoint.
/// * The errors of `open_source`, and of [`BatchPlan::new`].
/// * [`DspError::Io`] when a worker thread cannot be spawned.
/// * [`DspError::WorkerPanicked`] when a worker panics.
/// * The errors of [`crate::filter_segment`] for any bundle.
pub fn filter_segments<F>(
    open_source: F,
    segments: &[ContinuousSegment],
    spec: &FilterSpec,
    execution: &ExecutionOptions,
    batch: &BatchOptions,
    cancel: &AtomicBool,
) -> Result<FilteredBatch>
where
    F: Fn() -> Result<Box<dyn SampleSource + Send>> + Sync,
{
    if cancel.load(Ordering::Relaxed) {
        return Err(DspError::Cancelled);
    }
    let source = open_source()?;
    let plan = BatchPlan::new(&*source, segments, spec, execution, batch)?;
    drop(source);
    let segments = run_bundles(
        || open_source().map(|source| source as Box<dyn SampleSource + Send + '_>),
        &plan,
        spec,
        execution,
        batch.worker_stack_bytes,
        cancel,
    )?;
    Ok(FilteredBatch { plan, segments })
}

/// Filters every bundle of `plan` on its workers and returns the results in
/// request order. A plan with one worker runs on the calling thread.
fn run_bundles<'a, F>(
    open_source: F,
    plan: &BatchPlan,
    spec: &FilterSpec,
    execution: &ExecutionOptions,
    stack_bytes: usize,
    cancel: &AtomicBool,
) -> Result<Vec<FilteredSegment>>
where
    F: Fn() -> Result<Box<dyn SampleSource + Send + 'a>> + Sync,
{
    let cursor = AtomicUsize::new(0);
    let work = || -> Result<Vec<(usize, FilteredSegment)>> {
        let mut source = open_source()?;
        let mut done = Vec::new();
        loop {
            let next = cursor.fetch_add(1, Ordering::Relaxed);
            let Some(members) = plan.bundles.get(next) else {
                break;
            };
            let plans: Vec<FilterPlan> = members
                .iter()
                .map(|index| plan.segment_plans[*index].clone())
                .collect();
            let filtered = filter_bundle(&mut *source, &plans, spec, execution, cancel)?;
            done.extend(members.iter().copied().zip(filtered));
        }
        Ok(done)
    };
    let mut output = if plan.workers == 1 {
        work()?
    } else {
        std::thread::scope(|scope| -> Result<Vec<(usize, FilteredSegment)>> {
            let mut handles = Vec::with_capacity(plan.workers);
            for worker in 0..plan.workers {
                handles.push(
                    std::thread::Builder::new()
                        .name(format!("dsp-{worker}"))
                        .stack_size(stack_bytes)
                        .spawn_scoped(scope, work)?,
                );
            }
            let mut output = Vec::with_capacity(plan.segments);
            for handle in handles {
                output.extend(handle.join().map_err(|_| DspError::WorkerPanicked)??);
            }
            Ok(output)
        })?
    };
    output.sort_by_key(|(index, _)| *index);
    Ok(output.into_iter().map(|(_, filtered)| filtered).collect())
}

/// Filters every channel of a block held in memory with one specification.
///
/// Each channel is one [`filter_segments`] segment. The worker count follows
/// [`with_stage_limit`](dsplib_core::with_stage_limit).
///
/// # Examples
///
/// ```
/// use std::sync::atomic::AtomicBool;
/// use dsplib_filter::primitives::design::iir::{Band, Family, IirDesign};
/// use dsplib_filter::{Padding, Planar, iir_segment};
///
/// let spec = IirDesign {
///     family: Family::Butterworth,
///     band: Band::Lowpass { cutoff_hz: 40.0 },
///     order: 4,
/// }
/// .spec(500.0, Padding::Odd, 12)?;
/// let samples: Vec<f64> = (0..1000).map(|index| (index as f64 * 0.3).sin()).collect();
/// let filtered = iir_segment(Planar::new(&samples, 1)?, &spec, &AtomicBool::new(false))?;
/// assert_eq!(filtered.frames(), 1000);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `input` has no channels. Returns the
/// errors of [`BatchPlan::new`] and [`crate::filter_segment`].
pub fn iir_segment(input: Planar<'_>, spec: &FilterSpec, cancel: &AtomicBool) -> Result<PlanarBuf> {
    let frames = input.frames();
    let segments: Vec<ContinuousSegment> = (0..input.channels())
        .map(|channel| ContinuousSegment {
            channel,
            start_sample: 0,
            sample_count: frames,
        })
        .collect();
    let execution = ExecutionOptions {
        storage: StoragePolicy::Memory,
        block_samples: SEGMENT_BLOCK_SAMPLES,
        max_sections: spec.sections.len().max(1),
        max_block_bytes: u64::MAX,
        scratch_directory: PathBuf::new(),
        max_lanes: None,
    };
    let batch = BatchOptions {
        worker_stack_bytes: SEGMENT_STACK_BYTES,
        workers: dsplib_core::execution::workers::stage_workers(),
        max_segments: segments.len(),
    };
    let plan = BatchPlan::new(&input, &segments, spec, &execution, &batch)?;
    let filtered = run_bundles(
        || Ok(Box::new(input) as Box<dyn SampleSource + Send + '_>),
        &plan,
        spec,
        &execution,
        SEGMENT_STACK_BYTES,
        cancel,
    )?;
    // The copy runs on the workers, so they share the cost of the new pages.
    let mut output = vec![0.0; input.samples().len()];
    in_worker_pool(|| {
        output
            .par_chunks_exact_mut(frames)
            .zip(&filtered)
            .limited_try_for_each(|(row, segment)| segment.read_into(0, row))
    })??;
    PlanarBuf::new(output, input.channels())
}
