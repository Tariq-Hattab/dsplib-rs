// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Worker pools, limits on the worker count, and parallel loops over channels and
//! sample ranges.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::DspError;
use crate::execution::placement::Placement;

/// The largest worker count of this process, set once by [`set_worker_ceiling`].
static CEILING: OnceLock<usize> = OnceLock::new();

/// Returns the value that [`set_worker_ceiling`] set, else `usize::MAX`.
fn worker_ceiling() -> usize {
    CEILING.get().copied().unwrap_or(usize::MAX)
}

/// Caps the workers of every parallel operation in this process at `workers`.
///
/// Set it before the first parallel call. The first value set stays. A
/// [`WorkerPool`] with a stated size ignores the cap.
///
/// # Errors
///
/// Returns the value already set when a ceiling exists.
pub fn set_worker_ceiling(workers: std::num::NonZeroUsize) -> Result<(), usize> {
    CEILING.set(workers.get()).map_err(|_| worker_ceiling())
}

/// Applies the item count and worker ceiling, with a minimum of one.
fn resolve_workers(requested: usize, items: usize, ceiling: usize) -> usize {
    requested.min(items).min(ceiling).max(1)
}

/// Bounds `requested` by `items` and the process ceiling, with at least one worker.
/// For IIR batches, `BatchPlan::workers` reports the planned count.
#[must_use]
pub fn resolved_workers(requested: usize, items: usize) -> usize {
    resolve_workers(requested, items, worker_ceiling())
}

/// Returns the number of workers that one job can use on this machine.
///
/// This is the processor count of [`Placement::current`], at most the value of
/// [`set_worker_ceiling`].
#[must_use]
pub fn machine_workers() -> usize {
    Placement::current().processors().min(worker_ceiling())
}

/// A pool of worker threads on the processors of [`Placement::current`].
#[derive(Debug, Clone)]
pub struct WorkerPool(Arc<rayon::ThreadPool>);

impl WorkerPool {
    /// Starts a pool of `workers` threads. Zero selects one thread.
    /// `None` selects [`machine_workers`] threads.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Kernel`] when the system cannot start the threads.
    pub fn new(workers: Option<usize>) -> Result<Self, DspError> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers.unwrap_or_else(machine_workers).max(1))
            .thread_name(|index| format!("dsplib-worker-{index}"))
            .start_handler(|index| Placement::current().pin_current_thread(index))
            .build()
            .map(|pool| Self(Arc::new(pool)))
            .map_err(|error| DspError::Kernel(format!("worker pool failed: {error}")))
    }

    /// Runs `job` and the parallel work it starts on this pool.
    ///
    /// The limit that [`with_stage_limit`] set on the calling thread also holds in
    /// `job`.
    pub fn install<R, F>(&self, job: F) -> R
    where
        R: Send,
        F: FnOnce() -> R + Send,
    {
        self.0.install(carry_limit(job))
    }

    /// Sends the parallel work that this thread starts to this pool, until the guard drops.
    ///
    /// The thread itself stays outside the pool. Its waits on a file or a pipe do not block a
    /// worker.
    #[must_use = "the thread leaves the pool when the guard drops"]
    pub fn entered(&self) -> EnteredPool {
        EnteredPool(ENTERED_POOL.with_borrow_mut(|held| held.replace(self.clone())))
    }
}

thread_local! {
    /// The pool [`WorkerPool::entered`] gave this thread.
    static ENTERED_POOL: RefCell<Option<WorkerPool>> = const { RefCell::new(None) };
}

/// The guard returned by [`WorkerPool::entered`]. Dropping it restores the thread's
/// earlier pool, even after a panic.
#[derive(Debug)]
pub struct EnteredPool(Option<WorkerPool>);

impl Drop for EnteredPool {
    fn drop(&mut self) {
        let held = self.0.take();
        ENTERED_POOL.with_borrow_mut(|entered| *entered = held);
    }
}

/// The largest number of workers for one stage of a job. It can change while the
/// stage runs.
///
/// A limit changes how a stage shares the pool. It never changes a result.
#[derive(Debug, Clone)]
pub struct StageLimit(Arc<AtomicUsize>);

impl StageLimit {
    /// Creates a limit of `workers`, at least one.
    #[must_use]
    pub fn new(workers: usize) -> Self {
        Self(Arc::new(AtomicUsize::new(workers.max(1))))
    }

    /// Returns the current limit.
    #[must_use]
    pub fn workers(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }

    /// Replaces the limit with `workers`, at least one. Parallel runs that start
    /// later follow it.
    pub fn set(&self, workers: usize) {
        self.0.store(workers.max(1), Ordering::Relaxed);
    }
}

thread_local! {
    /// The limit of the stage this thread runs.
    static STAGE_LIMIT: RefCell<Option<StageLimit>> = const { RefCell::new(None) };
    /// Worker count for the current part of a parallel job. Zero indicates no active part.
    static PIECE_WORKERS: Cell<usize> = const { Cell::new(0) };
}

/// Puts back what this thread held, also when a job panics.
struct RestoreLimit {
    limit: Option<Option<StageLimit>>,
    piece: usize,
}

impl Drop for RestoreLimit {
    fn drop(&mut self) {
        if let Some(limit) = self.limit.take() {
            STAGE_LIMIT.with_borrow_mut(|held| *held = limit);
        }
        PIECE_WORKERS.set(self.piece);
    }
}

/// Runs `job` on this thread as a stage under `limit`.
///
/// The limit applies to the parallel operations of this crate. It does not apply to rayon loops in
/// `job` itself. The execution section of `docs/methods.md` lists the exceptions.
pub fn with_stage_limit<R>(limit: &StageLimit, job: impl FnOnce() -> R) -> R {
    let _restore = RestoreLimit {
        limit: Some(STAGE_LIMIT.with_borrow_mut(|held| held.replace(limit.clone()))),
        piece: PIECE_WORKERS.replace(0),
    };
    job()
}

/// Wraps `job` for another thread, where it keeps the limit of this thread.
#[doc(hidden)]
pub fn carry_limit<R>(job: impl FnOnce() -> R) -> impl FnOnce() -> R {
    let limit = STAGE_LIMIT.with_borrow(Clone::clone);
    let piece = PIECE_WORKERS.get();
    move || {
        let _restore = RestoreLimit {
            limit: Some(STAGE_LIMIT.replace(limit)),
            piece: PIECE_WORKERS.replace(piece),
        };
        job()
    }
}

/// Runs `job` on this thread as a parallel piece that holds `workers`.
fn in_piece<R>(workers: usize, job: impl FnOnce() -> R) -> R {
    let _restore = RestoreLimit {
        limit: None,
        piece: PIECE_WORKERS.replace(workers),
    };
    job()
}

/// Returns the workers that a parallel run on this thread can use, or `None` with no
/// limit.
fn workers_here() -> Option<usize> {
    match PIECE_WORKERS.get() {
        0 => STAGE_LIMIT.with_borrow(|limit| limit.as_ref().map(StageLimit::workers)),
        workers => Some(workers),
    }
}

/// Returns the workers for an operation that starts its own threads. This is
/// [`machine_workers`], at most the limit of the current stage.
#[doc(hidden)]
#[must_use]
pub fn stage_workers() -> usize {
    machine_workers().min(workers_here().unwrap_or(usize::MAX))
}

/// Splits `items` for a limit of `workers`. Returns the items per piece and the
/// workers that each piece holds for parallel runs inside it.
fn pieces_of(items: usize, workers: usize) -> (usize, usize) {
    let pieces = workers.clamp(1, items.max(1));
    (items.div_ceil(pieces).max(1), workers / pieces)
}

/// Parallel loops that keep the limit of the stage they run in.
///
/// Without a limit they run as the plain loop. Each item has its own result, so the
/// split cannot change it.
#[doc(hidden)]
pub trait StageLimited: IndexedParallelIterator {
    /// `try_for_each_init` within the stage's limit.
    fn limited_try_for_each_init<S, E, N, F>(self, init: N, job: F) -> Result<(), E>
    where
        E: Send,
        N: Fn() -> S + Sync + Send,
        F: Fn(&mut S, Self::Item) -> Result<(), E> + Sync + Send,
    {
        let Some(workers) = workers_here() else {
            return self.try_for_each_init(init, job);
        };
        let (size, inside) = pieces_of(self.len(), workers);
        self.chunks(size).with_max_len(1).try_for_each(|piece| {
            in_piece(inside, || {
                let mut state = init();
                piece.into_iter().try_for_each(|item| job(&mut state, item))
            })
        })
    }

    /// `try_for_each` within the stage's limit.
    fn limited_try_for_each<E, F>(self, job: F) -> Result<(), E>
    where
        E: Send,
        F: Fn(Self::Item) -> Result<(), E> + Sync + Send,
    {
        self.limited_try_for_each_init(|| (), |(), item| job(item))
    }

    /// `for_each` within the stage's limit.
    fn limited_for_each<F>(self, job: F)
    where
        F: Fn(Self::Item) + Sync + Send,
    {
        let Some(workers) = workers_here() else {
            return self.for_each(job);
        };
        let (size, inside) = pieces_of(self.len(), workers);
        self.chunks(size).with_max_len(1).for_each(|piece| {
            in_piece(inside, || piece.into_iter().for_each(&job));
        });
    }
}

impl<I: IndexedParallelIterator> StageLimited for I {}

/// Runs two jobs in parallel within the stage's limit, as `rayon::join`.
///
/// With one worker left, the jobs run one after the other. A sum over the two jobs
/// rounds the same either way.
#[doc(hidden)]
pub fn limited_join<A, B, RA, RB>(first: A, second: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    match workers_here() {
        None => rayon::join(first, second),
        Some(workers) if workers < 2 => (first(), second()),
        Some(workers) => rayon::join(
            || in_piece(workers / 2, first),
            || in_piece(workers - workers / 2, second),
        ),
    }
}

/// Runs `job` on chunks of `chunk_frames` samples in the caller's pool. Zero selects one
/// sample per chunk. The last chunk can be shorter.
///
/// `job` takes the first sample index and one slice per channel for the same sample range.
///
/// # Errors
///
/// Returns an error of `job`, or [`DspError::Kernel`] when no pool starts.
pub fn each_frame_chunk<E, F>(
    block: &mut crate::PlanarBuf,
    chunk_frames: usize,
    job: F,
) -> Result<(), E>
where
    E: From<DspError> + Send,
    F: Fn(usize, &mut [&mut [f64]]) -> Result<(), E> + Sync,
{
    let chunks = block.frames().div_ceil(chunk_frames.max(1));
    let channels = block.channels();
    let mut parts: Vec<Vec<&mut [f64]>> =
        (0..chunks).map(|_| Vec::with_capacity(channels)).collect();
    for row in block.rows_mut() {
        for (part, values) in parts.iter_mut().zip(row.chunks_mut(chunk_frames.max(1))) {
            part.push(values);
        }
    }
    in_worker_pool(|| {
        parts
            .par_iter_mut()
            .with_max_len(1)
            .enumerate()
            .limited_try_for_each(|(index, part)| job(index * chunk_frames.max(1), part))
    })?
}

/// Copies every `factor`-th sample of each channel, from `offset` on, into `output`.
///
/// `output` holds one channel after the other and keeps its allocation. The function
/// returns the samples per channel.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `factor` is zero or [`DspError::Kernel`] when no pool starts.
pub fn keep_samples(
    input: crate::Planar<'_>,
    (factor, offset): (usize, usize),
    output: &mut Vec<f64>,
) -> Result<usize, DspError> {
    if factor == 0 {
        return Err(crate::invalid("the sampling factor must be positive"));
    }
    let frames = input.frames();
    let kept = frames.saturating_sub(offset).div_ceil(factor);
    sized_for_writes(output, input.channels() * kept);
    if kept == 0 {
        return Ok(0);
    }
    in_worker_pool(|| {
        output
            .par_chunks_exact_mut(kept)
            .enumerate()
            .limited_for_each(|(channel, row)| {
                let values = input.channel(channel)[offset..].iter().step_by(factor);
                for (slot, value) in row.iter_mut().zip(values) {
                    *slot = *value;
                }
            });
    })?;
    Ok(kept)
}

/// Returns the target number of bytes of sample data per job.
///
/// The default is half the second-level cache of one core, or 128 KiB when the system does not
/// report the cache. [`set_job_bytes`] replaces it.
#[must_use]
pub fn job_bytes() -> usize {
    match JOB_BYTES.load(Ordering::Relaxed) {
        0 => Placement::second_level_cache_bytes().unwrap_or(1 << 18) / 2,
        set => set,
    }
}

/// Sets the size that [`job_bytes`] returns. Zero restores the default from the processor cache.
///
/// The size decides how methods divide their work. That changes only the rounding of sums over
/// blocks.
pub fn set_job_bytes(bytes: usize) {
    JOB_BYTES.store(bytes, Ordering::Relaxed);
}

static JOB_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Returns the samples per channel in one job over `channels` channels, at least 64.
///
/// Below 64, the overhead of each matrix kernel call dominates.
#[must_use]
pub fn job_frames(channels: usize) -> usize {
    (job_bytes() / size_of::<f64>() / channels.max(1)).max(64)
}

/// Runs `leaf` on up to `piece` items at a time and merges in order. Zero selects one item.
///
/// The work runs on the caller's pool. The split depends only on `range` and `piece`, so the
/// rounding of a sum does not depend on the worker count.
///
/// # Errors
///
/// Returns [`DspError::Kernel`] when no pool starts.
pub fn split_reduce<T, L, M>(
    range: std::ops::Range<usize>,
    piece: usize,
    leaf: L,
    merge: M,
) -> Result<T, DspError>
where
    T: Send,
    L: Fn(std::ops::Range<usize>) -> T + Sync,
    M: Fn(T, T) -> T + Sync,
{
    fn split<T, L, M>(range: std::ops::Range<usize>, piece: usize, leaf: &L, merge: &M) -> T
    where
        T: Send,
        L: Fn(std::ops::Range<usize>) -> T + Sync,
        M: Fn(T, T) -> T + Sync,
    {
        if range.len() <= piece {
            return leaf(range);
        }
        let middle = range.start + range.len().div_ceil(piece).div_ceil(2) * piece;
        let (left, right) = limited_join(
            || split(range.start..middle, piece, leaf, merge),
            || split(middle..range.end, piece, leaf, merge),
        );
        merge(left, right)
    }
    in_worker_pool(|| split(range, piece.max(1), &leaf, &merge))
}

/// Runs `job` on the caller's pool.
///
/// The caller's pool is the one the thread already runs on, else the one it entered
/// with [`WorkerPool::entered`], else a pool that the whole process shares.
///
/// # Errors
///
/// Returns [`DspError::Kernel`] when no pool starts.
pub fn in_worker_pool<R, F>(job: F) -> Result<R, DspError>
where
    R: Send,
    F: FnOnce() -> R + Send,
{
    if rayon::current_thread_index().is_some() {
        return Ok(job());
    }
    if let Some(pool) = ENTERED_POOL.with_borrow(Clone::clone) {
        return Ok(pool.install(job));
    }
    static SHARED: OnceLock<Result<WorkerPool, String>> = OnceLock::new();
    SHARED
        .get_or_init(|| WorkerPool::new(None).map_err(|error| error.to_string()))
        .as_ref()
        .map(|pool| pool.install(job))
        .map_err(|error| DspError::Kernel(error.clone()))
}

/// Makes `values` `length` long for a computation that then writes every value.
///
/// The vector keeps its memory when that is large enough. New memory comes zeroed
/// from the system, so the workers that write its pages touch them first.
pub fn sized_for_writes(values: &mut Vec<f64>, length: usize) {
    if values.capacity() >= length {
        values.resize(length, 0.0);
    } else {
        *values = vec![0.0; length];
    }
}

/// Copies `input` into a block in the memory of `spare`. One job copies one
/// channel, on the caller's pool.
///
/// # Errors
///
/// Returns [`DspError::Kernel`] when no pool starts, and the errors of
/// [`PlanarBuf::new`](crate::PlanarBuf::new).
pub fn copy_block(
    input: crate::Planar<'_>,
    mut spare: Vec<f64>,
) -> Result<crate::PlanarBuf, DspError> {
    let rows: Vec<&[f64]> = input.rows().collect();
    copy_rows_into(&rows, input.frames(), &mut spare)?;
    crate::PlanarBuf::new(spare, input.channels())
}

/// Copies `rows`, each `frames` long, one after the other into `samples`.
///
/// Keeps the allocation when it fits. One job copies one row on the caller's pool.
///
/// # Errors
///
/// A row of the wrong length or a size overflow leaves `samples` unchanged.
/// If the pool fails to start, returns [`DspError::Kernel`] after resizing `samples`.
pub fn copy_rows_into(
    rows: &[&[f64]],
    frames: usize,
    samples: &mut Vec<f64>,
) -> Result<(), DspError> {
    let length = rows
        .len()
        .checked_mul(frames)
        .ok_or_else(|| crate::invalid("the sample count overflows"))?;
    crate::execution::bytes(length, size_of::<f64>())?;
    if rows.iter().any(|row| row.len() != frames) {
        return Err(crate::invalid(
            "each row must hold the given number of frames",
        ));
    }
    sized_for_writes(samples, length);
    if frames == 0 {
        return Ok(());
    }
    let streaming = streams_past_caches(samples.len());
    in_worker_pool(|| {
        samples
            .par_chunks_exact_mut(frames)
            .with_max_len(1)
            .zip(rows.par_iter())
            .limited_for_each(|(target, row)| copy_samples(target, row, streaming));
    })
}

/// Returns whether `samples` values are larger than the second-level caches of all
/// [`machine_workers`]. The `streaming` stores of [`copy_samples`] suit such a copy.
#[must_use]
pub fn streams_past_caches(samples: usize) -> bool {
    samples.saturating_mul(size_of::<f64>())
        > job_bytes()
            .saturating_mul(2)
            .saturating_mul(machine_workers())
}

/// Copies `source` into `target`.
///
/// With `streaming`, the stores bypass the caches on x86-64. This suits a copy larger than the
/// caches. It is slower when the target is read soon after.
///
/// # Panics
///
/// Panics when the two lengths differ.
pub fn copy_samples(target: &mut [f64], source: &[f64], streaming: bool) {
    assert_eq!(target.len(), source.len(), "a copy needs equal lengths");
    #[cfg(target_arch = "x86_64")]
    {
        if streaming && is_x86_feature_detected!("avx") {
            // SAFETY: the run-time check above found AVX.
            return unsafe { stream_copy_avx(target, source) };
        }
        if streaming {
            return stream_copy_sse2(target, source);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = streaming;
    target.copy_from_slice(source);
}

/// Copies with 128-bit streaming stores, which every x86-64 processor has.
#[cfg(target_arch = "x86_64")]
fn stream_copy_sse2(target: &mut [f64], source: &[f64]) {
    use std::arch::x86_64::{_mm_loadu_pd, _mm_sfence, _mm_stream_pd};
    let head = target.as_ptr().align_offset(16).min(target.len());
    let (target_head, target_body) = target.split_at_mut(head);
    let (source_head, source_body) = source.split_at(head);
    target_head.copy_from_slice(source_head);
    let (to, target_tail) = target_body.as_chunks_mut::<2>();
    let (from, source_tail) = source_body.as_chunks::<2>();
    // SAFETY: each pair of chunks holds two values, and every `to` chunk starts on
    // a 16-byte boundary. The fence orders the streamed stores before later reads.
    unsafe {
        for (to, from) in to.iter_mut().zip(from) {
            _mm_stream_pd(to.as_mut_ptr(), _mm_loadu_pd(from.as_ptr()));
        }
        _mm_sfence();
    }
    target_tail.copy_from_slice(source_tail);
}

/// Copies with 256-bit streaming stores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn stream_copy_avx(target: &mut [f64], source: &[f64]) {
    use std::arch::x86_64::{_mm_sfence, _mm256_loadu_pd, _mm256_stream_pd};
    let head = target.as_ptr().align_offset(32).min(target.len());
    let (target_head, target_body) = target.split_at_mut(head);
    let (source_head, source_body) = source.split_at(head);
    target_head.copy_from_slice(source_head);
    let (to, target_tail) = target_body.as_chunks_mut::<4>();
    let (from, source_tail) = source_body.as_chunks::<4>();
    // SAFETY: each pair of chunks holds four values, and every `to` chunk starts on
    // a 32-byte boundary. The fence orders the streamed stores before later reads.
    unsafe {
        for (to, from) in to.iter_mut().zip(from) {
            _mm256_stream_pd(to.as_mut_ptr(), _mm256_loadu_pd(from.as_ptr()));
        }
        _mm_sfence();
    }
    target_tail.copy_from_slice(source_tail);
}

/// Returns whether every value is finite.
///
/// The check reads each block to its end. This suits recordings with finite samples.
#[must_use]
pub fn all_finite(values: &[f64]) -> bool {
    let check = |range: std::ops::Range<usize>| {
        let mut lanes = [0.0; 8];
        let mut parts = values[range].chunks_exact(lanes.len());
        for part in &mut parts {
            for (lane, value) in lanes.iter_mut().zip(part) {
                *lane += value * 0.0;
            }
        }
        for value in parts.remainder() {
            lanes[0] += value * 0.0;
        }
        lanes.iter().sum::<f64>() == 0.0
    };
    let piece = job_bytes() / size_of::<f64>();
    // One piece runs on this thread, without a pool.
    if values.len() <= piece {
        return check(0..values.len());
    }
    split_reduce(0..values.len(), piece, check, |left, right| left && right)
        .unwrap_or_else(|_| values.iter().all(|value| value.is_finite()))
}

/// Runs `job` on each row of `block` with its channel number, on the caller's pool.
///
/// # Errors
///
/// Returns an error of `job`, or [`DspError::Kernel`] when no pool starts.
pub fn each_row<E, F>(block: &mut crate::PlanarBuf, job: F) -> Result<(), E>
where
    E: From<DspError> + Send,
    F: Fn(usize, &mut [f64]) -> Result<(), E> + Sync,
{
    let frames = block.frames().max(1);
    in_worker_pool(|| {
        block
            .samples_mut()
            .par_chunks_mut(frames)
            .with_max_len(1)
            .enumerate()
            .limited_try_for_each(|(channel, row)| job(channel, row))
    })?
}

/// Runs `job` on each of `rows` with its position, on the current rayon pool.
pub fn for_each_mut<F>(rows: &mut [&mut [f64]], job: F)
where
    F: Fn(usize, &mut [f64]) + Sync,
{
    rows.par_iter_mut()
        .with_max_len(1)
        .enumerate()
        .limited_for_each(|(channel, row)| job(channel, row));
}

/// Runs `job` on each item with its position, on the caller's pool.
///
/// # Errors
///
/// Returns an error of `job`, and the errors of [`in_worker_pool`].
pub fn each_item<T, E, F>(items: &mut [T], job: F) -> Result<(), E>
where
    T: Send,
    E: From<DspError> + Send,
    F: Fn(usize, &mut T) -> Result<(), E> + Sync,
{
    in_worker_pool(|| {
        items
            .par_iter_mut()
            .with_max_len(1)
            .enumerate()
            .limited_try_for_each(|(index, item)| job(index, item))
    })?
}

/// Runs `job` on each item and returns the results in the order of `items`, on the
/// caller's pool.
///
/// # Errors
///
/// Returns the first error of `job` by item position, or
/// [`DspError::Kernel`] when a worker thread did not finish.
pub fn map_parallel<I, T, E, F>(items: &[I], job: F) -> Result<Vec<T>, E>
where
    I: Sync,
    T: Send,
    E: From<DspError> + Send,
    F: Fn(&I) -> Result<T, E> + Sync,
{
    let slots: Vec<Mutex<Option<Result<T, E>>>> =
        (0..items.len()).map(|_| Mutex::new(None)).collect();
    in_worker_pool(|| {
        items
            .par_iter()
            .with_max_len(1)
            .zip(&slots)
            .limited_for_each(|(item, slot)| {
                let outcome = job(item);
                if let Ok(mut slot) = slot.lock() {
                    *slot = Some(outcome);
                }
            });
    })?;
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner().ok().flatten().unwrap_or_else(|| {
                Err(DspError::Kernel("a worker thread did not finish".into()).into())
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;
    use crate::SampleBlock;

    #[test]
    fn invalid_row_sizes_leave_the_destination_unchanged() {
        let mut output = vec![42.0];
        for frames in [0, 1, usize::MAX / 2 + 1, usize::MAX / 2] {
            assert!(copy_rows_into(&[&[1.0], &[]], frames, &mut output).is_err());
            assert_eq!(output, [42.0]);
        }
        copy_rows_into(&[&[], &[]], 0, &mut output).unwrap();
        assert!(output.is_empty());
    }

    /// Returns the largest number of jobs that ran at once during `run`.
    fn peak_jobs(run: impl FnOnce(&(dyn Fn() + Sync))) -> usize {
        let (running, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let job = || {
            let now = running.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(2));
            running.fetch_sub(1, Ordering::SeqCst);
        };
        run(&job);
        peak.load(Ordering::SeqCst)
    }

    /// Returns the largest number of jobs that ran at once under a limit of `limit`.
    fn peak_under_limit(limit: usize, run: impl Fn(&(dyn Fn() + Sync)) + Send + Sync) -> usize {
        let pool = WorkerPool::new(Some(8)).expect("a pool");
        peak_jobs(|job| {
            pool.install(|| with_stage_limit(&StageLimit::new(limit), || run(job)));
        })
    }

    /// Runs `job` for each of 64 items in parallel.
    fn loop_over_items(job: &(dyn Fn() + Sync)) {
        let mut items = vec![0_u8; 64];
        each_item(&mut items, |_, _| -> Result<(), DspError> {
            job();
            Ok(())
        })
        .expect("the loop runs");
    }

    #[test]
    fn every_limit_on_worker_count_is_a_ceiling_and_none_of_them_can_raise_it() {
        assert_eq!(resolve_workers(5, 10, usize::MAX), 5, "the caller caps it");
        assert_eq!(resolve_workers(10, 5, usize::MAX), 5, "the segments cap it");
        assert_eq!(resolve_workers(10, 10, 2), 2, "the process ceiling caps it");
        // No ceiling can raise the count above the tightest one.
        assert_eq!(resolve_workers(64, 8, 4), 4);
        assert_eq!(resolve_workers(4, 64, 64), 4);
        // Each ceiling alone can lower the count to one. The count is never zero.
        assert_eq!(resolve_workers(1, 64, 64), 1, "caller");
        assert_eq!(resolve_workers(64, 1, 64), 1, "segments");
        assert_eq!(resolve_workers(64, 64, 1), 1, "ceiling");
        assert_eq!(resolve_workers(0, 0, 0), 1, "never zero");
    }

    #[test]
    fn a_limit_set_outside_a_pool_holds_inside_it() {
        let pool = WorkerPool::new(Some(8)).expect("a pool");
        let limit = StageLimit::new(1);
        let shared = peak_jobs(|job| with_stage_limit(&limit, || loop_over_items(job)));
        assert_eq!(shared, 1, "shared pool");
        let entered = peak_jobs(|job| {
            let _entered = pool.entered();
            with_stage_limit(&limit, || loop_over_items(job));
        });
        assert_eq!(entered, 1, "entered pool");
        let installed = peak_jobs(|job| {
            with_stage_limit(&limit, || pool.install(|| loop_over_items(job)));
        });
        assert_eq!(installed, 1, "installed pool");
        let after = peak_jobs(|job| pool.install(|| loop_over_items(job)));
        assert!(after > 1, "the limit stayed on the pool");
    }

    /// A source that keeps the limit each read runs under.
    struct LimitProbe(Vec<Option<usize>>);

    impl crate::SampleSource for LimitProbe {
        fn read_window(&mut self, window: &crate::SampleWindow) -> crate::Result<SampleBlock> {
            self.0.push(workers_here());
            SampleBlock::new(
                window.channels.clone(),
                window.start_sample,
                window.sample_count,
                vec![0.0; window.channels.len() * window.sample_count],
            )
        }

        fn channel_count(&self) -> usize {
            1
        }

        fn sample_count(&self) -> usize {
            64
        }
    }

    #[test]
    fn span_reader_limits_the_queue_to_the_number_of_spans() {
        let mut source = LimitProbe(Vec::new());
        let mut lengths = Vec::new();
        crate::stream::each_span(&mut source, &[0], &[0..1, 1..3], usize::MAX, |_, block| {
            lengths.push(block.frames());
            Ok::<_, DspError>(block.into_samples())
        })
        .unwrap();
        assert_eq!(lengths, [1, 2]);
    }

    #[test]
    fn a_span_reader_thread_keeps_to_the_limit() {
        let mut source = LimitProbe(Vec::new());
        with_stage_limit(&StageLimit::new(1), || {
            crate::stream::each_span(&mut source, &[0], &[0..32, 32..64], 1, |_, block| {
                Ok::<_, DspError>(block.into_samples())
            })
        })
        .expect("the spans are read");
        assert_eq!(source.0, [Some(1), Some(1)]);
    }

    #[test]
    fn an_operation_with_its_own_threads_keeps_to_the_limit() {
        assert_eq!(with_stage_limit(&StageLimit::new(1), stage_workers), 1);
        assert_eq!(stage_workers(), machine_workers());
    }

    #[test]
    fn a_limit_caps_the_workers_of_a_loop_and_of_a_split() {
        for limit in [1, 2, 3, 5] {
            let looped = peak_under_limit(limit, |job| {
                let mut items = vec![0_u8; 64];
                each_item(&mut items, |_, _| -> Result<(), DspError> {
                    job();
                    Ok(())
                })
                .expect("the loop runs");
            });
            assert!(looped <= limit, "loop: {looped} at a limit of {limit}");
            let split = peak_under_limit(limit, |job| {
                split_reduce(0..64, 1, |_| job(), |(), ()| ()).expect("the split runs");
            });
            assert!(split <= limit, "split: {split} at a limit of {limit}");
        }
    }

    #[test]
    fn a_nested_loop_shares_the_limit_of_the_loop_around_it() {
        let peak = peak_under_limit(4, |job| {
            let mut outer = vec![0_u8; 2];
            each_item(&mut outer, |_, _| -> Result<(), DspError> {
                let mut inner = vec![0_u8; 32];
                each_item(&mut inner, |_, _| -> Result<(), DspError> {
                    job();
                    Ok(())
                })
            })
            .expect("the loops run");
        });
        assert!(peak <= 4, "{peak} at a limit of 4");
    }

    #[test]
    fn a_limit_reaches_more_than_one_worker() {
        let peak = peak_under_limit(3, |job| {
            let mut items = vec![0_u8; 64];
            each_item(&mut items, |_, _| -> Result<(), DspError> {
                job();
                Ok(())
            })
            .expect("the loop runs");
        });
        assert!(peak > 1, "the loop stayed on one worker");
    }

    #[test]
    fn a_thread_that_entered_a_pool_runs_its_parallel_work_there() {
        let pool = WorkerPool::new(Some(3)).expect("a pool");
        std::thread::spawn(move || {
            let inside = {
                let _entered = pool.entered();
                in_worker_pool(rayon::current_num_threads).expect("the pool runs")
            };
            assert_eq!(inside, 3);
            let after = in_worker_pool(rayon::current_num_threads).expect("the shared pool runs");
            assert_eq!(after, machine_workers().max(1));
        })
        .join()
        .expect("the thread ends");
    }

    /// Streamed copies handle every start alignment and length.
    #[test]
    fn a_streamed_copy_equals_its_source() {
        let source: Vec<f64> = (0..300).map(|index| f64::from(index) * 0.5 - 7.0).collect();
        for start in 0..5 {
            for length in [0, 1, 2, 3, 4, 5, 7, 8, 9, 31, 64, 257] {
                let mut target = vec![f64::NAN; 300];
                copy_samples(
                    &mut target[start..start + length],
                    &source[start..start + length],
                    true,
                );
                assert_eq!(target[start..start + length], source[start..start + length]);
                assert!(target[..start].iter().all(|value| value.is_nan()));
                assert!(target[start + length..].iter().all(|value| value.is_nan()));
            }
        }
    }

    #[test]
    fn a_split_gives_the_same_sum_with_and_without_a_limit() {
        let values: Vec<f64> = (0..4096)
            .map(|index| 0.1 * f64::from(index).sin())
            .collect();
        let sum = || {
            split_reduce(
                0..values.len(),
                37,
                |range| values[range].iter().sum::<f64>(),
                |a, b| a + b,
            )
            .expect("the split runs")
        };
        let pool = WorkerPool::new(Some(4)).expect("a pool");
        let free = pool.install(sum);
        for limit in [1, 2, 3] {
            let limited = pool.install(|| with_stage_limit(&StageLimit::new(limit), sum));
            assert_eq!(limited.to_bits(), free.to_bits());
        }
    }
}
