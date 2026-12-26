// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Per-worker scratch states, private worker pools and the channel scheduler
//! of the time-frequency executors.

use crate::{DspError, Result};
use dsplib_core::execution::check_array_bytes;
use dsplib_core::execution::placement::Placement;

pub(crate) enum WorkerStates<W> {
    Single(W),
    Parallel {
        states: Vec<W>,
        results: Vec<Result<()>>,
    },
}

impl<W> WorkerStates<W> {
    pub(crate) fn new(count: usize, limit: u64, mut make: impl FnMut() -> W) -> Result<Self> {
        if count == 1 {
            return Ok(Self::Single(make()));
        }
        check_array_bytes(
            count,
            std::mem::size_of::<W>(),
            limit,
            "time-frequency worker states",
        )?;
        check_array_bytes(
            count,
            std::mem::size_of::<Result<()>>(),
            limit,
            "time-frequency worker results",
        )?;
        Ok(Self::Parallel {
            states: (0..count).map(|_| make()).collect(),
            results: (0..count).map(|_| Ok(())).collect(),
        })
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Parallel { states, .. } => states.len(),
        }
    }
}

pub(crate) fn worker_pool(workers: usize, stack_bytes: usize) -> Result<Option<rayon::ThreadPool>> {
    if workers == 1 {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .stack_size(stack_bytes)
        .thread_name(|index| format!("dsplib-tf-{index}"))
        .start_handler(|index| Placement::current().pin_current_thread(index))
        .build()
        .map(Some)
        .map_err(|error| DspError::Kernel(format!("time-frequency worker pool failed: {error}")))
}

/// Splits planar outputs into one slice per worker and runs `apply` on each.
///
/// Each worker keeps its own scratch state. All tasks finish before the function
/// returns, also after an error.
pub(crate) fn channel_workers<W: Send, T: Send>(
    states: &mut WorkerStates<W>,
    coefficients: &mut [T],
    stride: usize,
    pool: Option<&rayon::ThreadPool>,
    apply: impl Fn(usize, &mut [T], &mut W) -> Result<()> + Sync,
) -> Result<()> {
    let (states, results) = match states {
        WorkerStates::Single(state) => return apply(0, coefficients, state),
        WorkerStates::Parallel { states, results } => (states, results),
    };
    let pool = pool.expect("an executor with several workers has a pool");
    let channels = coefficients.len() / stride;
    let workers = states.len();
    // A panic or a cancellation can leave the working buffers partly written. The
    // caller gets an error, and the next call computes every channel again.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.in_place_scope(|scope| {
            let mut remaining = coefficients;
            let mut start = 0;
            let apply = &apply;
            for (index, (state, result)) in states.iter_mut().zip(results.iter_mut()).enumerate() {
                let count = channels / workers + usize::from(index < channels % workers);
                let (output, rest) = remaining.split_at_mut(count * stride);
                remaining = rest;
                let channel_start = start;
                start += count;
                scope.spawn(move |_| {
                    *result = apply(channel_start, output, state);
                });
            }
        })
    }))
    .map_err(|_| DspError::WorkerPanicked)?;
    let mut result = Ok(());
    for slot in results {
        let peer = std::mem::replace(slot, Ok(()));
        if result.is_ok() {
            result = peer;
        }
    }
    result
}
