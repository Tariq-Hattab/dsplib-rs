// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Streams the rows of a continuous wavelet transform (CWT) from a private worker pool.
//! Each worker holds at most one channel. An in-memory sink takes whole channels, and
//! other sinks take single rows.

use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

use crate::coefficients::{validate_block, validate_input};
use crate::cwt::plan::CwtWorker;
use crate::pool::{WorkerStates, channel_workers, worker_pool};
use crate::sink::memory::initialize_coefficients;
use crate::{CwtPlan, DspError, Planar, Result, TimeFrequencyExecution, TimeFrequencySink};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;

struct SinkState<'a> {
    sink: &'a mut (dyn TimeFrequencySink + Send),
    error: Option<DspError>,
}

/// An executor that streams rows to a sink from several channel workers on a private
/// thread pool. [`CwtPlan::parallel_stream_executor`] builds it.
pub struct CwtParallelStreamExecutor<'a> {
    plan: &'a CwtPlan,
    states: WorkerStates<CwtWorker>,
    pool: Option<rayon::ThreadPool>,
    channels: Vec<usize>,
}

impl<'a> CwtParallelStreamExecutor<'a> {
    pub(crate) fn new(
        plan: &'a CwtPlan,
        execution: &TimeFrequencyExecution,
        buffer_limit: u64,
    ) -> Result<Self> {
        let workers = execution.resolve(plan.channels)?;
        check_array_bytes(
            plan.channels,
            std::mem::size_of::<usize>(),
            buffer_limit,
            "stream channel descriptors",
        )?;
        let samples = workers
            .checked_mul(plan.samples)
            .ok_or_else(|| invalid("stream source batch overflows"))?;
        check_array_bytes(samples, 8, buffer_limit, "stream source batch")?;
        Ok(Self {
            plan,
            states: WorkerStates::new(workers, buffer_limit, || plan.worker())?,
            pool: worker_pool(workers, execution.worker_stack_bytes)?,
            channels: (0..plan.channels).collect(),
        })
    }
    /// The number of channel workers.
    pub fn workers(&self) -> usize {
        self.states.len()
    }

    fn batch(
        &mut self,
        input: &[f64],
        first: usize,
        count: usize,
        sink: &mut (dyn TimeFrequencySink + Send),
        cancel: &AtomicBool,
    ) -> Result<()> {
        if let Some(memory) = sink.memory_sink() {
            let output = memory.channel_output(first, count, &self.plan.metadata())?;
            let stride = self.plan.options().frequencies_hz.len() * self.plan.samples;
            let plan = self.plan;
            channel_workers(
                &mut self.states,
                output.values,
                stride,
                self.pool.as_ref(),
                |start, coefficients, worker| {
                    for (offset, channel_output) in
                        coefficients.chunks_exact_mut(stride).enumerate()
                    {
                        let channel = start + offset;
                        plan.channel_rows(
                            &input[channel * plan.samples..(channel + 1) * plan.samples],
                            worker,
                            cancel,
                            |frequency, values| {
                                let start = frequency * plan.samples;
                                initialize_coefficients(
                                    &mut channel_output[start..start + plan.samples],
                                    values,
                                )
                            },
                        )?;
                    }
                    Ok(())
                },
            )?;
            cancelled(cancel)?;
            // SAFETY: the sink has the plan's geometry. `channel_workers` covers every
            // channel once. `channel_rows` fills each with finite values or returns an error.
            unsafe { output.commit() };
            return Ok(());
        }
        let state = Mutex::new(SinkState { sink, error: None });
        let plan = self.plan;
        let result = channel_workers(
            &mut self.states,
            &mut self.channels[first..first + count],
            1,
            self.pool.as_ref(),
            |_, channels, worker| {
                for &channel in channels.iter() {
                    cancelled(cancel)?;
                    let start = (channel - first) * plan.samples;
                    plan.channel_rows(
                        &input[start..start + plan.samples],
                        worker,
                        cancel,
                        |frequency, values| {
                            let mut state = state.lock().map_err(|_| DspError::WorkerPanicked)?;
                            if state.error.is_some() {
                                return Err(DspError::Cancelled);
                            }
                            if let Err(error) = state.sink.write_row(channel, frequency, 0, values)
                            {
                                state.error = Some(error);
                                return Err(DspError::Cancelled);
                            }
                            Ok(())
                        },
                    )?;
                }
                Ok(())
            },
        );
        let state = state.into_inner().map_err(|_| DspError::WorkerPanicked)?;
        if let Some(error) = state.error {
            return Err(error);
        }
        result
    }

    /// Writes the CWT of planar `input` to `sink`, then finishes the
    /// sink.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set. Returns
    /// [`DspError::Invalid`] when `input` does not have the
    /// plan's shape, or when an in-memory sink has metadata other than the plan's or
    /// already holds the channels. Returns [`DspError::NonFinite`] when
    /// `input` or a coefficient is not finite. Returns
    /// [`DspError::WorkerPanicked`] when a worker panics. Returns the
    /// errors of `sink`.
    pub fn transform_to(
        &mut self,
        input: Planar<'_>,
        sink: &mut (dyn TimeFrequencySink + Send),
        cancel: &AtomicBool,
    ) -> Result<()> {
        cancelled(cancel)?;
        let input = validate_block(input, self.plan.channels, self.plan.samples)?;
        sink.begin(&self.plan.metadata())?;
        self.batch(input, 0, self.plan.channels, sink, cancel)?;
        cancelled(cancel)?;
        sink.finish()
    }

    /// Like [`CwtParallelStreamExecutor::transform_to`], reading one batch of
    /// `workers` whole channels at a time from `source`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the channel or sample count of
    /// `source` differs from the plan. Returns the error of `source` when a
    /// read from it fails. Otherwise returns the errors of
    /// [`CwtParallelStreamExecutor::transform_to`].
    pub fn transform_source_to(
        &mut self,
        source: &mut dyn dsplib_core::stream::SampleSource,
        sink: &mut (dyn TimeFrequencySink + Send),
        cancel: &AtomicBool,
    ) -> Result<()> {
        use dsplib_core::stream::{SampleWindow, read_window_aligned};
        cancelled(cancel)?;
        if source.channel_count() != self.plan.channels
            || source.sample_count() != self.plan.samples
        {
            return Err(invalid(
                "the source and the CWT plan differ in channels or samples",
            ));
        }
        sink.begin(&self.plan.metadata())?;
        let workers = self.workers();
        for first in (0..self.plan.channels).step_by(workers) {
            cancelled(cancel)?;
            let count = workers.min(self.plan.channels - first);
            let block = read_window_aligned(
                source,
                &SampleWindow {
                    channels: self.channels[first..first + count].to_vec(),
                    start_sample: 0,
                    sample_count: self.plan.samples,
                },
            )?;
            validate_input(&block.samples, count, self.plan.samples)?;
            self.batch(&block.samples, first, count, sink, cancel)?;
        }
        cancelled(cancel)?;
        sink.finish()
    }
}
