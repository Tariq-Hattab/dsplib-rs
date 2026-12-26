// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Executors of a continuous wavelet transform (CWT) plan. They return a dense result or
//! stream rows to a sink.

use std::sync::atomic::AtomicBool;

use crate::coefficients::{validate_block, validate_input};
use crate::cwt::plan::CwtWorker;
use crate::pool::{WorkerStates, channel_workers};
use crate::{CwtPlan, Planar, Result, TimeFrequencyResult, TimeFrequencySink};
use dsplib_core::execution::cancelled;
use dsplib_core::invalid;

/// An executor that transforms one channel at a time and streams its rows to a sink.
pub struct CwtStreamExecutor<'a> {
    pub(super) plan: &'a CwtPlan,
    pub(super) state: CwtWorker,
}

impl CwtStreamExecutor<'_> {
    /// Writes the CWT of planar `input` to `sink` row by row, then
    /// finishes the sink.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`](crate::DspError::Cancelled) when `cancel` is set. Returns
    /// [`DspError::Invalid`](crate::DspError::Invalid) when `input` does not have the
    /// plan's shape. Returns [`DspError::NonFinite`](crate::DspError::NonFinite) for a NaN or
    /// infinity in the input, padded signal or coefficients. Also returns errors from `sink`
    /// and the wavelet response.
    pub fn transform_to(
        &mut self,
        input: Planar<'_>,
        sink: &mut dyn TimeFrequencySink,
        cancel: &AtomicBool,
    ) -> Result<()> {
        cancelled(cancel)?;
        let input = validate_block(input, self.plan.channels, self.plan.samples)?;
        sink.begin(&self.plan.metadata())?;
        for (channel, signal) in input.chunks_exact(self.plan.samples).enumerate() {
            self.plan
                .channel_rows(signal, &mut self.state, cancel, |frequency, values| {
                    sink.write_row(channel, frequency, 0, values)
                })?;
        }
        cancelled(cancel)?;
        sink.finish()
    }

    /// Reads one whole channel at a time from `source`, so one channel of input
    /// is in memory. Each transform covers the whole segment of its channel.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the channel or sample count of
    /// `source` differs from the plan. Returns the error of `source` when a
    /// read from it fails. Otherwise returns the errors of
    /// [`CwtStreamExecutor::transform_to`].
    pub fn transform_source_to(
        &mut self,
        source: &mut dyn dsplib_core::stream::SampleSource,
        sink: &mut dyn TimeFrequencySink,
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
        for channel in 0..self.plan.channels {
            cancelled(cancel)?;
            let block = read_window_aligned(
                source,
                &SampleWindow {
                    channels: vec![channel],
                    start_sample: 0,
                    sample_count: self.plan.samples,
                },
            )?;
            validate_input(&block.samples, 1, self.plan.samples)?;
            self.plan.channel_rows(
                &block.samples,
                &mut self.state,
                cancel,
                |frequency, values| sink.write_row(channel, frequency, 0, values),
            )?;
        }
        cancelled(cancel)?;
        sink.finish()
    }
}

/// An executor that keeps its buffers and its dense result between transforms.
/// Several workers run on a private thread pool.
pub struct CwtExecutor<'a> {
    pub(super) plan: &'a CwtPlan,
    pub(super) states: WorkerStates<CwtWorker>,
    pub(super) result: TimeFrequencyResult,
    pub(super) pool: Option<rayon::ThreadPool>,
}

impl CwtExecutor<'_> {
    /// The number of channel workers.
    pub fn workers(&self) -> usize {
        self.states.len()
    }

    /// Computes the CWT of planar `input` into the executor's own result.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`](crate::DspError::Cancelled) when `cancel` is set. Returns
    /// [`DspError::Invalid`](crate::DspError::Invalid) when `input` does not have the
    /// plan's shape. Returns [`DspError::NonFinite`](crate::DspError::NonFinite) for a NaN or
    /// infinity in the input, padded signal or coefficients. A worker panic returns
    /// [`DspError::WorkerPanicked`](crate::DspError::WorkerPanicked). Also returns errors from
    /// the wavelet response.
    pub fn transform(
        &mut self,
        input: Planar<'_>,
        cancel: &AtomicBool,
    ) -> Result<&TimeFrequencyResult> {
        cancelled(cancel)?;
        let input = validate_block(input, self.plan.channels, self.plan.samples)?;
        self.run(input, cancel)?;
        Ok(&self.result)
    }

    pub(super) fn run(&mut self, input: &[f64], cancel: &AtomicBool) -> Result<()> {
        let plan = self.plan;
        let stride = plan.options.frequencies_hz.len() * plan.samples;
        channel_workers(
            &mut self.states,
            &mut self.result.coefficients,
            stride,
            self.pool.as_ref(),
            |start, output, state| {
                for (offset, channel_output) in output.chunks_exact_mut(stride).enumerate() {
                    let channel = start + offset;
                    plan.channel(
                        &input[channel * plan.samples..(channel + 1) * plan.samples],
                        channel_output,
                        state,
                        cancel,
                    )?;
                }
                Ok(())
            },
        )
    }
}
