// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The order of uploads, transforms and downloads that both GPU backends follow.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;

use crate::coefficients::{validate_block, validate_input};
use crate::cwt::gpu::geometry::{GpuBatch, GpuGeometry};
use crate::cwt::gpu::statistics::GpuCwtStatistics;
use crate::{CwtPlan, DspError, Planar, Result, TimeFrequencySink};
use dsplib_core::execution::cancelled;
use dsplib_core::invalid;
use dsplib_core::stream::{SampleSource, SampleWindow, read_window_aligned};

pub(crate) trait GpuDriver {
    fn begin(&mut self) -> Result<()>;
    fn channels(&mut self, input: &[f64]) -> Result<()>;
    fn responses(&mut self, first: usize, count: usize) -> Result<()>;
    fn enqueue(&mut self, slot: usize, batch: GpuBatch, window: usize) -> Result<()>;
    fn consume(
        &mut self,
        slot: usize,
        batch: GpuBatch,
        sink: &mut dyn TimeFrequencySink,
        cancel: &AtomicBool,
    ) -> Result<()>;
    fn drain(&self) -> Result<()>;
    fn statistics(&mut self) -> &mut GpuCwtStatistics;
}
pub(crate) enum GpuInput<'a> {
    Samples(Planar<'a>),
    Source(&'a mut dyn SampleSource),
    Prepared,
}
pub(crate) fn run<D: GpuDriver>(
    driver: &mut D,
    plan: &CwtPlan,
    geometry: GpuGeometry,
    mut input: GpuInput<'_>,
    sink: &mut dyn TimeFrequencySink,
    cancel: &AtomicBool,
) -> Result<()> {
    let result: Result<()> = (|| {
        driver.begin()?;
        cancelled(cancel)?;
        match &input {
            GpuInput::Samples(data) => {
                validate_block(*data, plan.channels, plan.samples)?;
            }
            GpuInput::Source(source)
                if source.channel_count() != plan.channels
                    || source.sample_count() != plan.samples =>
            {
                return Err(invalid(
                    "the source and the CWT plan differ in channels or samples",
                ));
            }
            GpuInput::Prepared if plan.channels > geometry.channels => {
                return Err(invalid("a prepared input must fit in one channel batch"));
            }
            _ => {}
        }
        sink.begin(&plan.metadata())?;
        let mut pending = VecDeque::with_capacity(geometry.slots);
        let mut sequence = 0usize;
        for channel in (0..plan.channels).step_by(geometry.channels) {
            cancelled(cancel)?;
            let count = geometry.channels.min(plan.channels - channel);
            let data = match &mut input {
                GpuInput::Samples(data) => Some(Cow::Borrowed(
                    &data.samples()[channel * plan.samples..(channel + count) * plan.samples],
                )),
                GpuInput::Source(source) => Some(Cow::Owned(
                    read_window_aligned(
                        *source,
                        &SampleWindow {
                            channels: (channel..channel + count).collect(),
                            start_sample: 0,
                            sample_count: plan.samples,
                        },
                    )?
                    .samples,
                )),
                GpuInput::Prepared => None,
            };
            if let Some(data) = data {
                validate_input(&data, count, plan.samples)?;
                driver.channels(&data)?;
            }
            driver.statistics().channel_batches += 1;
            for window in (0..plan.options.frequencies_hz.len()).step_by(geometry.resident) {
                let end = (window + geometry.resident).min(plan.options.frequencies_hz.len());
                driver.responses(window, end - window)?;
                for frequency in (window..end).step_by(geometry.scales) {
                    cancelled(cancel)?;
                    if pending.len() == geometry.slots {
                        let (slot, batch) = pending
                            .pop_front()
                            .ok_or_else(|| invalid("GPU ring is empty"))?;
                        driver.consume(slot, batch, sink, cancel)?;
                    }
                    let slot = sequence % geometry.slots;
                    sequence = sequence
                        .checked_add(1)
                        .ok_or_else(|| invalid("GPU batch sequence overflow"))?;
                    let batch = GpuBatch {
                        channel,
                        channels: count,
                        frequency,
                        frequencies: geometry.scales.min(end - frequency),
                    };
                    driver.enqueue(slot, batch, window)?;
                    pending.push_back((slot, batch));
                    let statistics = driver.statistics();
                    statistics.fft_batches += 1;
                    statistics.peak_in_flight_batches =
                        statistics.peak_in_flight_batches.max(pending.len());
                }
            }
        }
        while let Some((slot, batch)) = pending.pop_front() {
            driver.consume(slot, batch, sink, cancel)?;
        }
        Ok(())
    })();
    let drained = driver.drain();
    match (result, drained) {
        (Err(error), Err(drain)) => {
            return Err(DspError::Kernel(format!(
                "{error}. The wait for the GPU also failed: {drain}"
            )));
        }
        (Err(error), _) | (_, Err(error)) => return Err(error),
        _ => {}
    }
    cancelled(cancel)?;
    sink.finish()
}
