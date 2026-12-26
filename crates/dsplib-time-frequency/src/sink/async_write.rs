// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Writes tiles on a writer thread while the computation continues.
//! The queue to the writer has a tile limit and a byte limit.

use std::sync::{Arc, Condvar, Mutex, PoisonError, mpsc};
use std::thread;
use std::thread::JoinHandle;

use num_complex::Complex;

use crate::{DspError, Result, TimeFrequencyMetadata, TimeFrequencySink};
use dsplib_core::execution::bytes;
use dsplib_core::invalid;

/// Queue and byte limits of a [`PipelinedTimeFrequencySink`].
#[derive(Debug, Clone, Copy, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TimeFrequencyPipelineLimits {
    /// Set a positive limit on how many tiles may wait in the writer queue.
    pub max_queued_tiles: usize,
    /// Largest total size in bytes of the tile copies that wait for the queue, are queued or
    /// are being written.
    pub max_inflight_bytes: u32,
    /// Largest size in bytes of one tile. Positive and at most
    /// `max_inflight_bytes`.
    pub max_tile_bytes: u32,
}

/// Tracks how many bytes remain for tile copies. Dropping a copy frees its share.
struct Credit {
    available: Mutex<u32>,
    returned: Condvar,
}

/// Bytes taken from a [`Credit`], returned when the tile copy is dropped.
struct Permit {
    credit: Arc<Credit>,
    amount: u32,
}

impl Credit {
    /// Waits until `amount` bytes are free, then takes them.
    fn acquire(credit: &Arc<Self>, amount: u32) -> Permit {
        // The lock guards a plain count that no panic can leave half updated.
        let mut available = credit
            .available
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while *available < amount {
            available = credit
                .returned
                .wait(available)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *available -= amount;
        Permit {
            credit: Arc::clone(credit),
            amount,
        }
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut available = self
            .credit
            .available
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *available += self.amount;
        self.credit.returned.notify_one();
    }
}

enum Message {
    Begin(TimeFrequencyMetadata, mpsc::SyncSender<Result<()>>),
    Tile {
        channel: usize,
        frequency: usize,
        start: usize,
        times: usize,
        values: Box<[Complex<f64>]>,
        _permit: Permit,
    },
    Finish,
}
struct Outcome<S> {
    sink: S,
    error: Option<DspError>,
}

/// Passes tiles to a sink on one writer thread, so the computation continues while
/// storage writes. Call it from a synchronous compute thread. `finish` waits for the
/// writer and returns its error.
pub struct PipelinedTimeFrequencySink<S: TimeFrequencySink + Send + 'static> {
    sender: Option<mpsc::SyncSender<Message>>,
    writer: Option<JoinHandle<Outcome<S>>>,
    outcome: Option<Outcome<S>>,
    credit: Arc<Credit>,
    limits: TimeFrequencyPipelineLimits,
    tile_times: usize,
    begun: bool,
    complete: bool,
}

impl<S: TimeFrequencySink + Send + 'static> PipelinedTimeFrequencySink<S> {
    /// Starts one writer thread that passes tiles to `sink`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `max_queued_tiles` is zero, when
    /// `max_tile_bytes` is zero, when `max_inflight_bytes` is below
    /// `max_tile_bytes`, or when the `tile_times` of `sink` is zero. Returns
    /// [`DspError::Io`] when the system can't start the thread.
    pub fn new(mut sink: S, limits: TimeFrequencyPipelineLimits) -> Result<Self> {
        if limits.max_queued_tiles == 0
            || limits.max_tile_bytes == 0
            || limits.max_inflight_bytes < limits.max_tile_bytes
            || sink.tile_times() == 0
        {
            return Err(invalid(
                "the coefficient pipeline needs positive limits, room for one tile and a sink with a positive tile size",
            ));
        }
        let tile_times = sink.tile_times();
        // Every tile holds at least one coefficient. A larger queue would
        // allocate slots that the byte limit prevents the writer from using.
        let slots = limits.max_inflight_bytes as usize / size_of::<Complex<f64>>();
        let capacity = limits.max_queued_tiles.min(slots);
        bytes(capacity, size_of::<(Message, usize)>())?;
        let (sender, receiver) = mpsc::sync_channel(capacity);
        let writer = thread::Builder::new()
            .name("time-frequency-writer".to_owned())
            .spawn(move || {
                let result = loop {
                    match receiver.recv() {
                        Ok(Message::Begin(metadata, response)) => match sink.begin(&metadata) {
                            Ok(()) => {
                                if response.send(Ok(())).is_err() {
                                    break Err(DspError::Cancelled);
                                }
                            }
                            Err(error) => {
                                // The original error is retained in the outcome.
                                let _ = response.send(Err(invalid(
                                    "the sink failed to begin. The writer holds the original error",
                                )));
                                break Err(error);
                            }
                        },
                        Ok(Message::Tile {
                            channel,
                            frequency,
                            start,
                            times,
                            values,
                            _permit,
                        }) => {
                            if let Err(error) =
                                sink.write_tile(channel, frequency, start, times, &values)
                            {
                                break Err(error);
                            }
                        }
                        Ok(Message::Finish) => {
                            break sink.finish();
                        }
                        Err(mpsc::RecvError) => {
                            break Err(DspError::Cancelled);
                        }
                    }
                };
                Outcome {
                    sink,
                    error: result.err(),
                }
            })?;
        Ok(Self {
            sender: Some(sender),
            writer: Some(writer),
            outcome: None,
            credit: Arc::new(Credit {
                available: Mutex::new(limits.max_inflight_bytes),
                returned: Condvar::new(),
            }),
            limits,
            tile_times,
            begun: false,
            complete: false,
        })
    }

    fn send(&mut self, message: Message) -> Result<()> {
        let sender = self
            .sender
            .as_ref()
            .ok_or_else(|| invalid("coefficient pipeline is closed"))?;
        if sender.send(message).is_err() {
            self.join()?;
            return Err(self
                .outcome
                .as_mut()
                .and_then(|o| o.error.take())
                .unwrap_or(DspError::Cancelled));
        }
        Ok(())
    }

    fn join(&mut self) -> Result<()> {
        self.sender.take();
        if let Some(writer) = self.writer.take() {
            self.outcome = Some(
                writer
                    .join()
                    .map_err(|_| DspError::Kernel("coefficient writer thread panicked".into()))?,
            );
        }
        Ok(())
    }

    /// Returns the wrapped sink after [`TimeFrequencySink::finish`] has succeeded.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when
    /// [`TimeFrequencySink::finish`] has not succeeded.
    pub fn into_sink(mut self) -> Result<S> {
        if !self.complete {
            return Err(invalid("coefficient pipeline is incomplete"));
        }
        Ok(self
            .outcome
            .take()
            .ok_or_else(|| invalid("missing completed writer"))?
            .sink)
    }

    /// Waits for the writer and returns the incomplete sink with the writer's error. Use it
    /// after a cancellation or an error, for example to report the files that the sink left.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Kernel`] when the writer thread panicked.
    pub fn recover(mut self) -> Result<(S, Option<DspError>)> {
        self.join()?;
        let outcome = self
            .outcome
            .take()
            .ok_or_else(|| invalid("missing writer outcome"))?;
        Ok((outcome.sink, outcome.error))
    }
}

impl<S: TimeFrequencySink + Send + 'static> TimeFrequencySink for PipelinedTimeFrequencySink<S> {
    fn tile_times(&self) -> usize {
        self.tile_times
    }
    fn begin(&mut self, metadata: &TimeFrequencyMetadata) -> Result<()> {
        if self.begun {
            return Err(invalid("coefficient pipeline has already begun"));
        }
        let (response, receive) = mpsc::sync_channel(1);
        self.send(Message::Begin(metadata.clone(), response))?;
        match receive.recv() {
            Ok(Ok(())) => {}
            reply => {
                self.join()?;
                return Err(self
                    .outcome
                    .as_mut()
                    .and_then(|o| o.error.take())
                    .unwrap_or_else(|| {
                        crate::DspError::Kernel(format!("coefficient writer reply: {reply:?}"))
                    }));
            }
        }
        self.begun = true;
        Ok(())
    }
    fn write_row(
        &mut self,
        channel: usize,
        frequency: usize,
        start_time: usize,
        values: &[Complex<f64>],
    ) -> Result<()> {
        if values.is_empty() {
            return Err(invalid("empty coefficient pipeline row"));
        }
        for (offset, part) in values.chunks(self.tile_times).enumerate() {
            let start = start_time
                .checked_add(
                    offset
                        .checked_mul(self.tile_times)
                        .ok_or_else(|| invalid("pipeline row offset overflows"))?,
                )
                .ok_or_else(|| invalid("pipeline row offset overflows"))?;
            self.write_tile(channel, frequency, start, part.len(), part)?;
        }
        Ok(())
    }
    fn write_tile(
        &mut self,
        channel: usize,
        frequency: usize,
        start: usize,
        times: usize,
        values: &[Complex<f64>],
    ) -> Result<()> {
        if !self.begun
            || self.complete
            || times == 0
            || values.is_empty()
            || !values.len().is_multiple_of(times)
        {
            return Err(invalid(
                "the tile has no whole rows, or the coefficient pipeline is not open",
            ));
        }
        let amount = u32::try_from(bytes(values.len(), 16)?).map_err(|e| invalid(e.to_string()))?;
        if amount > self.limits.max_tile_bytes {
            return Err(invalid("a coefficient tile exceeds `max_tile_bytes`"));
        }
        // Reserve the bytes before allocating the copy, so a copy that waits for the
        // queue also counts toward `max_inflight_bytes`.
        let permit = Credit::acquire(&self.credit, amount);
        self.send(Message::Tile {
            channel,
            frequency,
            start,
            times,
            values: values.to_vec().into_boxed_slice(),
            _permit: permit,
        })
    }
    fn finish(&mut self) -> Result<()> {
        if !self.begun || self.complete {
            return Err(invalid("coefficient pipeline cannot finish in this state"));
        }
        self.send(Message::Finish)?;
        self.join()?;
        if let Some(error) = self.outcome.as_mut().and_then(|o| o.error.take()) {
            return Err(error);
        }
        self.complete = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sink::memory::MemoryTimeFrequencySink;

    #[test]
    fn the_byte_budget_bounds_the_writer_queue() {
        let sink = MemoryTimeFrequencySink::new(1024, 1).unwrap();
        let limits = TimeFrequencyPipelineLimits {
            max_queued_tiles: usize::MAX,
            max_inflight_bytes: 16,
            max_tile_bytes: 16,
        };
        let pipeline = PipelinedTimeFrequencySink::new(sink, limits).unwrap();
        let (sink, _) = pipeline.recover().unwrap();
        assert_eq!(sink.tile_times(), 1);
    }
}
