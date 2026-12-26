// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Short-time Fourier transform (STFT) with complex coefficients. It shares the frame
//! operation of Welch's method.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use realfft::{RealFftPlanner, RealToComplex};
use serde::{Deserialize, Serialize};

use crate::coefficients::{dimensions, validate_block, validate_input};
use crate::pool::{WorkerStates, channel_workers, worker_pool};
use crate::stft::frame::transform_frame;
use crate::{
    Detrend, Planar, Result, Sampling, Scaling, TimeFrequencyAxis, TimeFrequencyExecution,
    TimeFrequencyLimits, TimeFrequencyMetadata, TimeFrequencyResult, TimeFrequencySink, Window,
};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;

/// Settings of a short-time Fourier transform (STFT). Follows SciPy's `stft`.
///
/// The signal is extended past its ends only as `boundary` and `padded` specify.
/// FFT zero-padding is explicit and does not add spectral resolution.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StftOptions {
    /// Sampling rate in hertz.
    pub sample_rate_hz: f64,
    /// Samples per frame.
    pub window_samples: usize,
    /// Samples between the starts of adjacent frames, at least one. A hop
    /// above the window skips samples.
    pub hop_samples: usize,
    /// FFT length, at least `window_samples`. Each frame is zero-padded to it.
    pub fft_samples: usize,
    /// The taper applied to each frame, sampled [`Sampling::Periodic`].
    pub window: Window,
    /// Removed from each frame before the taper.
    pub detrend: Detrend,
    /// The scale is `1/sum(window)` for Spectrum and `1/sqrt(rate*sum(window²))` for Density.
    /// For a one-sided power spectral density, double the squared magnitudes. Leave the
    /// zero-frequency bin and the Nyquist bin of an even length as they are.
    pub scaling: Scaling,
    /// The time given to each frame.
    #[serde(default)]
    pub frame_time: StftFrameTime,
    /// How the signal is extended by half a window at each end. The default is
    /// [`StftBoundary::None`]. SciPy's default is `zeros`.
    #[serde(default)]
    pub boundary: StftBoundary,
    /// Zero-pad the end so the last frame ends on the last sample. The default
    /// is false. SciPy's default is true.
    #[serde(default)]
    pub padded: bool,
}

/// How an STFT extends the signal by `window / 2` samples at each end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StftBoundary {
    /// No extension. Frames start at the first sample.
    #[default]
    None,
    /// Zeros.
    Zeros,
    /// Mirrored about the end sample without repeating it.
    Even,
    /// Mirrored about the end sample with the sign flipped about it.
    Odd,
    /// The end sample repeated.
    Constant,
}

/// The original samples a tile reads. `row` holds them from `row_start`. `head`
/// and `tail` are the first and last `extension + 1` samples of the channel,
/// which the boundary extension reads.
struct TileRows<'a> {
    row: &'a [f64],
    row_start: usize,
    head: &'a [f64],
    tail: &'a [f64],
}

/// The time given to an STFT frame, from the start of the signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StftFrameTime {
    /// Half a window after the frame's first sample, `window / 2`.
    #[default]
    HalfWindow,
    /// The middle of the frame's samples, `(window - 1) / 2`.
    WindowCenter,
}

impl StftFrameTime {
    /// Samples from a frame's first sample to its time.
    fn offset(self, window_samples: usize) -> f64 {
        match self {
            Self::HalfWindow => window_samples as f64 / 2.0,
            Self::WindowCenter => (window_samples - 1) as f64 / 2.0,
        }
    }
}

/// An STFT plan for one input shape. An executor from it can run channels on several
/// workers.
pub struct StftPlan {
    options: StftOptions,
    samples: usize,
    channels: usize,
    frames: usize,
    extension: usize,
    interior: std::ops::Range<usize>,
    values: usize,
    output_limit: u64,
    taper: Vec<f64>,
    scale: f64,
    forward: Arc<dyn RealToComplex<f64>>,
    buffer_limit: u64,
}

impl StftPlan {
    /// Builds a plan for `channels` channels of `samples` samples with a dense result.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) in these cases:
    ///
    /// - `sample_rate_hz` is not positive and finite, or the time axis overflows.
    /// - `window_samples` is zero or above `samples`.
    /// - [`Detrend::Linear`] meets a one-sample window.
    /// - `hop_samples` is zero, or `fft_samples` is below `window_samples`.
    /// - The sample, channel, frequency, frame or FFT count is zero or above its limit.
    /// - The result arrays exceed `max_output_bytes`.
    /// - A plan array or the FFT scratch exceeds `max_buffer_bytes`.
    /// - The window parameters are invalid (see [`Window::values`]).
    /// - The window gives a zero or non-finite scale.
    pub fn new(
        samples: usize,
        channels: usize,
        options: &StftOptions,
        limits: &TimeFrequencyLimits,
    ) -> Result<Self> {
        Self::with_geometry(samples, channels, options, limits, true)
    }

    /// Builds a plan whose result goes to a sink. It skips the check of the result arrays
    /// against `max_output_bytes`. Dense execution from the plan applies that check.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`StftPlan::new`], except the check of the result
    /// arrays against `max_output_bytes`.
    pub fn new_streaming(
        samples: usize,
        channels: usize,
        options: &StftOptions,
        limits: &TimeFrequencyLimits,
    ) -> Result<Self> {
        Self::with_geometry(samples, channels, options, limits, false)
    }

    fn with_geometry(
        samples: usize,
        channels: usize,
        options: &StftOptions,
        limits: &TimeFrequencyLimits,
        dense: bool,
    ) -> Result<Self> {
        if !(options.sample_rate_hz.is_finite() && options.sample_rate_hz > 0.0) {
            return Err(invalid("STFT sampling rate must be positive and finite"));
        }
        if !(samples.saturating_sub(1) as f64 / options.sample_rate_hz).is_finite() {
            return Err(invalid("STFT time axis overflows"));
        }
        if options.window_samples == 0
            || options.window_samples > samples
            || (options.detrend == Detrend::Linear && options.window_samples < 2)
            || options.hop_samples == 0
            || options.fft_samples < options.window_samples
        {
            return Err(invalid(
                "STFT needs a complete window, a positive hop and an FFT length of at least the window",
            ));
        }
        let (window, hop) = (options.window_samples, options.hop_samples);
        let extension = if options.boundary == StftBoundary::None {
            0
        } else {
            window / 2
        };
        let extended = samples + 2 * extension;
        // Zeros that complete the last frame. The last `%` matters for a hop above the window.
        let padding = if options.padded {
            ((hop - (extended - window) % hop) % hop) % window
        } else {
            0
        };
        let frames = 1 + (extended + padding - window) / hop;
        let interior_end = ((samples + extension - window) / hop + 1).min(frames);
        let interior = extension.div_ceil(hop).min(interior_end)..interior_end;
        let bins = options.fft_samples / 2 + 1;
        let values = if dense {
            dimensions(samples, channels, bins, frames, options.fft_samples, limits)?
        } else {
            crate::coefficients::stream_dimensions(
                samples,
                channels,
                bins,
                frames,
                options.fft_samples,
                limits,
            )?
        };
        // Check known arrays before the planner or window allocates.
        for (count, width, name) in [
            (options.window_samples, 8, "STFT taper"),
            (options.fft_samples, 8, "STFT input buffer"),
            (options.window_samples, 8, "STFT extended frame"),
            (bins, 16, "STFT spectrum"),
            // Check the fit sizes against the limit. The frame operation keeps these
            // compensated accumulators on the stack.
            (
                1,
                std::mem::size_of::<dsplib_utils::Sum>(),
                "STFT fit array",
            ),
            (
                1,
                std::mem::size_of::<dsplib_filter::detrend::Trend>(),
                "STFT trend array",
            ),
        ] {
            check_array_bytes(count, width, limits.max_buffer_bytes, name)?;
        }
        let taper = options
            .window
            .values(options.window_samples, Sampling::Periodic)?;
        let sum: f64 = taper.iter().sum();
        let squares: f64 = taper.iter().map(|v| v * v).sum();
        let denominator = match options.scaling {
            Scaling::Spectrum => sum,
            Scaling::Density => (options.sample_rate_hz * squares).sqrt(),
        };
        if !(denominator.is_finite() && denominator > 0.0) {
            return Err(invalid(
                "STFT window/scaling has zero or non-finite normalization",
            ));
        }
        let forward = RealFftPlanner::<f64>::new().plan_fft_forward(options.fft_samples);
        check_array_bytes(
            forward.get_scratch_len(),
            16,
            limits.max_buffer_bytes,
            "STFT FFT scratch",
        )?;
        Ok(Self {
            options: options.clone(),
            samples,
            channels,
            frames,
            extension,
            interior,
            values,
            output_limit: limits.max_output_bytes,
            taper,
            scale: 1.0 / denominator,
            forward,
            buffer_limit: limits.max_buffer_bytes,
        })
    }

    /// The options the plan was built with.
    pub fn options(&self) -> &StftOptions {
        &self.options
    }

    /// The sample position of the first frame's time. With a boundary extension,
    /// [`StftFrameTime::HalfWindow`] subtracts half a window, and
    /// [`StftFrameTime::WindowCenter`] subtracts the extension.
    fn first_time_sample(&self) -> f64 {
        let o = &self.options;
        let shift = match (o.boundary, o.frame_time) {
            (StftBoundary::None, _) => 0.0,
            (_, StftFrameTime::HalfWindow) => o.window_samples as f64 / 2.0,
            (_, StftFrameTime::WindowCenter) => self.extension as f64,
        };
        o.frame_time.offset(o.window_samples) - shift
    }

    /// Original samples after the end of the last frame.
    fn uncovered_tail(&self) -> usize {
        let o = &self.options;
        let end = (self.frames - 1) * o.hop_samples + o.window_samples;
        self.samples
            .saturating_sub(end.saturating_sub(self.extension))
    }

    /// Returns the nonnegative FFT bins and one time per frame from [`StftOptions::frame_time`].
    /// Only an even FFT length includes a bin at Nyquist.
    /// The interior times are the frames that read only signal samples.
    pub fn metadata(&self) -> TimeFrequencyMetadata {
        let o = &self.options;
        let bins = o.fft_samples / 2 + 1;
        TimeFrequencyMetadata {
            channels: self.channels,
            frequencies_hz: (0..bins)
                .map(|k| k as f64 / o.fft_samples as f64 * o.sample_rate_hz)
                .collect(),
            times: TimeFrequencyAxis {
                count: self.frames,
                first_sample: self.first_time_sample(),
                hop_samples: o.hop_samples,
                sample_rate_hz: o.sample_rate_hz,
            },
            interior_times: vec![self.interior.clone(); bins],
            uncovered_tail_samples: self.uncovered_tail(),
        }
    }

    /// Returns the [`time_frequency_cache_key`](crate::time_frequency_cache_key) of
    /// `input` under this plan's geometry and options.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// `input` does not have the plan's shape or when the options cannot be
    /// serialized. Returns [`DspError::NonFinite`](crate::DspError::NonFinite)
    /// when `input` holds a NaN or infinite value.
    #[cfg(feature = "arrow")]
    pub fn cache_key(&self, input: Planar<'_>) -> Result<String> {
        let input = validate_block(input, self.channels, self.samples)?;
        let description = serde_json::to_vec(&(
            "stft-realfft-3.5.0-v1",
            self.samples,
            self.channels,
            &self.options,
        ))
        .map_err(|e| invalid(e.to_string()))?;
        Ok(crate::time_frequency_cache_key(input, &description))
    }

    /// Allocates one tile of `tile_frames` frames for streaming output.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// `tile_frames` is zero, when the tile size overflows, or when the tile
    /// or its source samples exceed `max_buffer_bytes`.
    pub fn stream_executor(&self, tile_frames: usize) -> Result<StftStreamExecutor<'_>> {
        if tile_frames == 0 {
            return Err(invalid("STFT tile_frames must be positive"));
        }
        let count = tile_frames.min(self.frames);
        let bins = self.options.fft_samples / 2 + 1;
        let values = bins
            .checked_mul(count)
            .ok_or_else(|| invalid("STFT tile overflows"))?;
        check_array_bytes(values, 16, self.buffer_limit, "STFT frame tile")?;
        let source_samples = (count - 1)
            .checked_mul(self.options.hop_samples)
            .and_then(|n| n.checked_add(self.options.window_samples))
            .ok_or_else(|| invalid("STFT source tile overflows"))?
            .min(self.samples);
        check_array_bytes(source_samples, 8, self.buffer_limit, "STFT source tile")?;
        Ok(StftStreamExecutor {
            plan: self,
            state: self.worker(),
            tile_frames: count,
            tile: vec![rustfft::num_complex::Complex::new(0.0, 0.0); values],
        })
    }

    fn worker(&self) -> StftWorker {
        StftWorker {
            buffer: self.forward.make_input_vec(),
            spectrum: self.forward.make_output_vec(),
            scratch: self.forward.make_scratch_vec(),
            extended: vec![0.0; self.options.window_samples],
        }
    }

    /// Sample `index` of the extended signal outside the original samples.
    fn extended_sample(&self, index: isize, rows: &TileRows<'_>) -> f64 {
        let reach = if index < 0 {
            index.unsigned_abs()
        } else {
            index as usize + 1 - self.samples
        };
        if reach > self.extension {
            return 0.0;
        }
        let (end, inner) = if index < 0 {
            (rows.head[0], rows.head[reach])
        } else {
            let last = rows.tail.len() - 1;
            (rows.tail[last], rows.tail[last - reach])
        };
        match self.options.boundary {
            StftBoundary::None | StftBoundary::Zeros => 0.0,
            StftBoundary::Even => inner,
            StftBoundary::Odd => 2.0 * end - inner,
            StftBoundary::Constant => end,
        }
    }

    /// The samples of `frame`: a slice of the tile's row, or the extended
    /// samples copied to `extended`.
    fn frame_input<'a>(
        &self,
        rows: &TileRows<'a>,
        frame: usize,
        extended: &'a mut [f64],
    ) -> &'a [f64] {
        let window = self.options.window_samples;
        let start = (frame * self.options.hop_samples) as isize - self.extension as isize;
        let row_start = rows.row_start;
        if start >= row_start as isize && start as usize + window <= row_start + rows.row.len() {
            let at = start as usize - row_start;
            return &rows.row[at..at + window];
        }
        for (offset, value) in extended.iter_mut().enumerate() {
            let index = start + offset as isize;
            *value = if (0..self.samples as isize).contains(&index) {
                rows.row[index as usize - row_start]
            } else {
                self.extended_sample(index, rows)
            };
        }
        extended
    }

    /// The rows of a whole channel.
    fn whole<'a>(&self, row: &'a [f64]) -> TileRows<'a> {
        TileRows {
            row,
            row_start: 0,
            head: &row[..=self.extension],
            tail: &row[row.len() - 1 - self.extension..],
        }
    }

    /// Computes the STFT of planar `input` on the calling thread.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`](crate::DspError::Cancelled)
    /// when `cancel` is set. Otherwise returns the errors of
    /// [`StftPlan::executor`] and [`StftExecutor::transform`].
    pub fn transform(&self, input: Planar<'_>, cancel: &AtomicBool) -> Result<TimeFrequencyResult> {
        cancelled(cancel)?;
        let input = validate_block(input, self.channels, self.samples)?;
        let mut executor = self.executor(&TimeFrequencyExecution::serial())?;
        executor.run(input, cancel)?;
        Ok(executor.result)
    }

    /// Allocates the buffers and the result once, for repeated transforms.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// the result arrays exceed `max_output_bytes`, when
    /// `execution.workers` is zero, when more than one worker runs with a zero
    /// `worker_stack_bytes`, or when the worker states exceed
    /// `max_buffer_bytes`. Returns [`DspError::Kernel`](crate::DspError::Kernel)
    /// when the worker pool cannot start.
    pub fn executor(&self, execution: &TimeFrequencyExecution) -> Result<StftExecutor<'_>> {
        crate::coefficients::dense_dimensions(
            self.values,
            self.options.fft_samples / 2 + 1,
            self.frames,
            self.output_limit,
        )?;
        let workers = execution.resolve(self.channels)?;
        let o = &self.options;
        let bins = o.fft_samples / 2 + 1;
        let result = TimeFrequencyResult {
            channels: self.channels,
            frequencies_hz: (0..bins)
                .map(|k| k as f64 / o.fft_samples as f64 * o.sample_rate_hz)
                .collect(),
            times_seconds: (0..self.frames)
                .map(|t| {
                    (t as f64 * o.hop_samples as f64 + self.first_time_sample()) / o.sample_rate_hz
                })
                .collect(),
            coefficients: vec![rustfft::num_complex::Complex::new(0.0, 0.0); self.values],
            interior_times: vec![self.interior.clone(); bins],
            uncovered_tail_samples: self.uncovered_tail(),
        };
        let states = WorkerStates::new(workers, self.buffer_limit, || self.worker())?;
        Ok(StftExecutor {
            plan: self,
            states,
            result,
            pool: worker_pool(workers, execution.worker_stack_bytes)?,
        })
    }

    fn channel(
        &self,
        input: &[f64],
        output: &mut [rustfft::num_complex::Complex<f64>],
        state: &mut StftWorker,
        cancel: &AtomicBool,
    ) -> Result<()> {
        let rows = self.whole(input);
        for frame in 0..self.frames {
            cancelled(cancel)?;
            self.frame(&rows, frame, state)?;
            for (bin, coefficient) in state.spectrum.iter().enumerate() {
                output[bin * self.frames + frame] = *coefficient;
            }
        }
        Ok(())
    }

    fn frame(&self, rows: &TileRows<'_>, frame: usize, state: &mut StftWorker) -> Result<()> {
        let StftWorker {
            buffer,
            spectrum,
            scratch,
            extended,
        } = state;
        let input = self.frame_input(rows, frame, extended);
        transform_frame(
            input,
            &self.taper,
            self.options.detrend,
            self.forward.as_ref(),
            buffer,
            spectrum,
            scratch,
        )?;
        for coefficient in spectrum.iter_mut() {
            *coefficient *= self.scale;
            if !(coefficient.re.is_finite() && coefficient.im.is_finite()) {
                return Err(crate::DspError::NonFinite("STFT output"));
            }
        }
        Ok(())
    }
}

struct StftWorker {
    buffer: Vec<f64>,
    spectrum: Vec<rustfft::num_complex::Complex<f64>>,
    scratch: Vec<rustfft::num_complex::Complex<f64>>,
    extended: Vec<f64>,
}

/// An executor that transforms one tile of frames at a time and writes it to a sink.
/// Its coefficients equal those of [`StftExecutor`].
pub struct StftStreamExecutor<'a> {
    plan: &'a StftPlan,
    state: StftWorker,
    tile_frames: usize,
    tile: Vec<rustfft::num_complex::Complex<f64>>,
}

impl StftStreamExecutor<'_> {
    fn tile_to(
        &mut self,
        rows: &TileRows<'_>,
        channel: usize,
        first: usize,
        count: usize,
        sink: &mut dyn TimeFrequencySink,
        cancel: &AtomicBool,
    ) -> Result<()> {
        for frame in 0..count {
            cancelled(cancel)?;
            self.plan.frame(rows, first + frame, &mut self.state)?;
            for (bin, coefficient) in self.state.spectrum.iter().enumerate() {
                self.tile[bin * count + frame] = *coefficient;
            }
        }
        cancelled(cancel)?;
        sink.write_tile(
            channel,
            0,
            first,
            count,
            &self.tile[..self.state.spectrum.len() * count],
        )
    }

    fn begin(&self, sink: &mut dyn TimeFrequencySink) -> Result<()> {
        if sink.tile_times().min(self.plan.frames) != self.tile_frames {
            return Err(invalid("STFT sink and executor tile sizes differ"));
        }
        sink.begin(&self.plan.metadata())
    }

    /// Writes the STFT of planar `input` to `sink`, one tile at a time,
    /// then finishes the sink.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`](crate::DspError::Cancelled)
    /// when `cancel` is set. Returns
    /// [`DspError::Invalid`](crate::DspError::Invalid) when `input` does
    /// not have the plan's shape, or when the sink tile size differs from
    /// the executor tile size. Returns
    /// [`DspError::NonFinite`](crate::DspError::NonFinite) when
    /// `input`, a trend fit or a coefficient is not finite. Returns
    /// [`DspError::Kernel`](crate::DspError::Kernel) when an FFT
    /// fails. Returns the errors of `sink`.
    pub fn transform_to(
        &mut self,
        input: Planar<'_>,
        sink: &mut dyn TimeFrequencySink,
        cancel: &AtomicBool,
    ) -> Result<()> {
        cancelled(cancel)?;
        let input = validate_block(input, self.plan.channels, self.plan.samples)?;
        self.begin(sink)?;
        for (channel, signal) in input.chunks_exact(self.plan.samples).enumerate() {
            let rows = self.plan.whole(signal);
            for first in (0..self.plan.frames).step_by(self.tile_frames) {
                let count = self.tile_frames.min(self.plan.frames - first);
                self.tile_to(&rows, channel, first, count, sink, cancel)?;
            }
        }
        cancelled(cancel)?;
        sink.finish()
    }

    /// Like [`StftStreamExecutor::transform_to`], reading each tile's samples
    /// from `source`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// the channel or sample count of `source` differs from the plan.
    /// Returns the error of `source` when a read
    /// from it fails. Otherwise returns the errors of
    /// [`StftStreamExecutor::transform_to`].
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
                "the source and the STFT plan differ in channels or samples",
            ));
        }
        self.begin(sink)?;
        let plan = self.plan;
        let (hop, window, extension) = (
            plan.options.hop_samples,
            plan.options.window_samples,
            plan.extension,
        );
        let mut read = |channel: usize, range: std::ops::Range<usize>| -> Result<Vec<f64>> {
            if range.is_empty() {
                return Ok(Vec::new());
            }
            let block = read_window_aligned(
                source,
                &SampleWindow {
                    channels: vec![channel],
                    start_sample: range.start,
                    sample_count: range.len(),
                },
            )?;
            validate_input(&block.samples, 1, range.len())?;
            Ok(block.samples)
        };
        for channel in 0..plan.channels {
            let head = read(channel, 0..extension + 1)?;
            let tail = read(channel, plan.samples - 1 - extension..plan.samples)?;
            for first in (0..plan.frames).step_by(self.tile_frames) {
                cancelled(cancel)?;
                let count = self.tile_frames.min(plan.frames - first);
                let start = (first * hop).saturating_sub(extension).min(plan.samples);
                let end = ((first + count - 1) * hop + window)
                    .saturating_sub(extension)
                    .min(plan.samples)
                    .max(start);
                let row = read(channel, start..end)?;
                let rows = TileRows {
                    row: &row,
                    row_start: start,
                    head: &head,
                    tail: &tail,
                };
                self.tile_to(&rows, channel, first, count, sink, cancel)?;
            }
        }
        cancelled(cancel)?;
        sink.finish()
    }
}

/// An executor that keeps its buffers and its dense result between transforms.
pub struct StftExecutor<'a> {
    plan: &'a StftPlan,
    states: WorkerStates<StftWorker>,
    result: TimeFrequencyResult,
    pool: Option<rayon::ThreadPool>,
}

impl StftExecutor<'_> {
    /// The number of channel workers.
    pub fn workers(&self) -> usize {
        self.states.len()
    }

    /// Computes the STFT of planar `input` into the executor's own result.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`](crate::DspError::Cancelled)
    /// when `cancel` is set. Returns
    /// [`DspError::Invalid`](crate::DspError::Invalid) when `input` does
    /// not have the plan's shape. Returns
    /// [`DspError::NonFinite`](crate::DspError::NonFinite) when
    /// `input`, a trend fit or a coefficient is not finite. Returns
    /// [`DspError::Kernel`](crate::DspError::Kernel) when an FFT
    /// fails, and [`DspError::WorkerPanicked`](crate::DspError::WorkerPanicked)
    /// when a worker panics.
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

    fn run(&mut self, input: &[f64], cancel: &AtomicBool) -> Result<()> {
        let plan = self.plan;
        let stride = (plan.options.fft_samples / 2 + 1) * plan.frames;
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
