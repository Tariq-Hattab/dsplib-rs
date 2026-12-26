// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Finite impulse response (FIR) filtering of a signal read in windows, padded by the rules of
//! MNE's `filter_data`. The blocks of the fast Fourier transform (FFT) are fixed, so every window
//! size gives the same bits as filtering the whole channel.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use serde::{Deserialize, Serialize};

use crate::primitives::apply::fir::phase::{
    MinimumPhaseMethod, PhaseMode, SYMMETRY_TOLERANCE, minimum_phase_with,
    require_symmetric_odd_within,
};
use crate::primitives::apply::row_stream::{IncrementalWindows, RowKernel, run_rows};
use crate::{DspError, Planar, PlanarBuf, Result};
use dsplib_core::execution::{bytes, cancelled};
use dsplib_core::invalid;
use dsplib_core::stream::{SampleBlock, SampleSource, SampleWindow};
use dsplib_stats::descriptive::median;
use dsplib_utils::transform::finite;

/// How the signal is extended past each end before an FIR filter runs.
///
/// # Reach and equivalent names
///
/// The padding reaches `min(taps, frames) - 1` samples past each end, unless the variant
/// states another reach. Every variant without a stated match equals the `numpy.pad` mode of
/// its name, where [`Self::Zeros`] is `constant`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FirPadding {
    /// The signal reflected through its end value, `2 * x[0] - x[k]`, for at most
    /// `frames - 1` samples, then zeros. Matches MNE's `reflect_limited`.
    #[default]
    ReflectLimited,
    /// The end value repeated.
    Edge,
    /// Zeros.
    Zeros,
    // SPDX-SnippetBegin
    // SPDX-SnippetCopyrightText: 2013 Andreas Widmann
    // SPDX-License-Identifier: GPL-3.0-or-later
    /// The end value repeated as far as the filter reaches, even past `frames - 1`
    /// samples. Matches FieldTrip's padding for its windowed-sinc filters.
    EdgeUnlimited,
    // SPDX-SnippetEnd
    /// The signal mirrored about each end without repeating the end value, as far as the
    /// filter reaches. Matches the `reflect` padding of SciPy's `resample_poly`.
    MirrorUnlimited,
    /// The signal mirrored about each end, repeating the end value.
    Symmetric,
    /// A straight line from the end value to zero at the far end of the padding.
    LinearRamp,
    /// The samples from the other end of the channel.
    Wrap,
    /// The channel's mean.
    Mean,
    /// The channel's median.
    Median,
    /// The channel's smallest value.
    Minimum,
    /// The channel's largest value.
    Maximum,
}

impl FirPadding {
    /// Returns whether the padding reads the whole channel. [`fir_stream`] and
    /// [`fir_segment`] take such a padding. [`IncrementalWindows::fir`] and
    /// [`FirChain`](crate::FirChain) reject it.
    #[must_use]
    pub fn reads_whole_channel(self) -> bool {
        matches!(
            self,
            Self::Wrap | Self::Mean | Self::Median | Self::Minimum | Self::Maximum
        )
    }
}

/// The length of each FFT block of an FIR filter run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FirFftLength {
    /// A power of two. When the padded signal holds at least `2 * taps - 1` samples, it
    /// is the one with the least estimated cost. Otherwise it is the smallest that holds
    /// `2 * taps - 1` samples.
    #[default]
    PowerOfTwo,
    /// As [`Self::PowerOfTwo`], but the [`next_fast_len`] of `2 * taps - 1` when the
    /// padded signal is shorter than that count. This is MNE's choice.
    PowerOfTwoOrFastLength,
    /// This length, `2 * taps - 1` or more.
    Given(usize),
}

/// How an FIR filter is checked and converted before it runs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
pub struct FirApplyOptions {
    /// The length of each FFT block.
    pub n_fft: FirFftLength,
    /// For [`PhaseMode::Zero`], mirrored taps may differ by this fraction of the largest absolute
    /// tap value. The default is `1e-9`.
    pub symmetry_tolerance: f64,
    /// Sets the transform length for minimum-phase conversion. With `None`, the length is the
    /// smallest power of two at least `200 * (n - 1)` for `n` taps.
    pub minimum_phase_n_fft: Option<usize>,
}

impl Default for FirApplyOptions {
    fn default() -> Self {
        Self {
            n_fft: FirFftLength::PowerOfTwo,
            symmetry_tolerance: SYMMETRY_TOLERANCE,
            minimum_phase_n_fft: None,
        }
    }
}

/// The filter, phase, padding and windows of one [`fir_stream`] run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StreamFir {
    /// The FFT length, the symmetry check and the minimum-phase transform.
    #[serde(default)]
    pub options: FirApplyOptions,
    /// The coefficients as designed.
    pub taps: Vec<f64>,
    /// Where the filter's delay goes. [`PhaseMode::ZeroDouble`] applies the filter
    /// convolved with its reverse.
    pub phase: PhaseMode,
    /// The extension past each end.
    pub padding: FirPadding,
    /// Output frames per window, rounded up to whole FFT blocks and capped at the output length.
    pub window_frames: usize,
    /// Sets how many windows the reader can fetch ahead of the workers. It must be at least one.
    pub read_ahead: usize,
}

/// Filters `channels` of `source` one window at a time.
///
/// `sink` gets each window in order, with its first frame and one borrowed row per channel.
/// The borrow lasts one call. Earlier windows may reach `sink` before a later window fails.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
/// Returns [`DspError::Invalid`] when `channels` or `taps` is empty, when
/// `window_frames` or `read_ahead` is zero, when a buffer size overflows,
/// when the channels differ in length
/// or are empty, when [`PhaseMode::Zero`] gets an even tap count or an
/// asymmetric filter, or when a minimum-phase mode gets a filter that
/// [`minimum_phase`](crate::minimum_phase) cannot convert.
/// Returns [`DspError::NonFinite`] when a tap or an output sample is NaN or infinite.
/// Returns [`DspError::Kernel`] when an FFT fails.
/// Returns the errors of `source` and of `sink`.
pub fn fir_stream<S, F>(
    source: &mut S,
    channels: &[usize],
    request: &StreamFir,
    cancel: &AtomicBool,
    mut sink: F,
) -> Result<()>
where
    S: SampleSource + Send + ?Sized,
    F: FnMut(usize, Planar<'_>) -> Result<()>,
{
    let Some(&lead) = channels.first() else {
        return Err(invalid("filtering needs at least one channel"));
    };
    if request.window_frames == 0 || request.read_ahead == 0 {
        return Err(invalid(
            "a filter window and its read-ahead need at least one each",
        ));
    }
    let frames = source.channel_sample_count(lead)?;
    for &channel in channels {
        if source.channel_sample_count(channel)? != frames {
            return Err(invalid("the filtered channels differ in length"));
        }
    }
    if request.padding.reads_whole_channel() {
        return fir_stream_whole_channel(source, channels, request, frames, cancel, &mut sink);
    }
    let plan = FirPlan::with_options(
        frames,
        &request.taps,
        request.phase,
        request.padding,
        &request.options,
    )?;
    let window = plan.window_frames(request.window_frames);
    run_rows(
        source,
        channels,
        &plan,
        (window, request.read_ahead),
        cancel,
        &mut sink,
    )
}

/// Wraps a source for padding that needs the whole channel. Compute both ends before filtering,
/// then serve the padding and original samples as one signal.
struct PaddedSource<'a, S: ?Sized> {
    inner: &'a mut S,
    frames: usize,
    edge: usize,
    /// The source channels, and each one's left and right pad.
    pads: Vec<(usize, Vec<f64>, Vec<f64>)>,
}

impl<'a, S: SampleSource + ?Sized> PaddedSource<'a, S> {
    fn new(
        inner: &'a mut S,
        channels: &[usize],
        frames: usize,
        edge: usize,
        padding: FirPadding,
    ) -> Result<Self> {
        let mut read = |channel: usize, start_sample: usize, sample_count: usize| {
            inner
                .read_window(&SampleWindow {
                    channels: vec![channel],
                    start_sample,
                    sample_count,
                })
                .map(|block| block.samples)
        };
        let mut pads = Vec::with_capacity(channels.len());
        for &channel in channels {
            let (left, right) = if edge == 0 {
                (Vec::new(), Vec::new())
            } else if padding == FirPadding::Wrap {
                (read(channel, frames - edge, edge)?, read(channel, 0, edge)?)
            } else {
                let mut values = read(channel, 0, frames)?;
                let level = match padding {
                    FirPadding::Mean => values.iter().sum::<f64>() / frames as f64,
                    FirPadding::Median => median(&mut values),
                    FirPadding::Minimum => values.iter().copied().fold(f64::INFINITY, f64::min),
                    _ => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                };
                (vec![level; edge], vec![level; edge])
            };
            pads.push((channel, left, right));
        }
        Ok(Self {
            inner,
            frames,
            edge,
            pads,
        })
    }
}

impl<S: SampleSource + ?Sized> SampleSource for PaddedSource<'_, S> {
    fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock> {
        let (start, count) = (window.start_sample, window.sample_count);
        // The source's samples cover `lo..hi`. Each bound stays in the window.
        let end = start + count;
        let lo = self.edge.clamp(start, end);
        let hi = (self.edge + self.frames).clamp(lo, end);
        let middle = if hi > lo {
            self.inner
                .read_window(&SampleWindow {
                    channels: window.channels.clone(),
                    start_sample: lo - self.edge,
                    sample_count: hi - lo,
                })?
                .samples
        } else {
            Vec::new()
        };
        let mut samples = Vec::with_capacity(window.channels.len() * count);
        for (row, channel) in window.channels.iter().enumerate() {
            let (_, left, right) = self
                .pads
                .iter()
                .find(|(padded, ..)| padded == channel)
                .ok_or_else(|| invalid("the window reads a channel without pads"))?;
            let inside = &middle[row * (hi - lo)..][..hi - lo];
            samples.extend((start..lo).map(|index| left[index]));
            samples.extend_from_slice(inside);
            samples.extend((hi..end).map(|index| right[index - self.edge - self.frames]));
        }
        Ok(SampleBlock {
            channels: window.channels.clone(),
            start_sample: start,
            sample_count: count,
            samples,
        })
    }

    fn channel_count(&self) -> usize {
        self.inner.channel_count()
    }

    fn sample_count(&self) -> usize {
        self.frames + 2 * self.edge
    }

    fn channel_sample_count(&self, _channel: usize) -> Result<usize> {
        Ok(self.frames + 2 * self.edge)
    }
}

/// [`fir_stream`] with a padding that reads the whole channel. The padded channels are
/// filtered with zeros past the pads, then trimmed back.
fn fir_stream_whole_channel<S, F>(
    source: &mut S,
    channels: &[usize],
    request: &StreamFir,
    frames: usize,
    cancel: &AtomicBool,
    sink: &mut F,
) -> Result<()>
where
    S: SampleSource + Send + ?Sized,
    F: FnMut(usize, Planar<'_>) -> Result<()>,
{
    // Every padding except the two unlimited ones reaches the same distance, so a
    // plan with `FirPadding::ReflectLimited` gives it.
    let edge = FirPlan::with_options(
        frames,
        &request.taps,
        request.phase,
        FirPadding::ReflectLimited,
        &request.options,
    )?
    .edge;
    let mut padded = PaddedSource::new(source, channels, frames, edge, request.padding)?;
    let plan = FirPlan::with_options(
        frames + 2 * edge,
        &request.taps,
        request.phase,
        FirPadding::Zeros,
        &request.options,
    )?;
    let window = plan.window_frames(request.window_frames);
    let mut kept = Vec::new();
    run_rows(
        &mut padded,
        channels,
        &plan,
        (window, request.read_ahead),
        cancel,
        &mut |start, block: Planar<'_>| {
            let lo = start.max(edge);
            let hi = (start + block.frames()).min(edge + frames);
            if lo >= hi {
                return Ok(());
            }
            kept.clear();
            for row in block.rows() {
                kept.extend_from_slice(&row[lo - start..hi - start]);
            }
            sink(lo - edge, Planar::new(&kept, channels.len())?)
        },
    )
}

/// Filters every channel of a segment held in memory.
///
/// # Errors
///
/// Returns the errors of [`fir_stream`].
pub fn fir_segment(
    input: Planar<'_>,
    taps: &[f64],
    phase: PhaseMode,
    padding: FirPadding,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    let options = FirApplyOptions::default();
    fir_segment_with(input, taps, (phase, padding), &options, cancel)
}

/// Filters every channel of a segment as [`fir_segment`] does, with the FFT length, the
/// symmetry tolerance and the minimum-phase transform length in `options`.
///
/// # Errors
///
/// Returns the errors of [`fir_stream`], and [`DspError::Invalid`] when a
/// given FFT length is under `2 * taps - 1` for the applied taps or the
/// symmetry tolerance is negative or not a number.
pub fn fir_segment_with(
    input: Planar<'_>,
    taps: &[f64],
    (phase, padding): (PhaseMode, FirPadding),
    options: &FirApplyOptions,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    let frames = input.frames();
    // One resident row needs neither a worker per channel nor a second output window.
    if input.channels() == 1 && !padding.reads_whole_channel() {
        let plan = FirPlan::with_options(frames, taps, phase, padding, options)?;
        cancelled(cancel)?;
        let output = plan.filter_row(input.samples())?;
        finite(&output)?;
        return PlanarBuf::new(output, 1);
    }
    let mut output = vec![0.0; input.samples().len()];
    let channels: Vec<usize> = (0..input.channels()).collect();
    let request = StreamFir {
        options: *options,
        taps: taps.to_vec(),
        phase,
        padding,
        window_frames: frames.max(1),
        read_ahead: 1,
    };
    fir_stream(
        &mut { input },
        &channels,
        &request,
        cancel,
        |start, window| {
            for (channel, values) in window.rows().enumerate() {
                output[channel * frames + start..][..values.len()].copy_from_slice(values);
            }
            Ok(())
        },
    )?;
    PlanarBuf::new(output, input.channels())
}

impl IncrementalWindows {
    /// Prepares [`fir_stream`] over one segment that is fed in pieces, with `frames`
    /// samples on each of `channels` channels. Windows round up to whole FFT blocks.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `channels`, `frames` or
    /// `window_frames` is zero, when a buffer size overflows, or when the padding
    /// reads the whole channel
    /// ([`FirPadding::reads_whole_channel`]), and the errors of [`fir_stream`]
    /// for the taps, phase and padding.
    pub fn fir(
        channels: usize,
        frames: usize,
        taps: &[f64],
        phase: PhaseMode,
        padding: FirPadding,
        window_frames: usize,
    ) -> Result<Self> {
        if window_frames == 0 {
            return Err(invalid("a filter window needs at least one frame"));
        }
        let plan = FirPlan::new(frames, taps, phase, padding)?;
        let window = plan.window_frames(window_frames);
        Self::from_kernel(Some(Box::new(plan)), channels, frames, window)
    }
}

/// Working memory of one thread's FFTs. It grows to the longest transform and
/// stays for the thread's life.
#[derive(Default)]
pub(crate) struct FftScratch {
    pub(crate) buffer: Vec<f64>,
    pub(crate) spectrum: Vec<Complex<f64>>,
    pub(crate) result: Vec<f64>,
    pub(crate) work: Vec<Complex<f64>>,
    pub(crate) folded: Vec<Complex<f64>>,
    /// The values a window past an end of the segment reads.
    pub(crate) extended: Vec<f64>,
    /// The output of each filter of a chain before the last.
    pub(crate) staged: Vec<Vec<f64>>,
}

thread_local! {
    pub(crate) static FFT_SCRATCH: RefCell<FftScratch> = RefCell::default();
}

/// Grows `values` to at least `length` items.
pub(crate) fn grown<T: Clone + Default>(values: &mut Vec<T>, length: usize) {
    if values.len() < length {
        values.resize(length, T::default());
    }
}

/// Copies `values` less their mean into `buffer`, fills the rest of `buffer` with zeros,
/// and returns the mean. A large constant adds rounding error to every bin of a transform.
/// The filter's output for the mean is the mean times the filter's gain.
pub(crate) fn remove_level(values: &[f64], buffer: &mut [f64]) -> f64 {
    let level = values.iter().sum::<f64>() / values.len() as f64;
    let (used, rest) = buffer.split_at_mut(values.len());
    used.iter_mut()
        .zip(values)
        .for_each(|(slot, value)| *slot = value - level);
    rest.fill(0.0);
    level
}

/// The applied filter, its FFT, and the geometry of the padded signal.
pub(crate) struct FirPlan {
    pub(crate) frames: usize,
    pub(crate) applied: Vec<f64>,
    pub(crate) center: usize,
    edge: usize,
    padding: FirPadding,
    pub(crate) block: usize,
    size: usize,
    spectrum: Vec<Complex<f64>>,
    /// The sum of the taps: the output of a constant input of one.
    pub(crate) gain: f64,
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
}

impl FirPlan {
    fn window_frames(&self, requested: usize) -> usize {
        requested
            .div_ceil(self.block)
            .saturating_mul(self.block)
            .min(self.frames)
    }

    pub(crate) fn new(
        frames: usize,
        taps: &[f64],
        phase: PhaseMode,
        padding: FirPadding,
    ) -> Result<Self> {
        Self::with_options(frames, taps, phase, padding, &FirApplyOptions::default())
    }

    pub(crate) fn with_options(
        frames: usize,
        taps: &[f64],
        phase: PhaseMode,
        padding: FirPadding,
        options: &FirApplyOptions,
    ) -> Result<Self> {
        if frames == 0 || taps.is_empty() {
            return Err(invalid("filtering needs samples and at least one tap"));
        }
        if options.symmetry_tolerance.is_nan() || options.symmetry_tolerance < 0.0 {
            return Err(invalid("the symmetry tolerance must not be below zero"));
        }
        if padding.reads_whole_channel() {
            return Err(invalid(
                "a pad that reads the whole channel needs fir_stream or fir_segment",
            ));
        }
        if !taps.iter().all(|tap| tap.is_finite()) {
            return Err(DspError::NonFinite("filter coefficients"));
        }
        let applied = match phase {
            PhaseMode::Zero => {
                require_symmetric_odd_within(taps, options.symmetry_tolerance)?;
                taps.to_vec()
            }
            PhaseMode::ZeroDouble => {
                // Convolving any filter with its reverse gives symmetric taps and an odd tap
                // count.
                let mut doubled = vec![0.0; 2 * taps.len() - 1];
                for (index, tap) in taps.iter().enumerate() {
                    for (other, reverse) in taps.iter().rev().enumerate() {
                        doubled[index + other] += tap * reverse;
                    }
                }
                doubled
            }
            PhaseMode::Minimum | PhaseMode::MinimumHalf => minimum_phase_with(
                taps,
                MinimumPhaseMethod::Homomorphic,
                options.minimum_phase_n_fft,
                phase == PhaseMode::MinimumHalf,
            )?,
            PhaseMode::Forward => taps.to_vec(),
        };
        let zero = matches!(phase, PhaseMode::Zero | PhaseMode::ZeroDouble);
        // The padding reaches as far as the design for zero-double, and as far as the
        // converted filter for minimum-half.
        let given = if phase == PhaseMode::MinimumHalf {
            applied.len()
        } else {
            taps.len()
        };
        let edge = padded_reach(padding, given, frames);
        let padded = frames
            .checked_add(2 * edge)
            .ok_or_else(|| invalid("the padded channel length overflows"))?;
        bytes(padded, size_of::<f64>())?;
        let size = transform_length(applied.len(), padded, options.n_fft)?;
        bytes(size, size_of::<f64>())?;
        bytes(size / 2 + 1, size_of::<Complex<f64>>())?;
        let mut planner = RealFftPlanner::<f64>::new();
        let forward = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size);
        let mut padded = forward.make_input_vec();
        padded[..applied.len()].copy_from_slice(&applied);
        let mut spectrum = forward.make_output_vec();
        forward
            .process(&mut padded, &mut spectrum)
            .map_err(|error| DspError::Kernel(format!("FFT of the filter failed: {error}")))?;
        // realfft normalizes neither direction, so the round trip scales by `size`.
        let scale = 1.0 / size as f64;
        spectrum.iter_mut().for_each(|value| *value *= scale);
        Ok(Self {
            frames,
            center: if zero { (applied.len() - 1) / 2 } else { 0 },
            edge,
            padding,
            block: size - applied.len() + 1,
            gain: applied.iter().sum(),
            size,
            applied,
            spectrum,
            forward,
            inverse,
        })
    }

    /// The value at `index`: a sample, or the padding past an end.
    fn value(&self, row: &[f64], first: usize, index: isize) -> f64 {
        let frames = self.frames as isize;
        let at = |sample: isize| row[sample as usize - first];
        if (0..frames).contains(&index) {
            return at(index);
        }
        let (end, reach) = if index < 0 {
            (0, -index)
        } else {
            (frames - 1, index - frames + 1)
        };
        if reach > self.edge as isize {
            return 0.0;
        }
        let inward = if index < 0 { reach } else { -reach };
        match self.padding {
            FirPadding::ReflectLimited if reach < frames => 2.0 * at(end) - at(end + inward),
            // SPDX-SnippetBegin
            // SPDX-SnippetCopyrightText: 2013 Andreas Widmann
            // SPDX-License-Identifier: GPL-3.0-or-later
            FirPadding::Edge | FirPadding::EdgeUnlimited => at(end),
            // SPDX-SnippetEnd
            FirPadding::ReflectLimited | FirPadding::Zeros => 0.0,
            FirPadding::Symmetric => at(end + inward - inward.signum()),
            FirPadding::LinearRamp => {
                let width = self.edge as f64;
                (width - reach as f64) * (at(end) / width)
            }
            FirPadding::Wrap
            | FirPadding::Mean
            | FirPadding::Median
            | FirPadding::Minimum
            | FirPadding::Maximum => {
                unreachable!("`FirPlan` rejects the paddings that read the whole channel")
            }
            FirPadding::MirrorUnlimited => {
                let period = 2 * (frames - 1);
                let wrapped = index.rem_euclid(period.max(1));
                at(if wrapped >= frames {
                    period - wrapped
                } else {
                    wrapped
                })
            }
        }
    }
}

/// How far past each end the padding reaches: `min(taps, frames) - 1`, or `taps - 1` for
/// the unlimited paddings.
fn padded_reach(padding: FirPadding, taps: usize, frames: usize) -> usize {
    match padding {
        // SPDX-SnippetBegin
        // SPDX-SnippetCopyrightText: 2013 Andreas Widmann
        // SPDX-License-Identifier: GPL-3.0-or-later
        FirPadding::EdgeUnlimited | FirPadding::MirrorUnlimited => taps - 1,
        // SPDX-SnippetEnd
        _ => taps.min(frames) - 1,
    }
}

impl RowKernel for FirPlan {
    fn input_frames(&self) -> usize {
        self.frames
    }

    fn output_frames(&self) -> usize {
        self.frames
    }

    fn input_span(&self, start: usize, end: usize) -> (isize, isize) {
        let lead = self.center as isize - (self.applied.len() as isize - 1);
        (start as isize + lead, (end + self.center) as isize + 1)
    }

    fn source_range(&self, lo: isize, hi: isize) -> (usize, usize) {
        let last = self.frames as isize - 1;
        let mut first = lo.clamp(0, last);
        let mut past = hi.clamp(1, last + 1);
        if lo < 0 {
            // The reflection reads up to `-lo` samples in, and the end value.
            first = 0;
            past = past.max((-lo).min(last) + 1);
        }
        if hi > last + 1 {
            first = first.min(last - (hi - 1 - last).min(last));
            past = last + 1;
        }
        (first as usize, past as usize)
    }

    fn extended(&self, row: &[f64], first: usize, lo: isize, hi: isize) -> Vec<f64> {
        (lo..hi)
            .map(|index| self.value(row, first, index))
            .collect()
    }

    fn compute(&self, input: &[f64], start: usize, out: &mut [f64]) -> Result<()> {
        let reach = self.applied.len() - 1;
        FFT_SCRATCH.with_borrow_mut(|scratch| {
            for (index, chunk) in out.chunks_mut(self.block).enumerate() {
                // Each block's position is fixed by `start`, which the driver keeps
                // on whole blocks, so every window size gives the same blocks.
                debug_assert!(start.is_multiple_of(self.block));
                let offset = index * self.block;
                let values = &input[offset..offset + chunk.len() + reach];
                chunk.copy_from_slice(self.filter_block(values, scratch)?);
            }
            Ok(())
        })
    }
}

impl FirPlan {
    /// Appends each overlap-save block directly to the result in stream order.
    fn filter_row(&self, row: &[f64]) -> Result<Vec<f64>> {
        FFT_SCRATCH.with_borrow_mut(|scratch| {
            let mut output = Vec::with_capacity(self.frames);
            let mut extended = std::mem::take(&mut scratch.extended);
            for start in (0..self.frames).step_by(self.block) {
                let end = (start + self.block).min(self.frames);
                let values = self.block_input(row, 0, start, end, &mut extended);
                output.extend_from_slice(self.filter_block(values, scratch)?);
            }
            scratch.extended = extended;
            Ok(output)
        })
    }

    /// Computes the outputs of one block from `values`, the samples the block reads.
    /// `scratch` holds the returned outputs.
    pub(crate) fn filter_block<'a>(
        &self,
        values: &[f64],
        scratch: &'a mut FftScratch,
    ) -> Result<&'a [f64]> {
        let reach = self.applied.len() - 1;
        let size = self.size;
        let bins = self.spectrum.len();
        grown(&mut scratch.buffer, size);
        grown(&mut scratch.spectrum, bins);
        grown(&mut scratch.result, size);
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
        self.inverse
            .process_with_scratch(
                product,
                &mut scratch.result[..size],
                &mut scratch.work[..inverse_work],
            )
            .map_err(|error| DspError::Kernel(format!("inverse FFT failed: {error}")))?;
        // Circular convolution is linear from index `taps - 1` on.
        let result = &mut scratch.result[reach..values.len()];
        result
            .iter_mut()
            .for_each(|value| *value += level * self.gain);
        Ok(result)
    }

    /// Borrows a block from the row unless it needs padding at either end.
    pub(crate) fn block_input<'a>(
        &self,
        row: &'a [f64],
        first: usize,
        start: usize,
        end: usize,
        extended: &'a mut Vec<f64>,
    ) -> &'a [f64] {
        // The stream requests one extra sample. It must stay out of the block mean.
        let (lo, past) = self.input_span(start, end);
        let hi = past - 1;
        let inside = &row[lo.max(0) as usize - first..(hi as usize).min(self.frames) - first];
        if lo >= 0 && hi <= self.frames as isize {
            return inside;
        }
        extended.clear();
        extended.extend((lo..0).map(|index| self.value(row, first, index)));
        extended.extend_from_slice(inside);
        extended.extend((self.frames as isize..hi).map(|index| self.value(row, first, index)));
        extended
    }
}

/// The FFT length for `choice`. The power of two is the one with the least [`cost`], from
/// `2 * taps - 1` up to the padded signal length.
fn transform_length(taps: usize, padded: usize, choice: FirFftLength) -> Result<usize> {
    let least = (2 * taps - 1).next_power_of_two();
    if let FirFftLength::Given(size) = choice {
        if size < 2 * taps - 1 {
            return Err(invalid(format!(
                "the FFT length must be at least 2 * taps - 1 ({}), not {size}",
                2 * taps - 1
            )));
        }
        return Ok(size);
    }
    if padded < 2 * taps - 1 {
        return Ok(match choice {
            FirFftLength::PowerOfTwoOrFastLength => next_fast_len(2 * taps - 1),
            _ => least,
        });
    }
    let most = padded.next_power_of_two();
    Ok(
        std::iter::successors(Some(least), |size| (*size < most).then_some(size * 2))
            .min_by(|left, right| cost(*left, taps, padded).total_cmp(&cost(*right, taps, padded)))
            .unwrap_or(least),
    )
}

/// Returns the smallest length from `target` up with no prime factor above 11. Matches
/// SciPy's `next_fast_len` for a complex transform. Returns `target` if no such length fits.
pub fn next_fast_len(target: usize) -> usize {
    (target.max(1)..=usize::MAX)
        .find(|&candidate| {
            let mut rest = candidate;
            for prime in [2, 3, 5, 7, 11] {
                while rest % prime == 0 {
                    rest /= prime;
                }
            }
            rest == 1
        })
        .unwrap_or(target)
}

/// The estimated cost of filtering with blocks of `size`: the multiplications of all
/// transforms, plus a penalty on long ones.
fn cost(size: usize, taps: usize, padded: usize) -> f64 {
    let blocks = (padded as f64 / (size - taps + 1) as f64).ceil();
    blocks * size as f64 * ((size as f64).log2() + 1.0) + 4e-5 * size as f64 * padded as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::apply::fir::phase::{minimum_phase, minimum_phase_half};
    use dsplib_core::execution::workers::{StageLimit, stage_workers, with_stage_limit};
    use dsplib_core::stream::{SampleBlock, SampleWindow};

    #[test]
    fn fast_lengths_stop_at_the_largest_representable_size() {
        assert_eq!(next_fast_len(13), 14);
        assert_eq!(next_fast_len(usize::MAX), usize::MAX);
    }

    /// A source that copies every window, as a recording reader does.
    struct Copied<'a>(Planar<'a>);

    impl SampleSource for Copied<'_> {
        fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock> {
            self.0.read_window(window)
        }

        fn channel_count(&self) -> usize {
            self.0.channels()
        }

        fn sample_count(&self) -> usize {
            self.0.frames()
        }
    }

    fn signal(frames: usize, seed: usize) -> Vec<f64> {
        (0..frames)
            .map(|index| ((index * 7919 + seed * 104_729) % 1013) as f64 / 101.0 - 5.0)
            .collect()
    }

    fn lowpass(taps: usize) -> Vec<f64> {
        crate::FirDesign {
            taps,
            band: crate::FirBand::Lowpass { cutoff_hz: 40.0 },
            window: dsplib_tapers::Window::Hamming,
            sample_rate_hz: 500.0,
            max_taps: crate::DEFAULT_FIR_TAP_LIMIT,
        }
        .coefficients()
        .unwrap()
    }

    /// The filter as its definition gives it: pad, convolve, shift, trim.
    fn direct(row: &[f64], taps: &[f64], phase: PhaseMode, padding: FirPadding) -> Vec<f64> {
        let frames = row.len();
        let applied = match phase {
            PhaseMode::ZeroDouble => {
                let mut doubled = vec![0.0; 2 * taps.len() - 1];
                for (index, tap) in taps.iter().enumerate() {
                    for (other, reverse) in taps.iter().rev().enumerate() {
                        doubled[index + other] += tap * reverse;
                    }
                }
                doubled
            }
            PhaseMode::Minimum => minimum_phase(taps).unwrap(),
            PhaseMode::MinimumHalf => minimum_phase_half(taps).unwrap(),
            _ => taps.to_vec(),
        };
        let given = if phase == PhaseMode::MinimumHalf {
            applied.len()
        } else {
            taps.len()
        };
        let edge = padded_reach(padding, given, frames);
        // Each padding written out, with `reach` counted from the end.
        let mut sorted = row.to_vec();
        sorted.sort_by(f64::total_cmp);
        let middle = sorted.len() / 2;
        let median = if sorted.len().is_multiple_of(2) {
            0.5 * (sorted[middle - 1] + sorted[middle])
        } else {
            sorted[middle]
        };
        let pad = |end: f64,
                   inner: Option<f64>,
                   beside: Option<f64>,
                   wrapped: Option<f64>,
                   reach: usize| match padding {
            FirPadding::Edge | FirPadding::EdgeUnlimited => end,
            FirPadding::Zeros => 0.0,
            FirPadding::ReflectLimited => inner.map_or(0.0, |inner| 2.0 * end - inner),
            FirPadding::MirrorUnlimited => inner.unwrap_or(end),
            FirPadding::Symmetric => beside.expect("a limited reach stays inside the row"),
            FirPadding::LinearRamp => {
                let step = end / edge as f64;
                (edge - reach) as f64 * step
            }
            FirPadding::Wrap => wrapped.expect("a limited reach stays inside the row"),
            FirPadding::Mean => row.iter().sum::<f64>() / frames as f64,
            FirPadding::Median => median,
            FirPadding::Minimum => sorted[0],
            FirPadding::Maximum => sorted[frames - 1],
        };
        let mut extended: Vec<f64> = (1..=edge)
            .rev()
            .map(|reach| {
                pad(
                    row[0],
                    row.get(reach).copied(),
                    row.get(reach - 1).copied(),
                    frames.checked_sub(reach).map(|index| row[index]),
                    reach,
                )
            })
            .collect();
        extended.extend_from_slice(row);
        extended.extend((1..=edge).map(|reach| {
            let inner = (reach < frames).then(|| row[frames - 1 - reach]);
            let beside = frames.checked_sub(reach).map(|index| row[index]);
            pad(
                row[frames - 1],
                inner,
                beside,
                row.get(reach - 1).copied(),
                reach,
            )
        }));
        let center = match phase {
            PhaseMode::Zero | PhaseMode::ZeroDouble => (applied.len() - 1) / 2,
            _ => 0,
        };
        (0..frames)
            .map(|index| {
                let at = index + edge + center;
                applied
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| *k <= at && at - k < extended.len())
                    .map(|(k, tap)| tap * extended[at - k])
                    .sum()
            })
            .collect()
    }

    /// Every phase and padding matches the direct procedure, including
    /// filters longer than the signal.
    #[test]
    fn the_overlap_save_blocks_match_direct_convolution() {
        let cancel = AtomicBool::new(false);
        for (frames, taps) in [(1500, 101), (300, 101), (60, 101), (1, 7)] {
            let input: Vec<f64> = (0..2).flat_map(|seed| signal(frames, seed)).collect();
            let block = Planar::new(&input, 2).unwrap();
            let taps = lowpass(taps);
            for phase in [
                PhaseMode::Zero,
                PhaseMode::ZeroDouble,
                PhaseMode::Minimum,
                PhaseMode::MinimumHalf,
                PhaseMode::Forward,
            ] {
                for padding in [
                    FirPadding::ReflectLimited,
                    FirPadding::Edge,
                    FirPadding::Zeros,
                    FirPadding::EdgeUnlimited,
                    FirPadding::Symmetric,
                    FirPadding::LinearRamp,
                    FirPadding::Wrap,
                    FirPadding::Mean,
                    FirPadding::Median,
                    FirPadding::Minimum,
                    FirPadding::Maximum,
                ] {
                    let filtered = fir_segment(block, &taps, phase, padding, &cancel).unwrap();
                    for (channel, row) in block.rows().enumerate() {
                        let expected = direct(row, &taps, phase, padding);
                        let worst = filtered
                            .channel(channel)
                            .iter()
                            .zip(&expected)
                            .fold(0.0_f64, |worst, (a, b)| worst.max((a - b).abs()));
                        assert!(worst < 1e-12, "{frames} {phase:?} {padding:?}: {worst:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn single_row_matches_streamed_blocks_bit_for_bit() {
        let cancel = AtomicBool::new(false);
        let taps = lowpass(31);
        for frames in [1, 19, 128, 4099] {
            let row = signal(frames, 1);
            let input = Planar::new(&row, 1).unwrap();
            for (phase, padding) in [
                (PhaseMode::Zero, FirPadding::Zeros),
                (PhaseMode::ZeroDouble, FirPadding::ReflectLimited),
                (PhaseMode::Zero, FirPadding::MirrorUnlimited),
                (PhaseMode::Forward, FirPadding::EdgeUnlimited),
                (PhaseMode::Minimum, FirPadding::Symmetric),
                (PhaseMode::MinimumHalf, FirPadding::LinearRamp),
            ] {
                let request = StreamFir {
                    options: FirApplyOptions {
                        n_fft: FirFftLength::Given(128),
                        ..FirApplyOptions::default()
                    },
                    taps: taps.clone(),
                    phase,
                    padding,
                    window_frames: 1,
                    read_ahead: 1,
                };
                let whole =
                    fir_segment_with(input, &taps, (phase, padding), &request.options, &cancel)
                        .unwrap();
                let mut streamed = Vec::new();
                fir_stream(&mut { input }, &[0], &request, &cancel, |_, window| {
                    streamed.extend_from_slice(window.samples());
                    Ok(())
                })
                .unwrap();
                assert!(
                    whole
                        .samples()
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(streamed.iter().map(|x| x.to_bits())),
                    "{frames} {phase:?} {padding:?}"
                );
            }
        }
    }

    #[test]
    fn single_row_checks_cancellation_and_nonfinite_output() {
        let row = Planar::new(&[1.0, 2.0], 1).unwrap();
        let filter = |cancel| {
            fir_segment(
                row,
                &[f64::MAX],
                PhaseMode::Forward,
                FirPadding::Zeros,
                &AtomicBool::new(cancel),
            )
        };
        assert!(matches!(filter(true), Err(DspError::Cancelled)));
        assert!(matches!(filter(false), Err(DspError::NonFinite(_))));
    }

    /// A source that keeps the worker limit each read runs under.
    struct LimitProbe(Vec<usize>);

    impl SampleSource for LimitProbe {
        fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock> {
            self.0.push(stage_workers());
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
    fn a_window_reader_thread_keeps_to_the_limit() {
        let mut source = LimitProbe(Vec::new());
        let request = StreamFir {
            options: FirApplyOptions::default(),
            taps: vec![0.25, 0.5, 0.25],
            phase: PhaseMode::Zero,
            padding: FirPadding::Zeros,
            window_frames: 32,
            read_ahead: 1,
        };
        let cancel = AtomicBool::new(false);
        with_stage_limit(&StageLimit::new(1), || {
            fir_stream(&mut source, &[0], &request, &cancel, |_, _| Ok(()))
        })
        .expect("the windows are filtered");
        assert!(!source.0.is_empty());
        assert!(source.0.iter().all(|limit| *limit == 1));
    }

    #[test]
    fn an_early_sink_error_stops_the_reader() {
        let samples = signal(4096, 0);
        let mut source = Copied(Planar::new(&samples, 1).unwrap());
        let request = StreamFir {
            options: FirApplyOptions {
                n_fft: FirFftLength::Given(8),
                ..Default::default()
            },
            taps: vec![0.25, 0.5, 0.25],
            phase: PhaseMode::Zero,
            padding: FirPadding::Zeros,
            window_frames: 1,
            read_ahead: 1,
        };
        let cancel = AtomicBool::new(false);
        let result = fir_stream(&mut source, &[0], &request, &cancel, |_, _| {
            Err(DspError::Cancelled)
        });
        assert!(matches!(result, Err(DspError::Cancelled)));
    }

    #[test]
    fn impossible_fir_buffer_sizes_are_rejected_before_allocation() {
        let options = FirApplyOptions {
            n_fft: FirFftLength::Given(usize::MAX),
            ..Default::default()
        };
        let taps = [0.25, 0.5, 0.25];
        let phase = PhaseMode::Zero;
        let pad = FirPadding::ReflectLimited;
        assert!(FirPlan::with_options(64, &taps, phase, pad, &options).is_err());
        assert!(IncrementalWindows::fir(1, usize::MAX, &taps, phase, pad, 1).is_err());
        assert!(IncrementalWindows::fir(usize::MAX, 64, &taps, phase, pad, 1).is_err());
    }

    /// Pieces and windows of every size give the whole-channel result bit for
    /// bit, including filters longer than the signal.
    #[test]
    fn samples_fed_in_pieces_give_the_whole_channel() {
        let cancel = AtomicBool::new(false);
        // Pieces never see the far end of a channel.
        let taps = lowpass(101);
        for padding in [FirPadding::Wrap, FirPadding::Mean] {
            assert!(IncrementalWindows::fir(1, 60, &taps, PhaseMode::Zero, padding, 7).is_err());
        }
        for (frames, taps) in [(5003, 301), (60, 101)] {
            let input: Vec<f64> = (0..3).flat_map(|seed| signal(frames, seed)).collect();
            let block = Planar::new(&input, 3).unwrap();
            let taps = lowpass(taps);
            for (phase, padding) in [
                (PhaseMode::Zero, FirPadding::ReflectLimited),
                (PhaseMode::Minimum, FirPadding::Edge),
                (PhaseMode::ZeroDouble, FirPadding::EdgeUnlimited),
                (PhaseMode::Forward, FirPadding::Symmetric),
                (PhaseMode::Zero, FirPadding::LinearRamp),
            ] {
                let whole = fir_segment(block, &taps, phase, padding, &cancel).unwrap();
                for (window_frames, piece) in [(1, 1), (7, 13), (700, 4999), (usize::MAX, 100_000)]
                {
                    let mut stream =
                        IncrementalWindows::fir(3, frames, &taps, phase, padding, window_frames)
                            .unwrap();
                    let fed = crate::primitives::apply::row_stream::fed_in_pieces(
                        |piece| stream.push(piece, &cancel),
                        block,
                        piece,
                    );
                    assert!(
                        fed.len() == whole.samples().len()
                            && fed
                                .iter()
                                .zip(whole.samples())
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{frames} {phase:?} in windows of {window_frames}, pieces of {piece}"
                    );
                }
            }
        }
    }

    /// Ranges computed in any order give the whole-channel result bit for bit,
    /// at both ends, in the middle, and for filters longer than the signal.
    #[test]
    fn computed_ranges_give_the_whole_channel() {
        let cancel = AtomicBool::new(false);
        for (frames, taps) in [(5003, 301), (60, 101)] {
            let input: Vec<f64> = (0..3).flat_map(|seed| signal(frames, seed)).collect();
            let block = Planar::new(&input, 3).unwrap();
            let taps = lowpass(taps);
            let (phase, padding) = (PhaseMode::Zero, FirPadding::ReflectLimited);
            let whole = fir_segment(block, &taps, phase, padding, &cancel).unwrap();
            let stream = IncrementalWindows::fir(3, frames, &taps, phase, padding, 1).unwrap();
            for wanted in [
                frames - 1..frames,
                0..1,
                frames / 2..frames / 2 + 7,
                frames / 3..frames,
                0..frames,
            ] {
                let windows = stream.whole_windows(wanted.clone());
                assert!(windows.start <= wanted.start && windows.end >= wanted.end);
                let reads = stream.source_samples(windows.clone());
                let held: Vec<f64> = block
                    .rows()
                    .flat_map(|row| row[reads.clone()].iter().copied())
                    .collect();
                let output = stream
                    .compute_range(
                        windows.clone(),
                        Planar::new(&held, 3).unwrap(),
                        reads.start,
                        &cancel,
                    )
                    .unwrap();
                for channel in 0..3 {
                    let expected = &whole.channel(channel)[windows.clone()];
                    assert!(
                        output
                            .channel(channel)
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{frames} samples, range {wanted:?}"
                    );
                }
            }
            assert!(
                matches!(
                    stream.compute_range(1..2, block, 0, &cancel),
                    Err(DspError::Invalid(_))
                ),
                "a range inside a window must be rejected"
            );
        }
    }

    /// Every window size gives the whole-channel result bit for bit, read in
    /// place or copied window by window.
    #[test]
    fn the_stream_equals_the_whole_channel() {
        let frames = 5003;
        let input: Vec<f64> = (0..3).flat_map(|seed| signal(frames, seed)).collect();
        let block = Planar::new(&input, 3).unwrap();
        let taps = lowpass(301);
        let cancel = AtomicBool::new(false);
        for (phase, padding) in [
            (PhaseMode::Zero, FirPadding::ReflectLimited),
            (PhaseMode::Minimum, FirPadding::ReflectLimited),
            (PhaseMode::Zero, FirPadding::Wrap),
            (PhaseMode::Minimum, FirPadding::Median),
        ] {
            let whole = fir_segment(block, &taps, phase, padding, &cancel).unwrap();
            for (window_frames, read_ahead) in
                [(1, 1), (700, 2), (100_000, 3), (usize::MAX, usize::MAX)]
            {
                let request = StreamFir {
                    options: FirApplyOptions::default(),
                    taps: taps.clone(),
                    phase,
                    padding,
                    window_frames,
                    read_ahead,
                };
                let mut copied = vec![0.0; input.len()];
                fir_stream(
                    &mut Copied(block),
                    &[0, 1, 2],
                    &request,
                    &cancel,
                    |start, window| {
                        for (channel, values) in window.rows().enumerate() {
                            copied[channel * frames + start..][..values.len()]
                                .copy_from_slice(values);
                        }
                        Ok(())
                    },
                )
                .unwrap();
                assert!(
                    copied
                        .iter()
                        .zip(whole.samples())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{phase:?} {padding:?} in windows of {window_frames}"
                );
                assert!(matches!(
                    fir_stream(
                        &mut Copied(block),
                        &[0, 1, 2],
                        &request,
                        &AtomicBool::new(true),
                        |_, _| Ok(())
                    ),
                    Err(DspError::Cancelled)
                ));
            }
        }
    }
}
