// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Welch's method averages the periodograms of tapered segments.
//! Segment length sets resolution. The estimator supports mean or bias-corrected
//! median averaging, density per hertz and power per frequency bin.

use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::{Detrend, DspError, Planar, Result};
use dsplib_core::{invalid, map_parallel};
use dsplib_stats::descriptive::median;
use dsplib_tapers::{Sampling, Window};
use dsplib_time_frequency::stft::frame::{Scaling, transform_frame};
use dsplib_time_frequency::{Average, Sides};

fn periodic() -> Sampling {
    Sampling::Periodic
}

/// The settings of a Welch estimate. No field is derived from the signal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpectrumOptions {
    /// Sampling rate in hertz. Sets the frequency axis and, for
    /// [`Scaling::Density`], the units.
    pub rate: f64,
    /// Samples per segment. Without zero padding, the bin spacing is `rate / segment` hertz.
    pub segment: usize,
    /// Samples each segment shares with the previous one. Must be smaller than
    /// `segment`. Half the segment is the usual choice.
    pub overlap: usize,
    /// The taper applied to each segment.
    pub window: Window,
    /// How the taper is sampled. [`Sampling::Periodic`], the default, tiles
    /// without repeating a value.
    #[serde(default = "periodic")]
    pub window_sampling: Sampling,
    /// Removed from each segment independently, before the taper.
    pub detrend: Detrend,
    /// Density or per-bin power.
    pub scaling: Scaling,
    /// Mean or median across segments.
    pub average: Average,
    /// Transform length, at least `segment`. `None` uses the segment length. A
    /// larger value zero-pads onto a finer grid. Resolution still comes from `segment`.
    pub padded_length: Option<usize>,
    /// One-sided or two-sided.
    #[serde(default)]
    pub sides: Sides,
    /// The lowest and highest frequency kept, in hertz, both included. `None`
    /// keeps every frequency.
    #[serde(default)]
    pub frequency_range: Option<[f64; 2]>,
}

impl SpectrumOptions {
    /// Returns the default settings: a Hann taper, half-segment overlap, and the
    /// mean of per-segment densities with each segment's mean removed.
    ///
    /// These match SciPy's `welch` given only a rate and a segment length.
    #[must_use]
    pub fn new(rate: f64, segment: usize) -> Self {
        Self {
            rate,
            segment,
            overlap: segment / 2,
            window: Window::Hann,
            window_sampling: Sampling::Periodic,
            detrend: Detrend::Constant,
            scaling: Scaling::Density,
            average: Average::Mean,
            padded_length: None,
            sides: Sides::OneSided,
            frequency_range: None,
        }
    }
}

/// Each segment's estimate, from [`WelchPlan::segments`] or
/// [`WelchPlan::segment_transforms`].
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentSpectra<T> {
    /// Bin frequencies in hertz, laid out as [`Spectrum::frequencies`].
    pub frequencies: Vec<f64>,
    /// Each segment's center, in seconds from the first sample.
    pub times: Vec<f64>,
    /// One value per frequency and segment, each frequency's segments together.
    pub values: Vec<T>,
}

/// A spectral estimate.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Spectrum {
    /// Bin center frequencies in hertz, in the order of [`Sides`]. Only those
    /// inside the frequency range of the settings are present.
    pub frequencies: Vec<f64>,
    /// The estimate, in the requested [`Scaling`], one value per frequency.
    pub power: Vec<f64>,
    /// How many estimates were averaged: segments for [`welch`], tapers for a
    /// multitaper estimate. For independent estimates of equal variance, the standard
    /// error of their mean decreases as the inverse square root of this count.
    pub averages: usize,
    /// Spacing of `frequencies`, in hertz.
    pub resolution: f64,
    /// For Welch, the width in hertz of a rectangular filter that passes the same white-noise
    /// power as one tapered bin. Multiply density by this width to get per-bin power.
    /// For multitaper, this is the full concentration bandwidth in hertz.
    pub noise_bandwidth: f64,
    /// How the adaptive multitaper weights ended, when they applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive: Option<AdaptiveOutcome>,
}

/// How Thomson's adaptive multitaper weights ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AdaptiveOutcome {
    /// Number of times the estimate updated the adaptive weights.
    pub iterations: usize,
    /// Whether the weights settled before
    /// [`MultitaperOptions::max_iterations`](crate::MultitaperOptions::max_iterations).
    pub converged: bool,
}

/// Segment count and transform length for a request, or why it is rejected.
fn geometry(samples: usize, options: &SpectrumOptions) -> Result<(usize, usize)> {
    if !options.rate.is_finite() || options.rate <= 0.0 {
        return Err(invalid(format!(
            "a sampling rate must be positive and finite, not {}",
            options.rate
        )));
    }
    if options.segment == 0 {
        return Err(invalid("a segment must have a positive length"));
    }
    if options.overlap >= options.segment {
        return Err(invalid(format!(
            "an overlap of {} leaves no progress through a segment of {}",
            options.overlap, options.segment
        )));
    }
    if samples < options.segment {
        return Err(invalid(format!(
            "{samples} samples cannot fill a segment of {}",
            options.segment
        )));
    }
    let fft_length = options.padded_length.unwrap_or(options.segment);
    if fft_length < options.segment {
        return Err(invalid(format!(
            "a transform length of {fft_length} cannot hold a segment of {}",
            options.segment
        )));
    }
    if let Some([low, high]) = options.frequency_range
        && !(low.is_finite() && high.is_finite() && low <= high)
    {
        return Err(invalid(format!(
            "a frequency range of {low} to {high} hertz is not finite and increasing"
        )));
    }
    let step = options.segment - options.overlap;
    Ok(((samples - options.overlap) / step, fft_length))
}

/// The downward bias of a median of segment powers.
///
/// For `count` independent exponential power estimates from Gaussian noise, the expected
/// median is a fraction of the mean. Divide by this fraction to correct the bias.
fn median_bias(count: usize) -> f64 {
    let mut bias = 1.0;
    for index in 1..=(count.saturating_sub(1) / 2) {
        let term = 2.0 * index as f64;
        bias += 1.0 / (term + 1.0) - 1.0 / term;
    }
    bias
}

/// The power of one transform bin. A one-sided bin also holds the power of its
/// negative frequency. The zero frequency has no such partner, and neither has
/// the Nyquist frequency of an even length.
fn folded_power(
    value: Complex<f64>,
    bin: usize,
    (even, bins): (bool, usize),
    scale: f64,
    sides: Sides,
) -> f64 {
    let squared = value.re * value.re + value.im * value.im;
    let power = if squared.is_finite() && (squared >= f64::MIN_POSITIVE || scale <= 1.0) {
        squared * scale
    } else {
        // The scaled power can fit even when the unscaled square overflows or underflows.
        (value * scale.sqrt()).norm_sqr()
    };
    if sides == Sides::OneSided && bin > 0 && !(even && bin == bins - 1) {
        power * 2.0
    } else {
        power
    }
}

/// Computes Welch's averaged, tapered periodogram.
///
/// [`SpectrumOptions::new`] uses a periodic Hann taper, half overlap and one-sided power
/// spectral density. For gaps shared across channels, use [`welch_channels`].
///
/// # Segments
///
/// Supply at least one full segment of finite samples. Each segment advances by
/// `segment - overlap` samples. A trailing piece shorter than `segment` is dropped.
///
/// # Errors
///
/// Returns the errors of [`WelchPlan::new`] and [`WelchPlan::spectrum`].
pub fn welch(signal: &[f64], options: &SpectrumOptions) -> Result<Spectrum> {
    WelchPlan::new(options)?.spectrum(signal)
}

/// Runs [`welch`] on each channel and splits the signals at shared gaps.
///
/// A gap is a run of NaNs at the same samples in every channel. Other NaNs and infinities in the
/// analyzed samples give that channel a NaN spectrum. Matches MNE's `psd_array_welch`.
///
/// # Errors
///
/// Returns the errors of [`WelchPlan::new`] and [`WelchPlan::spectrum`],
/// and [`DspError::Invalid`] when the channels hold nothing but gaps, or a
/// run is too short for the overlap.
pub fn welch_channels(input: Planar<'_>, options: &SpectrumOptions) -> Result<Vec<Spectrum>> {
    let plan = WelchPlan::new(options)?;
    let frames = input.frames();
    let (count, _) = geometry(frames, options)?;
    let step = options.segment - options.overlap;
    let analyzed = step * (count - 1) + options.segment;
    let gaps: Vec<bool> = input.rows().next().map_or_else(Vec::new, |row| {
        row.iter().map(|value| value.is_nan()).collect()
    });
    let aligned = gaps.contains(&true)
        && input.rows().all(|row| {
            row.iter()
                .zip(&gaps)
                .all(|(value, gap)| value.is_nan() == *gap)
        });
    let mut runs: Vec<std::ops::Range<usize>> = if aligned {
        let mut runs = Vec::new();
        let mut start = None;
        for (index, gap) in gaps.iter().chain([&true]).enumerate() {
            match (start, *gap) {
                (None, false) => start = Some(index),
                (Some(first), true) => {
                    runs.push(first..index);
                    start = None;
                }
                _ => {}
            }
        }
        if runs.is_empty() {
            return Err(invalid("every sample is a gap"));
        }
        runs
    } else {
        // Samples past the last segment are never read, even when not finite.
        std::iter::once(0..analyzed).collect()
    };
    // Each run's plan and weight.
    let mut plans = Vec::with_capacity(runs.len());
    for run in &mut runs {
        let length = run.len();
        if length < options.segment {
            if length <= options.overlap {
                return Err(invalid(format!(
                    "a run of {length} samples between gaps is too short for an overlap of {}",
                    options.overlap
                )));
            }
            let shorter = SpectrumOptions {
                segment: length,
                padded_length: Some(plan.fft_length),
                ..options.clone()
            };
            plans.push((Some(WelchPlan::new(&shorter)?), length as f64));
        } else {
            let covered = length - (length - options.overlap) % step;
            // A gap restarts the segment grid. Ignore the unused tail of each run.
            run.end = run.start + covered;
            plans.push((None, covered as f64));
        }
    }
    let total: f64 = plans.iter().map(|(_, weight)| weight).sum();
    // One worker computes a whole channel, so the bits do not depend on the
    // worker count.
    let rows: Vec<&[f64]> = input.rows().collect();
    map_parallel(&rows, |row| -> Result<Spectrum> {
        let bad = runs
            .iter()
            .any(|run| row[run.clone()].iter().any(|value| !value.is_finite()));
        if bad {
            let bins = plan.layout()?.len();
            return plan.with_power(vec![f64::NAN; bins], 0);
        }
        let mut power: Option<Vec<f64>> = None;
        let mut averages = 0;
        for (run, (shorter, weight)) in runs.iter().zip(&plans) {
            let estimate = shorter
                .as_ref()
                .unwrap_or(&plan)
                .spectrum(&row[run.clone()])?;
            averages += estimate.averages;
            // Scaling by the sample count first can overflow a finite spectrum.
            let fraction = weight / total;
            let weighted = estimate.power.iter().map(|value| value * fraction);
            match &mut power {
                Some(sum) => sum
                    .iter_mut()
                    .zip(weighted)
                    .for_each(|(sum, value)| *sum += value),
                None => power = Some(weighted.collect()),
            }
        }
        let power = power.unwrap_or_default();
        if !power.iter().all(|value| value.is_finite()) {
            return Err(DspError::NonFinite("spectrum estimate"));
        }
        plan.with_power(power, averages)
    })
}

/// The taper, the scale and the fast Fourier transform (FFT) plan of [`welch`],
/// built once for many signals with the same settings.
pub struct WelchPlan {
    options: SpectrumOptions,
    taper: Vec<f64>,
    scale: f64,
    noise_bandwidth: f64,
    fft_length: usize,
    forward: std::sync::Arc<dyn realfft::RealToComplex<f64>>,
}

fn taper_factors(options: &SpectrumOptions, taper: &[f64]) -> Option<(f64, f64)> {
    let sum: f64 = taper.iter().sum();
    let energy: f64 = taper.iter().map(|weight| weight * weight).sum();
    let gain = sum * sum;
    if gain < f64::MIN_POSITIVE || energy < f64::MIN_POSITIVE {
        return None;
    }
    // Density integrates to mean square. Spectrum scaling recovers the power
    // of an isolated tone centered on a bin.
    let density_denominator = options.rate * energy;
    let (density, bandwidth) = if density_denominator.is_finite() {
        (1.0 / density_denominator, density_denominator / gain)
    } else {
        (
            (1.0 / energy) / options.rate,
            options.rate * (energy / gain),
        )
    };
    let scale = match options.scaling {
        Scaling::Density => density,
        Scaling::Spectrum => 1.0 / gain,
    };
    (scale.is_finite() && scale > 0.0 && bandwidth.is_finite() && bandwidth > 0.0)
        .then_some((scale, bandwidth))
}

impl WelchPlan {
    /// Builds the taper, the scale and the FFT plan for `options`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `rate` is not positive and
    /// finite, when `segment` is zero, when `overlap` is not smaller than
    /// `segment`, when `padded_length` is smaller than `segment`, when the
    /// frequency range is not finite and increasing, when the taper parameters
    /// are invalid (see [`Window::values`]), or when the taper sums to zero.
    /// The scale and noise bandwidth must both be positive and finite.
    pub fn new(options: &SpectrumOptions) -> Result<Self> {
        let taper = options
            .window
            .values(options.segment, options.window_sampling)?;
        Self::with_taper(options, taper)
    }

    /// Builds the plan of [`WelchPlan::new`] with the taper given as samples.
    /// `options.window` and its sampling are not read.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the taper is not `segment` samples
    /// long or holds a NaN or infinite value, and on the other conditions of
    /// [`WelchPlan::new`].
    pub fn with_taper(options: &SpectrumOptions, mut taper: Vec<f64>) -> Result<Self> {
        let (_, fft_length) = geometry(options.segment, options)?;
        if taper.len() != options.segment {
            return Err(invalid(format!(
                "a taper of {} samples does not match a segment of {}",
                taper.len(),
                options.segment
            )));
        }
        if !taper.iter().all(|weight| weight.is_finite()) {
            return Err(invalid("a taper must be finite"));
        }
        let (scale, noise_bandwidth) = if let Some(factors) = taper_factors(options, &taper) {
            factors
        } else {
            // A common positive factor cancels from both the power and the bandwidth.
            if taper.iter().sum::<f64>() == 0.0 {
                return Err(invalid("the taper carries no gain"));
            }
            let peak = taper.iter().map(|weight| weight.abs()).fold(0.0, f64::max);
            for weight in &mut taper {
                *weight /= peak;
            }
            taper_factors(options, &taper)
                .ok_or_else(|| invalid("the taper gives no finite positive scale or bandwidth"))?
        };
        let forward = RealFftPlanner::<f64>::new().plan_fft_forward(fft_length);
        Ok(Self {
            options: options.clone(),
            taper,
            scale,
            noise_bandwidth,
            fft_length,
            forward,
        })
    }

    /// Computes the Welch estimate of `signal`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `signal` is shorter than one
    /// segment, when [`Detrend::Linear`] meets a one-sample segment, or when no
    /// frequency falls in the frequency range.
    /// Returns [`DspError::NonFinite`] when `signal` holds a NaN or
    /// infinite value, or when a trend fit or the estimate is not finite.
    /// Returns [`DspError::Kernel`] when the FFT fails.
    pub fn spectrum(&self, signal: &[f64]) -> Result<Spectrum> {
        let options = &self.options;
        let (count, fft_length) = geometry(signal.len(), options)?;
        debug_assert_eq!(fft_length, self.fft_length);
        if options.average == Average::Mean {
            let mut stream = self.stream()?;
            stream.add(signal)?;
            return stream.finish();
        }
        let mut retained = self.segment_powers(signal)?;
        let bias = median_bias(count);
        let power: Vec<f64> = retained
            .chunks_exact_mut(count)
            .map(|values| median(values) / bias)
            .collect();
        self.spectrum_of(power, count)
    }

    /// Computes each segment's estimate of [`WelchPlan::spectrum`], before the
    /// average. Matches SciPy's `spectrogram` with `mode="psd"`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`WelchPlan::spectrum`].
    pub fn segments(&self, signal: &[f64]) -> Result<SegmentSpectra<f64>> {
        let retained = self.segment_powers(signal)?;
        if !retained.iter().all(|value| value.is_finite()) {
            return Err(DspError::NonFinite("spectrum estimate"));
        }
        self.segment_layout(signal.len(), &retained, |value, _| value)
    }

    /// Computes each segment's transform, scaled by the square root of the [`Scaling`] factor.
    ///
    /// A one-sided bin leaves out its negative frequency. Each negative [`Sides::TwoSided`] bin is
    /// the conjugate of its positive one. Matches SciPy's `spectrogram` with `mode="complex"`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`WelchPlan::spectrum`].
    pub fn segment_transforms(&self, signal: &[f64]) -> Result<SegmentSpectra<Complex<f64>>> {
        let (count, _) = geometry(signal.len(), &self.options)?;
        let bins = self.fft_length / 2 + 1;
        let root = self.scale.sqrt();
        let mut retained = vec![Complex::new(0.0, 0.0); bins * count];
        self.each_segment(signal, |index, spectrum| {
            for (bin, value) in spectrum.iter().enumerate() {
                retained[bin * count + index] = value * root;
            }
        })?;
        if !retained
            .iter()
            .all(|value| value.re.is_finite() && value.im.is_finite())
        {
            return Err(DspError::NonFinite("spectrum estimate"));
        }
        self.segment_layout(signal.len(), &retained, |value, negative| {
            if negative { value.conj() } else { value }
        })
    }

    /// Runs `visit` on each segment's transform, in order.
    fn each_segment(
        &self,
        signal: &[f64],
        mut visit: impl FnMut(usize, &[Complex<f64>]),
    ) -> Result<()> {
        let options = &self.options;
        let (count, _) = geometry(signal.len(), options)?;
        if !signal.iter().all(|value| value.is_finite()) {
            return Err(DspError::NonFinite("spectrum input"));
        }
        let forward = &self.forward;
        let mut buffer = forward.make_input_vec();
        let mut spectrum = forward.make_output_vec();
        let mut scratch = forward.make_scratch_vec();
        let step = options.segment - options.overlap;
        for index in 0..count {
            let start = index * step;
            transform_frame(
                &signal[start..start + options.segment],
                &self.taper,
                options.detrend,
                forward.as_ref(),
                &mut buffer,
                &mut spectrum,
                &mut scratch,
            )?;
            visit(index, &spectrum);
        }
        Ok(())
    }

    /// Each segment's power in each one-sided bin, one bin's segments together.
    fn segment_powers(&self, signal: &[f64]) -> Result<Vec<f64>> {
        let (count, _) = geometry(signal.len(), &self.options)?;
        let bins = self.fft_length / 2 + 1;
        let even = self.fft_length.is_multiple_of(2);
        let mut retained = vec![0.0_f64; bins * count];
        self.each_segment(signal, |index, spectrum| {
            for (bin, value) in spectrum.iter().enumerate() {
                retained[bin * count + index] =
                    folded_power(*value, bin, (even, bins), self.scale, self.options.sides);
            }
        })?;
        Ok(retained)
    }

    /// One-sided per-bin segment values laid out as the frequencies of
    /// `options.sides`, with `negative` set for each negative frequency.
    fn segment_layout<T: Copy>(
        &self,
        samples: usize,
        retained: &[T],
        at: impl Fn(T, bool) -> T,
    ) -> Result<SegmentSpectra<T>> {
        let (count, _) = geometry(samples, &self.options)?;
        let layout = self.layout()?;
        let at = &at;
        let values = layout
            .iter()
            .flat_map(|&(frequency, bin)| {
                retained[bin * count..][..count]
                    .iter()
                    .map(move |value| at(*value, frequency < 0.0))
            })
            .collect::<Vec<_>>();
        let step = self.options.segment - self.options.overlap;
        let times = (0..count)
            .map(|index| {
                ((index * step) as f64 + self.options.segment as f64 / 2.0) / self.options.rate
            })
            .collect();
        Ok(SegmentSpectra {
            frequencies: layout.iter().map(|&(frequency, _)| frequency).collect(),
            times,
            values,
        })
    }

    /// Each returned frequency and the one-sided bin that holds its value, in
    /// the order of [`Sides`] and within the frequency range.
    fn layout(&self) -> Result<Vec<(f64, usize)>> {
        let fft_length = self.fft_length;
        let resolution = self.options.rate / fft_length as f64;
        let mut layout: Vec<(f64, usize)> = match self.options.sides {
            Sides::OneSided => (0..=fft_length / 2)
                .map(|bin| (bin as f64 * resolution, bin))
                .collect(),
            // Bins from `(n + 1) / 2` hold the negative frequencies, each the
            // mirror of a positive bin.
            Sides::TwoSided => (0..fft_length)
                .map(|bin| {
                    if bin < fft_length.div_ceil(2) {
                        (bin as f64 * resolution, bin)
                    } else {
                        (-((fft_length - bin) as f64) * resolution, fft_length - bin)
                    }
                })
                .collect(),
        };
        if let Some([low, high]) = self.options.frequency_range {
            layout.retain(|(frequency, _)| (low..=high).contains(frequency));
            if layout.is_empty() {
                return Err(invalid(format!(
                    "no frequency falls between {low} and {high} hertz"
                )));
            }
        }
        Ok(layout)
    }

    /// Starts a stream of [`WelchPlan::spectrum`] with the mean across segments.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the plan takes the median, which needs
    /// every segment's value.
    pub fn stream(&self) -> Result<WelchStream<'_>> {
        if self.options.average != Average::Mean {
            return Err(invalid("only the mean across segments runs on a stream"));
        }
        let spectrum = self.forward.make_output_vec();
        Ok(WelchStream {
            plan: self,
            totals: vec![0.0; spectrum.len()],
            running_mean: vec![false; spectrum.len()],
            failed: false,
            frames: 0,
            samples: 0,
            tail: Vec::new(),
            buffer: self.forward.make_input_vec(),
            spectrum,
            scratch: self.forward.make_scratch_vec(),
        })
    }

    /// The result for `power`, one value per one-sided bin, from `count`
    /// segments.
    fn spectrum_of(&self, power: Vec<f64>, count: usize) -> Result<Spectrum> {
        if !power.iter().all(|value| value.is_finite()) {
            return Err(DspError::NonFinite("spectrum estimate"));
        }
        let laid_out = self.layout()?.iter().map(|&(_, bin)| power[bin]).collect();
        self.with_power(laid_out, count)
    }

    /// A [`Spectrum`] of `power`, one value per frequency of the layout.
    fn with_power(&self, power: Vec<f64>, count: usize) -> Result<Spectrum> {
        let resolution = self.options.rate / self.fft_length as f64;
        Ok(Spectrum {
            frequencies: self
                .layout()?
                .iter()
                .map(|&(frequency, _)| frequency)
                .collect(),
            power,
            averages: count,
            resolution,
            noise_bandwidth: self.noise_bandwidth,
            adaptive: None,
        })
    }
}

/// [`WelchPlan::spectrum`], with the mean across segments, over a signal that
/// arrives in pieces. The result has the same bits as for the whole signal.
pub struct WelchStream<'a> {
    plan: &'a WelchPlan,
    totals: Vec<f64>,
    running_mean: Vec<bool>,
    failed: bool,
    frames: usize,
    samples: usize,
    tail: Vec<f64>,
    buffer: Vec<f64>,
    spectrum: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
}

impl WelchStream<'_> {
    /// Adds every whole segment of `samples` and returns the start of the next segment.
    fn run_frames(&mut self, samples: &[f64]) -> Result<usize> {
        let plan = self.plan;
        let segment = plan.options.segment;
        let step = segment - plan.options.overlap;
        let even = plan.fft_length.is_multiple_of(2);
        let bins = self.spectrum.len();
        let mut start = 0;
        while start + segment <= samples.len() {
            if let Err(error) = transform_frame(
                &samples[start..start + segment],
                &plan.taper,
                plan.options.detrend,
                plan.forward.as_ref(),
                &mut self.buffer,
                &mut self.spectrum,
                &mut self.scratch,
            ) {
                // Earlier frames in this block may already have changed the totals.
                self.failed = true;
                return Err(error);
            }
            for (bin, value) in self.spectrum.iter().enumerate() {
                let power = folded_power(*value, bin, (even, bins), plan.scale, plan.options.sides);
                let total = &mut self.totals[bin];
                if !self.running_mean[bin] {
                    let sum = *total + power;
                    if sum.is_finite() || !power.is_finite() || !total.is_finite() {
                        *total = sum;
                        continue;
                    }
                    // Keep the usual rounding until this bin's sum would overflow.
                    *total /= self.frames as f64;
                    self.running_mean[bin] = true;
                }
                *total += (power - *total) / (self.frames + 1) as f64;
            }
            self.frames += 1;
            start += step;
        }
        Ok(start)
    }

    /// Adds the next samples.
    ///
    /// A failed trend fit or FFT leaves the stream unusable. Later calls to
    /// `add` and [`Self::finish`] return [`DspError::Invalid`].
    ///
    /// # Errors
    ///
    /// Returns [`DspError::NonFinite`] when `samples` holds a NaN or infinite value,
    /// or when a trend fit is not finite. Returns [`DspError::Invalid`] when
    /// [`Detrend::Linear`] meets a one-sample segment, and [`DspError::Kernel`] when
    /// the FFT fails.
    pub fn add(&mut self, samples: &[f64]) -> Result<()> {
        if self.failed {
            return Err(invalid("a previous Welch frame failed"));
        }
        if !samples.iter().all(|value| value.is_finite()) {
            return Err(DspError::NonFinite("spectrum input"));
        }
        self.samples += samples.len();
        if self.tail.is_empty() {
            let start = self.run_frames(samples)?;
            self.tail
                .extend_from_slice(&samples[start.min(samples.len())..]);
            return Ok(());
        }
        let mut tail = std::mem::take(&mut self.tail);
        tail.extend_from_slice(samples);
        let start = self.run_frames(&tail)?;
        tail.drain(..start.min(tail.len()));
        self.tail = tail;
        Ok(())
    }

    /// Returns the estimate of everything added.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the samples do not fill one segment
    /// or a previous frame failed, and [`DspError::NonFinite`] when the estimate
    /// is not finite.
    pub fn finish(self) -> Result<Spectrum> {
        if self.failed {
            return Err(invalid("a previous Welch frame failed"));
        }
        let (count, _) = geometry(self.samples, &self.plan.options)?;
        debug_assert_eq!(count, self.frames);
        let power = self
            .totals
            .iter()
            .zip(&self.running_mean)
            .map(|(&total, &mean)| if mean { total } else { total / count as f64 })
            .collect();
        self.plan.spectrum_of(power, count)
    }
}

/// Computes a periodogram using the whole signal as one segment with zero overlap.
///
/// Other settings come from `options`. A longer record can leave large fluctuations
/// in each noise bin. [`welch`] reduces variance by averaging segments.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `signal` is empty, and otherwise
/// the errors of [`welch`].
pub fn periodogram(signal: &[f64], options: &SpectrumOptions) -> Result<Spectrum> {
    if signal.is_empty() {
        return Err(invalid("a signal needs at least one sample"));
    }
    let whole = SpectrumOptions {
        segment: signal.len(),
        overlap: 0,
        ..options.clone()
    };
    welch(signal, &whole)
}
