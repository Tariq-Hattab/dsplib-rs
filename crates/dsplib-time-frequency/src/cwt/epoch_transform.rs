// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Morlet, multitaper and Stockwell time-frequency transforms of epochs.
//! Each function matches a function of MNE-Python, named in its documentation.

use std::f64::consts::PI;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::{DspError, Result, Sampling};
use dsplib_core::{invalid, map_parallel};
use dsplib_tapers::dpss_sampled;
use dsplib_wavelets::continuous::morlet::{WaveletBank, arange_len, cycles_for, morlet, normalize};

type C = Complex<f64>;

/// The time samples that a transform keeps. Matches MNE's `decim`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TimeSlice {
    /// First sample kept.
    #[serde(default)]
    pub start: usize,
    /// One past the last sample considered. `None` runs to the end.
    #[serde(default)]
    pub stop: Option<usize>,
    /// Keep every `step`-th sample. Use a positive step.
    pub step: usize,
}

impl TimeSlice {
    /// Keeps every `step`-th sample, from the first.
    #[must_use]
    pub fn every(step: usize) -> Self {
        Self {
            start: 0,
            stop: None,
            step,
        }
    }

    fn indices(&self, samples: usize) -> Result<Vec<usize>> {
        if self.step == 0 {
            return Err(invalid("a decimation step must be at least 1"));
        }
        let stop = self.stop.map_or(samples, |stop| stop.min(samples));
        Ok((self.start..stop).step_by(self.step).collect())
    }
}

impl Default for TimeSlice {
    fn default() -> Self {
        Self::every(1)
    }
}

/// The values that an epoch transform returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum EpochTransformOutput {
    /// Complex coefficients per epoch.
    #[default]
    Complex,
    /// Squared magnitude per epoch.
    Power,
    /// Phase angle in radians for each epoch.
    Phase,
    /// Power averaged over epochs.
    AvgPower,
    /// Inter-trial coherence.
    Itc,
    /// Averaged power in the real part and inter-trial coherence in the imaginary part.
    AvgPowerItc,
}

impl EpochTransformOutput {
    fn averaged(self) -> bool {
        matches!(self, Self::AvgPower | Self::Itc | Self::AvgPowerItc)
    }

    fn per_taper(self) -> bool {
        matches!(self, Self::Complex | Self::Phase)
    }
}

/// Settings shared by [`epoch_transform_morlet`] and [`epoch_transform_multitaper`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EpochTransformOptions {
    /// Sampling rate in hertz.
    pub sample_rate_hz: f64,
    /// Frequencies of interest in hertz, each above zero and up to Nyquist.
    pub freqs: Vec<f64>,
    /// Cycles per wavelet: one value for all frequencies or one per frequency.
    /// [`EpochTransformOptions::new`] sets 7.
    pub n_cycles: Vec<f64>,
    /// Make each wavelet's mean zero. [`EpochTransformOptions::new`] sets true.
    pub zero_mean: bool,
    /// Convolve through the fast Fourier transform (FFT). False convolves directly.
    /// [`EpochTransformOptions::new`] sets true.
    pub use_fft: bool,
    /// The time samples kept after the transform.
    #[serde(default)]
    pub decim: TimeSlice,
    /// What to return.
    #[serde(default)]
    pub output: EpochTransformOutput,
}

impl EpochTransformOptions {
    /// Sets 7 cycles, zero mean, FFT convolution, no decimation and complex output.
    /// These are MNE's defaults.
    #[must_use]
    pub fn new(sample_rate_hz: f64, freqs: Vec<f64>) -> Self {
        Self {
            sample_rate_hz,
            freqs,
            n_cycles: vec![7.0],
            zero_mean: true,
            use_fft: true,
            decim: TimeSlice::every(1),
            output: EpochTransformOutput::Complex,
        }
    }
}

/// The result of [`epoch_transform_morlet`] and [`epoch_transform_multitaper`].
#[derive(Debug, Clone, PartialEq)]
pub struct EpochTransform {
    /// Per-epoch results have shape `(epochs, channels, freqs, times)`. Multitaper complex
    /// and phase results add a taper axis after channels. Averages and inter-trial
    /// coherence have shape `(channels, freqs, times)`.
    pub shape: Vec<usize>,
    /// Row-major values. Outputs that are not complex fill the real part of each value.
    pub values: Vec<C>,
    /// Multitaper weights, `(tapers, freqs)` row-major. `None` for Morlet.
    pub weights: Option<Vec<f64>>,
}

/// The wavelets and weights of [`dpss_wavelets`].
#[derive(Debug, Clone, PartialEq)]
pub struct DpssWavelets {
    /// One bank per taper.
    pub wavelets: Vec<WaveletBank>,
    /// The square root of each taper's concentration, `[taper][frequency]`.
    pub weights: Vec<Vec<f64>>,
}

/// Returns wavelets with Slepian tapers (discrete prolate spheroidal sequences, DPSS) and
/// the square root of each taper's concentration, both as `[taper][frequency]`.
///
/// These are the wavelets of MNE's `tfr_array_multitaper`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] for an empty frequency list, a nonfinite
/// `time_bandwidth` or one below 2, an unrepresentable taper array, a wavelet
/// that cannot be normalized or the conditions of [`morlet`]. Returns it when fewer than
/// `floor(time_bandwidth - 1)` tapers have a concentration above 0.9. Also
/// returns the errors of [`dpss_sampled`].
pub fn dpss_wavelets(
    sample_rate_hz: f64,
    freqs: &[f64],
    n_cycles: &[f64],
    time_bandwidth: f64,
    zero_mean: bool,
) -> Result<DpssWavelets> {
    let cycles = cycles_for(n_cycles, freqs)?;
    if freqs.is_empty() {
        return Err(invalid("no frequency to transform"));
    }
    if !time_bandwidth.is_finite() || time_bandwidth < 2.0 {
        return Err(invalid("`time_bandwidth` must be finite and at least 2"));
    }
    let n_taps = (time_bandwidth - 1.0).floor() as usize;
    let step = 1.0 / sample_rate_hz;
    if !(step.is_finite() && step > 0.0) {
        return Err(invalid("a sample interval must be positive and finite"));
    }
    // Check every window before allocating one row per taper. Periodic tapers need
    // one extra sample during construction.
    for (&f, &count) in freqs.iter().zip(&cycles) {
        let length = arange_len(count / f, step);
        if time_bandwidth >= length as f64 {
            return Err(invalid("the taper band reaches the Nyquist frequency"));
        }
        let entries = length
            .checked_add(1)
            .and_then(|n| n.checked_mul(n_taps))
            .ok_or_else(|| invalid("taper array length overflows"))?;
        std::alloc::Layout::array::<C>(entries)
            .map_err(|_| invalid("taper array size overflows"))?;
    }
    let mut wavelets = vec![Vec::with_capacity(freqs.len()); n_taps];
    let mut weights = vec![Vec::with_capacity(freqs.len()); n_taps];
    for (&f, &this_n_cycles) in freqs.iter().zip(&cycles) {
        let t_win = this_n_cycles / f;
        let length = arange_len(t_win, step);
        let set = dpss_sampled(length, time_bandwidth / 2.0, n_taps, Sampling::Periodic)?;
        // Only tapers with a concentration above 0.9 are usable.
        let kept: Vec<usize> = (0..n_taps)
            .filter(|order| set.concentrations()[*order] > 0.9)
            .collect();
        if kept.len() < n_taps {
            return Err(invalid(format!(
                "only {} of {n_taps} tapers of {length} samples are concentrated above 0.9 at \
                 {f} Hz. Use a smaller `time_bandwidth`",
                kept.len()
            )));
        }
        for m in 0..n_taps {
            let taper = set
                .taper(m)
                .ok_or_else(|| invalid("a taper is not in the set"))?;
            let mut wavelet: Vec<C> = taper
                .iter()
                .enumerate()
                .map(|(index, weight)| {
                    let t = index as f64 * step;
                    Complex::from_polar(1.0, 2.0 * PI * f * (t - t_win / 2.0)) * weight
                })
                .collect();
            if zero_mean {
                let mean = wavelet.iter().sum::<C>() / length as f64;
                wavelet.iter_mut().for_each(|value| *value -= mean);
            }
            normalize(&mut wavelet);
            if wavelet.iter().any(|value| !value.is_finite()) {
                return Err(invalid("cannot normalize a multitaper wavelet"));
            }
            wavelets[m].push(wavelet);
            weights[m].push(set.concentrations()[m].sqrt());
        }
    }
    Ok(DpssWavelets { wavelets, weights })
}

/// Computes the Morlet wavelet transform of epochs laid out `(epochs, channels, times)`.
///
/// Matches MNE's `tfr_array_morlet`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the layout does not match `epochs`,
/// when a frequency is above Nyquist, or on the conditions of [`morlet`].
/// The first wavelet must fit the signal for FFT convolution. Every wavelet must
/// fit for direct convolution. Returns
/// [`DspError::NonFinite`] when `epochs` holds a NaN or infinite value.
pub fn epoch_transform_morlet(
    epochs: &[f64],
    n_epochs: usize,
    n_channels: usize,
    options: &EpochTransformOptions,
) -> Result<EpochTransform> {
    let n_times = epoch_length(epochs, n_epochs, n_channels)?;
    check(options, n_times, |frequency, cycles, step| {
        let sigma_t = cycles / (2.0 * PI * frequency);
        let half = arange_len(5.0 * sigma_t, step).max(1);
        half.saturating_add(half - 1)
    })?;
    let wavelets = morlet(
        options.sample_rate_hz,
        &options.freqs,
        &options.n_cycles,
        None,
        options.zero_mean,
    )?;
    compute(
        epochs,
        [n_epochs, n_channels, n_times],
        options,
        &[wavelets],
        None,
    )
}

/// Computes the multitaper transform of epochs laid out `(epochs, channels, times)`.
///
/// `time_bandwidth` gives `floor(time_bandwidth - 1)` tapers. The result holds their
/// weights. Matches MNE's `tfr_array_multitaper`, where `time_bandwidth` is 4 by default.
///
/// # Errors
///
/// The conditions of [`epoch_transform_morlet`] and [`dpss_wavelets`].
pub fn epoch_transform_multitaper(
    epochs: &[f64],
    n_epochs: usize,
    n_channels: usize,
    options: &EpochTransformOptions,
    time_bandwidth: f64,
) -> Result<EpochTransform> {
    let n_times = epoch_length(epochs, n_epochs, n_channels)?;
    check(options, n_times, |frequency, cycles, step| {
        arange_len(cycles / frequency, step)
    })?;
    let DpssWavelets { wavelets, weights } = dpss_wavelets(
        options.sample_rate_hz,
        &options.freqs,
        &options.n_cycles,
        time_bandwidth,
        options.zero_mean,
    )?;
    compute(
        epochs,
        [n_epochs, n_channels, n_times],
        options,
        &wavelets,
        Some(&weights),
    )
}

fn check(
    options: &EpochTransformOptions,
    n_times: usize,
    wavelet_length: impl Fn(f64, f64, f64) -> usize,
) -> Result<()> {
    if !(options.sample_rate_hz.is_finite() && options.sample_rate_hz > 0.0) {
        return Err(invalid("a sampling rate must be positive and finite"));
    }
    if options.freqs.is_empty() {
        return Err(invalid("no frequency to transform"));
    }
    if options.n_cycles.iter().any(|n| n.is_nan() || *n <= 0.0) {
        return Err(invalid("`n_cycles` must be positive"));
    }
    if let Some(high) = options
        .freqs
        .iter()
        .copied()
        .find(|f| *f > options.sample_rate_hz / 2.0)
    {
        return Err(invalid(format!(
            "frequency {high:.1} Hz is above the Nyquist frequency {:.1} Hz",
            options.sample_rate_hz / 2.0
        )));
    }
    // FFT convolution needs the first wavelet to fit. Direct convolution
    // needs every wavelet to fit. Check the lengths before building the bank.
    let step = 1.0 / options.sample_rate_hz;
    for (&frequency, &cycles) in options.freqs.iter().zip(options.n_cycles.iter().cycle()) {
        let length = wavelet_length(frequency, cycles, step);
        if length > n_times {
            return Err(invalid(format!(
                "a wavelet of {length} samples is longer than the signal of {n_times}. \
                 Use a longer signal or fewer cycles"
            )));
        }
        if options.use_fft {
            break;
        }
    }
    Ok(())
}

fn epoch_length(epochs: &[f64], n_epochs: usize, n_channels: usize) -> Result<usize> {
    let rows = n_epochs
        .checked_mul(n_channels)
        .ok_or_else(|| invalid("epoch and channel counts overflow"))?;
    if rows == 0 || !epochs.len().is_multiple_of(rows) {
        return Err(invalid(
            "`epochs` must hold epochs x channels x times values",
        ));
    }
    if epochs.is_empty() {
        return Err(invalid("an epoch needs at least one sample"));
    }
    Ok(epochs.len() / rows)
}

fn compute(
    epochs: &[f64],
    [n_epochs, n_channels, n_times]: [usize; 3],
    options: &EpochTransformOptions,
    wavelets: &[Vec<Vec<C>>],
    weights: Option<&[Vec<f64>]>,
) -> Result<EpochTransform> {
    let kept = options.decim.indices(n_times)?;
    let output = options.output;
    let (n_tapers, n_freqs, n_out) = (wavelets.len(), options.freqs.len(), kept.len());
    let keep_tapers = weights.is_some() && output.per_taper();
    let channels: Vec<usize> = (0..n_channels).collect();
    let per_channel = map_parallel(&channels, |&channel| -> Result<Vec<C>> {
        let rows: Vec<&[f64]> = (0..n_epochs)
            .map(|epoch| {
                let at = (epoch * n_channels + channel) * n_times;
                &epochs[at..at + n_times]
            })
            .collect();
        channel_loop(&rows, wavelets, weights, options, &kept)
    })?;
    let block = n_freqs * n_out;
    let (shape, values) = if output.averaged() {
        (
            vec![n_channels, n_freqs, n_out],
            per_channel.into_iter().flatten().collect(),
        )
    } else {
        let inner = if keep_tapers { n_tapers * block } else { block };
        let mut values = Vec::with_capacity(n_epochs * n_channels * inner);
        for epoch in 0..n_epochs {
            for channel in &per_channel {
                values.extend_from_slice(&channel[epoch * inner..(epoch + 1) * inner]);
            }
        }
        let mut shape = vec![n_epochs, n_channels];
        if keep_tapers {
            shape.push(n_tapers);
        }
        shape.extend([n_freqs, n_out]);
        (shape, values)
    };
    Ok(EpochTransform {
        shape,
        values,
        weights: weights.map(|w| w.iter().flatten().copied().collect()),
    })
}

/// The transform of one channel's epochs.
fn channel_loop(
    rows: &[&[f64]],
    wavelets: &[Vec<Vec<C>>],
    weights: Option<&[Vec<f64>]>,
    options: &EpochTransformOptions,
    kept: &[usize],
) -> Result<Vec<C>> {
    let output = options.output;
    let (n_epochs, n_tapers, n_freqs, n_out) =
        (rows.len(), wavelets.len(), options.freqs.len(), kept.len());
    let n_times = rows[0].len();
    let block = n_freqs * n_out;
    let keep_tapers = weights.is_some() && output.per_taper();
    let size = if output.averaged() {
        block
    } else if keep_tapers {
        n_epochs * n_tapers * block
    } else {
        n_epochs * block
    };
    let zero = Complex::new(0.0, 0.0);
    let mut tfrs = vec![zero; size];
    let mut tfr = vec![zero; block];
    for (taper, bank) in wavelets.iter().enumerate() {
        let convolver = Convolver::new(bank, n_times, options.use_fft)?;
        let mut plf = vec![
            zero;
            if matches!(
                output,
                EpochTransformOutput::Itc | EpochTransformOutput::AvgPowerItc
            ) {
                block
            } else {
                0
            }
        ];
        for (epoch, row) in rows.iter().enumerate() {
            convolver.same(row, kept, &mut tfr)?;
            if let Some(weights) = weights
                && !output.per_taper()
            {
                for (values, weight) in tfr.chunks_exact_mut(n_out.max(1)).zip(&weights[taper]) {
                    values.iter_mut().for_each(|value| *value *= *weight);
                }
            }
            match output {
                EpochTransformOutput::Complex => {}
                EpochTransformOutput::Power | EpochTransformOutput::AvgPower => {
                    for value in &mut tfr {
                        *value = Complex::new(value.re * value.re + value.im * value.im, 0.0);
                    }
                }
                EpochTransformOutput::Phase => {
                    for value in &mut tfr {
                        *value = Complex::new(value.im.atan2(value.re), 0.0);
                    }
                }
                EpochTransformOutput::AvgPowerItc | EpochTransformOutput::Itc => {
                    for (value, sum) in tfr.iter_mut().zip(&mut plf) {
                        let magnitude = value.re.hypot(value.im);
                        *sum += Complex::new(value.re / magnitude, value.im / magnitude);
                        *value = Complex::new(magnitude * magnitude, 0.0);
                    }
                    if output == EpochTransformOutput::Itc {
                        continue;
                    }
                }
            }
            let at = if output.averaged() {
                0
            } else if keep_tapers {
                (epoch * n_tapers + taper) * block
            } else {
                epoch * block
            };
            for (sum, value) in tfrs[at..at + block].iter_mut().zip(&tfr) {
                *sum += *value;
            }
        }
        for (sum, value) in tfrs.iter_mut().zip(&plf) {
            let coherence = value.re.hypot(value.im);
            if output == EpochTransformOutput::Itc {
                sum.re += coherence;
            } else {
                sum.im += coherence;
            }
        }
    }
    if output.averaged() {
        let count = n_epochs as f64;
        for value in &mut tfrs {
            *value = Complex::new(value.re / count, value.im / count);
        }
    }
    if let Some(weights) = weights
        && n_tapers > 1
        && !output.per_taper()
        && output != EpochTransformOutput::Itc
    {
        for (index, value) in tfrs.iter_mut().enumerate() {
            let freq = (index / n_out.max(1)) % n_freqs;
            let total: f64 = weights.iter().map(|taper| taper[freq] * taper[freq]).sum();
            value.re *= 2.0 / total;
            if output == EpochTransformOutput::AvgPowerItc {
                value.im /= n_tapers as f64;
            }
        }
    }
    Ok(tfrs)
}

/// Centered convolution with one bank of wavelets.
#[doc(hidden)]
pub struct Convolver<'a> {
    bank: &'a [Vec<C>],
    n_times: usize,
    /// The transform, its inverse and each wavelet's spectrum, with `use_fft`.
    fft: Option<Transforms>,
}

struct Transforms {
    forward: std::sync::Arc<dyn rustfft::Fft<f64>>,
    inverse: std::sync::Arc<dyn rustfft::Fft<f64>>,
    spectra: WaveletBank,
}

impl<'a> Convolver<'a> {
    #[doc(hidden)]
    pub fn new(bank: &'a [Vec<C>], n_times: usize, use_fft: bool) -> Result<Self> {
        let longest = bank.iter().map(Vec::len).max().unwrap_or(0);
        if !use_fft && longest > n_times {
            return Err(invalid(format!(
                "a wavelet of {longest} samples is longer than the signal of {n_times}. \
                 Use a longer signal or fewer cycles"
            )));
        }
        let fft = use_fft.then(|| {
            let size = (n_times + longest.max(1) - 1).next_power_of_two();
            let mut planner = FftPlanner::<f64>::new();
            let forward = planner.plan_fft_forward(size);
            let inverse = planner.plan_fft_inverse(size);
            let spectra = bank
                .iter()
                .map(|wavelet| {
                    let mut padded = vec![Complex::new(0.0, 0.0); size];
                    padded[..wavelet.len()].copy_from_slice(wavelet);
                    forward.process(&mut padded);
                    padded
                })
                .collect();
            Transforms {
                forward,
                inverse,
                spectra,
            }
        });
        Ok(Self { bank, n_times, fft })
    }

    /// Writes the centered convolution of `row` with each wavelet at the `kept` samples.
    #[doc(hidden)]
    pub fn same(&self, row: &[f64], kept: &[usize], out: &mut [C]) -> Result<()> {
        if row.iter().any(|value| !value.is_finite()) {
            return Err(DspError::NonFinite("time-frequency input"));
        }
        let n_out = kept.len();
        match &self.fft {
            Some(Transforms {
                forward,
                inverse,
                spectra,
            }) => {
                let size = spectra.first().map_or(0, Vec::len);
                let mut signal = vec![Complex::new(0.0, 0.0); size];
                for (slot, value) in signal.iter_mut().zip(row) {
                    slot.re = *value;
                }
                forward.process(&mut signal);
                let mut product = vec![Complex::new(0.0, 0.0); size];
                for (index, (wavelet, spectrum)) in self.bank.iter().zip(spectra).enumerate() {
                    for ((slot, a), b) in product.iter_mut().zip(&signal).zip(spectrum) {
                        *slot = a * b;
                    }
                    inverse.process(&mut product);
                    let start = (wavelet.len() - 1) / 2;
                    for (slot, time) in out[index * n_out..(index + 1) * n_out].iter_mut().zip(kept)
                    {
                        *slot = product[start + time] / size as f64;
                    }
                }
            }
            None => {
                for (index, wavelet) in self.bank.iter().enumerate() {
                    let start = (wavelet.len() - 1) / 2;
                    for (slot, time) in out[index * n_out..(index + 1) * n_out].iter_mut().zip(kept)
                    {
                        let k = start + time;
                        let low = (k + 1).saturating_sub(wavelet.len());
                        let high = k.min(self.n_times - 1);
                        let mut sum = Complex::new(0.0, 0.0);
                        for j in low..=high {
                            sum += wavelet[k - j] * row[j];
                        }
                        *slot = sum;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Settings of [`epoch_transform_stockwell`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StockwellOptions {
    /// Sampling rate in hertz.
    pub sample_rate_hz: f64,
    /// Lowest frequency in hertz. `None` takes the first positive bin.
    #[serde(default)]
    pub fmin: Option<f64>,
    /// Highest frequency in hertz, exclusive after snapping to a bin. `None` takes the highest bin.
    #[serde(default)]
    pub fmax: Option<f64>,
    /// Transform length. `None` takes the next power of two at or above the signal.
    #[serde(default)]
    pub n_fft: Option<usize>,
    /// Width of the Gaussian window. 1 is the classical transform.
    pub width: f64,
    /// The time samples kept.
    #[serde(default)]
    pub decim: TimeSlice,
    /// Also return the inter-trial coherence.
    #[serde(default)]
    pub return_itc: bool,
}

impl StockwellOptions {
    /// Sets no frequency limits, width 1, no decimation and no coherence.
    /// These are MNE's defaults.
    #[must_use]
    pub fn new(sample_rate_hz: f64) -> Self {
        Self {
            sample_rate_hz,
            fmin: None,
            fmax: None,
            n_fft: None,
            width: 1.0,
            decim: TimeSlice::every(1),
            return_itc: false,
        }
    }
}

/// The result of [`epoch_transform_stockwell`].
#[derive(Debug, Clone, PartialEq)]
pub struct StockwellTransform {
    /// `(channels, freqs, times)`.
    pub shape: [usize; 3],
    /// Power averaged over epochs, row-major.
    pub power: Vec<f64>,
    /// Inter-trial coherence in the same layout, when requested.
    pub itc: Option<Vec<f64>>,
    /// The frequencies in hertz.
    pub freqs: Vec<f64>,
}

/// The frequency of each FFT bin in hertz. The Nyquist bin of an even length is negative.
fn fftfreq(n: usize, sample_rate_hz: f64) -> Vec<f64> {
    let scale = 1.0 / (n as f64 * (1.0 / sample_rate_hz));
    (0..n)
        .map(|index| {
            let bin = if index < n.div_ceil(2) {
                index as f64
            } else {
                index as f64 - n as f64
            };
            bin * scale
        })
        .collect()
}

fn nearest(values: &[f64], target: f64) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if (value - target).abs() < (values[best] - target).abs() {
            best = index;
        }
    }
    best
}

/// Computes the Stockwell transform of epochs laid out `(epochs, channels, times)`.
///
/// Matches MNE's `tfr_array_stockwell`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the layout does not match `epochs`,
/// when the rate or width is nonpositive or nonfinite, when the transform size
/// overflows, when `n_fft` is a power of two below the signal length, or when the
/// decimation step is zero. Returns [`DspError::NonFinite`] when `epochs` holds a
/// NaN or infinite value.
pub fn epoch_transform_stockwell(
    epochs: &[f64],
    n_epochs: usize,
    n_channels: usize,
    options: &StockwellOptions,
) -> Result<StockwellTransform> {
    let n_times = epoch_length(epochs, n_epochs, n_channels)?;
    if !(options.sample_rate_hz.is_finite() && options.sample_rate_hz > 0.0) {
        return Err(invalid("a sampling rate must be positive and finite"));
    }
    if !(options.width.is_finite() && options.width > 0.0) {
        return Err(invalid(
            "the Stockwell window width must be positive and finite",
        ));
    }
    if epochs.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("Stockwell input"));
    }
    let kept = options.decim.indices(n_times)?;
    let n_fft = match options.n_fft {
        Some(n_fft) if n_fft.is_power_of_two() || n_times <= n_fft => {
            if n_fft < n_times {
                return Err(invalid(format!(
                    "a transform length of {n_fft} is below the signal length {n_times}"
                )));
            }
            n_fft
        }
        _ => n_times.next_power_of_two(),
    };
    std::alloc::Layout::array::<C>(n_fft)
        .map_err(|_| invalid("Stockwell transform size overflows"))?;
    let all = fftfreq(n_fft, options.sample_rate_hz);
    let fmin = options.fmin.unwrap_or_else(|| {
        all.iter()
            .copied()
            .find(|f| *f > 0.0)
            .unwrap_or(f64::INFINITY)
    });
    let fmax = options
        .fmax
        .unwrap_or_else(|| all.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let (start_f, stop_f) = (nearest(&all, fmin), nearest(&all, fmax));
    let freqs: Vec<f64> = all
        .get(start_f..stop_f.max(start_f))
        .unwrap_or(&[])
        .to_vec();
    let n_freqs = freqs.len();

    let mut planner = FftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(n_fft);
    let inverse = planner.plan_fft_inverse(n_fft);
    let mut tw: Vec<f64> = fftfreq(n_fft, options.sample_rate_hz)
        .into_iter()
        .map(|value| value / n_fft as f64)
        .collect();
    tw[1..].reverse();
    let k = options.width;
    let windows: Vec<Vec<C>> = (start_f..start_f + n_freqs)
        .map(|bin| {
            let f = bin as f64;
            let mut window: Vec<f64> = if bin == 0 {
                vec![1.0; n_fft]
            } else {
                tw.iter()
                    .map(|t| {
                        (f / ((2.0 * PI).sqrt() * k))
                            * (-0.5 * (1.0 / k.powi(2)) * f.powi(2) * t.powi(2)).exp()
                    })
                    .collect()
            };
            let total: f64 = window.iter().sum();
            window.iter_mut().for_each(|value| *value /= total);
            let mut spectrum: Vec<C> = window.iter().map(|v| Complex::new(*v, 0.0)).collect();
            forward.process(&mut spectrum);
            spectrum
        })
        .collect();

    let n_out = kept.len();
    let channels: Vec<usize> = (0..n_channels).collect();
    let results = map_parallel(
        &channels,
        |&channel| -> Result<(Vec<f64>, Option<Vec<f64>>)> {
            let spectra: Vec<Vec<C>> = (0..n_epochs)
                .map(|epoch| {
                    let at = (epoch * n_channels + channel) * n_times;
                    let mut buffer = vec![Complex::new(0.0, 0.0); n_fft];
                    for (slot, value) in buffer.iter_mut().zip(&epochs[at..at + n_times]) {
                        slot.re = *value;
                    }
                    forward.process(&mut buffer);
                    buffer
                })
                .collect();
            let mut power = vec![0.0; n_freqs * n_out];
            let mut itc = options.return_itc.then(|| vec![0.0; n_freqs * n_out]);
            let mut work = vec![Complex::new(0.0, 0.0); n_fft];
            let mut phase = vec![Complex::new(0.0, 0.0); n_out];
            for (index, window) in windows.iter().enumerate() {
                let f = start_f + index;
                let row = &mut power[index * n_out..(index + 1) * n_out];
                phase.fill(Complex::new(0.0, 0.0));
                for spectrum in &spectra {
                    for (position, (slot, weight)) in work.iter_mut().zip(window).enumerate() {
                        *slot = spectrum[(f + position) % n_fft] * weight;
                    }
                    inverse.process(&mut work);
                    for ((sum, turn), time) in row.iter_mut().zip(&mut phase).zip(&kept) {
                        let value = work[*time] / n_fft as f64;
                        let mut magnitude = value.re.hypot(value.im);
                        if magnitude == 0.0 {
                            magnitude = 1.0;
                        }
                        *turn += Complex::new(value.re / magnitude, value.im / magnitude);
                        *sum += magnitude * magnitude;
                    }
                }
                row.iter_mut().for_each(|sum| *sum /= n_epochs as f64);
                if let Some(itc) = &mut itc {
                    for (slot, turn) in itc[index * n_out..(index + 1) * n_out]
                        .iter_mut()
                        .zip(&phase)
                    {
                        let mean =
                            Complex::new(turn.re / n_epochs as f64, turn.im / n_epochs as f64);
                        *slot = mean.re.hypot(mean.im);
                    }
                }
            }
            Ok((power, itc))
        },
    )?;
    let mut power = Vec::with_capacity(n_channels * n_freqs * n_out);
    let mut itc = options
        .return_itc
        .then(|| Vec::with_capacity(n_channels * n_freqs * n_out));
    for (channel_power, channel_itc) in results {
        power.extend(channel_power);
        if let (Some(all), Some(one)) = (&mut itc, channel_itc) {
            all.extend(one);
        }
    }
    Ok(StockwellTransform {
        shape: [n_channels, n_freqs, n_out],
        power,
        itc,
        freqs,
    })
}
