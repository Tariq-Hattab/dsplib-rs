// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thomson's multitaper spectrum over a set of Slepian tapers. The conventions
//! follow MNE's `psd_array_multitaper`.

use num_complex::Complex;
use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};

use crate::welch::{AdaptiveOutcome, Spectrum};
use crate::{Detrend, DspError, Result, Sampling};
use dsplib_core::invalid;
use dsplib_filter::detrend::{Fit, remove};
use dsplib_tapers::{Dpss, dpss_sampled};

/// How a multitaper estimate is scaled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MultitaperNormalization {
    /// Power per sample, the default. With unit-energy tapers, white noise of variance
    /// `v` gives about `2 v` between zero and Nyquist on the one-sided axis.
    #[default]
    Length,
    /// Power per hertz equals [`Self::Length`] divided by the sampling rate. Multiply
    /// by [`Spectrum::noise_bandwidth`] to estimate power across the smoothing band.
    Full,
}

/// The settings of a multitaper estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MultitaperOptions {
    /// Sampling rate in hertz.
    pub rate: f64,
    /// Time-bandwidth product, at least 0.5. The estimate smooths over `2 * time_bandwidth`
    /// unpadded bins. The full bandwidth in hertz is `2 * time_bandwidth * rate / length`.
    /// [`MultitaperOptions::new`] takes 4.
    pub time_bandwidth: f64,
    /// How many tapers to build, before the low-bias rule. `None` uses
    /// `2 * time_bandwidth`, rounded down.
    pub tapers: Option<usize>,
    /// Discard tapers whose concentration is `low_bias_threshold` or less. If none exceeds it,
    /// the most concentrated taper is kept.
    pub low_bias: bool,
    /// Thomson's adaptive weighting, by the data as well as the concentration of each taper.
    /// Tapers that leak more get less weight where the spectrum is small. Fewer than three
    /// tapers get the fixed weights, and [`Spectrum::adaptive`] is then `None`.
    pub adaptive: bool,
    /// What is removed from the signal before tapering.
    pub detrend: Detrend,
    /// Transform length. `None` uses the signal length. A larger value zero-pads
    /// onto a finer frequency grid without adding resolution.
    pub padded_length: Option<usize>,
    /// How the tapers are sampled. The default is [`Sampling::Periodic`].
    #[serde(default = "periodic")]
    pub sampling: Sampling,
    /// Power per sample or per hertz.
    #[serde(default)]
    pub normalization: MultitaperNormalization,
    /// The lowest frequency kept, in hertz. The adaptive weights converge over
    /// the kept frequencies only.
    #[serde(default)]
    pub min_frequency_hz: f64,
    /// The highest frequency kept, in hertz. `None` keeps up to Nyquist.
    #[serde(default)]
    pub max_frequency_hz: Option<f64>,
    /// Maximum number of updates to the adaptive weights. The default is 150.
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    /// The concentration a taper must exceed under `low_bias`. The default is 0.9.
    #[serde(default = "default_low_bias_threshold")]
    pub low_bias_threshold: f64,
    /// The adaptive weights stop once their largest mean square change falls
    /// below this. The default is 1e-10.
    #[serde(default = "default_adaptive_tolerance")]
    pub adaptive_tolerance: f64,
}

fn default_low_bias_threshold() -> f64 {
    0.9
}

fn default_adaptive_tolerance() -> f64 {
    1e-10
}

fn periodic() -> Sampling {
    Sampling::Periodic
}

fn default_max_iterations() -> usize {
    150
}

impl MultitaperOptions {
    /// Returns the default settings, which are those of MNE's `psd_array_multitaper`.
    ///
    /// The time-bandwidth product is 4, with eight tapers before the low-bias rule. The signal's
    /// mean is removed, the adaptive weights are off, and all frequencies are kept.
    #[must_use]
    pub fn new(rate: f64) -> Self {
        Self {
            rate,
            time_bandwidth: 4.0,
            tapers: None,
            low_bias: true,
            adaptive: false,
            detrend: Detrend::Constant,
            padded_length: None,
            sampling: Sampling::Periodic,
            normalization: MultitaperNormalization::Length,
            min_frequency_hz: 0.0,
            max_frequency_hz: None,
            max_iterations: default_max_iterations(),
            low_bias_threshold: default_low_bias_threshold(),
            adaptive_tolerance: default_adaptive_tolerance(),
        }
    }

    /// How many tapers to take from [`dpss_sampled`].
    fn requested(&self) -> Result<usize> {
        if !self.time_bandwidth.is_finite() || self.time_bandwidth < 0.5 {
            return Err(invalid(format!(
                "the time-bandwidth product must be finite and at least 0.5, not {}",
                self.time_bandwidth
            )));
        }
        Ok(self.tapers.unwrap_or((2.0 * self.time_bandwidth) as usize))
    }
}

/// Computes Thomson's multitaper power spectral density.
///
/// It builds the taper set and estimates the spectrum with it. For several
/// signals of one length, build a [`MultitaperPlan`] once.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `signal` is empty, and otherwise
/// the errors of [`MultitaperPlan::new`] and [`MultitaperPlan::spectrum`].
pub fn multitaper(signal: &[f64], options: &MultitaperOptions) -> Result<Spectrum> {
    if signal.is_empty() {
        return Err(invalid("a signal needs at least one sample"));
    }
    MultitaperPlan::new(signal.len(), options)?.spectrum(signal)
}

/// Computes Thomson's multitaper power spectral density with a prepared taper set.
///
/// `tapers` must be as long as `signal`. It replaces `options.time_bandwidth`,
/// `options.tapers` and `options.sampling`, which are not used.
///
/// # Errors
///
/// Returns the errors of [`MultitaperPlan::with_tapers`] and
/// [`MultitaperPlan::spectrum`].
pub fn multitaper_with(
    signal: &[f64],
    tapers: &Dpss,
    options: &MultitaperOptions,
) -> Result<Spectrum> {
    Prepared::new(tapers, options)?.spectrum(signal, tapers)
}

/// The taper set, the kept tapers and the fast Fourier transform (FFT) plan of
/// [`multitaper`], built once for many signals of one length with the same
/// settings.
pub struct MultitaperPlan {
    tapers: Dpss,
    prepared: Prepared,
}

impl MultitaperPlan {
    /// Builds the taper set for signals of `length` samples.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `options.time_bandwidth` is not
    /// finite or is below 0.5, and otherwise the errors of [`dpss_sampled`]
    /// and [`MultitaperPlan::with_tapers`].
    pub fn new(length: usize, options: &MultitaperOptions) -> Result<Self> {
        Self::with_tapers(
            dpss_sampled(
                length,
                options.time_bandwidth,
                options.requested()?,
                options.sampling,
            )?,
            options,
        )
    }

    /// Builds a plan from a prepared taper set. Its own time-bandwidth product
    /// and sampling apply.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `options.rate` is not positive
    /// and finite, when `options.padded_length` is shorter than the tapers,
    /// when the frequency range is not finite, is negative or is empty,
    /// or when adaptive weighting has no passes.
    pub fn with_tapers(tapers: Dpss, options: &MultitaperOptions) -> Result<Self> {
        let prepared = Prepared::new(&tapers, options)?;
        Ok(Self { tapers, prepared })
    }

    /// Computes the multitaper estimate of `signal`, which must be as long as the
    /// tapers.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `signal` and the tapers differ in
    /// length. Returns [`DspError::NonFinite`] when `signal` holds a NaN or
    /// infinite value, or when the trend fit or the estimate is not finite.
    /// Returns [`DspError::Kernel`] when the FFT fails.
    pub fn spectrum(&self, signal: &[f64]) -> Result<Spectrum> {
        self.prepared.spectrum(signal, &self.tapers)
    }

    /// Computes each kept taper's transform of `signal` over the kept
    /// frequencies, and the fixed taper weights.
    ///
    /// Matches MNE's `psd_array_multitaper` with `output="complex"`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`MultitaperPlan::spectrum`].
    pub fn tapered_spectra(&self, signal: &[f64]) -> Result<TaperedSpectra> {
        self.prepared.tapered_spectra(signal, &self.tapers)
    }
}

/// The complex tapered transforms of one signal.
#[derive(Debug, Clone, PartialEq)]
pub struct TaperedSpectra {
    /// The kept frequencies in hertz.
    pub frequencies: Vec<f64>,
    /// One transform per kept taper, taper after taper, each over `frequencies`.
    /// [`MultitaperNormalization::Full`] divides them by the rate.
    pub coefficients: Vec<Complex<f64>>,
    /// The square root of each kept taper's concentration.
    pub weights: Vec<f64>,
}

/// Everything about an estimate that does not depend on the signal.
struct Prepared {
    options: MultitaperOptions,
    kept: Vec<usize>,
    concentrations: Vec<f64>,
    /// Whether the adaptive weights apply: requested, with three or more tapers.
    adaptive: bool,
    /// The first and one past the last kept bin.
    band: std::ops::Range<usize>,
    fft_length: usize,
    forward: std::sync::Arc<dyn realfft::RealToComplex<f64>>,
}

impl Prepared {
    fn new(tapers: &Dpss, options: &MultitaperOptions) -> Result<Self> {
        if !options.rate.is_finite() || options.rate <= 0.0 {
            return Err(invalid(format!(
                "a sampling rate must be positive and finite, not {}",
                options.rate
            )));
        }
        let fft_length = options.padded_length.unwrap_or(tapers.length());
        if fft_length < tapers.length() {
            return Err(invalid(format!(
                "a transform length of {fft_length} cannot hold {} samples",
                tapers.length()
            )));
        }
        let lowest = options.min_frequency_hz;
        let highest = options.max_frequency_hz.unwrap_or(f64::INFINITY);
        if !lowest.is_finite() || lowest < 0.0 || highest.is_nan() {
            return Err(invalid(format!(
                "a frequency range must start at a finite frequency of zero or more and end \
                 at a number, not {lowest} to {highest} Hz"
            )));
        }
        if options.adaptive && options.max_iterations == 0 {
            return Err(invalid("adaptive weighting needs at least one pass"));
        }
        // Every bin from `lowest` to `highest` inclusive.
        let resolution = options.rate / fft_length as f64;
        let bins = fft_length / 2 + 1;
        let inside = |bin: &usize| {
            let frequency = *bin as f64 * resolution;
            frequency >= lowest && frequency <= highest
        };
        let first = (0..bins).find(inside).unwrap_or(bins);
        let end = (first..bins).find(|bin| !inside(bin)).unwrap_or(bins);
        if first == end {
            return Err(invalid(format!(
                "no frequency of the estimate lies from {lowest} to {highest} Hz"
            )));
        }
        // The low-bias rule keeps the tapers above the threshold, or the most
        // concentrated one when none exceeds it.
        let kept: Vec<usize> = if options.low_bias {
            let qualifying: Vec<usize> = tapers
                .concentrations()
                .iter()
                .enumerate()
                .filter(|(_, value)| **value > options.low_bias_threshold)
                .map(|(order, _)| order)
                .collect();
            if qualifying.is_empty() {
                vec![0]
            } else {
                qualifying
            }
        } else {
            (0..tapers.count()).collect()
        };
        let concentrations: Vec<f64> = kept
            .iter()
            .map(|order| tapers.concentrations()[*order])
            .collect();
        Ok(Self {
            options: options.clone(),
            adaptive: options.adaptive && kept.len() >= 3,
            kept,
            concentrations,
            band: first..end,
            fft_length,
            forward: RealFftPlanner::<f64>::new().plan_fft_forward(fft_length),
        })
    }

    fn tapered_spectra(&self, signal: &[f64], tapers: &Dpss) -> Result<TaperedSpectra> {
        let options = &self.options;
        if signal.len() != tapers.length() {
            return Err(invalid(format!(
                "{} samples cannot be tapered by sequences of {}",
                signal.len(),
                tapers.length()
            )));
        }
        if !signal.iter().all(|value| value.is_finite()) {
            return Err(DspError::NonFinite("multitaper input"));
        }
        let mut detrended = signal.to_vec();
        let mut fit = Fit::new(options.detrend, 1, signal.len())?;
        fit.observe(&detrended, 0);
        let trends = fit.finish(signal.len())?;
        remove(&mut detrended, 1, &trends, 0);
        let mut buffer = self.forward.make_input_vec();
        let mut spectrum = self.forward.make_output_vec();
        let mut work = self.forward.make_scratch_vec();
        let mut coefficients = Vec::with_capacity(self.kept.len() * self.band.len());
        for order in &self.kept {
            let taper = tapers
                .taper(*order)
                .ok_or_else(|| invalid("a kept taper is not in the set"))?;
            for (position, (value, weight)) in detrended.iter().zip(taper).enumerate() {
                buffer[position] = value * weight;
            }
            buffer[signal.len()..].fill(0.0);
            self.forward
                .process_with_scratch(&mut buffer, &mut spectrum, &mut work)
                .map_err(|error| DspError::Kernel(format!("forward FFT failed: {error}")))?;
            let nyquist = self.fft_length / 2;
            coefficients.extend(self.band.clone().map(|bin| {
                // The zero bin and the Nyquist bin of an even length have no
                // mirrored partner, so their power is halved.
                let edge = bin == 0 || (self.fft_length.is_multiple_of(2) && bin == nyquist);
                let value = if edge {
                    spectrum[bin] / std::f64::consts::SQRT_2
                } else {
                    spectrum[bin]
                };
                match options.normalization {
                    MultitaperNormalization::Length => value,
                    MultitaperNormalization::Full => value / options.rate,
                }
            }));
        }
        let resolution = options.rate / self.fft_length as f64;
        Ok(TaperedSpectra {
            frequencies: self
                .band
                .clone()
                .map(|bin| bin as f64 * resolution)
                .collect(),
            coefficients,
            weights: self.concentrations.iter().map(|v| v.sqrt()).collect(),
        })
    }

    fn spectrum(&self, signal: &[f64], tapers: &Dpss) -> Result<Spectrum> {
        let options = &self.options;
        if signal.len() != tapers.length() {
            return Err(invalid(format!(
                "{} samples cannot be tapered by sequences of {}",
                signal.len(),
                tapers.length()
            )));
        }
        if !signal.iter().all(|value| value.is_finite()) {
            return Err(DspError::NonFinite("multitaper input"));
        }
        let kept = &self.kept;

        let mut detrended = signal.to_vec();
        let mut fit = Fit::new(options.detrend, 1, signal.len())?;
        fit.observe(&detrended, 0);
        let trends = fit.finish(signal.len())?;
        remove(&mut detrended, 1, &trends, 0);

        let mut buffer = self.forward.make_input_vec();
        let mut spectrum = self.forward.make_output_vec();
        let mut work = self.forward.make_scratch_vec();
        let bins = spectrum.len();
        let even = self.fft_length.is_multiple_of(2);

        // One tapered transform's power per kept taper, laid out bin by bin so
        // that combining across tapers walks contiguous memory. The scale is
        // common to every taper, so the adaptive weights do not depend on it.
        let mut eigenspectra = vec![0.0_f64; bins * kept.len()];
        let scale = match options.normalization {
            MultitaperNormalization::Length => 1.0,
            MultitaperNormalization::Full => 1.0 / options.rate,
        };
        for (slot, order) in kept.iter().enumerate() {
            let taper = tapers
                .taper(*order)
                .ok_or_else(|| invalid("a kept taper is not in the set"))?;
            for (position, (value, weight)) in detrended.iter().zip(taper).enumerate() {
                buffer[position] = value * weight;
            }
            buffer[signal.len()..].fill(0.0);
            self.forward
                .process_with_scratch(&mut buffer, &mut spectrum, &mut work)
                .map_err(|error| DspError::Kernel(format!("forward FFT failed: {error}")))?;
            for (bin, value) in spectrum.iter().enumerate() {
                let mut power = value.norm_sqr() * scale;
                if bin > 0 && !(even && bin == bins - 1) {
                    power *= 2.0;
                }
                eigenspectra[bin * kept.len() + slot] = power;
            }
        }

        let fixed: Vec<f64> = self
            .concentrations
            .iter()
            .map(|value| value.sqrt())
            .collect();
        let (power, adaptive) = if self.adaptive {
            let (power, outcome) = self.adapt(&eigenspectra, &fixed);
            (power, Some(outcome))
        } else {
            let power = eigenspectra[self.band.start * kept.len()..self.band.end * kept.len()]
                .chunks_exact(kept.len())
                .map(|bin| weighted(bin, &fixed))
                .collect();
            (power, None)
        };
        if !power.iter().all(|value| value.is_finite()) {
            return Err(DspError::NonFinite("multitaper estimate"));
        }

        let resolution = options.rate / self.fft_length as f64;
        Ok(Spectrum {
            frequencies: self
                .band
                .clone()
                .map(|bin| bin as f64 * resolution)
                .collect(),
            power,
            averages: kept.len(),
            resolution,
            // The estimate smooths over the concentration band, whose full width is
            // twice the half-bandwidth.
            noise_bandwidth: 2.0 * tapers.half_bandwidth() * options.rate,
            adaptive,
        })
    }

    /// Thomson's adaptive weights, iterated over all kept bins at once until the largest mean
    /// square change of a bin's weights falls below `adaptive_tolerance`. The signal variance in
    /// the leakage term is the integral of the fixed-weight estimate over every bin.
    fn adapt(&self, eigenspectra: &[f64], fixed: &[f64]) -> (Vec<f64>, AdaptiveOutcome) {
        let count = self.kept.len();
        let bins = eigenspectra.len() / count;
        let estimate: Vec<f64> = eigenspectra
            .chunks_exact(count)
            .map(|bin| weighted(bin, fixed))
            .collect();
        // The trapezoid rule with a spacing of pi / bins, over 2 pi.
        let step = std::f64::consts::PI / bins as f64;
        let area = step * (estimate.iter().sum::<f64>() - 0.5 * (estimate[0] + estimate[bins - 1]));
        let variance = area / (2.0 * std::f64::consts::PI);

        let band = &eigenspectra[self.band.start * count..self.band.end * count];
        let bootstrap: Vec<f64> = fixed
            .iter()
            .enumerate()
            .map(|(order, weight)| if order < 2 { *weight } else { 0.0 })
            .collect();
        let mut power: Vec<f64> = band
            .chunks_exact(count)
            .map(|bin| weighted(bin, &bootstrap))
            .collect();
        let mut weights = vec![0.0_f64; band.len()];
        let mut previous = vec![0.0_f64; band.len()];
        let mut converged = false;
        let mut iterations = 0;
        while iterations < self.options.max_iterations {
            iterations += 1;
            for (row, &estimate) in weights.chunks_exact_mut(count).zip(&power) {
                for ((weight, concentration), root) in
                    row.iter_mut().zip(&self.concentrations).zip(fixed)
                {
                    *weight = root * estimate
                        / (concentration * estimate + (1.0 - concentration) * variance);
                }
            }
            let change = previous
                .chunks_exact(count)
                .zip(weights.chunks_exact(count))
                .map(|(before, after)| {
                    before
                        .iter()
                        .zip(after)
                        .map(|(b, a)| (b - a) * (b - a))
                        .sum::<f64>()
                        / count as f64
                })
                .fold(0.0_f64, f64::max);
            if change < self.options.adaptive_tolerance {
                converged = true;
                break;
            }
            for ((estimate, bin), row) in power
                .iter_mut()
                .zip(band.chunks_exact(count))
                .zip(weights.chunks_exact(count))
            {
                *estimate = weighted(bin, row);
            }
            previous.copy_from_slice(&weights);
        }
        (
            power,
            AdaptiveOutcome {
                iterations,
                converged,
            },
        )
    }
}

/// One bin's estimates combined with taper weights `w`: `sum w^2 S / sum w^2`.
fn weighted(bin: &[f64], weights: &[f64]) -> f64 {
    let numerator: f64 = bin
        .iter()
        .zip(weights)
        .map(|(power, weight)| weight * weight * power)
        .sum();
    let denominator: f64 = weights.iter().map(|weight| weight * weight).sum();
    if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = 1000.0;

    fn noise(length: usize, seed: u64) -> Vec<f64> {
        let mut state = seed | 1;
        let span = 3.0_f64.sqrt();
        (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
                span * (2.0 * unit - 1.0)
            })
            .collect()
    }

    #[test]
    fn a_prepared_taper_set_gives_the_same_answer_as_computing_one() {
        // A plan and a prepared set must give the same bits as `multitaper`.
        let signal = noise(1024, 4);
        let options = MultitaperOptions::new(RATE);
        let direct = multitaper(&signal, &options).unwrap();
        let set = dpss_sampled(
            1024,
            options.time_bandwidth,
            options.requested().unwrap(),
            options.sampling,
        )
        .unwrap();
        let shared = multitaper_with(&signal, &set, &options).unwrap();
        assert_eq!(direct.power, shared.power);
        let plan = MultitaperPlan::with_tapers(set, &options).unwrap();
        assert_eq!(plan.spectrum(&signal).unwrap().power, direct.power);
        let adaptive = MultitaperOptions {
            adaptive: true,
            ..options
        };
        let plan = MultitaperPlan::new(1024, &adaptive).unwrap();
        let other = noise(1024, 5);
        assert_eq!(
            plan.spectrum(&signal).unwrap(),
            multitaper(&signal, &adaptive).unwrap()
        );
        assert_eq!(
            plan.spectrum(&other).unwrap(),
            multitaper(&other, &adaptive).unwrap()
        );
        assert!(plan.spectrum(&signal[..1000]).is_err());
    }
}
