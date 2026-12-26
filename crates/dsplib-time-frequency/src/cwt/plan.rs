// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The plan of a continuous wavelet transform (CWT): the wavelet responses, the fast
//! Fourier transform (FFT) plans and the transform of one channel.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::coefficients::{dimensions, validate_block};
use crate::cwt::executor::{CwtExecutor, CwtStreamExecutor};
use crate::pool::{WorkerStates, worker_pool};
use crate::{
    CwtWavelet, DspError, Planar, Result, TimeFrequencyAxis, TimeFrequencyExecution,
    TimeFrequencyLimits, TimeFrequencyMetadata, TimeFrequencyResult, WaveletFamily,
};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;

/// Gain convention of the wavelet kernels of a [`CwtPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CwtNormalization {
    /// At every scale, peak gain is 2 for analytic wavelets and 1 for all others.
    /// A real-valued on-grid cosine at an analytic passband peak keeps its
    /// amplitude. This is the peak-amplitude convention.
    PeakAmplitude,
    /// Each discrete circular kernel has `sum(|kernel|²) = 1`. The norm of the
    /// continuous wavelet can differ.
    UnitEnergy,
}

/// How the segment is extended before the circular FFT convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "boundary", rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum CwtBoundary {
    /// No extension: the segment wraps around. `fft_samples` must equal the
    /// segment length.
    Periodic,
    /// Zeros at both ends.
    Zero {
        /// Samples added at each end.
        pad_samples: usize,
    },
    /// Reflection about each end sample with the sign flipped about its value.
    /// Matches MNE's `reflect_limited` padding.
    OddReflect {
        /// Samples added at each end. Must be below the segment length.
        pad_samples: usize,
    },
}

/// The cone of influence of Torrence and Compo (1998), Table 1.
///
/// Its periods are Fourier-equivalent wavelengths. They differ from the inverse of the plan's
/// peak frequencies. The width is approximate for [`WaveletFamily::AnalyticMorlet`].
#[derive(Debug, Clone, PartialEq)]
pub struct ClassicalCoi {
    /// Edge distance required at each requested frequency, in seconds.
    pub widths_seconds: Vec<f64>,
    /// Fourier-equivalent period of each requested scale, in seconds.
    pub periods_seconds: Vec<f64>,
    /// Longest Fourier-equivalent period inside the cone at each sample. It is zero at
    /// both ends. A period is inside when it is at most this value.
    pub boundary_period_seconds: Vec<f64>,
    /// Samples at least one width away from both ends of the original segment. A periodic
    /// boundary reports the same geometric cone. For a periodic signal the cone does not
    /// mark edge contamination.
    pub interior_times: Vec<Range<usize>>,
}

/// Settings of a continuous wavelet transform (CWT).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CwtOptions {
    /// Sampling rate in hertz.
    pub sample_rate_hz: f64,
    /// Strictly increasing positive passband peaks, strictly below Nyquist.
    pub frequencies_hz: Vec<f64>,
    /// Gain convention of each analysis kernel.
    pub normalization: CwtNormalization,
    /// Extension of the segment before the convolution.
    pub boundary: CwtBoundary,
    /// Exact FFT length. [`CwtBoundary::Periodic`] requires the segment length. The other
    /// boundaries require at least `samples + 2 * pad_samples`, and zeros fill the rest.
    pub fft_samples: usize,
    /// Share of each kernel's energy allowed outside its radius about lag zero.
    /// An interior range keeps the samples at least that radius from both ends
    /// of the segment, with or without padding.
    pub edge_energy_fraction: f64,
}

/// A CWT plan fixes the sample count and channel count.
///
/// It gives one complex coefficient per channel, frequency and time. Transform the parts
/// of a discontinuous recording separately. [`Self::with_wavelet`] takes a custom wavelet.
///
/// ```no_run
/// use std::sync::atomic::AtomicBool;
/// use dsplib_time_frequency::{
///     CwtBoundary, CwtNormalization, CwtOptions, CwtPlan, DspError, Planar, TimeFrequencyLimits,
///     TimeFrequencyResult, WaveletFamily,
/// };
/// fn analyze(input: Planar<'_>, rate: f64,
///     frequencies: Vec<f64>, limits: &TimeFrequencyLimits,
///     cancel: &AtomicBool) -> Result<TimeFrequencyResult, DspError> {
///     let options = CwtOptions {
///         sample_rate_hz: rate, frequencies_hz: frequencies,
///         normalization: CwtNormalization::PeakAmplitude,
///         boundary: CwtBoundary::Periodic, fft_samples: input.frames(),
///         edge_energy_fraction: 0.01,
///     };
///     let plan = CwtPlan::new(input.frames(), input.channels(), &options,
///         WaveletFamily::GeneralizedMorse { beta: 20.0, gamma: 3.0 },
///         limits, cancel)?;
///     plan.transform(input, cancel)
/// }
/// ```
pub struct CwtPlan {
    pub(crate) options: CwtOptions,
    wavelet_name: &'static str,
    builtin_wavelet: Option<WaveletFamily>,
    mother_peak: f64,
    coi_buffer_limit: u64,
    pub(crate) samples: usize,
    pub(crate) channels: usize,
    values: usize,
    output_limit: u64,
    pub(crate) responses: Vec<Vec<Complex<f64>>>,
    response_storage: CwtResponseStorage,
    response_factors: Vec<f64>,
    interior: Vec<Range<usize>>,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}

/// Choose whether the plan stores the wavelet response at each frequency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CwtResponseStorage {
    /// Keep one response per frequency in memory.
    Cached,
    /// Compute each response when it is needed, by the same formulas, and store none.
    Regenerate,
}

impl CwtPlan {
    /// Builds a plan for `channels` channels of `samples` samples with a built-in
    /// wavelet and a dense result.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set. Returns the errors of
    /// the [`CwtWavelet`] methods. Returns [`DspError::Invalid`] in these cases:
    ///
    /// - `sample_rate_hz` is not positive and finite, or `edge_energy_fraction` is
    ///   outside `(0, 1)`.
    /// - The time axis or the padding overflows.
    /// - `fft_samples` is below `samples` plus both pads, or differs from `samples`
    ///   with [`CwtBoundary::Periodic`].
    /// - The pad of [`CwtBoundary::OddReflect`] is not below `samples`.
    /// - The sample, channel, frequency or FFT count is zero or above its limit.
    /// - The result arrays exceed `max_output_bytes`.
    /// - A frequency is not finite, positive, below Nyquist and above the one before it.
    /// - A plan array or the FFT scratch exceeds `max_buffer_bytes`.
    /// - A scaled response is not finite or is nonzero at zero frequency.
    /// - A scaled response of an analytic wavelet is nonzero at a negative frequency.
    /// - A scaled response has zero energy on the FFT grid or overflows when normalized.
    pub fn new(
        samples: usize,
        channels: usize,
        options: &CwtOptions,
        wavelet: WaveletFamily,
        limits: &TimeFrequencyLimits,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        let mut plan = Self::with_wavelet(samples, channels, options, &wavelet, limits, cancel)?;
        plan.builtin_wavelet = Some(wavelet);
        Ok(plan)
    }

    /// Builds a plan that streams its rows to a sink. It skips the check of the result
    /// arrays against `max_output_bytes`. [`CwtPlan::transform`] and [`CwtPlan::executor`]
    /// apply that check when called.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`CwtPlan::new`], except the check of the result
    /// arrays against `max_output_bytes`.
    pub fn new_streaming(
        samples: usize,
        channels: usize,
        options: &CwtOptions,
        wavelet: WaveletFamily,
        limits: &TimeFrequencyLimits,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        Self::new_streaming_with_storage(
            samples,
            channels,
            options,
            wavelet,
            limits,
            cancel,
            CwtResponseStorage::Cached,
        )
    }

    /// Builds the plan of [`CwtPlan::new_streaming`] with an explicit response storage.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`CwtPlan::new_streaming`].
    pub fn new_streaming_with_storage(
        samples: usize,
        channels: usize,
        options: &CwtOptions,
        wavelet: WaveletFamily,
        limits: &TimeFrequencyLimits,
        cancel: &AtomicBool,
        storage: CwtResponseStorage,
    ) -> Result<Self> {
        let mut plan = Self::with_wavelet_geometry(
            samples,
            channels,
            options,
            &wavelet,
            limits,
            cancel,
            (false, storage),
        )?;
        plan.builtin_wavelet = Some(wavelet);
        Ok(plan)
    }

    /// Builds the plan of [`CwtPlan::new`] with a caller-supplied wavelet.
    /// [`CwtPlan::wavelet_name`] returns its name, and [`CwtPlan::builtin_wavelet`]
    /// returns `None`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`CwtPlan::new`]. Returns
    /// [`DspError::Invalid`] when the peak of `wavelet` is not positive
    /// and finite.
    pub fn with_wavelet(
        samples: usize,
        channels: usize,
        options: &CwtOptions,
        wavelet: &dyn CwtWavelet,
        limits: &TimeFrequencyLimits,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        Self::with_wavelet_geometry(
            samples,
            channels,
            options,
            wavelet,
            limits,
            cancel,
            (true, CwtResponseStorage::Cached),
        )
    }

    fn with_wavelet_geometry(
        samples: usize,
        channels: usize,
        options: &CwtOptions,
        wavelet: &dyn CwtWavelet,
        limits: &TimeFrequencyLimits,
        cancel: &AtomicBool,
        mode: (bool, CwtResponseStorage),
    ) -> Result<Self> {
        cancelled(cancel)?;
        if !(options.sample_rate_hz.is_finite()
            && options.sample_rate_hz > 0.0
            && options.edge_energy_fraction.is_finite()
            && options.edge_energy_fraction > 0.0
            && options.edge_energy_fraction < 1.0)
        {
            return Err(invalid(
                "CWT needs a positive sampling rate and edge fraction strictly between 0 and 1",
            ));
        }
        if !(samples.saturating_sub(1) as f64 / options.sample_rate_hz).is_finite() {
            return Err(invalid("CWT time axis overflows"));
        }
        let pad = padding(options.boundary);
        let extended = pad
            .checked_mul(2)
            .and_then(|n| samples.checked_add(n))
            .ok_or_else(|| invalid("CWT padding overflows"))?;
        if options.fft_samples < extended
            || (matches!(options.boundary, CwtBoundary::Periodic) && options.fft_samples != samples)
            || (matches!(options.boundary, CwtBoundary::OddReflect { .. }) && pad >= samples)
        {
            return Err(invalid(
                "the CWT FFT length does not fit the segment and its padding, or a reflected pad is not below the segment length",
            ));
        }
        let n = options.fft_samples;
        let frequencies = options.frequencies_hz.len();
        let values = if mode.0 {
            dimensions(samples, channels, frequencies, samples, n, limits)?
        } else {
            crate::coefficients::stream_dimensions(
                samples,
                channels,
                frequencies,
                samples,
                n,
                limits,
            )?
        };
        if options
            .frequencies_hz
            .iter()
            .any(|f| !f.is_finite() || *f <= 0.0 || *f >= options.sample_rate_hz / 2.0)
            || options.frequencies_hz.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(invalid(
                "CWT frequencies must be strictly increasing, finite, positive, and below the Nyquist frequency",
            ));
        }
        wavelet.validate(limits)?;
        let peak = wavelet.peak_angular_frequency()?;
        if !(peak.is_finite() && peak > 0.0) {
            return Err(invalid("the wavelet peak must be positive and finite"));
        }
        // Each response row, impulse, spectrum and product is one n-element
        // complex vector. Each array is checked against the limit separately.
        for (count, width, name) in [
            (n, 16, "CWT complex array"),
            (n, 8, "CWT angular-frequency array"),
            (frequencies, 8, "CWT stored frequencies"),
            (
                frequencies,
                std::mem::size_of::<Range<usize>>(),
                "CWT interior ranges",
            ),
            (
                frequencies,
                std::mem::size_of::<Vec<Complex<f64>>>(),
                "CWT response descriptors",
            ),
        ] {
            check_array_bytes(count, width, limits.max_buffer_bytes, name)?;
        }
        if matches!(options.boundary, CwtBoundary::OddReflect { .. }) {
            check_array_bytes(extended, 8, limits.max_buffer_bytes, "CWT reflected signal")?;
        }
        let mut planner = FftPlanner::<f64>::new();
        let forward = planner.plan_fft_forward(n);
        let inverse = planner.plan_fft_inverse(n);
        let scratch_len = forward
            .get_inplace_scratch_len()
            .max(inverse.get_inplace_scratch_len());
        check_array_bytes(scratch_len, 16, limits.max_buffer_bytes, "CWT FFT scratch")?;
        let mut responses = Vec::with_capacity(if mode.1 == CwtResponseStorage::Cached {
            frequencies
        } else {
            0
        });
        let mut response_factors = Vec::with_capacity(frequencies);
        let mut interior = Vec::with_capacity(frequencies);
        let mut scratch = vec![Complex::new(0.0, 0.0); scratch_len];
        let mut impulse = vec![Complex::new(0.0, 0.0); n];
        let mut omegas = vec![0.0; n];
        for &frequency in &options.frequencies_hz {
            cancelled(cancel)?;
            let scale_samples = peak * options.sample_rate_hz / (std::f64::consts::TAU * frequency);
            if !scale_samples.is_finite() {
                return Err(invalid("CWT scale overflows"));
            }
            for (k, omega) in omegas.iter_mut().enumerate() {
                // The Nyquist bin of an even length counts as negative.
                let bin = if k < n.div_ceil(2) {
                    k as f64
                } else {
                    k as f64 - n as f64
                };
                *omega = scale_samples * std::f64::consts::TAU * bin / n as f64;
            }
            let mut response = vec![Complex::new(0.0, 0.0); n];
            wavelet.fill_analysis_response(&omegas, &mut response)?;
            // A real-valued discrete kernel has a real-valued self-conjugate Nyquist bin.
            if !wavelet.is_analytic() && n.is_multiple_of(2) {
                response[n / 2].im = 0.0;
            }
            if response[0] != Complex::new(0.0, 0.0)
                || response
                    .iter()
                    .any(|v| !v.re.is_finite() || !v.im.is_finite())
            {
                return Err(invalid(
                    "a wavelet response must be finite and exactly zero at zero frequency",
                ));
            }
            if wavelet.is_analytic()
                && response[n.div_ceil(2)..]
                    .iter()
                    .any(|v| *v != Complex::new(0.0, 0.0))
            {
                return Err(invalid(
                    "an analytic wavelet must have an exactly zero response at negative frequencies",
                ));
            }
            let mut peak_response = [Complex::new(0.0, 0.0)];
            wavelet.fill_analysis_response(&[peak], &mut peak_response)?;
            let peak_magnitude = peak_response[0].norm();
            let energy: f64 = response.iter().map(|v| v.norm_sqr()).sum::<f64>() / n as f64;
            if !(energy.is_finite()
                && energy > 0.0
                && peak_magnitude.is_finite()
                && peak_magnitude > 0.0)
            {
                return Err(invalid(
                    "the wavelet has zero or non-finite energy on this FFT grid. Use a longer FFT or another frequency band",
                ));
            }
            let factor = match options.normalization {
                CwtNormalization::PeakAmplitude => {
                    if wavelet.is_analytic() {
                        2.0 / peak_magnitude
                    } else {
                        1.0 / peak_magnitude
                    }
                }
                CwtNormalization::UnitEnergy => energy.sqrt().recip(),
            };
            response_factors.push(factor);
            for value in &mut response {
                *value *= factor;
                if !(value.re.is_finite() && value.im.is_finite()) {
                    return Err(invalid("wavelet normalization overflows"));
                }
            }
            impulse.copy_from_slice(&response);
            inverse.process_with_scratch(&mut impulse, &mut scratch);
            let total: f64 = impulse.iter().map(|v| v.norm_sqr()).sum();
            if !(total.is_finite() && total > 0.0) {
                return Err(invalid(
                    "normalized wavelet impulse energy is zero or non-finite",
                ));
            }
            let target = total * (1.0 - options.edge_energy_fraction);
            let mut retained = impulse[0].norm_sqr();
            let mut radius = 0;
            while retained < target && radius < n / 2 {
                radius += 1;
                retained += impulse[radius].norm_sqr();
                if n - radius != radius {
                    retained += impulse[n - radius].norm_sqr();
                }
            }
            interior.push(if radius < samples.saturating_sub(radius) {
                radius..samples - radius
            } else {
                0..0
            });
            if mode.1 == CwtResponseStorage::Cached {
                responses.push(response);
            }
        }
        Ok(Self {
            options: options.clone(),
            wavelet_name: wavelet.name(),
            builtin_wavelet: None,
            mother_peak: peak,
            coi_buffer_limit: limits.max_buffer_bytes,
            samples,
            channels,
            values,
            output_limit: limits.max_output_bytes,
            responses,
            response_storage: mode.1,
            response_factors,
            interior,
            forward,
            inverse,
        })
    }

    /// The options the plan was built with.
    pub fn options(&self) -> &CwtOptions {
        &self.options
    }
    /// The [`CwtWavelet::name`] of the wavelet.
    pub fn wavelet_name(&self) -> &'static str {
        self.wavelet_name
    }
    /// The built-in family, or `None` for a plan from
    /// [`CwtPlan::with_wavelet`].
    pub fn builtin_wavelet(&self) -> Option<WaveletFamily> {
        self.builtin_wavelet
    }

    /// Where the plan keeps its responses.
    pub fn response_storage(&self) -> CwtResponseStorage {
        self.response_storage
    }

    /// Bytes of the stored response arrays and normalization factors.
    /// Excludes FFT planner metadata, allocator overhead and executor workspace.
    pub fn response_bank_bytes(&self) -> u64 {
        self.responses
            .iter()
            .map(|row| row.len() as u64 * 16)
            .sum::<u64>()
            + self.response_factors.len() as u64 * 8
    }

    pub(crate) fn response_into(
        &self,
        frequency: usize,
        omegas: &mut [f64],
        output: &mut [Complex<f64>],
    ) -> Result<()> {
        if let Some(response) = self.responses.get(frequency) {
            output.copy_from_slice(response);
            return Ok(());
        }
        let wavelet = self
            .builtin_wavelet
            .ok_or_else(|| invalid("regenerated responses need a built-in wavelet"))?;
        let n = self.options.fft_samples;
        let scale = self.mother_peak * self.options.sample_rate_hz
            / (std::f64::consts::TAU * self.options.frequencies_hz[frequency]);
        for (k, omega) in omegas.iter_mut().enumerate() {
            let bin = if k < n.div_ceil(2) {
                k as f64
            } else {
                k as f64 - n as f64
            };
            *omega = scale * std::f64::consts::TAU * bin / n as f64;
        }
        wavelet.fill_analysis_response(omegas, output)?;
        if !wavelet.is_analytic() && n.is_multiple_of(2) {
            output[n / 2].im = 0.0;
        }
        for value in output {
            *value *= self.response_factors[frequency];
        }
        Ok(())
    }

    /// Returns the cone of influence of Torrence and Compo (1998). It covers Morlet, Paul,
    /// real-valued Gaussian derivative and Mexican hat wavelets. The cone starts at the
    /// ends of the original segment, and the normalization does not change it.
    ///
    /// # Method
    ///
    /// For Morlet, the period of a sinusoid that gives the strongest response
    /// differs from the inverse peak frequency (Torrence and Compo, Table 1).
    ///
    /// ```text
    /// T = 4 pi s / (w + sqrt(w^2 + 2))
    /// d = sqrt(2) s
    /// ```
    ///
    /// where:
    ///
    /// - `s` is the wavelet scale in seconds.
    /// - `w` is the dimensionless Morlet parameter `omega0`.
    /// - `T` is the equivalent Fourier period in seconds.
    /// - `d` is the approximate distance from either edge in seconds.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the plan wavelet is not a
    /// built-in [`WaveletFamily::AnalyticMorlet`], [`WaveletFamily::Paul`],
    /// [`WaveletFamily::GaussianDerivative`] or [`WaveletFamily::MexicanHat`],
    /// when the time boundary exceeds `max_buffer_bytes`, or when a width, a
    /// period or the boundary is not finite.
    pub fn classical_coi(&self) -> Result<ClassicalCoi> {
        use std::f64::consts::{SQRT_2, TAU};
        let (width_factor, period_factor) = match self.builtin_wavelet {
            Some(WaveletFamily::AnalyticMorlet { omega0 }) => {
                (SQRT_2, 2.0 * TAU / (omega0 + omega0.hypot(SQRT_2)))
            }
            Some(WaveletFamily::Paul { order }) => {
                (1.0 / SQRT_2, 2.0 * TAU / (2.0 * order as f64 + 1.0))
            }
            Some(WaveletFamily::GaussianDerivative { order }) => {
                (SQRT_2, TAU / (order as f64 + 0.5).sqrt())
            }
            Some(WaveletFamily::MexicanHat) => (SQRT_2, TAU / 2.5_f64.sqrt()),
            _ => {
                return Err(invalid(
                    "the classical cone of influence is not defined for this wavelet. Use the `interior_times` of the transform result",
                ));
            }
        };
        check_array_bytes(
            self.samples,
            8,
            self.coi_buffer_limit,
            "cone of influence boundary",
        )?;
        // The checks at plan construction bound the frequency and range arrays.
        let mut widths_seconds = Vec::with_capacity(self.options.frequencies_hz.len());
        let mut periods_seconds = Vec::with_capacity(widths_seconds.capacity());
        let mut interior_times = Vec::with_capacity(widths_seconds.capacity());
        for frequency in &self.options.frequencies_hz {
            let scale = self.mother_peak / (TAU * frequency);
            let width = width_factor * scale;
            let period = period_factor * scale;
            let radius = width * self.options.sample_rate_hz;
            if !(width.is_finite() && period.is_finite() && radius.is_finite()) {
                return Err(invalid("the classical cone of influence overflows"));
            }
            let last = self.samples - 1;
            let range = if radius > last as f64 / 2.0 {
                0..0
            } else {
                let first = radius.ceil() as usize;
                first..self.samples - first
            };
            widths_seconds.push(width);
            periods_seconds.push(period);
            interior_times.push(range);
        }
        let boundary_period_seconds: Vec<f64> = (0..self.samples)
            .map(|i| {
                i.min(self.samples - 1 - i) as f64 / self.options.sample_rate_hz
                    * (period_factor / width_factor)
            })
            .collect();
        if boundary_period_seconds.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "the boundary of the classical cone of influence overflows",
            ));
        }
        Ok(ClassicalCoi {
            widths_seconds,
            periods_seconds,
            boundary_period_seconds,
            interior_times,
        })
    }

    /// Computes the CWT of planar `input` on the calling thread.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set. Otherwise
    /// returns the errors of [`CwtPlan::executor`] and
    /// [`CwtExecutor::transform`].
    pub fn transform(&self, input: Planar<'_>, cancel: &AtomicBool) -> Result<TimeFrequencyResult> {
        cancelled(cancel)?;
        let input = validate_block(input, self.channels, self.samples)?;
        let mut executor = self.executor(&TimeFrequencyExecution::serial())?;
        executor.run(input, cancel)?;
        Ok(executor.result)
    }

    /// The axes of the plan's output: the plan's frequencies, and one time
    /// per sample from zero.
    pub fn metadata(&self) -> TimeFrequencyMetadata {
        TimeFrequencyMetadata {
            channels: self.channels,
            frequencies_hz: self.options.frequencies_hz.clone(),
            times: TimeFrequencyAxis {
                count: self.samples,
                first_sample: 0.0,
                hop_samples: 1,
                sample_rate_hz: self.options.sample_rate_hz,
            },
            interior_times: self.interior.clone(),
            uncovered_tail_samples: 0,
        }
    }

    /// Returns the cache key of `input` under this plan's geometry, options and built-in
    /// wavelet.
    ///
    /// # Custom wavelets
    ///
    /// For a plan from [`CwtPlan::with_wavelet`], call
    /// [`time_frequency_cache_key`](crate::time_frequency_cache_key) with a description
    /// that identifies the wavelet and its version.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `input` does not
    /// have the plan's shape, when the plan came from
    /// [`CwtPlan::with_wavelet`], or when the options cannot be serialized.
    /// Returns [`DspError::NonFinite`] when `input` holds a NaN or
    /// infinite value.
    #[cfg(feature = "arrow")]
    pub fn cache_key(&self, input: Planar<'_>) -> Result<String> {
        let input = validate_block(input, self.channels, self.samples)?;
        let wavelet = self.builtin_wavelet.ok_or_else(|| {
            invalid(
                "a custom wavelet has no automatic cache key. Pass a description of the transform to `time_frequency_cache_key`",
            )
        })?;
        let description = serde_json::to_vec(&(
            "cwt-rustfft-6.4.1-v1",
            self.samples,
            self.channels,
            &self.options,
            wavelet,
        ))
        .map_err(|e| invalid(e.to_string()))?;
        Ok(crate::time_frequency_cache_key(input, &description))
    }

    /// Builds a serial executor that streams rows to a sink without a coefficient
    /// matrix in memory. Each convolution covers the whole segment.
    pub fn stream_executor(&self) -> CwtStreamExecutor<'_> {
        CwtStreamExecutor {
            plan: self,
            state: self.worker(),
        }
    }

    /// Builds an executor that streams rows to a sink from a private thread pool. It
    /// reads at most one channel per worker at a time. The sink must be [`Send`].
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `execution.workers` is zero,
    /// when more than one worker runs with a zero `worker_stack_bytes`, or
    /// when the channel list, one source batch or the worker states exceed
    /// `max_buffer_bytes`. Returns [`DspError::Kernel`] when the worker
    /// pool cannot start.
    pub fn parallel_stream_executor(
        &self,
        execution: &TimeFrequencyExecution,
    ) -> Result<crate::CwtParallelStreamExecutor<'_>> {
        crate::cwt::stream::CwtParallelStreamExecutor::new(self, execution, self.coi_buffer_limit)
    }

    /// Builds an executor that runs the plan on an OpenCL device.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] in these cases:
    ///
    /// - `batch_scales`, a pipeline field, `threads_per_group` or `max_device_buffers`
    ///   is zero.
    /// - `resident_response_scales` is smaller than one scale batch.
    /// - The buffer sizes overflow.
    /// - The mapped host memory and scratch exceed `max_host_bytes`.
    ///
    /// Returns [`DspError::Kernel`] when the device has another UUID, when a buffer
    /// exceeds a limit of the device or of `options`, or when an OpenCL or VkFFT call
    /// fails. When every response fits on the device, the constructor builds the
    /// wavelet responses and returns their errors.
    #[cfg(feature = "opencl")]
    pub fn opencl_executor(
        &self,
        options: &crate::cwt::gpu::opencl::OpenClCwtOptions,
    ) -> Result<crate::cwt::gpu::opencl::OpenClCwtExecutor<'_>> {
        crate::cwt::gpu::opencl::OpenClCwtExecutor::new(self, options)
    }

    /// Builds an executor that runs the plan on a CUDA device.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] in these cases:
    ///
    /// - `batch_scales`, a pipeline field or `threads_per_block` is zero.
    /// - `resident_response_scales` is smaller than one scale batch.
    /// - The buffer sizes overflow.
    /// - The pinned host memory and scratch or the kernel image exceed `max_host_bytes`.
    /// - `threads_per_block` exceeds the device limit.
    /// - The device arrays and FFT workspace exceed `max_device_bytes`.
    ///
    /// Returns [`DspError::Kernel`] when the CUDA driver, cuFFT or the runtime compiler
    /// NVRTC is missing, when the device has another UUID, or when a CUDA call fails.
    /// When every response fits on the device, the constructor builds the wavelet
    /// responses and returns their errors.
    #[cfg(feature = "cuda")]
    pub fn cuda_executor(
        &self,
        options: &crate::cwt::gpu::cuda::CudaCwtOptions,
    ) -> Result<crate::cwt::gpu::cuda::CudaCwtExecutor<'_>> {
        crate::cwt::gpu::cuda::CudaCwtExecutor::new(self, options)
    }

    pub(crate) fn worker(&self) -> CwtWorker {
        let n = self.options.fft_samples;
        CwtWorker {
            omegas: vec![
                0.0;
                if self.response_storage == CwtResponseStorage::Regenerate {
                    n
                } else {
                    0
                }
            ],
            spectrum: vec![Complex::new(0.0, 0.0); n],
            product: vec![Complex::new(0.0, 0.0); n],
            scratch: vec![
                Complex::new(0.0, 0.0);
                self.forward
                    .get_inplace_scratch_len()
                    .max(self.inverse.get_inplace_scratch_len())
            ],
            extended: Vec::with_capacity(
                if matches!(self.options.boundary, CwtBoundary::OddReflect { .. }) {
                    self.samples + 2 * padding(self.options.boundary)
                } else {
                    0
                },
            ),
        }
    }

    /// Allocates the worker buffers and the result once. Each transform
    /// borrows its result until the next call. Copy it to keep it longer.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the result arrays exceed
    /// `max_output_bytes`, when `execution.workers` is zero, when more than
    /// one worker runs with a zero `worker_stack_bytes`, or when the worker
    /// states exceed `max_buffer_bytes`. Returns [`DspError::Kernel`] when
    /// the worker pool cannot start.
    pub fn executor(&self, execution: &TimeFrequencyExecution) -> Result<CwtExecutor<'_>> {
        crate::coefficients::dense_dimensions(
            self.values,
            self.options.frequencies_hz.len(),
            self.samples,
            self.output_limit,
        )?;
        let workers = execution.resolve(self.channels)?;
        let states = WorkerStates::new(workers, self.coi_buffer_limit, || self.worker())?;
        let result = TimeFrequencyResult {
            channels: self.channels,
            frequencies_hz: self.options.frequencies_hz.clone(),
            times_seconds: (0..self.samples)
                .map(|t| t as f64 / self.options.sample_rate_hz)
                .collect(),
            coefficients: vec![Complex::new(0.0, 0.0); self.values],
            interior_times: self.interior.clone(),
            uncovered_tail_samples: 0,
        };
        Ok(CwtExecutor {
            plan: self,
            states,
            result,
            pool: worker_pool(workers, execution.worker_stack_bytes)?,
        })
    }

    pub(super) fn channel(
        &self,
        signal: &[f64],
        output: &mut [Complex<f64>],
        state: &mut CwtWorker,
        cancel: &AtomicBool,
    ) -> Result<()> {
        self.channel_rows(signal, state, cancel, |frequency, values| {
            let start = frequency * self.samples;
            output[start..start + self.samples].copy_from_slice(values);
            Ok(())
        })
    }

    pub(crate) fn channel_rows(
        &self,
        signal: &[f64],
        state: &mut CwtWorker,
        cancel: &AtomicBool,
        mut emit: impl FnMut(usize, &[Complex<f64>]) -> Result<()>,
    ) -> Result<()> {
        let n = self.options.fft_samples;
        let pad = padding(self.options.boundary);
        let reciprocal = 1.0 / n as f64;
        let CwtWorker {
            spectrum,
            product,
            scratch,
            extended,
            omegas,
        } = state;
        cancelled(cancel)?;
        fill_padded_signal(signal, self.options.boundary, spectrum, extended)?;
        self.forward.process_with_scratch(spectrum, scratch);
        for frequency in 0..self.options.frequencies_hz.len() {
            cancelled(cancel)?;
            if self.response_storage == CwtResponseStorage::Cached {
                for ((value, sample), filter) in product
                    .iter_mut()
                    .zip(spectrum.iter())
                    .zip(&self.responses[frequency])
                {
                    *value = sample * filter;
                }
            } else {
                self.response_into(frequency, omegas, product)?;
                for (value, sample) in product.iter_mut().zip(spectrum.iter()) {
                    *value = sample * *value;
                }
            }
            self.inverse.process_with_scratch(product, scratch);
            let row = &mut product[pad..pad + self.samples];
            for value in row.iter_mut() {
                *value *= reciprocal;
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err(DspError::NonFinite("CWT output"));
                }
            }
            emit(frequency, row)?;
        }
        Ok(())
    }
}

pub(crate) fn fill_padded_signal(
    signal: &[f64],
    boundary: CwtBoundary,
    spectrum: &mut [Complex<f64>],
    extended: &mut Vec<f64>,
) -> Result<()> {
    let pad = padding(boundary);
    spectrum.fill(Complex::new(0.0, 0.0));
    match boundary {
        CwtBoundary::OddReflect { .. } => {
            dsplib_filter::primitives::transients::padding::reflect_limited_into(
                signal, pad, extended,
            );
            for (slot, value) in spectrum.iter_mut().zip(extended.iter()) {
                slot.re = *value;
            }
        }
        _ => {
            for (slot, value) in spectrum[pad..pad + signal.len()].iter_mut().zip(signal) {
                slot.re = *value;
            }
        }
    }
    if spectrum.iter().any(|v| !v.re.is_finite()) {
        return Err(DspError::NonFinite("CWT padding"));
    }
    Ok(())
}

pub(crate) struct CwtWorker {
    omegas: Vec<f64>,
    spectrum: Vec<Complex<f64>>,
    product: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
    extended: Vec<f64>,
}

fn padding(boundary: CwtBoundary) -> usize {
    match boundary {
        CwtBoundary::Periodic => 0,
        CwtBoundary::Zero { pad_samples } | CwtBoundary::OddReflect { pad_samples } => pad_samples,
    }
}
