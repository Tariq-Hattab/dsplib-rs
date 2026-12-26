// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2017 Voytek Lab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND Apache-2.0

//! Fits a power-law background and Gaussian peaks to one or many spectra.
//! Follows Donoghue et al. (2020), Nature Neuroscience 23, 1655. Ported to Rust
//! and modified from FOOOF 1.1.1, Copyright 2017 Voytek Lab (Apache-2.0).

use rmpfit::MPFitter;

use crate::fooof::aperiodic_solver::{AperiodicProblem, converged, kernel_error, lm_config};
use crate::fooof::model::{aperiodic_at, gaussian_at, gaussians_at};
use crate::fooof::options::{AperiodicMode, SpectralParamErrorMetric, SpectralParamOptions};
use crate::fooof::preparation::{Prepared, prepare};
use crate::fooof::results::{Gaussian, PeakParams, SpectralParamFit};
use crate::{DspError, Result};
use dsplib_core::{invalid, map_parallel};
use dsplib_stats::descriptive::{pearson, quantile_sorted};
use dsplib_stats::least_squares::{LeastSquaresOptions, least_squares};

fn gauss_std_from_fwhm(fwhm: f64) -> f64 {
    fwhm / (2.0 * (2.0 * std::f64::consts::LN_2).sqrt())
}

/// The percentile `percent` of `values`, interpolated linearly between sorted
/// values.
fn percentile(values: &[f64], percent: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    quantile_sorted(&sorted, percent / 100.0)
}

fn population_std(values: &[f64]) -> f64 {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    (values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / count)
        .sqrt()
}

/// Returns the parameters inside `lower..=upper` that minimize the sum of squares of the
/// `count` residuals that `fun` writes. The error states `stage`.
fn bounded_fit<F>(
    fun: F,
    count: usize,
    start: &[f64],
    (lower, upper): (&[f64], &[f64]),
    max_evaluations: usize,
    stage: &str,
) -> Result<Vec<f64>>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let options = LeastSquaresOptions {
        max_nfev: Some(max_evaluations),
        ..LeastSquaresOptions::default()
    };
    let reason = match least_squares(fun, count, start, lower, upper, &options) {
        // Status 0 means that the search stopped at the evaluation cap.
        Ok(fit) if fit.status != 0 => return Ok(fit.x),
        Ok(_) => "the evaluation cap was reached".to_owned(),
        Err(DspError::Invalid(reason) | DspError::Kernel(reason)) => reason,
        Err(error) => return Err(error),
    };
    Err(DspError::Kernel(format!(
        "spectral parameterization failed in the {stage}: {reason}"
    )))
}

struct Fitter<'a> {
    data: &'a Prepared,
    options: &'a SpectralParamOptions,
    std_limits: (f64, f64),
}

impl Fitter<'_> {
    /// Fits the background to `target` with the solver that the bounds select.
    /// The default start is the first value of `target` and the slope of the
    /// original spectrum.
    fn simple_aperiodic_fit(
        &self,
        frequencies: &[f64],
        target: &[f64],
        start: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        let original = &self.data.log_power;
        let last = original.len() - 1;
        let mut parameters: Vec<f64> = match start {
            Some(values) => values.to_vec(),
            None => {
                // A zero start for offset or exponent counts as unset.
                let given =
                    |index: usize| self.options.aperiodic_start[index].filter(|v| *v != 0.0);
                let slope = given(2).unwrap_or_else(|| {
                    ((original[last] - original[0])
                        / (self.data.frequencies[last].log10() - self.data.frequencies[0].log10()))
                    .abs()
                });
                let offset = given(0).unwrap_or(target[0]);
                match self.options.aperiodic_mode {
                    AperiodicMode::Fixed => vec![offset, slope],
                    AperiodicMode::Knee => {
                        vec![
                            offset,
                            self.options.aperiodic_start[1].unwrap_or(0.0),
                            slope,
                        ]
                    }
                }
            }
        };
        let picks: &[usize] = match self.options.aperiodic_mode {
            AperiodicMode::Fixed => &[0, 2],
            AperiodicMode::Knee => &[0, 1, 2],
        };
        let (low, high) = (
            self.options.aperiodic_lower_bounds,
            self.options.aperiodic_upper_bounds,
        );
        if picks
            .iter()
            .any(|i| low[*i].is_some() || high[*i].is_some())
        {
            let lower: Vec<f64> = picks
                .iter()
                .map(|i| low[*i].unwrap_or(f64::NEG_INFINITY))
                .collect();
            let upper: Vec<f64> = picks
                .iter()
                .map(|i| high[*i].unwrap_or(f64::INFINITY))
                .collect();
            let mode = self.options.aperiodic_mode;
            let residuals = |params: &[f64], out: &mut [f64]| {
                for ((value, &frequency), &wanted) in out.iter_mut().zip(frequencies).zip(target) {
                    *value = aperiodic_at(frequency, params, mode) - wanted;
                }
            };
            return bounded_fit(
                residuals,
                frequencies.len(),
                &parameters,
                (&lower, &upper),
                self.options.max_evaluations,
                "aperiodic fit",
            );
        }
        let mut problem = AperiodicProblem {
            frequencies,
            data: target,
            mode: self.options.aperiodic_mode,
            config: lm_config(self.options.max_evaluations),
        };
        let status = problem
            .mpfit(&mut parameters)
            .map_err(|error| kernel_error(error, "aperiodic fit"))?;
        converged(&status.success)?;
        Ok(parameters)
    }

    /// Fits the background, flattens the spectrum by it, and fits again to the
    /// points at or under the percentile threshold.
    fn robust_aperiodic_fit(&self) -> Result<Vec<f64>> {
        let frequencies = &self.data.frequencies;
        let log_power = &self.data.log_power;
        let initial = self.simple_aperiodic_fit(frequencies, log_power, None)?;
        let flat: Vec<f64> = frequencies
            .iter()
            .zip(log_power)
            .map(|(&frequency, &value)| {
                (value - aperiodic_at(frequency, &initial, self.options.aperiodic_mode)).max(0.0)
            })
            .collect();
        let threshold = percentile(&flat, self.options.aperiodic_percentile);
        let (kept_frequencies, kept_values): (Vec<f64>, Vec<f64>) = frequencies
            .iter()
            .zip(log_power)
            .zip(&flat)
            .filter(|(_, flattened)| **flattened <= threshold)
            .map(|((&frequency, &value), _)| (frequency, value))
            .unzip();
        if kept_frequencies.len() < initial.len() {
            return Err(invalid(
                "too few points fall under the initial background fit to refit it robustly",
            ));
        }
        self.simple_aperiodic_fit(&kept_frequencies, &kept_values, Some(&initial))
    }

    /// Guesses Gaussians one at a time on the flattened spectrum. Drops those at
    /// the band edges or overlapped, and fits the rest together.
    fn fit_peaks(&self, flat: &[f64]) -> Result<Vec<Gaussian>> {
        let frequencies = &self.data.frequencies;
        let freq_res = self.data.freq_res;
        let mut residual = flat.to_vec();
        let mut guesses: Vec<Gaussian> = Vec::new();
        while self
            .options
            .max_peaks
            .is_none_or(|limit| guesses.len() < limit)
        {
            // The first maximum, or the first NaN if there is one. A knee
            // background fitted to the lower points can be undefined at the
            // lowest frequencies, and that NaN ends the search below.
            let (max_index, max_height) = residual.iter().copied().enumerate().fold(
                (0, f64::NEG_INFINITY),
                |best, (index, value)| {
                    if !best.1.is_nan() && (value > best.1 || value.is_nan()) {
                        (index, value)
                    } else {
                        best
                    }
                },
            );
            if max_height <= self.options.peak_threshold * population_std(&residual) {
                break;
            }
            // A NaN height also ends the search.
            if max_height.is_nan() || max_height <= self.options.min_peak_height {
                break;
            }
            let half_height = 0.5 * max_height;
            // The left search stops at index 1, as in FOOOF.
            let left = (1..max_index)
                .rev()
                .find(|&index| residual[index] <= half_height);
            let right =
                (max_index + 1..residual.len()).find(|&index| residual[index] <= half_height);
            let short_side = [left, right]
                .into_iter()
                .flatten()
                .map(|index| index.abs_diff(max_index))
                .min();
            let mut std_hz = match short_side {
                Some(side) => gauss_std_from_fwhm(side as f64 * 2.0 * freq_res),
                None => 0.5 * (self.options.peak_width_limits.0 + self.options.peak_width_limits.1),
            };
            std_hz = std_hz.clamp(self.std_limits.0, self.std_limits.1);
            let guess = Gaussian {
                center_hz: frequencies[max_index],
                height: max_height,
                std_hz,
            };
            for (value, &frequency) in residual.iter_mut().zip(frequencies) {
                *value -= gaussian_at(frequency, guess.center_hz, guess.height, guess.std_hz);
            }
            guesses.push(guess);
        }
        let guesses = self.drop_overlap(self.drop_edge(guesses));
        if guesses.is_empty() {
            return Ok(Vec::new());
        }
        let mut fitted = self.fit_guesses(&guesses, flat)?;
        fitted.sort_by(|a, b| a.center_hz.total_cmp(&b.center_hz));
        Ok(fitted)
    }

    /// Drops guesses whose center is within `edge_distance_std` standard
    /// deviations of either end of the band.
    fn drop_edge(&self, guesses: Vec<Gaussian>) -> Vec<Gaussian> {
        let (low, high) = self.data.range;
        guesses
            .into_iter()
            .filter(|guess| {
                let width = guess.std_hz * self.options.edge_distance_std;
                (guess.center_hz - low).abs() > width && (guess.center_hz - high).abs() > width
            })
            .collect()
    }

    /// Drops the shorter of two neighbors that overlap.
    fn drop_overlap(&self, mut guesses: Vec<Gaussian>) -> Vec<Gaussian> {
        guesses.sort_by(|a, b| a.center_hz.total_cmp(&b.center_hz));
        let bounds: Vec<(f64, f64)> = guesses
            .iter()
            .map(|guess| {
                (
                    guess.center_hz - guess.std_hz * self.options.overlap_distance_std,
                    guess.center_hz + guess.std_hz * self.options.overlap_distance_std,
                )
            })
            .collect();
        let mut dropped = vec![false; guesses.len()];
        for index in 0..guesses.len().saturating_sub(1) {
            if bounds[index].1 > bounds[index + 1].0 {
                let shorter = if guesses[index].height <= guesses[index + 1].height {
                    index
                } else {
                    index + 1
                };
                dropped[shorter] = true;
            }
        }
        guesses
            .into_iter()
            .zip(dropped)
            .filter_map(|(guess, drop)| (!drop).then_some(guess))
            .collect()
    }

    /// Fits all remaining Gaussians together to the flattened spectrum.
    fn fit_guesses(&self, guesses: &[Gaussian], flat: &[f64]) -> Result<Vec<Gaussian>> {
        let (range_low, range_high) = self.data.range;
        let mut parameters = Vec::with_capacity(guesses.len() * 3);
        let mut lower = Vec::with_capacity(guesses.len() * 3);
        let mut upper = Vec::with_capacity(guesses.len() * 3);
        for guess in guesses {
            parameters.extend([guess.center_hz, guess.height, guess.std_hz]);
            let reach = 2.0 * self.options.center_bound_std * guess.std_hz;
            // The center may move by `reach` to either side, inside the band.
            let center_low = if guess.center_hz - reach > range_low {
                guess.center_hz - reach
            } else {
                range_low
            };
            let center_high = if guess.center_hz + reach < range_high {
                guess.center_hz + reach
            } else {
                range_high
            };
            lower.extend([center_low, 0.0, self.std_limits.0]);
            upper.extend([center_high, f64::INFINITY, self.std_limits.1]);
        }
        let frequencies = &self.data.frequencies;
        // Model minus data.
        let residuals = |params: &[f64], out: &mut [f64]| {
            for ((value, &frequency), &target) in out.iter_mut().zip(frequencies).zip(flat) {
                *value = gaussians_at(frequency, params) - target;
            }
        };
        let fit = bounded_fit(
            residuals,
            frequencies.len(),
            &parameters,
            (&lower, &upper),
            self.options.max_evaluations,
            "peak fit",
        )?;
        Ok(fit
            .as_chunks::<3>()
            .0
            .iter()
            .map(|peak| Gaussian {
                center_hz: peak[0],
                height: peak[1],
                std_hz: peak[2],
            })
            .collect())
    }
}

/// Fits a power-law background and Gaussian peaks to one power spectrum.
///
/// `power` is in linear units, and the function takes its logarithm. `freq_range` trims the
/// spectrum before fitting.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the peak width limits are not
/// finite, positive and increasing, when `peak_threshold` or
/// `min_peak_height` is not finite, when `frequencies` and `power` differ in
/// length or are empty, when fewer than two nonzero frequencies remain after
/// the trim, when the frequencies are not evenly spaced, when a power value
/// is not positive, or when too few points fall under the first background
/// fit to refit it. Returns [`DspError::NonFinite`] when `frequencies` or
/// `power` holds a NaN or infinite value. Returns [`DspError::Kernel`]
/// when a least-squares fit fails or stops without converging.
pub fn fit_spectrum(
    frequencies: &[f64],
    power: &[f64],
    freq_range: Option<(f64, f64)>,
    options: &SpectralParamOptions,
) -> Result<SpectralParamFit> {
    let (width_low, width_high) = options.peak_width_limits;
    if !(width_low.is_finite()
        && width_high.is_finite()
        && 0.0 < width_low
        && width_low < width_high)
    {
        return Err(invalid("peak width limits must be positive and increasing"));
    }
    if !(options.peak_threshold.is_finite() && options.min_peak_height.is_finite()) {
        return Err(invalid("peak thresholds must be finite"));
    }
    let prepared = prepare(frequencies, power, freq_range)?;
    let fitter = Fitter {
        data: &prepared,
        options,
        std_limits: (width_low / 2.0, width_high / 2.0),
    };

    let robust = fitter.robust_aperiodic_fit()?;
    let mode = options.aperiodic_mode;
    let flat: Vec<f64> = prepared
        .frequencies
        .iter()
        .zip(&prepared.log_power)
        .map(|(&frequency, &value)| value - aperiodic_at(frequency, &robust, mode))
        .collect();
    let gaussians = fitter.fit_peaks(&flat)?;

    let flat_params: Vec<f64> = gaussians
        .iter()
        .flat_map(|g| [g.center_hz, g.height, g.std_hz])
        .collect();
    let peak_fit: Vec<f64> = prepared
        .frequencies
        .iter()
        .map(|&frequency| gaussians_at(frequency, &flat_params))
        .collect();
    let peak_removed: Vec<f64> = prepared
        .log_power
        .iter()
        .zip(&peak_fit)
        .map(|(value, peak)| value - peak)
        .collect();
    let aperiodic = fitter.simple_aperiodic_fit(&prepared.frequencies, &peak_removed, None)?;
    let aperiodic_fit: Vec<f64> = prepared
        .frequencies
        .iter()
        .map(|&frequency| aperiodic_at(frequency, &aperiodic, mode))
        .collect();
    let model: Vec<f64> = aperiodic_fit
        .iter()
        .zip(&peak_fit)
        .map(|(a, p)| a + p)
        .collect();

    let peaks = gaussians
        .iter()
        .map(|g| {
            let index = prepared
                .frequencies
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    (a.1 - g.center_hz)
                        .abs()
                        .total_cmp(&(b.1 - g.center_hz).abs())
                })
                .map_or(0, |(index, _)| index);
            PeakParams {
                center_hz: g.center_hz,
                height: model[index] - aperiodic_fit[index],
                bandwidth_hz: g.std_hz * 2.0,
            }
        })
        .collect();

    let count = model.len() as f64;
    let mean_absolute_error = prepared
        .log_power
        .iter()
        .zip(&model)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / count;
    let r_squared = pearson(&prepared.log_power, &model).powi(2);
    let squared = || {
        prepared
            .log_power
            .iter()
            .zip(&model)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / count
    };
    let error = match options.error_metric {
        SpectralParamErrorMetric::Mae => mean_absolute_error,
        SpectralParamErrorMetric::Mse => squared(),
        SpectralParamErrorMetric::Rmse => squared().sqrt(),
    };

    Ok(SpectralParamFit {
        frequencies: prepared.frequencies,
        log_power: prepared.log_power,
        aperiodic,
        gaussians,
        peaks,
        aperiodic_fit,
        peak_fit,
        model,
        r_squared,
        mean_absolute_error,
        error,
    })
}

/// Fits every spectrum on one frequency axis.
///
/// A spectrum whose fit fails keeps its error. The fits run on the worker pool and do not depend
/// on its size. Matches FOOOF's `FOOOFGroup.fit`, which stores a null model for a failed fit.
///
/// # Errors
///
/// Returns [`crate::DspError::Kernel`] when a worker thread did not finish.
pub fn fit_spectra(
    frequencies: &[f64],
    spectra: &[&[f64]],
    freq_range: Option<(f64, f64)>,
    options: &SpectralParamOptions,
) -> Result<Vec<Result<SpectralParamFit>>> {
    map_parallel(spectra, |power| -> Result<Result<SpectralParamFit>> {
        Ok(fit_spectrum(frequencies, power, freq_range, options))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reproducible, slightly rippled spectrum: background plus peaks, in
    /// linear power, on a 0.2 Hz grid.
    fn spectrum(offset: f64, exponent: f64, peaks: &[(f64, f64, f64)]) -> (Vec<f64>, Vec<f64>) {
        spectrum_with(offset, exponent, peaks, 0.01)
    }

    /// The same with a stated ripple amplitude. The ripple repeats every few
    /// bins, so with a narrow lower width limit the fit takes it for peaks.
    /// Tests about peak-free spectra use none.
    fn spectrum_with(
        offset: f64,
        exponent: f64,
        peaks: &[(f64, f64, f64)],
        ripple: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let frequencies: Vec<f64> = (0..996).map(|bin| 1.0 + 0.2 * bin as f64).collect();
        let power = frequencies
            .iter()
            .enumerate()
            .map(|(bin, &frequency)| {
                let mut log = offset - exponent * frequency.log10();
                for &(center, height, std) in peaks {
                    log += gaussian_at(frequency, center, height, std);
                }
                // Deterministic ripple of about 0.01 in log10 power.
                let wiggle = ripple * (((bin * 7919) % 101) as f64 / 50.0 - 1.0);
                10f64.powf(log + wiggle)
            })
            .collect();
        (frequencies, power)
    }

    fn line_options() -> SpectralParamOptions {
        SpectralParamOptions {
            peak_width_limits: (0.2, 12.0),
            ..SpectralParamOptions::new()
        }
    }

    #[test]
    fn a_neural_peak_and_a_line_are_found_with_their_parameters() {
        let truth = [(10.0, 0.8, 1.2), (60.0, 1.5, 0.3)];
        let (frequencies, power) = spectrum(1.0, 1.2, &truth);
        let fit = fit_spectrum(&frequencies, &power, None, &line_options()).unwrap();
        assert_eq!(fit.gaussians.len(), 2, "{:?}", fit.gaussians);
        for (found, wanted) in fit.gaussians.iter().zip(truth) {
            assert!((found.center_hz - wanted.0).abs() < 0.1, "{found:?}");
            assert!((found.height - wanted.1).abs() < 0.1, "{found:?}");
            assert!((found.std_hz - wanted.2).abs() < 0.1, "{found:?}");
        }
        assert!((fit.aperiodic[0] - 1.0).abs() < 0.1, "{:?}", fit.aperiodic);
        assert!((fit.aperiodic[1] - 1.2).abs() < 0.05, "{:?}", fit.aperiodic);
        assert!(fit.r_squared > 0.99, "{}", fit.r_squared);
    }

    #[test]
    fn a_spectrum_without_peaks_yields_none() {
        let (frequencies, power) = spectrum_with(1.0, 1.2, &[], 0.0);
        // With no height floor the fit takes even rounding error (1e-17) for
        // peaks. It is still two standard deviations of a flat residual.
        let mut options = line_options();
        options.min_peak_height = 1e-6;
        let fit = fit_spectrum(&frequencies, &power, None, &options).unwrap();
        assert!(fit.gaussians.is_empty(), "{:?}", fit.gaussians);
        assert!(fit.peak_fit.iter().all(|value| *value == 0.0));
        assert!((fit.aperiodic[1] - 1.2).abs() < 0.02, "{:?}", fit.aperiodic);
    }

    #[test]
    fn the_peak_cap_and_height_floor_limit_what_is_kept() {
        let truth = [(10.0, 0.8, 1.2), (25.0, 0.5, 1.5), (60.0, 1.5, 0.3)];
        let (frequencies, power) = spectrum(1.0, 1.2, &truth);
        let mut capped = line_options();
        capped.max_peaks = Some(1);
        let fit = fit_spectrum(&frequencies, &power, None, &capped).unwrap();
        assert_eq!(fit.gaussians.len(), 1);
        // The tallest is the line.
        assert!(
            (fit.gaussians[0].center_hz - 60.0).abs() < 0.2,
            "{:?}",
            fit.gaussians
        );
        let mut floored = line_options();
        floored.min_peak_height = 1.0;
        let fit = fit_spectrum(&frequencies, &power, None, &floored).unwrap();
        assert_eq!(fit.gaussians.len(), 1, "{:?}", fit.gaussians);
    }

    #[test]
    fn a_peak_at_the_band_edge_is_dropped() {
        let (frequencies, power) = spectrum_with(1.0, 1.2, &[(199.5, 1.0, 1.0)], 0.0);
        let fit = fit_spectrum(&frequencies, &power, None, &line_options()).unwrap();
        assert!(fit.gaussians.is_empty(), "{:?}", fit.gaussians);
    }

    #[test]
    fn a_narrow_line_is_widened_to_the_width_limit() {
        // A 0.05 Hz line on a 0.2 Hz grid is narrower than the lower limit.
        let (frequencies, power) = spectrum(1.0, 1.2, &[(60.0, 1.5, 0.05)]);
        let mut options = SpectralParamOptions::new();
        options.peak_width_limits = (0.6, 12.0);
        let fit = fit_spectrum(&frequencies, &power, None, &options).unwrap();
        for g in &fit.gaussians {
            assert!(g.std_hz >= 0.3 - 1e-9, "{g:?}");
        }
    }

    #[test]
    fn bad_input_is_rejected() {
        let (frequencies, power) = spectrum(1.0, 1.2, &[]);
        let uneven: Vec<f64> = frequencies
            .iter()
            .enumerate()
            .map(|(index, f)| if index == 40 { f + 0.05 } else { *f })
            .collect();
        let error = fit_spectrum(&uneven, &power, None, &line_options()).unwrap_err();
        assert!(error.to_string().contains("evenly spaced"), "{error}");
        let mut reversed = frequencies.clone();
        reversed.reverse();
        assert!(fit_spectrum(&reversed, &power, None, &line_options()).is_err());
        let repeated = vec![1.0; frequencies.len()];
        assert!(fit_spectrum(&repeated, &power, None, &line_options()).is_err());
        let mut negative = power.clone();
        negative[3] = -1.0;
        let error = fit_spectrum(&frequencies, &negative, None, &line_options()).unwrap_err();
        assert!(error.to_string().contains("positive"), "{error}");
        let mut bad = line_options();
        bad.peak_width_limits = (5.0, 1.0);
        assert!(fit_spectrum(&frequencies, &power, None, &bad).is_err());
    }

    #[test]
    fn a_bounded_fit_names_the_stage_and_the_reason_of_a_failure() {
        let fit = |start: f64, max_evaluations: usize| {
            bounded_fit(
                |x: &[f64], out: &mut [f64]| out[0] = x[0].exp() - 2.0,
                1,
                &[start],
                (&[-5.0], &[5.0]),
                max_evaluations,
                "peak fit",
            )
        };
        assert!((fit(0.0, 100).unwrap()[0] - 2.0_f64.ln()).abs() < 1e-7);
        for (start, max_evaluations, reason) in [
            (0.0, 1, "the evaluation cap was reached"),
            (9.0, 100, "the starting point is outside the bounds"),
        ] {
            let error = fit(start, max_evaluations).unwrap_err().to_string();
            let wanted = format!("spectral parameterization failed in the peak fit: {reason}");
            assert!(error.ends_with(&wanted), "{error}");
        }
        assert!(fit(0.0, 0).is_err());
    }

    #[test]
    fn the_percentile_interpolates_between_sorted_values() {
        // numpy.percentile([1, 2, 3, 4], 25) == 1.75
        assert!((percentile(&[4.0, 1.0, 3.0, 2.0], 25.0) - 1.75).abs() < 1e-12);
        assert_eq!(percentile(&[5.0], 0.025), 5.0);
    }
}
