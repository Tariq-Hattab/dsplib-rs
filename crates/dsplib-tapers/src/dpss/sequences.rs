// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Symmetric Slepian tapers have unit energy. Periodic tapers omit the last sample of a symmetric
//! taper that is one sample longer.

use serde::{Deserialize, Serialize};

use super::concentration::concentrations;
use super::eigensolver::{inverse_iteration, largest_tridiagonal_eigenvalues};
use super::tapers::Dpss;
use crate::{DspError, Result, Sampling};
use dsplib_core::invalid;

/// The iteration limits of the Slepian eigensolver. [`Default`] gives the limits
/// [`dpss_sampled`] uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
pub struct DpssIterations {
    /// Maximum number of bisection steps per eigenvalue. The default of 256 allows the search to
    /// reach double precision.
    pub bisection_steps: usize,
    /// Maximum number of inverse iterations per taper. The default is 16. One final iteration
    /// after convergence refines the taper.
    pub inverse_passes: usize,
}

impl Default for DpssIterations {
    fn default() -> Self {
        Self {
            bisection_steps: 256,
            inverse_passes: 16,
        }
    }
}

/// Computes the `count` most concentrated symmetric Slepian sequences of
/// `length` samples.
///
/// It is [`dpss_sampled`] with [`Sampling::Symmetric`].
///
/// # Errors
///
/// The errors of [`dpss_sampled`].
pub fn dpss(length: usize, time_bandwidth: f64, count: usize) -> Result<Dpss> {
    dpss_sampled(length, time_bandwidth, count, Sampling::Symmetric)
}

/// Computes the `count` most concentrated Slepian sequences of `length` samples.
///
/// [`Sampling::Periodic`] takes the symmetric set of `length + 1` samples with its concentrations
/// and drops the last sample. Matches SciPy's `dpss`, whose `sym` is false for the periodic form.
///
/// # Scale and signs
///
/// Symmetric tapers have unit energy and the signs of Percival and Walden. A
/// taper of even order has a positive sum, and one of odd order starts with a
/// positive lobe.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `length` is below two, when
/// `time_bandwidth` is not positive and finite, when `time_bandwidth` is
/// `length / 2` or more, when `count` is zero or larger than `length`, or on array size overflow.
/// Returns [`DspError::NonFinite`] when an eigenvalue, a taper or a
/// concentration is not finite. Returns [`DspError::Kernel`] when an FFT
/// fails.
pub fn dpss_sampled(
    length: usize,
    time_bandwidth: f64,
    count: usize,
    sampling: Sampling,
) -> Result<Dpss> {
    // The first caller builds each set while concurrent callers wait. The
    // build is deterministic, so a copy is exact. Recent sets are kept.
    const KEPT: usize = 16;
    type Entry = (
        (usize, u64, usize, bool),
        std::sync::Arc<std::sync::OnceLock<Option<Dpss>>>,
    );
    static RECENT: std::sync::Mutex<Vec<Entry>> = std::sync::Mutex::new(Vec::new());
    let periodic = sampling == Sampling::Periodic;
    let limits = DpssIterations::default();
    let key = (length, time_bandwidth.to_bits(), count, periodic);
    let cell = match RECENT.lock() {
        Ok(mut recent) => match recent.iter().find(|(k, _)| *k == key) {
            Some((_, cell)) => cell.clone(),
            None => {
                if recent.len() == KEPT {
                    recent.remove(0);
                }
                let cell = std::sync::Arc::new(std::sync::OnceLock::new());
                recent.push((key, cell.clone()));
                cell
            }
        },
        Err(_) => return build_sampled(length, time_bandwidth, count, periodic, &limits),
    };
    match cell.get_or_init(|| build_sampled(length, time_bandwidth, count, periodic, &limits).ok())
    {
        Some(set) => Ok(set.clone()),
        // Rejected requests are not kept. Building again reports why.
        None => build_sampled(length, time_bandwidth, count, periodic, &limits),
    }
}

/// Computes the tapers of [`dpss_sampled`] with other iteration limits of the
/// eigensolver. The default limits give the same bits as [`dpss_sampled`].
///
/// # Errors
///
/// The errors of [`dpss_sampled`], and [`DspError::Invalid`] when a limit is
/// zero.
pub fn dpss_sampled_with(
    length: usize,
    time_bandwidth: f64,
    count: usize,
    sampling: Sampling,
    iterations: &DpssIterations,
) -> Result<Dpss> {
    if *iterations == DpssIterations::default() {
        return dpss_sampled(length, time_bandwidth, count, sampling);
    }
    if iterations.bisection_steps == 0 || iterations.inverse_passes == 0 {
        return Err(invalid("a Slepian iteration limit must be one or more"));
    }
    let periodic = sampling == Sampling::Periodic;
    build_sampled(length, time_bandwidth, count, periodic, iterations)
}

fn build_sampled(
    length: usize,
    time_bandwidth: f64,
    count: usize,
    periodic: bool,
    iterations: &DpssIterations,
) -> Result<Dpss> {
    if length < 2 {
        return Err(invalid("a taper set needs at least two samples"));
    }
    if !time_bandwidth.is_finite() || time_bandwidth <= 0.0 {
        return Err(invalid(format!(
            "a time-bandwidth product must be positive and finite, not {time_bandwidth}"
        )));
    }
    if time_bandwidth >= length as f64 / 2.0 {
        return Err(invalid(format!(
            "a time-bandwidth product of {time_bandwidth} puts the band edge at or past \
             the Nyquist frequency for {length} samples"
        )));
    }
    if count == 0 {
        return Err(invalid("a taper set needs at least one taper"));
    }
    if count > length {
        return Err(invalid(format!(
            "{length} samples cannot carry {count} orthogonal tapers"
        )));
    }
    let full_length = length
        .checked_add(usize::from(periodic))
        .ok_or_else(|| invalid("the periodic taper length overflows"))?;
    super::checked_samples(full_length, count)?;
    if !periodic {
        return build_dpss(length, time_bandwidth, count, iterations);
    }
    let longer = build_dpss(full_length, time_bandwidth, count, iterations)?;
    Ok(Dpss {
        length,
        sampling: Sampling::Periodic,
        values: longer
            .tapers()
            .flat_map(|taper| taper[..length].iter().copied())
            .collect(),
        ..longer
    })
}

/// The symmetric set, after [`build_sampled`] checked the request.
fn build_dpss(
    length: usize,
    time_bandwidth: f64,
    count: usize,
    iterations: &DpssIterations,
) -> Result<Dpss> {
    let half_bandwidth = time_bandwidth / length as f64;

    // The tridiagonal that commutes with the concentration kernel. Its
    // eigenvectors are the tapers. Its eigenvalues differ from the
    // concentrations and are discarded.
    let center = (length as f64 - 1.0) / 2.0;
    let cosine = (2.0 * std::f64::consts::PI * half_bandwidth).cos();
    let diagonal: Vec<f64> = (0..length)
        .map(|index| {
            let offset = center - index as f64;
            offset * offset * cosine
        })
        .collect();
    let subdiagonal: Vec<f64> = (1..length)
        .map(|index| index as f64 * (length - index) as f64 / 2.0)
        .collect();

    // The most concentrated taper belongs to the largest eigenvalue.
    let eigenvalues = largest_tridiagonal_eigenvalues(
        &diagonal,
        &subdiagonal,
        count,
        iterations.bisection_steps,
    )?;
    let mut values = vec![0.0_f64; count * length];
    let mut vector = vec![0.0_f64; length];
    for order in 0..count {
        inverse_iteration(
            &diagonal,
            &subdiagonal,
            eigenvalues[order],
            &values[..order * length],
            &mut vector,
            iterations.inverse_passes,
        )?;
        values[order * length..(order + 1) * length].copy_from_slice(&vector);
    }
    if !values.iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("Slepian tapers"));
    }
    fix_signs(&mut values, length);

    let concentrations = concentrations(&values, length, half_bandwidth)?;
    Ok(Dpss {
        length,
        time_bandwidth,
        half_bandwidth,
        sampling: Sampling::Symmetric,
        concentrations,
        values,
    })
}

/// Applies Percival and Walden's sign convention in place.
fn fix_signs(values: &mut [f64], length: usize) {
    // An odd taper starts very near zero, so its sign comes from the first
    // sample above a threshold.
    let threshold = (1.0 / length as f64).max(1e-7);
    for (order, taper) in values.chunks_exact_mut(length).enumerate() {
        let negative = if order.is_multiple_of(2) {
            taper.iter().sum::<f64>() < 0.0
        } else {
            taper
                .iter()
                .find(|value| *value * *value > threshold)
                .is_some_and(|value| *value < 0.0)
        };
        if negative {
            for value in taper.iter_mut() {
                *value = -*value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_iteration_limits_are_settings_and_the_defaults_change_nothing() {
        let (length, time_bandwidth, count) = (200, 4.0, 7);
        for sampling in [Sampling::Symmetric, Sampling::Periodic] {
            let base = dpss_sampled(length, time_bandwidth, count, sampling).unwrap();
            let run = |bisection_steps, inverse_passes| {
                let limits = DpssIterations {
                    bisection_steps,
                    inverse_passes,
                };
                dpss_sampled_with(length, time_bandwidth, count, sampling, &limits)
            };
            assert_eq!(run(256, 16).unwrap(), base);
            // Higher limits are never reached, so nothing changes.
            assert_eq!(run(1000, 50).unwrap(), base);
            // Ten halvings leave each eigenvalue a thousandth of the range wide.
            assert_ne!(run(10, 16).unwrap(), base);
            // One pass from the fixed start is not yet the taper.
            assert_ne!(run(256, 1).unwrap(), base);
            assert!(run(0, 16).is_err());
            assert!(run(256, 0).is_err());
        }
    }
}
