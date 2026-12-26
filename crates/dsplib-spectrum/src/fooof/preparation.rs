// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2017 Voytek Lab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND Apache-2.0

//! Checks, trims and repairs spectra before a fit.
//! Follows Donoghue et al. (2020), Nature Neuroscience 23, 1655. Ported to Rust
//! and modified from FOOOF 1.1.1, Copyright 2017 Voytek Lab (Apache-2.0).

use crate::{DspError, Result};
use dsplib_core::invalid;
use dsplib_stats::descriptive::median;

/// The prepared spectrum and everything a fit reads from it.
pub(crate) struct Prepared {
    pub frequencies: Vec<f64>,
    pub log_power: Vec<f64>,
    pub freq_res: f64,
    pub range: (f64, f64),
}

pub(crate) fn prepare(
    frequencies: &[f64],
    power: &[f64],
    freq_range: Option<(f64, f64)>,
) -> Result<Prepared> {
    if frequencies.len() != power.len() || frequencies.is_empty() {
        return Err(invalid(format!(
            "{} frequencies and {} power values cannot be fitted",
            frequencies.len(),
            power.len()
        )));
    }
    if !(frequencies.iter().all(|value| value.is_finite())
        && power.iter().all(|value| value.is_finite()))
    {
        return Err(DspError::NonFinite("spectrum to parameterize"));
    }
    let mut kept: Vec<(f64, f64)> = frequencies
        .iter()
        .copied()
        .zip(power.iter().copied())
        .collect();
    if let Some((low, high)) = freq_range {
        kept.retain(|&(frequency, _)| frequency >= low && frequency <= high);
    }
    // A zero frequency has no logarithm, so it is skipped.
    if kept.first().is_some_and(|&(frequency, _)| frequency == 0.0) {
        kept.remove(0);
    }
    if kept.len() < 2 {
        return Err(invalid("fewer than two frequencies remain to fit"));
    }
    let frequencies: Vec<f64> = kept.iter().map(|&(frequency, _)| frequency).collect();
    crate::grid::check_frequency_grid(&frequencies)?;
    let freq_res = frequencies[1] - frequencies[0];
    let log_power: Vec<f64> = kept.iter().map(|&(_, value)| value.log10()).collect();
    if !log_power.iter().all(|value| value.is_finite()) {
        return Err(invalid(
            "power must be positive, in linear units (not already logged), so its logarithm is finite",
        ));
    }
    let range = (frequencies[0], frequencies[frequencies.len() - 1]);
    Ok(Prepared {
        frequencies,
        log_power,
        freq_res,
        range,
    })
}

/// Returns the frequencies inside `f_range`, ends included, and their power.
/// Matches FOOOF's `trim_spectrum`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the lengths differ.
pub fn trim_spectrum(
    freqs: &[f64],
    power: &[f64],
    f_range: (f64, f64),
) -> Result<(Vec<f64>, Vec<f64>)> {
    if freqs.len() != power.len() {
        return Err(invalid("the frequencies and the power differ in length"));
    }
    Ok(freqs
        .iter()
        .zip(power)
        .filter(|(freq, _)| **freq >= f_range.0 && **freq <= f_range.1)
        .map(|(freq, value)| (*freq, *value))
        .unzip())
}

/// Replaces the power inside `interp_range` by a straight line in log-log space.
///
/// The line joins the medians of `buffer` points below the range and up to `buffer` points from its
/// last point upward. Matches FOOOF's `interpolate_spectrum`, whose default `buffer` is 3.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the lengths differ, when no
/// frequency lies in the range, when `buffer` is zero, or when fewer than
/// `buffer` points lie below the range.
pub fn interpolate_spectrum(
    freqs: &[f64],
    power: &[f64],
    interp_range: (f64, f64),
    buffer: usize,
) -> Result<Vec<f64>> {
    if freqs.len() != power.len() {
        return Err(invalid("the frequencies and the power differ in length"));
    }
    let inside = |freq: f64| freq >= interp_range.0 && freq <= interp_range.1;
    let first = freqs.iter().position(|freq| inside(*freq));
    let last = freqs.iter().rposition(|freq| inside(*freq));
    let (Some(first), Some(last)) = (first, last) else {
        return Err(invalid("no frequency lies in the interpolation range"));
    };
    if buffer == 0 || first < buffer || last >= freqs.len() {
        return Err(invalid(
            "the interpolation range needs buffer points on both sides",
        ));
    }
    let after = last..(last + buffer).min(freqs.len());
    let center = |values: &[f64]| {
        let mut logs: Vec<f64> = values.iter().map(|value| value.log10()).collect();
        median(&mut logs)
    };
    let (x1, x2) = (
        center(&freqs[first - buffer..first]),
        center(&freqs[after.clone()]),
    );
    let (y1, y2) = (center(&power[first - buffer..first]), center(&power[after]));
    let mut out = power.to_vec();
    for (slot, freq) in out.iter_mut().zip(freqs) {
        if inside(*freq) {
            let x = freq.log10();
            // The line between the two points, constant beyond them.
            let value = if x <= x1 {
                y1
            } else if x >= x2 {
                y2
            } else {
                let slope = (y2 - y1) / (x2 - x1);
                slope * (x - x1) + y1
            };
            *slot = 10.0_f64.powf(value);
        }
    }
    Ok(out)
}
