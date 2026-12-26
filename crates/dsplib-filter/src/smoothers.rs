// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! John Ehlers' Ultimate Smoother and SuperSmoother.

use filtfilt::{SosFilter, SosFilterBuilder, sosfilt};

use crate::{DspError, Result};
use dsplib_core::invalid;

/// Applies John Ehlers' causal Ultimate Smoother, with its period in samples.
///
/// The coefficients follow Ehlers' equations in the April 2024 Traders' Tips.
///
/// The record starts in the filter's steady state at the first sample.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `input` is empty or `period` is not
/// positive and finite, and [`DspError::Kernel`] when the section filter fails.
pub fn ultimate_smoother(input: &[f64], period: f64) -> Result<Vec<f64>> {
    ehlers_smoother(input, period, true)
}

/// Applies John Ehlers' causal SuperSmoother, with its period in samples.
///
/// The coefficients follow Ehlers' equations in the April 2024 Traders' Tips.
///
/// The record starts in the filter's steady state at the first sample.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `input` is empty or `period` is not
/// positive and finite, and [`DspError::Kernel`] when the section filter fails.
pub fn super_smoother(input: &[f64], period: f64) -> Result<Vec<f64>> {
    ehlers_smoother(input, period, false)
}

/// Ehlers' published equations as one second-order section.
fn ehlers_smoother(input: &[f64], period: f64, ultimate: bool) -> Result<Vec<f64>> {
    if input.is_empty() || !(period.is_finite() && period > 0.0) {
        return Err(invalid(
            "an Ehlers smoother needs samples and a positive, finite period",
        ));
    }
    // The published equations use 1.414 for the square root of two.
    let angle = 1.414 * std::f64::consts::PI / period;
    let decay = (-angle).exp();
    let c2 = 2.0 * decay * angle.cos();
    let c3 = -decay * decay;
    let numerator = if ultimate {
        let c1 = (1.0 + c2 - c3) / 4.0;
        [1.0 - c1, 2.0 * c1 - c2, -(c1 + c3)]
    } else {
        let c1 = 1.0 - c2 - c3;
        [c1 / 2.0, c1 / 2.0, 0.0]
    };
    let row = [numerator[0], numerator[1], numerator[2], 1.0, -c2, -c3];
    let sections = [SosFilter::from(row)];
    // Constant extension before the record: the steady state at the first sample.
    let mut state = crate::sosfilt_zi(&[row])?;
    for section in &mut state {
        for value in section {
            *value *= input[0];
        }
    }
    sosfilt(input, SosFilterBuilder::new(&sections).zi(&state))
        .map(|filtered| filtered.y)
        .map_err(|error| DspError::Kernel(format!("{error:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ehlers_smoothers_keep_a_constant() {
        let flat = vec![-1.25; 200];
        for smooth in [
            ultimate_smoother(&flat, 20.0).unwrap(),
            super_smoother(&flat, 20.0).unwrap(),
        ] {
            assert!(smooth.iter().all(|value| (value + 1.25).abs() < 1e-12));
        }
        assert!(ultimate_smoother(&[], 20.0).is_err());
        assert!(super_smoother(&flat, 0.0).is_err());
    }
}
