// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

use crate::Result;

/// Check the bin spacing with the same tolerances as FOOOF's NumPy allclose test.
pub(crate) fn check_frequency_grid(frequencies: &[f64]) -> Result<()> {
    let [first, second, ..] = frequencies else {
        return Err(dsplib_core::invalid(
            "at least two frequency bins are required",
        ));
    };
    let resolution = second - first;
    if !resolution.is_finite()
        || resolution <= 0.0
        || !frequencies.windows(2).all(|pair| {
            let step = pair[1] - pair[0];
            step > 0.0 && (step - resolution).abs() <= 1e-8 + 1e-5 * resolution
        })
    {
        return Err(dsplib_core::invalid(
            "the frequencies must be ascending and evenly spaced in hertz",
        ));
    }
    Ok(())
}
