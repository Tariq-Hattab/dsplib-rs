// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A finite impulse response (FIR) filter with cosine-squared band edges on 4097
//! frequency bins. It is the filter of the MNE-C tools.

use num_complex::Complex;
use realfft::RealFftPlanner;

use crate::{DspError, Result};
use dsplib_core::invalid;

/// Frequency bins from zero to Nyquist, `(4096 + 2 * 2048) / 2 + 1`.
const BINS: usize = 4097;

/// Designs an 8193-tap linear-phase filter with cosine-squared band edges. Matches MNE's
/// `design_mne_c_filter`.
///
/// # Omitted settings
///
/// Without `low_hz` the filter keeps zero frequency, and without `high_hz` it keeps
/// Nyquist. Without `low_transition_hz` the lower transition has a half-width of three
/// frequency bins. MNE's defaults are 40 Hz for `high_hz` and 5 Hz for `high_transition_hz`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when a value is not finite or is negative,
/// when the sampling rate is zero, or when a band edge with its transition
/// leaves the frequency grid.
/// Returns [`DspError::Kernel`] when the inverse transform fails.
pub fn cosine_squared_fir(
    sample_rate_hz: f64,
    low_hz: Option<f64>,
    high_hz: Option<f64>,
    low_transition_hz: Option<f64>,
    high_transition_hz: f64,
) -> Result<Vec<f64>> {
    let given = [
        Some(sample_rate_hz),
        low_hz,
        high_hz,
        low_transition_hz,
        Some(high_transition_hz),
    ];
    if given
        .iter()
        .flatten()
        .any(|value| !value.is_finite() || *value < 0.0)
        || sample_rate_hz == 0.0
    {
        return Err(invalid(
            "the sampling rate, band edges and transitions must be finite and not negative",
        ));
    }
    let nyquist = 0.5 * sample_rate_hz;
    let last = (BINS - 1) as f64;
    // Truncation of a value that is never negative.
    let bin = |frequency_hz: f64| (last * frequency_hz / nyquist) as isize;
    let half_width = |transition_hz: f64| (bin(transition_hz) + 1) / 2;
    let low = low_hz.unwrap_or(0.0);
    let high = high_hz.unwrap_or(sample_rate_hz / 2.0);
    let low_width = low_transition_hz.map_or(3, half_width);
    let high_width = half_width(high_transition_hz);
    let quarter = std::f64::consts::PI / 4.0;
    let edge = |offset: isize, width: isize, shift: f64| {
        let position = (offset - width + 1) as f64 / width as f64 + shift;
        (quarter * position).cos().powi(2)
    };
    let inside = |start: isize, stop: isize| start >= 0 && stop < BINS as isize;

    let mut response = vec![1.0; BINS];
    if low > 0.0 {
        let start = bin(low) - low_width + 1;
        let stop = start + 2 * low_width - 1;
        if !inside(start, stop) {
            return Err(invalid(
                "the lower band edge with its transition leaves the frequency grid",
            ));
        }
        response[..start as usize].fill(0.0);
        for index in start..stop {
            response[index as usize] = edge(index - start, low_width, 3.0);
        }
    }
    if high < sample_rate_hz / 2.0 {
        let start = bin(high) - high_width + 1;
        let stop = start + 2 * high_width - 1;
        if !inside(start, stop) {
            return Err(invalid(
                "the upper band edge with its transition leaves the frequency grid",
            ));
        }
        for index in start..stop {
            response[index as usize] *= edge(index - start, high_width, 1.0);
        }
        response[stop as usize..].fill(0.0);
    }

    let length = 2 * BINS - 1;
    let inverse = RealFftPlanner::<f64>::new().plan_fft_inverse(length);
    let mut spectrum: Vec<Complex<f64>> = response
        .iter()
        .map(|gain| Complex::new(*gain, 0.0))
        .collect();
    let mut series = inverse.make_output_vec();
    inverse
        .process(&mut spectrum, &mut series)
        .map_err(|error| DspError::Kernel(format!("inverse FFT failed: {error}")))?;
    // The rotation by `BINS - 1` samples centers the impulse.
    series.rotate_right(BINS - 1);
    let scale = 1.0 / length as f64;
    Ok(series.iter().map(|value| value * scale).collect())
}
