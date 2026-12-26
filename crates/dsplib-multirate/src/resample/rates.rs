// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The ratio of two sampling rates as a fraction, and the output frame counts it gives.

use crate::Result;
use dsplib_core::invalid;

/// Returns the output rate divided by the input rate as a reduced fraction `(up, down)`.
/// Both factors are positive.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when a rate is not finite and
/// positive, or when no fraction with terms below 2^32 is within one part in
/// 10^12 of the ratio.
pub fn rate_factors(input_rate_hz: f64, output_rate_hz: f64) -> Result<(usize, usize)> {
    rate_factors_within(input_rate_hz, output_rate_hz, 1e-12)
}

/// [`rate_factors`] with `tolerance` as the largest relative error of the
/// fraction. [`rate_factors`] allows one part in 10^12.
///
/// # Errors
///
/// Returns the errors of [`rate_factors`], and [`crate::DspError::Invalid`]
/// when `tolerance` is negative or not a number.
pub fn rate_factors_within(
    input_rate_hz: f64,
    output_rate_hz: f64,
    tolerance: f64,
) -> Result<(usize, usize)> {
    if tolerance.is_nan() || tolerance < 0.0 {
        return Err(invalid(
            "the sampling rate tolerance must not be below zero",
        ));
    }
    if !(input_rate_hz.is_finite()
        && input_rate_hz > 0.0
        && output_rate_hz.is_finite()
        && output_rate_hz > 0.0)
    {
        return Err(invalid("sampling rates must be finite and positive"));
    }
    let ratio = output_rate_hz / input_rate_hz;
    let limit = u64::from(u32::MAX);
    let unmatched = || invalid("the sampling rate ratio is not a fraction with terms below 2^32");
    if !ratio.is_finite() || ratio == 0.0 {
        return Err(unmatched());
    }
    // Each step of the continued fraction gives a closer ratio `h / k`.
    // For a rate decrease, the first candidate is zero. Both factors must be positive.
    let (mut h0, mut h1, mut k0, mut k1) = (0_u64, 1_u64, 1_u64, 0_u64);
    let mut rest = ratio;
    loop {
        let whole = rest.floor() as u64;
        // If the next fraction exceeds either limit, try the last intermediate
        // fraction that fits. A zero coefficient leaves that term unconstrained.
        let max_h = (limit - h0).checked_div(h1).unwrap_or(limit);
        let max_k = (limit - k0).checked_div(k1).unwrap_or(limit);
        let step = whole.min(max_h).min(max_k);
        let h = step * h1 + h0;
        let k = step * k1 + k0;
        if h > 0 && k > 0 && (h as f64 / k as f64 - ratio).abs() <= tolerance * ratio {
            return Ok((h as usize, k as usize));
        }
        if step < whole {
            return Err(unmatched());
        }
        (h0, h1, k0, k1) = (h1, h, k1, k);
        rest = 1.0 / (rest - whole as f64);
    }
}

/// The output frame count: `input_frames * output / input`, rounded half to
/// even, and at least one.
///
/// # Examples
///
/// Count frames per channel for the whole segment before splitting the output
/// into windows. At half the rate, both 2.5 and 3.5 round to an even count.
///
/// ```
/// use dsplib_multirate::{rate_factors, resampled_frames};
///
/// assert_eq!(rate_factors(48_000.0, 44_100.0)?, (147, 160));
/// assert_eq!(resampled_frames(5, 256.0, 128.0)?, 2);
/// assert_eq!(resampled_frames(7, 256.0, 128.0)?, 4);
/// # Ok::<(), dsplib_multirate::DspError>(())
/// ```
///
/// # Errors
///
/// Returns the errors of [`rate_factors`], and
/// [`crate::DspError::Invalid`] when the count does not fit in `usize`.
pub fn resampled_frames(
    input_frames: usize,
    input_rate_hz: f64,
    output_rate_hz: f64,
) -> Result<usize> {
    let (up, down) = rate_factors(input_rate_hz, output_rate_hz)?;
    scaled_frames(input_frames, up, down)
}

/// `round(frames * up / down)`, half to even, at least one.
pub(super) fn scaled_frames(frames: usize, up: usize, down: usize) -> Result<usize> {
    let (product, down) = (frames as u128 * up as u128, down as u128);
    let (mut quotient, remainder) = (product / down, product % down);
    if 2 * remainder > down || (2 * remainder == down && quotient % 2 == 1) {
        quotient += 1;
    }
    usize::try_from(quotient.max(1))
        .map_err(|_| invalid("the resampled frame count does not fit in usize"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_reduce_to_whole_factors() {
        assert_eq!(rate_factors(2048.0, 500.0).unwrap(), (125, 512));
        assert_eq!(rate_factors(500.0, 200.0).unwrap(), (2, 5));
        assert_eq!(rate_factors(1000.0, 1000.0 / 3.0).unwrap(), (1, 3));
        assert_eq!(rate_factors(250.0, 1000.0).unwrap(), (4, 1));
        assert!(rate_factors(1.0, 1e12).is_err());
    }

    #[test]
    fn rate_factors_are_positive_even_with_a_loose_tolerance() {
        assert_eq!(rate_factors_within(2.0, 1.0, 1.0).unwrap(), (1, 2));
        assert!(rate_factors(f64::MAX, f64::MIN_POSITIVE).is_err());
    }

    #[test]
    fn the_last_fraction_inside_either_limit_can_meet_the_tolerance() {
        let limit = u32::MAX as usize;
        let rate = limit as f64 + 1.0;
        assert_eq!(rate_factors_within(rate, 1.0, 1e-8).unwrap(), (1, limit));
        assert_eq!(rate_factors_within(1.0, rate, 1e-8).unwrap(), (limit, 1));
        assert!(rate_factors(rate, 1.0).is_err());
        assert!(rate_factors(1.0, rate).is_err());
    }

    #[test]
    fn frame_counts_round_half_to_even() {
        assert_eq!(resampled_frames(5, 2.0, 1.0).unwrap(), 2);
        assert_eq!(resampled_frames(7, 2.0, 1.0).unwrap(), 4);
        assert_eq!(resampled_frames(1, 1000.0, 1.0).unwrap(), 1);
        assert!(resampled_frames(5, 0.0, 1.0).is_err());
    }
}
