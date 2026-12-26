// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! One level of the transform and its inverse, with the analysis and synthesis steps
//! that the other transforms share.

use super::{DwtMode, DwtWavelet};
use crate::Result;
use dsplib_core::invalid;

/// One analysis step: filters with `low` and `high` and keeps every second output.
pub(super) fn analyze(
    signal: &[f64],
    low: &[f64],
    high: &[f64],
    mode: DwtMode,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if signal.len() < 2 && matches!(mode, DwtMode::Reflect | DwtMode::Antireflect) {
        return Err(invalid(
            "the reflect and antireflect modes need two or more samples at each level",
        ));
    }
    if mode == DwtMode::Periodization {
        return Ok(analyze_periodized(signal, low, high));
    }
    let taps = low.len();
    let count = (signal.len() + taps - 1) / 2;
    let mut approximation = Vec::with_capacity(count);
    let mut detail = Vec::with_capacity(count);
    for output in 0..count {
        let last = 1 + 2 * output;
        let (mut a, mut d) = (0.0, 0.0);
        if last >= taps - 1 && last < signal.len() {
            for (tap, (&l, &h)) in low.iter().zip(high).enumerate() {
                let value = signal[last - tap];
                a += l * value;
                d += h * value;
            }
        } else {
            for (tap, (&l, &h)) in low.iter().zip(high).enumerate() {
                let value = mode.extended(signal, last as isize - tap as isize);
                a += l * value;
                d += h * value;
            }
        }
        approximation.push(a);
        detail.push(d);
    }
    Ok((approximation, detail))
}

/// One analysis step under periodization: an odd signal repeats its last value,
/// then output `k` filters the periodic signal ending at `2 k + taps / 2`.
fn analyze_periodized(signal: &[f64], low: &[f64], high: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut padded = signal.to_vec();
    if padded.len() % 2 == 1 {
        padded.push(signal[signal.len() - 1]);
    }
    let length = padded.len();
    let shift = low.len() / 2 - 1;
    (0..length / 2)
        .map(|output| {
            let newest = 2 * output + 1 + shift + length * low.len();
            low.iter()
                .zip(high)
                .enumerate()
                .fold((0.0, 0.0), |(a, d), (tap, (&l, &h))| {
                    let value = padded[(newest - tap) % length];
                    (a + l * value, d + h * value)
                })
        })
        .unzip()
}

/// One synthesis step under periodization: coefficient `k` adds through
/// reconstruction tap `j` to sample `2 k + j + 1 - taps / 2`, periodically.
pub(super) fn synthesize_periodized(
    approximation: &[f64],
    detail: &[f64],
    low: &[f64],
    high: &[f64],
) -> Result<Vec<f64>> {
    if approximation.len() != detail.len() || approximation.is_empty() {
        return Err(invalid("wavelet coefficient lengths do not fit the filter"));
    }
    let length = 2 * approximation.len();
    let shift = length * low.len() + 1 - low.len() / 2;
    let mut output = vec![0.0; length];
    for (index, (&a, &d)) in approximation.iter().zip(detail).enumerate() {
        for (tap, (&l, &h)) in low.iter().zip(high).enumerate() {
            output[(2 * index + tap + shift) % length] += l * a + h * d;
        }
    }
    Ok(output)
}

/// One synthesis step: the valid part of upsampling and filtering both bands.
fn synthesize(
    approximation: &[f64],
    detail: &[f64],
    low: &[f64],
    high: &[f64],
) -> Result<Vec<f64>> {
    let half = low.len() / 2;
    let count = approximation.len();
    if count != detail.len() || count < half {
        return Err(invalid("wavelet coefficient lengths do not fit the filter"));
    }
    let mut output = vec![0.0; 2 * count + 2 - low.len()];
    for step in 0..=count - half {
        let newest = step + half - 1;
        let (mut even, mut odd) = (0.0, 0.0);
        for pair in 0..half {
            let (a, d) = (approximation[newest - pair], detail[newest - pair]);
            even += low[2 * pair] * a + high[2 * pair] * d;
            odd += low[2 * pair + 1] * a + high[2 * pair + 1] * d;
        }
        output[2 * step] = even;
        output[2 * step + 1] = odd;
    }
    Ok(output)
}

/// Computes one level of the transform: the approximation and detail
/// coefficients of `signal`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the wavelet order is outside its
/// family's range, when `signal` is empty, or when the reflect or antireflect
/// mode meets one sample.
pub fn dwt(signal: &[f64], wavelet: DwtWavelet, mode: DwtMode) -> Result<(Vec<f64>, Vec<f64>)> {
    if signal.is_empty() {
        return Err(invalid("a wavelet transform needs at least one sample"));
    }
    let [low, high, _, _] = wavelet.filter_bank()?;
    analyze(signal, &low, &high, mode)
}

/// Inverts one level of the transform. A missing band counts as zeros, as many
/// as the other band has coefficients.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the wavelet order is outside its
/// family's range, when both bands are missing, or when the band lengths
/// differ or do not fit the filter.
pub fn idwt(
    approximation: Option<&[f64]>,
    detail: Option<&[f64]>,
    wavelet: DwtWavelet,
    mode: DwtMode,
) -> Result<Vec<f64>> {
    let zeros;
    let (approximation, detail) = match (approximation, detail) {
        (Some(a), Some(d)) => (a, d),
        (Some(a), None) => {
            zeros = vec![0.0; a.len()];
            (a, zeros.as_slice())
        }
        (None, Some(d)) => {
            zeros = vec![0.0; d.len()];
            (zeros.as_slice(), d)
        }
        (None, None) => return Err(invalid("an inverse wavelet step needs a band")),
    };
    let [_, _, low, high] = wavelet.filter_bank()?;
    synthesize_in(approximation, detail, &low, &high, mode)
}

/// One synthesis step in `mode`.
pub(super) fn synthesize_in(
    approximation: &[f64],
    detail: &[f64],
    low: &[f64],
    high: &[f64],
    mode: DwtMode,
) -> Result<Vec<f64>> {
    if mode == DwtMode::Periodization {
        synthesize_periodized(approximation, detail, low, high)
    } else {
        synthesize(approximation, detail, low, high)
    }
}
